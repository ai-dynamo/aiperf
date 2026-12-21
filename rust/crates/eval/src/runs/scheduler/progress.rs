// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Non-authoritative suite progress and read-only, bounded live journal replay.
//! Only durable journal events are observed. Agent-stage notifications are not
//! journal records and deliberately do not appear in this interface; live
//! presentation receives them through [`super::live::EvalRunLive`].

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use crate::model::report::classification::TrialClassification;
use crate::model::report::generation::{JournalPrefix, PublicBlob};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::profile_abort::{PROFILE_ABORT_STREAK, profile_abort_class};
use super::{EvalRunCounts, EvalRunError};
use crate::model::wire::eval_run::event::EvalJournalAuthority;
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::retry::RetryCause;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::{
    EvalJournal, EvalJournalRecord, JournalError, MAX_JOURNAL_BYTES, MAX_RECORD_BYTES,
};
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;

/// A presentation-only observer: no terminal I/O, clock reads or authority changes.
/// Append callbacks must return promptly without blocking admission. Initial
/// replay may reduce borrowed history before admission, without copying it.
/// A pass first replays its generations, then observes successful appends.
pub trait EvalRunProgress: Send + Sync {
    /// Whether presentation still needs events. Must be cheap and nonblocking;
    /// disabling observation has no effect on journal or execution authority.
    fn is_enabled(&self) -> bool {
        true
    }
    /// Seed retained prior-generation outcomes and the current generation,
    /// including its Opened row. Retained rows are not live timing samples.
    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    );
    /// Observe exactly one fsynced event, in dense journal order.
    fn appended(&self, seq: u64, event: EvalJournalEvent);
}

/// Keeps notification behind the successful durable append. No extra clock read
/// is introduced, and disabled observation does not clone the event. A staged
/// batch notifies in dense order at the batch's [`ObservedJournal::sync`], so
/// an observed event is always already durable (later records of the same
/// batch may be durable alongside it).
pub(crate) struct ObservedJournal {
    journal: EvalJournal,
    observer: Option<Arc<dyn EvalRunProgress>>,
    /// Staged observations awaiting their batch's sync.
    pending: Vec<(u64, EvalJournalEvent)>,
}

impl ObservedJournal {
    pub(crate) fn new(journal: EvalJournal, observer: Option<Arc<dyn EvalRunProgress>>) -> Self {
        Self {
            journal,
            observer,
            pending: Vec::new(),
        }
    }

    pub(crate) fn append(&mut self, event: EvalJournalEvent) -> Result<u64, JournalError> {
        let seq = self.stage(event)?;
        self.sync()?;
        Ok(seq)
    }

    /// Stages one record without syncing; see [`EvalJournal::stage`].
    pub(crate) fn stage(&mut self, event: EvalJournalEvent) -> Result<u64, JournalError> {
        let observed = self
            .observer
            .as_ref()
            .filter(|observer| observer.is_enabled())
            .map(|_| event.clone());
        let seq = self.journal.stage(event)?;
        if let Some(event) = observed {
            self.pending.push((seq, event));
        }
        Ok(seq)
    }

    /// Fsyncs every staged record, then notifies the observer in dense order.
    pub(crate) fn sync(&mut self) -> Result<(), JournalError> {
        self.journal.sync()?;
        let mut pending = std::mem::take(&mut self.pending);
        if let Some(observer) = &self.observer {
            for (seq, event) in pending.drain(..) {
                observer.appended(seq, event);
            }
        }
        Ok(())
    }

    /// Durable syncs performed so far (batching proof).
    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn sync_count(&self) -> u64 {
        self.journal.sync_count()
    }

    pub(crate) fn path(&self) -> &Path {
        self.journal.path()
    }
}

/// Counts from a journal prefix, not report denominators. Active means a
/// journaled start with no terminal, not proof that a process is still alive.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ProgressSnapshot {
    /// Planned and latest terminal classifications, excluding retrying trials.
    pub counts: EvalRunCounts,
    /// Repetitions awaiting admission, counted once even when awaiting a retry trial.
    pub pending_repetitions: usize,
    /// Trials with a journaled start but no terminal (possibly interrupted).
    pub active_trials: usize,
    /// Repetitions with a latest terminal and no pending retry, counted once per repetition.
    pub finished_repetitions: usize,
    /// Retry trials counted by journaled retry decisions in this generation.
    pub retry_trials: usize,
    /// None until a durable Closed record exists.
    pub complete: Option<bool>,
}

#[derive(Clone, Debug, Default)]
struct RepetitionProgress {
    active: Option<TrialKey>,
    last_finished: Option<TrialKey>,
    last_started: Option<TrialKey>,
    finished_generation: Option<u32>,
    classification: Option<TrialClassification>,
    is_retry_pending: bool,
    is_verify_only_retry: bool,
    stop: Option<AgentStopReason>,
    /// This trial's contribution to the aggregate snapshot as last applied.
    /// Retaining it is what lets one event update the aggregate by one trial
    /// instead of rescanning every repetition.
    contribution: TrialContribution,
}

/// One trial's additive contribution to [`ProgressSnapshot`].
///
/// The aggregate is the sum of every repetition's contribution, so an event
/// that changes one trial removes that trial's previous contribution and adds
/// its new one. The three aggregate fields that are not per-trial —
/// `counts.repetitions`, `retry_trials` and `complete` — are carried by
/// [`ProgressState`] itself and copied in on refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrialContribution {
    active_trials: usize,
    pending_repetitions: usize,
    finished_repetitions: usize,
    not_run: usize,
    scored: usize,
    passed: usize,
    excluded: usize,
    unscored: usize,
    infrastructure_failed: usize,
    harness_fault: usize,
}

/// The contribution of one repetition, exactly as the aggregate scan classifies
/// it: the latest terminal wins, a pending retry counts as pending unless its
/// profile is aborted, and an unclassified trial is pending until the profile
/// aborts, the generation closes, or a later generation resumes it.
fn trial_contribution(
    trial: &RepetitionProgress,
    is_aborted: bool,
    complete: Option<bool>,
    generation: Option<u32>,
) -> TrialContribution {
    let mut contribution = TrialContribution::default();
    if trial.active.is_some() {
        contribution.active_trials = 1;
    } else if trial.is_retry_pending && (trial.is_verify_only_retry || !is_aborted) {
        contribution.pending_repetitions = 1;
    } else if let Some(classification) = trial.classification {
        contribution.finished_repetitions = 1;
        match classification {
            TrialClassification::Scored { passed, .. } => {
                contribution.scored = 1;
                contribution.passed = usize::from(passed);
            }
            TrialClassification::Excluded { .. } => contribution.excluded = 1,
            TrialClassification::Unscored { .. } => contribution.unscored = 1,
            TrialClassification::InfrastructureFailed { .. } => {
                contribution.infrastructure_failed = 1
            }
            TrialClassification::HarnessFault { .. } => contribution.harness_fault = 1,
        }
    } else if is_aborted
        || complete.is_some()
        || generation.is_some_and(|generation| generation > 0)
    {
        contribution.not_run = 1;
    } else {
        contribution.pending_repetitions = 1;
    }
    contribution
}

impl ProgressSnapshot {
    /// Add one trial's contribution.
    fn add(&mut self, contribution: TrialContribution) {
        self.active_trials += contribution.active_trials;
        self.pending_repetitions += contribution.pending_repetitions;
        self.finished_repetitions += contribution.finished_repetitions;
        self.counts.not_run += contribution.not_run;
        self.counts.scored += contribution.scored;
        self.counts.passed += contribution.passed;
        self.counts.excluded += contribution.excluded;
        self.counts.unscored += contribution.unscored;
        self.counts.infrastructure_failed += contribution.infrastructure_failed;
        self.counts.harness_fault += contribution.harness_fault;
    }

    /// Remove one trial's contribution. The aggregate is exactly the sum of the
    /// stored contributions, so this is exact and never saturates in practice.
    fn subtract(&mut self, contribution: TrialContribution) {
        self.active_trials = self
            .active_trials
            .saturating_sub(contribution.active_trials);
        self.pending_repetitions = self
            .pending_repetitions
            .saturating_sub(contribution.pending_repetitions);
        self.finished_repetitions = self
            .finished_repetitions
            .saturating_sub(contribution.finished_repetitions);
        self.counts.not_run = self.counts.not_run.saturating_sub(contribution.not_run);
        self.counts.scored = self.counts.scored.saturating_sub(contribution.scored);
        self.counts.passed = self.counts.passed.saturating_sub(contribution.passed);
        self.counts.excluded = self.counts.excluded.saturating_sub(contribution.excluded);
        self.counts.unscored = self.counts.unscored.saturating_sub(contribution.unscored);
        self.counts.infrastructure_failed = self
            .counts
            .infrastructure_failed
            .saturating_sub(contribution.infrastructure_failed);
        self.counts.harness_fault = self
            .counts
            .harness_fault
            .saturating_sub(contribution.harness_fault);
    }
}

/// Pure presentation state shared by live rendering and `eval status`.
/// It never manufactures infrastructure outcomes for missing repetitions.
#[derive(Clone, Debug)]
pub struct ProgressState {
    repetitions: BTreeMap<RepetitionKey, RepetitionProgress>,
    aborted: BTreeSet<String>,
    served: BTreeSet<String>,
    /// Consecutive auth-class terminal failures per profile (the streak that
    /// re-arms a served profile's abort; see [`PROFILE_ABORT_STREAK`]).
    auth_streaks: BTreeMap<String, u32>,
    retries: usize,
    complete: Option<bool>,
    generation: Option<u32>,
    /// The aggregate over `repetitions`, maintained incrementally. A journal
    /// record is observed once per append, so recomputing it from every
    /// repetition on each record would make observation quadratic in the suite.
    aggregate: ProgressSnapshot,
}

impl ProgressState {
    /// Initialize every planned repetition as pending.
    pub fn new(repetitions: &[RepetitionKey]) -> Self {
        let mut state = Self {
            repetitions: repetitions
                .iter()
                .cloned()
                .map(|key| (key, RepetitionProgress::default()))
                .collect(),
            aborted: BTreeSet::new(),
            served: BTreeSet::new(),
            auth_streaks: BTreeMap::new(),
            retries: 0,
            complete: None,
            generation: None,
            aggregate: ProgressSnapshot::default(),
        };
        let aggregate = state.recompute();
        state.aggregate = aggregate;
        state
    }

    /// Fold one trial's current contribution into the aggregate, replacing the
    /// contribution the trial held before this event.
    fn refresh(&mut self, key: &RepetitionKey) {
        let is_aborted = self.aborted.contains(&key.endpoint_profile_id);
        let Some(trial) = self.repetitions.get(key) else {
            return;
        };
        let next = trial_contribution(trial, is_aborted, self.complete, self.generation);
        let previous = trial.contribution;
        if previous != next {
            self.aggregate.subtract(previous);
            self.aggregate.add(next);
            if let Some(trial) = self.repetitions.get_mut(key) {
                trial.contribution = next;
            }
        }
        self.aggregate.counts.repetitions = self.repetitions.len();
        self.aggregate.retry_trials = self.retries;
        self.aggregate.complete = self.complete;
    }

    /// Rebuild the aggregate from every repetition, restamping each trial's
    /// stored contribution. Used when an event changes the classification of
    /// trials it did not name — a new generation, a close, or a profile abort —
    /// rather than one trial.
    fn recompute(&mut self) -> ProgressSnapshot {
        let aborted = &self.aborted;
        let complete = self.complete;
        let generation = self.generation;
        let mut snapshot = ProgressSnapshot {
            counts: EvalRunCounts {
                repetitions: self.repetitions.len(),
                ..EvalRunCounts::default()
            },
            retry_trials: self.retries,
            complete: self.complete,
            ..ProgressSnapshot::default()
        };
        for (key, trial) in self.repetitions.iter_mut() {
            let contribution = trial_contribution(
                trial,
                aborted.contains(&key.endpoint_profile_id),
                complete,
                generation,
            );
            trial.contribution = contribution;
            snapshot.add(contribution);
        }
        snapshot
    }

    /// Replay one event. Unknown trial/profile identities and events after close
    /// refuse rather than presenting fabricated counts.
    pub fn apply(&mut self, event: &EvalJournalEvent) -> Result<(), EvalRunError> {
        if let EvalJournalEvent::Opened { generation, .. } = event {
            match self.generation {
                None if *generation == 0 => {}
                Some(previous)
                    if previous.checked_add(1) == Some(*generation) && self.complete.is_some() => {}
                _ => return Err(invalid_status()),
            }
            self.generation = Some(*generation);
            self.complete = None;
            self.retries = 0;
            // A new generation reclassifies every repetition that has no
            // terminal, so the aggregate is rebuilt rather than refreshed.
            let aggregate = self.recompute();
            self.aggregate = aggregate;
            return Ok(());
        }
        if self.generation.is_none() || self.complete.is_some() {
            return Err(invalid_status());
        }
        match event {
            EvalJournalEvent::Opened { .. } => return Err(invalid_status()),
            EvalJournalEvent::TrialStarted { key, verify_only } => {
                let trial = self
                    .repetitions
                    .get_mut(&key.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.is_retry_pending && trial.is_verify_only_retry != *verify_only {
                    return Err(invalid_status());
                }
                // Resume may supersede an interrupted start, either Verify-only
                // on the same key or a full rerun at the next ordinal.
                if let Some(previous) = &trial.last_started {
                    let valid = if *verify_only {
                        key == previous
                            || (trial.finished_generation != self.generation
                                && trial.last_finished.as_ref() == Some(key))
                    } else {
                        previous.trial_index.checked_add(1) == Some(key.trial_index)
                    };
                    if !valid {
                        return Err(invalid_status());
                    }
                } else if key.trial_index != 0 || *verify_only {
                    return Err(invalid_status());
                }
                // An active trial may supersede an interrupted retry start;
                // the full-key and ordinal rules above still bind the resume.
                if trial.active.is_none()
                    && trial.classification.is_some()
                    && !trial.is_retry_pending
                    && trial.finished_generation == self.generation
                {
                    return Err(invalid_status());
                }
                trial.active = Some(key.clone());
                trial.last_started = Some(key.clone());
                trial.is_retry_pending = false;
                self.refresh(&key.repetition);
            }
            EvalJournalEvent::AgentStageSealed { key, .. } => {
                // The seal lands between the trial's start and its
                // terminal; it carries no progress counts of its own.
                let trial = self
                    .repetitions
                    .get_mut(&key.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.active.as_ref() != Some(key) {
                    return Err(invalid_status());
                }
            }
            EvalJournalEvent::StepAgentRecorded { step, .. } => {
                let trial = self
                    .repetitions
                    .get_mut(&step.attempt.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.active.as_ref() != Some(&step.attempt) {
                    return Err(invalid_status());
                }
            }
            EvalJournalEvent::StepSealed { seal } => {
                // A step seal lands between the trial's start and its
                // terminal; partial steps carry no progress counts.
                let trial = self
                    .repetitions
                    .get_mut(&seal.step.attempt.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.active.as_ref() != Some(&seal.step.attempt) {
                    return Err(invalid_status());
                }
            }
            EvalJournalEvent::StepClosed { closure } => {
                // A step closure lands between the trial's start and its
                // terminal; it is never a trial terminal of its own.
                let trial = self
                    .repetitions
                    .get_mut(&closure.step.attempt.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.active.as_ref() != Some(&closure.step.attempt) {
                    return Err(invalid_status());
                }
            }
            EvalJournalEvent::TrialFinished {
                key,
                classification,
                stop,
                ..
            } => {
                let trial = self
                    .repetitions
                    .get_mut(&key.repetition)
                    .ok_or_else(invalid_status)?;
                if trial.active.as_ref() != Some(key) {
                    return Err(invalid_status());
                }
                trial.active = None;
                trial.last_finished = Some(key.clone());
                trial.finished_generation = self.generation;
                trial.classification = Some(*classification);
                trial.is_retry_pending = false;
                trial.stop = *stop;
                if stop.is_some_and(|stop| !matches!(stop, AgentStopReason::ProviderFailed { .. }))
                {
                    self.served
                        .insert(key.repetition.endpoint_profile_id.clone());
                }
                let streak = self
                    .auth_streaks
                    .entry(key.repetition.endpoint_profile_id.clone())
                    .or_insert(0);
                if profile_abort_class(*stop).is_some() {
                    *streak = streak.saturating_add(1);
                } else {
                    *streak = 0;
                }
                self.refresh(&key.repetition);
            }
            EvalJournalEvent::TrialRetry {
                key,
                cause,
                verify_only,
            } => {
                let trial = self
                    .repetitions
                    .get_mut(&key.repetition)
                    .ok_or_else(invalid_status)?;
                let valid_cause = match (trial.classification, cause) {
                    (
                        Some(TrialClassification::InfrastructureFailed {
                            cause: recorded, ..
                        }),
                        RetryCause::Infrastructure { cause },
                    ) => recorded == *cause,
                    (
                        Some(TrialClassification::Excluded {
                            reason:
                                crate::model::report::classification::ExclusionReason::InvalidMeasurement,
                        }),
                        RetryCause::Provider { class },
                    ) => {
                        matches!(
                            class,
                            ProviderFailureClass::Unavailable
                                | ProviderFailureClass::RateLimitExhausted
                                | ProviderFailureClass::Malformed
                        ) && trial.stop == Some(AgentStopReason::ProviderFailed { class: *class })
                    }
                    _ => false,
                };
                if trial.last_finished.as_ref() != Some(key)
                    || trial.finished_generation != self.generation
                    || trial.active.is_some()
                    || trial.is_retry_pending
                    || !valid_cause
                {
                    return Err(invalid_status());
                }
                trial.is_retry_pending = true;
                trial.is_verify_only_retry = *verify_only;
                self.retries += 1;
                self.refresh(&key.repetition);
            }
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id,
                class,
            } => {
                // A served profile's abort is valid only when a uniform
                // auth-class streak re-armed it (mid-suite credential or
                // model-name expiry); a profile that never served aborts on
                // its first such failure.
                let streak_allows = self
                    .auth_streaks
                    .get(endpoint_profile_id)
                    .copied()
                    .unwrap_or(0)
                    >= PROFILE_ABORT_STREAK;
                if !matches!(
                    class,
                    ProviderFailureClass::Auth | ProviderFailureClass::ModelNotFound
                ) || self.aborted.contains(endpoint_profile_id)
                    || (self.served.contains(endpoint_profile_id) && !streak_allows)
                {
                    return Err(invalid_status());
                }
                if !self
                    .repetitions
                    .keys()
                    .any(|key| &key.endpoint_profile_id == endpoint_profile_id)
                {
                    return Err(invalid_status());
                }
                self.aborted.insert(endpoint_profile_id.clone());
                // An abort reclassifies every unclassified repetition of that
                // profile from pending to not-run, so the aggregate is rebuilt.
                let aggregate = self.recompute();
                self.aggregate = aggregate;
            }
            EvalJournalEvent::Closed { complete } => {
                if self.repetitions.iter().any(|(key, trial)| {
                    trial.active.is_some() && !self.aborted.contains(&key.endpoint_profile_id)
                }) {
                    return Err(invalid_status());
                }
                // Resume can drop a full rerun after profile abort without a
                // new start or terminal. The latest finish remains authority.
                for trial in self.repetitions.values_mut() {
                    trial.active = None;
                    trial.is_retry_pending = false;
                }
                self.complete = Some(*complete);
                // A close reclassifies every repetition that has no terminal.
                let aggregate = self.recompute();
                self.aggregate = aggregate;
            }
        }
        Ok(())
    }

    /// Aggregate latest terminal classifications in deterministic repetition order.
    ///
    /// The aggregate is maintained by [`Self::apply`], which folds in the one
    /// trial each event changed, so this is a read of already-computed counts
    /// rather than a scan of every repetition.
    pub fn snapshot(&self) -> ProgressSnapshot {
        self.aggregate.clone()
    }
}

fn invalid_status() -> EvalRunError {
    EvalRunError::Plan(
        "invalid eval run status journal (identity, ordering or state mismatch)".to_owned(),
    )
}

/// The plan-side refusal for a plan fault whose own text is unavailable.
///
/// A run whose `plan.json` is missing, unreadable, or not a scheduled plan
/// this release reads is not a journal fault, and the journal sentence sends
/// the operator to a file that is not the cause (a wrong `DIR` argument, an
/// empty directory, a single-trial run). This tag-less sentence names the
/// artifact that failed, not the reason. It is the fallback for the one plan
/// arm whose text can carry a task, endpoint or model
/// ([`EvalRunError::PlanConfig`], from `config.validate()`); every other plan
/// fault keeps its own diagnostic through [`plan_side_refusal`].
fn unreadable_plan_status() -> EvalRunError {
    EvalRunError::Plan(
        "plan.json is missing, unreadable, or not a scheduled eval run plan this release reads"
            .to_owned(),
    )
}

/// The plan-side refusal for a [`super::read_plan`] failure.
///
/// A read-only projection echoes every plan fault whose own text is safe,
/// because each one tells the operator something the disjunction does not:
///
/// - [`EvalRunError::PlanRouting`] names the schema/kind pair it found — the
///   classifier echoes no other field, its tags are version markers,
///   debug-escaped and bounded.
/// - [`EvalRunError::Plan`] carries only this release's fixed artifact-shape
///   sentences (not JSON, not a scheduled plan, over its bound), which name no
///   field of the plan.
/// - [`EvalRunError::Io`] is the reader's own `<path>/plan.json: <io error>`,
///   which names the file and the errno and no plan content at all.
///
/// [`EvalRunError::PlanConfig`] keeps [`unreadable_plan_status`]'s tag-less
/// sentence: it is the only arm whose text can name a task, endpoint or model.
fn plan_side_refusal(error: &EvalRunError) -> EvalRunError {
    match error {
        EvalRunError::PlanRouting(error) => EvalRunError::Plan(error.to_string()),
        EvalRunError::Plan(message) => EvalRunError::Plan(message.clone()),
        EvalRunError::Io(message) => EvalRunError::Io(message.clone()),
        _ => unreadable_plan_status(),
    }
}

/// The plan-side refusal when a decoded plan cannot be re-serialized for its
/// digest. A JSON-decoded document always can, so this names the artifact and
/// the failed step rather than claiming the file is missing or unreadable.
fn undigestible_plan_status() -> EvalRunError {
    EvalRunError::Plan(
        "plan.json could not be digested (its decoded document could not be re-serialized)"
            .to_owned(),
    )
}

/// Read-only snapshot of the latest contiguous journal generation.
#[derive(Clone, Debug, Serialize)]
pub struct EvalRunStatus {
    /// Stable command output tag.
    pub schema_version: &'static str,
    /// Generation whose journal prefix was observed.
    pub generation: u32,
    /// Last complete record's dense sequence number.
    pub last_seq: u64,
    /// True when a newline-less tail was ignored, without repairing the file.
    pub ignored_partial_tail: bool,
    /// Counts from complete records, never results/report placeholders.
    pub progress: ProgressSnapshot,
}

/// Read a bounded prefix without locking, repairing, writing artifacts or
/// acquiring tasks. A concurrent writer may append after this snapshot; a torn
/// final line is tolerated, but malformed complete lines always refuse.
pub fn read_status(run_dir: &Path) -> Result<EvalRunStatus, EvalRunError> {
    // Surface the reader's own reason for a plan fault. The routing classifier,
    // fixed plan-shape sentences and bounded I/O reason carry no task, endpoint
    // or model value. A plan whose embedded configuration no longer validates
    // stays redacted because its detail can name an endpoint-profile id. Keep
    // the I/O reason relative to the run directory: the CLI names that directory
    // exactly once. Journal content/identity faults keep their own reasons.
    let plan = match super::read_plan(run_dir) {
        Ok(plan) => plan,
        Err(EvalRunError::PlanRouting(error)) => {
            return Err(EvalRunError::Plan(error.to_string()));
        }
        Err(EvalRunError::Io(message)) => {
            let path = run_dir.join("plan.json").display().to_string();
            let suffix = message
                .strip_prefix(&path)
                .unwrap_or(": cannot read eval run plan");
            return Err(EvalRunError::Io(format!("plan.json{suffix}")));
        }
        Err(error @ EvalRunError::Plan(_)) => return Err(error),
        Err(EvalRunError::PlanConfig(_)) => return Err(unreadable_plan_status()),
        // Keep unknown details redacted but attribute them to the plan, never
        // to a journal that has not yet been opened.
        Err(_) => {
            return Err(EvalRunError::Plan(
                "plan.json: cannot read eval run plan".to_owned(),
            ));
        }
    };
    let digest = plan.digest().map_err(|_| undigestible_plan_status())?;
    // `trial_keys` fails for reasons that are not all ordering faults: a trial
    // count that overflows the host, an allocation refusal, or a repeated lock
    // ordinal. Only the last is an ordering fault, so use a neutral umbrella
    // that stays true for every arm while keeping the detail redacted.
    let (trials, _) = super::trial_keys(&plan).map_err(|_| {
        EvalRunError::Plan("plan.json: cannot derive the trial schedule".to_owned())
    })?;
    let paths = super::journal_paths(run_dir)?;
    let generation = u32::try_from(paths.len() - 1).map_err(|_| invalid_status())?;
    let mut state = ProgressState::new(&trials);
    let mut last_seq = 0;
    let mut ignored_partial_tail = false;
    for (index, path) in paths.iter().enumerate() {
        let is_latest = index == paths.len() - 1;
        let (seq, tail) = read_generation(path, &digest, index as u32, &mut state, &mut |_, _| {})?;
        if !is_latest && (tail || state.complete.is_none()) {
            return Err(invalid_status());
        }
        last_seq = seq;
        ignored_partial_tail = tail;
    }
    Ok(EvalRunStatus {
        schema_version: "aiperf.eval.status/1",
        generation,
        last_seq,
        ignored_partial_tail,
        progress: state.snapshot(),
    })
}

/// Validated accepted journal prefix for deterministic report publication.
/// This snapshot is read-only; it never closes unresolved executions or grants writer authority.
pub struct ReportSnapshot {
    /// Strict suite plan whose digest every generation binds.
    pub plan: super::EvalRunPlanDocument,
    /// Complete validated records, excluding any torn trailing bytes.
    pub generations: Vec<Vec<EvalJournalRecord>>,
    /// Deterministic complete selected repetition order.
    pub order: Vec<RepetitionKey>,
    /// Digests of exactly the consumed prefixes, including accepted blank lines.
    pub prefixes: Vec<JournalPrefix>,
    /// Coverage derived from validated journal transitions, not directory leftovers.
    pub progress: ProgressSnapshot,
}

/// The retained run's committed view, as the `EvalRunEventV2` admission
/// boundary consumes it (`aiperf_eval::model::wire::eval_run::event`).
///
/// A snapshot is exactly the validated accepted journal prefix, so it answers
/// the authority's four questions without reading, writing or locking
/// anything: the observed generation is the latest generation present, the
/// journal is closed when the reduction reached a durable `Closed`, a
/// committed position resolves against that latest generation, and the
/// admitted plan is the deterministic repetition order. It is a projection of the
/// journal, never a second source of truth — a wire fact admitted here can
/// never become a journal record.
impl EvalJournalAuthority for ReportSnapshot {
    fn generation(&self) -> Option<u32> {
        u32::try_from(self.generations.len().checked_sub(1)?).ok()
    }

    fn is_closed(&self) -> bool {
        self.progress.complete.is_some()
    }

    fn committed_at(&self, seq: u64) -> Option<&EvalJournalEvent> {
        self.generations
            .last()?
            .get(usize::try_from(seq).ok()?)
            .map(|record| &record.event)
    }

    fn planned_repetitions(&self) -> &[RepetitionKey] {
        &self.order
    }
}

/// Reads and validates all contiguous journal generations and hashes exactly their consumed bytes.
/// Callers publishing artifacts must hold the run-directory writer lock for the whole projection.
pub fn read_report_snapshot(run_dir: &Path) -> Result<ReportSnapshot, EvalRunError> {
    let plan = super::read_plan(run_dir).map_err(|error| plan_side_refusal(&error))?;
    let digest = plan.digest().map_err(|_| undigestible_plan_status())?;
    let (trials, _) = super::trial_keys(&plan)?;
    let paths = super::journal_paths(run_dir)?;
    let mut state = ProgressState::new(&trials);
    let mut generations = Vec::with_capacity(paths.len());
    let mut prefixes = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        let generation = u32::try_from(index).map_err(|_| invalid_status())?;
        let mut records = Vec::new();
        let mut hasher = Sha256::new();
        let mut bytes = 0_u64;
        let (_, tail) = read_generation(
            path,
            &digest,
            generation,
            &mut state,
            &mut |line, record| {
                hasher.update(line);
                bytes += line.len() as u64;
                if let Some(record) = record {
                    records.push(record.clone());
                }
            },
        )?;
        if index + 1 != paths.len() && (tail || state.complete.is_none()) {
            return Err(invalid_status());
        }
        generations.push(records);
        prefixes.push(JournalPrefix {
            generation,
            content: PublicBlob {
                bytes,
                sha256: format!("{:x}", hasher.finalize()),
            },
        });
    }
    Ok(ReportSnapshot {
        plan,
        generations,
        order: trials,
        prefixes,
        progress: state.snapshot(),
    })
}

/// `plan.json` beneath retained run-directory custody: bounded, no-follow
/// (descriptor-relative) and strict — the same contract as
/// [`super::read_plan`], because the decoded bytes go through the same
/// [`super::validate_plan_bytes`] rules (routing first, then the strict decode,
/// the scheduled-plan check and `config.validate()`). Every error is mapped to
/// the plan-side refusal ([`plan_side_refusal`]) so a plan fault is never
/// reported as a journal fault.
#[cfg(unix)]
fn read_plan_beneath(
    directory: &std::fs::File,
) -> Result<super::EvalRunPlanDocument, EvalRunError> {
    // Name the artifact and the errno, as the pathname reader's own I/O arm
    // does: this reader holds no pathname, so `plan.json` is all it can name,
    // and the caller that holds the run directory prefixes it.
    // A generic `fn` rather than a closure: the custody open returns an
    // `anyhow::Error` and the reads beneath it return `std::io::Error`, and
    // both refusals name the artifact the same way.
    fn io(error: impl std::fmt::Display) -> EvalRunError {
        EvalRunError::Io(format!("plan.json: {error}"))
    }
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, "plan.json")
        .map_err(io)?;
    let length = file.metadata().map_err(io)?.len();
    if length > super::MAX_PLAN_BYTES {
        return Err(EvalRunError::Plan("plan.json exceeds its bound".to_owned()));
    }
    let mut bytes = Vec::new();
    file.take(length.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 != length {
        return Err(EvalRunError::Io(
            "plan.json changed size while it was read".to_owned(),
        ));
    }
    super::validate_plan_bytes(&bytes).map_err(|error| plan_side_refusal(&error))
}

/// Classifies one directory entry name as a journal generation, sharing the
/// path listing's ([`super::journal_paths`]) contract exactly: `journal.jsonl`
/// is generation 0 and `journal.<n>.jsonl` is generation n; a name that only
/// resembles a generation (non-numeric middle, a sign, a leading zero, or 0 —
/// generation 0's only canonical name is `journal.jsonl`) is either ignored
/// (non-numeric) or a hard journal-validity refusal (numeric but
/// noncanonical), never silently folded into the listing.
#[cfg(unix)]
fn parse_journal_generation_name(name: &str) -> Result<Option<u32>, EvalRunError> {
    if name == "journal.jsonl" {
        return Ok(Some(0));
    }
    let Some(number) = name
        .strip_prefix("journal.")
        .and_then(|name| name.strip_suffix(".jsonl"))
    else {
        return Ok(None);
    };
    let digits = number
        .strip_prefix('+')
        .or_else(|| number.strip_prefix('-'))
        .unwrap_or(number);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(None);
    }
    number
        .parse::<u32>()
        .ok()
        .filter(|generation| *generation > 0 && generation.to_string() == number)
        .map(Some)
        .ok_or_else(invalid_status)
}

/// A directory-entry stream over a DUPLICATE of the retained custody
/// descriptor: `fdopendir` adopts the duplicate (the caller's custody hold is
/// untouched) and [`Drop`] closes stream and descriptor together. The listing
/// comes from the pinned directory itself, never re-resolved through its
/// path.
#[cfg(unix)]
struct DirectoryEntries {
    stream: *mut libc::DIR,
}

#[cfg(unix)]
impl DirectoryEntries {
    /// Opens the listing of `directory` beneath retained custody.
    fn open(directory: &std::fs::File) -> Result<Self, EvalRunError> {
        use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
        let duplicate = directory.try_clone().map_err(|_| invalid_status())?;
        // SAFETY: `duplicate` is a live descriptor of the custody directory
        // and fdopendir only reads it. On success the stream ADOPTS the
        // descriptor; POSIX leaves the descriptor open when fdopendir fails,
        // so the failure path reclaims it into a File that closes on drop.
        let stream = unsafe { libc::fdopendir(duplicate.as_raw_fd()) };
        if stream.is_null() {
            drop(unsafe { std::fs::File::from_raw_fd(duplicate.into_raw_fd()) });
            return Err(invalid_status());
        }
        // The duplicate shares the custody hold's OPEN FILE DESCRIPTION —
        // including the directory read offset a previous enumeration
        // advanced to end-of-directory: without the rewind, a second
        // listing through the same custody descriptor starts at the end and
        // reads as EMPTY (a follow read's second poll would refuse the
        // journal as missing). rewinddir restarts the listing.
        // SAFETY: the stream is live and owned here.
        unsafe { libc::rewinddir(stream) };
        // The stream owns the descriptor now; the duplicate must not close it.
        std::mem::forget(duplicate);
        Ok(Self { stream })
    }
}

#[cfg(unix)]
impl Drop for DirectoryEntries {
    fn drop(&mut self) {
        // SAFETY: the stream is live, owned here, and closed exactly once.
        unsafe { libc::closedir(self.stream) };
    }
}

#[cfg(unix)]
impl Iterator for DirectoryEntries {
    type Item = Result<String, EvalRunError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            // readdir reports end-of-stream and error identically (a null
            // return): clear errno first so a null with errno set is the
            // error it is and a null with errno clear is the end of the
            // listing. The two spellings name the same thread-local slot.
            #[cfg(any(target_os = "linux", target_os = "android"))]
            // SAFETY: __errno_location returns the calling thread's errno slot.
            unsafe {
                *libc::__errno_location() = 0
            };
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            // SAFETY: __error returns the calling thread's errno slot (the
            // Apple/BSD spelling).
            unsafe {
                *libc::__error() = 0
            };
            // SAFETY: the stream is live; the returned entry borrows from the
            // stream and its name is copied out before the next call.
            let entry = unsafe { libc::readdir(self.stream) };
            if entry.is_null() {
                return match std::io::Error::last_os_error().raw_os_error() {
                    Some(0) | None => None,
                    _ => Some(Err(invalid_status())),
                };
            }
            // SAFETY: a live entry's d_name is NUL-terminated within the
            // dirent the stream owns.
            let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
            // A non-UTF-8 name carries no canonical journal name; skip it
            // exactly as the path listing does.
            if let Ok(name) = name.to_str() {
                return Some(Ok(name.to_owned()));
            }
        }
    }
}

/// The canonical journal generation numbers present beneath retained
/// run-directory custody, ascending and required contiguous from 0 — the
/// descriptor-relative counterpart of the path listing
/// ([`super::journal_paths`]), whose missing-generation contract this
/// preserves: a GAP in the canonical sequence is a typed integrity refusal,
/// never a silent truncation to the closed prefix (a follow read would
/// otherwise present the truncated prefix's close as the run's end and stop
/// polling, hiding retained newer generations). A missing `journal.jsonl` is
/// the no-journal refusal the snapshot readers share.
#[cfg(unix)]
fn journal_generations_beneath(directory: &std::fs::File) -> Result<Vec<u32>, EvalRunError> {
    let mut generations = Vec::new();
    for entry in DirectoryEntries::open(directory)? {
        if let Some(generation) = parse_journal_generation_name(&entry?)? {
            generations.push(generation);
        }
    }
    // Distinct entry names map to distinct generations, so the sort needs no
    // dedup: generation 0's only canonical name is `journal.jsonl` and a
    // numeric-but-0 name was refused above.
    generations.sort_unstable();
    if generations.is_empty() {
        return Err(invalid_status());
    }
    for (expected, generation) in generations.iter().enumerate() {
        if *generation as usize != expected {
            return Err(invalid_status());
        }
    }
    Ok(generations)
}

/// Reads and validates all contiguous journal generations beneath retained
/// run-directory custody: every content byte AND the generation listing
/// itself come from descriptor-relative opens — the entry names are
/// enumerated beneath the held descriptor and each canonical file is opened
/// descriptor-relatively — so a same-path replacement of the run directory
/// slipping past the custody re-verification can supply neither foreign
/// content nor a shorter generation listing that would end a follow read
/// early. Each listed file stays open from listing to read, so the bytes
/// read are the bytes listed. The listing shares the path reader's contract
/// ([`super::journal_paths`]): contiguous canonical generations from 0, a
/// hard refusal for a numeric-but-noncanonical name, and a GAP in the
/// canonical sequence as a typed integrity refusal — never a silent
/// truncation hiding retained newer generations. A missing `journal.jsonl`
/// is the journal-validity refusal the snapshot readers share.
#[cfg(unix)]
pub fn read_report_snapshot_beneath(
    directory: &std::fs::File,
) -> Result<ReportSnapshot, EvalRunError> {
    let plan = read_plan_beneath(directory)?;
    let digest = plan.digest().map_err(|_| undigestible_plan_status())?;
    let (trials, _) = super::trial_keys(&plan)?;
    let generations = journal_generations_beneath(directory)?;
    let mut files: Vec<std::fs::File> = Vec::with_capacity(generations.len());
    for generation in &generations {
        let name = if *generation == 0 {
            "journal.jsonl".to_owned()
        } else {
            format!("journal.{generation}.jsonl")
        };
        files.push(
            aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &name)
                .map_err(|_| invalid_status())?,
        );
    }
    let mut state = ProgressState::new(&trials);
    let total = files.len();
    let mut generations = Vec::with_capacity(total);
    let mut prefixes = Vec::with_capacity(total);
    for (index, file) in files.into_iter().enumerate() {
        let generation = u32::try_from(index).map_err(|_| invalid_status())?;
        let mut records = Vec::new();
        let mut hasher = Sha256::new();
        let mut bytes = 0_u64;
        let (_, tail) = read_generation_file(
            file,
            &digest,
            generation,
            &mut state,
            &mut |line, record| {
                hasher.update(line);
                bytes += line.len() as u64;
                if let Some(record) = record {
                    records.push(record.clone());
                }
            },
        )?;
        if index + 1 != total && (tail || state.complete.is_none()) {
            return Err(invalid_status());
        }
        generations.push(records);
        prefixes.push(JournalPrefix {
            generation,
            content: PublicBlob {
                bytes,
                sha256: format!("{:x}", hasher.finalize()),
            },
        });
    }
    Ok(ReportSnapshot {
        plan,
        generations,
        order: trials,
        prefixes,
        progress: state.snapshot(),
    })
}

fn read_generation(
    path: &Path,
    digest: &str,
    generation: u32,
    state: &mut ProgressState,
    visit: &mut impl FnMut(&[u8], Option<&EvalJournalRecord>),
) -> Result<(u64, bool), EvalRunError> {
    let file =
        aiperf_core::fsio::artifact_file::open_no_follow(path).map_err(|_| invalid_status())?;
    read_generation_file(file, digest, generation, state, visit)
}

fn read_generation_file(
    file: std::fs::File,
    digest: &str,
    generation: u32,
    state: &mut ProgressState,
    visit: &mut impl FnMut(&[u8], Option<&EvalJournalRecord>),
) -> Result<(u64, bool), EvalRunError> {
    let length = file.metadata().map_err(|_| invalid_status())?.len();
    if length > MAX_JOURNAL_BYTES {
        return Err(invalid_status());
    }
    let mut reader = BufReader::new(file.take(length));
    let mut seq = 0_u64;
    let mut ignored_partial_tail = false;
    // One record buffer reused across the whole replay: a journal may hold tens
    // of thousands of records, and each one is bounded by `MAX_RECORD_BYTES`.
    let mut line = Vec::new();
    loop {
        line.clear();
        // Include the newline and one byte to detect overflow.
        let read = reader
            .by_ref()
            .take(MAX_RECORD_BYTES as u64 + 2)
            .read_until(b'\n', &mut line)
            .map_err(|_| invalid_status())?;
        if read == 0 {
            break;
        }
        if read > MAX_RECORD_BYTES + 1 {
            return Err(invalid_status());
        }
        if !line.ends_with(b"\n") {
            ignored_partial_tail = true;
            break;
        }
        // Match the authority's empty-line tolerance.
        if line == b"\n" {
            visit(&line, None);
            continue;
        }
        let record: EvalJournalRecord =
            serde_json::from_slice(&line).map_err(|_| invalid_status())?;
        if record.seq != seq {
            return Err(invalid_status());
        }
        match (&record.event, seq) {
            (
                EvalJournalEvent::Opened {
                    schema,
                    generation: found,
                    plan_digest,
                    ..
                },
                0,
            ) if schema == JOURNAL_SCHEMA && *found == generation && plan_digest == digest => {}
            (EvalJournalEvent::Opened { .. }, _) | (_, 0) => return Err(invalid_status()),
            _ => {}
        }
        state.apply(&record.event)?;
        visit(&line, Some(&record));
        seq += 1;
    }
    if seq == 0 {
        return Err(invalid_status());
    }
    Ok((seq - 1, ignored_partial_tail))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::vocabulary::Authority;
    use aiperf_core::model::agent::stop::InfrastructureCause;

    fn key(index: u32) -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            },
            trial_index: index,
        }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation,
            plan_digest: "d".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "fixture".into(),
        }
    }

    fn started(index: u32, verify_only: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialStarted {
            key: key(index),
            verify_only,
        }
    }

    fn finished(index: u32, classification: TrialClassification) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(index),
            classification,
            reward: None,
            record: crate::model::wire::trial::identity::RunRelativePath::new(
                "trials/p/t/verification.json",
            )
            .unwrap(),
            trajectory_sha256: None,
            stop: matches!(classification, TrialClassification::Scored { .. })
                .then_some(AgentStopReason::Submitted),
            frozen_patch: true,
            session_retire_errors: 0,
        }
    }

    fn write_records(path: &Path, events: &[EvalJournalEvent]) {
        let bytes: Vec<u8> = events
            .iter()
            .enumerate()
            .flat_map(|(seq, event)| {
                let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                    seq: seq as u64,
                    at_ns: 0,
                    event: event.clone(),
                })
                .unwrap();
                bytes.push(b'\n');
                bytes
            })
            .collect();
        std::fs::write(path, bytes).unwrap();
    }

    /// Assert the incrementally maintained aggregate equals a full recompute.
    fn assert_aggregate_is_exact(state: &mut ProgressState) {
        let recomputed = state.recompute();
        assert_eq!(state.snapshot(), recomputed);
    }

    #[test]
    fn program_constituents_require_active_parent_and_never_count_as_trials() {
        use crate::model::wire::artifact_capture::{
            ArtifactCaptureFileIdentity, ArtifactCaptureSeal,
        };
        use crate::model::wire::step::identity::{
            StepClosure, StepClosureRecord, StepKey, StepSealRecord,
        };
        let step = StepKey {
            attempt: key(0),
            plan_digest: "d".repeat(64),
            ordinal: 0,
        };
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        let events = [
            EvalJournalEvent::StepAgentRecorded {
                step: step.clone(),
                record: step.session_record_path().unwrap(),
            },
            EvalJournalEvent::StepSealed {
                seal: StepSealRecord::new(
                    step.clone(),
                    "one".into(),
                    crate::model::wire::fresh_replay::StepInputSeal {
                        artifacts: ArtifactCaptureSeal {
                            version: 1,
                            artifacts: 0,
                            members: 0,
                            descriptor: file.clone(),
                            payloads: file.clone(),
                            names: file,
                        },
                        fresh_replay: None,
                    },
                    aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"verifier"),
                ),
            },
            EvalJournalEvent::StepClosed {
                closure: StepClosureRecord::new(
                    step,
                    crate::model::wire::trial::identity::RunRelativePath::new(
                        "trials/p/t/rep-0/trial-0/verify-0/verification.json",
                    )
                    .unwrap(),
                    Some(0.0),
                    StepClosure::Closed {},
                ),
            },
        ];
        let mut state = ProgressState::new(&[key(0).repetition]);
        state.apply(&opened(0)).unwrap();
        for event in &events {
            assert!(state.apply(event).is_err());
        }
        state.apply(&started(0, false)).unwrap();
        let active = state.snapshot();
        for event in &events {
            state.apply(event).unwrap();
            assert_eq!(state.snapshot(), active);
            let mut foreign = event.clone();
            let step = match &mut foreign {
                EvalJournalEvent::StepAgentRecorded { step, .. } => step,
                EvalJournalEvent::StepSealed { seal } => &mut seal.step,
                EvalJournalEvent::StepClosed { closure } => &mut closure.step,
                _ => panic!("unexpected test case"),
            };
            step.attempt.trial_index = 1;
            assert!(state.apply(&foreign).is_err());
            assert_eq!(state.snapshot(), active);
        }
        state
            .apply(&finished(
                0,
                TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified,
                },
            ))
            .unwrap();
        let terminal = state.snapshot();
        for event in &events {
            assert!(state.apply(event).is_err());
            assert_eq!(state.snapshot(), terminal);
        }
    }

    #[test]
    fn duplicate_names_are_independent_progress_members() {
        let mut first = key(0);
        first.repetition.task_id = "t.00000003".into();
        let mut second = first.clone();
        second.repetition.task_id = "t.00000008".into();
        let mut state = ProgressState::new(&[first.repetition.clone(), second.repetition.clone()]);
        state.apply(&opened(0)).unwrap();
        for key in [&first, &second] {
            state
                .apply(&EvalJournalEvent::TrialStarted {
                    key: key.clone(),
                    verify_only: false,
                })
                .unwrap();
        }
        assert_eq!(state.repetitions.len(), 2);
        assert_eq!(
            state
                .repetitions
                .values()
                .filter(|trial| trial.active.is_some())
                .count(),
            2
        );
        assert!(
            state.apply(&started(0, false)).is_err(),
            "an ambiguous name-only key is not a planned member"
        );
    }

    #[test]
    fn progress_lifecycle_binds_full_keys_and_retry_causes_but_allows_resume() {
        let mut state = ProgressState::new(&[key(0).repetition]);
        assert!(state.apply(&started(0, false)).is_err());
        state.apply(&opened(0)).unwrap();
        state.apply(&started(0, false)).unwrap();
        assert!(state.apply(&started(0, false)).is_err());
        assert!(state.apply(&opened(0)).is_err());
        assert!(
            state
                .apply(&finished(
                    99,
                    TrialClassification::Scored {
                        passed: true,
                        authority: Authority::AiperfVerified
                    }
                ))
                .is_err()
        );
        state.apply(&started(1, false)).unwrap();
        assert!(
            state
                .apply(&finished(
                    0,
                    TrialClassification::Scored {
                        passed: true,
                        authority: Authority::AiperfVerified
                    }
                ))
                .is_err()
        );
        state
            .apply(&finished(
                1,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
            ))
            .unwrap();
        let retry = |index, cause| EvalJournalEvent::TrialRetry {
            key: key(index),
            cause: RetryCause::Infrastructure { cause },
            verify_only: true,
        };
        assert!(
            state
                .apply(&retry(99, InfrastructureCause::ContainerLost))
                .is_err()
        );
        assert!(
            state
                .apply(&retry(1, InfrastructureCause::FreezeFailed))
                .is_err()
        );
        state
            .apply(&retry(1, InfrastructureCause::ContainerLost))
            .unwrap();
        assert_eq!(state.snapshot().pending_repetitions, 1);
        assert_eq!(state.snapshot().counts.infrastructure_failed, 0);
        state.apply(&started(1, true)).unwrap();
        state
            .apply(&finished(
                1,
                TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified,
                },
            ))
            .unwrap();
        assert!(
            state
                .apply(&retry(1, InfrastructureCause::ContainerLost))
                .is_err()
        );
        state
            .apply(&EvalJournalEvent::Closed { complete: true })
            .unwrap();
        assert_eq!(state.snapshot().retry_trials, 1);
        state.apply(&opened(1)).unwrap();
        assert_eq!(state.snapshot().retry_trials, 0);
        assert_eq!(state.snapshot().counts.scored, 1);
        state.apply(&started(1, true)).unwrap();
        assert_eq!(state.snapshot().counts.scored, 0);
        assert_eq!(state.snapshot().active_trials, 1);
    }

    #[test]
    fn progress_regrade_keeps_prior_not_run_and_refuses_prior_generation_retry() {
        let mut other = key(0).repetition;
        other.task_id = "never-started".into();
        let mut state = ProgressState::new(&[key(0).repetition, other]);
        state.apply(&opened(0)).unwrap();
        state.apply(&started(0, false)).unwrap();
        state
            .apply(&finished(
                0,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
            ))
            .unwrap();
        state
            .apply(&EvalJournalEvent::ProfileAborted {
                endpoint_profile_id: "p".into(),
                class: ProviderFailureClass::Auth,
            })
            .unwrap();
        state
            .apply(&EvalJournalEvent::Closed { complete: false })
            .unwrap();
        state.apply(&opened(1)).unwrap();
        assert_eq!(state.snapshot().counts.not_run, 1);
        assert_eq!(state.snapshot().pending_repetitions, 0);
        assert!(
            state
                .apply(&EvalJournalEvent::TrialRetry {
                    key: key(0),
                    cause: RetryCause::Infrastructure {
                        cause: InfrastructureCause::ContainerLost
                    },
                    verify_only: true
                })
                .is_err()
        );
        assert_eq!(state.snapshot().counts.infrastructure_failed, 1);
        assert_eq!(state.snapshot().retry_trials, 0);
        state.apply(&started(0, true)).unwrap();
        assert_eq!(state.snapshot().active_trials, 1);
        assert_eq!(state.snapshot().counts.not_run, 1);
        state
            .apply(&finished(
                0,
                TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified,
                },
            ))
            .unwrap();
        state
            .apply(&EvalJournalEvent::Closed { complete: false })
            .unwrap();
        assert_eq!(state.snapshot().counts.not_run, 1);
    }

    /// The aggregate is folded in one trial at a time by `apply`; it must equal
    /// a full recompute after every event, including the events that
    /// reclassify trials they never named.
    #[test]
    fn progress_aggregate_matches_a_full_recompute_after_every_event() {
        let plan = |profile: &str, task: &str| RepetitionKey {
            endpoint_profile_id: profile.into(),
            task_id: task.into(),
            repetition_index: 0,
        };
        let trials = [plan("p", "a"), plan("p", "b"), plan("q", "a")];
        let tk = |index: usize, trial_index: u32| TrialKey {
            repetition: trials[index].clone(),
            trial_index,
        };
        let finished = |index: usize, trial_index: u32, classification: TrialClassification| {
            EvalJournalEvent::TrialFinished {
                key: tk(index, trial_index),
                classification,
                reward: None,
                record: crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/a/verification.json",
                )
                .unwrap(),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: true,
                session_retire_errors: 0,
            }
        };
        let scored = |passed: bool| TrialClassification::Scored {
            passed,
            authority: Authority::AiperfVerified,
        };
        let events = [
            opened(0),
            EvalJournalEvent::TrialStarted {
                key: tk(0, 0),
                verify_only: false,
            },
            finished(0, 0, scored(true)),
            EvalJournalEvent::TrialStarted {
                key: tk(1, 0),
                verify_only: false,
            },
            finished(
                1,
                0,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
            ),
            EvalJournalEvent::TrialRetry {
                key: tk(1, 0),
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only: true,
            },
            // A verify-only retry reuses the interrupted trial's own key.
            EvalJournalEvent::TrialStarted {
                key: tk(1, 0),
                verify_only: true,
            },
            finished(1, 0, scored(false)),
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id: "q".into(),
                class: ProviderFailureClass::Auth,
            },
            EvalJournalEvent::Closed { complete: false },
            opened(1),
            EvalJournalEvent::TrialStarted {
                key: tk(0, 1),
                verify_only: false,
            },
            finished(0, 1, scored(true)),
            EvalJournalEvent::Closed { complete: true },
        ];
        let mut state = ProgressState::new(&trials);
        assert_aggregate_is_exact(&mut state);
        for event in &events {
            state.apply(event).unwrap();
            assert_aggregate_is_exact(&mut state);
        }
    }

    #[test]
    fn progress_re_arms_a_served_profiles_abort_only_after_the_auth_streak() {
        let trials: Vec<RepetitionKey> = (0..4)
            .map(|n| RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: format!("t{n}"),
                repetition_index: 0,
            })
            .collect();
        let start = |task: usize| EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: trials[task].clone(),
                trial_index: 0,
            },
            verify_only: false,
        };
        let finish = |task: usize, stop: Option<AgentStopReason>| {
            let classification = match stop {
                Some(AgentStopReason::ProviderFailed { .. }) => TrialClassification::Excluded {
                    reason:
                        crate::model::report::classification::ExclusionReason::InvalidMeasurement,
                },
                _ => TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified,
                },
            };
            EvalJournalEvent::TrialFinished {
                key: TrialKey {
                    repetition: trials[task].clone(),
                    trial_index: 0,
                },
                classification,
                reward: None,
                record: crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/t/verification.json",
                )
                .unwrap(),
                trajectory_sha256: None,
                stop,
                frozen_patch: false,
                session_retire_errors: 0,
            }
        };
        let auth = Some(AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth,
        });
        let abort = EvalJournalEvent::ProfileAborted {
            endpoint_profile_id: "p".into(),
            class: ProviderFailureClass::Auth,
        };
        let mut state = ProgressState::new(&trials);
        state.apply(&opened(0)).unwrap();
        // The profile serves, then fails on auth below the streak threshold:
        // the abort stays refused (a served profile's first failures do not
        // re-arm it).
        state.apply(&start(0)).unwrap();
        state
            .apply(&finish(0, Some(AgentStopReason::Submitted)))
            .unwrap();
        for task in 1..3 {
            state.apply(&start(task)).unwrap();
            state.apply(&finish(task, auth)).unwrap();
            assert!(
                state.apply(&abort).is_err(),
                "streak {task} is below the re-arm threshold"
            );
        }
        // The third consecutive auth-class terminal re-arms the abort.
        state.apply(&start(3)).unwrap();
        state.apply(&finish(3, auth)).unwrap();
        state.apply(&abort).unwrap();
        assert!(state.apply(&abort).is_err(), "never aborted twice");
    }

    #[test]
    fn progress_aborted_full_retry_keeps_the_latest_authoritative_finish() {
        let mut state = ProgressState::new(&[key(0).repetition]);
        state.apply(&opened(0)).unwrap();
        state.apply(&started(0, false)).unwrap();
        state
            .apply(&finished(
                0,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
            ))
            .unwrap();
        state
            .apply(&EvalJournalEvent::TrialRetry {
                key: key(0),
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only: false,
            })
            .unwrap();
        assert_eq!(state.snapshot().pending_repetitions, 1);
        let abort = EvalJournalEvent::ProfileAborted {
            endpoint_profile_id: "p".into(),
            class: ProviderFailureClass::Auth,
        };
        state.apply(&abort).unwrap();
        assert!(state.apply(&abort).is_err());
        assert_eq!(state.snapshot().counts.infrastructure_failed, 1);
        assert_eq!(state.snapshot().pending_repetitions, 0);
        state
            .apply(&EvalJournalEvent::Closed { complete: false })
            .unwrap();
        assert_eq!(state.snapshot().counts.infrastructure_failed, 1);
        assert_eq!(state.snapshot().counts.not_run, 0);
    }

    #[test]
    fn progress_pending_retry_start_must_match_the_journaled_mode() {
        for verify_only in [false, true] {
            let mut state = ProgressState::new(&[key(0).repetition]);
            state.apply(&opened(0)).unwrap();
            state.apply(&started(0, false)).unwrap();
            state
                .apply(&finished(
                    0,
                    TrialClassification::InfrastructureFailed {
                        cause: InfrastructureCause::ContainerLost,
                        trials: 1,
                    },
                ))
                .unwrap();
            state
                .apply(&EvalJournalEvent::TrialRetry {
                    key: key(0),
                    cause: RetryCause::Infrastructure {
                        cause: InfrastructureCause::ContainerLost,
                    },
                    verify_only,
                })
                .unwrap();
            let wrong_index = u32::from(verify_only);
            assert!(state.apply(&started(wrong_index, !verify_only)).is_err());
            assert_eq!(state.snapshot().pending_repetitions, 1);
            state
                .apply(&started(u32::from(!verify_only), verify_only))
                .unwrap();
            assert_eq!(state.snapshot().active_trials, 1);
            assert_eq!(state.snapshot().pending_repetitions, 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn progress_fifo_paths_refuse_before_blocking_on_a_writer() {
        use std::sync::mpsc;
        use std::time::Duration;
        for kind in ["helper", "journal", "plan"] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join(if kind == "plan" {
                "plan.json"
            } else {
                "journal.jsonl"
            });
            assert!(
                std::process::Command::new("mkfifo")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
            let dir = root.path().to_owned();
            let (send, receive) = mpsc::channel();
            std::thread::spawn(move || {
                let refused = match kind {
                    "helper" => aiperf_core::fsio::artifact_file::open_no_follow(&path).is_err(),
                    "plan" => read_status(&dir).is_err(),
                    _ => read_generation(
                        &path,
                        &"d".repeat(64),
                        0,
                        &mut ProgressState::new(&[key(0).repetition]),
                        &mut |_, _| {},
                    )
                    .is_err(),
                };
                let _ = send.send(refused);
            });
            assert!(
                receive
                    .recv_timeout(Duration::from_secs(5))
                    .expect("FIFO open blocked before the regular-file refusal"),
                "{kind}"
            );
        }
    }

    #[test]
    fn progress_status_refusal_matrix_is_bounded_and_no_follow() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let events = [opened(0), started(0, false)];
        let read = || {
            read_generation(
                &path,
                &"d".repeat(64),
                0,
                &mut ProgressState::new(&[key(0).repetition]),
                &mut |_, _| {},
            )
        };
        write_records(&path, &events);
        assert_eq!(read().unwrap(), (1, false));
        let valid = std::fs::read_to_string(&path).unwrap();
        for bad in [
            valid.replace("\"seq\":1", "\"seq\":2"),
            valid.replace(JOURNAL_SCHEMA, "wrong-schema"),
            valid.replace("\"generation\":0", "\"generation\":1"),
            valid.replace(&"d".repeat(64), &"a".repeat(64)),
            valid.lines().skip(1).collect::<Vec<_>>().join("\n") + "\n",
            format!(
                "{valid}{}\n",
                serde_json::to_string(&EvalJournalRecord {
                    seq: 2,
                    at_ns: 0,
                    event: opened(0)
                })
                .unwrap()
            ),
            format!(
                "{valid}{}\n",
                serde_json::to_string(&EvalJournalRecord {
                    seq: 2,
                    at_ns: 0,
                    event: finished(
                        99,
                        TrialClassification::Excluded {
                            reason:
                                crate::model::report::classification::ExclusionReason::Cancelled
                        }
                    )
                })
                .unwrap()
            ),
            "x".repeat(64 * 1024 + 2),
        ] {
            std::fs::write(&path, bad).unwrap();
            assert!(read().is_err());
        }
        let file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.set_len((1 << 30) + 1).unwrap();
        assert!(
            read().is_err(),
            "size bound uses opened-file metadata before allocation"
        );
        drop(file);
        #[cfg(unix)]
        {
            let link = root.path().join("link.jsonl");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(
                read_generation(
                    &link,
                    &"d".repeat(64),
                    0,
                    &mut ProgressState::new(&[key(0).repetition]),
                    &mut |_, _| {},
                )
                .is_err()
            );
        }
    }

    /// The custody-relative generation listing ([`journal_generations_beneath`]):
    /// the descriptor-relative counterpart of the path listing's contract.
    #[cfg(unix)]
    mod custody_listing {
        use super::*;

        fn custody_of(dir: &std::path::Path) -> std::fs::File {
            aiperf_core::fsio::artifact_file::open_directory_no_follow(dir)
                .expect("open the directory custody")
        }

        fn touch(dir: &std::path::Path, name: &str) {
            std::fs::write(dir.join(name), b"").expect("write the fixture entry");
        }

        #[test]
        fn lists_contiguous_canonical_generations_and_ignores_strays() {
            let root = tempfile::tempdir().unwrap();
            touch(root.path(), "journal.jsonl");
            touch(root.path(), "journal.1.jsonl");
            touch(root.path(), "journal.2.jsonl");
            // Stray entries — including journal-prefixed non-generations —
            // never enter the listing, exactly as the path reader ignores them.
            touch(root.path(), "notes.txt");
            touch(root.path(), "journal.notes.jsonl");
            touch(root.path(), "journal.jsonl.bak");
            assert_eq!(
                journal_generations_beneath(&custody_of(root.path())).unwrap(),
                vec![0, 1, 2]
            );
        }

        #[test]
        fn a_gap_in_the_canonical_sequence_is_a_typed_refusal() {
            let root = tempfile::tempdir().unwrap();
            touch(root.path(), "journal.jsonl");
            // Generation 1 missing while generation 2 is retained: refuse —
            // never silently truncate to the closed prefix.
            touch(root.path(), "journal.2.jsonl");
            assert!(journal_generations_beneath(&custody_of(root.path())).is_err());
            assert!(crate::runs::scheduler::journal_paths(root.path()).is_err());
        }

        #[test]
        fn a_noncanonical_generation_name_is_a_typed_refusal() {
            for name in ["journal.0.jsonl", "journal.01.jsonl", "journal.+1.jsonl"] {
                let root = tempfile::tempdir().unwrap();
                touch(root.path(), "journal.jsonl");
                touch(root.path(), name);
                assert!(
                    journal_generations_beneath(&custody_of(root.path())).is_err(),
                    "{name} is not a canonical generation name"
                );
            }
        }

        #[test]
        fn a_missing_journal_is_a_typed_refusal() {
            let root = tempfile::tempdir().unwrap();
            touch(root.path(), "notes.txt");
            assert!(journal_generations_beneath(&custody_of(root.path())).is_err());
            // Generation 1 alone is a gap at 0, not a journal.
            touch(root.path(), "journal.1.jsonl");
            assert!(journal_generations_beneath(&custody_of(root.path())).is_err());
        }

        #[test]
        fn a_second_listing_through_the_same_custody_reenumerates() {
            // The duplicate descriptor shares the custody hold's open file
            // description — and its directory read offset: the first
            // enumeration leaves it at end-of-directory, so without the
            // rewind a second listing through the same custody reads empty
            // (the follow loop's second poll would refuse the journal as
            // missing).
            let root = tempfile::tempdir().unwrap();
            touch(root.path(), "journal.jsonl");
            touch(root.path(), "journal.1.jsonl");
            let custody = custody_of(root.path());
            assert_eq!(journal_generations_beneath(&custody).unwrap(), vec![0, 1]);
            assert_eq!(
                journal_generations_beneath(&custody).unwrap(),
                vec![0, 1],
                "the second listing through the same custody reenumerates from the start"
            );
        }
    }

    /// `eval status` must name the artifact that failed. Every plan-side
    /// failure — a wrong `DIR` argument, an empty directory, a plain file, a
    /// plan of an unsupported schema — must not reach the operator as "invalid
    /// eval run status journal (identity, ordering or state mismatch)", which
    /// points at a journal that is not the cause and is not even present.
    ///
    /// The projection also keeps each safe plan fault's own text, so a corrupt
    /// document, a single-trial plan and a plan the reader cannot open stay
    /// distinguishable instead of collapsing into one disjunction.
    #[test]
    fn a_plan_failure_is_not_reported_as_a_journal_fault() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("no-such-run");
        let empty = root.path().join("empty-run");
        std::fs::create_dir(&empty).unwrap();
        let plain_file = root.path().join("a-file");
        std::fs::write(&plain_file, b"not a run\n").unwrap();
        let wrong_schema = root.path().join("wrong-schema");
        std::fs::create_dir(&wrong_schema).unwrap();
        std::fs::write(
            wrong_schema.join("plan.json"),
            br#"{"schema": "aiperf.eval/99"}"#,
        )
        .unwrap();
        // A routed plan whose body was truncated (an interrupted write or a
        // partial copy): the routing header is fine, the document is not.
        let corrupt = root.path().join("corrupt-plan");
        std::fs::create_dir(&corrupt).unwrap();
        std::fs::write(
            corrupt.join("plan.json"),
            br#"{"schema": "aiperf.eval/1", "kind": "scheduled""#,
        )
        .unwrap();
        // A valid single-trial plan: this file reads fine, it is simply not a
        // scheduled suite plan, and "missing" is false for it.
        let single_trial = root.path().join("single-trial");
        std::fs::create_dir(&single_trial).unwrap();
        std::fs::write(
            single_trial.join("plan.json"),
            br#"{"schema": "aiperf.eval/1"}"#,
        )
        .unwrap();
        for dir in [
            &missing,
            &empty,
            &plain_file,
            &wrong_schema,
            &corrupt,
            &single_trial,
        ] {
            for message in [
                read_status(dir)
                    .expect_err("a plan failure is a refused status")
                    .to_string(),
                read_report_snapshot(dir)
                    .err()
                    .expect("a plan failure is a refused snapshot")
                    .to_string(),
            ] {
                assert!(
                    message.contains("plan.json"),
                    "the diagnostic must name the plan for {}: {message}",
                    dir.display()
                );
                assert!(
                    !message.contains("journal"),
                    "a plan failure is not a journal fault ({}): {message}",
                    dir.display()
                );
            }
        }
        // An unsupported schema keeps the classifier's diagnostic: it names the
        // bounded, debug-escaped routing tags and no payload, so the operator
        // learns which schema was found instead of a three-way disjunction.
        let message = read_status(&wrong_schema).unwrap_err().to_string();
        assert!(
            message.contains("aiperf.eval/99"),
            "the status refusal must name the schema it found: {message}"
        );
        // The remaining safe faults each keep their own cause: the reader's I/O
        // error (with the file it tried), the fixed strict-decode sentence, and
        // the "not a scheduled suite plan" sentence. None of them may fall back
        // to the disjunction, whose "missing" is false for all three.
        let missing_message = read_status(&missing).unwrap_err().to_string();
        assert!(
            missing_message.contains("plan.json")
                && !missing_message.contains("missing, unreadable"),
            "a plan the reader cannot open must name its I/O failure: {missing_message}"
        );
        let corrupt_message = read_status(&corrupt).unwrap_err().to_string();
        assert!(
            corrupt_message.contains("does not parse as JSON")
                && !corrupt_message.contains("missing, unreadable"),
            "a corrupt routed plan must name the decode failure: {corrupt_message}"
        );
        let single_trial_message = read_status(&single_trial).unwrap_err().to_string();
        assert!(
            single_trial_message.contains("only scheduled suite runs are supported")
                && !single_trial_message.contains("missing, unreadable"),
            "a single-trial plan must say it is not a suite plan: {single_trial_message}"
        );
        // The retained-custody reader behind `eval view` shares the rule: it
        // reads the plan through its own descriptor-relative open, and that
        // path must name the plan too.
        #[cfg(unix)]
        for dir in [&empty, &wrong_schema, &corrupt, &single_trial] {
            let directory = std::fs::File::open(dir).unwrap();
            let message = read_report_snapshot_beneath(&directory)
                .err()
                .expect("a plan failure is a refused retained snapshot")
                .to_string();
            assert!(
                message.contains("plan.json") && !message.contains("journal"),
                "the retained reader must name the plan for {}: {message}",
                dir.display()
            );
            assert!(
                !message.contains("missing, unreadable"),
                "the retained reader must keep the safe cause for {}: {message}",
                dir.display()
            );
        }
        #[cfg(unix)]
        {
            let directory = std::fs::File::open(&wrong_schema).unwrap();
            let message = read_report_snapshot_beneath(&directory)
                .err()
                .expect("a plan failure is a refused retained snapshot")
                .to_string();
            assert!(
                message.contains("aiperf.eval/99"),
                "the retained reader must name the schema it found: {message}"
            );
        }
    }
}
