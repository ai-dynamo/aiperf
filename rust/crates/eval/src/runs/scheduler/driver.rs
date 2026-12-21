// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite scheduler's admission loop and its journal replay.
//!
//! One thread admits. Per admitted execution it takes, in order: the
//! [`AdmissionBreaker`] (paused admission waits; it never refuses a live
//! trial's continuation), an idle worker, the capacity ledger's trial
//! slot, CPU and memory, and — for a full execution — the profile's model
//! permit. The model permit returns when the worker reports the end of the
//! Agent stage; the rest when the execution finishes. Every decision that
//! changes the run's outcome is journaled (fsynced) before it is acted on,
//! and every decision is a pure function of the journal, so resume replays
//! the journal and continues exactly where the crashed run stopped.
//!
//! An execution whose exact resource cleanup failed keeps its capacity
//! charged while unrelated work proceeds. Work still queued behind such
//! stranded capacity fails the pass (never a silent oversubscription); a
//! drained queue instead returns `DriveOutcome::CleanupPending` and leaves
//! the close decision to the caller's run-scope custody reconciliation.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use crate::model::report::classification::{ExclusionReason, TrialClassification};
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_workloads::agent::admission::{AdmissionBreaker, AdmissionVerdict, VerificationToken};

use super::EvalRunError;
use super::capacity::{ResourceCapacityLedger, ResourceLimits, TrialResources};
use super::profile_abort::{PROFILE_ABORT_STREAK, profile_abort_class};
use super::progress::ObservedJournal;
use super::trial_worker::read_trial_document;
use super::worker::{TrialMode, TrialReport, TrialWork, WorkerEvent, WorkerPool};
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::policy::VerifyMode;
use crate::model::wire::retry::RetryCause;
use crate::model::wire::step::identity::{StepClosure, StepClosureRecord, StepKey, StepSealRecord};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::EvalJournalRecord;

/// Test-only crash injection: the scheduler stops as a crashed process
/// would, leaving the run directory as it is.
#[derive(Clone, Debug, Default)]
pub struct EvalRunHooks {
    /// Disable only the actual final program verifier (source control).
    #[cfg(test)]
    pub(crate) disable_final_program_verification: Option<TrialKey>,
    /// Fire the original worker latch after genuine final Agent close/publication.
    #[cfg(test)]
    pub(crate) cancel_final_program_publication: Option<TrialKey>,
    /// Test-only failure of actual native provider public publication.
    #[cfg(test)]
    pub(crate) fail_provider_publication: Option<TrialKey>,
    /// Test-only failure of the independent native settlement observation.
    #[cfg(test)]
    pub(crate) fail_provider_observation: Option<TrialKey>,
    /// Stop right after the journal record with this sequence number is
    /// appended.
    pub crash_after_record: Option<u64>,
    /// Stop when this trial's report arrives, before its
    /// `TrialFinished` is journaled (its records are already on disk).
    pub crash_before_finished: Option<TrialKey>,
    /// Fail this trial's `records.jsonl` write after its first row, as a
    /// full filesystem would.
    pub fail_records_write: Option<TrialKey>,
    /// Fail this trial's `raw.jsonl` publish after its first row, as a full
    /// filesystem would. The raw-capture lane sits off the request route, so
    /// unlike [`Self::fail_records_write`] the trial keeps its score and its
    /// `client_capture` label says `partial(write_failed)`.
    pub fail_raw_write: Option<TrialKey>,
    /// Fail the directory sync after raw.jsonl was published; its complete
    /// bytes remain with a digest and `partial(directory_sync_failed)`.
    pub fail_raw_directory_sync: Option<TrialKey>,
    /// Fail optional playback after its ledger was written, before the manifest.
    pub fail_playback_write: Option<TrialKey>,
    /// Fail optional playback directory sync after all selected bytes were written.
    pub fail_playback_directory_sync: Option<TrialKey>,
    /// Fail this trial's verification-generation record write, as a full
    /// filesystem would, after the trial document is durable.
    pub fail_verification_write: Option<TrialKey>,
    /// Swap the trial label while publication retains original held custody.
    pub swap_trial_pathname: Option<TrialKey>,
}

/// One trial's replayed state.
#[derive(Clone, Debug, Default)]
pub(crate) struct RepetitionScheduleState {
    /// Finished executions in this generation (the retry budget's count).
    pub(crate) finished_executions: u32,
    /// The execution started and not yet finished (at a crash).
    pub(crate) in_flight: Option<TrialKey>,
    /// Whether the in-flight execution runs Verify only.
    pub(crate) in_flight_verify_only: bool,
    /// The latest `TrialFinished` in this generation.
    pub(crate) last_finished: Option<FinishedExecution>,
    /// A journaled retry not yet started.
    pub(crate) pending: Option<TrialWork>,
    /// The highest trial index started (any generation).
    pub(crate) max_trial_index: Option<u32>,
}

/// One replayed `TrialFinished`.
#[derive(Clone, Debug, PartialEq)]
pub struct FinishedExecution {
    /// The trial whose execution finished.
    pub key: TrialKey,
    pub(crate) classification: TrialClassification,
    pub(crate) stop: Option<AgentStopReason>,
    pub(crate) frozen_patch: bool,
    /// Whether this finished execution ran Verify only (a verify-only retry,
    /// a resumed frozen trial, or a regrade rerun).
    pub(crate) verify_only: bool,
    /// This execution is itself a verify-only container loss whose
    /// immediately preceding finish (same trial, same generation) was also
    /// one: the container loss is then systematic — a re-provisioned image
    /// that no longer matches the trial's pinned id fails every
    /// re-verification the same way — not a transient verifier fault.
    pub(crate) follows_verify_only_container_loss: bool,
}

/// One trial's replayed authored-step state: seals and closures by
/// authored ordinal. A seal proves the step's original freeze only; a
/// closure proves its verification settled.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReplaySteps {
    /// Sealed steps by ordinal.
    pub(crate) sealed: BTreeMap<u32, StepSealRecord>,
    /// Actual session publications, independent of successful freeze or grading.
    pub(crate) sessions: BTreeMap<u32, crate::model::wire::trial::identity::RunRelativePath>,
    /// Closed steps by ordinal (latest pass wins; the journal retains all).
    pub(crate) closed: BTreeMap<u32, StepClosureRecord>,
    /// Original full-program closures, never replaced by later verification passes.
    pub(crate) original_closed: BTreeMap<u32, StepClosureRecord>,
    /// Failed closure ordinals, maintained with the latest closure map.
    failed_closures: BTreeSet<u32>,
    /// The highest verification generation a step's journaled record used.
    pub(crate) max_step_generation: Option<u32>,
    /// Ordinals closed successfully in the CURRENT journal generation (the
    /// original run's pass, or one regrade pass). A new generation's
    /// `Opened` resets it: completion is pass-scoped, so a partial regrade
    /// never inherits an earlier pass's closures. Crash recovery inside one
    /// generation legitimately extends the same pass.
    pub(crate) pass_covered: BTreeSet<u32>,
    /// The journaled lineage violated order or identity (an out-of-order,
    /// duplicated or conflicting seal, or a closure skipping the authored
    /// order): no recovery admission may rely on it.
    pub(crate) poisoned: bool,
}

/// One interrupted multi-step trial's recovery admission, decided from the
/// owning journal's proof — never from a persisted runtime DTO.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepRecovery {
    /// Every required step closed: verify-only boundaries only; no agent
    /// effects follow.
    VerifyOnlyComplete,
    /// The current pass has not successfully closed this original seal.
    /// Independent verification still requires authenticated original inputs.
    /// A seal never recreates Shared live state; explicit artifact replay is
    /// a separately labelled, non-equivalent verification route.
    VerifyFromSeal {
        /// The first sealed-but-unverified step.
        ordinal: u32,
    },
    /// The freeze is incomplete or the journaled steps no longer match the plan: the trial fails with its typed cause and any
    /// retry is a new trial identity with explicit lineage — a journal row
    /// alone never authorizes continuation.
    FailAttempt,
}

/// The replayed journal.
#[derive(Debug, Default)]
pub(crate) struct Replay {
    pub(crate) trials: BTreeMap<RepetitionKey, RepetitionScheduleState>,
    /// Verify-only executions started per trial (all generations): the
    /// next verification generation is this count plus one, raised past any
    /// generation a journaled authored-step verification already used.
    pub(crate) verify_starts: BTreeMap<TrialKey, u32>,
    /// Per-trial authored-step state replayed from seal/closure events.
    pub(crate) steps: BTreeMap<TrialKey, ReplaySteps>,
    /// Aborted profiles across every absorbed generation: a profile carries
    /// at most one `ProfileAborted` in the whole journal (the progress
    /// validator keeps its abort set across generations and refuses a
    /// repeat), so a regrade absorbs the earlier generations' aborts and
    /// never journals a second one.
    pub(crate) aborted: BTreeMap<String, ProviderFailureClass>,
    pub(crate) served: BTreeSet<String>,
    /// Consecutive auth-class terminal failures per profile, absorbed across
    /// generations like the progress validator's: a uniform streak of
    /// [`PROFILE_ABORT_STREAK`] re-arms a served profile's abort (mid-suite
    /// credential or model-name expiry). Verify-only reruns carry the
    /// original agent stop, so a regrade's terminals continue the streak
    /// rather than restarting it.
    pub(crate) auth_streaks: BTreeMap<String, u32>,
    pub(crate) closed: Option<bool>,
    /// The current journal generation's plan digest (from its `Opened`):
    /// the live publication gate admits step records only for this plan.
    pub(crate) plan_digest: Option<String>,
}

impl Replay {
    /// Replays the trial indices and verification generations of earlier
    /// generations (a regrade numbers its work after them), plus the abort
    /// decision inputs — served marks, auth streaks and the aborts
    /// themselves — so the scheduler's abort rule is the same pure function
    /// of the whole journal that progress validation enforces: at most one
    /// `ProfileAborted` per profile across all generations.
    pub(crate) fn absorb_history(&mut self, records: &[EvalJournalRecord]) {
        for record in records {
            match &record.event {
                EvalJournalEvent::Opened { plan_digest, .. } => {
                    // A new journal generation is a new verification pass:
                    // step completion is pass-scoped, so prior closures stay
                    // history and never blend into the new pass's coverage.
                    for steps in self.steps.values_mut() {
                        steps.pass_covered.clear();
                    }
                    self.plan_digest = Some(plan_digest.clone());
                }
                EvalJournalEvent::TrialStarted { key, verify_only } => {
                    self.note_started(key, *verify_only);
                }
                EvalJournalEvent::TrialFinished {
                    key, stop, record, ..
                } => {
                    if let Some(generation) = canonical_verify_generation(key, record) {
                        let steps = self.steps.entry(key.clone()).or_default();
                        steps.max_step_generation = Some(
                            steps
                                .max_step_generation
                                .map_or(generation, |held| held.max(generation)),
                        );
                    }
                    self.note_terminal(key, *stop);
                }
                EvalJournalEvent::ProfileAborted {
                    endpoint_profile_id,
                    class,
                } => {
                    self.aborted.insert(endpoint_profile_id.clone(), *class);
                }
                EvalJournalEvent::StepAgentRecorded { .. }
                | EvalJournalEvent::StepSealed { .. }
                | EvalJournalEvent::StepClosed { .. } => {
                    self.note_step_event(&record.event);
                }
                _ => {}
            }
        }
    }

    /// Replays one generation's records as the current generation.
    pub(crate) fn apply(&mut self, records: &[EvalJournalRecord]) {
        for record in records {
            match &record.event {
                EvalJournalEvent::Opened { plan_digest, .. } => {
                    for steps in self.steps.values_mut() {
                        steps.pass_covered.clear();
                    }
                    self.plan_digest = Some(plan_digest.clone());
                }
                EvalJournalEvent::TrialStarted { key, verify_only } => {
                    self.note_started(key, *verify_only);
                    let trial = self.trials.entry(key.repetition.clone()).or_default();
                    trial.in_flight = Some(key.clone());
                    trial.in_flight_verify_only = *verify_only;
                    trial.pending = None;
                }
                EvalJournalEvent::TrialFinished {
                    key,
                    classification,
                    stop,
                    frozen_patch,
                    record,
                    ..
                } => {
                    // The trial's own verification record shares the
                    // per-trial generation axis: a multi-step trial's
                    // terminal record (one past its last step's generation)
                    // must never collide with a later verify-only pass.
                    if let Some(generation) = canonical_verify_generation(key, record) {
                        let steps = self.steps.entry(key.clone()).or_default();
                        steps.max_step_generation = Some(
                            steps
                                .max_step_generation
                                .map_or(generation, |held| held.max(generation)),
                        );
                    }
                    self.note_terminal(key, *stop);
                    let trial = self.trials.entry(key.repetition.clone()).or_default();
                    trial.in_flight = None;
                    let verify_only = std::mem::take(&mut trial.in_flight_verify_only);
                    let is_container_loss = matches!(
                        classification,
                        TrialClassification::InfrastructureFailed {
                            cause: InfrastructureCause::ContainerLost,
                            ..
                        }
                    );
                    let follows_verify_only_container_loss = verify_only
                        && is_container_loss
                        && trial.last_finished.as_ref().is_some_and(|previous| {
                            previous.verify_only
                                && matches!(
                                    previous.classification,
                                    TrialClassification::InfrastructureFailed {
                                        cause: InfrastructureCause::ContainerLost,
                                        ..
                                    }
                                )
                        });
                    trial.finished_executions = trial.finished_executions.saturating_add(1);
                    trial.last_finished = Some(FinishedExecution {
                        key: key.clone(),
                        classification: *classification,
                        stop: *stop,
                        frozen_patch: *frozen_patch,
                        verify_only,
                        follows_verify_only_container_loss,
                    });
                }
                EvalJournalEvent::TrialRetry {
                    key, verify_only, ..
                } => {
                    let work = self.retry_work(key, *verify_only);
                    if let Some(trial) = self.trials.get_mut(&key.repetition) {
                        trial.pending = work;
                    }
                }
                EvalJournalEvent::ProfileAborted {
                    endpoint_profile_id,
                    class,
                } => {
                    self.aborted.insert(endpoint_profile_id.clone(), *class);
                }
                EvalJournalEvent::AgentStageSealed { .. } => {
                    // Constituent evidence is never another trial terminal or
                    // admission to resume live state from descriptive records.
                }
                EvalJournalEvent::StepAgentRecorded { .. }
                | EvalJournalEvent::StepSealed { .. }
                | EvalJournalEvent::StepClosed { .. } => {
                    self.note_step_event(&record.event);
                }
                EvalJournalEvent::Closed { complete } => self.closed = Some(*complete),
            }
        }
    }

    fn note_started(&mut self, key: &TrialKey, verify_only: bool) {
        let trial = self.trials.entry(key.repetition.clone()).or_default();
        trial.max_trial_index = Some(
            trial
                .max_trial_index
                .map_or(key.trial_index, |index| index.max(key.trial_index)),
        );
        if verify_only {
            *self.verify_starts.entry(key.clone()).or_default() += 1;
        }
    }

    fn note_served(&mut self, key: &TrialKey, stop: Option<AgentStopReason>) {
        if stop.is_some_and(|stop| !matches!(stop, AgentStopReason::ProviderFailed { .. })) {
            self.served
                .insert(key.repetition.endpoint_profile_id.clone());
        }
    }

    /// Notes one finished execution's provider evidence: the profile's
    /// served mark and its consecutive auth-class terminal streak. Both
    /// [`Self::apply`] and [`Self::absorb_history`] route through here so the
    /// abort decision reads the whole journal exactly as the progress
    /// validator does.
    fn note_terminal(&mut self, key: &TrialKey, stop: Option<AgentStopReason>) {
        self.note_served(key, stop);
        let streak = self
            .auth_streaks
            .entry(key.repetition.endpoint_profile_id.clone())
            .or_insert(0);
        if profile_abort_class(stop).is_some() {
            *streak = streak.saturating_add(1);
        } else {
            *streak = 0;
        }
    }

    /// The work a journaled retry of `key` names.
    fn retry_work(&self, key: &TrialKey, verify_only: bool) -> Option<TrialWork> {
        if verify_only {
            // Exhausted generation numbering refuses the retry (fail-closed).
            let verify_generation = self.next_verify_generation(key)?;
            return Some(TrialWork {
                key: key.clone(),
                mode: TrialMode::VerifyOnly { verify_generation },
            });
        }
        let next = self
            .trials
            .get(&key.repetition)
            .and_then(|trial| trial.max_trial_index)
            .unwrap_or(key.trial_index)
            .checked_add(1)?;
        Some(TrialWork {
            key: TrialKey {
                repetition: key.repetition.clone(),
                trial_index: next,
            },
            mode: TrialMode::Full,
        })
    }
}

impl ReplaySteps {
    /// Whether any journaled closure stopped the sequence with a typed
    /// failure (superseded by a fresh-generation re-closure when the
    /// verify-only retry legitimately recovers the step).
    fn has_failed_closure(&self) -> bool {
        !self.failed_closures.is_empty()
    }

    /// Whether one more seal is legal against the replayed lineage: seals
    /// arrive in authored order, once each, and never after the lineage was
    /// poisoned or a step's closure failed (a failed step stops the program;
    /// later seals are not its continuation).
    fn admits_seal(&self, seal: &StepSealRecord) -> bool {
        !self.poisoned
            && seal.step.ordinal as usize == self.sealed.len()
            && seal.step.ordinal as usize == self.pass_covered.len()
            && !self.has_failed_closure()
    }

    /// Whether one closure is legal against the replayed lineage: only
    /// against its own already-journaled seal (the exact step identity, not
    /// ordinal membership), either closing the next authored step or
    /// re-verifying an already-closed one, and always with a strictly fresh
    /// verification generation under the step's own trial directory — a
    /// reused or regressed generation launders nothing.
    fn admits_closure(&self, closure: &StepClosureRecord) -> bool {
        let ordinal = closure.step.ordinal;
        let generation = step_record_generation(&closure.step, &closure.record);
        let first_time = !self.closed.contains_key(&ordinal);
        self.sealed
            .get(&ordinal)
            .is_some_and(|seal| seal.step == closure.step)
            && (self.closed.contains_key(&ordinal) || ordinal as usize == self.closed.len())
            && ordinal as usize <= self.pass_covered.len()
            && generation.is_some_and(|g| self.max_step_generation.is_none_or(|max| g > max))
            && !self.poisoned
            // A first-time closure never follows a failed one (the sequence
            // stopped); a fresh-generation re-closure of a failed step stays
            // the legitimate verify-only retry, and a new pass's re-closures
            // (regrade) are unaffected.
            && !(first_time && self.has_failed_closure())
    }

    /// Selects pass-scoped work only; actual sealed inputs still gate verification.
    pub(crate) fn recovery(
        &self,
        key: &TrialKey,
        plan_digest: &str,
        required: u32,
    ) -> StepRecovery {
        let steps = self;
        if required == 0 || steps.sealed.is_empty() {
            return StepRecovery::FailAttempt;
        }
        let foreign_plan = steps
            .sealed
            .values()
            .any(|seal| seal.step.plan_digest != plan_digest || seal.step.attempt != *key)
            || steps.closed.values().any(|closure| {
                closure.step.plan_digest != plan_digest || closure.step.attempt != *key
            });
        // Lineage integrity: no poisoned order/duplicates, every seal ordinal
        // inside the plan, and seals a dense prefix of the authored order.
        let broken_lineage = steps.poisoned
            || steps.sealed.keys().any(|ordinal| *ordinal >= required)
            || steps
                .sealed
                .keys()
                .enumerate()
                .any(|(expected, ordinal)| *ordinal != expected as u32);
        if foreign_plan || broken_lineage {
            return StepRecovery::FailAttempt;
        }
        // A failed old closure never grants continuation. Its original seal
        // remains a verify-only candidate; the consumer must independently
        // authenticate replayable inputs and actual grading authority.
        // Closures must form a dense prefix of the authored order, each over
        // its own original seal.
        for (expected, ordinal) in steps.closed.keys().enumerate() {
            if *ordinal != expected as u32 || !steps.sealed.contains_key(ordinal) {
                return StepRecovery::FailAttempt;
            }
        }
        // Completion is pass-scoped: every required step must have closed
        // successfully in the CURRENT journal generation (the original pass,
        // or one regrade pass). An earlier pass's closures are history and
        // never blend into a partial new pass's aggregate.
        if (0..required).all(|ordinal| steps.pass_covered.contains(&ordinal)) {
            return StepRecovery::VerifyOnlyComplete;
        }
        // The first sealed step the current pass has not closed recovers
        // verify-only from its original seal.
        if let Some(ordinal) = (0..required).find(|ordinal| {
            steps.sealed.contains_key(ordinal) && !steps.pass_covered.contains(ordinal)
        }) {
            return StepRecovery::VerifyFromSeal { ordinal };
        }
        // No remaining original seal can satisfy this pass. Journal metadata
        // does not authorize new Agent work or claim present live-state custody.
        StepRecovery::FailAttempt
    }
}

impl Replay {
    /// Whether the replayed lineage admits one more step seal/closure from
    /// the currently in-flight execution. The live publication seam gates
    /// its durability ack on this: an illegal event is never journaled and
    /// never acked.
    fn admits_step_event(&self, event: &EvalJournalEvent) -> bool {
        let (step, legal) = match event {
            EvalJournalEvent::StepAgentRecorded { step, record } => (
                step,
                step.session_record_path()
                    .is_ok_and(|canonical| &canonical == record)
                    && self.steps.get(&step.attempt).is_none_or(|steps| {
                        !steps.poisoned && !steps.sessions.contains_key(&step.ordinal)
                    }),
            ),
            EvalJournalEvent::StepSealed { seal } => (
                &seal.step,
                self.steps
                    .get(&seal.step.attempt)
                    .map_or(seal.step.ordinal == 0, |steps| steps.admits_seal(seal)),
            ),
            EvalJournalEvent::StepClosed { closure } => (
                &closure.step,
                self.steps
                    .get(&closure.step.attempt)
                    .is_some_and(|steps| steps.admits_closure(closure)),
            ),
            _ => return false,
        };
        // Only the in-flight execution of the current plan's generation
        // extends its lineage.
        legal
            && self.plan_digest.as_deref() == Some(step.plan_digest.as_str())
            && self
                .trials
                .get(&step.attempt.repetition)
                .is_some_and(|trial| trial.in_flight.as_ref() == Some(&step.attempt))
    }

    /// Notes one journaled step seal or closure. Both current-generation
    /// replay and absorbed history share this path, so a regrade numbers its
    /// work after every earlier step verification. Seals must arrive in
    /// authored order, once each. A closure is legal only against its own
    /// already-journaled seal, either closing the next authored step or
    /// re-verifying an already-closed one, and always with a strictly fresh
    /// verification generation — a reused or regressed generation launders
    /// nothing. Anything else poisons the lineage: a journal row alone never
    /// authorizes continuation.
    fn note_step_event(&mut self, event: &EvalJournalEvent) {
        match event {
            EvalJournalEvent::StepAgentRecorded { step, record } => {
                let steps = self.steps.entry(step.attempt.clone()).or_default();
                if step.session_record_path().is_ok_and(|path| path == *record)
                    && !steps.sessions.contains_key(&step.ordinal)
                {
                    steps.sessions.insert(step.ordinal, record.clone());
                } else {
                    steps.poisoned = true;
                }
            }
            EvalJournalEvent::StepSealed { seal } => {
                let steps = self.steps.entry(seal.step.attempt.clone()).or_default();
                if steps.admits_seal(seal) {
                    steps.sealed.insert(seal.step.ordinal, seal.clone());
                } else {
                    steps.poisoned = true;
                }
            }
            EvalJournalEvent::StepClosed { closure } => {
                let steps = self.steps.entry(closure.step.attempt.clone()).or_default();
                if !steps.admits_closure(closure) {
                    steps.poisoned = true;
                    return;
                }
                let ordinal = closure.step.ordinal;
                if let Some(generation) = step_record_generation(&closure.step, &closure.record) {
                    if generation == ordinal {
                        steps.original_closed.insert(ordinal, closure.clone());
                    }
                    steps.max_step_generation = Some(
                        steps
                            .max_step_generation
                            .map_or(generation, |held| held.max(generation)),
                    );
                }
                if matches!(closure.closure, StepClosure::Closed {}) {
                    // A successful closure covers the step in the current
                    // pass; a failed one stops the sequence and covers none.
                    steps.pass_covered.insert(ordinal);
                    steps.failed_closures.remove(&ordinal);
                } else {
                    let _ = steps.pass_covered.split_off(&ordinal);
                    steps.failed_closures.insert(ordinal);
                }
                steps.closed.insert(ordinal, closure.clone());
            }
            _ => {}
        }
    }

    /// The next verification generation for `key`: the journaled count rule,
    /// raised past every generation an authored step's verification record
    /// proves used, so a multi-step full execution's `verify-0..<s-1>` and
    /// later verify-only passes never collide. `None` when a journaled
    /// record already claims the last representable generation — exhausted
    /// numbering refuses another pass rather than wrapping.
    pub(crate) fn next_verify_generation(&self, key: &TrialKey) -> Option<u32> {
        let journal_counted = self
            .verify_starts
            .get(key)
            .copied()
            .unwrap_or(0)
            .checked_add(1)?;
        match self
            .steps
            .get(key)
            .and_then(|steps| steps.max_step_generation)
        {
            Some(generation) => generation
                .checked_add(1)
                .map(|next| journal_counted.max(next)),
            None => Some(journal_counted),
        }
    }
}

/// The verification generation one step record's path proves used,
/// delegated to the trial-scoped canonical check.
fn step_record_generation(
    step: &StepKey,
    record: &crate::model::wire::trial::identity::RunRelativePath,
) -> Option<u32> {
    canonical_verify_generation(&step.attempt, record)
}

/// The verification generation one record path proves used — only when the
/// path is the canonical `…/trial-<m>/verify-<g>/verification.json`
/// beneath the trial's own directory (named via the shared
/// generation-name kernel). A foreign trial's path, another leaf name or
/// a non-canonical generation directory proves nothing.
fn canonical_verify_generation(
    trial: &TrialKey,
    record: &crate::model::wire::trial::identity::RunRelativePath,
) -> Option<u32> {
    let parent = std::path::Path::new(record.as_str())
        .parent()?
        .file_name()?;
    let generation = crate::model::wire::verification_pass::parse_generation_directory(parent)
        .ok()
        .flatten()?;
    let expected = trial
        .directory()
        .join(&crate::model::wire::verification_pass::generation_directory_name(generation))
        .and_then(|path| path.join(super::trial_worker::VERIFICATION_RECORD))
        .ok()?;
    (record == &expected).then_some(generation)
}

/// The retry a finished execution earns, if any: infrastructure
/// failures, plus transient provider failures, while the trial's budget
/// lasts. A verifier fault on a frozen patch reruns Verify only — under
/// fresh verification; an in-place trial's container is gone, so it
/// reruns whole.
///
/// The verify-only lane is bounded against a systematic container loss. A
/// verify-only execution whose verifier phase loses the container is
/// re-verified once: a transient verifier fault (a lost verifier container)
/// is then rescued without rerunning the agent. A SECOND consecutive
/// verify-only container loss is systematic instead — under lazy images the
/// re-provisioned task image no longer matches the trial's pinned id, and
/// every re-verification refuses the same way — so it is never re-queued
/// verify-only again (that would burn the whole trial budget without the
/// agent ever rerunning). The retry, when the budget and the pass allow it,
/// reruns the trial whole (a fresh agent run re-pins the image); a
/// regrade, which allows no full retries, journals no retry and the trial's
/// terminal stands as the infrastructure failure it honestly is. The typed
/// vocabulary cannot tell an image-identity refusal from a transient loss
/// (both are `ContainerLost`, and causes are never inferred from error
/// text), so the one-repeat bound is the distinction.
pub(crate) fn retry_after(
    finished: &FinishedExecution,
    finished_executions: u32,
    max_attempts: u32,
    verify: VerifyMode,
    retained_artifacts: bool,
) -> Option<(RetryCause, bool)> {
    if finished_executions >= max_attempts {
        return None;
    }
    match finished.classification {
        TrialClassification::InfrastructureFailed { cause, .. } => Some((
            RetryCause::Infrastructure { cause },
            // A verifier-only retry is earned only by a frozen patch under
            // fresh verification, or by retained artifact inputs; otherwise
            // the trial reruns whole.
            ((finished.frozen_patch && verify == VerifyMode::Fresh) || retained_artifacts)
                && !finished.follows_verify_only_container_loss,
        )),
        TrialClassification::Excluded {
            reason: ExclusionReason::InvalidMeasurement,
        } => match finished.stop {
            Some(AgentStopReason::ProviderFailed {
                class:
                    class @ (ProviderFailureClass::Unavailable
                    | ProviderFailureClass::RateLimitExhausted
                    | ProviderFailureClass::Malformed),
            }) => Some((RetryCause::Provider { class }, false)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a crash-interrupted execution left retained artifact inputs: the
/// crash left no [`TrialReport`], so the retry decision re-reads the
/// persisted trial document (a live finish reads the worker's verdict
/// instead; see [`TrialReport::retained_artifacts`]).
fn has_retained_artifacts(
    admission: &Admission<'_>,
    replay: &Replay,
    key: &TrialKey,
) -> Result<bool, EvalRunError> {
    if let Some(policy) = admission.programs.get(&key.repetition.task_id) {
        let Some(steps) = replay.steps.get(key) else {
            return Ok(false);
        };
        if !policy.all_independent(steps) {
            return Ok(false);
        }
        let owner = admission.owner.ok_or_else(|| {
            EvalRunError::Plan(
                "original run custody is unavailable for program recovery".to_owned(),
            )
        })?;
        let trial = super::trial_worker::TrialDirectory::open_from_owner(owner, key)
            .map_err(EvalRunError::Io)?;
        return super::step_program::recovery::original_inputs_complete(&trial, policy, steps)
            .map_err(EvalRunError::Io);
    }
    let document = match read_trial_document(&admission.run_dir.join(key.directory().as_str())) {
        Ok(document) => document,
        Err(super::trial_worker::TrialWorkerError::UnsupportedTerminal(error)) => {
            return Err(error.into());
        }
        Err(_) => return Ok(false),
    };
    Ok(document.verification_authority
        == Some(crate::model::core::verification::VerificationAuthority::DeclaredArtifacts)
        && document.has_replayable_inputs(admission.verify))
}

/// Recovery policy selected from the original retained bindings, not journal labels.
#[derive(Clone, Debug)]
pub(crate) struct ProgramRecoveryPolicy {
    pub(crate) authorities: Vec<crate::model::core::verification::VerificationAuthority>,
    pub(crate) gates: Vec<Option<crate::model::wire::plan::StepMinReward>>,
    pub(crate) source: aiperf_core::digest::artifact_digest::ArtifactDigest,
}

impl ProgramRecoveryPolicy {
    pub(crate) fn from_task(
        task: &crate::execution::task::harbor::BoundHarborTask,
        verify: VerifyMode,
    ) -> Result<Option<Self>, EvalRunError> {
        let Some(imported) = task.imported() else {
            return Ok(None);
        };
        let plan = imported.package.execution_plan();
        if !plan.has_explicit_steps {
            return Ok(None);
        }
        let bindings = task
            .prepared_program()
            .map(|program| program.bindings())
            .unwrap_or_else(|| std::slice::from_ref(task));
        if bindings.len() != plan.steps().len() {
            return Err(EvalRunError::Plan(
                "program recovery requires the original complete prepared bindings".to_owned(),
            ));
        }
        Ok(Some(Self {
            gates: plan
                .steps()
                .iter()
                .map(|step| step.min_reward().cloned())
                .collect(),
            source: imported.package.source_digest(),
            authorities: bindings
                .iter()
                .map(|binding| {
                    crate::execution::task::policy::verification_authority(
                        binding.verifier.is_some(),
                        verify,
                    )
                    .map_err(EvalRunError::Plan)
                })
                .collect::<Result<_, _>>()?,
        }))
    }

    /// Selects independent candidates; held codec/source joins still precede effects.
    pub(crate) fn admits_independent(&self, seal: &StepSealRecord) -> bool {
        use crate::model::core::verification::VerificationAuthority;
        match self.authorities.get(seal.step.ordinal as usize) {
            Some(VerificationAuthority::DeclaredArtifacts) => seal.fresh_replay.is_none(),
            Some(VerificationAuthority::FrozenPatch) => seal.fresh_replay.is_some(),
            _ => false,
        }
    }

    pub(crate) fn all_independent(&self, steps: &ReplaySteps) -> bool {
        !steps.poisoned
            && !steps.sealed.is_empty()
            && steps
                .sealed
                .values()
                .all(|seal| self.admits_independent(seal))
    }
}

/// The fixed inputs of one scheduler pass.
pub(crate) struct Admission<'a> {
    pub(crate) run_dir: &'a Path,
    pub(crate) owner: Option<&'a super::RunDirLock>,
    pub(crate) order: &'a [RepetitionKey],
    pub(crate) max_attempts: u32,
    pub(crate) verify: VerifyMode,
    pub(crate) limits: ResourceLimits,
    pub(crate) resources: &'a BTreeMap<String, TrialResources>,
    pub(crate) programs: &'a BTreeMap<String, ProgramRecoveryPolicy>,
    /// Journal-mapped unresolved custody recovered before any retry decision.
    pub(crate) quarantined: &'a BTreeSet<TrialKey>,
    pub(crate) profile_permits: BTreeMap<String, usize>,
    pub(crate) breaker: &'a AdmissionBreaker,
    /// Live presentation of breaker pauses.
    pub(crate) live: Option<&'a dyn super::live::EvalRunLive>,
    pub(crate) hooks: &'a EvalRunHooks,
    /// Whether retries may rerun the agent (false for a regrade).
    pub(crate) is_full_retry_allowed: bool,
}

/// The initial work of a run or resume pass: every planned repetition's next
/// execution, by the journal's replay and the resume rule (a started
/// trial with a persisted frozen patch reruns Verify only under fresh
/// verification; anything else becomes the repetition's next trial). Retries a
/// crash left undecided are journaled here, before any admission.
pub(crate) fn initial_work(
    admission: &Admission<'_>,
    replay: &mut Replay,
    journal: &mut ObservedJournal,
) -> Result<VecDeque<TrialWork>, EvalRunError> {
    let mut queue = VecDeque::new();
    queue
        .try_reserve(admission.order.len())
        .map_err(|error| EvalRunError::Plan(format!("allocating suite work queue: {error}")))?;
    for repetition in admission.order {
        if admission
            .quarantined
            .iter()
            .any(|key| &key.repetition == repetition)
        {
            continue;
        }
        let state = replay.trials.get(repetition).cloned().unwrap_or_default();
        if let Some(key) = &state.in_flight {
            if admission.programs.contains_key(&repetition.task_id) {
                // The worker reads original seals through the owning scheduler;
                // it either verifies original inputs or publishes a typed loss.
                // It never reconstructs continuation or reruns this Agent identity.
                queue.push_back(TrialWork {
                    key: key.clone(),
                    mode: TrialMode::VerifyOnly {
                        verify_generation: replay.next_verify_generation(key).ok_or_else(|| {
                            EvalRunError::Plan(
                                "verification generation space is exhausted".to_owned(),
                            )
                        })?,
                    },
                });
                continue;
            }
            // A started trial with a persisted frozen patch resumes Verify
            // only under fresh verification.
            let has_patch =
                match read_trial_document(&admission.run_dir.join(key.directory().as_str())) {
                    Ok(document) => document.has_replayable_inputs(admission.verify),
                    Err(super::trial_worker::TrialWorkerError::UnsupportedTerminal(error)) => {
                        return Err(error.into());
                    }
                    Err(_) => false,
                };
            let work = if has_patch {
                let Some(verify_generation) = replay.next_verify_generation(key) else {
                    return Err(EvalRunError::Worker(
                        "the journaled verification generations are exhausted".to_owned(),
                    ));
                };
                TrialWork {
                    key: key.clone(),
                    mode: TrialMode::VerifyOnly { verify_generation },
                }
            } else {
                match state.max_trial_index.unwrap_or(0).checked_add(1) {
                    Some(next) => TrialWork {
                        key: TrialKey {
                            repetition: repetition.clone(),
                            trial_index: next,
                        },
                        mode: TrialMode::Full,
                    },
                    None => continue,
                }
            };
            queue.push_back(work);
            continue;
        }
        if let Some(work) = state.pending {
            queue.push_back(work);
            continue;
        }
        if state.last_finished.is_some() {
            if let Some(work) = undecided_retry(admission, replay, journal, &state)? {
                queue.push_back(work);
            }
            continue;
        }
        if replay.aborted.contains_key(&repetition.endpoint_profile_id) {
            continue;
        }
        queue.push_back(TrialWork {
            key: TrialKey {
                repetition: repetition.clone(),
                trial_index: 0,
            },
            mode: TrialMode::Full,
        });
    }
    Ok(queue)
}

/// The retry a crash left undecided after `state`'s last finished execution
/// (the crash landed between its `TrialFinished` and [`finish`]'s retry
/// decision): decided by the same rule [`finish`] applies and journaled
/// before any admission, so the trial's outcome does not depend on where the
/// crash landed. A trial whose retry was journaled holds it as `pending` and
/// never reaches here; one whose decision was "no retry" decides the same
/// again and journals nothing.
pub(crate) fn undecided_retry(
    admission: &Admission<'_>,
    replay: &Replay,
    journal: &mut ObservedJournal,
    state: &RepetitionScheduleState,
) -> Result<Option<TrialWork>, EvalRunError> {
    let Some(finished) = &state.last_finished else {
        return Ok(None);
    };
    let Some((cause, verify_only)) = retry_after(
        finished,
        state.finished_executions,
        admission.max_attempts,
        admission.verify,
        has_retained_artifacts(admission, replay, &finished.key)?,
    ) else {
        return Ok(None);
    };
    if !verify_only && !admission.is_full_retry_allowed {
        return Ok(None);
    }
    journal.append(EvalJournalEvent::TrialRetry {
        key: finished.key.clone(),
        cause,
        verify_only,
    })?;
    Ok(replay.retry_work(&finished.key, verify_only))
}

/// The admission loop's terminal disposition.
#[derive(Debug)]
pub(crate) enum DriveOutcome {
    /// Every execution finished and released its capacity reservation.
    Finished,
    /// The queue drained while these executions still hold their capacity
    /// reservation: their exact resource cleanup is unconfirmed. A scored
    /// execution among them holds its journaled terminal (a grade established
    /// before verifier cleanup failed is accepted evidence); an unscored one
    /// holds none and owes its retry to a resumed pass. The caller reconciles
    /// custody at run scope (the closing run-label sweep) before any Close,
    /// and never closes over unconfirmed custody or a missing terminal.
    CleanupPending(BTreeSet<TrialKey>),
}

/// Admits `queue` through the pools until every execution has finished, then
/// reports whether capacity was fully released or the pass drained with
/// executions still charged for exact resource cleanup.
pub(crate) async fn drive(
    admission: &Admission<'_>,
    replay: &mut Replay,
    journal: &mut ObservedJournal,
    pool: &mut WorkerPool,
    mut queue: VecDeque<TrialWork>,
) -> Result<DriveOutcome, EvalRunError> {
    let mut ledger = ResourceCapacityLedger::from(&admission.limits);
    let mut permits = admission.profile_permits.clone();
    let mut held_permits: BTreeSet<TrialKey> = BTreeSet::new();
    let mut in_flight: BTreeMap<TrialKey, TrialResources> = BTreeMap::new();
    // The worker each in-flight execution was dispatched to: step seal and
    // closure publications are only ever journaled from that worker.
    let mut assigned_workers: BTreeMap<usize, TrialKey> = BTreeMap::new();
    // Compact suite progress: logged on every 25th admission, never per
    // trial (per-trial admission is too hot for the operator log).
    let mut admitted_total = 0_usize;
    let mut finished_total = 0_usize;
    // These executions no longer have a worker event to await, but their
    // capacity stays charged. Other trials may use only the remaining envelope.
    let mut cleanup_pending: BTreeSet<TrialKey> = admission.quarantined.iter().cloned().collect();
    // Queued journaled retries (pushed to the front by [`finish`]). A blocked
    // retry keeps its front priority: the admission pass holds it aside
    // instead of rotating it behind fresh work.
    let mut retry_keys: BTreeSet<TrialKey> = BTreeSet::new();
    // Half-open canary admissions granted by the breaker's passing probe
    // rounds, resolved once each by the trial's own environment evidence
    // below (EnvironmentOpened or Finished), each carrying its verification
    // round token so a stale round's outcome can never resolve into a newer
    // round. A liveness probe pass is never recovery evidence by itself.
    let mut canaries: BTreeMap<TrialKey, VerificationToken> = BTreeMap::new();
    for key in &cleanup_pending {
        let resources = admission
            .resources
            .get(&key.repetition.task_id)
            .ok_or_else(|| {
                EvalRunError::Plan("recovered custody has no planned resource envelope".into())
            })?;
        if !ledger.try_reserve(resources) {
            return Err(EvalRunError::Worker("recovered custody already exceeds available capacity; exact cleanup is required before dispatch".into()));
        }
    }
    loop {
        // Admit everything the pools allow. Each admission's record is
        // staged; one sync makes the whole pass durable before any of its
        // trials is dispatched (the journal's durability-before-action
        // contract), so a mass re-admission costs one fsync, not one per
        // trial.
        let mut blocked_candidates = 0;
        let mut staged: Vec<(usize, TrialWork)> = Vec::new();
        // Blocked retries held out of this pass, in queue order; they return
        // to the front when the pass ends.
        let mut held_retries: Vec<TrialWork> = Vec::new();
        while let Some(work) = queue.front() {
            if work.mode == TrialMode::Full
                && replay
                    .aborted
                    .contains_key(&work.key.repetition.endpoint_profile_id)
            {
                if let Some(dropped) = queue.pop_front() {
                    retry_keys.remove(&dropped.key);
                }
                continue;
            }
            if admission.breaker.is_paused() {
                break;
            }
            let Some(worker) = pool.idle_worker() else {
                break;
            };
            let task_resources = admission
                .resources
                .get(&work.key.repetition.task_id)
                .copied()
                .ok_or_else(|| EvalRunError::Plan(format!("no resources for {}", work.key)))?;
            // A verify-only rerun reserves the task's own (plan-time
            // clamped) reservation: the task's resource policy holds for
            // every container of its trial.
            let resources = task_resources;
            let needs_permit = work.mode == TrialMode::Full;
            let permit_blocked = needs_permit
                && permits
                    .get(&work.key.repetition.endpoint_profile_id)
                    .is_none_or(|available| *available == 0);
            if permit_blocked || !ledger.try_reserve(&resources) {
                // Retries go first: a journaled retry never rotates behind
                // fresh work. A blocked retry waits the pass out on the side
                // and returns to the queue front when the pass ends.
                if retry_keys.contains(&work.key) {
                    // `work` is the front just read.
                    if let Some(retry) = queue.pop_front() {
                        held_retries.push(retry);
                    }
                    continue;
                }
                // A permit-exhausted profile or an unreservable envelope at
                // the queue front must not head-of-line block unrelated
                // admissible work behind it. Bound each scan to one queue
                // rotation so a pass over uniformly blocked work still
                // terminates; holding a retry aside shrinks the queue, so the
                // bound tightens around it.
                if blocked_candidates + 1 < queue.len() {
                    if let Some(blocked) = queue.pop_front() {
                        queue.push_back(blocked);
                    }
                    blocked_candidates += 1;
                    continue;
                }
                break;
            }
            let Some(work) = queue.pop_front() else {
                break;
            };
            match admission.breaker.try_admit() {
                AdmissionVerdict::Admitted => {}
                AdmissionVerdict::Canary(token) => {
                    canaries.insert(work.key.clone(), token);
                }
                // The is_paused check at the top of this pass ran on this
                // thread with no intervening await, so a paused verdict here
                // cannot happen; stay conservative anyway. The envelope was
                // reserved above and this work returns to the queue without
                // entering in_flight, so release the reservation with it —
                // no later event would.
                AdmissionVerdict::Paused => {
                    ledger.release(&resources);
                    queue.push_front(work);
                    break;
                }
            }
            retry_keys.remove(&work.key);
            blocked_candidates = 0;
            if needs_permit {
                if let Some(available) = permits.get_mut(&work.key.repetition.endpoint_profile_id) {
                    *available -= 1;
                }
                held_permits.insert(work.key.clone());
            }
            let event = EvalJournalEvent::TrialStarted {
                key: work.key.clone(),
                verify_only: matches!(work.mode, TrialMode::VerifyOnly { .. }),
            };
            let seq = journal.stage(event.clone())?;
            replay.apply(&[EvalJournalRecord {
                seq,
                at_ns: 0,
                event,
            }]);
            crash_check(admission.hooks, journal, seq)?;
            in_flight.insert(work.key.clone(), resources);
            // The dispatch is deferred to the batch sync; reserve the worker
            // now so this pass does not stage two trials onto it.
            pool.reserve(worker);
            staged.push((worker, work));
            admitted_total += 1;
            if admitted_total.is_multiple_of(25) {
                tracing::info!(
                    admitted = admitted_total,
                    finished = finished_total,
                    pending = queue.len() + in_flight.len(),
                    "suite progress: every 25th admitted execution",
                );
            }
        }
        // Held retries return to the front in their original order, ahead of
        // every fresh item the pass left queued.
        for retry in held_retries.into_iter().rev() {
            queue.push_front(retry);
        }
        if !staged.is_empty() {
            journal.sync()?;
            for (worker, work) in staged {
                assigned_workers.insert(worker, work.key.clone());
                pool.dispatch(worker, work)
                    .await
                    .map_err(EvalRunError::Worker)?;
            }
        }
        if in_flight.is_empty() && !cleanup_pending.is_empty() {
            if queue.is_empty() {
                // Every planned execution has reported; only exact cleanup
                // confirmation is still open. Whether the pass may close is
                // the caller's run-scope reconciliation decision (it owns the
                // run-label sweep); the journal and the charged reservations
                // describe the open custody exactly.
                return Ok(DriveOutcome::CleanupPending(cleanup_pending));
            }
            // Admission above used all remaining safe capacity. Do not spin on
            // an impossible release, invent a terminal, or retry this execution.
            // The unfinished journal and provider custody ledger survive for
            // explicit run-root recovery before any resumed dispatch.
            return Err(EvalRunError::Worker(format!(
                "{} execution(s) retain capacity pending exact resource cleanup; \
                 reconcile provider custody before resuming this run",
                cleanup_pending.len(),
            )));
        }
        if queue.is_empty() && in_flight.is_empty() {
            return Ok(DriveOutcome::Finished);
        }
        let event = if in_flight.is_empty() {
            // Nothing live and nothing admissible: only a paused breaker
            // can hold admission here (every request was validated against
            // the empty pools); wait for its probes to pass.
            if !admission.breaker.is_paused() {
                return Err(EvalRunError::Plan(
                    "an execution can never be admitted by the configured pools".to_owned(),
                ));
            }
            admission.breaker.admitted().await;
            tracing::info!(
                admitted = admitted_total,
                pending = queue.len(),
                "admission breaker probes passed: admitting a verification trial; its environment open fully resumes admission"
            );
            if let Some(live) = admission.live {
                live.admission_paused(false);
            }
            continue;
        } else if admission.breaker.is_paused() && !queue.is_empty() {
            tokio::select! {
                event = pool.next_event() => event,
                () = admission.breaker.admitted() => {
                    tracing::info!(
                        admitted = admitted_total,
                        pending = queue.len() + in_flight.len(),
                        "admission breaker probes passed: admitting a verification trial; its environment open fully resumes admission"
                    );
                    if let Some(live) = admission.live {
                        live.admission_paused(false);
                    }
                    continue;
                }
            }
        } else {
            pool.next_event().await
        };
        let Some(event) = event else {
            return Err(EvalRunError::Worker(
                "every suite worker exited with trials in flight".to_owned(),
            ));
        };
        match event {
            WorkerEvent::ProgramReplayRequested { worker, key, reply } => {
                let snapshot =
                    program_replay_snapshot(replay, admission, worker, &key, &assigned_workers);
                let _ = reply.send(snapshot);
            }
            WorkerEvent::Refused { error, .. } => return Err(error.into()),
            WorkerEvent::EnvironmentOpened { key, .. } => {
                // A canary whose environment provably opened (the agent phase
                // began — the true provision boundary, never a
                // provision-failure terminal): the breaker's only
                // probe-independent recovery evidence. The token is void when
                // its round already re-opened on fresher failure evidence.
                if let Some(token) = canaries.remove(&key)
                    && admission.breaker.record_environment_opened(token)
                {
                    // The actual resumption: the canary proved its
                    // environment opens, which says nothing about provider or
                    // model health — the passing probe round already unpaused
                    // canary eligibility; this close fully resumes admission.
                    tracing::info!(
                        trial = %key,
                        admitted = admitted_total,
                        pending = queue.len() + in_flight.len(),
                        "admission breaker verification canary opened its environment: admission fully resumed"
                    );
                    if let Some(live) = admission.live {
                        live.admission_paused(false);
                    }
                }
            }
            WorkerEvent::AgentStageEnded {
                key,
                trajectory_sha256,
                ..
            } => {
                if held_permits.remove(&key)
                    && let Some(available) = permits.get_mut(&key.repetition.endpoint_profile_id)
                {
                    *available += 1;
                }
                // No canary resolution here: AgentStageEnded also fires for a
                // provision-failure terminal record, so stage completion is
                // not environment-open evidence.
                // Durable agent-stage seal: the trial's evidence is on disk
                // before this event arrives, so the journal proves the
                // trial's trajectory settled even when verification (and
                // therefore `TrialFinished`) never runs.
                if let Some(trajectory_sha256) = trajectory_sha256 {
                    let event = EvalJournalEvent::AgentStageSealed {
                        key: key.clone(),
                        trajectory_sha256,
                    };
                    let seq = journal.append(event.clone())?;
                    replay.apply(&[EvalJournalRecord {
                        seq,
                        at_ns: 0,
                        event,
                    }]);
                    crash_check(admission.hooks, journal, seq)?;
                }
            }
            WorkerEvent::StepAgentRecorded {
                worker,
                step,
                record,
                ack,
            } => {
                journal_step_event(
                    replay,
                    journal,
                    EvalJournalEvent::StepAgentRecorded { step, record },
                    worker,
                    &assigned_workers,
                    ack,
                    admission.hooks,
                )?;
            }
            WorkerEvent::StepSealed {
                worker, seal, ack, ..
            } => {
                let event = EvalJournalEvent::StepSealed { seal: *seal };
                journal_step_event(
                    replay,
                    journal,
                    event,
                    worker,
                    &assigned_workers,
                    ack,
                    admission.hooks,
                )?;
            }
            WorkerEvent::StepClosed {
                worker,
                closure,
                ack,
                ..
            } => {
                let event = EvalJournalEvent::StepClosed { closure: *closure };
                journal_step_event(
                    replay,
                    journal,
                    event,
                    worker,
                    &assigned_workers,
                    ack,
                    admission.hooks,
                )?;
            }
            WorkerEvent::Finished { report, worker } => {
                finished_total += 1;
                // Resolve a canary admission from its finished report before
                // any cleanup-pending bypass: verification evidence must never
                // be stranded by the report's custody state. A finished
                // canary carries no fresh open evidence — an open environment
                // already resolved it at EnvironmentOpened — so only its
                // failure classes count here; anything else refunds the
                // permit without a health claim.
                let canary = canaries.remove(&report.key);
                if let Some(token) = canary
                    && record_finished_canary(admission.breaker, &report, token)
                {
                    tracing::warn!(
                        trial = %report.key,
                        "admission breaker verification failed: admission re-pauses; live trials continue"
                    );
                    if let Some(live) = admission.live {
                        live.admission_paused(true);
                    }
                }
                let is_canary = canary.is_some();
                assigned_workers.remove(&worker);
                if held_permits.remove(&report.key)
                    && let Some(available) =
                        permits.get_mut(&report.key.repetition.endpoint_profile_id)
                {
                    *available += 1;
                }
                if report.cleanup_pending {
                    // Keep capacity charged while unrelated work progresses.
                    // A grade established before verifier cleanup failed is
                    // still accepted evidence; otherwise no terminal or retry
                    // authority follows uncertain cleanup.
                    in_flight.remove(&report.key);
                    cleanup_pending.insert(report.key.clone());
                    if matches!(report.classification, TrialClassification::Scored { .. }) {
                        finish(
                            admission,
                            replay,
                            journal,
                            &mut queue,
                            &mut retry_keys,
                            *report,
                            is_canary,
                        )?;
                    }
                    continue;
                }
                if let Some(resources) = in_flight.remove(&report.key) {
                    ledger.release(&resources);
                }
                if admission.hooks.crash_before_finished.as_ref() == Some(&report.key) {
                    return Err(EvalRunError::InjectedCrash);
                }
                finish(
                    admission,
                    replay,
                    journal,
                    &mut queue,
                    &mut retry_keys,
                    *report,
                    is_canary,
                )?;
            }
        }
    }
}

/// Records a finished canary's breaker evidence and resolves its
/// verification (the suite runs the breaker with verification permits: a
/// passing probe round grants a canary admission, and the canary's own
/// outcome — never the liveness probe — proves or disproves recovery).
/// Returns `true` when admission re-paused.
///
/// A finished canary carries no fresh open evidence: a trial whose
/// environment provably opened already resolved at `EnvironmentOpened`
/// (worker events from one worker are channel-ordered before its Finished),
/// so a canary that reaches here scored or finished *without* a proven open
/// (for example a verify-only retry whose early terminal never re-opened an
/// environment). Its classification alone must not close the breaker —
/// recovery is proven only at the true provision boundary — so every
/// non-failure outcome refunds the permit without a health claim. A score
/// without a proven open is not provider-success evidence either (no agent
/// or model call happened), so rate-limit pacing is deliberately preserved.
fn record_finished_canary(
    breaker: &AdmissionBreaker,
    report: &TrialReport,
    token: VerificationToken,
) -> bool {
    let transient_provider_class = match report.stop {
        Some(AgentStopReason::ProviderFailed { class })
            if matches!(
                class,
                ProviderFailureClass::Unavailable
                    | ProviderFailureClass::RateLimitExhausted
                    | ProviderFailureClass::Malformed
            ) =>
        {
            Some(class)
        }
        _ => None,
    };
    if let Some(class) = transient_provider_class {
        // The provider axis paces on its own evidence; the canary's
        // environment, if it opened at all, already resolved at
        // EnvironmentOpened.
        return breaker.record_provider_failure(class);
    }
    match &report.classification {
        // Fresh infrastructure failure: re-opens the verification and
        // escalates the next probe interval.
        TrialClassification::InfrastructureFailed { .. } => breaker.record_infrastructure_failure(),
        // No environment evidence either way — excluded before provisioning,
        // a harness fault, an unscored finish, or a score without a proven
        // open (a verify-only retry scoring existing artifacts made no agent
        // or model call, so it is not a provider success and must not reset
        // rate-limit pacing): refund the permit so verification continues
        // with the next admission.
        _ => {
            breaker.record_canary_neutral(token);
            false
        }
    }
}

/// Journals one finished execution and its consequences (breaker, retry,
/// profile abort). The terminal, any abort and any retry decision are one
/// decision group: staged in journal order and made durable by a single
/// sync before the retry is acted on (queued). A canary's breaker evidence
/// was already recorded when its Finished event arrived (`is_canary`), so it
/// is never double-counted here.
fn finish(
    admission: &Admission<'_>,
    replay: &mut Replay,
    journal: &mut ObservedJournal,
    queue: &mut VecDeque<TrialWork>,
    retry_keys: &mut BTreeSet<TrialKey>,
    report: TrialReport,
    is_canary: bool,
) -> Result<(), EvalRunError> {
    // The worker just persisted the trial document; its verdict stands in
    // for the scheduler's re-read.
    let retained_artifacts = report.retained_artifacts;
    let executions = replay
        .trials
        .get(&report.key.repetition)
        .map_or(0, |trial| trial.finished_executions)
        .saturating_add(1);
    // The suite owns accumulation across retries (classify_trial emits 1).
    let classification = match report.classification {
        TrialClassification::InfrastructureFailed { cause, .. } => {
            TrialClassification::InfrastructureFailed {
                cause,
                trials: executions,
            }
        }
        other => other,
    };
    let event = EvalJournalEvent::TrialFinished {
        key: report.key.clone(),
        classification,
        reward: report.reward,
        record: report.record.clone(),
        trajectory_sha256: report.trajectory_sha256.clone(),
        stop: report.stop,
        frozen_patch: report.has_frozen_patch,
        session_retire_errors: report.session_retire_errors,
    };
    let seq = journal.stage(event.clone())?;
    replay.apply(&[EvalJournalRecord {
        seq,
        at_ns: 0,
        event,
    }]);
    crash_check(admission.hooks, journal, seq)?;
    let is_transient_provider = matches!(
        report.stop,
        Some(AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Unavailable
                | ProviderFailureClass::RateLimitExhausted
                | ProviderFailureClass::Malformed
        })
    );
    // A canary's breaker evidence was recorded when its Finished event
    // arrived (before any cleanup-pending bypass); recording it again here
    // would double-count it.
    let tripped = if is_canary {
        false
    } else {
        // A scored trial is the one proof the provider served a full run: it
        // resets the breaker's rate-limit pacing, which a passing connect
        // probe cannot do (a 429ing endpoint still accepts TCP connections).
        if matches!(classification, TrialClassification::Scored { .. }) {
            admission.breaker.record_attempt_success();
        }
        // A transient provider failure reports its class so a rate-limiting
        // endpoint paces the breaker's probes; a pure infrastructure failure
        // has no provider class.
        match report.stop {
            Some(AgentStopReason::ProviderFailed { class }) if is_transient_provider => {
                admission.breaker.record_provider_failure(class)
            }
            _ if matches!(
                classification,
                TrialClassification::InfrastructureFailed { .. }
            ) =>
            {
                admission.breaker.record_infrastructure_failure()
            }
            _ => false,
        }
    };
    if tripped {
        let reason = match report.stop {
            Some(AgentStopReason::ProviderFailed { class }) if is_transient_provider => {
                format!("transient provider failure ({class:?})")
            }
            _ => match classification {
                TrialClassification::InfrastructureFailed { cause, .. } => {
                    format!("infrastructure failure ({cause:?})")
                }
                _ => "repeated trial failures".to_owned(),
            },
        };
        tracing::warn!(
            trial = %report.key,
            reason = %reason,
            "admission breaker tripped: passing probes permit a recovery canary; admission resumes after its environment opens; live trials continue"
        );
        if let Some(live) = admission.live {
            live.admission_paused(true);
        }
    }
    let profile = &report.key.repetition.endpoint_profile_id;
    // A profile that never served aborts on its first auth-class failure.
    // A profile that served re-arms only after a uniform streak
    // of auth-class terminals: a mid-suite credential or model-name expiry
    // must not burn one provisioned trial per remaining trial.
    let streak_rearmed =
        replay.auth_streaks.get(profile).copied().unwrap_or(0) >= PROFILE_ABORT_STREAK;
    if let Some(class) = profile_abort_class(report.stop)
        && !replay.aborted.contains_key(profile)
        && (!replay.served.contains(profile) || streak_rearmed)
    {
        let event = EvalJournalEvent::ProfileAborted {
            endpoint_profile_id: profile.clone(),
            class,
        };
        let seq = journal.stage(event.clone())?;
        replay.apply(&[EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }]);
        crash_check(admission.hooks, journal, seq)?;
        tracing::error!(
            profile = %profile,
            ?class,
            "endpoint profile aborted: its calls fail on credentials or the model name"
        );
    }
    let finished = replay
        .trials
        .get(&report.key.repetition)
        .and_then(|trial| trial.last_finished.clone());
    let mut retry = None;
    if let Some(finished) = finished
        && let Some((cause, verify_only)) = retry_after(
            &finished,
            executions,
            admission.max_attempts,
            admission.verify,
            retained_artifacts,
        )
        && (verify_only || admission.is_full_retry_allowed)
    {
        let event = EvalJournalEvent::TrialRetry {
            key: report.key.clone(),
            cause,
            verify_only,
        };
        let seq = journal.stage(event.clone())?;
        replay.apply(&[EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }]);
        crash_check(admission.hooks, journal, seq)?;
        retry = replay
            .trials
            .get(&report.key.repetition)
            .and_then(|trial| trial.pending.clone());
    }
    // One sync makes the whole decision group durable before the retry is
    // queued (journaled decisions are never acted on undurable).
    journal.sync()?;
    if let Some(work) = retry {
        // Retries go first: a trial in retry finishes before new trials
        // take its capacity. The key is registered so admission never
        // rotates it behind fresh work while it waits blocked.
        retry_keys.insert(work.key.clone());
        queue.push_front(work);
    }
    Ok(())
}

fn crash_check(
    hooks: &EvalRunHooks,
    journal: &mut ObservedJournal,
    seq: u64,
) -> Result<(), EvalRunError> {
    if hooks.crash_after_record == Some(seq) {
        // A crash stops right after the record is durable (and observed),
        // exactly as a synced append would leave the journal.
        journal.sync()?;
        return Err(EvalRunError::InjectedCrash);
    }
    Ok(())
}

/// Hands off only original replay observations to the currently assigned execution.
fn program_replay_snapshot(
    replay: &Replay,
    admission: &Admission<'_>,
    worker: usize,
    key: &TrialKey,
    assigned: &BTreeMap<usize, TrialKey>,
) -> Option<super::worker::ProgramReplaySnapshot> {
    if assigned.get(&worker) != Some(key)
        || admission.quarantined.contains(key)
        || replay.trials.get(&key.repetition)?.in_flight.as_ref() != Some(key)
    {
        return None;
    }
    Some(super::worker::ProgramReplaySnapshot {
        steps: replay.steps.get(key).cloned().unwrap_or_default(),
        plan_digest: replay.plan_digest.clone()?,
        is_regrade: !admission.is_full_retry_allowed,
        next_generation: replay.next_verify_generation(key)?,
    })
}

/// Journals one worker-reported step seal/closure — only when the replayed
/// lineage admits it from the currently in-flight execution — and acks only
/// after the journal sync. An illegal event is never journaled and never
/// acked: the publisher reads `NotDurable`, no successor effects follow, and
/// the journal keeps the true legal prefix (no synthetic witness, no
/// laundering). A crash after the append never acks, so a successor step's
/// effects never run on unjournaled evidence.
fn journal_step_event(
    replay: &mut Replay,
    journal: &mut ObservedJournal,
    event: EvalJournalEvent,
    worker: usize,
    assigned_workers: &BTreeMap<usize, TrialKey>,
    ack: tokio::sync::oneshot::Sender<()>,
    hooks: &EvalRunHooks,
) -> Result<(), EvalRunError> {
    let trial = match &event {
        EvalJournalEvent::StepAgentRecorded { step, .. } => &step.attempt,
        EvalJournalEvent::StepSealed { seal } => &seal.step.attempt,
        EvalJournalEvent::StepClosed { closure } => &closure.step.attempt,
        _ => return Ok(()),
    };
    // Only the assigned worker's admitted lineage is journaled: a foreign
    // or misrouted publication is never journaled and never acked.
    if assigned_workers.get(&worker) != Some(trial) || !replay.admits_step_event(&event) {
        return Ok(());
    }
    let seq = journal.append(event.clone())?;
    replay.apply(&[EvalJournalRecord {
        seq,
        at_ns: 0,
        event,
    }]);
    crash_check(hooks, journal, seq)?;
    let _ = ack.send(());
    Ok(())
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
mod tests {
    fn recovery_of(replay: &Replay, key: &TrialKey, digest: &str, required: u32) -> StepRecovery {
        replay
            .steps
            .get(key)
            .map_or(StepRecovery::FailAttempt, |steps| {
                steps.recovery(key, digest, required)
            })
    }

    use super::*;
    use aiperf_core::model::agent::stop::InfrastructureCause;

    fn finished(
        classification: TrialClassification,
        stop: Option<AgentStopReason>,
    ) -> FinishedExecution {
        FinishedExecution {
            key: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            classification,
            stop,
            frozen_patch: true,
            verify_only: false,
            follows_verify_only_container_loss: false,
        }
    }

    #[test]
    fn sealed_artifacts_retry_without_a_frozen_patch() {
        let mut execution = finished(
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1,
            },
            Some(AgentStopReason::Submitted),
        );
        execution.frozen_patch = false;
        assert_eq!(
            retry_after(&execution, 1, 3, VerifyMode::Authored, true).map(|(_, only)| only),
            Some(true)
        );
        assert_eq!(
            retry_after(&execution, 1, 3, VerifyMode::Authored, false).map(|(_, only)| only),
            Some(false)
        );
    }

    /// A freeze-stage failure can retain a frozen patch captured before the
    /// stage failed, so the rerun scope is earned by the retained input, never
    /// inferred from the `FreezeFailed` cause itself.
    #[test]
    fn freeze_failed_retry_scope_comes_from_the_retained_patch_not_the_cause() {
        let retained = finished(
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::FreezeFailed,
                trials: 1,
            },
            Some(AgentStopReason::Submitted),
        );
        assert!(retained.frozen_patch);
        // A retained patch earns the verify-only retry under fresh
        // verification, exactly like any other infrastructure cause.
        assert_eq!(
            retry_after(&retained, 1, 3, VerifyMode::Fresh, false),
            Some((
                RetryCause::Infrastructure {
                    cause: InfrastructureCause::FreezeFailed
                },
                true
            ))
        );
        assert_eq!(
            retry_after(&retained, 1, 3, VerifyMode::Authored, false).map(|(_, only)| only),
            Some(false),
            "authored verification reruns the agent even with a retained patch"
        );
        // No retained patch or artifacts: the trial reruns whole.
        let mut absent = retained.clone();
        absent.frozen_patch = false;
        assert_eq!(
            retry_after(&absent, 1, 3, VerifyMode::Fresh, false).map(|(_, only)| only),
            Some(false)
        );
    }

    #[test]
    fn retries_cover_infrastructure_and_transient_provider_failures_only() {
        let infra = finished(
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1,
            },
            Some(AgentStopReason::Submitted),
        );
        assert_eq!(
            retry_after(&infra, 1, 3, VerifyMode::Fresh, false),
            Some((
                RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost
                },
                true
            )),
            "a verifier fault on a frozen patch reruns Verify only"
        );
        assert_eq!(
            retry_after(&infra, 1, 3, VerifyMode::InPlace, false)
                .map(|(_, verify_only)| verify_only),
            Some(false),
            "in place, the container is gone: rerun whole"
        );
        assert_eq!(
            retry_after(&infra, 3, 3, VerifyMode::Fresh, false),
            None,
            "budget spent"
        );
        for (class, retried) in [
            (ProviderFailureClass::Unavailable, true),
            (ProviderFailureClass::RateLimitExhausted, true),
            (ProviderFailureClass::Malformed, true),
            (ProviderFailureClass::Auth, false),
            (ProviderFailureClass::ModelNotFound, false),
            (ProviderFailureClass::RequestRejected, false),
        ] {
            let excluded = finished(
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidMeasurement,
                },
                Some(AgentStopReason::ProviderFailed { class }),
            );
            assert_eq!(
                retry_after(&excluded, 1, 3, VerifyMode::Fresh, false).is_some(),
                retried,
                "{class:?}"
            );
        }
        let scored = finished(
            TrialClassification::Scored {
                passed: false,
                authority: crate::model::report::vocabulary::Authority::AiperfVerified,
            },
            Some(AgentStopReason::Submitted),
        );
        assert_eq!(retry_after(&scored, 1, 3, VerifyMode::Fresh, false), None);
    }

    /// The verify-only lane's one-repeat bound: a verify-only container loss
    /// is re-verified once (a transient verifier fault is rescued without
    /// rerunning the agent); a second consecutive one is systematic (the
    /// re-provisioned image no longer matches the pinned id) and earns a
    /// whole rerun, never a third re-verification.
    #[test]
    fn a_repeated_verify_only_container_loss_escalates_to_a_whole_rerun() {
        let container_lost = || {
            finished(
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                Some(AgentStopReason::Submitted),
            )
        };
        // A full execution's container loss keeps its verify-only retry.
        assert_eq!(
            retry_after(&container_lost(), 1, 4, VerifyMode::Fresh, false),
            Some((
                RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost
                },
                true
            ))
        );
        // So does the first verify-only container loss (the one re-verify).
        let mut first = container_lost();
        first.verify_only = true;
        assert_eq!(
            retry_after(&first, 2, 4, VerifyMode::Fresh, false).map(|(_, only)| only),
            Some(true),
            "a transient verifier fault is rescued by one re-verification"
        );
        // The second consecutive one escalates to a whole rerun.
        let mut repeated = container_lost();
        repeated.verify_only = true;
        repeated.follows_verify_only_container_loss = true;
        assert_eq!(
            retry_after(&repeated, 3, 4, VerifyMode::Fresh, false),
            Some((
                RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost
                },
                false
            )),
            "a systematic container loss never re-queues verify-only"
        );
        // Other infrastructure causes on a verify-only execution are
        // unaffected.
        let mut freeze_lost = finished(
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::FreezeFailed,
                trials: 1,
            },
            Some(AgentStopReason::Submitted),
        );
        freeze_lost.verify_only = true;
        assert_eq!(
            retry_after(&freeze_lost, 1, 3, VerifyMode::Fresh, false).map(|(_, only)| only),
            Some(true)
        );
    }

    /// Absorbed generations carry their aborts, served marks and auth
    /// streaks: the regrade's abort decision reads the whole journal exactly
    /// as the progress validator does, so it never journals a repeat abort.
    #[test]
    fn absorb_history_carries_aborts_served_marks_and_auth_streaks() {
        let key = |task: &str| TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".to_owned(),
                task_id: task.to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let finished = |key: &TrialKey, stop: Option<AgentStopReason>| EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::TrialFinished {
                key: key.clone(),
                classification: TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidMeasurement,
                },
                reward: None,
                record: key.directory(),
                trajectory_sha256: None,
                stop,
                frozen_patch: false,
                session_retire_errors: 0,
            },
        };
        let auth = Some(AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth,
        });
        let history = vec![
            finished(&key("served"), Some(AgentStopReason::Submitted)),
            finished(&key("a1"), auth),
            finished(&key("a2"), auth),
            EvalJournalRecord {
                seq: 0,
                at_ns: 0,
                event: EvalJournalEvent::ProfileAborted {
                    endpoint_profile_id: "q".to_owned(),
                    class: ProviderFailureClass::ModelNotFound,
                },
            },
        ];
        let mut replay = Replay::default();
        replay.absorb_history(&history);
        assert!(replay.served.contains("p"));
        assert_eq!(replay.auth_streaks.get("p"), Some(&2));
        assert_eq!(
            replay.aborted.get("q"),
            Some(&ProviderFailureClass::ModelNotFound)
        );
        // A non-auth terminal resets the absorbed streak, matching the
        // validator's reduction order.
        replay.absorb_history(&[finished(&key("a3"), Some(AgentStopReason::Submitted))]);
        assert_eq!(replay.auth_streaks.get("p"), Some(&0));
    }

    /// The canary resolution mapping for finished trials: a finish carries
    /// no fresh open evidence (a proven open already resolved the canary at
    /// `EnvironmentOpened`), so only failure classes re-pause; anything else
    /// refunds the permit without a health claim.
    mod canary_tests {
        use super::*;
        use crate::model::report::vocabulary::Authority;
        use aiperf_core::clock::SimClock;
        use aiperf_workloads::agent::admission::AdmissionPolicy;
        use std::rc::Rc;

        fn canary_breaker() -> AdmissionBreaker {
            AdmissionBreaker::new(
                Rc::new(SimClock::new()),
                AdmissionPolicy {
                    failure_threshold: 1,
                    probe_interval_ns: 0,
                    ..AdmissionPolicy::default()
                },
                Vec::new(),
            )
            .expect("policy")
            .with_verification_permits(1)
        }

        fn canary_key() -> TrialKey {
            TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            }
        }

        fn canary_report(
            key: &TrialKey,
            classification: TrialClassification,
            stop: Option<AgentStopReason>,
        ) -> TrialReport {
            TrialReport {
                key: key.clone(),
                classification,
                reward: None,
                record: key.directory(),
                trajectory_sha256: None,
                has_frozen_patch: false,
                retained_artifacts: false,
                stop,
                model_calls: 0,
                session_retire_errors: 0,
                cleanup_pending: false,
            }
        }

        fn grant_canary(breaker: &AdmissionBreaker) -> VerificationToken {
            match breaker.try_admit() {
                AdmissionVerdict::Canary(token) => token,
                other => panic!("a free verification permit admits a canary, got {other:?}"),
            }
        }

        #[tokio::test(flavor = "current_thread")]
        async fn a_finished_canary_without_open_evidence_refunds_without_a_health_claim() {
            let breaker = canary_breaker();
            assert!(breaker.record_infrastructure_failure(), "one failure trips");
            assert!(breaker.is_paused());
            // No probes and a zero interval: the verification round opens at
            // once.
            breaker.admitted().await;
            let token = grant_canary(&breaker);
            assert!(breaker.is_paused());
            // A scored verify-only finish proves nothing about a fresh
            // environment open: the permit is refunded, the breaker stays
            // half-open, and no recovery is recorded.
            assert!(!record_finished_canary(
                &breaker,
                &canary_report(
                    &canary_key(),
                    TrialClassification::Scored {
                        passed: true,
                        authority: Authority::AiperfVerified,
                    },
                    Some(AgentStopReason::Submitted),
                ),
                token,
            ));
            assert_eq!(breaker.resumes(), 0, "no close happened");
            let token = grant_canary(&breaker);
            // An excluded finish (never provisioned) refunds the same way.
            assert!(!record_finished_canary(
                &breaker,
                &canary_report(
                    &canary_key(),
                    TrialClassification::Excluded {
                        reason: ExclusionReason::AdmissionExhausted,
                    },
                    None,
                ),
                token,
            ));
            assert_eq!(breaker.resumes(), 0);
            assert!(
                matches!(breaker.try_admit(), AdmissionVerdict::Canary(_)),
                "both refunds kept the round's permit available"
            );
        }

        #[tokio::test(flavor = "current_thread")]
        async fn a_finished_canarys_failure_reopens_and_a_providers_failure_paces() {
            let breaker = canary_breaker();
            assert!(breaker.record_infrastructure_failure());
            breaker.admitted().await;
            let token = grant_canary(&breaker);
            // The canary's infrastructure failure re-pauses at once.
            assert!(record_finished_canary(
                &breaker,
                &canary_report(
                    &canary_key(),
                    TrialClassification::InfrastructureFailed {
                        cause: InfrastructureCause::EnvironmentOpen,
                        trials: 1,
                    },
                    None,
                ),
                token,
            ));
            assert!(breaker.is_paused());
            // The next round's canary hitting a transient provider stop feeds
            // the provider axis and re-pauses.
            breaker.admitted().await;
            let token = grant_canary(&breaker);
            assert!(record_finished_canary(
                &breaker,
                &canary_report(
                    &canary_key(),
                    TrialClassification::Excluded {
                        reason: ExclusionReason::InvalidMeasurement,
                    },
                    Some(AgentStopReason::ProviderFailed {
                        class: ProviderFailureClass::RateLimitExhausted,
                    }),
                ),
                token,
            ));
            assert!(breaker.is_paused());
        }

        /// A scored canary finish without a proven environment open (a
        /// verify-only retry scoring existing artifacts makes no agent or
        /// model call) is not provider-success evidence: it must refund the
        /// permit without resetting the rate-limit pacing. Only a real
        /// admitted trial's success resets it.
        #[tokio::test(flavor = "current_thread")]
        async fn a_scored_canary_without_an_open_preserves_rate_limit_pacing() {
            let clock = Rc::new(SimClock::new());
            let breaker = AdmissionBreaker::new(
                clock.clone(),
                AdmissionPolicy {
                    failure_threshold: 1,
                    probe_interval_ns: 10,
                    ..AdmissionPolicy::default()
                },
                Vec::new(),
            )
            .expect("policy")
            .with_verification_permits(1);
            // A rate-limit trip arms the doubling probe pacing.
            assert!(breaker.record_provider_failure(ProviderFailureClass::RateLimitExhausted));
            // Round 1 parks at the base interval, then passes and escalates
            // the pacing (10 -> 20) while granting a canary.
            let mut admitted = Box::pin(breaker.admitted());
            assert!(futures::poll!(admitted.as_mut()).is_pending());
            clock.advance_to(10);
            assert!(futures::poll!(admitted.as_mut()).is_ready());
            let token = grant_canary(&breaker);
            // The scored verify-only finish refunds the permit without a
            // health claim — and without touching the rate-limit pacing.
            assert!(!record_finished_canary(
                &breaker,
                &canary_report(
                    &canary_key(),
                    TrialClassification::Scored {
                        passed: true,
                        authority: Authority::AiperfVerified,
                    },
                    Some(AgentStopReason::Submitted),
                ),
                token,
            ));
            assert_eq!(breaker.resumes(), 0, "no close happened");
            // A fresh rate-limit failure re-opens the verification; the next
            // probe round must still pace at the escalated interval (ending
            // at t=30), not the base interval a provider-success reset would
            // have restored (t=20).
            assert!(breaker.record_provider_failure(ProviderFailureClass::RateLimitExhausted));
            let mut admitted = Box::pin(breaker.admitted());
            assert!(futures::poll!(admitted.as_mut()).is_pending());
            clock.advance_to(29);
            assert!(
                futures::poll!(admitted.as_mut()).is_pending(),
                "the escalated rate-limit interval survived the scored canary finish"
            );
            clock.advance_to(30);
            assert!(futures::poll!(admitted.as_mut()).is_ready());
        }
    }

    fn step_key(ordinal: u32, plan_digest: &str) -> crate::model::wire::step::identity::StepKey {
        crate::model::wire::step::identity::StepKey {
            attempt: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            plan_digest: plan_digest.to_owned(),
            ordinal,
        }
    }

    fn seal_record(ordinal: u32, plan_digest: &str) -> StepSealRecord {
        let file = crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        StepSealRecord::new(
            step_key(ordinal, plan_digest),
            format!("step-{ordinal}"),
            crate::model::wire::fresh_replay::StepInputSeal {
                artifacts: crate::model::wire::artifact_capture::ArtifactCaptureSeal {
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
        )
    }

    #[test]
    fn independent_candidates_require_selected_authority_and_whole_replay_presence() {
        use crate::model::core::verification::VerificationAuthority;
        use crate::model::wire::fresh_replay::{FreshReplaySeal, StepInputSeal};
        let plain = seal_record(0, "plan");
        // Passive test descriptions cannot stand in for the later held codec join.
        let replay = StepSealRecord::new(
            plain.step.clone(),
            plain.name.clone(),
            StepInputSeal {
                artifacts: plain.input_seal.clone(),
                fresh_replay: Some(FreshReplaySeal {
                    descriptor: plain.input_seal.descriptor.clone(),
                }),
            },
            plain.verifier.clone(),
        );
        for (authority, plain_admitted, replay_admitted) in [
            (VerificationAuthority::LiveEnvironment, false, false),
            (VerificationAuthority::DeclaredArtifacts, true, false),
            (VerificationAuthority::FrozenPatch, false, true),
        ] {
            let policy = ProgramRecoveryPolicy {
                authorities: vec![authority],
                gates: vec![None],
                source: plain.verifier.clone(),
            };
            assert_eq!(policy.admits_independent(&plain), plain_admitted);
            assert_eq!(policy.admits_independent(&replay), replay_admitted);
            let mut steps = ReplaySteps::default();
            steps.sealed.insert(0, replay.clone());
            assert_eq!(policy.all_independent(&steps), replay_admitted);
            steps.poisoned = true;
            assert!(!policy.all_independent(&steps));
        }
    }

    fn closure_record(ordinal: u32, plan_digest: &str, generation: u32) -> StepClosureRecord {
        StepClosureRecord::new(
            step_key(ordinal, plan_digest),
            crate::model::wire::trial::identity::RunRelativePath::new(format!(
                "trials/p/t/rep-0/trial-0/verify-{generation}/verification.json"
            ))
            .unwrap(),
            Some(1.0),
            StepClosure::Closed {},
        )
    }

    fn replay_records(events: Vec<EvalJournalEvent>) -> Vec<EvalJournalRecord> {
        events
            .into_iter()
            .enumerate()
            .map(|(seq, event)| EvalJournalRecord {
                seq: seq as u64,
                at_ns: 0,
                event,
            })
            .collect()
    }

    #[test]
    fn session_publication_never_mints_freeze_or_recovery_authority() {
        let step = step_key(0, "plan");
        let mut replay = Replay {
            plan_digest: Some("plan".to_owned()),
            ..Default::default()
        };
        replay
            .trials
            .entry(step.attempt.repetition.clone())
            .or_default()
            .in_flight = Some(step.attempt.clone());
        let event = EvalJournalEvent::StepAgentRecorded {
            step: step.clone(),
            record: step.session_record_path().unwrap(),
        };
        assert!(replay.admits_step_event(&event));
        replay.apply(&replay_records(vec![event]));
        assert_eq!(
            recovery_of(&replay, &step.attempt, "plan", 2),
            StepRecovery::FailAttempt
        );
        assert!(
            !replay.admits_step_event(&EvalJournalEvent::StepAgentRecorded {
                step,
                record: crate::model::wire::trial::identity::RunRelativePath::new(
                    "foreign/session.json"
                )
                .unwrap(),
            })
        );
    }

    /// Multi-step recovery admission reads the journaled per-step lineage: a
    /// complete program is verify-only, a sealed-but-unverified step recovers
    /// from its original seal, and every broken lineage fails the trial —
    /// never an agent rerun, never a continuation from a journal row.
    #[test]
    fn step_recovery_admission_reads_the_journaled_step_lineage() {
        let trial = step_key(0, "plan").attempt;
        let replay = |events: Vec<EvalJournalEvent>| {
            let mut replay = Replay::default();
            replay.apply(&replay_records(events));
            replay
        };
        // No journaled step state: nothing to recover.
        assert_eq!(
            recovery_of(&Replay::default(), &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // All required steps closed: verify-only boundaries only.
        let complete = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
        ]);
        assert_eq!(
            recovery_of(&complete, &trial, "plan", 2),
            StepRecovery::VerifyOnlyComplete
        );
        // A sealed-but-unverified step recovers from its original seal.
        let partial = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&partial, &trial, "plan", 2),
            StepRecovery::VerifyFromSeal { ordinal: 1 }
        );
        // A step that never sealed leaves no recoverable workspace.
        let unsealed = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
        ]);
        assert_eq!(
            recovery_of(&unsealed, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // A failed closure denies Agent continuation; its original seal remains
        // only a candidate for independently admitted verify-only recovery.
        let failed = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: StepClosureRecord::new(
                    step_key(0, "plan"),
                    crate::model::wire::trial::identity::RunRelativePath::new(
                        "trials/p/t/rep-0/trial-0/verify-0/verification.json",
                    )
                    .unwrap(),
                    None,
                    StepClosure::Failed {
                        cause: InfrastructureCause::ContainerLost,
                    },
                ),
            },
        ]);
        assert_eq!(
            recovery_of(&failed, &trial, "plan", 2),
            StepRecovery::VerifyFromSeal { ordinal: 0 }
        );
        // A changed plan never resumes under the old identity.
        assert_eq!(
            recovery_of(&complete, &trial, "other-plan", 2),
            StepRecovery::FailAttempt
        );
        // A seal beyond the plan never resumes.
        let overgrown = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&overgrown, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // A closure gap is not a dense prefix.
        let gapped = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
        ]);
        assert_eq!(
            recovery_of(&gapped, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // A seal arriving out of authored order poisons the lineage.
        let reordered = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&reordered, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // A duplicated seal poisons the lineage.
        let duplicated = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&duplicated, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // Seals {0, 2} with none closed are a sparse set, not a prefix — it
        // never recovers.
        let sparse = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&sparse, &trial, "plan", 2),
            StepRecovery::FailAttempt
        );
        // A verify-only re-verification re-closes a step with a fresh
        // generation; the lineage stays admissible.
        let reclosed = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 2),
            },
        ]);
        assert_eq!(
            recovery_of(&reclosed, &trial, "plan", 2),
            StepRecovery::VerifyOnlyComplete
        );
        // A closure before its own seal poisons the lineage.
        let close_before_seal = replay(vec![
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
        ]);
        assert_eq!(
            recovery_of(&close_before_seal, &trial, "plan", 1),
            StepRecovery::FailAttempt
        );
        // A re-closure reusing the same generation launders nothing: the
        // failed original is not replaced by a same-generation pass.
        let failed_closure = || {
            StepClosureRecord::new(
                step_key(0, "plan"),
                crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/t/rep-0/trial-0/verify-0/verification.json",
                )
                .unwrap(),
                None,
                StepClosure::Failed {
                    cause: InfrastructureCause::ContainerLost,
                },
            )
        };
        let laundered = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: failed_closure(),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
        ]);
        assert_eq!(
            recovery_of(&laundered, &trial, "plan", 1),
            StepRecovery::FailAttempt
        );
        // ...but the same re-verification with a FRESH generation is the
        // legitimate verify-only retry: the new pass's closure supersedes
        // (the journal retains both).
        let retried = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: failed_closure(),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 1),
            },
        ]);
        assert_eq!(
            recovery_of(&retried, &trial, "plan", 1),
            StepRecovery::VerifyOnlyComplete
        );
        // An earlier complete pass plus a PARTIAL new pass is not
        // completion: a regrade generation must re-close every required
        // step, and the original pass's closures stay history.
        let original_pass = vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
        ];
        let regrade_opened = EvalJournalEvent::Opened {
            schema: crate::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
            generation: 1,
            plan_digest: "plan".to_owned(),
            comparability_key: "c".repeat(64),
            aiperf: "0.0.0".to_owned(),
        };
        let mut partial_new_pass_events = original_pass.clone();
        partial_new_pass_events.push(regrade_opened.clone());
        partial_new_pass_events.push(EvalJournalEvent::StepClosed {
            closure: closure_record(0, "plan", 2),
        });
        let partial_new_pass = replay(partial_new_pass_events);
        assert_eq!(
            recovery_of(&partial_new_pass, &trial, "plan", 2),
            StepRecovery::VerifyFromSeal { ordinal: 1 },
            "a partial new pass never inherits the original pass's closures"
        );
        // Completing the new pass admits verify-only completion.
        let mut completed_pass_events = original_pass;
        completed_pass_events.push(regrade_opened);
        completed_pass_events.push(EvalJournalEvent::StepClosed {
            closure: closure_record(0, "plan", 2),
        });
        completed_pass_events.push(EvalJournalEvent::StepClosed {
            closure: closure_record(1, "plan", 3),
        });
        assert_eq!(
            recovery_of(&replay(completed_pass_events), &trial, "plan", 2),
            StepRecovery::VerifyOnlyComplete
        );
        // A crash between seal and close recovers inside the SAME pass:
        // the verify-only closure completes the original program.
        let recovered_in_pass = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "plan"),
            },
            EvalJournalEvent::TrialStarted {
                key: trial.clone(),
                verify_only: true,
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(2, "plan", 2),
            },
        ]);
        assert_eq!(
            recovery_of(&recovered_in_pass, &trial, "plan", 3),
            StepRecovery::VerifyOnlyComplete
        );
        // A closure whose step identity differs from the held seal's (a
        // foreign plan under a reused ordinal) poisons the lineage at
        // ingestion — overwriting it later launders nothing.
        let foreign_then_clean = replay(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "other-plan", 0),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 1),
            },
        ]);
        assert_eq!(
            recovery_of(&foreign_then_clean, &trial, "plan", 1),
            StepRecovery::FailAttempt
        );
        // A closure whose record path is not the canonical one beneath its
        // own trial directory proves nothing: foreign trial directory or
        // unrelated leaf name both poison.
        let foreign_path = |record: &str| {
            replay(vec![
                EvalJournalEvent::StepSealed {
                    seal: seal_record(0, "plan"),
                },
                EvalJournalEvent::StepClosed {
                    closure: StepClosureRecord::new(
                        step_key(0, "plan"),
                        crate::model::wire::trial::identity::RunRelativePath::new(record).unwrap(),
                        Some(1.0),
                        StepClosure::Closed {},
                    ),
                },
            ])
        };
        assert_eq!(
            recovery_of(
                &foreign_path("trials/p/t/rep-0/trial-9/verify-0/verification.json"),
                &trial,
                "plan",
                1
            ),
            StepRecovery::FailAttempt
        );
        assert_eq!(
            recovery_of(
                &foreign_path("trials/p/t/rep-0/trial-0/verify-0/summary.json"),
                &trial,
                "plan",
                1
            ),
            StepRecovery::FailAttempt
        );
    }

    #[test]
    fn successor_seal_requires_original_predecessor_closure() {
        let mut replay = Replay::default();
        replay.apply(&replay_records(vec![EvalJournalEvent::StepSealed {
            seal: seal_record(0, "plan"),
        }]));
        let steps = &replay.steps[&step_key(0, "plan").attempt];
        assert!(!steps.admits_seal(&seal_record(1, "plan")));
        replay.apply(&replay_records(vec![EvalJournalEvent::StepClosed {
            closure: closure_record(0, "plan", 0),
        }]));
        let steps = &replay.steps[&step_key(0, "plan").attempt];
        assert!(steps.admits_seal(&seal_record(1, "plan")));
    }

    #[test]
    fn new_pass_cannot_close_later_ordinal_from_prior_pass_coverage() {
        let mut replay = Replay::default();
        replay.apply(&replay_records(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
            EvalJournalEvent::Opened {
                schema: crate::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
                generation: 1,
                plan_digest: "plan".to_owned(),
                comparability_key: "comparison".to_owned(),
                aiperf: "source-control".to_owned(),
            },
        ]));
        let key = step_key(0, "plan").attempt;
        assert!(!replay.steps[&key].admits_closure(&closure_record(1, "plan", 2)));
        replay.apply(&replay_records(vec![EvalJournalEvent::StepClosed {
            closure: closure_record(0, "plan", 2),
        }]));
        assert!(replay.steps[&key].admits_closure(&closure_record(1, "plan", 3)));
    }

    /// Step verification records raise the next verify generation past every
    /// generation they prove used; single-step trials keep the journaled
    /// count rule.
    #[test]
    fn step_records_extend_verify_generation_accounting() {
        let trial = step_key(0, "plan").attempt;
        let mut replay = Replay::default();
        assert_eq!(replay.next_verify_generation(&trial), Some(1));
        replay.apply(&replay_records(vec![EvalJournalEvent::TrialStarted {
            key: trial.clone(),
            verify_only: true,
        }]));
        assert_eq!(replay.next_verify_generation(&trial), Some(2));
        // A two-step full execution used verify-0 and verify-1; the next
        // verify-only pass takes verify-2.
        let mut stepped = Replay::default();
        stepped.apply(&replay_records(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
        ]));
        assert_eq!(stepped.next_verify_generation(&trial), Some(2));
        // The in-flight verify-only pass holds verify-2; once its closure
        // proves verify-2 was used, the next pass takes verify-3.
        stepped.apply(&replay_records(vec![EvalJournalEvent::TrialStarted {
            key: trial.clone(),
            verify_only: true,
        }]));
        assert_eq!(stepped.next_verify_generation(&trial), Some(2));
        stepped.apply(&replay_records(vec![EvalJournalEvent::StepClosed {
            closure: closure_record(1, "plan", 2),
        }]));
        assert_eq!(stepped.next_verify_generation(&trial), Some(3));
    }

    /// The trial's own terminal record shares the generation axis: a
    /// two-step program's terminal at verify-2 leaves the next pass at
    /// verify-3.
    #[test]
    fn the_attempt_terminal_record_extends_verify_generation_accounting() {
        let trial = step_key(0, "plan").attempt;
        let mut replay = Replay::default();
        replay.apply(&replay_records(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 1),
            },
            EvalJournalEvent::TrialFinished {
                key: trial.clone(),
                classification: TrialClassification::Scored {
                    passed: true,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
                reward: Some(1.0),
                record: crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/t/rep-0/trial-0/verify-2/verification.json",
                )
                .unwrap(),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            },
        ]));
        assert_eq!(replay.next_verify_generation(&trial), Some(3));
    }

    /// A journaled record claiming the last representable generation leaves
    /// no next generation: numbering refuses another pass rather than
    /// wrapping.
    #[test]
    fn an_exhausted_step_generation_refuses_the_next_verify_generation() {
        let trial = step_key(0, "plan").attempt;
        let mut replay = Replay::default();
        replay.apply(&replay_records(vec![
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", u32::MAX),
            },
        ]));
        assert_eq!(replay.next_verify_generation(&trial), None);
    }

    /// The live publication seam acks only admitted lineage: an illegal
    /// event is never journaled and never acked (the publisher reads
    /// NotDurable and no successor effects follow, and the journal keeps the
    /// true legal prefix); admitted events are journaled before their ack.
    #[test]
    fn live_step_publication_acks_only_admitted_lineage() {
        use aiperf_core::clock::SimClock;
        let trial = step_key(0, "plan").attempt;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = std::rc::Rc::new(SimClock::new());
        let journal = crate::runs::journal::EvalJournal::create(
            &path,
            clock,
            EvalJournalEvent::Opened {
                schema: crate::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "c".repeat(64),
                aiperf: "0.0.0".to_owned(),
            },
        )
        .unwrap();
        let mut journal = crate::runs::scheduler::progress::ObservedJournal::new(journal, None);
        let mut replay = Replay::default();
        // The trial is in-flight in the current plan's generation: its
        // Opened and start are the journal's truth.
        replay.apply(&replay_records(vec![
            EvalJournalEvent::Opened {
                schema: crate::model::wire::journal::JOURNAL_SCHEMA.to_owned(),
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "c".repeat(64),
                aiperf: "0.0.0".to_owned(),
            },
            EvalJournalEvent::TrialStarted {
                key: trial.clone(),
                verify_only: false,
            },
        ]));
        let mut assigned_workers = BTreeMap::new();
        assigned_workers.insert(0usize, trial.clone());
        // A closure before any seal is refused: never journaled, never acked.
        let (ack, mut refused) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            refused.try_recv().is_err(),
            "an illegal closure is never acked"
        );
        assert_eq!(
            crate::runs::journal::read_journal(&path).unwrap().len(),
            1,
            "an illegal closure is never journaled"
        );
        // The legal seal and its closure are journaled before their acks.
        for event in [
            EvalJournalEvent::StepSealed {
                seal: seal_record(0, "plan"),
            },
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
        ] {
            let (ack, mut admitted) = tokio::sync::oneshot::channel();
            journal_step_event(
                &mut replay,
                &mut journal,
                event,
                0,
                &assigned_workers,
                ack,
                &EvalRunHooks::default(),
            )
            .unwrap();
            assert!(admitted.try_recv().is_ok(), "an admitted event is acked");
        }
        assert_eq!(crate::runs::journal::read_journal(&path).unwrap().len(), 3);
        // A same-generation re-closure is refused; a fresh-generation
        // re-closure (the legitimate verify-only retry) is admitted.
        let (ack, mut refused) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 0),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            refused.try_recv().is_err(),
            "a reused-generation closure is never acked"
        );
        let (ack, mut admitted) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepClosed {
                closure: closure_record(0, "plan", 1),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            admitted.try_recv().is_ok(),
            "a fresh-generation re-verification is acked"
        );
        assert_eq!(crate::runs::journal::read_journal(&path).unwrap().len(), 4);
        // A failed closure is itself legal and journaled — but it stops the
        // program: a later step's seal is refused, while the failed step's
        // own fresh-generation re-verification (the legitimate retry) is
        // still admitted.
        let (ack, mut admitted) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepSealed {
                seal: seal_record(1, "plan"),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(admitted.try_recv().is_ok());
        let (ack, mut admitted) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepClosed {
                closure: StepClosureRecord::new(
                    step_key(1, "plan"),
                    crate::model::wire::trial::identity::RunRelativePath::new(
                        "trials/p/t/rep-0/trial-0/verify-2/verification.json",
                    )
                    .unwrap(),
                    None,
                    StepClosure::Failed {
                        cause: InfrastructureCause::ContainerLost,
                    },
                ),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(admitted.try_recv().is_ok());
        let (ack, mut refused) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "plan"),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            refused.try_recv().is_err(),
            "a seal after a failed closure is never acked"
        );
        assert_eq!(
            crate::runs::journal::read_journal(&path).unwrap().len(),
            6,
            "the refused seal was never journaled"
        );
        let (ack, mut admitted) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepClosed {
                closure: closure_record(1, "plan", 3),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            admitted.try_recv().is_ok(),
            "the failed step's fresh-generation retry is still admitted"
        );
        // A misrouted publication (a worker that was never assigned the
        // trial) is refused even when the lineage admits the event.
        let (ack, mut refused) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "plan"),
            },
            1,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            refused.try_recv().is_err(),
            "a foreign worker's publication is never acked"
        );
        // A record naming a foreign plan digest is refused even from the
        // assigned worker.
        let (ack, mut refused) = tokio::sync::oneshot::channel();
        journal_step_event(
            &mut replay,
            &mut journal,
            EvalJournalEvent::StepSealed {
                seal: seal_record(2, "other-plan"),
            },
            0,
            &assigned_workers,
            ack,
            &EvalRunHooks::default(),
        )
        .unwrap();
        assert!(
            refused.try_recv().is_err(),
            "a foreign-plan seal is never acked"
        );
        assert_eq!(
            crate::runs::journal::read_journal(&path).unwrap().len(),
            7,
            "refused events were never journaled"
        );
    }
}
