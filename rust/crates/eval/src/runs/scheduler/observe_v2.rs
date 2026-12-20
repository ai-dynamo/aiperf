// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's `EvalRunEventV2` producer: the observation points a pass
//! already has — [`EvalRunProgress`] (committed journal lifecycle) and
//! [`EvalRunLive`] (live, non-durable activity) — projected onto the
//! protocol-v2 eval envelope.
//!
//! Observation is a side-channel. The producer never journals, never admits
//! work, never seals a result and never changes scheduling, scoring, retry
//! policy or cleanup: it reads the same callbacks the private translator
//! reads and writes frames to a [`EvalRunEventSink`]. A frame that cannot be
//! built, admitted or encoded is an **observation loss** — logged and
//! dropped — never a suite failure.
//!
//! # What it emits, and from where
//!
//! - `plan` at [`EvalRunProgress::replay`], from the pass's plan order and
//!   the replayed generations' presence (a regrade). The subtitle is the
//!   presenter's, supplied at construction, because the suite does not know
//!   it.
//! - one journal-derived frame per committed record of the **current**
//!   generation: `generation_opened`, `trial_started`, `agent_stage_sealed`,
//!   `trial_finished` (with the journal record's full evidence fields:
//!   `record`, `trajectory_sha256`, `frozen_patch`,
//!   `session_retire_errors`), `trial_retry`, `profile_aborted`,
//!   `closed` — and `lifecycle_record_unprojected` for a committed
//!   record the envelope does not map explicitly (the step records), which
//!   keeps its journal position and committed authority rather than being
//!   dropped. Each names its validated journal position; `trial_started`
//!   and `trial_finished` are marked `is_replayed` when they came from the
//!   replayed prefix rather than a live append.
//! - `progress` after the replay and after every append, reduced through
//!   the same [`ProgressState`] `eval status` uses.
//! - the provisional live kinds from [`EvalRunLive`]: `trial_stage`,
//!   `trial_budget`, `trial_call` (one per settled model call, issued or
//!   not), `trial_activity` (the cumulative per-trial sample the terminal
//!   page renders), `admission_paused`.
//! - `phase`, `sources_progress` and `images_progress` from the
//!   presenter's own preparation observers, through `Self::phase`,
//!   `Self::sources` and `Self::images`.
//! - `observation_unavailable` when the producer stops trusting its inputs,
//!   which is the same condition the private translator reports as
//!   `EvalEvent::Unavailable`.
//!
//! # One generation, and the regrade gap
//!
//! [`EvalJournalAuthority`] admits exactly one generation, and
//! [`EvalJournalAuthority::committed_at`] resolves a journal position within
//! it. The producer therefore observes the current generation only: a
//! regrade's retained prior generations are not re-emitted as frames, and a
//! wire-fed view of a regrade fills in as each trial is re-verified rather
//! than starting from the retained grades. `plan` carries `is_regrade`
//! so a consumer knows the difference. Closing that gap needs either a
//! multi-generation admission rule or a retained-prefix bootstrap in the
//! transport slice; it is not a property of this producer.
//!
//! # Timestamps
//!
//! `observed_at_ns` is the documented unstamped sentinel `0`: the suite's
//! injected clock is `Rc`-based and not `Send`, so it is unreachable from a
//! `Send + Sync` observer, and the serving edge stamps receipt time. This is
//! the same convention [`super::observe::ObservationAdapter`] documents. The
//! durable ordering travels in `journal_seq` and `generation`, never in this
//! field.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

use crate::model::wire::eval_run::event::{
    EVAL_RUN_PROTOCOL_VERSION, EvalJournalAuthority, EvalRunAdmissionPausedV2,
    EvalRunAgentStageSealedV2, EvalRunClosedV2, EvalRunCountsV2, EvalRunEventError,
    EvalRunEventKindV2, EvalRunEventSourceV2, EvalRunEventV2, EvalRunGenerationOpenedV2,
    EvalRunImagesProgressV2, EvalRunLifecycleRecordUnprojectedV2, EvalRunObservationUnavailableV2,
    EvalRunPhaseV2, EvalRunPlanV2, EvalRunPrepPhaseV2, EvalRunProfileAbortedV2, EvalRunProgressV2,
    EvalRunSettledUsageV2, EvalRunSourcesProgressV2, EvalRunTrialActivityV2, EvalRunTrialBudgetV2,
    EvalRunTrialCallV2, EvalRunTrialFinishedV2, EvalRunTrialRetryV2, EvalRunTrialStageV2,
    EvalRunTrialStartedV2,
};
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::journal::EvalJournalRecord;

use super::live::{EvalRunLive, ModelCallObservation, TrialBudgetObservation};
use super::progress::{EvalRunProgress, ProgressState};

/// The unstamped `observed_at_ns` sentinel; see the module documentation.
const UNSTAMPED_NS: i64 = 0;

/// The repair class of a frame: whether a journal re-read reproduces its
/// fact.
///
/// The classification rides with every frame the producer hands off or drops,
/// because the transport's drop accounting needs it exactly when the frame's
/// bytes are gone: a serving edge repairs a lost committed-class fact from a
/// validated journal re-read, while a provisional-class loss has no journal
/// record and is only ever surfaced as a typed gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalRunDropClass {
    /// The fact is durable in the run's journal — or, for `plan`, is
    /// re-derived from the admitted plan the re-read replays — so a journal
    /// repair pass restores it.
    Committed,
    /// A live or observer fact; the journal has no record of it. Loss is
    /// surfaced as a typed gap and never reconstructed.
    Provisional,
}

impl EvalRunDropClass {
    /// The repair class of a kind's frames, from how its fact is sourced.
    #[must_use]
    pub const fn of(kind: EvalRunEventKindV2) -> Self {
        match kind.source() {
            EvalRunEventSourceV2::Plan | EvalRunEventSourceV2::Journal => Self::Committed,
            EvalRunEventSourceV2::Provisional | EvalRunEventSourceV2::Observer => Self::Provisional,
        }
    }
}

/// Why a frame never reached the consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalRunDropReason {
    /// The bounded transport was full — the consumer stopped draining.
    Full,
    /// The consumer end is gone.
    Disconnected,
    /// The producer's journal authority refused the frame (including a
    /// provisional fact the journal's close has superseded, and a frame that
    /// failed the contract's own validation at encode).
    Refused,
    /// The frame exceeded the contract's frame bound at encode.
    Oversized,
}

/// Where a producer's frames go.
///
/// Called from the scheduler thread and from every worker thread, so
/// implementations are `Send + Sync` and must return promptly without
/// blocking (a bounded, drop-on-backlog queue is the expected shape). A sink
/// never fails a suite: an unwritable sink is an observation loss, and it is
/// counted with its class and reason so the consumer keeps its repair
/// semantics — committed-class losses are repairable from the journal,
/// provisional-class losses are typed gaps.
pub trait EvalRunEventSink: Send + Sync {
    /// Accept one encoded `EvalRunEventV2` frame. `class` is the frame's
    /// repair class ([`EvalRunDropClass::of`]): the sink's drop accounting
    /// needs it up front, because a dropped frame's bytes are gone.
    fn emit(&self, frame: String, class: EvalRunDropClass);

    /// Report a frame the producer dropped before handoff — one its journal
    /// authority refused or one that could not be encoded within the
    /// contract's bound — so the drop accounting sees every loss, not only
    /// losses inside the transport.
    fn note_dropped(&self, class: EvalRunDropClass, reason: EvalRunDropReason);
}

/// A read-only view of one generation's validated journal prefix.
///
/// Built from records the suite has already validated (a `read_journal`/
/// `reopen` prefix, or records the observer received after their durable
/// sync), so it is a projection of the journal's committed view and never a
/// second source of truth: it holds no file handle, takes no lock of its own,
/// writes nothing, and answers from a dense vector index.
#[derive(Debug)]
pub struct JournalPrefixAuthority {
    generation: Option<u32>,
    records: Vec<EvalJournalEvent>,
    repetitions: Vec<RepetitionKey>,
    /// The same plan order as `repetitions`, indexed for membership. Admission
    /// asks "is this trial planned?" once per provisional fact — once per model
    /// call — so the answer must not be a scan of the whole plan.
    planned: BTreeSet<RepetitionKey>,
    is_closed: bool,
}

impl JournalPrefixAuthority {
    /// A view over one generation's validated records and the admitted plan
    /// order.
    ///
    /// The generation is the replayed prefix's own `Opened` record; a prefix
    /// without one has admitted no generation.
    #[must_use]
    pub fn new(records: &[EvalJournalRecord], trials: &[RepetitionKey]) -> Self {
        let generation = records.first().and_then(|record| match &record.event {
            EvalJournalEvent::Opened { generation, .. } => Some(*generation),
            _ => None,
        });
        let is_closed = records
            .iter()
            .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }));
        Self {
            generation,
            records: records.iter().map(|record| record.event.clone()).collect(),
            repetitions: trials.to_vec(),
            planned: trials.iter().cloned().collect(),
            is_closed,
        }
    }

    /// Extend the prefix with one freshly committed record.
    ///
    /// The producer calls this after the record's durable sync, so the view
    /// and the authority advance together and a live fact's named position
    /// resolves against a record the journal actually holds.
    fn push(&mut self, event: EvalJournalEvent) {
        if matches!(event, EvalJournalEvent::Closed { .. }) {
            self.is_closed = true;
        }
        self.records.push(event);
    }
}

impl EvalJournalAuthority for JournalPrefixAuthority {
    fn generation(&self) -> Option<u32> {
        self.generation
    }

    fn is_closed(&self) -> bool {
        self.is_closed
    }

    fn committed_at(&self, seq: u64) -> Option<&EvalJournalEvent> {
        self.records.get(usize::try_from(seq).ok()?)
    }

    fn planned_repetitions(&self) -> &[RepetitionKey] {
        &self.repetitions
    }

    fn is_trial_planned(&self, trial: &RepetitionKey) -> bool {
        self.planned.contains(trial)
    }
}

/// The per-trial cumulative model-call activity a wire sample carries.
#[derive(Clone, Copy, Debug, Default)]
struct ActivityTotals {
    calls: u32,
    failed_calls: u32,
    input_tokens: u64,
    output_tokens: u64,
    last_latency_ns: Option<u64>,
}

/// The next revision of each revisable observation stream.
#[derive(Debug, Default)]
struct Streams {
    progress: u64,
    sources: u64,
    images: u64,
    admission: u64,
    trials: BTreeMap<TrialKey, TrialStreams>,
}

/// One trial's revisable streams (its stage, its cumulative activity, and
/// its settled-call stream).
#[derive(Clone, Copy, Debug, Default)]
struct TrialStreams {
    stage: u64,
    activity: u64,
    call: u64,
}

/// The producer's mutable state: one short lock per callback.
#[derive(Debug)]
struct Inner {
    authority: JournalPrefixAuthority,
    /// The generation's next dense journal position.
    next_seq: u64,
    /// The committed-journal reducer behind `progress`.
    state: ProgressState,
    /// The run's global frame sequence.
    sequence: u64,
    streams: Streams,
    activity: BTreeMap<TrialKey, ActivityTotals>,
    /// The producer stopped trusting its inputs; no further fact is emitted.
    is_failed: bool,
}

/// The suite's `EvalRunEventV2` producer.
///
/// One producer serves both observer traits, exactly as the private
/// translator does, so a pass attaches it in place of (or beside) that
/// translator.
pub struct EvalRunEventProducer {
    sink: Arc<dyn EvalRunEventSink>,
    eval_run_id: String,
    subtitle: Option<String>,
    inner: Mutex<Inner>,
}

impl EvalRunEventProducer {
    /// A producer emitting `eval_run_id`'s frames to `sink`.
    ///
    /// `eval_run_id` is the observed run's identity: one opaque, bounded
    /// string per run — the local CLI dashboard binds the run directory it
    /// observes, a serving edge binds the plan digest it admits — and
    /// `subtitle` is the presenter's one-line identity, which the suite
    /// itself does not know.
    #[must_use]
    pub fn new(
        sink: Arc<dyn EvalRunEventSink>,
        eval_run_id: String,
        subtitle: Option<String>,
    ) -> Self {
        Self {
            sink,
            eval_run_id,
            subtitle,
            inner: Mutex::new(Inner {
                authority: JournalPrefixAuthority::new(&[], &[]),
                next_seq: 0,
                state: ProgressState::new(&[]),
                sequence: 0,
                streams: Streams::default(),
                activity: BTreeMap::new(),
                is_failed: false,
            }),
        }
    }

    /// A preparation or execution step started.
    pub fn phase(&self, phase: EvalRunPrepPhaseV2) {
        self.forward(|inner, sequence, eval_run_id| {
            EvalRunEventV2::Phase(EvalRunPhaseV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Phase,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: None,
                phase,
            })
        });
    }

    /// Cumulative source acquisition.
    pub fn sources(&self, completed: u32, total: u32) {
        self.forward(|inner, sequence, eval_run_id| {
            inner.streams.sources += 1;
            EvalRunEventV2::SourcesProgress(EvalRunSourcesProgressV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::SourcesProgress,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(inner.streams.sources),
                completed,
                total,
            })
        });
    }

    /// Cumulative image preparation.
    pub fn images(&self, settled: u32, reused: u32, failed: u32, total: u32) {
        self.forward(|inner, sequence, eval_run_id| {
            inner.streams.images += 1;
            EvalRunEventV2::ImagesProgress(EvalRunImagesProgressV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::ImagesProgress,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(inner.streams.images),
                settled,
                reused,
                failed,
                total,
            })
        });
    }

    /// Build, admit and encode one frame under the lock, then hand it to the
    /// sink. A frame the authority refuses, or one that cannot be encoded, is
    /// dropped: observation loss, never a suite failure.
    fn forward(&self, build: impl FnOnce(&mut Inner, u64, String) -> EvalRunEventV2) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let sequence = inner.sequence;
        let event = build(&mut inner, sequence, self.eval_run_id.clone());
        inner.sequence += 1;
        emit(&self.sink, &inner.authority, &event);
    }

    /// Rebuild the authority from the pass's validated prefix and reset every
    /// derived counter. Called once per pass, before any frame.
    fn reseed(&self, inner: &mut Inner, trials: &[RepetitionKey], records: &[EvalJournalRecord]) {
        inner.authority = JournalPrefixAuthority::new(records, trials);
        inner.next_seq = records.len() as u64;
        inner.state = ProgressState::new(trials);
        inner.sequence = 0;
        inner.streams = Streams::default();
        inner.activity.clear();
        inner.is_failed = false;
    }

    /// Stop trusting the inputs, exactly as the private translator does, and
    /// say so once on the wire.
    fn fail(&self, inner: &mut Inner) {
        if inner.is_failed {
            return;
        }
        inner.is_failed = true;
        let sequence = inner.sequence;
        inner.sequence += 1;
        let event = EvalRunEventV2::ObservationUnavailable(EvalRunObservationUnavailableV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::ObservationUnavailable,
            sequence,
            eval_run_id: self.eval_run_id.clone(),
            generation: inner.authority.generation.unwrap_or(0),
            observed_at_ns: UNSTAMPED_NS,
            journal_seq: None,
            revision: None,
            reason: "journal state mismatch".to_owned(),
        });
        emit(&self.sink, &inner.authority, &event);
    }

    /// The wire fact the committed record at `seq` becomes.
    ///
    /// Every committed record maps: the explicitly rendered variants to their
    /// kinds, and any record the envelope does not map to
    /// `lifecycle_record_unprojected`, which keeps the record's journal
    /// position and committed authority rather than dropping it. The fact is
    /// derived from the authority's own committed record, never from a
    /// caller's copy: what the frame names is what the journal holds.
    fn derived(&self, inner: &Inner, seq: u64, is_replayed: bool) -> Option<EvalRunEventV2> {
        let generation = inner.authority.generation?;
        let event = inner.authority.committed_at(seq)?;
        let sequence = inner.sequence;
        let eval_run_id = self.eval_run_id.clone();
        let journal_seq = Some(seq);
        let common = || (sequence, eval_run_id, generation, journal_seq);
        Some(match event {
            EvalJournalEvent::Opened {
                plan_digest,
                comparability_key,
                aiperf,
                ..
            } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::GenerationOpened(EvalRunGenerationOpenedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::GenerationOpened,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    plan_digest: plan_digest.clone(),
                    comparability_key: comparability_key.clone(),
                    aiperf: aiperf.clone(),
                })
            }
            EvalJournalEvent::TrialStarted { key, verify_only } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::TrialStarted(EvalRunTrialStartedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::TrialStarted,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    trial: key.clone(),
                    is_verify_only: *verify_only,
                    is_replayed,
                })
            }
            EvalJournalEvent::AgentStageSealed {
                key,
                trajectory_sha256,
            } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::AgentStageSealed(EvalRunAgentStageSealedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::AgentStageSealed,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    trial: key.clone(),
                    trajectory_sha256: trajectory_sha256.clone(),
                })
            }
            EvalJournalEvent::TrialFinished {
                key,
                classification,
                reward,
                record,
                trajectory_sha256,
                stop,
                frozen_patch,
                session_retire_errors,
            } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::TrialFinished(EvalRunTrialFinishedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::TrialFinished,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    trial: key.clone(),
                    classification: *classification,
                    reward: *reward,
                    record: record.clone(),
                    trajectory_sha256: trajectory_sha256.clone(),
                    stop: *stop,
                    frozen_patch: *frozen_patch,
                    session_retire_errors: *session_retire_errors,
                    is_replayed,
                })
            }
            EvalJournalEvent::TrialRetry {
                key,
                cause,
                verify_only,
            } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::TrialRetry(EvalRunTrialRetryV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::TrialRetry,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    trial: key.clone(),
                    cause: *cause,
                    is_verify_only: *verify_only,
                })
            }
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id,
                class,
            } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::ProfileAborted(EvalRunProfileAbortedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::ProfileAborted,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    endpoint_profile_id: endpoint_profile_id.clone(),
                    class: *class,
                })
            }
            EvalJournalEvent::Closed { complete } => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::Closed(EvalRunClosedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::Closed,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    is_complete: *complete,
                })
            }
            // A record the envelope does not map explicitly (the step
            // records) keeps its journal position and committed authority as
            // an unprojected lifecycle record; it is never dropped.
            unprojected @ (EvalJournalEvent::StepAgentRecorded { .. }
            | EvalJournalEvent::StepSealed { .. }
            | EvalJournalEvent::StepClosed { .. }) => {
                let (sequence, eval_run_id, generation, journal_seq) = common();
                EvalRunEventV2::LifecycleRecordUnprojected(EvalRunLifecycleRecordUnprojectedV2 {
                    protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                    event: EvalRunEventKindV2::LifecycleRecordUnprojected,
                    sequence,
                    eval_run_id,
                    generation,
                    observed_at_ns: UNSTAMPED_NS,
                    journal_seq,
                    revision: None,
                    record_kind: unprojected.kind_tag().to_owned(),
                })
            }
        })
    }

    /// The committed-journal progress aggregate over the prefix so far.
    fn progress(&self, inner: &mut Inner) -> EvalRunEventV2 {
        inner.streams.progress += 1;
        let snapshot = inner.state.snapshot();
        let counts = EvalRunCountsV2 {
            repetitions: u32::try_from(snapshot.counts.repetitions).unwrap_or(u32::MAX),
            scored: u32::try_from(snapshot.counts.scored).unwrap_or(u32::MAX),
            passed: u32::try_from(snapshot.counts.passed).unwrap_or(u32::MAX),
            excluded: u32::try_from(snapshot.counts.excluded).unwrap_or(u32::MAX),
            unscored: u32::try_from(snapshot.counts.unscored).unwrap_or(u32::MAX),
            infrastructure_failed: u32::try_from(snapshot.counts.infrastructure_failed)
                .unwrap_or(u32::MAX),
            harness_fault: u32::try_from(snapshot.counts.harness_fault).unwrap_or(u32::MAX),
            not_run: u32::try_from(snapshot.counts.not_run).unwrap_or(u32::MAX),
        };
        EvalRunEventV2::Progress(EvalRunProgressV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::Progress,
            sequence: inner.sequence,
            eval_run_id: self.eval_run_id.clone(),
            generation: inner.authority.generation.unwrap_or(0),
            observed_at_ns: UNSTAMPED_NS,
            // The highest committed position this aggregate covers.
            journal_seq: Some(inner.next_seq.saturating_sub(1)),
            revision: Some(inner.streams.progress),
            counts,
            pending_repetitions: u32::try_from(snapshot.pending_repetitions).unwrap_or(u32::MAX),
            active_trials: u32::try_from(snapshot.active_trials).unwrap_or(u32::MAX),
            finished_repetitions: u32::try_from(snapshot.finished_repetitions).unwrap_or(u32::MAX),
            retry_trials: u32::try_from(snapshot.retry_trials).unwrap_or(u32::MAX),
            complete: snapshot.complete,
        })
    }

    /// Reduce one committed record. `false` when the reducer refused it, which
    /// stops the producer exactly as it stops the private translator.
    fn reduce(&self, inner: &mut Inner, event: &EvalJournalEvent) -> bool {
        if inner.state.apply(event).is_err() {
            self.fail(inner);
            return false;
        }
        true
    }

    /// Emit the fact derived from the committed record at `seq`.
    fn emit_derived(&self, inner: &mut Inner, seq: u64, is_replayed: bool) {
        if let Some(event) = self.derived(inner, seq, is_replayed) {
            inner.sequence += 1;
            emit(&self.sink, &inner.authority, &event);
        }
    }

    /// Emit the refreshed progress aggregate over the prefix so far.
    fn observe_progress(&self, inner: &mut Inner) {
        let progress = self.progress(inner);
        inner.sequence += 1;
        emit(&self.sink, &inner.authority, &progress);
    }
}

/// Build, admit and encode one frame, then hand it to the sink.
///
/// Admission is the contract's invariant: the producer never emits a fact
/// that contradicts the committed journal. A `JournalNotOpened` refusal is
/// benign for a fact that carries no journal position — there is nothing yet
/// to contradict — and every other refusal is an observation loss. Every
/// producer-side loss is reported to the sink with its repair class and
/// reason, so the transport's drop accounting sees losses the transport
/// itself never saw.
fn emit(
    sink: &Arc<dyn EvalRunEventSink>,
    authority: &JournalPrefixAuthority,
    event: &EvalRunEventV2,
) {
    let class = EvalRunDropClass::of(event.kind());
    if authority.generation().is_some()
        && let Err(error) = event.admit(authority)
    {
        tracing::debug!(
            kind = event.kind().as_str(),
            conflict = %error,
            "dropping an eval run event the journal authority refused"
        );
        sink.note_dropped(class, EvalRunDropReason::Refused);
        return;
    }
    match event.encode() {
        Ok(frame) => sink.emit(frame, class),
        Err(error) => {
            tracing::debug!(
                kind = event.kind().as_str(),
                %error,
                "dropping an eval run event that could not be encoded"
            );
            sink.note_dropped(
                class,
                match error {
                    EvalRunEventError::Oversize { .. } => EvalRunDropReason::Oversized,
                    // A frame the producer built that fails the contract's own
                    // validation or serialization is refused by the contract.
                    _ => EvalRunDropReason::Refused,
                },
            );
        }
    }
}

impl EvalRunProgress for EvalRunEventProducer {
    fn replay(
        &self,
        trials: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.reseed(&mut inner, trials, records);
        // The plan first: every later fact references a planned repetition.
        let mut profiles: Vec<String> = Vec::new();
        for trial in trials {
            if !profiles.contains(&trial.endpoint_profile_id) {
                profiles.push(trial.endpoint_profile_id.clone());
            }
        }
        let plan = EvalRunEventV2::Plan(EvalRunPlanV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::Plan,
            sequence: inner.sequence,
            eval_run_id: self.eval_run_id.clone(),
            generation: inner.authority.generation.unwrap_or(0),
            observed_at_ns: UNSTAMPED_NS,
            journal_seq: None,
            revision: None,
            subtitle: self.subtitle.clone(),
            profiles,
            repetitions: trials.to_vec(),
            concurrency: u32::try_from(concurrency).unwrap_or(u32::MAX),
            is_regrade: !history.is_empty(),
        });
        inner.sequence += 1;
        emit(&self.sink, &inner.authority, &plan);
        // The reducer validates every generation in journal order, exactly as
        // the private translator does, but a frame is emitted only for the
        // generation the authority admits — see the module's regrade note.
        let generations = history
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(records));
        for (index, generation) in generations.enumerate() {
            let is_current = index == history.len();
            for (position, record) in generation.iter().enumerate() {
                if record.seq != position as u64 || !self.reduce(&mut inner, &record.event) {
                    self.fail(&mut inner);
                    return;
                }
                if is_current {
                    self.emit_derived(&mut inner, record.seq, true);
                }
            }
        }
        self.observe_progress(&mut inner);
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.is_failed {
            return;
        }
        if seq != inner.next_seq || !self.reduce(&mut inner, &event) {
            self.fail(&mut inner);
            return;
        }
        inner.next_seq += 1;
        // The authority advances with the journal before the fact is derived,
        // so the frame names a position the committed prefix really holds.
        inner.authority.push(event);
        self.emit_derived(&mut inner, seq, false);
        self.observe_progress(&mut inner);
    }
}

impl EvalRunLive for EvalRunEventProducer {
    fn stage(&self, key: &TrialKey, stage: TrialStage) {
        self.forward(|inner, sequence, eval_run_id| {
            let streams = inner.streams.trials.entry(key.clone()).or_default();
            streams.stage += 1;
            EvalRunEventV2::TrialStage(EvalRunTrialStageV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialStage,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(streams.stage),
                trial: key.clone(),
                stage,
            })
        });
    }

    fn budget(&self, key: &TrialKey, budget: TrialBudgetObservation) {
        self.forward(|inner, sequence, eval_run_id| {
            EvalRunEventV2::TrialBudget(EvalRunTrialBudgetV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialBudget,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: None,
                trial: key.clone(),
                model_calls: budget.model_calls,
                wall_time_ns: budget
                    .wall_time
                    .and_then(|wall| u64::try_from(wall.as_nanos()).ok()),
            })
        });
    }

    fn model_call(&self, key: &TrialKey, call: ModelCallObservation) {
        // Every settled call is a distinct per-call fact, issued or not: a
        // call settled before issue never reached the endpoint, so it is
        // reported with `is_issued: false` — and never counted against the
        // call ceiling in the cumulative sample below. Usage is genuine only
        // when the call completed AND a nonzero field establishes the
        // provider reported it: `ModelCallObservation` leaves usage zeroed
        // for every other outcome, and the request plane zero-defaults
        // missing fields, so a completed call with all-zero usage carries
        // unknown usage. Unknown is never reported as zero — the same
        // presence rule the observe adapter's `model_call` applies.
        let usage = (call.is_completed
            && (call.prompt_tokens > 0
                || call.cached_prompt_tokens > 0
                || call.completion_tokens > 0))
            .then_some(EvalRunSettledUsageV2 {
                prompt_tokens: call.prompt_tokens,
                cached_prompt_tokens: call.cached_prompt_tokens,
                completion_tokens: call.completion_tokens,
            });
        self.forward(|inner, sequence, eval_run_id| {
            let streams = inner.streams.trials.entry(key.clone()).or_default();
            streams.call += 1;
            EvalRunEventV2::TrialCall(EvalRunTrialCallV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialCall,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(streams.call),
                trial: key.clone(),
                is_issued: call.is_issued,
                is_completed: call.is_completed,
                latency_ns: call
                    .latency
                    .and_then(|latency| u64::try_from(latency.as_nanos()).ok()),
                time_to_first_token_ns: call
                    .time_to_first_token
                    .and_then(|ttft| u64::try_from(ttft.as_nanos()).ok()),
                usage,
            })
        });
        if !call.is_issued {
            return;
        }
        self.forward(|inner, sequence, eval_run_id| {
            let totals = inner.activity.entry(key.clone()).or_default();
            totals.calls = totals.calls.saturating_add(1);
            if call.is_completed {
                totals.input_tokens = totals.input_tokens.saturating_add(call.prompt_tokens);
                totals.output_tokens = totals.output_tokens.saturating_add(call.completion_tokens);
                if let Some(latency) = call.latency {
                    totals.last_latency_ns = u64::try_from(latency.as_nanos()).ok();
                }
            } else {
                totals.failed_calls = totals.failed_calls.saturating_add(1);
                // A failed call has no latency; never repeat the previous one
                // as a fresh sample.
                totals.last_latency_ns = None;
            }
            let streams = inner.streams.trials.entry(key.clone()).or_default();
            streams.activity += 1;
            EvalRunEventV2::TrialActivity(EvalRunTrialActivityV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialActivity,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(streams.activity),
                trial: key.clone(),
                calls: totals.calls,
                failed_calls: totals.failed_calls,
                input_tokens: totals.input_tokens,
                output_tokens: totals.output_tokens,
                last_latency_ns: totals.last_latency_ns,
            })
        });
    }

    fn admission_paused(&self, is_paused: bool) {
        self.forward(|inner, sequence, eval_run_id| {
            inner.streams.admission += 1;
            EvalRunEventV2::AdmissionPaused(EvalRunAdmissionPausedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::AdmissionPaused,
                sequence,
                eval_run_id,
                generation: inner.authority.generation.unwrap_or(0),
                observed_at_ns: UNSTAMPED_NS,
                journal_seq: None,
                revision: Some(inner.streams.admission),
                is_paused,
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::classification::TrialClassification;
    use crate::model::report::vocabulary::Authority;
    use crate::model::wire::eval_run::event::{
        EvalRunEventKindV2, EvalRunTrialFinishedV2, EvalRunTrialStageV2, EvalRunTrialStartedV2,
        JournalConflict, decode_eval_run_event,
    };
    use crate::model::wire::journal::JOURNAL_SCHEMA;
    use crate::model::wire::trial::identity::RunRelativePath;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use std::time::Duration;

    const RUN: &str = "run-abc";

    /// A sink that keeps every frame it is handed and every producer-side
    /// drop it is told about.
    #[derive(Default)]
    struct Frames {
        frames: Mutex<Vec<String>>,
        drops: Mutex<Vec<(EvalRunDropClass, EvalRunDropReason)>>,
    }

    impl Frames {
        fn frames(&self) -> Vec<String> {
            self.frames
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        fn drops(&self) -> Vec<(EvalRunDropClass, EvalRunDropReason)> {
            self.drops
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        fn kinds(&self) -> Vec<EvalRunEventKindV2> {
            self.frames()
                .iter()
                .map(|frame| {
                    decode_eval_run_event(frame.as_bytes())
                        .expect("every emitted frame decodes")
                        .kind()
                })
                .collect()
        }
    }

    impl EvalRunEventSink for Frames {
        fn emit(&self, frame: String, _class: EvalRunDropClass) {
            self.frames
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(frame);
        }

        fn note_dropped(&self, class: EvalRunDropClass, reason: EvalRunDropReason) {
            self.drops
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((class, reason));
        }
    }

    fn trial(task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        }
    }

    fn key(task: &str, index: u32) -> TrialKey {
        TrialKey {
            repetition: trial(task),
            trial_index: index,
        }
    }

    fn record(seq: u64, event: EvalJournalEvent) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "d".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "fixture".to_owned(),
        }
    }

    fn started(task: &str, index: u32, verify_only: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialStarted {
            key: key(task, index),
            verify_only,
        }
    }

    fn finished(task: &str, index: u32, passed: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, index),
            classification: TrialClassification::Scored {
                passed,
                authority: Authority::AiperfVerified,
            },
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("trials/p/t/verification.json").expect("safe"),
            trajectory_sha256: None,
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
        }
    }

    /// The committed prefix a pass holds: opened, one trial started and
    /// finished, then closed.
    fn prefix() -> Vec<EvalJournalRecord> {
        vec![
            record(0, opened(0)),
            record(1, started("alpha", 0, false)),
            record(2, finished("alpha", 0, true)),
            record(3, EvalJournalEvent::Closed { complete: true }),
        ]
    }

    fn wire_started(journal_seq: u64, verify_only: bool) -> EvalRunEventV2 {
        EvalRunEventV2::TrialStarted(EvalRunTrialStartedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialStarted,
            sequence: 0,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: UNSTAMPED_NS,
            journal_seq: Some(journal_seq),
            revision: None,
            trial: key("alpha", 0),
            is_verify_only: verify_only,
            is_replayed: false,
        })
    }

    fn wire_finished(journal_seq: u64, passed: bool) -> EvalRunEventV2 {
        EvalRunEventV2::TrialFinished(EvalRunTrialFinishedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialFinished,
            sequence: 0,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: UNSTAMPED_NS,
            journal_seq: Some(journal_seq),
            revision: None,
            trial: key("alpha", 0),
            classification: TrialClassification::Scored {
                passed,
                authority: Authority::AiperfVerified,
            },
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("trials/p/t/verification.json").expect("safe"),
            trajectory_sha256: None,
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
            is_replayed: false,
        })
    }

    fn wire_stage(task: &str) -> EvalRunEventV2 {
        EvalRunEventV2::TrialStage(EvalRunTrialStageV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialStage,
            sequence: 0,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: UNSTAMPED_NS,
            journal_seq: None,
            revision: Some(1),
            trial: key(task, 0),
            stage: TrialStage::Agent,
        })
    }

    #[test]
    fn the_authority_answers_from_the_validated_prefix_it_was_built_over() {
        let trials = vec![trial("alpha"), trial("beta")];
        let authority = JournalPrefixAuthority::new(&prefix(), &trials);
        assert_eq!(authority.generation(), Some(0));
        assert!(authority.is_closed());
        assert_eq!(authority.planned_repetitions(), trials.as_slice());
        assert!(matches!(
            authority.committed_at(2),
            Some(EvalJournalEvent::TrialFinished { .. })
        ));
        assert!(authority.committed_at(4).is_none());

        // A prefix without an `Opened` has admitted no generation at all.
        let unopened =
            JournalPrefixAuthority::new(&[record(0, finished("alpha", 0, true))], &trials);
        assert_eq!(unopened.generation(), None);
    }

    /// The invariant the contract crate documents, over the journal owner's
    /// real committed view: a wire fact that contradicts the journal is
    /// refused, and one that agrees with it is admitted.
    #[test]
    fn the_authority_refuses_a_wire_fact_contradicting_the_committed_journal() {
        let authority = JournalPrefixAuthority::new(&prefix(), &[trial("alpha"), trial("beta")]);
        wire_finished(2, true)
            .admit(&authority)
            .expect("a fact agreeing with the committed terminal is admitted");
        wire_started(1, false)
            .admit(&authority)
            .expect("a fact agreeing with the committed start is admitted");

        // The journal committed a pass; a wire frame claiming a failure for
        // the same position cannot override it.
        assert_eq!(
            wire_finished(2, false).admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "trial_finished",
                seq: 2,
            })
        );
        // Nor can it misreport the committed start's verify-only flag.
        assert_eq!(
            wire_started(1, true).admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "trial_started",
                seq: 1,
            })
        );
        // A position the journal does not hold.
        assert_eq!(
            wire_finished(9, true).admit(&authority),
            Err(JournalConflict::JournalPositionAbsent { seq: 9 })
        );
        // A position holding a different record.
        assert_eq!(
            wire_started(2, false).admit(&authority),
            Err(JournalConflict::JournalKindMismatch {
                kind: "trial_started",
                seq: 2,
                found: "trial_finished",
            })
        );
        // Another generation.
        let mut foreign = wire_finished(2, true);
        let EvalRunEventV2::TrialFinished(event) = &mut foreign else {
            panic!("trial_finished")
        };
        event.generation = 1;
        assert_eq!(
            foreign.admit(&authority),
            Err(JournalConflict::GenerationMismatch {
                wire: 1,
                journal: 0,
            })
        );
        // A provisional fact after the close, which the close supersedes.
        assert_eq!(
            wire_stage("alpha").admit(&authority),
            Err(JournalConflict::ProvisionalAfterClose {
                kind: "trial_stage",
            })
        );
        // A provisional fact for a trial the admitted plan does not hold.
        let open = JournalPrefixAuthority::new(&prefix()[..3], &[trial("alpha")]);
        assert_eq!(
            wire_stage("gamma").admit(&open),
            Err(JournalConflict::TrialNotAdmitted {
                kind: "trial_stage",
            })
        );
    }

    #[test]
    fn the_producer_emits_one_decodable_frame_per_observation() {
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(
            sink.clone(),
            RUN.to_owned(),
            Some("swebench-verified · gpt-x".to_owned()),
        );
        let trials = vec![trial("alpha"), trial("beta")];
        producer.replay(&trials, 4, &[], &prefix()[..2]);
        producer.stage(&key("alpha", 0), TrialStage::Agent);
        producer.budget(
            &key("alpha", 0),
            TrialBudgetObservation {
                model_calls: Some(200),
                wall_time: Some(Duration::from_secs(1800)),
            },
        );
        producer.model_call(
            &key("alpha", 0),
            ModelCallObservation {
                is_issued: true,
                is_completed: true,
                latency: Some(Duration::from_millis(1500)),
                time_to_first_token: Some(Duration::from_millis(200)),
                prompt_tokens: 100,
                cached_prompt_tokens: 0,
                completion_tokens: 10,
            },
        );
        // A call settled before issue never reached the endpoint.
        producer.model_call(&key("alpha", 0), ModelCallObservation::default());
        producer.admission_paused(true);
        producer.phase(EvalRunPrepPhaseV2::Images);
        producer.sources(7, 12);
        producer.images(9, 6, 1, 12);
        producer.appended(2, finished("alpha", 0, true));
        producer.appended(3, EvalJournalEvent::Closed { complete: true });

        assert_eq!(
            sink.kinds(),
            vec![
                EvalRunEventKindV2::Plan,
                EvalRunEventKindV2::GenerationOpened,
                EvalRunEventKindV2::TrialStarted,
                EvalRunEventKindV2::Progress,
                EvalRunEventKindV2::TrialStage,
                EvalRunEventKindV2::TrialBudget,
                // One per-call fact per settled call, issued or not, then the
                // cumulative sample for the issued one.
                EvalRunEventKindV2::TrialCall,
                EvalRunEventKindV2::TrialActivity,
                EvalRunEventKindV2::TrialCall,
                EvalRunEventKindV2::AdmissionPaused,
                EvalRunEventKindV2::Phase,
                EvalRunEventKindV2::SourcesProgress,
                EvalRunEventKindV2::ImagesProgress,
                EvalRunEventKindV2::TrialFinished,
                EvalRunEventKindV2::Progress,
                EvalRunEventKindV2::Closed,
                EvalRunEventKindV2::Progress,
            ]
        );
        assert!(
            sink.drops().is_empty(),
            "a healthy pass reports no drops: {:?}",
            sink.drops()
        );
        // The plan frame carries the presenter's identity and the admitted
        // membership, and the replayed prefix is marked as such.
        let plan = decode_eval_run_event(sink.frames()[0].as_bytes()).expect("decodes");
        let EvalRunEventV2::Plan(plan) = plan else {
            panic!("plan")
        };
        assert_eq!(plan.subtitle.as_deref(), Some("swebench-verified · gpt-x"));
        assert_eq!(plan.repetitions, trials);
        assert_eq!(plan.profiles, vec!["p".to_owned()]);
        assert_eq!(plan.concurrency, 4);
        assert!(!plan.is_regrade);
        let replayed = decode_eval_run_event(sink.frames()[2].as_bytes()).expect("decodes");
        let EvalRunEventV2::TrialStarted(replayed) = replayed else {
            panic!("trial_started")
        };
        assert!(
            replayed.is_replayed,
            "a replayed prefix carries no live timing"
        );
        // The live facts carry the plan's frame order and the run's identity.
        for frame in sink.frames() {
            let event = decode_eval_run_event(frame.as_bytes()).expect("decodes");
            assert_eq!(event.eval_run_id(), RUN);
            assert_eq!(event.generation(), 0);
        }
    }

    #[test]
    fn the_producer_drops_a_provisional_fact_the_journal_cannot_admit() {
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(sink.clone(), RUN.to_owned(), None);
        producer.replay(&[trial("alpha")], 1, &[], &prefix()[..2]);
        let before = sink.kinds();
        // A trial of a repetition the admitted plan does not hold.
        producer.stage(&key("gamma", 0), TrialStage::Agent);
        assert_eq!(
            sink.kinds(),
            before,
            "an unplanned trial is never presented"
        );
        // The refusal is a reported producer-side drop, classed provisional:
        // the journal has no record of it, so there is nothing to repair.
        assert_eq!(
            sink.drops(),
            vec![(EvalRunDropClass::Provisional, EvalRunDropReason::Refused)]
        );
        // A provisional fact after the close.
        producer.appended(2, finished("alpha", 0, true));
        producer.appended(3, EvalJournalEvent::Closed { complete: true });
        let closed = sink.kinds();
        producer.stage(&key("alpha", 0), TrialStage::Agent);
        producer.admission_paused(true);
        // The CLI's own last step is a phase, and the close supersedes it
        // exactly as it supersedes the other provisional facts: the suite's
        // observation window ends at its close.
        producer.phase(EvalRunPrepPhaseV2::Report);
        assert_eq!(
            sink.kinds(),
            closed,
            "the close supersedes a later provisional fact"
        );
        assert_eq!(
            sink.drops().len(),
            4,
            "each superseded provisional fact is a counted, classed drop: {:?}",
            sink.drops()
        );
        assert!(
            sink.drops()
                .iter()
                .all(|drop| *drop == (EvalRunDropClass::Provisional, EvalRunDropReason::Refused))
        );
    }

    #[test]
    fn the_producer_stops_trusting_an_out_of_order_prefix_and_says_so() {
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(sink.clone(), RUN.to_owned(), None);
        producer.replay(&[trial("alpha")], 1, &[], &prefix()[..2]);
        // A gap in the dense journal order: the producer stops, exactly as the
        // private translator's `Unavailable` does.
        producer.appended(9, finished("alpha", 0, true));
        assert_eq!(
            sink.kinds().last(),
            Some(&EvalRunEventKindV2::ObservationUnavailable)
        );
        let after = sink.kinds();
        producer.appended(2, finished("alpha", 0, true));
        assert_eq!(
            sink.kinds(),
            after,
            "a failed producer emits nothing further"
        );
    }

    #[test]
    fn a_regrade_plan_announces_itself_and_observes_only_the_current_generation() {
        let sink = Arc::new(Frames::default());
        let producer = EvalRunEventProducer::new(sink.clone(), RUN.to_owned(), None);
        let history = vec![prefix()];
        let current = vec![record(0, opened(1)), record(1, started("alpha", 0, true))];
        producer.replay(&[trial("alpha")], 1, &history, &current);
        let plan = decode_eval_run_event(sink.frames()[0].as_bytes()).expect("decodes");
        let EvalRunEventV2::Plan(plan) = plan else {
            panic!("plan")
        };
        assert!(plan.is_regrade);
        // The retained prior generation is not re-emitted: the authority
        // admits one generation only.
        assert_eq!(
            sink.kinds(),
            vec![
                EvalRunEventKindV2::Plan,
                EvalRunEventKindV2::GenerationOpened,
                EvalRunEventKindV2::TrialStarted,
                EvalRunEventKindV2::Progress,
            ]
        );
        let opened = decode_eval_run_event(sink.frames()[1].as_bytes()).expect("decodes");
        assert_eq!(opened.generation(), 1);
        assert_eq!(opened.journal_seq(), Some(0));
        let started = decode_eval_run_event(sink.frames()[2].as_bytes()).expect("decodes");
        assert_eq!(started.generation(), 1);
        assert_eq!(started.journal_seq(), Some(1));
    }
}
