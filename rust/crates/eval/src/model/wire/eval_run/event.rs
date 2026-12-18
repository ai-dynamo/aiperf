// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `EvalRunEventV2`: one eval run's live facts on the protocol-v2 wire
//! discipline.
//!
//! The envelope is named for the run it observes — one eval run spanning
//! generations, repetitions and trials — in parallel with `RunEventV2` (one
//! benchmark run) and the sweep family. It lives here, beside the canonical
//! [`TrialKey`]/[`RepetitionKey`] identity it carries, rather than in
//! `aiperf_core::protocol`, whose closed `RunEventKindV2` has no eval trial
//! kinds and whose dependency boundary excludes eval payload semantics.
//!
//! # Wire discipline
//!
//! Every frame carries, in this order:
//!
//! - `protocol_version`, always [`EVAL_RUN_PROTOCOL_VERSION`]; any other
//!   version is refused rather than partially read;
//! - `event`, the typed [`EvalRunEventKindV2`] discriminator, from a closed
//!   vocabulary — an unknown or misspelled tag is refused;
//! - `sequence`, one global counter across **all** kinds of this run's
//!   incarnation (never a per-kind counter, never a process-global one across
//!   unrelated runs). Emission is ordered and strictly increasing; a
//!   coalescing transport may leave gaps, which are the only permitted loss;
//! - `eval_run_id` and `generation`, the observed run's identity and its
//!   journal generation (the observation incarnation). Transport sequence,
//!   journal position and generation are three distinct orderings and never
//!   substitute for one another;
//! - `observed_at_ns`, the producer's wall-clock Unix nanoseconds, distinct
//!   from the journal's own `at_ns` diagnostic and from any transport
//!   delivery cursor;
//! - `journal_seq` on every journal-derived kind: the validated journal
//!   position the fact was derived from. A journal-derived fact without one
//!   is refused, and so is a provisional fact that claims one;
//! - `revision` on every revisable observation stream (suite progress,
//!   source/image preparation, trial stage and activity, admission
//!   pause/resume): strictly increasing within its declared stream key, which
//!   each payload's documentation pins. A revisable kind without a revision
//!   is refused, and so is a singleton lifecycle fact that carries one;
//! - the kind's own payload, strictly decoded with `deny_unknown_fields`.
//!
//! Frames are bounded by [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`]; decoding checks
//! the bound before parsing, and [`EvalRunEventV2::encode`] refuses to emit an
//! over-bound frame. [`read_bounded_eval_run_frame`] is the newline-delimited
//! reader for the transport that will carry these frames, with the same
//! semantics as the protocol-v2 reader
//! (`aiperf_core::protocol::runner_v2::framing`); it is a mirror, not a
//! dependency, because `aiperf_core::protocol` is not in this crate's dependency
//! boundary. Hoisting one shared bounded-frame primitive to a lower owner is a
//! separate decision for the transport slice.
//!
//! # The journal stays authoritative
//!
//! These events are an **observation projection, never the record**. A wire
//! fact cannot append a journal record, schedule a trial, seal a result or
//! manufacture completion, and it can never override or repair a journal fact.
//! [`EvalRunEventV2::admit`] makes that executable: it admits a frame only
//! against an [`EvalJournalAuthority`] (the journal owner's committed view,
//! never a wire projection) and refuses a fact that contradicts it — a
//! journal-derived fact whose named position the journal does not hold, whose
//! committed record is a different event, or whose payload differs from that
//! record; a fact naming another generation; a provisional fact for a trial
//! the admitted plan does not hold; and any provisional fact arriving after
//! the journal closed, which the close authoritatively supersedes.
//!
//! # Kind vocabulary
//!
//! The vocabulary is derived from the facts the two eval live views already
//! show — the terminal page (the eval `dashboard` page renderer,
//! `aiperf::tui::eval::model::EvalEvent`) and the browser projection
//! (`aiperf.eval.observe/1`, `aiperf_eval::model::observe::payload`) — so no
//! kind exists that nothing renders and no rendered fact is missing:
//!
//! | Kind | Fact | Today's source |
//! | --- | --- | --- |
//! | `plan` | who and what is evaluated, and the admitted trial membership | `EvalEvent::Subtitle`, `EvalEvent::Plan`; `ObservationPayload::MembershipSeeded` |
//! | `generation_opened` | a journal generation opened (plan identity, comparability key, writer) | `ObservationPayload::GenerationOpened` |
//! | `progress` | committed-journal progress counters | `ProgressState`/`ProgressSnapshot` |
//! | `phase` | a preparation or execution step started | `EvalEvent::Phase` |
//! | `sources_progress` | cumulative source acquisition | `EvalEvent::Sources` |
//! | `images_progress` | cumulative image preparation | `EvalEvent::Images` |
//! | `trial_started` | a trial was admitted | `EvalEvent::Started`; `ObservationPayload::TrialStarted` |
//! | `agent_stage_sealed` | a trial's agent-stage evidence is durable | `ObservationPayload::AgentStageSealed` |
//! | `trial_stage` | a live trial entered a stage | `EvalEvent::Stage`; `ObservationPayload::TrialStageChanged` |
//! | `trial_budget` | a live trial's session budgets | `EvalEvent::Budget`; `ObservationPayload::TrialBudgetKnown` |
//! | `trial_activity` | a live trial's cumulative model-call activity | `EvalEvent::Activity` |
//! | `trial_call` | a live trial settled one model call | `ObservationPayload::ModelCallSettled` |
//! | `trial_finished` | a trial's terminal, with the journal record's full evidence fields | `EvalEvent::Finished`; `ObservationPayload::TrialFinished` |
//! | `trial_retry` | a finished trial will be retried | `EvalEvent::Retry`; `ObservationPayload::TrialRetry` |
//! | `profile_aborted` | an endpoint profile stopped admitting work | `EvalEvent::ProfileAborted`; `ObservationPayload::ProfileAborted` |
//! | `admission_paused` | the admission breaker paused or resumed | `EvalEvent::AdmissionPaused`; `ObservationPayload::AdmissionPaused` |
//! | `closed` | the journal closed (terminal) | `EvalEvent::Closed`; `ObservationPayload::GenerationClosed` |
//! | `lifecycle_record_unprojected` | a committed record no view maps explicitly, kept with its journal position | `ObservationPayload::LifecycleRecordUnprojected` |
//! | `observation_unavailable` | the observer stopped trusting its inputs | `EvalEvent::Unavailable` |
//!
//! Repetition completion is not a separate kind: the view derives a
//! repetition's status from the terminal of its latest trial (carried on the
//! canonical [`TrialKey`], which holds the [`RepetitionKey`]), from a retry
//! decision, and from the close — so a wire consumer derives it identically,
//! from the same three facts, rather than from a fourth that could disagree
//! with them. `progress` carries the committed per-repetition counters
//! for consumers that read the journal's own reduced view.

use std::borrow::Cow;
use std::io::BufRead;

use serde::{Deserialize, Serialize};

use crate::model::report::classification::TrialClassification;
use aiperf_core::model::agent::stop::AgentStopReason;

use crate::model::wire::frame_bound::{exceeds_frame_bound, framed_len};
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::retry::RetryCause;
use crate::model::wire::trial::identity::{RepetitionKey, RunRelativePath, TrialKey};
use crate::model::wire::trial::stage::TrialStage;

/// The only `protocol_version` this envelope decodes.
pub const EVAL_RUN_PROTOCOL_VERSION: u32 = 2;

/// Maximum bytes (including the terminating newline) for one
/// `EvalRunEventV2` frame.
///
/// Matches the protocol-v2 event bound
/// (`aiperf_core::protocol::runner_v2::framing`): one suite plan carries the
/// whole admitted trial membership, which a large suite does not fit in the
/// narrower observation-frame bound of the `aiperf.eval.observe/1` contract.
pub const MAX_EVAL_RUN_EVENT_FRAME_BYTES: usize = 1024 * 1024;

/// Bound on one opaque identity string (`eval_run_id`, an endpoint profile
/// id) carried by the envelope.
pub const MAX_EVAL_RUN_ID_CHARS: usize = 256;

/// Bound on one free-text field (the subtitle, an unavailable reason).
pub const MAX_EVAL_RUN_TEXT_CHARS: usize = 512;

/// The closed `event` discriminator vocabulary of `EvalRunEventV2`.
///
/// Typed rather than a free string, so every decodable event struct refuses an
/// unknown discriminator during strict decoding. A reader dispatches on the
/// discriminator first and then decodes the matching struct, so a struct's own
/// `event` value always equals its variant.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunEventKindV2 {
    /// The plan variant.
    Plan,
    /// The generation opened variant.
    GenerationOpened,
    /// The progress variant.
    Progress,
    /// The phase variant.
    Phase,
    /// The sources progress variant.
    SourcesProgress,
    /// The images progress variant.
    ImagesProgress,
    /// The trial started variant.
    TrialStarted,
    /// The agent stage sealed variant.
    AgentStageSealed,
    /// The trial stage variant.
    TrialStage,
    /// The trial budget variant.
    TrialBudget,
    /// The trial activity variant.
    TrialActivity,
    /// The trial call variant.
    TrialCall,
    /// The trial finished variant.
    TrialFinished,
    /// The trial retry variant.
    TrialRetry,
    /// The profile aborted variant.
    ProfileAborted,
    /// The admission paused variant.
    AdmissionPaused,
    /// The closed variant.
    Closed,
    /// The lifecycle record unprojected variant.
    LifecycleRecordUnprojected,
    /// The observation unavailable variant.
    ObservationUnavailable,
}

/// How a kind's fact is sourced, which fixes its identity and admission rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalRunEventSourceV2 {
    /// Seeded from the admitted plan document; carries no journal position.
    Plan,
    /// Derived from one committed journal record, or from the journal prefix
    /// for the progress aggregate; must name its validated journal position.
    Journal,
    /// A provisional live observation, never journaled. The journal's close
    /// supersedes it, so it is inadmissible after close.
    Provisional,
    /// The observer's own coverage/gap notice. It reports the observer's
    /// distrust of its inputs, so it stays admissible after close.
    Observer,
}

impl EvalRunEventKindV2 {
    /// Every kind, in vocabulary order.
    pub const ALL: [Self; 19] = [
        Self::Plan,
        Self::GenerationOpened,
        Self::Progress,
        Self::Phase,
        Self::SourcesProgress,
        Self::ImagesProgress,
        Self::TrialStarted,
        Self::AgentStageSealed,
        Self::TrialStage,
        Self::TrialBudget,
        Self::TrialActivity,
        Self::TrialCall,
        Self::TrialFinished,
        Self::TrialRetry,
        Self::ProfileAborted,
        Self::AdmissionPaused,
        Self::Closed,
        Self::LifecycleRecordUnprojected,
        Self::ObservationUnavailable,
    ];

    /// The exact wire spelling of this discriminator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::GenerationOpened => "generation_opened",
            Self::Progress => "progress",
            Self::Phase => "phase",
            Self::SourcesProgress => "sources_progress",
            Self::ImagesProgress => "images_progress",
            Self::TrialStarted => "trial_started",
            Self::AgentStageSealed => "agent_stage_sealed",
            Self::TrialStage => "trial_stage",
            Self::TrialBudget => "trial_budget",
            Self::TrialActivity => "trial_activity",
            Self::TrialCall => "trial_call",
            Self::TrialFinished => "trial_finished",
            Self::TrialRetry => "trial_retry",
            Self::ProfileAborted => "profile_aborted",
            Self::AdmissionPaused => "admission_paused",
            Self::Closed => "closed",
            Self::LifecycleRecordUnprojected => "lifecycle_record_unprojected",
            Self::ObservationUnavailable => "observation_unavailable",
        }
    }

    /// Resolve a wire discriminator, or `None` for an unknown kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }

    /// How this kind's fact is sourced.
    #[must_use]
    pub const fn source(self) -> EvalRunEventSourceV2 {
        match self {
            Self::Plan => EvalRunEventSourceV2::Plan,
            Self::GenerationOpened
            | Self::Progress
            | Self::TrialStarted
            | Self::AgentStageSealed
            | Self::TrialFinished
            | Self::TrialRetry
            | Self::ProfileAborted
            | Self::Closed
            | Self::LifecycleRecordUnprojected => EvalRunEventSourceV2::Journal,
            Self::Phase
            | Self::SourcesProgress
            | Self::ImagesProgress
            | Self::TrialStage
            | Self::TrialBudget
            | Self::TrialActivity
            | Self::TrialCall
            | Self::AdmissionPaused => EvalRunEventSourceV2::Provisional,
            Self::ObservationUnavailable => EvalRunEventSourceV2::Observer,
        }
    }

    /// Whether this kind must name its validated journal position.
    #[must_use]
    pub const fn carries_journal_position(self) -> bool {
        matches!(self.source(), EvalRunEventSourceV2::Journal)
    }

    /// Whether this kind is a revisable observation stream sample and must
    /// therefore carry a revision.
    ///
    /// The revision strictly increases within the kind's declared stream key,
    /// so a reconnect orders what it replays. Whether a newer sample
    /// *supersedes* an older one is each kind's own rule: the progress,
    /// stage, activity and admission streams coalesce (latest wins), while
    /// `trial_call` appends — each settled call is a distinct fact and the
    /// revision only orders and dedupes it.
    ///
    /// Singleton lifecycle facts (`plan`, `generation_opened`,
    /// `phase`, `trial_started`, `agent_stage_sealed`,
    /// `trial_budget`, `trial_finished`, `trial_retry`,
    /// `profile_aborted`, `closed`, `lifecycle_record_unprojected`,
    /// `observation_unavailable`) carry none: each is one fact per identity,
    /// and a repeat is a duplicate the reducer dedupes by identity, not by
    /// revision.
    #[must_use]
    pub const fn is_revisable(self) -> bool {
        matches!(
            self,
            Self::Progress
                | Self::SourcesProgress
                | Self::ImagesProgress
                | Self::TrialStage
                | Self::TrialActivity
                | Self::TrialCall
                | Self::AdmissionPaused
        )
    }

    /// Whether the journal's close makes this kind inadmissible.
    #[must_use]
    pub const fn is_provisional(self) -> bool {
        matches!(self.source(), EvalRunEventSourceV2::Provisional)
    }
}

/// The preparation and execution steps of one eval command, in order.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunPrepPhaseV2 {
    /// The resolve variant.
    Resolve,
    /// The sources variant.
    Sources,
    /// The preflight variant.
    Preflight,
    /// The images variant.
    Images,
    /// The eligibility variant.
    Eligibility,
    /// The trials variant.
    Trials,
    /// The report variant.
    Report,
}

/// Committed-journal progress counters, in the journal's own buckets.
///
/// These are counts from a validated journal prefix, never report
/// denominators: scoring and denominator authority stays with the report
/// owner.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunCountsV2 {
    /// Planned repetitions.
    pub repetitions: u32,
    /// Scored trials.
    pub scored: u32,
    /// Scored trials that passed.
    pub passed: u32,
    /// Excluded trials.
    pub excluded: u32,
    /// Unscored trials.
    pub unscored: u32,
    /// Trials whose final execution failed on infrastructure.
    pub infrastructure_failed: u32,
    /// Trials whose final execution broke a harness invariant.
    pub harness_fault: u32,
    /// Trials never run (an aborted profile).
    pub not_run: u32,
}

/// `plan`: who and what is evaluated, and the admitted trial membership.
///
/// Seeded from the run's plan document, not from a journal record, so it
/// carries no journal position. A later plan for the same run incarnation
/// supersedes an earlier one.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPlanV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The view's one-line identity (`swebench-verified · gpt-x · aiperf-shell`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    /// Endpoint profile labels, in plan order. Every repetition's
    /// `endpoint_profile_id` must appear here.
    pub profiles: Vec<String>,
    /// Every planned repetition, in plan order.
    pub repetitions: Vec<RepetitionKey>,
    /// Configured trial concurrency.
    pub concurrency: u32,
    /// Retained prior-generation grades only (a regrade): no new agent work.
    pub is_regrade: bool,
}

/// `generation_opened`: a journal generation opened.
///
/// Journal-derived: `journal_seq` is the position of the `Opened` record this
/// fact was derived from, and the envelope's `generation` plus `plan_digest`,
/// `comparability_key` and `aiperf` must equal that record's. A singleton
/// fact per generation, so it carries no revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunGenerationOpenedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The digest of the run's `plan.json`.
    pub plan_digest: String,
    /// The run's comparability key.
    pub comparability_key: String,
    /// The AIPerf version writing this generation.
    pub aiperf: String,
}

/// `progress`: the committed-journal progress aggregate.
///
/// Coalescable: each sample supersedes the previous one, and `revision`
/// increases within the run's progress stream. `journal_seq` is the highest
/// committed journal position this aggregate covers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunProgressV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Planned and latest terminal classifications, excluding retrying trials.
    pub counts: EvalRunCountsV2,
    /// Repetitions awaiting admission, counted once even when awaiting a retry trial.
    pub pending_repetitions: u32,
    /// Trials with a journaled start but no terminal (possibly interrupted).
    pub active_trials: u32,
    /// Repetitions with a latest terminal and no pending retry, counted once per repetition.
    pub finished_repetitions: u32,
    /// Retry trials counted by journaled retry decisions in this generation.
    pub retry_trials: u32,
    /// Absent until a durable close exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
}

/// `phase`: a preparation or execution step started.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPhaseV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The phase.
    pub phase: EvalRunPrepPhaseV2,
}

/// `sources_progress`: cumulative source acquisition.
///
/// Coalescable: each sample supersedes the previous one, and `revision`
/// increases within the run's source-acquisition stream.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunSourcesProgressV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Selected members settled (cache hit or downloaded).
    pub completed: u32,
    /// Selected package members to acquire.
    pub total: u32,
}

/// `images_progress`: cumulative image preparation.
///
/// Coalescable: each sample supersedes the previous one, and `revision`
/// increases within the run's image-preparation stream.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunImagesProgressV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Tasks whose image is settled.
    pub settled: u32,
    /// Of those, reused without work.
    pub reused: u32,
    /// Of those, failed.
    pub failed: u32,
    /// Tasks in the pool.
    pub total: u32,
}

/// `trial_started`: an execution of `trial` was admitted.
///
/// Journal-derived: `journal_seq` is the position of the `TrialStarted`
/// record this fact was derived from, and `verify_only` must equal that
/// record's. `is_replayed` is a producer observation attribute (the fact comes
/// from an earlier pass's journal, so it carries no live timing), not a
/// journal fact, and is never compared against the record.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialStartedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// Whether only verification runs (a verify-only retry, a resumed frozen
    /// trial, or a regrade).
    pub is_verify_only: bool,
    /// Replayed from an earlier pass's journal (no live timing).
    pub is_replayed: bool,
}

/// `agent_stage_sealed`: the trial's agent-stage evidence is durable while
/// verification has not necessarily run.
///
/// Journal-derived: `journal_seq` is the position of the `AgentStageSealed`
/// record this fact was derived from, and `trial` and `trajectory_sha256`
/// must equal that record's. A singleton fact per seal, so it carries no
/// revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunAgentStageSealedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// Lowercase hex SHA-256 of the trial's `trajectory.jsonl`.
    pub trajectory_sha256: String,
}

/// `trial_stage`: a live trial entered `stage`.
///
/// Provisional and revisable: `revision` increases within the trial's stage
/// stream, so a reconnect may drop a stale stage rather than reopen an older
/// one.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialStageV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// The stage.
    pub stage: TrialStage,
}

/// `trial_budget`: a live trial's agent session opened with these budgets.
///
/// A singleton fact per trial session, so it carries no revision. Absent
/// values stay absent: an unconfigured ceiling is not a zero ceiling.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialBudgetV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// The session's model-call ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<u32>,
    /// The trial's agent wall budget in nanoseconds (provisioning counts
    /// against it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_time_ns: Option<u64>,
}

/// `trial_activity`: a live trial's cumulative model-request activity.
///
/// Coalescable: each sample supersedes the previous one, and `revision`
/// increases within the trial's activity stream. Calls settled before issue
/// (refused, cancelled, projected overflow) never reached the endpoint and are
/// not counted. A failed call carries no latency, so `last_latency_ns` is
/// absent there rather than repeating the previous sample.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialActivityV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// Completed model calls.
    pub calls: u32,
    /// Calls that failed.
    pub failed_calls: u32,
    /// Prompt tokens reported so far.
    pub input_tokens: u64,
    /// Completion tokens reported so far.
    pub output_tokens: u64,
    /// The latest completed call's latency in nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_latency_ns: Option<u64>,
}

/// Provider-reported usage of one settled call, carried by `trial_call`.
/// Absent fields stay absent at the payload level; within one usage report
/// all three counts are present.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunSettledUsageV2 {
    /// Total input (prompt) tokens, including cached ones.
    pub prompt_tokens: u64,
    /// The cached subset of the input tokens.
    pub cached_prompt_tokens: u64,
    /// Output (completion) tokens.
    pub completion_tokens: u64,
}

/// `trial_call`: a live trial's agent session settled one model call.
///
/// Provisional and stream-ordered: `revision` increases within the trial's
/// settled-call stream. Unlike the coalescing streams, each sample is a
/// DISTINCT fact — one per settled call — so a newer revision never
/// supersedes an older one; the revision orders and dedupes, nothing more.
/// A call settled before issue (refused, cancelled, projected overflow) never
/// reached the endpoint: it is reported with `is_issued: false` so the view
/// can count issued versus attempted honestly. A failed call carries no
/// latency and no usage: absent, never zero-filled.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialCallV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// The request reached the endpoint (completion, provider failure, or
    /// rejected output). Pre-issue refusals are not issued.
    pub is_issued: bool,
    /// The call completed with a response.
    pub is_completed: bool,
    /// Issue to settlement, when the call completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ns: Option<u64>,
    /// Issue to the first meaningful token, when observed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_ns: Option<u64>,
    /// Provider-reported usage; absent when the outcome carried none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<EvalRunSettledUsageV2>,
}

/// `trial_finished`: an execution of `trial` reached its terminal.
///
/// Journal-derived: `journal_seq` is the position of the `TrialFinished`
/// record this fact was derived from, and `classification`, `reward`,
/// `record`, `trajectory_sha256`, `stop`, `frozen_patch` and
/// `session_retire_errors` must equal that record's — the journal-derived
/// evidence fields ride the wire so the `aiperf.eval.observe/1` projection
/// can keep its committed-lifecycle facts whole. A later terminal for the
/// same trial (a verify-only rerun) supersedes it.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialFinishedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// The execution's classification.
    pub classification: TrialClassification,
    /// The verified reward, when the classification is scored.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::model::wire::trial::record::serialize_optional_reward"
    )]
    pub reward: Option<f64>,
    /// The execution record (`…/verify-<n>/verification.json`).
    pub record: RunRelativePath,
    /// The trial's trajectory digest, when one was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_sha256: Option<String>,
    /// Why the agent session stopped, when the agent ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<AgentStopReason>,
    /// Whether the trial holds a persisted frozen patch.
    pub frozen_patch: bool,
    /// Session retirement faults the trial's request plane recorded.
    pub session_retire_errors: u64,
    /// Replayed from an earlier pass's journal (no live timing).
    pub is_replayed: bool,
}

/// `trial_retry`: the trial will be retried: verify-only on its frozen
/// patch, or a new trial of the same repetition.
///
/// Journal-derived: `journal_seq` is the position of the
/// `TrialRetry` record, and `cause` and `is_verify_only` must equal
/// that record's.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunTrialRetryV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The trial.
    pub trial: TrialKey,
    /// Why the trial is retried.
    pub cause: RetryCause,
    /// Whether only verification reruns.
    pub is_verify_only: bool,
}

/// `profile_aborted`: an endpoint profile stopped admitting work.
///
/// Journal-derived: `journal_seq` is the position of the `ProfileAborted`
/// record, and `endpoint_profile_id` and `class` must equal that record's.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunProfileAbortedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The aborted endpoint profile.
    pub endpoint_profile_id: String,
    /// The failure class (`auth` or `model_not_found`).
    pub class: aiperf_core::model::agent::stop::ProviderFailureClass,
}

/// `admission_paused`: the admission breaker paused or resumed new trials.
///
/// Provisional and revisable: `revision` increases within the run's admission
/// stream, so a retained pause can be ordered against a later resume.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunAdmissionPausedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Whether admission is now paused.
    pub is_paused: bool,
}

/// `closed`: the journal closed. The run's terminal observation.
///
/// Journal-derived: `journal_seq` is the position of the `Closed` record, and
/// `is_complete` must equal that record's `complete`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunClosedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Every trial reached a non-infrastructure terminal.
    pub is_complete: bool,
}

/// `lifecycle_record_unprojected`: a committed journal record this envelope's
/// vocabulary does not map explicitly (for example the step records of an
/// authored multi-step trial).
///
/// Coverage-honest, never a drop: the record keeps its journal position and
/// committed authority, and the view labels it as an unprojected lifecycle
/// record rather than dropping it. Journal-derived: `journal_seq` is the
/// record's position, and `record_kind` must equal that record's own
/// snake-case `kind` tag — and the record must genuinely be one this
/// envelope does not map, so an explicitly mapped fact can never be
/// re-presented as unprojected. A singleton per position, so it carries no
/// revision. The fact is attributed to the run: a narrower attribution would
/// require interpreting a record this envelope does not read.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunLifecycleRecordUnprojectedV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// The journal record's own snake-case `kind` tag.
    pub record_kind: String,
}

/// `observation_unavailable`: the observer stopped trusting its inputs.
///
/// The observer's own coverage/gap notice, not a fact of the eval run: the
/// renderer shows `reason` verbatim, and a richer typed gap vocabulary belongs
/// to the `aiperf.eval.observe/1` contract's coverage semantics rather than
/// being duplicated here.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvalRunObservationUnavailableV2 {
    /// The protocol version.
    pub protocol_version: u32,
    /// The event.
    pub event: EvalRunEventKindV2,
    /// The sequence.
    pub sequence: u64,
    /// The eval run id.
    pub eval_run_id: String,
    /// The generation.
    pub generation: u32,
    /// The observed at ns.
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The journal seq.
    pub journal_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// The revision.
    pub revision: Option<u64>,
    /// Why the observer stopped trusting its inputs.
    pub reason: String,
}

macro_rules! eval_run_event_union {
    ($($(#[doc = $doc:expr])* $variant:ident => $payload:ident),+ $(,)?) => {
        /// The closed `EvalRunEventV2` union, tagged by its `event` field.
        ///
        /// Every variant struct is individually strictly decodable
        /// (`Deserialize` with `deny_unknown_fields`), but this union itself
        /// stays encode-only: untagged deserialization would try variants in
        /// order rather than honor the discriminator, so a reader dispatches
        /// on the envelope's `event` kind first and then decodes the one
        /// matching struct with [`decode_eval_run_event`].
        #[derive(Debug, Serialize, PartialEq)]
        #[serde(untagged)]
        pub enum EvalRunEventV2 {
            $($(#[doc = $doc])* $variant($payload),)+
        }

        impl EvalRunEventV2 {
            /// The event's closed kind discriminator.
            #[must_use]
            pub fn kind(&self) -> EvalRunEventKindV2 {
                match self { $(Self::$variant(event) => event.event,)+ }
            }

            /// The frame's declared protocol version.
            #[must_use]
            pub fn protocol_version(&self) -> u32 {
                match self { $(Self::$variant(event) => event.protocol_version,)+ }
            }

            /// The global sequence of this event within the run incarnation.
            #[must_use]
            pub fn sequence(&self) -> u64 {
                match self { $(Self::$variant(event) => event.sequence,)+ }
            }

            /// The observed eval run's identity.
            #[must_use]
            pub fn eval_run_id(&self) -> &str {
                match self { $(Self::$variant(event) => &event.eval_run_id,)+ }
            }

            /// The journal generation (observation incarnation).
            #[must_use]
            pub fn generation(&self) -> u32 {
                match self { $(Self::$variant(event) => event.generation,)+ }
            }

            /// The validated journal position behind a journal-derived fact.
            #[must_use]
            pub fn journal_seq(&self) -> Option<u64> {
                match self { $(Self::$variant(event) => event.journal_seq,)+ }
            }

            /// The stream revision of a revisable observation sample.
            #[must_use]
            pub fn revision(&self) -> Option<u64> {
                match self { $(Self::$variant(event) => event.revision,)+ }
            }
        }
    };
}

eval_run_event_union! {
    /// The plan event.
    Plan => EvalRunPlanV2,
    /// The generation opened event.
    GenerationOpened => EvalRunGenerationOpenedV2,
    /// The progress event.
    Progress => EvalRunProgressV2,
    /// The phase event.
    Phase => EvalRunPhaseV2,
    /// The sources progress event.
    SourcesProgress => EvalRunSourcesProgressV2,
    /// The images progress event.
    ImagesProgress => EvalRunImagesProgressV2,
    /// The trial started event.
    TrialStarted => EvalRunTrialStartedV2,
    /// The agent stage sealed event.
    AgentStageSealed => EvalRunAgentStageSealedV2,
    /// The trial stage event.
    TrialStage => EvalRunTrialStageV2,
    /// The trial budget event.
    TrialBudget => EvalRunTrialBudgetV2,
    /// The trial activity event.
    TrialActivity => EvalRunTrialActivityV2,
    /// The trial call event.
    TrialCall => EvalRunTrialCallV2,
    /// The trial finished event.
    TrialFinished => EvalRunTrialFinishedV2,
    /// The trial retry event.
    TrialRetry => EvalRunTrialRetryV2,
    /// The profile aborted event.
    ProfileAborted => EvalRunProfileAbortedV2,
    /// The admission paused event.
    AdmissionPaused => EvalRunAdmissionPausedV2,
    /// The closed event.
    Closed => EvalRunClosedV2,
    /// The lifecycle record unprojected event.
    LifecycleRecordUnprojected => EvalRunLifecycleRecordUnprojectedV2,
    /// The observation unavailable event.
    ObservationUnavailable => EvalRunObservationUnavailableV2,

}

/// A frame that is not a well-formed, admissible `EvalRunEventV2` event.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunEventError {
    /// The frame exceeds its byte bound; refused before parsing.
    #[error("eval run event frame is {actual} bytes, over the {limit}-byte bound")]
    Oversize {
        /// The limit.
        limit: usize,
        /// The actual.
        actual: usize,
    },
    /// The frame is not a well-formed envelope or payload.
    #[error("malformed eval run event frame: {0}")]
    Malformed(#[from] serde_json::Error),
    /// The frame declares no `event` discriminator.
    #[error("eval run event frame lacks an event kind")]
    MissingKind,
    /// The frame declares a protocol version other than
    /// [`EVAL_RUN_PROTOCOL_VERSION`].
    #[error("unsupported eval run event protocol version {found:?}")]
    UnsupportedVersion {
        /// The found.
        found: Option<u64>,
    },
    /// The frame declares an unknown `event` discriminator.
    #[error("unknown eval run event kind {kind:?}")]
    UnknownKind {
        /// The kind.
        kind: String,
    },
    /// A journal-derived kind carries no journal position, or a kind that is
    /// not journal-derived claims one.
    #[error("eval run event kind {kind:?} must{negation} carry a journal position")]
    JournalPositionRule {
        /// The kind.
        kind: &'static str,
        /// The required.
        required: bool,
        /// The negation.
        negation: &'static str,
    },
    /// A revisable kind carries no revision, or a singleton lifecycle fact
    /// claims one.
    #[error("eval run event kind {kind:?} must{negation} carry a revision")]
    RevisionRule {
        /// The kind.
        kind: &'static str,
        /// The required.
        required: bool,
        /// The negation.
        negation: &'static str,
    },
    /// An opaque identity string is empty, oversized or holds control
    /// characters.
    #[error("eval run event {what} is empty, oversized, or contains control characters")]
    InvalidIdentity {
        /// The what.
        what: &'static str,
    },
    /// A free-text field is oversized or holds control characters.
    #[error("eval run event {what} is oversized or contains control characters")]
    InvalidText {
        /// The what.
        what: &'static str,
    },
    /// A suite plan names a trial whose profile is not in its own profile
    /// list.
    #[error("eval run suite plan names profile {profile:?} outside its declared profile list")]
    PlanProfileUnknown {
        /// The profile.
        profile: String,
    },
}

/// The fields every `EvalRunEventV2` frame carries, read before the kind's
/// strict decode. Deliberately not `deny_unknown_fields`: the payload's own
/// fields are unknown here and are strictly decoded by the kind's struct.
#[derive(Deserialize)]
struct EvalRunEventEnvelope<'a> {
    protocol_version: Option<u64>,
    #[serde(borrow)]
    event: Option<Cow<'a, str>>,
}

impl EvalRunEventV2 {
    /// Validate this event's kind-specific identity rules.
    ///
    /// Called by both [`Self::encode`] and [`decode_eval_run_event`], so a
    /// producer cannot emit a frame a reader would refuse, and a foreign frame
    /// is refused rather than partially interpreted.
    ///
    /// # Errors
    ///
    /// [`EvalRunEventError`] naming the violated rule.
    pub fn validate(&self) -> Result<(), EvalRunEventError> {
        let kind = self.kind();
        let requires_position = kind.carries_journal_position();
        if requires_position != self.journal_seq().is_some() {
            return Err(EvalRunEventError::JournalPositionRule {
                kind: kind.as_str(),
                required: requires_position,
                negation: if requires_position { "" } else { " not" },
            });
        }
        let requires_revision = kind.is_revisable();
        if requires_revision != self.revision().is_some() {
            return Err(EvalRunEventError::RevisionRule {
                kind: kind.as_str(),
                required: requires_revision,
                negation: if requires_revision { "" } else { " not" },
            });
        }
        if self.protocol_version() != EVAL_RUN_PROTOCOL_VERSION {
            return Err(EvalRunEventError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version())),
            });
        }
        validate_identity("suite run id", self.eval_run_id())?;
        match self {
            Self::Plan(event) => {
                for profile in &event.profiles {
                    validate_identity("endpoint profile id", profile)?;
                }
                for trial in &event.repetitions {
                    if !event
                        .profiles
                        .iter()
                        .any(|profile| profile == &trial.endpoint_profile_id)
                    {
                        return Err(EvalRunEventError::PlanProfileUnknown {
                            profile: trial.endpoint_profile_id.clone(),
                        });
                    }
                }
                if let Some(subtitle) = &event.subtitle {
                    validate_text("subtitle", subtitle)?;
                }
            }
            Self::GenerationOpened(event) => {
                validate_identity("plan digest", &event.plan_digest)?;
                validate_identity("comparability key", &event.comparability_key)?;
                validate_text("aiperf version", &event.aiperf)?;
            }
            Self::AgentStageSealed(event) => {
                validate_identity("trajectory digest", &event.trajectory_sha256)?;
            }
            Self::TrialFinished(event) => {
                if let Some(digest) = &event.trajectory_sha256 {
                    validate_identity("trajectory digest", digest)?;
                }
            }
            Self::ProfileAborted(event) => {
                validate_identity("endpoint profile id", &event.endpoint_profile_id)?;
            }
            Self::LifecycleRecordUnprojected(event) => {
                validate_identity("record kind", &event.record_kind)?;
            }
            Self::ObservationUnavailable(event) => {
                validate_text("unavailable reason", &event.reason)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Serialize this event as one `EvalRunEventV2` frame.
    ///
    /// # Errors
    ///
    /// [`EvalRunEventError`] when the event violates its kind's identity rules
    /// or the encoded frame exceeds [`MAX_EVAL_RUN_EVENT_FRAME_BYTES`].
    pub fn encode(&self) -> Result<String, EvalRunEventError> {
        self.validate()?;
        let encoded = serde_json::to_string(self)?;
        // The bound counts the single framing LF the writer appends, exactly as
        // the bounded reader does, so an encoding that only fits without its
        // newline is refused here rather than at the reader. Reserving the LF is
        // the one accounting rule every encoder, writer and reader of this frame
        // family shares; an encoder that accepted `MAX` bytes would hand the
        // reader a frame it must refuse.
        if exceeds_frame_bound(encoded.len(), MAX_EVAL_RUN_EVENT_FRAME_BYTES) {
            return Err(EvalRunEventError::Oversize {
                limit: MAX_EVAL_RUN_EVENT_FRAME_BYTES,
                actual: framed_len(encoded.len()),
            });
        }
        Ok(encoded)
    }
}

/// Bounded, fail-closed decode of one `EvalRunEventV2` frame.
///
/// The byte bound is checked before parsing, the protocol version and kind
/// discriminator before the payload, and the kind's identity rules after it.
/// The bound counts the frame's terminating LF, exactly as
/// [`read_bounded_eval_run_frame`] does, so the payload this accepts is the
/// payload a reader can deliver.
///
/// # Errors
///
/// [`EvalRunEventError`] naming the violated bound or rule.
pub fn decode_eval_run_event(frame: &[u8]) -> Result<EvalRunEventV2, EvalRunEventError> {
    if exceeds_frame_bound(frame.len(), MAX_EVAL_RUN_EVENT_FRAME_BYTES) {
        return Err(EvalRunEventError::Oversize {
            limit: MAX_EVAL_RUN_EVENT_FRAME_BYTES,
            actual: framed_len(frame.len()),
        });
    }
    let envelope: EvalRunEventEnvelope<'_> = serde_json::from_slice(frame)?;
    if envelope.protocol_version != Some(u64::from(EVAL_RUN_PROTOCOL_VERSION)) {
        return Err(EvalRunEventError::UnsupportedVersion {
            found: envelope.protocol_version,
        });
    }
    let kind_text = envelope
        .event
        .as_deref()
        .ok_or(EvalRunEventError::MissingKind)?;
    let kind =
        EvalRunEventKindV2::parse(kind_text).ok_or_else(|| EvalRunEventError::UnknownKind {
            kind: kind_text.to_owned(),
        })?;
    let event = match kind {
        EvalRunEventKindV2::Plan => EvalRunEventV2::Plan(serde_json::from_slice(frame)?),
        EvalRunEventKindV2::GenerationOpened => {
            EvalRunEventV2::GenerationOpened(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::Progress => EvalRunEventV2::Progress(serde_json::from_slice(frame)?),
        EvalRunEventKindV2::Phase => EvalRunEventV2::Phase(serde_json::from_slice(frame)?),
        EvalRunEventKindV2::SourcesProgress => {
            EvalRunEventV2::SourcesProgress(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::ImagesProgress => {
            EvalRunEventV2::ImagesProgress(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialStarted => {
            EvalRunEventV2::TrialStarted(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::AgentStageSealed => {
            EvalRunEventV2::AgentStageSealed(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialStage => {
            EvalRunEventV2::TrialStage(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialBudget => {
            EvalRunEventV2::TrialBudget(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialActivity => {
            EvalRunEventV2::TrialActivity(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialCall => EvalRunEventV2::TrialCall(serde_json::from_slice(frame)?),
        EvalRunEventKindV2::TrialFinished => {
            EvalRunEventV2::TrialFinished(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::TrialRetry => {
            EvalRunEventV2::TrialRetry(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::ProfileAborted => {
            EvalRunEventV2::ProfileAborted(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::AdmissionPaused => {
            EvalRunEventV2::AdmissionPaused(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::Closed => EvalRunEventV2::Closed(serde_json::from_slice(frame)?),
        EvalRunEventKindV2::LifecycleRecordUnprojected => {
            EvalRunEventV2::LifecycleRecordUnprojected(serde_json::from_slice(frame)?)
        }
        EvalRunEventKindV2::ObservationUnavailable => {
            EvalRunEventV2::ObservationUnavailable(serde_json::from_slice(frame)?)
        }
    };
    event.validate()?;
    Ok(event)
}

/// Validate one opaque identity string's documented bound without
/// interpreting it.
fn validate_identity(what: &'static str, value: &str) -> Result<(), EvalRunEventError> {
    if value.is_empty()
        || value.chars().count() > MAX_EVAL_RUN_ID_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(EvalRunEventError::InvalidIdentity { what });
    }
    Ok(())
}

/// Validate one free-text field's documented bound.
fn validate_text(what: &'static str, value: &str) -> Result<(), EvalRunEventError> {
    if value.chars().count() > MAX_EVAL_RUN_TEXT_CHARS || value.chars().any(char::is_control) {
        return Err(EvalRunEventError::InvalidText { what });
    }
    Ok(())
}

/// A failure reading one bounded newline-delimited `EvalRunEventV2` frame.
#[derive(Debug)]
pub enum EvalRunFrameError {
    /// The line was empty (a bare newline with no content).
    Empty,
    /// The frame would exceed its configured byte bound.
    OverLimit {
        /// The limit.
        limit: usize,
    },
    /// The frame bytes were not valid UTF-8.
    InvalidUtf8,
    /// The underlying reader failed.
    Io(std::io::Error),
}

impl std::fmt::Display for EvalRunFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "blank frame line"),
            Self::OverLimit { limit } => write!(f, "frame exceeds {limit} bytes"),
            Self::InvalidUtf8 => write!(f, "frame is not valid UTF-8"),
            Self::Io(error) => write!(f, "frame read failed: {error}"),
        }
    }
}

impl std::error::Error for EvalRunFrameError {}

/// Read one newline-delimited `EvalRunEventV2` frame without ever buffering
/// past `max_bytes`.
///
/// Returns `Ok(None)` on clean end-of-stream before any byte of a new frame is
/// read. A frame's byte count includes its terminating newline; the instant
/// the accumulated count would exceed `max_bytes`, this returns
/// `Err(EvalRunFrameError::OverLimit)` without allocating further. A frame
/// with no content before its newline is `Err(EvalRunFrameError::Empty)`.
///
/// # Errors
///
/// [`EvalRunFrameError`] naming the violated bound.
pub fn read_bounded_eval_run_frame(
    reader: &mut impl BufRead,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, EvalRunFrameError> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    let mut saw_any_byte = false;
    loop {
        let read = std::io::Read::read(reader, &mut byte).map_err(EvalRunFrameError::Io)?;
        if read == 0 {
            if !saw_any_byte {
                return Ok(None);
            }
            // EOF without a trailing newline: treat accumulated bytes as the
            // final frame so a well-formed final line without a trailing
            // newline still decodes, matching common process-pipe behavior.
            break;
        }
        saw_any_byte = true;
        if exceeds_frame_bound(buf.len(), max_bytes) {
            return Err(EvalRunFrameError::OverLimit { limit: max_bytes });
        }
        if byte[0] == b'\n' {
            break;
        }
        buf.push(byte[0]);
    }
    if buf.is_empty() {
        return Err(EvalRunFrameError::Empty);
    }
    if std::str::from_utf8(&buf).is_err() {
        return Err(EvalRunFrameError::InvalidUtf8);
    }
    Ok(Some(buf))
}

/// The committed journal facts an eval-v2 observation is admitted against.
///
/// Implemented by the journal owner — the validated journal prefix and the
/// state reduced from it — never by a wire projection, so a wire event can
/// never become the source of a journal fact. [`EvalRunEventV2::admit`]
/// refuses any wire fact that contradicts this view.
pub trait EvalJournalAuthority {
    /// The generation the authority has admitted; `None` before any `Opened`.
    fn generation(&self) -> Option<u32>;

    /// Whether the authority's journal has closed (a committed terminal).
    fn is_closed(&self) -> bool;

    /// The committed journal record at position `seq`, if the journal holds
    /// one.
    fn committed_at(&self, seq: u64) -> Option<&EvalJournalEvent>;

    /// The admitted plan's repetitions, in plan order.
    fn planned_repetitions(&self) -> &[RepetitionKey];

    /// Whether a committed record admitted `trial`.
    fn is_trial_planned(&self, trial: &RepetitionKey) -> bool {
        self.planned_repetitions().contains(trial)
    }
}

/// Why a wire observation was refused against the journal authority.
///
/// Every variant is a wire fact that would have contradicted, overridden or
/// repaired a journal fact — which the journal's authority forbids.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum JournalConflict {
    /// The authority has admitted no generation yet, so it has no journal to
    /// observe.
    #[error("the journal has not admitted a generation")]
    JournalNotOpened,
    /// The wire fact names a generation the journal has not admitted.
    #[error("wire event names generation {wire}, but the journal has admitted {journal}")]
    GenerationMismatch {
        /// The wire.
        wire: u32,
        /// The journal.
        journal: u32,
    },
    /// A journal-derived fact names a position the journal does not hold.
    #[error("wire event names journal position {seq}, which the journal does not hold")]
    JournalPositionAbsent {
        /// The seq.
        seq: u64,
    },
    /// A journal-derived fact names a position holding a different event.
    #[error(
        "wire event {kind:?} names journal position {seq}, whose committed record is {found:?}"
    )]
    JournalKindMismatch {
        /// The kind.
        kind: &'static str,
        /// The seq.
        seq: u64,
        /// The found.
        found: &'static str,
    },
    /// A journal-derived fact differs from the committed record it names.
    #[error("wire event {kind:?} contradicts the committed record at journal position {seq}")]
    JournalFactMismatch {
        /// The kind.
        kind: &'static str,
        /// The seq.
        seq: u64,
    },
    /// A provisional fact arrived after the journal closed, which the close
    /// authoritatively supersedes.
    #[error("wire event {kind:?} is a provisional fact arriving after the journal closed")]
    ProvisionalAfterClose {
        /// The kind.
        kind: &'static str,
    },
    /// A provisional fact names a trial the admitted plan does not hold.
    #[error("wire event {kind:?} names a trial outside the admitted plan")]
    TrialNotAdmitted {
        /// The kind.
        kind: &'static str,
    },
    /// A wire plan does not match the admitted plan's trial membership.
    #[error("wire suite plan does not match the admitted plan's trial membership")]
    PlanMismatch,
    /// The wire event violates its own kind's identity rules, so it cannot be
    /// admitted at all.
    #[error("wire event {kind:?} is malformed: {reason}")]
    Malformed {
        /// The kind.
        kind: &'static str,
        /// The reason.
        reason: String,
    },
}

impl EvalRunEventV2 {
    /// Admit this wire observation against the journal authority.
    ///
    /// A wire event is an observation projection, never the record: this
    /// refuses any fact that would override, repair or contradict a journal
    /// fact, and refuses any provisional fact the journal's close has
    /// superseded.
    ///
    /// # Errors
    ///
    /// [`JournalConflict`] naming the contradiction.
    pub fn admit(&self, authority: &impl EvalJournalAuthority) -> Result<(), JournalConflict> {
        let kind = self.kind();
        self.validate()
            .map_err(|error| JournalConflict::Malformed {
                kind: kind.as_str(),
                reason: error.to_string(),
            })?;
        let journal_generation = authority
            .generation()
            .ok_or(JournalConflict::JournalNotOpened)?;
        if self.generation() != journal_generation {
            return Err(JournalConflict::GenerationMismatch {
                wire: self.generation(),
                journal: journal_generation,
            });
        }
        // The admitted plan is the membership the journal validates against,
        // so a wire plan may restate it but never replace it.
        if let Self::Plan(plan) = self
            && plan.repetitions.as_slice() != authority.planned_repetitions()
        {
            return Err(JournalConflict::PlanMismatch);
        }
        if kind.is_provisional() && authority.is_closed() {
            return Err(JournalConflict::ProvisionalAfterClose {
                kind: kind.as_str(),
            });
        }
        if kind.is_provisional()
            && self
                .provisional_trial()
                .is_some_and(|trial| !authority.is_trial_planned(trial))
        {
            return Err(JournalConflict::TrialNotAdmitted {
                kind: kind.as_str(),
            });
        }
        if !kind.carries_journal_position() {
            return Ok(());
        }
        // A journal-derived fact must name a committed record of exactly the
        // kind it claims to observe, and must agree with that record.
        // `validate` above already refused a journal-derived kind without its
        // position.
        let Some(seq) = self.journal_seq() else {
            return Err(JournalConflict::Malformed {
                kind: kind.as_str(),
                reason: "a journal-derived kind carries no journal position".to_owned(),
            });
        };
        let committed = authority
            .committed_at(seq)
            .ok_or(JournalConflict::JournalPositionAbsent { seq })?;
        if let Some(expected) = expected_journal_kind(kind) {
            let found = journal_event_kind(committed);
            if found != expected {
                return Err(JournalConflict::JournalKindMismatch {
                    kind: kind.as_str(),
                    seq,
                    found,
                });
            }
        }
        if !self.agrees_with(committed) {
            return Err(JournalConflict::JournalFactMismatch {
                kind: kind.as_str(),
                seq,
            });
        }
        Ok(())
    }

    /// The repetition a provisional trial-scoped fact names, when it names one.
    fn provisional_trial(&self) -> Option<&RepetitionKey> {
        match self {
            Self::TrialStage(event) => Some(&event.trial.repetition),
            Self::TrialBudget(event) => Some(&event.trial.repetition),
            Self::TrialActivity(event) => Some(&event.trial.repetition),
            _ => None,
        }
    }

    /// Whether this journal-derived fact agrees with the committed record it
    /// names.
    ///
    /// `journal_seq` already pins the position, and the kind check pins the
    /// record's variant; this compares the payload the two share, so a wire
    /// fact cannot carry a plan identity, trajectory digest, classification,
    /// reward, record path, patch state, stop reason, retry cause, abort
    /// class or completeness the journal does not hold.
    fn agrees_with(&self, committed: &EvalJournalEvent) -> bool {
        match (self, committed) {
            (
                Self::GenerationOpened(wire),
                EvalJournalEvent::Opened {
                    generation,
                    plan_digest,
                    comparability_key,
                    aiperf,
                    ..
                },
            ) => {
                wire.generation == *generation
                    && wire.plan_digest == *plan_digest
                    && wire.comparability_key == *comparability_key
                    && wire.aiperf == *aiperf
            }
            (Self::TrialStarted(wire), EvalJournalEvent::TrialStarted { key, verify_only }) => {
                &wire.trial == key && wire.is_verify_only == *verify_only
            }
            (
                Self::AgentStageSealed(wire),
                EvalJournalEvent::AgentStageSealed {
                    key,
                    trajectory_sha256,
                },
            ) => &wire.trial == key && wire.trajectory_sha256 == *trajectory_sha256,
            (
                Self::TrialFinished(wire),
                EvalJournalEvent::TrialFinished {
                    key,
                    classification,
                    reward,
                    record,
                    trajectory_sha256,
                    stop,
                    frozen_patch,
                    session_retire_errors,
                },
            ) => {
                &wire.trial == key
                    && wire.classification == *classification
                    && wire.reward == *reward
                    && wire.record == *record
                    && wire.trajectory_sha256 == *trajectory_sha256
                    && wire.stop == *stop
                    && wire.frozen_patch == *frozen_patch
                    && wire.session_retire_errors == *session_retire_errors
            }
            (
                Self::TrialRetry(wire),
                EvalJournalEvent::TrialRetry {
                    key,
                    cause,
                    verify_only,
                },
            ) => &wire.trial == key && wire.cause == *cause && wire.is_verify_only == *verify_only,
            (
                Self::ProfileAborted(wire),
                EvalJournalEvent::ProfileAborted {
                    endpoint_profile_id,
                    class,
                },
            ) => &wire.endpoint_profile_id == endpoint_profile_id && wire.class == *class,
            (Self::Closed(wire), EvalJournalEvent::Closed { complete }) => {
                wire.is_complete == *complete
            }
            // An unprojected record claims only the position and the record's
            // own kind tag — and that the record is genuinely one this
            // envelope does not map, so an explicitly mapped fact can never
            // be re-presented as unprojected.
            (Self::LifecycleRecordUnprojected(wire), _) => {
                matches!(
                    committed,
                    EvalJournalEvent::StepAgentRecorded { .. }
                        | EvalJournalEvent::StepSealed { .. }
                        | EvalJournalEvent::StepClosed { .. }
                ) && wire.record_kind == committed.kind_tag()
            }
            // `progress` is an aggregate over the journal prefix: its
            // position must exist (checked by the caller), and it claims no
            // single record's payload.
            (Self::Progress(_), _) => true,
            _ => false,
        }
    }
}

/// The committed journal variant a journal-derived kind observes.
///
/// `lifecycle_record_unprojected` names a SET of variants (every record the
/// vocabulary does not map explicitly), so it has no single expectation; its
/// precise check lives in [`EvalRunEventV2::agrees_with`].
fn expected_journal_kind(kind: EvalRunEventKindV2) -> Option<&'static str> {
    match kind {
        EvalRunEventKindV2::GenerationOpened => Some("opened"),
        EvalRunEventKindV2::TrialStarted => Some("trial_started"),
        EvalRunEventKindV2::AgentStageSealed => Some("agent_stage_sealed"),
        EvalRunEventKindV2::TrialFinished => Some("trial_finished"),
        EvalRunEventKindV2::TrialRetry => Some("trial_retry"),
        EvalRunEventKindV2::ProfileAborted => Some("profile_aborted"),
        EvalRunEventKindV2::Closed => Some("closed"),
        EvalRunEventKindV2::Progress
        | EvalRunEventKindV2::Plan
        | EvalRunEventKindV2::Phase
        | EvalRunEventKindV2::SourcesProgress
        | EvalRunEventKindV2::ImagesProgress
        | EvalRunEventKindV2::TrialStage
        | EvalRunEventKindV2::TrialBudget
        | EvalRunEventKindV2::TrialActivity
        | EvalRunEventKindV2::TrialCall
        | EvalRunEventKindV2::AdmissionPaused
        | EvalRunEventKindV2::LifecycleRecordUnprojected
        | EvalRunEventKindV2::ObservationUnavailable => None,
    }
}

/// One journal event's own snake-case `kind` tag, as the journal writes it.
fn journal_event_kind(event: &EvalJournalEvent) -> &'static str {
    event.kind_tag()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::vocabulary::Authority;
    use crate::model::wire::trial::identity::RunRelativePath;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::stop::InfrastructureCause;
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    use serde_json::{Value, json};
    use std::io::Cursor;

    const RUN: &str = "run-abc";
    const AT: i64 = 1_700_000_000_000_000_000;

    fn repetition(task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "bf16".to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        }
    }

    fn trial(task: &str, index: u32) -> TrialKey {
        TrialKey {
            repetition: repetition(task),
            trial_index: index,
        }
    }

    fn scored(passed: bool) -> TrialClassification {
        TrialClassification::Scored {
            passed,
            authority: Authority::AiperfVerified,
        }
    }

    /// One `EvalRunEventV2` of every kind, in vocabulary order.
    fn one_of_each_kind() -> Vec<EvalRunEventV2> {
        let trial = trial("alpha", 1);
        vec![
            EvalRunEventV2::Plan(EvalRunPlanV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Plan,
                sequence: 0,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: None,
                subtitle: Some("swebench-verified · gpt-x · aiperf-shell".to_owned()),
                profiles: vec!["bf16".to_owned()],
                repetitions: vec![repetition("alpha"), repetition("beta")],
                concurrency: 4,
                is_regrade: false,
            }),
            EvalRunEventV2::GenerationOpened(EvalRunGenerationOpenedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::GenerationOpened,
                sequence: 1,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(0),
                revision: None,
                plan_digest: "d".repeat(64),
                comparability_key: "c".repeat(64),
                aiperf: "aiperf test".to_owned(),
            }),
            EvalRunEventV2::Progress(EvalRunProgressV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Progress,
                sequence: 2,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(3),
                revision: Some(1),
                counts: EvalRunCountsV2 {
                    repetitions: 2,
                    scored: 1,
                    passed: 1,
                    ..EvalRunCountsV2::default()
                },
                pending_repetitions: 1,
                active_trials: 0,
                finished_repetitions: 1,
                retry_trials: 0,
                complete: None,
            }),
            EvalRunEventV2::Phase(EvalRunPhaseV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Phase,
                sequence: 3,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: None,
                phase: EvalRunPrepPhaseV2::Images,
            }),
            EvalRunEventV2::SourcesProgress(EvalRunSourcesProgressV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::SourcesProgress,
                sequence: 4,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(2),
                completed: 7,
                total: 12,
            }),
            EvalRunEventV2::ImagesProgress(EvalRunImagesProgressV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::ImagesProgress,
                sequence: 5,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(3),
                settled: 9,
                reused: 6,
                failed: 1,
                total: 12,
            }),
            EvalRunEventV2::TrialStarted(EvalRunTrialStartedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialStarted,
                sequence: 6,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(4),
                revision: None,
                trial: trial.clone(),
                is_verify_only: false,
                is_replayed: false,
            }),
            EvalRunEventV2::AgentStageSealed(EvalRunAgentStageSealedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::AgentStageSealed,
                sequence: 7,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(5),
                revision: None,
                trial: trial.clone(),
                trajectory_sha256: "a".repeat(64),
            }),
            EvalRunEventV2::TrialStage(EvalRunTrialStageV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialStage,
                sequence: 8,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(1),
                trial: trial.clone(),
                stage: TrialStage::Agent,
            }),
            EvalRunEventV2::TrialBudget(EvalRunTrialBudgetV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialBudget,
                sequence: 9,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: None,
                trial: trial.clone(),
                model_calls: Some(200),
                wall_time_ns: Some(1_800_000_000_000),
            }),
            EvalRunEventV2::TrialActivity(EvalRunTrialActivityV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialActivity,
                sequence: 10,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(9),
                trial: trial.clone(),
                calls: 9,
                failed_calls: 1,
                input_tokens: 1_000,
                output_tokens: 250,
                last_latency_ns: Some(1_500_000_000),
            }),
            EvalRunEventV2::TrialCall(EvalRunTrialCallV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialCall,
                sequence: 11,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(4),
                trial: trial.clone(),
                is_issued: true,
                is_completed: true,
                latency_ns: Some(1_500_000_000),
                time_to_first_token_ns: Some(200_000_000),
                usage: Some(EvalRunSettledUsageV2 {
                    prompt_tokens: 100,
                    cached_prompt_tokens: 40,
                    completion_tokens: 10,
                }),
            }),
            EvalRunEventV2::TrialFinished(EvalRunTrialFinishedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialFinished,
                sequence: 12,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(6),
                revision: None,
                trial: trial.clone(),
                classification: scored(true),
                reward: Some(1.0),
                record: RunRelativePath::new("records/bf16/verify-1/verification.json")
                    .expect("safe"),
                trajectory_sha256: Some("b".repeat(64)),
                stop: Some(AgentStopReason::Submitted),
                frozen_patch: true,
                session_retire_errors: 2,
                is_replayed: false,
            }),
            EvalRunEventV2::TrialRetry(EvalRunTrialRetryV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::TrialRetry,
                sequence: 13,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(7),
                revision: None,
                trial: trial.clone(),
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::TrajectoryStorage,
                },
                is_verify_only: false,
            }),
            EvalRunEventV2::ProfileAborted(EvalRunProfileAbortedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::ProfileAborted,
                sequence: 14,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(8),
                revision: None,
                endpoint_profile_id: "bf16".to_owned(),
                class: ProviderFailureClass::Auth,
            }),
            EvalRunEventV2::AdmissionPaused(EvalRunAdmissionPausedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::AdmissionPaused,
                sequence: 15,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: Some(1),
                is_paused: true,
            }),
            EvalRunEventV2::Closed(EvalRunClosedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Closed,
                sequence: 16,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(9),
                revision: None,
                is_complete: true,
            }),
            EvalRunEventV2::LifecycleRecordUnprojected(EvalRunLifecycleRecordUnprojectedV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::LifecycleRecordUnprojected,
                sequence: 17,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: Some(10),
                revision: None,
                record_kind: "step_sealed".to_owned(),
            }),
            EvalRunEventV2::ObservationUnavailable(EvalRunObservationUnavailableV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::ObservationUnavailable,
                sequence: 18,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: None,
                reason: "journal state mismatch".to_owned(),
            }),
        ]
    }

    #[test]
    fn every_kind_spelling_parses_and_no_other_does() {
        assert_eq!(EvalRunEventKindV2::ALL.len(), 19);
        for kind in EvalRunEventKindV2::ALL {
            assert_eq!(EvalRunEventKindV2::parse(kind.as_str()), Some(kind));
        }
        for unknown in [
            "eval_event",
            "attempt_start",
            "run_started",
            "",
            "SUITE_PLAN",
            "trial_budget_observation",
        ] {
            assert_eq!(EvalRunEventKindV2::parse(unknown), None, "{unknown:?}");
        }
    }

    #[test]
    fn every_kind_round_trips_through_its_encoded_frame() {
        for event in one_of_each_kind() {
            let encoded = event.encode().expect("encodes");
            let frame: Value = serde_json::from_str(&encoded).expect("valid json");
            assert_eq!(frame["protocol_version"], 2);
            assert_eq!(frame["event"], event.kind().as_str());
            let decoded = decode_eval_run_event(encoded.as_bytes()).expect("decodes");
            assert_eq!(decoded, event, "{encoded}");
        }
    }

    #[test]
    fn an_absent_optional_stays_absent_on_the_wire() {
        let event = EvalRunEventV2::TrialBudget(EvalRunTrialBudgetV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialBudget,
            sequence: 0,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: AT,
            journal_seq: None,
            revision: None,
            trial: trial("alpha", 0),
            model_calls: None,
            wall_time_ns: None,
        });
        let frame: Value =
            serde_json::from_str(&event.encode().expect("encodes")).expect("valid json");
        // An unconfigured ceiling is absent, never a zero ceiling.
        assert!(frame.get("model_calls").is_none(), "{frame}");
        assert!(frame.get("wall_time_ns").is_none(), "{frame}");
        assert!(frame.get("journal_seq").is_none(), "{frame}");
        assert!(frame.get("revision").is_none(), "{frame}");
    }

    fn mutated_frame(sequence: u64, mutate: impl FnOnce(&mut Value)) -> Vec<u8> {
        let event = one_of_each_kind()
            .into_iter()
            .find(|event| event.sequence() == sequence)
            .expect("a kind with that sequence");
        let mut frame: Value =
            serde_json::from_str(&event.encode().expect("encodes")).expect("valid json");
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    }

    #[test]
    fn unknown_fields_are_refused() {
        let frame = mutated_frame(6, |frame| {
            frame["unexpected"] = json!("x");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::Malformed(_))
        ));
    }

    #[test]
    fn missing_required_fields_are_refused() {
        for sequence in [6, 12, 16] {
            let frame = mutated_frame(sequence, |frame| {
                let object = frame.as_object_mut().expect("object");
                object.remove("trial");
                object.remove("is_complete");
            });
            assert!(
                matches!(
                    decode_eval_run_event(&frame),
                    Err(EvalRunEventError::Malformed(_))
                ),
                "sequence {sequence} must refuse a missing required field"
            );
        }
    }

    #[test]
    fn bad_vocabulary_spellings_are_refused() {
        // An unknown kind discriminator.
        let frame = mutated_frame(6, |frame| {
            frame["event"] = json!("attempt_start");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::UnknownKind { .. })
        ));
        // A misspelled payload vocabulary value.
        let frame = mutated_frame(8, |frame| {
            frame["stage"] = json!("provisioning");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::Malformed(_))
        ));
        // A misspelled preparation phase.
        let frame = mutated_frame(3, |frame| {
            frame["phase"] = json!("resolve_deps");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::Malformed(_))
        ));
    }

    #[test]
    fn unknown_schema_versions_are_refused() {
        for version in [json!(1), json!(3), json!(null)] {
            let frame = mutated_frame(6, |frame| {
                frame["protocol_version"] = version.clone();
            });
            assert!(
                matches!(
                    decode_eval_run_event(&frame),
                    Err(EvalRunEventError::UnsupportedVersion { .. })
                ),
                "{version} must be refused"
            );
        }
        // A frame that declares no kind at all.
        let frame = mutated_frame(6, |frame| {
            frame.as_object_mut().expect("object").remove("event");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::MissingKind)
        ));
    }

    #[test]
    fn a_journal_derived_kind_must_name_its_journal_position() {
        let frame = mutated_frame(12, |frame| {
            frame.as_object_mut().expect("object").remove("journal_seq");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::JournalPositionRule {
                kind: "trial_finished",
                required: true,
                ..
            })
        ));
        // A provisional kind may not claim one.
        let frame = mutated_frame(8, |frame| {
            frame["journal_seq"] = json!(5);
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::JournalPositionRule {
                kind: "trial_stage",
                required: false,
                ..
            })
        ));
    }

    #[test]
    fn a_revisable_kind_must_carry_a_revision_and_a_singleton_must_not() {
        let frame = mutated_frame(2, |frame| {
            frame.as_object_mut().expect("object").remove("revision");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::RevisionRule {
                kind: "progress",
                required: true,
                ..
            })
        ));
        let frame = mutated_frame(12, |frame| {
            frame["revision"] = json!(4);
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::RevisionRule {
                kind: "trial_finished",
                required: false,
                ..
            })
        ));
    }

    #[test]
    fn a_suite_plan_naming_an_undeclared_profile_is_refused() {
        let frame = mutated_frame(0, |frame| {
            frame["repetitions"] = json!([{
                "endpoint_profile_id": "fp8",
                "task_id": "alpha",
                "repetition_index": 0
            }]);
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::PlanProfileUnknown { profile }) if profile == "fp8"
        ));
    }

    #[test]
    fn oversized_frames_are_refused_before_parsing() {
        let frame = vec![b' '; MAX_EVAL_RUN_EVENT_FRAME_BYTES + 1];
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::Oversize { .. })
        ));
    }

    /// One `plan` event whose serialization is exactly `target` bytes.
    ///
    /// `profiles` is the event's only unbounded-count member, so it is the only
    /// padding this fixture can use: every other field is a bounded identity or
    /// free-text value. The first entry costs its own length plus two quote
    /// bytes, and every later entry also costs a separating comma.
    fn plan_serialized_to(target: usize) -> EvalRunEventV2 {
        let build = |profiles: Vec<String>| {
            EvalRunEventV2::Plan(EvalRunPlanV2 {
                protocol_version: EVAL_RUN_PROTOCOL_VERSION,
                event: EvalRunEventKindV2::Plan,
                sequence: 0,
                eval_run_id: RUN.to_owned(),
                generation: 0,
                observed_at_ns: AT,
                journal_seq: None,
                revision: None,
                subtitle: None,
                profiles,
                repetitions: Vec::new(),
                concurrency: 1,
                is_regrade: false,
            })
        };
        let base = serde_json::to_string(&build(Vec::new()))
            .expect("serializes")
            .len();
        assert!(target >= base, "the target is below the event's own size");
        // The first entry's length shifts the residue, so the search over it is
        // what makes an exact landing reachable for any target.
        for first in (1..=MAX_EVAL_RUN_ID_CHARS).rev() {
            let mut profiles = vec!["p".repeat(first)];
            let mut remaining = target - base;
            if remaining < first + 2 {
                continue;
            }
            remaining -= first + 2;
            while remaining >= 4 {
                let length = (remaining - 3).min(MAX_EVAL_RUN_ID_CHARS);
                profiles.push("p".repeat(length));
                remaining -= length + 3;
            }
            if remaining == 0 {
                let event = build(profiles);
                assert_eq!(
                    serde_json::to_string(&event).expect("serializes").len(),
                    target
                );
                return event;
            }
        }
        panic!("no profile padding lands on exactly {target} bytes");
    }

    /// The frame bound is LF-inclusive for the encoder, the writer and the
    /// reader alike: 1 MiB total succeeds and one byte over refuses, so a
    /// producer can never hand a consumer a frame the consumer must refuse.
    #[test]
    fn the_frame_bound_counts_the_framing_newline_end_to_end() {
        let limit = MAX_EVAL_RUN_EVENT_FRAME_BYTES;
        // The largest payload the encoder admits is `limit - 1`: with its own
        // framing LF that is exactly the 1 MiB bound.
        let event = plan_serialized_to(limit - 1);
        let encoded = event.encode().expect("encodes at the bound");
        assert_eq!(encoded.len() + 1, limit);
        // The writer appends the LF, and the bounded reader delivers the
        // payload back with the LF inside its own count.
        let mut stream = encoded.clone().into_bytes();
        stream.push(b'\n');
        let mut reader = Cursor::new(stream);
        let frame = read_bounded_eval_run_frame(&mut reader, limit)
            .expect("reads")
            .expect("one frame");
        assert_eq!(frame.len() + 1, limit);
        assert_eq!(decode_eval_run_event(&frame).expect("decodes"), event);
        assert!(
            read_bounded_eval_run_frame(&mut reader, limit)
                .expect("clean eof")
                .is_none()
        );
        // One byte over: the encoder refuses it, and neither the reader nor the
        // decoder delivers the same over-bound frame.
        let over = plan_serialized_to(limit);
        assert!(matches!(
            over.encode(),
            Err(EvalRunEventError::Oversize { limit: l, actual }) if l == limit && actual == limit + 1
        ));
        let mut stream = vec![b' '; limit];
        stream.push(b'\n');
        let mut reader = Cursor::new(stream);
        assert!(matches!(
            read_bounded_eval_run_frame(&mut reader, limit),
            Err(EvalRunFrameError::OverLimit { limit: l }) if l == limit
        ));
        assert!(matches!(
            decode_eval_run_event(&vec![b' '; limit]),
            Err(EvalRunEventError::Oversize { limit: l, actual }) if l == limit && actual == limit + 1
        ));
    }

    #[test]
    fn an_unsafe_identity_is_refused() {
        let frame = mutated_frame(0, |frame| {
            frame["eval_run_id"] = json!("");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::InvalidIdentity {
                what: "suite run id"
            })
        ));
        // A trial key's own admission rules still apply on the wire.
        let frame = mutated_frame(0, |frame| {
            frame["repetitions"] = json!([{
                "endpoint_profile_id": "bf16",
                "task_id": "../etc",
                "repetition_index": 0
            }]);
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::Malformed(_))
        ));
    }

    #[test]
    fn encode_refuses_an_event_that_violates_its_kind_rules() {
        let mut event = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::TrialFinished)
            .expect("trial_finished");
        let EvalRunEventV2::TrialFinished(finished) = &mut event else {
            panic!("trial_finished")
        };
        finished.journal_seq = None;
        assert!(matches!(
            event.encode(),
            Err(EvalRunEventError::JournalPositionRule { .. })
        ));
    }

    // ---- bounded newline-delimited framing --------------------------------

    #[test]
    fn reads_one_frame_and_strips_newline() {
        let mut reader = Cursor::new(b"{\"a\":1}\n".to_vec());
        let frame = read_bounded_eval_run_frame(&mut reader, 1024)
            .unwrap()
            .unwrap();
        assert_eq!(frame, b"{\"a\":1}");
    }

    #[test]
    fn reads_multiple_frames_from_one_read_call_worth_of_buffer() {
        let mut reader = Cursor::new(b"{\"a\":1}\n{\"b\":2}\n".to_vec());
        let first = read_bounded_eval_run_frame(&mut reader, 1024)
            .unwrap()
            .unwrap();
        let second = read_bounded_eval_run_frame(&mut reader, 1024)
            .unwrap()
            .unwrap();
        assert_eq!(first, b"{\"a\":1}");
        assert_eq!(second, b"{\"b\":2}");
        assert!(
            read_bounded_eval_run_frame(&mut reader, 1024)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn clean_eof_before_any_byte_is_none_and_a_blank_line_is_empty() {
        let mut reader = Cursor::new(Vec::new());
        assert!(
            read_bounded_eval_run_frame(&mut reader, 1024)
                .unwrap()
                .is_none()
        );
        let mut reader = Cursor::new(b"\n".to_vec());
        assert!(matches!(
            read_bounded_eval_run_frame(&mut reader, 1024),
            Err(EvalRunFrameError::Empty)
        ));
    }

    #[test]
    fn over_limit_and_invalid_utf8_frames_fail_closed() {
        let mut reader = Cursor::new(vec![b'a'; 200]);
        assert!(matches!(
            read_bounded_eval_run_frame(&mut reader, 64),
            Err(EvalRunFrameError::OverLimit { limit: 64 })
        ));
        let mut reader = Cursor::new(vec![0xff, 0xfe, b'\n']);
        assert!(matches!(
            read_bounded_eval_run_frame(&mut reader, 1024),
            Err(EvalRunFrameError::InvalidUtf8)
        ));
    }

    #[test]
    fn final_line_without_trailing_newline_still_decodes() {
        let mut reader = Cursor::new(b"{\"a\":1}".to_vec());
        let frame = read_bounded_eval_run_frame(&mut reader, 1024)
            .unwrap()
            .unwrap();
        assert_eq!(frame, b"{\"a\":1}");
    }

    // ---- the journal stays authoritative ----------------------------------

    /// The journal owner's committed view, as the admission boundary consumes
    /// it.
    struct JournalView {
        generation: Option<u32>,
        closed: bool,
        records: Vec<EvalJournalEvent>,
        repetitions: Vec<RepetitionKey>,
    }

    impl EvalJournalAuthority for JournalView {
        fn generation(&self) -> Option<u32> {
            self.generation
        }

        fn is_closed(&self) -> bool {
            self.closed
        }

        fn committed_at(&self, seq: u64) -> Option<&EvalJournalEvent> {
            self.records.get(usize::try_from(seq).ok()?)
        }

        fn planned_repetitions(&self) -> &[RepetitionKey] {
            &self.repetitions
        }
    }

    fn finished_record(task: &str, index: u32, passed: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: trial(task, index),
            classification: scored(passed),
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("records/bf16.jsonl").expect("safe"),
            trajectory_sha256: None,
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
        }
    }

    fn journal_view() -> JournalView {
        JournalView {
            generation: Some(0),
            closed: false,
            records: vec![
                EvalJournalEvent::TrialStarted {
                    key: trial("alpha", 0),
                    verify_only: false,
                },
                EvalJournalEvent::TrialStarted {
                    key: trial("alpha", 1),
                    verify_only: true,
                },
                finished_record("alpha", 0, true),
                EvalJournalEvent::Closed { complete: true },
            ],
            repetitions: vec![repetition("alpha"), repetition("beta")],
        }
    }

    fn wire_trial_started(sequence: u64, journal_seq: u64, verify_only: bool) -> EvalRunEventV2 {
        EvalRunEventV2::TrialStarted(EvalRunTrialStartedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialStarted,
            sequence,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: AT,
            journal_seq: Some(journal_seq),
            revision: None,
            trial: trial("alpha", 0),
            is_verify_only: verify_only,
            is_replayed: false,
        })
    }

    fn wire_trial_finished(sequence: u64, journal_seq: u64, passed: bool) -> EvalRunEventV2 {
        EvalRunEventV2::TrialFinished(EvalRunTrialFinishedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::TrialFinished,
            sequence,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: AT,
            journal_seq: Some(journal_seq),
            revision: None,
            trial: trial("alpha", 0),
            classification: scored(passed),
            reward: passed.then_some(1.0),
            record: RunRelativePath::new("records/bf16.jsonl").expect("safe"),
            trajectory_sha256: None,
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
            is_replayed: false,
        })
    }

    fn wire_suite_closed(sequence: u64, journal_seq: u64, is_complete: bool) -> EvalRunEventV2 {
        EvalRunEventV2::Closed(EvalRunClosedV2 {
            protocol_version: EVAL_RUN_PROTOCOL_VERSION,
            event: EvalRunEventKindV2::Closed,
            sequence,
            eval_run_id: RUN.to_owned(),
            generation: 0,
            observed_at_ns: AT,
            journal_seq: Some(journal_seq),
            revision: None,
            is_complete,
        })
    }

    #[test]
    fn a_wire_fact_agreeing_with_the_journal_is_admitted() {
        let authority = journal_view();
        wire_trial_started(0, 0, false)
            .admit(&authority)
            .expect("a matching committed start is admitted");
        wire_trial_finished(1, 2, true)
            .admit(&authority)
            .expect("a matching committed terminal is admitted");
        wire_suite_closed(2, 3, true)
            .admit(&authority)
            .expect("a matching committed close is admitted");
        // The close is authoritative: a wire frame claiming an incomplete
        // close for a journal that committed a complete one is refused.
        assert_eq!(
            wire_suite_closed(2, 3, false).admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "closed",
                seq: 3,
            })
        );
    }

    #[test]
    fn a_wire_fact_contradicting_the_journal_terminal_is_refused() {
        let authority = journal_view();
        // The journal committed a pass; a wire frame claiming a failure for
        // the same position cannot override it.
        assert_eq!(
            wire_trial_finished(1, 2, false).admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "trial_finished",
                seq: 2,
            })
        );
        // Nor can it misreport the committed start's verify-only flag.
        assert_eq!(
            wire_trial_started(0, 0, true).admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "trial_started",
                seq: 0,
            })
        );
    }

    #[test]
    fn a_wire_fact_naming_a_position_or_record_the_journal_lacks_is_refused() {
        let authority = journal_view();
        assert_eq!(
            wire_trial_finished(1, 99, true).admit(&authority),
            Err(JournalConflict::JournalPositionAbsent { seq: 99 })
        );
        // Position 1 holds a start, not the terminal the frame claims.
        assert_eq!(
            wire_trial_finished(1, 1, true).admit(&authority),
            Err(JournalConflict::JournalKindMismatch {
                kind: "trial_finished",
                seq: 1,
                found: "trial_started",
            })
        );
    }

    #[test]
    fn a_wire_fact_naming_another_generation_is_refused() {
        let authority = journal_view();
        let mut event = wire_trial_finished(1, 2, true);
        let EvalRunEventV2::TrialFinished(finished) = &mut event else {
            panic!("trial_finished")
        };
        finished.generation = 1;
        assert_eq!(
            event.admit(&authority),
            Err(JournalConflict::GenerationMismatch {
                wire: 1,
                journal: 0,
            })
        );
        let unopened = JournalView {
            generation: None,
            ..authority
        };
        assert_eq!(
            wire_trial_finished(1, 2, true).admit(&unopened),
            Err(JournalConflict::JournalNotOpened)
        );
    }

    #[test]
    fn a_journal_derived_kind_must_name_its_journal_position_for_the_new_kinds_too() {
        // `generation_opened` without its journal position.
        let frame = mutated_frame(1, |frame| {
            frame.as_object_mut().expect("object").remove("journal_seq");
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::JournalPositionRule {
                kind: "generation_opened",
                required: true,
                ..
            })
        ));
        // `lifecycle_record_unprojected` claiming a stream revision.
        let frame = mutated_frame(17, |frame| {
            frame["revision"] = json!(1);
        });
        assert!(matches!(
            decode_eval_run_event(&frame),
            Err(EvalRunEventError::RevisionRule {
                kind: "lifecycle_record_unprojected",
                required: false,
                ..
            })
        ));
    }

    #[test]
    fn the_new_journal_derived_kinds_admit_only_facts_the_journal_holds() {
        use crate::model::wire::journal::JOURNAL_SCHEMA;
        use crate::model::wire::step::identity::StepKey;
        let authority = JournalView {
            generation: Some(0),
            closed: false,
            records: vec![
                EvalJournalEvent::Opened {
                    schema: JOURNAL_SCHEMA.to_owned(),
                    generation: 0,
                    plan_digest: "d".repeat(64),
                    comparability_key: "c".repeat(64),
                    aiperf: "aiperf test".to_owned(),
                },
                EvalJournalEvent::AgentStageSealed {
                    key: trial("alpha", 0),
                    trajectory_sha256: "a".repeat(64),
                },
                EvalJournalEvent::StepAgentRecorded {
                    step: StepKey {
                        attempt: trial("alpha", 0),
                        plan_digest: "d".repeat(64),
                        ordinal: 0,
                    },
                    record: RunRelativePath::new(
                        "trials/bf16/alpha/rep-0/trial-0/step-0/session.json",
                    )
                    .expect("safe"),
                },
            ],
            repetitions: vec![repetition("alpha")],
        };
        let mut opened = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::GenerationOpened)
            .expect("generation_opened");
        opened
            .admit(&authority)
            .expect("a generation_opened agreeing with the committed record is admitted");
        // A different plan identity than the committed Opened's is refused.
        let EvalRunEventV2::GenerationOpened(event) = &mut opened else {
            panic!("generation_opened")
        };
        event.plan_digest = "e".repeat(64);
        assert_eq!(
            opened.admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "generation_opened",
                seq: 0,
            })
        );
        // A position holding a different committed record.
        let EvalRunEventV2::GenerationOpened(event) = &mut opened else {
            panic!("generation_opened")
        };
        event.plan_digest = "d".repeat(64);
        event.journal_seq = Some(1);
        assert_eq!(
            opened.admit(&authority),
            Err(JournalConflict::JournalKindMismatch {
                kind: "generation_opened",
                seq: 1,
                found: "agent_stage_sealed",
            })
        );

        let mut sealed = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::AgentStageSealed)
            .expect("agent_stage_sealed");
        let EvalRunEventV2::AgentStageSealed(event) = &mut sealed else {
            panic!("agent_stage_sealed")
        };
        event.journal_seq = Some(1);
        event.trial = trial("alpha", 0);
        sealed
            .admit(&authority)
            .expect("a seal agreeing with the committed record is admitted");
        // A trajectory digest the journal does not hold is refused.
        let EvalRunEventV2::AgentStageSealed(event) = &mut sealed else {
            panic!("agent_stage_sealed")
        };
        event.trajectory_sha256 = "b".repeat(64);
        assert_eq!(
            sealed.admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "agent_stage_sealed",
                seq: 1,
            })
        );

        let mut unprojected = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::LifecycleRecordUnprojected)
            .expect("lifecycle_record_unprojected");
        let EvalRunEventV2::LifecycleRecordUnprojected(event) = &mut unprojected else {
            panic!("lifecycle_record_unprojected")
        };
        event.journal_seq = Some(2);
        event.record_kind = "step_agent_recorded".to_owned();
        unprojected
            .admit(&authority)
            .expect("an unprojected record naming the committed record's own tag is admitted");
        // A tag that is not the committed record's is refused.
        let EvalRunEventV2::LifecycleRecordUnprojected(event) = &mut unprojected else {
            panic!("lifecycle_record_unprojected")
        };
        event.record_kind = "step_sealed".to_owned();
        assert_eq!(
            unprojected.admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "lifecycle_record_unprojected",
                seq: 2,
            })
        );
        // And an explicitly mapped record can never be re-presented as
        // unprojected: position 0 holds the Opened the vocabulary maps.
        let EvalRunEventV2::LifecycleRecordUnprojected(event) = &mut unprojected else {
            panic!("lifecycle_record_unprojected")
        };
        event.journal_seq = Some(0);
        event.record_kind = "opened".to_owned();
        assert_eq!(
            unprojected.admit(&authority),
            Err(JournalConflict::JournalFactMismatch {
                kind: "lifecycle_record_unprojected",
                seq: 0,
            })
        );
    }

    #[test]
    fn a_provisional_fact_after_the_journal_closed_is_refused() {
        let authority = JournalView {
            closed: true,
            ..journal_view()
        };
        let stage = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::TrialStage)
            .expect("trial_stage");
        assert_eq!(
            stage.admit(&authority),
            Err(JournalConflict::ProvisionalAfterClose {
                kind: "trial_stage",
            })
        );
        // The observer's own coverage notice is not a live fact of the run,
        // so the close does not supersede it.
        let unavailable = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::ObservationUnavailable)
            .expect("observation_unavailable");
        unavailable
            .admit(&authority)
            .expect("an observer notice stays admissible");
    }

    #[test]
    fn a_provisional_fact_for_an_unplanned_trial_is_refused() {
        let authority = journal_view();
        let mut event = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::TrialActivity)
            .expect("trial_activity");
        let EvalRunEventV2::TrialActivity(activity) = &mut event else {
            panic!("trial_activity")
        };
        activity.trial = trial("gamma", 0);
        assert_eq!(
            event.admit(&authority),
            Err(JournalConflict::TrialNotAdmitted {
                kind: "trial_activity",
            })
        );
        // A planned repetition's live activity is admitted.
        let EvalRunEventV2::TrialActivity(activity) = &mut event else {
            panic!("trial_activity")
        };
        activity.trial = trial("beta", 0);
        event
            .admit(&authority)
            .expect("a planned repetition's live activity is admitted");
    }

    #[test]
    fn a_wire_plan_may_restate_but_never_replace_the_admitted_membership() {
        let authority = journal_view();
        let plan = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == EvalRunEventKindV2::Plan)
            .expect("plan");
        plan.admit(&authority)
            .expect("the admitted membership is restated");

        let EvalRunEventV2::Plan(mut mismatched) = plan else {
            panic!("plan")
        };
        mismatched.repetitions.push(repetition("gamma"));
        assert_eq!(
            EvalRunEventV2::Plan(mismatched).admit(&authority),
            Err(JournalConflict::PlanMismatch)
        );
    }

    #[test]
    fn a_wire_event_violating_its_own_kind_rules_is_not_admitted() {
        let authority = journal_view();
        let EvalRunEventV2::TrialFinished(mut finished) = wire_trial_finished(1, 2, true) else {
            panic!("trial_finished")
        };
        finished.journal_seq = None;
        assert!(matches!(
            EvalRunEventV2::TrialFinished(finished).admit(&authority),
            Err(JournalConflict::Malformed {
                kind: "trial_finished",
                ..
            })
        ));
    }
}
