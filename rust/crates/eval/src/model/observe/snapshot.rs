// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded snapshot: one consistent revision of the projection.
//!
//! A snapshot is the subscription's starting boundary: identity, capability
//! map, aggregate state with explicit populations, the first repetition page,
//! and the retained event window. Execution, admission, cancellation, seal,
//! release, and report delivery are independent facts and never merged into
//! one status word.
//!
//! The serialized body never exceeds
//! [`crate::model::observe::bounds::MAX_SNAPSHOT_BYTES`]: live-trial rows cap at
//! [`crate::model::observe::bounds::MAX_LIVE_TRIAL_ROWS`] with an explicit
//! [`ObserveSnapshot::live_trials_coverage`] marker, metadata is bounded
//! by construction (capped unprojected record kinds with truncated keys,
//! durable bounded gap warnings), and a boundary whose requested first page
//! would still overflow degrades — page and live rows shorten, then the
//! first page drops to summary-only, ultimately to typed coverage markers —
//! under a typed [`ObserveSnapshot::degraded`] marker while every repetition
//! row stays reachable through `next_cursor` paging. An over-bound body is
//! never emitted.

use std::collections::BTreeMap;

use crate::model::report::classification::TrialClassification;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::stage::TrialStage;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use serde::{Deserialize, Serialize};

use crate::model::observe::capability::{CapabilityMap, Coverage, TypedReason};
use crate::model::observe::identity::{
    EntityId, JournalPosition, ObservationEpoch, RunIdentity, StreamSequence,
};

/// The segregated score authority behind an accepted terminal, mirrored from
/// [`crate::model::report::vocabulary::Authority`] into observation vocabulary
/// so per-authority estimates can map-key without pooling: the report
/// vocabulary forbids pooling authorities, and this contract carries them
/// separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreAuthority {
    /// Native AIPerf verifier evidence is sealed by the protected owner.
    AiperfVerified,
    /// A separately validated Harbor harness reported the reward.
    HarborReported,
    /// No live-agent verifier established score authority. Unverified
    /// replay contributes no accuracy sample (the canonical owner
    /// classifies it as excluded with invalid-verifier evidence), so this
    /// never keys a `pass_at_1_by_authority` estimate.
    Unverified,
}

impl From<crate::model::report::vocabulary::Authority> for ScoreAuthority {
    fn from(authority: crate::model::report::vocabulary::Authority) -> Self {
        match authority {
            crate::model::report::vocabulary::Authority::AiperfVerified => Self::AiperfVerified,
            crate::model::report::vocabulary::Authority::HarborReported => Self::HarborReported,
            crate::model::report::vocabulary::Authority::Unverified => Self::Unverified,
        }
    }
}

/// Suite execution progress, independent of seal/release/report state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExecutionStatus {
    /// Plan resolution, sources, preflight, images, eligibility: no trial has
    /// been admitted yet. Never rendered as "0 of 0 completed".
    Preparing,
    /// Trials are being admitted and executed.
    Running,
    /// Execution may have ended; evidence and report work continues.
    Finalizing,
    /// The generation closed with a durable close record.
    Finished,
    /// The process ended without a close/terminal receipt; the run is
    /// unresolved, not complete.
    Unresolved,
}

/// Whether new trials are being admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum AdmissionStatus {
    /// Admission is open.
    Open,
    /// The admission breaker paused new trials.
    Paused,
    /// Admission is closed (the plan is fully admitted or aborted).
    Closed,
}

/// Cancellation is its own axis: requested is not proved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancellationStatus {
    /// No cancellation has been requested.
    NotRequested,
    /// Cancellation was requested; it is not yet proved.
    Requested,
    /// Cancellation is durably confirmed.
    Confirmed,
}

/// Whether results are sealed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SealStatus {
    /// Results are not sealed.
    NotSealed,
    /// Results are sealed.
    Sealed,
}

/// Resource release is displayed only when established.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseStatus {
    /// No established release fact.
    Unknown,
    /// Resources are released (an established receipt exists).
    Released,
    /// Resources are known to still be held.
    Held,
}

/// The finalized report's availability and identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReportStatus {
    /// No final report yet.
    Pending,
    /// A final report exists with this identity.
    Available {
        /// The report generation.
        generation: u32,
        /// The report artifact's lowercase hex SHA-256.
        sha256: String,
        /// The highest journal generation the publication's manifest binds
        /// (its journal-prefix coverage — a different ordinal space from
        /// `generation`).
        covered_journal_generation: u32,
    },
    /// The established publication LAGS the latest durably closed journal
    /// lineage (a newer lineage has not published its final report — the
    /// normal handoff gap, or a failed republication). The verified artifact
    /// stays viewable with its identity, but it is never presented as the
    /// current final authority. Derived at presentation from the established
    /// identity and the journal frontier — never an applied fact.
    Stale {
        /// The stale report generation.
        generation: u32,
        /// The stale report artifact's lowercase hex SHA-256.
        sha256: String,
        /// The highest journal generation the stale publication covers.
        covered_journal_generation: u32,
        /// The latest durably closed journal generation it lags.
        latest_journal_generation: u32,
    },
    /// The final report could not be produced or fetched; the live rows are
    /// retained and labelled, never vanished.
    Unavailable {
        /// Why.
        reason: TypedReason,
    },
}

/// Run-wide aggregate state with explicit populations. Durable summary counts
/// use the latest accepted terminal per repetition (retained across re-opened
/// executions until a later terminal supersedes it); resource usage includes
/// distinct finished trials, including superseded retries — those
/// populations intentionally differ.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunAggregates {
    /// Resolved task × profile × repetition membership. Fixed per profile;
    /// never inferred from arrived rows.
    pub requested_repetitions: u64,
    /// Repetitions with an accepted terminal classification.
    pub finished_repetitions: u64,
    /// Trials with a durable start and no terminal ("started, not
    /// terminal"; not proof a process is alive).
    pub active_trials: u64,
    /// Requested repetitions with no admitted trial yet.
    pub pending_repetitions: u64,
    /// Additional infrastructure-retry trials under their original
    /// repetition. Reliability and resource count, never score-denominator
    /// inflation.
    pub retry_trials: u64,
    /// Repetitions scored (passed or failed) under an established score
    /// authority. A `Scored` terminal carrying `unverified` replay authority
    /// is not verifier evidence (the canonical owner classifies it as
    /// excluded with invalid-verifier evidence) and never counts here.
    pub scored: u64,
    /// Repetitions excluded with a typed reason — including terminals whose
    /// claimed score carried no established score authority (unverified
    /// replay is excluded coverage, never an accuracy sample).
    pub excluded: u64,
    /// Repetitions terminal by infrastructure failure.
    pub infrastructure_failed: u64,
    /// Repetitions unscored with a typed reason.
    pub unscored: u64,
    /// Repetitions terminal by harness fault; a prominent integrity warning.
    pub harness_fault: u64,
    /// Requested repetitions their profile aborted before admitting (a
    /// first-call credential or model-name failure). Neither finished nor
    /// pending; kept visible so an abort never reads as silent progress or a
    /// shrunk denominator.
    pub not_admitted_repetitions: u64,
    /// Scored repetitions over requested repetitions.
    pub scoring_coverage: Coverage,
    /// Distinct tasks contributing at least one scored repetition across all
    /// score authorities (a coverage count, not an estimate population: each
    /// authority's `pass_at_1_by_authority` entry averages over its own
    /// contributing tasks).
    pub tasks_with_scored_coverage: u64,
    /// Provisional pass@1 under the canonical task-level estimator
    /// (`aiperf_eval::model::report::run_report` `task_pass` /
    /// `finite_sample_moments`): per task id, passed scored repetitions over
    /// scored repetitions of the latest accepted terminal per trial — only
    /// `Scored { passed, .. }` classifications enter, never exclusions,
    /// unscored, or infrastructure outcomes — then the mean of those
    /// fractions over the tasks with at least one scored repetition. Never a
    /// pooled passed/finished ratio, and never pooled across score
    /// authorities: this carries the single estimate ONLY when every
    /// contributing terminal shares one authority, and is `None` whenever
    /// `pass_at_1_by_authority` holds more than one authority (the breakdown
    /// is then the display source) or no task has scored coverage (the UI
    /// renders "No scored coverage", never 0%); absent on the wire in those
    /// cases. Provisional until the final report's authority; per-profile
    /// estimates remain the report's, and a task id present under several
    /// profiles pools its repetitions into the one task fraction within one
    /// authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_at_1: Option<f64>,
    /// The provisional pass@1 estimate per score authority, each computed by
    /// the canonical task-level estimator within that authority's own scored
    /// population — `harbor_reported` and `aiperf_verified` never pool, and
    /// unverified replay contributes no accuracy sample, so
    /// [`ScoreAuthority::Unverified`] never keys an estimate. Authorities
    /// without scored coverage are absent. Absent on the wire when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pass_at_1_by_authority: BTreeMap<ScoreAuthority, f64>,
    /// Token usage totals over calls with provider-reported usage, plus the
    /// count of calls whose usage is unknown.
    pub token_usage: TokenTotals,
}

/// Token totals over the known population with explicit unknown-call cover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenTotals {
    /// Known provider-reported prompt tokens (including cached).
    pub prompt_tokens: u64,
    /// Known provider-reported cached prompt tokens.
    pub cached_prompt_tokens: u64,
    /// Known provider-reported completion tokens.
    pub completion_tokens: u64,
    /// Issued calls whose usage is known.
    pub calls_known: u64,
    /// Issued calls whose usage is unknown; never zero-filled into the totals.
    pub calls_unknown: u64,
}

/// One trial's projected row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepetitionSummary {
    /// The repetition.
    pub repetition: RepetitionKey,
    /// Where the repetition stands.
    pub state: RepetitionState,
    /// Last observed activity (observer receipt time), when any.
    pub last_activity_at_ns: Option<i64>,
    /// Settled model calls observed for the repetition's latest trial,
    /// including issued failures.
    pub settled_calls: u64,
    /// The agent-stage seal's observer receipt time of the trial the row
    /// names (the active or the finishing trial), when that trial's
    /// agent stage has sealed. This is the repetition-page half of the
    /// live row's seal fact: a live trial beyond
    /// [`crate::model::observe::bounds::MAX_LIVE_TRIAL_ROWS`] is reachable only through
    /// the repetition pages, so its seal must ride the repetition row for
    /// a reconnecting client to bound its open native spans truthfully.
    /// Absent on the wire when the named trial is unsealed and on
    /// snapshots written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_stage_sealed_at_ns: Option<i64>,
}

/// Where one repetition stands.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum RepetitionState {
    /// Requested, not yet admitted.
    Pending,
    /// Admitted, not terminal.
    Active {
        /// The active trial ordinal.
        trial_index: u32,
        /// The observed stage, when the producer reports stages.
        stage: Option<TrialStage>,
    },
    /// Terminally classified under the stated authority.
    Finished {
        /// The finishing trial ordinal.
        trial_index: u32,
        /// The accepted terminal classification.
        classification: TrialClassification,
        /// The classification's authority (`committed_lifecycle` on a
        /// journaled route, `closure_lifecycle` on the journal-less
        /// direct-terminal route, until the final report validates it).
        authority: crate::model::observe::authority::Authority,
    },
    /// The repetition's profile aborted before this repetition was
    /// admitted (a first-call credential or model-name failure). The
    /// repetition is neither finished nor pending and is never silently
    /// dropped from the denominator.
    NotAdmitted {
        /// The provider failure class that aborted the profile.
        class: ProviderFailureClass,
    },
}

/// A committed journal record this projection does not map explicitly,
/// retained as a visible unprojected record rather than dropped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnprojectedLifecycleRecord {
    /// The journal record's own snake-case `kind` tag.
    pub record_kind: String,
    /// The record's durable journal position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub journal: Option<JournalPosition>,
}

/// One live trial's summary row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveTrialSummary {
    /// The trial.
    pub trial: TrialKey,
    /// The observed stage, when reported.
    pub stage: Option<TrialStage>,
    /// The durable start (journal receipt time), when admitted.
    pub started_at_ns: Option<i64>,
    /// Last observed activity (observer receipt time), when any.
    pub last_activity_at_ns: Option<i64>,
    /// Settled model calls observed, including issued failures.
    pub settled_calls: u64,
    /// The durable agent-stage seal's observer receipt time, when the
    /// trial's agent stage has sealed. The seal proves agent execution
    /// ended — the trajectory is durable — even while verification, and
    /// therefore the trial's terminal, is still pending, so a
    /// reconnecting client that missed the seal envelope can bound the
    /// trial's native spans it never saw settle without inventing a
    /// settlement or a duration. Absent on the wire for unsealed trials
    /// and on snapshots written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_stage_sealed_at_ns: Option<i64>,
}

/// The retained event window's bounds. Eviction is visible through gap
/// notices, never silent completeness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowBounds {
    /// The earliest retained stream sequence, when any.
    pub earliest: Option<StreamSequence>,
    /// The latest retained stream sequence, when any.
    pub latest: Option<StreamSequence>,
}

/// Connection and producer freshness, tracked independently: a healthy
/// transport does not prove a task is alive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Freshness {
    /// The last producer observation's receipt time.
    pub last_producer_observation_at_ns: Option<i64>,
    /// The last transport heartbeat's receipt time.
    pub last_transport_heartbeat_at_ns: Option<i64>,
}

/// A typed observation loss.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GapNotice {
    /// Provisional observations were dropped under queue pressure. Committed
    /// lifecycle is repairable from journal replay.
    ObservationDropped {
        /// How many observations were dropped.
        count: u64,
    },
    /// The retained window evicted events older than the bound.
    WindowEvicted {
        /// The oldest sequence no longer retained.
        evicted_before: StreamSequence,
    },
    /// The producer restarted; the observation epoch advanced. Old ephemeral
    /// events remain explicitly incomplete.
    ProducerRestarted {
        /// The new epoch.
        new_epoch: ObservationEpoch,
    },
    /// A metric's coverage degraded (e.g. capture ended at phase end).
    CoverageDegraded {
        /// The affected entity, when attributable.
        entity: Option<EntityId>,
        /// Why.
        reason: TypedReason,
    },
}

/// One consistent projection revision: the subscription's starting boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObserveSnapshot {
    /// Always [`crate::model::observe::schema::OBSERVE_SCHEMA`].
    pub schema: String,
    /// Who this run is.
    pub run: RunIdentity,
    /// What this surface can truthfully show for the run.
    pub capabilities: CapabilityMap,
    /// The producer's observation epoch at the snapshot boundary.
    pub observation_epoch: ObservationEpoch,
    /// The projection revision; deltas above it apply in order.
    pub snapshot_revision: u64,
    /// The transport sequence at the snapshot boundary: the highest stream
    /// sequence the projection applied before generating this snapshot, when
    /// any. Subscription dedupe compares incoming envelopes' stream sequences
    /// against this value — never against `snapshot_revision`, which is a
    /// projection revision in a different sequence space. Absent on snapshots
    /// written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_boundary: Option<StreamSequence>,
    /// The latest committed journal position projected, when any.
    pub journal: Option<JournalPosition>,
    /// The projected final report's identity, when available.
    pub final_report: ReportStatus,
    /// Execution progress.
    pub execution: ExecutionStatus,
    /// Whether the latest closed generation recorded every trial reaching a
    /// non-infrastructure terminal; absent until a generation closes. A
    /// generation that closed with `false` is finished but never "complete":
    /// missing and infrastructure-failed coverage stays visible beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_generation_complete: Option<bool>,
    /// Admission state.
    pub admission: AdmissionStatus,
    /// Cancellation state.
    pub cancellation: CancellationStatus,
    /// Result sealing.
    pub seal: SealStatus,
    /// Resource release.
    pub release: ReleaseStatus,
    /// Run-wide aggregates.
    pub aggregates: RunAggregates,
    /// The first repetition page.
    pub repetitions: Vec<RepetitionSummary>,
    /// The next repetition page's opaque token, bound to run, epoch,
    /// filter/sort, and this snapshot boundary.
    pub next_cursor: Option<String>,
    /// Currently live trials, capped at
    /// [`crate::model::observe::bounds::MAX_LIVE_TRIAL_ROWS`] rows.
    pub live_trials: Vec<LiveTrialSummary>,
    /// Live-trial row coverage: `known` rows are present in
    /// `live_trials`; `unknown` counts the live rows beyond
    /// [`crate::model::observe::bounds::MAX_LIVE_TRIAL_ROWS`] (or shortened under the body
    /// bound), reachable through the repetition pages' active states. The
    /// cap is a coverage marker, never a silent drop: `known + unknown` is
    /// the full live population. Absent on the wire in snapshots written
    /// before this field existed.
    #[serde(default)]
    pub live_trials_coverage: Coverage,
    /// When the boundary's requested first page plus live rows would exceed
    /// [`crate::model::observe::bounds::MAX_SNAPSHOT_BYTES`], the page and live rows shorten
    /// — or the first page drops to summary-only and metadata to its markers
    /// — and this typed marker names the degradation; every repetition row
    /// stays reachable through `next_cursor` paging. Absent when nothing was
    /// degraded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded: Option<TypedReason>,
    /// The retained event window's bounds.
    pub event_window: WindowBounds,
    /// Freshness of producers and transport.
    pub freshness: Freshness,
    /// Typed observation losses known at the boundary, presented from the
    /// projection's durable gap state (the running dropped total, the latest
    /// eviction high-water, the latest restart epoch, the retained coverage
    /// warnings) so delivery pruning never hides a warning. The per-event
    /// delivery entries delta consumers receive are a separate bounded log.
    pub gaps: Vec<GapNotice>,
    /// The suite's admission concurrency, from the seeded membership.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission_concurrency: Option<u32>,
    /// Observer time this snapshot was generated, from the projection's
    /// injected clock; clients compare it against `freshness` for staleness.
    pub generated_at_ns: i64,
    /// Committed journal records this projection does not map explicitly,
    /// retained visibly rather than dropped. Bounded by
    /// [`crate::model::observe::bounds::MAX_UNPROJECTED_RECORD_KINDS`] kinds with keys
    /// truncated at [`crate::model::observe::bounds::MAX_UNPROJECTED_KIND_CHARS`] under an
    /// explicit `…` marker; kinds beyond the count bound fold into one
    /// explicit `capped` marker row carrying the count and the latest folded
    /// journal position.
    pub unprojected_lifecycle_records: Vec<UnprojectedLifecycleRecord>,
}
