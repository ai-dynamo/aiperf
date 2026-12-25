// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed observation payloads.
//!
//! Lifecycle payloads mirror the suite journal's events with observation-owned
//! vocabulary where the journal's types are suite-internal (`RetryCause`);
//! classification, stop, and stage types are imported from
//! their owning lower-level crates. Live payloads mirror `EvalRunLive`
//! observations, preserving unknown-versus-zero by keeping unreported values
//! absent. No payload carries prompt or tool content: disclosure is
//! progressive and full content is permissioned paged evidence, never a
//! general-subscription field.
//!
//! Journal variants the adapter does not yet explicitly map (for example
//! variants added by a newer scheduler) project as
//! [`ObservationPayload::LifecycleRecordUnprojected`], retaining their journal
//! position and committed authority — never silently dropped.
//!
//! The final report's publication is not a journal fact: the
//! validated-artifact payloads ([`ObservationPayload::ReportFinalized`],
//! [`ObservationPayload::ReportUnavailable`]) carry the serving edge's
//! verified read of the atomic publication (or its failure), so the
//! projection's report axis reconciles provisional live rows against the
//! authoritative final identity without inventing a lifecycle record.

use std::collections::BTreeMap;

use crate::model::report::classification::TrialClassification;
use crate::model::wire::retry::RetryCause;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::stage::TrialStage;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use serde::{Deserialize, Serialize};

use crate::model::observe::capability::TypedReason;

/// The serving edge's published evidence references for one trial. Each value is an opaque, versioned
/// `ev1.` reference minted server-side against the admitted run's bound
/// identity (the evidence scope's plan binding plus the content digest
/// observed at mint); a client can never construct one. A target whose mint
/// failed — missing artifact, a refused validated read, an oversize member —
/// is ABSENT, never fabricated: the UI renders the honest "reference not
/// published" state. The phase-end capture target (`external_transcript`) is
/// an external agent's retained transcript, finalized after the agent phase:
/// a validated artifact, never live telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceRefs {
    /// The validated trajectory (paged rows with bounded previews).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<String>,
    /// The frozen `patch.diff`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<String>,
    /// The journaled standard records (`records.jsonl`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records: Option<String>,
    /// The native client raw-capture lane (`raw.jsonl`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_capture: Option<String>,
    /// Per-verify-generation record references
    /// (`verify-<g>/verification.json`), keyed by generation.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "generation_keyed"
    )]
    pub verification: BTreeMap<u32, String>,
    /// Per-verify-generation captured stdout (`verify-<g>/stdout.txt`).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "generation_keyed"
    )]
    pub verify_stdout: BTreeMap<u32, String>,
    /// Per-verify-generation captured stderr (`verify-<g>/stderr.txt`).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "generation_keyed"
    )]
    pub verify_stderr: BTreeMap<u32, String>,
    /// Per-payload full-content references keyed `"<seq>:<role>"`. A forward
    /// seam: the serving edge does not mint per-payload references yet (they
    /// need per-payload validated reads), so this is always empty today.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trajectory_payloads: BTreeMap<String, String>,
    /// Phase-end capture: the external agent's retained transcript
    /// (`agent/stdout.txt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_transcript: Option<String>,
}

/// The per-generation reference maps' wire codec: JSON object keys are
/// strings, and the internally tagged payload envelope buffers content
/// without integer-key coercion, so a `u32` generation key round-trips as
/// its decimal string. Serialization already emits decimal string keys; a
/// non-decimal key refuses closed.
mod generation_keyed {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<u32, String>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        map.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<u32, String>, D::Error> {
        BTreeMap::<String, String>::deserialize(deserializer)?
            .into_iter()
            .map(|(key, value)| {
                key.parse::<u32>()
                    .map(|key| (key, value))
                    .map_err(serde::de::Error::custom)
            })
            .collect()
    }
}

/// Why a trial execution is being retried, in observation vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RetryCauseObservation {
    /// An infrastructure fault consumed the execution.
    Infrastructure {
        /// The typed fault.
        cause: InfrastructureCause,
    },
    /// The provider failed transiently before a model-attributable terminal.
    Provider {
        /// The provider failure class.
        class: ProviderFailureClass,
    },
}

impl From<RetryCause> for RetryCauseObservation {
    /// The journal's retry cause in observation vocabulary, field-for-field.
    fn from(cause: RetryCause) -> Self {
        match cause {
            RetryCause::Infrastructure { cause } => Self::Infrastructure { cause },
            RetryCause::Provider { class } => Self::Provider { class },
        }
    }
}

/// Provider-reported usage of one settled call. Absent when the outcome
/// carried no usage; never zero-filled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettledUsage {
    /// Total input (prompt) tokens, including cached ones.
    pub prompt_tokens: u64,
    /// The cached subset of the input tokens.
    pub cached_prompt_tokens: u64,
    /// Output (completion) tokens.
    pub completion_tokens: u64,
}

/// How one tool invocation ended. A nonzero tool exit is not automatically
/// task failure; these classes describe the invocation's own settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolTermination {
    /// The invocation completed (any exit status; the status itself is
    /// evidence, not a settlement class).
    Completed,
    /// The invocation failed to run or was reported failed.
    Failed,
    /// The invocation hit its deadline.
    Timeout,
    /// The invocation was cancelled (run/trial cancellation, teardown).
    Cancelled,
}

/// One typed observation payload. The `kind` tag is the envelope's routing
/// field. The reducer dedupes idempotently per fact dimension: committed
/// variants upsert under the journal-position guard, provisional variants
/// per dimension under the entity-revision guard (newer replaces older,
/// equal is a duplicate, older is stale), so a terminal payload replaces a
/// running one under the same identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationPayload {
    // -- Committed lifecycle (journal authority) --
    /// A journal generation opened (entity: run).
    GenerationOpened {
        /// The generation (0 for `eval run`; regrades count up).
        generation: u32,
        /// The digest of the run's `plan.json`.
        plan_digest: String,
        /// The run's comparability key.
        comparability_key: String,
        /// The AIPerf version writing this generation.
        aiperf: String,
    },
    /// An execution was admitted; provisioning begins next (entity: trial).
    TrialStarted {
        /// Whether only verification runs (a verify-only retry, a resumed
        /// frozen trial, or a regrade).
        verify_only: bool,
    },
    /// The trial's agent-stage evidence is durable; verification has not
    /// necessarily run (entity: trial).
    AgentStageSealed {
        /// Lowercase hex SHA-256 of the trial's `trajectory.jsonl`.
        trajectory_sha256: String,
    },
    /// An execution reached its terminal; a later terminal for the same
    /// trial (a verify-only rerun) supersedes it (entity: trial).
    TrialFinished {
        /// The execution's classification.
        classification: TrialClassification,
        /// The verified reward, when the classification is scored.
        reward: Option<f64>,
        /// The execution record (`…/verify-<n>/verification.json`).
        record: RunRelativePath,
        /// The trial's trajectory digest, when one was written.
        trajectory_sha256: Option<String>,
        /// Why the agent session stopped, when the agent ran.
        stop: Option<AgentStopReason>,
        /// Whether the trial holds a persisted frozen patch.
        frozen_patch: bool,
        /// Session retirement faults the trial's request plane recorded.
        session_retire_errors: u64,
    },
    /// The trial will be retried: verify-only on the frozen patch, or a new
    /// trial. A retry is not an additional requested repetition (entity:
    /// trial).
    TrialRetry {
        /// Why.
        cause: RetryCauseObservation,
        /// Whether only verification reruns.
        verify_only: bool,
    },
    /// A profile's remaining trials are not admitted after a first-call
    /// credential or model-name failure (entity: profile).
    ProfileAborted {
        /// The failure class (`auth` or `model_not_found`).
        class: ProviderFailureClass,
    },
    /// The generation closed (entity: run).
    GenerationClosed {
        /// Whether every trial reached a non-infrastructure terminal.
        complete: bool,
    },
    /// The resolved trial membership was seeded from durable state at replay
    /// (entity: run). This is the fixed requested-trials denominator per
    /// profile; it is never inferred from rows that arrive later.
    MembershipSeeded {
        /// The resolved task × profile × repetition membership.
        repetitions: Vec<crate::model::wire::trial::identity::RepetitionKey>,
        /// The suite's admission concurrency.
        concurrency: u32,
    },
    /// A committed journal record whose variant this projection does not yet
    /// map explicitly. The record keeps its journal position and committed
    /// authority; the UI labels it as an unprojected lifecycle record rather
    /// than dropping it (entity: run, unless the adapter can safely attribute
    /// a narrower entity without interpreting the record).
    LifecycleRecordUnprojected {
        /// The journal record's own snake-case `kind` tag.
        record_kind: String,
    },

    // -- Provisional observation (live authority) --
    /// A live trial entered a stage (entity: trial).
    TrialStageChanged {
        /// The stage entered.
        stage: TrialStage,
    },
    /// A live trial's agent session opened with these budgets (entity:
    /// trial).
    TrialBudgetKnown {
        /// The session's model-call ceiling.
        model_calls: Option<u32>,
        /// The trial's agent wall budget in nanoseconds (provisioning
        /// counts against it), when a budget is configured.
        wall_time_ns: Option<u64>,
    },
    /// A live trial's agent session settled one model call (entity:
    /// trial; the per-call entity is the span producer's).
    ModelCallSettled {
        /// The request reached the endpoint (completion, provider failure,
        /// or rejected output). Pre-issue refusals are not issued.
        is_issued: bool,
        /// The call completed with a response.
        is_completed: bool,
        /// Issue to settlement, when the call completed.
        latency_ns: Option<u64>,
        /// Issue to the first meaningful token, when observed.
        time_to_first_token_ns: Option<u64>,
        /// Provider-reported usage; absent when the outcome carried none.
        usage: Option<SettledUsage>,
        /// The request-plane record UUID, joining this call to its standard
        /// record — per-call entities carry it; absent on the
        /// trial-level observation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        record_uuid: Option<String>,
    },
    // -- Live session/model/tool spans (provisional observation) --
    /// An agent session (root or delegated child) opened within a trial
    /// (entity: session). Identities are the deterministic delegation path
    /// (`AgentPath`), joinable to every trajectory record's `path`.
    SessionStarted {
        /// The parent session within the trial, when delegated.
        parent: Option<String>,
        /// The request-plane session UUID for joining capture and standard
        /// records — metadata, never an entity key (random per execution).
        session_uuid: Option<String>,
    },
    /// A session stopped (entity: session).
    SessionStopped {
        /// Why the session stopped, when established.
        stop: Option<AgentStopReason>,
        /// Settled model calls observed in the session.
        model_calls: u64,
        /// Settled tool invocations observed in the session.
        tool_calls: u64,
    },
    /// A model call began within a session (entity: model_call).
    ModelCallStarted {
        /// The call's configured output ceiling, when known.
        max_output_tokens: Option<u32>,
    },
    /// The call's first token was observed. Delivered at settlement with the
    /// true instant in the envelope's producer timing — a mid-stream live
    /// event is a later extension (entity: model_call).
    ModelCallFirstTokenObserved {},
    /// One tool invocation began (entity: tool_invocation).
    ToolInvocationStarted {
        /// The tool's name (display only; the entity carries the id).
        tool: String,
    },
    /// One tool invocation settled (entity: tool_invocation).
    ToolInvocationSettled {
        /// How it ended — distinct from task failure.
        termination: ToolTermination,
        /// Producer-measured duration, when observed.
        duration_ns: Option<u64>,
        /// The output's original byte length (content is paged evidence,
        /// never a stream field).
        output_bytes: Option<u64>,
    },
    /// The admission breaker paused or resumed new trials (entity: run).
    AdmissionPaused {
        /// Whether admission is now paused.
        is_paused: bool,
        /// The typed pause reason, where the producer safely exposes one.
        reason: Option<TypedReason>,
        /// The producer's generation causality: the journal generation the
        /// suite was executing when the fact was learned. A provisional fact
        /// carries no journal position, so this tag is what lets the reducer
        /// order a retained pause against a journal-repair-replayed generation
        /// open: the breaker trips only once a generation's execution runs,
        /// so an open of the tagged generation is always the OLDER fact (the
        /// pause survives its restore even when every committed record of
        /// that generation dropped before projection); an open of a later
        /// generation is genuinely newer and resets the axis.
        generation: u32,
    },
    // -- Validated artifact (final publication authority) --
    /// The run's final report publication resolved: the projector's
    /// [`crate::model::observe::snapshot::ReportStatus`] flips to `Available` carrying the
    /// publisher's pointer identity (entity: run). The serving edge emits
    /// this only from a verified read of the atomic publication
    /// (`crate::runs::reporting::generation::read_current` or the
    /// descriptor-relative equivalent beneath the admitted run's custody):
    /// pointer → manifest digest → member digests, with the manifest's plan
    /// binding matching the admitted run. Never a committed journal fact —
    /// the journal carries no report record; the publication's own validated
    /// artifact identity is the authority.
    ReportFinalized {
        /// The published report generation ordinal
        /// (`ReportPointer.generation`); a later publication (a regrade's
        /// republication) supersedes an earlier one under the same run
        /// identity.
        generation: u64,
        /// Lowercase hex SHA-256 of the exact serialized generation manifest
        /// (`ReportPointer.manifest_sha256`).
        sha256: String,
        /// The highest journal generation the publication's manifest binds
        /// (its `journal_prefixes` coverage — dense from 0, so the last
        /// prefix's ordinal). A DIFFERENT ordinal space from `generation`:
        /// the presentation derives staleness by comparing this coverage
        /// against the latest durably closed journal generation, never by
        /// comparing the two ordinals.
        covered_journal_generation: u32,
    },
    /// The final report's fetch or verification failed (entity: run). The
    /// live rows are retained and labelled, never vanished; a later verified
    /// publication reconciles the state to `Available`. A failed fetch never
    /// erases an already established publication identity.
    ReportUnavailable {
        /// Why the final report is unavailable.
        reason: TypedReason,
    },
    /// The serving edge published evidence references for one trial
    /// (entity: trial). Emitted after a trial's agent-stage seal or
    /// terminal applies: each reference is minted from a verified read
    /// beneath the admitted run's custody, so the publication is a
    /// validated-artifact fact — never a committed journal record (the
    /// journal carries no evidence-reference record) and never provisional
    /// telemetry. The projection keeps the envelope window-only: it does not
    /// reduce into projection state (the references re-validate server-side
    /// at every read), so delta replay and the live stream carry it and a
    /// client that never receives it renders the honest "reference not
    /// published" state rather than a guessed one.
    TrialEvidencePublished {
        /// The published references (per-target latest wins on the client).
        evidence_refs: EvidenceRefs,
    },
    /// A coalescable run-level summary of the projection's current aggregate
    /// and status axes (entity: run). Emitted by the projection/serving edge
    /// when aggregates change — a continuously connected viewer's counts,
    /// coverage and lifecycle status come from these, never from frozen
    /// snapshot state. Coalescing replaces a queued predecessor: only the
    /// latest summary is meaningful.
    RunSummaryObserved {
        /// The run-wide aggregates at emission.
        aggregates: crate::model::observe::snapshot::RunAggregates,
        /// Execution axis.
        execution: crate::model::observe::snapshot::ExecutionStatus,
        /// Admission axis.
        admission: crate::model::observe::snapshot::AdmissionStatus,
        /// Cancellation axis.
        cancellation: crate::model::observe::snapshot::CancellationStatus,
        /// Seal axis.
        seal: crate::model::observe::snapshot::SealStatus,
        /// Release axis.
        release: crate::model::observe::snapshot::ReleaseStatus,
        /// Final report availability.
        final_report: crate::model::observe::snapshot::ReportStatus,
    },
}
