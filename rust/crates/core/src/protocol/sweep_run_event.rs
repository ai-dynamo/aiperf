// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `SweepEventV2`: one sweep run's live facts on the protocol-v2 wire
//! discipline.
//!
//! The envelope is named for the subject it observes — one sweep run spanning
//! cells, trials and repetitions — in parallel with `RunEventV2` (one benchmark
//! run) and `aiperf_eval::model::wire::eval_run::event` (one eval run). **A sweep is not one
//! benchmark**: `sweep_id` is never a child's `benchmark_id`, no child stream
//! is spliced into this sequence, and a one-run engine never emits this
//! family. Local static/multi-run and adaptive-search hosts and the native
//! Kubernetes sweep controller emit the same semantic events.
//!
//! # Wire discipline
//!
//! Every frame carries, in this order:
//!
//! - `protocol_version`, always [`SWEEP_PROTOCOL_VERSION`]; any other version
//!   is refused rather than partially read;
//! - `event`, the typed [`SweepEventKindV2`] discriminator, from a closed
//!   vocabulary — an unknown or misspelled tag is refused;
//! - `sequence`, one global counter across **all** kinds of this sweep's
//!   incarnation (never a per-kind counter, never a process-global one across
//!   unrelated sweeps). Emission is ordered and strictly increasing; a
//!   coalescing transport may leave gaps, which are the only permitted loss;
//! - `sweep_id` and `incarnation`, the observed sweep's stable identity and
//!   the producer's incarnation. An incarnation is an opaque producer-minted
//!   identity (a controller UID/epoch composite, a host-minted token) —
//!   never a mutable display name;
//! - `observed_at_ns`, the producer's wall-clock Unix nanoseconds: when the
//!   producer SAW the fact, distinct from any child lifecycle timestamp and
//!   from any transport delivery cursor;
//! - `revision` on the revisable cell/trial payloads and on the sweep phase
//!   stream, strictly increasing within the payload's declared stream key
//!   (the incarnation plus the cell/trial identity, or the incarnation plus
//!   the sweep identity for `sweep_phase`). A revisable kind without a
//!   revision is refused, and so is a singleton lifecycle fact that carries
//!   one;
//! - the kind's own payload, strictly decoded with `deny_unknown_fields`.
//!
//! Frames are bounded by [`MAX_SWEEP_EVENT_FRAME_BYTES`]; decoding checks the
//! bound before parsing, and [`SweepEventV2::encode`] refuses to emit an
//! over-bound frame. [`read_bounded_sweep_frame`] is the newline-delimited
//! reader, mirroring the sibling
//! (`aiperf_eval::model::wire::eval_run::event::read_bounded_eval_run_frame`) rather than
//! depending on it, per that module's documented hoisting decision.
//!
//! Unlike the eval family, this family has no journal to admit against: the
//! sweep host/controller IS the authority for its own observations, so the
//! honesty rules below are encoded in the type and validation rules rather
//! than in an admission trait.
//!
//! # Family coverage
//!
//! Beyond the plan/cell/trial lifecycle, the family carries the facts a live
//! projection needs about the sweep itself: `sweep_started` declares the
//! model under test and the declared variation/run counts beside the plan,
//! plus the store provenance when the producer is a re-publisher over
//! stored rows, `sweep_spec` carries the declared objectives (with
//! direction), the service-level filters (with thresholds), the sweep type
//! and the declared stop policy, `sweep_phase` reports the lifecycle phase
//! transitions (pending through the terminal phases, plus the re-publisher
//! phases `unknown` and the store-recorded terminal `archived`) with their
//! host-observed stamps, `sweep_verdict` carries the planner's stop reason,
//! iteration count, recommended trials, filter count, convergence reason
//! and SLA boundary — plus, as its own member, the host's own observed best
//! by the declared objective when the host drove the trials and one
//! objective ranks them — and `sweep_cooldown_end` closes a host-owned
//! cooldown interval opened by `sweep_cooldown`. Declared facts a producer
//! does not hold stay absent rather than being minted: an undeclared trial
//! ceiling, plan total, ordering, concurrency limit, parameter value kind,
//! planner verdict member, or host-observed best is omitted from the frame,
//! never invented.
//!
//! # Honesty rules (the point of the family)
//!
//! - A cancellation REQUEST is not a cancellation. [`SweepRunDispositionV2::CancelRequested`]
//!   is a control-plane fact and is never terminal proof; only `Completed`,
//!   `Failed`, `Cancelled` and `NotRun` are terminals, and a confirmed
//!   terminal is emitted only from a validated child terminal/result receipt.
//! - A trial skipped by convergence is neither cancellation nor the native
//!   controller's `NotScheduled` failure-policy disposition;
//!   [`SweepNotRunReasonV2`] encodes each reason explicitly.
//! - Duplicate terminal observations cannot increment counts twice: every
//!   cell/repetition/trial identity is stable and a retry carries a NEW trial
//!   identity, so a reducer dedupes by identity and revision. A plan index
//!   alone never identifies a retry.
//! - A successful trial's metrics come from a finalized typed summary or a
//!   validated child outcome ([`SweepRunMetricsSourceV2`]). A missing
//!   summary stays `unavailable` or `erroneous` — never a zero-valued
//!   success. A host publishes measured values only on a confirmed terminal,
//!   but a re-publisher over stored rows is not the measuring authority: the
//!   statistics the store already recorded for a trial the store still shows
//!   in flight are recorded facts, so an index read carries them on the
//!   recorded non-terminal disposition as `recorded_partial` — the same
//!   deference [`SweepClosureV2::DeclaredTerminal`] gives the store's
//!   terminal declaration.
//! - A child first observed terminal carries no synthesized start or
//!   duration: authoritative times stay absent unless actually observed, and
//!   validation refuses times inconsistent with the disposition.
//! - `sweep_terminal`'s counts must account for the closed plan under a
//!   complete closure, and a `completed` sweep outcome can never declare an
//!   incomplete closure — loss of the controller is not successful
//!   completion. A re-publisher over stored rows is not the plan's
//!   authority, so it closes on the store-recorded terminal declaration
//!   with [`SweepClosureV2::DeclaredTerminal`] instead of minting counts
//!   for trials it cannot account for; that closure is never a host's.
//! - A re-publisher holds the store's records, not the cluster's
//!   identities: an archived trial's child is the index's own
//!   (job id, epoch) record, and a childless recorded trial carries the
//!   record's synthetic row identity — never a minted child identity.
//! - Parameter values and error details are public REDACTED projections:
//!   never resolved config, credentials or bootstrap data. A
//!   planner-recommended trial's objective values are keyed
//!   `<metric>.<stat>`, and a null objective value is omitted, never
//!   relabelled.
//!
//! # Ownership
//!
//! This family is owned by `crate::protocol`, beside its benchmark-run sibling
//! [`RunEventV2`](crate::protocol::runner_v2::RunEventV2), not by an eval crate.
//! A sweep spans benchmark runs, not
//! eval runs: every producer and consumer is the local sweep host, the native
//! Kubernetes sweep controller and the live view, and no eval crate reads it.
//! Its only dependencies are `serde`, `serde_json` and `thiserror`, so the
//! config-tier protocol owner every sweep host already imports carries it
//! without a new edge. A separate sweep contract package would add a workspace
//! member for one dependency-free module, and `eval-protocol` would make every
//! benchmark sweep host depend on eval vocabulary it never uses.

use std::borrow::Cow;
use std::io::BufRead;

use serde::{Deserialize, Serialize};

use crate::protocol::runner_v2::framing::{exceeds_frame_bound, framed_len};

/// The only `protocol_version` this envelope decodes.
pub const SWEEP_PROTOCOL_VERSION: u32 = 2;

/// Maximum bytes (including the terminating newline) for one `SweepEventV2`
/// frame, matching the protocol-v2 event bound.
pub const MAX_SWEEP_EVENT_FRAME_BYTES: usize = 1024 * 1024;

/// Bound on one opaque identity string (`sweep_id`, `incarnation`, a cell or
/// child identity) carried by the envelope.
pub const MAX_SWEEP_ID_CHARS: usize = 256;

/// Bound on one free-text field (a closure or erroneous-summary detail).
pub const MAX_SWEEP_TEXT_CHARS: usize = 512;

/// Bound on the parameter descriptors of `sweep_started` or the parameter
/// assignments of one `sweep_cell`.
pub const MAX_SWEEP_PARAMETERS: usize = 64;

/// Bound on the metric values of one `sweep_trial` observation.
///
/// Sized against a real run rather than a guess. One `aiperf profile` summary
/// flattens to several hundred metric values — 552 measured against the mock
/// server — and the producer publishes the whole headline so the page's metric
/// catalog is complete; a bound below that refuses the headline frame of every
/// local sweep at encode, leaving every trial summary-pending forever and no
/// cell ever reaching an authoritative statistic. The frame byte bound
/// ([`MAX_SWEEP_EVENT_FRAME_BYTES`], 1 MiB) is the real cap on one frame's
/// size; this one only refuses a pathological count.
pub const MAX_SWEEP_TRIAL_METRICS: usize = 4096;

/// Bound on the aggregate statistics of one `sweep_cell_complete`.
pub const MAX_SWEEP_CELL_STATISTICS: usize = 256;

/// Bound on the explicit not-run slots of one `sweep_cell_complete`.
pub const MAX_SWEEP_NOT_RUN_SLOTS: usize = 4096;

/// Bound on the result references of one `sweep_terminal`.
pub const MAX_SWEEP_RESULT_REFERENCES: usize = 4096;

/// Bound on the declared objectives of one `sweep_spec`.
pub const MAX_SWEEP_OBJECTIVES: usize = 64;

/// Bound on the declared service-level filters of one `sweep_spec`.
pub const MAX_SWEEP_SLA_FILTERS: usize = 64;

/// Bound on the planner's recommended trials of one `sweep_verdict`. A
/// planner truncates its recommendation list at its own cap and flags the
/// truncation; this is the wire bound, not the planner's policy cap.
pub const MAX_SWEEP_VERDICT_BEST_TRIALS: usize = 64;

/// The closed `event` discriminator vocabulary of `SweepEventV2`.
///
/// Typed rather than a free string, so every decodable event struct refuses an
/// unknown discriminator during strict decoding. A reader dispatches on the
/// discriminator first and then decodes the matching struct, so a struct's own
/// `event` value always equals its variant.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepEventKindV2 {
    SweepStarted,
    SweepSpec,
    SweepPhase,
    SweepCell,
    #[serde(rename = "sweep_trial")]
    SweepRun,
    SweepCellComplete,
    SweepCooldown,
    SweepCooldownEnd,
    SweepVerdict,
    SweepTerminal,
}

impl SweepEventKindV2 {
    /// Every kind, in vocabulary order.
    pub const ALL: [Self; 10] = [
        Self::SweepStarted,
        Self::SweepSpec,
        Self::SweepPhase,
        Self::SweepCell,
        Self::SweepRun,
        Self::SweepCellComplete,
        Self::SweepCooldown,
        Self::SweepCooldownEnd,
        Self::SweepVerdict,
        Self::SweepTerminal,
    ];

    /// The exact wire spelling of this discriminator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SweepStarted => "sweep_started",
            Self::SweepSpec => "sweep_spec",
            Self::SweepPhase => "sweep_phase",
            Self::SweepCell => "sweep_cell",
            Self::SweepRun => "sweep_trial",
            Self::SweepCellComplete => "sweep_cell_complete",
            Self::SweepCooldown => "sweep_cooldown",
            Self::SweepCooldownEnd => "sweep_cooldown_end",
            Self::SweepVerdict => "sweep_verdict",
            Self::SweepTerminal => "sweep_terminal",
        }
    }

    /// Resolve a wire discriminator, or `None` for an unknown kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == value)
    }

    /// Whether this kind is a revisable per-identity observation stream and
    /// must therefore carry a revision.
    ///
    /// The revision strictly increases within the incarnation plus the
    /// payload's declared stream key (the cell/trial identity, or the sweep
    /// identity for `sweep_phase`), so a reconnect orders what it replays and
    /// dedupes repeats. Singleton lifecycle facts (`sweep_started`,
    /// `sweep_spec`, `sweep_cell_complete`, `sweep_cooldown`,
    /// `sweep_cooldown_end`, `sweep_verdict`, `sweep_terminal`) carry none:
    /// each is one fact per identity, and a repeat is a duplicate the reducer
    /// dedupes by identity, not by revision.
    #[must_use]
    pub const fn is_revisable(self) -> bool {
        matches!(self, Self::SweepCell | Self::SweepRun | Self::SweepPhase)
    }

    /// Whether this kind closes the incarnation: after `sweep_terminal`, no
    /// further lifecycle update of this incarnation is meaningful.
    #[must_use]
    pub const fn is_sweep_terminal(self) -> bool {
        matches!(self, Self::SweepTerminal)
    }
}

/// Whether the sweep's plan is fixed at start or discovered incrementally.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepPlanModeV2 {
    /// Every cell is known when the sweep starts.
    Fixed,
    /// Cells are proposals discovered as the search proceeds.
    Open,
}

/// The value kind a swept parameter carries.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepParameterKindV2 {
    Int,
    Float,
    Bool,
    Text,
}

/// One swept parameter's public descriptor, in plan order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepParameterDescriptorV2 {
    /// The parameter's public name.
    pub name: String,
    /// The kind every assignment of this parameter carries; absent when the
    /// producer does not declare one (a producer holding only the redacted
    /// text projection of the plan does not mint a kind).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_kind: Option<SweepParameterKindV2>,
}

/// The plan size a `sweep_started` declares: a known total for a fixed plan,
/// or an explicit upper bound for an open one.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepPlanTotalV2 {
    /// The plan holds exactly this many trials.
    Known {
        /// The exact planned trial count.
        total: u32,
    },
    /// The plan may grow, but never past this bound.
    UpperBound {
        /// The explicit upper bound on planned trials.
        bound: u32,
    },
}

/// The trial ordering a plan declares.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepRunOrderingV2 {
    /// Every cell's trials repeat the same point before the next cell.
    Repeated,
    /// Cells and trials are independent points of one plan.
    Independent,
}

impl SweepRunOrderingV2 {
    /// The exact wire spelling of this ordering.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Repeated => "repeated",
            Self::Independent => "independent",
        }
    }

    /// Resolve a wire spelling, or `None` for one outside the vocabulary.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "repeated" => Some(Self::Repeated),
            "independent" => Some(Self::Independent),
            _ => None,
        }
    }
}

/// The ordering and concurrency policy a `sweep_started` declares. Every
/// member is optional: a host that does not declare one leaves it absent
/// rather than inventing a policy.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepExecutionPolicyV2 {
    /// The declared trial ordering, when the plan declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordering: Option<SweepRunOrderingV2>,
    /// Trials the host runs concurrently, when the host declares a limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrent_trials: Option<u32>,
    /// Trials per cell the plan declares; absent when an open plan does not
    /// fix one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trials_per_cell: Option<u32>,
}

/// The confidence policy a `sweep_started` declares, when it declares one.
/// Absent values stay absent: an undeclared target is not a zero target.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepConfidencePolicyV2 {
    /// Samples a cell needs before its aggregate is authoritative.
    pub min_samples: u32,
    /// Per-cell sample ceiling, when declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_samples: Option<u32>,
    /// Target confidence level in the open interval (0, 1), when declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
}

/// A cell's stable identity. `cell_id` is the host-minted opaque identity
/// (never a mutable name); `ordinal` is the stable plan/publication ordinal
/// and never substitutes for the identity.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepCellKeyV2 {
    /// The host-minted stable cell identity.
    pub cell_id: String,
    /// The cell's stable ordinal in publication order.
    pub ordinal: u32,
}

/// A typed public parameter value — a redacted projection, never resolved
/// config, credentials or bootstrap data.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepParameterValueV2 {
    /// An integer parameter.
    Int {
        /// The value.
        value: i64,
    },
    /// A floating-point parameter; always finite.
    Float {
        /// The value.
        value: f64,
    },
    /// A boolean parameter.
    Bool {
        /// The value.
        value: bool,
    },
    /// A text parameter, bounded by [`MAX_SWEEP_TEXT_CHARS`].
    Text {
        /// The value.
        value: String,
    },
}

/// One parameter assignment of a cell, in the declared parameter order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepParameterAssignmentV2 {
    /// The parameter's public name.
    pub name: String,
    /// The assigned public value.
    pub value: SweepParameterValueV2,
}

/// A cell's admission state.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepCellAdmissionV2 {
    /// Discovered by an open plan; not yet selected for execution.
    Proposed,
    /// Selected for execution.
    Admitted,
}

/// A sweep run's stable identity: its cell, its repetition coordinate within
/// the cell, and its execution identity. A retry has a NEW `execution_index`;
/// the coordinates alone never identify one. This identifies a benchmark run,
/// not an eval trial, and never converts to `TrialKey`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepRunKeyV2 {
    /// The owning cell's stable identity.
    pub cell_id: String,
    /// The repetition coordinate within the cell.
    pub repetition_index: u32,
    /// The execution identity within the repetition.
    pub execution_index: u32,
}

/// Why a trial never ran. Each reason is explicit: skipped-by-convergence is
/// not cancellation, and the native controller's `NotScheduled` failure-policy
/// disposition is not cancellation either.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepNotRunReasonV2 {
    /// Convergence pruned the trial. NOT a cancellation.
    SkippedByConvergence,
    /// The controller's failure policy declined to schedule it
    /// (`NotScheduled`). NOT a cancellation.
    NotScheduled,
    /// The sweep ended before the trial was ever scheduled.
    SweepEnded,
}

/// A trial's observed disposition.
///
/// Payload-less variants are declared as zero-field struct variants so
/// `deny_unknown_fields` stays effective on every variant: serde accepts
/// unknown fields on unit variants of an internally tagged enum, and this
/// family refuses them. The wire shape is identical
/// (`{"state":"pending"}` either way).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepRunDispositionV2 {
    /// Declared by the plan; not yet admitted.
    Pending {},
    /// Admitted by the scheduler; no execution proof observed.
    Admitted {},
    /// Execution observed.
    Running {},
    /// Cancellation was requested. A control request only — never terminal
    /// proof, and a consumer must never promote it to one.
    CancelRequested {},
    /// The source cannot classify this trial; not terminal proof.
    Unknown {},
    /// Confirmed completed, from a validated child terminal/result receipt.
    Completed {},
    /// Confirmed failed, from a validated child terminal/result receipt.
    Failed {},
    /// Confirmed cancelled, from a validated child terminal/result receipt.
    Cancelled {},
    /// Never executed, for an explicit reason.
    NotRun {
        /// Why the trial never ran.
        reason: SweepNotRunReasonV2,
    },
}

impl SweepRunDispositionV2 {
    /// Whether this disposition is a confirmed terminal. A cancellation
    /// REQUEST is not terminal; `Unknown` is not terminal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed {} | Self::Failed {} | Self::Cancelled {} | Self::NotRun { .. }
        )
    }

    /// Whether this disposition is a cancellation request (never a terminal).
    #[must_use]
    pub const fn is_cancel_requested(self) -> bool {
        matches!(self, Self::CancelRequested {})
    }
}

/// The admitted child a trial executes as, when the host has observed one.
/// The actual child identity is preserved: a local child's `benchmark_id`, or
/// a Kubernetes child's real UID and epoch — never a plan index.
///
/// A re-publisher over stored rows does not hold the child CR's uid: it
/// holds the results index's own record. `IndexRecord` carries that record's
/// (job id, epoch) pair exactly as the index recorded it, and `Recorded`
/// carries a childless record's own synthetic row identity — never a child
/// identity, so a consumer confirms nothing for a run the store does not
/// name.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepRunChildV2 {
    /// A local child benchmark run.
    Local {
        /// The child run's `benchmark_id`. This identifies the CHILD; it is
        /// never the sweep's own identity.
        benchmark_id: String,
    },
    /// A native Kubernetes child run.
    Kubernetes {
        /// The child CR's actual UID.
        uid: String,
        /// The child's epoch.
        epoch: u64,
    },
    /// An archived index record's child reference: the index's own
    /// (job id, epoch) pair, exactly as the index recorded it. A
    /// re-publisher never mints the child CR's uid from it.
    IndexRecord {
        /// The index's recorded child job identity.
        job_id: String,
        /// The child epoch exactly as the index recorded it.
        epoch: String,
    },
    /// A trial row the store recorded without naming a child. The identity
    /// is the record's own synthetic row identity (for example
    /// `sweep-0000-trial-1`) — never a child's — so nothing is confirmed
    /// for a run the store does not name.
    Recorded {
        /// The record's synthetic row identity.
        row_id: String,
    },
}

/// Which source established one observation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepObservationSourceV2 {
    /// The local host's own durable ledger.
    HostLedger,
    /// A controller poll; its cadence is labelled, and no sub-cadence
    /// freshness or per-transition completeness is promised.
    ControllerPoll,
    /// A controller watch feed.
    ControllerWatch,
    /// A request-time read of the results index: neither a poll (no cadence
    /// is promised, so none is labelled) nor a watch nor the host's own
    /// ledger. Freshness is the read's own instant — the envelope's
    /// `observed_at_ns`.
    IndexRead,
}

/// Where one observation came from.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepObservationProvenanceV2 {
    /// The source that established the observation.
    pub source: SweepObservationSourceV2,
    /// The source's own resource revision (a Kubernetes `resourceVersion`,
    /// a ledger position), when the source has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_revision: Option<u64>,
    /// The poll cadence in nanoseconds. Present exactly when the source is a
    /// poll: an honest freshness bound, never a promise of sub-cadence
    /// transitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cadence_ns: Option<u64>,
}

/// Which authority produced a trial's observed metrics.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepRunMetricsSourceV2 {
    /// A finalized typed summary.
    FinalizedSummary,
    /// A validated child outcome.
    ValidatedChildOutcome,
    /// Statistics the store recorded for a trial that has no RECORDED
    /// terminal yet: recorded facts a re-publisher carries, never claimed as
    /// a finalized summary or a validated child outcome. Only a store read
    /// ([`SweepObservationSourceV2::IndexRead`]) carries this source, and
    /// only on a non-terminal disposition — a recorded terminal's stored
    /// statistics are its finalized record.
    RecordedPartial,
}

/// One bounded finite metric observation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepMetricValueV2 {
    /// The metric's public tag.
    pub name: String,
    /// The observed value; always finite.
    pub value: f64,
}

/// A trial's outcome/metric observation state.
///
/// Payload-less variants are zero-field struct variants for the same
/// strictness reason as [`SweepRunDispositionV2`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepRunMetricsV2 {
    /// Metrics from a finalized typed summary or a validated child outcome —
    /// or, on a store read's observation of a non-terminal trial, the
    /// statistics the store already recorded for it
    /// ([`SweepRunMetricsSourceV2::RecordedPartial`]).
    Observed {
        /// Which authority produced the values.
        source: SweepRunMetricsSourceV2,
        /// The bounded finite observations, in the producer's order.
        values: Vec<SweepMetricValueV2>,
    },
    /// The trial is terminal but its summary is unavailable. It STAYS
    /// unavailable — never a zero-valued success.
    Unavailable {},
    /// The summary existed but failed validation.
    Erroneous {
        /// Bounded public detail of the validation failure.
        detail: String,
    },
}

/// One authoritative aggregate statistic over a cell's completed trials.
/// Absent values stay absent.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepCellStatisticV2 {
    /// The metric's public tag.
    pub name: String,
    /// The aggregate value; always finite.
    pub value: f64,
    /// Standard deviation across the contributing trials, when more than one
    /// contributed; always finite when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub std: Option<f64>,
    /// Coefficient of variation across the contributing trials, when
    /// computed; always finite when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cv: Option<f64>,
    /// Trials that contributed to this statistic, when the authority reports
    /// a per-statistic count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
}

/// Why a cell stopped admitting trials.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepCellConvergenceV2 {
    /// The confidence policy judged the cell converged before its ceiling.
    Converged,
    /// The cell reached its declared sample ceiling.
    CeilingReached,
    /// The host stopped the cell early (a sweep-level stop, cancellation or
    /// failure policy).
    Stopped,
}

/// One trial slot that was never run, with its explicit reason.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepNotRunSlotV2 {
    /// The trial coordinate within the cell.
    pub trial: u32,
    /// Why the slot never ran.
    pub reason: SweepNotRunReasonV2,
}

/// What a host-owned cooldown applies to.
///
/// Payload-less variants are zero-field struct variants for the same
/// strictness reason as [`SweepRunDispositionV2`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "scope", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepCooldownScopeV2 {
    /// Between trials of one cell.
    Cell {
        /// The cell the cooldown applies to.
        cell_id: String,
    },
    /// A host-owned global pause. A producer declares this only when the host
    /// owns the pause — a global cooldown is never inferred while other
    /// cluster trials still run.
    Sweep {},
}

/// The sweep's final outcome.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepOutcomeV2 {
    /// The sweep finished its plan.
    Completed,
    /// The sweep failed.
    Failed,
    /// The sweep was cancelled.
    Cancelled,
}

/// Whether the terminal observation accounts for the whole closed plan.
/// Loss of the controller is never successful completion: incomplete
/// coverage is stated explicitly.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SweepClosureV2 {
    /// Every planned trial reached an accounted terminal. Declared as a
    /// zero-field struct variant so unknown fields are refused (see
    /// [`SweepRunDispositionV2`]).
    Complete {},
    /// Coverage is incomplete (for example controller loss).
    Incomplete {
        /// Why closure is incomplete.
        reason: String,
    },
    /// The store recorded the sweep's terminal phase, and the re-publisher
    /// closes on that declaration ALONE: it does not claim every declared
    /// trial reached an accounted terminal, and it never mints counts to
    /// fake one. Only a re-publisher over stored rows declares this — a
    /// host is the authority for its own plan, so for a host a
    /// completed outcome still requires a complete closure, and loss of
    /// accounting is `Incomplete`, never this variant. Declared as a
    /// zero-field struct variant so unknown fields are refused (see
    /// [`SweepRunDispositionV2`]).
    DeclaredTerminal {},
}

/// The closed plan's size at `sweep_terminal`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepPlanCountsV2 {
    /// Cells in the closed plan.
    pub cells: u32,
    /// Trials in the closed plan.
    pub trials: u32,
}

/// Trial outcome counts over the closed plan.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepOutcomeCountsV2 {
    /// Confirmed completed trials.
    pub completed: u32,
    /// Confirmed failed trials.
    pub failed: u32,
    /// Confirmed cancelled trials (confirmed, not merely requested).
    pub cancelled: u32,
    /// Trials that never ran, for the explicit reasons their slots declare.
    pub not_run: u32,
}

/// A reference to an existing child result. Never synthesized: only results
/// the authority already holds are referenced.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepResultReferenceV2 {
    /// The child run the result belongs to.
    pub child: SweepRunChildV2,
    /// The opaque existing result reference.
    pub reference: String,
}

/// The sweep's lifecycle phase as the producer observes it.
///
/// A host IS the authority for its own lifecycle, so a host never reports
/// `Unknown` and never reports `Archived`. Both exist for a re-publisher
/// over stored rows, which is not the lifecycle's authority: an unobserved
/// or unclassifiable recorded phase stays `Unknown` — distinct from
/// `Pending`, which declares the sweep has not started — and `Archived` is
/// the store-recorded terminal a re-publisher closes the view on.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepLifecyclePhaseV2 {
    /// Declared, not started.
    Pending,
    /// Trials are being admitted and executed.
    Running,
    /// Every trial is terminal; aggregates are being assembled.
    Aggregating,
    /// Finished successfully.
    Succeeded,
    /// Failed before completing.
    Failed,
    /// Finished, with some variations failed. Distinct from `Failed`: the
    /// surviving data is real.
    PartiallyFailed,
    /// Cancelled before completing.
    Cancelled,
    /// The store recorded the sweep terminal by archival. A re-publisher's
    /// store-recorded terminal: a host never reports it, because archival
    /// is a store concern, not a lifecycle transition the host observes.
    Archived,
    /// The producer cannot classify the recorded lifecycle. Only a
    /// re-publisher over stored rows reports it; the sweep's lifecycle is
    /// unobserved here, NOT declared-not-started, and it is never terminal.
    Unknown,
}

impl SweepLifecyclePhaseV2 {
    /// Whether this phase closes the sweep's lifecycle. `Archived` is a
    /// store-recorded terminal; `Unknown` is never terminal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded
                | Self::Failed
                | Self::PartiallyFailed
                | Self::Cancelled
                | Self::Archived
        )
    }
}

/// Which direction of an objective metric is better.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepObjectiveDirectionV2 {
    /// Larger is better.
    Higher,
    /// Smaller is better.
    Lower,
}

/// One optimization objective the sweep's declared spec carries.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepObjectiveV2 {
    /// The metric's public tag.
    pub tag: String,
    /// Which statistic of that metric the objective scores.
    pub stat: String,
    /// Which direction is better.
    pub direction: SweepObjectiveDirectionV2,
}

/// One service-level filter the sweep's declared spec carries. The threshold
/// is a declared policy value, not a measurement.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepSlaFilterV2 {
    /// The metric's public tag.
    pub tag: String,
    /// Which statistic the filter constrains.
    pub stat: String,
    /// The comparison operator as the plan spells it (`lt`, `le`, `gt`,
    /// `ge`). Carried as the plan's own spelling: the vocabulary of operators
    /// belongs to the plan authority, not to this envelope.
    pub op: String,
    /// The declared threshold; always finite.
    pub threshold: f64,
}

/// Which store a re-publisher read the sweep's facts from. This is a
/// re-publisher axis, distinct from [`SweepObservationSourceV2`], which
/// labels one trial observation: a host holds its own facts and leaves the
/// store provenance absent rather than inventing one, while a re-publisher
/// over stored rows declares which stores its fold merged.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepStoreProvenanceV2 {
    /// The live custom resource.
    Live,
    /// A persisted archive.
    Archived,
    /// Both, merged.
    Both,
}

/// `sweep_started`: the sweep's identity and declared plan. A singleton fact
/// per incarnation, so it carries no revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepStartedV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// Fixed or open plan mode.
    pub plan_mode: SweepPlanModeV2,
    /// Model under test, when the sweep declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Which store the sweep's facts were read from, when the producer is a
    /// re-publisher over stored rows. A host leaves it absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<SweepStoreProvenanceV2>,
    /// Variations the plan declares, when it declares a count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_variations: Option<u32>,
    /// Runs the plan declares across every variation, when it declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runs_planned: Option<u32>,
    /// Swept parameter descriptors, in plan order; bounded.
    pub parameters: Vec<SweepParameterDescriptorV2>,
    /// Hard cap on trials the host will ever admit; absent when the host
    /// declares no cap. A host without a cap never mints one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial_ceiling: Option<u32>,
    /// The known total (fixed plan) or explicit upper bound (open plan);
    /// absent when the plan declares neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_total: Option<SweepPlanTotalV2>,
    /// The declared ordering/concurrency policy.
    pub execution: SweepExecutionPolicyV2,
    /// The declared confidence policy, when one is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<SweepConfidencePolicyV2>,
}

/// `sweep_spec`: the sweep's declared spec — objectives with direction,
/// service-level filters with thresholds, the sweep type and the declared
/// stop policy. A singleton fact per incarnation, so it carries no revision.
/// These are the plan the host authored, so they are available before any
/// trial runs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepSpecV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The sweep kind as the plan declares it (`grid`, `adaptive_search`,
    /// ...), when declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_type: Option<String>,
    /// Optimization objectives, in the plan's order; bounded.
    pub objectives: Vec<SweepObjectiveV2>,
    /// Service-level filters, in the plan's order; bounded.
    pub sla_filters: Vec<SweepSlaFilterV2>,
    /// The stop policy the plan declares, when it declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_kind: Option<String>,
}

/// `sweep_phase`: one lifecycle phase transition of the sweep itself, with
/// the host-observed stamps the transition carries. The phase moves over
/// time, so this is a revisable stream within the incarnation plus the sweep
/// identity and must carry a revision. A stamp is the producer's own
/// observation of the transition it performed; a stamp the producer never
/// observed stays absent.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepPhaseV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The phase the sweep transitioned to.
    pub phase: SweepLifecyclePhaseV2,
    /// Host-observed sweep start; never present on `pending`, never
    /// synthesized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ns: Option<i64>,
    /// Host-observed sweep finish; present only on a terminal phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ns: Option<i64>,
}

/// `sweep_cell`: one cell/proposal's identity, public parameter values and
/// admission state. Revisable within the incarnation plus cell identity, so
/// it must carry a revision; open-plan discovery publishes cells
/// incrementally within the frame bound.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepCellV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The cell's stable identity and ordinal.
    pub cell: SweepCellKeyV2,
    /// The cell's public display label (`concurrency=8`), when the host
    /// declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Typed public parameter assignments; bounded.
    pub parameters: Vec<SweepParameterAssignmentV2>,
    /// The cell's admission state.
    pub admission: SweepCellAdmissionV2,
    /// Trials the plan declares for this cell; absent when an open plan does
    /// not fix one at publication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trials_planned: Option<u32>,
}

/// `sweep_trial`: one trial's observed disposition and bounded outcome.
/// Revisable within the incarnation plus trial identity, so it must carry a
/// revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepRunV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The run's stable cell/repetition/execution identity.
    pub trial: SweepRunKeyV2,
    /// The observed disposition. A cancellation request is not a terminal.
    pub disposition: SweepRunDispositionV2,
    /// The admitted child, when the host has observed one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<SweepRunChildV2>,
    /// Where this observation came from.
    pub provenance: SweepObservationProvenanceV2,
    /// Authoritative observed start; absent when never observed (never
    /// synthesized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ns: Option<i64>,
    /// Authoritative observed finish; absent unless a terminal (or a not-run
    /// decision) was authoritatively observed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ns: Option<i64>,
    /// The bounded outcome/metric observation state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<SweepRunMetricsV2>,
}

/// `sweep_cell_complete`: the authoritative cell aggregate. A singleton fact
/// per cell identity, so it carries no revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepCellCompleteV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The cell's stable identity and ordinal.
    pub cell: SweepCellKeyV2,
    /// Trials the cell's plan declared.
    pub trials_planned: u32,
    /// Completed trials whose samples feed the aggregate.
    pub samples: u32,
    /// The cell's confidence-policy sample target, when one was declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_samples: Option<u32>,
    /// Authoritative aggregate statistics, in producer order. Absent when the
    /// aggregate authority is unavailable — never reconstructed from counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statistics: Option<Vec<SweepCellStatisticV2>>,
    /// Why the cell stopped admitting trials.
    pub convergence: SweepCellConvergenceV2,
    /// Explicit not-run slots and their reasons; bounded.
    pub not_run: Vec<SweepNotRunSlotV2>,
}

/// `sweep_cooldown`: a host-owned cooldown interval and its scope. A
/// singleton fact per (scope, start) interval, so it carries no revision.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepCooldownV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// What the cooldown applies to.
    pub scope: SweepCooldownScopeV2,
    /// Host-observed start of the interval.
    pub started_at_ns: i64,
    /// The declared duration in nanoseconds; nonzero.
    pub duration_ns: u64,
}

/// `sweep_cooldown_end`: the host left the cooldown interval it opened with
/// `sweep_cooldown`. A singleton fact per (scope, interval), so it carries
/// no revision. The end is the host's own observation at its own instant
/// (the envelope's `observed_at_ns`); it is never derived from the declared
/// duration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepCooldownEndV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// What the ended cooldown applied to.
    pub scope: SweepCooldownScopeV2,
}

/// One swept parameter's rendered public value in a planner-recommended
/// trial. The value is the redacted text projection — never resolved config,
/// credentials or bootstrap data — so it is text even when the parameter's
/// own kind is numeric: a producer holding only the redacted projection does
/// not mint a kind.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SweepVerdictRunValueV2 {
    /// The parameter's public name or path.
    pub name: String,
    /// The rendered public value; `<redacted>` at a sensitive path.
    pub value: String,
}

/// One trial the planner recommends. The objective values are keyed by
/// their `<metric>.<stat>` tag; a null objective value is OMITTED by the
/// producer, never relabelled onto another key.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepVerdictRunV2 {
    /// The iteration the planner proposed this trial in.
    pub iteration: u32,
    /// Rendered redacted swept values, in the planner's order; bounded.
    pub values: Vec<SweepVerdictRunValueV2>,
    /// The objective values the trial achieved, keyed `<metric>.<stat>`;
    /// bounded, every value finite.
    pub objectives: Vec<SweepMetricValueV2>,
    /// Whether the trial satisfied every declared filter; absent when the
    /// planner did not state it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feasible: Option<bool>,
    /// How many trials satisfied the filters, when the planner counted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feasible_count: Option<u32>,
}

/// The boundary an SLA-constrained search found. Every member records what
/// the planner observed at the boundary; none is inferred from the sweep's
/// own trial rows.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepVerdictBoundaryV2 {
    /// The swept dimension the boundary was found along.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swept_dim_path: Option<String>,
    /// The highest value still feasible; always finite when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feasible_max: Option<f64>,
    /// The lowest value already infeasible; always finite when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infeasible_min: Option<f64>,
    /// The boundary kind as the planner names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_type: Option<String>,
    /// The constraint that bound at the boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_constraint: Option<String>,
}

/// The host's own observed best trial by the declared objective: a measured
/// fact over the trials the host drove, NOT the planner's recommendation
/// (`best_trials` stays the planner's alone and is never filled with a
/// host-derived value). The variation values are the redacted public
/// projection — never resolved config, credentials or bootstrap data — and
/// the objective values are keyed by their `<metric>.<stat>` tag; a null
/// objective value is OMITTED by the producer, never relabelled onto another
/// key. A host with no declared objective or no completed trial leaves the
/// fact absent rather than synthesizing one.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepHostObservedBestV2 {
    /// Rendered redacted swept values, in the host's declared parameter
    /// order; bounded.
    pub values: Vec<SweepVerdictRunValueV2>,
    /// The declared objective values the trial achieved, keyed
    /// `<metric>.<stat>`; bounded, every value finite.
    pub objectives: Vec<SweepMetricValueV2>,
}

/// `sweep_verdict`: the planner's verdict over the search. A singleton fact
/// per incarnation, so it carries no revision. Every member is optional: a
/// planner that exposes only its stop reason publishes only its stop reason,
/// and a renderer must never synthesize the rest from trial rows. The one
/// member that is not the planner's is `host_observed_best`: the host's own
/// measured best by the declared objective, which the host publishes only
/// from trials it drove and never as a stand-in for the planner's
/// recommendation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepVerdictV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// Why the search stopped, when the planner said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_kind: Option<String>,
    /// Iterations the planner ran, when the planner counted them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_count: Option<u32>,
    /// The planner's recommended trials, best first; bounded. Absent when
    /// the planner published no recommendation list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_trials: Option<Vec<SweepVerdictRunV2>>,
    /// Whether the planner truncated its recommendation list; absent when
    /// the planner did not state one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_trials_truncated: Option<bool>,
    /// How many filters the planner evaluated against, when it said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sla_filter_count: Option<u32>,
    /// Why the planner judged the search converged, when it said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence_reason: Option<String>,
    /// The boundary the search found, when the search was
    /// filter-constrained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<SweepVerdictBoundaryV2>,
    /// The host's own observed best trial by the declared objective, when
    /// the host observed one — a measured fact, never the planner's
    /// recommendation. Absent when the host has no declared objective or no
    /// completed trial; never synthesized from another seat's facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_observed_best: Option<SweepHostObservedBestV2>,
}

/// `sweep_terminal`: the sweep's final observation. A singleton fact per
/// incarnation, so it carries no revision; no further lifecycle update of
/// this incarnation follows it.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SweepTerminalV2 {
    pub protocol_version: u32,
    pub event: SweepEventKindV2,
    pub sequence: u64,
    pub sweep_id: String,
    pub incarnation: String,
    pub observed_at_ns: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// The final sweep outcome.
    pub outcome: SweepOutcomeV2,
    /// Whether the observation accounts for the whole closed plan.
    pub closure: SweepClosureV2,
    /// The closed plan's counts.
    pub plan: SweepPlanCountsV2,
    /// Trial outcome counts over the closed plan.
    pub counts: SweepOutcomeCountsV2,
    /// Existing result references; bounded.
    pub results: Vec<SweepResultReferenceV2>,
}

macro_rules! sweep_event_union {
    ($($variant:ident => $payload:ident),+ $(,)?) => {
        /// The closed `SweepEventV2` union, tagged by its `event` field.
        ///
        /// Every variant struct is individually strictly decodable
        /// (`Deserialize` with `deny_unknown_fields`), but this union itself
        /// stays encode-only: untagged deserialization would try variants in
        /// order rather than honor the discriminator, so a reader dispatches
        /// on the envelope's `event` kind first and then decodes the one
        /// matching struct with [`decode_sweep_event`].
        #[derive(Debug, Serialize, PartialEq)]
        #[serde(untagged)]
        pub enum SweepEventV2 {
            $($variant($payload),)+
        }

        impl SweepEventV2 {
            /// The event's closed kind discriminator.
            #[must_use]
            pub fn kind(&self) -> SweepEventKindV2 {
                match self { $(Self::$variant(event) => event.event,)+ }
            }

            /// The frame's declared protocol version.
            #[must_use]
            pub fn protocol_version(&self) -> u32 {
                match self { $(Self::$variant(event) => event.protocol_version,)+ }
            }

            /// The global sequence of this event within the sweep incarnation.
            #[must_use]
            pub fn sequence(&self) -> u64 {
                match self { $(Self::$variant(event) => event.sequence,)+ }
            }

            /// The observed sweep's identity.
            #[must_use]
            pub fn sweep_id(&self) -> &str {
                match self { $(Self::$variant(event) => &event.sweep_id,)+ }
            }

            /// The producer's incarnation.
            #[must_use]
            pub fn incarnation(&self) -> &str {
                match self { $(Self::$variant(event) => &event.incarnation,)+ }
            }

            /// When the producer observed the fact.
            #[must_use]
            pub fn observed_at_ns(&self) -> i64 {
                match self { $(Self::$variant(event) => event.observed_at_ns,)+ }
            }

            /// The stream revision of a revisable observation sample.
            #[must_use]
            pub fn revision(&self) -> Option<u64> {
                match self { $(Self::$variant(event) => event.revision,)+ }
            }
        }
    };
}

sweep_event_union! {
    SweepStarted => SweepStartedV2,
    SweepSpec => SweepSpecV2,
    SweepPhase => SweepPhaseV2,
    SweepCell => SweepCellV2,
    SweepRun => SweepRunV2,
    SweepCellComplete => SweepCellCompleteV2,
    SweepCooldown => SweepCooldownV2,
    SweepCooldownEnd => SweepCooldownEndV2,
    SweepVerdict => SweepVerdictV2,
    SweepTerminal => SweepTerminalV2,
}

/// A frame that is not a well-formed, admissible `SweepEventV2` event.
#[derive(Debug, thiserror::Error)]
pub enum SweepEventError {
    /// The frame exceeds its byte bound; refused before parsing.
    #[error("sweep event frame is {actual} bytes, over the {limit}-byte bound")]
    Oversize { limit: usize, actual: usize },
    /// The frame is not a well-formed envelope or payload.
    #[error("malformed sweep event frame: {0}")]
    Malformed(#[from] serde_json::Error),
    /// The frame declares no `event` discriminator.
    #[error("sweep event frame lacks an event kind")]
    MissingKind,
    /// The frame declares a protocol version other than
    /// [`SWEEP_PROTOCOL_VERSION`].
    #[error("unsupported sweep event protocol version {found:?}")]
    UnsupportedVersion { found: Option<u64> },
    /// The frame declares an unknown `event` discriminator.
    #[error("unknown sweep event kind {kind:?}")]
    UnknownKind { kind: String },
    /// A revisable kind carries no revision, or a singleton lifecycle fact
    /// claims one.
    #[error("sweep event kind {kind:?} must{negation} carry a revision")]
    RevisionRule {
        kind: &'static str,
        required: bool,
        negation: &'static str,
    },
    /// An opaque identity string is empty, oversized or holds control
    /// characters.
    #[error("sweep event {what} is empty, oversized, or contains control characters")]
    InvalidIdentity { what: &'static str },
    /// A free-text field is oversized or holds control characters.
    #[error("sweep event {what} is oversized or contains control characters")]
    InvalidText { what: &'static str },
    /// A floating-point value is NaN or infinite.
    #[error("sweep event {what} must be finite")]
    NonFiniteValue { what: &'static str },
    /// A name is repeated within one bounded collection.
    #[error("sweep event repeats {what}")]
    DuplicateName { what: &'static str },
    /// A bounded collection exceeds its bound.
    #[error("sweep event {what} holds {actual} entries, over the {limit} bound")]
    TooMany {
        what: &'static str,
        limit: usize,
        actual: usize,
    },
    /// The declared plan size exceeds the declared trial ceiling.
    #[error("sweep event plan total exceeds its trial ceiling")]
    PlanTotalAboveCeiling,
    /// A value violates its documented range.
    #[error("sweep event {what} is outside its documented range")]
    InvalidValue { what: &'static str },
    /// An authoritative time contradicts the trial's disposition.
    #[error("sweep trial temporal rule violated: {what}")]
    TemporalRule { what: &'static str },
    /// A metric observation contradicts the trial's disposition.
    #[error("sweep trial metrics rule violated: {what}")]
    MetricsRule { what: &'static str },
    /// A terminal/cell count contradicts the declared plan or closure.
    #[error("sweep event counts rule violated: {what}")]
    CountsRule { what: &'static str },
    /// The provenance labels do not match the source.
    #[error("sweep event provenance rule violated: {what}")]
    ProvenanceRule { what: &'static str },
}

/// The fields every `SweepEventV2` frame carries, read before the kind's
/// strict decode. Deliberately not `deny_unknown_fields`: the payload's own
/// fields are unknown here and are strictly decoded by the kind's struct.
#[derive(Deserialize)]
struct SweepEventEnvelope<'a> {
    protocol_version: Option<u64>,
    #[serde(borrow)]
    event: Option<Cow<'a, str>>,
}

impl SweepEventV2 {
    /// Validate this event's kind-specific identity and honesty rules.
    ///
    /// Called by both [`Self::encode`] and [`decode_sweep_event`], so a
    /// producer cannot emit a frame a reader would refuse, and a foreign frame
    /// is refused rather than partially interpreted.
    ///
    /// # Errors
    ///
    /// [`SweepEventError`] naming the violated rule.
    pub fn validate(&self) -> Result<(), SweepEventError> {
        let kind = self.kind();
        let requires_revision = kind.is_revisable();
        if requires_revision != self.revision().is_some() {
            return Err(SweepEventError::RevisionRule {
                kind: kind.as_str(),
                required: requires_revision,
                negation: if requires_revision { "" } else { " not" },
            });
        }
        if self.protocol_version() != SWEEP_PROTOCOL_VERSION {
            return Err(SweepEventError::UnsupportedVersion {
                found: Some(u64::from(self.protocol_version())),
            });
        }
        validate_identity("sweep id", self.sweep_id())?;
        validate_identity("incarnation", self.incarnation())?;
        match self {
            Self::SweepStarted(event) => event.validate_payload(),
            Self::SweepSpec(event) => event.validate_payload(),
            Self::SweepPhase(event) => event.validate_payload(),
            Self::SweepCell(event) => event.validate_payload(),
            Self::SweepRun(event) => event.validate_payload(),
            Self::SweepCellComplete(event) => event.validate_payload(),
            Self::SweepCooldown(event) => event.validate_payload(),
            Self::SweepCooldownEnd(event) => event.validate_payload(),
            Self::SweepVerdict(event) => event.validate_payload(),
            Self::SweepTerminal(event) => event.validate_payload(),
        }
    }

    /// Serialize this event as one `SweepEventV2` frame.
    ///
    /// # Errors
    ///
    /// [`SweepEventError`] when the event violates its kind's rules or the
    /// encoded frame exceeds [`MAX_SWEEP_EVENT_FRAME_BYTES`].
    pub fn encode(&self) -> Result<String, SweepEventError> {
        self.validate()?;
        let encoded = serde_json::to_string(self)?;
        if exceeds_frame_bound(encoded.len(), MAX_SWEEP_EVENT_FRAME_BYTES) {
            return Err(SweepEventError::Oversize {
                limit: MAX_SWEEP_EVENT_FRAME_BYTES,
                actual: framed_len(encoded.len()),
            });
        }
        Ok(encoded)
    }
}

impl SweepStartedV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        validate_bounded(
            "parameter descriptors",
            self.parameters.len(),
            MAX_SWEEP_PARAMETERS,
        )?;
        let mut names = self.parameters.iter().map(|p| p.name.as_str());
        validate_unique_names("parameter name", &mut names)?;
        // A descriptor's name is the same identity a cell assignment carries,
        // so it is held to the same rule: without this an empty, control-char
        // or oversized name is accepted here and refused later on sweep_cell.
        for descriptor in &self.parameters {
            validate_identity("parameter name", &descriptor.name)?;
        }
        if let Some(model) = &self.model {
            validate_text("model", model)?;
        }
        if let (Some(plan_total), Some(trial_ceiling)) = (self.plan_total, self.trial_ceiling) {
            let declared = match plan_total {
                SweepPlanTotalV2::Known { total } => total,
                SweepPlanTotalV2::UpperBound { bound } => bound,
            };
            if declared > trial_ceiling {
                return Err(SweepEventError::PlanTotalAboveCeiling);
            }
        }
        if let Some(confidence) = &self.confidence
            && let Some(level) = confidence.level
        {
            if !level.is_finite() {
                return Err(SweepEventError::NonFiniteValue {
                    what: "confidence level",
                });
            }
            if level <= 0.0 || level >= 1.0 {
                return Err(SweepEventError::InvalidValue {
                    what: "confidence level",
                });
            }
        }
        Ok(())
    }
}

impl SweepSpecV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        if let Some(sweep_type) = &self.sweep_type {
            validate_text("sweep type", sweep_type)?;
        }
        validate_bounded("objectives", self.objectives.len(), MAX_SWEEP_OBJECTIVES)?;
        for objective in &self.objectives {
            validate_identity("objective tag", &objective.tag)?;
            validate_identity("objective stat", &objective.stat)?;
        }
        validate_bounded("sla filters", self.sla_filters.len(), MAX_SWEEP_SLA_FILTERS)?;
        for filter in &self.sla_filters {
            validate_identity("sla filter tag", &filter.tag)?;
            validate_identity("sla filter stat", &filter.stat)?;
            validate_identity("sla filter op", &filter.op)?;
            if !filter.threshold.is_finite() {
                return Err(SweepEventError::NonFiniteValue {
                    what: "sla filter threshold",
                });
            }
        }
        if let Some(stop_kind) = &self.stop_kind {
            validate_text("stop policy", stop_kind)?;
        }
        Ok(())
    }
}

impl SweepPhaseV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        // Stamps are host-observed transitions, never synthesized: a phase
        // that cannot have observed a stamp must not carry one.
        if matches!(self.phase, SweepLifecyclePhaseV2::Pending)
            && (self.started_at_ns.is_some() || self.finished_at_ns.is_some())
        {
            return Err(SweepEventError::TemporalRule {
                what: "a pending sweep carries no observed start or finish",
            });
        }
        if !self.phase.is_terminal() && self.finished_at_ns.is_some() {
            return Err(SweepEventError::TemporalRule {
                what: "a non-terminal phase cannot carry an observed finish",
            });
        }
        if let (Some(started), Some(finished)) = (self.started_at_ns, self.finished_at_ns)
            && finished < started
        {
            return Err(SweepEventError::TemporalRule {
                what: "the observed finish precedes the observed start",
            });
        }
        Ok(())
    }
}

impl SweepCellV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        validate_identity("cell id", &self.cell.cell_id)?;
        validate_bounded(
            "parameter assignments",
            self.parameters.len(),
            MAX_SWEEP_PARAMETERS,
        )?;
        let mut names = self.parameters.iter().map(|p| p.name.as_str());
        validate_unique_names("parameter name", &mut names)?;
        for assignment in &self.parameters {
            validate_identity("parameter name", &assignment.name)?;
            match &assignment.value {
                SweepParameterValueV2::Float { value } => {
                    if !value.is_finite() {
                        return Err(SweepEventError::NonFiniteValue {
                            what: "parameter value",
                        });
                    }
                }
                SweepParameterValueV2::Text { value } => {
                    validate_text("parameter value", value)?;
                }
                SweepParameterValueV2::Int { .. } | SweepParameterValueV2::Bool { .. } => {}
            }
        }
        Ok(())
    }
}

impl SweepRunV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        validate_identity("cell id", &self.trial.cell_id)?;
        if let Some(child) = &self.child {
            validate_child(child)?;
        }
        validate_provenance(&self.provenance)?;
        let disposition = self.disposition;
        // Times are authoritative observations, never synthesized: a
        // disposition that cannot have observed a time must not carry one.
        let may_start = matches!(
            disposition,
            SweepRunDispositionV2::Running {}
                | SweepRunDispositionV2::CancelRequested {}
                | SweepRunDispositionV2::Completed {}
                | SweepRunDispositionV2::Failed {}
                | SweepRunDispositionV2::Cancelled {}
        );
        if !may_start && self.started_at_ns.is_some() {
            return Err(SweepEventError::TemporalRule {
                what: "this disposition cannot carry an observed start",
            });
        }
        let may_finish = disposition.is_terminal();
        if !may_finish && self.finished_at_ns.is_some() {
            return Err(SweepEventError::TemporalRule {
                what: "a non-terminal disposition cannot carry an observed finish",
            });
        }
        if let (Some(started), Some(finished)) = (self.started_at_ns, self.finished_at_ns)
            && finished < started
        {
            return Err(SweepEventError::TemporalRule {
                what: "the observed finish precedes the observed start",
            });
        }
        match (&self.metrics, disposition) {
            (Some(SweepRunMetricsV2::Observed { source, values }), disposition) => {
                // A host's measured values come from a finalized typed
                // summary or a validated child outcome, so they ride a
                // confirmed terminal only — a host never publishes a running
                // trial's numbers as a result. A re-publisher over stored
                // rows is not the measuring authority: the statistics the
                // store ALREADY recorded for a trial the store still shows
                // in flight are recorded facts, so an index read carries
                // them on the non-terminal disposition the store recorded —
                // labelled `recorded_partial`, never as a finalized summary
                // or a validated outcome the re-publisher cannot vouch for.
                // A host ledger, controller poll or controller watch keeps
                // the terminal requirement. A never-run trial had no
                // execution, so no provenance admits measured values for it.
                let confirmed_terminal = matches!(
                    disposition,
                    SweepRunDispositionV2::Completed {}
                        | SweepRunDispositionV2::Failed {}
                        | SweepRunDispositionV2::Cancelled {}
                );
                let store_recorded_partial = !disposition.is_terminal()
                    && matches!(self.provenance.source, SweepObservationSourceV2::IndexRead)
                    && matches!(source, SweepRunMetricsSourceV2::RecordedPartial);
                if !confirmed_terminal && !store_recorded_partial {
                    return Err(SweepEventError::MetricsRule {
                        what: "observed metrics require a completed, failed, or cancelled terminal, or an index read's recorded partial statistics on a non-terminal disposition",
                    });
                }
                if confirmed_terminal && matches!(source, SweepRunMetricsSourceV2::RecordedPartial)
                {
                    return Err(SweepEventError::MetricsRule {
                        what: "recorded partial statistics are a non-terminal store observation, not a terminal's finalized record",
                    });
                }
                validate_bounded("trial metrics", values.len(), MAX_SWEEP_TRIAL_METRICS)?;
                let mut names = values.iter().map(|m| m.name.as_str());
                validate_unique_names("metric name", &mut names)?;
                for metric in values {
                    validate_identity("metric name", &metric.name)?;
                    if !metric.value.is_finite() {
                        return Err(SweepEventError::NonFiniteValue {
                            what: "metric value",
                        });
                    }
                }
            }
            (
                Some(
                    metrics @ (SweepRunMetricsV2::Unavailable {}
                    | SweepRunMetricsV2::Erroneous { .. }),
                ),
                disposition,
            ) => {
                // A missing or invalid summary is reported only for a trial
                // that actually ran to a terminal.
                if !matches!(
                    disposition,
                    SweepRunDispositionV2::Completed {}
                        | SweepRunDispositionV2::Failed {}
                        | SweepRunDispositionV2::Cancelled {}
                ) {
                    return Err(SweepEventError::MetricsRule {
                        what: "a summary state requires a terminal disposition",
                    });
                }
                if let SweepRunMetricsV2::Erroneous { detail } = metrics {
                    validate_text("erroneous summary detail", detail)?;
                }
            }
            (None, _) => {}
        }
        Ok(())
    }
}

impl SweepCellCompleteV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        validate_identity("cell id", &self.cell.cell_id)?;
        if self.samples > self.trials_planned {
            return Err(SweepEventError::CountsRule {
                what: "completed samples exceed the cell's declared trials",
            });
        }
        if let Some(statistics) = &self.statistics {
            validate_bounded(
                "cell statistics",
                statistics.len(),
                MAX_SWEEP_CELL_STATISTICS,
            )?;
            let mut names = statistics.iter().map(|s| s.name.as_str());
            validate_unique_names("statistic name", &mut names)?;
            for statistic in statistics {
                validate_identity("statistic name", &statistic.name)?;
                if !statistic.value.is_finite() {
                    return Err(SweepEventError::NonFiniteValue {
                        what: "statistic value",
                    });
                }
                if statistic.std.is_some_and(|v| !v.is_finite())
                    || statistic.cv.is_some_and(|v| !v.is_finite())
                {
                    return Err(SweepEventError::NonFiniteValue {
                        what: "statistic dispersion",
                    });
                }
            }
        }
        validate_bounded("not-run slots", self.not_run.len(), MAX_SWEEP_NOT_RUN_SLOTS)?;
        for (index, slot) in self.not_run.iter().enumerate() {
            if slot.trial >= self.trials_planned {
                return Err(SweepEventError::CountsRule {
                    what: "a not-run slot lies outside the cell's declared trials",
                });
            }
            if self.not_run[..index]
                .iter()
                .any(|prior| prior.trial == slot.trial)
            {
                return Err(SweepEventError::DuplicateName {
                    what: "a not-run trial slot",
                });
            }
        }
        Ok(())
    }
}

impl SweepCooldownV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        if let SweepCooldownScopeV2::Cell { cell_id } = &self.scope {
            validate_identity("cell id", cell_id)?;
        }
        if self.duration_ns == 0 {
            return Err(SweepEventError::InvalidValue {
                what: "cooldown duration",
            });
        }
        Ok(())
    }
}

impl SweepCooldownEndV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        if let SweepCooldownScopeV2::Cell { cell_id } = &self.scope {
            validate_identity("cell id", cell_id)?;
        }
        Ok(())
    }
}

impl SweepVerdictV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        if let Some(stop_kind) = &self.stop_kind {
            validate_text("stop kind", stop_kind)?;
        }
        if let Some(convergence_reason) = &self.convergence_reason {
            validate_text("convergence reason", convergence_reason)?;
        }
        if let Some(best_trials) = &self.best_trials {
            validate_bounded(
                "verdict best trials",
                best_trials.len(),
                MAX_SWEEP_VERDICT_BEST_TRIALS,
            )?;
            for trial in best_trials {
                validate_public_values("verdict trial", &trial.values)?;
                validate_objective_values("verdict", &trial.objectives)?;
            }
        }
        if let Some(host_observed_best) = &self.host_observed_best {
            validate_public_values("host-observed-best trial", &host_observed_best.values)?;
            validate_objective_values("host-observed-best", &host_observed_best.objectives)?;
        }
        if let Some(boundary) = &self.boundary {
            if let Some(swept_dim_path) = &boundary.swept_dim_path {
                validate_identity("boundary swept dimension", swept_dim_path)?;
            }
            if boundary.feasible_max.is_some_and(|v| !v.is_finite())
                || boundary.infeasible_min.is_some_and(|v| !v.is_finite())
            {
                return Err(SweepEventError::NonFiniteValue {
                    what: "boundary edge value",
                });
            }
            if let Some(boundary_type) = &boundary.boundary_type {
                validate_text("boundary type", boundary_type)?;
            }
            if let Some(binding_constraint) = &boundary.binding_constraint {
                validate_text("binding constraint", binding_constraint)?;
            }
        }
        Ok(())
    }
}

impl SweepTerminalV2 {
    fn validate_payload(&self) -> Result<(), SweepEventError> {
        let accounted = u64::from(self.counts.completed)
            + u64::from(self.counts.failed)
            + u64::from(self.counts.cancelled)
            + u64::from(self.counts.not_run);
        if accounted > u64::from(self.plan.trials) {
            return Err(SweepEventError::CountsRule {
                what: "outcome counts exceed the closed plan",
            });
        }
        if matches!(self.closure, SweepClosureV2::Complete {})
            && accounted != u64::from(self.plan.trials)
        {
            return Err(SweepEventError::CountsRule {
                what: "a complete closure must account for every planned trial",
            });
        }
        if matches!(self.outcome, SweepOutcomeV2::Completed)
            && matches!(self.closure, SweepClosureV2::Incomplete { .. })
        {
            return Err(SweepEventError::CountsRule {
                what: "a completed sweep outcome cannot declare incomplete closure",
            });
        }
        if let SweepClosureV2::Incomplete { reason } = &self.closure {
            validate_text("incomplete closure reason", reason)?;
        }
        validate_bounded(
            "result references",
            self.results.len(),
            MAX_SWEEP_RESULT_REFERENCES,
        )?;
        for result in &self.results {
            validate_child(&result.child)?;
            validate_identity("result reference", &result.reference)?;
        }
        Ok(())
    }
}

/// Bounded, fail-closed decode of one `SweepEventV2` frame.
///
/// The byte bound is checked before parsing, the protocol version and kind
/// discriminator before the payload, and the kind's identity and honesty
/// rules after it. The bound counts the frame's terminating LF, exactly as
/// [`read_bounded_sweep_frame`] and [`SweepEventV2::encode`] do.
///
/// # Errors
///
/// [`SweepEventError`] naming the violated bound or rule.
pub fn decode_sweep_event(frame: &[u8]) -> Result<SweepEventV2, SweepEventError> {
    if exceeds_frame_bound(frame.len(), MAX_SWEEP_EVENT_FRAME_BYTES) {
        return Err(SweepEventError::Oversize {
            limit: MAX_SWEEP_EVENT_FRAME_BYTES,
            actual: framed_len(frame.len()),
        });
    }
    let envelope: SweepEventEnvelope<'_> = serde_json::from_slice(frame)?;
    if envelope.protocol_version != Some(u64::from(SWEEP_PROTOCOL_VERSION)) {
        return Err(SweepEventError::UnsupportedVersion {
            found: envelope.protocol_version,
        });
    }
    let kind_text = envelope
        .event
        .as_deref()
        .ok_or(SweepEventError::MissingKind)?;
    let kind = SweepEventKindV2::parse(kind_text).ok_or_else(|| SweepEventError::UnknownKind {
        kind: kind_text.to_owned(),
    })?;
    let event = match kind {
        SweepEventKindV2::SweepStarted => {
            SweepEventV2::SweepStarted(serde_json::from_slice(frame)?)
        }
        SweepEventKindV2::SweepSpec => SweepEventV2::SweepSpec(serde_json::from_slice(frame)?),
        SweepEventKindV2::SweepPhase => SweepEventV2::SweepPhase(serde_json::from_slice(frame)?),
        SweepEventKindV2::SweepCell => SweepEventV2::SweepCell(serde_json::from_slice(frame)?),
        SweepEventKindV2::SweepRun => SweepEventV2::SweepRun(serde_json::from_slice(frame)?),
        SweepEventKindV2::SweepCellComplete => {
            SweepEventV2::SweepCellComplete(serde_json::from_slice(frame)?)
        }
        SweepEventKindV2::SweepCooldown => {
            SweepEventV2::SweepCooldown(serde_json::from_slice(frame)?)
        }
        SweepEventKindV2::SweepCooldownEnd => {
            SweepEventV2::SweepCooldownEnd(serde_json::from_slice(frame)?)
        }
        SweepEventKindV2::SweepVerdict => {
            SweepEventV2::SweepVerdict(serde_json::from_slice(frame)?)
        }
        SweepEventKindV2::SweepTerminal => {
            SweepEventV2::SweepTerminal(serde_json::from_slice(frame)?)
        }
    };
    event.validate()?;
    Ok(event)
}

/// Validate one child identity without interpreting it.
fn validate_child(child: &SweepRunChildV2) -> Result<(), SweepEventError> {
    match child {
        SweepRunChildV2::Local { benchmark_id } => validate_identity("benchmark id", benchmark_id),
        SweepRunChildV2::Kubernetes { uid, .. } => validate_identity("child uid", uid),
        SweepRunChildV2::IndexRecord { job_id, epoch } => {
            validate_identity("child job id", job_id)?;
            validate_identity("child epoch", epoch)
        }
        SweepRunChildV2::Recorded { row_id } => validate_identity("recorded row id", row_id),
    }
}

/// Validate one trial's rendered redacted swept values: bounded, uniquely
/// named, every name an identity and every value a bounded public text.
fn validate_public_values(
    what: &'static str,
    values: &[SweepVerdictRunValueV2],
) -> Result<(), SweepEventError> {
    validate_bounded(what, values.len(), MAX_SWEEP_PARAMETERS)?;
    let mut names = values.iter().map(|v| v.name.as_str());
    validate_unique_names(what, &mut names)?;
    for value in values {
        validate_identity(what, &value.name)?;
        validate_text(what, &value.value)?;
    }
    Ok(())
}

/// Validate one trial's keyed objective values: bounded, uniquely named,
/// every name an identity and every value finite.
fn validate_objective_values(
    what: &'static str,
    objectives: &[SweepMetricValueV2],
) -> Result<(), SweepEventError> {
    validate_bounded(what, objectives.len(), MAX_SWEEP_TRIAL_METRICS)?;
    let mut names = objectives.iter().map(|o| o.name.as_str());
    validate_unique_names(what, &mut names)?;
    for objective in objectives {
        validate_identity(what, &objective.name)?;
        if !objective.value.is_finite() {
            return Err(SweepEventError::NonFiniteValue { what });
        }
    }
    Ok(())
}

/// Validate one provenance's source labelling.
fn validate_provenance(provenance: &SweepObservationProvenanceV2) -> Result<(), SweepEventError> {
    let is_poll = matches!(provenance.source, SweepObservationSourceV2::ControllerPoll);
    if is_poll && provenance.cadence_ns.is_none() {
        return Err(SweepEventError::ProvenanceRule {
            what: "a poll source must label its cadence",
        });
    }
    if !is_poll && provenance.cadence_ns.is_some() {
        return Err(SweepEventError::ProvenanceRule {
            what: "only a poll source carries a cadence",
        });
    }
    Ok(())
}

/// Validate one opaque identity string's documented bound without
/// interpreting it.
fn validate_identity(what: &'static str, value: &str) -> Result<(), SweepEventError> {
    if value.is_empty()
        || value.chars().count() > MAX_SWEEP_ID_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(SweepEventError::InvalidIdentity { what });
    }
    Ok(())
}

/// Validate one free-text field's documented bound.
fn validate_text(what: &'static str, value: &str) -> Result<(), SweepEventError> {
    if value.chars().count() > MAX_SWEEP_TEXT_CHARS || value.chars().any(char::is_control) {
        return Err(SweepEventError::InvalidText { what });
    }
    Ok(())
}

/// Validate one bounded collection's size.
fn validate_bounded(
    what: &'static str,
    actual: usize,
    limit: usize,
) -> Result<(), SweepEventError> {
    if actual > limit {
        return Err(SweepEventError::TooMany {
            what,
            limit,
            actual,
        });
    }
    Ok(())
}

/// Validate that no name repeats within one bounded collection.
fn validate_unique_names<'a>(
    what: &'static str,
    names: &mut impl Iterator<Item = &'a str>,
) -> Result<(), SweepEventError> {
    let mut seen: Vec<&'a str> = Vec::new();
    for name in names {
        if seen.contains(&name) {
            return Err(SweepEventError::DuplicateName { what });
        }
        seen.push(name);
    }
    Ok(())
}

/// A failure reading one bounded newline-delimited `SweepEventV2` frame.
#[derive(Debug)]
pub enum SweepFrameError {
    /// The line was empty (a bare newline with no content).
    Empty,
    /// The frame would exceed its configured byte bound.
    OverLimit { limit: usize },
    /// The frame bytes were not valid UTF-8.
    InvalidUtf8,
    /// The underlying reader failed.
    Io(std::io::Error),
}

impl std::fmt::Display for SweepFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "blank frame line"),
            Self::OverLimit { limit } => write!(f, "frame exceeds {limit} bytes"),
            Self::InvalidUtf8 => write!(f, "frame is not valid UTF-8"),
            Self::Io(error) => write!(f, "frame read failed: {error}"),
        }
    }
}

impl std::error::Error for SweepFrameError {}

/// Read one newline-delimited `SweepEventV2` frame without ever buffering
/// past `max_bytes`.
///
/// Returns `Ok(None)` on clean end-of-stream before any byte of a new frame is
/// read. A frame's byte count includes its terminating newline; the instant
/// the accumulated count would exceed `max_bytes`, this returns
/// `Err(SweepFrameError::OverLimit)` without allocating further. A frame with
/// no content before its newline is `Err(SweepFrameError::Empty)`.
///
/// # Errors
///
/// [`SweepFrameError`] naming the violated bound.
pub fn read_bounded_sweep_frame(
    reader: &mut impl BufRead,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, SweepFrameError> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    let mut saw_any_byte = false;
    loop {
        let read = std::io::Read::read(reader, &mut byte).map_err(SweepFrameError::Io)?;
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
            return Err(SweepFrameError::OverLimit { limit: max_bytes });
        }
        if byte[0] == b'\n' {
            break;
        }
        buf.push(byte[0]);
    }
    if buf.is_empty() {
        return Err(SweepFrameError::Empty);
    }
    if std::str::from_utf8(&buf).is_err() {
        return Err(SweepFrameError::InvalidUtf8);
    }
    Ok(Some(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::Cursor;

    const SWEEP: &str = "sweep-abc";
    const INCARNATION: &str = "inc-9f";
    const AT: i64 = 1_700_000_000_000_000_000;

    fn cell_key() -> SweepCellKeyV2 {
        SweepCellKeyV2 {
            cell_id: "cell-0".to_owned(),
            ordinal: 0,
        }
    }

    fn run_key() -> SweepRunKeyV2 {
        SweepRunKeyV2 {
            cell_id: "cell-0".to_owned(),
            repetition_index: 1,
            execution_index: 0,
        }
    }

    /// One `SweepEventV2` of every kind, in vocabulary order.
    fn one_of_each_kind() -> Vec<SweepEventV2> {
        vec![
            SweepEventV2::SweepStarted(SweepStartedV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepStarted,
                sequence: 0,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT,
                revision: None,
                plan_mode: SweepPlanModeV2::Fixed,
                model: Some("model-a".to_owned()),
                store: None,
                total_variations: Some(2),
                runs_planned: Some(40),
                parameters: vec![SweepParameterDescriptorV2 {
                    name: "concurrency".to_owned(),
                    value_kind: Some(SweepParameterKindV2::Int),
                }],
                trial_ceiling: Some(40),
                plan_total: Some(SweepPlanTotalV2::Known { total: 40 }),
                execution: SweepExecutionPolicyV2 {
                    ordering: Some(SweepRunOrderingV2::Independent),
                    max_concurrent_trials: Some(4),
                    trials_per_cell: Some(5),
                },
                confidence: Some(SweepConfidencePolicyV2 {
                    min_samples: 3,
                    max_samples: Some(5),
                    level: Some(0.95),
                }),
            }),
            SweepEventV2::SweepSpec(SweepSpecV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepSpec,
                sequence: 1,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT,
                revision: None,
                sweep_type: Some("adaptive_search".to_owned()),
                objectives: vec![SweepObjectiveV2 {
                    tag: "ttft_ms".to_owned(),
                    stat: "p99".to_owned(),
                    direction: SweepObjectiveDirectionV2::Lower,
                }],
                sla_filters: vec![SweepSlaFilterV2 {
                    tag: "ttft_ms".to_owned(),
                    stat: "p99".to_owned(),
                    op: "le".to_owned(),
                    threshold: 250.0,
                }],
                stop_kind: Some("max_iterations".to_owned()),
            }),
            SweepEventV2::SweepPhase(SweepPhaseV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepPhase,
                sequence: 2,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 10_000_000,
                revision: Some(0),
                phase: SweepLifecyclePhaseV2::Running,
                started_at_ns: Some(AT),
                finished_at_ns: None,
            }),
            SweepEventV2::SweepCell(SweepCellV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepCell,
                sequence: 3,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT,
                revision: Some(0),
                cell: cell_key(),
                label: Some("concurrency=8".to_owned()),
                parameters: vec![
                    SweepParameterAssignmentV2 {
                        name: "concurrency".to_owned(),
                        value: SweepParameterValueV2::Int { value: 8 },
                    },
                    SweepParameterAssignmentV2 {
                        name: "label".to_owned(),
                        value: SweepParameterValueV2::Text {
                            value: "small".to_owned(),
                        },
                    },
                ],
                admission: SweepCellAdmissionV2::Admitted,
                trials_planned: Some(5),
            }),
            SweepEventV2::SweepRun(SweepRunV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepRun,
                sequence: 4,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 120_000_000,
                revision: Some(4),
                trial: run_key(),
                disposition: SweepRunDispositionV2::Completed {},
                child: Some(SweepRunChildV2::Kubernetes {
                    uid: "9f8e7d6c-5b4a-43c2-a1b0-09f8e7d6c5b4".to_owned(),
                    epoch: 3,
                }),
                provenance: SweepObservationProvenanceV2 {
                    source: SweepObservationSourceV2::ControllerPoll,
                    resource_revision: Some(481_516),
                    cadence_ns: Some(5_000_000_000),
                },
                started_at_ns: Some(AT + 50_000_000),
                finished_at_ns: Some(AT + 110_000_000),
                metrics: Some(SweepRunMetricsV2::Observed {
                    source: SweepRunMetricsSourceV2::FinalizedSummary,
                    values: vec![SweepMetricValueV2 {
                        name: "ttft_ms".to_owned(),
                        value: 42.5,
                    }],
                }),
            }),
            SweepEventV2::SweepCellComplete(SweepCellCompleteV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepCellComplete,
                sequence: 5,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 900_000_000,
                revision: None,
                cell: cell_key(),
                trials_planned: 5,
                samples: 4,
                target_samples: Some(5),
                statistics: Some(vec![SweepCellStatisticV2 {
                    name: "ttft_ms".to_owned(),
                    value: 41.25,
                    std: Some(1.8),
                    cv: Some(0.043),
                    n: Some(4),
                }]),
                convergence: SweepCellConvergenceV2::Converged,
                not_run: vec![SweepNotRunSlotV2 {
                    trial: 4,
                    reason: SweepNotRunReasonV2::SkippedByConvergence,
                }],
            }),
            SweepEventV2::SweepCooldown(SweepCooldownV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepCooldown,
                sequence: 6,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 1_000_000_000,
                revision: None,
                scope: SweepCooldownScopeV2::Cell {
                    cell_id: "cell-0".to_owned(),
                },
                started_at_ns: AT + 950_000_000,
                duration_ns: 30_000_000_000,
            }),
            SweepEventV2::SweepCooldownEnd(SweepCooldownEndV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepCooldownEnd,
                sequence: 7,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 1_030_000_000,
                revision: None,
                scope: SweepCooldownScopeV2::Cell {
                    cell_id: "cell-0".to_owned(),
                },
            }),
            SweepEventV2::SweepVerdict(SweepVerdictV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepVerdict,
                sequence: 8,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 1_900_000_000,
                revision: None,
                stop_kind: Some("converged".to_owned()),
                iteration_count: Some(7),
                best_trials: Some(vec![SweepVerdictRunV2 {
                    iteration: 3,
                    values: vec![
                        SweepVerdictRunValueV2 {
                            name: "concurrency".to_owned(),
                            value: "8".to_owned(),
                        },
                        SweepVerdictRunValueV2 {
                            name: "endpoint.apiKey".to_owned(),
                            value: "<redacted>".to_owned(),
                        },
                    ],
                    objectives: vec![SweepMetricValueV2 {
                        name: "ttft_ms.p99".to_owned(),
                        value: 180.5,
                    }],
                    feasible: Some(true),
                    feasible_count: Some(12),
                }]),
                best_trials_truncated: Some(false),
                sla_filter_count: Some(1),
                convergence_reason: Some("objective_plateau".to_owned()),
                boundary: Some(SweepVerdictBoundaryV2 {
                    swept_dim_path: Some("concurrency".to_owned()),
                    feasible_max: Some(64.0),
                    infeasible_min: Some(128.0),
                    boundary_type: Some("sla_cliff".to_owned()),
                    binding_constraint: Some("ttft_ms.p99".to_owned()),
                }),
                host_observed_best: None,
            }),
            SweepEventV2::SweepTerminal(SweepTerminalV2 {
                protocol_version: SWEEP_PROTOCOL_VERSION,
                event: SweepEventKindV2::SweepTerminal,
                sequence: 9,
                sweep_id: SWEEP.to_owned(),
                incarnation: INCARNATION.to_owned(),
                observed_at_ns: AT + 2_000_000_000,
                revision: None,
                outcome: SweepOutcomeV2::Completed,
                closure: SweepClosureV2::Complete {},
                plan: SweepPlanCountsV2 {
                    cells: 2,
                    trials: 9,
                },
                counts: SweepOutcomeCountsV2 {
                    completed: 8,
                    failed: 0,
                    cancelled: 0,
                    not_run: 1,
                },
                results: vec![SweepResultReferenceV2 {
                    child: SweepRunChildV2::Local {
                        benchmark_id: "bench-44de".to_owned(),
                    },
                    reference: "results/bench-44de".to_owned(),
                }],
            }),
        ]
    }

    /// One valid terminal-completed `sweep_trial` for targeted mutation.
    fn trial_event() -> SweepEventV2 {
        one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepRun)
            .expect("the trial kind")
    }

    fn trial_frame() -> Value {
        serde_json::from_str(&trial_event().encode().expect("encodes")).expect("valid json")
    }

    fn mutated_trial(mutate: impl FnOnce(&mut Value)) -> Vec<u8> {
        let mut frame = trial_frame();
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    }

    #[test]
    fn every_kind_spelling_parses_and_no_other_does() {
        assert_eq!(SweepEventKindV2::ALL.len(), 10);
        for kind in SweepEventKindV2::ALL {
            assert_eq!(SweepEventKindV2::parse(kind.as_str()), Some(kind));
        }
        for unknown in [
            "sweep",
            "sweep_start",
            "cell",
            "run_started",
            "sweep_phase_transition",
            "sweep_cooldown_ended",
            "",
            "SWEEP_STARTED",
        ] {
            assert_eq!(SweepEventKindV2::parse(unknown), None, "{unknown:?}");
        }
        assert!(SweepEventKindV2::SweepTerminal.is_sweep_terminal());
        assert!(!SweepEventKindV2::SweepRun.is_sweep_terminal());
    }

    #[test]
    fn sweep_run_rust_kind_keeps_the_sweep_trial_wire_tag() {
        let kind = SweepEventKindV2::SweepRun;
        assert_eq!(kind.as_str(), "sweep_trial");
        assert_eq!(serde_json::to_value(kind).unwrap(), "sweep_trial");
        assert_eq!(
            serde_json::from_str::<SweepEventKindV2>(r#""sweep_trial""#).unwrap(),
            kind
        );
        assert_eq!(SweepEventKindV2::parse("sweep_trial"), Some(kind));
        assert_eq!(SweepEventKindV2::parse("sweep_run"), None);
        assert!(serde_json::from_str::<SweepEventKindV2>(r#""sweep_run""#).is_err());
    }

    #[test]
    fn every_kind_round_trips_through_its_encoded_frame() {
        for event in one_of_each_kind() {
            let encoded = event.encode().expect("encodes");
            let frame: Value = serde_json::from_str(&encoded).expect("valid json");
            assert_eq!(frame["protocol_version"], 2);
            assert_eq!(frame["event"], event.kind().as_str());
            assert_eq!(frame["sweep_id"], SWEEP);
            assert_eq!(frame["incarnation"], INCARNATION);
            let decoded = decode_sweep_event(encoded.as_bytes()).expect("decodes");
            assert_eq!(decoded, event, "{encoded}");
        }
    }

    #[test]
    fn an_absent_optional_stays_absent_on_the_wire() {
        let mut trial = trial_frame();
        let object = trial.as_object_mut().expect("object");
        object.remove("child");
        object.remove("started_at_ns");
        object.remove("finished_at_ns");
        object.remove("metrics");
        // A child first observed terminal carries no synthesized start or
        // duration: the frame is admissible with every optional absent.
        let decoded = decode_sweep_event(&serde_json::to_vec(&trial).expect("re-encodes"))
            .expect("a terminal first observation decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert!(trial.child.is_none());
        assert!(trial.started_at_ns.is_none());
        assert!(trial.finished_at_ns.is_none());
        assert!(trial.metrics.is_none());
        let encoded = decoded.encode().expect("re-encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        for absent in ["child", "started_at_ns", "finished_at_ns", "metrics"] {
            assert!(
                frame.get(absent).is_none(),
                "{absent} stays absent: {frame}"
            );
        }
        // The trial stream is revisable, so its revision is NOT optional.
        assert!(trial.revision.is_some());
        assert!(frame.get("revision").is_some(), "{frame}");
    }

    #[test]
    fn unknown_fields_and_tags_are_refused() {
        // An unknown top-level field.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["unexpected"] = json!("x");
            })),
            Err(SweepEventError::Malformed(_))
        ));
        // An unknown field inside a payload-less nested variant.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "completed", "bogus": 1});
            })),
            Err(SweepEventError::Malformed(_))
        ));
        // An unknown field inside a struct variant of a nested tagged enum.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] = json!({"source": "host_ledger", "bogus": 1});
            })),
            Err(SweepEventError::Malformed(_))
        ));
        // An unknown kind discriminator.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["event"] = json!("sweep_run");
            })),
            Err(SweepEventError::UnknownKind { .. })
        ));
        // A misspelled nested vocabulary value.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "cancelation_requested"});
            })),
            Err(SweepEventError::Malformed(_))
        ));
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"]["source"] = json!("poll");
            })),
            Err(SweepEventError::Malformed(_))
        ));
    }

    #[test]
    fn unknown_schema_versions_and_a_missing_kind_are_refused() {
        for version in [json!(1), json!(3), json!(null)] {
            assert!(matches!(
                decode_sweep_event(&mutated_trial(|frame| {
                    frame["protocol_version"] = version.clone();
                })),
                Err(SweepEventError::UnsupportedVersion { .. }),
            ));
        }
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame.as_object_mut().expect("object").remove("event");
            })),
            Err(SweepEventError::MissingKind)
        ));
    }

    #[test]
    fn a_revisable_kind_must_carry_a_revision_and_a_singleton_must_not() {
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame.as_object_mut().expect("object").remove("revision");
            })),
            Err(SweepEventError::RevisionRule {
                kind: "sweep_trial",
                required: true,
                ..
            })
        ));
        for event in one_of_each_kind() {
            if event.kind().is_revisable() {
                continue;
            }
            let mut frame: Value =
                serde_json::from_str(&event.encode().expect("encodes")).expect("valid json");
            frame["revision"] = json!(1);
            assert!(matches!(
                decode_sweep_event(&serde_json::to_vec(&frame).expect("re-encodes")),
                Err(SweepEventError::RevisionRule {
                    required: false,
                    ..
                })
            ));
        }
    }

    fn event_of(kind: SweepEventKindV2) -> SweepEventV2 {
        one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == kind)
            .expect("the kind")
    }

    fn mutated(kind: SweepEventKindV2, mutate: impl FnOnce(&mut Value)) -> Vec<u8> {
        let mut frame: Value =
            serde_json::from_str(&event_of(kind).encode().expect("encodes")).expect("valid json");
        mutate(&mut frame);
        serde_json::to_vec(&frame).expect("re-encodes")
    }

    #[test]
    fn the_phase_stream_carries_lifecycle_transitions_under_temporal_rules() {
        // The phase stream is revisable within the sweep identity: it must
        // carry a revision.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame.as_object_mut().expect("object").remove("revision");
            })),
            Err(SweepEventError::RevisionRule {
                kind: "sweep_phase",
                required: true,
                ..
            })
        ));
        // A pending sweep has observed no start or finish.
        for field in ["started_at_ns", "finished_at_ns"] {
            let frame = mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["phase"] = json!("pending");
                frame
                    .as_object_mut()
                    .expect("object")
                    .remove("started_at_ns");
                frame[field] = json!(1_700_000_000_000_000_000i64);
            });
            assert!(
                matches!(
                    decode_sweep_event(&frame),
                    Err(SweepEventError::TemporalRule { .. })
                ),
                "pending cannot carry {field}"
            );
        }
        // A running sweep never carries an observed finish.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // A terminal phase may carry both stamps, but never finish < start.
        assert!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["phase"] = json!("partially_failed");
                frame["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
            }))
            .is_ok()
        );
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["phase"] = json!("succeeded");
                frame["finished_at_ns"] = json!(1i64);
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // Every phase spelling round-trips.
        for phase in [
            "pending",
            "running",
            "aggregating",
            "succeeded",
            "failed",
            "partially_failed",
            "cancelled",
            "archived",
            "unknown",
        ] {
            let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["phase"] = json!(phase);
                let object = frame.as_object_mut().expect("object");
                object.remove("started_at_ns");
                object.remove("finished_at_ns");
            }))
            .expect("a bare phase transition decodes");
            let SweepEventV2::SweepPhase(event) = &decoded else {
                panic!("a sweep_phase frame decodes as a phase");
            };
            assert_eq!(
                event.phase.is_terminal(),
                matches!(
                    phase,
                    "succeeded" | "failed" | "partially_failed" | "cancelled" | "archived"
                ),
                "{phase}"
            );
        }
        // `unknown` stays distinct from `pending` and is never terminal: a
        // re-publisher whose store rows record a start but no classifiable
        // phase reports the observed start with the unknown phase, and never
        // an observed finish.
        let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
            frame["phase"] = json!("unknown");
        }))
        .expect("an unknown phase carries an observed start");
        let SweepEventV2::SweepPhase(event) = &decoded else {
            panic!("a sweep_phase frame decodes as a phase");
        };
        assert_eq!(event.phase, SweepLifecyclePhaseV2::Unknown);
        assert!(!event.phase.is_terminal());
        assert!(event.started_at_ns.is_some());
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
                frame["phase"] = json!("unknown");
                frame["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // `archived` is the store-recorded terminal a re-publisher closes on.
        let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepPhase, |frame| {
            frame["phase"] = json!("archived");
            frame["finished_at_ns"] = json!(1_700_000_001_000_000_000i64);
        }))
        .expect("an archived phase decodes as the store-recorded terminal");
        let SweepEventV2::SweepPhase(event) = &decoded else {
            panic!("a sweep_phase frame decodes as a phase");
        };
        assert_eq!(event.phase, SweepLifecyclePhaseV2::Archived);
        assert!(event.phase.is_terminal());
        assert_eq!(event.finished_at_ns, Some(1_700_000_001_000_000_000));
    }

    #[test]
    fn the_declared_spec_and_verdict_enforce_their_bounds() {
        // A non-finite declared threshold can never be emitted.
        let SweepEventV2::SweepSpec(mut spec) = event_of(SweepEventKindV2::SweepSpec) else {
            panic!("the spec kind");
        };
        spec.sla_filters[0].threshold = f64::NAN;
        assert!(matches!(
            SweepEventV2::SweepSpec(spec).encode(),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
        // Bounds on the declared collections.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepSpec, |frame| {
                frame["objectives"] = json!(
                    (0..=super::MAX_SWEEP_OBJECTIVES)
                        .map(|index| json!({"tag": format!("m{index}"), "stat": "avg", "direction": "lower"}))
                        .collect::<Vec<_>>()
                );
            })),
            Err(SweepEventError::TooMany { .. })
        ));
        // An oversized free-text field is refused.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["stop_kind"] = json!("x".repeat(super::MAX_SWEEP_TEXT_CHARS + 1));
            })),
            Err(SweepEventError::InvalidText { .. })
        ));
        // Unknown fields are refused on every new kind.
        for kind in [
            SweepEventKindV2::SweepSpec,
            SweepEventKindV2::SweepPhase,
            SweepEventKindV2::SweepCooldownEnd,
            SweepEventKindV2::SweepVerdict,
        ] {
            assert!(
                matches!(
                    decode_sweep_event(&mutated(kind, |frame| {
                        frame["unexpected"] = json!(1);
                    })),
                    Err(SweepEventError::Malformed(_))
                ),
                "{:?} refuses an unknown field",
                kind.as_str()
            );
        }
    }

    #[test]
    fn undeclared_plan_facts_stay_absent_on_the_wire() {
        // A host that declares no ceiling, total, ordering, concurrency or
        // parameter kinds emits a started frame with those keys absent.
        let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepStarted, |frame| {
            let object = frame.as_object_mut().expect("object");
            object.remove("trial_ceiling");
            object.remove("plan_total");
            object.remove("model");
            object.remove("total_variations");
            object.remove("runs_planned");
            frame["execution"]
                .as_object_mut()
                .expect("object")
                .remove("ordering");
            frame["execution"]
                .as_object_mut()
                .expect("object")
                .remove("max_concurrent_trials");
            frame["parameters"][0]
                .as_object_mut()
                .expect("object")
                .remove("value_kind");
        }))
        .expect("an undeclared-fact started frame decodes");
        let SweepEventV2::SweepStarted(started) = &decoded else {
            panic!("a sweep_started frame decodes as started");
        };
        assert!(started.trial_ceiling.is_none());
        assert!(started.plan_total.is_none());
        assert!(started.model.is_none());
        assert!(started.execution.ordering.is_none());
        assert!(started.execution.max_concurrent_trials.is_none());
        assert!(started.parameters[0].value_kind.is_none());
        let encoded = decoded.encode().expect("re-encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        for absent in [
            "trial_ceiling",
            "plan_total",
            "model",
            "total_variations",
            "runs_planned",
        ] {
            assert!(
                frame.get(absent).is_none(),
                "{absent} stays absent: {frame}"
            );
        }
        assert!(frame["execution"].get("ordering").is_none(), "{frame}");
        assert!(
            frame["parameters"][0].get("value_kind").is_none(),
            "{frame}"
        );
    }

    #[test]
    fn a_cancellation_request_is_never_a_terminal() {
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["disposition"] = json!({"state": "cancel_requested"});
            let object = frame.as_object_mut().expect("object");
            object.remove("finished_at_ns");
            object.remove("metrics");
        }))
        .expect("a cancel request decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert!(trial.disposition.is_cancel_requested());
        assert!(!trial.disposition.is_terminal());
        // `unknown` is not terminal proof either.
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["disposition"] = json!({"state": "unknown"});
            let object = frame.as_object_mut().expect("object");
            object.remove("started_at_ns");
            object.remove("finished_at_ns");
            object.remove("metrics");
        }))
        .expect("an unknown disposition decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert!(!trial.disposition.is_terminal());
        // The explicit not-run reasons are terminals but never cancellation.
        for reason in ["skipped_by_convergence", "not_scheduled", "sweep_ended"] {
            let decoded = decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "not_run", "reason": reason});
                let object = frame.as_object_mut().expect("object");
                object.remove("started_at_ns");
                object.remove("metrics");
            }))
            .expect("a not-run disposition decodes");
            let SweepEventV2::SweepRun(trial) = &decoded else {
                panic!("a sweep_trial frame decodes as a trial");
            };
            assert!(matches!(
                trial.disposition,
                SweepRunDispositionV2::NotRun { .. }
            ));
            assert!(trial.disposition.is_terminal());
            assert!(!trial.disposition.is_cancel_requested());
        }
    }

    #[test]
    fn duplicate_terminal_observations_dedupe_by_identity_and_revision() {
        // A retry takes a NEW execution identity, so it is never a duplicate.
        let retried = mutated_trial(|frame| {
            frame["trial"]["execution_index"] = json!(1);
        });
        let original = decode_sweep_event(&trial_event().encode().expect("encodes").into_bytes())
            .expect("decodes");
        let retry = decode_sweep_event(&retried).expect("decodes");
        assert_ne!(original, retry);
        // An exact replay of one terminal observation decodes to the same fact
        // with the same identity and revision, so a reducer counts it once.
        let replay = decode_sweep_event(&trial_event().encode().expect("encodes").into_bytes())
            .expect("decodes");
        assert_eq!(original, replay);
    }

    #[test]
    fn times_inconsistent_with_the_disposition_are_refused() {
        // A pending or admitted trial never started.
        for state in ["pending", "admitted"] {
            assert!(
                matches!(
                    decode_sweep_event(&mutated_trial(|frame| {
                        frame["disposition"] = json!({"state": state});
                        let object = frame.as_object_mut().expect("object");
                        object.remove("finished_at_ns");
                        object.remove("metrics");
                    })),
                    Err(SweepEventError::TemporalRule { .. })
                ),
                "{state} cannot carry an observed start"
            );
        }
        // A cancel request never carries an observed finish.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "cancel_requested"});
                frame.as_object_mut().expect("object").remove("metrics");
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // An unknown disposition carries no times.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "unknown"});
                frame.as_object_mut().expect("object").remove("metrics");
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // A not-run trial never started.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "not_run", "reason": "sweep_ended"});
                frame.as_object_mut().expect("object").remove("metrics");
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
        // A finish never precedes its start.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["finished_at_ns"] = json!(1);
            })),
            Err(SweepEventError::TemporalRule { .. })
        ));
    }

    #[test]
    fn a_missing_summary_stays_unavailable_and_observed_metrics_need_a_terminal() {
        // A completed trial whose summary is missing reports `unavailable`,
        // never a zero-valued success.
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["metrics"] = json!({"state": "unavailable"});
        }))
        .expect("a completed trial with a missing summary decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert!(matches!(
            trial.metrics,
            Some(SweepRunMetricsV2::Unavailable {})
        ));
        // A summary that failed validation reports `erroneous`.
        assert!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["metrics"] =
                    json!({"state": "erroneous", "detail": "summary digest mismatch"});
            }))
            .is_ok()
        );
        // Observed metrics on a non-terminal or not-run trial are refused.
        for disposition in [
            json!({"state": "running"}),
            json!({"state": "not_run", "reason": "not_scheduled"}),
        ] {
            assert!(
                matches!(
                    decode_sweep_event(&mutated_trial(|frame| {
                        frame["disposition"] = disposition.clone();
                        if disposition["state"] == "not_run" {
                            frame
                                .as_object_mut()
                                .expect("object")
                                .remove("started_at_ns");
                        } else {
                            frame
                                .as_object_mut()
                                .expect("object")
                                .remove("finished_at_ns");
                        }
                    })),
                    Err(SweepEventError::MetricsRule { .. })
                ),
                "{disposition} must not carry observed metrics"
            );
        }
        // A not-run trial carries no summary state at all.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "not_run", "reason": "sweep_ended"});
                frame["metrics"] = json!({"state": "unavailable"});
                frame
                    .as_object_mut()
                    .expect("object")
                    .remove("started_at_ns");
            })),
            Err(SweepEventError::MetricsRule { .. })
        ));
    }

    #[test]
    fn a_store_read_carries_recorded_partial_metrics_on_a_non_terminal_trial() {
        // The re-publisher's path: statistics the store ALREADY recorded for
        // a trial the store still shows in flight ride the recorded
        // non-terminal disposition, labelled `recorded_partial` — recorded
        // facts, never claimed as a finalized summary.
        for disposition in [
            json!({"state": "running"}),
            json!({"state": "cancel_requested"}),
            json!({"state": "admitted"}),
            json!({"state": "pending"}),
            json!({"state": "unknown"}),
        ] {
            let decoded = decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = disposition.clone();
                frame["provenance"] = json!({"source": "index_read"});
                frame["metrics"]["source"] = json!("recorded_partial");
                // Times stay consistent with the disposition: only a
                // disposition that observed execution carries a start, and a
                // non-terminal never carries a finish.
                if !matches!(
                    disposition["state"].as_str(),
                    Some("running" | "cancel_requested")
                ) {
                    frame
                        .as_object_mut()
                        .expect("object")
                        .remove("started_at_ns");
                }
                frame
                    .as_object_mut()
                    .expect("object")
                    .remove("finished_at_ns");
            }))
            .unwrap_or_else(|error| panic!("{disposition} carries recorded partials: {error}"));
            let SweepEventV2::SweepRun(trial) = &decoded else {
                panic!("a sweep_trial frame decodes as a trial");
            };
            assert!(matches!(
                trial.metrics,
                Some(SweepRunMetricsV2::Observed {
                    source: SweepRunMetricsSourceV2::RecordedPartial,
                    ..
                })
            ));
        }
        // The host rule is intact: a host ledger, controller poll or
        // controller watch never carries a running trial's numbers.
        for provenance in [
            json!({"source": "host_ledger"}),
            json!({"source": "controller_poll", "cadence_ns": 5_000_000_000i64}),
            json!({"source": "controller_watch"}),
        ] {
            assert!(
                matches!(
                    decode_sweep_event(&mutated_trial(|frame| {
                        frame["disposition"] = json!({"state": "running"});
                        frame["provenance"] = provenance.clone();
                        frame["metrics"]["source"] = json!("recorded_partial");
                        frame
                            .as_object_mut()
                            .expect("object")
                            .remove("finished_at_ns");
                    })),
                    Err(SweepEventError::MetricsRule { .. })
                ),
                "{provenance} must not carry a running trial's metrics"
            );
        }
        // A store read cannot vouch for finality on a trial it still shows
        // in flight: `finalized_summary` on a non-terminal stays refused.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "running"});
                frame["provenance"] = json!({"source": "index_read"});
                frame
                    .as_object_mut()
                    .expect("object")
                    .remove("finished_at_ns");
            })),
            Err(SweepEventError::MetricsRule { .. })
        ));
        // A never-run trial had no execution: no provenance admits measured
        // values for it.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["disposition"] = json!({"state": "not_run", "reason": "sweep_ended"});
                frame["provenance"] = json!({"source": "index_read"});
                frame["metrics"]["source"] = json!("recorded_partial");
                frame
                    .as_object_mut()
                    .expect("object")
                    .remove("started_at_ns");
            })),
            Err(SweepEventError::MetricsRule { .. })
        ));
        // A recorded terminal's stored statistics are its finalized record:
        // `recorded_partial` never labels a terminal's metrics.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] = json!({"source": "index_read"});
                frame["metrics"]["source"] = json!("recorded_partial");
            })),
            Err(SweepEventError::MetricsRule { .. })
        ));
    }

    #[test]
    fn the_plan_total_must_not_exceed_the_trial_ceiling() {
        let started = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepStarted)
            .expect("the started kind");
        let mut frame: Value =
            serde_json::from_str(&started.encode().expect("encodes")).expect("valid json");
        frame["plan_total"] = json!({"kind": "upper_bound", "bound": 41});
        assert!(matches!(
            decode_sweep_event(&serde_json::to_vec(&frame).expect("re-encodes")),
            Err(SweepEventError::PlanTotalAboveCeiling)
        ));
    }

    #[test]
    fn terminal_counts_must_account_for_the_closed_plan() {
        let terminal = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepTerminal)
            .expect("the terminal kind");
        let frame: Value =
            serde_json::from_str(&terminal.encode().expect("encodes")).expect("valid json");
        let mutated = |mutate: &dyn Fn(&mut Value)| {
            let mut frame = frame.clone();
            mutate(&mut frame);
            serde_json::to_vec(&frame).expect("re-encodes")
        };
        // Outcome counts never exceed the closed plan.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["counts"]["completed"] = json!(10);
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        // A complete closure accounts for every planned trial.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["counts"]["not_run"] = json!(0);
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        // A completed sweep outcome cannot declare incomplete closure: loss of
        // the controller is not successful completion.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["closure"] = json!({"state": "incomplete", "reason": "controller lost"});
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        // A cancelled sweep MAY close with incomplete coverage.
        assert!(
            decode_sweep_event(&mutated(&|frame| {
                frame["outcome"] = json!("cancelled");
                frame["closure"] = json!({"state": "incomplete", "reason": "controller lost"});
                frame["counts"]["completed"] = json!(4);
            }))
            .is_ok()
        );
    }

    #[test]
    fn a_poll_source_labels_its_cadence_and_only_a_poll_carries_one() {
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] = json!({"source": "controller_poll"});
            })),
            Err(SweepEventError::ProvenanceRule { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] =
                    json!({"source": "host_ledger", "cadence_ns": 5_000_000_000i64});
            })),
            Err(SweepEventError::ProvenanceRule { .. })
        ));
        assert!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] =
                    json!({"source": "controller_watch", "resource_revision": 481_517});
            }))
            .is_ok()
        );
    }

    #[test]
    fn a_started_descriptor_name_is_held_to_the_cell_identity_rule() {
        // The descriptor's name is the same identity a cell assignment carries,
        // so the two paths must agree: an empty or control-character name is
        // refused on `sweep_started`, not only later on `sweep_cell`.
        let started = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepStarted)
            .expect("the started kind");
        let frame: Value =
            serde_json::from_str(&started.encode().expect("encodes")).expect("valid json");
        for name in ["", "bad\u{7}name"] {
            let mut mutated = frame.clone();
            mutated["parameters"] = json!([{"name": name}]);
            assert!(
                matches!(
                    decode_sweep_event(&serde_json::to_vec(&mutated).expect("re-encodes")),
                    Err(SweepEventError::InvalidIdentity {
                        what: "parameter name"
                    })
                ),
                "sweep_started must refuse the descriptor name {name:?} exactly as \
                 sweep_cell refuses the same name on an assignment"
            );
        }
    }

    /// A real `aiperf profile` summary flattens to several hundred metric
    /// values — 552 measured against the mock server — and the producer
    /// publishes the whole headline so the page's metric catalog is complete.
    /// The bound has to admit one: below it, every local sweep's headline
    /// frame is refused at encode, so every trial reads as summary-pending
    /// forever and no cell ever reaches an authoritative statistic.
    #[test]
    fn a_real_summary_headline_fits_the_metric_bound() {
        const REAL_SUMMARY_METRICS: usize = 552;
        let SweepEventV2::SweepRun(mut trial) = event_of(SweepEventKindV2::SweepRun) else {
            panic!("the trial kind is a SweepRun");
        };
        trial.metrics = Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::FinalizedSummary,
            values: (0..REAL_SUMMARY_METRICS)
                .map(|index| SweepMetricValueV2 {
                    name: format!("metric_{index}.avg"),
                    value: index as f64,
                })
                .collect(),
        });
        assert!(
            SweepEventV2::SweepRun(trial).encode().is_ok(),
            "a real summary's headline must encode; the bound is \
             {MAX_SWEEP_TRIAL_METRICS} and a real summary carries \
             {REAL_SUMMARY_METRICS}"
        );
    }

    #[test]
    fn bounded_collections_duplicates_and_non_finite_values_are_refused() {
        let cell = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepCell)
            .expect("the cell kind");
        let frame: Value =
            serde_json::from_str(&cell.encode().expect("encodes")).expect("valid json");
        // A repeated parameter name.
        let mut duplicate = frame.clone();
        duplicate["parameters"] = json!([
            {"name": "concurrency", "value": {"kind": "int", "value": 8}},
            {"name": "concurrency", "value": {"kind": "int", "value": 9}},
        ]);
        assert!(matches!(
            decode_sweep_event(&serde_json::to_vec(&duplicate).expect("re-encodes")),
            Err(SweepEventError::DuplicateName { .. })
        ));
        // More parameters than the bound.
        let mut over = frame.clone();
        over["parameters"] = json!(
            (0..=super::MAX_SWEEP_PARAMETERS)
                .map(|index| json!({"name": format!("p{index}"), "value": {"kind": "int", "value": 0}}))
                .collect::<Vec<_>>()
        );
        assert!(matches!(
            decode_sweep_event(&serde_json::to_vec(&over).expect("re-encodes")),
            Err(SweepEventError::TooMany { .. })
        ));
        // A non-finite parameter or metric can never be emitted.
        let SweepEventV2::SweepCell(mut cell) = cell else {
            panic!("the cell kind");
        };
        cell.parameters[0].value = SweepParameterValueV2::Float { value: f64::NAN };
        assert!(matches!(
            cell_value_encode(&cell),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
        let SweepEventV2::SweepRun(mut trial) = trial_event() else {
            panic!("the trial kind");
        };
        trial.metrics = Some(SweepRunMetricsV2::Observed {
            source: SweepRunMetricsSourceV2::ValidatedChildOutcome,
            values: vec![SweepMetricValueV2 {
                name: "ttft_ms".to_owned(),
                value: f64::INFINITY,
            }],
        });
        assert!(matches!(
            SweepEventV2::SweepRun(trial).encode(),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
    }

    fn cell_value_encode(cell: &SweepCellV2) -> Result<String, SweepEventError> {
        SweepEventV2::SweepCell(cell.clone()).encode()
    }

    #[test]
    fn identity_and_text_bounds_are_enforced() {
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["sweep_id"] = json!("");
            })),
            Err(SweepEventError::InvalidIdentity { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["incarnation"] = json!("bad\nname");
            })),
            Err(SweepEventError::InvalidIdentity { .. })
        ));
    }

    #[test]
    fn the_store_provenance_round_trips_and_stays_absent_for_a_host() {
        // A re-publisher declares the stores its fold merged.
        let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepStarted, |frame| {
            frame["store"] = json!("both");
        }))
        .expect("a started frame with store provenance decodes");
        let SweepEventV2::SweepStarted(started) = &decoded else {
            panic!("a sweep_started frame decodes as started");
        };
        assert_eq!(started.store, Some(SweepStoreProvenanceV2::Both));
        let encoded = decoded.encode().expect("re-encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert_eq!(frame["store"], json!("both"));
        // A host holds its own facts: absent stays absent.
        let decoded = event_of(SweepEventKindV2::SweepStarted);
        let SweepEventV2::SweepStarted(started) = &decoded else {
            panic!("the started kind");
        };
        assert!(started.store.is_none());
        let encoded = decoded.encode().expect("re-encodes");
        let frame: Value = serde_json::from_str(&encoded).expect("valid json");
        assert!(frame.get("store").is_none(), "{frame}");
        // Every spelling round-trips; a misspelling is refused.
        for spelling in ["live", "archived", "both"] {
            assert!(
                decode_sweep_event(&mutated(SweepEventKindV2::SweepStarted, |frame| {
                    frame["store"] = json!(spelling);
                }))
                .is_ok(),
                "{spelling}"
            );
        }
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepStarted, |frame| {
                frame["store"] = json!("merged");
            })),
            Err(SweepEventError::Malformed(_))
        ));
    }

    #[test]
    fn the_archived_child_identities_follow_the_family_rules() {
        // The index's own (job id, epoch) pair decodes and round-trips.
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["child"] =
                json!({"kind": "index_record", "job_id": "child-0", "epoch": "1777472025"});
        }))
        .expect("an index-record child decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert_eq!(
            trial.child,
            Some(SweepRunChildV2::IndexRecord {
                job_id: "child-0".to_owned(),
                epoch: "1777472025".to_owned(),
            })
        );
        // A childless recorded trial carries its own synthetic row identity —
        // never a minted child identity.
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["child"] = json!({"kind": "recorded", "row_id": "sweep-0000-trial-1"});
        }))
        .expect("a childless recorded trial decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert_eq!(
            trial.child,
            Some(SweepRunChildV2::Recorded {
                row_id: "sweep-0000-trial-1".to_owned(),
            })
        );
        let encoded = decoded.encode().expect("re-encodes");
        assert!(
            encoded.contains(r#""row_id":"sweep-0000-trial-1""#),
            "{encoded}"
        );
        // Identity bounds and strict decoding hold on the new variants.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["child"] = json!({"kind": "index_record", "job_id": "", "epoch": "1"});
            })),
            Err(SweepEventError::InvalidIdentity { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["child"] =
                    json!({"kind": "index_record", "job_id": "child-0", "epoch": "1", "bogus": 1});
            })),
            Err(SweepEventError::Malformed(_))
        ));
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["child"] = json!({"kind": "recorded", "row_id": ""});
            })),
            Err(SweepEventError::InvalidIdentity { .. })
        ));
    }

    #[test]
    fn an_index_read_carries_no_cadence() {
        // A request-time read of the results index is neither a poll (no
        // cadence) nor a watch nor the host's ledger.
        let decoded = decode_sweep_event(&mutated_trial(|frame| {
            frame["provenance"] = json!({"source": "index_read"});
        }))
        .expect("an index-read provenance decodes");
        let SweepEventV2::SweepRun(trial) = &decoded else {
            panic!("a sweep_trial frame decodes as a trial");
        };
        assert_eq!(trial.provenance.source, SweepObservationSourceV2::IndexRead);
        // Only a poll labels a cadence.
        assert!(matches!(
            decode_sweep_event(&mutated_trial(|frame| {
                frame["provenance"] =
                    json!({"source": "index_read", "cadence_ns": 5_000_000_000i64});
            })),
            Err(SweepEventError::ProvenanceRule { .. })
        ));
    }

    #[test]
    fn a_declared_terminal_closure_never_mints_counts() {
        let terminal = event_of(SweepEventKindV2::SweepTerminal);
        let frame: Value =
            serde_json::from_str(&terminal.encode().expect("encodes")).expect("valid json");
        let mutated = |mutate: &dyn Fn(&mut Value)| {
            let mut frame = frame.clone();
            mutate(&mut frame);
            serde_json::to_vec(&frame).expect("re-encodes")
        };
        // The re-publisher's declared-terminal closure: the store recorded
        // the terminal phase, and the fold closes on that declaration
        // without accounting for every declared trial.
        let decoded = decode_sweep_event(&mutated(&|frame| {
            frame["closure"] = json!({"state": "declared_terminal"});
            frame["counts"]["not_run"] = json!(0);
        }))
        .expect("a declared-terminal closure decodes with partial counts");
        let SweepEventV2::SweepTerminal(event) = &decoded else {
            panic!("a sweep_terminal frame decodes as a terminal");
        };
        assert_eq!(event.closure, SweepClosureV2::DeclaredTerminal {});
        // The host-side rule keeps working: a completed outcome can never
        // declare INCOMPLETE closure, and a complete closure still accounts
        // for every planned trial.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["closure"] = json!({"state": "incomplete", "reason": "controller lost"});
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["counts"]["not_run"] = json!(0);
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        // Counts still never exceed the closed plan, whatever the closure.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["closure"] = json!({"state": "declared_terminal"});
                frame["counts"]["completed"] = json!(10);
            })),
            Err(SweepEventError::CountsRule { .. })
        ));
        // Unknown fields are refused on the payload-less variant.
        assert!(matches!(
            decode_sweep_event(&mutated(&|frame| {
                frame["closure"] = json!({"state": "declared_terminal", "bogus": 1});
            })),
            Err(SweepEventError::Malformed(_))
        ));
    }

    #[test]
    fn the_full_verdict_enforces_its_bounds() {
        // A verdict carrying the full planner verdict round-trips.
        let verdict = event_of(SweepEventKindV2::SweepVerdict);
        let encoded = verdict.encode().expect("encodes");
        let decoded = decode_sweep_event(encoded.as_bytes()).expect("decodes");
        assert_eq!(decoded, verdict, "{encoded}");
        // Bounds on the recommended trials and their collections.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["best_trials"] = json!(
                    (0..=super::MAX_SWEEP_VERDICT_BEST_TRIALS)
                        .map(|index| json!({"iteration": index, "values": [], "objectives": []}))
                        .collect::<Vec<_>>()
                );
            })),
            Err(SweepEventError::TooMany { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["best_trials"][0]["objectives"] = json!([
                    {"name": "ttft_ms.p99", "value": 1.0},
                    {"name": "ttft_ms.p99", "value": 2.0},
                ]);
            })),
            Err(SweepEventError::DuplicateName { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["best_trials"][0]["values"] = json!([
                    {"name": "concurrency", "value": "8"},
                    {"name": "concurrency", "value": "16"},
                ]);
            })),
            Err(SweepEventError::DuplicateName { .. })
        ));
        // A non-finite objective or boundary edge can never be emitted.
        let SweepEventV2::SweepVerdict(mut verdict) = verdict else {
            panic!("the verdict kind");
        };
        verdict.best_trials.as_mut().expect("best trials")[0].objectives[0].value = f64::NAN;
        assert!(matches!(
            SweepEventV2::SweepVerdict(verdict.clone()).encode(),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
        let SweepEventV2::SweepVerdict(mut verdict) = event_of(SweepEventKindV2::SweepVerdict)
        else {
            panic!("the verdict kind");
        };
        verdict.boundary.as_mut().expect("boundary").feasible_max = Some(f64::INFINITY);
        assert!(matches!(
            SweepEventV2::SweepVerdict(verdict).encode(),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
        // Unknown fields are refused on the new nested structs.
        {
            let kind = SweepEventKindV2::SweepVerdict;
            assert!(matches!(
                decode_sweep_event(&mutated(kind, |frame| {
                    frame["best_trials"][0]["bogus"] = json!(1);
                })),
                Err(SweepEventError::Malformed(_))
            ));
            assert!(matches!(
                decode_sweep_event(&mutated(kind, |frame| {
                    frame["boundary"]["bogus"] = json!(1);
                })),
                Err(SweepEventError::Malformed(_))
            ));
        }
        // An oversized free-text member is refused.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["convergence_reason"] = json!("x".repeat(super::MAX_SWEEP_TEXT_CHARS + 1));
            })),
            Err(SweepEventError::InvalidText { .. })
        ));
    }

    #[test]
    fn the_host_observed_best_enforces_its_bounds_and_stays_its_own_fact() {
        // A verdict carrying the host's own observed best round-trips, beside
        // an ABSENT planner recommendation list — the host's fact never fills
        // the planner's.
        let decoded = decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
            frame["host_observed_best"] = json!({
                "values": [{"name": "concurrency", "value": "16"}],
                "objectives": [{"name": "ttft_ms.p99", "value": 170.25}],
            });
            let object = frame.as_object_mut().expect("object");
            object.remove("best_trials");
            object.remove("best_trials_truncated");
        }))
        .expect("a verdict with a host-observed best decodes");
        let SweepEventV2::SweepVerdict(verdict) = &decoded else {
            panic!("a sweep_verdict frame decodes as a verdict");
        };
        let best = verdict
            .host_observed_best
            .as_ref()
            .expect("the host-observed best");
        assert_eq!(best.values[0].name, "concurrency");
        assert_eq!(best.values[0].value, "16");
        assert_eq!(best.objectives[0].name, "ttft_ms.p99");
        assert_eq!(best.objectives[0].value, 170.25);
        assert!(verdict.best_trials.is_none());
        // Bounds, unique names, finite values and strict fields hold exactly
        // as for the planner's recommended trials.
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["host_observed_best"] = json!({
                    "values": (0..=super::MAX_SWEEP_PARAMETERS)
                        .map(|index| json!({"name": format!("p{index}"), "value": "1"}))
                        .collect::<Vec<_>>(),
                    "objectives": [],
                });
            })),
            Err(SweepEventError::TooMany { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["host_observed_best"] = json!({
                    "values": [],
                    "objectives": [
                        {"name": "ttft_ms.p99", "value": 1.0},
                        {"name": "ttft_ms.p99", "value": 2.0},
                    ],
                });
            })),
            Err(SweepEventError::DuplicateName { .. })
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["host_observed_best"] = json!({
                    "values": [],
                    "objectives": [{"name": "ttft_ms.p99", "value": f64::NAN}],
                });
            })),
            Err(SweepEventError::Malformed(_))
        ));
        assert!(matches!(
            decode_sweep_event(&mutated(SweepEventKindV2::SweepVerdict, |frame| {
                frame["host_observed_best"] = json!({
                    "values": [],
                    "objectives": [],
                    "bogus": 1,
                });
            })),
            Err(SweepEventError::Malformed(_))
        ));
        // A non-finite objective can never be emitted by a producer either.
        let SweepEventV2::SweepVerdict(mut verdict) = event_of(SweepEventKindV2::SweepVerdict)
        else {
            panic!("the verdict kind");
        };
        verdict.host_observed_best = Some(super::SweepHostObservedBestV2 {
            values: Vec::new(),
            objectives: vec![super::SweepMetricValueV2 {
                name: "ttft_ms.p99".to_owned(),
                value: f64::INFINITY,
            }],
        });
        assert!(matches!(
            SweepEventV2::SweepVerdict(verdict).encode(),
            Err(SweepEventError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn a_bounded_stream_of_frames_decodes_one_at_a_time() {
        let events = one_of_each_kind();
        let stream = events
            .iter()
            .map(|event| format!("{}\n", event.encode().expect("encodes")))
            .collect::<String>();
        let mut reader = Cursor::new(stream.into_bytes());
        let mut decoded = Vec::new();
        while let Some(frame) =
            read_bounded_sweep_frame(&mut reader, MAX_SWEEP_EVENT_FRAME_BYTES).expect("reads")
        {
            decoded.push(decode_sweep_event(&frame).expect("decodes"));
        }
        assert_eq!(decoded, events);
    }

    #[test]
    fn the_frame_bound_counts_the_terminating_lf_in_every_accessor() {
        // A payload of MAX - 1 bytes plus its LF is exactly MAX and is
        // delivered by the reader; a payload of MAX bytes plus its LF is not.
        let fits = vec![b'x'; MAX_SWEEP_EVENT_FRAME_BYTES - 1];
        let mut stream = fits.clone();
        stream.push(b'\n');
        let read = read_bounded_sweep_frame(&mut Cursor::new(stream), MAX_SWEEP_EVENT_FRAME_BYTES)
            .expect("max-size frame is readable")
            .expect("frame");
        assert_eq!(read, fits);
        assert!(!exceeds_frame_bound(
            fits.len(),
            MAX_SWEEP_EVENT_FRAME_BYTES
        ));

        let at_max = vec![b'x'; MAX_SWEEP_EVENT_FRAME_BYTES];
        assert!(matches!(
            decode_sweep_event(&at_max),
            Err(SweepEventError::Oversize { actual, .. }) if actual == MAX_SWEEP_EVENT_FRAME_BYTES + 1
        ));
        let mut stream = at_max;
        stream.push(b'\n');
        assert!(matches!(
            read_bounded_sweep_frame(&mut Cursor::new(stream), MAX_SWEEP_EVENT_FRAME_BYTES),
            Err(SweepFrameError::OverLimit { .. })
        ));
    }

    #[test]
    fn an_over_bound_frame_is_refused_before_parsing() {
        let over = vec![b'x'; MAX_SWEEP_EVENT_FRAME_BYTES + 1];
        assert!(matches!(
            decode_sweep_event(&over),
            Err(SweepEventError::Oversize { .. })
        ));
    }

    #[test]
    fn an_encoded_payload_over_the_byte_bound_is_refused_by_encode() {
        // The producer-side half of the rule the reader enforces: a payload
        // whose framed size exceeds MAX is refused at `encode`, so a producer
        // cannot write a frame its own reader would reject. `results` is the
        // one collection wide enough to reach the bound without breaking a
        // per-field limit, since every id is capped at MAX_SWEEP_ID_CHARS.
        let widest = "x".repeat(MAX_SWEEP_ID_CHARS);
        let results = (0..MAX_SWEEP_RESULT_REFERENCES)
            .map(|_| SweepResultReferenceV2 {
                child: SweepRunChildV2::Local {
                    benchmark_id: widest.clone(),
                },
                reference: widest.clone(),
            })
            .collect::<Vec<_>>();

        let mut event = one_of_each_kind()
            .into_iter()
            .find(|event| event.kind() == SweepEventKindV2::SweepTerminal)
            .expect("the terminal kind");
        let SweepEventV2::SweepTerminal(terminal) = &mut event else {
            panic!("the terminal kind was just selected by discriminator");
        };
        terminal.results = results;

        // Every field is individually admissible, so this is the byte bound
        // firing rather than a per-field rule.
        assert!(matches!(
            event.encode(),
            Err(SweepEventError::Oversize { actual, .. })
                if actual > MAX_SWEEP_EVENT_FRAME_BYTES
        ));
    }
}
