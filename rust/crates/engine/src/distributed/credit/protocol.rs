// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict controller-to-worker-group credit and lifecycle wire vocabulary.
//!
//! This is the message contract for **controller-owned routing**: the
//! controller owns one [`aiperf_workloads::routing::state::RouterState`] for the run
//! (see [`super::router`]) and pushes individual credits to worker
//! groups, which execute only what they are handed and report lifecycle and
//! terminal events back. It is the process-boundary twin of the in-process
//! adapter `aiperf_workloads::scheduling::centralized_router`, which drives the same
//! routing policy across one worker group's own threads.
//!
//! # Why this is a separate vocabulary from [`super::transport::WorkerGroupMessage`]
//!
//! [`WorkerGroupMessage`](super::transport::WorkerGroupMessage) is a
//! single-direction (worker group → controller), coarse, few-per-run channel
//! whose large variants are boxed precisely because every slot of the
//! controller's shared message channel is sized by the largest variant, and
//! whose termination rule is "count partitions." Per-credit traffic has the
//! opposite profile in all three respects: it is bidirectional, it is the hot
//! path, and it is unbounded in count. Folding credits into that enum would
//! put hot-path messages behind partition-sized channel slots, and there is no
//! controller → worker-group counterpart enum for the commands to live in at
//! all. The two vocabularies therefore stay disjoint and travel on their own
//! Velo handlers
//! ([`HANDLER_CREDIT_COMMAND`], [`HANDLER_CREDIT_EVENT`]).
//!
//! # Encoding
//!
//! Version 12 uses explicit variant tags, fixed-width little-endian scalars and
//! bounded u32 length prefixes. Decoders reject unknown versions/tags, invalid
//! optional/boolean tags, truncated lengths and trailing data. Every frame is
//! capped below Velo's eager threshold before allocation-bearing decode; strings
//! have no arbitrary tighter cap than their complete encoded byte budget.
//! [`eager`] splits variable payloads before sequence allocation and coalesces
//! already sequenced frames with all-or-nothing batch validation. Serde derives
//! describe semantic DTOs only, not this binary wire. Non-finite metric-control
//! payloads remain outside this codec; adaptive finite validation is unchanged.
//!
//! # Identity
//!
//! Router-core's event DTOs carry a [`WorkerId`], and the frame carries a
//! `worker_group_id`. That redundancy is deliberate and checked, never
//! trusted: [`WorkerGroupCreditFrame::validate`] requires the embedded
//! [`WorkerId`] to equal [`worker_group_worker_id`] of the frame's own
//! `worker_group_id`, so a worker group cannot report a credit event in
//! another group's name even if the transport's authenticated role check were
//! bypassed.
//!
//! # Delivery state
//!
//! The transport allocates per-direction, per-worker-group body sequences after
//! splitting semantic operations. Only granted peers use negotiated ingress
//! windows to require contiguous delivery and account for dequeue receipts,
//! independently of MAC replay state. The controller currently configures no
//! grants: production relies on per-sender ordered eager dispatch, without an
//! ingress window, contiguity check or dequeue receipt. This module owns strict
//! frame decoding, not admission, ordering or retirement.

mod binary;
pub mod eager;
pub mod flow;
mod scalar;

#[cfg(test)]
mod binary_tests;

use serde::{Deserialize, Serialize};

use aiperf_workloads::routing::events::{
    CreditHeartbeatEvent, CreditReturnEvent, NoRequestEvent, WorkerLossEvent,
};
use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};

use crate::distributed::credit::lease::LeaseId;

/// Fixed protocol version for every credit command and event frame.
///
/// A receiver refuses a frame whose version it does not implement rather than
/// interpreting unknown-shaped payloads, so bumping this is a deliberate,
/// reviewable wire break.
pub const CREDIT_PROTOCOL_VERSION: u16 = 12;

/// Velo handler name: controller → worker-group credit and lifecycle command.
///
/// Fire-and-forget `am_send`: a unary call would couple the controller's issuing
/// future to one worker
/// group's processing, so a single slow group would stall the whole issue
/// loop. Acknowledgement arrives out of band on [`HANDLER_CREDIT_EVENT`].
pub const HANDLER_CREDIT_COMMAND: &str = "aiperf.distributed.controller.credit_command";

/// Velo handler name: worker-group → controller credit lifecycle event.
///
/// Fire-and-forget `am_send`. Feeds the controller's credit-router loop
/// directly, never the shared [`WorkerGroupMessage`](super::transport::WorkerGroupMessage)
/// channel, so per-credit traffic cannot starve terminal partition delivery.
pub const HANDLER_CREDIT_EVENT: &str = "aiperf.distributed.worker_group.credit_event";

/// Velo handler name: worker-group → controller fixed-size receipt for a
/// command batch actually dequeued at ingress.
///
/// Carries only the 88-byte [`CreditBatchReceipt`](aiperf_core::model::distributed::credit_flow::CreditBatchReceipt)
/// under `MacPurpose::CreditCommandReceipt`; it is transport ownership
/// accounting, not a fourteenth credit event.
pub const HANDLER_CREDIT_COMMAND_RECEIPT: &str = "aiperf.distributed.worker_group.command_receipt";

/// Velo handler name: controller → worker-group fixed-size receipt for an
/// event batch actually dequeued at ingress (`MacPurpose::CreditEventReceipt`).
pub const HANDLER_CREDIT_EVENT_RECEIPT: &str = "aiperf.distributed.controller.event_receipt";

/// The stable router identity of one worker group.
///
/// The controller's [`RouterState`](aiperf_workloads::routing::state::RouterState)
/// is keyed by [`WorkerId`], and under controller-owned routing one *worker
/// group process* is one router worker. The mapping is a total, injective
/// function of the group id so it can be recomputed on both sides without
/// shipping or storing a table.
///
/// # Why the suffix is zero-padded to ten digits
///
/// `WorkerId`'s `Ord` is lexicographic over its string content, and that
/// ordering is load-bearing: `select_least_loaded`'s final tie-break is
/// "lowest `WorkerId` wins" (see [`aiperf_workloads::routing::transitions`],
/// [`aiperf_workloads::routing::registry`] for the same rationale on the two
/// thread-per-core consumers' local identities). An unpadded decimal suffix
/// breaks it as soon as group 10 exists — `"worker-group-10" <
/// "worker-group-2"` because `'1'` is less than `'2'` — silently resolving a
/// true tie to the wrong group.
///
/// This function has no `worker_group_count` to size the padding from the
/// way [`aiperf_workloads::routing::registry::WorkerRegistry::with_prefix`] does
/// for a locally-known population, so it pads to a **fixed** width of ten
/// digits instead — wide enough for the full `u32` range
/// (`u32::MAX` is 4294967295, ten digits), which makes the guarantee hold at
/// any worker-group count without needing one. Both sides of the wire
/// (`worker_group_worker_id` here, `super::router::ControllerCreditRouter::worker_group_of`'s
/// parse) must stay in step with this width; it is fixed rather than derived
/// specifically so neither side has to agree on a count to agree on the
/// format.
#[must_use]
pub fn worker_group_worker_id(worker_group_id: u32) -> WorkerId {
    WorkerId::from(format!("worker-group-{worker_group_id:010}"))
}

/// Largest credit frame either decoder will look at.
///
/// Independent of registration/authentication envelopes: the credit wire must
/// remain eager-only. Senders additionally reserve actual framing, envelope/MAC
/// and byte-expansion costs with [`eager::EagerBudget`]. Large logical Cancel or
/// adaptive reports must use semantic split helpers before framing/submission.
pub const MAX_CREDIT_FRAME_BYTES: usize = eager::CREDIT_EAGER_CEILING;

/// Largest number of per-request samples one [`AdaptiveWindowReport`] may
/// carry.
///
/// A window's sample count is `throughput * window duration`, which is bounded
/// by nothing the protocol controls: a fast endpoint under a large concurrency
/// cap can complete hundreds of thousands of requests inside one authored
/// assessment period. The producer therefore does **not** hold a whole
/// assessment period's samples and hope they fit; it closes and ships its window
/// the moment this many samples have accumulated (see
/// `aiperf_workloads::scheduling::credit_work`), so a busy group simply sends more, smaller
/// reports. The controller sums them within its own assessment period, which
/// keeps the merged statistics exact rather than sampled.
///
/// This is the logical-report count bound, not an eager encoded-size promise.
/// Samples occupy 11–31 binary bytes depending on optional fields. Full reports
/// can exceed the eager ceiling and must be split by [`eager::split_worker_group_event`]
/// without dropping samples or repeating errors/cancelled counts.
pub const MAX_ADAPTIVE_WINDOW_SAMPLES: usize = 16_384;

/// Error decoding or validating a credit frame.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CreditProtocolError {
    /// The payload has malformed binary fields, an unknown tag or trailing data.
    #[error("failed to decode credit frame: {0}")]
    Decode(String),
    /// A frame could not be encoded.
    #[error("failed to encode credit frame: {0}")]
    Encode(String),
    /// The frame declared a protocol version this build does not implement.
    #[error(
        "credit frame declared protocol version {declared}, expected {CREDIT_PROTOCOL_VERSION}"
    )]
    Version {
        /// Version the sender declared.
        declared: u16,
    },
    /// The encoded frame was larger than [`MAX_CREDIT_FRAME_BYTES`], and was
    /// refused without being decoded.
    #[error("credit frame is {bytes} bytes, over the {MAX_CREDIT_FRAME_BYTES}-byte frame limit")]
    Oversized {
        /// Length of the refused input.
        bytes: usize,
    },
    /// An embedded router identity did not match the frame's own worker group.
    #[error("credit frame from worker group {worker_group_id} carried router identity {embedded}")]
    Identity {
        /// Worker group the frame claims to originate from.
        worker_group_id: u32,
        /// Router identity found inside the payload.
        embedded: String,
    },
    /// An adaptive window report was structurally decodable but carried values
    /// the controller's assessment cannot use: too many samples, a non-finite
    /// measurement, or a window that ends before it starts.
    #[error("adaptive window report is unusable: {0}")]
    AdaptiveWindow(String),
    /// A graph directive carries an invalid worker-local target.
    #[error("invalid graph directive: {0}")]
    GraphDirective(String),
    /// A lease command or attestation is internally inconsistent.
    #[error("invalid lease control: {0}")]
    LeaseControl(String),
}

/// One controller-issued credit: identity only, never a compiled request body.
///
/// The worker group builds the request from its own dataset the way Python's
/// `Credit` does, so a continuation's body can splice the live model reply
/// that only the executing worker has seen.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreditDispatch {
    /// Zero-based phase in the executed program, not its authored origin index.
    pub execution_phase: u32,
    /// Whether this credit belongs to a profiling phase. Consumers validate this
    /// independently of the ordinal before materializing any work.
    pub profiling: bool,
    /// Complete source-resolved marker, including separator whitespace.
    pub cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Controller-assigned credit identity, unique for the run.
    pub credit: CreditId,
    /// Routing key this credit was placed under (session root or DAG child).
    pub x_correlation_id: CorrelationId,
    /// Parent routing key for a DAG child, absent for a root turn.
    pub parent_correlation_id: Option<CorrelationId>,
    /// The controller sampler's draw index for this credit's conversation.
    ///
    /// The controller owns the one sampler/routing cursor under controller-owned
    /// routing, so this identifies *which* conversation to execute; the worker
    /// group does not derive it from a residue formula of its own.
    pub conversation_index: u64,
    /// Zero-based turn within that conversation.
    pub turn_index: u32,
    /// Whether this is the conversation's final turn (the router's sticky
    /// eviction trigger).
    pub is_final_turn: bool,
    /// Whether this credit's session fans out to DAG children whose sticky
    /// binding must outlive the parent's final turn.
    pub has_forks: bool,
    /// Dense global dispatch ordinal stamped by the controller's single
    /// issuer, so merged records keep one authoritative run-wide order.
    pub dispatch_ordinal: u64,
    /// Actual zero-based credit index within the configured phase, independent
    /// of prior phases and their authored budgets.
    pub phase_credit_index: u64,
    /// Controller tick at which the credit was routed.
    pub dispatched_at: Tick,
    /// The same routing instant on the controller's wall clock, in nanoseconds
    /// since the Unix epoch, or `None` when this run has no controller UTC
    /// anchor (a virtual-clock run, or a controller that could not calibrate
    /// one).
    ///
    /// This is the cross-host clock-offset signal: the receiving worker group
    /// pairs it with its own wall-clock receipt instant to estimate the skew
    /// between the two hosts, and maps this instant into its own timeline so
    /// the exported `credit_issued_ns` names the controller's issue tick rather
    /// than the worker group's admission tick. It never feeds a scheduling or
    /// placement decision — a worker group's own clock remains the only clock
    /// it reads for those.
    ///
    /// `dispatched_at` is *not* usable for this: it is a tick on the
    /// controller's monotonic timeline, which shares no origin with any other
    /// host.
    pub dispatched_utc_ns: Option<i64>,
    /// The agentic replay node this credit names, when the controller's
    /// agentic driver issued it: one turn of one realized tree instance, never
    /// a whole trace. Absent on every scheduled, agent and graph credit.
    pub agentic:
        Option<Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity>>,
    /// The graph engine's loop lane instance this whole-trace graph credit
    /// names, when the controller drives the AgentPerf v2 graph loop (version
    /// 11). Absent on every other credit.
    pub graph_loop:
        Option<aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance>,
}

/// One completed request inside an adaptive assessment window.
///
/// The wire twin of [`aiperf_workloads::adaptive::window::RequestSample`], which is
/// what the controller reconstructs on arrival. It is a separate type rather
/// than a serde derive on that one because the adaptive crate's shape is a
/// *runtime* structure (`usize` widths, no framing discipline) and this is a
/// wire contract: the counts are fixed-width, the whole struct is
/// `deny_unknown_fields`, and every floating-point field is validated finite
/// before the controller's percentile math ever sees it.
///
/// Raw per-request samples travel rather than a pre-reduced summary because the
/// controller's step policies evaluate real distribution statistics (an SLA
/// filter on `p95` cannot be recovered from a mean), and because merging N
/// worker groups' windows must be exact concatenation, not an average of
/// averages weighted by nothing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveRequestSample {
    /// Admission through last meaningful token, in nanoseconds.
    pub request_latency_ns: i64,
    /// Time to first token in nanoseconds, when a token was observed.
    pub ttft_ns: Option<i64>,
    /// Mean inter-token latency in nanoseconds, present only when the worker
    /// group could compute a meaningful one.
    pub inter_token_latency_ns: Option<f64>,
    /// Authoritative completion-token count, when endpoint usage reported one.
    ///
    /// `u32` rather than the runtime type's `usize`: pointer-width fields have
    /// no place on a wire shared between processes that need not agree on it.
    pub output_sequence_length: Option<u32>,
}

/// One worker group's slice of an adaptive assessment window.
///
/// # Why this is bounded and periodic rather than a per-record stream
///
/// The local adaptive path does not consume records as they complete either: it
/// sleeps a whole assessment period (at least
/// [`MIN_ASSESSMENT_PERIOD_NS`](aiperf_workloads::adaptive::runtime::MIN_ASSESSMENT_PERIOD_NS),
/// one second) and then takes one tumbling-window snapshot. So the feedback a
/// controller-owned adaptive phase needs is a periodic aggregate on the same
/// cadence class as this lane's existing liveness heartbeat, not a hot path.
///
/// # Window boundaries are the producer's, and are advisory
///
/// [`Self::start_ns`]/[`Self::end_ns`] are on the *reporting worker group's*
/// clock, which is a different process's clock. They are carried for
/// observability and for ordering a report against this worker group's own
/// previous one; they are deliberately NOT what the controller measures
/// throughput against. The controller's assessment window is its own, on its own
/// clock, and a merged window takes its boundary from there — see
/// `ControllerWindowSampler` in [`super::issuer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveWindowReport {
    /// Router identity of the reporting worker group.
    pub worker: WorkerId,
    /// Zero-based executed (lowered) phase ordinal this window belongs to.
    ///
    /// The credit lane is one per worker group for the whole run while a phase's
    /// adaptive controller is per phase, so a report that arrives after its
    /// phase's boundary must be identifiable as belonging to the phase that is
    /// over rather than silently folded into the next phase's first window.
    pub phase: u32,
    /// Requests that completed successfully during the window.
    ///
    /// At most [`MAX_ADAPTIVE_WINDOW_SAMPLES`]; a longer vector is refused by
    /// [`WorkerGroupCreditFrame::validate`].
    pub successful_requests: Vec<AdaptiveRequestSample>,
    /// Failed or rejected returns during the window.
    pub errors: u32,
    /// Cancelled returns during the window.
    pub cancelled: u32,
    /// Inclusive window start on the producer's clock.
    pub start_ns: i64,
    /// Window end on the producer's clock.
    pub end_ns: i64,
}

impl AdaptiveWindowReport {
    /// Reject a report the controller cannot fold into an assessment.
    ///
    /// Enforce the logical sample-count cap for in-memory producers as well as
    /// wire decoders, finite nonnegative latencies for percentile arithmetic,
    /// and ordered window boundaries. The byte ceiling is enforced separately
    /// by binary framing and eager splitting.
    fn validate(&self) -> Result<(), CreditProtocolError> {
        if self.successful_requests.len() > MAX_ADAPTIVE_WINDOW_SAMPLES {
            return Err(CreditProtocolError::AdaptiveWindow(format!(
                "{} samples exceeds the {MAX_ADAPTIVE_WINDOW_SAMPLES}-sample per-report limit",
                self.successful_requests.len()
            )));
        }
        if self.end_ns < self.start_ns {
            return Err(CreditProtocolError::AdaptiveWindow(format!(
                "window ends at {} before it starts at {}",
                self.end_ns, self.start_ns
            )));
        }
        for sample in &self.successful_requests {
            if sample.request_latency_ns < 0 || sample.ttft_ns.is_some_and(|ttft| ttft < 0) {
                return Err(CreditProtocolError::AdaptiveWindow(
                    "a sample carried a negative latency".to_owned(),
                ));
            }
            if sample
                .inter_token_latency_ns
                .is_some_and(|itl| !itl.is_finite() || itl < 0.0)
            {
                return Err(CreditProtocolError::AdaptiveWindow(
                    "a sample carried a non-finite or negative inter-token latency".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Why the controller is retiring a worker group.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ShutdownReason {
    /// Every phase completed and the run is draining normally.
    RunComplete,
    /// The run was cancelled; in-flight credits are being reclaimed.
    Cancelled,
    /// The controller is failing the run and stopping every worker group.
    ControllerFailure,
}

/// One controller → worker-group command.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ControllerCreditCommand {
    /// Start a graph warmup directive. No credit identity or request budget is minted.
    BeginGraphPhase {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Close this phase's final graph measurement window before controller assessment ends.
    FlushGraphWindow {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Retarget this worker group's graph-node prefill pool.
    GraphPrefillTarget {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Monotonic target revision within the run.
        generation: u64,
        /// Positive worker-local slot limit, already partitioned by the controller.
        limit: u32,
    },
    /// Execute one credit. The only command that creates work.
    Credit(Box<CreditDispatch>),
    /// Every lane of the graph loop in phase `phase` passed its slice: stop
    /// issuing every in-flight trace's pending nodes and drain what is on the
    /// wire (version 11). Sent after every credit of the phase, before its
    /// boundary.
    FinishGraphLoop {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Cancel specific in-flight credits, or every credit this worker group
    /// holds when `credits` is empty — the shape
    /// [`cancel_all_credits`](aiperf_workloads::routing::transitions::cancel_all_credits)
    /// produces per worker.
    Cancel {
        /// Credits to cancel; empty means every credit on this worker group.
        credits: Vec<CreditId>,
        /// Controller tick at which cancellation was requested.
        at: Tick,
    },
    /// Liveness probe. The worker group answers with
    /// [`WorkerGroupCreditEvent::Pong`].
    Ping {
        /// Controller tick the probe was sent at, echoed back in the pong.
        at: Tick,
    },
    /// Echo of a worker group's [`WorkerGroupCreditEvent::TimePing`], returned
    /// verbatim so the worker can measure the credit lane's round-trip time
    /// entirely against its own clock.
    ///
    /// This is the baseline-RTT probe the clock-offset correction needs: the
    /// controller contributes no timestamp of its own, so the measurement is
    /// immune to the very cross-host skew it is used to estimate. It is distinct
    /// from [`Self::Ping`], which is controller-initiated liveness and measures
    /// the round trip on the controller's clock.
    ///
    /// The frames travel on the credit lane rather than a separate socket so the
    /// measured path is the one credits actually take, with its own queuing.
    TimePong {
        /// Probe sequence number, echoed from the ping.
        sequence: u64,
        /// The worker's send instant, echoed from the ping. Carried so the reply
        /// is self-describing; the worker matches on `sequence` and measures
        /// against the send instant it recorded itself.
        sent_at_ns: i64,
    },
    /// The run's issuer has finished issuing phase `phase`. The receiving
    /// worker group ends that phase's command ownership and may start the next
    /// phase, retaining the predecessor's terminal reporting until it drains.
    /// Warmup, graph payload and assessment barriers still drain synchronously.
    ///
    /// # Why a credit-lane command rather than a phaser barrier
    ///
    /// Every phase's credits precede its one boundary on the per-sender ordered
    /// command lane. Version 12 additionally carries an execution phase on each
    /// credit: a worker refuses a wrong-phase credit instead of silently
    /// attributing it to whichever workload is reading the lane. Sequencing
    /// does not certify terminal drain; the controller retains each credit's
    /// owner until its real terminal and waits at the run-wide final barrier.
    /// The phaser's profiler control gates are separate from credit ownership.
    ///
    /// # Numbering
    ///
    /// `phase` is the zero-based execution-program index, including synthesized
    /// phases such as the graph loop's primer-only warmup. It matches
    /// `CreditDispatch::execution_phase`, not an authored origin index.
    PhaseComplete {
        /// Zero-based index of the phase that just finished.
        phase: u32,
    },
    /// This phase's adaptive controller has entered `sustain`: from now on, a
    /// request that was already in flight when this command was received must
    /// not be counted in any later assessment window.
    ///
    /// # Why the cutoff is pushed down rather than applied at the controller
    ///
    /// The local path applies it with
    /// [`WindowSampler::ignore_records_started_before`](aiperf_workloads::adaptive::window::WindowSampler::ignore_records_started_before),
    /// which filters by each request's *own start timestamp*. Under
    /// controller-owned routing those timestamps exist only on the worker
    /// group's clock and never travel: an [`AdaptiveWindowReport`] carries
    /// durations, not per-request start instants. The controller therefore
    /// cannot reproduce the filter from what it receives, and approximating it
    /// (dropping a whole straddling report) would discard exactly the samples
    /// that measure the new control value. Sending the cutoff instead lets each
    /// worker group apply the unmodified, exact filter against the clock the
    /// timestamps actually belong to.
    ///
    /// Carries no instant for the same reason: a controller tick means nothing
    /// to a worker group's sampler. The receiver stamps its own clock, which is
    /// what "in flight when sustain began" means to within one lane hop —
    /// sub-millisecond against an assessment period floored at one second.
    AdaptiveSustain {
        /// Zero-based executed (lowered) phase ordinal whose controller entered sustain.
        phase: u32,
    },
    /// Stop accepting credits and drain. Terminal for this worker group's
    /// credit lane.
    Shutdown {
        /// Why the controller is retiring this worker group.
        reason: ShutdownReason,
    },
    /// Grant this worker group a bounded lease of fully-specified credits for
    /// one executed phase: the member may draw them locally under the phase's
    /// caps without per-credit round trips. The issuer's ledger transfers
    /// every named credit BEFORE this frame moves — the frame is the authority
    /// escape, never the transfer's origin. One Grant is one lease, one
    /// member, one phase's caps; a phase whose records exceed the eager budget
    /// is minted as multiple bounded leases (sequential ordinals), never one
    /// over-sized frame.
    Grant {
        /// The lease identity: reconcile epoch, planned member, per-member
        /// monotonic ordinal.
        lease: LeaseId,
        /// The executed (lowered) phase ordinal this lease belongs to. Explicit: a credit's
        /// `phase_credit_index` is only its within-phase ordinal, not a phase
        /// identity.
        phase: u32,
        /// Optional TTL in nanoseconds, stamped on the worker's LOCAL clock at
        /// receipt. Expiry stops new draws only; it never reclaims.
        expires_in_ns: Option<u64>,
        /// This member's slice of the phase's concurrency cap.
        concurrency_cap: u32,
        /// This member's slice of the phase's prefill budget.
        prefill_budget: Option<u32>,
        /// This member's retention budget in bytes, derived from the admitted
        /// contract — every retained record counts as an item and its actual
        /// bytes against it.
        max_retained_bytes: u64,
        /// The full identity/sampler/turn records. Not compiled request
        /// bodies: the worker materializes each request from its own
        /// conversation source at draw time.
        records: Vec<CreditDispatch>,
    },
    /// Fence new draws from one lease and reclaim exactly the worker's
    /// attested-undrawn credits. Drawn credits keep ownership until their
    /// terminal reports.
    Revoke {
        /// The lease being fenced: epoch, member, ordinal.
        lease: LeaseId,
        /// The executed (lowered) phase ordinal the lease belongs to (bound, not inferred).
        phase: u32,
    },
}

impl ControllerCreditCommand {
    /// Logical authority items charged to admitted capacity. Receipt identities
    /// still count frames; one Grant frame can transfer many independent credits.
    pub fn authority_items(&self) -> usize {
        match self {
            Self::Grant { records, .. } => records.len(),
            _ => 1,
        }
    }

    /// Reject a command this build cannot interpret when it is framed for
    /// `worker_group_id`. The frame-level check delegates here so a byte-budget
    /// probe can validate a borrowed command without cloning it.
    fn validate_for(&self, worker_group_id: u32) -> Result<(), CreditProtocolError> {
        if matches!(self, Self::GraphPrefillTarget { limit: 0, .. }) {
            return Err(CreditProtocolError::GraphDirective(
                "node prefill limit must be positive".into(),
            ));
        }
        match self {
            Self::Grant {
                lease,
                records,
                phase,
                concurrency_cap,
                prefill_budget,
                max_retained_bytes,
                ..
            } => {
                if lease.member != worker_group_id
                    || records.is_empty()
                    || *concurrency_cap == 0
                    || *prefill_budget == Some(0)
                    || *max_retained_bytes == 0
                    || records
                        .iter()
                        .any(|record| record.execution_phase != *phase)
                {
                    return Err(CreditProtocolError::LeaseControl(
                        "invalid grant identity or bounds".into(),
                    ));
                }
                let mut seen = std::collections::BTreeSet::new();
                if records.iter().any(|record| !seen.insert(record.credit)) {
                    return Err(CreditProtocolError::LeaseControl(
                        "duplicate grant credit".into(),
                    ));
                }
            }
            Self::Revoke { lease, .. } if lease.member != worker_group_id => {
                return Err(CreditProtocolError::LeaseControl(
                    "foreign revoke member".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

/// A controller command placed for one destination, not yet split or sequenced.
/// The transport owns wire sequence allocation after eager splitting, not the router.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoutedCreditCommand {
    /// Destination worker group chosen by the router.
    pub worker_group_id: u32,
    /// Semantic command; large payloads are split at the submission boundary.
    pub command: ControllerCreditCommand,
}

impl RoutedCreditCommand {
    /// Address one semantic command without consuming a wire sequence.
    #[must_use]
    pub fn new(worker_group_id: u32, command: ControllerCreditCommand) -> Self {
        Self {
            worker_group_id,
            command,
        }
    }
}

/// A framed controller → worker-group command.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControllerCreditFrame {
    /// Must equal [`CREDIT_PROTOCOL_VERSION`]; checked before the body is used.
    pub protocol_version: u16,
    /// Destination worker group.
    pub worker_group_id: u32,
    /// Per-destination monotonic command sequence.
    pub sequence: u64,
    /// The command itself.
    pub command: ControllerCreditCommand,
}

impl ControllerCreditFrame {
    /// Frame one command for one destination at one sequence.
    #[must_use]
    pub fn new(worker_group_id: u32, sequence: u64, command: ControllerCreditCommand) -> Self {
        Self {
            protocol_version: CREDIT_PROTOCOL_VERSION,
            worker_group_id,
            sequence,
            command,
        }
    }

    /// Reject a frame this build cannot interpret.
    pub fn validate(&self) -> Result<(), CreditProtocolError> {
        if self.protocol_version != CREDIT_PROTOCOL_VERSION {
            return Err(CreditProtocolError::Version {
                declared: self.protocol_version,
            });
        }
        self.command.validate_for(self.worker_group_id)
    }

    /// Validate and encode one eager binary frame. Use semantic splitting before
    /// assigning sequences when a logical payload cannot fit the eager budget.
    pub fn encode(&self) -> Result<Vec<u8>, CreditProtocolError> {
        self.validate()?;
        binary::encode_controller(self)
    }
}

/// An idle local-slot hint with explicit phase ownership.
///
/// The core router still consumes its group-level event. Credit transport owns
/// validation against the negotiated slot range and pending-hint lifecycle;
/// no table may be allocated from an incoming slot index or declared width.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotNoRequestEvent {
    /// Zero-based executed (lowered) phase ordinal that owns this idle hint.
    pub phase: u32,
    /// Zero-based local execution slot, within this member's negotiated range.
    pub slot: u32,
    /// Existing group-level router event, projected after ingress validation.
    pub event: NoRequestEvent,
}

/// One worker-group → controller lifecycle or credit event.
///
/// Every variant that concerns a specific credit reuses the DTO
/// `aiperf-routing` already owns, so the wire and the router state machine
/// cannot drift apart.
///
/// Not [`Eq`]: [`Self::AdaptiveWindow`] carries floating-point measurements, and
/// a total-equality bound over them would be a lie about what comparing two of
/// these means.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WorkerGroupCreditEvent {
    /// The graph phase's control lane is initialized; also its directive liveness signal.
    GraphPhaseReady {
        /// Reporting router identity.
        worker: WorkerId,
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Worker-group liveness tick.
        at: Tick,
    },
    /// Final graph samples preceded this acknowledgement on the worker's event lane.
    GraphWindowFlushed {
        /// Reporting router identity.
        worker: WorkerId,
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Worker-group liveness tick.
        at: Tick,
    },
    /// The graph placement applied this target before admitting further work.
    GraphPrefillApplied {
        /// Reporting router identity.
        worker: WorkerId,
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Target revision acknowledged by the placement.
        generation: u64,
        /// Actual worker-local slot limit.
        limit: u32,
        /// Worker-group liveness tick.
        at: Tick,
    },
    /// A graph warmup finished finalizing its records and frontier, without settling credits.
    GraphWarmupCompleted {
        /// Reporting router identity.
        worker: WorkerId,
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// False aborts the run before profiling can consume an incomplete frontier.
        successful: bool,
        /// Worker-group liveness tick.
        at: Tick,
    },
    /// A node recorded past loop lane `lane`'s slice returned on this worker
    /// group (version 11); the controller retires the lane.
    GraphLoopSlicePassed {
        /// Reporting router identity.
        worker: WorkerId,
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// The loop lane that passed its slice.
        lane: u32,
        /// Worker-group tick.
        at: Tick,
    },
    /// The worker group's credit lane is up. Sent once, before any
    /// [`Self::Dispatchable`]; the controller registers it with the router
    /// here but does not yet route to it.
    Connected {
        /// Router identity of the reporting worker group.
        worker: WorkerId,
        /// Local worker threads this group will execute credits on. Reported
        /// for observability; placement is per worker *group* on this wire,
        /// and the group's own in-process adapter places across its threads.
        worker_slots: u32,
        /// Worker-group tick at which the lane came up.
        at: Tick,
    },
    /// The worker group entered or left the dispatchable set. Leaving
    /// (`dispatchable: false`) is a drain, not a loss: the group keeps its
    /// in-flight credits and its sticky bindings, it is only excluded from
    /// new placement.
    Dispatchable {
        /// Router identity of the reporting worker group.
        worker: WorkerId,
        /// Whether the group may now receive new credits.
        dispatchable: bool,
        /// Worker-group tick at which the transition occurred.
        at: Tick,
    },
    /// Answer to [`ControllerCreditCommand::Ping`].
    Pong {
        /// Router identity of the reporting worker group.
        worker: WorkerId,
        /// The tick echoed from the ping, so the controller can measure the
        /// round trip against its own clock without trusting the worker's.
        ping_at: Tick,
        /// Worker-group tick at which the pong was produced.
        at: Tick,
    },
    /// The worker group refused a controller-routed agentic replay node it
    /// could not rebuild exactly (different body content, phase or authored
    /// facts). The controller fails the run with `reason` as its cause.
    NodeRefused {
        /// Router identity of the reporting worker group.
        worker: WorkerId,
        /// The refused credit.
        credit: CreditId,
        /// The worker group's refusal cause, bounded on the wire.
        reason: String,
        /// Worker-group tick.
        at: Tick,
    },
    /// Worker-initiated round-trip probe, answered by
    /// [`ControllerCreditCommand::TimePong`].
    ///
    /// Sent by the worker group so it can measure the credit lane's round-trip
    /// time and halve it into the one-way transit estimate the clock-offset
    /// correction subtracts. The controller echoes both fields verbatim and
    /// contributes no clock of its own, so the measurement is immune to the
    /// cross-host skew it feeds.
    TimePing {
        /// Router identity of the reporting worker group.
        worker: WorkerId,
        /// Probe sequence number, monotonic across the probe's whole lifetime so
        /// a stale reply to a timed-out probe can never match a later one.
        sequence: u64,
        /// The worker group's own clock when the ping was sent. Echoed back so
        /// the reply is self-describing; the worker measures against the instant
        /// it recorded itself.
        sent_at_ns: i64,
    },
    /// In-flight liveness for one credit. Does not settle it.
    Heartbeat(CreditHeartbeatEvent),
    /// The credit's first response token arrived. A liveness signal with the
    /// same settlement semantics as [`Self::Heartbeat`] (none) and a distinct
    /// meaning the controller records separately.
    FirstToken(CreditHeartbeatEvent),
    /// The credit reached a terminal state. The only event that settles it.
    Return(CreditReturnEvent),
    /// The worker group asked for work and had none, and wants the next unit
    /// without a full re-scan.
    NoRequest(SlotNoRequestEvent),
    /// A worker group observed the loss of one of its own local execution
    /// slots and is surfacing it. The controller reclaims everything the
    /// *group* owned only when the group itself is lost; this event is the
    /// group's own report, and the controller decides what it implies.
    WorkerLost(WorkerLossEvent),
    /// One bounded slice of this worker group's adaptive assessment window.
    ///
    /// Boxed for the reason the module header gives for
    /// [`ControllerCreditCommand::Credit`]: this is by far the largest variant
    /// on either enum, and every other one is a handful of words. Leaving it
    /// inline would size every credit-lane event by it.
    ///
    /// Unlike every other variant here, this one does not reuse an
    /// `aiperf-routing` DTO: it concerns no specific credit and the router
    /// state machine has no notion of it at all. It is folded by the issuer's
    /// adaptive controller, not by [`super::router`].
    AdaptiveWindow(Box<AdaptiveWindowReport>),
    /// The worker's exact undrawn set for one fenced lease — the only reclaim
    /// authority the issuer's ledger accepts. Drawn credits are NOT listed:
    /// they keep ownership until their terminal reports.
    RevokeAttestation {
        /// Reporting router identity.
        worker: WorkerId,
        /// The fenced lease: epoch, member, ordinal.
        lease: LeaseId,
        /// The executed (lowered) phase ordinal the lease belongs to (bound, not inferred).
        phase: u32,
        /// The credits the worker never started, in lease order.
        undrawn: Vec<CreditId>,
        /// Worker-group liveness tick.
        at: Tick,
    },
}

impl WorkerGroupCreditEvent {
    /// Fixed diagnostic label that never formats the event's payload.
    pub(crate) fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Connected { .. } => "connected",
            Self::Dispatchable { .. } => "dispatchable",
            Self::GraphPhaseReady { .. } => "graph_phase_ready",
            Self::GraphWindowFlushed { .. } => "graph_window_flushed",
            Self::GraphPrefillApplied { .. } => "graph_prefill_applied",
            Self::GraphWarmupCompleted { .. } => "graph_warmup_completed",
            Self::Pong { .. } => "pong",
            Self::TimePing { .. } => "time_ping",
            Self::NodeRefused { .. } => "node_refused",
            Self::GraphLoopSlicePassed { .. } => "graph_loop_slice_passed",
            Self::Heartbeat(_) => "heartbeat",
            Self::FirstToken(_) => "first_token",
            Self::Return(_) => "return",
            Self::NoRequest(_) => "no_request",
            Self::WorkerLost(_) => "worker_lost",
            Self::AdaptiveWindow(_) => "adaptive_window",
            Self::RevokeAttestation { .. } => "revoke_attestation",
        }
    }

    /// The router identity this event speaks for.
    #[must_use]
    pub fn worker(&self) -> &WorkerId {
        match self {
            Self::Connected { worker, .. }
            | Self::GraphWarmupCompleted { worker, .. }
            | Self::GraphPhaseReady { worker, .. }
            | Self::GraphPrefillApplied { worker, .. }
            | Self::GraphWindowFlushed { worker, .. }
            | Self::Dispatchable { worker, .. }
            | Self::Pong { worker, .. }
            | Self::TimePing { worker, .. }
            | Self::NodeRefused { worker, .. }
            | Self::GraphLoopSlicePassed { worker, .. } => worker,
            Self::Heartbeat(event) | Self::FirstToken(event) => &event.worker,
            Self::Return(event) => &event.worker,
            Self::NoRequest(event) => &event.event.worker,
            Self::WorkerLost(event) => &event.worker,
            Self::AdaptiveWindow(report) => &report.worker,
            Self::RevokeAttestation { worker, .. } => worker,
        }
    }

    /// Reject an event this build cannot interpret when it is framed for
    /// `worker_group_id`, including one whose embedded router identity does not
    /// belong to that group. The frame-level check delegates here so a
    /// byte-budget probe can validate a borrowed event without cloning it.
    pub(crate) fn validate_for(&self, worker_group_id: u32) -> Result<(), CreditProtocolError> {
        let expected = worker_group_worker_id(worker_group_id);
        let embedded = self.worker();
        if *embedded != expected {
            return Err(CreditProtocolError::Identity {
                worker_group_id,
                embedded: embedded.to_string(),
            });
        }
        // The only variant carrying unbounded, arithmetic-bearing payload, so
        // the only one with a body check beyond its own type.
        if let Self::AdaptiveWindow(report) = self {
            report.validate()?;
        }
        if let Self::RevokeAttestation { lease, undrawn, .. } = self {
            let unique = undrawn
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>();
            if lease.member != worker_group_id || unique.len() != undrawn.len() {
                return Err(CreditProtocolError::LeaseControl(
                    "foreign or duplicate revoke proof".into(),
                ));
            }
        }
        Ok(())
    }
}

/// A framed worker-group → controller event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerGroupCreditFrame {
    /// Must equal [`CREDIT_PROTOCOL_VERSION`]; checked before the body is used.
    pub protocol_version: u16,
    /// Reporting worker group.
    pub worker_group_id: u32,
    /// Per-source monotonic event sequence.
    pub sequence: u64,
    /// The event itself.
    pub event: WorkerGroupCreditEvent,
}

impl WorkerGroupCreditFrame {
    /// Frame one event from one worker group at one sequence.
    #[must_use]
    pub fn new(worker_group_id: u32, sequence: u64, event: WorkerGroupCreditEvent) -> Self {
        Self {
            protocol_version: CREDIT_PROTOCOL_VERSION,
            worker_group_id,
            sequence,
            event,
        }
    }

    /// Reject a frame this build cannot interpret, or one whose embedded
    /// router identity does not belong to the worker group that sent it.
    pub fn validate(&self) -> Result<(), CreditProtocolError> {
        if self.protocol_version != CREDIT_PROTOCOL_VERSION {
            return Err(CreditProtocolError::Version {
                declared: self.protocol_version,
            });
        }
        self.event.validate_for(self.worker_group_id)
    }

    /// Validate and encode one eager binary frame. Large adaptive windows must
    /// be split before assigning event sequences; no samples are subsampled.
    pub fn encode(&self) -> Result<Vec<u8>, CreditProtocolError> {
        self.validate()?;
        binary::encode_worker(self)
    }
}

/// Decode and validate one controller → worker-group frame.
///
/// Size first, then decode, then validate — the same order every other
/// admission-authenticated payload in this crate uses, so an oversized frame
/// costs a length compare rather than an allocation-bearing decode.
pub fn decode_controller_frame(bytes: &[u8]) -> Result<ControllerCreditFrame, CreditProtocolError> {
    binary::decode_controller(bytes)
}

/// Decode and validate one worker-group → controller frame.
///
/// Size-bounded before decode, exactly like [`decode_controller_frame`].
pub fn decode_worker_group_frame(
    bytes: &[u8],
) -> Result<WorkerGroupCreditFrame, CreditProtocolError> {
    binary::decode_worker(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_workloads::routing::events::CreditReturnKind;

    fn dispatch() -> ControllerCreditCommand {
        ControllerCreditCommand::Credit(Box::new(CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(7),
            x_correlation_id: CorrelationId::from("session-a"),
            parent_correlation_id: None,
            conversation_index: 12,
            turn_index: 1,
            is_final_turn: false,
            has_forks: false,
            dispatch_ordinal: 41,
            phase_credit_index: 3,
            dispatched_at: Tick(1_000),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        }))
    }

    pub(super) fn commands() -> Vec<ControllerCreditCommand> {
        vec![
            dispatch(),
            ControllerCreditCommand::Cancel {
                credits: vec![CreditId(1), CreditId(2)],
                at: Tick(5),
            },
            ControllerCreditCommand::Cancel {
                credits: Vec::new(),
                at: Tick(6),
            },
            ControllerCreditCommand::Ping { at: Tick(7) },
            ControllerCreditCommand::TimePong {
                sequence: 4,
                sent_at_ns: 1_234_567,
            },
            ControllerCreditCommand::TimePong {
                sequence: 0,
                sent_at_ns: -1,
            },
            ControllerCreditCommand::AdaptiveSustain { phase: 0 },
            ControllerCreditCommand::AdaptiveSustain { phase: 4 },
            ControllerCreditCommand::BeginGraphPhase { phase: 0 },
            ControllerCreditCommand::GraphPrefillTarget {
                phase: 1,
                generation: 2,
                limit: 3,
            },
            ControllerCreditCommand::FlushGraphWindow { phase: 1 },
            ControllerCreditCommand::PhaseComplete { phase: 0 },
            ControllerCreditCommand::PhaseComplete { phase: 9 },
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::RunComplete,
            },
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::Cancelled,
            },
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::ControllerFailure,
            },
            ControllerCreditCommand::Grant {
                lease: crate::distributed::credit::lease::LeaseId {
                    epoch: 1,
                    member: 3,
                    ordinal: 7,
                },
                phase: 2,
                expires_in_ns: Some(1_000_000_000),
                concurrency_cap: 8,
                prefill_budget: Some(4),
                max_retained_bytes: 1 << 20,
                records: vec![
                    crate::distributed::credit::protocol::CreditDispatch {
                        execution_phase: 2,
                        profiling: true,
                        cache_bust: None,
                        credit: CreditId(10),
                        x_correlation_id: CorrelationId::from("session-0"),
                        parent_correlation_id: None,
                        conversation_index: 0,
                        turn_index: 0,
                        is_final_turn: true,
                        has_forks: false,
                        dispatch_ordinal: 0,
                        phase_credit_index: 0,
                        dispatched_at: Tick(100),
                        dispatched_utc_ns: None,
                        agentic: None,
                        graph_loop: None,
                    },
                    crate::distributed::credit::protocol::CreditDispatch {
                        execution_phase: 2,
                        profiling: true,
                        cache_bust: None,
                        credit: CreditId(11),
                        x_correlation_id: CorrelationId::from("session-1"),
                        parent_correlation_id: Some(CorrelationId::from("session-0")),
                        conversation_index: 1,
                        turn_index: 1,
                        is_final_turn: false,
                        has_forks: true,
                        dispatch_ordinal: 1,
                        phase_credit_index: 1,
                        dispatched_at: Tick(101),
                        dispatched_utc_ns: None,
                        agentic: None,
                        graph_loop: None,
                    },
                ],
            },
            ControllerCreditCommand::Revoke {
                lease: crate::distributed::credit::lease::LeaseId {
                    epoch: 1,
                    member: 3,
                    ordinal: 7,
                },
                phase: 2,
            },
        ]
    }

    #[test]
    fn controller_command_frames_round_trip_every_variant() {
        for (sequence, command) in commands().into_iter().enumerate() {
            let frame = ControllerCreditFrame::new(3, sequence as u64, command);
            let bytes = frame.encode().expect("encodes");
            let decoded = decode_controller_frame(&bytes).expect("decodes");
            assert_eq!(decoded, frame);
        }
    }

    #[test]
    fn controller_credit_v12_accepts_and_v11_rejects_with_both_versions_named() {
        let mut frame =
            ControllerCreditFrame::new(0, 0, ControllerCreditCommand::BeginGraphPhase { phase: 0 });
        assert_eq!(frame.protocol_version, 12);
        assert_eq!(
            decode_controller_frame(&frame.encode().unwrap()).unwrap(),
            frame
        );
        // The previous (v11) peer is refused before its body is interpreted.
        frame.protocol_version = 11;
        let error =
            decode_controller_frame(&binary::encode_controller(&frame).unwrap()).unwrap_err();
        assert!(matches!(
            error,
            CreditProtocolError::Version { declared: 11 }
        ));
        assert!(error.to_string().contains("version 11, expected 12"));
    }

    #[test]
    fn worker_credit_v12_accepts_and_v11_rejects_before_graph_readiness() {
        let mut frame = WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 2,
                at: Tick(0),
            },
        );
        assert_eq!(frame.protocol_version, 12);
        assert_eq!(
            decode_worker_group_frame(&frame.encode().unwrap()).unwrap(),
            frame
        );
        frame.protocol_version = 11;
        let error = decode_worker_group_frame(&binary::encode_worker(&frame).unwrap()).unwrap_err();
        assert!(matches!(
            error,
            CreditProtocolError::Version { declared: 11 }
        ));
        assert!(error.to_string().contains("version 11, expected 12"));
    }

    #[test]
    fn graph_node_target_zero_is_rejected_at_the_wire_boundary() {
        let frame = ControllerCreditFrame::new(
            0,
            0,
            ControllerCreditCommand::GraphPrefillTarget {
                phase: 0,
                generation: 1,
                limit: 0,
            },
        );
        assert!(matches!(
            decode_controller_frame(&binary::encode_controller(&frame).unwrap()),
            Err(CreditProtocolError::GraphDirective(_))
        ));
    }

    pub(super) fn events() -> Vec<WorkerGroupCreditEvent> {
        let worker = worker_group_worker_id(2);
        vec![
            WorkerGroupCreditEvent::GraphPhaseReady {
                worker: worker.clone(),
                phase: 0,
                at: Tick(1),
            },
            WorkerGroupCreditEvent::GraphWarmupCompleted {
                worker: worker.clone(),
                phase: 0,
                successful: true,
                at: Tick(2),
            },
            WorkerGroupCreditEvent::GraphPrefillApplied {
                worker: worker.clone(),
                phase: 1,
                generation: 2,
                limit: 3,
                at: Tick(3),
            },
            WorkerGroupCreditEvent::GraphWindowFlushed {
                worker: worker.clone(),
                phase: 1,
                at: Tick(4),
            },
            WorkerGroupCreditEvent::Connected {
                worker: worker.clone(),
                worker_slots: 8,
                at: Tick(1),
            },
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker.clone(),
                dispatchable: true,
                at: Tick(2),
            },
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker.clone(),
                dispatchable: false,
                at: Tick(3),
            },
            WorkerGroupCreditEvent::Pong {
                worker: worker.clone(),
                ping_at: Tick(4),
                at: Tick(5),
            },
            WorkerGroupCreditEvent::TimePing {
                worker: worker.clone(),
                sequence: 9,
                sent_at_ns: 1_234_567,
            },
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker.clone(),
                credit: CreditId(9),
                at: Tick(6),
            }),
            WorkerGroupCreditEvent::FirstToken(CreditHeartbeatEvent {
                worker: worker.clone(),
                credit: CreditId(9),
                at: Tick(7),
            }),
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker.clone(),
                credit: CreditId(9),
                kind: CreditReturnKind::Normal,
                at: Tick(8),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
            WorkerGroupCreditEvent::NoRequest(SlotNoRequestEvent {
                phase: 1,
                slot: 3,
                event: NoRequestEvent {
                    worker: worker.clone(),
                    at: Tick(9),
                },
            }),
            WorkerGroupCreditEvent::WorkerLost(WorkerLossEvent {
                worker: worker.clone(),
                at: Tick(10),
            }),
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
                worker: worker.clone(),
                phase: 1,
                successful_requests: vec![
                    AdaptiveRequestSample {
                        request_latency_ns: 1_000,
                        ttft_ns: Some(400),
                        inter_token_latency_ns: Some(12.5),
                        output_sequence_length: Some(64),
                    },
                    // Every optional field absent: the absent/present split has
                    // to survive the wire, because a `None` OSL silently
                    // becoming `Some(0)` would change both goodput and ITL.
                    AdaptiveRequestSample {
                        request_latency_ns: 2_000,
                        ttft_ns: None,
                        inter_token_latency_ns: None,
                        output_sequence_length: None,
                    },
                ],
                errors: 2,
                cancelled: 1,
                start_ns: 5_000,
                end_ns: 1_005_000,
            })),
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
                worker: worker.clone(),
                phase: 0,
                successful_requests: Vec::new(),
                errors: 0,
                cancelled: 0,
                start_ns: 0,
                end_ns: 0,
            })),
            WorkerGroupCreditEvent::RevokeAttestation {
                worker,
                lease: crate::distributed::credit::lease::LeaseId {
                    epoch: 1,
                    member: 2,
                    ordinal: 7,
                },
                phase: 2,
                undrawn: vec![CreditId(10), CreditId(11)],
                at: Tick(11),
            },
        ]
    }

    #[test]
    fn worker_group_event_frames_round_trip_every_variant() {
        for (sequence, event) in events().into_iter().enumerate() {
            let frame = WorkerGroupCreditFrame::new(2, sequence as u64, event);
            let bytes = frame.encode().expect("encodes");
            let decoded = decode_worker_group_frame(&bytes).expect("decodes");
            assert_eq!(decoded, frame);
        }
    }

    #[test]
    fn every_credit_return_kind_survives_the_wire() {
        for kind in [
            CreditReturnKind::Normal,
            CreditReturnKind::Failed,
            CreditReturnKind::Cancelled,
            CreditReturnKind::Duplicate,
            CreditReturnKind::WorkerLoss,
        ] {
            let frame = WorkerGroupCreditFrame::new(
                0,
                1,
                WorkerGroupCreditEvent::Return(CreditReturnEvent {
                    worker: worker_group_worker_id(0),
                    credit: CreditId(3),
                    kind,
                    at: Tick(1),
                    context_overflow: false,
                    completion_error:
                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                }),
            );
            let bytes = frame.encode().expect("encodes");
            assert_eq!(decode_worker_group_frame(&bytes).expect("decodes"), frame);
        }
    }

    #[test]
    fn trailing_data_is_refused_rather_than_ignored() {
        let mut bytes = ControllerCreditFrame::new(0, 0, dispatch())
            .encode()
            .unwrap();
        bytes.push(1);
        assert!(matches!(
            decode_controller_frame(&bytes),
            Err(CreditProtocolError::Decode(_))
        ));
    }

    #[test]
    fn a_future_protocol_version_is_refused_before_the_body_is_used() {
        let mut frame = ControllerCreditFrame::new(0, 0, dispatch());
        frame.protocol_version = CREDIT_PROTOCOL_VERSION + 1;
        let bytes = binary::encode_controller(&frame).expect("encodes");
        assert_eq!(
            decode_controller_frame(&bytes),
            Err(CreditProtocolError::Version {
                declared: CREDIT_PROTOCOL_VERSION + 1
            })
        );
    }

    #[test]
    fn a_worker_group_cannot_report_an_event_in_another_groups_name() {
        let frame = WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                // Group 1's frame carrying group 4's router identity.
                worker: worker_group_worker_id(4),
                credit: CreditId(1),
                kind: CreditReturnKind::Normal,
                at: Tick(1),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
        );
        let bytes = binary::encode_worker(&frame).expect("encodes");
        assert_eq!(
            decode_worker_group_frame(&bytes),
            Err(CreditProtocolError::Identity {
                worker_group_id: 1,
                embedded: "worker-group-0000000004".to_owned(),
            })
        );
    }

    /// Neither decoder is reachable only through the authenticated transport
    /// gate: a direct caller and the bare in-process loopback both land here
    /// with no admission step in front of them, so the bound is enforced here
    /// too rather than assumed upstream.
    #[test]
    fn an_oversized_frame_is_refused_before_it_is_decoded() {
        let oversized = vec![0_u8; MAX_CREDIT_FRAME_BYTES + 1];
        assert_eq!(
            decode_controller_frame(&oversized),
            Err(CreditProtocolError::Oversized {
                bytes: MAX_CREDIT_FRAME_BYTES + 1
            })
        );
        assert_eq!(
            decode_worker_group_frame(&oversized),
            Err(CreditProtocolError::Oversized {
                bytes: MAX_CREDIT_FRAME_BYTES + 1
            })
        );
    }

    /// The bound rejects only what is over it: a real frame is far below the
    /// ceiling and must still decode.
    #[test]
    fn an_ordinary_frame_is_nowhere_near_the_bound() {
        let frame = ControllerCreditFrame::new(0, 0, dispatch());
        let bytes = frame.encode().expect("encodes");
        assert!(bytes.len() < MAX_CREDIT_FRAME_BYTES / 1024);
        assert_eq!(decode_controller_frame(&bytes).expect("decodes"), frame);
    }

    fn window_frame(report: AdaptiveWindowReport) -> Vec<u8> {
        binary::encode_worker(&WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report)),
        ))
        .expect("test report fits the wire ceiling")
    }

    fn empty_window() -> AdaptiveWindowReport {
        AdaptiveWindowReport {
            worker: worker_group_worker_id(0),
            phase: 0,
            successful_requests: Vec::new(),
            errors: 0,
            cancelled: 0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        }
    }

    fn sample() -> AdaptiveRequestSample {
        AdaptiveRequestSample {
            request_latency_ns: 10,
            ttft_ns: Some(5),
            inter_token_latency_ns: Some(1.0),
            output_sequence_length: Some(2),
        }
    }

    /// The sample cap is the only thing standing between a hostile producer and
    /// an unbounded allocation on the controller's single issue loop, so it is
    /// enforced on the decode path rather than trusted to the producer that
    /// also honours it.
    #[test]
    fn a_window_report_over_the_sample_cap_is_refused() {
        let mut report = empty_window();
        report.successful_requests = vec![sample(); MAX_ADAPTIVE_WINDOW_SAMPLES + 1];
        assert!(matches!(
            report.validate(),
            Err(CreditProtocolError::AdaptiveWindow(_))
        ));
    }

    /// The logical cap remains legal, but its bytes now require eager chunks.
    #[test]
    fn a_full_window_report_splits_into_bounded_lossless_frames() {
        let mut report = empty_window();
        report.successful_requests = vec![sample(); MAX_ADAPTIVE_WINDOW_SAMPLES];
        let event = WorkerGroupCreditEvent::AdaptiveWindow(Box::new(report));
        let budget = eager::EagerBudget::new(128, 32, 1).unwrap();
        let chunks = eager::split_worker_group_event(&event, budget).unwrap();
        assert!(chunks.len() > 1);
        let mut count = 0;
        for (sequence, event) in chunks.into_iter().enumerate() {
            let frame = WorkerGroupCreditFrame::new(0, sequence as u64, event);
            let bytes = frame.encode().unwrap();
            assert!(bytes.len() < budget.payload_limit());
            let decoded = decode_worker_group_frame(&bytes).unwrap();
            let WorkerGroupCreditEvent::AdaptiveWindow(report) = decoded.event else {
                panic!("expected adaptive window");
            };
            count += report.successful_requests.len();
        }
        assert_eq!(count, MAX_ADAPTIVE_WINDOW_SAMPLES);
    }

    /// Raw IEEE-754 scalars can represent NaN and +/-inf, but adaptive samples
    /// must reject them before controller percentile arithmetic.
    #[test]
    fn a_non_finite_or_negative_measurement_is_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut report = empty_window();
            report.successful_requests = vec![AdaptiveRequestSample {
                inter_token_latency_ns: Some(bad),
                ..sample()
            }];
            assert!(
                matches!(
                    decode_worker_group_frame(&window_frame(report)),
                    Err(CreditProtocolError::AdaptiveWindow(_))
                ),
                "an inter-token latency of {bad} was accepted"
            );
        }
        let mut report = empty_window();
        report.successful_requests = vec![AdaptiveRequestSample {
            request_latency_ns: -1,
            ..sample()
        }];
        assert!(matches!(
            decode_worker_group_frame(&window_frame(report)),
            Err(CreditProtocolError::AdaptiveWindow(_))
        ));
    }

    #[test]
    fn an_inverted_window_is_refused() {
        let mut report = empty_window();
        report.start_ns = 10;
        report.end_ns = 9;
        assert!(matches!(
            decode_worker_group_frame(&window_frame(report)),
            Err(CreditProtocolError::AdaptiveWindow(_))
        ));
    }

    /// The identity check runs on this variant too: an adaptive window is the
    /// one event that steers another worker group's load, so a group forging
    /// one in a peer's name would be the most consequential spoof on this lane.
    #[test]
    fn a_window_report_cannot_be_filed_in_another_groups_name() {
        let frame = WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::AdaptiveWindow(Box::new(empty_window())),
        );
        let bytes = binary::encode_worker(&frame).expect("encodes");
        assert_eq!(
            decode_worker_group_frame(&bytes),
            Err(CreditProtocolError::Identity {
                worker_group_id: 1,
                embedded: "worker-group-0000000000".to_owned(),
            })
        );
    }

    #[test]
    fn worker_group_router_identity_is_injective_and_recomputable() {
        assert_eq!(
            worker_group_worker_id(0).as_str(),
            "worker-group-0000000000"
        );
        assert_eq!(
            worker_group_worker_id(17).as_str(),
            "worker-group-0000000017"
        );
        assert_ne!(worker_group_worker_id(1), worker_group_worker_id(11));
        // The whole point of the fixed-width pad: numeric order and
        // lexicographic WorkerId order agree past the first unpadded
        // divergence point (10), unlike the unpadded format.
        assert!(worker_group_worker_id(2) < worker_group_worker_id(10));
        assert!(worker_group_worker_id(9) < worker_group_worker_id(10));
    }
}
