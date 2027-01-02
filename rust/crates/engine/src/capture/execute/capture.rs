// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fully-internal measurement-capture engine and record processors.

use anyhow::Context;
mod payload;

use aiperf_core::clock::Clock;
#[cfg(test)]
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::distributed::IssuanceAuthority;
#[cfg(test)]
use aiperf_core::model::metrics::ExportContext;
#[cfg(test)]
use aiperf_core::model::report::metric_tag::MetricTagId;
#[cfg(test)]
use aiperf_core::request_execution::dispatch::MeasuredOutcome;
use aiperf_workloads::adaptive::{AdaptiveTerminalRecordSource, SharedWindowSampler};
use aiperf_workloads::timing::PhaseKind;
use anyhow::{Result, anyhow, bail, ensure};
use async_trait::async_trait;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::Arc,
};
use uuid::Uuid;
use {
    crate::capture::accuracy::AccuracyRecordProcessor,
    crate::capture::execute::capture_service::RunCapturePolicy,
    crate::capture::execute::capture_service::reports::CaptureReportPump,
};
use {
    crate::capture::execute::prefix_cache::PrefixCacheLookup,
    crate::capture::execute::prefix_cache::PrefixCacheTotals,
};
use {
    crate::kernel::output_worker::OutputProducer, crate::kernel::output_worker::OutputReceipt,
    crate::kernel::output_worker::PendingOutputDrain, crate::kernel::output_worker::RejectedRecord,
};
use {
    aiperf_core::model::exchange::credit::IssuedCredit,
    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    aiperf_core::model::exchange::dispatch::RequestObserver,
    aiperf_core::model::exchange::dispatch::TurnRecordProcessor,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::ModelEndpoint,
    aiperf_core::model::metrics::Phase as MetricsPhase, aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::model::metrics::captured::CapturedHttpExchange,
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
};
use {
    aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata,
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
    aiperf_results::metrics::MetricsAccumulator,
    aiperf_results::metrics::observer::NativeMetricsObserver,
};
use {
    aiperf_core::request_execution::dispatch::CreditReportKind,
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::RequestExecutor,
};
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
    aiperf_core::request_execution::dispatch::ReportDemand,
    aiperf_core::request_execution::dispatch::RequestReportError,
};
#[cfg(test)]
use {
    aiperf_results::records::OutputsWallClock, aiperf_results::records::group_record_errors,
    aiperf_results::records::record_lane::RecordArtifactLane,
};
use {
    aiperf_workloads::scheduling::phase_identity::PhaseIdentity,
    aiperf_workloads::scheduling::scheduled::TurnCreditReport,
    aiperf_workloads::scheduling::scheduled::TurnCreditReportKind,
    aiperf_workloads::scheduling::scheduled::TurnDispatcher,
};

use std::borrow::Cow;
use std::collections::HashSet;

/// Owned issue facts admitted by the capture owner before report processing.
///
/// No reactor-local authority or selected-output handle crosses this boundary.
/// Restricted request text is excluded before this value is constructed.
pub struct CaptureIssue {
    uuid: Uuid,
    context: MeasuredContext,
    retained: Option<CaptureIdentity>,
    fold_ordinal: Option<usize>,
    dispatch_within: Option<usize>,
    assigned: Option<AssignedCaptureFacts>,
    retry_of: Option<Uuid>,
    pending_request: Option<CapturedHttpExchange>,
    is_selected_text_authorized: bool,
}

impl CaptureIssue {
    pub fn identity(&self) -> (Uuid, Option<usize>) {
        (
            self.uuid,
            self.assigned
                .as_ref()
                .and_then(|assigned| assigned.global_ordinal),
        )
    }
}

/// Coordinator-resolved identity; processors never consult mutable issuance state.
#[derive(Clone)]
pub struct AssignedCaptureFacts {
    phase: MetricsPhase,
    identity: PhaseIdentity,
    has_credit_timestamp: bool,
    issued_ns: i64,
    /// The instant this record exports as `credit_issued_ns`: the controller's
    /// issue tick mapped into this member's timeline when a cross-host
    /// correction applies, otherwise the same value as `issued_ns`.
    admit_ns: i64,
    credit_id: u64,
    conversation_id: String,
    x_correlation_id: String,
    request_correlation_id: String,
    turn_index: usize,
    num_turns: usize,
    global_ordinal: Option<usize>,
    session_num: u64,
}

pub struct CaptureIdentity {
    /// Original coordinator begin order, independent of processor partition.
    pub ordinal: usize,
    pub uuid: Uuid,
    pub x_correlation_id: String,
    /// Coordinator-known arrival facts used to synthesize a fallback record
    /// when an identity has no drained worker record.
    pub context: MeasuredContext,
    /// Original dispatch position within the authored phase's span, captured
    /// before placement independently of concrete-phase credit-number resets.
    pub dispatch_within: Option<usize>,
}

/// Coordinator-owned finalization facts learned after dispatch.
///
/// Worker observers record only transport facts. The coordinator uuid join applies
/// phase, session number, credit-latency policy, and terminal outcome.
pub struct CaptureLabel {
    pub phase: MetricsPhase,
    pub phase_index: Option<usize>,
    /// Execution position retained only for issuance numbering, never exported.
    pub execution_phase_index: Option<usize>,
    pub phase_name: Option<String>,
    pub phase_kind: Option<Cow<'static, str>>,
    pub profiling_index: Option<usize>,
    pub has_credit_timestamp: bool,
    /// The issuing runtime's per-phase credit id (`IssuedCredit::id`), the
    /// source of the exported `session_num`.
    pub credit_id: u64,
    pub terminal: ReplayTerminalStatus,
    pub start_ns: i64,
    pub end_ns: i64,
}

/// Unwinding a report join fails its delivery rather than dropping its receipt.
pub(super) struct ReportAcknowledgement(
    Option<tokio::sync::oneshot::Sender<Result<ReportCompletionReceipt, RequestReportError>>>,
);

impl ReportAcknowledgement {
    pub(super) fn new(
        sender: tokio::sync::oneshot::Sender<Result<ReportCompletionReceipt, RequestReportError>>,
    ) -> Self {
        Self(Some(sender))
    }

    pub(super) fn send(
        mut self,
        result: Result<ReportCompletionReceipt, RequestReportError>,
    ) -> Result<(), Result<ReportCompletionReceipt, RequestReportError>> {
        match self.0.take() {
            Some(sender) => sender.send(result),
            None => Err(result),
        }
    }
}

impl Drop for ReportAcknowledgement {
    fn drop(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(Err(RequestReportError::TaskPanicked));
        }
    }
}

pub(super) struct ScheduledReportSlot {
    pub(super) demand: ReportDemand,
    pub(super) ready: bool,
    pub(super) execution_delivery_failed: bool,
    pub(super) settlement: Option<aiperf_core::request_execution::dispatch::OperationSettlement>,
    pub(super) control: Option<aiperf_core::request_execution::dispatch::OperationControlFacts>,
    pub(super) acknowledgement: Option<ReportAcknowledgement>,
    pub(super) receipt: Option<ReportCompletionReceipt>,
    pub(super) terminal: Option<CaptureTerminal>,
}

/// Authoritative terminal labels, stripped of response text and local fanout.
/// The coordinator supplies these independently of the ready-report payload.
pub struct RecordDisposition {
    pub credit: IssuedCredit,
    pub outcome: TurnDispatchOutcome,
    pub phase: MetricsPhase,
    pub identity: PhaseIdentity,
    pub has_credit_timestamp: bool,
    pub settlement: Option<aiperf_core::request_execution::dispatch::OperationSettlement>,
    pub control: Option<aiperf_core::request_execution::dispatch::OperationControlFacts>,
    pub retry_of: Option<Uuid>,
}

pub(super) struct CaptureTerminal {
    pub(super) credit: IssuedCredit,
    pub(super) outcome: TurnDispatchOutcome,
    pub(super) phase: MetricsPhase,
    pub(super) identity: PhaseIdentity,
    pub(super) has_credit_timestamp: bool,
    pub(super) fanout: Option<Rc<super::live_fanout::LiveFanout>>,
}

pub(super) struct OperationSample {
    pub(super) request_started_ns: i64,
    pub(super) sample: Option<aiperf_workloads::adaptive::RequestSample>,
    pub(super) is_excluded: bool,
}

/// Canonical row-production context shared by scheduled and graph capture.
#[derive(Clone)]
pub struct RequestCheckpointCapture {
    /// Bounded worker-local transport and terminal degradation receipt owner.
    pub sink:
        std::sync::Arc<dyn aiperf_results::records::request_checkpoint::RequestCheckpointSink>,
    /// Metrics configuration used by the canonical record projection.
    pub config: MetricsConfig,
    /// Whether optional transport trace fields are exported.
    pub include_trace: bool,
    /// Run-origin mapping used by the canonical record projection.
    pub wall_clock: aiperf_results::records::OutputsWallClock,
}

impl RequestCheckpointCapture {
    /// Offer one graph or retained scheduled record to the canonical row sink.
    pub fn write(&self, captured: &CapturedRecord) -> Result<()> {
        self.sink.write(
            captured,
            &self.config,
            None,
            self.include_trace,
            &self.wall_clock,
        )
    }

    fn write_with_values(
        &self,
        captured: &CapturedRecord,
        values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
    ) -> Result<()> {
        self.sink.write(
            captured,
            &self.config,
            values,
            self.include_trace,
            &self.wall_clock,
        )
    }
}

/// Run-owned measurement and record-retention state.
pub struct RunCapture {
    pub(super) report_slots: RefCell<HashMap<Uuid, ScheduledReportSlot>>,
    pub processor_reports: RefCell<std::rc::Weak<CaptureReportPump>>,
    pub(super) unaccepted: RefCell<HashSet<Uuid>>,
    pub(super) operation_samples: RefCell<HashMap<Uuid, OperationSample>>,
    pub(super) adaptive_issued: RefCell<HashSet<Uuid>>,
    pub(super) request_starts: RefCell<HashMap<Uuid, Option<i64>>>,
    pub clock: Rc<dyn Clock>,
    pub origin_ns: i64,
    pub metrics_config: MetricsConfig,
    pub identities: RefCell<Vec<CaptureIdentity>>,
    identity_index: RefCell<HashMap<Uuid, usize>>,
    completion_records: RefCell<Option<Rc<crate::kernel::completion_records::CompletionRecords>>>,
    /// Issued slots awaiting retained dispatch begin or folded settlement.
    /// Retained begin, folded settlement, discard, and terminal finalization
    /// release UUID custody; the per-authored-phase counter is the one
    /// [`Self::dispatch_phase_slots`] hands out.
    pending_dispatch_slots: RefCell<HashMap<Uuid, usize>>,
    /// Authored-phase spans match the ordinal bases: each authored phase restarts its
    /// own slot counter and has its own cumulative base, so two phases that share a
    /// semantic role still occupy disjoint global blocks. Keyed by authored phase name.
    dispatch_phase_slots: RefCell<HashMap<String, usize>>,
    assigned_issues: RefCell<HashMap<Uuid, AssignedCaptureFacts>>,
    pub labels: RefCell<HashMap<Uuid, CaptureLabel>>,
    pub outputs: RefCell<HashMap<Uuid, CapturedModelOutput>>,
    pub raw_enabled: bool,
    pub raw_exchanges: RefCell<HashMap<Uuid, CapturedHttpExchange>>,
    /// Sanitized diagnostics independent of raw capture; joined by uuid, then
    /// drained on folded settlement or retained finish. No bodies/headers/trace.
    error_details: RefCell<HashMap<Uuid, aiperf_core::model::exchange::measure::ErrorDetails>>,
    /// Ordinary prebuilt agent requests retained before dispatch, removed on
    /// exchange absorption or published at folded settlement / the finish join.
    /// A worker-local map avoids bloating every capture-off dispatch identity.
    pub pending_requests: RefCell<HashMap<Uuid, CapturedHttpExchange>>,
    /// Case-insensitive substring allowlist used to classify an errored
    /// response's captured error text as a server-side context-overflow event.
    /// Finalized once at construction so the per-request classification in
    /// [`Self::record_http_exchange`] never reads the environment.
    pub context_overflow_substrings: Vec<String>,
    control_policy: OperationControlPolicy,
    /// Per-uuid context-overflow classification, populated unconditionally (independent
    /// of `raw_enabled`) by [`Self::record_http_exchange`] from the transport's captured
    /// error text, and consumed by [`Self::patch_joined_ingest`]/[`Self::fold_record`]
    /// before the record reaches the metrics store. `RequestObserver::on_terminal`
    /// carries no error text, so this is the only point in the general (non-agentx)
    /// pipeline with the real response body available.
    pub context_overflow: RefCell<HashMap<Uuid, bool>>,
    /// Pending retry links; consumed with the physical request output.
    pub(super) retry_links: RefCell<HashMap<Uuid, Uuid>>,
    /// Whether a classified context-overflow record is flagged
    /// [`RecordIngest::context_overflow_skip`] (see that field for the skip path).
    pub drops_agentic_overflow_records: bool,
    /// Non-consuming cloned records for the live-results sink, keyed by uuid;
    /// the authoritative record stays in the worker observer for the drain.
    pub live_records: RefCell<HashMap<Uuid, RecordIngest>>,
    /// Whether the live-results sink consumes each completed record.
    pub wants_live_sink_record: bool,
    /// Whether online adaptive phases consume original operation scalars.
    pub wants_adaptive_record: bool,
    /// Dispatch-ordinal authority. Distributed controllers inject an autonomous issuer
    /// that stamps global ordinals spanning every worker group partition.
    pub issuance: Rc<dyn IssuanceAuthority>,
    /// Global cumulative dispatch count of the authored phases before each phase (0
    /// for the first), keyed by authored phase name. A worker group's per-phase issue
    /// counter restarts at 0, so the autonomous issuer adds this base to a turn's
    /// phase-local slot to recover the single-worker-group absolute slot. Empty
    /// only when no carrier supplies it: a controller child installs its
    /// controller's run-global map, and a lone process fills it from its own
    /// phase budgets.
    pub phase_ordinal_bases: HashMap<String, usize>,
    /// Whether this capture runs in metrics-only (sketch) mode: each completed
    /// turn's record is folded into `accumulator` and dropped as the run streams,
    /// so peak coordinator memory is O(sketch) instead of O(records).
    pub metrics_only: bool,
    /// Bounded streaming accumulator that folds each metrics-only record on
    /// completion (see [`RunCapture::fold_streaming`]). Empty and unused in exact
    /// mode. `RefCell` because the fold runs from `&self` record processing.
    pub accumulator: RefCell<MetricsAccumulator>,
    /// Errored/canceled metrics-only records retained for the report's error
    /// grouping ([`group_record_errors`]); the fold drops every non-errored
    /// record, so this stays O(errors), not O(records).
    pub streaming_errored: RefCell<Vec<CapturedRecord>>,
    /// Processor-only classified error evidence, including detail-only errors
    /// that intentionally do not enter the retained terminal-error row vector.
    summary_errors: RefCell<Option<Vec<super::capture_service::error_order::ErrorSummaryRecord>>>,
    /// Whether this capture runs in exact-fold mode: like sketch, it folds each
    /// completed record into `accumulator` and drops the heavy per-record data as
    /// the run streams, BUT the accumulator stays in EXACT (non-sketch) storage and
    /// each record is stamped with its absolute dispatch `request_index` before the
    /// fold, so `export_results` yields exact percentiles/timeslices/series — not the
    /// sketch approximation. Distinct from `metrics_only` (sketch); the two are
    /// mutually exclusive. Selected for both the single-thread and thread-per-core
    /// sharded scheduled paths when nothing downstream needs a retained record
    /// (per-record file artifacts stream through `record_lane` instead — see
    /// [`exact_fold_eligible`]).
    pub exact_fold: bool,
    /// Detached exact processors retain dense metric rows, not absolute slots.
    dense_processor_fold: Cell<bool>,
    /// Monotonic coordinator dispatch counter, incremented once per issue.
    /// Its value is the turn's `flat_local`, independent of processor admission
    /// order. Exact-fold uses it for storage placement; retained capture and
    /// sketch preserve it for deterministic dispatch and terminal-error ordering.
    pub fold_dispatch_next: Cell<usize>,
    /// Maps each dispatched turn's uuid to the dispatch ordinal assigned at `begin`,
    /// consumed once at completion by the fold processor. Drained per completed
    /// or discarded turn, so it never outgrows in-flight work. Populated in both
    /// exact-fold and sketch mode without retaining metric rows.
    pub fold_dispatch_ordinals: RefCell<HashMap<Uuid, usize>>,
    /// Native writer producer for exact-fold records/raw/CSV/output artifacts.
    /// Captures transfer in completion FIFO; queued payloads remain owned until
    /// processing, so reporting backlog is not bounded by execution concurrency.
    /// `None` on the retained path (same-vector batch writers) or without artifacts.
    /// Set once at construction via [`Self::with_record_lane`].
    pub record_lane: Option<OutputProducer>,
    /// Optional bounded controller checkpoint producer, independent of whether
    /// the final artifact is streamed now or written by the terminal batch tail.
    pub request_checkpoint: Option<RequestCheckpointCapture>,
    /// Set after a sink failure so shared `&self`/`Rc` capture owners disable
    /// only the checkpoint lane without mutating its immutable configuration.
    request_checkpoint_failed: Cell<bool>,
    /// Whether the fold path stages each turn's model output text for its
    /// `outputs.json` entry: `record_model_output` stages the text in `outputs`, and
    /// [`Self::fold_record`] removes that local staging entry and transfers the text
    /// into the capture. An accepted writer queue owns it until processing. `false`
    /// on the retain path (which keeps `outputs` for the batch writer) and whenever
    /// no `outputs.json` artifact is requested. Set once via [`Self::with_outputs_capture`].
    pub capture_outputs_text: bool,
    /// Authorized selected outputs, consumed per terminal metadata join even on
    /// the retained-record path. None preserves native output retention/bytes.
    pub selected_outputs: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    /// Detached processors own selected writers; the issuer retains only the
    /// existing per-turn content-policy check, never an extra output producer.
    is_selected_output_authorized: Cell<bool>,
    /// Native output writers may live on siblings; issue demand stays here.
    is_native_output_authorized: Cell<bool>,
    /// Only never-placed fallback rows wait here for the existing processor's
    /// artifact owner; successful worker records never enter this staging area.
    residual_outputs: RefCell<Option<Vec<CapturedRecord>>>,
    // Only in-flight, producer-authorized UUIDs; consumed before retaining text
    // and removed on every terminal/discard path, never a run-wide identity map.
    selected_text_authority: RefCell<HashSet<Uuid>>,
    /// This shard's executing-worker label, stamped on every record the shard
    /// produces (`rust-{two-level partition index}`). Built once per shard and
    /// cloned per request, so the per-request cost is a handle clone, not a
    /// formatted allocation. `None` for a pipeline that is not itself the
    /// executing worker: the single-coordinator `Centralized` loop
    /// leaves it unset so the hop worker loop stamps the thread that actually ran
    /// each request. Set once via [`Self::with_worker_label`].
    pub worker_label: Option<Arc<str>>,
    /// Latch for the mid-run cache-reporting hint: set when this
    /// capture has warned, so the hint fires once per shard — the native form
    /// of the oracle's per-accumulator warn-once.
    pub cache_hint_emitted: Cell<bool>,
    /// Accuracy's lightweight metadata recipient, joined at the final report drain.
    accuracy_processor: RefCell<Option<Rc<AccuracyRecordProcessor>>>,
    /// Turns the phase itself cancelled (grace expiry, run cancellation). Like
    /// the oracle's phase-cancelled credit they produce no record: the retained
    /// join skips their identities without
    /// renumbering the survivors, and their worker records are dropped. A
    /// workload's own per-request cancellation is not a discard; it stays a
    /// record-bearing cancelled request.
    pub(super) discarded: RefCell<HashSet<Uuid>>,
    /// Shared immutable original-turn block facts, bound before dispatch.
    prefix_cache_lookup: Option<Arc<PrefixCacheLookup>>,
    /// Folded terminal totals only; retained mode projects final joined records.
    prefix_cache_folded: RefCell<PrefixCacheTotals>,
}

impl RunCapture {
    /// Number of unsettled dispatch identities, for composition boundary proofs.
    #[cfg(feature = "test-util")]
    pub fn pending_dispatch_count_for_probe(&self) -> usize {
        self.pending_dispatch_slots.borrow().len()
    }

    /// Borrow the actual UUID-indexed context-overflow classifications.
    #[cfg(feature = "test-util")]
    pub fn context_overflow_for_probe(&self) -> std::cell::Ref<'_, HashMap<Uuid, bool>> {
        self.context_overflow.borrow()
    }

    /// Borrow the actual retained raw exchanges without changing capture ownership.
    #[cfg(feature = "test-util")]
    pub fn raw_exchanges_for_probe(
        &self,
    ) -> std::cell::Ref<'_, HashMap<Uuid, CapturedHttpExchange>> {
        self.raw_exchanges.borrow()
    }

    /// Construct from a named policy, an explicit ordinal issuer, and explicit
    /// per-phase ordinal bases.
    ///
    /// This is the single constructor
    /// [`CaptureService::build`](super::CaptureService::build) uses. The
    /// env-reading wrappers (`Self::new`, `Self::new_with_issuance`) remain
    /// for this module's unit tests and delegate to the same explicit
    /// constructor. `sharding` cannot use the env wrappers because a worker
    /// thread's `(worker_group_id, worker_group_count)` partition is inexpressible in
    /// process-global environment variables.
    pub fn from_policy(
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        policy: RunCapturePolicy,
        issuance: Rc<dyn IssuanceAuthority>,
        phase_ordinal_bases: HashMap<String, usize>,
    ) -> Self {
        Self::new_with_issuance_and_bases(
            clock,
            origin_ns,
            config,
            policy,
            issuance,
            phase_ordinal_bases,
        )
    }

    /// Construct from the process-global issuance and ordinal-base environment.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it. Production
    /// composition uses [`Self::from_policy`], which takes the issuer and the
    /// per-phase ordinal bases explicitly.
    #[allow(clippy::too_many_arguments)]
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        raw_enabled: bool,
        wants_live_sink_record: bool,
        wants_adaptive_record: bool,
        exact_fold: bool,
    ) -> Self {
        // Worker group processes select the autonomous issuer from `AIPERF_WORKER_GROUP_ID` and
        // `AIPERF_WORKER_GROUP_COUNT`; single-process execution uses direct issuance.
        Self::new_with_issuance(
            clock,
            origin_ns,
            config,
            raw_enabled,
            wants_live_sink_record,
            wants_adaptive_record,
            exact_fold,
            crate::kernel::distributed_hooks::issuance_authority_from_env(),
        )
    }

    /// Construct with an explicitly injected dispatch-ordinal issuer. Thread-per-core
    /// execution builds one `RunCapture` per worker thread with a per-thread issuer
    /// (see
    /// [`issuance_authority_for`](crate::kernel::distributed_hooks::issuance_authority_for))
    /// whose `(worker_group_id, worker_group_count)` partition the process-global env vars cannot
    /// express.
    ///
    /// This constructor takes no phase list, so it passes an empty per-phase
    /// ordinal-bases map: the controller keys its bases by authored phase name and
    /// this constructor cannot resolve them onto metric phases. A caller that needs
    /// resolved bases must use [`Self::from_policy`], which takes them explicitly.
    ///
    /// Gated with its only caller, [`Self::new`]: production composition uses
    /// [`Self::from_policy`], which takes the issuer explicitly.
    #[allow(clippy::too_many_arguments)]
    #[cfg(any(test, feature = "test-util"))]
    fn new_with_issuance(
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        raw_enabled: bool,
        wants_live_sink_record: bool,
        wants_adaptive_record: bool,
        exact_fold: bool,
        issuance: Rc<dyn IssuanceAuthority>,
    ) -> Self {
        // This constructor has no phase list, and the controller's ordinal bases
        // are keyed by each phase's authored name, so it cannot resolve them onto
        // metric phases. A test that needs the run-global bases must use
        // `from_policy` with them resolved explicitly (as `sharding` does);
        // guessing here is what let a non-canonically named run lose its bases.
        Self::new_with_issuance_and_bases(
            clock,
            origin_ns,
            config,
            RunCapturePolicy {
                is_raw_enabled: raw_enabled,
                needs_live_record: wants_live_sink_record,
                needs_adaptive_record: wants_adaptive_record,
                is_exact_fold: exact_fold,
                drops_agentic_overflow_records: false,
            },
            issuance,
            HashMap::new(),
        )
    }

    /// Construct with explicitly injected per-phase global ordinal bases.
    ///
    /// A single-process thread-per-core scheduled run (worker groups == 1, no controller)
    /// has no `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES` env var, yet its `W` worker
    /// threads still need each phase's global base so profiling ordinals do not
    /// collide with warmup's `[0, W)` block. The sharded runtime computes the
    /// bases from the phase `requests` budgets (the same policy as
    /// `crate::distributed::controller::phase_ordinal_bases`) and injects the same
    /// map into every thread's capture. Controller children use the global,
    /// partition-independent environment bases for every thread.
    #[allow(clippy::too_many_arguments)]
    fn new_with_issuance_and_bases(
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        policy: RunCapturePolicy,
        issuance: Rc<dyn IssuanceAuthority>,
        phase_ordinal_bases: HashMap<String, usize>,
    ) -> Self {
        let RunCapturePolicy {
            is_raw_enabled: raw_enabled,
            needs_live_record: wants_live_sink_record,
            needs_adaptive_record: wants_adaptive_record,
            is_exact_fold: exact_fold,
            drops_agentic_overflow_records,
        } = policy;
        // Sketch storage mode selects metrics-only fold-and-drop; exact mode does not
        // use the streaming fields.
        let metrics_only = matches!(
            config.storage_mode,
            aiperf_core::model::metrics::MetricsStorageMode::Sketch { .. }
        );
        // Sketch and exact-fold are mutually exclusive: sketch keeps the bounded
        // t-digest, exact-fold keeps exact NaN-sparse columns. The caller only sets
        // exact_fold on the exact (non-sketch) scheduled path, but guard it so a
        // sketch config can never accidentally run the exact-fold column path.
        let exact_fold = exact_fold && !metrics_only;
        // The fold accumulator processes each folded run record exactly once.
        let mut fold_accumulator = MetricsAccumulator::with_config(config.clone());
        fold_accumulator.set_warns_osl_mismatch(true);
        let accumulator = RefCell::new(fold_accumulator);
        let context_overflow_substrings =
            aiperf_workloads::agentx::scenario::context_overflow_substrings_from_environment();
        let control_policy = OperationControlPolicy {
            context_overflow_substrings: context_overflow_substrings.clone().into(),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        };
        Self {
            report_slots: RefCell::new(HashMap::new()),
            processor_reports: RefCell::new(std::rc::Weak::new()),
            unaccepted: RefCell::new(HashSet::new()),
            operation_samples: RefCell::new(HashMap::new()),
            adaptive_issued: RefCell::new(HashSet::new()),
            request_starts: RefCell::new(HashMap::new()),
            clock,
            origin_ns,
            metrics_config: config,
            identities: RefCell::new(Vec::new()),
            identity_index: RefCell::new(HashMap::new()),
            completion_records: RefCell::new(None),
            pending_dispatch_slots: RefCell::new(HashMap::new()),
            dispatch_phase_slots: RefCell::new(HashMap::new()),
            assigned_issues: RefCell::new(HashMap::new()),
            labels: RefCell::new(HashMap::new()),
            outputs: RefCell::new(HashMap::new()),
            raw_enabled,
            raw_exchanges: RefCell::new(HashMap::new()),
            error_details: RefCell::new(HashMap::new()),
            pending_requests: RefCell::new(HashMap::new()),
            context_overflow_substrings,
            control_policy,
            context_overflow: RefCell::new(HashMap::new()),
            retry_links: RefCell::new(HashMap::new()),
            drops_agentic_overflow_records,
            live_records: RefCell::new(HashMap::new()),
            wants_live_sink_record,
            wants_adaptive_record,
            issuance,
            phase_ordinal_bases,
            metrics_only,
            accumulator,
            streaming_errored: RefCell::new(Vec::new()),
            summary_errors: RefCell::new(None),
            exact_fold,
            dense_processor_fold: Cell::new(false),
            fold_dispatch_next: Cell::new(0),
            fold_dispatch_ordinals: RefCell::new(HashMap::new()),
            record_lane: None,
            request_checkpoint: None,
            request_checkpoint_failed: Cell::new(false),
            capture_outputs_text: false,
            selected_outputs: None,
            is_selected_output_authorized: Cell::new(false),
            is_native_output_authorized: Cell::new(false),
            residual_outputs: RefCell::new(None),
            selected_text_authority: RefCell::new(HashSet::new()),
            worker_label: None,
            cache_hint_emitted: Cell::new(false),
            accuracy_processor: RefCell::new(None),
            discarded: RefCell::new(HashSet::new()),
            prefix_cache_lookup: None,
            prefix_cache_folded: RefCell::new(PrefixCacheTotals::default()),
        }
    }

    /// Bind source facts on the owned capture before it is shared or dispatched.
    pub fn with_prefix_cache_lookup(mut self, lookup: Option<Arc<PrefixCacheLookup>>) -> Self {
        self.prefix_cache_lookup = lookup;
        self
    }

    /// Folded snapshots and retained projections are mutually exclusive and repeatable.
    pub fn prefix_cache_totals(&self, retained: &[CapturedRecord]) -> Result<PrefixCacheTotals> {
        if self.folds_records() {
            self.prefix_cache_folded.borrow().snapshot()
        } else if let Some(lookup) = &self.prefix_cache_lookup {
            lookup.retained_totals(retained)
        } else {
            Ok(PrefixCacheTotals::default())
        }
    }

    /// Wire accuracy metadata custody before any sketch request is dispatched.
    pub fn attach_accuracy_processor(&self, processor: Rc<AccuracyRecordProcessor>) {
        if self.metrics_only {
            self.accuracy_processor.replace(Some(processor));
        }
    }

    /// Attach this shard's executing-worker label.
    ///
    /// Builder-style so only a pipeline that IS the executing worker opts in.
    /// `Independent` runs one pipeline per worker thread and each labels its
    /// own records; the single-coordinator `Centralized` pipeline
    /// dispatches across `W` threads it does not own, so it passes `None` and the
    /// hop worker loop attributes each record to the thread that ran it.
    pub fn with_worker_label(mut self, label: Option<Arc<str>>) -> Self {
        self.worker_label = label;
        self
    }

    /// Attach the streaming per-record artifact lane, consumed once per completed
    /// record in the exact-fold [`Self::fold_record`] path before the record is
    /// dropped. Builder-style so only an exact-fold call site opts in (the
    /// single-thread coordinator with the run's own artifact paths, or one
    /// per-shard lane per worker thread); every other construction leaves it
    /// `None` and uses the batch writers.
    pub fn with_record_lane(mut self, lane: Option<OutputProducer>) -> Self {
        self.record_lane = lane;
        self
    }

    /// Bind the distributed checkpoint producer without enabling a local lane.
    pub fn with_request_checkpoint(mut self, checkpoint: Option<RequestCheckpointCapture>) -> Self {
        self.request_checkpoint = checkpoint;
        self.request_checkpoint_failed = Cell::new(false);
        self
    }

    fn has_request_checkpoint(&self) -> bool {
        !self.request_checkpoint_failed.get() && self.request_checkpoint.is_some()
    }

    /// Retain each turn's model output text for streaming `outputs.json`.
    /// When `enabled`, `record_model_output` stages the text even on the fold-and-drop
    /// path so [`Self::fold_record`] can attach it to the streamed record before the
    /// fold drops it. Builder-style so only the exact-fold call site with an
    /// `outputs.json` artifact opts in.
    pub fn with_outputs_capture(mut self, enabled: bool) -> Self {
        self.capture_outputs_text = enabled || self.selected_outputs.is_some();
        self
    }

    /// Attach only an already-authorized selected processor. The runtime owner
    /// decides whether to publish locally or return its handles to a coordinator.
    pub fn with_selected_outputs(
        mut self,
        selected: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    ) -> Self {
        self.capture_outputs_text |= selected.is_some();
        self.is_selected_output_authorized.set(selected.is_some());
        self.selected_outputs = selected;
        self
    }

    /// Authorize issue envelopes from rooted selected-output preparation without
    /// opening a coordinator spool. Per-turn retention policy still gates text.
    pub fn authorize_selected_output_issues(
        &self,
        _selected: &crate::kernel::selected_outputs::SelectedOutputsWorkerInput,
    ) {
        self.is_selected_output_authorized.set(true);
    }

    /// Preserve native output response demand without opening an issuer writer.
    pub fn authorize_native_output_issues(&self) {
        self.is_native_output_authorized.set(true);
    }

    /// Keep finalized fallback artifacts separate from the residual metric fold.
    /// The caller transfers them to an existing processor before its seal.
    pub fn stage_residual_outputs(&self) {
        *self.residual_outputs.borrow_mut() = Some(Vec::new());
    }

    pub fn take_residual_outputs(&self) -> Vec<CapturedRecord> {
        self.residual_outputs
            .borrow_mut()
            .take()
            .unwrap_or_default()
    }

    /// Close submissions synchronously without waiting for queued record IO.
    /// All producer clones are revoked; no worker-local task is spawned in Drop.
    pub fn close_record_lane(&self) -> Result<Option<PendingOutputDrain>> {
        self.pending_dispatch_slots.borrow_mut().clear();
        self.record_lane
            .as_ref()
            .map(OutputProducer::close)
            .transpose()
            .map_err(Into::into)
    }

    /// Await the actual flush/footer before shard return, merge or shipment.
    /// A no-row lazy CSV remains absent; an enabled empty lane still closes.
    pub async fn finish_record_lane(&self) -> Result<Option<OutputReceipt>> {
        match self.close_record_lane()? {
            Some(pending) => Ok(Some(pending.drain().await?.receipt)),
            None => Ok(None),
        }
    }

    /// Whether READY reporting needs a row for live capture or folding.
    /// Adaptive control consumes operation scalars, not a row snapshot.
    pub fn wants_live_record(&self) -> bool {
        self.wants_live_sink_record
            || self.folds_records()
            || self.is_selected_output_authorized.get()
            || self.has_request_checkpoint()
    }

    /// Whether this capture folds each completed record into `accumulator` and drops
    /// the heavy per-record data (worker `token_arrivals_ns`, identities/labels) as
    /// the run streams, rather than retaining every record until end-of-run. True for
    /// both sketch (`metrics_only`) and exact-fold; the two differ only in the
    /// accumulator's storage mode and whether `request_index` is stamped.
    pub fn folds_records(&self) -> bool {
        self.metrics_only || self.exact_fold
    }

    /// Assign and record the next dense dispatch ordinal for `uuid` in a fold mode.
    /// Called once per turn at [`Self::begin`]; the value is the turn's `flat_local`,
    /// which the [`DirectIssuanceAuthority`] maps identically to its `request_index`.
    #[cfg(test)]
    pub fn assign_fold_ordinal(&self, uuid: Uuid) -> usize {
        let ordinal = self.fold_dispatch_next.get();
        self.fold_dispatch_next.set(ordinal + 1);
        self.fold_dispatch_ordinals
            .borrow_mut()
            .insert(uuid, ordinal);
        ordinal
    }

    /// Consume the dispatch ordinal assigned to `uuid` at `begin` in either fold
    /// mode. `None` means no begin-time identity remains: cancellation or a
    /// placement rejection before `begin` can still settle a recorded fallback.
    /// Sketch stamps the global ordering key when available, not a metric row;
    /// accuracy-sketch metadata admission separately requires that identity.
    pub fn take_fold_ordinal(&self, uuid: Uuid) -> Option<usize> {
        self.fold_dispatch_ordinals.borrow_mut().remove(&uuid)
    }

    /// Issue-time metadata for `credit`: the coordinator-known dimensions plus this
    /// shard's worker label. Shared by [`Self::begin`] and
    /// [`Self::synthesize_streaming_fallback`] so a turn that failed before it
    /// reached the worker is attributed to the same worker a completed one is.
    fn credit_metadata(&self, credit: &IssuedCredit) -> RequestMetricMetadata {
        RequestMetricMetadata {
            turn_index: u32::try_from(credit.turn_index).unwrap_or(u32::MAX),
            client_input_tokens: Some(credit.input_tokens),
            conversation_id: Some(credit.conversation_id.clone()),
            worker_id: self.worker_label.clone(),
            replay_source: credit.replay_source.clone(),
            source_kind: credit
                .replay_source
                .as_ref()
                .map(|source| source.kind.clone()),
            agent_depth: credit.agent_depth,
            parent_correlation_id: credit.parent_correlation_id.clone(),
            root_correlation_id: credit.root_correlation_id.clone(),
            cache_bust_marker: credit.cache_bust_marker.clone(),
            cache_bust_target: credit.cache_bust_target.clone(),
            outside_slice: credit.outside_slice,
            slice_lane: credit.slice_lane,
            asked_for_one_token: credit.asks_for_one_token,
            is_prewarm: credit.is_prewarm,
            ..RequestMetricMetadata::default()
        }
    }

    /// Issue-time metadata for `turn`: the coordinator-known dimensions plus this
    /// shard's worker label. Shared by [`Self::begin`] and
    /// [`Self::synthesize_streaming_fallback`] so a turn that failed before it
    /// reached the worker is attributed to the same worker a completed one is.
    ///
    /// This is the authoritative measurement path for the online (HTTP/gRPC)
    /// runner: [`super::capture::ConfiguredDispatcher::dispatch_turn`] discards
    /// `ScheduledRuntime`'s own observer and drives every request through
    /// [`Self::begin`] instead, so `schedule_offset_ns` is computed here rather
    /// than in `scheduled::ScheduledRuntime::register_local_measurement`, which
    /// feeds the dispatcher-neutral `ScheduledRunReport.native_metrics` report.
    fn turn_metadata(&self, turn: &TurnToSend) -> RequestMetricMetadata {
        let schedule_offset_ns = turn
            .timestamp_ms
            .and_then(aiperf_workloads::scheduling::scheduled::schedule_timestamp_ns)
            .map(|scheduled_ns| self.clock.now_ns().saturating_sub(scheduled_ns));
        RequestMetricMetadata {
            turn_index: u32::try_from(turn.turn_index).unwrap_or(u32::MAX),
            client_input_tokens: Some(turn.input_tokens),
            conversation_id: Some(turn.conversation_id.clone()),
            audio_duration_s: turn.audio_duration_seconds,
            worker_id: self.worker_label.clone(),
            is_prewarm: turn.generate == Some(false),
            requested_output_tokens_authored: turn.max_output_tokens_authored,
            schedule_offset_ns,
            source_kind: turn.source_kind.clone(),
            replay_source: turn.replay_source.clone(),
            agent_depth: turn.agent_depth,
            parent_correlation_id: turn.parent_correlation_id.clone(),
            root_correlation_id: turn.root_correlation_id.clone(),
            cache_bust_marker: turn.cache_bust_marker.clone(),
            cache_bust_target: turn.cache_bust_target.clone(),
            outside_slice: turn.outside_slice,
            slice_lane: turn.slice_lane,
            asked_for_one_token: turn.asks_for_one_token(),
            ..RequestMetricMetadata::default()
        }
    }

    /// Record the dispatch identity plus coordinator-known arrival facts, and
    /// return the measured context the dispatcher forwards to the worker so it
    /// registers arrival locally. The identity push order is the global dispatch
    /// ordinal used at finish; it runs on the coordinator thread before backend
    /// dispatch, so it is independent of worker count.
    pub fn begin(&self, turn: &TurnToSend) -> MeasuredContext {
        let issue = self.issue(turn);
        let context = issue.context.clone();
        self.admit(issue);
        context
    }

    /// Resolve owned issue facts while issuance authority remains reactor-local.
    pub fn issue(&self, turn: &TurnToSend) -> CaptureIssue {
        self.unaccepted.borrow_mut().remove(&turn.uuid);
        let arrival_ns = self.clock.now_ns().saturating_sub(self.origin_ns);
        let context = MeasuredContext {
            credit_phase: turn.credit_phase,
            arrival_ns,
            input_length: turn.input_length,
            requested_output_length: turn.max_output_tokens,
            metadata: self.turn_metadata(turn),
            report: ReportDemand {
                ingest: if self.folds_records() {
                    IngestDemand::Consume
                } else if self.wants_live_record() {
                    IngestDemand::Snapshot
                } else {
                    IngestDemand::None
                },
                raw_exchange: self.raw_enabled && turn.data_policy.retain_raw_exchange(),
                response_capture: turn.data_policy.retain_raw_exchange()
                    && (!self.folds_records()
                        || self.capture_outputs_text
                        || self.is_native_output_authorized.get()
                        || self.is_selected_output_authorized.get()),
            },
            control_policy: self.control_policy.clone(),
        };
        let ordinal = self
            .fold_dispatch_next
            .get()
            .max(self.identities.borrow().len());
        self.fold_dispatch_next.set(ordinal + 1);
        let dispatch_within = self.pending_dispatch_slots.borrow_mut().remove(&turn.uuid);
        let retained = if self.folds_records() {
            None
        } else {
            Some(CaptureIdentity {
                ordinal,
                uuid: turn.uuid,
                x_correlation_id: turn.x_correlation_id.clone(),
                context: context.clone(),
                dispatch_within,
            })
        };
        let fold_ordinal = self.folds_records().then_some(ordinal);
        let mut assigned = self.assigned_issues.borrow_mut().remove(&turn.uuid);
        if let Some(assigned) = &mut assigned {
            let phase_base = self
                .phase_ordinal_bases
                .get(assigned.identity.phase_name.as_str())
                .copied()
                .unwrap_or(0);
            assigned.global_ordinal = dispatch_within.map(|within| {
                self.issuance.global_ordinal(
                    ordinal,
                    phase_base,
                    within,
                    Some(assigned.identity.phase_index),
                )
            });
        }
        CaptureIssue {
            uuid: turn.uuid,
            context,
            retained,
            fold_ordinal,
            dispatch_within,
            assigned,
            retry_of: self.retry_links.borrow_mut().remove(&turn.uuid),
            pending_request: self.retain_agent_request(turn),
            is_selected_text_authorized: self.is_selected_output_authorized.get()
                && turn.data_policy.retain_raw_exchange(),
        }
    }

    pub(super) fn validate_disposition(&self, disposition: &RecordDisposition) -> Result<()> {
        if let Some(assigned) = self
            .assigned_issues
            .borrow()
            .get(&disposition.credit.turn_uuid)
        {
            ensure!(
                assigned.phase == disposition.phase
                    && assigned.identity == disposition.identity
                    && assigned.issued_ns == disposition.credit.issued_ns
                    && assigned.credit_id == disposition.credit.id
                    && assigned.conversation_id == disposition.credit.conversation_id
                    && assigned.x_correlation_id == disposition.credit.x_correlation_id
                    && assigned.request_correlation_id == disposition.credit.request_correlation_id
                    && assigned.turn_index == disposition.credit.turn_index
                    && assigned.num_turns == disposition.credit.num_turns
                    && assigned.has_credit_timestamp == disposition.has_credit_timestamp,
                "record disposition differs from its capture issue"
            );
        }
        Ok(())
    }

    /// A detached processor cannot fall back to a coordinator issuance ledger.
    /// Exact metric rows stay dense locally and carry assigned absolute ordinals
    /// to the final merge. Artifacts keep the absolute request index, including
    /// sparse controller-issued subsets; retained identity joins keep begin order.
    pub fn admit_processor(&self, issue: CaptureIssue) -> Result<()> {
        self.admit_assigned(issue)?;
        self.dense_processor_fold.set(self.exact_fold);
        Ok(())
    }

    /// Admit coordinator residuals at absolute slots without enabling dense storage.
    pub fn admit_assigned(&self, mut issue: CaptureIssue) -> Result<()> {
        let assigned = issue
            .assigned
            .as_ref()
            .context("processor issue lacks assigned capture facts")?;
        let absolute = assigned
            .global_ordinal
            .context("processor issue lacks assigned dispatch slot")?;
        ensure!(
            !self.report_slots.borrow().contains_key(&issue.uuid),
            "processor issue UUID already admitted"
        );
        if issue.fold_ordinal.is_some() {
            issue.fold_ordinal = Some(absolute);
        }
        self.admit(issue);
        Ok(())
    }

    /// Admit an issue on its capture owner before accepting reports or dispositions.
    pub fn admit(&self, issue: CaptureIssue) {
        self.report_slots.borrow_mut().insert(
            issue.uuid,
            ScheduledReportSlot {
                demand: issue.context.report,
                ready: false,
                execution_delivery_failed: false,
                settlement: None,
                control: None,
                acknowledgement: None,
                receipt: None,
                terminal: None,
            },
        );
        if let Some(assigned) = issue.assigned {
            self.assigned_issues
                .borrow_mut()
                .insert(issue.uuid, assigned);
        }
        if issue.is_selected_text_authorized {
            self.selected_text_authority.borrow_mut().insert(issue.uuid);
        }
        if let Some(identity) = issue.retained {
            if let Some(completion) = self.completion_records.borrow().as_ref() {
                completion.begun(issue.uuid, identity.ordinal);
            }
            let index = self.identities.borrow().len();
            self.identity_index
                .borrow_mut()
                .insert(identity.uuid, index);
            self.identities.borrow_mut().push(identity);
        }
        if issue.fold_ordinal.is_some()
            && let Some(within) = issue.dispatch_within
        {
            self.pending_dispatch_slots
                .borrow_mut()
                .insert(issue.uuid, within);
        }
        if let Some(retry_of) = issue.retry_of {
            self.retry_links.borrow_mut().insert(issue.uuid, retry_of);
        }
        if let Some(ordinal) = issue.fold_ordinal {
            self.fold_dispatch_ordinals
                .borrow_mut()
                .insert(issue.uuid, ordinal);
        }
        if let Some(request) = issue.pending_request {
            self.pending_requests
                .borrow_mut()
                .insert(issue.uuid, request);
        }
    }

    /// Agent JSON bodies are already the wire bytes. Retain only that known
    /// shape, never materialize arbitrary dataset bodies or restricted content.
    fn retain_agent_request(&self, turn: &TurnToSend) -> Option<CapturedHttpExchange> {
        if !self.raw_enabled
            || !turn.data_policy.retain_raw_exchange()
            || !matches!(
                turn.response_capture,
                aiperf_core::model::exchange::transport::ResponseCapture::ChatMessage { .. }
            )
        {
            return None;
        }
        let Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(body)) =
            &turn.request_body
        else {
            return None;
        };
        Some(CapturedHttpExchange {
            request_payload: body.clone(),
            record: aiperf_core::model::exchange::measure::RequestRecord {
                start_ns: self.clock.now_ns(),
                request_headers: aiperf_core::model::exchange::redact::redact_header_map(
                    &turn.request_headers,
                ),
                ..Default::default()
            },
        })
    }

    /// Mark only a transport-confirmed cancellation, never a dispatch fault.
    pub(super) fn cancel_pending_request(&self, uuid: Uuid, at_ns: i64) {
        if let Some(request) = self.pending_requests.borrow_mut().get_mut(&uuid) {
            request.record.cancellation_ns = Some(at_ns);
        }
    }

    /// Exclude a phase-cancelled turn from every record this capture produces.
    ///
    /// Its dispatch identity keeps its ordinal (so survivors are not
    /// renumbered, exactly as the fold path leaves the turn's fold ordinal
    /// unused), but [`Self::finish`] emits no row for it and drops any worker
    /// record drained for it. Every per-turn side table is released here.
    pub fn discard(&self, uuid: Uuid) {
        if let Some(completion) = self.completion_records.borrow().as_ref() {
            completion.discard(uuid);
        }
        if self.selected_outputs.is_some() {
            self.selected_text_authority.borrow_mut().remove(&uuid);
        }
        self.discarded.borrow_mut().insert(uuid);
        self.unaccepted.borrow_mut().remove(&uuid);
        self.operation_samples.borrow_mut().remove(&uuid);
        self.adaptive_issued.borrow_mut().remove(&uuid);
        self.request_starts.borrow_mut().remove(&uuid);
        let ready = self
            .report_slots
            .borrow()
            .get(&uuid)
            .is_some_and(|slot| slot.ready);
        if ready
            && let Some(mut slot) = self.report_slots.borrow_mut().remove(&uuid)
            && let Some(accepted) = slot.acknowledgement.take()
        {
            let _ = accepted.send(slot.receipt.ok_or(RequestReportError::InvalidLifecycle));
        }
        self.pending_dispatch_slots.borrow_mut().remove(&uuid);
        self.assigned_issues.borrow_mut().remove(&uuid);
        self.labels.borrow_mut().remove(&uuid);
        self.outputs.borrow_mut().remove(&uuid);
        self.raw_exchanges.borrow_mut().remove(&uuid);
        self.error_details.borrow_mut().remove(&uuid);
        self.pending_requests.borrow_mut().remove(&uuid);
        self.context_overflow.borrow_mut().remove(&uuid);
        self.live_records.borrow_mut().remove(&uuid);
        self.fold_dispatch_ordinals.borrow_mut().remove(&uuid);
    }

    pub fn label(
        &self,
        credit: &IssuedCredit,
        phase: MetricsPhase,
        identity: &PhaseIdentity,
        has_credit_timestamp: bool,
        outcome: &TurnDispatchOutcome,
    ) {
        // Labels feed the finish-time uuid join only; fold-and-drop modes fold each
        // record on completion and never join, so retaining them would be pure
        // O(records) waste. The fold applies phase/session/admit itself.
        if self.folds_records() {
            return;
        }
        self.labels.borrow_mut().insert(
            credit.turn_uuid,
            CaptureLabel {
                phase,
                phase_index: identity.authored_phase_index,
                execution_phase_index: Some(identity.phase_index),
                phase_name: identity
                    .authored_phase_index
                    .map(|_| identity.phase_name.clone()),
                phase_kind: Some(Cow::Borrowed(match identity.phase_kind {
                    PhaseKind::Warmup => "warmup",
                    PhaseKind::Profiling => "profiling",
                })),
                profiling_index: identity.profiling_index,
                has_credit_timestamp,
                credit_id: credit.id,
                terminal: outcome.terminal,
                start_ns: outcome.start_ns,
                end_ns: outcome.end_ns,
            },
        );
    }

    /// Warn once per capture when a completed record reports token usage
    /// without prompt-cache reads — the mid-run half of the oracle's
    /// cache-reporting hint. Called from both
    /// record-processing branches wherever the authoritative ingest is in
    /// hand; the end-of-run half lives in the console-txt export.
    pub fn hint_cache_reporting(&self, ingest: &RecordIngest) {
        if self.cache_hint_emitted.get() {
            return;
        }
        if aiperf_core::model::metrics::cache_hint::usage_without_cache_in_record(ingest) {
            self.cache_hint_emitted.set(true);
            tracing::warn!(
                "{}",
                aiperf_core::model::metrics::cache_hint::CACHE_REPORTING_HINT
            );
        }
    }

    pub(super) fn abandon_unjoined_reports(&self) -> Result<()> {
        let abandoned = self
            .report_slots
            .borrow()
            .iter()
            .filter_map(|(uuid, slot)| {
                (slot.demand.ingest != IngestDemand::None
                    && slot.terminal.is_none()
                    && !self.discarded.borrow().contains(uuid))
                .then_some((*uuid, slot.execution_delivery_failed))
            })
            .collect::<Vec<_>>();
        let lost = abandoned
            .iter()
            .filter(|(_, execution_delivery_failed)| !execution_delivery_failed)
            .count();
        for (uuid, _) in &abandoned {
            self.discard(*uuid);
        }
        // A direct dispatch that already returned its execution error has an
        // authoritative terminal outcome for the caller, not a lost phase owner.
        // Discard its residual slot without turning an unrelated credit-free
        // seal into a second failure. Unmarked slots still fail closed.
        ensure!(
            lost == 0,
            "{lost} scheduled report(s) lost their phase terminal owner"
        );
        Ok(())
    }

    pub(super) fn fail_report_capture(&self, uuid: Uuid, error: RequestReportError) {
        self.selected_text_authority.borrow_mut().remove(&uuid);
        self.outputs.borrow_mut().remove(&uuid);
        self.live_records.borrow_mut().remove(&uuid);
        if let Some(slot) = self.report_slots.borrow_mut().remove(&uuid)
            && let Some(accepted) = slot.acknowledgement
        {
            let _ = accepted.send(Err(error));
        }
    }

    pub fn record_live(&self, uuid: Uuid, record: RecordIngest) {
        // Late enriched rows serve capture only; adaptive control already used
        // the operation's original scalar projection.
        if self.folds_records()
            || self.wants_live_sink_record
            || self.selected_outputs.is_some()
            || self.has_request_checkpoint()
        {
            self.live_records.borrow_mut().insert(uuid, record);
        }
    }

    pub fn record_model_output(
        &self,
        uuid: Uuid,
        flattened_text: &str,
        reasoning_text: Option<&str>,
        output_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        // Fold-and-drop modes retain no per-record output artifact by default (sketch
        // forbids `outputs_path` in `validate_plan`), so keeping the text would be pure
        // O(records) waste; drop it before the map grows. The exception is exact-fold
        // with a streaming `outputs.json`: stage the text so `fold_record` can
        // attach it to the streamed entry and drop it per completion (bounded to
        // in-flight work).
        let retry_of = self.retry_links.borrow_mut().remove(&uuid);
        if self.folds_records() && !self.capture_outputs_text && retry_of.is_none() {
            return Ok(());
        }
        if let Some(selected) = &self.selected_outputs
            && !self.selected_text_authority.borrow_mut().remove(&uuid)
        {
            selected.abort();
            anyhow::bail!(
                "selected outputs response-content retention was not authorized for request {uuid}"
            );
        }
        let mut output = if self.folds_records() && !self.capture_outputs_text {
            CapturedModelOutput::default()
        } else {
            CapturedModelOutput::from_parts(flattened_text, reasoning_text)
                .with_output_token_ids(output_token_ids)
        };
        if self.selected_outputs.is_some() {
            output.retain_selected_response_text(flattened_text);
        }
        output.retry_of = retry_of;
        ensure!(
            self.outputs.borrow_mut().insert(uuid, output,).is_none(),
            "native model output was recorded more than once for request {uuid}"
        );
        Ok(())
    }

    pub fn record_http_exchange(
        &self,
        uuid: Uuid,
        request_payload: bytes::Bytes,
        mut record: aiperf_core::model::exchange::measure::RequestRecord,
    ) -> Result<()> {
        // Classify context-overflow UNCONDITIONALLY (independent of `raw_enabled`):
        // this is the only point in the general pipeline where the transport's real
        // error text is available (`RequestObserver::on_terminal` carries none), and
        // Python's `context_overflow` classification runs on every errored record
        // regardless of scenario mode or raw-artifact retention. The captured bool is
        // joined onto the record's `RecordIngest` later (`patch_joined_ingest`/
        // `fold_record`) before the metrics store sees it.
        let classified = record
            .error
            .as_ref()
            .map(|error| {
                aiperf_workloads::agentx::scenario::is_context_overflow_response(
                    Some(error.message.as_str()),
                    &self.context_overflow_substrings,
                )
            })
            .unwrap_or(false);
        self.context_overflow
            .borrow_mut()
            .entry(uuid)
            .or_insert(classified);
        record.error = record
            .error
            .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
        record.cleanup_error = record
            .cleanup_error
            .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
        if let Some(error) = &record.error {
            self.error_details.borrow_mut().insert(uuid, error.clone());
        }

        // Retain the raw exchange ONLY when an artifact will consume it. The body
        // is kept as a shared `Bytes` handle (a refcount to the immutable prebuilt
        // buffer on the fast path), so neither the default drop nor the raw-artifact
        // retention ever copies a multi-MB image body per request.
        if !self.raw_enabled {
            return Ok(());
        }
        self.pending_requests.borrow_mut().remove(&uuid);
        ensure!(
            self.raw_exchanges
                .borrow_mut()
                .insert(
                    uuid,
                    CapturedHttpExchange {
                        request_payload,
                        record,
                    },
                )
                .is_none(),
            "native HTTP exchange was recorded more than once for request {uuid}"
        );
        Ok(())
    }

    /// Build a live-sink record from the worker's non-consuming cloned record.
    ///
    /// The clone is removed from the pending map (each request emits once); the
    /// authoritative record stays in the worker observer for the final drain, so
    /// live emission never undercounts the end-of-run aggregate. `admit_ns` and
    /// `session_num` are patched to the credit-issued values the live consumer
    /// expects.
    pub fn snapshot_live(&self, credit: &IssuedCredit) -> Option<CapturedRecord> {
        self.snapshot_live_with(credit, true)
    }

    /// [`Self::snapshot_live`] with explicit control over the model-output copy.
    ///
    /// Live consumers that read only ingest facts (aggregate folds, heartbeats,
    /// the live publisher) never observe `output`, so a caller can skip
    /// deep-copying this record's response text for them; the capture keeps its
    /// own retained entry in `outputs` for the batch writer either way.
    pub fn snapshot_live_with(
        &self,
        credit: &IssuedCredit,
        include_output: bool,
    ) -> Option<CapturedRecord> {
        let mut ingest = self.live_records.borrow_mut().remove(&credit.turn_uuid)?;
        ingest.error_details = self
            .error_details
            .borrow()
            .get(&credit.turn_uuid)
            .cloned()
            .or(ingest.error_details.take())
            .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
        // Completion order cannot determine a credit number. The retained
        // label identifies the configured phase whose issuance metadata owns it.
        let phase_index = self
            .labels
            .borrow()
            .get(&credit.turn_uuid)
            .and_then(|label| label.execution_phase_index);
        ingest.session_num = usize::try_from(credit.id)
            .ok()
            .map_or(credit.id, |within| self.session_num(within, phase_index));
        if ingest.admit_ns.is_some() {
            ingest.admit_ns = Some(credit.admit_ns().saturating_sub(self.origin_ns));
        }
        let output = if self.selected_outputs.is_some() {
            self.outputs
                .borrow_mut()
                .get_mut(&credit.turn_uuid)
                .map(CapturedModelOutput::take_selected_capture)
                .unwrap_or_default()
        } else if include_output {
            self.outputs
                .borrow()
                .get(&credit.turn_uuid)
                .cloned()
                .unwrap_or_default()
        } else {
            let retry_of = self
                .outputs
                .borrow()
                .get(&credit.turn_uuid)
                .and_then(|output| output.retry_of)
                .or_else(|| self.retry_links.borrow().get(&credit.turn_uuid).copied());
            let mut output = CapturedModelOutput::default();
            output.retry_of = retry_of;
            output
        };
        Some(CapturedRecord {
            uuid: credit.turn_uuid,
            x_correlation_id: credit.x_correlation_id.clone(),
            output,
            raw: None,
            ingest,
        })
    }

    pub fn configure_completion_records(
        &self,
        sink: Rc<dyn aiperf_results::records::writers::CompletedRecordSink>,
    ) {
        *self.completion_records.borrow_mut() = Some(Rc::new(
            crate::kernel::completion_records::CompletionRecords::new(sink),
        ));
    }

    async fn reserve_completion_record(
        &self,
        uuid: Uuid,
        cancellation: Option<&tokio_util::sync::CancellationToken>,
    ) -> bool {
        let completion = self.completion_records.borrow().clone();
        match completion {
            Some(completion) => completion.reserve(uuid, cancellation).await,
            None => true,
        }
    }

    pub fn publish_completed_record(&self, credit: &IssuedCredit) {
        let completion = self.completion_records.borrow().clone();
        if let Some(completion) = completion {
            completion.publish(credit.turn_uuid, |ordinal| {
                self.completed_suite_row(credit, ordinal)
            });
        }
    }

    fn completed_suite_row(
        &self,
        credit: &IssuedCredit,
        ordinal: usize,
    ) -> Option<Result<aiperf_results::records::writers::EvalRunRecordRow>> {
        // Completion delivery and live consumers share a non-consuming snapshot.
        // The worker record and finalization witnesses remain authoritative.
        let mut ingest = self.live_records.borrow().get(&credit.turn_uuid)?.clone();
        Some((|| {
            let identities = self.identities.borrow();
            let identity = identities
                .get(ordinal)
                .filter(|identity| identity.ordinal == ordinal)
                .or_else(|| {
                    identities
                        .iter()
                        .find(|identity| identity.ordinal == ordinal)
                })
                .ok_or_else(|| anyhow!("completion record has no retained dispatch identity"))?;
            ensure!(
                identity.uuid == credit.turn_uuid,
                "completion record identity mismatch"
            );
            let labels = self.labels.borrow();
            let dispatch_within = identity
                .dispatch_within
                .or_else(|| {
                    labels
                        .get(&identity.uuid)
                        .map(|label| usize::try_from(label.credit_id).unwrap_or(usize::MAX))
                })
                .unwrap_or(ordinal);
            let issued_offset_ns = credit.admit_ns().saturating_sub(self.origin_ns);
            self.patch_joined_metadata(
                ordinal,
                identity,
                &labels,
                Some(issued_offset_ns),
                dispatch_within,
                &mut ingest,
            )?;
            ingest.context_overflow = self
                .context_overflow
                .borrow()
                .get(&identity.uuid)
                .copied()
                .unwrap_or(false);
            ingest.context_overflow_skip = self.skips_context_overflow(&ingest);
            ingest.error_details = self
                .error_details
                .borrow()
                .get(&identity.uuid)
                .cloned()
                .or(ingest.error_details.take())
                .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
            let mut output = CapturedModelOutput::default();
            output.retry_of = self
                .outputs
                .borrow()
                .get(&identity.uuid)
                .and_then(|output| output.retry_of)
                .or_else(|| self.retry_links.borrow().get(&identity.uuid).copied());
            let record = CapturedRecord {
                uuid: identity.uuid,
                x_correlation_id: identity.x_correlation_id.clone(),
                output,
                raw: None,
                ingest,
            };
            Ok(aiperf_results::records::writers::EvalRunRecordRow::from_eval_node(&record))
        })())
    }

    /// Finalize the actual retained capture for an external pipeline proof.
    #[cfg(feature = "test-util")]
    pub fn finish_for_probe(
        &self,
        issued_times: &HashMap<Uuid, i64>,
        drained: Vec<(Uuid, RecordIngest)>,
    ) -> Result<Vec<CapturedRecord>> {
        self.finish(issued_times, drained)
    }

    /// Join per-worker drained records to dispatch identities and produce the
    /// coordinator's captured records in dispatch order.
    ///
    /// Worker observers accumulate per-worker in dense-local order, so a record's
    /// drain slot is meaningless globally. Keyed on each record's true drain
    /// `Uuid` (never `correlation_id`, which aggregate-only mode blanks), this:
    ///
    /// 1. resolves each identity to its worker record, or synthesizes a fallback
    ///    record for an identity that failed before any worker touched it;
    /// 2. stamps `request_index` to the identity's global dispatch ordinal so the
    ///    downstream re-ingest lands each record at a unique, dense dispatch-ordered
    ///    slot;
    /// 3. patches `phase`/`session_num`/`admit_ns` from the coordinator-owned
    ///    label, preserving the credit-latency time base.
    pub fn finish(
        &self,
        issued_times: &HashMap<Uuid, i64>,
        drained: Vec<(Uuid, RecordIngest)>,
    ) -> Result<Vec<CapturedRecord>> {
        // Scheduled callers must settle placement before finalization. The
        // agent plane also calls finish, but stages no issue slots. A credit
        // that never began has no identity to join or slot custody to retain.
        self.pending_dispatch_slots.borrow_mut().clear();
        if let Some(completion) = self.completion_records.borrow().as_ref() {
            completion.clear();
        }
        let identities = self.identities.borrow();
        let labels = self.labels.borrow();
        let outputs = self.outputs.borrow();
        let mut raw_exchanges = self.raw_exchanges.take();
        let mut pending_requests = self.pending_requests.take();

        // Phase-cancelled turns produce no record: their identities keep their
        // dispatch ordinals (survivors are never renumbered) but emit no row,
        // and any worker record drained for them is dropped unjoined.
        let discarded = self.discarded.borrow();
        let mut kept: Vec<(usize, &CaptureIdentity)> = identities
            .iter()
            .map(|identity| (identity.ordinal, identity))
            .filter(|(_, identity)| !discarded.contains(&identity.uuid))
            .collect();
        kept.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        ensure!(
            kept.windows(2).all(|pair| pair[0].0 != pair[1].0),
            "capture contains duplicate dispatch ordinals"
        );
        let drained = drained
            .into_iter()
            .filter(|(uuid, _)| !discarded.contains(uuid))
            .collect();
        let mut records_by_uuid = self.resolve_records_by_uuid(
            kept.iter().map(|(_, identity)| *identity),
            &labels,
            drained,
        )?;

        // Emit survivors in dispatch order using their original flat and
        // phase-local positions; cancellation must not change either identity.
        let records = kept
            .into_iter()
            .map(|(ordinal, identity)| {
                // Original issuance, not survivor counts or settlement phase,
                // owns the slot. Direct measurement-only callers can supply it
                // through the terminal credit label; an unlabelled direct turn
                // uses its flat dispatch position.
                let dispatch_within = identity
                    .dispatch_within
                    .or_else(|| {
                        labels
                            .get(&identity.uuid)
                            .map(|label| usize::try_from(label.credit_id).unwrap_or(usize::MAX))
                    })
                    .unwrap_or(ordinal);
                let mut ingest = records_by_uuid.remove(&identity.uuid).ok_or_else(|| {
                    anyhow!(
                        "captured request {} produced no native metric record",
                        identity.uuid
                    )
                })?;
                self.patch_joined_ingest(
                    ordinal,
                    identity,
                    &labels,
                    issued_times,
                    dispatch_within,
                    &mut ingest,
                )?;
                let mut output = outputs.get(&identity.uuid).cloned().unwrap_or_default();
                output.retry_of = output
                    .retry_of
                    .or_else(|| self.retry_links.borrow_mut().remove(&identity.uuid));
                Ok(CapturedRecord {
                    uuid: identity.uuid,
                    x_correlation_id: identity.x_correlation_id.clone(),
                    output,
                    raw: raw_exchanges
                        .remove(&identity.uuid)
                        .or_else(|| pending_requests.remove(&identity.uuid)),
                    ingest,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.error_details.borrow_mut().clear();
        Ok(records)
    }

    /// Fold one completed fold-and-drop turn's record into the streaming
    /// accumulator and drop it, keeping peak memory O(sketch)/O(scalars) rather than
    /// O(full records).
    ///
    /// Applies the coordinator-owned fields the finish-time join would apply —
    /// `phase` (the worker defaults every record, warmup included, to Profiling),
    /// `session_num`, and the credit-issued `admit_ns` (bit-equal to the finish
    /// path's `issued_offset_ns` because the run origin equals every phase's start).
    /// In exact-fold `request_index` is `Some` (the turn's dense absolute dispatch
    /// ordinal), so the record's row lands at the same absolute slot as retained-record
    /// execution and exact percentiles/timeslices/series are byte-identical; in
    /// sketch it is `None` (the sketch store ignores it).
    ///
    /// Sketch approximate-memory contract: the sketch (t-digest percentiles, Welford
    /// mean/M2, and the float running sums) is order-independent only up to a few
    /// ULPs, and this folds in *completion* order rather than the finish path's
    /// *dispatch* order. So percentiles, means, and float sums drift a few ULPs —
    /// below display precision — and lose exact run-to-run reproducibility, while
    /// counts, min/max, and integer sums stay bit-identical. Exact-fold does NOT drift:
    /// coordinator rows occupy their dispatch slots; detached processors keep dense
    /// local rows with an absolute ordinal map until final merge restores those slots.
    /// Reductions therefore see the same dispatch-order columns. That sketch drift is
    /// the accepted price of bounded memory; a reorder buffer would be O(records).
    pub fn fold_streaming(
        &self,
        mut ingest: RecordIngest,
        phase: MetricsPhase,
        identity: &PhaseIdentity,
        has_credit_timestamp: bool,
        request_index: Option<usize>,
        credit: &IssuedCredit,
    ) -> Result<()> {
        let admit_ns =
            has_credit_timestamp.then(|| credit.admit_ns().saturating_sub(self.origin_ns));
        // The run-wide dispatch ordinal, which `request_index` deliberately is NOT on
        // this path: a shard numbers its own store rows `0..N_shard` so the shard
        // stores concatenate, and `W` shards would each claim ordinal 0. The issuer
        // maps this shard's phase-local dispatch index onto its own residue class of
        // the run's `0..total` slot space, so the union over shards (and worker groups) is
        // dense and collision-free.
        //
        // The issue hook retains the authored-phase dispatch slot independently
        // of concrete credit-number resets and cancellation. With one credit
        // sequence per authored phase it equals credit.id.
        // Both fold modes retain cumulative `flat_local` identity until settlement
        // after begin. Pre-begin recorded fallbacks have no such identity; ordinary
        // folds preserve None, while accuracy sketch export requires it and rejects
        // that settlement rather than inventing accuracy request metadata.
        // Sketch consumes it here without assigning a metric row; exact-fold's
        // processor already consumed it into `request_index`. This is the same
        // begin-time position that retained capture uses for completion ties.
        // `session_num` is that credit id placed on the phase's slot across shards
        // and worker groups (`RunCapture::session_num`), so per-thread counters
        // never collide and earlier phases never shift it.
        let mut session_num = credit.id;
        // Accuracy sketch export needs the real run-global identity, but must not
        // turn its sketch store into exact per-record metric columns.
        let flat_local = if self.accuracy_processor.borrow().is_some() {
            Some(
                self.take_fold_ordinal(credit.turn_uuid)
                    .ok_or_else(|| anyhow!("accuracy sketch request has no dispatch ordinal"))?,
            )
        } else {
            request_index.or_else(|| self.take_fold_ordinal(credit.turn_uuid))
        };
        let phase_base = self
            .phase_ordinal_bases
            .get(identity.phase_name.as_str())
            .copied()
            .unwrap_or(0);
        let within = usize::try_from(credit.id).ok();
        let dispatch_within = self
            .pending_dispatch_slots
            .borrow_mut()
            .remove(&credit.turn_uuid)
            .or(within);
        // Cancellation before placement and capability rejection before `begin`
        // still settle a recorded fallback, but have no begin-time global key.
        // Preserve that absence (None sorts first at equal end_ns), never a stale
        // worker-supplied key mixed with coordinator-stamped error identities.
        let assigned = self.assigned_issues.borrow_mut().remove(&credit.turn_uuid);
        if let Some(assigned) = assigned {
            ensure!(
                assigned.phase == phase && assigned.identity == *identity,
                "record phase differs from its capture issue"
            );
            ingest.global_dispatch_index = assigned.global_ordinal;
            session_num = assigned.session_num;
        } else {
            ingest.global_dispatch_index = flat_local.zip(dispatch_within).map(|(flat, within)| {
                self.issuance
                    .global_ordinal(flat, phase_base, within, Some(identity.phase_index))
            });
            if let Some(within) = within {
                session_num = self.session_num(within, Some(identity.phase_index));
            }
        }
        self.fold_record(
            ingest,
            credit.turn_uuid,
            &credit.x_correlation_id,
            phase,
            identity.authored_phase_index,
            identity
                .authored_phase_index
                .map(|_| identity.phase_name.clone()),
            Some(Cow::Borrowed(match identity.phase_kind {
                PhaseKind::Warmup => "warmup",
                PhaseKind::Profiling => "profiling",
            })),
            identity.profiling_index,
            session_num,
            admit_ns,
            request_index,
        )
    }

    /// Stamp coordinator-owned fields onto one completed record and process it into
    /// the streaming accumulator. Transfer any artifact capture to the writer queue,
    /// which owns it until processing; retain errored/canceled records locally for
    /// [`group_record_errors`]. The primitive both sketch and exact-fold paths share;
    /// taking the fields directly (not an [`IssuedCredit`]) keeps it unit-testable
    /// in isolation.
    ///
    /// `request_index` overwrites the worker's dense-local slot with the absolute
    /// dispatch ordinal in exact-fold; passing `None` (sketch) leaves the worker value
    /// untouched, which the sketch store ignores.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_record(
        &self,
        mut ingest: RecordIngest,
        uuid: Uuid,
        x_correlation_id: &str,
        phase: MetricsPhase,
        phase_index: Option<usize>,
        phase_name: Option<String>,
        phase_kind: Option<Cow<'static, str>>,
        profiling_index: Option<usize>,
        session_num: u64,
        admit_ns: Option<i64>,
        request_index: Option<usize>,
    ) -> Result<()> {
        ingest.phase = phase;
        ingest.phase_index = phase_index;
        ingest.phase_name = phase_name;
        ingest.phase_kind = phase_kind;
        ingest.profiling_index = profiling_index;
        ingest.session_num = session_num;
        ingest.admit_ns = admit_ns;
        if let Some(processor) = self.accuracy_processor.borrow().as_ref() {
            processor.stage_request_metadata(uuid, &ingest)?;
        }
        if let Some(row) = request_index {
            ingest.request_index = Some(row);
        }
        // Joined here (rather than left to the raw-exchange removal below) because
        // classification must land before `process_record` folds the metric, and
        // `raw_exchanges` is only ever populated when `raw_enabled` -- context_overflow
        // is tracked separately precisely so this path works with raw retention off.
        // The operation sample already owns its exclusion witness.
        ingest.context_overflow = self
            .context_overflow
            .borrow_mut()
            .remove(&uuid)
            .unwrap_or(false);
        ingest.context_overflow_skip = self.skips_context_overflow(&ingest);
        ingest.error_details = self
            .error_details
            .borrow_mut()
            .remove(&uuid)
            .or(ingest.error_details.take())
            .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
        if let Some(lookup) = &self.prefix_cache_lookup {
            lookup.record_into(&mut self.prefix_cache_folded.borrow_mut(), &ingest)?;
        }
        if let Some(errors) = self.summary_errors.borrow_mut().as_mut()
            && let Some((key, entry)) = MetricsAccumulator::classify_error_summary_record(&ingest)
        {
            if let Some(reports) = self.processor_reports.borrow().upgrade() {
                // Only coordinator residuals fold here in processor mode. They
                // never owed a READY and join synchronously at fallback capture.
                reports.record_residual_error(uuid)?;
            }
            errors.push(super::capture_service::error_order::ErrorSummaryRecord {
                uuid,
                key,
                entry,
            });
        }
        let record_values = {
            let mut accumulator = self.accumulator.borrow_mut();
            let project_values = self
                .record_lane
                .as_ref()
                .is_some_and(|lane| lane.has_records_writer());
            if self.dense_processor_fold.get() {
                accumulator.process_record_at_ordinal(
                    &ingest,
                    request_index.context("exact processor record lacks assigned ordinal")?,
                    project_values,
                )?
            } else if project_values {
                accumulator.process_record_and_project_values(&ingest)
            } else {
                accumulator.process_record(&ingest);
                None
            }
        };
        // A skipped context overflow still streams its raw/outputs rows (the lane
        // withholds the records-side rows) but is not retained for error grouping.
        let errored = (ingest.errored || ingest.canceled) && !ingest.context_overflow_skip;
        // Materialize a CapturedRecord only when something consumes it: the streaming
        // artifact lane writes every record's rows and the error grouping retains
        // errored records. The raw HTTP exchange captured for this uuid is pulled out
        // here (present only when `raw_path` is enabled) so raw.jsonl and the error
        // classification see the same transport facts the retain path does; the drop
        // keeps `raw_exchanges` bounded to in-flight work.
        let raw = self
            .raw_exchanges
            .borrow_mut()
            .remove(&uuid)
            .or_else(|| self.pending_requests.borrow_mut().remove(&uuid));
        if self.record_lane.is_some()
            || self.has_request_checkpoint()
            || self.selected_outputs.is_some()
            || self.residual_outputs.borrow().is_some()
            || errored
        {
            // Remove the local text staging entry so the capture owns the model
            // output for outputs.json. An accepted writer queue retains that text
            // until processing; records/raw/CSV rows never read model-output fields,
            // so the default is byte-safe when outputs.json is not requested.
            let mut output = self.outputs.borrow_mut().remove(&uuid).unwrap_or_default();
            output.retry_of = output
                .retry_of
                .or_else(|| self.retry_links.borrow_mut().remove(&uuid));
            let mut captured = CapturedRecord {
                uuid,
                x_correlation_id: x_correlation_id.to_string(),
                output,
                raw,
                ingest,
            };
            if self.has_request_checkpoint()
                && let Some(checkpoint) = &self.request_checkpoint
                && let Err(error) = checkpoint.write_with_values(&captured, record_values.as_ref())
            {
                tracing::warn!(%error, "request checkpoint stream failed; continuing canonical record export");
                self.request_checkpoint_failed.set(true);
            }
            if let Some(selected) = &self.selected_outputs
                && let Err(rejected) = selected.submit(&mut captured)
            {
                if errored {
                    self.streaming_errored.borrow_mut().push(captured);
                }
                return Err(rejected.failure.into());
            }
            if let Some(lane) = &self.record_lane {
                // Native sees only the post-selected capture. Preserve error
                // evidence locally while transferring ordinary writer ownership.
                let retained = errored.then(|| captured.clone());
                match lane.submit(captured, record_values) {
                    Ok(_) => {
                        if let Some(captured) = retained {
                            self.streaming_errored.borrow_mut().push(captured);
                        }
                    }
                    Err(rejected) => {
                        let RejectedRecord {
                            failure,
                            captured,
                            record_values,
                        } = *rejected;
                        drop(record_values);
                        if errored {
                            self.streaming_errored.borrow_mut().push(captured);
                        }
                        return Err(failure.into());
                    }
                }
            } else if let Some(residual) = self.residual_outputs.borrow_mut().as_mut() {
                if errored {
                    self.streaming_errored.borrow_mut().push(captured.clone());
                }
                residual.push(captured);
            } else if errored {
                self.streaming_errored.borrow_mut().push(captured);
            }
        } else {
            self.outputs.borrow_mut().remove(&uuid);
            self.retry_links.borrow_mut().remove(&uuid);
        }
        Ok(())
    }

    fn require_selected_terminal_record(
        &self,
        available: bool,
        uuid: Uuid,
        terminal: ReplayTerminalStatus,
    ) -> Result<()> {
        if !available
            && terminal == ReplayTerminalStatus::Completed
            && let Some(selected) = &self.selected_outputs
        {
            selected.abort();
            self.outputs.borrow_mut().remove(&uuid);
            anyhow::bail!("selected outputs completed request lacks authoritative worker record");
        }
        Ok(())
    }

    /// Remove one metrics-only turn's staged worker record for the phase
    /// processor's fold. Worker dispatch errors retain their terminal record;
    /// failures before measurement, worker loss and abandoned cancellations have
    /// no staged record, so the processor synthesizes one instead.
    pub fn take_streaming_record(&self, uuid: Uuid) -> Option<RecordIngest> {
        self.live_records.borrow_mut().remove(&uuid)
    }

    /// Synthesize the record for a metrics-only turn the worker never staged — a
    /// dispatch that failed or was canceled before completion.
    ///
    /// Built exactly as [`resolve_records_by_uuid`]'s finish-time fallback: a
    /// one-shot [`NativeMetricsObserver`] fed the same arrival/terminal/response
    /// facts (from `credit` and `outcome`), so the errored/canceled flag,
    /// `ErrorRequestCount`, and error grouping match the exact and retained paths.
    /// `fold_streaming` then applies phase/session/admit. The record is flagged
    /// `synthesized_pre_transport` so record rows omit `root_correlation_id`
    /// exactly like the pinned oracle's pre-transport error paths.
    pub fn synthesize_streaming_fallback(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> RecordIngest {
        let fallback = NativeMetricsObserver::new(
            self.clock.clone(),
            self.origin_ns,
            self.metrics_config.clone(),
        );
        let arrival_ns = self.clock.now_ns().saturating_sub(self.origin_ns);
        fallback.register_metadata(credit.turn_uuid, self.credit_metadata(credit));
        fallback.on_arrival(
            credit.turn_uuid,
            arrival_ns,
            credit.input_length,
            credit.max_output_tokens,
        );
        fallback.on_terminal(credit.turn_uuid, outcome.terminal);
        fallback.record_response(
            credit.turn_uuid,
            NativeResponseMetadata {
                start_ns: Some(outcome.start_ns),
                end_ns: Some(outcome.end_ns),
                ..NativeResponseMetadata::default()
            },
        );
        let mut ingest = fallback
            .finish_with_records()
            .records
            .into_iter()
            .find_map(|(uuid, ingest)| (uuid == credit.turn_uuid).then_some(ingest))
            .unwrap_or_else(|| {
                // Defensive: the observer always yields the record it was just fed;
                // fall back to a minimal terminal record rather than panicking.
                let mut ingest = RecordIngest::minimal(
                    outcome.start_ns,
                    outcome.end_ns,
                    MetricsPhase::Profiling,
                );
                ingest.errored = matches!(
                    outcome.terminal,
                    ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
                );
                ingest.canceled = outcome.terminal == ReplayTerminalStatus::Canceled;
                ingest.outside_slice = credit.outside_slice;
                ingest.slice_lane = credit.slice_lane;
                ingest
            });
        // This record stands in for a turn that failed before the worker staged
        // it; the pinned oracle's pre-transport error paths never stamp
        // `root_correlation_id`, so the export rows omit the field identically.
        ingest.synthesized_pre_transport = true;
        // The empty synthetic trace is not an observed zero-token response.
        // The observer's own empty-frame-log rule already yields absence; this
        // is the capture-boundary guard that keeps it true if that rule moves.
        ingest.tokens.output = None;
        ingest
    }

    /// Enable the small error-only evidence lane before any processor fold.
    pub fn track_summary_errors(&self) {
        if self.folds_records() {
            *self.summary_errors.borrow_mut() = Some(Vec::new());
        }
    }

    pub fn take_summary_errors(
        &self,
    ) -> Vec<super::capture_service::error_order::ErrorSummaryRecord> {
        self.summary_errors
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Move the streaming accumulator and its retained errored records out for the
    /// finalize, leaving a fresh empty accumulator behind so the capture stays
    /// reusable. The sharded path ships the returned accumulator as its shard
    /// partition; the single-thread path merges it into the report accumulator.
    pub fn take_streamed(&self) -> (MetricsAccumulator, Vec<CapturedRecord>) {
        let mut fresh = MetricsAccumulator::with_config(self.metrics_config.clone());
        fresh.set_warns_osl_mismatch(self.accumulator.borrow().warns_osl_mismatch());
        let accumulator = std::mem::replace(&mut *self.accumulator.borrow_mut(), fresh);
        (accumulator, self.streaming_errored.take())
    }

    /// Builds the uuid→record map for the exact-mode finish, synthesizing fallback
    /// records for identities no worker observer produced. (Metrics-only mode folds
    /// each record on completion and synthesizes its own per-turn fallback in
    /// [`RunCapture::synthesize_streaming_fallback`], so it never joins here.)
    pub fn resolve_records_by_uuid<'a>(
        &self,
        identities: impl IntoIterator<Item = &'a CaptureIdentity>,
        labels: &HashMap<Uuid, CaptureLabel>,
        drained: Vec<(Uuid, RecordIngest)>,
    ) -> Result<HashMap<Uuid, RecordIngest>> {
        let identities: Vec<&CaptureIdentity> = identities.into_iter().collect();
        let mut records_by_uuid: HashMap<Uuid, RecordIngest> =
            HashMap::with_capacity(drained.len());
        for (uuid, ingest) in drained {
            ensure!(
                records_by_uuid.insert(uuid, ingest).is_none(),
                "worker drained request {uuid} more than once"
            );
        }
        let missing: Vec<&CaptureIdentity> = identities
            .iter()
            .copied()
            .filter(|identity| !records_by_uuid.contains_key(&identity.uuid))
            .collect();
        if !missing.is_empty() {
            let fallback = NativeMetricsObserver::new(
                self.clock.clone(),
                self.origin_ns,
                self.metrics_config.clone(),
            );
            for identity in &missing {
                let label = labels.get(&identity.uuid);
                let terminal = label
                    .map(|label| label.terminal)
                    .unwrap_or(ReplayTerminalStatus::Failed);
                fallback.register_metadata(identity.uuid, identity.context.metadata.clone());
                fallback.on_arrival(
                    identity.uuid,
                    identity.context.arrival_ns,
                    identity.context.input_length,
                    identity.context.requested_output_length,
                );
                fallback.on_terminal(identity.uuid, terminal);
                let (start_ns, end_ns) = label
                    .map(|label| (label.start_ns, label.end_ns))
                    .unwrap_or_else(|| {
                        let now = self.clock.now_ns();
                        (now, now)
                    });
                fallback.record_response(
                    identity.uuid,
                    NativeResponseMetadata {
                        start_ns: Some(start_ns),
                        end_ns: Some(end_ns),
                        ..NativeResponseMetadata::default()
                    },
                );
            }
            for (uuid, mut ingest) in fallback.finish_with_records().records {
                // Same pre-transport provenance as
                // `synthesize_streaming_fallback`: the pinned oracle omits
                // `root_correlation_id` on these records.
                ingest.synthesized_pre_transport = true;
                // The empty synthetic trace is not an observed zero-token response.
                // Guarded here as at `synthesize_streaming_fallback`.
                ingest.tokens.output = None;
                records_by_uuid.insert(uuid, ingest);
            }
        }
        ensure!(
            records_by_uuid.len() == identities.len(),
            "native record capture finalized {} records for {} dispatched identities",
            records_by_uuid.len(),
            identities.len()
        );
        Ok(records_by_uuid)
    }

    /// Patches one joined record's coordinator-owned fields (phase, session number,
    /// global dispatch ordinal, and admit timestamp) exactly as [`finish`] does.
    pub fn patch_joined_ingest(
        &self,
        ordinal: usize,
        identity: &CaptureIdentity,
        labels: &HashMap<Uuid, CaptureLabel>,
        issued_times: &HashMap<Uuid, i64>,
        dispatch_within: usize,
        ingest: &mut RecordIngest,
    ) -> Result<()> {
        self.patch_joined_metadata(
            ordinal,
            identity,
            labels,
            issued_times.get(&identity.uuid).copied(),
            dispatch_within,
            ingest,
        )?;
        ingest.context_overflow = self
            .context_overflow
            .borrow()
            .get(&identity.uuid)
            .copied()
            .unwrap_or(false);
        ingest.context_overflow_skip = self.skips_context_overflow(ingest);
        ingest.error_details = self
            .error_details
            .borrow()
            .get(&identity.uuid)
            .cloned()
            .or(ingest.error_details.take())
            .map(aiperf_core::model::exchange::measure::ErrorDetails::into_redacted);
        Ok(())
    }

    pub fn patch_joined_metadata(
        &self,
        ordinal: usize,
        identity: &CaptureIdentity,
        labels: &HashMap<Uuid, CaptureLabel>,
        issued_offset_ns: Option<i64>,
        dispatch_within: usize,
        ingest: &mut RecordIngest,
    ) -> Result<()> {
        let has_credit_timestamp = labels
            .get(&identity.uuid)
            .map(|label| label.has_credit_timestamp)
            .unwrap_or(true);
        if let Some(label) = labels.get(&identity.uuid) {
            ingest.phase = label.phase;
            ingest.phase_index = label.phase_index;
            ingest.phase_name = label.phase_name.clone();
            ingest.phase_kind = label.phase_kind.clone();
            ingest.profiling_index = label.profiling_index;
        }
        // The global ordinal uses the original dispatch position within the
        // phase's ordinal-base span, including turns omitted by cancellation. The
        // span is keyed by the authored phase name so two phases sharing a role keep
        // disjoint blocks. The capture's own issue record is authoritative and its
        // `PhaseIdentity` always carries a name; the label is the fallback and
        // carries one only for an authored phase (`authored_phase_index` is set).
        // A missing name or an absent map entry takes the zero base.
        let assigned = self.assigned_issues.borrow();
        let assigned = assigned.get(&identity.uuid);
        let phase_base = assigned
            .map(|assigned| assigned.identity.phase_name.as_str())
            .or(ingest.phase_name.as_deref())
            .and_then(|name| self.phase_ordinal_bases.get(name))
            .copied()
            .unwrap_or(0);
        let execution_phase_index = assigned
            .map(|assigned| assigned.identity.phase_index)
            .or_else(|| {
                labels
                    .get(&identity.uuid)
                    .and_then(|label| label.execution_phase_index)
            });
        let global = assigned
            .and_then(|assigned| assigned.global_ordinal)
            .unwrap_or_else(|| {
                self.issuance.global_ordinal(
                    ordinal,
                    phase_base,
                    dispatch_within,
                    execution_phase_index,
                )
            });
        // On the retained-record path the store row IS the global slot, so the two
        // ordinals coincide; the fold path keeps them distinct (see `fold_streaming`).
        ingest.request_index = Some(global);
        ingest.global_dispatch_index = Some(global);
        // `session_num` is the issuer's own per-configured-phase credit id, which
        // the label retains; it never depends on what earlier phases issued.
        let credit_within = labels.get(&identity.uuid).map_or(dispatch_within, |label| {
            usize::try_from(label.credit_id).unwrap_or(usize::MAX)
        });
        ingest.session_num = assigned.map_or_else(
            || self.session_num(credit_within, execution_phase_index),
            |assigned| assigned.session_num,
        );
        let has_credit_timestamp = assigned.map_or(has_credit_timestamp, |assigned| {
            assigned.has_credit_timestamp
        });
        let issued_offset_ns = assigned
            .map(|assigned| assigned.admit_ns.saturating_sub(self.origin_ns))
            .or(issued_offset_ns);
        ingest.admit_ns = if has_credit_timestamp {
            Some(issued_offset_ns.ok_or_else(|| {
                anyhow!("captured request {} has no issuer timestamp", identity.uuid)
            })?)
        } else {
            None
        };
        Ok(())
    }

    /// The exported `session_num`: the oracle's per-phase credit number,
    /// which restarts per phase and is exported per record. `within` is the
    /// issuing runtime's per-phase credit id; the issuance authority maps it
    /// onto the configured phase's slot across shards and worker groups. A
    /// controller-owned authority reads the separately carried actual credit
    /// index, never a run-global ordinal or an authored request budget.
    fn session_num(&self, within: usize, phase_index: Option<usize>) -> u64 {
        self.issuance.phase_local_ordinal(phase_index, within) as u64
    }

    /// Whether `ingest` takes the AGENTIC_REPLAY context-overflow skip path.
    fn skips_context_overflow(&self, ingest: &RecordIngest) -> bool {
        self.drops_agentic_overflow_records && ingest.context_overflow
    }
}

impl AdaptiveTerminalRecordSource for RunCapture {
    fn on_adaptive_issue(&self, credit: &IssuedCredit) {
        if self.wants_adaptive_record {
            self.adaptive_issued.borrow_mut().insert(credit.turn_uuid);
        }
    }

    fn take_terminal_sample(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> Option<(i64, Option<aiperf_workloads::adaptive::RequestSample>)> {
        let sample = self
            .operation_samples
            .borrow_mut()
            .remove(&credit.turn_uuid);
        let was_issued = self.adaptive_issued.borrow_mut().remove(&credit.turn_uuid);
        let skipped = self.drops_agentic_overflow_records
            && self.context_overflow.borrow().get(&credit.turn_uuid) == Some(&true);
        if skipped
            || sample.as_ref().is_some_and(|sample| sample.is_excluded)
            || self.discarded.borrow().contains(&credit.turn_uuid)
        {
            return None;
        }
        sample
            .map(|sample| (sample.request_started_ns, sample.sample))
            .or_else(|| was_issued.then_some((outcome.start_ns, None)))
    }
}

/// Feeds the original operation's scalar sample after execution credit returns.
/// Count completion, enriched rows and ordinary writer progress are independent.
pub struct AdaptiveSamplerRecordProcessor {
    /// Original operation's terminal sample owner.
    pub source: Rc<dyn AdaptiveTerminalRecordSource>,
    /// Adaptive window sampler receiving each original terminal sample.
    pub sampler: SharedWindowSampler,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for AdaptiveSamplerRecordProcessor {
    fn on_issue(&self, credit: &IssuedCredit) {
        self.source.on_adaptive_issue(credit);
    }

    async fn process(&self, credit: &IssuedCredit, outcome: &TurnDispatchOutcome) -> Result<()> {
        if let Some((started_ns, sample)) = self.source.take_terminal_sample(credit, outcome) {
            self.sampler
                .borrow_mut()
                .on_sample(started_ns, outcome.terminal, sample);
        }
        Ok(())
    }
}

/// Phase-bound processing on the original capture owner.
pub struct CapturePhaseProcessor {
    /// Original run-owned capture.
    pub capture: Rc<RunCapture>,
    /// Metrics phase receiving this record.
    pub phase: MetricsPhase,
    /// Original authored and profiling phase identity.
    pub identity: PhaseIdentity,
    /// Whether dispatch credit already carries the issuance clock.
    pub has_credit_timestamp: bool,
    /// Original optional record consumers.
    pub fanout: Option<Rc<super::live_fanout::LiveFanout>>,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for CapturePhaseProcessor {
    fn on_issue(&self, credit: &IssuedCredit) {
        self.capture
            .unaccepted
            .borrow_mut()
            .insert(credit.turn_uuid);
        self.capture.request_starts.borrow_mut().insert(
            credit.turn_uuid,
            self.has_credit_timestamp.then_some(credit.issued_ns),
        );
        let mut slots = self.capture.dispatch_phase_slots.borrow_mut();
        let slot = if let Some(next) = slots.get_mut(self.identity.phase_name.as_str()) {
            let slot = *next;
            *next += 1;
            slot
        } else {
            slots.insert(self.identity.phase_name.clone(), 1);
            0
        };
        self.capture
            .pending_dispatch_slots
            .borrow_mut()
            .insert(credit.turn_uuid, slot);
        self.capture.assigned_issues.borrow_mut().insert(
            credit.turn_uuid,
            AssignedCaptureFacts {
                phase: self.phase,
                identity: self.identity.clone(),
                has_credit_timestamp: self.has_credit_timestamp,
                issued_ns: credit.issued_ns,
                admit_ns: credit.admit_ns(),
                credit_id: credit.id,
                conversation_id: credit.conversation_id.clone(),
                x_correlation_id: credit.x_correlation_id.clone(),
                request_correlation_id: credit.request_correlation_id.clone(),
                turn_index: credit.turn_index,
                num_turns: credit.num_turns,
                global_ordinal: None,
                session_num: self.capture.session_num(
                    usize::try_from(credit.id).unwrap_or(usize::MAX),
                    Some(self.identity.phase_index),
                ),
            },
        );
    }

    async fn process(&self, credit: &IssuedCredit, outcome: &TurnDispatchOutcome) -> Result<()> {
        if let Some(reports) = self.capture.processor_reports.borrow().upgrade() {
            let result = self.route_processor_terminal(&reports, credit, outcome);
            // Only the context-overflow entry is cleared on every path, success or
            // error. It is read by the residual `process_ready` fold inside the
            // helper (already finished) and by the adaptive sample, which carries
            // its own exclusion witness. The `request_starts`/`unaccepted` cleanup
            // stays inside the helper and runs only on success, unchanged.
            self.capture
                .context_overflow
                .borrow_mut()
                .remove(&credit.turn_uuid);
            return result;
        }
        let mut slots = self.capture.report_slots.borrow_mut();
        if let Some(slot) = slots.get_mut(&credit.turn_uuid) {
            if slot.execution_delivery_failed {
                drop(slots);
                self.capture.discard(credit.turn_uuid);
                bail!("scheduled execution delivery failed independently of its report");
            }
            let settlement = slot.settlement;
            let control = slot.control;
            drop(slots);
            let retry_of = self
                .capture
                .retry_links
                .borrow()
                .get(&credit.turn_uuid)
                .copied();
            return self.capture.accept_disposition(
                RecordDisposition {
                    credit: credit.clone(),
                    // Report capture needs terminal labels, not another copy of
                    // continuation text, chat state or transport payloads.
                    outcome: TurnDispatchOutcome {
                        completion_error: outcome.completion_error,
                        start_ns: outcome.start_ns,
                        end_ns: outcome.end_ns,
                        last_content_ns: outcome.last_content_ns,
                        terminal: outcome.terminal,
                        response_text: String::new(),
                        model_response: Default::default(),
                        chat_capture: None,
                        prompt_tokens: outcome.prompt_tokens,
                        completion_tokens: outcome.completion_tokens,
                        http: Default::default(),
                    },
                    phase: self.phase,
                    identity: self.identity.clone(),
                    has_credit_timestamp: self.has_credit_timestamp,
                    settlement,
                    control,
                    retry_of,
                },
                self.fanout.clone(),
            );
        }
        drop(slots);
        ensure!(
            self.capture
                .unaccepted
                .borrow_mut()
                .remove(&credit.turn_uuid),
            "scheduled terminal lacks its authoritative report obligation"
        );
        let result = self.process_ready(credit, outcome);
        self.capture
            .request_starts
            .borrow_mut()
            .remove(&credit.turn_uuid);
        result
    }
}

impl CapturePhaseProcessor {
    /// Route one terminal to its processor disposition; coordinator-local residue
    /// cleanup belongs to the caller so every early error shares it.
    fn route_processor_terminal(
        &self,
        reports: &CaptureReportPump,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> Result<()> {
        let slot = self
            .capture
            .report_slots
            .borrow_mut()
            .remove(&credit.turn_uuid)
            .context("processor terminal lacks coordinator control obligation")?;
        if slot.execution_delivery_failed {
            reports.route_discard(credit.turn_uuid)?;
            bail!("scheduled execution delivery failed independently of its report");
        }
        let disposition = RecordDisposition {
            credit: credit.clone(),
            outcome: TurnDispatchOutcome {
                completion_error: outcome.completion_error,
                start_ns: outcome.start_ns,
                end_ns: outcome.end_ns,
                last_content_ns: outcome.last_content_ns,
                terminal: outcome.terminal,
                response_text: String::new(),
                model_response: Default::default(),
                chat_capture: None,
                prompt_tokens: outcome.prompt_tokens,
                completion_tokens: outcome.completion_tokens,
                http: Default::default(),
            },
            phase: self.phase,
            identity: self.identity.clone(),
            has_credit_timestamp: self.has_credit_timestamp,
            settlement: slot.settlement,
            control: slot.control,
            // Retry linkage is recorded after successful wire admission,
            // so it may postdate the original Issue envelope.
            retry_of: self
                .capture
                .retry_links
                .borrow_mut()
                .remove(&credit.turn_uuid),
        };
        if let Some(disposition) = reports.route_disposition(disposition)? {
            self.capture
                .unaccepted
                .borrow_mut()
                .remove(&credit.turn_uuid);
            self.process_ready(&disposition.credit, &disposition.outcome)?;
        }
        self.capture
            .request_starts
            .borrow_mut()
            .remove(&credit.turn_uuid);
        self.capture
            .unaccepted
            .borrow_mut()
            .remove(&credit.turn_uuid);
        Ok(())
    }

    fn stamp_phase(&self, ingest: &mut RecordIngest) {
        ingest.phase = self.phase;
        self.identity.record_identity().stamp(ingest);
    }

    pub(super) fn process_ready(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> Result<()> {
        if self.capture.selected_outputs.is_some() {
            self.capture
                .selected_text_authority
                .borrow_mut()
                .remove(&credit.turn_uuid);
        }
        if self.capture.folds_records() {
            // Fold-and-drop mode (sketch or exact-fold): fold this turn's record into
            // the streaming accumulator and drop it.
            let ingest = self.capture.take_streaming_record(credit.turn_uuid);
            self.capture.require_selected_terminal_record(
                ingest.is_some(),
                credit.turn_uuid,
                outcome.terminal,
            )?;
            let mut ingest = ingest
                .unwrap_or_else(|| self.capture.synthesize_streaming_fallback(credit, outcome));
            self.stamp_phase(&mut ingest);
            ingest.admit_ns = self
                .has_credit_timestamp
                .then(|| credit.admit_ns().saturating_sub(self.capture.origin_ns));
            // Mid-run cache-reporting hint: the fold path always has the
            // authoritative ingest in hand.
            self.capture.hint_cache_reporting(&ingest);
            // Feed every live consumer from the authoritative ingest.
            if let Some(fanout) = &self.fanout {
                let view = super::live_fanout::RecordView {
                    execution_phase_index: Some(self.identity.phase_index),
                    ingest: &ingest,
                    output: None,
                    raw: None,
                    dispatch_ordinal: self
                        .capture
                        .assigned_issues
                        .borrow()
                        .get(&credit.turn_uuid)
                        .and_then(|assigned| assigned.global_ordinal)
                        .or_else(|| {
                            self.capture
                                .fold_dispatch_ordinals
                                .borrow()
                                .get(&credit.turn_uuid)
                                .copied()
                        }),
                    uuid: credit.turn_uuid,
                    x_correlation_id: &credit.x_correlation_id,
                };
                fanout.on_record(&view)?;
            }
            let request_index = if self.capture.exact_fold {
                self.capture.take_fold_ordinal(credit.turn_uuid)
            } else {
                None
            };
            self.capture.fold_streaming(
                ingest,
                self.phase,
                &self.identity,
                self.has_credit_timestamp,
                request_index,
                credit,
            )?;
            return Ok(());
        }
        // Retained-record path.
        self.capture.label(
            credit,
            self.phase,
            &self.identity,
            self.has_credit_timestamp,
            outcome,
        );
        // Operation terminal observation can precede READY delivery. Publish only
        // after their join owns the real worker ingest, never from scalar settlement.
        // An interrupted request has no returned physical completion to publish.
        if outcome.terminal != ReplayTerminalStatus::Canceled {
            self.capture.publish_completed_record(credit);
        } else if let Some(completion) = self.capture.completion_records.borrow().as_ref() {
            completion.discard(credit.turn_uuid);
        }
        // Feed every live consumer (live sinks and heartbeat) from the
        // authoritative retained record.
        if self.fanout.is_some()
            || self.capture.selected_outputs.is_some()
            || self.capture.has_request_checkpoint()
        {
            // Only a consumer that materializes the whole record (a live sink, a
            // record lane, or a forwarded projection that declared output text)
            // reads this snapshot's model output; aggregate folds and heartbeats
            // take its ingest facts alone, so they must not pay for a per-record
            // copy of the response text.
            let include_output = self.capture.selected_outputs.is_some()
                || self
                    .fanout
                    .as_ref()
                    .is_some_and(|fanout| fanout.consumes_retained_record());
            let record = self.capture.snapshot_live_with(credit, include_output);
            self.capture.require_selected_terminal_record(
                record.is_some(),
                credit.turn_uuid,
                outcome.terminal,
            )?;
            let needs_fallback =
                self.capture.selected_outputs.is_some() || self.capture.has_request_checkpoint();
            let record = record.or_else(|| {
                needs_fallback.then(|| {
                    let output = if self.capture.selected_outputs.is_some() {
                        self.capture
                            .outputs
                            .borrow_mut()
                            .get_mut(&credit.turn_uuid)
                            .map(CapturedModelOutput::take_selected_capture)
                            .unwrap_or_default()
                    } else {
                        CapturedModelOutput::default()
                    };
                    let mut ingest = self.capture.synthesize_streaming_fallback(credit, outcome);
                    ingest.session_num =
                        usize::try_from(credit.id).ok().map_or(credit.id, |within| {
                            self.capture
                                .session_num(within, Some(self.identity.phase_index))
                        });
                    CapturedRecord {
                        uuid: credit.turn_uuid,
                        x_correlation_id: credit.x_correlation_id.clone(),
                        output,
                        raw: None,
                        ingest,
                    }
                })
            });
            if let Some(mut record) = record {
                let identities = self.capture.identities.borrow();
                let identity = self
                    .capture
                    .identity_index
                    .borrow()
                    .get(&credit.turn_uuid)
                    .and_then(|index| identities.get(*index))
                    .context("retained checkpoint missing capture identity")?;
                let ordinal = usize::try_from(credit.id).unwrap_or(usize::MAX);
                let labels = self.capture.labels.borrow();
                self.capture.patch_joined_ingest(
                    ordinal,
                    identity,
                    &labels,
                    &HashMap::new(),
                    ordinal,
                    &mut record.ingest,
                )?;
                drop(labels);
                drop(identities);
                if self.capture.has_request_checkpoint()
                    && let Some(checkpoint) = &self.capture.request_checkpoint
                    && let Err(error) = checkpoint.write(&record)
                {
                    tracing::warn!(%error, "request checkpoint stream failed; continuing canonical record export");
                    self.capture.request_checkpoint_failed.set(true);
                }
                if let Some(selected) = &self.capture.selected_outputs {
                    selected
                        .submit(&mut record)
                        .map_err(|rejected| rejected.failure)?;
                }
                if let Some(fanout) = &self.fanout {
                    // Native consumers retain the joined response and separate
                    // reasoning; the selected-only flat string is already consumed.
                    self.capture.hint_cache_reporting(&record.ingest);
                    let raw_exchanges = self.capture.raw_exchanges.borrow();
                    let raw = raw_exchanges.get(&credit.turn_uuid);
                    let view = super::live_fanout::RecordView {
                        execution_phase_index: Some(self.identity.phase_index),
                        ingest: &record.ingest,
                        output: Some(&record.output),
                        raw,
                        dispatch_ordinal: self
                            .capture
                            .assigned_issues
                            .borrow()
                            .get(&credit.turn_uuid)
                            .and_then(|assigned| assigned.global_ordinal)
                            .or(record.ingest.global_dispatch_index),
                        uuid: record.uuid,
                        x_correlation_id: &record.x_correlation_id,
                    };
                    fanout.on_record(&view)?;
                }
            }
        }
        Ok(())
    }
}

/// Dispatcher composed over the original execution, capture and report owners.
pub struct ConfiguredDispatcher {
    /// Execution owner used for dispatch and shutdown.
    pub execution_backend: Rc<dyn RequestExecutor>,
    /// Run-owned report receiver and sealed cohort.
    pub reports: Rc<CaptureReportPump>,
    /// The centralized credit protocol over `execution_backend`: its own
    /// placement transport, or a labelled unsupported-placement fault carrier.
    /// Private, so every dispatcher is composed through a constructor rather
    /// than by assigning the field.
    credits: Rc<dyn aiperf_core::request_execution::credit::CreditTransport>,
    pub model: String,
    pub capture: Rc<RunCapture>,
}

#[async_trait(?Send)]
impl TurnDispatcher for ConfiguredDispatcher {
    async fn finish_reports(&self) -> Result<()> {
        self.reports.finish_reports().await
    }

    fn record_retry_link(&self, uuid: Uuid, retry_of: Uuid) {
        self.capture.retry_links.borrow_mut().insert(uuid, retry_of);
    }

    fn close_session(&self, session_id: &str) {
        // Through the credit transport, which releases both the router's
        // sticky binding and the owning worker's session state.
        self.credits.close_session(session_id);
    }

    fn discard_turn(&self, turn_uuid: Uuid) {
        if self.reports.has_processors() {
            if let Err(error) = self.reports.route_discard(turn_uuid) {
                self.reports.fail_processor_routing(error);
            }
        } else {
            self.capture.discard(turn_uuid);
        }
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        self.execution_backend.inference_dimensions(turn)
    }

    fn supports_transport_start(&self) -> bool {
        // The native HTTP execution path reports the captured client HTTP start
        // from the endpoint-dispatch record-start boundary.
        self.execution_backend.supports_transport_start()
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.reports.start()?;
        let uuid = turn.uuid;
        self.capture.reserve_completion_record(uuid, None).await;
        // `begin` runs on the coordinator thread before backend dispatch, so its
        // push order is the worker-count-independent global dispatch ordinal.
        // It returns the measured context the worker registers locally; the
        // runner's native-v2 report is then produced from the drained worker
        // records, not a single coordinator observer. The ScheduledRuntime's own
        // observer (`_observer`) is still computed and discarded by the runner.
        let mut context = self.prepare_context(&turn)?;
        context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
        let measured = self
            .execution_backend
            .execute_turn_measured(turn, &self.model, context, on_first_token)
            .await;
        self.capture.capture_terminal_dispatch(uuid, measured)
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.reports.start()?;
        let uuid = turn.uuid;
        if !self
            .capture
            .reserve_completion_record(uuid, Some(&cancellation))
            .await
        {
            return Ok(None);
        }
        let mut context = self.prepare_context(&turn)?;
        context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
        let measured = self
            .execution_backend
            .execute_turn_measured_cancellable(
                turn,
                &self.model,
                context,
                on_first_token,
                cancellation,
            )
            .await;
        self.capture
            .capture_terminal_dispatch(uuid, measured)
            .map(Some)
    }

    async fn dispatch_turn_with_start(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.reports.start()?;
        let uuid = turn.uuid;
        self.capture.reserve_completion_record(uuid, None).await;
        let mut context = self.prepare_context(&turn)?;
        context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
        let measured = self
            .execution_backend
            .execute_turn_measured_with_start(
                turn,
                &self.model,
                context,
                on_first_token,
                on_transport_start,
            )
            .await;
        self.capture.capture_terminal_dispatch(uuid, measured)
    }

    async fn dispatch_turn_cancellable_with_start(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.reports.start()?;
        let uuid = turn.uuid;
        if !self
            .capture
            .reserve_completion_record(uuid, Some(&cancellation))
            .await
        {
            return Ok(None);
        }
        let mut context = self.prepare_context(&turn)?;
        context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
        let measured = self
            .execution_backend
            .execute_turn_measured_cancellable_with_start(
                turn,
                &self.model,
                context,
                on_first_token,
                on_transport_start,
                cancellation,
            )
            .await;
        self.capture
            .capture_terminal_dispatch(uuid, measured)
            .map(Some)
    }

    fn credit_transport(
        &self,
    ) -> Option<&dyn aiperf_workloads::scheduling::scheduled::TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnCreditTransport for ConfiguredDispatcher {
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: aiperf_core::request_execution::credit::CreditCancellation,
        responses: aiperf_core::request_execution::credit::CreditResponses,
    ) -> Result<()> {
        self.reports.start()?;
        ensure!(
            !responses.is_requested() || self.execution_backend.supports_response_streaming(),
            "selected execution placement does not stream live response frames"
        );
        // `begin` still runs here, on the coordinator, in issuance order: it is
        // what fixes the worker-count-independent global dispatch ordinal. Only
        // the AWAIT moves to the worker. On a synchronous send failure, scheduled
        // placement settles the issued credit through the recorded terminal path;
        // that consumes the fold identity and preserves the dispatch error. Do not
        // discard here: doing so would suppress that error. A direct caller that
        // never settles or discards a begun turn retains it until capture teardown.
        self.validate_context(&turn)?;
        let (mut context, issue) = if self.reports.has_processors() {
            let mut issue = self.capture.issue(&turn);
            issue.context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
            let context = issue.context.clone();
            let custody = self.reports.processor_issue(issue)?;
            // Only scalar/control state remains here. Payload and assigned capture
            // facts stay in the original envelope until placement forwards it.
            self.capture.report_slots.borrow_mut().insert(
                turn.uuid,
                ScheduledReportSlot {
                    demand: context.report,
                    ready: false,
                    execution_delivery_failed: false,
                    settlement: None,
                    control: None,
                    acknowledgement: None,
                    receipt: None,
                    terminal: None,
                },
            );
            (context, Some(custody))
        } else {
            (self.prepare_context(&turn)?, None)
        };
        context.metadata.dimensions = self.execution_backend.inference_dimensions(&turn);
        let uuid = turn.uuid;
        let turn = PreparedTurn::from_turn(turn, &self.model);
        let credit = aiperf_core::request_execution::credit::RoutedCredit {
            turn,
            context,
            cancellation,
            responses,
        };
        let result = match issue {
            Some(issue) => self.credits.send_credit_with_issue(credit, issue),
            None => self.credits.send_credit(credit),
        };
        self.reports.note_credit_routing_engaged();
        if result.is_err() && !self.reports.has_processors() {
            self.capture.report_slots.borrow_mut().remove(&uuid);
            self.capture.unaccepted.borrow_mut().insert(uuid);
        }
        result
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        let report = match self.credits.next_credit_report().await {
            Some(report) => report,
            None => {
                if let Some(fault) = self.credits.transport_fault() {
                    tracing::error!(
                        placement = fault.placement(),
                        %fault,
                        "credit report stream ended without a transport; no worker can return a credit"
                    );
                }
                return None;
            }
        };
        let kind = match report.kind {
            CreditReportKind::FirstToken(ttft_ns) => TurnCreditReportKind::FirstToken(ttft_ns),
            CreditReportKind::CreditReturn(measured) => {
                TurnCreditReportKind::CreditReturn(Box::new(
                    self.capture
                        .capture_terminal_dispatch(report.uuid, Ok(*measured)),
                ))
            }
            CreditReportKind::ExecutionDeliveryFailed(error) => {
                TurnCreditReportKind::ExecutionDeliveryFailed(error)
            }
        };
        Some(TurnCreditReport {
            uuid: report.uuid,
            kind,
            origin: report.origin,
        })
    }

    fn cancel_credits(&self) {
        self.credits.cancel_credits();
    }

    fn local_worker_losses(&self) -> u64 {
        self.credits.local_worker_losses()
    }
}

impl ConfiguredDispatcher {
    fn validate_context(&self, turn: &TurnToSend) -> Result<()> {
        ensure!(
            !self.capture.report_slots.borrow().contains_key(&turn.uuid),
            "scheduled request identity already accepted"
        );
        if let Some(selected) = &self.capture.selected_outputs
            && !turn.data_policy.retain_raw_exchange()
        {
            selected.abort();
            bail!("selected outputs response-content retention is not authorized");
        }
        Ok(())
    }

    fn prepare_context(&self, turn: &TurnToSend) -> Result<MeasuredContext> {
        self.validate_context(turn)?;
        Ok(self.capture.begin(turn))
    }

    /// Compose a dispatcher over `execution_backend`, hosting the centralized
    /// credit protocol on the backend's own placement when it has one.
    pub fn new(
        execution_backend: Rc<dyn RequestExecutor>,
        model: String,
        capture: Rc<RunCapture>,
    ) -> Self {
        let credits = crate::kernel::local_credit::credit_transport_for(&execution_backend);
        Self::compose(execution_backend, model, capture, credits)
    }

    /// Compose a dispatcher over an explicitly supplied credit transport.
    ///
    /// Production composition always derives the transport from the backend, so
    /// this exists for a caller proving a credit-placement failure. A
    /// `test-support` hook, gated with the rest of this crate's fixture surface;
    /// it is `pub` rather than `pub(crate)` because the feature exists precisely
    /// so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new_with_credits(
        execution_backend: Rc<dyn RequestExecutor>,
        model: String,
        capture: Rc<RunCapture>,
        credits: Rc<dyn aiperf_core::request_execution::credit::CreditTransport>,
    ) -> Self {
        Self::compose(execution_backend, model, capture, credits)
    }

    /// The one composition point, so `credits` is never assigned after the fact.
    fn compose(
        execution_backend: Rc<dyn RequestExecutor>,
        model: String,
        capture: Rc<RunCapture>,
        credits: Rc<dyn aiperf_core::request_execution::credit::CreditTransport>,
    ) -> Self {
        let reports =
            CaptureReportPump::new(execution_backend.clone(), credits.clone(), capture.clone());
        Self {
            execution_backend,
            reports,
            credits,
            model,
            capture,
        }
    }
}

#[cfg(feature = "test-util")]
pub mod probes;
#[cfg(test)]
#[path = "capture/report_join_tests.rs"]
mod report_join_tests;

#[cfg(test)]
#[path = "capture/ordinary_output_tests.rs"]
mod ordinary_output_tests;

#[cfg(test)]
#[path = "capture/selected_outputs_tests.rs"]
mod selected_outputs_tests;

#[cfg(test)]
mod tests;
