// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded trace-terminal facts returned by pluggable graph drivers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::model::graph_trace_instance_template_id;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use aiperf_core::segment_store::segment::SegmentStore;

use crate::graph::execution::TraceCompletion;

/// Validated execution backend identity retained in terminal graph facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceBackendIdentity {
    /// Commands execute in the host-local sandbox.
    Local,
    /// Commands execute in a pinned Docker image.
    Docker(String),
}

impl TraceBackendIdentity {
    /// Parse the concrete backend labels permitted in a terminal graph fact.
    pub fn parse(value: impl AsRef<str>) -> Result<Self, GraphSupplementError> {
        let value = value.as_ref();
        if value == "local" {
            return Ok(Self::Local);
        }
        let Some(image) = value.strip_prefix("docker:") else {
            return Err(GraphSupplementError::new(format!(
                "unsupported trace backend identity {value:?}; expected local or docker:<image>"
            )));
        };
        if image.is_empty() || image.contains(char::is_whitespace) {
            return Err(GraphSupplementError::new(
                "docker trace backend identity must include a non-whitespace image",
            ));
        }
        Ok(Self::Docker(image.into()))
    }

    /// Stable artifact label, including the Docker discriminator.
    pub fn artifact_label(&self) -> String {
        match self {
            Self::Local => "local".into(),
            Self::Docker(image) => format!("docker:{image}"),
        }
    }
}

/// Timing facts for one completed call in a terminal graph trace.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceCallMeasurement {
    /// Owning graph trace.
    pub trace_id: String,
    /// Stable call ordinal within the trace.
    pub call_index: usize,
    /// Raw end-to-end request duration.
    pub raw_end_to_end_ms: f64,
    /// Raw inference duration.
    pub raw_inference_ms: f64,
    /// Raw generation duration.
    pub raw_generation_ms: f64,
    /// First meaningful output latency.
    pub ttft_ms: Option<f64>,
    /// Full response-stream duration.
    pub stream_total_ms: Option<f64>,
    /// Observed input-token count; absent when it was not measured.
    pub observed_isl: Option<u64>,
    /// Observed total output sequence length.
    pub observed_osl: Option<u64>,
    /// Source recording output-token target.
    pub target_osl: u64,
    /// Source recording prompt-token count when it is available.
    pub recorded_prompt_isl: Option<u64>,
    /// Number of SSE events observed for the response.
    pub sse_event_count: u64,
    /// Whether the stream contained meaningful output.
    pub has_meaningful_output: bool,
    /// Whether the stream ended with its completion sentinel.
    pub has_done: bool,
    /// Whether required positive completion usage was observed.
    pub has_required_usage: bool,
    /// Source-authored theoretical prefix-cache hit blocks from the loader.
    /// Absent (null) when the loader stamped no block metadata for the call —
    /// never a coerced zero miss.
    #[serde(default)]
    pub theoretical_prefix_cache_hit_blocks: Option<i64>,
    /// Source-authored theoretical prefix-cache total blocks from the loader.
    #[serde(default)]
    pub theoretical_prefix_cache_total_blocks: Option<i64>,
}

/// Theoretical prefix-cache block totals for one trace lifecycle section,
/// accumulated over every terminal call that carried both loader metadata
/// fields (per-record clamped).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PrefixCachePhaseBlocks {
    /// Hit blocks (numerator).
    pub hit_blocks: i64,
    /// Total blocks (denominator).
    pub total_blocks: i64,
}

impl PrefixCachePhaseBlocks {
    /// Construct one section's totals.
    pub fn new(hit_blocks: i64, total_blocks: i64) -> Self {
        Self {
            hit_blocks,
            total_blocks,
        }
    }
}

/// Per-subphase theoretical prefix-cache block totals for a terminal trace.
/// Warmup calls are never retained in `TraceTerminalSupplement::calls`, so the
/// all-phase rollup travels as attributed totals instead.
///
/// Wire discipline: always-encoded fields (no `skip_serializing_if`) because
/// this struct rides the positional MessagePack partition codec — a skipped
/// `warmup` would shift `profiling` into warmup's slot.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PrefixCacheBlocks {
    /// Warmup-section totals; absent when no warmup call carried the metadata.
    #[serde(default)]
    pub warmup: Option<PrefixCachePhaseBlocks>,
    /// Profiling-section totals; absent when no profiling call carried it.
    #[serde(default)]
    pub profiling: Option<PrefixCachePhaseBlocks>,
}

impl PrefixCacheBlocks {
    /// New empty totals.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach the warmup-section totals.
    pub fn with_warmup(mut self, blocks: PrefixCachePhaseBlocks) -> Self {
        self.warmup = Some(blocks);
        self
    }

    /// Attach the profiling-section totals.
    pub fn with_profiling(mut self, blocks: PrefixCachePhaseBlocks) -> Self {
        self.profiling = Some(blocks);
        self
    }

    /// Whether any section carries totals.
    pub fn is_empty(&self) -> bool {
        self.warmup.is_none() && self.profiling.is_none()
    }
}

impl TraceCallMeasurement {
    /// Build a compact valid measurement for terminal-policy callers.
    pub fn completed(trace_id: impl Into<String>, call_index: usize) -> Self {
        Self {
            trace_id: trace_id.into(),
            call_index,
            raw_end_to_end_ms: 10.0,
            raw_inference_ms: 8.0,
            raw_generation_ms: 4.0,
            ttft_ms: Some(4.0),
            stream_total_ms: Some(8.0),
            observed_isl: Some(1),
            observed_osl: Some(2),
            target_osl: 2,
            recorded_prompt_isl: Some(1),
            sse_event_count: 2,
            has_meaningful_output: true,
            has_done: true,
            has_required_usage: true,
            theoretical_prefix_cache_hit_blocks: None,
            theoretical_prefix_cache_total_blocks: None,
        }
    }
}

/// One attempted tool command retained without command or output bytes.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceToolMeasurement {
    /// Stable attempted-command order within the trace.
    #[serde(default)]
    pub call_index: usize,
    /// Measured command duration in seconds.
    pub duration_s: f64,
    /// Resolved execution backend identity.
    pub backend: String,
    /// The declared disposition of the recorded command. Trailing
    /// same-version addition under the positional-partition discipline.
    #[serde(default)]
    pub disposition: aiperf_core::model::graph::model::ToolDisposition,
    /// Whether the result was a policy-synthetic observation — never
    /// reported as measured CPU work.
    #[serde(default)]
    pub is_synthetic_observation: bool,
    /// Whether the live outcome diverged from the recorded expectation.
    #[serde(default)]
    pub diverged: bool,
}

impl TraceToolMeasurement {
    /// Construct one bounded command measurement.
    pub fn new(duration_s: f64, backend: impl Into<String>) -> Self {
        Self {
            call_index: 0,
            duration_s,
            backend: backend.into(),
            disposition: aiperf_core::model::graph::model::ToolDisposition::Execute,
            is_synthetic_observation: false,
            diverged: false,
        }
    }

    /// Attach the trace-local command order captured by the graph sink.
    pub fn with_call_index(mut self, call_index: usize) -> Self {
        self.call_index = call_index;
        self
    }

    /// Attach the declared disposition facts of one recorded command.
    pub fn with_disposition(
        mut self,
        disposition: aiperf_core::model::graph::model::ToolDisposition,
        is_synthetic_observation: bool,
        diverged: bool,
    ) -> Self {
        self.disposition = disposition;
        self.is_synthetic_observation = is_synthetic_observation;
        self.diverged = diverged;
        self
    }
}

/// Diagnostics for one per-task timing-only warmup request: retained for
/// operators, excluded from every measured figure. The warmup's failure
/// fails the trial before measurement, so a recorded value always
/// describes a completed warmup.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct TraceWarmupMeasurement {
    /// Warmup request wall duration in milliseconds.
    pub duration_ms: f64,
    /// Time to first token in milliseconds, when the stream produced one.
    pub ttft_ms: Option<f64>,
    /// Observed input token count, when the server reported usage.
    pub observed_isl: Option<u64>,
    /// Observed output token count, when the server reported usage.
    pub observed_osl: Option<u64>,
}

/// Versioned terminal facts that placement can fold without reading agent state.
///
/// Wire discipline: this struct ships inside the positional MessagePack
/// partitions (`RecordsShardPartition`/`ColumnStorePartition`). Fields always
/// encode — never add `skip_serializing_if` here: a skipped field shifts
/// every later field onto an earlier position, losing the whole partition or
/// silently misattributing values. `#[serde(default)]` keeps
/// decoding robust for trailing additions under the same-version fleet
/// contract.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceTerminalSupplement {
    /// Stable schema version of this supplement.
    pub schema_version: u32,
    /// Run-wide correlation identity.
    pub run_id: String,
    /// Trace-local trajectory document identity.
    pub trajectory_id: String,
    /// Graph trace identity.
    pub trace_id: String,
    /// Controller-authored placement identity, when this trace ran in a worker group.
    ///
    /// Unlike [`Self::run_id`], this exists before dispatch, and a merge keys
    /// the trace by it rather than by the reporting supplement's worker group id.
    #[serde(default)]
    pub planned_identity: Option<PlannedReplayTraceInstance>,
    /// Owning worker ordinal.
    pub worker_id: usize,
    /// Registered driver that emitted this bounded result.
    pub driver_kind: String,
    /// Whether the profiling graph executor completed successfully.
    pub completed: bool,
    /// Runtime-only typed successful completion outcome.
    ///
    /// This stays outside the strict version-one wire. Replay-specific transport carries
    /// the reason separately, so generic graph receipts retain their exact version-one shape.
    #[serde(skip)]
    pub completion: TraceCompletion,
    /// Injected-clock profiling wall duration in milliseconds.
    pub trace_wall_ms: f64,
    /// Ordered completed LLM measurements; warmup calls are never retained here.
    pub calls: Vec<TraceCallMeasurement>,
    /// Ordered attempted tool measurements; command/output bytes are never retained.
    pub tools: Vec<TraceToolMeasurement>,
    /// Named opaque outputs selected by the authored terminal declaration.
    #[serde(default)]
    pub terminal_outputs: BTreeMap<String, Handle>,
    /// Trace-local immutable catalog resolving terminal output handles.
    #[serde(skip)]
    terminal_output_store: Option<Arc<LayeredSegmentStore>>,
    /// Retained positional-partition extension key, always empty on the wire.
    ///
    /// Reserved positional-partition slot; always empty in this version. The
    /// key keeps encoding because the positional MessagePack partition codec
    /// and `deny_unknown_fields` require this field in the artifact shape. A
    /// populated vector would carry
    /// only contract-bound selection facts: raw model replies, tool payloads,
    /// credentials, and workspace paths remain outside the terminal
    /// supplement. A dynamic-control surface that adds receipts owns this slot.
    #[serde(default)]
    pub dynamic_control_receipts: Vec<DynamicControlReceipt>,
    /// Per-subphase theoretical prefix-cache block totals accumulated over
    /// every terminal call that carried the loader metadata pair, including
    /// warmup calls (which are never retained in `calls`). Absent when no call
    /// carried the metadata.
    #[serde(default)]
    pub prefix_cache_blocks: Option<PrefixCacheBlocks>,
    /// Timing-only warmup diagnostics for this trace, retained for operators
    /// and excluded from every measured figure. Absent when the program
    /// carried no warmup plan. Trailing same-version addition under the
    /// positional-partition discipline. Boxed so the enclosing
    /// `TraceStageDirective::Complete` variant stays within the enum-size
    /// budget; serde treats the box as transparent on the wire.
    #[serde(default)]
    pub warmup: Option<Box<TraceWarmupMeasurement>>,
    /// The bounded, content-free cause of this trace's trial-local
    /// failure; absent for successful traces and for run-fatal kinds (whose
    /// diagnostic surface is the phase's failure records). Trailing
    /// same-version addition under the positional-partition discipline.
    #[serde(default)]
    pub failure_cause: Option<crate::graph::errors::TraceFailureCause>,
}

/// One immutable operation selected from a declared NativeGraph control contract.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DynamicControlOperation {
    /// A model result selected one declared branch candidate.
    Branch,
    /// A declared join reduced one selected branch candidate.
    Merge,
    /// A model result continued one declared bounded loop iteration.
    Loop,
    /// A declared retry budget admitted one retry.
    Retry,
}

/// Rust-owned bounded counters accompanying one dynamic control receipt.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DynamicControlCounters {
    /// Number of completed acyclic stages when the receipt was appended.
    pub completed_stages: u32,
    /// Iterations consumed for the selected loop, or zero on branch and merge receipts.
    pub loop_iterations: u32,
    /// Retries consumed for the selected loop, or zero on branch and merge receipts.
    pub retries: u32,
}

/// Validated source-declared name retained in dynamic-control evidence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DeclaredDynamicControlName(String);

impl DeclaredDynamicControlName {
    pub fn parse(value: impl Into<String>) -> Result<Self, &'static str> {
        let value = value.into();
        if value.is_empty()
            || value.len() > 128
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err("invalid declared dynamic control name");
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for DeclaredDynamicControlName {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::parse(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Compact append-only proof of one declared dynamic control decision.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DynamicControlReceipt {
    /// Private lowering provenance digest for the immutable control contract.
    control_digest: ArtifactDigest,
    /// Monotonic receipt ordinal within this trace.
    sequence: u32,
    /// Declared operation selected at this point in the trace.
    operation: DynamicControlOperation,
    /// Declared branch, join, loop, or retry identifier.
    control_id: DeclaredDynamicControlName,
    /// Declared candidate or merge identity selected by the operation.
    selected_candidate: DeclaredDynamicControlName,
    /// Digest of the selected declared candidate, not its model or tool payload.
    selected_candidate_digest: ArtifactDigest,
    /// Rust-owned bounded accounting at the selection point.
    counters: DynamicControlCounters,
}

/// Controller-authored identity of one assigned recorded-replay trace.
///
/// This deliberately excludes the runtime `run_id`, which is minted only when a
/// worker starts execution. `trace_id` is the resolved plan instance id (including
/// its deterministic `::instance-N` ordinal), so it is unique within a worker group's
/// planned assignment before any request is dispatched.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct PlannedReplayTraceInstance {
    /// Worker group assigned by the controller before START.
    pub worker_group_id: u32,
    /// Template graph trace identity chosen by the controller for this instance.
    #[serde(default)]
    pub template_trace_id: Option<String>,
    /// Planned trace-local trajectory identity.
    pub trajectory_id: String,
    /// Planned graph trace instance identity.
    pub trace_id: String,
}

impl PlannedReplayTraceInstance {
    /// Construct one controller-owned replay assignment identity.
    pub fn new(
        worker_group_id: u32,
        trajectory_id: impl Into<String>,
        trace_id: impl Into<String>,
    ) -> Self {
        Self {
            worker_group_id,
            template_trace_id: None,
            trajectory_id: trajectory_id.into(),
            trace_id: trace_id.into(),
        }
    }

    /// Attach the template graph trace identity chosen for this instance.
    #[must_use]
    pub fn with_template_trace_id(mut self, template_trace_id: impl Into<String>) -> Self {
        self.template_trace_id = Some(template_trace_id.into());
        self
    }

    fn from_terminal(worker_group_id: u32, trace: &TraceTerminalSupplement) -> Self {
        Self::new(worker_group_id, &trace.trajectory_id, &trace.trace_id)
    }

    /// Recover the source template from the canonical fresh-instance namespace.
    pub fn from_distributed_instance(
        worker_group_id: u32,
        trajectory_id: String,
        trace_id: String,
    ) -> Self {
        let template_trace_id = graph_trace_instance_template_id(&trace_id).map(str::to_owned);
        Self {
            worker_group_id,
            template_trace_id,
            trajectory_id,
            trace_id,
        }
    }
}

/// Validated concrete backend identity transported with a distributed replay fold.
///
/// The transparent wire representation deliberately remains a string: an older or
/// untrusted worker group can deserialize it, but the controller validates it before any
/// final artifact is written.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(transparent)]
pub struct ReplayBackendIdentity(String);

impl ReplayBackendIdentity {
    /// Build an identity from a wire label. Validation remains controller-owned.
    pub fn from_wire(identity: impl Into<String>) -> Self {
        Self(identity.into())
    }

    fn validate(&self) -> Result<(), GraphSupplementError> {
        TraceBackendIdentity::parse(&self.0)
            .map(|_| ())
            .map_err(|_| GraphSupplementError::UnknownBackend {
                backend: self.0.clone(),
            })
    }
}

/// Versioned terminal replay facts shipped by exactly one distributed partition.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GraphWorkerGroupSupplement {
    /// Stable schema version for cross-process folding.
    pub schema_version: u32,
    /// Worker group owning this terminal partition.
    pub worker_group_id: u32,
    /// Terminal trace facts in the worker group's worker/completion order.
    pub traces: Vec<TraceTerminalSupplement>,
    /// Trace instances assigned to this worker group before dispatch begins.
    #[serde(default)]
    pub expected_traces: BTreeSet<PlannedReplayTraceInstance>,
    /// Concrete tool backends selected by this worker group.
    pub backend_identities: BTreeSet<ReplayBackendIdentity>,
}

impl GraphWorkerGroupSupplement {
    /// Build a stock version-one worker group supplement.
    pub fn new(
        worker_group_id: u32,
        traces: Vec<TraceTerminalSupplement>,
        backend_identities: BTreeSet<ReplayBackendIdentity>,
    ) -> Self {
        Self {
            schema_version: 1,
            worker_group_id,
            expected_traces: BTreeSet::new(),
            traces,
            backend_identities,
        }
    }

    /// Convert the worker-local phase fold into a worker-group-owned wire supplement.
    pub fn from_phase(worker_group_id: u32, phase: GraphPhaseSupplement) -> Self {
        let backend_identities = phase
            .traces
            .iter()
            .flat_map(|trace| trace.tools.iter())
            .map(|tool| ReplayBackendIdentity::from_wire(tool.backend.clone()))
            .collect();
        Self::new(worker_group_id, phase.traces, backend_identities)
    }

    /// Replace terminal-derived expectations with the controller-authored assignment.
    pub fn with_expected_traces(
        mut self,
        expected_traces: BTreeSet<PlannedReplayTraceInstance>,
    ) -> Self {
        self.expected_traces = expected_traces;
        self
    }
}

/// Pre-start collection barrier for distributed replay capability checks.
///
/// Worker groups report the selected driver's resolved sandbox/image result after they receive
/// their envelope and before the controller releases START. The barrier itself is
/// transport-neutral so HTTP and Velo registrations share the same refusal semantics.
pub struct GraphWorkerGroupPreflightBarrier {
    worker_group_count: u32,
    reports: std::sync::Mutex<BTreeMap<u32, Result<(), String>>>,
    changed: tokio::sync::Notify,
}

impl GraphWorkerGroupPreflightBarrier {
    /// Require one successful report from every worker group before warmup may begin.
    pub fn new(worker_group_count: u32) -> Self {
        Self {
            worker_group_count,
            reports: std::sync::Mutex::new(BTreeMap::new()),
            changed: tokio::sync::Notify::new(),
        }
    }

    /// Report a completed local capability preflight.
    pub fn report(&self, worker_group_id: u32, result: Result<(), String>) {
        if let Ok(mut reports) = self.reports.lock() {
            reports.insert(worker_group_id, result);
        }
        self.changed.notify_waiters();
    }

    /// Wait until every worker group has passed its preflight, failing at the first failure.
    pub async fn await_all(&self) -> Result<(), GraphSupplementError> {
        loop {
            let notified = self.changed.notified();
            {
                let reports = self.reports.lock().map_err(|_| {
                    GraphSupplementError::Message(
                        "worker group preflight barrier lock was poisoned".into(),
                    )
                })?;
                if let Some((&worker_group_id, Err(error))) =
                    reports.iter().find(|(_, result)| result.is_err())
                {
                    return Err(GraphSupplementError::FailedPreflight {
                        worker_group_id,
                        error: error.clone(),
                    });
                }
                if reports.len() == self.worker_group_count as usize {
                    return Ok(());
                }
            }
            notified.await;
        }
    }
}

impl TraceTerminalSupplement {
    /// Construct the stock version-one terminal supplement.
    pub fn new(
        run_id: String,
        trajectory_id: String,
        trace_id: String,
        worker_id: usize,
        driver_kind: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: 1,
            run_id,
            trajectory_id,
            trace_id,
            planned_identity: None,
            worker_id,
            driver_kind: driver_kind.into(),
            completed: true,
            completion: TraceCompletion::Exhausted,
            trace_wall_ms: 0.0,
            calls: Vec::new(),
            tools: Vec::new(),
            terminal_outputs: BTreeMap::new(),
            terminal_output_store: None,
            dynamic_control_receipts: Vec::new(),
            prefix_cache_blocks: None,
            warmup: None,
            failure_cause: None,
        }
    }

    /// Attach the controller-authored assignment without replacing runtime facts.
    pub fn with_planned_identity(mut self, identity: PlannedReplayTraceInstance) -> Self {
        self.planned_identity = Some(identity);
        self
    }

    /// Retain the typed successful completion outcome.
    pub fn with_completion(mut self, completion: TraceCompletion) -> Self {
        self.completion = completion;
        self
    }

    /// Attach the declared terminal outputs without inferring an ordering.
    pub fn with_terminal_outputs(mut self, outputs: BTreeMap<String, Handle>) -> Self {
        self.terminal_outputs = outputs;
        self
    }

    /// Retain this trace's timing-only warmup diagnostics, when a warmup ran.
    pub fn with_warmup(mut self, warmup: Option<TraceWarmupMeasurement>) -> Self {
        self.warmup = warmup.map(Box::new);
        self
    }

    /// Attach the bounded, content-free cause of this trace's trial-local
    /// failure.
    pub fn with_failure_cause(
        mut self,
        cause: Option<crate::graph::errors::TraceFailureCause>,
    ) -> Self {
        self.failure_cause = cause;
        self
    }

    /// Attach the trace-local catalog resolving opaque terminal output handles.
    pub fn with_terminal_output_store(mut self, store: Arc<LayeredSegmentStore>) -> Self {
        self.terminal_output_store = Some(store);
        self
    }

    /// Resolve a terminal output handle through this trace's frozen catalog.
    pub fn terminal_output(
        &self,
        handle: Handle,
    ) -> Option<aiperf_core::segment_store::segment::NodeView<'_>> {
        self.terminal_output_store
            .as_deref()
            .and_then(|store| store.node(handle))
    }

    /// Borrow exact terminal bytes through the checked immutable catalog owner.
    pub fn terminal_output_bytes(
        &self,
        handle: Handle,
    ) -> aiperf_core::segment_store::error::SegmentResult<&[u8]> {
        let store = self
            .terminal_output_store
            .as_deref()
            .ok_or(aiperf_core::segment_store::error::SegmentError::UnknownHandle(handle))?;
        store.bytes(store.view(handle)?)
    }

    /// Attach the compact append-only dynamic-control evidence emitted by a driver.
    pub fn with_dynamic_control_receipts(mut self, receipts: Vec<DynamicControlReceipt>) -> Self {
        self.dynamic_control_receipts = receipts;
        self
    }

    /// Attach the per-subphase prefix-cache block totals.
    pub fn with_prefix_cache_blocks(mut self, blocks: PrefixCacheBlocks) -> Self {
        self.prefix_cache_blocks = Some(blocks);
        self
    }

    /// Attach bounded profiling facts after the graph executor reaches success.
    pub fn with_profiling_measurements(
        mut self,
        trace_wall_ms: f64,
        calls: Vec<TraceCallMeasurement>,
        tools: Vec<TraceToolMeasurement>,
    ) -> Self {
        self.trace_wall_ms = trace_wall_ms;
        self.calls = calls;
        self.tools = tools;
        self
    }

    /// Mark this trace incomplete (trial-local failure with partial
    /// evidence): the measured-so-far calls and tools stay, but the fold
    /// classifies it failed rather than partial.
    pub fn with_completed(mut self, completed: bool) -> Self {
        self.completed = completed;
        self
    }
}

/// Controller-owned fold of one graph phase's terminal replay facts.
///
/// Workers append only their bounded terminal supplement through the phase event
/// stream. The controller owns ordering and every final artifact write.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GraphPhaseSupplement {
    /// Stable schema version for phase/worker group compatibility checks.
    pub schema_version: u32,
    /// Terminal facts in the phase completion order.
    pub traces: Vec<TraceTerminalSupplement>,
}

impl GraphPhaseSupplement {
    /// Construct an empty stock version-one phase fold.
    pub fn new() -> Self {
        Self {
            schema_version: 1,
            traces: Vec::new(),
        }
    }

    /// Append one compatible worker terminal fact in controller-selected order.
    pub fn push(
        &mut self,
        supplement: TraceTerminalSupplement,
    ) -> Result<(), GraphSupplementError> {
        if supplement.schema_version != self.schema_version {
            return Err(GraphSupplementError::new(format!(
                "cannot fold trace supplement schema {} into phase schema {}",
                supplement.schema_version, self.schema_version
            )));
        }
        self.traces.push(supplement);
        Ok(())
    }

    /// Fold terminal facts from another completed partition, retaining their
    /// controller-selected terminal facts for the final deterministic artifact sort.
    pub fn extend(&mut self, other: GraphPhaseSupplement) -> Result<(), GraphSupplementError> {
        if other.schema_version != self.schema_version {
            return Err(GraphSupplementError::new(format!(
                "cannot fold phase supplement schema {} into phase schema {}",
                other.schema_version, self.schema_version
            )));
        }
        self.traces.extend(other.traces);
        Ok(())
    }
}

/// Validate and merge exact expected replay trace instances from terminal worker groups.
///
/// The output keeps stable worker-group-id, worker-id, then worker-group-local completion order. A
/// controller must supply the expected instance set from the resolved trace programs;
/// it is never reconstructed from controller-local replay paths.
pub fn merge_graph_worker_group_supplements<I>(
    expected: &BTreeSet<PlannedReplayTraceInstance>,
    supplements: I,
) -> Result<GraphPhaseSupplement, GraphSupplementError>
where
    I: IntoIterator<Item = GraphWorkerGroupSupplement>,
{
    let mut worker_groups = supplements.into_iter().collect::<Vec<_>>();
    worker_groups.sort_by_key(|worker_group| worker_group.worker_group_id);
    let mut seen_worker_groups = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut merged = GraphPhaseSupplement::new();
    for worker_group in worker_groups {
        if worker_group.schema_version != merged.schema_version {
            return Err(GraphSupplementError::SchemaMismatch {
                actual: worker_group.schema_version,
                expected: merged.schema_version,
            });
        }
        if !seen_worker_groups.insert(worker_group.worker_group_id) {
            return Err(GraphSupplementError::DuplicateWorkerGroup {
                worker_group_id: worker_group.worker_group_id,
            });
        }
        for backend in &worker_group.backend_identities {
            backend.validate()?;
        }
        let observed_backends = worker_group
            .traces
            .iter()
            .flat_map(|trace| trace.tools.iter())
            .map(|tool| ReplayBackendIdentity::from_wire(tool.backend.clone()))
            .collect::<BTreeSet<_>>();
        for backend in &observed_backends {
            backend.validate()?;
        }
        if worker_group.backend_identities != observed_backends {
            return Err(GraphSupplementError::BackendAllowlistMismatch {
                worker_group_id: worker_group.worker_group_id,
            });
        }
        let mut traces = worker_group
            .traces
            .into_iter()
            .enumerate()
            .collect::<Vec<_>>();
        traces.sort_by_key(|(completion, trace)| (trace.worker_id, *completion));
        for (_, trace) in traces {
            if trace.schema_version != merged.schema_version {
                return Err(GraphSupplementError::SchemaMismatch {
                    actual: trace.schema_version,
                    expected: merged.schema_version,
                });
            }
            if !trace.trace_wall_ms.is_finite()
                || trace.tools.iter().any(|tool| !tool.duration_s.is_finite())
                || trace.calls.iter().any(|call| {
                    !call.raw_end_to_end_ms.is_finite()
                        || !call.raw_inference_ms.is_finite()
                        || !call.raw_generation_ms.is_finite()
                        || call.ttft_ms.is_some_and(|value| !value.is_finite())
                        || call.stream_total_ms.is_some_and(|value| !value.is_finite())
                })
            {
                return Err(GraphSupplementError::NonFiniteDuration {
                    trace_id: trace.trace_id,
                });
            }
            let identity = trace.planned_identity.clone().unwrap_or_else(|| {
                PlannedReplayTraceInstance::from_terminal(worker_group.worker_group_id, &trace)
            });
            if !expected.contains(&identity) {
                return Err(GraphSupplementError::UnknownTrace { identity });
            }
            if !seen.insert(identity.clone()) {
                return Err(GraphSupplementError::DuplicateTrace { identity });
            }
            merged.push(trace)?;
        }
    }
    if let Some(identity) = expected.iter().find(|identity| !seen.contains(*identity)) {
        return Err(GraphSupplementError::MissingTrace {
            identity: identity.clone(),
        });
    }
    Ok(merged)
}

impl Default for GraphPhaseSupplement {
    fn default() -> Self {
        Self::new()
    }
}

/// Failure while validating or folding terminal graph supplements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphSupplementError {
    /// Generic supplement boundary failure.
    Message(String),
    /// A worker group or trace used a version the controller cannot safely fold.
    SchemaMismatch { actual: u32, expected: u32 },
    /// Two terminal supplements claimed the same replay trace instance.
    DuplicateTrace {
        identity: PlannedReplayTraceInstance,
    },
    /// A controller-expected trace never reached a terminal worker group supplement.
    MissingTrace {
        identity: PlannedReplayTraceInstance,
    },
    /// A worker group supplied a trace the resolved program did not own.
    UnknownTrace {
        identity: PlannedReplayTraceInstance,
    },
    /// The worker group claimed a non-concrete or unsupported backend identity.
    UnknownBackend { backend: String },
    /// A worker group declared a backend that its trace-terminal facts did not use.
    BackendAllowlistMismatch { worker_group_id: u32 },
    /// A terminal duration cannot safely reach an artifact boundary.
    NonFiniteDuration { trace_id: String },
    /// Two terminal supplements claimed the same worker group partition.
    DuplicateWorkerGroup { worker_group_id: u32 },
    /// A worker group failed capability preflight before the START barrier.
    FailedPreflight { worker_group_id: u32, error: String },
}

impl GraphSupplementError {
    /// Build an explicit supplement-fold failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }
}

impl std::fmt::Display for GraphSupplementError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(message) => formatter.write_str(message),
            Self::SchemaMismatch { actual, expected } => write!(
                formatter,
                "worker group supplement schema {actual} is incompatible with schema {expected}"
            ),
            Self::DuplicateTrace { identity } => write!(
                formatter,
                "duplicate distributed replay trace {:?}",
                identity.trace_id
            ),
            Self::MissingTrace { identity } => write!(
                formatter,
                "missing distributed replay trace {:?}",
                identity.trace_id
            ),
            Self::UnknownTrace { identity } => write!(
                formatter,
                "unknown distributed replay trace {:?}",
                identity.trace_id
            ),
            Self::UnknownBackend { backend } => {
                write!(formatter, "unknown distributed replay backend {backend:?}")
            }
            Self::BackendAllowlistMismatch { worker_group_id } => write!(
                formatter,
                "worker group {worker_group_id} replay backend allowlist does not match trace facts"
            ),
            Self::NonFiniteDuration { trace_id } => write!(
                formatter,
                "distributed replay trace {trace_id:?} has a non-finite duration"
            ),
            Self::DuplicateWorkerGroup { worker_group_id } => {
                write!(
                    formatter,
                    "duplicate distributed replay worker group {worker_group_id}"
                )
            }
            Self::FailedPreflight {
                worker_group_id,
                error,
            } => {
                write!(
                    formatter,
                    "worker group {worker_group_id} replay preflight failed: {error}"
                )
            }
        }
    }
}

impl std::error::Error for GraphSupplementError {}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde::Deserialize;

    use crate::graph::execution::{TraceCompletion, TraceCompletionEvidence};

    use super::{
        GraphWorkerGroupSupplement, PlannedReplayTraceInstance, PrefixCacheBlocks,
        PrefixCachePhaseBlocks, ReplayBackendIdentity, TraceCallMeasurement,
        TraceTerminalSupplement, TraceToolMeasurement, merge_graph_worker_group_supplements,
    };

    #[derive(Debug, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct StrictV1TraceTerminalSupplement {
        schema_version: u32,
        run_id: String,
        trajectory_id: String,
        trace_id: String,
        worker_id: usize,
        driver_kind: String,
        completed: bool,
        trace_wall_ms: f64,
        calls: Vec<serde_json::Value>,
        tools: Vec<serde_json::Value>,
    }

    #[test]
    fn distributed_instance_keeps_template_custody_across_phase_namespaces() {
        let trace_id = "phase-2::phase-7::root::instance-9::instance-42";
        let identity = PlannedReplayTraceInstance::from_distributed_instance(
            3,
            format!("{trace_id}::trajectory"),
            trace_id.into(),
        );
        assert_eq!(identity.worker_group_id, 3);
        assert_eq!(identity.trace_id, trace_id);
        assert_eq!(
            identity.template_trace_id.as_deref(),
            Some("phase-7::root::instance-9")
        );
        let plain = PlannedReplayTraceInstance::from_distributed_instance(
            3,
            "trajectory".into(),
            "phase-2::root".into(),
        );
        assert_eq!(plain.template_trace_id, None);
    }

    #[test]
    fn node_completion_preserves_the_strict_version_one_wire() {
        let completed_by_node = TraceTerminalSupplement::new(
            "run".into(),
            "trajectory".into(),
            "trace".into(),
            7,
            "recorded_replay",
        )
        .with_completion(TraceCompletion::completed_by_node_with(
            TraceCompletionEvidence::registered("test/submission/v1"),
        ));

        let wire = serde_json::to_vec(&completed_by_node).expect("serialize completed supplement");
        assert!(!String::from_utf8_lossy(&wire).contains("completion"));
        assert!(!String::from_utf8_lossy(&wire).contains("terminal_reason"));

        // The strict v1 field set below is the version-one shape; the positional
        // partition codec requires every post-v1 extension field to
        // always encode, so the wire additionally carries the extension keys
        // as explicit null/empty. Pin the exact full key set so any future
        // field addition updates this pin deliberately.
        let value: serde_json::Value = serde_json::from_slice(&wire).expect("wire is JSON");
        let keys: std::collections::BTreeSet<&str> = value
            .as_object()
            .expect("supplement is an object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            std::collections::BTreeSet::from([
                "schema_version",
                "run_id",
                "trajectory_id",
                "trace_id",
                "worker_id",
                "driver_kind",
                "completed",
                "trace_wall_ms",
                "calls",
                "tools",
                "planned_identity",
                "terminal_outputs",
                "dynamic_control_receipts",
                "prefix_cache_blocks",
                "warmup",
                "failure_cause",
            ]),
            "the wire field set changed; update this pin and the strict reader together"
        );
        assert_eq!(value["planned_identity"], serde_json::Value::Null);
        assert_eq!(value["terminal_outputs"], serde_json::json!({}));
        // Always empty: nothing produces receipts, but the key itself is
        // load-bearing positional-partition wire and must keep encoding.
        assert_eq!(value["dynamic_control_receipts"], serde_json::json!([]));
        assert_eq!(value["prefix_cache_blocks"], serde_json::Value::Null);
        assert_eq!(value["warmup"], serde_json::Value::Null);
        assert_eq!(value["failure_cause"], serde_json::Value::Null);

        // The strict v1 reader still accepts the v1 core: project the wire
        // down to the v1 keys (the always-encode extension keys are not part of
        // the v1 reader's contract) and verify every v1 value survives.
        let core: serde_json::Value = serde_json::Value::Object(
            value
                .as_object()
                .expect("object")
                .iter()
                .filter(|(key, _)| {
                    [
                        "schema_version",
                        "run_id",
                        "trajectory_id",
                        "trace_id",
                        "worker_id",
                        "driver_kind",
                        "completed",
                        "trace_wall_ms",
                        "calls",
                        "tools",
                    ]
                    .contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        );
        let strict: StrictV1TraceTerminalSupplement =
            serde_json::from_value(core).expect("strict v1 reader accepts the exact v1 core");

        assert_eq!(strict.schema_version, 1);
        assert_eq!(strict.run_id, "run");
        assert_eq!(strict.trajectory_id, "trajectory");
        assert_eq!(strict.trace_id, "trace");
        assert_eq!(strict.worker_id, 7);
        assert_eq!(strict.driver_kind, "recorded_replay");
        assert!(strict.completed);
        assert_eq!(strict.trace_wall_ms, 0.0);
        assert!(strict.calls.is_empty());
        assert!(strict.tools.is_empty());

        let decoded: TraceTerminalSupplement =
            serde_json::from_slice(&wire).expect("current reader accepts the v1 wire");
        assert_eq!(decoded.completion, TraceCompletion::Exhausted);
    }

    fn arrival_order_trace(id: &str, worker_id: usize, backend: &str) -> TraceTerminalSupplement {
        let mut trace = TraceTerminalSupplement::new(
            "run".into(),
            format!("trajectory-{id}"),
            id.into(),
            worker_id,
            "recorded_replay",
        );
        trace.tools.push(TraceToolMeasurement::new(0.01, backend));
        trace
    }

    #[test]
    fn distributed_replay_fold_is_stable_across_worker_group_arrival_order() {
        let first = arrival_order_trace("first", 0, "local");
        let second = arrival_order_trace("second", 0, "docker:replay-image");
        let expected = BTreeSet::from([
            PlannedReplayTraceInstance::new(0, "trajectory-first", "first"),
            PlannedReplayTraceInstance::new(1, "trajectory-second", "second"),
        ]);
        let worker_groups =
            [
                GraphWorkerGroupSupplement::new(
                    1,
                    vec![second],
                    BTreeSet::from([ReplayBackendIdentity::from_wire("docker:replay-image")]),
                )
                .with_expected_traces(BTreeSet::from([
                    PlannedReplayTraceInstance::new(1, "trajectory-second", "second"),
                ])),
                GraphWorkerGroupSupplement::new(
                    0,
                    vec![first],
                    BTreeSet::from([ReplayBackendIdentity::from_wire("local")]),
                )
                .with_expected_traces(BTreeSet::from([
                    PlannedReplayTraceInstance::new(0, "trajectory-first", "first"),
                ])),
            ];

        let merged = merge_graph_worker_group_supplements(&expected, worker_groups)
            .expect("valid distributed fold");
        assert_eq!(
            merged
                .traces
                .iter()
                .map(|trace| trace.trace_id.as_str())
                .collect::<Vec<_>>(),
            ["first", "second"],
        );
    }

    #[test]
    fn prefix_cache_block_metadata_is_optional_and_absent_stays_absent() {
        // Loader-stamped block metadata is optional per call; absent
        // serializes as an explicit null (the struct's stable-label
        // convention) and decodes as None instead of collapsing to a zero miss.
        let bare = TraceCallMeasurement::completed("trace", 0);
        assert_eq!(bare.theoretical_prefix_cache_hit_blocks, None);
        assert_eq!(bare.theoretical_prefix_cache_total_blocks, None);
        let wire = serde_json::to_vec(&bare).expect("serialize bare call");
        let text = String::from_utf8_lossy(&wire);
        assert!(
            text.contains("\"theoretical_prefix_cache_hit_blocks\":null"),
            "{text}"
        );
        let decoded: TraceCallMeasurement =
            serde_json::from_slice(&wire).expect("reader accepts absent block metadata");
        assert_eq!(decoded.theoretical_prefix_cache_hit_blocks, None);
        assert_eq!(decoded.theoretical_prefix_cache_total_blocks, None);

        let mut stamped = TraceCallMeasurement::completed("trace", 1);
        stamped.theoretical_prefix_cache_hit_blocks = Some(3);
        stamped.theoretical_prefix_cache_total_blocks = Some(4);
        let wire = serde_json::to_vec(&stamped).expect("serialize stamped call");
        let decoded: TraceCallMeasurement =
            serde_json::from_slice(&wire).expect("stamped block metadata round-trips");
        assert_eq!(decoded.theoretical_prefix_cache_hit_blocks, Some(3));
        assert_eq!(decoded.theoretical_prefix_cache_total_blocks, Some(4));
    }

    #[test]
    fn prefix_cache_phase_totals_attach_to_the_terminal_supplement() {
        // The terminal supplement carries per-subphase block totals
        // so warmup blocks reach the all-phase scope even though warmup calls
        // are never retained in the measurement vec.
        let bare = TraceTerminalSupplement::new(
            "run".into(),
            "trajectory".into(),
            "trace".into(),
            0,
            "recorded_replay",
        );
        assert_eq!(bare.prefix_cache_blocks, None);
        let wire = serde_json::to_vec(&bare).expect("serialize bare supplement");
        // The partition codec is positional: the field always encodes as an
        // explicit null rather than being skipped.
        assert!(
            String::from_utf8_lossy(&wire).contains("\"prefix_cache_blocks\":null"),
            "absent block totals encode as an explicit null on the positional wire"
        );
        let decoded_bare: TraceTerminalSupplement =
            serde_json::from_slice(&wire).expect("explicit-null block totals decode as None");
        assert_eq!(decoded_bare.prefix_cache_blocks, None);

        let supplement = bare.with_prefix_cache_blocks(
            PrefixCacheBlocks::new()
                .with_profiling(PrefixCachePhaseBlocks::new(30, 40))
                .with_warmup(PrefixCachePhaseBlocks::new(1, 10)),
        );
        let wire = serde_json::to_vec(&supplement).expect("serialize with blocks");
        let decoded: TraceTerminalSupplement =
            serde_json::from_slice(&wire).expect("block totals round-trip");
        let blocks = decoded.prefix_cache_blocks.expect("blocks present");
        assert_eq!(blocks.profiling, Some(PrefixCachePhaseBlocks::new(30, 40)));
        assert_eq!(blocks.warmup, Some(PrefixCachePhaseBlocks::new(1, 10)));
    }
}
