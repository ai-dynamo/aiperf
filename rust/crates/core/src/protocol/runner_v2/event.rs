// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The closed, strict-encoded `RunEventV2` stdout tagged union.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::host_probe::memory_footprint::MemorySnapshotDiagnostic;

use super::{ControlCommandV2, ControlOutcomeV2, ControlRejectReasonV2, RunTerminalV2};

/// `run_started`: the first stdout event, emitted once a request decodes.
///
/// Derives `Deserialize` (like every other decodable event struct) so the
/// reader's observation tap strictly decodes the admitted frame once;
/// `deny_unknown_fields` keeps that decode fail-closed. The `event`
/// discriminator is the typed [`RunEventKindV2`], exactly as on the other
/// decodable event structs — the wire spelling is unchanged.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RunStartedV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub started_at_ns: i64,
}

/// The closed `event` discriminator vocabulary of [`RunEventV2`].
///
/// Typed (rather than a free string) so every decodable event struct rejects
/// an unknown discriminator during strict decoding. A frontend dispatches on
/// the discriminator first and then decodes the matching struct, so a
/// struct's own `event` value always equals its variant.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunEventKindV2 {
    RunStarted,
    PhaseState,
    PhaseProgress,
    MetricsSnapshot,
    LiveMetrics,
    WorkerStatus,
    GpuTelemetry,
    AdaptiveWindow,
    ConsoleSummary,
    ControlResult,
    MemoryInventory,
    RunTerminal,
}

impl RunEventKindV2 {
    /// The exact wire spelling of this discriminator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunStarted => "run_started",
            Self::PhaseState => "phase_state",
            Self::PhaseProgress => "phase_progress",
            Self::MetricsSnapshot => "metrics_snapshot",
            Self::LiveMetrics => "live_metrics",
            Self::WorkerStatus => "worker_status",
            Self::GpuTelemetry => "gpu_telemetry",
            Self::AdaptiveWindow => "adaptive_window",
            Self::ConsoleSummary => "console_summary",
            Self::ControlResult => "control_result",
            Self::MemoryInventory => "memory_inventory",
            Self::RunTerminal => "run_terminal",
        }
    }

    /// Resolve a wire discriminator, or `None` for an unknown kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        [
            Self::RunStarted,
            Self::PhaseState,
            Self::PhaseProgress,
            Self::MetricsSnapshot,
            Self::LiveMetrics,
            Self::WorkerStatus,
            Self::GpuTelemetry,
            Self::AdaptiveWindow,
            Self::ConsoleSummary,
            Self::ControlResult,
            Self::MemoryInventory,
            Self::RunTerminal,
        ]
        .into_iter()
        .find(|kind| kind.as_str() == value)
    }
}

/// The phase lifecycle state vocabulary, matching
/// `aiperf_workloads::timing::phase::PhaseState` exactly.
///
/// Derives `Deserialize` (in addition to `Serialize`) so `aiperf_engine::distributed`'s
/// `WorkerGroupPhaseStateV2`
/// can round-trip this vocabulary on the controller side without a duplicate enum.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhaseLifecycleStateV2 {
    Created,
    Started,
    SendingComplete,
    Complete,
}

/// The phase completion reason vocabulary, matching
/// the workload phase runtime's `PhaseCompletionReason` exactly.
/// Non-null exactly when `state` is `complete`.
///
/// Derives `Deserialize` for the same `WorkerGroupPhaseStateV2` reuse reason as
/// [`PhaseLifecycleStateV2`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhaseCompletionReasonV2 {
    Completed,
    GraceTimeout,
    Cancelled,
    ForceCompleted,
    Failed,
}

/// `phase_state`: one phase lifecycle transition (reliable).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhaseStateV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub phase_index: u32,
    pub phase_name: String,
    pub phase_kind: PhaseKindV2,
    pub revision: u64,
    pub state: PhaseLifecycleStateV2,
    pub observed_at_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_reason: Option<PhaseCompletionReasonV2>,
}

/// Derives `Deserialize` for the same `WorkerGroupPhaseStateV2` reuse reason as
/// [`PhaseLifecycleStateV2`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKindV2 {
    Warmup,
    Profiling,
}

/// Distributed-coverage metadata carried on every `metrics_snapshot` and
/// `live_metrics` event.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SnapshotCoverageV2 {
    pub worker_groups_observed: u32,
    pub worker_groups_expected: u32,
    pub stale_worker_groups: Vec<u32>,
}

/// The metric-scope tag: either the whole run or one named phase.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SnapshotScopeV2 {
    Run,
    Phase {
        phase_index: u32,
        phase_name: String,
    },
}

/// `metrics_snapshot`: one coalesced cumulative live metrics view whose values
/// are each metric's display-unit average, keyed by catalog tag.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MetricsSnapshotV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub scope: SnapshotScopeV2,
    pub revision: u64,
    pub observed_at_ns: i64,
    pub coverage: SnapshotCoverageV2,
    pub metrics: BTreeMap<String, Option<f64>>,
}

/// `phase_progress`: one coalesced phase progress observation, emitted at the
/// phase runner's progress cadence (one coalescing slot per phase identity).
///
/// Every `*_ns` timestamp is wall-clock Unix nanoseconds, comparable with the
/// frontend's own clock, except on a virtual (simulated) clock, where the run
/// has no wall clock and timestamps are the virtual timeline's reading.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhaseProgressV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub phase_index: u32,
    pub phase_name: String,
    pub phase_kind: PhaseKindV2,
    /// Strictly increasing per phase identity.
    pub revision: u64,
    pub observed_at_ns: i64,
    pub stats: PhaseProgressStatsV2,
}

/// The counters, expectations, and derived rates of one phase.
///
/// Field names follow the oracle's combined phase progress model
/// (`CreditPhaseStats` + `PhaseRecordsStats` + `CombinedPhaseStats`). Absent
/// optional values are omitted on the wire.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhaseProgressStatsV2 {
    #[serde(default)]
    pub start_ns: Option<i64>,
    #[serde(default)]
    pub sent_end_ns: Option<i64>,
    #[serde(default)]
    pub requests_end_ns: Option<i64>,
    #[serde(default)]
    pub records_end_ns: Option<i64>,
    pub requests_sent: u64,
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub request_errors: u64,
    pub sent_sessions: u64,
    pub completed_sessions: u64,
    pub cancelled_sessions: u64,
    #[serde(default)]
    pub total_expected_requests: Option<u64>,
    #[serde(default)]
    pub expected_num_sessions: Option<u64>,
    #[serde(default)]
    pub expected_duration_sec: Option<f64>,
    #[serde(default)]
    pub expected_grace_period_sec: Option<f64>,
    pub timeout_triggered: bool,
    /// External cancellation was requested. The end-condition flags are
    /// independent: a cancelled phase whose grace period also expired reports
    /// both `was_cancelled` and `grace_period_timeout_triggered`.
    #[serde(default)]
    pub was_cancelled: bool,
    /// In-flight returns exceeded their grace deadline.
    #[serde(default)]
    pub grace_period_timeout_triggered: bool,
    /// Cancelled returns exceeded the drain deadline.
    #[serde(default)]
    pub cancel_drain_timeout_triggered: bool,
    /// Stuck-request cleanup forced phase completion.
    #[serde(default)]
    pub forced_completion: bool,
    pub success_records: u64,
    pub error_records: u64,
    #[serde(default)]
    pub final_requests_completed: Option<u64>,
    #[serde(default)]
    pub requests_per_second: Option<f64>,
    #[serde(default)]
    pub records_per_second: Option<f64>,
    #[serde(default)]
    pub requests_eta_sec: Option<f64>,
    #[serde(default)]
    pub records_eta_sec: Option<f64>,
}

/// `live_metrics`: one coalesced cumulative live metric table with full
/// display-unit statistics, keyed by catalog tag (one slot per scope).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveMetricsV2 {
    /// Reliable final profiling table seal, equal to this event's sequence.
    /// Absent on periodic/all-phase tables. Only valid with run scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profiling_final_sequence: Option<u64>,
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub scope: SnapshotScopeV2,
    /// Strictly increasing per scope.
    pub revision: u64,
    pub observed_at_ns: i64,
    pub coverage: SnapshotCoverageV2,
    pub metrics: Vec<LiveMetricV2>,
}

impl LiveMetricsV2 {
    /// Whether this table carries a sequence-bound final profiling seal.
    #[must_use]
    pub fn is_final_profiling_cut(&self) -> bool {
        self.profiling_final_sequence == Some(self.sequence)
            && matches!(self.scope, SnapshotScopeV2::Run)
    }
}

/// One metric's display-unit statistics. Scalar metrics carry only `avg`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveMetricV2 {
    /// Catalog tag (including dynamic tags such as `adj_*`).
    pub tag: String,
    /// Human-readable header.
    pub header: String,
    /// Display unit the statistics are expressed in.
    pub unit: String,
    #[serde(default)]
    pub avg: Option<f64>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    /// Lower percentiles. Present for distribution metrics; the Prometheus
    /// exposition renders every present percentile as a summary quantile.
    #[serde(default)]
    pub p1: Option<f64>,
    #[serde(default)]
    pub p5: Option<f64>,
    #[serde(default)]
    pub p10: Option<f64>,
    #[serde(default)]
    pub p25: Option<f64>,
    #[serde(default)]
    pub p50: Option<f64>,
    /// Present for distribution metrics; the oracle's realtime block renders
    /// `p75` on both its latency and sequence-length rows.
    #[serde(default)]
    pub p75: Option<f64>,
    #[serde(default)]
    pub p90: Option<f64>,
    /// Present for distribution metrics; the oracle's realtime block renders
    /// `p95` on its latency rows.
    #[serde(default)]
    pub p95: Option<f64>,
    #[serde(default)]
    pub p99: Option<f64>,
    #[serde(default)]
    pub std: Option<f64>,
    #[serde(default)]
    pub count: Option<u64>,
    /// Observation sum. A distribution carries a float sum; a block-accumulator
    /// ratio carries its integer hit-block count.
    #[serde(default)]
    pub sum: Option<MetricSum>,
    /// The cumulative ratio percentage a realtime view shows as the current
    /// value. Absent for every other metric.
    #[serde(default)]
    pub current: Option<f64>,
}

/// An observation sum, preserving the integer spelling of a block count.
///
/// The oracle's `MetricResult.sum` is `int | float`; the Prometheus exposition
/// renders an integer sum as `2` and a float sum as `2.0`, so the distinction
/// is part of the wire rather than a rendering choice.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MetricSum {
    /// An exact integer sum, such as a block count.
    Integer(u64),
    /// A distribution's floating-point sum.
    Float(f64),
}

/// The oracle `WorkerStatus` vocabulary.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerHealthV2 {
    Healthy,
    HighLoad,
    Error,
    Idle,
    Stale,
}

/// `worker_status`: one coalesced health table of every native execution unit
/// (the single engine, each in-process shard, or each distributed worker group).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerStatusV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    /// Strictly increasing.
    pub revision: u64,
    pub observed_at_ns: i64,
    pub workers: Vec<WorkerStatusEntryV2>,
}

/// One execution unit's task counters, classified status, and optional Linux
/// process health. Health fields are absent where they were not sampled.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkerStatusEntryV2 {
    pub worker_id: String,
    pub status: WorkerHealthV2,
    pub tasks_total: u64,
    pub tasks_completed: u64,
    pub tasks_failed: u64,
    #[serde(default)]
    pub cpu_percent: Option<f64>,
    #[serde(default)]
    pub rss_bytes: Option<u64>,
    #[serde(default)]
    pub read_chars: Option<u64>,
    #[serde(default)]
    pub write_chars: Option<u64>,
}

/// Byte budget a producer leaves for one `gpu_telemetry` frame, below
/// [`MAX_EVENT_FRAME_BYTES`](super::framing::MAX_EVENT_FRAME_BYTES) so the
/// envelope and newline always fit.
pub const GPU_TELEMETRY_FRAME_BUDGET_BYTES: usize = super::framing::MAX_EVENT_FRAME_BYTES - 4096;

/// `gpu_telemetry`: one coalesced live GPU telemetry table.
///
/// A producer that cannot fit every GPU within one frame keeps a stable
/// prefix and reports the remainder in `omitted_gpus`; GPUs are never dropped
/// silently.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetryV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    /// Strictly increasing.
    pub revision: u64,
    pub observed_at_ns: i64,
    pub gpus: Vec<GpuTelemetryGpuV2>,
    /// GPUs observed but not carried by this frame because of the frame cap.
    pub omitted_gpus: u32,
}

impl GpuTelemetryV2 {
    /// Drop trailing GPUs until the encoded frame fits
    /// [`GPU_TELEMETRY_FRAME_BUDGET_BYTES`], counting each in `omitted_gpus`.
    pub fn fit_to_frame(&mut self) {
        let gpus = std::mem::take(&mut self.gpus);
        // Reserve room for the widest possible `omitted_gpus` counter so the
        // final count can never push the frame over budget.
        let observed = self.omitted_gpus;
        self.omitted_gpus = u32::MAX;
        let mut used = encoded_len(self);
        self.omitted_gpus = observed;
        let mut kept = Vec::with_capacity(gpus.len());
        let mut omitted = 0u32;
        for gpu in gpus {
            // One separating comma per element after the first.
            let cost = encoded_len(&gpu) + usize::from(!kept.is_empty());
            if omitted == 0 && used + cost <= GPU_TELEMETRY_FRAME_BUDGET_BYTES {
                used += cost;
                kept.push(gpu);
            } else {
                omitted = omitted.saturating_add(1);
            }
        }
        self.gpus = kept;
        self.omitted_gpus = self.omitted_gpus.saturating_add(omitted);
    }
}

/// Encoded JSON length of a value; an encoding failure counts as unboundedly
/// large so the value is never admitted to a bounded frame.
fn encoded_len<T: Serialize>(value: &T) -> usize {
    serde_json::to_vec(value).map_or(usize::MAX / 2, |bytes| bytes.len())
}

/// One GPU's identity and live metric statistics.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetryGpuV2 {
    pub endpoint: String,
    pub gpu_index: u32,
    pub gpu_uuid: String,
    pub model: String,
    pub metrics: Vec<GpuTelemetryMetricV2>,
}

/// One GPU metric's latest value and running statistics in display units.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetryMetricV2 {
    pub tag: String,
    pub name: String,
    pub unit: String,
    #[serde(default)]
    pub current: Option<f64>,
    #[serde(default)]
    pub avg: Option<f64>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub p99: Option<f64>,
    #[serde(default)]
    pub p90: Option<f64>,
    #[serde(default)]
    pub p50: Option<f64>,
    #[serde(default)]
    pub std: Option<f64>,
}

/// Byte budget a producer leaves for one `memory_inventory` frame, below
/// [`MAX_EVENT_FRAME_BYTES`](super::framing::MAX_EVENT_FRAME_BYTES) so the
/// envelope and newline always fit.
pub const MEMORY_INVENTORY_FRAME_BUDGET_BYTES: usize = super::framing::MAX_EVENT_FRAME_BYTES - 4096;

/// Publication point of one `memory_inventory` retained-structure census.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryInventoryPointV2 {
    /// Every phase backend is prepared and no trace has been admitted yet;
    /// live sinks legitimately do not exist. On the graph engine that point
    /// follows worker-thread spawn; the scheduled engine has no placement
    /// workers and publishes after its plans and resident dataset are
    /// prepared.
    Admission,
    /// Every phase is terminal and drained, before placements drop.
    Final,
    /// An explicitly requested census (control command
    /// `capture_memory_inventory`), run on the coordinator reactor at its next
    /// phase observation point. The root census is invariant after admission
    /// and reused; worker scopes are walked live, with busy structures
    /// labelled rather than raced.
    OnDemand,
}

/// One retention class a census publication covers or explicitly declines.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryInventoryClassV2 {
    /// Lowered plans/programs and their source arenas (root census).
    PlansArenas,
    /// The shared segment store, accounted once at the root census and
    /// labelled root-owned inside worker scopes.
    SharedStore,
    /// Per-worker static structures: tables, strings, materializer locals.
    WorkerStatics,
    /// Per-worker static-byte pins.
    Pins,
    /// Live per-trace sinks/executions. Only an on-demand active census may
    /// claim this class; admission/final publications list it absent.
    ActiveSinks,
}

/// Scope-coverage metadata carried by every `memory_inventory` event: which
/// retention classes the publication actually censused and which workers
/// answered. Absence is explicit, never a false zero.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MemoryInventoryCoverageV2 {
    pub classes_present: Vec<MemoryInventoryClassV2>,
    pub classes_absent: Vec<MemoryInventoryClassV2>,
    pub workers_expected: u32,
    pub workers_observed: u32,
    /// Workers that failed to answer within the census clock budget.
    #[serde(default)]
    pub workers_unavailable: Vec<String>,
    /// Why kernel residency is absent or narrower than the owned tree.
    #[serde(default)]
    pub residency_note: Option<String>,
}

/// `memory_inventory`: one retained-structure census publication from the
/// engine, emitted at admission and again at final drain (never per dispatch
/// and never on a hot-path cadence). One diagnostic per scope; scopes are
/// independent censuses and are never summed into a cross-scope total.
///
/// Every `*_ns` timestamp is wall-clock Unix nanoseconds, comparable with the
/// frontend's own clock. A virtual-clock run has no wall clock, and the
/// producer does not publish this event there rather than labelling virtual
/// ticks as Unix time.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MemoryInventoryV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    /// The worker group whose engine produced this census, set only when a
    /// controller re-publishes the group's carried census over the
    /// distributed live plane. Absent (never null) on the producing engine's
    /// own event stream. Each group's census is re-published whole; scopes
    /// are never merged or summed across groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_group_id: Option<u32>,
    /// Strictly increasing.
    pub revision: u64,
    pub observed_at_ns: i64,
    pub point: MemoryInventoryPointV2,
    pub coverage: MemoryInventoryCoverageV2,
    /// The root retained census first, then one diagnostic per observed
    /// worker, in worker order.
    pub scopes: Vec<MemorySnapshotDiagnostic>,
    /// Worker scopes observed but not carried by this frame because of the
    /// frame cap; scopes are never dropped silently.
    pub omitted_scopes: u32,
}

impl MemoryInventoryV2 {
    /// Fit one frame under [`MEMORY_INVENTORY_FRAME_BUDGET_BYTES`], returning
    /// whether the frame fits. Component rows are clipped to a stable prefix
    /// first (setting each scope's `omitted_components`; `accounted_bytes`
    /// always covers every row, clipped or not), then trailing worker scopes
    /// are dropped into `omitted_scopes`.
    ///
    /// A root scope whose metadata alone exceeds the budget cannot be made to
    /// fit; `false` is then returned and the producer must skip transport
    /// publication (the untruncated census always lands in the run's
    /// `memory_inventory_<point>.json` artifact) instead of truncating
    /// metadata silently or handing the writer an oversized frame.
    #[must_use]
    pub fn fit_to_frame(&mut self) -> bool {
        while encoded_len(self) > MEMORY_INVENTORY_FRAME_BUDGET_BYTES {
            // Clip the widest scope's component rows to a shorter stable
            // prefix; totals keep covering every row.
            let widest = self
                .scopes
                .iter()
                .enumerate()
                .filter_map(|(index, scope)| {
                    scope
                        .footprint
                        .as_ref()
                        .map(|footprint| (index, footprint.components.len()))
                })
                .filter(|(_, kept)| *kept > 0)
                .max_by_key(|(_, kept)| *kept);
            let Some((index, kept)) = widest else { break };
            // The index came from a filter that required `footprint` to exist.
            let Some(footprint) = self.scopes[index].footprint.as_mut() else {
                break;
            };
            let retained = kept / 2;
            footprint.components.truncate(retained);
            let omitted = &mut self.scopes[index].omitted_components;
            *omitted = omitted.saturating_add((kept - retained) as u64);
        }
        while self.scopes.len() > 1 && encoded_len(self) > MEMORY_INVENTORY_FRAME_BUDGET_BYTES {
            self.scopes.pop();
            self.omitted_scopes = self.omitted_scopes.saturating_add(1);
        }
        encoded_len(self) <= MEMORY_INVENTORY_FRAME_BUDGET_BYTES
    }
}

/// Adaptive-scale controller stage of a measurement window.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveControllerPhaseV2 {
    /// Stepping the control variable up until an SLA fails.
    Discover,
    /// Holding the last passing value.
    Sustain,
    /// Terminal.
    Complete,
}

/// A measurement window's SLA verdict.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveVerdictV2 {
    /// Every SLA filter passed.
    Pass,
    /// An SLA filter failed (or the window had only errors).
    Fail,
    /// Too few completions to judge; the control value does not move.
    Inconclusive,
}

/// How an adaptive-scale phase ended.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveOutcomeV2 {
    /// Boundary found and sustained.
    Completed,
    /// The maximum passed without saturation.
    Incomplete,
    /// No sustainable value, or sustain recovery failed.
    Failed,
}

/// An SLA comparison.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveSlaOpV2 {
    /// Strictly below the threshold.
    Lt,
    /// At most the threshold.
    Le,
    /// Strictly above the threshold.
    Gt,
    /// At least the threshold.
    Ge,
}

impl AdaptiveSlaOpV2 {
    /// Whether the threshold bounds the value from above.
    #[must_use]
    pub const fn is_upper_bound(self) -> bool {
        matches!(self, Self::Lt | Self::Le)
    }
}

/// One SLA filter's window observation against its threshold.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveSlaV2 {
    /// Stable filter key (`request_latency:p95:le`).
    pub key: String,
    pub metric: String,
    pub stat: String,
    pub op: AdaptiveSlaOpV2,
    pub threshold: f64,
    /// Observed window value; absent when the window had none.
    #[serde(default)]
    pub observed: Option<f64>,
}

/// `adaptive_window`: one completed adaptive-scale measurement window
/// (reliable; one per assessment period). The parent plots the windows of a
/// same-run adaptive phase as they complete.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveWindowV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    /// Absent when the producer has no phase index.
    #[serde(default)]
    pub phase_index: Option<u32>,
    pub phase_name: String,
    /// Window number within the phase, from 0.
    pub iteration: u64,
    pub controller_phase: AdaptiveControllerPhaseV2,
    /// Runtime-clock window bounds.
    pub window_start_ns: i64,
    pub window_end_ns: i64,
    /// Seconds from the phase's first window start to this window's end.
    pub elapsed_s: f64,
    /// `concurrency`, `prefill_concurrency`, `request_rate`, or `users`.
    pub control_variable: String,
    /// The control value the window measured.
    pub control_value: f64,
    /// The control value chosen for the next window, when it changed.
    #[serde(default)]
    pub next_control_value: Option<f64>,
    pub verdict: AdaptiveVerdictV2,
    #[serde(default)]
    pub rejection_reason: Option<String>,
    pub slas: Vec<AdaptiveSlaV2>,
    /// Key of the SLA with the smallest margin.
    #[serde(default)]
    pub binding_sla: Option<String>,
    pub completed: u64,
    pub errors: u64,
    pub cancelled: u64,
    /// Completed requests per second; absent when not finite.
    #[serde(default)]
    pub throughput_rps: Option<f64>,
    #[serde(default)]
    pub latency_p50_ms: Option<f64>,
    #[serde(default)]
    pub latency_p95_ms: Option<f64>,
    #[serde(default)]
    pub latency_p99_ms: Option<f64>,
    #[serde(default)]
    pub ttft_p95_ms: Option<f64>,
    #[serde(default)]
    pub itl_p95_ms: Option<f64>,
    #[serde(default)]
    pub last_passing_value: Option<f64>,
    #[serde(default)]
    pub first_failing_value: Option<f64>,
    /// Set on the window that ended the phase.
    #[serde(default)]
    pub outcome: Option<AdaptiveOutcomeV2>,
    #[serde(default)]
    pub outcome_reason: Option<String>,
}

/// Raw document bytes one `console_summary` part carries. JSON-string
/// escaping grows a part by at most 6x (`\u00XX`), which still fits
/// [`MAX_EVENT_FRAME_BYTES`](super::framing::MAX_EVENT_FRAME_BYTES).
pub const CONSOLE_SUMMARY_PART_BYTES: usize = 128 * 1024;

/// Largest document a run may ship; a producer replaces a larger one.
pub const MAX_CONSOLE_SUMMARY_BYTES: usize = 16 * 1024 * 1024;

/// Most parts one document may span.
pub const MAX_CONSOLE_SUMMARY_PARTS: u32 =
    (MAX_CONSOLE_SUMMARY_BYTES / CONSOLE_SUMMARY_PART_BYTES) as u32;

/// `console_summary`: one part of the finalized end-of-run console output
/// (reliable; one document per run, after the exporters ran and before
/// `run_terminal`).
///
/// The document is the width-independent `aiperf.console-document/1` JSON,
/// split into consecutive parts so any document fits the frame bound: the
/// parent concatenates `document` for `part` `0..parts` and decodes the whole
/// strictly, renders it at its own terminal width and color capability, and
/// appends the lines it owns (CLI command, duration, files, log file).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConsoleSummaryV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    /// This part's index, from 0.
    pub part: u32,
    /// Total parts, at most [`MAX_CONSOLE_SUMMARY_PARTS`].
    pub parts: u32,
    /// This part's slice of the document JSON (at most
    /// [`CONSOLE_SUMMARY_PART_BYTES`], split on a character boundary).
    pub document: String,
    /// Files the exporters announced, in oracle display order; carried on
    /// the final part only.
    pub exports: Vec<ConsoleExportV2>,
    /// The run's `benchmark_duration` average for the trailer; final part
    /// only. A failed terminal carries no summary observation, so the parent
    /// cannot read it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<ConsoleDurationV2>,
}

/// `Benchmark Duration: <value> <unit>` in the trailer.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConsoleDurationV2 {
    pub value: f64,
    pub unit: String,
}

/// Split `document_json` into [`ConsoleSummaryV2::document`] slices of at
/// most [`CONSOLE_SUMMARY_PART_BYTES`], each ending on a character boundary.
#[must_use]
pub fn console_summary_parts(document_json: &str) -> Vec<&str> {
    console_summary_parts_with_budget(document_json, CONSOLE_SUMMARY_PART_BYTES)
}

/// [`console_summary_parts`] with an explicit byte budget instead of
/// [`CONSOLE_SUMMARY_PART_BYTES`]. One shared slicer keeps the producer's
/// boundary rule identical whatever the budget; a budget of zero behaves like
/// one byte, and a budget smaller than a character never stalls — the part
/// simply carries that whole character.
#[must_use]
pub fn console_summary_parts_with_budget(document_json: &str, part_bytes: usize) -> Vec<&str> {
    let part_bytes = part_bytes.max(1);
    let mut parts = Vec::new();
    let mut rest = document_json;
    while !rest.is_empty() {
        let mut end = rest.len().min(part_bytes);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        if end == 0 {
            // The budget is smaller than the first character's width: take
            // the whole character rather than produce an empty part forever.
            end = rest
                .char_indices()
                .nth(1)
                .map_or(rest.len(), |(index, _)| index);
        }
        let (part, tail) = rest.split_at(end);
        parts.push(part);
        rest = tail;
    }
    if parts.is_empty() {
        parts.push("");
    }
    parts
}

/// One announced export file (`<label>: <artifact_dir>/<file_name>`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConsoleExportV2 {
    /// Oracle `FileExportInfo.export_type`.
    pub label: String,
    /// Bare file name relative to the run's artifact directory.
    pub file_name: String,
}

/// `control_result`: the reply to exactly one accepted or rejected `ControlV2`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ControlResultV2 {
    pub protocol_version: u32,
    pub event: RunEventKindV2,
    pub sequence: u64,
    pub benchmark_id: String,
    pub command_id: String,
    pub command: ControlCommandV2,
    pub outcome: ControlOutcomeV2,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ControlRejectReasonV2>,
}

/// The closed stdout event union, tagged by its `event` discriminator field.
///
/// Every variant struct is individually strictly decodable (`Deserialize` with
/// `deny_unknown_fields`), but this union itself stays encode-only: untagged
/// deserialization would try variants in order rather than honor the
/// discriminator, so readers dispatch on the envelope's `event` kind first
/// and then decode the one matching struct.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum RunEventV2 {
    RunStarted(RunStartedV2),
    PhaseState(PhaseStateV2),
    PhaseProgress(PhaseProgressV2),
    MetricsSnapshot(MetricsSnapshotV2),
    LiveMetrics(LiveMetricsV2),
    WorkerStatus(WorkerStatusV2),
    GpuTelemetry(GpuTelemetryV2),
    AdaptiveWindow(AdaptiveWindowV2),
    ConsoleSummary(ConsoleSummaryV2),
    ControlResult(ControlResultV2),
    MemoryInventory(MemoryInventoryV2),
    RunTerminal(RunTerminalV2),
}

impl RunEventV2 {
    /// The shared `sequence` carried by every variant.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        match self {
            Self::RunStarted(event) => event.sequence,
            Self::PhaseState(event) => event.sequence,
            Self::PhaseProgress(event) => event.sequence,
            Self::MetricsSnapshot(event) => event.sequence,
            Self::LiveMetrics(event) => event.sequence,
            Self::WorkerStatus(event) => event.sequence,
            Self::GpuTelemetry(event) => event.sequence,
            Self::AdaptiveWindow(event) => event.sequence,
            Self::ConsoleSummary(event) => event.sequence,
            Self::ControlResult(event) => event.sequence,
            Self::MemoryInventory(event) => event.sequence,
            Self::RunTerminal(event) => event.sequence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_profiling_metrics_seal_is_explicit_and_sequence_bound() {
        let live: LiveMetricsV2 = serde_json::from_str(include_str!(
            "../../../../../contracts/runner/v2/fixtures/event_live_metrics.json"
        ))
        .unwrap();
        assert!(!live.is_final_profiling_cut());
        assert!(
            serde_json::to_value(&live)
                .unwrap()
                .get("profiling_final_sequence")
                .is_none()
        );
        let mut final_cut: LiveMetricsV2 = serde_json::from_str(include_str!(
            "../../../../../contracts/runner/v2/fixtures/event_final_profiling_metrics.json"
        ))
        .unwrap();
        assert!(final_cut.is_final_profiling_cut());
        let encoded = serde_json::to_value(&final_cut).unwrap();
        assert_eq!(encoded["profiling_final_sequence"], encoded["sequence"]);
        assert_eq!(
            serde_json::from_value::<LiveMetricsV2>(encoded.clone()).unwrap(),
            final_cut
        );
        final_cut.profiling_final_sequence = Some(final_cut.sequence + 1);
        assert!(!final_cut.is_final_profiling_cut());
        final_cut.profiling_final_sequence = Some(final_cut.sequence);
        final_cut.scope = live.scope;
        assert!(!final_cut.is_final_profiling_cut());
        let mut unknown = encoded;
        unknown["unrecognized_seal"] = serde_json::json!(true);
        assert!(serde_json::from_value::<LiveMetricsV2>(unknown).is_err());
    }

    #[test]
    fn phase_state_completion_reason_serializes_only_when_complete() {
        let started = PhaseStateV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseState,
            sequence: 1,
            benchmark_id: "bm-1".to_string(),
            phase_index: 0,
            phase_name: "profiling".to_string(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 0,
            state: PhaseLifecycleStateV2::Started,
            observed_at_ns: 0,
            completion_reason: None,
        };
        let value = serde_json::to_value(&started).unwrap();
        assert!(value.get("completion_reason").is_none());

        let completed = PhaseStateV2 {
            state: PhaseLifecycleStateV2::Complete,
            completion_reason: Some(PhaseCompletionReasonV2::Completed),
            revision: 1,
            ..started
        };
        let value = serde_json::to_value(&completed).unwrap();
        assert_eq!(value["completion_reason"], "completed");
    }

    #[test]
    fn control_result_reason_serializes_only_when_rejected() {
        let accepted = ControlResultV2 {
            protocol_version: 2,
            event: RunEventKindV2::ControlResult,
            sequence: 5,
            benchmark_id: "bm-1".to_string(),
            command_id: "cmd-1".to_string(),
            command: ControlCommandV2::Cancel,
            outcome: ControlOutcomeV2::Accepted,
            reason: None,
        };
        assert!(
            serde_json::to_value(&accepted)
                .unwrap()
                .get("reason")
                .is_none()
        );

        let rejected = ControlResultV2 {
            outcome: ControlOutcomeV2::Rejected,
            reason: Some(ControlRejectReasonV2::TerminalStarted),
            ..accepted
        };
        assert_eq!(
            serde_json::to_value(&rejected).unwrap()["reason"],
            "terminal_started"
        );
    }

    #[test]
    fn phase_progress_end_condition_flags_default_false_and_round_trip() {
        // The end-condition flags are optional on the wire: a payload without
        // them decodes with every flag false instead of being rejected.
        let minimal = serde_json::json!({
            "requests_sent": 4,
            "requests_completed": 3,
            "requests_cancelled": 1,
            "request_errors": 0,
            "sent_sessions": 4,
            "completed_sessions": 3,
            "cancelled_sessions": 1,
            "timeout_triggered": true,
            "success_records": 3,
            "error_records": 0
        });
        let decoded: PhaseProgressStatsV2 = serde_json::from_value(minimal).unwrap();
        assert!(decoded.timeout_triggered);
        assert!(!decoded.was_cancelled);
        assert!(!decoded.grace_period_timeout_triggered);
        assert!(!decoded.cancel_drain_timeout_triggered);
        assert!(!decoded.forced_completion);

        let flagged = PhaseProgressStatsV2 {
            was_cancelled: true,
            grace_period_timeout_triggered: true,
            cancel_drain_timeout_triggered: true,
            forced_completion: true,
            ..decoded
        };
        let value = serde_json::to_value(&flagged).unwrap();
        assert_eq!(value["was_cancelled"], true);
        assert_eq!(value["grace_period_timeout_triggered"], true);
        assert_eq!(value["cancel_drain_timeout_triggered"], true);
        assert_eq!(value["forced_completion"], true);
        let round_trip: PhaseProgressStatsV2 = serde_json::from_value(value).unwrap();
        assert_eq!(round_trip, flagged);
    }
}
