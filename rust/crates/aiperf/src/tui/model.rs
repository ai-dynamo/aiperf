// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dashboard input data, independent of the protocol that delivers it.

use std::time::{SystemTime, UNIX_EPOCH};

/// Nanoseconds per second.
const NS_PER_SEC: f64 = 1_000_000_000.0;

/// The wall clock as UNIX nanoseconds, the time base of every `*_ns` field.
#[must_use]
pub fn now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
}

/// Which credit phase a progress update describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    /// Warmup traffic (not measured).
    Warmup,
    /// The measured profiling phase.
    Profiling,
}

/// Combined request and record progress for one phase (oracle `CombinedPhaseStats`).
///
/// All `*_ns` values are wall-clock UNIX nanoseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct PhaseStats {
    /// Phase start.
    pub start_ns: Option<i64>,
    /// When the last credit was sent.
    pub sent_end_ns: Option<i64>,
    /// When the last request returned.
    pub requests_end_ns: Option<i64>,
    /// When the last record was processed.
    pub records_end_ns: Option<i64>,
    /// Requests sent so far.
    pub requests_sent: u64,
    /// Requests completed so far.
    pub requests_completed: u64,
    /// Requests cancelled so far.
    pub requests_cancelled: u64,
    /// Requests that returned errors.
    pub request_errors: u64,
    /// Sessions sent.
    pub sent_sessions: u64,
    /// Sessions completed.
    pub completed_sessions: u64,
    /// Sessions cancelled.
    pub cancelled_sessions: u64,
    /// Expected request count, when request-bounded.
    pub total_expected_requests: Option<u64>,
    /// Expected session count, when session-bounded.
    pub expected_num_sessions: Option<u64>,
    /// Expected duration, when time-bounded.
    pub expected_duration_sec: Option<f64>,
    /// Grace period after sending stops.
    pub expected_grace_period_sec: Option<f64>,
    /// The phase timed out and entered its grace period.
    pub timeout_triggered: bool,
    /// Records processed successfully.
    pub success_records: u64,
    /// Records processed with errors.
    pub error_records: u64,
    /// Final completed request count once the phase completes.
    pub final_requests_completed: Option<u64>,
    /// Request throughput.
    pub requests_per_second: Option<f64>,
    /// Record processing throughput.
    pub records_per_second: Option<f64>,
    /// Remaining request time estimate.
    pub requests_eta_sec: Option<f64>,
    /// Remaining record time estimate.
    pub records_eta_sec: Option<f64>,
}

#[allow(clippy::cast_precision_loss)]
impl PhaseStats {
    /// In-flight requests (current concurrency).
    #[must_use]
    pub fn in_flight_requests(&self) -> u64 {
        self.requests_sent
            .saturating_sub(self.requests_completed)
            .saturating_sub(self.requests_cancelled)
    }

    /// All requests returned.
    #[must_use]
    pub const fn is_requests_complete(&self) -> bool {
        self.requests_end_ns.is_some()
    }

    /// All records processed.
    #[must_use]
    pub const fn is_records_complete(&self) -> bool {
        self.records_end_ns.is_some()
    }

    /// `requests_elapsed_time`.
    #[must_use]
    pub fn requests_elapsed_time(&self, now_ns: i64) -> f64 {
        match (self.start_ns, self.requests_end_ns) {
            (None, _) => 0.0,
            (Some(start), Some(end)) => (end - start) as f64 / NS_PER_SEC,
            (Some(start), None) => (now_ns - start) as f64 / NS_PER_SEC,
        }
    }

    /// `records_elapsed_time`.
    #[must_use]
    pub fn records_elapsed_time(&self, now_ns: i64) -> f64 {
        match (self.start_ns, self.records_end_ns) {
            (None, _) => 0.0,
            (Some(start), Some(end)) => (end - start) as f64 / NS_PER_SEC,
            (Some(start), None) => (now_ns - start) as f64 / NS_PER_SEC,
        }
    }

    /// `requests_progress_percent`: the most advanced bound, capped at 100.
    #[must_use]
    pub fn requests_progress_percent(&self, now_ns: i64) -> Option<f64> {
        let start = self.start_ns?;
        if self.is_requests_complete() {
            return Some(100.0);
        }
        let mut pct: Option<f64> = None;
        let mut push = |v: f64| pct = Some(pct.map_or(v, |p: f64| p.max(v)));
        if let Some(total) = self.total_expected_requests.filter(|t| *t > 0) {
            push(self.requests_completed as f64 / total as f64 * 100.0);
        }
        if let Some(duration) = self.expected_duration_sec.filter(|d| *d != 0.0) {
            push((now_ns - start) as f64 / (duration * NS_PER_SEC) * 100.0);
        }
        if let Some(sessions) = self.expected_num_sessions.filter(|s| *s > 0) {
            push(self.completed_sessions as f64 / sessions as f64 * 100.0);
        }
        pct.map(|p| p.min(100.0))
    }

    /// Records processed (success + errors).
    #[must_use]
    pub const fn total_records(&self) -> u64 {
        self.success_records + self.error_records
    }

    /// `records_error_percent`.
    #[must_use]
    pub fn records_error_percent(&self) -> f64 {
        let total = self.total_records();
        if total == 0 {
            0.0
        } else {
            self.error_records as f64 / total as f64 * 100.0
        }
    }

    /// `records_progress_percent`.
    #[must_use]
    pub fn records_progress_percent(&self) -> Option<f64> {
        if let Some(done) = self.final_requests_completed.filter(|d| *d > 0) {
            return Some(self.total_records() as f64 / done as f64 * 100.0);
        }
        self.total_expected_requests
            .filter(|t| *t > 0)
            .map(|t| self.total_records() as f64 / t as f64 * 100.0)
    }
}

/// One resolved row of the real-time metrics table.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricRow {
    /// Stable metric identifier.
    pub tag: String,
    /// Display header including the unit suffix when shown.
    pub label: String,
    /// Catalog display order; `None` sorts after every ordered metric.
    pub display_order: Option<i64>,
    /// `avg, min, max, p99, p90, p50, std` in display units.
    pub values: [Option<f64>; 7],
}

/// The oracle display header: `short_header or header`, plus ` (unit)` unless hidden.
#[must_use]
pub fn metric_label(
    header: &str,
    short_header: Option<&str>,
    unit: Option<&str>,
    hide_unit: bool,
) -> String {
    let base = short_header.filter(|s| !s.is_empty()).unwrap_or(header);
    match unit.filter(|u| !u.is_empty()) {
        Some(unit) if !hide_unit => format!("{base} ({unit})"),
        _ => base.to_owned(),
    }
}

/// Worker health classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkerStatus {
    /// Normal.
    Healthy,
    /// Saturated CPU.
    HighLoad,
    /// Reporting errors.
    Error,
    /// No recent work.
    Idle,
    /// Heartbeat lost.
    Stale,
}

impl WorkerStatus {
    /// Summary order (`WorkerStatus` enum order in the oracle).
    pub const ALL: [Self; 5] = [
        Self::Healthy,
        Self::HighLoad,
        Self::Error,
        Self::Idle,
        Self::Stale,
    ];

    /// Lowercase label with spaces (`high load`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::HighLoad => "high load",
            Self::Error => "error",
            Self::Idle => "idle",
            Self::Stale => "stale",
        }
    }

    /// Title-case label (`High Load`).
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Healthy => "Healthy",
            Self::HighLoad => "High Load",
            Self::Error => "Error",
            Self::Idle => "Idle",
            Self::Stale => "Stale",
        }
    }
}

/// One worker table row.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerRow {
    /// Worker identifier.
    pub worker_id: String,
    /// Classified status.
    pub status: WorkerStatus,
    /// Tasks in progress.
    pub in_flight: u64,
    /// Tasks completed.
    pub completed: u64,
    /// Tasks failed.
    pub failed: u64,
    /// CPU percent, when sampled.
    pub cpu_percent: Option<f64>,
    /// Resident memory bytes, when sampled.
    pub memory_bytes: Option<u64>,
    /// Bytes read (I/O chars), when sampled.
    pub read_bytes: Option<u64>,
    /// Bytes written (I/O chars), when sampled.
    pub write_bytes: Option<u64>,
}

/// One GPU's live telemetry block.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuBlock {
    /// Stable identity (endpoint + uuid) used to keep block order.
    pub key: String,
    /// Telemetry source endpoint (`localhost:9401`).
    pub endpoint: String,
    /// GPU index.
    pub gpu_index: u32,
    /// GPU model name.
    pub model: String,
    /// Metric rows in arrival order.
    pub rows: Vec<GpuMetricRow>,
}

/// One GPU metric row.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuMetricRow {
    /// Stable identifier.
    pub tag: String,
    /// `"Name (unit)"`.
    pub label: String,
    /// `current, avg, min, max, p99, p90, p50, std`.
    pub values: [Option<f64>; 8],
}

/// One application log record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogRecord {
    /// Local wall-clock `HH:MM:SS.mmm`.
    pub timestamp: String,
    /// Level name (`INFO`, `WARNING`, ...).
    pub level: String,
    /// Message text.
    pub message: String,
    /// Source file name, when known.
    pub filename: Option<String>,
    /// Source line, when known.
    pub lineno: Option<u32>,
}

// ---- Memory diagnostics ---------------------------------------------------
//
// Host-projected mirror of the core retained-memory diagnostic and the scoped
// process-memory sample (`aiperf_core::host_probe`'s `memory_footprint` /
// `process_memory`). The TUI module has no `aiperf_core::host_probe`
// dependency, so
// the CLI host projection
// converts field-by-field (including the single KiB-to-bytes conversion) into
// these plain types. Retained-structure accounting is rendered distinctly from
// OS residency: the two are never summed, and unavailable data is named, never
// rendered as zero.

/// What one accounted byte total establishes (mirror of the core basis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainedBasis {
    /// The value's inline layout, not necessarily stack memory.
    InlineLayout,
    /// Requested Vec/String/Box capacity, excluding allocator bookkeeping.
    RequestedCapacity,
    /// Public map capacity/length times entry size; bucket/node overhead excluded.
    TableCapacityLowerBound,
    /// Unique visible shared-byte address ranges; opaque backing slack excluded.
    SharedVisibleLowerBound,
}

impl RetainedBasis {
    /// Display label; inline/requested figures are exact, the rest are bounds.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InlineLayout => "inline layout",
            Self::RequestedCapacity => "requested capacity",
            Self::TableCapacityLowerBound => "table capacity lower bound",
            Self::SharedVisibleLowerBound => "shared visible lower bound",
        }
    }
}

/// One retained-structure component row (host-projected core row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainedComponentRow {
    /// Owning structure and field name.
    pub name: String,
    /// Inline element size used for this row.
    pub element_bytes: u64,
    /// Live elements/references before shared deduplication.
    pub elements: u64,
    /// Reserved elements, or the explicitly labelled public lower bound.
    pub capacity: u64,
    /// Bytes occupied by live elements before shared deduplication.
    pub live_bytes: u64,
    /// Capacity bytes, with visible shared ranges counted only on first sight.
    pub accounted_bytes: u64,
    /// Exact layout/capacity versus a labelled lower bound.
    pub basis: RetainedBasis,
}

/// A retained-structure inventory for one diagnostic subject. Never merged
/// with OS residency; allocator slack and diagnostic allocations are labelled,
/// not counted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainedMemoryReport {
    /// Capture time as wall-clock UNIX nanoseconds (the `now_ns` time base).
    pub captured_at_ns: i64,
    /// Component rows; a stable prefix when `omitted_components` is nonzero.
    pub components: Vec<RetainedComponentRow>,
    /// Rows withheld by the producer's frame budget; `accounted_bytes` still
    /// covers every row including omitted ones, so the omission is about the
    /// displayed row list, never the total. Zero means the row set is complete.
    pub omitted_components: u64,
    /// Sum of all accounted rows; absent if arithmetic overflowed (never a
    /// saturated or zeroed fake).
    pub accounted_bytes: Option<u64>,
    /// Owners/classes lacking a concrete diagnostic implementation, verbatim;
    /// never hidden as zero.
    pub untracked_owners: Vec<String>,
    /// Count of distinct shared objects traversed, excluding byte-range aliases.
    pub shared_objects: u64,
    /// Whether a counter exceeded its representable range.
    pub overflowed: bool,
    /// Allocator headers, size-class slack and fragmentation counted or not.
    pub allocator_overhead_included: bool,
    /// Diagnostic collector allocations counted or not.
    pub diagnostic_allocations_included: bool,
}

/// One scoped OS residency sample; strictly separate from retained accounting.
/// All values are bytes (the host converts the wire `*_kib` fields exactly
/// once). `Some` only when measured completely; `None` renders unavailable,
/// never zero. No RSS-to-PSS inference anywhere.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OsMemorySample {
    /// Producer-described scope label, rendered verbatim and never editorialized
    /// into a benchmark-wide total (for example "session" and "owned tree"
    /// scopes stay visibly distinct).
    pub scope: String,
    /// Sample time as wall-clock UNIX nanoseconds (the `now_ns` time base).
    pub sampled_at_ns: i64,
    /// Resident pages.
    pub rss_bytes: Option<u64>,
    /// Proportional share of resident pages.
    pub pss_bytes: Option<u64>,
    /// Proportional anonymous pages, when exposed by the kernel.
    pub pss_anon_bytes: Option<u64>,
    /// Proportional file-backed pages, when exposed by the kernel.
    pub pss_file_bytes: Option<u64>,
    /// Proportional shared-memory pages, when exposed by the kernel.
    pub pss_shmem_bytes: Option<u64>,
    /// Clean private resident pages.
    pub private_clean_bytes: Option<u64>,
    /// Dirty private resident pages.
    pub private_dirty_bytes: Option<u64>,
    /// Kernel `VmHWM` for a single-process scope only: rendered "kernel peak
    /// RSS", never summed across members, never labelled a PSS peak.
    pub peak_rss_bytes: Option<u64>,
    /// False when any member/scan failed: every total is `None` and
    /// `scan_error` says why (producer-bounded).
    pub is_complete: bool,
    /// First scan/membership failure plus a count of the rest, when partial.
    pub scan_error: Option<String>,
}

/// Honest section availability: missing data names its reason, never zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryAvailability<T> {
    /// The producer delivered the section.
    Available(T),
    /// This platform/host cannot produce the section.
    Unsupported,
    /// Production failed; the reason is rendered verbatim.
    Unavailable(String),
}

/// One subject's memory diagnostic delivery within a [`MemoryFrame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    /// Stable subject identity within its frame (for example
    /// `owned_tree:4312:1737340800`, `worker:worker_0`).
    pub key: String,
    /// Producer-described subject label, rendered verbatim.
    pub subject: String,
    /// Retained-structure inventory section.
    pub retained: MemoryAvailability<RetainedMemoryReport>,
    /// Scoped OS residency section; `None` when the subject owns no OS process
    /// of its own (for example a worker inside the current process) — a
    /// by-construction absence, distinct from a failed or unsupported read.
    pub os: Option<MemoryAvailability<OsMemorySample>>,
}

/// Which lifecycle point one memory inventory frame describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryInventoryPoint {
    /// Captured at stage admission.
    Admission,
    /// Captured at run finalization.
    Final,
    /// Captured by an explicit control request mid-run.
    OnDemand,
}

impl MemoryInventoryPoint {
    /// Display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Admission => "admission",
            Self::Final => "final",
            Self::OnDemand => "on_demand",
        }
    }
}

/// One retained-structure coverage class (closed producer vocabulary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryInventoryClass {
    /// Compiled plans and their arenas.
    PlansArenas,
    /// The shared segment store.
    SharedStore,
    /// Per-worker static structures.
    WorkerStatics,
    /// Pinned catalog data (present only with a prepared catalog).
    Pins,
    /// Live sinks; absent from admission and final points by construction.
    ActiveSinks,
}

impl MemoryInventoryClass {
    /// Display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PlansArenas => "plans/arenas",
            Self::SharedStore => "shared store",
            Self::WorkerStatics => "worker-local state",
            Self::Pins => "pins",
            Self::ActiveSinks => "active sinks",
        }
    }
}

/// Frame-level coverage summary: which classes and workers one inventory
/// actually observed, so absent coverage is named instead of implied.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryCoverage {
    /// Classes this frame's inventories cover.
    pub classes_present: Vec<MemoryInventoryClass>,
    /// Known classes this frame does not cover (for example active sinks at
    /// admission/final points).
    pub classes_absent: Vec<MemoryInventoryClass>,
    /// Worker subjects the producer expected.
    pub workers_expected: u64,
    /// Worker subjects actually observed in `subjects`.
    pub workers_observed: u64,
    /// Expected workers with no usable diagnostic, verbatim.
    pub workers_unavailable: Vec<String>,
    /// Honest residency note (for example "owned-tree sample unavailable;
    /// current-process only"), when the producer supplies one.
    pub residency_note: Option<String>,
}

/// Maximum independently retained inventory groups, including the local scope.
/// Excess group reports are explicitly counted by the inbox and panel.
pub const MAX_MEMORY_GROUPS: usize = 128;

/// One inventory frame: latest delivery replaces the previous one whole within
/// its worker group; groups, points and subjects are never summed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryFrame {
    /// Remote worker group, or the independent local/coordinator publication.
    pub worker_group_id: Option<u32>,
    /// Producer revision within this group's stream.
    pub revision: u64,
    /// Lifecycle point this frame describes.
    pub point: MemoryInventoryPoint,
    /// Observation time as wall-clock UNIX nanoseconds (the `now_ns` base).
    pub observed_at_ns: i64,
    /// Frame-level coverage summary.
    pub coverage: MemoryCoverage,
    /// Per-subject diagnostics in producer order.
    pub subjects: Vec<MemoryReport>,
    /// Subjects dropped entirely by the producer's frame budget.
    pub omitted_scopes: u64,
    /// Where the full untruncated inventory artifact was written, when the
    /// producer published one; the panel points here whenever rows or subjects
    /// were omitted.
    pub detail_artifact: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_takes_the_most_advanced_bound() {
        let stats = PhaseStats {
            start_ns: Some(0),
            requests_completed: 30,
            total_expected_requests: Some(100),
            expected_duration_sec: Some(10.0),
            ..PhaseStats::default()
        };
        assert_eq!(stats.requests_progress_percent(5_000_000_000), Some(50.0));
        assert_eq!(stats.requests_progress_percent(20_000_000_000), Some(100.0));
    }

    #[test]
    fn labels_follow_short_header_rules() {
        assert_eq!(
            metric_label("Time to First Token", Some("TTFT"), Some("ms"), false),
            "TTFT (ms)"
        );
        assert_eq!(
            metric_label(
                "Request Throughput",
                Some("Req/sec"),
                Some("requests/sec"),
                true
            ),
            "Req/sec"
        );
        assert_eq!(
            metric_label("Custom", None, Some("widgets"), false),
            "Custom (widgets)"
        );
    }

    #[test]
    fn retained_basis_labels_distinguish_exact_figures_from_lower_bounds() {
        assert_eq!(RetainedBasis::InlineLayout.label(), "inline layout");
        assert_eq!(
            RetainedBasis::RequestedCapacity.label(),
            "requested capacity"
        );
        assert_eq!(
            RetainedBasis::TableCapacityLowerBound.label(),
            "table capacity lower bound"
        );
        assert_eq!(
            RetainedBasis::SharedVisibleLowerBound.label(),
            "shared visible lower bound"
        );
    }

    #[test]
    fn memory_inventory_labels_are_stable() {
        assert_eq!(MemoryInventoryPoint::Admission.label(), "admission");
        assert_eq!(MemoryInventoryPoint::Final.label(), "final");
        assert_eq!(MemoryInventoryClass::PlansArenas.label(), "plans/arenas");
        assert_eq!(MemoryInventoryClass::SharedStore.label(), "shared store");
        assert_eq!(
            MemoryInventoryClass::WorkerStatics.label(),
            "worker-local state"
        );
        assert_eq!(MemoryInventoryClass::Pins.label(), "pins");
        assert_eq!(MemoryInventoryClass::ActiveSinks.label(), "active sinks");
    }
}
