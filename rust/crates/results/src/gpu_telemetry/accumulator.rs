// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GPU gauge accumulation, boundary-counter attribution, and efficiency joins.
//!
//! Per-GPU distributions and cross-GPU rollups use a NaN-aware `ddof=1` kernel.
//! Counter deltas use exact synchronous phase snapshots, a source-grounded reset
//! clamp, and MJ-to-J rollup.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use aiperf_core::model::metrics::{
    Accumulator, AccumulatorSummary, DiagnosticEntry, DiagnosticScope, ExportContext, MetricValue,
    Phase as MetricsPhase, SidecarMetric, SidecarSeries, SidecarStats, boundary_counter_delta,
    linear_distribution,
};
use aiperf_core::model::report::metric_tag::MetricTagId;

use crate::gpu_telemetry::fields::{
    AMD_METRICS, DCGM_METRICS, GpuMetricKind, RuntimeGpuMetricSpec,
};
use crate::gpu_telemetry::model::{
    AMD_GPU_TELEMETRY_PLATFORM, GpuBoundarySnapshot, GpuMetadata, GpuSeriesKey, GpuTelemetryRecord,
    NVIDIA_GPU_TELEMETRY_PLATFORM,
};
use crate::gpu_telemetry::source::GpuTelemetryError;

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;
const MEGAJOULE_TO_JOULE: f64 = 1_000_000.0;
const JOULES_TO_MILLIJOULES: f64 = 1_000.0;
const MILLISECONDS_PER_SECOND: f64 = 1_000.0;
/// @env type: i64 nanoseconds
/// @env default: const
/// @env description: Grace window in nanoseconds appended to each exact phase end, or to the aggregate run's latest profiling request end, when computing GPU energy-counter deltas and telemetry exports, so a trailing cadence scrape can be included; accepted range is 0-60000000000, matching Python's `AIPERF_GPU_FINAL_SCRAPE_GRACE_NS`. Zero restores the corresponding ungraced end filter. An invalid value fails GPU telemetry preparation.
pub const FINAL_SCRAPE_GRACE_ENV: &str = "AIPERF_GPU_FINAL_SCRAPE_GRACE_NS";
/// Oracle's default final scrape grace (two default 333 ms collection intervals).
pub const DEFAULT_FINAL_SCRAPE_GRACE_NS: i64 = 666_000_000;
/// Oracle's maximum configured grace window.
pub const MAX_FINAL_SCRAPE_GRACE_NS: i64 = 60_000_000_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GpuSample {
    timestamp_ns: i64,
    metrics: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GpuSeriesState {
    metadata: GpuMetadata,
    samples: Vec<GpuSample>,
}

/// Exact phase snapshots with an inclusive, bounded oracle energy window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuPhaseBoundary {
    /// Counter values forced at phase start.
    pub start: GpuBoundarySnapshot,
    /// Counter values forced after the profiling phase.
    pub end: GpuBoundarySnapshot,
    gauge_start_ns: i64,
    gauge_end_ns: i64,
    energy_end_ns: i64,
}

impl GpuPhaseBoundary {
    /// Validates and builds a phase boundary pair.
    pub fn new(
        start: GpuBoundarySnapshot,
        end: GpuBoundarySnapshot,
    ) -> Result<Self, GpuTelemetryError> {
        if end.timestamp_ns < start.timestamp_ns {
            return Err(GpuTelemetryError::InvalidBoundary {
                start_ns: start.timestamp_ns,
                end_ns: end.timestamp_ns,
            });
        }
        let gauge_start_ns = start.timestamp_ns;
        let gauge_end_ns = end.timestamp_ns;
        let energy_end_ns = end
            .timestamp_ns
            .saturating_add(DEFAULT_FINAL_SCRAPE_GRACE_NS);
        Ok(Self {
            start,
            end,
            gauge_start_ns,
            gauge_end_ns,
            energy_end_ns,
        })
    }

    /// Override the inclusive energy window with a validated oracle grace.
    pub fn with_energy_grace_ns(mut self, grace_ns: i64) -> Result<Self, GpuTelemetryError> {
        if !(0..=MAX_FINAL_SCRAPE_GRACE_NS).contains(&grace_ns) {
            return Err(GpuTelemetryError::InvalidGrace(grace_ns));
        }
        self.energy_end_ns = self.end.timestamp_ns.saturating_add(grace_ns);
        Ok(self)
    }

    /// Widens gauge inclusion to successful source-boundary scrape times.
    pub fn with_gauge_window(mut self, start_scrape_ns: i64, end_scrape_ns: i64) -> Self {
        self.gauge_start_ns = self.gauge_start_ns.min(start_scrape_ns);
        self.gauge_end_ns = self.gauge_end_ns.max(end_scrape_ns);
        self
    }

    /// Exact authoritative phase duration in seconds.
    pub fn duration_seconds(&self) -> Option<f64> {
        let duration_ns = self.end.timestamp_ns - self.start.timestamp_ns;
        (duration_ns > 0).then_some(duration_ns as f64 / NANOS_PER_SECOND)
    }
}

/// Incompatibility detected while merging worker-local GPU telemetry state.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GpuMergeError {
    /// Two worker groups claimed ownership of the same endpoint/device series.
    #[error("duplicate GPU telemetry owner for {} at {}", .0.gpu_uuid, .0.endpoint_url)]
    DuplicateOwner(GpuSeriesKey),
    /// The same endpoint/UUID key carried different metadata.
    #[error("conflicting GPU metadata for {} at {}", .0.gpu_uuid, .0.endpoint_url)]
    MetadataConflict(GpuSeriesKey),
    /// Workers carried overlapping phase-boundary ownership without a series owner.
    #[error("conflicting GPU phase-boundary ownership")]
    BoundaryConflict,
    /// Rebasing a measured GPU timestamp exceeded the signed timeline range.
    #[error("GPU telemetry timeline timestamp overflow")]
    TimelineOverflow,
}

/// Invalid runtime metric registration.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GpuMetricRegistrationError {
    /// A custom field did not provide a stable name.
    #[error("GPU telemetry metric name cannot be empty")]
    EmptyName,
    /// A custom field collided with a built-in or earlier custom field.
    #[error("duplicate GPU telemetry metric {0:?}")]
    DuplicateName(String),
}

/// Run-level inference metrics fed into GPU energy-efficiency derivation.
///
/// Every field is optional: each derived metric in [`GpuTelemetryAccumulator::summarize_phase`]
/// is emitted only when its own required inputs are present and finite, mirroring
/// Python's per-metric truthy guards in
/// `EnergyEfficiencyAnalyzer._energy_ratio_metrics`/`_per_watt_metrics`.
/// A run with no GPU
/// telemetry, or an inference metric not yet computed, simply leaves the
/// corresponding energy-efficiency metric absent rather than reporting a
/// misleading zero or infinity.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnergyEfficiencyInputs {
    /// Total output sequence length across the phase (`TotalOutputSequenceLength`).
    pub total_output_tokens: Option<f64>,
    /// Total input sequence length across the phase (`TotalInputSequenceLength`).
    pub total_input_tokens: Option<f64>,
    /// Profiling-phase concurrency (users), source for `EnergyPerUser`.
    pub concurrency: Option<u64>,
    /// Completed request count (`RequestCount`), source for `EnergyPerRequest`
    /// and, combined with latency, `EnergyDelayProduct`.
    pub request_count: Option<f64>,
    /// Mean request latency in milliseconds (`RequestLatency`), source for
    /// `EnergyDelayProduct`.
    pub mean_request_latency_ms: Option<f64>,
    /// Request throughput (`RequestThroughput`), source for `PerformancePerWatt`.
    pub request_throughput: Option<f64>,
    /// Output token throughput (`OutputTokenThroughput`), source for
    /// `OutputTpsPerWatt`.
    pub output_token_throughput: Option<f64>,
    /// Goodput (`Goodput`), source for `GoodputPerWatt`.
    pub goodput: Option<f64>,
}

/// Fully computed GPU telemetry output for one authoritative phase.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuTelemetrySummary {
    sidecar_metrics: BTreeMap<String, SidecarMetric>,
    injections: BTreeMap<MetricTagId, MetricValue>,
    diagnostics: Vec<DiagnosticEntry>,
    power_gpu_count: usize,
    energy_gpu_count: usize,
}

impl GpuTelemetrySummary {
    /// Returns per-GPU metrics keyed by normalized signal name.
    pub fn sidecar_metrics(&self) -> &BTreeMap<String, SidecarMetric> {
        &self.sidecar_metrics
    }

    /// Returns catalog scalar joins keyed by native metric identity.
    pub fn injections(&self) -> &BTreeMap<MetricTagId, MetricValue> {
        &self.injections
    }

    /// Number of GPUs contributing to total power.
    pub fn power_gpu_count(&self) -> usize {
        self.power_gpu_count
    }

    /// Number of GPUs contributing to total energy.
    pub fn energy_gpu_count(&self) -> usize {
        self.energy_gpu_count
    }

    /// Report-visible reasons a telemetry summary was degraded or omitted.
    pub fn diagnostics(&self) -> &[DiagnosticEntry] {
        &self.diagnostics
    }

    fn degraded(reason: &'static str) -> Self {
        Self {
            diagnostics: vec![DiagnosticEntry {
                metric: MetricTagId::TotalGpuEnergy.as_str(),
                reason,
                scope: DiagnosticScope::Run,
            }],
            ..Self::default()
        }
    }

    /// Attaches scalar joins and per-GPU series to an already-produced summary.
    ///
    /// This path lets finalization read `total_output_tokens` from the primary
    /// summary, compute tokens/J, and then complete that same summary without a
    /// second request-metrics pass.
    pub fn attach_to(&self, summary: &mut AccumulatorSummary) {
        for (tag, value) in &self.injections {
            summary.insert(*tag, *value);
        }
        summary.diagnostics.extend(self.diagnostics.iter().copied());
        summary.extend_sidecar_metrics(
            self.sidecar_metrics
                .iter()
                .map(|(name, metric)| (name.clone(), metric.clone())),
        );
    }
}

/// Running statistics of one live metric series.
#[derive(Debug, Clone, Default, PartialEq)]
struct LiveStats {
    /// Every value, kept sorted for exact linear percentiles.
    sorted: Vec<f64>,
    /// Plain sum for the average (numpy's `mean`); Welford below is for std.
    sum: f64,
    /// Values folded in so far.
    count: usize,
    /// Welford running mean and sum of squared deviations.
    mean: f64,
    m2: f64,
    /// The value with the latest timestamp.
    current: f64,
    current_ns: i64,
}

impl LiveStats {
    /// Fold in `fresh` `(timestamp, value)` samples. A tick's few new values
    /// are inserted in place; a large batch (a rebuild) is sorted once and
    /// merged in one linear pass.
    ///
    /// `sorted` stays totally ordered by `f64::total_cmp`, so percentiles are
    /// exact either way. The split exists because the common tick publishes
    /// one value below the retained maximum: inserting it shifts the tail in
    /// place, while a merge would rebuild the whole vector into a fresh
    /// allocation on every publish. Above `INSERT_IN_PLACE_MAX` both
    /// strategies merge. The `gpu_telemetry_live_merge` bench compares the two.
    fn extend(&mut self, mut fresh: Vec<(i64, f64)>) {
        if fresh.is_empty() {
            return;
        }
        for &(timestamp_ns, value) in &fresh {
            self.sum += value;
            #[allow(clippy::cast_precision_loss)]
            let count = (self.count + 1) as f64;
            let delta = value - self.mean;
            self.mean += delta / count;
            self.m2 += delta * (value - self.mean);
            if self.count == 0 || timestamp_ns >= self.current_ns {
                self.current = value;
                self.current_ns = timestamp_ns;
            }
            self.count += 1;
        }
        if fresh.len() <= INSERT_IN_PLACE_MAX {
            for (_, value) in fresh {
                let position = self.sorted.partition_point(|x| x.total_cmp(&value).is_le());
                self.sorted.insert(position, value);
            }
            return;
        }
        fresh.sort_by(|a, b| a.1.total_cmp(&b.1));
        if self
            .sorted
            .last()
            .is_none_or(|last| fresh[0].1.total_cmp(last).is_ge())
        {
            self.sorted
                .extend(fresh.into_iter().map(|(_, value)| value));
            return;
        }
        let old = std::mem::take(&mut self.sorted);
        let mut merged = Vec::with_capacity(old.len() + fresh.len());
        let (mut left, mut right) = (old.into_iter().peekable(), fresh.into_iter().peekable());
        while let (Some(&a), Some(&(_, b))) = (left.peek(), right.peek()) {
            if a.total_cmp(&b).is_le() {
                merged.push(a);
                left.next();
            } else {
                merged.push(b);
                right.next();
            }
        }
        merged.extend(left);
        merged.extend(right.map(|(_, value)| value));
        self.sorted = merged;
    }
}

/// New values per metric at or below which [`LiveStats::extend`] inserts in
/// place (one shift each) rather than rebuilding the sorted values.
const INSERT_IN_PLACE_MAX: usize = 16;

/// One live publisher's incremental view of an accumulator's live statistics:
/// each [`GpuTelemetryAccumulator::live_series`] call folds in only the
/// samples added since the previous call. Accumulators that never publish
/// keep no live state at all.
#[derive(Debug, Default)]
pub struct GpuLiveCache {
    /// The accumulator generation this cache reflects.
    generation: u64,
    /// Per series: samples folded in so far, and per-metric statistics.
    series: BTreeMap<GpuSeriesKey, (usize, BTreeMap<String, LiveStats>)>,
}

/// Append-only, lock-free GPU telemetry accumulator.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTelemetryAccumulator {
    timestamps_ns: Vec<i64>,
    series: BTreeMap<GpuSeriesKey, GpuSeriesState>,
    /// Bumped whenever samples move other than by appending (an out-of-order
    /// sample, a merge), so a [`GpuLiveCache`] knows to rebuild.
    live_generation: u64,
    phase_boundary: Option<GpuPhaseBoundary>,
    metric_specs: BTreeMap<String, RuntimeGpuMetricSpec>,
    /// Runtime-custom registration order from the authored metric CSV.
    custom_order: BTreeMap<String, usize>,
}

impl Default for GpuTelemetryAccumulator {
    fn default() -> Self {
        let metric_specs = DCGM_METRICS
            .iter()
            .chain(AMD_METRICS)
            .map(|spec| {
                let runtime = RuntimeGpuMetricSpec::from(spec);
                (runtime.name.clone(), runtime)
            })
            .collect();
        Self {
            timestamps_ns: Vec::new(),
            series: BTreeMap::new(),
            live_generation: 0,
            phase_boundary: None,
            metric_specs,
            custom_order: BTreeMap::new(),
        }
    }
}

impl GpuTelemetryAccumulator {
    /// Builds an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds Config-v2 or extension-owned signals without replacing built-ins.
    pub fn with_additional_metric_specs(
        mut self,
        specs: impl IntoIterator<Item = RuntimeGpuMetricSpec>,
    ) -> Result<Self, GpuMetricRegistrationError> {
        for spec in specs {
            if spec.name.trim().is_empty() {
                return Err(GpuMetricRegistrationError::EmptyName);
            }
            if self.metric_specs.contains_key(&spec.name) {
                return Err(GpuMetricRegistrationError::DuplicateName(spec.name));
            }
            if crate::gpu_telemetry::fields::metric_spec(&spec.name).is_none() {
                let order = self.custom_order.len();
                self.custom_order.insert(spec.name.clone(), order);
            }
            self.metric_specs.insert(spec.name.clone(), spec);
        }
        Ok(self)
    }

    /// Number of ingested per-GPU records.
    pub fn len(&self) -> usize {
        self.timestamps_ns.len()
    }

    /// Whether no per-GPU record has been ingested.
    pub fn is_empty(&self) -> bool {
        self.timestamps_ns.is_empty()
    }

    /// Materializes the raw per-GPU scrape records in deterministic time order.
    ///
    /// Native-v2 reporting stays columnar through [`summarize_phase`](Self::summarize_phase).
    /// This colder clone path serves telemetry JSONL artifact consumers.
    pub fn records(&self) -> Vec<GpuTelemetryRecord> {
        let mut records = self
            .series
            .iter()
            .flat_map(|(key, state)| {
                state.samples.iter().map(move |sample| GpuTelemetryRecord {
                    timestamp_ns: sample.timestamp_ns,
                    endpoint_url: key.endpoint_url.clone(),
                    metadata: state.metadata.clone(),
                    metrics: sample.metrics.clone(),
                })
            })
            .collect::<Vec<_>>();
        records.sort_by(|left, right| {
            left.timestamp_ns
                .cmp(&right.timestamp_ns)
                .then_with(|| left.endpoint_url.cmp(&right.endpoint_url))
                .then_with(|| left.metadata.gpu_index.cmp(&right.metadata.gpu_index))
                .then_with(|| left.metadata.gpu_uuid.cmp(&right.metadata.gpu_uuid))
        });
        records
    }

    /// Appends one decoded per-GPU scrape record.
    pub fn ingest_record(&mut self, record: &GpuTelemetryRecord) {
        self.timestamps_ns.push(record.timestamp_ns);
        let key = record.series_key();
        let state = self.series.entry(key).or_insert_with(|| GpuSeriesState {
            metadata: record.metadata.clone(),
            samples: Vec::new(),
        });
        let sample = GpuSample {
            timestamp_ns: record.timestamp_ns,
            metrics: record
                .metrics
                .iter()
                .filter(|(_, value)| value.is_finite())
                .map(|(name, value)| (name.clone(), *value))
                .collect(),
        };
        let position = state
            .samples
            .partition_point(|existing| existing.timestamp_ns <= sample.timestamp_ns);
        if position != state.samples.len() {
            self.live_generation += 1;
        }
        state.samples.insert(position, sample);
    }

    /// Stores the exact snapshots used by [`Accumulator::export_results`].
    pub fn set_phase_boundary(&mut self, boundary: GpuPhaseBoundary) {
        self.phase_boundary = Some(boundary);
    }

    /// Computes per-GPU series and run-level efficiency joins in the export window.
    ///
    /// An unscoped export uses its retained phase boundary exactly. A profiling export
    /// instead requires the complete lifecycle window: substituting either retained
    /// whole-run bound would mix warmup or cooldown energy into profiling ratios.
    /// Complete bounds derive counter baselines from retained samples. Power closes at
    /// request end, while energy and exported gauges use the oracle's closing grace.
    pub fn summarize(
        &self,
        context: &ExportContext,
        inputs: &EnergyEfficiencyInputs,
    ) -> GpuTelemetrySummary {
        self.summarize_impl(context, inputs, false)
    }

    /// Summarizes a local scheduled run, retaining same-phase opening and
    /// closing gauge scrapes without widening the request-bounded power join.
    pub fn summarize_with_retained_gauges(
        &self,
        context: &ExportContext,
        inputs: &EnergyEfficiencyInputs,
    ) -> GpuTelemetrySummary {
        self.summarize_impl(context, inputs, true)
    }

    fn summarize_impl(
        &self,
        context: &ExportContext,
        inputs: &EnergyEfficiencyInputs,
        preserve_retained_gauges: bool,
    ) -> GpuTelemetrySummary {
        let Some(boundary) = self.phase_boundary.as_ref() else {
            return GpuTelemetrySummary::default();
        };
        let (Some(start_ns), Some(end_ns)) = (context.start_ns, context.end_ns) else {
            if context.phase != Some(MetricsPhase::Profiling)
                && context.start_ns.is_none()
                && context.end_ns.is_none()
            {
                return self.summarize_phase(boundary, inputs);
            }
            tracing::warn!(
                retained_start_ns = boundary.start.timestamp_ns,
                retained_end_ns = boundary.end.timestamp_ns,
                export_start_ns = ?context.start_ns,
                export_end_ns = ?context.end_ns,
                "GPU telemetry profiling export requires both lifecycle bounds; GPU summary is absent"
            );
            return GpuTelemetrySummary::degraded("profiling_window_incomplete");
        };
        let grace_ns = boundary
            .energy_end_ns
            .saturating_sub(boundary.end.timestamp_ns);
        let energy_end_ns = end_ns.saturating_add(grace_ns);
        let start = self.counter_snapshot_strictly_before(start_ns);
        let end = self.counter_snapshot_at_or_before(end_ns);
        let counter_end = self.counter_snapshot_at_or_before(energy_end_ns);
        match GpuPhaseBoundary::new(start, end) {
            Ok(mut export_boundary) => {
                export_boundary.energy_end_ns = energy_end_ns;
                if preserve_retained_gauges
                    && start_ns >= boundary.start.timestamp_ns
                    && end_ns <= boundary.end.timestamp_ns
                {
                    // A scheduled retained boundary covers this profiling window.
                    // Keep its opening/closing gauge coverage through request-end
                    // grace without moving the request-bounded power join.
                    export_boundary.gauge_start_ns = boundary.gauge_start_ns.min(start_ns);
                    export_boundary.gauge_end_ns =
                        boundary.gauge_end_ns.clamp(end_ns, energy_end_ns);
                } else {
                    // Independent and multi-phase run windows have no single retained
                    // phase barrier whose gauge bounds can be reused safely.
                    export_boundary.gauge_start_ns = start_ns;
                    export_boundary.gauge_end_ns = energy_end_ns;
                }
                self.summarize_with_counter_end(&export_boundary, inputs, Some(&counter_end))
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    start_ns,
                    end_ns,
                    "GPU telemetry export window is invalid; GPU summary is absent"
                );
                GpuTelemetrySummary::degraded("profiling_window_invalid")
            }
        }
    }

    /// Reconstructs the last counter values at or before a closing bound.
    fn counter_snapshot_at_or_before(&self, timestamp_ns: i64) -> GpuBoundarySnapshot {
        self.counter_snapshot(timestamp_ns, true)
    }

    /// Reconstructs the oracle's strict pre-start counter baseline independently
    /// for each device and counter. A forced at-start value belongs to the exact
    /// per-phase path, not this run-level baseline.
    fn counter_snapshot_strictly_before(&self, timestamp_ns: i64) -> GpuBoundarySnapshot {
        self.counter_snapshot(timestamp_ns, false)
    }

    fn counter_snapshot(&self, timestamp_ns: i64, inclusive: bool) -> GpuBoundarySnapshot {
        let counters = self
            .series
            .iter()
            .filter_map(|(key, state)| {
                let mut values = BTreeMap::new();
                for sample in state.samples.iter().rev().skip_while(|sample| {
                    sample.timestamp_ns > timestamp_ns
                        || (!inclusive && sample.timestamp_ns == timestamp_ns)
                }) {
                    for (name, value) in &sample.metrics {
                        if self.metric_specs.get(name).is_some_and(|spec| {
                            spec.kind == GpuMetricKind::Counter && value.is_finite()
                        }) {
                            values.entry(name.clone()).or_insert(*value);
                        }
                    }
                }
                (!values.is_empty()).then(|| (key.clone(), values))
            })
            .collect();
        GpuBoundarySnapshot {
            timestamp_ns,
            counters,
        }
    }

    /// Computes per-GPU series and run-level efficiency joins for one exact phase.
    pub fn summarize_phase(
        &self,
        boundary: &GpuPhaseBoundary,
        inputs: &EnergyEfficiencyInputs,
    ) -> GpuTelemetrySummary {
        self.summarize_with_counter_end(boundary, inputs, None)
    }

    fn summarize_with_counter_end(
        &self,
        boundary: &GpuPhaseBoundary,
        inputs: &EnergyEfficiencyInputs,
        counter_end: Option<&GpuBoundarySnapshot>,
    ) -> GpuTelemetrySummary {
        let mut summary = GpuTelemetrySummary::default();
        for spec in self.metric_specs.values() {
            let mut output_series = Vec::new();
            for (key, state) in &self.series {
                let stats = match spec.kind {
                    GpuMetricKind::Gauge => self.gauge_stats(key, state, spec, boundary),
                    GpuMetricKind::Counter => self.counter_stats(key, spec, boundary, counter_end),
                };
                if let Some(stats) = stats {
                    let mut labels = labels_for(&state.metadata);
                    if crate::gpu_telemetry::fields::metric_spec(&spec.name).is_none() {
                        labels.insert("telemetry_header".to_string(), spec.header.clone());
                        if let Some(order) = self.custom_order.get(&spec.name) {
                            labels.insert("telemetry_order".to_string(), order.to_string());
                        }
                    }
                    output_series.push(SidecarSeries {
                        labels: Some(labels),
                        endpoint_url: Some(key.endpoint_url.clone()),
                        stats,
                        timeslices: Vec::new(),
                    });
                }
            }
            if !output_series.is_empty() {
                summary.sidecar_metrics.insert(
                    spec.name.to_string(),
                    SidecarMetric::new(Some(spec.unit), output_series),
                );
            }
        }

        let (power_gpu_count, energy_gpu_count) =
            self.emit_energy_family(&mut summary, &NEUTRAL_ENERGY_FAMILY, None, boundary, inputs);
        summary.power_gpu_count = power_gpu_count;
        summary.energy_gpu_count = energy_gpu_count;

        // Port of `EnergyEfficiencyAnalyzer.analyze`'s vendor fan-out.
        // Python
        // reaches only vendors `available_platforms()` names; here a vendor
        // that contributed no device folds to zero counts and injects nothing,
        // which is the same outcome without the pre-pass.
        for (platform, family) in VENDOR_ENERGY_FAMILIES {
            self.emit_energy_family(&mut summary, family, Some(platform), boundary, inputs);
        }
        summary
    }

    /// Injects one energy-efficiency metric family and returns its
    /// `(power_gpu_count, energy_gpu_count)`.
    ///
    /// `platform` scopes the rollup to one vendor's devices and that vendor's
    /// own power/energy signal names; `None` folds every vendor into the
    /// whole-fleet rollup carried by the vendor-neutral tags.
    ///
    /// Ports `EnergyEfficiencyAnalyzer._analyze_vendor` and the
    /// `_resolve_energy`/`_energy_ratio_metrics`/`_per_watt_metrics` helpers it
    /// calls: every member is guarded on its own inputs, so a run missing one
    /// input still emits the rest.
    fn emit_energy_family(
        &self,
        summary: &mut GpuTelemetrySummary,
        family: &EnergyFamilyTags,
        platform: Option<&str>,
        boundary: &GpuPhaseBoundary,
        inputs: &EnergyEfficiencyInputs,
    ) -> (usize, usize) {
        let (total_power, power_gpu_count) = self.total_power(boundary, platform);
        let (mut total_energy, mut energy_gpu_count) = self.total_energy(boundary, platform);
        // Port of `EnergyEfficiencyAnalyzer._resolve_energy`'s power-integration
        // fallback: Python falls back whenever the resolved energy total is `<= 0`, not
        // only when no device exposed an energy counter at all. A fleet whose
        // counters all reset across the boundary still has `energy_gpu_count`
        // > 0 (real samples were seen) but `boundary_counter_delta` clamps
        // every device's contribution to 0.0, so gating on the count alone
        // would report a flat 0.0 J instead of estimating fleet energy as
        // fleet average power (W) times phase duration (s) -- the same
        // rectangular estimate Python uses, not a stepwise integral.
        if total_energy <= 0.0
            && power_gpu_count > 0
            && total_power > 0.0
            && let Some(duration_seconds) = boundary.duration_seconds()
        {
            total_energy = total_power * duration_seconds;
            energy_gpu_count = power_gpu_count;
        }
        if power_gpu_count > 0 {
            summary.injections.insert(
                family.total_power,
                MetricValue::from_f64(total_power, false),
            );
        }
        if energy_gpu_count > 0 {
            // The oracle emits the family only when the resolved energy total
            // is positive (`_analyze_vendor` returns early on UNAVAILABLE or
            // `total_energy_j <= 0`): a reset-clamped counter with no power
            // fallback emits nothing, so a zero total is never injected.
            if total_energy > 0.0 {
                summary.injections.insert(
                    family.total_energy,
                    MetricValue::from_f64(total_energy, false),
                );
                // The oracle guards both token ratios on truthy tokens
                // (`if output_tokens:`), so a genuine 0.0 omits them.
                if let Some(tokens) = inputs
                    .total_output_tokens
                    .filter(|value| value.is_finite() && *value != 0.0)
                {
                    summary.injections.insert(
                        family.output_tokens_per_joule,
                        MetricValue::from_f64(tokens / total_energy, false),
                    );
                }
                if let Some(users) = inputs.concurrency.filter(|value| *value > 0) {
                    summary.injections.insert(
                        family.energy_per_user,
                        MetricValue::from_f64(total_energy / users as f64, false),
                    );
                }

                // Port of `EnergyEfficiencyAnalyzer._energy_ratio_metrics`.
                // Python guards each ratio on its own truthy numerator/
                // denominator rather than a shared precondition, so a run
                // missing one input (e.g. no --osl) still emits the others.
                if let Some(tokens) = inputs
                    .total_output_tokens
                    .filter(|value| value.is_finite() && *value != 0.0)
                {
                    summary.injections.insert(
                        family.energy_per_output_token,
                        MetricValue::from_f64(total_energy * JOULES_TO_MILLIJOULES / tokens, false),
                    );
                }
                let total_tokens = inputs
                    .total_input_tokens
                    .filter(|value| value.is_finite())
                    .unwrap_or(0.0)
                    + inputs
                        .total_output_tokens
                        .filter(|value| value.is_finite())
                        .unwrap_or(0.0);
                if total_tokens > 0.0 {
                    summary.injections.insert(
                        family.energy_per_total_token,
                        MetricValue::from_f64(
                            total_energy * JOULES_TO_MILLIJOULES / total_tokens,
                            false,
                        ),
                    );
                }
                let energy_per_request_j = inputs
                    .request_count
                    .filter(|value| value.is_finite() && *value != 0.0)
                    .map(|request_count| total_energy / request_count);
                if let Some(per_request) = energy_per_request_j {
                    summary.injections.insert(
                        family.energy_per_request,
                        MetricValue::from_f64(per_request, false),
                    );
                }
                if let (Some(per_request), Some(latency_ms)) = (
                    energy_per_request_j,
                    inputs
                        .mean_request_latency_ms
                        .filter(|value| value.is_finite() && *value != 0.0),
                ) {
                    summary.injections.insert(
                        family.energy_delay_product,
                        MetricValue::from_f64(
                            per_request * (latency_ms / MILLISECONDS_PER_SECOND),
                            false,
                        ),
                    );
                }
            }
        }

        // Average power and the per-watt ratios both require a finite phase
        // duration. The power-integration fallback above already makes
        // `total_energy / duration_seconds` equal Python's `avg_power_w` in
        // both energy-source branches (`_resolve_energy`): in the DCGM-counter
        // branch it is literally `energy_j / duration_s`, and in the fallback
        // branch `total_energy` was just set to `total_power * duration_seconds`,
        // so dividing back out returns `total_power` -- Python's `power_w`.
        if let Some(duration_seconds) = boundary.duration_seconds()
            && energy_gpu_count > 0
            && total_energy > 0.0
        {
            let avg_power_w = total_energy / duration_seconds;
            if avg_power_w > 0.0 {
                summary.injections.insert(
                    family.average_power,
                    MetricValue::from_f64(avg_power_w, false),
                );
                if let Some(throughput) =
                    inputs.request_throughput.filter(|value| value.is_finite())
                {
                    summary.injections.insert(
                        family.performance_per_watt,
                        MetricValue::from_f64(throughput / avg_power_w, false),
                    );
                }
                if let Some(output_tps) = inputs
                    .output_token_throughput
                    .filter(|value| value.is_finite())
                {
                    summary.injections.insert(
                        family.output_tps_per_watt,
                        MetricValue::from_f64(output_tps / avg_power_w, false),
                    );
                }
                if let Some(goodput) = inputs.goodput.filter(|value| value.is_finite()) {
                    summary.injections.insert(
                        family.goodput_per_watt,
                        MetricValue::from_f64(goodput / avg_power_w, false),
                    );
                }
            }
        }
        (power_gpu_count, energy_gpu_count)
    }

    fn gauge_stats(
        &self,
        _key: &GpuSeriesKey,
        state: &GpuSeriesState,
        spec: &RuntimeGpuMetricSpec,
        boundary: &GpuPhaseBoundary,
    ) -> Option<SidecarStats> {
        self.gauge_stats_in_window(state, spec, boundary.gauge_start_ns, boundary.gauge_end_ns)
    }

    fn gauge_stats_in_window(
        &self,
        state: &GpuSeriesState,
        spec: &RuntimeGpuMetricSpec,
        start_ns: i64,
        end_ns: i64,
    ) -> Option<SidecarStats> {
        let values = state
            .samples
            .iter()
            .filter(|sample| sample.timestamp_ns >= start_ns && sample.timestamp_ns <= end_ns)
            .filter_map(|sample| sample.metrics.get(&spec.name).copied())
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        let sum = values.iter().sum();
        linear_distribution(&spec.name, values, sum, 1).map(SidecarStats::Gauge)
    }

    fn counter_stats(
        &self,
        key: &GpuSeriesKey,
        spec: &RuntimeGpuMetricSpec,
        boundary: &GpuPhaseBoundary,
        counter_end: Option<&GpuBoundarySnapshot>,
    ) -> Option<SidecarStats> {
        let first_in_window = counter_end.and_then(|_| {
            self.series
                .get(key)?
                .samples
                .iter()
                .filter(|sample| {
                    sample.timestamp_ns >= boundary.start.timestamp_ns
                        && sample.timestamp_ns <= boundary.energy_end_ns
                })
                .filter_map(|sample| sample.metrics.get(&spec.name).copied())
                .find(|value| value.is_finite())
        });
        if counter_end.is_some() && first_in_window.is_none() {
            return None;
        }
        let baseline = boundary.start.counter(key, &spec.name).or(first_in_window);
        let delta = boundary_counter_delta(
            baseline,
            counter_end
                .unwrap_or(&boundary.end)
                .counter(key, &spec.name),
        )?;
        let rate = boundary
            .duration_seconds()
            .map(|seconds| MetricValue::from_f64(delta.delta / seconds, false));
        Some(SidecarStats::Counter {
            total: MetricValue::from_f64(delta.delta, false),
            rate,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        })
    }

    /// Sums each in-scope device's average gauge power over the phase.
    ///
    /// `platform` scopes the fold the way Python's `platform=` argument does
    /// (filtering devices on
    /// `metadata.platform` in `_iter_gpus_for_platform`): a named
    /// vendor contributes only its own devices, read through only that vendor's
    /// power field. `None` keeps the whole-fleet fold.
    fn total_power(&self, boundary: &GpuPhaseBoundary, platform: Option<&str>) -> (f64, usize) {
        self.series
            .iter()
            .filter(|(_, state)| is_on_platform(&state.metadata, platform))
            .filter_map(|(_, state)| {
                power_fields(platform).iter().find_map(|name| {
                    let spec = self.metric_specs.get(*name)?;
                    match self.gauge_stats_in_window(
                        state,
                        spec,
                        boundary.start.timestamp_ns,
                        boundary.end.timestamp_ns,
                    )? {
                        SidecarStats::Gauge(stats) => stats.avg.as_f64(),
                        SidecarStats::Counter { .. } | SidecarStats::Histogram { .. } => None,
                    }
                })
            })
            .fold((0.0, 0), |(sum, count), value| (sum + value, count + 1))
    }

    /// Sums each in-scope device's reset-clamped energy-counter delta over the
    /// inclusive `[phase_start, phase_end + grace]` sample window, in joules.
    /// `platform` scopes the fold exactly as in [`total_power`](Self::total_power).
    fn total_energy(&self, boundary: &GpuPhaseBoundary, platform: Option<&str>) -> (f64, usize) {
        self.series
            .iter()
            .filter(|(_, state)| is_on_platform(&state.metadata, platform))
            .filter_map(|(key, state)| {
                energy_fields(platform).iter().find_map(|name| {
                    let samples = state.samples.iter().filter(|sample| {
                        sample.timestamp_ns >= boundary.start.timestamp_ns
                            && sample.timestamp_ns <= boundary.energy_end_ns
                    });
                    let mut values = samples
                        .filter_map(|sample| sample.metrics.get(*name).copied())
                        .filter(|value| value.is_finite());
                    let first = values.next();
                    let last = values.next_back().or(first);
                    boundary_counter_delta(boundary.start.counter(key, name).or(first), last)
                        .map(|delta| delta.delta * MEGAJOULE_TO_JOULE)
                })
            })
            .fold((0.0, 0), |(sum, count), value| (sum + value, count + 1))
    }

    fn merge_state(&mut self, other: &Self) -> Result<(), GpuMergeError> {
        let mut wire = self.wire_state();
        wire.merge(&other.wire_state())?;
        self.timestamps_ns = wire.timestamps_ns;
        self.series = wire.series;
        self.phase_boundary = wire.phase_boundary;
        self.live_generation += 1;
        Ok(())
    }

    /// Exports the per-device state a worker group ships across the distributed
    /// boundary: raw per-device samples plus the phase boundary, without the
    /// process-local `metric_specs` table (rebuilt identically by every process
    /// from the static DCGM/AMD tables, so it never needs to cross the wire).
    ///
    /// This is the wire form `union_by_device_key` needed: only the
    /// rolled-up scalars (`TotalGpuEnergy` and friends) crossed the wire before,
    /// and a rollup cannot be deduped -- recovering whether two worker groups
    /// scraped the same device needs the per-device series itself.
    pub fn wire_state(&self) -> GpuTelemetryWireState {
        GpuTelemetryWireState {
            timestamps_ns: self.timestamps_ns.clone(),
            series: self.series.clone(),
            phase_boundary: self.phase_boundary.clone(),
            status: None,
        }
    }

    /// Unions another worker group's wire state into this accumulator by device
    /// key, the same `merge_state` same-process worker
    /// groups already use.
    pub fn merge_wire_state(&mut self, wire: &GpuTelemetryWireState) -> Result<(), GpuMergeError> {
        let incoming = Self {
            timestamps_ns: wire.timestamps_ns.clone(),
            series: wire.series.clone(),
            live_generation: 0,
            phase_boundary: wire.phase_boundary.clone(),
            metric_specs: BTreeMap::new(),
            custom_order: self.custom_order.clone(),
        };
        self.merge_state(&incoming)
    }
}

/// Wire form of [`GpuTelemetryAccumulator`]'s per-device state, carried by a
/// distributed worker group so the controller can union by device key
/// (`union_by_device_key`) rather than sum already-rolled-up scalars.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GpuTelemetryWireState {
    timestamps_ns: Vec<i64>,
    series: BTreeMap<GpuSeriesKey, GpuSeriesState>,
    phase_boundary: Option<GpuPhaseBoundary>,
    #[serde(default)]
    status: Option<aiperf_core::model::report::report_output::ReportGpuTelemetryStatus>,
}

impl GpuTelemetryWireState {
    /// Measured phase callback bounds in this state's timeline, even with no devices.
    pub fn phase_span_ns(&self) -> Option<(i64, i64)> {
        let boundary = self.phase_boundary.as_ref()?;
        Some((boundary.start.timestamp_ns, boundary.end.timestamp_ns))
    }

    /// Rebase existing timestamps to a worker partition's run origin.
    ///
    /// Samples and every counter/gauge boundary move together; durations and
    /// measurements are unchanged. No wire fields or synthetic samples are added.
    pub fn relative_to(mut self, origin_ns: i64) -> Result<Self, GpuMergeError> {
        let shift = |timestamp: &mut i64| -> Result<(), GpuMergeError> {
            *timestamp = timestamp
                .checked_sub(origin_ns)
                .ok_or(GpuMergeError::TimelineOverflow)?;
            Ok(())
        };
        for timestamp in &mut self.timestamps_ns {
            shift(timestamp)?;
        }
        for series in self.series.values_mut() {
            for sample in &mut series.samples {
                shift(&mut sample.timestamp_ns)?;
            }
        }
        if let Some(boundary) = self.phase_boundary.as_mut() {
            shift(&mut boundary.start.timestamp_ns)?;
            shift(&mut boundary.end.timestamp_ns)?;
            shift(&mut boundary.gauge_start_ns)?;
            shift(&mut boundary.gauge_end_ns)?;
            shift(&mut boundary.energy_end_ns)?;
        }
        Ok(self)
    }

    /// Whether this worker group observed no GPU telemetry or status.
    pub fn is_empty(&self) -> bool {
        self.series.is_empty() && self.status.is_none()
    }

    /// Attaches worker-local availability to the raw per-device handoff.
    pub fn set_status(
        &mut self,
        status: aiperf_core::model::report::report_output::ReportGpuTelemetryStatus,
    ) {
        self.status = Some(status);
    }

    /// Returns the worker-local status even if every source failed.
    pub fn status(
        &self,
    ) -> Option<&aiperf_core::model::report::report_output::ReportGpuTelemetryStatus> {
        self.status.as_ref()
    }

    /// Unions `other`'s per-device series into this one by device key
    /// (`union_by_device_key`): a device key present in only one side is
    /// adopted wholesale; a device key present in both is a typed ownership
    /// error. Duplicate ownership is checked before phase-boundary conflicts so
    /// the same inputs produce the same primary diagnosis independent of their
    /// sample timestamps.
    pub fn merge(&mut self, other: &Self) -> Result<(), GpuMergeError> {
        if let Some(key) = other
            .series
            .keys()
            .find(|key| self.series.contains_key(*key))
        {
            return Err(GpuMergeError::DuplicateOwner(key.clone()));
        }
        self.phase_boundary = match (&self.phase_boundary, &other.phase_boundary) {
            (Some(existing), Some(incoming)) => {
                Some(merge_disjoint_boundaries(existing, incoming)?)
            }
            (Some(existing), None) => Some(existing.clone()),
            (None, Some(incoming)) => Some(incoming.clone()),
            (None, None) => None,
        };
        self.timestamps_ns.extend_from_slice(&other.timestamps_ns);
        self.timestamps_ns.sort_unstable();
        for (key, incoming) in &other.series {
            self.series.insert(key.clone(), incoming.clone());
        }
        if let Some(incoming) = &other.status {
            match self.status.as_mut() {
                Some(existing) => existing.merge(incoming),
                None => self.status = Some(incoming.clone()),
            }
        }
        Ok(())
    }
}

fn merge_disjoint_boundaries(
    existing: &GpuPhaseBoundary,
    incoming: &GpuPhaseBoundary,
) -> Result<GpuPhaseBoundary, GpuMergeError> {
    let start = merge_disjoint_snapshot(
        &existing.start,
        &incoming.start,
        existing.start.timestamp_ns.min(incoming.start.timestamp_ns),
    )?;
    let end = merge_disjoint_snapshot(
        &existing.end,
        &incoming.end,
        existing.end.timestamp_ns.max(incoming.end.timestamp_ns),
    )?;
    let mut merged =
        GpuPhaseBoundary::new(start, end).map_err(|_| GpuMergeError::BoundaryConflict)?;
    merged.gauge_start_ns = existing.gauge_start_ns.min(incoming.gauge_start_ns);
    merged.gauge_end_ns = existing.gauge_end_ns.max(incoming.gauge_end_ns);
    merged.energy_end_ns = existing.energy_end_ns.max(incoming.energy_end_ns);
    Ok(merged)
}

fn merge_disjoint_snapshot(
    existing: &GpuBoundarySnapshot,
    incoming: &GpuBoundarySnapshot,
    timestamp_ns: i64,
) -> Result<GpuBoundarySnapshot, GpuMergeError> {
    if incoming
        .counters
        .keys()
        .any(|key| existing.counters.contains_key(key))
    {
        return Err(GpuMergeError::BoundaryConflict);
    }
    let mut counters = existing.counters.clone();
    counters.extend(incoming.counters.clone());
    Ok(GpuBoundarySnapshot {
        timestamp_ns,
        counters,
    })
}

impl Accumulator<GpuTelemetryRecord> for GpuTelemetryAccumulator {
    type Summary = GpuTelemetrySummary;
    type MergeError = GpuMergeError;

    fn process_record(&mut self, record: &GpuTelemetryRecord) {
        self.ingest_record(record);
    }

    fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool> {
        self.timestamps_ns
            .iter()
            .map(|timestamp| *timestamp >= start_ns && *timestamp < end_ns)
            .collect()
    }

    fn export_results(&self, context: &ExportContext) -> Self::Summary {
        self.summarize(context, &EnergyEfficiencyInputs::default())
    }

    fn merge(&mut self, other: &Self) -> Result<(), Self::MergeError> {
        self.merge_state(other)
    }
}

/// The twelve energy-efficiency tags one metric family injects.
///
/// Mirrors one row of Python's `_VENDOR_METRICS`,
/// whose keys these
/// field names reproduce, plus a vendor-neutral row Python has no counterpart
/// for.
struct EnergyFamilyTags {
    total_power: MetricTagId,
    average_power: MetricTagId,
    total_energy: MetricTagId,
    output_tokens_per_joule: MetricTagId,
    energy_per_output_token: MetricTagId,
    energy_per_total_token: MetricTagId,
    energy_per_request: MetricTagId,
    energy_per_user: MetricTagId,
    energy_delay_product: MetricTagId,
    performance_per_watt: MetricTagId,
    output_tps_per_watt: MetricTagId,
    goodput_per_watt: MetricTagId,
}

/// Whole-fleet rollup across every vendor. Python emits no vendor-neutral
/// family, so nothing here can diverge from it; scoping these tags to one
/// vendor would instead empty them on a host running only the other vendor.
const NEUTRAL_ENERGY_FAMILY: EnergyFamilyTags = EnergyFamilyTags {
    total_power: MetricTagId::TotalGpuPower,
    average_power: MetricTagId::AverageGpuPower,
    total_energy: MetricTagId::TotalGpuEnergy,
    output_tokens_per_joule: MetricTagId::OutputTokensPerJoule,
    energy_per_output_token: MetricTagId::EnergyPerOutputToken,
    energy_per_total_token: MetricTagId::EnergyPerTotalToken,
    energy_per_request: MetricTagId::EnergyPerRequest,
    energy_per_user: MetricTagId::EnergyPerUser,
    energy_delay_product: MetricTagId::EnergyDelayProduct,
    performance_per_watt: MetricTagId::PerformancePerWatt,
    output_tps_per_watt: MetricTagId::OutputTpsPerWatt,
    goodput_per_watt: MetricTagId::GoodputPerWatt,
};

const NVIDIA_ENERGY_FAMILY: EnergyFamilyTags = EnergyFamilyTags {
    total_power: MetricTagId::NvidiaTotalGpuPower,
    average_power: MetricTagId::NvidiaAverageGpuPower,
    total_energy: MetricTagId::NvidiaTotalGpuEnergy,
    output_tokens_per_joule: MetricTagId::NvidiaOutputTokensPerJoule,
    energy_per_output_token: MetricTagId::NvidiaEnergyPerOutputToken,
    energy_per_total_token: MetricTagId::NvidiaEnergyPerTotalToken,
    energy_per_request: MetricTagId::NvidiaEnergyPerRequest,
    energy_per_user: MetricTagId::NvidiaEnergyPerUser,
    energy_delay_product: MetricTagId::NvidiaEnergyDelayProduct,
    performance_per_watt: MetricTagId::NvidiaPerformancePerWatt,
    output_tps_per_watt: MetricTagId::NvidiaOutputTpsPerWatt,
    goodput_per_watt: MetricTagId::NvidiaGoodputPerWatt,
};

const AMD_ENERGY_FAMILY: EnergyFamilyTags = EnergyFamilyTags {
    total_power: MetricTagId::AmdTotalGpuPower,
    average_power: MetricTagId::AmdAverageGpuPower,
    total_energy: MetricTagId::AmdTotalGpuEnergy,
    output_tokens_per_joule: MetricTagId::AmdOutputTokensPerJoule,
    energy_per_output_token: MetricTagId::AmdEnergyPerOutputToken,
    energy_per_total_token: MetricTagId::AmdEnergyPerTotalToken,
    energy_per_request: MetricTagId::AmdEnergyPerRequest,
    energy_per_user: MetricTagId::AmdEnergyPerUser,
    energy_delay_product: MetricTagId::AmdEnergyDelayProduct,
    performance_per_watt: MetricTagId::AmdPerformancePerWatt,
    output_tps_per_watt: MetricTagId::AmdOutputTpsPerWatt,
    goodput_per_watt: MetricTagId::AmdGoodputPerWatt,
};

/// The vendors Python maps to a metric family; a platform absent here injects
/// nothing, matching `_VENDOR_METRICS.get(platform) is None`.
const VENDOR_ENERGY_FAMILIES: [(&str, &EnergyFamilyTags); 2] = [
    (AMD_GPU_TELEMETRY_PLATFORM, &AMD_ENERGY_FAMILY),
    (NVIDIA_GPU_TELEMETRY_PLATFORM, &NVIDIA_ENERGY_FAMILY),
];

/// Power signal names in scope for `platform`, mirroring Python's
/// `_PLATFORM_POWER_FIELDS`.
fn power_fields(platform: Option<&str>) -> &'static [&'static str] {
    match platform {
        None => &["nvidia_power_usage", "amd_power"],
        Some(NVIDIA_GPU_TELEMETRY_PLATFORM) => &["nvidia_power_usage"],
        Some(AMD_GPU_TELEMETRY_PLATFORM) => &["amd_power"],
        Some(_) => &[],
    }
}

/// Energy signal names in scope for `platform`, mirroring Python's
/// `_PLATFORM_ENERGY_FIELDS`.
fn energy_fields(platform: Option<&str>) -> &'static [&'static str] {
    match platform {
        None => &["nvidia_energy_consumption", "amd_energy_consumption"],
        Some(NVIDIA_GPU_TELEMETRY_PLATFORM) => &["nvidia_energy_consumption"],
        Some(AMD_GPU_TELEMETRY_PLATFORM) => &["amd_energy_consumption"],
        Some(_) => &[],
    }
}

fn is_on_platform(metadata: &GpuMetadata, platform: Option<&str>) -> bool {
    platform.is_none_or(|wanted| metadata.platform == wanted)
}

fn labels_for(metadata: &GpuMetadata) -> BTreeMap<String, String> {
    let mut labels = BTreeMap::from([
        ("gpu".to_string(), metadata.gpu_index.to_string()),
        ("gpu_uuid".to_string(), metadata.gpu_uuid.clone()),
        ("model_name".to_string(), metadata.gpu_model_name.clone()),
        ("platform".to_string(), metadata.platform.clone()),
    ]);
    for (name, value) in [
        ("pci_bus_id", metadata.pci_bus_id.as_ref()),
        ("device", metadata.device.as_ref()),
        ("hostname", metadata.hostname.as_ref()),
        ("namespace", metadata.namespace.as_ref()),
        ("pod", metadata.pod_name.as_ref()),
    ] {
        if let Some(value) = value {
            labels.insert(name.to_string(), value.clone());
        }
    }
    labels
}

/// One GPU's live statistics for realtime presentation.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuLiveSeries {
    /// Credential-free source endpoint.
    pub endpoint_url: String,
    /// Static GPU metadata.
    pub metadata: GpuMetadata,
    /// One entry per signal with at least one sample, in name order.
    pub metrics: Vec<GpuLiveMetric>,
}

/// One signal's latest value and whole-series statistics, matching the oracle
/// `GpuMetricTimeSeries.to_metric_result` (NaN-free series; linear
/// percentiles; sample standard deviation with `ddof=1`, zero below two
/// samples).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuLiveMetric {
    /// Stable normalized telemetry name.
    pub name: String,
    /// Human-readable display name.
    pub header: String,
    /// Unit after source-side scaling.
    pub unit: aiperf_core::model::report::units::Unit,
    /// Most recent sample.
    pub current: f64,
    /// Mean.
    pub avg: f64,
    /// Minimum.
    pub min: f64,
    /// Maximum.
    pub max: f64,
    /// Linear-interpolated 50th percentile.
    pub p50: f64,
    /// Linear-interpolated 90th percentile.
    pub p90: f64,
    /// Linear-interpolated 99th percentile.
    pub p99: f64,
    /// Sample standard deviation; absent when the Welford accumulator cannot
    /// yield a truthful value (overflowed or beyond roundoff).
    pub std: Option<f64>,
}

impl GpuTelemetryAccumulator {
    /// Every GPU's live statistics over all ingested samples, ordered by
    /// endpoint, GPU index, and UUID. Signals without a registered spec are
    /// skipped (they have no display name or unit). `cache` carries the
    /// statistics between calls, so each call costs only the new samples
    /// (one linear merge per metric) unless samples were reordered or merged.
    pub fn live_series(&self, cache: &mut GpuLiveCache) -> Vec<GpuLiveSeries> {
        if cache.generation != self.live_generation {
            cache.series.clear();
            cache.generation = self.live_generation;
        }
        for (key, state) in &self.series {
            if !cache.series.contains_key(key) {
                cache.series.insert(key.clone(), Default::default());
            }
            let Some((seen, metrics)) = cache.series.get_mut(key) else {
                continue;
            };
            let Some(new) = state.samples.get(*seen..).filter(|new| !new.is_empty()) else {
                continue;
            };
            let mut fresh: BTreeMap<&str, Vec<(i64, f64)>> = BTreeMap::new();
            for sample in new {
                for (name, value) in &sample.metrics {
                    fresh
                        .entry(name.as_str())
                        .or_default()
                        .push((sample.timestamp_ns, *value));
                }
            }
            for (name, values) in fresh {
                if !metrics.contains_key(name) {
                    metrics.insert(name.to_owned(), LiveStats::default());
                }
                if let Some(stats) = metrics.get_mut(name) {
                    stats.extend(values);
                }
            }
            *seen = state.samples.len();
        }
        let mut series: Vec<GpuLiveSeries> = cache
            .series
            .iter()
            .filter_map(|(key, (_, metrics))| {
                let state = self.series.get(key)?;
                Some(GpuLiveSeries {
                    endpoint_url: key.endpoint_url.clone(),
                    metadata: state.metadata.clone(),
                    metrics: metrics
                        .iter()
                        .filter_map(|(name, stats)| {
                            let spec = self.metric_specs.get(name.as_str())?;
                            live_metric(spec, stats)
                        })
                        .collect(),
                })
            })
            .collect();
        series.sort_by(|left, right| {
            left.endpoint_url
                .cmp(&right.endpoint_url)
                .then(left.metadata.gpu_index.cmp(&right.metadata.gpu_index))
                .then_with(|| left.metadata.gpu_uuid.cmp(&right.metadata.gpu_uuid))
        });
        series
    }
}

fn live_metric(spec: &RuntimeGpuMetricSpec, stats: &LiveStats) -> Option<GpuLiveMetric> {
    let sorted = &stats.sorted;
    let (&min, &max) = (sorted.first()?, sorted.last()?);
    #[allow(clippy::cast_precision_loss)]
    let count = sorted.len() as f64;
    // `ddof = 1` matches the oracle's sample standard deviation. An overflowed
    // or invalid accumulator is absent, never a fabricated `0.0`.
    let std = crate::metrics::welford_std(stats.m2, sorted.len(), 1, min, max);
    // numpy's default "linear" percentile.
    let percentile = |percent: f64| {
        #[allow(clippy::cast_precision_loss)]
        let rank = percent / 100.0 * (sorted.len() - 1) as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (low, high) = (rank.floor() as usize, rank.ceil() as usize);
        #[allow(clippy::cast_precision_loss)]
        let fraction = rank - low as f64;
        sorted[low] + (sorted[high] - sorted[low]) * fraction
    };
    Some(GpuLiveMetric {
        name: spec.name.clone(),
        header: spec.header.clone(),
        unit: spec.unit,
        current: stats.current,
        avg: stats.sum / count,
        min,
        max,
        p50: percentile(50.0),
        p90: percentile(90.0),
        p99: percentile(99.0),
        std,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn wire_timeline_rebase_preserves_measurements_and_phase_duration() {
        let records = [
            record(1_000, 0, 100.0, 1_000.0),
            record(2_000, 0, 200.0, 2_000.0),
        ];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in &records {
            accumulator.ingest_record(record);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(1_000, &records[..1]),
                snapshot(3_000, &records[1..]),
            )
            .unwrap()
            .with_energy_grace_ns(500)
            .unwrap()
            .with_gauge_window(900, 3_500),
        );
        let original = accumulator.wire_state();
        let rebased = original.clone().relative_to(500).unwrap();
        assert_eq!(original.phase_span_ns(), Some((1_000, 3_000)));
        assert_eq!(rebased.phase_span_ns(), Some((500, 2_500)));
        let mut restored = GpuTelemetryAccumulator::new();
        restored.merge_wire_state(&rebased).unwrap();
        let before = accumulator.export_results(&ExportContext::all());
        let after = restored.export_results(&ExportContext::all());
        assert_eq!(before.sidecar_metrics(), after.sidecar_metrics());
        assert_eq!(before.injections(), after.injections());
        assert_eq!(restored.records().len(), records.len());
        assert_eq!(restored.records()[0].timestamp_ns, 500);
        assert!(original.relative_to(i64::MIN).is_err());
    }
    use super::*;
    use aiperf_core::model::report::units::Unit;

    fn record(timestamp_ns: i64, gpu: i32, power: f64, energy_mj: f64) -> GpuTelemetryRecord {
        GpuTelemetryRecord {
            timestamp_ns,
            endpoint_url: "http://dcgm/metrics".to_string(),
            metadata: GpuMetadata {
                gpu_index: gpu,
                gpu_uuid: format!("GPU-{gpu}"),
                gpu_model_name: "H100".to_string(),
                pci_bus_id: None,
                device: None,
                hostname: Some("node".to_string()),
                namespace: None,
                pod_name: None,
                platform: crate::gpu_telemetry::model::NVIDIA_GPU_TELEMETRY_PLATFORM.to_string(),
            },
            metrics: BTreeMap::from([
                ("nvidia_power_usage".to_string(), power),
                ("nvidia_energy_consumption".to_string(), energy_mj),
            ]),
        }
    }

    fn amd_record(timestamp_ns: i64, gpu: i32, power: f64, energy_mj: f64) -> GpuTelemetryRecord {
        GpuTelemetryRecord {
            timestamp_ns,
            endpoint_url: "http://dcgm/metrics".to_string(),
            metadata: GpuMetadata {
                gpu_index: gpu,
                gpu_uuid: format!("GPU-{gpu}"),
                gpu_model_name: "MI300X".to_string(),
                pci_bus_id: None,
                device: None,
                hostname: Some("node".to_string()),
                namespace: None,
                pod_name: None,
                platform: crate::gpu_telemetry::model::AMD_GPU_TELEMETRY_PLATFORM.to_string(),
            },
            metrics: BTreeMap::from([
                ("amd_power".to_string(), power),
                ("amd_energy_consumption".to_string(), energy_mj),
            ]),
        }
    }

    fn snapshot(timestamp_ns: i64, records: &[GpuTelemetryRecord]) -> GpuBoundarySnapshot {
        let scrape = crate::gpu_telemetry::GpuScrape {
            timestamp_ns,
            endpoint_url: "http://dcgm/metrics".to_string(),
            records: records.to_vec(),
        };
        GpuBoundarySnapshot::from_scrape(&scrape)
    }

    fn profiling_context(start_ns: Option<i64>, end_ns: Option<i64>) -> ExportContext {
        ExportContext {
            start_ns,
            end_ns,
            phase: Some(MetricsPhase::Profiling),
            phase_index: None,
        }
    }

    fn total_energy_j(summary: &GpuTelemetrySummary) -> Option<f64> {
        summary
            .injections()
            .get(&MetricTagId::TotalGpuEnergy)
            .and_then(|value| value.as_f64())
    }

    #[test]
    fn energy_rollup_includes_last_sample_at_oracle_grace_edge_only() {
        let start = record(0, 0, 100.0, 1.0);
        let in_phase = record(200_000_000, 0, 100.0, 2.0);
        let late = record(400_000_000, 0, 100.0, 3.0);
        let at_edge = record(866_000_000, 0, 100.0, 4.0);
        let beyond_edge = record(866_000_001, 0, 100.0, 100.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&start, &in_phase, &late, &at_edge, &beyond_edge] {
            accumulator.ingest_record(sample);
        }
        let boundary =
            GpuPhaseBoundary::new(snapshot(0, &[start]), snapshot(200_000_000, &[in_phase]))
                .unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuEnergy)
                .and_then(|v| v.as_f64()),
            Some(3_000_000.0),
            "the inclusive 666ms grace must capture the last bounded energy sample"
        );
        let SidecarStats::Counter { total, .. } =
            &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats
        else {
            panic!("expected phase-bounded per-GPU counter")
        };
        assert_eq!(total.as_f64(), Some(1.0));
        let zero_grace = accumulator.summarize_phase(
            &boundary.clone().with_energy_grace_ns(0).unwrap(),
            &EnergyEfficiencyInputs::default(),
        );
        assert_eq!(
            zero_grace.injections()[&MetricTagId::TotalGpuEnergy].as_f64(),
            Some(1_000_000.0)
        );
        assert!(boundary.with_energy_grace_ns(60_000_000_001).is_err());
    }

    #[test]
    fn export_context_excludes_warmup_energy_instead_of_returning_empty() {
        let whole_run_start = record(0, 0, 10.0, 10.0);
        let warmup_baseline = record(500_000_000, 0, 10.0, 15.0);
        let profiling_sample = record(1_500_000_000, 0, 20.0, 20.0);
        let profiling_end = record(3_000_000_000, 0, 20.0, 35.0);
        let cooldown = record(10_000_000_000, 0, 10.0, 50.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [
            &whole_run_start,
            &warmup_baseline,
            &profiling_sample,
            &profiling_end,
            &cooldown,
        ] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(0, &[whole_run_start]),
                snapshot(10_000_000_000, &[cooldown]),
            )
            .unwrap(),
        );

        let summary = accumulator.export_results(&ExportContext {
            start_ns: Some(1_000_000_000),
            end_ns: Some(3_000_000_000),
            ..ExportContext::phase(aiperf_core::model::metrics::Phase::Profiling)
        });
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuEnergy)
                .and_then(|value| value.as_f64()),
            Some(20_000_000.0),
            "energy must use the profiling baseline and exclude both warmup and cooldown"
        );
        let SidecarStats::Counter { total, .. } =
            &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats
        else {
            panic!("expected profiling-window per-GPU counter")
        };
        assert_eq!(total.as_f64(), Some(20.0));
    }

    #[test]
    fn profiling_export_rejects_missing_bounds_instead_of_using_retained_run() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::profiling_export_rejects_missing_bounds_instead_of_using_retained_run"
            ),
            &[],
        ) {
            return;
        }
        let whole_run_start = record(0, 0, 10.0, 10.0);
        let profiling_baseline = record(1_000, 0, 20.0, 15.0);
        let profiling_end = record(3_000, 0, 20.0, 35.0);
        let cooldown = record(10_000, 0, 10.0, 50.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [
            &whole_run_start,
            &profiling_baseline,
            &profiling_end,
            &cooldown,
        ] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(0, &[whole_run_start]),
                snapshot(10_000, &[cooldown]),
            )
            .unwrap(),
        );

        for context in [
            profiling_context(None, None),
            profiling_context(Some(1_000), None),
            profiling_context(None, Some(3_000)),
        ] {
            let (summary, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                accumulator.summarize(&context, &EnergyEfficiencyInputs::default())
            });
            assert!(summary.injections().is_empty(), "{context:?}");
            assert!(summary.sidecar_metrics().is_empty(), "{context:?}");
            assert_eq!(summary.diagnostics().len(), 1);
            assert_eq!(
                summary.diagnostics()[0].reason,
                "profiling_window_incomplete"
            );
            let mut attached = AccumulatorSummary::new();
            summary.attach_to(&mut attached);
            assert_eq!(
                attached.diagnostics()[0].reason,
                "profiling_window_incomplete"
            );
            assert!(
                logs.contains("requires both lifecycle bounds"),
                "missing bounds must be visible rather than silently whole-run: {logs}"
            );
        }

        // The unscoped accumulator trait path still means the exact retained
        // boundary; only a profiling run export is forbidden from inventing one.
        let exact = accumulator.export_results(&ExportContext::all());
        assert_eq!(total_energy_j(&exact), Some(40_000_000.0));
    }

    #[test]
    fn scheduled_profiling_derivation_preserves_gauges_and_request_end_grace() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::scheduled_profiling_derivation_preserves_gauges_and_request_end_grace"
            ),
            &[],
        ) {
            return;
        }
        let opening = record(900, 0, 5.0, 9.0);
        let start = record(1_000, 0, 10.0, 10.0);
        let request_end = record(2_000, 0, 20.0, 20.0);
        let phase_end = record(2_500, 0, 200.0, 25.0);
        let closing = record(2_600, 0, 40.0, 40.0);
        let beyond_grace = record(3_001, 0, 999.0, 100.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [
            &opening,
            &start,
            &request_end,
            &phase_end,
            &closing,
            &beyond_grace,
        ] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(900, std::slice::from_ref(&opening)),
                snapshot(2_500, std::slice::from_ref(&phase_end)),
            )
            .unwrap()
            .with_energy_grace_ns(1_000)
            .unwrap()
            .with_gauge_window(900, 2_600),
        );

        let (summary, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            accumulator.summarize_with_retained_gauges(
                &profiling_context(Some(1_000), Some(2_000)),
                &EnergyEfficiencyInputs::default(),
            )
        });
        assert!(
            logs.is_empty(),
            "ordinary clock-bound differences must not warn: {logs}"
        );
        assert_eq!(
            total_energy_j(&summary),
            Some(31_000_000.0),
            "strict pre-start baseline and request-end + 1000ns closing must both apply"
        );
        assert_eq!(
            summary.injections()[&MetricTagId::TotalGpuPower].as_f64(),
            Some(15.0),
            "the scheduled run-level power join closes at request end"
        );
        let SidecarStats::Gauge(power) =
            &summary.sidecar_metrics()["nvidia_power_usage"].series[0].stats
        else {
            panic!("expected power gauge")
        };
        assert_eq!(
            power.avg.as_f64(),
            Some(55.0),
            "opening, phase-end, and closing scrapes remain in gauge export"
        );
        let SidecarStats::Counter { total, .. } =
            &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats
        else {
            panic!("expected energy counter")
        };
        assert_eq!(
            total.as_f64(),
            Some(31.0),
            "per-device counters use the same pre-start baseline and grace-end close"
        );

        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(900, std::slice::from_ref(&opening)),
                snapshot(2_500, std::slice::from_ref(&phase_end)),
            )
            .unwrap()
            .with_energy_grace_ns(0)
            .unwrap()
            .with_gauge_window(900, 2_600),
        );
        let zero_grace = accumulator.summarize_with_retained_gauges(
            &profiling_context(Some(1_000), Some(2_000)),
            &EnergyEfficiencyInputs::default(),
        );
        assert_eq!(
            total_energy_j(&zero_grace),
            Some(11_000_000.0),
            "zero derived grace closes at request end, not the later phase callback"
        );
    }

    #[test]
    fn derived_profiling_window_includes_inter_phase_gap_energy_and_power() {
        let whole_run_start = record(0, 0, 1.0, 0.0);
        let first_start = record(1_000_000_000, 0, 10.0, 10.0);
        let first_end = record(2_000_000_000, 0, 20.0, 20.0);
        let gap = record(3_000_000_000, 0, 40.0, 40.0);
        let second_start = record(4_000_000_000, 0, 45.0, 45.0);
        let second_end = record(5_000_000_000, 0, 50.0, 50.0);
        let closing = record(5_500_000_000, 0, 60.0, 60.0);
        let whole_run_end = record(10_000_000_000, 0, 1.0, 200.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [
            &whole_run_start,
            &first_start,
            &first_end,
            &gap,
            &second_start,
            &second_end,
            &closing,
            &whole_run_end,
        ] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(0, &[whole_run_start]),
                snapshot(10_000_000_000, &[whole_run_end]),
            )
            .unwrap()
            .with_energy_grace_ns(1_000_000_000)
            .unwrap(),
        );

        let summary = accumulator.summarize(
            &profiling_context(Some(1_000_000_000), Some(5_000_000_000)),
            &EnergyEfficiencyInputs {
                request_throughput: Some(20.0),
                output_token_throughput: Some(40.0),
                goodput: Some(10.0),
                ..Default::default()
            },
        );
        assert_eq!(
            total_energy_j(&summary),
            Some(60_000_000.0),
            "the union includes the gap: active-only deltas would total 15 MJ"
        );
        assert_eq!(
            summary.injections()[&MetricTagId::TotalGpuPower].as_f64(),
            Some(33.0),
            "the gap's gauge sample participates in the run-level power join"
        );
        assert_eq!(
            summary.injections()[&MetricTagId::AverageGpuPower].as_f64(),
            Some(15_000_000.0),
            "average power uses the gap-inclusive union duration"
        );
        assert_eq!(
            summary.injections()[&MetricTagId::PerformancePerWatt].as_f64(),
            Some(20.0 / 15_000_000.0),
            "active-time throughput is intentionally joined to union-window average power"
        );
    }

    #[test]
    fn derived_profiling_counter_reset_uses_power_integration() {
        let whole_run_start = record(0, 0, 1.0, 0.100);
        let start = record(1_000_000_000, 0, 100.0, 0.010);
        let reset_end = record(5_000_000_000, 0, 120.0, 0.004);
        let whole_run_end = record(10_000_000_000, 0, 1.0, 0.200);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&whole_run_start, &start, &reset_end, &whole_run_end] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(0, &[whole_run_start]),
                snapshot(10_000_000_000, &[whole_run_end]),
            )
            .unwrap(),
        );

        let summary = accumulator.summarize(
            &profiling_context(Some(1_000_000_000), Some(5_000_000_000)),
            &EnergyEfficiencyInputs::default(),
        );
        assert_eq!(
            summary.injections()[&MetricTagId::TotalGpuPower].as_f64(),
            Some(110.0)
        );
        assert_eq!(
            total_energy_j(&summary),
            Some(440.0),
            "reset-clamped zero energy falls back to 110 W over four seconds"
        );
    }

    #[test]
    fn exact_profiling_boundary_still_emits_nonzero_energy() {
        let pre_start = record(5, 0, 90.0, 0.000);
        let start = record(10, 0, 100.0, 0.001);
        let end = record(20, 0, 120.0, 0.003);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&pre_start, &start, &end] {
            accumulator.ingest_record(sample);
        }
        let boundary = GpuPhaseBoundary::new(snapshot(10, &[start]), snapshot(20, &[end])).unwrap();
        accumulator.set_phase_boundary(boundary.clone());

        let run_summary = accumulator.summarize(
            &profiling_context(Some(10), Some(20)),
            &EnergyEfficiencyInputs::default(),
        );
        assert_eq!(
            total_energy_j(&run_summary),
            Some(3_000.0),
            "matching timestamps still derive the run-level strict pre-start baseline"
        );
        assert_eq!(
            run_summary.injections()[&MetricTagId::TotalGpuPower].as_f64(),
            Some(110.0)
        );

        let exact_phase =
            accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        assert_eq!(
            total_energy_j(&exact_phase),
            Some(2_000.0),
            "the separate exact per-phase path retains its forced at-start baseline"
        );
    }

    #[test]
    fn derived_counter_without_prestart_baseline_uses_first_in_window_sample() {
        let start = record(10, 0, 100.0, 0.001);
        let end = record(20, 0, 120.0, 0.003);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&start, &end] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(snapshot(0, &[]), snapshot(20, &[end])).unwrap(),
        );

        let summary = accumulator.summarize(
            &profiling_context(Some(10), Some(20)),
            &EnergyEfficiencyInputs::default(),
        );
        assert_eq!(total_energy_j(&summary), Some(2_000.0));
        let SidecarStats::Counter { total, .. } =
            &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats
        else {
            panic!("expected energy counter")
        };
        assert_eq!(total.as_f64(), Some(0.002));
    }

    #[test]
    fn derived_counter_without_in_window_sample_is_absent_not_zero() {
        let pre_start = record(0, 0, 100.0, 0.001);
        let beyond_grace = record(30, 0, 120.0, 0.003);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&pre_start, &beyond_grace] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(snapshot(0, &[pre_start]), snapshot(20, &[beyond_grace]))
                .unwrap()
                .with_energy_grace_ns(0)
                .unwrap(),
        );

        let summary = accumulator.summarize(
            &profiling_context(Some(10), Some(20)),
            &EnergyEfficiencyInputs::default(),
        );
        assert!(summary.injections().is_empty());
        assert!(summary.sidecar_metrics().is_empty());
        assert!(summary.diagnostics().is_empty());
    }

    #[test]
    fn mismatched_invalid_export_window_is_reported_while_absence_stays_silent() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::mismatched_invalid_export_window_is_reported_while_absence_stays_silent"
            ),
            &[],
        ) {
            return;
        }
        let start = record(0, 0, 10.0, 10.0);
        let end = record(10, 0, 10.0, 20.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&start, &end] {
            accumulator.ingest_record(sample);
        }
        accumulator.set_phase_boundary(
            GpuPhaseBoundary::new(snapshot(0, &[start]), snapshot(10, &[end])).unwrap(),
        );
        let context = ExportContext::time_range(20, 10);
        let (summary, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            accumulator.export_results(&context)
        });
        assert!(summary.injections().is_empty());
        assert!(summary.sidecar_metrics().is_empty());
        assert_eq!(summary.diagnostics()[0].reason, "profiling_window_invalid");
        assert!(logs.contains("GPU telemetry export window is invalid"));

        let (absent, absent_logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            GpuTelemetryAccumulator::new().export_results(&context)
        });
        assert!(absent.injections().is_empty());
        assert!(absent.sidecar_metrics().is_empty());
        assert!(absent.diagnostics().is_empty());
        assert!(absent_logs.is_empty());
    }

    #[test]
    fn late_scrapes_change_energy_but_not_phase_power() {
        let start = record(0, 0, 10.0, 1.0);
        let in_phase = record(200_000_000, 0, 20.0, 2.0);
        let late = record(400_000_000, 0, 200.0, 3.0);
        let mut accumulator = GpuTelemetryAccumulator::new();
        for sample in [&start, &in_phase, &late] {
            accumulator.ingest_record(sample);
        }
        let boundary =
            GpuPhaseBoundary::new(snapshot(0, &[start]), snapshot(200_000_000, &[in_phase]))
                .unwrap()
                .with_gauge_window(0, 400_000_000);
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        assert_eq!(
            summary.injections()[&MetricTagId::TotalGpuPower].as_f64(),
            Some(15.0)
        );
        assert_eq!(
            summary.injections()[&MetricTagId::TotalGpuEnergy].as_f64(),
            Some(2_000_000.0)
        );
        let SidecarStats::Gauge(power) =
            &summary.sidecar_metrics()["nvidia_power_usage"].series[0].stats
        else {
            panic!("expected per-GPU power gauge")
        };
        assert_eq!(power.avg.as_f64(), Some(230.0 / 3.0));
    }

    #[test]
    fn exact_boundaries_drive_reset_clamped_energy_and_ddof_one_power() {
        let start_records = vec![record(10, 0, 100.0, 0.001), record(10, 1, 200.0, 0.010)];
        let middle_records = vec![record(15, 0, 120.0, 0.002), record(15, 1, 220.0, 0.005)];
        let end_records = vec![record(20, 0, 140.0, 0.003), record(20, 1, 240.0, 0.008)];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records
            .iter()
            .chain(&middle_records)
            .chain(&end_records)
        {
            accumulator.ingest_record(record);
        }
        let boundary =
            GpuPhaseBoundary::new(snapshot(10, &start_records), snapshot(20, &end_records))
                .unwrap();
        let summary = accumulator.summarize_phase(
            &boundary,
            &EnergyEfficiencyInputs {
                total_output_tokens: Some(2_000.0),
                concurrency: Some(4),
                ..Default::default()
            },
        );

        // GPU 0 contributes 0.002 MJ = 2,000 J; GPU 1 reset-clamps to zero.
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuEnergy)
                .and_then(|value| value.as_f64()),
            Some(2_000.0)
        );
        assert_eq!(summary.energy_gpu_count(), 2);
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuPower)
                .and_then(|value| value.as_f64()),
            Some(340.0)
        );
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::OutputTokensPerJoule)
                .and_then(|value| value.as_f64()),
            Some(1.0)
        );
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::EnergyPerUser)
                .and_then(|value| value.as_f64()),
            Some(500.0)
        );

        let power = &summary.sidecar_metrics()["nvidia_power_usage"].series[0].stats;
        let SidecarStats::Gauge(power) = power else {
            panic!("expected gauge")
        };
        assert_eq!(power.avg.as_f64(), Some(120.0));
        assert!((power.std.unwrap() - 20.0).abs() < 1e-12);

        let mut primary = AccumulatorSummary::new();
        summary.attach_to(&mut primary);
        assert_eq!(
            primary.finite_value(MetricTagId::TotalGpuEnergy),
            Some(2_000.0)
        );
        assert!(primary.sidecar_metrics().contains_key("nvidia_power_usage"));
    }

    /// Ports `EnergyEfficiencyAnalyzer._resolve_energy`'s fallback trigger:
    /// Python falls
    /// back to power-integration whenever the resolved energy total is `<= 0`,
    /// not only when the energy counter was entirely absent. A device whose
    /// energy counter resets across the phase boundary produces a real sample
    /// (`energy_gpu_count` is incremented) but `boundary_counter_delta` clamps
    /// its contribution to zero, so an all-reset fleet must still fall back to
    /// `power * duration` instead of reporting a flat 0.0 J.
    #[test]
    fn all_devices_reset_clamped_energy_falls_back_to_power_integration() {
        // Both GPUs' energy counters decrease at the boundary (a reset), so
        // `boundary_counter_delta` clamps each device's contribution to 0.0 MJ
        // while still producing a sample (`energy_gpu_count` stays 2, not 0).
        // Timestamps are 10 real seconds apart so the power-integration
        // fallback's `power * duration_seconds` lands on a clean value.
        let start_ns = 0;
        let end_ns = 10_000_000_000; // 10 seconds later.
        let start_records = vec![
            record(start_ns, 0, 100.0, 0.010),
            record(start_ns, 1, 200.0, 0.020),
        ];
        let end_records = vec![
            record(end_ns, 0, 120.0, 0.004),
            record(end_ns, 1, 220.0, 0.006),
        ];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());

        // Fleet total power sums each device's average gauge power: GPU0 avg
        // (100+120)/2 = 110 W, GPU1 avg (200+220)/2 = 210 W, summed to 320 W.
        // Duration is 10s, so the power-integration fallback should report
        // 320 * 10 = 3,200 J instead of the flat 0.0 J a reset-only energy
        // sum would produce.
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuEnergy)
                .and_then(|value| value.as_f64()),
            Some(3_200.0),
            "an all-reset-clamped energy fleet with available power samples must \
             fall back to power-integration, not report a flat 0.0 J total"
        );
    }

    /// Ports the power-efficiency metric family from
    /// `EnergyEfficiencyAnalyzer._energy_ratio_metrics`/`_per_watt_metrics`.
    /// One GPU,
    /// constant 100 W gauge power (irrelevant to these formulas -- they derive
    /// from the energy counter, not the power gauge), and a 5,000 J energy
    /// delta over an exact 10 s boundary so every formula lands on a value
    /// that is easy to hand-verify:
    ///
    /// - `average_gpu_power` = energy / duration = 5000 / 10 = 500 W
    /// - `energy_per_output_token` = energy * 1000 / output_tokens
    ///   = 5,000,000 / 1,000 = 5,000 mJ/token
    /// - `energy_per_total_token` = energy * 1000 / (isl + osl)
    ///   = 5,000,000 / 1,500 = 3,333.33... mJ/token
    /// - `energy_per_request` = energy / request_count = 5000 / 10 = 500 J
    /// - `energy_delay_product` = energy_per_request * (latency_ms / 1000)
    ///   = 500 * 0.2 = 100 J*s
    /// - `performance_per_watt` = request_throughput / avg_power = 5 / 500 = 0.01
    /// - `output_tps_per_watt` = output_token_throughput / avg_power
    ///   = 50 / 500 = 0.1
    /// - `goodput_per_watt` = goodput / avg_power = 4 / 500 = 0.008
    #[test]
    fn power_efficiency_family_matches_hand_verified_formulas() {
        let start_ns = 0;
        let end_ns = 10_000_000_000; // 10 seconds later.
        let start_records = vec![record(start_ns, 0, 100.0, 0.0)];
        let end_records = vec![record(end_ns, 0, 100.0, 0.005)]; // +0.005 MJ = +5,000 J
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .unwrap();
        let inputs = EnergyEfficiencyInputs {
            total_output_tokens: Some(1_000.0),
            total_input_tokens: Some(500.0),
            concurrency: Some(2),
            request_count: Some(10.0),
            mean_request_latency_ms: Some(200.0),
            request_throughput: Some(5.0),
            output_token_throughput: Some(50.0),
            goodput: Some(4.0),
        };
        let summary = accumulator.summarize_phase(&boundary, &inputs);

        let value = |tag: MetricTagId| summary.injections().get(&tag).and_then(|v| v.as_f64());

        assert_eq!(value(MetricTagId::TotalGpuEnergy), Some(5_000.0));
        assert_eq!(value(MetricTagId::AverageGpuPower), Some(500.0));
        assert_eq!(value(MetricTagId::EnergyPerOutputToken), Some(5_000.0));
        assert!(
            (value(MetricTagId::EnergyPerTotalToken).unwrap() - 3_333.333_333_333_333_f64).abs()
                < 1e-9
        );
        assert_eq!(value(MetricTagId::EnergyPerRequest), Some(500.0));
        assert_eq!(value(MetricTagId::EnergyDelayProduct), Some(100.0));
        assert_eq!(value(MetricTagId::PerformancePerWatt), Some(0.01));
        assert_eq!(value(MetricTagId::OutputTpsPerWatt), Some(0.1));
        assert_eq!(value(MetricTagId::GoodputPerWatt), Some(0.008));

        // Pre-existing metrics keep behaving as before.
        assert_eq!(value(MetricTagId::OutputTokensPerJoule), Some(0.2));
        assert_eq!(value(MetricTagId::EnergyPerUser), Some(2_500.0));
    }

    /// Each power-efficiency metric is gated on its own inputs: a run that
    /// never authored `--osl` (no `total_output_tokens`) still gets
    /// `average_gpu_power`, `energy_per_request`, and `energy_delay_product`,
    /// and a run with no profiling concurrency still gets the token- and
    /// request-count-derived metrics. Nothing here should ever divide by
    /// zero or inject a non-finite value (`MetricValue::from_f64` already
    /// scrubs those to `Absent`, but the guards above should mean it never
    /// has to).
    #[test]
    fn power_efficiency_metrics_are_absent_without_their_own_inputs() {
        let start_ns = 0;
        let end_ns = 10_000_000_000;
        let start_records = vec![record(start_ns, 0, 100.0, 0.0)];
        let end_records = vec![record(end_ns, 0, 100.0, 0.005)];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());

        // Duration-derived average power still emits with no inference inputs
        // at all -- it depends only on the energy counter and the boundary.
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::AverageGpuPower)
                .and_then(|v| v.as_f64()),
            Some(500.0)
        );
        for tag in [
            MetricTagId::EnergyPerOutputToken,
            MetricTagId::EnergyPerTotalToken,
            MetricTagId::EnergyPerRequest,
            MetricTagId::EnergyDelayProduct,
            MetricTagId::PerformancePerWatt,
            MetricTagId::OutputTpsPerWatt,
            MetricTagId::GoodputPerWatt,
            MetricTagId::EnergyPerUser,
        ] {
            assert!(
                !summary.injections().contains_key(&tag),
                "{tag:?} should be absent with no inference inputs"
            );
        }
    }

    #[test]
    fn status_only_wire_state_survives_roundtrip_and_merge() {
        use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
        use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;

        let mut failed = GpuTelemetryWireState::default();
        failed.set_status(ReportGpuTelemetryStatus {
            endpoints_configured: vec!["http://b/metrics".to_string()],
            failures: vec![ReportGpuTelemetryFailure::once(
                "http://b/metrics",
                "baseline",
                "transport_failed",
            )],
            ..Default::default()
        });
        assert!(!failed.is_empty());
        let decoded: GpuTelemetryWireState =
            serde_json::from_slice(&serde_json::to_vec(&failed).unwrap()).unwrap();
        assert_eq!(decoded.status(), failed.status());
        let mut merged = GpuTelemetryWireState::default();
        merged.merge(&decoded).unwrap();
        assert_eq!(merged.status(), failed.status());
        assert!(!merged.is_empty());
    }

    /// A device series has exactly one worker-group owner. Seeing the same
    /// endpoint/UUID key in two terminal partitions is a partitioning defect,
    /// not a value to concatenate or silently deduplicate.
    #[test]
    fn wire_state_rejects_duplicate_device_ownership() {
        let boundary = GpuPhaseBoundary::new(
            snapshot(
                10,
                &[record(10, 0, 100.0, 0.001), record(10, 1, 200.0, 0.002)],
            ),
            snapshot(
                20,
                &[record(20, 0, 100.0, 0.003), record(20, 1, 200.0, 0.006)],
            ),
        )
        .unwrap();

        // Worker group A scraped device 0 only.
        let mut a = GpuTelemetryAccumulator::new();
        a.ingest_record(&record(10, 0, 100.0, 0.001));
        a.ingest_record(&record(20, 0, 100.0, 0.003));
        a.set_phase_boundary(boundary.clone());

        // Worker group B scraped BOTH device 0 (the same physical device, a
        // misconfiguration the merge must still handle) and device 1.
        let mut b = GpuTelemetryAccumulator::new();
        b.ingest_record(&record(10, 0, 100.0, 0.001));
        b.ingest_record(&record(20, 0, 100.0, 0.003));
        b.ingest_record(&record(10, 1, 200.0, 0.002));
        b.ingest_record(&record(20, 1, 200.0, 0.006));
        b.set_phase_boundary(boundary);

        let mut merged = GpuTelemetryAccumulator::new();
        merged.merge_wire_state(&a.wire_state()).unwrap();
        assert_eq!(
            merged.merge_wire_state(&b.wire_state()),
            Err(GpuMergeError::DuplicateOwner(
                record(10, 0, 100.0, 0.001).series_key()
            ))
        );
    }

    #[test]
    fn duplicate_owner_error_precedes_boundary_conflict() {
        let mut first = GpuTelemetryAccumulator::new();
        first.ingest_record(&record(10, 0, 100.0, 0.001));
        first.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(10, &[record(10, 0, 100.0, 0.001)]),
                snapshot(20, &[record(20, 0, 100.0, 0.003)]),
            )
            .unwrap(),
        );

        let mut second = GpuTelemetryAccumulator::new();
        second.ingest_record(&record(30, 0, 100.0, 0.004));
        second.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(30, &[record(30, 0, 100.0, 0.004)]),
                snapshot(40, &[record(40, 0, 100.0, 0.006)]),
            )
            .unwrap(),
        );

        let mut merged = GpuTelemetryAccumulator::new();
        merged.merge_wire_state(&first.wire_state()).unwrap();
        assert_eq!(
            merged.merge_wire_state(&second.wire_state()),
            Err(GpuMergeError::DuplicateOwner(
                record(10, 0, 100.0, 0.001).series_key()
            ))
        );
    }

    #[test]
    fn wire_state_merges_disjoint_device_boundaries_deterministically() {
        let first_start = record(10, 0, 100.0, 0.001);
        let first_end = record(20, 0, 110.0, 0.003);
        let mut first = GpuTelemetryAccumulator::new();
        first.ingest_record(&first_start);
        first.ingest_record(&first_end);
        first.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(10, std::slice::from_ref(&first_start)),
                snapshot(20, std::slice::from_ref(&first_end)),
            )
            .unwrap(),
        );

        let second_start = record(12, 1, 200.0, 0.004);
        let second_end = record(24, 1, 220.0, 0.008);
        let mut second = GpuTelemetryAccumulator::new();
        second.ingest_record(&second_start);
        second.ingest_record(&second_end);
        second.set_phase_boundary(
            GpuPhaseBoundary::new(
                snapshot(12, std::slice::from_ref(&second_start)),
                snapshot(24, std::slice::from_ref(&second_end)),
            )
            .unwrap(),
        );

        let first = first.wire_state();
        let second = second.wire_state();
        let mut forward = GpuTelemetryWireState::default();
        forward.merge(&first).unwrap();
        forward.merge(&second).unwrap();
        let mut reverse = GpuTelemetryWireState::default();
        reverse.merge(&second).unwrap();
        reverse.merge(&first).unwrap();

        assert_eq!(forward, reverse);
        let boundary = forward.phase_boundary.as_ref().unwrap();
        assert_eq!(boundary.start.timestamp_ns, 10);
        assert_eq!(boundary.end.timestamp_ns, 24);
        assert_eq!(
            boundary.start.counters.keys().collect::<Vec<_>>(),
            vec![&first_start.series_key(), &second_start.series_key()]
        );
        assert_eq!(
            boundary.end.counters.keys().collect::<Vec<_>>(),
            vec![&first_end.series_key(), &second_end.series_key()]
        );
    }

    /// Ports Python's per-vendor fan-out (the
    /// analyzer loops `for platform in sorted(gpu.available_platforms())` and
    /// calls `total_energy_joules(..., platform=platform)` /
    /// `total_power_watts(..., platform=platform)`, emitting a whole
    /// `_VENDOR_METRICS` family per vendor). A mixed NVIDIA+AMD host must
    /// report each vendor's own rollup, not one blended scalar.
    ///
    /// NVIDIA GPU 0 draws a flat 100 W and its energy counter advances
    /// 0.001 -> 0.003 MJ (+2,000 J); AMD GPU 1 draws a flat 300 W and advances
    /// 0.010 -> 0.014 MJ (+4,000 J), over an exact 10 s phase.
    #[test]
    fn a_vendors_rollup_is_scoped_by_device_platform_not_only_by_field_name() {
        // `power_fields`/`energy_fields` already exclude the other vendor's
        // devices whenever each device reports only its own signal names, so
        // that path alone cannot show whether the device filter does anything.
        // Give an AMD-platform device NVIDIA-named signals: only the
        // `metadata.platform` filter can keep it out of the NVIDIA rollup, the
        // way Python's `_iter_gpus_for_platform` does.
        let start_ns = 0;
        let end_ns = 10_000_000_000;
        let mislabelled = |timestamp_ns: i64, energy_mj: f64| {
            let mut record = amd_record(timestamp_ns, 0, 100.0, 0.0);
            record.metrics = BTreeMap::from([
                ("nvidia_power_usage".to_string(), 100.0),
                ("nvidia_energy_consumption".to_string(), energy_mj),
            ]);
            record
        };
        let start_records = vec![mislabelled(start_ns, 0.001)];
        let end_records = vec![mislabelled(end_ns, 0.003)];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .expect("boundary must build from two ordered snapshots");
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        let value = |tag: MetricTagId| summary.injections().get(&tag).and_then(|v| v.as_f64());

        assert_eq!(value(MetricTagId::NvidiaTotalGpuPower), None);
        assert_eq!(value(MetricTagId::NvidiaTotalGpuEnergy), None);
        // Still counted fleet-wide, so the device was ingested and the absence
        // above is the platform filter rather than a dropped record.
        assert_eq!(value(MetricTagId::TotalGpuPower), Some(100.0));
    }

    #[test]
    fn mixed_vendor_host_reports_each_vendor_separately() {
        let start_ns = 0;
        let end_ns = 10_000_000_000;
        let start_records = vec![
            record(start_ns, 0, 100.0, 0.001),
            amd_record(start_ns, 1, 300.0, 0.010),
        ];
        let end_records = vec![
            record(end_ns, 0, 100.0, 0.003),
            amd_record(end_ns, 1, 300.0, 0.014),
        ];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .unwrap();
        let summary = accumulator.summarize_phase(
            &boundary,
            &EnergyEfficiencyInputs {
                total_output_tokens: Some(1_000.0),
                ..Default::default()
            },
        );
        let value = |tag: MetricTagId| summary.injections().get(&tag).and_then(|v| v.as_f64());

        assert_eq!(value(MetricTagId::NvidiaTotalGpuPower), Some(100.0));
        assert_eq!(value(MetricTagId::NvidiaTotalGpuEnergy), Some(2_000.0));
        assert_eq!(value(MetricTagId::AmdTotalGpuPower), Some(300.0));
        assert_eq!(value(MetricTagId::AmdTotalGpuEnergy), Some(4_000.0));

        // Derived per-vendor members use their own vendor's energy: average
        // power is energy / 10 s, tokens-per-joule is 1,000 / vendor energy.
        assert_eq!(value(MetricTagId::NvidiaAverageGpuPower), Some(200.0));
        assert_eq!(value(MetricTagId::AmdAverageGpuPower), Some(400.0));
        assert_eq!(value(MetricTagId::NvidiaOutputTokensPerJoule), Some(0.5));
        assert_eq!(value(MetricTagId::AmdOutputTokensPerJoule), Some(0.25));

        // The vendor-neutral family stays the whole-fleet rollup it has always
        // been: it has no Python counterpart to diverge from, and narrowing it
        // to one vendor would silently drop the other vendor's devices from an
        // output existing consumers already read.
        assert_eq!(value(MetricTagId::TotalGpuPower), Some(400.0));
        assert_eq!(value(MetricTagId::TotalGpuEnergy), Some(6_000.0));
    }

    /// A single-vendor host -- every realistic deployment -- must be
    /// unaffected: the NVIDIA family carries exactly the vendor-neutral
    /// values, and no AMD tag is injected at all (Python's
    /// `available_platforms()` never yields a vendor that reported nothing).
    #[test]
    fn single_vendor_host_emits_only_its_own_family() {
        let start_ns = 0;
        let end_ns = 10_000_000_000;
        let start_records = vec![record(start_ns, 0, 100.0, 0.0)];
        let end_records = vec![record(end_ns, 0, 100.0, 0.005)];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in start_records.iter().chain(&end_records) {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(start_ns, &start_records),
            snapshot(end_ns, &end_records),
        )
        .unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        let value = |tag: MetricTagId| summary.injections().get(&tag).and_then(|v| v.as_f64());

        assert_eq!(value(MetricTagId::NvidiaTotalGpuEnergy), Some(5_000.0));
        assert_eq!(value(MetricTagId::NvidiaTotalGpuPower), Some(100.0));
        assert_eq!(value(MetricTagId::NvidiaAverageGpuPower), Some(500.0));
        assert_eq!(value(MetricTagId::TotalGpuEnergy), Some(5_000.0));
        for tag in [
            MetricTagId::AmdTotalGpuEnergy,
            MetricTagId::AmdTotalGpuPower,
            MetricTagId::AmdAverageGpuPower,
        ] {
            assert!(
                !summary.injections().contains_key(&tag),
                "{tag:?} must be absent on an NVIDIA-only host"
            );
        }
    }

    #[test]
    fn query_contract_is_half_open_even_though_phase_gauges_include_end_boundary() {
        let mut accumulator = GpuTelemetryAccumulator::new();
        for timestamp in [10, 20, 30] {
            accumulator.ingest_record(&record(timestamp, 0, 1.0, 1.0));
        }
        assert_eq!(
            accumulator.query_time_range(10, 30),
            vec![true, true, false]
        );
    }

    #[test]
    fn jpg_utilization_is_registered_for_summary_output() {
        assert!(
            GpuTelemetryAccumulator::new()
                .metric_specs
                .contains_key("nvidia_jpg_utilization")
        );
    }

    fn custom_spec(name: &str, unit: Unit) -> RuntimeGpuMetricSpec {
        RuntimeGpuMetricSpec {
            name: name.to_string(),
            header: name.to_string(),
            unit,
            kind: GpuMetricKind::Gauge,
        }
    }

    #[test]
    fn live_metric_std_clamps_roundoff_scale_negative_m2_to_zero() {
        let stats = LiveStats {
            sorted: vec![1.0, 1.0],
            sum: 2.0,
            count: 2,
            mean: 1.0,
            m2: -f64::EPSILON,
            current: 1.0,
            current_ns: 0,
        };

        let metric = live_metric(&custom_spec("power", Unit::Watt), &stats).unwrap();
        assert_eq!(metric.std, Some(0.0));
    }

    #[test]
    fn live_metric_std_reports_overflowed_m2_as_absent() {
        // Legal finite samples whose squared deviations overflow f64: the
        // Welford accumulator lands on `m2 = -inf`. Reporting `0.0` here would
        // be indistinguishable from a constant series.
        let mut accumulator = GpuTelemetryAccumulator::new();
        accumulator.ingest_record(&record(1, 0, f64::MAX, 1.0));
        accumulator.ingest_record(&record(2, 0, -f64::MAX, 1.0));
        let series = accumulator.live_series(&mut GpuLiveCache::default());
        let power = series[0]
            .metrics
            .iter()
            .find(|metric| metric.name == "nvidia_power_usage")
            .expect("power series");

        assert_eq!(power.std, None);
    }

    /// Records carrying custom-CSV signal names only surface when their specs
    /// are registered: the summarizer iterates registered specs, so a scraped
    /// value whose name has no spec is silently dropped, consistent with the
    /// runner projecting `custom_metrics` (from the `--gpu-telemetry` CSV) into
    /// the accumulator so all default + custom fields report.
    #[test]
    fn registered_custom_specs_report_alongside_defaults_with_their_units() {
        let build = |timestamp_ns: i64, sm_clock: f64, mem_clock: f64, memory_temp: f64| {
            GpuTelemetryRecord {
                timestamp_ns,
                endpoint_url: "http://dcgm/metrics".to_string(),
                metadata: GpuMetadata {
                    gpu_index: 0,
                    gpu_uuid: "GPU-0".to_string(),
                    gpu_model_name: "H200".to_string(),
                    pci_bus_id: None,
                    device: None,
                    hostname: Some("node".to_string()),
                    namespace: None,
                    pod_name: None,
                    platform: crate::gpu_telemetry::model::NVIDIA_GPU_TELEMETRY_PLATFORM
                        .to_string(),
                },
                metrics: BTreeMap::from([
                    ("nvidia_power_usage".to_string(), 500.0),
                    ("sm_clock".to_string(), sm_clock),
                    ("mem_clock".to_string(), mem_clock),
                    ("memory_temp".to_string(), memory_temp),
                ]),
            }
        };

        let mut accumulator = GpuTelemetryAccumulator::new()
            .with_additional_metric_specs([
                custom_spec("sm_clock", Unit::Megahertz),
                custom_spec("mem_clock", Unit::Megahertz),
                custom_spec("memory_temp", Unit::Celsius),
            ])
            .unwrap();
        let start = build(10, 1_400.0, 2_600.0, 60.0);
        let end = build(20, 1_500.0, 2_700.0, 62.0);
        accumulator.ingest_record(&start);
        accumulator.ingest_record(&end);
        let boundary = GpuPhaseBoundary::new(snapshot(10, &[start]), snapshot(20, &[end])).unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());

        for (name, unit) in [
            ("sm_clock", Unit::Megahertz),
            ("mem_clock", Unit::Megahertz),
            ("memory_temp", Unit::Celsius),
            ("nvidia_power_usage", Unit::Watt),
        ] {
            let metric = summary
                .sidecar_metrics()
                .get(name)
                .unwrap_or_else(|| panic!("missing custom metric {name}"));
            assert_eq!(metric.unit, Some(unit), "wrong unit for {name}");
        }
        for (name, order) in [("sm_clock", 0), ("mem_clock", 1), ("memory_temp", 2)] {
            let labels = summary.sidecar_metrics()[name].series[0]
                .labels
                .as_ref()
                .unwrap();
            assert_eq!(labels["telemetry_header"], name);
            assert_eq!(labels["telemetry_order"], order.to_string());
        }
    }

    /// Registration fails closed on empty or built-in names rather than
    /// silently shadowing a built-in specification.
    #[test]
    fn duplicate_and_empty_custom_specs_are_rejected() {
        assert_eq!(
            GpuTelemetryAccumulator::new()
                .with_additional_metric_specs([custom_spec("nvidia_power_usage", Unit::Watt)])
                .unwrap_err(),
            GpuMetricRegistrationError::DuplicateName("nvidia_power_usage".to_string())
        );
        assert_eq!(
            GpuTelemetryAccumulator::new()
                .with_additional_metric_specs([custom_spec("  ", Unit::Megahertz)])
                .unwrap_err(),
            GpuMetricRegistrationError::EmptyName
        );
    }

    #[test]
    fn gauge_window_includes_boundary_scrapes_without_changing_counter_duration() {
        let mut accumulator = GpuTelemetryAccumulator::new();
        let opening = record(5, 0, 10.0, 0.0);
        let start = record(10, 0, 20.0, 1.0);
        let end = record(20, 0, 30.0, 3.0);
        let closing = record(25, 0, 40.0, 4.0);
        for record in [&opening, &start, &end, &closing] {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(snapshot(10, &[start]), snapshot(20, &[end]))
            .unwrap()
            .with_gauge_window(5, 25);
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());

        let SidecarStats::Gauge(power) =
            &summary.sidecar_metrics()["nvidia_power_usage"].series[0].stats
        else {
            panic!("expected power gauge")
        };
        assert_eq!(power.avg.as_f64(), Some(25.0));
        let SidecarStats::Counter { rate, .. } =
            &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats
        else {
            panic!("expected energy counter")
        };
        assert_eq!(rate.and_then(|value| value.as_f64()), Some(200_000_000.0));
    }

    /// Port of `EnergyEfficiencyAnalyzer._resolve_energy`'s power-integration
    /// fallback: when a device exposes only a power gauge and no energy counter, total
    /// energy is estimated as fleet average power (W) times phase duration
    /// (s), matching the same `total_power` rollup already reported.
    #[test]
    fn energy_falls_back_to_power_integration_when_no_energy_counter_is_present() {
        fn power_only_record(timestamp_ns: i64, gpu: i32, power: f64) -> GpuTelemetryRecord {
            GpuTelemetryRecord {
                timestamp_ns,
                endpoint_url: "http://dcgm/metrics".to_string(),
                metadata: GpuMetadata {
                    gpu_index: gpu,
                    gpu_uuid: format!("GPU-{gpu}"),
                    gpu_model_name: "H100".to_string(),
                    pci_bus_id: None,
                    device: None,
                    hostname: Some("node".to_string()),
                    namespace: None,
                    pod_name: None,
                    platform: crate::gpu_telemetry::model::NVIDIA_GPU_TELEMETRY_PLATFORM
                        .to_string(),
                },
                metrics: BTreeMap::from([("nvidia_power_usage".to_string(), power)]),
            }
        }

        let start_records = vec![
            power_only_record(0, 0, 100.0),
            power_only_record(0, 1, 300.0),
        ];
        let end_records = vec![
            power_only_record(1_000_000_000, 0, 100.0),
            power_only_record(1_000_000_000, 1, 300.0),
        ];
        let mut accumulator = GpuTelemetryAccumulator::new();
        for record in &start_records {
            accumulator.ingest_record(record);
        }
        let boundary = GpuPhaseBoundary::new(
            snapshot(0, &start_records),
            snapshot(1_000_000_000, &end_records),
        )
        .unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());

        // No energy counter anywhere: fleet average power (400 W) integrated
        // over the 1-second phase duration -> 400 J, same formula Python uses.
        assert_eq!(
            summary
                .injections()
                .get(&MetricTagId::TotalGpuEnergy)
                .and_then(|value| value.as_f64()),
            Some(400.0)
        );
        assert_eq!(summary.energy_gpu_count(), 2);
    }

    #[test]
    fn invalid_boundary_is_rejected_and_missing_concurrency_omits_energy_per_user() {
        let records = vec![record(10, 0, 100.0, 1.0)];
        assert!(matches!(
            GpuPhaseBoundary::new(snapshot(20, &records), snapshot(10, &records)),
            Err(GpuTelemetryError::InvalidBoundary { .. })
        ));

        let mut accumulator = GpuTelemetryAccumulator::new();
        accumulator.ingest_record(&records[0]);
        let end = vec![record(20, 0, 100.0, 2.0)];
        accumulator.ingest_record(&end[0]);
        let boundary = GpuPhaseBoundary::new(snapshot(10, &records), snapshot(20, &end)).unwrap();
        let summary = accumulator.summarize_phase(&boundary, &EnergyEfficiencyInputs::default());
        assert!(
            !summary
                .injections()
                .contains_key(&MetricTagId::EnergyPerUser)
        );
    }

    #[test]
    fn live_series_survive_a_merge_with_another_accumulator() {
        let mut left = GpuTelemetryAccumulator::new();
        let mut right = GpuTelemetryAccumulator::new();
        let mut whole = GpuTelemetryAccumulator::new();
        for (timestamp, power) in [(1, 100.0), (3, 200.0)] {
            left.ingest_record(&record(timestamp, 1, power, 1.0));
            whole.ingest_record(&record(timestamp, 1, power, 1.0));
        }
        for (timestamp, power) in [(2, 300.0), (4, 400.0)] {
            right.ingest_record(&record(timestamp, 2, power, 1.0));
            whole.ingest_record(&record(timestamp, 2, power, 1.0));
        }
        // A cache that saw the left half before the merge rebuilds after it.
        let mut cache = GpuLiveCache::default();
        assert_eq!(left.live_series(&mut cache).len(), 1);
        left.merge_wire_state(&right.wire_state()).expect("merge");
        assert_eq!(
            left.live_series(&mut cache),
            whole.live_series(&mut GpuLiveCache::default())
        );
    }

    #[test]
    fn incremental_live_series_match_a_fresh_computation() {
        let mut accumulator = GpuTelemetryAccumulator::new();
        let mut cache = GpuLiveCache::default();
        let powers = [250.0, 100.0, 400.0, 175.0, 300.0, 50.0, 325.0, 225.0];
        for (tick, chunk) in powers.chunks(3).enumerate() {
            for (i, power) in chunk.iter().enumerate() {
                let timestamp = i64::try_from(tick * 10 + i + 1).expect("small");
                accumulator.ingest_record(&record(timestamp, 1, *power, 1.0));
            }
            assert_eq!(
                accumulator.live_series(&mut cache),
                accumulator.live_series(&mut GpuLiveCache::default()),
                "tick {tick}"
            );
        }
        // A batch larger than an in-place tick takes the sort-and-merge path,
        // interleaving with the values already folded in.
        for i in 0..100_i64 {
            #[allow(clippy::cast_precision_loss)]
            let power = ((i * 37) % 500) as f64;
            accumulator.ingest_record(&record(100 + i, 1, power, 1.0));
        }
        assert_eq!(
            accumulator.live_series(&mut cache),
            accumulator.live_series(&mut GpuLiveCache::default())
        );
        // An out-of-order sample lands mid-series; the cache rebuilds.
        accumulator.ingest_record(&record(5, 1, 999.0, 1.0));
        assert_eq!(
            accumulator.live_series(&mut cache),
            accumulator.live_series(&mut GpuLiveCache::default())
        );
    }

    #[test]
    fn one_sample_live_publishes_preserve_exact_percentiles() {
        let mut accumulator = GpuTelemetryAccumulator::new();
        let mut cache = GpuLiveCache::default();
        // A permutation of 0..=100 makes every linear percentile land exactly
        // on a retained integer, while every publish takes the one-value path.
        for tick in 0..101_i64 {
            #[allow(clippy::cast_precision_loss)]
            let power = ((tick * 37) % 101) as f64;
            accumulator.ingest_record(&record(tick, 1, power, 1.0));
            let _ = accumulator.live_series(&mut cache);
        }

        let incremental = accumulator.live_series(&mut cache);
        assert_eq!(
            incremental,
            accumulator.live_series(&mut GpuLiveCache::default())
        );
        let power = incremental[0]
            .metrics
            .iter()
            .find(|metric| metric.name == "nvidia_power_usage")
            .expect("the power fixture is registered");
        assert_eq!(power.current, 64.0);
        assert_eq!((power.min, power.max, power.avg), (0.0, 100.0, 50.0));
        assert_eq!(
            (
                power.p50.to_bits(),
                power.p90.to_bits(),
                power.p99.to_bits()
            ),
            (50.0_f64.to_bits(), 90.0_f64.to_bits(), 99.0_f64.to_bits())
        );
    }

    #[test]
    fn live_series_match_the_oracle_time_series_statistics() {
        let mut accumulator = GpuTelemetryAccumulator::new();
        for (timestamp, power) in [(1, 100.0), (2, 300.0), (3, 200.0), (4, 400.0)] {
            accumulator.ingest_record(&record(timestamp, 1, power, 1.0));
        }
        accumulator.ingest_record(&record(1, 0, 50.0, 1.0));
        let series = accumulator.live_series(&mut GpuLiveCache::default());
        // Ordered by endpoint then GPU index.
        assert_eq!(
            series
                .iter()
                .map(|gpu| gpu.metadata.gpu_index)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let power = series[1]
            .metrics
            .iter()
            .find(|metric| metric.name == "nvidia_power_usage")
            .unwrap();
        // numpy: mean 250, nanstd(ddof=1) = 129.099..., percentile linear.
        assert_eq!(power.current, 400.0);
        assert_eq!((power.min, power.max, power.avg), (100.0, 400.0, 250.0));
        assert_eq!(power.p50, 250.0);
        assert!((power.p90 - 370.0).abs() < 1e-9);
        assert!((power.p99 - 397.0).abs() < 1e-9);
        assert!((power.std.unwrap() - 129.099_444_873_580_56).abs() < 1e-9);
        // A single sample has zero spread.
        let single = &series[0].metrics[0];
        assert_eq!(single.std, Some(0.0));
    }
}
