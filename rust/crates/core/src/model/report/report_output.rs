// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure report output types shared across the runtime and all exporters.
//!
//! These types are IO-free data containers. The builder logic that constructs
//! them from accumulator summaries lives in `aiperf-engine`.

use serde::ser::{Serialize, Serializer};
use serde::{Deserialize as DeriveDeserialize, Serialize as DeriveSerialize};
use std::collections::BTreeMap;
use std::ops::Deref;

/// Native report schema identifier.
pub const NATIVE_REPORT_SCHEMA_VERSION: &str = "2.0";

/// A report value slot with three distinct states rather than two.
///
/// - [`Finite`](Self::Finite): a measurement with a finite value.
/// - [`NonFinite`](Self::NonFinite): a *measurement* whose value is not a
///   finite number (`NaN`, or the error-adjusted `+inf` tail). It carries the
///   number it stands for rather than only its presence, because the oracle
///   writes the literal `nan`/`inf`/`-inf` spellings
///   (`float(value):.2f` has no finiteness guard).
/// - [`Absent`](Self::Absent): no value was produced for a slot that the
///   artifact shape still requires. This is *not* a measurement, and it must
///   never be rendered as one.
///
/// Collapsing `Absent` into `NonFinite(NaN)` is what this type exists to
/// prevent: it would make "nothing was measured" indistinguishable from "a
/// non-finite value was measured", in the one format (CSV) that can carry the
/// distinction.
///
/// JSON cannot carry the `NonFinite`/`Absent` split: the oracle's
/// `exclude_none` then `scrub_non_finite` (`finite.py:161`)
/// rewrites every non-finite numeric to `None`, so both serialize as `null`.
/// What JSON *does* preserve is field presence — an optional field is omitted
/// when structurally absent and keeps its key with `null` when a value slot
/// exists — so a consumer distinguishes "no slot" from "slot without a finite
/// number".
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReportValue {
    /// Finite numeric value.
    Finite(f64),
    /// Present non-finite measurement, not limited to error-adjusted tails.
    NonFinite(f64),
    /// No value was produced for this slot; not a measurement.
    Absent,
}

impl Serialize for ReportValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Finite(value) => serializer.serialize_f64(*value),
            // `null` is the only representation the oracle's JSON contract
            // offers; key presence carries the absent/not-absent split.
            Self::NonFinite(_) | Self::Absent => serializer.serialize_none(),
        }
    }
}

/// Distribution statistics used by inference records and gauge series.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportDistributionStats {
    /// Number of observations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
    /// Arithmetic or duration-weighted average.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg: Option<ReportValue>,
    /// Minimum observation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<ReportValue>,
    /// Maximum observation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<ReportValue>,
    /// Population standard deviation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std: Option<ReportValue>,
    /// Sum of observed values; absent for sweep curves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sum: Option<ReportValue>,
    /// Percentiles keyed by `pN`.
    pub percentiles: BTreeMap<String, ReportValue>,
}

/// Scalar statistics used by derived and min/max aggregate metrics.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportScalarStats {
    /// The scalar value.
    pub value: ReportValue,
    /// The oracle `MetricResult.count` provenance for typed-projection
    /// consumers (MLflow-class exporters publish `{tag}.count` when the
    /// oracle's construction carries one): `Some(1)` for the standard
    /// computed-scalar constructor, `None` for injected GPU-telemetry energy
    /// results (the oracle's energy-efficiency analyzer builds those with
    /// `count=None`). In-process only — never serialized, so the native-v2
    /// report shape is unchanged.
    #[serde(skip)]
    pub count: Option<u64>,
}

/// Counter statistics used by sum aggregates.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportCounterStats {
    /// Accumulated total.
    pub total: ReportValue,
    /// Optional rate paired with this counter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate: Option<ReportValue>,
    /// Mean per-second rate across complete fixed-duration timeslices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_avg: Option<ReportValue>,
    /// Minimum per-second rate across complete fixed-duration timeslices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_min: Option<ReportValue>,
    /// Maximum per-second rate across complete fixed-duration timeslices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_max: Option<ReportValue>,
    /// Sample standard deviation (`ddof=1`) of per-second rates across complete timeslices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_std: Option<ReportValue>,
}

/// Histogram boundary-delta statistics supplied by server telemetry.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportHistogramStats {
    /// Number of phase observations.
    pub count: u64,
    /// Sum of phase observations.
    pub sum: ReportValue,
    /// Mean observation, when count is positive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg: Option<ReportValue>,
    /// Observations per second over the authoritative phase window.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count_rate: Option<ReportValue>,
    /// Observation-value sum per second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sum_rate: Option<ReportValue>,
    /// Polynomial percentile estimates keyed by `pN`.
    pub percentiles: BTreeMap<String, ReportValue>,
    /// Reset-clamped cumulative bucket deltas.
    pub buckets: BTreeMap<String, u64>,
}

/// Block-accumulator ratio statistics (the oracle's
/// `theoretical_prefix_cache_hit` shape): integer block counts plus the hit
/// percentage as both `avg` and `current`.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportRatioStats {
    /// Total blocks (denominator).
    pub count: u64,
    /// Hit blocks (numerator); an integer like the oracle's `sum`.
    pub sum: u64,
    /// Hit percentage.
    pub avg: ReportValue,
    /// The same cumulative percentage; the realtime-display value.
    pub current: ReportValue,
}

/// Type-specific statistics serialized without an additional wrapper tag.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
#[serde(untagged)]
pub enum ReportStats {
    /// Distribution-shaped statistics.
    Distribution(ReportDistributionStats),
    /// Scalar-shaped statistics.
    Scalar(ReportScalarStats),
    /// Counter-shaped statistics.
    Counter(ReportCounterStats),
    /// Prometheus histogram-shaped statistics.
    Histogram(ReportHistogramStats),
    /// Block-accumulator ratio statistics.
    Ratio(ReportRatioStats),
}

/// One metric-series timeslice using the same stats shape as its parent.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportTimeslice {
    /// Inclusive window start in nanoseconds.
    pub start_ns: i64,
    /// Exclusive window end in nanoseconds.
    pub end_ns: i64,
    /// Whether the slice spans its full configured duration.
    pub complete: bool,
    /// Type-appropriate timeslice statistics.
    pub stats: ReportStats,
}

/// One labeled series for a metric.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct MetricSeries {
    /// Stable label set; inference metrics label the selected model when known.
    pub labels: Option<BTreeMap<String, String>>,
    /// Selected inference endpoint or telemetry source endpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint_url: Option<String>,
    /// Type-appropriate overall statistics.
    pub stats: ReportStats,
    /// Chronological non-empty timeslices.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub timeslices: Vec<ReportTimeslice>,
}

/// Classification of a metric's series for summary selection.
///
/// Consumers disagree only on how they *react* to the degenerate cases (e.g.
/// best-effort skip vs. hard error); this type owns the shared selection rule
/// and each caller maps the outcome to its own policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SummarySeries<'a> {
    /// The metric carried no series at all.
    Empty,
    /// The selected summary series: the sole series, or the unique unlabeled
    /// aggregate among several labeled series.
    Selected(&'a MetricSeries),
    /// Several series, none unlabeled — there is no aggregate to summarize.
    NoAggregate,
    /// Several series with more than one unlabeled aggregate — ambiguous.
    Ambiguous,
}

/// Select the sole series or the unique unlabeled aggregate.
///
/// A series is "unlabeled" when it carries no `labels` object.
pub fn summary_series(series: &[MetricSeries]) -> SummarySeries<'_> {
    match series {
        [] => SummarySeries::Empty,
        [single] => SummarySeries::Selected(single),
        many => {
            let mut unlabeled = many.iter().filter(|series| series.labels.is_none());
            let first = unlabeled.next();
            if unlabeled.next().is_some() {
                return SummarySeries::Ambiguous;
            }
            match first {
                Some(series) => SummarySeries::Selected(series),
                None => SummarySeries::NoAggregate,
            }
        }
    }
}

/// Lower a [`ReportValue`] to the number a serialization sink renders.
///
/// Presence is preserved rather than finiteness: a non-finite value lowers to
/// the number it carries (NaN or `±inf`), so the CSV sinks can write the
/// oracle's literal `nan`/`inf`/`-inf` spellings and the JSON sinks can retain
/// the key as `null`. This is the oracle-parity lowering: `scrub_non_finite`
/// rewrites a non-finite number to `None` only for the JSON sinks (which then
/// emit `null`), and its CSV `_format_number` has no finiteness branch at all.
///
/// [`ReportValue::Absent`] lowers to `None` — a blank CSV cell — because it is
/// not a measurement. That is what keeps a structurally absent statistic
/// distinguishable from a present non-finite one in CSV. Sinks that need the
/// finite-only projection use [`finite_guarded`].
pub fn nonfinite_passthrough(value: ReportValue) -> Option<f64> {
    match value {
        ReportValue::Finite(value) | ReportValue::NonFinite(value) => Some(value),
        ReportValue::Absent => None,
    }
}

/// Lower a [`ReportValue`] to its inner `f64`, additionally dropping a `Finite`
/// payload that is not `is_finite` (a defensively-guarded NaN/inf). Sinks that
/// preserve non-finite payloads use [`nonfinite_passthrough`] instead.
pub fn finite_guarded(value: ReportValue) -> Option<f64> {
    match value {
        ReportValue::Finite(value) if value.is_finite() => Some(value),
        _ => None,
    }
}

/// One metric keyed by stable name in the native report.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct MetricEntry {
    /// Consumer-facing stats shape.
    #[serde(rename = "type")]
    pub metric_type: &'static str,
    /// Display unit.
    pub unit: String,
    /// Console group.
    pub group: &'static str,
    /// Plot/SLO direction.
    pub higher_is_better: bool,
    /// Deterministically ordered labeled series.
    pub series: Vec<MetricSeries>,
}

/// Typed run identity shared by report consumers.
#[derive(Debug, Clone, Default, PartialEq, Eq, DeriveSerialize)]
pub struct ReportRunInfo {
    /// Execution mode, such as `online` or `graph`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Requested model name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// `runtime.workers` as authored, before any runtime reduction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_workers: Option<usize>,
    /// Worker count actually executed, after any runtime reduction below
    /// `requested_workers`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executed_workers: Option<usize>,
    /// Reasons `executed_workers` fell below `requested_workers`, in the order
    /// each reduction applied (`corpus_size`, `adaptive_scale`,
    /// `dynamic_rate_single_issuer`, `virtual_clock`). Empty when the executed
    /// count matches the request.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub worker_reduction_reasons: Vec<String>,
}

/// Invalid typed common or pair-specific report metadata.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ReportMetadataError {
    message: String,
}

impl ReportMetadataError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// One statically linked extension identity in the executing distribution.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportExtensionIdentity {
    /// Stable package-level extension name.
    pub name: String,
    /// Exact package version when the extension exposes one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

impl ReportExtensionIdentity {
    /// Validate a linked extension identity.
    pub fn new(
        name: impl Into<String>,
        version: Option<String>,
    ) -> Result<Self, ReportMetadataError> {
        let name = name.into();
        validate_nonempty_trimmed(&name, "extension name")?;
        if let Some(version) = &version {
            validate_nonempty_trimmed(version, "extension version")?;
        }
        Ok(Self { name, version })
    }
}

/// Run-local endpoint profile identity resolved by the coordinator registry.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportEndpointProfileIdentity {
    /// Authored profile name referenced by workloads.
    pub profile_id: String,
    /// Canonical endpoint factory ID selected after alias resolution.
    pub endpoint_id: String,
}

impl ReportEndpointProfileIdentity {
    /// Validate a profile and canonical endpoint identity.
    pub fn new(
        profile_id: impl Into<String>,
        endpoint_id: impl Into<String>,
    ) -> Result<Self, ReportMetadataError> {
        let profile_id = profile_id.into();
        let endpoint_id = endpoint_id.into();
        validate_nonempty_trimmed(&profile_id, "endpoint profile ID")?;
        validate_component_id(&endpoint_id, "endpoint factory ID")?;
        Ok(Self {
            profile_id,
            endpoint_id,
        })
    }
}

/// What a recorded root seed can reproduce without additional prepared inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, DeriveSerialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportSeedReplayScope {
    /// Seed-bound choices start before fresh dataset materialization.
    FreshMaterialization,
    /// Frozen dataset content requires the original integrity-checked archive;
    /// its recorded seed is provenance, not a seed-only replay guarantee.
    PreparedInputArchive,
}

/// Coordinator-owned identity stamped exactly once before native-v2 commit.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportRunMetadata {
    /// BLAKE3 identity of the exact runner executable that performed the run.
    pub distribution_id: String,
    /// Canonical selected transport factory ID.
    pub transport: String,
    /// Canonical selected workload factory ID.
    pub workload: String,
    /// Statically linked extensions in deterministic identity order.
    pub extensions: Vec<ReportExtensionIdentity>,
    /// Endpoint profiles in authored order after canonical alias resolution.
    pub endpoint_profiles: Vec<ReportEndpointProfileIdentity>,
    /// Effective execution root, resolved before fresh materialization.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u64>,
    /// Honest seed replay boundary for fresh versus archived prepared inputs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub random_seed_replay_scope: Option<ReportSeedReplayScope>,
}

impl ReportRunMetadata {
    /// Build the complete coordinator-owned common run metadata block.
    pub fn new(
        distribution_id: impl Into<String>,
        transport: impl Into<String>,
        workload: impl Into<String>,
        extensions: Vec<ReportExtensionIdentity>,
        endpoint_profiles: Vec<ReportEndpointProfileIdentity>,
    ) -> Result<Self, ReportMetadataError> {
        let distribution_id = distribution_id.into();
        validate_distribution_id(&distribution_id)?;
        let (transport, workload, extensions, endpoint_profiles) =
            Self::validate_components(transport, workload, extensions, endpoint_profiles)?;

        Ok(Self {
            distribution_id,
            transport,
            workload,
            extensions,
            endpoint_profiles,
            random_seed: None,
            random_seed_replay_scope: None,
        })
    }

    /// Validate every component except the distribution identity, returning the
    /// normalized values.
    ///
    /// Static validation uses this so it never has to resolve the executable
    /// identity: the identity is validated where it is actually stamped
    /// ([`Self::new`]) and, for injected values, at composition time.
    pub fn validate_components(
        transport: impl Into<String>,
        workload: impl Into<String>,
        mut extensions: Vec<ReportExtensionIdentity>,
        endpoint_profiles: Vec<ReportEndpointProfileIdentity>,
    ) -> Result<
        (
            String,
            String,
            Vec<ReportExtensionIdentity>,
            Vec<ReportEndpointProfileIdentity>,
        ),
        ReportMetadataError,
    > {
        let transport = transport.into();
        validate_component_id(&transport, "transport ID")?;
        let workload = workload.into();
        validate_component_id(&workload, "workload ID")?;

        extensions
            .sort_by(|left, right| (&left.name, &left.version).cmp(&(&right.name, &right.version)));
        for adjacent in extensions.windows(2) {
            if adjacent[0].name == adjacent[1].name {
                return Err(ReportMetadataError::new(format!(
                    "duplicate linked extension {:?}",
                    adjacent[0].name
                )));
            }
        }
        let mut profile_ids = std::collections::BTreeSet::new();
        for profile in &endpoint_profiles {
            if !profile_ids.insert(profile.profile_id.as_str()) {
                return Err(ReportMetadataError::new(format!(
                    "duplicate endpoint profile ID {:?}",
                    profile.profile_id
                )));
            }
        }

        Ok((transport, workload, extensions, endpoint_profiles))
    }
}

/// Static and terminal graph facts shared by online and offline pairs.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportGraphRunInfo {
    /// Direct authored-input adapter selected before generic dataset loading.
    pub input_format: String,
    /// Complete root traces retained after direct lowering.
    pub root_count: usize,
    /// Total static nodes across all retained root-expanded plans.
    pub node_count: usize,
    /// Prepared per-phase placement width (sum across distributed groups).
    /// Eager phase rosters must agree within a group; this is neither their sum
    /// nor observed productive OS threads. Inline placement has width one.
    pub worker_count: usize,
    /// Ordered authored phases, including prepared phases that never start.
    pub phase_count: usize,
    /// Whether the graph plans its root traces on demand instead of lowering
    /// them up front.
    ///
    /// A duration-bounded `generated_agent` stream has no finite tree count, so
    /// it retains no root traces and reports `root_count` and `node_count` as
    /// zero. Those zeroes describe the retained lowering, not the plan the run
    /// produces: the trees it will plan are not known before it finishes.
    #[serde(skip_serializing_if = "is_false")]
    pub planned_on_demand: bool,
    /// Terminal workload counts when the pair exposes them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<ReportGraphOutcomeInfo>,
    /// Planned sessions whose first profiling request was sent, summed across
    /// worker groups. Present only for the `generated_agent` source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sessions_started: Option<u64>,
}

/// Omit the field entirely when it is false, so an eager graph's serialized
/// facts are unchanged by the plan-on-demand marker.
fn is_false(value: &bool) -> bool {
    !*value
}

impl ReportGraphRunInfo {
    /// Validate static graph lowering and placement facts.
    pub fn new(
        input_format: impl Into<String>,
        root_count: usize,
        node_count: usize,
        worker_count: usize,
        phase_count: usize,
    ) -> Result<Self, ReportMetadataError> {
        let input_format = input_format.into();
        validate_component_id(&input_format, "graph input format")?;
        if root_count == 0 {
            return Err(ReportMetadataError::new(
                "graph root_count must be positive",
            ));
        }
        if node_count < root_count {
            return Err(ReportMetadataError::new(
                "graph node_count cannot be smaller than root_count",
            ));
        }
        if worker_count == 0 {
            return Err(ReportMetadataError::new(
                "graph worker_count must be positive",
            ));
        }
        if phase_count == 0 {
            return Err(ReportMetadataError::new(
                "graph phase_count must be positive",
            ));
        }
        Ok(Self {
            input_format,
            root_count,
            node_count,
            worker_count,
            phase_count,
            planned_on_demand: false,
            outcome: None,
            sessions_started: None,
        })
    }

    /// Validate the facts of a graph whose root traces are planned on demand.
    ///
    /// Such a graph lowers nothing up front, so it retains no root traces and
    /// both retained counts are zero. That is why this constructor takes no
    /// counts: there is no positive number to report, and inventing one would
    /// claim a lowering the run never performed.
    pub fn planned_on_demand(
        input_format: impl Into<String>,
        worker_count: usize,
        phase_count: usize,
    ) -> Result<Self, ReportMetadataError> {
        let input_format = input_format.into();
        validate_component_id(&input_format, "graph input format")?;
        if worker_count == 0 {
            return Err(ReportMetadataError::new(
                "graph worker_count must be positive",
            ));
        }
        if phase_count == 0 {
            return Err(ReportMetadataError::new(
                "graph phase_count must be positive",
            ));
        }
        Ok(Self {
            input_format,
            root_count: 0,
            node_count: 0,
            worker_count,
            phase_count,
            planned_on_demand: true,
            outcome: None,
            sessions_started: None,
        })
    }

    /// Attach terminal trace counts supplied by the graph workload.
    pub fn with_outcome(
        mut self,
        outcome: ReportGraphOutcomeInfo,
    ) -> Result<Self, ReportMetadataError> {
        outcome.validate()?;
        self.outcome = Some(outcome);
        Ok(self)
    }
}

/// Terminal trace accounting from one graph workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, DeriveSerialize)]
pub struct ReportGraphOutcomeInfo {
    /// Root traces that acquired whole-trace admission.
    pub admitted: u64,
    /// Root traces that drained successfully.
    pub completed: u64,
    /// Root traces aborted by a node or runtime failure.
    pub failed: u64,
}

impl ReportGraphOutcomeInfo {
    /// Construct terminal graph counts.
    pub fn new(admitted: u64, completed: u64, failed: u64) -> Self {
        Self {
            admitted,
            completed,
            failed,
        }
    }

    fn validate(&self) -> Result<(), ReportMetadataError> {
        let terminal = self
            .completed
            .checked_add(self.failed)
            .ok_or_else(|| ReportMetadataError::new("graph terminal trace count overflowed u64"))?;
        if terminal > self.admitted {
            return Err(ReportMetadataError::new(
                "graph completed + failed traces cannot exceed admitted traces",
            ));
        }
        Ok(())
    }
}

/// Oracle `BranchStats`: DAG branch
/// orchestration counters exported as `branch_stats` on the summary JSON.
/// Present on DAG-shaped and AgentX agentic runs; absent elsewhere. Field
/// order and names match the oracle's `BranchStatsDict` exactly. AgentX snapshots
/// its phase-local event ledger, including real gate and suspension events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, DeriveSerialize, DeriveDeserialize)]
pub struct BranchStats {
    /// DAG child sessions successfully dispatched.
    pub children_spawned: u64,
    /// DAG child sessions that reached their leaf turn and joined back.
    pub children_completed: u64,
    /// DAG child sessions that terminated with an error.
    pub children_errored: u64,
    /// DAG child sessions whose continuation was blocked by a stop condition.
    pub children_truncated: u64,
    /// SPAWN children whose turn-0 dispatch was delayed past the branch start.
    pub children_delayed: u64,
    /// Parent sessions that paused to await an outstanding branch join.
    pub parents_suspended: u64,
    /// Parent sessions that resumed with a join turn after children completed.
    pub parents_resumed: u64,
    /// Parent sessions aborted because a child errored under DAG fail-fast.
    pub parents_failed_due_to_child_error: u64,
    /// Joins released without firing because a stop condition ended the run.
    pub joins_suppressed: u64,
    /// Drained joins blocked by missing registrations from past turns.
    #[serde(default)]
    pub joins_abandoned: u64,
    /// Request-free orchestrator graph instances admitted at turn zero.
    pub graphs_admitted: u64,
    /// Request-free orchestrator graph instances that reached their END gate.
    pub graphs_completed_to_end: u64,
}

/// Why an optional whole-topology graph fact block could not be established.
#[derive(Debug, Clone, Copy, PartialEq, Eq, DeriveSerialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphFactsOmissionReason {
    /// An excused group did not return an authenticated prepared-width fact.
    PreparedWorkerAllocationUnavailable,
}

/// Persisted qualification for an already-failed partial graph report.
/// It carries no worker-supplied diagnostic text or surviving-group sum.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportGraphFactsOmission {
    reason: GraphFactsOmissionReason,
    missing_worker_group_ids: Vec<u32>,
    disclosure: String,
}

impl ReportGraphFactsOmission {
    /// Validate missing owners against the admitted contiguous group roster.
    /// The caller separately proves they were legitimately excused on a failed run.
    pub fn new(
        mut missing_worker_group_ids: Vec<u32>,
        expected_groups: u32,
    ) -> Result<Self, ReportMetadataError> {
        missing_worker_group_ids.sort_unstable();
        missing_worker_group_ids.dedup();
        if missing_worker_group_ids.is_empty()
            || missing_worker_group_ids
                .iter()
                .any(|id| *id >= expected_groups)
        {
            return Err(ReportMetadataError::new(
                "graph facts omission requires nonempty in-range missing worker groups",
            ));
        }
        let disclosure = format!(
            "Graph run facts omitted: whole-topology prepared worker allocation is unavailable because worker group(s) {missing_worker_group_ids:?} did not report allocation facts; no surviving-group sum is reported."
        );
        Ok(Self {
            reason: GraphFactsOmissionReason::PreparedWorkerAllocationUnavailable,
            missing_worker_group_ids,
            disclosure,
        })
    }

    /// Fixed credential-free completeness qualification.
    pub fn disclosure(&self) -> &str {
        &self.disclosure
    }

    /// Sorted unique missing owners.
    pub fn missing_worker_group_ids(&self) -> &[u32] {
        &self.missing_worker_group_ids
    }
}

/// Optional typed facts returned by one backend/workload pair.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportPairRunFacts {
    /// Graph lowering, placement, and terminal counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph: Option<ReportGraphRunInfo>,
    /// Explicit unknown allocation on an already-failed partial graph report.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_facts_omission: Option<ReportGraphFactsOmission>,
}

impl ReportPairRunFacts {
    /// Construct an empty pair-fact set for ordinary scheduled/accuracy runs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach graph facts.
    pub fn with_graph(mut self, graph: ReportGraphRunInfo) -> Self {
        self.graph = Some(graph);
        self
    }
}

/// Serialized native-v2 run block.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportRun {
    /// Workload-facing run identity retained by existing report producers.
    #[serde(flatten)]
    pub info: ReportRunInfo,
    /// Coordinator-owned exact executable and registry identity.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    run_metadata: Option<ReportRunMetadata>,
    /// Pair-owned typed mode facts.
    #[serde(flatten)]
    facts: ReportPairRunFacts,
}

impl ReportRun {
    /// Construct an unfinalized run block for pair adapters.
    pub fn unfinalized(info: ReportRunInfo) -> Self {
        Self {
            info,
            run_metadata: None,
            facts: ReportPairRunFacts::default(),
        }
    }

    /// Whether the coordinator has stamped exact protocol-v2 run metadata.
    pub fn is_finalized(&self) -> bool {
        self.run_metadata.is_some()
    }

    /// Borrow coordinator-owned common run metadata after finalization.
    pub fn run_metadata(&self) -> Option<&ReportRunMetadata> {
        self.run_metadata.as_ref()
    }

    /// Borrow pair-owned typed run facts.
    pub fn facts(&self) -> &ReportPairRunFacts {
        &self.facts
    }

    /// Stamp coordinator-owned metadata and pair facts exactly once.
    pub fn finalize(
        &mut self,
        run_metadata: ReportRunMetadata,
        facts: ReportPairRunFacts,
    ) -> Result<(), ReportMetadataError> {
        if self.run_metadata.is_some() {
            return Err(ReportMetadataError::new(
                "native report run metadata is already finalized",
            ));
        }
        if facts.graph.is_some() && facts.graph_facts_omission.is_some() {
            return Err(ReportMetadataError::new(
                "graph facts and graph facts omission are mutually exclusive",
            ));
        }
        self.run_metadata = Some(run_metadata);
        self.facts = facts;
        Ok(())
    }
}

impl Deref for ReportRun {
    type Target = ReportRunInfo;

    fn deref(&self) -> &Self::Target {
        &self.info
    }
}

/// Run-level summary metadata outside the metric namespace.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportSummary {
    /// First request timestamp in nanoseconds on the run timeline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_time: Option<i64>,
    /// Last response timestamp in nanoseconds on the run timeline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_time: Option<i64>,
    /// Observation duration in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    /// Whether the run was canceled.
    pub was_cancelled: bool,
    /// Whether request admission ever paused at the report-tail byte budget.
    /// Throughput on such a run is conditioned on recorder progress. Omitted
    /// when no pause occurred, preserving sub-budget artifacts byte-for-byte.
    #[serde(skip_serializing_if = "is_false")]
    pub request_report_tail_throttled: bool,
    /// Configured endpoints in stable order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub endpoints_configured: Vec<String>,
    /// Endpoints that returned successful requests.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub endpoints_successful: Vec<String>,
    /// Phase-bounded inference-server Prometheus metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_metrics: Option<ReportServerMetricsMetadata>,
    /// Server-metrics collection failures, independent of inference request
    /// errors. Runtime-only: the genai_perf v1 summary renders it as
    /// `server_metrics_error_summary`, and the native-v2 report's serialized
    /// contract is unchanged. Empty when collection reported no failure —
    /// including a run that never configured server metrics.
    #[serde(skip)]
    pub server_metrics_error_summary: Vec<ReportError>,
    /// Availability and bounded failures for explicitly configured GPU telemetry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_telemetry: Option<ReportGpuTelemetryStatus>,
    /// Measured GPU telemetry phase-start callback projected onto UTC.
    /// Runtime-only: not part of the native report or positional status wire.
    #[serde(skip)]
    pub gpu_telemetry_start_utc_ns: Option<i64>,
    /// Measured GPU telemetry phase-end callback projected onto UTC.
    /// Runtime-only: not part of the native report or positional status wire.
    #[serde(skip)]
    pub gpu_telemetry_end_utc_ns: Option<i64>,
    /// UTC epoch nanoseconds of this run timeline's origin (`t = 0`), projected
    /// once through the run's `crate::clock::UtcMonotonicAnchor`. A run-timeline
    /// value `t` is the wall-clock instant `run_origin_utc_ns + t`. `None` when the
    /// run has no wall clock (virtual time). A merged distributed report has no
    /// single local origin; its origin is the earliest worker group's UTC-dated
    /// start, with `start_time = 0`. Runtime-only: exporters use it to date
    /// `start_time` / `end_time`; the native-v2 report keeps its monotonic contract.
    #[serde(skip)]
    pub run_origin_utc_ns: Option<i64>,
    /// Human-readable cause when the run degraded before finishing (for example
    /// a distributed worker group was evicted by the credit issuer's liveness
    /// sweep, so its records are absent from the merged report), else `None`.
    /// Runtime-only: the genai_perf v1 export renders it as `is_complete: false`
    /// plus `incomplete_reason`; the native-v2 report's serialized contract is
    /// unchanged.
    #[serde(skip)]
    pub incomplete_reason: Option<String>,
    /// Runtime-only: the run admitted zero traces by design — a replay resume
    /// whose checkpoint already verified every recorded trial. This is a
    /// complete no-op, not a zero-success failure.
    #[serde(skip)]
    pub admitted_zero_traces: bool,
    /// Runtime-only: the `--plan-fidelity-gate` verdict of a single-process
    /// `generated_agent` run, `None` when the gate is off or the plan held.
    /// The coordinator turns it into the run's `plan_fidelity_gate_failed`
    /// outcome failure (exit 1). It is not an incompleteness cause: the run's
    /// results are complete.
    #[serde(skip)]
    pub plan_fidelity_violation: Option<String>,
    /// Conversation sessions ended early because a turn was truncated by the
    /// output-token cap. The oracle's `ProfileResults` contract counts a
    /// conversation replayed to fill `--request-count` once per replay.
    ///
    /// Produced by the scheduled-execution paths
    /// (`truncation_early_end_counts`),
    /// which sum the run's profiling phases and publish the pair only when the
    /// dataset resolves `end_conversation_on_truncation` on. Controller-routed
    /// distributed runs use the credit issuer's profiling counters under the
    /// same option gate. For a local scheduled run `None` therefore means "the
    /// option is off" — the oracle omits the field rather than emitting `0` —
    /// and the console truncation notice renders only when a report supplies a
    /// non-zero count.
    ///
    /// Absence is *kind-gated* elsewhere and does not imply the option was off:
    /// graph runs (the option is rejected for DAG datasets), request-replay runs
    /// (captured bytes; the option resolves off for every non-scheduled plan),
    /// and independent distributed runs leave both `None` because
    /// their autonomous phase aggregates do not carry the controller's counters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversations_ended_on_truncation: Option<u64>,
    /// Turns never sent because their conversation ended early on a truncated
    /// turn; the oracle excludes turns the run's stop condition would not have
    /// sent anyway. Set and omitted under the same conditions as
    /// [`Self::conversations_ended_on_truncation`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns_skipped_on_truncation: Option<u64>,
}

/// The oracle's incomplete reason for a cancelled run with no deeper recorded
/// cause (`_process_results`).
pub const CANCELLED_INCOMPLETE_REASON: &str = "Run cancelled before all records were processed.";

impl ReportSummary {
    /// Apply the exact secret inventory to every endpoint URL the summary
    /// persists: the top-level endpoint lists, server-metrics metadata
    /// (`endpoint_info` keys included), and GPU telemetry source identifiers.
    /// Lists are deduplicated after redaction, since endpoints differing only
    /// by a secret span become indistinguishable.
    pub fn redact_secret_values(&mut self, secrets: &crate::model::exchange::redact::SecretValues) {
        if secrets.is_empty() {
            return;
        }
        redact_endpoint_list(&mut self.endpoints_configured, secrets);
        redact_endpoint_list(&mut self.endpoints_successful, secrets);
        if let Some(server_metrics) = self.server_metrics.as_mut() {
            server_metrics.redact_secret_values(secrets);
        }
        if let Some(gpu_telemetry) = self.gpu_telemetry.as_mut() {
            gpu_telemetry.redact_secret_values(secrets);
        }
    }

    /// Why these results are incomplete, `None` for a complete run.
    ///
    /// A recorded degradation cause (for example a distributed worker-group
    /// eviction) outranks the cancellation wording, the oracle's precedence:
    /// cancellation fills the reason only when nothing deeper was recorded.
    /// Every surface that reports completeness reads this one derivation.
    #[must_use]
    pub fn effective_incomplete_reason(&self) -> Option<&str> {
        self.incomplete_reason
            .as_deref()
            .or_else(|| self.was_cancelled.then_some(CANCELLED_INCOMPLETE_REASON))
    }
}

fn default_gpu_telemetry_failure_count() -> usize {
    1
}

/// One credential-free GPU source failure with bounded diagnostic detail.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, DeriveSerialize, DeriveDeserialize)]
pub struct ReportGpuTelemetryFailure {
    /// Redacted, length-bounded source identifier.
    pub endpoint: String,
    /// Collector lifecycle stage at which the source failed.
    pub stage: String,
    /// Safely redacted detail, or a stable reason code when the raw text is
    /// malformed, unclassifiable, or disallowed by the source boundary.
    pub reason: String,
    /// Retained occurrences of this identical failure (the oracle's
    /// `ErrorDetailsCount`). Its positional-wire slot follows `reason`;
    /// older payloads default to one occurrence.
    #[serde(default = "default_gpu_telemetry_failure_count")]
    pub count: usize,
    /// Earliest phase instance in which this failure class was observed, when
    /// known. Whole-run collection leaves it absent. LAST on the positional wire.
    #[serde(default)]
    pub phase_index: Option<usize>,
}

impl ReportGpuTelemetryFailure {
    /// One occurrence of a failure not attributed to a phase.
    pub fn once(
        endpoint: impl Into<String>,
        stage: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            stage: stage.into(),
            reason: reason.into(),
            count: 1,
            phase_index: None,
        }
    }

    fn absorb(&mut self, other: &Self) {
        self.count = self.count.saturating_add(other.count);
        self.phase_index = match (self.phase_index, other.phase_index) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
}

/// GPU telemetry availability, absent when telemetry was not configured.
///
/// Wire discipline: this struct rides the positional MessagePack
/// partition codec via `GpuTelemetryWireState`. The original five fields keep
/// their positions, and the implicit-default metadata is appended with defaults
/// so older arrays can end after `failures` or `reason`. Positional encoding
/// emits every slot: skipping one would shift every later value into the wrong
/// slot, while an explicitly encoded `None` or empty vector preserves the
/// layout. Human-readable JSON retains its omit-empty representation. Keep
/// later binary additions at the end with `#[serde(default)]`.
#[derive(Debug, Clone, Default, PartialEq, Eq, DeriveDeserialize)]
pub struct ReportGpuTelemetryStatus {
    /// Whether any configured source completed the profiling boundary pair.
    pub enabled: bool,
    /// Credential-free source identifiers owned by this worker group.
    pub endpoints_configured: Vec<String>,
    /// Sources with complete profiling boundary pairs.
    pub endpoints_reachable: Vec<String>,
    /// Source lifecycle failure groups in lexicographic `(endpoint, stage,
    /// reason)` order, followed by an optional aggregate overflow marker.
    /// Occurrence counts are retained, with at most 127 source groups plus the
    /// marker.
    pub failures: Vec<ReportGpuTelemetryFailure>,
    /// Why no source produced a complete boundary pair, when disabled. Its
    /// original position precedes the appended implicit-default metadata.
    #[serde(default)]
    pub reason: Option<String>,
    /// Retained configured implicit default DCGM occurrences in source order.
    /// This is occurrence metadata, not a URL-text classification: authored
    /// occurrences of the same URL are excluded. Older payloads without it use
    /// the textual fallback.
    #[serde(default)]
    pub implicit_dcgm_endpoints: Vec<String>,
    /// Implicit default occurrences that failed configuration. This separates
    /// an implicit miss from an authored reachable occurrence of the same URL.
    #[serde(default)]
    pub implicit_dcgm_unreachable: Vec<String>,
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for ReportGpuTelemetryStatus {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let human = serializer.is_human_readable();
        let omitted = usize::from(self.reason.is_none())
            + usize::from(self.implicit_dcgm_endpoints.is_empty())
            + usize::from(self.implicit_dcgm_unreachable.is_empty());
        let mut state = serializer.serialize_struct(
            "ReportGpuTelemetryStatus",
            if human { 7 - omitted } else { 7 },
        )?;
        state.serialize_field("enabled", &self.enabled)?;
        state.serialize_field("endpoints_configured", &self.endpoints_configured)?;
        state.serialize_field("endpoints_reachable", &self.endpoints_reachable)?;
        state.serialize_field("failures", &self.failures)?;
        if human {
            if !self.implicit_dcgm_endpoints.is_empty() {
                state.serialize_field("implicit_dcgm_endpoints", &self.implicit_dcgm_endpoints)?;
            }
            if !self.implicit_dcgm_unreachable.is_empty() {
                state.serialize_field(
                    "implicit_dcgm_unreachable",
                    &self.implicit_dcgm_unreachable,
                )?;
            }
            if self.reason.is_some() {
                state.serialize_field("reason", &self.reason)?;
            }
        } else {
            state.serialize_field("reason", &self.reason)?;
            state.serialize_field("implicit_dcgm_endpoints", &self.implicit_dcgm_endpoints)?;
            state.serialize_field("implicit_dcgm_unreachable", &self.implicit_dcgm_unreachable)?;
        }
        state.end()
    }
}

fn sort_and_dedup_local_endpoints(endpoints: &mut Vec<String>) {
    endpoints.sort();
    endpoints.dedup_by(|left, right| {
        left == right && matches!(left.as_str(), "pynvml://localhost" | "amdsmi://localhost")
    });
}

fn merge_gpu_telemetry_failures(failures: &mut Vec<ReportGpuTelemetryFailure>) {
    const OVERFLOW_ENDPOINT: &str = "<telemetry>";
    const OVERFLOW_STAGE: &str = "aggregate";
    const OVERFLOW_REASON: &str = "additional failure groups omitted";

    let mut overflow = ReportGpuTelemetryFailure {
        count: 0,
        ..ReportGpuTelemetryFailure::once(OVERFLOW_ENDPOINT, OVERFLOW_STAGE, OVERFLOW_REASON)
    };
    failures.retain(|failure| {
        if failure.endpoint == OVERFLOW_ENDPOINT
            && failure.stage == OVERFLOW_STAGE
            && failure.reason == OVERFLOW_REASON
        {
            overflow.absorb(failure);
            false
        } else {
            true
        }
    });
    failures.sort_by(|left, right| {
        (&left.endpoint, &left.stage, &left.reason).cmp(&(
            &right.endpoint,
            &right.stage,
            &right.reason,
        ))
    });
    failures.dedup_by(|next, previous| {
        if next.endpoint == previous.endpoint
            && next.stage == previous.stage
            && next.reason == previous.reason
        {
            previous.absorb(next);
            true
        } else {
            false
        }
    });
    if failures.len() > 127 {
        for omitted in failures.split_off(127) {
            overflow.absorb(&omitted);
        }
    }
    if overflow.count > 0 {
        failures.push(overflow);
    }
}

impl ReportGpuTelemetryStatus {
    /// Record one failure occurrence without discarding repeated cadence errors.
    pub fn record_failure(&mut self, failure: ReportGpuTelemetryFailure) {
        self.failures.push(failure);
        merge_gpu_telemetry_failures(&mut self.failures);
    }

    /// Union worker-group availability without making partition arrival order observable.
    pub fn merge(&mut self, other: &Self) {
        self.endpoints_configured
            .extend(other.endpoints_configured.iter().cloned());
        sort_and_dedup_local_endpoints(&mut self.endpoints_configured);
        self.endpoints_reachable
            .extend(other.endpoints_reachable.iter().cloned());
        sort_and_dedup_local_endpoints(&mut self.endpoints_reachable);
        self.failures.extend(other.failures.iter().cloned());
        merge_gpu_telemetry_failures(&mut self.failures);
        self.implicit_dcgm_endpoints
            .extend(other.implicit_dcgm_endpoints.iter().cloned());
        self.implicit_dcgm_endpoints.sort();
        self.implicit_dcgm_unreachable
            .extend(other.implicit_dcgm_unreachable.iter().cloned());
        self.implicit_dcgm_unreachable.sort();
        self.enabled = !self.endpoints_reachable.is_empty();
        self.reason = (!self.enabled).then(|| "no telemetry sources reachable".to_string());
    }
}

/// Apply the exact secret inventory to a list of endpoint URLs, then drop
/// entries that became identical. Two endpoints that differ only by a secret
/// span redact to the same text; the persisted list names that endpoint once.
fn redact_endpoint_list(
    endpoints: &mut Vec<String>,
    secrets: &crate::model::exchange::redact::SecretValues,
) {
    let mut seen = std::collections::BTreeSet::new();
    let redacted = std::mem::take(endpoints)
        .into_iter()
        .map(|url| secrets.redact_url(&url))
        .filter(|url| seen.insert(url.clone()))
        .collect();
    *endpoints = redacted;
}

/// Apply the exact secret inventory to GPU source identifiers and drop entries
/// that only became equal through redaction. Repeats of the same original
/// value are kept: [`ReportGpuTelemetryStatus::merge`] preserves those
/// deliberately, so only distinct sources that now read the same collapse.
fn redact_collapsed_endpoints(
    endpoints: &mut Vec<String>,
    secrets: &crate::model::exchange::redact::SecretValues,
) {
    let mut first_original = BTreeMap::new();
    let redacted = std::mem::take(endpoints)
        .into_iter()
        .filter_map(|url| {
            let redacted = secrets.redact_url(&url);
            let first = first_original
                .entry(redacted.clone())
                .or_insert_with(|| url.clone());
            (*first == url).then_some(redacted)
        })
        .collect();
    *endpoints = redacted;
}

/// Apply the exact secret inventory to GPU failure endpoints and regroup the
/// failures, so groups that collapse to the same redacted endpoint keep their
/// combined occurrence count instead of appearing twice.
pub fn redact_gpu_telemetry_failures(
    failures: &mut Vec<ReportGpuTelemetryFailure>,
    secrets: &crate::model::exchange::redact::SecretValues,
) {
    if secrets.is_empty() {
        return;
    }
    for failure in failures.iter_mut() {
        failure.endpoint = secrets.redact_url(&failure.endpoint);
    }
    merge_gpu_telemetry_failures(failures);
}

impl ReportGpuTelemetryStatus {
    /// Apply the exact secret inventory to every source identifier this status
    /// persists. Ordering invariants of [`Self::merge`] are re-established.
    pub fn redact_secret_values(&mut self, secrets: &crate::model::exchange::redact::SecretValues) {
        if secrets.is_empty() {
            return;
        }
        for list in [
            &mut self.endpoints_configured,
            &mut self.endpoints_reachable,
            &mut self.implicit_dcgm_endpoints,
            &mut self.implicit_dcgm_unreachable,
        ] {
            redact_collapsed_endpoints(list, secrets);
        }
        sort_and_dedup_local_endpoints(&mut self.endpoints_configured);
        sort_and_dedup_local_endpoints(&mut self.endpoints_reachable);
        self.implicit_dcgm_endpoints.sort();
        self.implicit_dcgm_unreachable.sort();
        redact_gpu_telemetry_failures(&mut self.failures, secrets);
    }
}

/// Inclusive native phase window used to aggregate server telemetry.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportServerMetricsPhaseRange {
    /// Start-boundary snapshot timestamp.
    pub start_ns: i64,
    /// End-boundary snapshot timestamp.
    pub end_ns: i64,
}

/// Fetch/update metadata for one server-metrics endpoint.
///
/// Deserialization is strict so a rendered phase document's `info` object can
/// be recognized and merged when two endpoints collapse under redaction.
#[derive(Debug, Clone, PartialEq, DeriveSerialize, DeriveDeserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportServerMetricsEndpointInfo {
    /// Successful fetch count including duplicate bodies.
    pub total_fetches: usize,
    /// First successful fetch timestamp.
    pub first_fetch_ns: i64,
    /// Last successful fetch timestamp.
    pub last_fetch_ns: i64,
    /// Mean successful HTTP latency in milliseconds.
    pub avg_fetch_latency_ms: f64,
    /// Changed-body count.
    pub unique_updates: usize,
    /// First changed-body timestamp, or zero when absent.
    pub first_update_ns: i64,
    /// Last changed-body timestamp, or zero when absent.
    pub last_update_ns: i64,
    /// Changed-body time span in seconds.
    pub duration_seconds: f64,
    /// Mean changed-body interval in milliseconds.
    pub avg_update_interval_ms: f64,
    /// Median changed-body interval in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_update_interval_ms: Option<f64>,
}

/// Metadata needed to render server-metrics artifacts.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportServerMetricsMetadata {
    /// Configured normalized endpoint URLs in stable order.
    pub endpoints_configured: Vec<String>,
    /// Endpoints contributing a complete profiling boundary pair.
    pub endpoints_successful: Vec<String>,
    /// Prometheus HELP text keyed by metric family name.
    pub descriptions: BTreeMap<String, String>,
    /// Original Prometheus semantic type keyed by metric family name.
    pub metric_types: BTreeMap<String, String>,
    /// Collection statistics keyed by credential-free endpoint URL.
    pub endpoint_info: BTreeMap<String, ReportServerMetricsEndpointInfo>,
    /// Profiling aggregation boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profiling: Option<ReportServerMetricsPhaseRange>,
    /// Warmup aggregation boundary when a warmup phase ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup: Option<ReportServerMetricsPhaseRange>,
}

impl ReportServerMetricsEndpointInfo {
    /// Fold another endpoint's statistics into this one when both persist
    /// under the same redacted URL. Counts add and bounds widen. The update
    /// interval mean is derived from the merged span and update count, the
    /// same definition a single endpoint uses, so it stays consistent with
    /// `duration_seconds`. The fetch latency mean is weighted by fetch count:
    /// the latency sample count is not carried here, and a sample is recorded
    /// per successful fetch. The median cannot be recombined from two medians
    /// and is dropped.
    pub(crate) fn absorb(&mut self, other: &Self) {
        fn weighted(left: f64, left_n: usize, right: f64, right_n: usize) -> f64 {
            let total = left_n + right_n;
            if total == 0 {
                left
            } else {
                (left * left_n as f64 + right * right_n as f64) / total as f64
            }
        }
        self.avg_fetch_latency_ms = weighted(
            self.avg_fetch_latency_ms,
            self.total_fetches,
            other.avg_fetch_latency_ms,
            other.total_fetches,
        );
        self.total_fetches = self.total_fetches.saturating_add(other.total_fetches);
        self.first_fetch_ns = self.first_fetch_ns.min(other.first_fetch_ns);
        self.last_fetch_ns = self.last_fetch_ns.max(other.last_fetch_ns);
        self.unique_updates = self.unique_updates.saturating_add(other.unique_updates);
        // Zero marks an absent changed-body timestamp.
        self.first_update_ns = match (self.first_update_ns, other.first_update_ns) {
            (0, value) | (value, 0) => value,
            (left, right) => left.min(right),
        };
        self.last_update_ns = self.last_update_ns.max(other.last_update_ns);
        self.duration_seconds = if self.first_update_ns == 0 {
            0.0
        } else {
            self.last_update_ns.saturating_sub(self.first_update_ns) as f64 / 1e9
        };
        self.avg_update_interval_ms = if self.unique_updates > 1 {
            self.duration_seconds * 1_000.0 / (self.unique_updates - 1) as f64
        } else {
            0.0
        };
        self.median_update_interval_ms = None;
    }
}

impl ReportServerMetricsMetadata {
    /// Apply the exact secret inventory to every endpoint URL this metadata
    /// persists, `endpoint_info` keys included, so the keys stay string-equal
    /// to the redacted series `endpoint_url` values. Endpoints that differ
    /// only by a secret span collapse into one entry.
    pub fn redact_secret_values(&mut self, secrets: &crate::model::exchange::redact::SecretValues) {
        if secrets.is_empty() {
            return;
        }
        redact_endpoint_list(&mut self.endpoints_configured, secrets);
        redact_endpoint_list(&mut self.endpoints_successful, secrets);
        let mut endpoint_info = BTreeMap::new();
        for (url, info) in std::mem::take(&mut self.endpoint_info) {
            match endpoint_info.entry(secrets.redact_url(&url)) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(info);
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    slot.get_mut().absorb(&info);
                }
            }
        }
        self.endpoint_info = endpoint_info;
    }
}

/// A typed report-owned projection condition for one grouped-error
/// subpopulation.
///
/// Parser conditions carry their parser-owned custody
/// ([`crate::model::exchange::measure::error::ResponseErrorObservation`], which stays
/// local on `ErrorDetails::response_observation`). The no-content condition is
/// the record producer's typed observation. Terminal cancellation alone does
/// not establish a different reference exception origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorProjectionCondition {
    /// A parser-observed response condition.
    Parser(crate::model::exchange::measure::error::ResponseErrorObservation),
    /// A 2xx response arrived but produced no parsed content response.
    NoParsedContentResponses,
}

/// A lossless subpopulation inside one native error group.
///
/// Native identity remains `(code, type, message)`. These local-only buckets
/// retain counts and the first representative before that grouping coalesces
/// observed and unobserved conditions. They contain no raw response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorProjectionPart {
    /// The typed projection condition; `None` is the unmapped population.
    pub condition: Option<ErrorProjectionCondition>,
    /// Number of records in this subpopulation.
    pub count: usize,
    /// Completion-order rank within the grouping pass, not an oracle tie rule.
    pub first_seen: usize,
    /// First occurrence's already-redacted native cause.
    pub cause: Option<String>,
    /// First occurrence's already-redacted native causal type chain.
    pub cause_chain: Option<Vec<String>>,
}

/// One grouped API error in the unified report.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize)]
pub struct ReportError {
    /// HTTP or application error code.
    pub code: Option<u16>,
    /// Stable error type.
    #[serde(rename = "type")]
    pub error_type: String,
    /// Representative message.
    pub message: String,
    /// First occurrence's wrapped root-cause text, when the transport kept one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    /// First occurrence's error-type chain down to the root cause.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause_chain: Option<Vec<String>>,
    /// Number of matching records.
    pub count: usize,
    /// Local pre-coalescing populations for explicitly selected presentation.
    /// Never changes the serialized native report or distributed contracts.
    #[serde(skip)]
    pub projection_parts: Vec<ErrorProjectionPart>,
}

/// Immutable dataset identity reported by the canonical accuracy evaluator.
#[derive(Debug, Clone, PartialEq, Eq, DeriveDeserialize)]
pub struct EvaluatorDatasetReportInfo {
    /// Dataset preparation implementation.
    pub provider: String,
    /// Canonical benchmark name.
    pub benchmark: Option<String>,
    /// Dataset repository, when applicable.
    pub repository: Option<String>,
    /// Dataset subset/configuration, when applicable.
    pub subset: Option<String>,
    /// Immutable dataset revision.
    pub revision: Option<String>,
    /// Evaluation splits selected by the canonical task.
    #[serde(default)]
    pub evaluation_splits: Vec<String>,
    /// Canonical task version, when exposed by the evaluator.
    pub task_version: Option<u64>,
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for EvaluatorDatasetReportInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.benchmark.is_none())
            + usize::from(self.repository.is_none())
            + usize::from(self.subset.is_none())
            + usize::from(self.revision.is_none())
            + usize::from(self.evaluation_splits.is_empty())
            + usize::from(self.task_version.is_none());
        let mut state = serializer.serialize_struct(
            "EvaluatorDatasetReportInfo",
            if human { 7 - omitted } else { 7 },
        )?;
        state.serialize_field("provider", &self.provider)?;
        if !human || self.benchmark.is_some() {
            state.serialize_field("benchmark", &self.benchmark)?;
        }
        if !human || self.repository.is_some() {
            state.serialize_field("repository", &self.repository)?;
        }
        if !human || self.subset.is_some() {
            state.serialize_field("subset", &self.subset)?;
        }
        if !human || self.revision.is_some() {
            state.serialize_field("revision", &self.revision)?;
        }
        if !human || !self.evaluation_splits.is_empty() {
            state.serialize_field("evaluation_splits", &self.evaluation_splits)?;
        }
        if !human || self.task_version.is_some() {
            state.serialize_field("task_version", &self.task_version)?;
        }
        state.end()
    }
}

/// Exact evaluator runtime and benchmark identity retained in an accuracy report.
#[derive(Debug, Clone, PartialEq, Eq, DeriveDeserialize)]
pub struct EvaluatorReportInfo {
    /// Negotiated stdio protocol version.
    pub protocol: u32,
    /// Version of the AIPerf Python worker adapter.
    pub worker_version: String,
    /// Python runtime version.
    pub python_version: String,
    /// Python executable used for this run.
    pub python_executable: String,
    /// Evaluator package versions; absent optional packages remain null.
    pub packages: BTreeMap<String, Option<String>>,
    /// SHA-256 of the worker source.
    pub worker_source_sha256: String,
    /// SHA-256 of the fully pinned evaluator dependency lock, when available.
    pub dependency_lock_sha256: Option<String>,
    /// Immutable worker container digest, when supplied.
    pub container_digest: Option<String>,
    /// Worker capabilities negotiated during initialization.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Canonical benchmark name resolved by the worker.
    pub benchmark: String,
    /// Canonical grader or Lighteval metric implementation.
    pub grader: String,
    /// Dataset/task identity frozen by the load operation.
    pub dataset: EvaluatorDatasetReportInfo,
    /// The grading engine and its recorded identity. Present on every run through the
    /// native evaluator (both engines).
    #[serde(default)]
    pub grader_engine: Option<GraderEngineReportInfo>,
}

/// The grading engine and its recorded identity in an accuracy report. Two runs are
/// comparable with Python AIPerf only when their `grader_engine` identity fields are
/// equal; `pool_size`, `raised`, and `timeout_exposed` are per-run facts,
/// not identity.
#[derive(Debug, Clone, PartialEq, Eq, DeriveDeserialize)]
pub struct GraderEngineReportInfo {
    /// The closed engine set: `python` or `native`.
    pub engine: String,
    /// The validated grader-pool identity; present iff `engine` is `python`
    /// and grading ran in the grade/v1 process pool.
    #[serde(default)]
    pub python_pool: Option<PythonPoolIdentityInfo>,
    /// The native crate identity; present iff `engine` is `native`.
    #[serde(default)]
    pub native: Option<NativeEngineIdentityInfo>,
    /// Per-grader non-pool routes recorded when they apply (LiveCodeBench's
    /// `code_execution` stays `native-isolated` under both engines).
    #[serde(default)]
    pub grader_routes: BTreeMap<String, String>,
}

/// The validated identity of the grade/v1 process pool that graded a run,
/// plus its fixed size and the run's grading disclosures.
#[derive(Debug, Clone, PartialEq, Eq, DeriveDeserialize)]
pub struct PythonPoolIdentityInfo {
    /// Fixed shim build identity (`aiperf-grader-shim/1`).
    pub build_identity: String,
    /// Oracle revision the vendored grader tree was synced from.
    pub oracle_revision: String,
    /// Bounded no-follow digest over the vendored grader modules and the shim.
    pub grader_source_sha256: String,
    /// Interpreter implementation name (`cpython`).
    pub python_implementation: String,
    /// Full interpreter version.
    pub python_version: String,
    /// Unicode data table version.
    pub python_unicode_version: String,
    /// Exact grading-dependency distribution versions.
    pub packages: BTreeMap<String, String>,
    /// `full` only when every optional grader dependency imported.
    pub optional_dependency_mode: String,
    /// The closed grader-id list the pool serves.
    pub graders: Vec<String>,
    /// The `PYTHONHASHSEED` pool members were started with, when set.
    #[serde(default)]
    pub hash_seed: Option<String>,
    /// Digest of the repository `uv.lock`, when running from a checkout.
    #[serde(default)]
    pub lock_sha256: Option<String>,
    /// True only in the reference environment.
    pub reference_environment: bool,
    /// Pool size, fixed at spawn.
    pub pool_size: usize,
    /// Items the oracle grader raised on; each left the accuracy population
    /// (the oracle record processor's drop semantics), counted here.
    pub raised: u64,
    /// Items whose per-item grading wall time met or exceeded 2,000 ms (the
    /// smallest Lighteval timeout); their verdicts may depend on host load in
    /// the oracle as well. A disclosure, never a score change.
    pub timeout_exposed: u64,
}

/// The fixed disclosure label carried on every `native`-engine surface
/// (engine names are `python`/`native` —
/// the comparability disclosure is a label, never part of the name).
pub const NATIVE_ENGINE_DISCLOSURE: &str =
    "graded by native engine; not comparable with Python AIPerf";

/// The native engine identity: the crate version, and nothing that could be
/// mistaken for an oracle identity. The comparability disclosure is
/// a label on the value, never part of the engine name.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize, DeriveDeserialize)]
pub struct NativeEngineIdentityInfo {
    /// The native runtime crate version.
    pub crate_version: String,
    /// The fixed disclosure carried on every native-engine surface.
    pub disclosure: String,
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for GraderEngineReportInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.python_pool.is_none())
            + usize::from(self.native.is_none())
            + usize::from(self.grader_routes.is_empty());
        let mut state = serializer.serialize_struct(
            "GraderEngineReportInfo",
            if human { 4 - omitted } else { 4 },
        )?;
        state.serialize_field("engine", &self.engine)?;
        if !human || self.python_pool.is_some() {
            state.serialize_field("python_pool", &self.python_pool)?;
        }
        if !human || self.native.is_some() {
            state.serialize_field("native", &self.native)?;
        }
        if !human || !self.grader_routes.is_empty() {
            state.serialize_field("grader_routes", &self.grader_routes)?;
        }
        state.end()
    }
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for PythonPoolIdentityInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted =
            usize::from(self.hash_seed.is_none()) + usize::from(self.lock_sha256.is_none());
        let mut state = serializer.serialize_struct(
            "PythonPoolIdentityInfo",
            if human { 15 - omitted } else { 15 },
        )?;
        state.serialize_field("build_identity", &self.build_identity)?;
        state.serialize_field("oracle_revision", &self.oracle_revision)?;
        state.serialize_field("grader_source_sha256", &self.grader_source_sha256)?;
        state.serialize_field("python_implementation", &self.python_implementation)?;
        state.serialize_field("python_version", &self.python_version)?;
        state.serialize_field("python_unicode_version", &self.python_unicode_version)?;
        state.serialize_field("packages", &self.packages)?;
        state.serialize_field("optional_dependency_mode", &self.optional_dependency_mode)?;
        state.serialize_field("graders", &self.graders)?;
        if !human || self.hash_seed.is_some() {
            state.serialize_field("hash_seed", &self.hash_seed)?;
        }
        if !human || self.lock_sha256.is_some() {
            state.serialize_field("lock_sha256", &self.lock_sha256)?;
        }
        state.serialize_field("reference_environment", &self.reference_environment)?;
        state.serialize_field("pool_size", &self.pool_size)?;
        state.serialize_field("raised", &self.raised)?;
        state.serialize_field("timeout_exposed", &self.timeout_exposed)?;
        state.end()
    }
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for EvaluatorReportInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.dependency_lock_sha256.is_none())
            + usize::from(self.container_digest.is_none())
            + usize::from(self.capabilities.is_empty())
            + usize::from(self.grader_engine.is_none());
        let mut state = serializer
            .serialize_struct("EvaluatorReportInfo", if human { 13 - omitted } else { 13 })?;
        state.serialize_field("protocol", &self.protocol)?;
        state.serialize_field("worker_version", &self.worker_version)?;
        state.serialize_field("python_version", &self.python_version)?;
        state.serialize_field("python_executable", &self.python_executable)?;
        state.serialize_field("packages", &self.packages)?;
        state.serialize_field("worker_source_sha256", &self.worker_source_sha256)?;
        if !human || self.dependency_lock_sha256.is_some() {
            state.serialize_field("dependency_lock_sha256", &self.dependency_lock_sha256)?;
        }
        if !human || self.container_digest.is_some() {
            state.serialize_field("container_digest", &self.container_digest)?;
        }
        if !human || !self.capabilities.is_empty() {
            state.serialize_field("capabilities", &self.capabilities)?;
        }
        state.serialize_field("benchmark", &self.benchmark)?;
        state.serialize_field("grader", &self.grader)?;
        state.serialize_field("dataset", &self.dataset)?;
        if !human || self.grader_engine.is_some() {
            state.serialize_field("grader_engine", &self.grader_engine)?;
        }
        state.end()
    }
}

/// Closed-loop steady-state summary emitted for concurrency-target runs.
#[derive(Debug, Clone, PartialEq, DeriveSerialize)]
pub struct ReportSteadyState {
    /// Inclusive window start in nanoseconds.
    pub window_start_ns: i64,
    /// Exclusive window end in nanoseconds.
    pub window_end_ns: i64,
    /// Window duration in seconds.
    pub duration_s: f64,
    /// Concurrency threshold, `ceil(fraction * target_concurrency)`.
    pub threshold_concurrency: usize,
    /// Peak in-flight concurrency observed over the profiling phase.
    pub peak_concurrency: usize,
    /// True when the window is shorter than `max(10s, 10% of run duration)`.
    pub short_window: bool,
    /// Human-readable short-window warning, when one applies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    /// Steady-window metrics keyed by stable name.
    pub metrics: BTreeMap<String, MetricEntry>,
}

/// One nanosecond distribution in the streaming-plane report section.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportStreamingDistribution {
    /// Exact number of observations.
    pub count: u64,
    /// Exact sum in nanoseconds.
    pub sum_ns: u128,
    /// Greatest single observation in nanoseconds.
    pub max_ns: u64,
    /// Estimated median in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p50_ns: Option<f64>,
    /// Estimated 90th percentile in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p90_ns: Option<f64>,
    /// Estimated 99th percentile in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p99_ns: Option<f64>,
}

/// Permit occupancy and its authored limit for one streaming stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, DeriveSerialize)]
pub struct ReportQueueHighWater {
    /// Peak retained items.
    pub items: usize,
    /// Peak retained bytes.
    pub bytes: usize,
    /// Authored item limit.
    pub item_limit: usize,
    /// Authored byte limit.
    pub byte_limit: usize,
}

/// A derived metric that could not be computed and the reason.
#[derive(Debug, Clone, PartialEq, Eq, DeriveSerialize, DeriveDeserialize)]
pub struct ReportDiagnostic {
    /// The stable catalog name of the metric.
    pub metric: String,
    /// Why the value is absent.
    pub reason: String,
    /// Which population could not support the derivation: absent for the whole
    /// selected window, `inference_series` for a model/endpoint series, and
    /// `timeslices` for the slice series. An entry naming a narrower scope
    /// explains an absence from that series, not from the aggregate.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scope: Option<String>,
}

/// Typed streaming horizons, as stable global-sequence values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, DeriveSerialize)]
pub struct ReportStreamingHorizons {
    /// Greatest action assigned a stable global order.
    pub ordered: u64,
    /// Greatest globally ordered action admitted for execution.
    pub admitted: u64,
    /// Greatest contiguous action with one authoritative terminal fact.
    pub terminal: u64,
    /// Greatest sequence for which admission has been scheduled.
    pub scheduled: u64,
}

/// Feature-independent report projection of the streaming plane's metrics.
#[derive(Debug, Clone, Default, PartialEq, DeriveSerialize)]
pub struct ReportStreamingPlane {
    /// Nanosecond distributions keyed by stable metric name.
    pub distributions: BTreeMap<String, ReportStreamingDistribution>,
    /// Permit high-water keyed by stable stage name.
    pub queues: BTreeMap<String, ReportQueueHighWater>,
    /// Drop counts keyed by stable reason name.
    pub drops_by_reason: BTreeMap<String, u64>,
    /// Reliability issue counts keyed by stable scope name.
    pub issues_by_scope: BTreeMap<String, u64>,
    /// Reliability issue counts keyed by stable class name.
    pub issues_by_class: BTreeMap<String, u64>,
    /// Reliability issue counts keyed by stable disposition name.
    pub issues_by_disposition: BTreeMap<String, u64>,
    /// Whether reliability policy fenced admission at any point.
    pub is_admission_fenced: bool,
    /// Retry ordinals observed, keyed by ordinal.
    pub retry_ordinals: BTreeMap<u32, u64>,
    /// Actions whose one terminal receipt was a failure.
    pub failed_terminal_actions: u64,
    /// Units classified as identical duplicates.
    pub duplicate_count: u64,
    /// Proven partition or sequence holes.
    pub gap_count: u64,
    /// Derived sinks that could not complete, keyed by sink identity.
    pub incomplete_derived_sinks: BTreeMap<String, u64>,
    /// Committed and scheduled horizons.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizons: Option<ReportStreamingHorizons>,
}

// --- private validation helpers ---

pub(crate) fn validate_distribution_id(value: &str) -> Result<(), ReportMetadataError> {
    let digest = value
        .strip_prefix("blake3:")
        .ok_or_else(|| ReportMetadataError::new("distribution_id must use the blake3: prefix"))?;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(ReportMetadataError::new(
            "distribution_id must contain exactly 64 lowercase hexadecimal digits",
        ));
    }
    Ok(())
}

pub(crate) fn validate_component_id(value: &str, field: &str) -> Result<(), ReportMetadataError> {
    let mut bytes = value.bytes();
    if !bytes.next().is_some_and(|byte| byte.is_ascii_lowercase())
        || !bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(ReportMetadataError::new(format!(
            "{field} must match [a-z][a-z0-9_]*"
        )));
    }
    Ok(())
}

pub(crate) fn validate_nonempty_trimmed(
    value: &str,
    field: &str,
) -> Result<(), ReportMetadataError> {
    if value.is_empty() || value.trim() != value {
        return Err(ReportMetadataError::new(format!(
            "{field} must be non-empty and contain no surrounding whitespace"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod summary_series_and_finiteness_tests {
    use super::*;

    // Each case below pins the exact outcome the shared series-selection and
    // finiteness rules must produce.

    fn scalar_series(labels: Option<&[(&str, &str)]>, value: f64) -> MetricSeries {
        MetricSeries {
            labels: labels.map(|pairs| {
                pairs
                    .iter()
                    .map(|(key, value)| (key.to_string(), value.to_string()))
                    .collect()
            }),
            endpoint_url: None,
            stats: ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(value),
            }),
            timeslices: Vec::new(),
        }
    }

    #[test]
    fn summary_series_empty_slice_is_empty() {
        let series: Vec<MetricSeries> = Vec::new();
        assert_eq!(summary_series(&series), SummarySeries::Empty);
    }

    #[test]
    fn summary_series_single_series_is_always_selected_labeled_or_not() {
        let labeled = [scalar_series(Some(&[("model", "a")]), 1.0)];
        assert_eq!(
            summary_series(&labeled),
            SummarySeries::Selected(&labeled[0])
        );

        let unlabeled = [scalar_series(None, 1.0)];
        assert_eq!(
            summary_series(&unlabeled),
            SummarySeries::Selected(&unlabeled[0])
        );
    }

    #[test]
    fn summary_series_multiple_labeled_plus_one_unlabeled_selects_the_unlabeled_aggregate() {
        let series = [
            scalar_series(Some(&[("model", "a")]), 1.0),
            scalar_series(Some(&[("model", "b")]), 2.0),
            scalar_series(None, 3.0),
        ];
        assert_eq!(summary_series(&series), SummarySeries::Selected(&series[2]));
    }

    #[test]
    fn summary_series_multiple_labeled_with_no_unlabeled_is_no_aggregate() {
        let series = [
            scalar_series(Some(&[("model", "a")]), 1.0),
            scalar_series(Some(&[("model", "b")]), 2.0),
        ];
        assert_eq!(summary_series(&series), SummarySeries::NoAggregate);
    }

    #[test]
    fn summary_series_multiple_unlabeled_is_ambiguous() {
        let series = [scalar_series(None, 1.0), scalar_series(None, 2.0)];
        assert_eq!(summary_series(&series), SummarySeries::Ambiguous);
    }

    #[test]
    fn nonfinite_passthrough_preserves_present_nonfinite_and_absent() {
        assert_eq!(nonfinite_passthrough(ReportValue::Finite(1.5)), Some(1.5));
        assert!(
            nonfinite_passthrough(ReportValue::NonFinite(f64::NAN))
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            nonfinite_passthrough(ReportValue::NonFinite(f64::INFINITY)),
            Some(f64::INFINITY)
        );
        assert_eq!(
            nonfinite_passthrough(ReportValue::NonFinite(f64::NEG_INFINITY)),
            Some(f64::NEG_INFINITY)
        );
        // A slot with no measurement is not a non-finite measurement: it
        // lowers to `None` so a CSV sink writes a blank cell, never `nan`.
        assert_eq!(nonfinite_passthrough(ReportValue::Absent), None);
    }

    #[test]
    fn absent_serializes_as_null_but_is_not_a_nonfinite_measurement() {
        // JSON cannot carry the split (the oracle's `scrub_non_finite` maps
        // both to null); key presence is what distinguishes a slot from no
        // slot. CSV is where the two states must stay apart.
        assert_eq!(
            serde_json::to_value(ReportValue::Absent).unwrap(),
            serde_json::Value::Null
        );
        assert_eq!(
            serde_json::to_value(ReportValue::NonFinite(f64::NAN)).unwrap(),
            serde_json::Value::Null
        );
        assert_eq!(finite_guarded(ReportValue::Absent), None);
        assert_ne!(
            nonfinite_passthrough(ReportValue::Absent),
            nonfinite_passthrough(ReportValue::NonFinite(f64::NAN))
        );
    }

    #[test]
    fn optional_report_value_keeps_its_key_when_present_and_omits_it_when_absent() {
        let present = ReportDistributionStats {
            count: Some(1),
            avg: Some(ReportValue::NonFinite(f64::INFINITY)),
            min: None,
            max: None,
            std: None,
            sum: None,
            percentiles: BTreeMap::new(),
        };
        let value = serde_json::to_value(&present).unwrap();
        // A present non-finite statistic keeps its key with `null`; a
        // structurally absent one omits the key entirely.
        assert_eq!(value.get("avg"), Some(&serde_json::Value::Null));
        assert!(value.get("min").is_none());
        assert!(value.get("std").is_none());
    }

    #[test]
    fn finite_guarded_drops_a_finite_payload_that_is_actually_nan_or_inf() {
        assert_eq!(finite_guarded(ReportValue::Finite(1.5)), Some(1.5));
        assert_eq!(finite_guarded(ReportValue::Finite(f64::NAN)), None);
        assert_eq!(finite_guarded(ReportValue::Finite(f64::INFINITY)), None);
        assert_eq!(finite_guarded(ReportValue::NonFinite(f64::INFINITY)), None);
    }

    #[test]
    fn gpu_status_merge_preserves_failure_without_samples_and_stable_order() {
        let failed = ReportGpuTelemetryStatus {
            endpoints_configured: vec!["http://b/metrics".to_string()],
            failures: vec![ReportGpuTelemetryFailure::once(
                "http://b/metrics",
                "baseline",
                "scrape_failed",
            )],
            ..Default::default()
        };
        let successful = ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: vec!["http://a/metrics".to_string()],
            endpoints_reachable: vec!["http://a/metrics".to_string()],
            ..Default::default()
        };
        let mut forward = failed.clone();
        forward.merge(&successful);
        let mut reverse = successful;
        reverse.merge(&failed);
        assert_eq!(forward, reverse);
        assert_eq!(forward.endpoints_configured.len(), 2);
        assert_eq!(
            forward.endpoints_reachable,
            vec!["http://a/metrics".to_string()]
        );
        assert_eq!(forward.failures.len(), 1);
        assert!(forward.enabled);
        assert_eq!(forward.reason, None);

        let mut repeated = failed.clone();
        repeated.merge(&failed);
        assert_eq!(repeated.failures.len(), 1);
        assert_eq!(repeated.failures[0].count, 2);
    }

    #[test]
    fn legacy_gpu_failure_without_count_defaults_to_one_occurrence() {
        let failure: ReportGpuTelemetryFailure = serde_json::from_value(serde_json::json!({
            "endpoint": "<cadence task>",
            "stage": "cadence",
            "reason": "task_failed",
        }))
        .unwrap();
        assert_eq!(failure.count, 1);

        let mut status = ReportGpuTelemetryStatus::default();
        status.record_failure(failure.clone());
        status.record_failure(failure);
        assert_eq!(status.failures.len(), 1);
        assert_eq!(status.failures[0].count, 2);
    }

    #[test]
    fn gpu_failure_cap_retains_an_occurrence_counted_overflow_marker() {
        let mut status = ReportGpuTelemetryStatus::default();
        for index in 0..130 {
            status.record_failure(ReportGpuTelemetryFailure {
                endpoint: format!("http://source-{index:03}/metrics"),
                stage: "baseline".to_string(),
                reason: "scrape_failed".to_string(),
                count: 1,
                phase_index: Some(index),
            });
        }
        assert_eq!(status.failures.len(), 128);
        let marker = status.failures.last().unwrap();
        assert_eq!(marker.endpoint, "<telemetry>");
        assert_eq!(marker.stage, "aggregate");
        assert_eq!(marker.reason, "additional failure groups omitted");
        assert_eq!(marker.count, 3);
        assert_eq!(marker.phase_index, Some(127));

        status.record_failure(ReportGpuTelemetryFailure {
            endpoint: "http://source-130/metrics".to_string(),
            stage: "baseline".to_string(),
            reason: "scrape_failed".to_string(),
            count: 2,
            phase_index: Some(2),
        });
        assert_eq!(status.failures.len(), 128);
        assert_eq!(status.failures.last().unwrap().count, 5);
        assert_eq!(status.failures.last().unwrap().phase_index, Some(2));
        assert_eq!(
            status
                .failures
                .iter()
                .filter(|failure| failure.endpoint == "<telemetry>")
                .count(),
            1
        );
    }

    fn counted_failure(
        stage: &str,
        count: usize,
        phase_index: Option<usize>,
    ) -> ReportGpuTelemetryFailure {
        ReportGpuTelemetryFailure {
            count,
            phase_index,
            ..ReportGpuTelemetryFailure::once("http://a/metrics", stage, "transport_failed")
        }
    }

    #[test]
    fn gpu_failure_fold_adds_counts_and_keeps_the_earliest_phase() {
        let mut failures = vec![
            counted_failure("cadence", 3, Some(2)),
            counted_failure("baseline", 1, None),
            counted_failure("cadence", 4, Some(1)),
            counted_failure("cadence", 2, None),
        ];
        merge_gpu_telemetry_failures(&mut failures);
        assert_eq!(
            failures.len(),
            2,
            "one entry per distinct class: {failures:?}"
        );
        let cadence = failures
            .iter()
            .find(|failure| failure.stage == "cadence")
            .expect("cadence entry");
        assert_eq!(cadence.count, 9);
        assert_eq!(cadence.phase_index, Some(1));
    }

    #[test]
    fn gpu_status_merge_sums_counts_across_worker_groups_in_either_order() {
        let group = |count, phase| ReportGpuTelemetryStatus {
            endpoints_configured: vec!["http://a/metrics".to_string()],
            failures: vec![counted_failure("cadence", count, phase)],
            ..Default::default()
        };
        let (first, second) = (group(5, Some(1)), group(2, Some(0)));
        let mut forward = first.clone();
        forward.merge(&second);
        let mut reverse = second;
        reverse.merge(&first);
        assert_eq!(forward, reverse);
        assert_eq!(forward.failures.len(), 1);
        assert_eq!(forward.failures[0].count, 7);
        assert_eq!(forward.failures[0].phase_index, Some(0));
    }

    #[test]
    fn gpu_failure_positional_wire_round_trips_and_defaults_a_shorter_peer_shape() {
        let failure = counted_failure("cadence", 5, Some(1));
        let bytes = rmp_serde::to_vec(&failure).expect("positional encode");
        let decoded: ReportGpuTelemetryFailure =
            rmp_serde::from_slice(&bytes).expect("positional decode");
        assert_eq!(decoded, failure);

        // The four-field shape carries its count in the fourth slot.
        let counted =
            rmp_serde::to_vec(&("http://a/metrics", "cadence", "transport_failed", 7_usize))
                .expect("counted encode");
        let decoded: ReportGpuTelemetryFailure =
            rmp_serde::from_slice(&counted).expect("counted decode");
        assert_eq!(decoded, counted_failure("cadence", 7, None));

        // A peer that predates `count`/`phase_index` ships the three-field shape.
        let three_field = rmp_serde::to_vec(&("http://a/metrics", "baseline", "scrape_failed"))
            .expect("three-field encode");
        let decoded: ReportGpuTelemetryFailure =
            rmp_serde::from_slice(&three_field).expect("three-field decode");
        assert_eq!(
            decoded,
            ReportGpuTelemetryFailure::once("http://a/metrics", "baseline", "scrape_failed")
        );
    }

    #[test]
    fn gpu_status_merge_preserves_http_collectors_and_dedups_local_sentinels() {
        let http = ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: vec!["http://<redacted>@node/metrics".to_string()],
            endpoints_reachable: vec!["http://<redacted>@node/metrics".to_string()],
            ..Default::default()
        };
        let local = ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: vec!["pynvml://localhost".to_string()],
            endpoints_reachable: vec!["pynvml://localhost".to_string()],
            ..Default::default()
        };
        let mut merged = http.clone();
        merged.merge(&http);
        merged.merge(&local);
        merged.merge(&local);
        assert_eq!(merged.endpoints_configured.len(), 3);
        assert_eq!(merged.endpoints_reachable.len(), 3);
        assert_eq!(
            merged
                .endpoints_reachable
                .iter()
                .filter(|endpoint| endpoint.as_str() == "http://<redacted>@node/metrics")
                .count(),
            2
        );
        assert_eq!(
            merged
                .endpoints_reachable
                .iter()
                .filter(|endpoint| endpoint.as_str() == "pynvml://localhost")
                .count(),
            1
        );
    }

    #[test]
    fn report_tail_throttle_is_serialized_only_when_it_occurred() {
        let unthrottled = serde_json::to_value(ReportSummary::default()).unwrap();
        assert!(unthrottled.get("request_report_tail_throttled").is_none());
        let throttled = serde_json::to_value(ReportSummary {
            request_report_tail_throttled: true,
            ..ReportSummary::default()
        })
        .unwrap();
        assert_eq!(
            throttled.get("request_report_tail_throttled"),
            Some(&serde_json::Value::Bool(true))
        );
    }
}
