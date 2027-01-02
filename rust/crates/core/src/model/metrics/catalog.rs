// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static metric catalog and dependency validation.
//!
//! Each catalog row declares identity, units, flags, kind, aggregation, and metric
//! dependencies. This module validates the registry and dependency order;
//! accumulation is implemented in the `aiperf_results::metrics` engine.

use crate::model::report::export_config::MetricVisibility;
use crate::model::report::metric_tag::MetricTagId;

use crate::model::metrics::capabilities::{Capabilities, MetricSource, Producer};
use crate::model::metrics::definition::Definition;
use crate::model::report::units::MetricValueType;
use crate::model::report::units::Unit;
use bitflags::bitflags;
use petgraph::algo::toposort;
use petgraph::graphmap::DiGraphMap;
use std::collections::{BTreeSet, HashMap};

/// Metric compute tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricType {
    /// One value per valid record.
    Record,
    /// Scalar fold over records.
    Aggregate,
    /// Scalar derived from other summarized metrics.
    Derived,
}

/// Fold used by aggregate metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregationKind {
    /// Sum present values.
    Sum,
    /// Maximum present value.
    Max,
    /// Minimum present value.
    Min,
}

/// Console grouping for a metric — re-exported from `crate::model::report` so plugin
/// exporters can name it without depending on `aiperf-engine`.
pub(crate) use crate::model::report::console_group::MetricConsoleGroup;

/// Direction used by plot/threshold consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlotMetricDirection {
    LargerIsBetter,
    SmallerIsBetter,
    Neutral,
}

/// Derives the plot direction from a [`Definition`]'s `larger_is_better` flag.
pub const fn plot_direction_for(def: &Definition) -> PlotMetricDirection {
    if def.larger_is_better {
        PlotMetricDirection::LargerIsBetter
    } else {
        PlotMetricDirection::SmallerIsBetter
    }
}

bitflags! {
    /// Applicability and presentation flags. Bits 0-3 are reserved.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct MetricFlags: u64 {
        /// No flags.
        const NONE = 0;
        /// Larger values are preferable; bits 0-3 are reserved.
        const LARGER_IS_BETTER = 1 << 4;
        /// Internal helper metric.
        const INTERNAL = 1 << 5;
        /// An INTERNAL metric that is still classified for the default summary
        /// surfaces (summary JSON/CSV and console public tables — NOT
        /// timeslices: the oracle derives these run-scoped latencies only for
        /// the overall summary, so per-slice surfaces exclude them, see
        /// [`Self::timeslice_hidden`]). Per-record eligibility is unaffected:
        /// `record_exclusion` keeps the raw columns developer-gated. The
        /// oracle counterparts of these metrics carry no registry class and
        /// therefore no internal hiding.
        const SUMMARY_VISIBLE = 1 << 6;
        /// Experimental output.
        const EXPERIMENTAL = 1 << 9;
        /// Hide per-record output.
        const NO_INDIVIDUAL_RECORDS = 1 << 11;
        /// Percentiles include failed requests through adj_*.
        const PERCENTILE_INCLUDES_FAILED_REQUESTS = 1 << 17;
        /// Not computed in accuracy mode.
        ///
        /// The oracle's `MetricFlags.DISABLE_ON_ACCURACY` (bit 19 at the pinned
        /// revision). An accuracy benchmark treats `max_tokens` as a generation
        /// ceiling the model is expected to stop well under, so a metric that
        /// assumes it is a target — the OSL-mismatch family — is meaningless
        /// there. `BaseMetricsProcessor._setup_metrics` adds the flag to the
        /// run's disallowed set when `cfg.accuracy.enabled`, which removes the
        /// metric from every surface; native applies the same flag through
        /// `MetricsConfig::disable_on_accuracy` at the record write gate and
        /// the summary applicability check.
        const DISABLE_ON_ACCURACY = 1 << 19;
    }
}

impl MetricFlags {
    /// Flags that exclude a metric from per-record columns (JSONL, CSV, Parquet).
    /// Developer-gated visibility changes only the optional classification bits;
    /// `NO_INDIVIDUAL_RECORDS` remains excluded under every configuration.
    pub fn record_exclusion(visibility: MetricVisibility) -> Self {
        let mut excluded = Self::NO_INDIVIDUAL_RECORDS;
        if !visibility.allows_internal() {
            excluded |= Self::INTERNAL;
        }
        if !visibility.allows_experimental() {
            excluded |= Self::EXPERIMENTAL;
        }
        excluded
    }

    /// Whether the metric is hidden from the default summary artifacts
    /// (summary JSON/CSV and console public tables), mirroring the oracle's
    /// `_filter_hidden_metrics`: INTERNAL hides unless the metric also carries
    /// [`Self::SUMMARY_VISIBLE`] or the run admits internal metrics;
    /// EXPERIMENTAL hides unless admitted.
    pub fn summary_hidden(&self, visibility: MetricVisibility) -> bool {
        (self.contains(Self::INTERNAL)
            && !self.contains(Self::SUMMARY_VISIBLE)
            && !visibility.allows_internal())
            || (self.contains(Self::EXPERIMENTAL) && !visibility.allows_experimental())
    }

    /// Whether the metric is hidden from timeslice artifacts. Stricter than
    /// [`Self::summary_hidden`]: the oracle's derived run-scoped latencies are
    /// computed only on the overall results (`inject_derived_latency_metrics`),
    /// never per slice, so `SUMMARY_VISIBLE` does not admit an INTERNAL metric
    /// here — timeslices show an INTERNAL metric only when
    /// the run's developer visibility admits internal metrics. EXPERIMENTAL
    /// hides unless admitted, as elsewhere.
    pub fn timeslice_hidden(&self, visibility: MetricVisibility) -> bool {
        (self.contains(Self::INTERNAL) && !visibility.allows_internal())
            || (self.contains(Self::EXPERIMENTAL) && !visibility.allows_experimental())
    }

    /// Whether the metric belongs to the developer internal class: INTERNAL
    /// without the [`Self::SUMMARY_VISIBLE`] classification. The console uses
    /// this to route a metric to the fixed-title internal table instead of its
    /// public group.
    pub fn developer_internal(&self) -> bool {
        self.contains(Self::INTERNAL) && !self.contains(Self::SUMMARY_VISIBLE)
    }
}

/// Declarative metric catalog row.
#[derive(Debug, Clone, Copy)]
pub struct MetricSpec {
    pub tag: MetricTagId,
    /// Embedded portable definition; the source of truth for all presentation
    /// (header, units, short header, display order, value type).
    pub def: Definition,
    pub flags: MetricFlags,
    /// Who writes this metric's value.
    pub source: MetricSource,
    /// Capabilities a record must have for this metric to be meaningful.
    ///
    /// Enforced at the single write gate in the metrics engine's column store
    /// (`aiperf_results::metrics::store::ColumnStore`), so a metric is absent -- not
    /// zero, not a differently-defined value under the same name -- when the run
    /// or record cannot support it.
    pub applies: Capabilities,
    pub console_group: MetricConsoleGroup,
    pub required: &'static [MetricTagId],
    pub kind: MetricType,
    pub aggregation: Option<AggregationKind>,
}

impl MetricSpec {
    /// Whether the metric carries one value per record in the record
    /// artifacts (JSONL, CSV, Parquet and `outputs.json`). Every
    /// [`MetricType::Record`] metric does; so does `good_request_count`, an
    /// aggregate whose per-record 0/1 contribution the reference exports with
    /// each record.
    pub const fn is_per_record(&self) -> bool {
        matches!(self.kind, MetricType::Record) || matches!(self.tag, MetricTagId::GoodRequestCount)
    }

    /// Whether the metric exists only when the run configures SLOs.
    pub const fn requires_slos(&self) -> bool {
        matches!(
            self.tag,
            MetricTagId::GoodRequestCount | MetricTagId::Goodput | MetricTagId::GoodRequestFraction
        )
    }

    /// Display header, delegating to the embedded [`Definition`].
    pub fn header(&self) -> &'static str {
        self.def.header
    }

    /// Canonical unit, delegating to the embedded [`Definition`].
    pub fn unit(&self) -> Unit {
        self.def.unit
    }

    /// Optional display unit override, delegating to the embedded [`Definition`].
    pub fn display_unit(&self) -> Option<Unit> {
        self.def.display_unit
    }

    /// Optional short header, delegating to the embedded [`Definition`].
    pub fn short_header(&self) -> Option<&'static str> {
        self.def.short_header
    }

    /// Optional display order, delegating to the embedded [`Definition`].
    pub fn display_order(&self) -> Option<u32> {
        self.def.display_order
    }

    /// Value type, delegating to the embedded [`Definition`].
    pub fn value_type(&self) -> MetricValueType {
        self.def.value_type
    }

    /// Whether the short header omits the unit suffix, delegating to the
    /// embedded [`Definition`].
    pub fn short_header_hide_unit(&self) -> bool {
        self.def.short_header_hide_unit
    }
}

macro_rules! metric {
    (
        tag: $tag:ident,
        header: $header:literal,
        short: $short:expr,
        hide_unit: $hide_unit:literal,
        unit: $unit:ident,
        display_unit: $display_unit:expr,
        order: $order:expr,
        group: $group:expr,
        value: $value:ident,
        kind: $kind:ident,
        agg: $agg:expr,
        source: $source:expr,
        applies: $applies:expr,
        flags: $flags:expr,
        requires: [$($req:ident),* $(,)?],
    ) => {
        MetricSpec {
            tag: MetricTagId::$tag,
            def: Definition {
                id: $crate::model::report::metric_tag::builtin_name(MetricTagId::$tag),
                header: $header,
                short_header: $short,
                short_header_hide_unit: $hide_unit,
                unit: Unit::$unit,
                display_unit: $display_unit,
                display_order: $order,
                larger_is_better: $flags.contains(MetricFlags::LARGER_IS_BETTER),
                value_type: MetricValueType::$value,
            },
            flags: $flags,
            applies: $applies,
            source: $source,
            console_group: $group,
            required: &[$(MetricTagId::$req),*],
            kind: MetricType::$kind,
            aggregation: $agg,
        }
    };
}

/// Static metric catalog. Injected rows receive values from telemetry, accuracy,
/// or explicit record overrides.
pub static CATALOG: [MetricSpec; MetricTagId::COUNT] = index_catalog([
    metric! {
        tag: RequestCount,
        header: "Request Count",
        short: Some("Requests"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: Some(1100),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER.union(MetricFlags::NO_INDIVIDUAL_RECORDS),
        requires: [],
    },
    metric! {
        tag: ErrorRequestCount,
        header: "Error Request Count",
        short: Some("Error Count"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::UNSUCCESSFUL,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: CompletedRequestCount,
        header: "Completed Requests (Success + Error)",
        short: Some("Completed"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: Some(1075),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [RequestCount, ErrorRequestCount],
    },
    metric! {
        tag: RequestErrorRate,
        header: "Request Error Rate",
        short: Some("Err %"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: Some(1080),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [RequestCount, ErrorRequestCount],
    },
    metric! {
        tag: GoodRequestCount,
        header: "Good Request Count",
        short: Some("Good Requests"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: Goodput,
        header: "Goodput",
        short: Some("Goodput"),
        hide_unit: true,
        unit: RequestsPerSecond,
        display_unit: None,
        order: Some(1000),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        // The oracle's `GoodputMetric` carries `LARGER_IS_BETTER`; the flag
        // drives `compare`'s verdict direction and the report's
        // `higher_is_better`, so a run with more good requests per second must
        // read as an improvement rather than a regression.
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [GoodRequestCount, BenchmarkDuration],
    },
    metric! {
        tag: GoodRequestFraction,
        header: "GoodRequestFraction",
        short: Some("GoodReqFrac"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [GoodRequestCount, RequestCount, ErrorRequestCount],
    },
    metric! {
        tag: MinRequestTimestamp,
        header: "Minimum Request Timestamp",
        short: Some("Min Req"),
        hide_unit: true,
        unit: Nanosecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Min),
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::INTERNAL),
        requires: [],
    },
    metric! {
        tag: MaxResponseTimestamp,
        header: "Maximum Response Timestamp",
        short: Some("Max Resp"),
        hide_unit: true,
        unit: Nanosecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Max),
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::INTERNAL),
        requires: [RequestLatency],
    },
    metric! {
        tag: BenchmarkDuration,
        header: "Benchmark Duration",
        short: Some("Duration"),
        hide_unit: true,
        unit: Nanosecond,
        display_unit: Some(Unit::Second),
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [MinRequestTimestamp, MaxResponseTimestamp],
    },
    metric! {
        tag: RequestLatency,
        header: "Request Latency",
        short: Some("Req Latency"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(300),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [],
    },
    metric! {
        tag: TimeToFirstToken,
        header: "Time to First Token",
        short: Some("TTFT"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(100),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [],
    },
    metric! {
        tag: TimeToSecondToken,
        header: "Time to Second Token",
        short: Some("TTST"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(200),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: TimeToFirstOutputToken,
        header: "Time to First Output Token",
        short: Some("TTFO"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(210),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: InterTokenLatency,
        header: "Inter Token Latency",
        short: Some("ITL"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(400),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [RequestLatency, TimeToFirstToken, OutputSequenceLength],
    },
    metric! {
        tag: InterChunkLatency,
        header: "Inter Chunk Latency",
        short: Some("ICL"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: None,
        group: MetricConsoleGroup::None,
        value: IntList,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: DecodeDuration,
        header: "Decode Duration",
        short: Some("Decode Duration"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(350),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [RequestLatency, TimeToFirstToken],
    },
    metric! {
        tag: CreditDropLatency,
        header: "Credit Drop Latency",
        short: Some("Credit Latency"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::INTERNAL,
        requires: [],
    },
    metric! {
        tag: OutputSequenceLength,
        header: "Output Sequence Length",
        short: Some("OSL"),
        hide_unit: false,
        unit: Token,
        display_unit: None,
        order: Some(600),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: InputSequenceLength,
        header: "Input Sequence Length",
        short: Some("ISL"),
        hide_unit: false,
        unit: Token,
        display_unit: None,
        order: Some(700),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: ErrorInputSequenceLength,
        header: "Error Input Sequence Length",
        short: Some("Error ISL"),
        hide_unit: false,
        unit: Token,
        display_unit: None,
        order: Some(700),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOKENIZES_INPUT.union(Capabilities::UNSUCCESSFUL),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: OutputTokenCount,
        header: "Output Token Count",
        short: Some("Output Tokens"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: ReasoningTokenCount,
        header: "Reasoning Token Count",
        short: Some("Reasoning Tokens"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: TotalOutputSequenceLength,
        header: "Total Output Sequence Length",
        short: Some("Total OSL"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [OutputSequenceLength],
    },
    metric! {
        tag: TotalInputSequenceLength,
        header: "Total Input Sequence Length",
        short: Some("Total ISL"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [InputSequenceLength],
    },
    metric! {
        tag: TotalErrorInputSequenceLength,
        header: "Total Error Input Sequence Length",
        short: Some("Total Error ISL"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOKENIZES_INPUT.union(Capabilities::UNSUCCESSFUL),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [ErrorInputSequenceLength],
    },
    metric! {
        tag: TotalOutputTokens,
        header: "Total Output Tokens",
        short: Some("Total Output"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [OutputTokenCount],
    },
    metric! {
        tag: TotalReasoningTokens,
        header: "Total Reasoning Tokens",
        short: Some("Total Reasoning"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [ReasoningTokenCount],
    },
    metric! {
        tag: RequestThroughput,
        header: "Request Throughput",
        short: Some("Req/sec"),
        hide_unit: true,
        unit: RequestsPerSecond,
        display_unit: None,
        order: Some(900),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [RequestCount, BenchmarkDuration],
    },
    metric! {
        tag: InputTokenThroughput,
        header: "Input Token Throughput",
        short: Some("Input TPS"),
        hide_unit: true,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(805),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalInputSequenceLength, BenchmarkDuration],
    },
    metric! {
        tag: OutputTokenThroughput,
        header: "Output Token Throughput",
        short: Some("Output TPS"),
        hide_unit: true,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(800),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalOutputSequenceLength, BenchmarkDuration],
    },
    metric! {
        tag: TotalTokenThroughput,
        header: "Total Token Throughput",
        short: Some("Total TPS"),
        hide_unit: true,
        unit: TokensPerSecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [
            TotalInputSequenceLength,
            TotalOutputSequenceLength,
            BenchmarkDuration
        ],
    },
    metric! {
        tag: OutputTokenThroughputPerUser,
        header: "Output Token Throughput Per User",
        short: Some("Output TPS/User"),
        hide_unit: true,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(500),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [InterTokenLatency],
    },
    metric! {
        tag: E2eOutputTokenThroughput,
        header: "E2E Output Token Throughput",
        short: Some("E2E Output TPS/User"),
        hide_unit: true,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(510),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [OutputSequenceLength, RequestLatency],
    },
    metric! {
        tag: PrefillThroughputPerUser,
        header: "Prefill Throughput Per User",
        short: Some("Prefill TPS/User"),
        hide_unit: true,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::TOKENIZES_INPUT).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [InputSequenceLength, TimeToFirstToken],
    },
    metric! {
        tag: Rtfx,
        header: "Inverse Real-Time Factor (RTFx)",
        short: Some("RTFx"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: Some(850),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::AUDIO_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [AudioDuration, RequestLatency],
    },
    metric! {
        tag: UsagePromptTokens,
        header: "Usage Prompt Tokens",
        short: Some("Usage Prompt"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1000),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageCompletionTokens,
        header: "Usage Completion Tokens",
        short: Some("Usage Completion"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1100),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageTotalTokens,
        header: "Usage Total Tokens",
        short: Some("Usage Total"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1200),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageReasoningTokens,
        header: "Usage Reasoning Tokens",
        short: Some("Usage Reasoning"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1110),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsagePromptAudioTokens,
        header: "Usage Prompt Audio Tokens",
        short: Some("Usage Prompt Audio"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1020),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageCompletionAudioTokens,
        header: "Usage Completion Audio Tokens",
        short: Some("Usage Completion Audio"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1120),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS).union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageAcceptedPredictionTokens,
        header: "Usage Accepted Prediction Tokens",
        short: Some("Usage Accepted Pred"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1130),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsageRejectedPredictionTokens,
        header: "Usage Rejected Prediction Tokens",
        short: Some("Usage Rejected Pred"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1140),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: UsagePromptCacheReadTokens,
        header: "Usage Prompt Cache Read Tokens",
        short: Some("Usage Prompt Cache Read"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1010),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: UsagePromptCacheWriteTokens,
        header: "Usage Prompt Cache Write Tokens",
        short: Some("Usage Prompt Cache Write"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1015),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: UsagePromptCacheMissTokens,
        header: "Usage Prompt Cache Miss Tokens",
        short: Some("Usage Prompt Cache Miss"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1017),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: UsageToolUsePromptTokens,
        header: "Usage Tool Use Prompt Tokens",
        short: Some("Usage Tool Prompt"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(1030),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: UsagePromptAudioSeconds,
        header: "Usage Prompt Audio Seconds",
        short: Some("Usage Prompt Audio Sec"),
        hide_unit: false,
        unit: Second,
        display_unit: None,
        order: Some(1040),
        group: MetricConsoleGroup::Usage,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: TotalUsagePromptTokens,
        header: "Total Usage Prompt Tokens",
        short: Some("Total Usage Prompt"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2000),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsagePromptTokens],
    },
    metric! {
        tag: TotalUsageCompletionTokens,
        header: "Total Usage Completion Tokens",
        short: Some("Total Usage Completion"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2100),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsageCompletionTokens],
    },
    metric! {
        tag: TotalUsageTotalTokens,
        header: "Total Usage Total Tokens",
        short: Some("Total Usage Total"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2200),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsageTotalTokens],
    },
    metric! {
        tag: TotalUsageReasoningTokens,
        header: "Total Usage Reasoning Tokens",
        short: Some("Total Usage Reasoning"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2110),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsageReasoningTokens],
    },
    metric! {
        tag: TotalUsagePromptCacheReadTokens,
        header: "Total Usage Prompt Cache Read Tokens",
        short: Some("Total Usage Prompt Cache Read"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2010),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsagePromptCacheReadTokens],
    },
    metric! {
        tag: TotalUsagePromptCacheWriteTokens,
        header: "Total Usage Prompt Cache Write Tokens",
        short: Some("Total Usage Prompt Cache Write"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2015),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [UsagePromptCacheWriteTokens],
    },
    metric! {
        tag: TotalUsagePromptCacheMissTokens,
        header: "Total Usage Prompt Cache Miss Tokens",
        short: Some("Total Usage Prompt Cache Miss"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2017),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [UsagePromptCacheMissTokens],
    },
    metric! {
        tag: TotalUsagePromptAudioTokens,
        header: "Total Usage Prompt Audio Tokens",
        short: Some("Total Usage Prompt Audio"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2020),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsagePromptAudioTokens],
    },
    metric! {
        tag: TotalUsageCompletionAudioTokens,
        header: "Total Usage Completion Audio Tokens",
        short: Some("Total Usage Comp Audio"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2120),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS).union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsageCompletionAudioTokens],
    },
    metric! {
        tag: TotalUsageAcceptedPredictionTokens,
        header: "Total Usage Accepted Prediction Tokens",
        short: Some("Total Usage Accepted Pred"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2130),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsageAcceptedPredictionTokens],
    },
    metric! {
        tag: TotalUsageRejectedPredictionTokens,
        header: "Total Usage Rejected Prediction Tokens",
        short: Some("Total Usage Rejected Pred"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2140),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [UsageRejectedPredictionTokens],
    },
    metric! {
        tag: TotalUsageToolUsePromptTokens,
        header: "Total Usage Tool Use Prompt Tokens",
        short: Some("Total Usage Tool Prompt"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(2030),
        group: MetricConsoleGroup::Usage,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE,
        flags: MetricFlags::NONE,
        requires: [UsageToolUsePromptTokens],
    },
    metric! {
        tag: TotalUsagePromptAudioSeconds,
        header: "Total Usage Prompt Audio Seconds",
        short: Some("Total Usage Prompt Audio Sec"),
        hide_unit: false,
        unit: Second,
        display_unit: None,
        order: Some(2040),
        group: MetricConsoleGroup::Usage,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::AUDIO_INPUT),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [UsagePromptAudioSeconds],
    },
    metric! {
        tag: OverallUsagePromptCacheReadPct,
        header: "Overall Usage Prompt Cache Read %",
        short: Some("Overall Cache Read %"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: Some(2012),
        group: MetricConsoleGroup::Usage,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalUsagePromptCacheReadTokens, TotalUsagePromptTokens],
    },
    metric! {
        tag: UsagePromptTokensDiffPct,
        header: "Usage Prompt Diff %",
        short: Some("Prompt Diff"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::TOKENIZES_INPUT),
        flags: MetricFlags::NONE,
        requires: [InputSequenceLength, UsagePromptTokens],
    },
    metric! {
        tag: UsageCompletionTokensDiffPct,
        header: "Usage Completion Diff %",
        short: Some("Completion Diff"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [OutputSequenceLength, UsageCompletionTokens],
    },
    metric! {
        tag: UsageReasoningTokensDiffPct,
        header: "Usage Reasoning Diff %",
        short: Some("Reasoning Diff"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [ReasoningTokenCount, UsageReasoningTokens],
    },
    metric! {
        tag: UsageDiscrepancyCount,
        header: "Usage Discrepancy Count",
        short: Some("Discrepancies"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::USAGE.union(Capabilities::TOKENIZES_INPUT).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [UsagePromptTokensDiffPct, UsageCompletionTokensDiffPct],
    },
    metric! {
        tag: RequestedOutputSequenceLength,
        header: "Requested OSL",
        short: Some("Req OSL"),
        hide_unit: false,
        unit: Token,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::INTERNAL,
        requires: [],
    },
    metric! {
        tag: OslMismatchDiffPct,
        header: "OSL Mismatch Diff %",
        short: Some("OSL Diff"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::DISABLE_ON_ACCURACY,
        requires: [RequestedOutputSequenceLength, OutputSequenceLength],
    },
    metric! {
        tag: OslMismatchCount,
        header: "OSL Mismatch Count",
        short: Some("OSL Mismatches"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::DISABLE_ON_ACCURACY),
        requires: [
            RequestedOutputSequenceLength,
            OutputSequenceLength,
            OslMismatchDiffPct
        ],
    },
    metric! {
        tag: OslMismatchFullLengthCount,
        header: "OSL Mismatch Full Length Count",
        short: Some("OSL Full Length"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS
            .union(Capabilities::OUTPUT_TOKENS)
            .union(Capabilities::USAGE),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::DISABLE_ON_ACCURACY),
        requires: [
            OslMismatchCount,
            RequestedOutputSequenceLength,
            UsageCompletionTokens
        ],
    },
    metric! {
        tag: ThinkingEfficiency,
        header: "Thinking Efficiency",
        short: Some("Thinking Eff"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::EXPERIMENTAL,
        requires: [ReasoningTokenCount, OutputTokenCount],
    },
    metric! {
        tag: OverallThinkingEfficiency,
        header: "Overall Thinking Efficiency",
        short: Some("Overall Eff."),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::EXPERIMENTAL,
        requires: [TotalReasoningTokens, TotalOutputTokens],
    },
    metric! {
        tag: TotalGpuPower,
        header: "Total GPU Power",
        short: Some("GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(900),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: TotalGpuEnergy,
        header: "Total GPU Energy",
        short: Some("GPU Energy"),
        hide_unit: false,
        unit: Joule,
        display_unit: None,
        order: Some(901),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: OutputTokensPerJoule,
        header: "Output Tokens per Joule",
        short: Some("Tokens/Joule"),
        hide_unit: false,
        unit: TokensPerJoule,
        display_unit: None,
        order: Some(902),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: EnergyPerUser,
        header: "Energy per User",
        short: Some("Energy/User"),
        hide_unit: false,
        unit: JoulesPerUser,
        display_unit: None,
        order: Some(903),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NetworkAdjustedRequestLatency,
        header: "Network-Adjusted Request Latency",
        short: Some("Net-Adj Req Latency"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(301),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::NetworkRtt),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NetworkAdjustedTimeToFirstToken,
        header: "Network-Adjusted Time to First Token",
        short: Some("Net-Adj TTFT"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(101),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::NetworkRtt),
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NetworkAdjustedTimeToFirstOutputToken,
        header: "Network-Adjusted Time to First Output Token",
        short: Some("Net-Adj TTFO"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(211),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::NetworkRtt),
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::REASONING).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NetworkRtt,
        header: "Network RTT",
        short: Some("Net RTT"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(305),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::NetworkRtt),
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: StreamSetupLatency,
        header: "Stream Setup Latency",
        short: Some("Stream Setup"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: None,
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING,
        flags: MetricFlags::EXPERIMENTAL,
        requires: [],
    },
    metric! {
        tag: StreamPrefillLatency,
        header: "Stream Prefill Latency",
        short: Some("Stream Prefill"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: None,
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::EXPERIMENTAL,
        requires: [TimeToFirstToken, StreamSetupLatency],
    },
    metric! {
        tag: AccuracyCorrect,
        header: "Accuracy Correct",
        short: Some("Correct"),
        hide_unit: false,
        unit: Ratio,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Injected(Producer::Retired),
        applies: Capabilities::empty(),
        flags: MetricFlags::INTERNAL,
        requires: [],
    },
    metric! {
        tag: AccuracyUnparsed,
        header: "Accuracy Unparsed",
        short: Some("Unparsed"),
        hide_unit: false,
        unit: Ratio,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Injected(Producer::Retired),
        applies: Capabilities::empty(),
        flags: MetricFlags::INTERNAL,
        requires: [],
    },
    metric! {
        tag: AudioDuration,
        header: "Audio Duration",
        short: Some("Audio Dur"),
        hide_unit: false,
        unit: Second,
        display_unit: None,
        order: Some(870),
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::AUDIO_INPUT,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NumImages,
        header: "Number of Images",
        short: Some("Num Images"),
        hide_unit: false,
        unit: Image,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ImageThroughput,
        header: "Image Throughput",
        short: Some("Image Throughput"),
        hide_unit: false,
        unit: ImagesPerSecond,
        display_unit: None,
        order: Some(860),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::IMAGE_INPUT,
        // The oracle's `ImageThroughputMetric` carries `LARGER_IS_BETTER`.
        // Without it `--goodput image_throughput:<N>` compares the wrong way
        // (`<=` instead of `>=`), so a run's best records count as failures.
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [NumImages, RequestLatency],
    },
    metric! {
        tag: ImageLatency,
        header: "Image Latency",
        short: Some("Image Latency"),
        hide_unit: false,
        unit: MillisecondsPerImage,
        display_unit: None,
        order: Some(861),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::NONE,
        requires: [NumImages, RequestLatency],
    },
    metric! {
        tag: TotalNumImages,
        header: "Total Number of Images",
        short: Some("Total Images"),
        hide_unit: false,
        unit: Image,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [NumImages],
    },
    metric! {
        tag: ImageSamplesPerSecond,
        header: "Image Samples Per Second",
        short: Some("Img/s"),
        hide_unit: false,
        unit: ImagesPerSecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalNumImages, BenchmarkDuration],
    },
    metric! {
        tag: VideoInferenceTime,
        header: "Video Inference Time",
        short: Some("Inference Time"),
        hide_unit: false,
        unit: Second,
        display_unit: Some(Unit::Millisecond),
        order: Some(310),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::VIDEO_OUTPUT,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: VideoPeakMemory,
        header: "Video Peak Memory",
        short: Some("Peak Memory"),
        hide_unit: false,
        unit: Megabyte,
        display_unit: None,
        order: Some(311),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::VIDEO_OUTPUT,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqBlocked,
        header: "HTTP Blocked",
        short: Some("Blocked"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2000),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqDnsLookup,
        header: "HTTP DNS Lookup",
        short: Some("DNS"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2010),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqConnecting,
        header: "HTTP Connecting",
        short: Some("Connecting"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2020),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqSending,
        header: "HTTP Sending",
        short: Some("Sending"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2030),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqWaiting,
        header: "HTTP Waiting (TTFB)",
        short: Some("TTFB"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2040),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqReceiving,
        header: "HTTP Receiving",
        short: Some("Receiving"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2050),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqDuration,
        header: "HTTP Duration (excl. conn)",
        short: Some("Dur (excl)"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2120),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqConnectionReused,
        header: "HTTP Connection Reused",
        short: Some("Conn Reused"),
        hide_unit: false,
        unit: Ratio,
        display_unit: None,
        order: Some(2060),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        // Per request this is 1 when the connection came from the pool and 0
        // when a new one was opened, so the summary `avg` is the fraction of
        // requests that reused a connection: higher is better. Without the
        // flag the catalog default (smaller-is-better) reported improved
        // keep-alive reuse as a regression in `compare` and inverted the
        // direction of an SLO threshold on the metric.
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: HttpReqDataSent,
        header: "HTTP Data Sent",
        short: Some("Sent"),
        hide_unit: false,
        unit: Byte,
        display_unit: Some(Unit::Kilobyte),
        order: Some(2070),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqDataReceived,
        header: "HTTP Data Received",
        short: Some("Received"),
        hide_unit: false,
        unit: Byte,
        display_unit: Some(Unit::Kilobyte),
        order: Some(2090),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqChunksSent,
        header: "HTTP Chunks Sent",
        short: Some("Chunks Sent"),
        hide_unit: false,
        unit: Count,
        display_unit: None,
        order: Some(2080),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqChunksReceived,
        header: "HTTP Chunks Received",
        short: Some("Chunks Recv"),
        hide_unit: false,
        unit: Count,
        display_unit: None,
        order: Some(2100),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: HttpReqConnectionOverhead,
        header: "HTTP Connection Overhead",
        short: Some("Conn Overhead"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2110),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [HttpReqBlocked, HttpReqDnsLookup, HttpReqConnecting],
    },
    metric! {
        tag: HttpReqTotal,
        header: "HTTP Total Time",
        short: Some("Total"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(2130),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::HTTP_TRACE,
        flags: MetricFlags::NONE,
        requires: [
            HttpReqBlocked,
            HttpReqDnsLookup,
            HttpReqConnecting,
            HttpReqSending,
            HttpReqWaiting,
            HttpReqReceiving
        ],
    },
    metric! {
        tag: EffectiveLatency,
        header: "Effective Latency (CO-aware)",
        short: Some("Eff Latency"),
        hide_unit: false,
        unit: Millisecond,
        display_unit: None,
        order: Some(3009),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::INTERNAL.union(MetricFlags::SUMMARY_VISIBLE),
        requires: [RequestLatency],
    },
    metric! {
        tag: CreditToStartLatency,
        header: "Credit-to-Start Latency",
        short: Some("Credit To Start"),
        hide_unit: false,
        unit: Millisecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::INTERNAL.union(MetricFlags::SUMMARY_VISIBLE),
        requires: [],
    },
    metric! {
        tag: EffectiveConcurrency,
        header: "Effective Concurrency",
        short: Some("Eff Concurrency"),
        hide_unit: false,
        unit: Request,
        display_unit: None,
        order: Some(3000),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: EffectiveDecodeThroughput,
        header: "Effective Decode Throughput",
        short: Some("Eff Decode"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3001),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::OUTPUT_TOKENS,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectivePrefillThroughput,
        header: "Effective Prefill Throughput",
        short: Some("Eff Prefill"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3002),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectiveDecodeConcurrency,
        header: "Effective Decode Concurrency",
        short: Some("Eff Decode Conc"),
        hide_unit: false,
        unit: Request,
        display_unit: None,
        order: Some(3003),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::OUTPUT_TOKENS,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: EffectivePrefillConcurrency,
        header: "Effective Prefill Concurrency",
        short: Some("Eff Prefill Conc"),
        hide_unit: false,
        unit: Request,
        display_unit: None,
        order: Some(3004),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: EffectiveTotalThroughput,
        header: "Effective Total Throughput",
        short: Some("Eff Total"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3005),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectiveDecodeThroughputPerUser,
        header: "Effective Decode Throughput Per User",
        short: Some("Eff Decode/User"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(3006),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::OUTPUT_TOKENS,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectivePrefillThroughputPerUser,
        header: "Effective Prefill Throughput Per User",
        short: Some("Eff Prefill/User"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(3007),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectiveImageSamplesPerSecond,
        header: "Effective Image Samples Per Second",
        short: Some("Eff Img/s"),
        hide_unit: false,
        unit: ImagesPerSecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: TokensInFlight,
        header: "Tokens In Flight",
        short: Some("Tokens In Flight"),
        hide_unit: false,
        unit: Token,
        display_unit: None,
        order: Some(3008),
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: ActiveDecodeThroughput,
        header: "Active Decode Throughput",
        short: Some("Active Decode"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3100),
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::OUTPUT_TOKENS,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: ActivePrefillThroughput,
        header: "Active Prefill Throughput",
        short: Some("Active Prefill"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3101),
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: ActiveDecodeThroughputPerUser,
        header: "Active Decode Throughput Per User",
        short: Some("Active Decode/User"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(3102),
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::OUTPUT_TOKENS,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: ActivePrefillThroughputPerUser,
        header: "Active Prefill Throughput Per User",
        short: Some("Active Prefill/User"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(3103),
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: ActiveImageSamplesPerSecond,
        header: "Active Image Samples Per Second",
        short: Some("Active Img/s"),
        hide_unit: false,
        unit: ImagesPerSecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: EffectiveImageSamplesPerSecondPerUser,
        header: "Effective Image Samples Per Second Per User",
        short: Some("Eff Img/s/User"),
        hide_unit: false,
        unit: ImagesPerSecondPerUser,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Effective,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::IMAGE_INPUT,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: ActiveTotalThroughput,
        header: "Active Total Throughput",
        short: Some("Active Total"),
        hide_unit: false,
        unit: TokensPerSecond,
        display_unit: None,
        order: Some(3104),
        group: MetricConsoleGroup::Active,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::SweepLine),
        applies: Capabilities::TOKENIZES_INPUT.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS.union(MetricFlags::LARGER_IS_BETTER),
        requires: [],
    },
    metric! {
        tag: TimeToLastRoundTrip,
        header: "Time to Last Round Trip",
        short: Some("Last Round Trip"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(220),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AverageRoundTripTime,
        header: "Average Round Trip Time",
        short: Some("Avg Round Trip"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(230),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: SpecDecodeAcceptanceLength,
        header: "Acceptance Length",
        short: Some("Acceptance Length"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: Some(5000),
        group: MetricConsoleGroup::SpecDecode,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: SpecDecodeTokenWeightedAcceptanceLength,
        header: "Token-Weighted Acceptance Length",
        short: Some("Token-Wtd Accept Len"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: Some(5010),
        group: MetricConsoleGroup::SpecDecode,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalAcceptedDraftTokens, TotalSpecDecodeSteps],
    },
    metric! {
        tag: SpecDecodeDraftAcceptanceRate,
        header: "Draft Acceptance Rate",
        short: Some("Draft Accept Rate"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: Some(5020),
        group: MetricConsoleGroup::SpecDecode,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: SpecDecodeOverallDraftAcceptanceRate,
        header: "Overall Draft Acceptance Rate",
        short: Some("Overall Draft Accept Rate"),
        hide_unit: true,
        unit: Percent,
        display_unit: None,
        order: Some(5025),
        group: MetricConsoleGroup::SpecDecode,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [TotalAcceptedDraftTokens, TotalDraftTokens],
    },
    metric! {
        tag: SpecDecodeAcceptedPerVerified,
        header: "Accepted per Verified",
        short: Some("Accepted / Verified"),
        hide_unit: true,
        unit: Ratio,
        display_unit: None,
        order: Some(5030),
        group: MetricConsoleGroup::SpecDecode,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: SpecDecodeSteps,
        header: "Spec Decode Steps",
        short: Some("Spec Decode Steps"),
        hide_unit: true,
        unit: Count,
        display_unit: None,
        order: Some(5040),
        group: MetricConsoleGroup::SpecDecode,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: SpecDecodeAcceptedDraftTokens,
        header: "Accepted Draft Tokens",
        short: Some("Accepted Draft"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(5050),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: SpecDecodeDraftTokens,
        header: "Draft Tokens",
        short: Some("Draft Tokens"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(5060),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: TotalSpecDecodeSteps,
        header: "Total Spec Decode Steps",
        short: Some("Total Spec Decode Steps"),
        hide_unit: true,
        unit: Count,
        display_unit: None,
        order: Some(5140),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [SpecDecodeSteps],
    },
    metric! {
        tag: TotalAcceptedDraftTokens,
        header: "Total Accepted Draft Tokens",
        short: Some("Total Accepted Draft"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(5150),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [SpecDecodeAcceptedDraftTokens],
    },
    metric! {
        tag: TotalDraftTokens,
        header: "Total Draft Tokens",
        short: Some("Total Draft"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(5160),
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [SpecDecodeDraftTokens],
    },
    metric! {
        tag: ToolCallCount,
        header: "Tool Calls",
        short: Some("Tool Calls"),
        hide_unit: false,
        unit: Count,
        display_unit: None,
        order: Some(145),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOOL_CALLS,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ToolPayloadTokens,
        header: "Tool Payload Tokens",
        short: Some("Tool Payload Tokens"),
        hide_unit: true,
        unit: Token,
        display_unit: None,
        order: Some(146),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::TOOL_CALLS
            .union(Capabilities::RECORD_PRODUCED_TOKENS)
            .union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: TheoreticalPrefixCacheHit,
        header: "Theoretical Prefix Cache Hit",
        short: Some("Prefix Cache Hit"),
        hide_unit: false,
        unit: Percent,
        display_unit: None,
        order: Some(147),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Aggregate,
        agg: None,
        source: MetricSource::Injected(Producer::AgentX),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: AverageGpuPower,
        header: "Average GPU Power",
        short: Some("Avg GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(904),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: EnergyDelayProduct,
        header: "Energy Delay Product",
        short: Some("Energy-Delay Product"),
        hide_unit: false,
        unit: JouleSecond,
        display_unit: None,
        order: Some(905),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: PerformancePerWatt,
        header: "Performance per Watt",
        short: Some("Perf/Watt"),
        hide_unit: false,
        unit: RequestsPerSecondPerWatt,
        display_unit: None,
        order: Some(906),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: OutputTpsPerWatt,
        header: "Output Tokens per Second per Watt",
        short: Some("Output TPS/Watt"),
        hide_unit: false,
        unit: TokensPerSecondPerWatt,
        display_unit: None,
        order: Some(907),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: GoodputPerWatt,
        header: "Goodput per Watt",
        short: Some("Goodput/Watt"),
        hide_unit: false,
        unit: GoodputPerWatt,
        display_unit: None,
        order: Some(908),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: EnergyPerTotalToken,
        header: "Energy per Total Token",
        short: Some("Energy/Total Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(909),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: EnergyPerOutputToken,
        header: "Energy per Output Token",
        short: Some("Energy/Output Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(910),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: EnergyPerRequest,
        header: "Energy per Request",
        short: Some("Energy/Request"),
        hide_unit: false,
        unit: JoulesPerRequest,
        display_unit: None,
        order: Some(911),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ContextOverflowCount,
        header: "Context Overflow Count",
        short: Some("Ctx Overflow"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::UNSUCCESSFUL,
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: ReplaySendScheduleOffset,
        header: "Replay Send Schedule Offset",
        short: Some("Sched Offset"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::FIXED_SCHEDULE,
        flags: MetricFlags::INTERNAL,
        requires: [],
    },
    metric! {
        tag: ReplaySchedLagP50,
        header: "Replay Schedule Lag p50",
        short: Some("Sched Lag p50"),
        hide_unit: false,
        // Reference unit is ms: the analyzer divides the ns percentile by
        // 1e6 once, with no later display conversion.
        unit: Millisecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::ReplaySchedLag),
        applies: Capabilities::FIXED_SCHEDULE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ReplaySchedLagP90,
        header: "Replay Schedule Lag p90",
        short: Some("Sched Lag p90"),
        hide_unit: false,
        // Reference unit is ms: the analyzer divides the ns percentile by
        // 1e6 once, with no later display conversion.
        unit: Millisecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::ReplaySchedLag),
        applies: Capabilities::FIXED_SCHEDULE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ReplaySchedLagP99,
        header: "Replay Schedule Lag p99",
        short: Some("Sched Lag p99"),
        hide_unit: false,
        // Reference unit is ms: the analyzer divides the ns percentile by
        // 1e6 once, with no later display conversion.
        unit: Millisecond,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::ReplaySchedLag),
        applies: Capabilities::FIXED_SCHEDULE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: ReplaySchedDegraded,
        header: "Replay Schedule Degraded",
        short: Some("Sched Degraded"),
        hide_unit: false,
        unit: Count,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::ReplaySchedLag),
        applies: Capabilities::FIXED_SCHEDULE,
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaEnergyDelayProduct,
        header: "Energy Delay Product",
        short: Some("NVIDIA Energy-Delay Product"),
        hide_unit: false,
        unit: JouleSecond,
        display_unit: None,
        order: Some(700),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaPerformancePerWatt,
        header: "Performance per Watt",
        short: Some("NVIDIA Perf/Watt"),
        hide_unit: false,
        unit: RequestsPerSecondPerWatt,
        display_unit: None,
        order: Some(710),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: NvidiaOutputTpsPerWatt,
        header: "Output Tokens per Second per Watt",
        short: Some("NVIDIA Output TPS/Watt"),
        hide_unit: false,
        unit: TokensPerSecondPerWatt,
        display_unit: None,
        order: Some(712),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: NvidiaGoodputPerWatt,
        header: "Goodput per Watt",
        short: Some("NVIDIA Goodput/Watt"),
        hide_unit: false,
        unit: GoodputPerWatt,
        display_unit: None,
        order: Some(714),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: NvidiaAverageGpuPower,
        header: "Average GPU Power",
        short: Some("NVIDIA Avg GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(720),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaTotalGpuEnergy,
        header: "Total GPU Energy",
        short: Some("NVIDIA GPU Energy"),
        hide_unit: false,
        unit: Joule,
        display_unit: None,
        order: Some(730),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaTotalGpuPower,
        header: "Total GPU Power",
        short: Some("NVIDIA GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(740),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaEnergyPerTotalToken,
        header: "Energy per Total Token",
        short: Some("NVIDIA Energy/Total Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(745),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaEnergyPerOutputToken,
        header: "Energy per Output Token",
        short: Some("NVIDIA Energy/Output Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(750),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaEnergyPerRequest,
        header: "Energy per Request",
        short: Some("NVIDIA Energy/Request"),
        hide_unit: false,
        unit: JoulesPerRequest,
        display_unit: None,
        order: Some(755),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: NvidiaOutputTokensPerJoule,
        header: "Output Tokens per Joule",
        short: Some("NVIDIA Tokens/Joule"),
        hide_unit: false,
        unit: TokensPerJoule,
        display_unit: None,
        order: Some(760),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: NvidiaEnergyPerUser,
        header: "Energy per User",
        short: Some("NVIDIA Energy/User"),
        hide_unit: false,
        unit: JoulesPerUser,
        display_unit: None,
        order: Some(765),
        group: MetricConsoleGroup::GpuPowerEfficiencyNvidia,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdEnergyDelayProduct,
        header: "Energy Delay Product",
        short: Some("AMD Energy-Delay Product"),
        hide_unit: false,
        unit: JouleSecond,
        display_unit: None,
        order: Some(800),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdPerformancePerWatt,
        header: "Performance per Watt",
        short: Some("AMD Perf/Watt"),
        hide_unit: false,
        unit: RequestsPerSecondPerWatt,
        display_unit: None,
        order: Some(810),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: AmdOutputTpsPerWatt,
        header: "Output Tokens per Second per Watt",
        short: Some("AMD Output TPS/Watt"),
        hide_unit: false,
        unit: TokensPerSecondPerWatt,
        display_unit: None,
        order: Some(812),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: AmdGoodputPerWatt,
        header: "Goodput per Watt",
        short: Some("AMD Goodput/Watt"),
        hide_unit: false,
        unit: GoodputPerWatt,
        display_unit: None,
        order: Some(814),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: AmdAverageGpuPower,
        header: "Average GPU Power",
        short: Some("AMD Avg GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(820),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdTotalGpuEnergy,
        header: "Total GPU Energy",
        short: Some("AMD GPU Energy"),
        hide_unit: false,
        unit: Joule,
        display_unit: None,
        order: Some(830),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdTotalGpuPower,
        header: "Total GPU Power",
        short: Some("AMD GPU Power"),
        hide_unit: false,
        unit: Watt,
        display_unit: None,
        order: Some(840),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdEnergyPerTotalToken,
        header: "Energy per Total Token",
        short: Some("AMD Energy/Total Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(845),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdEnergyPerOutputToken,
        header: "Energy per Output Token",
        short: Some("AMD Energy/Output Token"),
        hide_unit: false,
        unit: MillijoulesPerToken,
        display_unit: None,
        order: Some(850),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdEnergyPerRequest,
        header: "Energy per Request",
        short: Some("AMD Energy/Request"),
        hide_unit: false,
        unit: JoulesPerRequest,
        display_unit: None,
        order: Some(855),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: AmdOutputTokensPerJoule,
        header: "Output Tokens per Joule",
        short: Some("AMD Tokens/Joule"),
        hide_unit: false,
        unit: TokensPerJoule,
        display_unit: None,
        order: Some(860),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::RECORD_PRODUCED_TOKENS.union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [],
    },
    metric! {
        tag: AmdEnergyPerUser,
        header: "Energy per User",
        short: Some("AMD Energy/User"),
        hide_unit: false,
        unit: JoulesPerUser,
        display_unit: None,
        order: Some(865),
        group: MetricConsoleGroup::GpuPowerEfficiencyAmd,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::GpuTelemetry),
        applies: Capabilities::empty(),
        flags: MetricFlags::NONE,
        requires: [],
    },
    metric! {
        tag: FullDecodeDuration,
        header: "Full Decode Duration",
        short: Some("Full Decode Duration"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(360),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [TimeToFirstToken],
    },
    metric! {
        tag: FullResponseInterTokenLatency,
        header: "Full-Response Inter Token Latency",
        short: Some("Full-Response ITL"),
        hide_unit: false,
        unit: Nanosecond,
        display_unit: Some(Unit::Millisecond),
        order: Some(410),
        group: MetricConsoleGroup::Default,
        value: Int,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS,
        requires: [FullDecodeDuration, OutputSequenceLength],
    },
    metric! {
        tag: FullResponseOutputTokenThroughputPerUser,
        header: "Full-Response Output Token Throughput Per User",
        short: Some("Full Output TPS/User"),
        hide_unit: true,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: Some(520),
        group: MetricConsoleGroup::Default,
        value: Float,
        kind: Record,
        agg: None,
        source: MetricSource::Computed,
        applies: Capabilities::STREAMING.union(Capabilities::RECORD_PRODUCED_TOKENS).union(Capabilities::OUTPUT_TOKENS),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [FullResponseInterTokenLatency],
    },
    metric! {
        tag: E2eNormalizedInteractivityP75,
        header: "E2E Normalized Interactivity p75",
        short: Some("E2E Norm Intvty p75"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::E2eNormalizedInteractivity),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [RequestLatency, OutputSequenceLength],
    },
    metric! {
        tag: E2eNormalizedInteractivityP90,
        header: "E2E Normalized Interactivity p90",
        short: Some("E2E Norm Intvty p90"),
        hide_unit: false,
        unit: TokensPerSecondPerUser,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Float,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::E2eNormalizedInteractivity),
        applies: Capabilities::empty(),
        flags: MetricFlags::LARGER_IS_BETTER,
        requires: [RequestLatency, OutputSequenceLength],
    },
    metric! {
        tag: NetworkAdjustedClampedRecords,
        header: "Network Adjusted Clamped Records",
        short: Some("Net-Adj Clamped"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: None,
        group: MetricConsoleGroup::None,
        value: Int,
        kind: Derived,
        agg: None,
        source: MetricSource::Injected(Producer::NetworkRtt),
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
    metric! {
        tag: SpecDecodeZeroStepRequests,
        header: "Zero-Step Requests",
        short: Some("Zero-Step Requests"),
        hide_unit: true,
        unit: Request,
        display_unit: None,
        order: Some(5045),
        group: MetricConsoleGroup::SpecDecode,
        value: Int,
        kind: Aggregate,
        agg: Some(AggregationKind::Sum),
        source: MetricSource::Computed,
        applies: Capabilities::empty(),
        flags: MetricFlags::NO_INDIVIDUAL_RECORDS,
        requires: [],
    },
]);

// Declaration order is not identity. Build the dense hot-path table by stable
// tag id, and reject duplicate/missing rows during const evaluation.
const fn index_catalog(rows: [MetricSpec; MetricTagId::COUNT]) -> [MetricSpec; MetricTagId::COUNT] {
    let mut indexed = rows;
    let mut seen = [false; MetricTagId::COUNT];
    let mut i = 0;
    while i < rows.len() {
        let id = rows[i].tag.index();
        assert!(
            id < MetricTagId::COUNT,
            "metric id outside dense storage range"
        );
        assert!(!seen[id], "duplicate metric catalog identity");
        seen[id] = true;
        indexed[id] = rows[i];
        i += 1;
    }
    indexed
}

/// Returns the [`Definition`] for `tag` in O(1).
///
/// Const evaluation places every declaration at its explicit stable numeric id
/// and rejects duplicate/missing identities, so declaration order is irrelevant.
pub const fn metric_definition(tag: MetricTagId) -> &'static Definition {
    &CATALOG[tag.index()].def
}

/// Looks up a catalog spec in O(1).
///
/// Total for the same reason [`metric_definition`] is: const evaluation checks
/// unique, complete stable-id coverage.
pub const fn spec_for(tag: MetricTagId) -> &'static MetricSpec {
    &CATALOG[tag.index()]
}

/// Schema version of the per-record artifact family (`records.jsonl` rows and
/// the `profile_export.parquet` columnar projection of the same records).
///
/// The Parquet writer stamps it as the `aiperf.schema_version` file metadata;
/// the JSONL rows carry no stamp of their own (byte-stable lines). It lives
/// here — next to [`record_metric_columns`], the other half of the shared
/// per-record contract — because `aiperf_results::records` and
/// `aiperf_results::export::parquet` both already depend on this crate ungated.
///
/// Native token in the `aiperf-<family>.vN` style (as `aiperf-records.v6`); the
/// upstream Python oracle has no per-record Parquet surface, so there is no
/// oracle token to inherit. Bump the `vN` suffix whenever the record-row field
/// set changes. The records crate's cross-artifact drift test locks the sorted
/// field-set digest by version, so changing both projections still requires a
/// bump.
pub const RECORDS_SCHEMA_VERSION: &str = "aiperf-records.v6";

/// Version of the metric-definition catalog and the values it defines.
///
/// Stamped into the hosted (AISim) report beside the AIPerf library and embed
/// contract versions, so two predictions computed from different metric
/// definitions can be told apart even when their AIPerf versions coincide. It
/// names the definitions, not an artifact field set: [`RECORDS_SCHEMA_VERSION`]
/// separately versions the per-record projection.
///
/// Native token in the `aiperf-<family>.vN` style. Bump the `vN` suffix
/// whenever a definition's identity or metadata changes.
/// `catalog_identity_matches_the_source_grounded_snapshot` locks the
/// corresponding catalog fingerprint and must be re-audited in the same
/// change; never bump this token to bless a definition change that was not
/// re-audited.
pub const METRIC_DEFINITIONS_VERSION: &str = "aiperf-metric-definitions.v1";

/// One per-request metric exposed as a column in a per-record artifact (the
/// Parquet sidecar and the records CSV): the metric tag, its human display
/// header, and its constant display unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordMetricColumn {
    /// Metric tag — the machine key (Parquet column name, JSONL metric key).
    pub tag: String,
    /// Human display header (e.g. `Request Latency`), used by the records CSV.
    pub header: String,
    /// Constant display unit (e.g. `ms`, `tokens`, `tokens/sec`).
    pub unit: String,
}

impl RecordMetricColumn {
    /// The records-CSV column name: `{header} ({unit})`. The unit is omitted when it
    /// is empty or `count`/`requests` (case-insensitive), and the parenthesized
    /// unit stands alone when the header is empty.
    pub fn csv_display_name(&self) -> String {
        let lower = self.unit.to_ascii_lowercase();
        if self.unit.is_empty() || lower == "count" || lower == "requests" {
            self.header.clone()
        } else if self.header.is_empty() {
            format!("({})", self.unit)
        } else {
            format!("{} ({})", self.header, self.unit)
        }
    }
}

/// The run policy that selects the per-record metric projection shared by
/// the JSONL, CSV, Parquet and `outputs.json` record artifacts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordMetricPolicy {
    /// Developer-gated visibility for internal and experimental metrics.
    pub visibility: MetricVisibility,
    /// Whether the run configures SLOs, which admits `good_request_count`.
    pub has_slos: bool,
}

impl RecordMetricPolicy {
    /// The policy of a resolved metrics configuration.
    pub fn of(config: &crate::model::metrics::accumulator::MetricsConfig) -> Self {
        Self {
            visibility: config.visibility,
            has_slos: !config.slos.is_empty(),
        }
    }

    /// Whether `spec` is a per-record metric this run projects.
    pub fn admits(&self, spec: &MetricSpec) -> bool {
        spec.is_per_record()
            && !spec
                .flags
                .intersects(MetricFlags::record_exclusion(self.visibility))
            && (self.has_slos || !spec.requires_slos())
    }
}

/// The ordered per-request metric columns: every per-record metric
/// ([`MetricSpec::is_per_record`]) the run's [`RecordMetricPolicy`] admits, in
/// catalog order.
///
/// The filter matches the per-record JSONL projection, so Parquet/CSV columns
/// line up exactly with JSONL keys. Deriving from the static catalog keeps the
/// column set deterministic for a given run policy. The unit is the metric's
/// display unit (`display_unit` falling back to `unit`).
pub fn record_metric_columns(policy: RecordMetricPolicy) -> Vec<RecordMetricColumn> {
    CATALOG
        .iter()
        .filter(|spec| policy.admits(spec))
        .map(|spec| RecordMetricColumn {
            tag: spec.tag.as_str().to_string(),
            header: spec.header().to_string(),
            unit: spec
                .display_unit()
                .unwrap_or(spec.unit())
                .as_str()
                .to_string(),
        })
        .collect()
}

/// Validates catalog uniqueness, dependency resolution, tier rules, and acyclicity.
pub fn validate_catalog() -> Result<Vec<MetricTagId>, String> {
    let mut seen = BTreeSet::new();
    let by_tag: HashMap<MetricTagId, &MetricSpec> = CATALOG
        .iter()
        .map(|spec| {
            if !seen.insert(spec.tag) {
                return Err(format!("duplicate metric tag {}", spec.tag));
            }
            Ok((spec.tag, spec))
        })
        .collect::<Result<_, _>>()?;

    let mut graph = DiGraphMap::<MetricTagId, ()>::new();
    for spec in CATALOG.iter() {
        graph.add_node(spec.tag);
        for required in spec.required {
            let required_spec = by_tag
                .get(required)
                .ok_or_else(|| format!("{} requires missing {}", spec.tag, required))?;
            match spec.kind {
                MetricType::Record if required_spec.kind != MetricType::Record => {
                    return Err(format!(
                        "record metric {} cannot require {}",
                        spec.tag, required
                    ));
                }
                MetricType::Aggregate if required_spec.kind == MetricType::Derived => {
                    return Err(format!(
                        "aggregate metric {} cannot require derived {}",
                        spec.tag, required
                    ));
                }
                MetricType::Derived | MetricType::Aggregate | MetricType::Record => {}
            }
            graph.add_edge(*required, spec.tag, ());
        }
    }
    toposort(&graph, None).map_err(|cycle| format!("catalog cycle at {}", cycle.node_id()))
}

#[cfg(test)]
mod tests {
    use super::{
        CATALOG, METRIC_DEFINITIONS_VERSION, MetricFlags, index_catalog, metric_definition,
        spec_for, validate_catalog,
    };
    use crate::model::report::metric_tag::MetricTagId;

    fn catalog_fingerprint() -> u64 {
        fn feed(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes.iter().copied().chain([0xff]) {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x100000001b3);
            }
        }

        let mut specs = CATALOG.iter().collect::<Vec<_>>();
        specs.sort_by_key(|spec| spec.tag.as_str());
        let mut hash = 0xcbf29ce484222325;
        for spec in specs {
            feed(&mut hash, spec.tag.as_str().as_bytes());
            feed(&mut hash, spec.def.header.as_bytes());
            feed(&mut hash, spec.def.short_header.unwrap_or("").as_bytes());
            feed(
                &mut hash,
                spec.def.short_header_hide_unit.to_string().as_bytes(),
            );
            feed(&mut hash, format!("{:?}", spec.def.unit).as_bytes());
            feed(&mut hash, format!("{:?}", spec.def.display_unit).as_bytes());
            feed(
                &mut hash,
                format!("{:?}", spec.def.display_order).as_bytes(),
            );
            feed(&mut hash, spec.flags.bits().to_string().as_bytes());
            feed(&mut hash, spec.applies.bits().to_string().as_bytes());
            feed(&mut hash, format!("{:?}", spec.source).as_bytes());
            feed(&mut hash, format!("{:?}", spec.console_group).as_bytes());
            feed(
                &mut hash,
                format!("{:?}", spec.def.larger_is_better).as_bytes(),
            );
            for dependency in spec.required {
                feed(&mut hash, dependency.as_str().as_bytes());
            }
            feed(&mut hash, format!("{:?}", spec.def.value_type).as_bytes());
            feed(&mut hash, format!("{:?}", spec.kind).as_bytes());
            feed(&mut hash, format!("{:?}", spec.aggregation).as_bytes());
        }
        hash
    }

    /// The surviving bit positions are a stored contract: `MetricFlags` is a
    /// `u64` bitset the catalog rows spell by name, and bits 0-3 stay reserved
    /// rather than renumbered.
    #[test]
    fn metric_flags_preserve_their_reserved_bit_positions() {
        assert_eq!(MetricFlags::LARGER_IS_BETTER.bits(), 1 << 4);
        assert_eq!(MetricFlags::INTERNAL.bits(), 1 << 5);
        assert_eq!(MetricFlags::EXPERIMENTAL.bits(), 1 << 9);
        assert_eq!(MetricFlags::NO_INDIVIDUAL_RECORDS.bits(), 1 << 11);
        assert_eq!(
            MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS.bits(),
            1 << 17
        );
        // The oracle's `MetricFlags.DISABLE_ON_ACCURACY` bit at the pinned
        // revision, so the two implementations name the same flag.
        assert_eq!(MetricFlags::DISABLE_ON_ACCURACY.bits(), 1 << 19);
    }

    #[test]
    fn catalog_has_unique_acyclic_resolved_dependencies() {
        let order = validate_catalog().unwrap();
        assert_eq!(CATALOG.len(), 187);
        assert!(order.contains(&MetricTagId::RequestLatency));
        assert!(
            CATALOG
                .iter()
                .any(|spec| spec.tag == MetricTagId::GoodRequestFraction)
        );
    }

    #[test]
    fn spec_decode_catalog_contract_is_canonical() {
        let grouped = [
            MetricTagId::SpecDecodeAcceptanceLength,
            MetricTagId::SpecDecodeTokenWeightedAcceptanceLength,
            MetricTagId::SpecDecodeDraftAcceptanceRate,
            MetricTagId::SpecDecodeOverallDraftAcceptanceRate,
            MetricTagId::SpecDecodeAcceptedPerVerified,
            MetricTagId::SpecDecodeSteps,
        ];
        for tag in grouped {
            assert_eq!(
                spec_for(tag).console_group,
                super::MetricConsoleGroup::SpecDecode
            );
        }
        for tag in [
            MetricTagId::SpecDecodeAcceptedDraftTokens,
            MetricTagId::SpecDecodeDraftTokens,
            MetricTagId::TotalSpecDecodeSteps,
            MetricTagId::TotalAcceptedDraftTokens,
            MetricTagId::TotalDraftTokens,
        ] {
            assert_eq!(spec_for(tag).console_group, super::MetricConsoleGroup::None);
        }
        assert_eq!(MetricTagId::COUNT, 187);
    }

    /// Ports Python's per-vendor energy-efficiency fan-out (`_VENDOR_METRICS`,
    /// spelled in the power-efficiency metric types): every one of the twelve
    /// energy-efficiency metrics exists in an `nvidia_`- and an
    /// `amd_`-prefixed variant, so a mixed NVIDIA+AMD host reports each vendor
    /// separately instead of one blended scalar. Each vendor row must carry the
    /// same unit, value type, and `applies:` capability contract as the
    /// vendor-neutral row it mirrors -- they are the same quantity, scoped to
    /// one vendor's devices.
    #[test]
    fn per_vendor_energy_families_mirror_the_vendor_neutral_family() {
        for (neutral, nvidia, amd) in [
            (
                MetricTagId::TotalGpuPower,
                MetricTagId::NvidiaTotalGpuPower,
                MetricTagId::AmdTotalGpuPower,
            ),
            (
                MetricTagId::AverageGpuPower,
                MetricTagId::NvidiaAverageGpuPower,
                MetricTagId::AmdAverageGpuPower,
            ),
            (
                MetricTagId::TotalGpuEnergy,
                MetricTagId::NvidiaTotalGpuEnergy,
                MetricTagId::AmdTotalGpuEnergy,
            ),
            (
                MetricTagId::OutputTokensPerJoule,
                MetricTagId::NvidiaOutputTokensPerJoule,
                MetricTagId::AmdOutputTokensPerJoule,
            ),
            (
                MetricTagId::EnergyPerOutputToken,
                MetricTagId::NvidiaEnergyPerOutputToken,
                MetricTagId::AmdEnergyPerOutputToken,
            ),
            (
                MetricTagId::EnergyPerTotalToken,
                MetricTagId::NvidiaEnergyPerTotalToken,
                MetricTagId::AmdEnergyPerTotalToken,
            ),
            (
                MetricTagId::EnergyPerRequest,
                MetricTagId::NvidiaEnergyPerRequest,
                MetricTagId::AmdEnergyPerRequest,
            ),
            (
                MetricTagId::EnergyPerUser,
                MetricTagId::NvidiaEnergyPerUser,
                MetricTagId::AmdEnergyPerUser,
            ),
            (
                MetricTagId::EnergyDelayProduct,
                MetricTagId::NvidiaEnergyDelayProduct,
                MetricTagId::AmdEnergyDelayProduct,
            ),
            (
                MetricTagId::PerformancePerWatt,
                MetricTagId::NvidiaPerformancePerWatt,
                MetricTagId::AmdPerformancePerWatt,
            ),
            (
                MetricTagId::OutputTpsPerWatt,
                MetricTagId::NvidiaOutputTpsPerWatt,
                MetricTagId::AmdOutputTpsPerWatt,
            ),
            (
                MetricTagId::GoodputPerWatt,
                MetricTagId::NvidiaGoodputPerWatt,
                MetricTagId::AmdGoodputPerWatt,
            ),
        ] {
            assert_eq!(nvidia.as_str(), format!("nvidia_{}", neutral.as_str()));
            assert_eq!(amd.as_str(), format!("amd_{}", neutral.as_str()));
            let base = spec_for(neutral);
            for vendor in [nvidia, amd] {
                let spec = spec_for(vendor);
                assert_eq!(spec.unit(), base.unit(), "{vendor:?} unit");
                assert_eq!(spec.def.value_type, base.def.value_type, "{vendor:?} value");
                assert_eq!(spec.applies, base.applies, "{vendor:?} applies");
                assert_eq!(spec.flags, base.flags, "{vendor:?} flags");
                assert_eq!(spec.source, base.source, "{vendor:?} source");
                assert_eq!(spec.kind, base.kind, "{vendor:?} kind");
            }
        }
    }

    #[test]
    fn catalog_is_stable_id_indexed_regardless_of_declaration_order() {
        let mut reversed = CATALOG;
        reversed.reverse();
        let indexed = index_catalog(reversed);
        for (i, s) in indexed.iter().enumerate() {
            assert_eq!(s.tag.index(), i, "row {i} is {:?}", s.tag);
            assert_eq!(s.def.id, CATALOG[i].def.id);
        }
    }

    #[test]
    fn websocket_lag_tags_append_after_existing_dense_identities() {
        assert_eq!(
            MetricTagId::TimeToLastRoundTrip.index(),
            MetricTagId::ActiveTotalThroughput.index() + 1
        );
        assert_eq!(
            MetricTagId::AverageRoundTripTime.index(),
            MetricTagId::ActiveTotalThroughput.index() + 2
        );
    }

    #[test]
    fn metric_definition_matches_catalog() {
        for s in CATALOG.iter() {
            assert!(std::ptr::eq(metric_definition(s.tag), &s.def));
        }
        assert_eq!(
            metric_definition(MetricTagId::RequestLatency).id,
            MetricTagId::RequestLatency.as_str()
        );
    }

    /// Every injected metric names a live producer, and every metric the
    /// derived loop skips is injected.
    ///
    /// Pinning the per-producer counts makes a change to either side
    /// deliberate: a metric added by a new sidecar and forgotten in the
    /// derived loop's skip list would otherwise be silently overwritten.
    #[test]
    fn injected_metrics_name_their_producer() {
        use crate::model::metrics::MetricType;
        use crate::model::metrics::capabilities::MetricSource;
        use std::collections::BTreeMap;

        let mut by_producer: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for spec in CATALOG.iter() {
            if let MetricSource::Injected(producer) = spec.source {
                by_producer
                    .entry(format!("{producer:?}"))
                    .or_default()
                    .push(spec.def.id);
            }
        }

        assert_eq!(
            by_producer.get("GpuTelemetry").map(Vec::len),
            Some(36),
            "GPU telemetry injects total/average power, total energy, tokens/joule, \
             energy/user, energy-delay product, performance/output-tps/goodput per \
             watt, and energy per total/output token/request -- each in a \
             vendor-neutral, an `nvidia_`, and an `amd_` variant"
        );
        assert_eq!(
            by_producer.get("NetworkRtt").map(Vec::len),
            Some(5),
            "the RTT calibration injects network_rtt, the three network-adjusted \
             latencies, and the clamped-record count"
        );
        assert_eq!(
            by_producer.get("SweepLine").map(Vec::len),
            Some(17),
            "the sweep-line bundle injects the effective, active and in-flight curves"
        );
        assert_eq!(
            by_producer.get("Retired").map(Vec::len),
            Some(2),
            "accuracy.correct and accuracy.unparsed have no producer in this build \
             and are retained only to keep the wire ordinals stable"
        );
        assert_eq!(
            by_producer.get("AgentX").map(Vec::len),
            Some(1),
            "the AgentX prefix-cache accumulator injects the theoretical hit rate"
        );
        assert_eq!(
            by_producer.get("ReplaySchedLag").map(Vec::len),
            Some(4),
            "the replay-schedule-lag accumulator injects the p50/p90/p99 lag \
             percentiles and the degraded-request count"
        );
        assert_eq!(
            by_producer.get("E2eNormalizedInteractivity").map(Vec::len),
            Some(2),
            "the E2E normalized-interactivity analyzer injects the p75/p90 scalars"
        );

        // A derived metric that is also injected would be computed twice with
        // the injection winning by ordering accident.
        for spec in CATALOG.iter() {
            if spec.source.is_injected() {
                assert!(
                    spec.required.is_empty() || spec.kind == MetricType::Derived,
                    "{} is injected but declares record dependencies",
                    spec.def.id
                );
            }
        }
    }

    /// A report stamps this token, so it is a durable contract of its own: two
    /// reports that disagree on a definition must not claim the same version.
    /// The fingerprint test below is the re-audit gate; update both together.
    #[test]
    fn metric_definitions_version_is_pinned() {
        assert_eq!(
            METRIC_DEFINITIONS_VERSION, "aiperf-metric-definitions.v1",
            "bump in the same change that re-audits the catalog fingerprint"
        );
    }

    #[test]
    fn catalog_identity_matches_the_source_grounded_snapshot() {
        // Covers the 104 Python identities plus the native sweep identities.
        // Any intentional metadata change must be re-audited before updating this value.
        // Re-audited: `tool_call_count` and `tool_payload_tokens`
        // gained the `Capabilities::TOOL_CALLS` applicability gate; no other
        // row's metadata changed.
        // Re-audited for accuracy-mode suppression: `osl_mismatch_diff_pct` and
        // `osl_mismatch_count` gained `MetricFlags::DISABLE_ON_ACCURACY`, the
        // oracle's `MetricFlags.DISABLE_ON_ACCURACY` on both rows; no other
        // row's metadata changed.
        // Re-audited for oracle direction parity: `goodput` and
        // `image_throughput` gained `MetricFlags::LARGER_IS_BETTER`, matching
        // the oracle's `GoodputMetric` and `ImageThroughputMetric`; no other
        // row's metadata changed.
        // Re-audited for the direction sweep: `http_req_connection_reused`
        // gained `MetricFlags::LARGER_IS_BETTER` (the summary `avg` is the
        // fraction of requests that reused a pooled connection, so higher is
        // better); no other row's metadata changed.
        // Both sweeps landed together, so this value covers both.
        // Re-audited: one change gated completion usage
        // and discrepancy; another adds OUTPUT_TOKENS to the other five
        // output-side usage records and their five totals. No other row's metadata changed.
        // Re-audited for the usage-correctness parity fix: the six audio usage
        // rows (`usage_prompt_audio_tokens`, `usage_completion_audio_tokens`,
        // `usage_prompt_audio_seconds` and their totals) gained
        // `Capabilities::AUDIO_INPUT`, the oracle's `SUPPORTS_AUDIO_ONLY` filter
        // as pinned in `oracle_metric_order.json`; prompt usage keeps `USAGE`
        // only. No other row's metadata changed.
        // Re-audited: added `osl_mismatch_full_length_count` (id 186), the
        // oracle's `OSLMismatchFullLengthCountMetric`. It counts mismatches
        // whose `usage.completion_tokens` reached the requested length. No
        // other row's metadata changed.
        assert_eq!(catalog_fingerprint(), 16_454_424_425_164_526_732);
    }

    #[test]
    fn plot_direction_derives_from_larger_is_better() {
        // Direction is computed from the embedded definition's
        // `larger_is_better` flag.
        let bigger = spec_for(MetricTagId::OutputSequenceLength);
        assert!(bigger.def.larger_is_better);
        assert_eq!(
            super::plot_direction_for(&bigger.def),
            super::PlotMetricDirection::LargerIsBetter
        );

        let smaller = spec_for(MetricTagId::RequestLatency);
        assert!(!smaller.def.larger_is_better);
        assert_eq!(
            super::plot_direction_for(&smaller.def),
            super::PlotMetricDirection::SmallerIsBetter
        );

        // Per request this is 1 for a pooled connection and 0 for a new one, so
        // the run `avg` is the reuse fraction: an increase is an improvement.
        // Unflagged it read as a regression in `compare`.
        let reuse = spec_for(MetricTagId::HttpReqConnectionReused);
        assert!(reuse.def.larger_is_better);
        assert_eq!(
            super::plot_direction_for(&reuse.def),
            super::PlotMetricDirection::LargerIsBetter
        );
    }

    #[test]
    fn goodput_and_image_throughput_are_larger_is_better_like_the_oracle() {
        // The oracle's `GoodputMetric` (`goodput_metric.py`) and
        // `ImageThroughputMetric` (`image_metrics.py`) both carry
        // `MetricFlags.LARGER_IS_BETTER`. The flag is not cosmetic: it decides
        // `Definition::passes_threshold`'s comparison direction (so
        // `--goodput image_throughput:<N>` accepts records at or above the
        // threshold) and `compare`'s verdict direction (so a higher goodput is
        // an improvement, not a regression).
        for tag in [MetricTagId::Goodput, MetricTagId::ImageThroughput] {
            let spec = spec_for(tag);
            assert!(
                spec.flags.contains(MetricFlags::LARGER_IS_BETTER),
                "{} must be larger-is-better",
                tag.as_str()
            );
            assert!(spec.def.larger_is_better, "{}", tag.as_str());
            assert!(
                spec.def.passes_threshold(10.0, 5.0),
                "{} must accept a value above its threshold",
                tag.as_str()
            );
            assert!(
                !spec.def.passes_threshold(1.0, 5.0),
                "{} must reject a value below its threshold",
                tag.as_str()
            );
        }
    }

    #[test]
    fn metricspec_accessors_delegate_to_def() {
        let s = spec_for(MetricTagId::RequestLatency);
        assert_eq!(s.header(), s.def.header);
        assert_eq!(s.unit(), s.def.unit);
    }

    #[test]
    fn catalog_metadata_is_static_not_postmutated() {
        // OutputSequenceLength's value_type must be carried directly on `def`
        // by the folded construction (Int), not set by a post-pass.
        let s = spec_for(MetricTagId::OutputSequenceLength);
        assert_eq!(s.def.value_type, super::MetricValueType::Int);
        assert!(s.def.larger_is_better);
    }
}
