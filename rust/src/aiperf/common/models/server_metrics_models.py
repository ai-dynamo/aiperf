# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, ClassVar

from pydantic import BeforeValidator, Field, SerializeAsAny

from aiperf.common.enums import CreditPhase, PrometheusMetricType
from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel


@dataclass(frozen=True, slots=True)
class TimeRangeFilter:
    """Filter for selecting metrics within a specific time range.

    Immutable time range specification used throughout the metrics processing
    pipeline to exclude warmup and cooldown periods from statistics computation.

    Supports partial ranges (None on either end) for flexibility. Automatically
    validates that start < end to catch configuration errors early.

    Args:
        start_ns: Start of valid time range in nanoseconds (inclusive).
                 None means include from beginning of data collection.
        end_ns: End of valid time range in nanoseconds (inclusive).
               None means include to end of data collection.

    Raises:
        ValueError: If both bounds specified and start_ns >= end_ns
    """

    start_ns: int | None = None
    end_ns: int | None = None

    def __post_init__(self) -> None:
        """Validate that start_ns < end_ns if both are specified.

        Called automatically after dataclass initialization to ensure valid time range.

        Raises:
            ValueError: If start_ns >= end_ns (empty or reversed range)
        """
        if (
            self.start_ns is not None
            and self.end_ns is not None
            and self.start_ns >= self.end_ns
        ):
            raise ValueError(
                f"start_ns ({self.start_ns}) must be less than end_ns ({self.end_ns})"
            )


class BaseTimeslice(AIPerfBaseModel):
    """Base timeslice for server metrics.

    Timeslices represent fixed-duration windows of time for analyzing metrics.
    The `is_complete` flag indicates whether the timeslice covers a full duration
    or is a partial slice (typically the final slice when data ends mid-window).

    Partial timeslices should be included in exports for data completeness but
    excluded from aggregate statistics to avoid skewing rate calculations.

    For space efficiency, `is_complete` is omitted from JSON exports when True
    (most timeslices are complete). Missing field is treated as True on deserialization.
    """

    start_ns: int = Field(description="Timeslice start timestamp in nanoseconds")
    end_ns: int = Field(description="Timeslice end timestamp in nanoseconds")
    is_complete: bool | None = Field(
        default=None,
        description="False for partial timeslices (typically the final slice). "
        "None or True for complete timeslices covering the full configured duration. "
        "Partial slices should be excluded from aggregate statistics. "
        "None by default to save space in JSON exports (treated as complete).",
    )


class CounterTimeslice(BaseTimeslice):
    """Single counter timeslice in a windowed time series."""

    total: float = Field(
        description="Total increase in counter value during this timeslice"
    )
    rate: float = Field(
        description="Rate of counter value increase per second during this timeslice"
    )


class GaugeTimeslice(BaseTimeslice):
    """Single gauge timeslice in a windowed time series."""

    avg: float = Field(description="Average value during this timeslice")
    min: float = Field(description="Minimum value during this timeslice")
    max: float = Field(description="Maximum value during this timeslice")


class HistogramTimeslice(BaseTimeslice):
    """Single histogram timeslice in a windowed time series."""

    count: int = Field(
        description="Change in count (count_delta) during this timeslice"
    )
    sum: float = Field(description="Change in sum (sum_delta) during this timeslice")
    avg: float = Field(
        description="Average value during this timeslice (sum_delta / count_delta)"
    )
    buckets: dict[str, int] | None = Field(
        default=None,
        description="Histogram bucket upper bounds to delta counts during this timeslice",
    )


class ServerMetricsEndpointInfo(AIPerfBaseModel):
    """Metadata about a single endpoint's collection statistics."""

    # Fetch statistics (all HTTP requests, including duplicates)
    total_fetches: int = Field(
        ge=0,
        description="Total number of HTTP fetches from this endpoint",
    )
    first_fetch_ns: int = Field(
        ge=0,
        description="Timestamp of first fetch in nanoseconds",
    )
    last_fetch_ns: int = Field(
        ge=0,
        description="Timestamp of last fetch in nanoseconds",
    )
    avg_fetch_latency_ms: FiniteFloat = Field(
        ge=0,
        description="Average time to fetch metrics from this endpoint in milliseconds",
    )
    # Unique update statistics (only when metrics changed)
    unique_updates: int = Field(
        ge=0,
        description="Number of fetches that returned changed metrics",
    )
    first_update_ns: int = Field(
        ge=0,
        description="Timestamp of first unique update in nanoseconds",
    )
    last_update_ns: int = Field(
        ge=0,
        description="Timestamp of last unique update in nanoseconds",
    )
    duration_seconds: float = Field(
        ge=0,
        description="Time span from first to last unique update in seconds",
    )
    avg_update_interval_ms: float = Field(
        ge=0,
        description="Average time between unique metric updates in milliseconds",
    )
    median_update_interval_ms: float | None = Field(
        default=None,
        ge=0,
        description="Median time between unique metric updates in milliseconds. "
        "More robust to outliers than average. None if fewer than 2 intervals.",
    )


class ServerMetricsSummary(AIPerfBaseModel):
    """Summary information for server metrics collection."""

    endpoints_configured: list[str] = Field(
        description="List of configured endpoint identifiers (normalized)"
    )
    endpoints_successful: list[str] = Field(
        description="List of successful endpoint identifiers (normalized)"
    )
    start_time: datetime
    end_time: datetime
    endpoint_info: dict[str, ServerMetricsEndpointInfo] | None = Field(
        default=None,
        description="Per-endpoint collection metadata keyed by normalized endpoint identifier",
    )
    phase_time_ranges: dict[str, TimeRangeFilter] | None = Field(
        default=None,
        description=(
            "Nanosecond time ranges used for phase-scoped server metric aggregation. "
            "The warmup range end matches the aggregation window (may extend past "
            "credit-phase complete to include the end-of-warmup scrape)."
        ),
    )


class BaseSeries(AIPerfBaseModel):
    """Base series."""

    # Note: Optional during computation, filled in for export
    endpoint_url: str | None = Field(
        default=None,
        description="Full endpoint URL (e.g., 'http://localhost:8081/metrics')",
    )
    labels: dict[str, str] | None = Field(
        default=None,
        description="Metric labels. None/missing if the metric has no labels.",
    )


class GaugeStats(AIPerfBaseModel):
    """Server gauge statistics."""

    avg: float | None = Field(default=None, description="Average value")
    min: float | None = Field(default=None, description="Minimum value")
    max: float | None = Field(default=None, description="Maximum value")
    std: float | None = Field(default=None, description="Standard deviation")
    p1: float | None = Field(default=None, description="1st percentile")
    p5: float | None = Field(default=None, description="5th percentile")
    p10: float | None = Field(default=None, description="10th percentile")
    p25: float | None = Field(default=None, description="25th percentile")
    p50: float | None = Field(default=None, description="50th percentile (median)")
    p75: float | None = Field(default=None, description="75th percentile")
    p90: float | None = Field(default=None, description="90th percentile")
    p95: float | None = Field(default=None, description="95th percentile")
    p99: float | None = Field(default=None, description="99th percentile")


class GaugeSeries(BaseSeries):
    """Server gauge series."""

    stats: GaugeStats | None = Field(default=None, description="Gauge statistics")
    timeslices: list[GaugeTimeslice] | None = Field(
        default=None,
        description="Statistics per timeslice",
    )


class CounterStats(AIPerfBaseModel):
    """Server counter statistics."""

    total: float | None = Field(
        default=None,
        description="Total increase in counter value over collection period.",
    )
    rate: float | None = Field(
        default=None,
        description="Overall rate of counter value increase per second.",
    )
    rate_avg: FiniteFloat | None = Field(
        default=None,
        description="Time-weighted average rate between change points (counter)",
    )
    rate_min: FiniteFloat | None = Field(
        default=None, description="Minimum point-to-point rate per second (counter)"
    )
    rate_max: FiniteFloat | None = Field(
        default=None, description="Maximum point-to-point rate per second (counter)"
    )
    rate_std: FiniteFloat | None = Field(
        default=None, description="Standard deviation of point-to-point rates (counter)"
    )


class CounterSeries(BaseSeries):
    """Server counter series."""

    stats: CounterStats | None = Field(
        default=None,
        description="Counter statistics",
    )
    timeslices: list[CounterTimeslice] | None = Field(
        default=None,
        description="Statistics per timeslice",
    )


class HistogramStats(AIPerfBaseModel):
    """Server histogram statistics."""

    count: int | None = Field(
        default=None,
        description="Total count change over collection period.",
    )
    sum: float | None = Field(
        default=None,
        description="Total sum change over collection period.",
    )
    avg: float | None = Field(
        default=None,
        description="Overall average value over collection period (sum / count)",
    )
    count_rate: float | None = Field(
        default=None,
        description="Average count change per second.",
    )
    sum_rate: float | None = Field(
        default=None,
        description="Average sum change per second.",
    )
    p1_estimate: float | None = Field(
        default=None, description="Estimated 1st percentile"
    )
    p5_estimate: float | None = Field(
        default=None, description="Estimated 5th percentile"
    )
    p10_estimate: float | None = Field(
        default=None, description="Estimated 10th percentile"
    )
    p25_estimate: float | None = Field(
        default=None, description="Estimated 25th percentile"
    )
    p50_estimate: float | None = Field(
        default=None, description="Estimated 50th percentile (median)"
    )
    p75_estimate: float | None = Field(
        default=None, description="Estimated 75th percentile"
    )
    p90_estimate: float | None = Field(
        default=None, description="Estimated 90th percentile"
    )
    p95_estimate: float | None = Field(
        default=None, description="Estimated 95th percentile"
    )
    p99_estimate: float | None = Field(
        default=None, description="Estimated 99th percentile"
    )


class HistogramSeries(BaseSeries):
    """Server histogram series."""

    stats: HistogramStats | None = Field(
        default=None,
        description="Histogram statistics",
    )
    buckets: dict[str, int] | None = Field(
        default=None,
        description="Histogram bucket upper bounds to delta counts during collection period (e.g., {'0.1': 2000, '+Inf': 5000})",
    )
    timeslices: list[HistogramTimeslice] | None = Field(
        default=None,
        description="Statistics per timeslice",
    )


class BaseServerMetricData(AIPerfBaseModel):
    """Base metric data with type, description, unit, and base series stats.

    Used in hybrid export format where metrics are keyed by name for O(1) lookup,
    but stats within each series are flattened for easy access.
    """

    discriminator_field: ClassVar[str] = "type"

    type: PrometheusMetricType = Field(description="Metric type")

    description: str = Field(description="Metric description from HELP text")
    unit: str | None = Field(
        default=None,
        description="Unit inferred from metric name suffix (_seconds, _bytes, etc.)",
    )


class GaugeMetricData(BaseServerMetricData):
    """Server gauge metric data."""

    type: PrometheusMetricType = PrometheusMetricType.GAUGE

    series: list[GaugeSeries] = Field(
        default_factory=list,
        description="Statistics for each unique endpoint + label combination",
    )


class CounterMetricData(BaseServerMetricData):
    """Server counter metric data."""

    type: PrometheusMetricType = PrometheusMetricType.COUNTER

    series: list[CounterSeries] = Field(
        default_factory=list,
        description="Statistics for each unique endpoint + label combination",
    )


class HistogramMetricData(BaseServerMetricData):
    """Server histogram metric data."""

    type: PrometheusMetricType = PrometheusMetricType.HISTOGRAM

    series: list[HistogramSeries] = Field(
        default_factory=list,
        description="Statistics for each unique endpoint + label combination",
    )


class UnknownMetricData(BaseServerMetricData):
    """Server metric data for Prometheus `untyped` / UNKNOWN families.

    Prometheus `# TYPE foo untyped` declarations carry scalar samples with the
    same wire shape as a gauge (single `value`, no buckets/sum/count), but the
    exporter is explicitly declining to commit to gauge or counter semantics.
    AIPerf treats them as gauge-equivalent for storage and statistics, but
    preserves the original `unknown` tag in the export so downstream consumers
    can tell a real `gauge` apart from an exporter-untyped scalar.
    """

    type: PrometheusMetricType = PrometheusMetricType.UNKNOWN

    series: list[GaugeSeries] = Field(
        default_factory=list,
        description="Statistics for each unique endpoint + label combination",
    )


def _preserve_populated_metric_type(value: object) -> object:
    """Keep populated series typed; leave empty and other-tag union fallbacks alone."""
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("series"), (list, tuple))
        or not value["series"]
    ):
        return value
    tag = value.get("type")
    if not isinstance(tag, str):
        return value
    models = {
        PrometheusMetricType.GAUGE: GaugeMetricData,
        PrometheusMetricType.COUNTER: CounterMetricData,
        PrometheusMetricType.HISTOGRAM: HistogramMetricData,
        PrometheusMetricType.UNKNOWN: UnknownMetricData,
    }
    try:
        model = models.get(PrometheusMetricType(tag))
    except ValueError:
        return value
    return model.model_validate(value) if model is not None else value


class ServerMetricsExportData(AIPerfBaseModel):
    """Server metrics in hybrid format: keyed metrics with flat stats.

    Provides O(1) metric lookup by name while keeping stats flat within each series.
    Best of both worlds: easy to find specific metrics AND easy to access their stats.

    Example access:
        data["metrics"]["vllm:kv_cache_usage_perc"]["series"][0]["stats"]["p99"]
    """

    # Increment on breaking changes to the export structure
    SCHEMA_VERSION: ClassVar[str] = "1.1"

    schema_version: str = Field(
        default=SCHEMA_VERSION,
        description="Schema version for this export format.",
    )
    aiperf_version: str | None = Field(
        default=None,
        description="AIPerf version that generated this export. None when the export does not record it.",
    )
    benchmark_id: str | None = Field(
        default=None,
        description="Unique identifier for this benchmark run, shared across all export formats. By default 12 lowercase hex characters "
        "(first 12 hex digits of a random UUIDv4); an explicitly authored ID is kept verbatim. "
        "None when the export does not record it.",
    )
    summary: ServerMetricsSummary
    metrics_phase: CreditPhase = Field(
        default=CreditPhase.PROFILING,
        description="Benchmark phase represented by the top-level metrics field. "
        "Kept as profiling for backward compatibility.",
    )
    metrics: SerializeAsAny[
        dict[
            str,
            Annotated[
                GaugeMetricData
                | CounterMetricData
                | HistogramMetricData
                | UnknownMetricData,
                BeforeValidator(_preserve_populated_metric_type),
            ],
        ]
    ] = Field(
        default_factory=dict,
        description="Metrics keyed by name, each with type-specific series stats",
    )
    warmup_metrics: (
        SerializeAsAny[
            dict[
                str,
                Annotated[
                    GaugeMetricData
                    | CounterMetricData
                    | HistogramMetricData
                    | UnknownMetricData,
                    BeforeValidator(_preserve_populated_metric_type),
                ],
            ]
        ]
        | None
    ) = Field(
        default=None,
        description="Server metrics aggregated only over the warmup phase. "
        "Absent when no warmup phase ran or no warmup server metrics were collected.",
    )
    input_config: dict = Field(
        default_factory=dict,
        description="User configuration that was used for this profiling run (exclude_unset=True)",
    )
