# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Data loading functionality for visualization.

This module provides classes and functions to load AIPerf profiling data
from various output files (JSONL, JSON) and parse them into structured
formats suitable for visualization and analysis.
"""

from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pandas as pd
from pydantic import Field, ValidationError

from aiperf.common.constants import STAT_KEYS
from aiperf.common.finite import is_finite_value
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models import AIPerfBaseModel
from aiperf.common.models.export_models import JsonMetricResult
from aiperf.common.models.record_models import MetricRecordInfo, MetricResult
from aiperf.common.models.server_metrics_models import (
    CounterTimeslice,
    GaugeTimeslice,
    HistogramTimeslice,
    ServerMetricsExportData,
)
from aiperf.gpu_telemetry.constants import NVIDIA_TELEMETRY_FIELD_ALIASES
from aiperf.plot.constants import (
    NON_METRIC_KEYS,
    PROFILE_EXPORT_AIPERF_AGGREGATE_JSON,
    PROFILE_EXPORT_AIPERF_JSON,
    PROFILE_EXPORT_GPU_TELEMETRY_JSONL,
    PROFILE_EXPORT_JSONL,
    PROFILE_EXPORT_TIMESLICES_CSV,
    SERVER_METRICS_EXPORT_JSON,
    SERVER_METRICS_EXPORT_PARQUET,
)
from aiperf.plot.core.plot_specs import ExperimentClassificationConfig
from aiperf.plot.exceptions import DataLoadError
from aiperf.plot.metric_names import get_metric_display_name


class RunMetadata(AIPerfBaseModel):
    """Metadata for a single profiling run."""

    run_name: str = Field(description="Name of the run (typically directory name)")
    run_path: Path = Field(description="Path to the run directory")
    model: str | None = Field(default=None, description="Model name used in the run")
    concurrency: int | None = Field(
        default=None, ge=1, description="Concurrency level used"
    )
    request_count: int | None = Field(
        default=None, ge=0, description="Total number of requests"
    )
    duration_seconds: float | None = Field(
        default=None, ge=0, description="Duration of the run in seconds"
    )
    endpoint_type: str | None = Field(
        default=None, description="Type of endpoint (e.g., 'chat', 'completions')"
    )
    start_time: str | None = Field(
        default=None, description="ISO timestamp when the profiling run started"
    )
    end_time: str | None = Field(
        default=None, description="ISO timestamp when the profiling run ended"
    )
    was_cancelled: bool = Field(
        default=False, description="Whether the profiling run was cancelled early"
    )
    experiment_type: str = Field(
        default="treatment",
        description="Classification of run as 'baseline' or 'treatment' for visualization",
    )
    experiment_group: str = Field(
        default="",
        description="Experiment group identifier extracted from run name or path for grouping variants",
    )
    variation_label: str | None = Field(
        default=None,
        description=(
            "Stable cell identity for sweep layouts — matches the orchestrator's "
            "``SweepVariation.label`` (named scenarios like ``shape_512_128_c10``, "
            "or the ``concurrency_10`` form for grid sweeps). Distinct "
            "from ``run_name`` because the run directory may be a generic shell "
            "(``aggregate/`` under INDEPENDENT trials>1) that hides the cell "
            "identity. Resolved from the aggregate JSON's "
            "``metadata.variation_label`` first, then by walking up the path "
            "when ``run_name == 'aggregate'``, then falls back to ``run_name``. "
            "Use this for grouping runs across scenarios in dashboards; never "
            "aggregate metrics across two runs with different ``variation_label``s."
        ),
    )


class RunData(AIPerfBaseModel):
    """Complete data for a single profiling run."""

    model_config = {"arbitrary_types_allowed": True}

    metadata: RunMetadata = Field(description="Metadata for the run")
    requests: pd.DataFrame | None = Field(
        description="DataFrame containing per-request data, or None if not loaded"
    )
    aggregated: dict[str, Any] = Field(
        description="Dictionary containing aggregated statistics. The 'metrics' key "
        "contains a dict mapping metric tags to MetricResult objects"
    )
    timeslices: pd.DataFrame | None = Field(
        default=None,
        description="DataFrame containing timeslice data in tidy format with columns: "
        "[Timeslice, Metric, Unit, Stat, Value], or None if not loaded",
    )
    slice_duration: float | None = Field(
        default=None,
        description="Duration of each time slice in seconds, or None if not available",
    )
    gpu_telemetry: pd.DataFrame | None = Field(
        default=None,
        description="DataFrame containing GPU telemetry time series data, or None if not loaded",
    )
    server_metrics: pd.DataFrame | None = Field(
        default=None,
        description="DataFrame containing server metrics time series data in tidy format with columns: "
        "[timestamp_ns, endpoint_url, metric_name, metric_type, value, histogram_count, histogram_sum, "
        "labels_json, unit], or None if not loaded",
    )
    server_metrics_aggregated: dict[str, Any] = Field(
        default_factory=dict,
        description="Dictionary containing aggregated server metrics statistics by metric name. "
        "Structure: {metric_name: {endpoint_url: {labels_key: {type, stats, unit, description, timeslices}}}}",
    )

    def get_metric(self, metric_name: str) -> MetricResult | dict[str, Any] | None:
        """Get a metric from aggregated data."""
        if not self.aggregated:
            return None

        if "metrics" in self.aggregated:
            return self.aggregated["metrics"].get(metric_name)

        return self.aggregated.get(metric_name)


class DerivedMetricCalculator:
    """
    Registry for derived metric calculations.

    Provides a centralized registry of functions that compute derived metrics
    from base metrics when GPU telemetry data is available. New derived metrics
    can be added by registering additional calculator functions.
    """

    @staticmethod
    def per_gpu_throughput(
        aggregated: dict[str, Any], gpu_count: int
    ) -> dict[str, Any] | None:
        """
        Calculate per-GPU throughput by dividing total throughput by GPU count.

        Args:
            aggregated: Aggregated metrics dictionary
            gpu_count: Total number of GPUs

        Returns:
            Dictionary with per-GPU throughput stats and unit, or None if base metric not found
        """
        throughput_data = None

        if (
            "metrics" in aggregated
            and "output_token_throughput" in aggregated["metrics"]
        ):
            throughput_data = aggregated["metrics"]["output_token_throughput"]
        elif "output_token_throughput" in aggregated:
            throughput_data = aggregated["output_token_throughput"]

        if throughput_data is None:
            return None

        per_gpu_data = {"unit": "tokens/sec/gpu"}

        if isinstance(throughput_data, dict):
            for key, value in throughput_data.items():
                if key == "unit":
                    continue
                if isinstance(value, int | float):
                    per_gpu_data[key] = value / gpu_count
        else:
            for stat_name in STAT_KEYS:
                stat_value = getattr(throughput_data, stat_name, None)
                if stat_value is not None and isinstance(stat_value, int | float):
                    per_gpu_data[stat_name] = stat_value / gpu_count

        return per_gpu_data


DERIVED_METRICS_REGISTRY: dict[str, callable] = {
    "output_token_throughput_per_gpu": DerivedMetricCalculator.per_gpu_throughput,
}


_KNOWN_STAT_SUFFIXES: frozenset[str] = frozenset(
    (
        "avg",
        "p1",
        "p5",
        "p10",
        "p25",
        "p50",
        "p75",
        "p90",
        "p95",
        "p99",
        "min",
        "max",
        "std",
        "count",
        "sum",
    )
)
"""Stat-key suffixes that ``ConfidenceAggregation`` flattens onto metric names.

The confidence-aggregate exporter writes one entry per ``(metric_name, stat_key)``
pair under a flat key like ``"request_latency_p99"`` (see
``ConfidenceAggregation.aggregate`` in
``src/aiperf/orchestrator/aggregation/confidence.py``). To reverse this back into
the single-run shape that the rest of the plot pipeline expects (one
``MetricResult`` per metric, with stat fields nested), ``DataLoader._load_aggregate_only``
``rpartition`` s each flat key on the last underscore and groups by the head
when the tail is in this set. Tails not in this set are treated as a metric
name with no stat suffix and bucketed under ``avg``.

Sourced from the populated fields on ``JsonMetricResult`` (see
``src/aiperf/common/models/export_models.py``)."""


class DataLoader(AIPerfLoggerMixin):
    """
    Loader for AIPerf profiling data.

    This class provides methods to load profiling data from various files
    and parse them into structured formats for visualization.
    """

    def __init__(
        self,
        classification_config: ExperimentClassificationConfig | None = None,
        downsampling_config: dict | None = None,
    ):
        """
        Initialize DataLoader.

        Args:
            classification_config: Configuration for baseline/treatment classification
            downsampling_config: Configuration for server metrics downsampling
                Dictionary with keys: enabled (bool), window_size_seconds (float),
                aggregation_method (str). If None, uses defaults.
        """
        super().__init__()
        self.classification_config = classification_config
        self.downsampling_config = downsampling_config or {
            "enabled": True,
            "window_size_seconds": 5.0,
            "aggregation_method": "mean",
        }

    def load_run(
        self,
        run_path: Path,
        load_per_request_data: bool = True,
        *,
        compute_derived_icl_stats: bool = True,
    ) -> RunData:
        """
        Load data from a single profiling run.

        Routes between two on-disk shapes:

        - **Single-run / per-trial**: ``profile_export.jsonl`` +
          ``profile_export_aiperf.json`` at ``run_path``. The traditional
          path; reads per-request events and the per-run aggregate.
        - **Per-cell confidence-aggregate**: only
          ``profile_export_aiperf_aggregate.json`` is present (no JSONL,
          because aggregates have no per-request events). Emitted by the
          sweep orchestrator at ``<base>/aggregate/<cell>/`` (REPEATED) or
          ``<base>/<cell>/aggregate/`` (INDEPENDENT) for trials>1 sweeps.
          The flat-by-stat ``request_latency_p99``-style keys are
          un-flattened into the single-run shape so downstream plotting
          code stays uniform; CI/std/cv fields from the confidence shape
          are dropped because :class:`MetricResult` has no slots for them.

        Args:
            run_path: Path to the run directory.
            load_per_request_data: Whether to load per-request data from JSONL.
                Defaults to True. Set to False for multi-run comparisons where
                per-request data is not needed. Ignored for the
                aggregate-only path (no JSONL exists to read).
            compute_derived_icl_stats: Whether to compute per-request
                ``inter_chunk_latency_*`` summary columns in ``RunData.requests``.
                Defaults to True. Set to False to skip those columns when no
                requested plot references them.

        Returns:
            RunData object containing metadata, per-request data, and aggregated
            statistics. Aggregate-only runs return RunData with
            ``requests=None`` and no timeslices/GPU/server-metrics data.

        Raises:
            DataLoadError: If data cannot be loaded from the run directory.
        """
        if not run_path.exists():
            raise DataLoadError("Run path does not exist", path=str(run_path))

        if not run_path.is_dir():
            raise DataLoadError("Run path is not a directory", path=str(run_path))

        self.info(f"Loading run from: {run_path}")

        jsonl_path = run_path / PROFILE_EXPORT_JSONL
        if not jsonl_path.exists():
            aggregate_path = run_path / PROFILE_EXPORT_AIPERF_AGGREGATE_JSON
            if aggregate_path.exists():
                return self._load_aggregate_only(run_path, aggregate_path)
            raise DataLoadError("Required JSONL file not found", path=str(jsonl_path))

        requests_df = (
            self._load_jsonl(
                jsonl_path, compute_derived_icl_stats=compute_derived_icl_stats
            )
            if load_per_request_data
            else None
        )

        aggregated = self._load_aggregated_json(run_path / PROFILE_EXPORT_AIPERF_JSON)

        self._add_all_derived_metrics(aggregated)

        timeslices_path = run_path / PROFILE_EXPORT_TIMESLICES_CSV
        timeslices_df = None
        slice_duration = None

        if timeslices_path.exists():
            try:
                timeslices_df = self._load_timeslices_csv(timeslices_path)
            except DataLoadError as e:
                self.warning(f"Failed to load timeslice CSV data: {e}")

        if "input_config" in aggregated:
            input_config = aggregated["input_config"]
            if isinstance(input_config, dict):
                output_config = input_config.get("output")
                artifacts_config = input_config.get("artifacts")
                output_config = output_config if isinstance(output_config, dict) else {}
                artifacts_config = (
                    artifacts_config if isinstance(artifacts_config, dict) else {}
                )
                slice_duration = output_config.get("slice_duration")
                if slice_duration is None:
                    slice_duration = artifacts_config.get("slice_duration")
                if slice_duration is not None:
                    self.info(f"Extracted slice_duration: {slice_duration}s")

        metadata = self._extract_metadata(run_path, requests_df, aggregated)

        gpu_telemetry_path = run_path / PROFILE_EXPORT_GPU_TELEMETRY_JSONL
        gpu_telemetry_df = None

        run_start_time_ns = None
        if (
            requests_df is not None
            and not requests_df.empty
            and "request_start_ns" in requests_df.columns
        ):
            start_times = requests_df["request_start_ns"].dropna()
            if not start_times.empty:
                first_start = start_times.min()
                if isinstance(first_start, pd.Timestamp):
                    run_start_time_ns = int(first_start.value)
                else:
                    run_start_time_ns = int(first_start)

        if gpu_telemetry_path.exists():
            try:
                gpu_telemetry_df = self._load_gpu_telemetry_jsonl(
                    gpu_telemetry_path, run_start_time_ns
                )
            except DataLoadError as e:
                self.warning(f"Failed to load GPU telemetry data: {e}")

        # Load server metrics - load BOTH Parquet (time-series) AND JSON (aggregated stats)
        server_metrics_df = None
        server_metrics_aggregated = {}

        server_metrics_parquet_path = run_path / SERVER_METRICS_EXPORT_PARQUET
        server_metrics_json_path = run_path / SERVER_METRICS_EXPORT_JSON

        # Try Parquet first (for time-series data)
        if server_metrics_parquet_path.exists():
            try:
                df_parquet, agg_parquet = self._load_server_metrics_parquet(
                    server_metrics_parquet_path
                )
                server_metrics_df = df_parquet
                server_metrics_aggregated = agg_parquet
            except DataLoadError as e:
                self.warning(f"Failed to load server metrics from Parquet: {e}")

        # Load JSON (for aggregated stats and metadata)
        if server_metrics_json_path.exists():
            try:
                df_json, agg_json = self._load_server_metrics_json(
                    server_metrics_json_path
                )

                # If Parquet provided time-series, use JSON only for aggregated stats
                if server_metrics_df is not None:
                    if agg_json:
                        server_metrics_aggregated = agg_json
                        self.info(
                            "Loaded server metrics: time-series from Parquet, "
                            "aggregated stats from JSON"
                        )
                else:
                    # No Parquet - use JSON for both
                    server_metrics_df = df_json
                    server_metrics_aggregated = agg_json
                    self.info("Loaded server metrics from JSON (Parquet not available)")
            except DataLoadError as e:
                self.warning(f"Failed to load server metrics from JSON: {e}")

        # If we have time-series but no aggregated stats, compute them
        if server_metrics_df is not None and not server_metrics_aggregated:
            self.info("Computing aggregated stats from time-series data...")
            server_metrics_aggregated = self._compute_aggregated_from_timeseries(
                server_metrics_df
            )

        return RunData(
            metadata=metadata,
            requests=requests_df,
            aggregated=aggregated,
            timeslices=timeslices_df,
            slice_duration=slice_duration,
            gpu_telemetry=gpu_telemetry_df,
            server_metrics=server_metrics_df,
            server_metrics_aggregated=server_metrics_aggregated,
        )

    def _load_aggregate_only(self, run_path: Path, aggregate_path: Path) -> RunData:
        """Load a per-cell confidence-aggregate dir as a pseudo-run.

        Reads ``profile_export_aiperf_aggregate.json`` (no JSONL exists for
        aggregate cells) and re-shapes the confidence-aggregate metrics
        into the single-run format so the rest of the plot pipeline can
        operate uniformly. See :func:`load_run` for routing context and
        the module-level ``_KNOWN_STAT_SUFFIXES`` for the un-flatten rule.

        Args:
            run_path: The aggregate-cell directory.
            aggregate_path: ``run_path / profile_export_aiperf_aggregate.json``,
                already known to exist.

        Returns:
            RunData with ``requests=None`` and only ``metadata`` +
            ``aggregated`` populated. Timeslice / GPU / server-metrics
            fields stay at their defaults because aggregate dirs do not
            persist time-series data.
        """
        raw = self._read_aggregate_json(aggregate_path)
        unflattened = self._unflatten_confidence_metrics(raw.get("metrics", {}) or {})

        aggregated: dict[str, Any] = dict(raw)
        aggregated["metrics"] = unflattened
        aggregated.setdefault("aggregation_type", "confidence")

        self._mirror_metrics_to_top_level(aggregated, unflattened)
        self._plumb_variation_values_into_input_config(aggregated, raw)

        self._add_all_derived_metrics(aggregated)
        metadata = self._extract_metadata(
            run_path, requests_df=None, aggregated=aggregated
        )
        self.info(f"Loaded aggregate-only run from {run_path}")
        return RunData(metadata=metadata, requests=None, aggregated=aggregated)

    def _read_aggregate_json(self, aggregate_path: Path) -> dict[str, Any]:
        """Read+parse a confidence-aggregate JSON, raising DataLoadError on failure."""
        try:
            with open(aggregate_path, "rb") as f:
                return orjson.loads(f.read())
        except orjson.JSONDecodeError as e:
            raise DataLoadError(
                f"Failed to parse aggregate JSON: {e}", path=str(aggregate_path)
            ) from e
        except OSError as e:
            raise DataLoadError(
                f"Failed to read aggregate JSON: {e}", path=str(aggregate_path)
            ) from e

    def _mirror_metrics_to_top_level(
        self,
        aggregated: dict[str, Any],
        unflattened: dict[str, JsonMetricResult | dict[str, Any]],
    ) -> None:
        """Copy un-flattened metrics to top-level keys for plot discovery.

        ``MetricsJsonExporter`` writes single-run metrics as TOP-LEVEL fields
        (one per ``metric_tag``) — see
        ``src/aiperf/exporters/metrics_json_exporter.py``. The downstream
        ``get_available_metrics`` iterates ``aggregated.items()`` at the top
        level and skips the nested ``"metrics"`` key. Mirroring keeps
        aggregate cells visible the same way single-run cells are. We mirror
        the dump-form (plain dict with ``unit`` + stat fields) rather than
        the ``JsonMetricResult`` instance, because ``get_available_metrics``
        expects ``isinstance(..., dict)``. Reserved keys (``metadata``,
        ``input_config``) are not clobbered.
        """
        for metric_name, parsed in unflattened.items():
            if metric_name in aggregated:
                continue
            if hasattr(parsed, "model_dump"):
                aggregated[metric_name] = parsed.model_dump(
                    mode="json", exclude_none=True
                )
            elif isinstance(parsed, dict):
                aggregated[metric_name] = parsed

    def _plumb_variation_values_into_input_config(
        self, aggregated: dict[str, Any], raw: dict[str, Any]
    ) -> None:
        """Surface ``variation_values["...concurrency"]`` to ``input_config.loadgen``.

        The aggregate file's metadata block carries ``variation_label`` /
        ``variation_values`` when the sweep orchestrator wrote it (see
        ``_export_one_variation_aggregate`` in
        ``src/aiperf/cli_runner/_sweep_aggregate.py``). The aggregate file does
        NOT carry an ``input_config`` block, so without this plumb the
        dashboard's per-cell concurrency labels (which read
        ``RunMetadata.concurrency``) come back ``None``. Only triggers on
        leaf ``concurrency`` dims; other swept fields would need their own
        explicit plumb.
        """
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        variation_values = (
            meta.get("variation_values")
            if isinstance(meta.get("variation_values"), dict)
            else {}
        )
        if not variation_values:
            return
        for key, value in variation_values.items():
            leaf = key.rsplit(".", 1)[-1]
            if leaf == "concurrency" and isinstance(value, int) and value >= 1:
                aggregated.setdefault("input_config", {}).setdefault("loadgen", {})[
                    "concurrency"
                ] = value
                return

    def _unflatten_confidence_metrics(
        self, flat: dict[str, Any]
    ) -> dict[str, JsonMetricResult | dict[str, Any]]:
        """Reverse the ``f"{metric_name}_{stat_key}"`` flattening.

        Confidence aggregate JSON stores one entry per ``(metric, stat)``
        pair under a flat key like ``"request_latency_p99"`` whose payload
        carries ``{mean, std, min, max, cv, se, ci_low, ci_high, t_critical, unit}``.
        :class:`JsonMetricResult` (the base shape the rest of plot
        consumes via ``RunData.get_metric``) has fields
        ``{unit, avg, p1..p99, min, max, std, count, sum}`` nested under
        one entry per metric. We map ``payload["mean"]`` onto the matching
        stat slot and drop CI/cv/se/t_critical because
        ``JsonMetricResult`` has no place for them.

        We use ``JsonMetricResult`` rather than the richer
        ``MetricResult`` (single-run path) because the latter requires
        ``tag``/``header`` fields that neither single-run JSON nor
        aggregate JSON carry — the single-run loader silently falls back
        to the raw dict on the same constraint. Building a
        ``JsonMetricResult`` directly keeps every metric attribute-
        accessible.

        Keys whose right-side suffix is not in ``_KNOWN_STAT_SUFFIXES``
        are bucketed under ``avg`` so they remain visible (e.g. derived
        metrics that happen to lack a suffix).
        """
        nested: dict[str, dict[str, Any]] = {}
        for flat_key, payload in flat.items():
            if not isinstance(payload, dict):
                continue
            head, _, tail = flat_key.rpartition("_")
            if tail in _KNOWN_STAT_SUFFIXES and head:
                metric_name, stat_key = head, tail
            else:
                metric_name, stat_key = flat_key, "avg"

            bucket = nested.setdefault(metric_name, {"unit": ""})
            unit = payload.get("unit")
            if unit and not bucket["unit"]:
                bucket["unit"] = unit
            mean_value = payload.get("mean")
            if mean_value is not None:
                bucket[stat_key] = mean_value

        parsed: dict[str, JsonMetricResult | dict[str, Any]] = {}
        for name, fields in nested.items():
            try:
                parsed[name] = JsonMetricResult(**fields)
            except (ValidationError, TypeError, ValueError) as e:
                self.warning(
                    f"Failed to parse aggregate metric {name} as JsonMetricResult: {e}"
                )
                parsed[name] = fields
        return parsed

    def load_multiple_runs(self, run_paths: list[Path]) -> list[RunData]:
        """
        Load data from multiple profiling runs.

        This method also detects swept parameters across runs. Per-request
        data (JSONL) is not loaded for multi-run comparisons as only aggregated
        statistics are needed.

        Args:
            run_paths: List of paths to run directories.

        Returns:
            List of RunData objects, one for each run. The requests field will
            be None for all runs.

        Raises:
            DataLoadError: If any run cannot be loaded.
        """
        if not run_paths:
            raise DataLoadError("No run paths provided")

        runs = []
        for path in run_paths:
            try:
                run = self.load_run(path, load_per_request_data=False)
                runs.append(run)
            except DataLoadError as e:
                self.error(f"Failed to load run from {path}: {e}")
                raise

        return runs

    def reload_with_details(self, run_path: Path) -> RunData:
        """
        Reload a run with full per-request data.

        This method is useful in interactive mode (HTML or hosted dashboard) where a run was initially
        loaded as part of a multi-run comparison (without per-request data), but
        now detailed analysis is needed for a specific run.

        Args:
            run_path: Path to the run directory to reload.

        Returns:
            RunData object with full per-request data loaded.

        Raises:
            DataLoadError: If data cannot be loaded from the run directory.
        """
        return self.load_run(run_path, load_per_request_data=True)

    def extract_telemetry_data(
        self, aggregated: dict[str, Any]
    ) -> dict[str, Any] | None:
        """
        Extract telemetry data from aggregated statistics.

        Args:
            aggregated: The aggregated data dictionary from profile_export_aiperf.json

        Returns:
            Telemetry data dictionary with 'summary' and 'endpoints' keys, or None if
            telemetry data is not available.
        """
        if not aggregated or "telemetry_data" not in aggregated:
            self.debug("No telemetry data found in aggregated statistics")
            return None

        telemetry = aggregated.get("telemetry_data")

        if not isinstance(telemetry, dict):
            self.warning("Telemetry data exists but has unexpected structure")
            return None

        if "summary" not in telemetry or "endpoints" not in telemetry:
            self.warning("Telemetry data missing expected keys (summary, endpoints)")
            return None

        self.info(
            f"Extracted telemetry data with {len(telemetry.get('endpoints', {}))} endpoints"
        )
        return telemetry

    def get_telemetry_summary(
        self, aggregated: dict[str, Any]
    ) -> dict[str, Any] | None:
        """
        Get telemetry summary information (start_time, end_time, endpoints).

        Args:
            aggregated: The aggregated data dictionary

        Returns:
            Dictionary with keys: start_time, end_time, endpoints_configured,
            endpoints_successful, or None if not available.
        """
        telemetry = self.extract_telemetry_data(aggregated)
        return telemetry.get("summary") if telemetry else None

    def calculate_gpu_count_from_telemetry(
        self, aggregated: dict[str, Any]
    ) -> int | None:
        """
        Calculate total GPU count from telemetry data.

        Counts unique GPUs across all endpoints in the telemetry data structure.

        Args:
            aggregated: The aggregated data dictionary from profile_export_aiperf.json

        Returns:
            Total GPU count across all endpoints, or None if telemetry data is not
            available.
        """
        telemetry = self.extract_telemetry_data(aggregated)
        if not telemetry:
            return None

        endpoints = telemetry.get("endpoints", {})
        if not isinstance(endpoints, dict):
            self.warning("Telemetry endpoints data has unexpected structure")
            return None

        gpu_count = 0
        for _endpoint_name, endpoint_data in endpoints.items():
            if not isinstance(endpoint_data, dict):
                continue

            gpus = endpoint_data.get("gpus", {})
            if isinstance(gpus, dict):
                gpu_count += len(gpus)

        if gpu_count == 0:
            self.debug("No GPUs found in telemetry data")
            return None

        self.info(f"Calculated GPU count from telemetry: {gpu_count}")
        return gpu_count

    def _add_all_derived_metrics(self, aggregated: dict[str, Any]) -> None:
        """
        Add all registered derived GPU metrics to aggregated data when telemetry is available.

        Iterates through the DERIVED_METRICS_REGISTRY and applies each calculator function
        to compute derived metrics from base metrics and GPU telemetry data. Metrics are
        added in-place to the aggregated dictionary.

        Args:
            aggregated: The aggregated data dictionary (will be modified in-place)
        """
        gpu_count = self.calculate_gpu_count_from_telemetry(aggregated)

        if gpu_count is None or gpu_count == 0:
            self.debug(
                "Skipping derived GPU metrics: telemetry data not available or no GPUs found"
            )
            return

        metrics_added = []
        for metric_name, calculator_func in DERIVED_METRICS_REGISTRY.items():
            try:
                result = calculator_func(aggregated, gpu_count)
                if result is not None:
                    aggregated[metric_name] = result
                    metrics_added.append(metric_name)
            except Exception as e:
                self.warning(f"Failed to calculate derived metric '{metric_name}': {e}")

        if metrics_added:
            self.info(
                f"Added {len(metrics_added)} derived metric(s): {', '.join(metrics_added)} "
                f"(using {gpu_count} GPUs)"
            )

    def get_available_metrics(self, run_data: RunData) -> dict[str, dict[str, str]]:
        """
        Get metrics available in the loaded data.

        Extracts metric information from the aggregated data, which has a flat structure
        where metrics are stored at the top level (not nested under a "metrics" key).

        Args:
            run_data: RunData object with loaded aggregated data.

        Returns:
            Dictionary with two keys:
                - "display_names": dict mapping metric tag to display name
                - "units": dict mapping metric tag to unit string
        """
        if not run_data.aggregated:
            self.warning("No aggregated data available")
            return {"display_names": {}, "units": {}}

        display_names = {}
        units = {}

        for key, value in run_data.aggregated.items():
            if key in NON_METRIC_KEYS:
                continue

            if isinstance(value, dict) and "unit" in value and value is not None:
                display_names[key] = get_metric_display_name(key)
                units[key] = value["unit"]

        if not display_names:
            self.warning("No metrics found in aggregated data")
        else:
            self.info(
                f"Found {len(display_names)} available metrics: {sorted(display_names.keys())}"
            )

        return {"display_names": display_names, "units": units}

    def _read_jsonl_with_error_handling(
        self,
        jsonl_path: Path,
        parse_func: callable,
        raise_on_empty: bool = True,
        file_description: str = "JSONL",
    ) -> list[dict] | None:
        """
        Common utility for reading JSONL files with error handling.

        Args:
            jsonl_path: Path to JSONL file
            parse_func: Function to parse each line string into a dict
            raise_on_empty: Whether to raise error if no records found
            file_description: Description for log messages

        Returns:
            List of parsed records, or None if no records found and raise_on_empty=False

        Raises:
            DataLoadError: If file cannot be read or no records found when raise_on_empty=True
        """
        records = []
        corrupted_lines = 0

        try:
            with open(jsonl_path, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        record = parse_func(line)
                        records.append(record)
                    except (orjson.JSONDecodeError, Exception) as e:
                        corrupted_lines += 1
                        self.warning(
                            f"Skipping invalid line {line_num} in {jsonl_path}: {e}"
                        )
                        continue

            if corrupted_lines > 0:
                self.warning(
                    f"Skipped {corrupted_lines} corrupted lines in {jsonl_path}"
                )

            if not records:
                if raise_on_empty:
                    raise DataLoadError(
                        f"No valid records found in {file_description} file",
                        path=str(jsonl_path),
                    )
                else:
                    self.warning(
                        f"No valid records found in {file_description} file: {jsonl_path}"
                    )
                    return None

            return records

        except OSError as e:
            raise DataLoadError(
                f"Failed to read {file_description} file: {e}", path=str(jsonl_path)
            ) from e

    @staticmethod
    def _calculate_relative_timestamp_seconds(
        timestamp_ns: int, run_start_time_ns: int | None = None
    ) -> float:
        """
        Convert nanosecond timestamp to relative seconds.

        Args:
            timestamp_ns: Absolute timestamp in nanoseconds
            run_start_time_ns: Optional reference start time in nanoseconds.
                If provided, returns relative seconds from this start time.
                If None, returns absolute seconds.

        Returns:
            Timestamp in seconds (relative or absolute)
        """
        if run_start_time_ns:
            return (timestamp_ns - run_start_time_ns) / 1e9
        return timestamp_ns / 1e9

    def _load_jsonl(
        self, jsonl_path: Path, *, compute_derived_icl_stats: bool = True
    ) -> pd.DataFrame:
        """
        Load per-request data from JSONL file.

        Args:
            jsonl_path: Path to the profile_export.jsonl file.
            compute_derived_icl_stats: Whether to compute per-request
                ``inter_chunk_latency_*`` summary columns.

        Returns:
            DataFrame containing per-request data with flattened metrics.

        Raises:
            DataLoadError: If file cannot be read or parsed.
        """
        if not jsonl_path.exists():
            raise DataLoadError("JSONL file not found", path=str(jsonl_path))

        def parse_line(line: str) -> dict:
            metric_record = MetricRecordInfo.model_validate_json(line)
            return self._convert_to_flat_dict(
                metric_record, compute_derived_icl_stats=compute_derived_icl_stats
            )

        records = self._read_jsonl_with_error_handling(
            jsonl_path, parse_line, raise_on_empty=True, file_description="JSONL"
        )

        df = pd.DataFrame(records)
        self.info(f"Loaded {len(df)} records from {jsonl_path}")
        return df

    @staticmethod
    def _compute_inter_chunk_latency_stats(values: list[float]) -> dict[str, float]:
        """
        Compute per-request statistics from inter_chunk_latency array.

        These statistics are useful for analyzing stream health, jitter,
        and stability on a per-request basis.

        Args:
            values: List of inter-chunk latency values (in milliseconds).

        Returns:
            Dictionary mapping statistic names to computed values.
            Returns empty dict if values list is empty.
        """
        if not values:
            return {}

        arr = np.asarray(values, dtype=np.float64)
        p50, p95 = np.percentile(arr, [50, 95])
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        return {
            "inter_chunk_latency_avg": float(np.mean(arr)),
            "inter_chunk_latency_p50": float(p50),
            "inter_chunk_latency_p95": float(p95),
            "inter_chunk_latency_std": float(np.std(arr)),
            "inter_chunk_latency_min": min_val,
            "inter_chunk_latency_max": max_val,
            "inter_chunk_latency_range": max_val - min_val,
        }

    def _convert_to_flat_dict(
        self,
        record: MetricRecordInfo,
        *,
        compute_derived_icl_stats: bool = True,
    ) -> dict:
        """
        Convert a MetricRecordInfo Pydantic model to a flat dictionary for DataFrame.

        Args:
            record: Pydantic model from JSONL line.
            compute_derived_icl_stats: Whether to compute per-request
                ``inter_chunk_latency_*`` summary columns.

        Returns:
            Flattened dictionary with metrics and metadata at top level.
        """
        flat = {}

        flat.update(record.metadata.model_dump())

        for key, metric_value in record.metrics.items():
            if key == "inter_chunk_latency" and isinstance(metric_value.value, list):
                if compute_derived_icl_stats:
                    stats = self._compute_inter_chunk_latency_stats(metric_value.value)
                    flat.update(stats)
                continue
            flat[key] = metric_value.value

        if record.error:
            flat["error"] = record.error.model_dump()

        return flat

    def _load_aggregated_json(self, json_path: Path) -> dict[str, Any]:
        """
        Load aggregated statistics from JSON file.

        Parses the metrics in the JSON file into MetricResult objects for type-safe
        access to metric fields.

        Args:
            json_path: Path to the profile_export_aiperf.json file.

        Returns:
            Dictionary containing aggregated statistics. The "metrics" key contains
            a dict mapping metric tags to MetricResult objects.

        Raises:
            DataLoadError: If file cannot be read or parsed.
        """
        if not json_path.exists():
            raise DataLoadError("Required JSON file not found", path=str(json_path))

        try:
            with open(json_path, "rb") as f:
                data = orjson.loads(f.read())

            if "metrics" in data and isinstance(data["metrics"], dict):
                parsed_metrics = {}
                for tag, metric_data in data["metrics"].items():
                    try:
                        parsed_metrics[tag] = MetricResult(**metric_data)
                    except Exception as e:
                        self.warning(f"Failed to parse metric {tag}: {e}")
                        parsed_metrics[tag] = metric_data
                data["metrics"] = parsed_metrics

            self.info(f"Loaded aggregated data from {json_path}")
            return data
        except orjson.JSONDecodeError as e:
            raise DataLoadError(
                f"Failed to parse JSON file: {e}", path=str(json_path)
            ) from e
        except OSError as e:
            raise DataLoadError(
                f"Failed to read JSON file: {e}", path=str(json_path)
            ) from e

    def _load_timeslices_csv(self, csv_path: Path) -> pd.DataFrame:
        """
        Load timeslice data from CSV file.

        Args:
            csv_path: Path to the profile_export_aiperf_timeslices.csv file.

        Returns:
            DataFrame containing timeslice data in tidy/long format with columns:
            [Timeslice, Metric, Unit, Stat, Value]

        Raises:
            DataLoadError: If file cannot be read or parsed.
        """
        if not csv_path.exists():
            raise DataLoadError("Timeslices CSV file not found", path=str(csv_path))

        try:
            df = pd.read_csv(csv_path)

            expected_columns = ["Timeslice", "Metric", "Unit", "Stat", "Value"]
            if not all(col in df.columns for col in expected_columns):
                raise DataLoadError(
                    f"CSV file missing expected columns. Expected: {expected_columns}, "
                    f"Found: {list(df.columns)}",
                    path=str(csv_path),
                )

            self.info(
                f"Loaded timeslice data from {csv_path} ({len(df)} rows, "
                f"{df['Timeslice'].nunique()} timeslices)"
            )
            return df
        except pd.errors.ParserError as e:
            raise DataLoadError(
                f"Failed to parse CSV file: {e}", path=str(csv_path)
            ) from e
        except OSError as e:
            raise DataLoadError(
                f"Failed to read CSV file: {e}", path=str(csv_path)
            ) from e

    def _load_gpu_telemetry_jsonl(
        self, jsonl_path: Path, run_start_time_ns: int | None = None
    ) -> pd.DataFrame | None:
        """
        Load GPU telemetry time series data from JSONL file.

        Args:
            jsonl_path: Path to the gpu_telemetry_export.jsonl file.
            run_start_time_ns: Optional run start time in nanoseconds for relative timestamps.
                If not provided, timestamps will be kept as absolute values.

        Returns:
            DataFrame containing GPU telemetry data with flattened metrics,
            or None if the file doesn't exist.

        Raises:
            DataLoadError: If file exists but cannot be read or parsed.
        """
        if not jsonl_path.exists():
            self.debug(f"GPU telemetry file not found: {jsonl_path}")
            return None

        def parse_line(line: str) -> dict:
            data = orjson.loads(line.encode("utf-8"))

            telemetry_data = data.pop("telemetry_data", {})
            for legacy_name, nvidia_name in NVIDIA_TELEMETRY_FIELD_ALIASES.items():
                if legacy_name in telemetry_data and nvidia_name not in telemetry_data:
                    telemetry_data[nvidia_name] = telemetry_data[legacy_name]
            flat_record = {**data, **telemetry_data}

            if "timestamp_ns" in flat_record:
                flat_record["timestamp_s"] = self._calculate_relative_timestamp_seconds(
                    flat_record["timestamp_ns"], run_start_time_ns
                )

            return flat_record

        records = self._read_jsonl_with_error_handling(
            jsonl_path,
            parse_line,
            raise_on_empty=False,
            file_description="GPU telemetry",
        )

        if records is None:
            return None

        df = pd.DataFrame(records)
        self.info(
            f"Loaded {len(df)} GPU telemetry records from {jsonl_path} "
            f"({df['gpu_index'].nunique() if 'gpu_index' in df.columns else 0} GPUs)"
        )
        return df

    def _load_server_metrics_json(
        self, json_path: Path
    ) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        """
        Load server metrics from JSON export file (preferred format).

        Parses ServerMetricsExportData structure and extracts both time series
        data (from timeslices) and aggregated statistics. Handles all metric types
        (GAUGE, COUNTER, HISTOGRAM) and multi-endpoint configurations.

        Args:
            json_path: Path to the server_metrics_export.json file

        Returns:
            Tuple of (timeseries_df, aggregated_dict):
            - timeseries_df: Tidy DataFrame for time series plots, or None if no timeslices
            - aggregated_dict: Nested dict for multi-run comparison

        Raises:
            DataLoadError: If file exists but cannot be read or parsed
        """
        if not json_path.exists():
            self.debug(f"Server metrics JSON file not found: {json_path}")
            return None, {}

        try:
            with open(json_path, "rb") as f:
                data = orjson.loads(f.read())

            export_data = ServerMetricsExportData.model_validate(data)

            # Build aggregated dict
            aggregated: dict[str, Any] = {}
            rows: list[dict[str, Any]] = []

            for metric_name, metric_data in export_data.metrics.items():
                aggregated[metric_name] = {}

                for series in metric_data.series:
                    endpoint_url = series.endpoint_url or "unknown"
                    labels_key = (
                        orjson.dumps(
                            series.labels, option=orjson.OPT_SORT_KEYS
                        ).decode()
                        if series.labels
                        else "{}"
                    )

                    if endpoint_url not in aggregated[metric_name]:
                        aggregated[metric_name][endpoint_url] = {}

                    # Store aggregated stats
                    stats_value = (
                        series.stats if series.stats is not None else series.value
                    )
                    aggregated[metric_name][endpoint_url][labels_key] = {
                        "type": metric_data.type.value,
                        "stats": stats_value,
                        "unit": metric_data.unit,
                        "description": metric_data.description,
                        "timeslices": series.timeslices,
                    }

                    # Build time series rows from timeslices (if present)
                    if series.timeslices:
                        for ts in series.timeslices:
                            # Use midpoint of timeslice as timestamp
                            timestamp_ns = (ts.start_ns + ts.end_ns) // 2

                            row = {
                                "timestamp_ns": timestamp_ns,
                                "endpoint_url": endpoint_url,
                                "metric_name": metric_name,
                                "metric_type": metric_data.type.value,
                                "labels_json": labels_key,
                                "unit": metric_data.unit or "",
                            }

                            # Add type-specific fields
                            if isinstance(ts, GaugeTimeslice):
                                row["value"] = ts.avg
                                row["histogram_count"] = None
                                row["histogram_sum"] = None
                            elif isinstance(ts, CounterTimeslice):
                                row["value"] = ts.rate
                                row["histogram_count"] = None
                                row["histogram_sum"] = None
                            elif isinstance(ts, HistogramTimeslice):
                                row["value"] = ts.avg
                                row["histogram_count"] = ts.count
                                row["histogram_sum"] = ts.sum

                            rows.append(row)

            # Create DataFrame from rows
            df = pd.DataFrame(rows) if rows else None

            self.info(
                f"Loaded {len(export_data.metrics)} server metrics from {json_path} "
                f"({len(rows)} timeslice data points)"
            )
            return df, aggregated

        except orjson.JSONDecodeError as e:
            raise DataLoadError(
                f"Failed to parse server metrics JSON: {e}", path=str(json_path)
            ) from e
        except Exception as e:
            raise DataLoadError(
                f"Failed to load server metrics from JSON: {e}", path=str(json_path)
            ) from e

    def _load_server_metrics_parquet(
        self, parquet_path: Path
    ) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        """
        Load server metrics from Parquet export file (fast binary format).

        Parquet format stores server metrics in wide format with all labels
        as separate columns. This is the most efficient format for large
        datasets with high query performance.

        Args:
            parquet_path: Path to the server_metrics_export.parquet file

        Returns:
            Tuple of (timeseries_df, aggregated_dict):
            - timeseries_df: Tidy DataFrame for time series plots
            - aggregated_dict: Nested dict for multi-run comparison

        Raises:
            DataLoadError: If file exists but cannot be read or parsed
        """
        if not parquet_path.exists():
            self.debug(f"Server metrics Parquet file not found: {parquet_path}")
            return None, {}

        try:
            import pyarrow.parquet as pq

            # Read Parquet file
            table = pq.read_table(parquet_path)
            df_wide = table.to_pandas()

            # Identify label columns (columns that aren't core metrics)
            core_columns = {
                "endpoint_url",
                "metric_name",
                "metric_type",
                "description",
                "timestamp_ns",
                "value",
                "sum",
                "count",
                "bucket_le",
                "bucket_count",
            }
            label_columns = [c for c in df_wide.columns if c not in core_columns]

            # Parquet contains CUMULATIVE data - need to compute deltas
            # For histograms: buckets are in separate rows, use +Inf bucket for totals
            # Filter histogram data to only aggregate rows (bucket_le == '+Inf')
            is_histogram = df_wide["metric_type"] == "histogram"
            is_aggregate_bucket = df_wide["bucket_le"] == "+Inf"

            # For histograms, keep only +Inf bucket rows (total aggregates)
            # For other types, keep all rows
            df_filtered = df_wide[~is_histogram | is_aggregate_bucket].copy()

            self.debug(
                f"Filtered Parquet: {len(df_wide)} rows → {len(df_filtered)} rows "
                f"(removed per-bucket histogram rows)"
            )

            # Build series key for grouping
            df_filtered["labels_json"] = df_filtered.apply(
                lambda row: (
                    orjson.dumps(
                        {
                            k: row[k]
                            for k in label_columns
                            if pd.notna(row[k]) and row[k] != ""
                        },
                        option=orjson.OPT_SORT_KEYS,
                    ).decode()
                    if any(pd.notna(row[k]) and row[k] != "" for k in label_columns)
                    else "{}"
                ),
                axis=1,
            )

            # Group by metric + endpoint + labels to compute deltas
            rows = []
            grouped = df_filtered.groupby(
                ["metric_name", "endpoint_url", "labels_json", "metric_type"]
            )

            for (metric_name, endpoint_url, labels_json, metric_type), group in grouped:
                # Sort by timestamp
                group = group.sort_values("timestamp_ns")

                # Compute deltas for cumulative metrics (COUNTER and HISTOGRAM)
                if metric_type in ["counter", "histogram"]:
                    # For each timestamp, compute delta from previous
                    group["delta_count"] = group["count"].diff()
                    group["delta_sum"] = group["sum"].diff()

                    # First row has no previous - skip or use cumulative
                    # Skip first row to avoid large initial values
                    group = group[1:]

                    # Compute rate or average from deltas
                    if metric_type == "counter":
                        # For counters: use delta as the value (rate will be computed later)
                        computed_values = group["delta_count"]
                    else:
                        # For histograms: avg = delta_sum / delta_count
                        computed_values = (
                            group["delta_sum"] / group["delta_count"]
                        ).where(group["delta_count"] > 0, 0)

                else:
                    # GAUGE - use value directly (not cumulative)
                    computed_values = group["value"]

                # Create tidy rows
                for idx, computed_value in zip(
                    group.index, computed_values, strict=False
                ):
                    row_wide = group.loc[idx]
                    tidy_row = {
                        "timestamp_ns": row_wide["timestamp_ns"],
                        "endpoint_url": endpoint_url,
                        "metric_name": metric_name,
                        "metric_type": metric_type,
                        "labels_json": labels_json,
                        "unit": row_wide.get("unit", "")
                        if pd.notna(row_wide.get("unit"))
                        else "",
                        "value": computed_value if pd.notna(computed_value) else None,
                        "histogram_count": row_wide.get("delta_count")
                        if metric_type == "histogram"
                        else None,
                        "histogram_sum": row_wide.get("delta_sum")
                        if metric_type == "histogram"
                        else None,
                    }
                    rows.append(tidy_row)

            # Create tidy DataFrame
            df_tidy = pd.DataFrame(rows) if rows else None

            # Apply time-window aggregation to reduce data density
            # Parquet has 100-200x more points than JSON - downsample based on config
            if df_tidy is not None and not df_tidy.empty:
                if self.downsampling_config["enabled"]:
                    window_size_seconds = self.downsampling_config[
                        "window_size_seconds"
                    ]
                    aggregation_method = self.downsampling_config["aggregation_method"]
                    df_tidy = self._downsample_server_metrics_to_windows(
                        df_tidy,
                        window_size_ns=int(window_size_seconds * 1e9),
                        aggregation_method=aggregation_method,
                    )
                else:
                    self.info("Server metrics downsampling disabled by configuration")

            # Build aggregated dict (empty for Parquet - compute on demand)
            aggregated = {}

            unique_metrics = len(df_wide["metric_name"].unique())
            self.info(
                f"Loaded server metrics from Parquet: {unique_metrics} metrics, "
                f"{len(rows)} raw points → {len(df_tidy) if df_tidy is not None else 0} "
                f"windowed points (5s aggregation)"
            )

            return df_tidy, aggregated

        except ImportError as e:
            raise DataLoadError(
                "pyarrow is required to load Parquet files. Install with: pip install pyarrow",
                path=str(parquet_path),
            ) from e
        except Exception as e:
            raise DataLoadError(
                f"Failed to load server metrics from Parquet: {e}",
                path=str(parquet_path),
            ) from e

    def _downsample_server_metrics_to_windows(
        self,
        df: pd.DataFrame,
        window_size_ns: int = 5_000_000_000,
        aggregation_method: str = "mean",
    ) -> pd.DataFrame:
        """
        Downsample server metrics to time windows for efficient plotting.

        Aggregates high-frequency Parquet data into time windows (default 5s)
        to match JSON timeslice granularity and improve rendering performance.
        Reduces data points by ~100x while preserving visual fidelity.

        Args:
            df: Tidy server metrics DataFrame
            window_size_ns: Window size in nanoseconds (default: 5 seconds)
            aggregation_method: Method for aggregating values ("mean", "max", "min", "median")

        Returns:
            Downsampled DataFrame with same schema
        """
        if df.empty:
            return df

        # Validate aggregation method
        valid_methods = ["mean", "max", "min", "median"]
        if aggregation_method not in valid_methods:
            self.warning(
                f"Invalid aggregation method '{aggregation_method}', using 'mean'. "
                f"Valid options: {valid_methods}"
            )
            aggregation_method = "mean"

        # Create window bins
        min_ts = df["timestamp_ns"].min()
        df["window"] = ((df["timestamp_ns"] - min_ts) // window_size_ns).astype(int)

        # Group by (metric, endpoint, labels, window) and aggregate
        agg_funcs = {
            "timestamp_ns": "mean",  # Use window midpoint
            "value": aggregation_method,  # User-configurable aggregation
            "histogram_count": "sum",  # Sum counts (for histograms)
            "histogram_sum": "sum",  # Sum sums (for histograms)
            "metric_type": "first",  # Metadata (same for all in group)
            "unit": "first",
        }

        grouped = df.groupby(
            ["metric_name", "endpoint_url", "labels_json", "window"],
            dropna=False,
        ).agg(agg_funcs)

        # Reset index to get back to flat DataFrame
        df_downsampled = grouped.reset_index(drop=False)
        df_downsampled = df_downsampled.drop(columns=["window"])

        # Convert timestamp back to int
        df_downsampled["timestamp_ns"] = df_downsampled["timestamp_ns"].astype("int64")

        self.debug(
            f"Downsampled server metrics: {len(df)} → {len(df_downsampled)} rows "
            f"({len(df) / len(df_downsampled):.1f}x reduction, {window_size_ns / 1e9:.1f}s windows, "
            f"{aggregation_method} aggregation)"
        )

        return df_downsampled

    def _compute_aggregated_from_timeseries(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Compute aggregated statistics from time-series DataFrame.

        Used when Parquet is loaded but JSON is not available. Computes
        basic statistics (avg, min, max, p50, p95, p99) from time-series data.

        Args:
            df: Time-series DataFrame with columns: timestamp_ns, endpoint_url,
                metric_name, metric_type, value, labels_json, etc.

        Returns:
            Aggregated dict matching JSON format:
            {metric_name: {endpoint_url: {labels_key: {type, stats, unit, description}}}}
        """
        if df is None or df.empty:
            return {}

        aggregated: dict[str, Any] = {}

        # Group by metric, endpoint, labels
        grouped = df.groupby(["metric_name", "endpoint_url", "labels_json"])

        for (metric_name, endpoint_url, labels_json), group in grouped:
            # Initialize nested structure
            if metric_name not in aggregated:
                aggregated[metric_name] = {}
            if endpoint_url not in aggregated[metric_name]:
                aggregated[metric_name][endpoint_url] = {}

            # Compute statistics from values
            values = group["value"].dropna()

            if len(values) == 0:
                continue

            stats = {
                "avg": float(values.mean()),
                "min": float(values.min()),
                "max": float(values.max()),
                "p50": float(values.quantile(0.5)),
                "p95": float(values.quantile(0.95)),
                "p99": float(values.quantile(0.99)),
            }

            # Get metric type, unit, and description from first row
            metric_type = (
                group["metric_type"].iloc[0] if "metric_type" in group else None
            )
            unit = group["unit"].iloc[0] if "unit" in group else ""
            description = (
                group["description"].iloc[0]
                if "description" in group and pd.notna(group["description"].iloc[0])
                else ""
            )

            aggregated[metric_name][endpoint_url][labels_json] = {
                "type": metric_type,
                "stats": stats,
                "unit": unit,
                "description": description,
                "timeslices": None,  # Not computed here
            }

        self.info(
            f"Computed aggregated stats for {len(aggregated)} metrics from time-series data"
        )
        return aggregated

    def _classify_experiment_type(self, run_path: Path, run_name: str) -> str:
        """
        Classify run as baseline or treatment.

        Priority (highest to lowest):
        1. Pattern matching from plot_config.yaml
        2. Default from plot_config.yaml (or "treatment" if no config)

        Args:
            run_path: Path to the run directory
            run_name: Name of the run (typically directory name)

        Returns:
            "baseline" or "treatment"
        """
        if self.classification_config:
            for pattern in self.classification_config.baselines:
                if fnmatch(run_name, pattern) or fnmatch(str(run_path), pattern):
                    return "baseline"

            for pattern in self.classification_config.treatments:
                if fnmatch(run_name, pattern) or fnmatch(str(run_path), pattern):
                    return "treatment"

            return self.classification_config.default

        return "treatment"

    def _extract_experiment_group(self, run_path: Path, run_name: str) -> str:
        """
        Extract experiment group identifier from run path.

        If experiment classification is configured and the parent directory matches
        any baseline or treatment pattern, uses parent directory name.
        Otherwise uses run directory name.

        Args:
            run_path: Path to the run directory
            run_name: Name of the run (typically directory name)

        Returns:
            Experiment group identifier for grouping runs
        """
        # Try parent-based grouping if classification config exists
        if self.classification_config:
            parent = run_path.parent
            if parent and parent.name:
                parent_name = parent.name

                # Check if parent matches any baseline pattern
                for pattern in self.classification_config.baselines:
                    if fnmatch(parent_name, pattern):
                        return parent_name

                # Check if parent matches any treatment pattern
                for pattern in self.classification_config.treatments:
                    if fnmatch(parent_name, pattern):
                        return parent_name

        # Fallback: use run_name
        result = run_name if run_name else str(run_path.name)

        if not result:
            self.warning(
                f"Could not extract experiment_group from {run_path}, using full path"
            )
            result = str(run_path)

        return result

    @staticmethod
    def _extract_load_field(
        config: dict[str, Any], v2_field: str, legacy_field: str
    ) -> Any | None:
        """Resolve a per-phase load characteristic across YAML v2 and legacy.

        YAML v2 attaches per-phase fields (``concurrency``, ``requests``)
        to entries under ``input_config.phases[]`` and leaves the flat
        ``input_config.loadgen`` block as ``null``. Legacy artifacts put
        the same values directly on ``loadgen`` under their old names
        (``concurrency`` / ``request_count``).

        Prefer the v2 value (read from the ``profiling`` phase when
        present, else the first phase) so v2 artifacts resolve
        deterministically. Fall back to ``loadgen[legacy_field]`` for
        legacy artifacts, then to ``None``.
        """
        phases = config.get("phases")
        if isinstance(phases, list) and phases:
            profiling_phase = next(
                (
                    p
                    for p in phases
                    if isinstance(p, dict) and p.get("name") == "profiling"
                ),
                None,
            )
            candidate = profiling_phase or next(
                (p for p in phases if isinstance(p, dict)), None
            )
            if candidate is not None and v2_field in candidate:
                return candidate[v2_field]

        loadgen = config.get("loadgen")
        if isinstance(loadgen, dict) and legacy_field in loadgen:
            return loadgen[legacy_field]
        return None

    @staticmethod
    def _extract_model_name(config: dict[str, Any]) -> str | None:
        """Resolve the model name from an ``input_config`` block.

        YAML v2 stores it at ``models.items[].name``; legacy artifacts store
        it at ``endpoint.model_names``. YAML v2 wins when both are present;
        an empty/malformed ``models.items`` falls through to the legacy path.
        """
        models_block = config.get("models")
        if isinstance(models_block, dict):
            items = models_block.get("items")
            if (
                isinstance(items, list)
                and items
                and isinstance(items[0], dict)
                and items[0].get("name")
            ):
                return items[0]["name"]

        # Legacy: pre-YAML-v2 artifacts stored the model list on the endpoint block.
        endpoint = config.get("endpoint")
        if isinstance(endpoint, dict):
            names = endpoint.get("model_names")
            if names:
                return names[0]
        return None

    @staticmethod
    def _resolve_request_count(
        authored: int | None, aggregated: dict[str, Any]
    ) -> int | None:
        """Preserve authored bounds, otherwise use a finite observed total."""
        if authored is not None:
            return authored
        metrics = aggregated.get("metrics")
        if not isinstance(metrics, dict):
            metrics = aggregated
        counts = [
            metric.avg if isinstance(metric, JsonMetricResult) else metric.get("avg")
            for tag in ("request_count", "error_request_count")
            if isinstance(metric := metrics.get(tag), JsonMetricResult | dict)
        ]
        observed = [
            count
            for count in counts
            if isinstance(count, int | float) and is_finite_value(count) and count >= 0
        ]
        total = sum(observed) if observed else None
        return int(total) if is_finite_value(total) else None

    def _extract_metadata(
        self,
        run_path: Path,
        requests_df: pd.DataFrame | None,
        aggregated: dict[str, Any],
    ) -> RunMetadata:
        """
        Extract metadata from loaded data.

        Args:
            run_path: Path to the run directory.
            requests_df: DataFrame with per-request data, or None if not loaded.
            aggregated: Aggregated statistics dictionary containing input_config.

        Returns:
            RunMetadata object with extracted information.
        """
        run_name = run_path.name
        model = None
        concurrency = None
        request_count = None
        endpoint_type = None
        start_time = None
        end_time = None
        was_cancelled = False

        if aggregated and "input_config" in aggregated:
            config = aggregated["input_config"]

            model = self._extract_model_name(config)
            concurrency = self._extract_load_field(config, "concurrency", "concurrency")
            request_count = self._extract_load_field(
                config, "requests", "request_count"
            )

            if "endpoint" in config and "type" in config["endpoint"]:
                endpoint_type = config["endpoint"]["type"]

        # Request counts in input_config describe an authored bound. Trace
        # replay can omit that bound, so display the observed total instead.
        request_count = self._resolve_request_count(request_count, aggregated)

        if aggregated:
            start_time = aggregated.get("start_time")
            end_time = aggregated.get("end_time")
            was_cancelled = aggregated.get("was_cancelled", False)

            # Aggregate-only runs (sweep cells) carry no ``input_config``; the
            # sweep exporter stamps the resolved model into ``metadata.model``
            # instead. See ``_resolve_model_name_for_variation`` in
            # ``aiperf.cli_runner._sweep_aggregate``.
            if model is None:
                meta_block = aggregated.get("metadata")
                if isinstance(meta_block, dict):
                    stamped = meta_block.get("model")
                    if isinstance(stamped, str) and stamped:
                        model = stamped

        duration_seconds = None
        if (
            requests_df is not None
            and not requests_df.empty
            and "request_start_ns" in requests_df.columns
            and "request_end_ns" in requests_df.columns
        ):
            start_times = requests_df["request_start_ns"].dropna()
            end_times = requests_df["request_end_ns"].dropna()
            if not start_times.empty and not end_times.empty:
                duration = end_times.max() - start_times.min()
                if isinstance(duration, pd.Timedelta):
                    duration_seconds = duration.total_seconds()
                else:
                    duration_seconds = duration / 1e9

        experiment_type = self._classify_experiment_type(run_path, run_name)

        variation_label = self._resolve_variation_label(run_path, aggregated)

        # ``experiment_group`` is what the dashboard's MULTI_RUN view
        # uses to bucket runs. When the run dir name is a generic
        # counter (``run_0001``, ``trial_0001``), every cell collapses
        # into one bucket and the plot becomes unusable. Prefer the
        # cell-identity ``variation_label`` (which walks up generic
        # shells), and fall back to the
        # ``_extract_experiment_group`` behavior only when no label was
        # resolved.
        experiment_group_fallback = self._extract_experiment_group(run_path, run_name)
        experiment_group = variation_label or experiment_group_fallback

        return RunMetadata(
            run_name=run_name,
            run_path=run_path,
            model=model,
            concurrency=concurrency,
            request_count=request_count,
            duration_seconds=duration_seconds,
            endpoint_type=endpoint_type,
            start_time=start_time,
            end_time=end_time,
            was_cancelled=was_cancelled,
            experiment_type=experiment_type,
            experiment_group=experiment_group,
            variation_label=variation_label,
        )

    def _resolve_variation_label(
        self, run_path: Path, aggregated: dict[str, Any]
    ) -> str | None:
        """Recover the cell identity (``SweepVariation.label``) for this run.

        Two source kinds, tried in order:

        1. ``aggregated["metadata"]["variation_label"]`` — the orchestrator
           stamps this onto the per-cell aggregate JSON (see
           ``_export_one_variation_aggregate`` in
           ``src/aiperf/cli_runner/_sweep_aggregate.py``). Authoritative.
        2. **Path walk-up through generic shells.** The run directory's
           own name is often a generic counter that hides the cell:
           ``aggregate/`` (INDEPENDENT trials>1), ``run_NNNN``
           (per-run inside ``profile_runs``), ``trial_NNNN`` (REPEATED /
           INDEPENDENT trial counter), ``search_iter_NNNN`` (adaptive BO
           iteration counter). We walk up while the segment matches the
           generic set and stop at the first meaningful name.

           Concrete current-code (``orchestrator.py`` ``_resolve_artifact_dir``
           and ``sweep.py`` ``_format_dir_name``) examples:

           - ``<base>/concurrency_10/profile_runs/trial_0001/`` →
             ``concurrency_10``.
           - ``<base>/concurrency_10/aggregate/`` → ``concurrency_10``.
           - ``<base>/aggregate/concurrency_10/`` → ``concurrency_10``.
           - ``<base>/search_iter_0000/profile_runs/run_0001/`` →
             ``search_iter_0000`` (the BO iteration IS the cell identity
             for adaptive runs; we stop walking when we hit this name
             pattern only after consuming a generic ``run_NNNN`` /
             ``profile_runs`` ancestor).

        Used by the dashboard to group runs across scenarios. Per the
        ``feedback_never_aggregate_across_runs`` rule, runs with
        different ``variation_label``s must NOT be pooled — they are
        independent benchmarks.
        """
        meta_block = (
            aggregated.get("metadata") if isinstance(aggregated, dict) else None
        )
        if isinstance(meta_block, dict):
            label = meta_block.get("variation_label")
            if isinstance(label, str) and label:
                return label

        return self._meaningful_path_segment(run_path)

    def _meaningful_path_segment(self, run_path: Path) -> str | None:
        """Walk ``run_path`` upward through generic shell names.

        Generic names current code emits as carriers, not as cell
        identifiers (``aiperf.orchestrator.orchestrator._resolve_artifact_dir``
        + ``aiperf.config.sweep._format_dir_name``):

        - ``aggregate`` — INDEPENDENT trials>1 cell aggregate shell.
        - ``profile_runs`` — per-trial / per-run subtree wrapper.
        - ``run_NNNN`` — multi-run no-sweep counter.
        - ``trial_NNNN`` — REPEATED / INDEPENDENT trial counter.

        ``search_iter_NNNN`` is intentionally NOT in the generic set:
        for adaptive BO runs, the search iteration IS the cell identity
        (each iteration evaluates a distinct sample), so we stop at it.

        Stops at the first non-generic name and returns it. Falls back
        to ``run_path.name`` when every walked segment is generic
        (paths consisting entirely of trial / run counters), and to
        ``None`` only when the path itself has no name (e.g. ``"/"``).
        """
        import re

        generic_exact = {"aggregate", "profile_runs"}
        generic_pattern = re.compile(r"^(run|trial)_\d+$")

        current = run_path
        while current != current.parent:
            name = current.name
            if not name:
                break
            if name in generic_exact or generic_pattern.match(name):
                current = current.parent
                continue
            return name
        return run_path.name or None
