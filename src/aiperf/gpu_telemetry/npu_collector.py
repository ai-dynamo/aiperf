# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prometheus-based Ascend NPU telemetry collector.

Scrapes an NPU exporter (for example ``npu-exporter`` on port 8082) and maps
Ascend chip metrics onto ``TelemetryRecord`` fields. The exporter is the same
Prometheus contract srt-slurm consumes through its ``kind: custom`` GPU
exporter configuration, so any exporter exposing the standard metric names
works without code changes.

The collector also accepts a Prometheus query endpoint (``/api/v1/query``).
That mode is useful when the exporter is only reachable through a central
Prometheus/vmetrics service. The query endpoint URL carries the selector, so
the AgentX command line stays the same::

    --gpu-telemetry npu \
      'https://vmetrics.example/api/v1/query?nodes=node1,node2&interval=60'

or, with a full PromQL expression::

    --gpu-telemetry npu \
      'https://vmetrics.example/api/v1/query?query=npu_chip_info_power%7Bkubernetes_node%3D~%22node1%7Cnode2%22%7D&interval=60'

The NPU exporter reports **chip** power, not board or module power; the metric
header in the energy dashboard says so explicitly. Energy is derived from
``ascend_power`` by the energy-efficiency analyzer when the exporter provides
no cumulative counter.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse, urlunparse

import orjson
from prometheus_client.parser import text_string_to_metric_families

from aiperf.common.environment import Environment
from aiperf.common.mixins import (
    BaseMetricsCollectorMixin,
    TErrorCallback,
    TRecordCallback,
)
from aiperf.common.mixins.base_metrics_collector_mixin import (
    FetchResult,
    HttpTraceTiming,
)
from aiperf.common.models import GpuMetadata, TelemetryMetrics, TelemetryRecord
from aiperf.gpu_telemetry.constants import (
    ASCEND_GPU_TELEMETRY_PLATFORM,
    ASCEND_TO_FIELD_MAPPING,
)

__all__ = ["NpuTelemetryCollector"]

# Label names observed across npu-exporter versions. The first match wins.
_INDEX_LABELS = ("id", "chip_id", "npu_id", "gpu")
_IDENTITY_LABELS = ("device_id", "uuid", "serial_number", "serial")
_MODEL_LABELS = ("model_name", "modelName", "chip_name")
_HOSTNAME_LABELS = ("hostname", "Hostname", "kubernetes_node", "node")
_DEVICE_LABELS = ("device",)
_QUERY_PATH_SUFFIX = "/api/v1/query"
_CONSUMED_QUERY_PARAMS = frozenset({"query", "nodes", "node", "metric", "interval"})


def _first_label(labels: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = labels.get(name)
        if value:
            return value
    return None


def _finite_float(value: object) -> float | None:
    """Return ``value`` as a finite float, or ``None`` for a bad sample."""
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _is_prometheus_query_url(url: str) -> bool:
    """Return True for a Prometheus HTTP API query endpoint."""
    return urlparse(url).path.rstrip("/").endswith(_QUERY_PATH_SUFFIX)


def _selector_query(params: dict[str, list[str]]) -> str:
    """Build a PromQL selector from the ``nodes``/``metric`` URL parameters."""
    nodes_raw = params.get("nodes") or params.get("node") or []
    nodes = [
        node.strip() for value in nodes_raw for node in value.split(",") if node.strip()
    ]
    if not nodes:
        raise ValueError(
            "Prometheus NPU query URL must include a 'query' or 'nodes' "
            "selector so the run can be scoped to its NPU nodes"
        )
    node_pattern = "|".join(nodes)
    metric = (params.get("metric") or [""])[0].strip()
    if metric:
        return f'{metric}{{kubernetes_node=~"{node_pattern}"}}'
    # With no explicit metric, query every mapped Ascend chip metric so the
    # nodes shorthand returns power, temperature and AICore utilization.
    metric_pattern = "|".join(ASCEND_TO_FIELD_MAPPING)
    return f'{{__name__=~"{metric_pattern}", kubernetes_node=~"{node_pattern}"}}'


def _parse_interval(params: dict[str, list[str]]) -> float | None:
    interval_raw = (params.get("interval") or [None])[0]
    if interval_raw in (None, ""):
        return None
    try:
        interval = float(interval_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid interval in NPU query URL: {interval_raw!r}"
        ) from exc
    if not 0.01 <= interval <= 300.0:
        raise ValueError(f"interval in NPU query URL must be 0.01..300s: {interval}")
    return interval


def _build_query_url(url: str) -> tuple[str, float | None]:
    """Normalize a Prometheus query URL and return ``(url, interval_seconds)``.

    Supported URL shapes:
      * ``.../api/v1/query?query=<promql>&interval=60``
      * ``.../api/v1/query?nodes=node1,node2&interval=60``
      * ``.../api/v1/query?nodes=node1,node2&metric=npu_chip_info_power``

    ``interval`` is consumed by the collector and stripped from the HTTP
    request. ``query`` or ``nodes`` is required so the collector never
    accidentally pulls every NPU in the fleet. Parameters other than the
    consumed selector/cadence keys are preserved.
    """
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    query = (params.get("query") or [""])[0].strip()
    if not query:
        query = _selector_query(params)
    interval = _parse_interval(params)

    query_params = [
        (name, value)
        for name, value in parse_qsl(parsed.query, keep_blank_values=True)
        if name not in _CONSUMED_QUERY_PARAMS
    ]
    query_params.append(("query", query))
    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            urlencode(query_params),
            parsed.fragment,
        )
    )
    return normalized, interval


def _parse_text_sample(sample: Any) -> tuple[str, int] | None:
    """Return ``(telemetry_field, chip_index)`` for a mapped, finite sample."""
    field_name = ASCEND_TO_FIELD_MAPPING.get(sample.name.removesuffix("_total"))
    if field_name is None:
        return None
    if not math.isfinite(sample.value):
        return None
    raw_index = _first_label(sample.labels, _INDEX_LABELS)
    if raw_index is None:
        return None
    try:
        chip_index = int(raw_index)
    except ValueError:
        return None
    return field_name, chip_index


def _text_gpu_metadata(
    labels: dict[str, str],
    *,
    gpu_index: int,
    chip_index: int,
    hostname: str | None,
) -> GpuMetadata:
    identity = _first_label(labels, _IDENTITY_LABELS) or f"NPU-{chip_index}"
    if hostname:
        identity = f"{hostname}/{identity}"
    return GpuMetadata(
        gpu_index=gpu_index,
        gpu_uuid=identity,
        gpu_model_name=_first_label(labels, _MODEL_LABELS) or "Ascend NPU",
        device=_first_label(labels, _DEVICE_LABELS) or f"npu{chip_index}",
        hostname=hostname,
        platform=ASCEND_GPU_TELEMETRY_PLATFORM,
    )


def _query_gpu_metadata(
    metric: dict[str, str],
    *,
    node: str,
    raw_index: str,
    chip_index: int,
) -> GpuMetadata:
    return GpuMetadata(
        gpu_index=chip_index,
        gpu_uuid=f"{node}/{raw_index}",
        gpu_model_name=_first_label(metric, _MODEL_LABELS) or "Ascend NPU",
        device=f"npu{chip_index}",
        hostname=node,
        platform=ASCEND_GPU_TELEMETRY_PLATFORM,
    )


def _parse_query_metric(
    item: object,
) -> tuple[str, dict[str, str], int, str, str | None] | None:
    """Return ``(field, metric_labels, chip_id, raw_id, node)`` for one sample."""
    if not isinstance(item, dict):
        return None
    metric = item.get("metric")
    if not isinstance(metric, dict):
        return None
    metric_name = metric.get("__name__", "")
    field_name = ASCEND_TO_FIELD_MAPPING.get(str(metric_name).removesuffix("_total"))
    if field_name is None:
        return None
    raw_index = _first_label(metric, _INDEX_LABELS)
    if raw_index is None:
        return None
    try:
        chip_id = int(raw_index)
    except ValueError:
        return None
    node = _first_label(metric, ("kubernetes_node", "node", "hostname", "Hostname"))
    return field_name, metric, chip_id, raw_index, node


def _parse_query_value(item: object) -> tuple[float, float] | None:
    """Return ``(value, source_timestamp_s)`` from a Prometheus vector item."""
    if not isinstance(item, dict):
        return None
    value = item.get("value")
    if not isinstance(value, list) or len(value) < 2:
        return None
    raw_value = _finite_float(value[1])
    if raw_value is None:
        return None
    source_ts = _finite_float(value[0])
    return raw_value, source_ts if source_ts is not None else 0.0


def _ingest_query_item(
    item: object,
    samples: dict[int, dict[str, float]],
    metadata: dict[int, GpuMetadata],
    node_order: dict[str, int],
) -> float | None:
    """Merge one Prometheus vector item into the per-chip sample maps."""
    parsed_metric = _parse_query_metric(item)
    if parsed_metric is None:
        return None
    parsed_value = _parse_query_value(item)
    if parsed_value is None:
        return None
    field_name, metric, chip_id, raw_index, node_label = parsed_metric
    raw_value, source_ts = parsed_value
    node = node_label or "unknown"
    if node not in node_order:
        node_order[node] = len(node_order)
    chip_index = node_order[node] * 1000 + chip_id
    if chip_index not in metadata:
        metadata[chip_index] = _query_gpu_metadata(
            metric,
            node=node,
            raw_index=raw_index,
            chip_index=chip_index,
        )
    samples.setdefault(chip_index, {})[field_name] = raw_value
    return source_ts


class NpuTelemetryCollector(BaseMetricsCollectorMixin[TelemetryRecord]):
    """Collects Ascend NPU metrics from an exporter or Prometheus query URL.

    Args:
        npu_url: NPU exporter ``/metrics`` URL or Prometheus ``/api/v1/query``
            URL carrying a ``query``/``nodes`` selector.
        collection_interval: Seconds between collections. A URL
            ``interval=...`` parameter takes precedence.
        reachability_timeout: Timeout in seconds for reachability checks.
        record_callback: Optional async callback receiving records.
        error_callback: Optional async callback receiving collection errors.
        collector_id: Unique collector identifier.
    """

    @classmethod
    def validate_environment(cls) -> None:
        """Remote HTTP collector — no local environment to validate."""

    def __init__(
        self,
        npu_url: str,
        *,
        collection_interval: float = Environment.GPU.COLLECTION_INTERVAL,
        reachability_timeout: float = Environment.GPU.REACHABILITY_TIMEOUT,
        record_callback: TRecordCallback | None = None,
        error_callback: TErrorCallback | None = None,
        collector_id: str = "npu_telemetry_collector",
    ) -> None:
        self._query_mode = _is_prometheus_query_url(npu_url)
        if self._query_mode:
            npu_url, url_interval = _build_query_url(npu_url)
            if url_interval is not None:
                collection_interval = url_interval
        super().__init__(
            endpoint_url=npu_url,
            collection_interval=collection_interval,
            reachability_timeout=reachability_timeout,
            record_callback=record_callback,
            error_callback=error_callback,
            id=collector_id,
        )

    async def _fetch_metrics_text(self) -> FetchResult:
        """Fetch JSON from a Prometheus query endpoint.

        The base implementation intentionally rejects ``application/json`` so a
        ``/metrics`` parser does not loop on TRT-LLM-style payloads. Query mode
        expects JSON, so bypass that content-type guard.
        """
        if not self._query_mode:
            return await super()._fetch_metrics_text()

        if self.stop_requested:
            raise asyncio.CancelledError
        session = self._session
        if not session:
            raise RuntimeError("HTTP session not initialized")
        if session.closed:
            raise asyncio.CancelledError

        started = time.perf_counter_ns()
        async with session.get(self._endpoint_url) as response:
            response.raise_for_status()
            text = await response.text()
            content_type = response.headers.get("content-type")
        timing = HttpTraceTiming(
            start_perf_ns=started,
            first_byte_perf_ns=started,
            end_perf_ns=time.perf_counter_ns(),
        )
        response_hash = hash(text)
        is_duplicate = response_hash == self._last_response_hash
        self._last_response_hash = response_hash
        return FetchResult(
            text=text,
            trace_timing=timing,
            is_duplicate=is_duplicate,
            content_type=content_type.lower() if content_type else None,
        )

    async def _collect_and_process_metrics(self) -> None:
        fetch_result = await self._fetch_metrics_text()
        # The /metrics path can safely skip unchanged text. Query mode must
        # re-emit a duplicate because the Prometheus source may update slower
        # than the profiling window; otherwise a short run has no in-window
        # power samples at all and energy integration is unavailable.
        if fetch_result.is_duplicate and not self._query_mode:
            return
        if self._query_mode:
            records = self._parse_query_to_records(fetch_result.text or "")
        else:
            records = self._parse_metrics_to_records(fetch_result.text or "")
        await self._send_records_via_callback(records)

    def _parse_metrics_to_records(self, metrics_data: str) -> list[TelemetryRecord]:
        """Parse Prometheus text into one record per NPU chip.

        Args:
            metrics_data: Raw ``/metrics`` body from the NPU exporter.

        Returns:
            One ``TelemetryRecord`` per chip with a valid power sample.
        """
        if not metrics_data.strip():
            return []

        timestamp_ns = time.time_ns()
        samples: dict[tuple[str | None, int], dict[str, float]] = {}
        metadata: dict[tuple[str | None, int], GpuMetadata] = {}
        node_order: dict[str | None, int] = {}

        try:
            for family in text_string_to_metric_families(metrics_data):
                for sample in family.samples:
                    parsed = _parse_text_sample(sample)
                    if parsed is None:
                        continue
                    field_name, chip_index = parsed
                    hostname = _first_label(sample.labels, _HOSTNAME_LABELS)
                    if hostname not in node_order:
                        node_order[hostname] = len(node_order)
                    gpu_index = (
                        node_order[hostname] * 1000 + chip_index
                        if hostname
                        else chip_index
                    )
                    key = (hostname, chip_index)
                    if key not in metadata:
                        metadata[key] = _text_gpu_metadata(
                            sample.labels,
                            gpu_index=gpu_index,
                            chip_index=chip_index,
                            hostname=hostname,
                        )
                    samples.setdefault(key, {})[field_name] = sample.value
        except ValueError as exc:
            self.warning(f"Failed to parse NPU Prometheus metrics: {exc}")
            return []

        records: list[TelemetryRecord] = []
        for key, metrics in samples.items():
            if "ascend_power" not in metrics:
                continue
            records.append(
                TelemetryRecord(
                    timestamp_ns=timestamp_ns,
                    telemetry_source_url=self._display_url,
                    **metadata[key].model_dump(),
                    telemetry_data=TelemetryMetrics(**metrics),
                )
            )
        return records

    def _parse_query_to_records(self, payload: str) -> list[TelemetryRecord]:
        """Parse a Prometheus ``/api/v1/query`` JSON response into records.

        Multi-node responses are keyed by ``kubernetes_node`` so different
        nodes with the same chip ``id`` do not overwrite each other. The
        synthetic ``gpu_index`` is offset per node; ``gpu_uuid`` retains the
        real ``<node>/<chip-id>`` identity for reporting.
        """
        if not payload.strip():
            return []
        try:
            data = orjson.loads(payload)
        except (orjson.JSONDecodeError, ValueError) as exc:
            self.warning(f"Failed to parse NPU Prometheus query JSON: {exc}")
            return []
        if not isinstance(data, dict) or data.get("status") != "success":
            self.warning(f"Prometheus NPU query failed: {data}")
            return []
        payload_data = data.get("data")
        result = payload_data.get("result") if isinstance(payload_data, dict) else None
        if not isinstance(result, list):
            return []

        timestamp_ns = time.time_ns()
        samples: dict[int, dict[str, float]] = {}
        metadata: dict[int, GpuMetadata] = {}
        node_order: dict[str, int] = {}

        for item in result:
            source_ts = _ingest_query_item(item, samples, metadata, node_order)
            if source_ts is not None and source_ts > 0:
                timestamp_ns = max(timestamp_ns, int(source_ts * 1e9))

        records: list[TelemetryRecord] = []
        for chip_index, metrics in samples.items():
            if "ascend_power" not in metrics:
                continue
            records.append(
                TelemetryRecord(
                    timestamp_ns=timestamp_ns,
                    telemetry_source_url=self._display_url,
                    **metadata[chip_index].model_dump(),
                    telemetry_data=TelemetryMetrics(**metrics),
                )
            )
        return records
