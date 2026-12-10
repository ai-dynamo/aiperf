# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prometheus-based Ascend NPU telemetry collector.

Scrapes an NPU exporter (for example ``npu-exporter`` on port 8082) and maps
Ascend chip metrics onto ``TelemetryRecord`` fields. The exporter is the same
Prometheus contract srt-slurm consumes through its ``kind: custom`` GPU
exporter configuration, so any exporter exposing the standard metric names
works without code changes.

The NPU exporter reports **chip** power, not board or module power; the metric
header in the energy dashboard says so explicitly. Energy is derived from
``ascend_power`` by the energy-efficiency analyzer when the exporter provides
no cumulative counter.
"""

from __future__ import annotations

import time

from prometheus_client.parser import text_string_to_metric_families

from aiperf.common.environment import Environment
from aiperf.common.mixins import (
    BaseMetricsCollectorMixin,
    TErrorCallback,
    TRecordCallback,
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
_HOSTNAME_LABELS = ("hostname", "Hostname")
_DEVICE_LABELS = ("device",)


def _first_label(labels: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = labels.get(name)
        if value:
            return value
    return None


class NpuTelemetryCollector(BaseMetricsCollectorMixin[TelemetryRecord]):
    """Collects Ascend NPU metrics from a Prometheus exporter endpoint.

    Args:
        npu_url: URL of the NPU exporter metrics endpoint
            (e.g. ``http://node1:8082/metrics``).
        collection_interval: Seconds between collections.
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
        super().__init__(
            endpoint_url=npu_url,
            collection_interval=collection_interval,
            reachability_timeout=reachability_timeout,
            record_callback=record_callback,
            error_callback=error_callback,
            id=collector_id,
        )

    async def _collect_and_process_metrics(self) -> None:
        fetch_result = await self._fetch_metrics_text()
        if fetch_result.is_duplicate:
            return
        records = self._parse_metrics_to_records(fetch_result.text)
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
        samples: dict[int, dict[str, float]] = {}
        metadata: dict[int, GpuMetadata] = {}

        try:
            for family in text_string_to_metric_families(metrics_data):
                for sample in family.samples:
                    field_name = ASCEND_TO_FIELD_MAPPING.get(
                        sample.name.removesuffix("_total")
                    )
                    if field_name is None:
                        continue
                    value = sample.value
                    if isinstance(value, float) and (
                        value != value or value in (float("inf"), float("-inf"))
                    ):
                        continue
                    raw_index = _first_label(sample.labels, _INDEX_LABELS)
                    if raw_index is None:
                        continue
                    try:
                        chip_index = int(raw_index)
                    except ValueError:
                        continue
                    if chip_index not in metadata:
                        device = _first_label(sample.labels, _DEVICE_LABELS)
                        metadata[chip_index] = GpuMetadata(
                            gpu_index=chip_index,
                            gpu_uuid=_first_label(sample.labels, _IDENTITY_LABELS)
                            or f"NPU-{chip_index}",
                            gpu_model_name=_first_label(sample.labels, _MODEL_LABELS)
                            or "Ascend NPU",
                            device=device or f"npu{chip_index}",
                            hostname=_first_label(sample.labels, _HOSTNAME_LABELS),
                            platform=ASCEND_GPU_TELEMETRY_PLATFORM,
                        )
                    samples.setdefault(chip_index, {})[field_name] = value
        except ValueError as exc:
            self.warning(f"Failed to parse NPU Prometheus metrics: {exc}")
            return []

        records: list[TelemetryRecord] = []
        for chip_index, metrics in samples.items():
            if "ascend_power" not in metrics:
                continue
            records.append(
                TelemetryRecord(
                    timestamp_ns=timestamp_ns,
                    telemetry_source_url=self.endpoint_url,
                    **metadata[chip_index].model_dump(),
                    telemetry_data=TelemetryMetrics(**metrics),
                )
            )
        return records
