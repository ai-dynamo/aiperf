# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for export model serialization edge cases."""

from datetime import UTC, datetime
from typing import Any

import orjson
import pytest
from pydantic import ValidationError

from aiperf.common.models.export_models import JsonMetricResult
from tests.harness.export_models import (
    EndpointData,
    GpuSummary,
    JsonExportData,
    TelemetryExportData,
    TelemetrySummary,
)
from tests.harness.telemetry_models import (
    GpuMetadata,
    TelemetryMetrics,
    TelemetryRecord,
)


class TestPythonAIPerfExportContract:
    @pytest.mark.parametrize("reasons", [[], ["insufficient_profile_metric_coverage"]])
    def test_explicit_runtime_reasons_and_full_metric_order(
        self, reasons: list[str]
    ) -> None:
        metric = JsonMetricResult(unit="ms", avg=10.0)
        export = JsonExportData(
            schema_version=JsonExportData.SCHEMA_VERSION,
            output_token_throughput_per_user=metric,
            full_decode_duration=metric,
            full_response_inter_token_latency=metric,
            full_response_output_token_throughput_per_user=metric,
            output_sequence_length=metric,
            was_cancelled=False,
            runtime_submission_invalid_reasons=reasons,
            is_complete=True,
        )
        payload = orjson.loads(
            orjson.dumps(
                export.model_dump(mode="json", exclude_none=True, exclude_unset=True)
            )
        )
        assert payload["schema_version"] == "1.7"
        assert payload["runtime_submission_invalid_reasons"] == reasons
        assert list(payload) == [
            "schema_version",
            "output_token_throughput_per_user",
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
            "output_sequence_length",
            "was_cancelled",
            "runtime_submission_invalid_reasons",
            "is_complete",
        ]
        restored = JsonExportData.model_validate(payload)
        assert restored.runtime_submission_invalid_reasons == reasons


class TestGpuSummaryHostnameDefault:
    """GpuSummary.hostname must default so exclude_none round-trips survive."""

    def test_exclude_none_round_trip_with_missing_hostname(self) -> None:
        """hostname=None must validate after exclude_none dump.

        dcgm_collector sets hostname from an optional Prometheus label. Message
        serialization uses model_dump(exclude_none=True), so a None hostname is
        omitted on the wire. Without a default, receive-side model_validate fails
        with 'Field required' and profile finalization hangs.
        """
        gpus = {
            "gpu_0": GpuSummary(
                gpu_index=0,
                gpu_name="GPU",
                gpu_uuid="GPU-0",
                hostname=None,
                namespace=None,
                pod_name=None,
                metrics={},
            )
        }
        now = datetime(2026, 1, 1, tzinfo=UTC)
        data = TelemetryExportData(
            summary=TelemetrySummary(start_time=now, end_time=now),
            endpoints={"localhost:9400": EndpointData(gpus=gpus)},
        )

        wire = data.model_dump(
            exclude_none=True,
            mode="json",
            context={"include_internal": True},
        )
        gpu0 = wire["endpoints"]["localhost:9400"]["gpus"]["gpu_0"]
        assert "hostname" not in gpu0

        restored = TelemetryExportData.model_validate(orjson.loads(orjson.dumps(wire)))
        assert restored.endpoints["localhost:9400"].gpus["gpu_0"].hostname is None


def _native_gpu_object(**overrides: Any) -> dict[str, Any]:
    """One GPU summary object exactly as the native export emits it.

    Field evidence (results crate export module, `genai_perf.rs`):
    - `TelemetryGpu` fields.
    - Per-GPU object emission. `gpu_index`, `gpu_name`,
      `gpu_uuid`, `platform` and `metrics` are always inserted; `hostname`,
      `namespace` and `pod_name` are inserted only when `Some`, so a
      native run whose telemetry source carries no hostname
      (e.g. `hostname: None` in the gpu_telemetry collector's `collector.rs` and
      `vendor_worker.rs`) omits the key entirely.
    - Per-metric objects follow `metric_object`: `unit` is
      always present; the percentile keys are exactly p1/p5/p10/p25/p50/p75/
      p90/p95/p99 and each stat key is omitted when absent.
    """
    gpu: dict[str, Any] = {
        "gpu_index": 0,
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "gpu_uuid": "GPU-9f86d081-ad97-4658-a6a4-3f7b25f0a5b7",
        "platform": "nvidia",
        "metrics": {
            "nvidia_power_usage": {
                "unit": "W",
                "avg": 512.34,
                "p1": 500.0,
                "p5": 501.0,
                "p10": 502.0,
                "p25": 505.0,
                "p50": 512.0,
                "p75": 520.0,
                "p90": 525.0,
                "p95": 530.0,
                "p99": 540.0,
                "min": 498.0,
                "max": 545.0,
                "std": 11.2,
            }
        },
    }
    # Native inserts hostname/namespace/pod_name between `platform` and
    # `metrics` when present (`genai_perf.rs`); key order is not
    # load-bearing for validation, only presence/absence is.
    gpu.update(overrides)
    return gpu


def _native_telemetry_data(gpu_object: dict[str, Any]) -> dict[str, Any]:
    """The `telemetry_data` block of a native `profile_export_aiperf.json`.

    Envelope evidence (results crate export module, `genai_perf.rs`): the summary
    carries endpoints_configured/endpoints_successful plus ISO-8601
    start_time/end_time; endpoint keys pass through
    `normalize_endpoint_display` (`export.rs`), which
    strips the URL scheme and any `/metrics` suffix.
    """
    return {
        "summary": {
            "endpoints_configured": ["http://localhost:9400/metrics"],
            "endpoints_successful": ["http://localhost:9400/metrics"],
            "start_time": "2026-09-12T13:52:18.123456",
            "end_time": "2026-09-12T13:53:18.654321",
        },
        "endpoints": {"localhost:9400": {"gpus": {"gpu_0": gpu_object}}},
    }


class TestRawTelemetryArtifactModels:
    """Raw native telemetry rows stay readable without Python accumulation."""

    @pytest.mark.parametrize(
        "alias,canonical",
        [
            ("gpu_power_usage", "nvidia_power_usage"),
            ("energy_consumption", "nvidia_energy_consumption"),
            ("gpu_utilization", "nvidia_gpu_utilization"),
            ("mem_utilization", "nvidia_memory_utilization"),
            ("gpu_memory_used", "nvidia_memory_used"),
            ("gpu_temperature", "nvidia_temperature"),
            ("sm_utilization", "nvidia_sm_utilization"),
            ("decoder_utilization", "nvidia_decoder_utilization"),
            ("encoder_utilization", "nvidia_encoder_utilization"),
            ("jpg_utilization", "nvidia_jpg_utilization"),
            ("xid_errors", "nvidia_xid_errors"),
            ("power_violation", "nvidia_power_violation"),
        ],
    )
    def test_metric_aliases_serialize_canonical_names(
        self, alias: str, canonical: str
    ) -> None:
        metrics = TelemetryMetrics.model_validate({alias: 12.5})
        assert metrics.model_dump(exclude_none=True) == {canonical: 12.5}
        assert TelemetryMetrics.model_validate({canonical: 12.5}) == metrics

    @pytest.mark.parametrize(
        "platform,source,metric",
        [
            ("nvidia", "pynvml://localhost", "nvidia_power_usage"),
            ("amd", "amdsmi://localhost", "amd_power"),
            ("unknown", "http://localhost:9400/metrics", "custom_sensor"),
        ],
    )
    def test_native_raw_row_json_round_trip(
        self, platform: str, source: str, metric: str
    ) -> None:
        # TelemetryRow in the engine capture `gpu_telemetry.rs` omits absent
        # metadata and serializes collector metric names without a closed schema.
        payload = {
            "gpu_index": 0,
            "gpu_uuid": "GPU-0",
            "gpu_model_name": "GPU",
            "platform": platform,
            "timestamp_ns": 1_700_000_000_000_000_000,
            "telemetry_source_url": source,
            "telemetry_data": {metric: 125.0},
        }
        record = TelemetryRecord.model_validate_json(orjson.dumps(payload))
        assert isinstance(record, GpuMetadata)
        assert isinstance(record.telemetry_data, TelemetryMetrics)
        assert record.hostname is None
        assert record.pci_bus_id is None
        assert record.device is None
        assert record.namespace is None
        assert record.pod_name is None
        assert record.record_type == "gpu_telemetry"
        assert orjson.loads(record.model_dump_json(exclude_none=True)) == payload

    def test_defaults_and_custom_metrics_are_independent(self) -> None:
        metadata = GpuMetadata(gpu_index=0, gpu_uuid="GPU-0", gpu_model_name="GPU")
        assert metadata.platform == "unknown"
        assert TelemetryMetrics().model_dump(exclude_none=True) == {}
        custom = TelemetryMetrics.model_validate({"custom_sensor": 3.0})
        assert custom.model_dump(exclude_none=True) == {"custom_sensor": 3.0}
        assert TelemetryMetrics().model_dump(exclude_none=True) == {}

    def test_raw_row_still_requires_source_and_metrics(self) -> None:
        with pytest.raises(ValidationError) as error:
            TelemetryRecord.model_validate(
                {"gpu_index": 0, "gpu_uuid": "GPU-0", "gpu_model_name": "GPU"}
            )
        assert {item["loc"] for item in error.value.errors()} == {
            ("timestamp_ns",),
            ("telemetry_source_url",),
            ("telemetry_data",),
        }


class TestNativeTelemetryExportValidation:
    """The Python DTO must parse native profile-export telemetry.

    The native export omits `hostname`/`namespace`/`pod_name` when the
    telemetry source has no value for them; before GpuSummary.hostname gained
    a default, such artifacts failed TelemetryExportData.model_validate with
    'Field required'.
    """

    def test_native_summary_json_without_hostname_validates(self) -> None:
        """Native GPU object with hostname omitted parses to hostname=None."""
        payload = _native_telemetry_data(_native_gpu_object())
        gpu_json = payload["endpoints"]["localhost:9400"]["gpus"]["gpu_0"]
        assert "hostname" not in gpu_json

        data = TelemetryExportData.model_validate(payload)
        gpu = data.endpoints["localhost:9400"].gpus["gpu_0"]
        assert gpu.hostname is None
        assert gpu.namespace is None
        assert gpu.pod_name is None
        assert gpu.metrics["nvidia_power_usage"].avg == 512.34

    def test_native_profile_export_without_hostname_validates(self) -> None:
        """The full JsonExportData envelope accepts the hostname-less block."""
        export = JsonExportData.model_validate(
            {"telemetry_data": _native_telemetry_data(_native_gpu_object())}
        )
        assert export.telemetry_data is not None
        gpu = export.telemetry_data.endpoints["localhost:9400"].gpus["gpu_0"]
        assert gpu.hostname is None

    def test_native_summary_json_with_hostname_validates(self) -> None:
        """A populated hostname is preserved, not dropped or defaulted."""
        payload = _native_telemetry_data(
            _native_gpu_object(hostname="compute-node-17", pod_name="worker-0")
        )
        data = TelemetryExportData.model_validate(payload)
        gpu = data.endpoints["localhost:9400"].gpus["gpu_0"]
        assert gpu.hostname == "compute-node-17"
        assert gpu.pod_name == "worker-0"
        assert gpu.namespace is None

    def test_missing_required_gpu_field_still_rejected(self) -> None:
        """The default is additive-permissive: required fields stay required."""
        gpu = _native_gpu_object()
        del gpu["gpu_uuid"]
        with pytest.raises(ValidationError):
            TelemetryExportData.model_validate(_native_telemetry_data(gpu))
