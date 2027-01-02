# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native artifact contracts survive without Python execution/collection DTOs."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import orjson
import pytest
from pydantic import ValidationError

from aiperf.common.enums import MetricConsoleGroup, PrometheusMetricType
from aiperf.common.models import (
    ErrorDetails,
    InputsFile,
    MetricRecordInfo,
    MetricRecordMetadata,
    MetricValue,
    SessionPayloads,
)
from aiperf.common.models.record_models import MetricResult
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    CounterStats,
    CounterTimeslice,
    GaugeMetricData,
    GaugeTimeslice,
    HistogramMetricData,
    HistogramStats,
    HistogramTimeslice,
    ServerMetricsExportData,
    TimeRangeFilter,
    UnknownMetricData,
)
from aiperf.common.models.trace_models import TraceDataExport
from aiperf.plot.core.data_loader import DataLoader
from aiperf.plot.exceptions import DataLoadError
from tests.harness.export_models import JsonExportData
from tests.harness.record_models import (
    BinaryResponse,
    RawRecordInfo,
    SlimRecord,
    SSEMessage,
    TextResponse,
)
from tests.harness.utils import AIPerfResults, AIPerfRunnerResult


def _metadata() -> dict:
    return {
        "session_num": 0,
        "request_start_ns": 1_000_000_000,
        "request_end_ns": 2_000_000_000,
        "worker_id": "worker-0",
        "record_processor_id": "processor-0",
        "benchmark_phase": "profiling",
    }


@pytest.mark.parametrize(
    "fixture",
    ["v1_streaming.json", "v1_nonfinite.json", "v1_schema_1_6_scalar_layout.json"],
)
def test_native_summary_goldens_are_readable(fixture: str) -> None:
    root = Path(__file__).resolve().parents[4]
    golden = root / "crates/results/src/export/golden" / fixture
    payload = orjson.loads(golden.read_bytes())
    export = JsonExportData.model_validate_json(golden.read_bytes())
    # Validate actual native serializer fixtures, not just a Python-created DTO.
    assert export.schema_version == "1.7"
    assert export.model_dump(mode="json", exclude_unset=True) == payload
    assert DataLoader()._load_aggregated_json(golden) == payload


@pytest.mark.parametrize("phase_map", ["metrics", "warmup_metrics"])
def test_native_server_metric_golden_retains_typed_series_and_ranges(
    phase_map: str, tmp_path: Path
) -> None:
    root = Path(__file__).resolve().parents[4]
    golden = root / "crates/results/tests/export/golden/server_metrics_export.json"
    payload = orjson.loads(golden.read_bytes())
    if phase_map == "warmup_metrics":
        payload[phase_map] = deepcopy(payload["metrics"])
    wire = orjson.dumps(payload)
    export = ServerMetricsExportData.model_validate(payload)
    from_wire = ServerMetricsExportData.model_validate_json(wire)
    restored = ServerMetricsExportData.model_validate_json(export.model_dump_json())
    assert restored == from_wire == export
    assert orjson.loads(export.model_dump_json(exclude_unset=True)) == payload
    expected_types = {
        "cache_config_info": GaugeMetricData,
        "num_requests_running": GaugeMetricData,
        "prompt_tokens_total": CounterMetricData,
        "request_latency_seconds": HistogramMetricData,
    }
    path = tmp_path / "server_metrics_export.json"
    path.write_bytes(wire)
    result = AIPerfResults(AIPerfRunnerResult(exit_code=0, output_dir=tmp_path))
    for parsed in (export, from_wire, restored, result.server_metrics_json):
        assert {
            name: type(metric) for name, metric in getattr(parsed, phase_map).items()
        } == expected_types
    frame, aggregated = DataLoader()._load_server_metrics_json(path)
    endpoint = "http://localhost:8081/metrics"
    assert isinstance(
        aggregated["prompt_tokens_total"][endpoint]["{}"]["stats"], CounterStats
    )
    assert isinstance(
        aggregated["request_latency_seconds"][endpoint]["{}"]["stats"], HistogramStats
    )
    assert frame is not None and frame["value"].tolist() == [2.0]
    assert orjson.dumps(payload) == wire
    assert export.summary.phase_time_ranges["profiling"] == TimeRangeFilter(
        1_000_000_000, 61_000_000_000
    )
    gauge = export.metrics["num_requests_running"].series[0]
    assert gauge.endpoint_url == "http://localhost:8081/metrics"
    assert gauge.labels == {"model": "llama"}
    assert gauge.stats.avg == 2.5
    assert gauge.timeslices[0].avg == 2.0
    assert gauge.timeslices[0].is_complete is None
    assert (
        export.model_dump(mode="json", exclude_none=True)["summary"][
            "phase_time_ranges"
        ]
        == payload["summary"]["phase_time_ranges"]
    )


@pytest.mark.parametrize("bounds", [(0, 0), (2, 1)])
def test_time_range_rejects_empty_or_reversed_bounds(bounds: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="less than"):
        TimeRangeFilter(*bounds)


@pytest.mark.parametrize("kind", list(PrometheusMetricType))
def test_union_keeps_existing_first_member_for_ambiguous_series(kind) -> None:
    # `type` is an enum, NOT a Literal discriminator. Do not silently change
    # nested Pydantic dispatch to AutoRoutedModel.from_json or reorder this union.
    export = ServerMetricsExportData.model_validate(
        {
            "summary": {
                "endpoints_configured": [],
                "endpoints_successful": [],
                "start_time": "2026-01-01T00:00:00",
                "end_time": "2026-01-01T00:00:01",
            },
            "metrics": {"ambiguous": {"type": kind, "description": "x", "series": []}},
        }
    )
    assert type(export.metrics["ambiguous"]) is GaugeMetricData
    assert export.metrics["ambiguous"].type == kind
    restored = ServerMetricsExportData.model_validate_json(export.model_dump_json())
    assert type(restored.metrics["ambiguous"]) is GaugeMetricData
    assert restored == export


@pytest.mark.parametrize("phase_map", ["metrics", "warmup_metrics"])
@pytest.mark.parametrize(
    "kind,model,stats,timeslice",
    [
        ("gauge", GaugeMetricData, {"avg": 2.0}, {"avg": 2.0, "min": 1.0, "max": 3.0}),
        ("counter", CounterMetricData, {"total": 4.0}, {"total": 4.0, "rate": 2.0}),
        (
            "histogram",
            HistogramMetricData,
            {"count": 2, "sum": 4.0},
            {"count": 2, "sum": 4.0, "avg": 2.0},
        ),
        (
            "unknown",
            UnknownMetricData,
            {"avg": 2.0},
            {"avg": 2.0, "min": 1.0, "max": 3.0},
        ),
        (
            "summary",
            GaugeMetricData,
            {"avg": 2.0},
            {"avg": 2.0, "min": 1.0, "max": 3.0},
        ),
    ],
)
def test_populated_server_metric_types_keep_extras_and_timeslices(
    phase_map, kind, model, stats, timeslice
) -> None:
    payload = {
        "summary": {
            "endpoints_configured": [],
            "endpoints_successful": [],
            "start_time": "2026-01-01T00:00:00",
            "end_time": "2026-01-01T00:00:01",
        },
        phase_map: {
            "metric": {
                "type": kind,
                "description": "x",
                "future_metric": {"keep": True},
                "series": [
                    {
                        "stats": stats | {"future_stat": 7},
                        "future_series": "kept",
                        "timeslices": [
                            {
                                "start_ns": 1,
                                "end_ns": 3,
                                "is_complete": False,
                                **timeslice,
                                "future_slice": 9,
                            }
                        ],
                    }
                ],
            }
        },
        "future_export": "kept",
    }
    wire = orjson.dumps(payload)
    for export in (
        ServerMetricsExportData.model_validate(payload),
        ServerMetricsExportData.model_validate_json(wire),
    ):
        metric = getattr(export, phase_map)["metric"]
        assert type(metric) is model
        assert metric.model_extra == {"future_metric": {"keep": True}}
        assert metric.series[0].model_extra == {"future_series": "kept"}
        assert metric.series[0].stats.model_extra == {"future_stat": 7}
        assert metric.series[0].timeslices[0].model_extra == {"future_slice": 9}
        assert orjson.loads(export.model_dump_json(exclude_unset=True)) == payload
    assert orjson.dumps(payload) == wire


@pytest.mark.parametrize("phase_map", ["metrics", "warmup_metrics"])
@pytest.mark.parametrize("kind", list(PrometheusMetricType))
def test_empty_warmup_and_profiling_series_keep_union_fallback(phase_map, kind) -> None:
    payload = {
        "summary": {
            "endpoints_configured": [],
            "endpoints_successful": [],
            "start_time": "2026-01-01T00:00:00",
            "end_time": "2026-01-01T00:00:01",
        },
        phase_map: {"empty": {"type": kind, "description": "x", "series": []}},
    }
    for export in (
        ServerMetricsExportData.model_validate(payload),
        ServerMetricsExportData.model_validate_json(orjson.dumps(payload)),
    ):
        assert type(getattr(export, phase_map)["empty"]) is GaugeMetricData
        assert getattr(export, phase_map)["empty"].type == kind


@pytest.mark.parametrize("phase_map", ["metrics", "warmup_metrics"])
@pytest.mark.parametrize(
    "metric",
    [
        None,
        {"type": [], "description": "x", "series": [{}]},
        {"type": "future-kind", "description": "x", "series": [{}]},
        {"type": "counter", "description": "x", "series": "bad"},
        {
            "type": "counter",
            "description": "x",
            "series": [{"stats": {"rate_avg": "bad"}}],
        },
        {
            "type": "histogram",
            "description": "x",
            "series": [
                {
                    "timeslices": [
                        {"start_ns": 1, "end_ns": 3, "count": "bad", "sum": 4, "avg": 2}
                    ]
                }
            ],
        },
    ],
)
def test_malformed_server_metrics_fail_validation(phase_map, metric) -> None:
    payload = {
        "summary": {
            "endpoints_configured": [],
            "endpoints_successful": [],
            "start_time": "2026-01-01T00:00:00",
            "end_time": "2026-01-01T00:00:01",
        },
        phase_map: {"bad": metric},
    }
    with pytest.raises(ValidationError):
        ServerMetricsExportData.model_validate(payload)
    with pytest.raises(ValidationError):
        ServerMetricsExportData.model_validate_json(orjson.dumps(payload))


@pytest.mark.parametrize("phase_map", ["metrics", "warmup_metrics"])
@pytest.mark.parametrize(
    "metric_name", ["my_counter", "metric.with/slashes", "请求:counter"]
)
@pytest.mark.parametrize(
    "series,relative_location",
    [
        ({"endpoint_url": 42}, ("endpoint_url",)),
        ({"stats": {"rate_avg": "bad"}}, ("stats", "rate_avg")),
    ],
)
def test_server_metric_validation_errors_keep_phase_and_metric_name(
    phase_map, metric_name, series, relative_location
) -> None:
    payload = {
        "summary": {
            "endpoints_configured": [],
            "endpoints_successful": [],
            "start_time": "2026-01-01T00:00:00",
            "end_time": "2026-01-01T00:00:01",
        },
        phase_map: {
            metric_name: {"type": "counter", "description": "x", "series": [series]}
        },
    }
    for validate in (
        lambda: ServerMetricsExportData.model_validate(payload),
        lambda: ServerMetricsExportData.model_validate_json(orjson.dumps(payload)),
    ):
        with pytest.raises(ValidationError) as error:
            validate()
        assert [entry["loc"] for entry in error.value.errors()] == [
            (phase_map, metric_name, "series", 0, *relative_location)
        ]


@pytest.mark.parametrize("content", [b"{invalid", b'{"summary": {}}'])
def test_malformed_optional_server_metric_artifact_is_skipped(
    content: bytes, tmp_path: Path
) -> None:
    root = Path(__file__).resolve().parents[4]
    fixture = root / "tests/unit/plot/fixtures/qwen_concurrency1"
    for name in ("profile_export_aiperf.json", "profile_export.jsonl"):
        (tmp_path / name).write_bytes((fixture / name).read_bytes())
    path = tmp_path / "server_metrics_export.json"
    path.write_bytes(content)
    with pytest.raises(DataLoadError):
        DataLoader()._load_server_metrics_json(path)
    with patch.object(DataLoader, "warning") as warning:
        run = DataLoader().load_run(tmp_path, load_per_request_data=False)
    assert run.server_metrics is None
    assert run.server_metrics_aggregated == {}
    assert any(
        "Failed to load server metrics from JSON" in str(call)
        for call in warning.call_args_list
    )


@pytest.mark.parametrize(
    "model,stats",
    [
        (CounterTimeslice, {"total": 2.0, "rate": 1.0}),
        (GaugeTimeslice, {"avg": 2.0, "min": 1.0, "max": 3.0}),
        (HistogramTimeslice, {"count": 2, "sum": 4.0, "avg": 2.0}),
    ],
)
def test_timeslice_boundaries_partial_and_extra_fields(model, stats) -> None:
    payload = {"start_ns": 10, "end_ns": 20, "is_complete": False, **stats, "custom": 7}
    value = model.model_validate(payload)
    assert value.model_dump(exclude_none=True) == payload
    assert model.model_validate_json(value.model_dump_json()) == value


def test_metric_record_keeps_typed_extras_and_nested_trace_semantics(tmp_path) -> None:
    payload = {
        "metadata": _metadata() | {"future_metadata": "kept"},
        "metrics": {"custom": {"value": 3.5, "unit": "widgets/s", "source": "native"}},
        "trace_data": {
            "trace_type": "aiohttp",
            "request_send_start_ns": 10,
            "request_send_end_ns": 20,
            "response_receive_start_ns": 30,
            "response_receive_end_ns": 50,
            "response_chunks_count": 2,
            "dns_lookup_start_ns": 1,
        },
        "future_record": {"x": 1},
    }
    record = MetricRecordInfo.model_validate(payload)
    assert type(record.trace_data) is TraceDataExport
    assert record.trace_data.sending_ns == 10
    assert record.trace_data.waiting_ns == 10
    assert record.trace_data.receiving_ns == 20
    assert record.trace_data.duration_ns == 40
    assert record.metrics["custom"].unit == "widgets/s"
    assert record.metrics["custom"].model_extra == {"source": "native"}
    assert record.metadata.model_extra == {"future_metadata": "kept"}
    assert record.model_extra == {"future_record": {"x": 1}}
    # Computed trace durations re-enter as allowed extras on read. Preserve
    # that existing model behavior; the public serialized shape is stable.
    restored = MetricRecordInfo.model_validate_json(record.model_dump_json())
    assert restored.model_dump(mode="json") == record.model_dump(mode="json")
    bad_typed_metric = payload | {"metrics": {"custom": {"value": 3.5}}}
    with pytest.raises(ValidationError):
        MetricRecordInfo.model_validate(bad_typed_metric)
    path = tmp_path / "profile_export.jsonl"
    path.write_bytes(
        orjson.dumps(payload)
        + b"\n{invalid}\n"
        + orjson.dumps(bad_typed_metric)
        + b"\n"
    )
    frame = DataLoader()._load_jsonl(path)
    assert len(frame) == 1
    assert frame["custom"].iloc[0] == 3.5


def test_metric_internal_serializer_and_summary_defaults() -> None:
    metric = MetricResult(
        tag="custom",
        header="Custom",
        unit="widgets/s",
        console_group=next(iter(MetricConsoleGroup)),
    )
    assert "console_group" not in metric.model_dump()
    assert "console_group" in metric.model_dump(context={"include_internal": True})
    assert metric.unit == "widgets/s"
    first = JsonExportData()
    first.runtime_submission_invalid_reasons.append("test")
    assert JsonExportData().runtime_submission_invalid_reasons == []
    summary = JsonExportData.model_validate(
        {"request_latency": {"avg": 2.5, "unit": "ms"}, "native_extension": {"x": 1}}
    )
    assert summary.request_latency.avg == 2.5
    assert summary.model_extra == {"native_extension": {"x": 1}}
    assert JsonExportData.model_validate_json(summary.model_dump_json()) == summary


def test_public_artifact_readers_parse_native_inputs_contract() -> None:
    assert {
        model.__name__: model.__module__
        for model in (
            ErrorDetails,
            InputsFile,
            MetricRecordInfo,
            MetricRecordMetadata,
            MetricValue,
            SessionPayloads,
        )
    } == {
        "ErrorDetails": "aiperf.common.models.error_models",
        "InputsFile": "aiperf.common.models.dataset_models",
        "MetricRecordInfo": "aiperf.common.models.record_models",
        "MetricRecordMetadata": "aiperf.common.models.record_models",
        "MetricValue": "aiperf.common.models.record_models",
        "SessionPayloads": "aiperf.common.models.dataset_models",
    }
    payload = {
        "data": [
            {
                "session_id": "session-0",
                "payloads": [
                    {
                        "model": "native-model",
                        "messages": [{"role": "user", "content": "hello"}],
                    }
                ],
            }
        ]
    }
    inputs = InputsFile.model_validate_json(orjson.dumps(payload))
    assert isinstance(inputs.data[0], SessionPayloads)
    assert inputs.data[0].session_id == "session-0"
    assert inputs.data[0].payloads == payload["data"][0]["payloads"]
    assert InputsFile().data is not InputsFile().data


def test_native_artifact_harness_reads_raw_summary_inputs_and_scrapes(tmp_path) -> None:
    summary = {
        "schema_version": "1.5",
        "request_count": {"unit": "requests", "avg": 1.0},
    }
    raw = {
        "metadata": _metadata(),
        "start_perf_ns": 7,
        "payload": {"model": "native", "prompt": "hello"},
        "responses": [
            {"perf_ns": 8, "packets": [{"name": "data", "value": '{"text":"ok"}'}]},
            {"perf_ns": 9, "text": "done"},
            {
                "perf_ns": 10,
                "raw_bytes": "_w==",
                "content_type": "application/octet-stream",
            },
        ],
    }
    (tmp_path / "profile_export_aiperf.json").write_bytes(orjson.dumps(summary))
    (tmp_path / "profile_export_raw.jsonl").write_bytes(orjson.dumps(raw) + b"\n")
    (tmp_path / "inputs.json").write_bytes(
        orjson.dumps({"data": [{"session_id": "s", "payloads": [raw["payload"]]}]})
    )
    scrape = {
        "endpoint_url": "http://localhost:8000/metrics",
        "timestamp_ns": 10,
        "endpoint_latency_ns": 2,
        "metrics": {"requests": [{"value": 1.0}]},
    }
    (tmp_path / "server_metrics_export.jsonl").write_bytes(orjson.dumps(scrape) + b"\n")
    result = AIPerfResults(AIPerfRunnerResult(exit_code=0, output_dir=tmp_path))
    assert result.request_count == 1
    assert isinstance(result.inputs, InputsFile)
    assert result.inputs.data[0].payloads == [raw["payload"]]
    record = result.raw_records[0]
    assert isinstance(record, RawRecordInfo)
    assert [type(response) for response in record.responses] == [
        SSEMessage,
        TextResponse,
        BinaryResponse,
    ]
    assert record.responses[0].get_json() == {"text": "ok"}
    assert record.responses[2].raw_bytes == b"\xff"
    assert isinstance(result.server_metrics_jsonl[0], SlimRecord)
    assert result.server_metrics_jsonl[0].metrics["requests"][0].value == 1.0
    assert RawRecordInfo.model_validate_json(record.model_dump_json()) == record
    assert InputsFile().data == []
    assert (
        InputsFile.model_validate_json(result.inputs.model_dump_json()) == result.inputs
    )
    with pytest.raises(ValidationError):
        SlimRecord.model_validate(
            scrape | {"metrics": {"bad": [{"value": 1, "buckets": {}}]}}
        )
