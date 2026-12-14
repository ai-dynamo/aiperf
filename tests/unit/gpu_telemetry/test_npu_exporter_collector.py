# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Prometheus-based Ascend NPU collector."""

from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from aiperf.gpu_telemetry.constants import ASCEND_GPU_TELEMETRY_PLATFORM
from aiperf.gpu_telemetry.npu_collector import NpuTelemetryCollector

METRICS = """\
# HELP npu_chip_info_power NPU chip power in W
# TYPE npu_chip_info_power gauge
npu_chip_info_power{id="0",device_id="0000:01:00.0",model_name="950DT"} 1210.5
npu_chip_info_power{id="1",device_id="0000:02:00.0",model_name="950DT"} 1190.0
npu_chip_info_temperature{id="0",device_id="0000:01:00.0"} 45.0
npu_chip_info_temperature{id="1",device_id="0000:02:00.0"} 47.0
npu_chip_info_utilization{id="0",device_id="0000:01:00.0"} 88.0
npu_chip_info_utilization{id="1",device_id="0000:02:00.0"} 91.0
"""


def _collector() -> NpuTelemetryCollector:
    return NpuTelemetryCollector("http://node1:8082/metrics")


def test_parse_metrics_to_records() -> None:
    records = _collector()._parse_metrics_to_records(METRICS)

    assert len(records) == 2
    assert [record.gpu_index for record in records] == [0, 1]
    assert [record.gpu_uuid for record in records] == [
        "0000:01:00.0",
        "0000:02:00.0",
    ]
    assert all(record.platform == ASCEND_GPU_TELEMETRY_PLATFORM for record in records)
    assert all(record.gpu_model_name == "950DT" for record in records)
    assert records[0].telemetry_data.ascend_power == pytest.approx(1210.5)
    assert records[0].telemetry_data.ascend_temperature == pytest.approx(45.0)
    assert records[0].telemetry_data.ascend_aicore_utilization == pytest.approx(88.0)


def test_missing_power_is_skipped() -> None:
    text = """\
npu_chip_info_temperature{id="0",device_id="dev0"} 45.0
npu_chip_info_power{id="1",device_id="dev1"} 1200.0
"""

    records = _collector()._parse_metrics_to_records(text)

    assert len(records) == 1
    assert records[0].gpu_uuid == "dev1"


def test_non_finite_power_is_skipped() -> None:
    text = """\
npu_chip_info_power{id="0",device_id="dev0"} NaN
npu_chip_info_power{id="1",device_id="dev1"} 1200.0
"""

    records = _collector()._parse_metrics_to_records(text)

    assert len(records) == 1
    assert records[0].gpu_uuid == "dev1"


def test_chip_id_label_variant() -> None:
    text = 'npu_chip_info_power{chip_id="3",serial_number="SN-3"} 900.0\n'

    records = _collector()._parse_metrics_to_records(text)

    assert len(records) == 1
    assert records[0].gpu_index == 3
    assert records[0].gpu_uuid == "SN-3"


def test_empty_body() -> None:
    assert _collector()._parse_metrics_to_records("") == []


def test_multi_node_metrics_do_not_collide() -> None:
    text = """\
npu_chip_info_power{id="0",hostname="node1",device_id="dev0"} 100.0
npu_chip_info_power{id="0",hostname="node2",device_id="dev1"} 200.0
"""

    records = _collector()._parse_metrics_to_records(text)

    assert len(records) == 2
    assert [record.gpu_index for record in records] == [0, 1000]
    assert [record.gpu_uuid for record in records] == [
        "node1/dev0",
        "node2/dev1",
    ]
    assert [record.hostname for record in records] == ["node1", "node2"]


def test_credentials_are_redacted_from_telemetry_source_url() -> None:
    collector = NpuTelemetryCollector("http://alice:secret@node1:8082/metrics")

    records = collector._parse_metrics_to_records(
        'npu_chip_info_power{id="0",device_id="dev0"} 100.0\n'
    )

    assert records[0].telemetry_source_url == ("http://<redacted>@node1:8082/metrics")
    assert "alice" not in records[0].telemetry_source_url
    assert "secret" not in records[0].telemetry_source_url


QUERY_PAYLOAD = """\
{
  "status": "success",
  "data": {
    "resultType": "vector",
    "result": [
      {"metric": {"__name__": "npu_chip_info_power", "kubernetes_node": "node1", "id": "0", "model_name": "950DT"}, "value": [1700000000, "400.5"]},
      {"metric": {"__name__": "npu_chip_info_power", "kubernetes_node": "node1", "id": "1", "model_name": "950DT"}, "value": [1700000000, "401.5"]},
      {"metric": {"__name__": "npu_chip_info_power", "kubernetes_node": "node2", "id": "0", "model_name": "950DT"}, "value": [1700000001, "500.5"]},
      {"metric": {"__name__": "npu_chip_info_power", "kubernetes_node": "node2", "id": "1", "model_name": "950DT"}, "value": [1700000001, "501.5"]}
    ]
  }
}
"""


def _query_collector(nodes: str = "node1,node2") -> NpuTelemetryCollector:
    return NpuTelemetryCollector(
        f"http://vmetrics/api/v1/query?nodes={nodes}&interval=60"
    )


def test_query_url_multi_node_records() -> None:
    collector = _query_collector()

    records = collector._parse_query_to_records(QUERY_PAYLOAD)

    assert collector.collection_interval == pytest.approx(60.0)
    assert len(records) == 4
    assert [record.gpu_index for record in records] == [0, 1, 1000, 1001]
    assert [record.gpu_uuid for record in records] == [
        "node1/0",
        "node1/1",
        "node2/0",
        "node2/1",
    ]
    assert [record.hostname for record in records] == [
        "node1",
        "node1",
        "node2",
        "node2",
    ]
    assert records[0].telemetry_data.ascend_power == pytest.approx(400.5)
    assert records[2].telemetry_data.ascend_power == pytest.approx(500.5)


def test_query_url_keeps_full_promql() -> None:
    collector = NpuTelemetryCollector(
        "http://vmetrics/api/v1/query?query=npu_chip_info_power%7Bkubernetes_node%3D%22node1%22%7D&interval=30"
    )

    assert collector.endpoint_url == (
        "http://vmetrics/api/v1/query?"
        "query=npu_chip_info_power%7Bkubernetes_node%3D%22node1%22%7D"
    )
    assert collector.collection_interval == pytest.approx(30.0)


def test_query_url_requires_selector() -> None:
    with pytest.raises(ValueError, match="query.*nodes"):
        NpuTelemetryCollector("http://vmetrics/api/v1/query?interval=60")


def test_query_url_nodes_queries_all_mapped_metrics() -> None:
    collector = _query_collector()
    query = parse_qs(urlparse(collector.endpoint_url).query)["query"][0]

    assert "__name__=~" in query
    for metric in (
        "npu_chip_info_power",
        "npu_chip_info_temperature",
        "npu_chip_info_utilization",
    ):
        assert metric in query
    assert 'kubernetes_node=~"node1|node2"' in query


def test_query_url_preserves_unconsumed_params() -> None:
    collector = NpuTelemetryCollector(
        "http://vmetrics/api/v1/query?nodes=node1&interval=60&timeout=5s"
    )
    parsed = parse_qs(urlparse(collector.endpoint_url).query)

    assert parsed["timeout"] == ["5s"]
    assert "interval" not in parsed
    assert "__name__=~" in parsed["query"][0]
    assert 'kubernetes_node=~"node1"' in parsed["query"][0]


def test_query_url_invalid_json_is_skipped() -> None:
    assert _query_collector()._parse_query_to_records("{not json") == []


def test_query_mode_maps_all_mapped_metrics() -> None:
    payload = """{
      "status": "success",
      "data": {
        "result": [
          {"metric": {"__name__": "npu_chip_info_power", "kubernetes_node": "node1", "id": "0"}, "value": [1700000000, "100.5"]},
          {"metric": {"__name__": "npu_chip_info_temperature", "kubernetes_node": "node1", "id": "0"}, "value": [1700000000, "45"]},
          {"metric": {"__name__": "npu_chip_info_utilization", "kubernetes_node": "node1", "id": "0"}, "value": [1700000000, "88"]}
        ]
      }
    }"""

    records = _query_collector()._parse_query_to_records(payload)

    assert len(records) == 1
    assert records[0].telemetry_data.ascend_power == pytest.approx(100.5)
    assert records[0].telemetry_data.ascend_temperature == pytest.approx(45.0)
    assert records[0].telemetry_data.ascend_aicore_utilization == pytest.approx(88.0)


@pytest.mark.asyncio
async def test_query_mode_reemits_duplicate_response(monkeypatch) -> None:
    collector = _query_collector()
    records = []

    async def on_records(batch, collector_id: str) -> None:
        records.extend(batch)

    async def fetch_duplicate():
        return SimpleNamespace(text=QUERY_PAYLOAD, is_duplicate=True)

    collector._record_callback = on_records
    monkeypatch.setattr(collector, "_fetch_metrics_text", fetch_duplicate)

    await collector._collect_and_process_metrics()

    assert len(records) == 4


def test_query_credentials_are_redacted_from_source_url() -> None:
    collector = NpuTelemetryCollector(
        "http://alice:secret@vmetrics/api/v1/query?nodes=node1&interval=60"
    )

    records = collector._parse_query_to_records(QUERY_PAYLOAD)

    assert records
    assert "alice" not in records[0].telemetry_source_url
    assert "secret" not in records[0].telemetry_source_url
