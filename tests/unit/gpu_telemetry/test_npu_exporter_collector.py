# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Prometheus-based Ascend NPU collector."""

from __future__ import annotations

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
