# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Ascend NPU collector (``npu-smi``).

The collector shells out to the driver CLI, so the tests replace
``_run_npu_smi`` with an in-process fake instead of requiring Ascend hardware
or a platform-specific shell script.
"""

from __future__ import annotations

import pytest

from aiperf.gpu_telemetry.constants import (
    ASCEND_GPU_TELEMETRY_PLATFORM,
    NPU_SOURCE_IDENTIFIER,
)
from aiperf.gpu_telemetry.npu_smi_collector import (
    NpuSmiTelemetryCollector,
    _parse_model_name,
    _parse_npu_ids,
    _parse_power_table,
)

OVERVIEW_TABLE = """
+---------------------------+---------------+-------------------------------+
| NPU   Name                | Health        | Power(W) Temp(C) AICore(%)    |
| Chip                      | Bus-Id        | AICore(%) Memory-Usage(MB)     |
+===========================+===============+===============================+
| 0     910B3               | OK            | 92.3     34      0            |
| 0                         | 0000:01:00.0  | 0        0/0     0/32768      |
| 1     910B3               | OK            | 95.1     36      0            |
| 1                         | 0000:02:00.0  | 0        0/0     0/32768      |
+---------------------------+---------------+-------------------------------+
"""

PARTIAL_OVERVIEW = """
+---------------------------+---------------+-------------------------------+
| NPU   Name                | Health        | Power(W) Temp(C) AICore(%)    |
+===========================+===============+===============================+
| 0     910B3               | OK            | 92.3     34      0            |
+---------------------------+---------------+-------------------------------+
"""

POWER_DETAIL = """
+-------------------+-----------------+
| NPU ID            | Power(W)        |
+===================+=================+
| 0                 | 92.3            |
+-------------------+-----------------+
"""

POWER_DETAIL_ONE = """
+-------------------+-----------------+
| NPU ID            | Power(W)        |
+===================+=================+
| 1                 | 95.1            |
+-------------------+-----------------+
"""

POWER_ALL = """
+-------------------+-----------------+
| NPU ID            | Power(W)        |
+===================+=================+
| 0                 | 92.3            |
| 1                 | 95.1            |
+-------------------+-----------------+
"""

NPU_LIST = """
+-----------+---------------+--------------+
| NPU ID    | Chip Count    | Chip Logic ID|
+===========+===============+==============+
| 0         | 1             | 0            |
| 1         | 1             | 1            |
+-----------+---------------+--------------+
"""


class _FakeNpuSmi:
    def __init__(self, *, overview: bool = True, partial: bool = False) -> None:
        self.overview = overview
        self.partial = partial

    def __call__(self, args: list[str]) -> str:
        command = " ".join(args)
        if command == "info -l":
            return NPU_LIST
        if command == "info":
            if not self.overview:
                raise RuntimeError("overview unavailable")
            return PARTIAL_OVERVIEW if self.partial else OVERVIEW_TABLE
        if command in {"info -t board -i 0", "info -t board -i 1"}:
            return "Product Name : 910B3\n"
        if command == "info -t power":
            return POWER_ALL
        if command == "info -t power -i 0":
            return POWER_DETAIL
        if command == "info -t power -i 1":
            return POWER_DETAIL_ONE
        raise RuntimeError(f"unexpected npu-smi invocation: {command}")


def _install_fake(
    monkeypatch: pytest.MonkeyPatch, *, overview: bool = True, partial: bool = False
) -> _FakeNpuSmi:
    fake = _FakeNpuSmi(overview=overview, partial=partial)
    monkeypatch.setattr("aiperf.gpu_telemetry.npu_smi_collector._run_npu_smi", fake)
    monkeypatch.setattr(
        "aiperf.gpu_telemetry.npu_smi_collector.shutil.which",
        lambda _: "/usr/bin/npu-smi",
    )
    return fake


@pytest.fixture
def fake_npu_smi(monkeypatch: pytest.MonkeyPatch) -> _FakeNpuSmi:
    return _install_fake(monkeypatch)


def test_parse_power_table_overview() -> None:
    samples = _parse_power_table(OVERVIEW_TABLE)

    assert samples[0]["power"] == pytest.approx(92.3)
    assert samples[0]["temperature"] == pytest.approx(34.0)
    assert samples[1]["power"] == pytest.approx(95.1)
    assert samples[1]["temperature"] == pytest.approx(36.0)


def test_parse_power_table_key_value_format() -> None:
    # Real npu-smi 25.10 output: one block per NPU, no table headers.
    text = """
	NPU ID                         : 0
	NPU Real-time Power(W)         : 409.0

"""

    samples = _parse_power_table(text)

    assert samples[0]["power"] == pytest.approx(409.0)


def test_parse_npu_ids_key_value_format() -> None:
    text = "\tTotal Count : 16\n\tNPU ID : 0\n\tNPU ID : 1\n"

    assert _parse_npu_ids(text) == [0, 1]


def test_parse_power_table_detail() -> None:
    samples = _parse_power_table(POWER_DETAIL)

    assert samples[0]["power"] == pytest.approx(92.3)


def test_parse_power_table_without_power_column_is_empty() -> None:
    assert _parse_power_table("| NPU ID | Health |\n| 0 | OK |") == {}


def test_parse_npu_ids() -> None:
    assert _parse_npu_ids(NPU_LIST) == [0, 1]


def test_parse_model_name_key_value() -> None:
    assert _parse_model_name("Product Name : 910B3\n") == "910B3"


def test_parse_model_name_table() -> None:
    assert _parse_model_name("| Product Name | 910B3 |\n") == "910B3"


def test_validate_environment_requires_npu_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "aiperf.gpu_telemetry.npu_smi_collector.shutil.which", lambda _: None
    )

    with pytest.raises(RuntimeError, match="npu-smi not found"):
        NpuSmiTelemetryCollector.validate_environment()


def test_validate_environment_accepts_fake_npu_smi(
    fake_npu_smi: _FakeNpuSmi,
) -> None:
    NpuSmiTelemetryCollector.validate_environment()


def test_validate_environment_falls_back_to_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(args: list[str]) -> str:
        if args == ["info", "-l"]:
            raise RuntimeError("info -l unsupported")
        if args == ["info"]:
            return OVERVIEW_TABLE
        raise RuntimeError(f"unexpected npu-smi invocation: {' '.join(args)}")

    monkeypatch.setattr("aiperf.gpu_telemetry.npu_smi_collector._run_npu_smi", fake)
    monkeypatch.setattr(
        "aiperf.gpu_telemetry.npu_smi_collector.shutil.which",
        lambda _: "/usr/bin/npu-smi",
    )

    NpuSmiTelemetryCollector.validate_environment()


@pytest.mark.asyncio
async def test_is_url_reachable(fake_npu_smi: _FakeNpuSmi) -> None:
    collector = NpuSmiTelemetryCollector(collection_interval=0.5)

    assert await collector.is_url_reachable() is True


def test_collect_records_uses_overview_table(fake_npu_smi: _FakeNpuSmi) -> None:
    collector = NpuSmiTelemetryCollector(collection_interval=0.5)
    collector._devices = collector._build_devices()
    collector._initialized = True

    records = collector._collect_records()

    assert len(records) == 2
    assert [record.gpu_uuid for record in records] == ["NPU-0", "NPU-1"]
    assert all(record.platform == ASCEND_GPU_TELEMETRY_PLATFORM for record in records)
    assert all(record.gpu_model_name == "910B3" for record in records)
    assert all(
        record.telemetry_source_url == NPU_SOURCE_IDENTIFIER for record in records
    )
    powers = [record.telemetry_data.ascend_power for record in records]
    temperatures = [record.telemetry_data.ascend_temperature for record in records]
    assert powers == pytest.approx([92.3, 95.1])
    assert temperatures == pytest.approx([34.0, 36.0])


def test_collect_records_falls_back_to_all_device_power_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake(monkeypatch, overview=False)

    collector = NpuSmiTelemetryCollector(collection_interval=0.5)
    collector._devices = collector._build_devices()
    collector._initialized = True

    records = collector._collect_records()

    assert len(records) == 2
    assert [record.gpu_uuid for record in records] == ["NPU-0", "NPU-1"]
    assert records[0].telemetry_data.ascend_power == pytest.approx(92.3)
    assert records[1].telemetry_data.ascend_power == pytest.approx(95.1)


def test_collect_records_queries_missing_device_individually(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake(monkeypatch, partial=True)

    collector = NpuSmiTelemetryCollector(collection_interval=0.5)
    collector._devices = collector._build_devices()
    collector._initialized = True

    records = collector._collect_records()

    assert len(records) == 2
    assert records[0].telemetry_data.ascend_power == pytest.approx(92.3)
    assert records[1].telemetry_data.ascend_power == pytest.approx(95.1)
