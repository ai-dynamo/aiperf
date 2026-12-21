# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DCGM_FI_DEV_XID_ERRORS holds the code of the last XID, not a running count."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from aiperf.common.accumulator_protocols import ExportContext
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.gpu_telemetry.accumulator import GPUTelemetryAccumulator
from aiperf.gpu_telemetry.constants import GPU_TELEMETRY_COUNTER_METRICS
from aiperf.plugin.enums import EndpointType
from tests.unit.conftest import make_run_from_cli
from tests.unit.post_processors.conftest import make_telemetry_record


def _accumulator() -> GPUTelemetryAccumulator:
    run = make_run_from_cli(
        CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
        )
    )
    pub = Mock()
    pub.publish = AsyncMock()
    return GPUTelemetryAccumulator(run=run, pub_client=pub)


async def _export_xid(samples: list[tuple[int, float]], start_ns: int):
    acc = _accumulator()
    for ts, xid in samples:
        await acc.process_record(
            make_telemetry_record(timestamp_ns=ts, nvidia_xid_errors=xid)
        )
    data = await acc.export_results(ExportContext(start_ns=start_ns))
    assert data is not None
    (endpoint,) = data.endpoints.values()
    (gpu,) = endpoint.gpus.values()
    return gpu.metrics["nvidia_xid_errors"]


def test_xid_errors_is_not_a_counter() -> None:
    assert "nvidia_xid_errors" not in GPU_TELEMETRY_COUNTER_METRICS


@pytest.mark.asyncio
async def test_new_xid_is_reported_by_its_code() -> None:
    # One XID 13 during profiling is reported as code 13, not as 13 errors
    # accumulated since a zero baseline.
    result = await _export_xid([(100, 0.0), (200, 0.0), (300, 13.0)], start_ns=150)
    assert result.max == 13.0
    assert result.min == 0.0


@pytest.mark.asyncio
async def test_lower_xid_after_a_higher_one_is_not_hidden() -> None:
    # XID 79 before warmup ended, then XID 13 during profiling. A counter
    # delta clamps 13 - 79 to 0 and hides the new error.
    result = await _export_xid([(100, 79.0), (200, 79.0), (300, 13.0)], start_ns=150)
    assert result.max == 79.0
    assert result.min == 13.0
