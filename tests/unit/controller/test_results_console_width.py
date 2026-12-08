# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The end-of-run tables must be rendered at the terminal's own width.

ExporterManager re-renders the tables for a TTY at the width of the console the
controller hands it, so a console forced wider than the terminal makes the
terminal soft-wrap every table row.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import param

from aiperf.common.models import MetricResult, ProcessRecordsResult, ProfileResults
from aiperf.controller.system_controller import SystemController
from tests.harness import fixed_console


@pytest.mark.parametrize(
    "terminal_width",
    [
        param(60, id="narrow_60"),
        param(80, id="default_80"),
        param(140, id="wide_140"),
    ],
)  # fmt: skip
async def test_print_post_benchmark_info_narrow_terminal_keeps_terminal_width(
    system_controller: SystemController, terminal_width: int
) -> None:
    system_controller._profile_results = ProcessRecordsResult(
        results=ProfileResults(
            records=[
                MetricResult(
                    tag="request_latency", header="Request Latency", unit="ms", avg=1.0
                )
            ],
            completed=1,
            start_ns=1,
            end_ns=2,
        )
    )
    for helper in (
        "_print_cli_command",
        "_print_benchmark_duration",
        "_print_exported_file_infos",
        "_print_log_file_info",
    ):
        setattr(system_controller, helper, MagicMock())
    system_controller._run_kubernetes_auto_plot = AsyncMock()
    system_controller._announce_results_exported = AsyncMock()

    exporter_manager = MagicMock()
    exporter_manager.export_data = AsyncMock(return_value=[])
    exporter_manager.export_console = AsyncMock()
    with (
        patch(
            "aiperf.controller.system_controller.Console",
            return_value=fixed_console(terminal_width),
        ),
        patch(
            "aiperf.controller.system_controller.ExporterManager",
            return_value=exporter_manager,
        ),
    ):  # fmt: skip
        await system_controller._print_post_benchmark_info_and_metrics()

    exporter_manager.export_console.assert_awaited_once()
    console = exporter_manager.export_console.await_args.kwargs["console"]
    assert console.width == terminal_width
