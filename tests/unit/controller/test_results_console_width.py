# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The end-of-run tables must be rendered at the terminal's own width.

ExporterManager re-renders the tables for a TTY at the width of the console the
controller hands it, so a console forced wider than the terminal makes the
terminal soft-wrap every table row.
"""

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest import param

from aiperf.common.models import MetricResult, ProcessRecordsResult, ProfileResults
from aiperf.controller.system_controller import SystemController, _writes_to_tty
from tests.harness import fixed_console


class _Stream(io.StringIO):
    def __init__(self, isatty: bool) -> None:
        super().__init__()
        self._isatty = isatty

    def isatty(self) -> bool:
        return self._isatty


@pytest.mark.parametrize(
    ("is_terminal", "isatty", "width", "expected_width"),
    [
        param(True, True, 60, 60, id="narrow_tty"),
        param(True, True, 80, 80, id="default_tty"),
        param(True, True, 140, 140, id="wide_tty"),
        param(False, False, 80, 100, id="redirected_default"),
        param(False, False, 140, 140, id="redirected_wide"),
        # FORCE_COLOR or TTY_COMPATIBLE=1 make Rich report a terminal for a pipe.
        param(True, False, 80, 100, id="forced_terminal_redirected"),
        param(True, False, 140, 140, id="forced_terminal_redirected_wide"),
    ],
)  # fmt: skip
async def test_print_post_benchmark_info_respects_output_width(
    system_controller: SystemController,
    is_terminal: bool,
    isatty: bool,
    width: int,
    expected_width: int,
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
            return_value=fixed_console(
                width, file=_Stream(isatty), force_terminal=is_terminal
            ),
        ),
        patch(
            "aiperf.controller.system_controller.ExporterManager",
            return_value=exporter_manager,
        ),
    ):  # fmt: skip
        await system_controller._print_post_benchmark_info_and_metrics()

    exporter_manager.export_console.assert_awaited_once()
    console = exporter_manager.export_console.await_args.kwargs["console"]
    assert console.width == expected_width


@pytest.mark.parametrize(
    "env",
    [
        param({"FORCE_COLOR": "1"}, id="force_color"),
        param({"TTY_COMPATIBLE": "1"}, id="tty_compatible"),
    ],
)  # fmt: skip
def test_rich_reports_terminal_for_redirected_output_under_env(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    for name in ("FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    console = fixed_console(80, file=_Stream(False))

    assert console.is_terminal
    assert not _writes_to_tty(console)
