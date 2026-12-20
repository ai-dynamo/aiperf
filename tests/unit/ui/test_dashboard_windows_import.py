# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from aiperf.ui.dashboard import aiperf_dashboard_ui

# `resource` is not on this list: psutil imports it on Linux.
_IMPORT_CODE = """
import sys
for name in ("termios", "fcntl", "tty", "pty", "grp", "pwd"):
    sys.modules[name] = None
import aiperf.common.constants as constants
constants.IS_WINDOWS = True
import aiperf.ui.dashboard.aiperf_dashboard_ui
import aiperf.ui.dashboard.lenient_linux_driver
"""


def test_dashboard_ui_import_without_termios_succeeds() -> None:
    # The second import is what tests/unit/test_imports.py does on Windows: it
    # imports every module under src/aiperf, the driver module included.
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CODE],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_dashboard_ui_init_on_windows_leaves_driver_class_to_textual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aiperf_dashboard_ui, "IS_WINDOWS", True)
    run = MagicMock()
    run.cfg.comm_config.comm_backend = "zmq_ipc"

    with patch.object(aiperf_dashboard_ui, "AIPerfTextualApp") as app_class:
        aiperf_dashboard_ui.AIPerfDashboardUI(
            log_queue=MagicMock(),
            run=run,
            controller=MagicMock(),
        )

    assert app_class.call_args.kwargs["driver_class"] is None
