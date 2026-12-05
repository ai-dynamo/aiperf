# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report pacing context for the explicitly selected macOS CI diagnostic."""

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest

from aiperf.common.environment import Environment
from aiperf.timing import high_res_timer
from aiperf.timing.strategies.request_rate import RequestRateStrategy

_backends: set[str] = set()
_loops: set[str] = set()
_patch = pytest.MonkeyPatch()


def pytest_configure() -> None:
    """Record backend selection without replacing the factory behavior."""
    original = RequestRateStrategy._create_high_res_pacer

    def record_backend(self: RequestRateStrategy) -> Any:
        pacer = original(self)
        _backends.add(type(pacer).__name__ if pacer is not None else "event-loop")
        loop = asyncio.get_running_loop()
        _loops.add(f"{type(loop).__module__}.{type(loop).__qualname__}")
        return pacer

    _patch.setattr(RequestRateStrategy, "_create_high_res_pacer", record_backend)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """Emit buffered context after the measured scenarios finish."""
    terminalreporter.write_line(
        f"MACOS_PACING_CONTEXT effective_high_res_timer={Environment.TIMING.HIGH_RES_TIMER} "
        f"selected_backends={sorted(_backends)} event_loops={sorted(_loops)}"
    )
    for label, path in [
        ("plugin", Path(__file__)),
        ("timer_source", Path(high_res_timer.__file__)),
    ]:
        terminalreporter.write_line(
            f"MACOS_PACING_CONTEXT {label}={path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}"
        )


def pytest_unconfigure() -> None:
    """Restore the normal factory before pytest exits."""
    _patch.undo()
