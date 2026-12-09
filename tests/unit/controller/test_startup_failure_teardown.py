# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fatal startup teardown stays bounded and has a single owner."""

import asyncio
import signal
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from aiperf.common.base_service import BaseService
from aiperf.common.enums import LifecycleState
from aiperf.common.hooks import AIPerfHook
from aiperf.controller.system_controller import SystemController


@pytest.mark.asyncio
@pytest.mark.parametrize("fatal", [False, True], ids=["signal-only", "fatal"])
async def test_startup_cancel_retains_fatal_shutdown_deadline(
    system_controller: SystemController,
    monkeypatch: pytest.MonkeyPatch,
    fatal: bool,
) -> None:
    bootstrap_entered = asyncio.Event()
    stop_entered = asyncio.Event()
    release_stop = asyncio.Event()
    stop_cancelled = asyncio.Event()

    async def bootstrap() -> None:
        bootstrap_entered.set()
        system_controller._profiling_start_requested = True
        if fatal:
            raise ValueError("PROFILE_START failed")
        await asyncio.Event().wait()

    async def wedged_ui_stop() -> None:
        system_controller._send_control_command_to_all.assert_awaited_once()
        stop_entered.set()
        try:
            await release_stop.wait()
        except asyncio.CancelledError:
            stop_cancelled.set()
            raise

    async def run_hooks(*hooks: object, **kwargs: object) -> None:
        if AIPerfHook.ON_START in hooks:
            await system_controller._start_services()

    failure_timeout = PropertyMock(return_value=0.01)
    monkeypatch.setattr(SystemController, "failure_shutdown_timeout", failure_timeout)
    monkeypatch.setattr(SystemController, "_hard_exit_on_wedged_shutdown", False)
    system_controller._bootstrap_services = bootstrap
    system_controller._broadcast_control_command = AsyncMock()
    system_controller._send_control_command_to_all = AsyncMock(return_value=[])
    system_controller._print_cancel_warning = MagicMock()
    system_controller.ui.stop = AsyncMock(side_effect=wedged_ui_stop)
    system_controller.stop = AsyncMock(side_effect=system_controller.ui.stop)
    system_controller.run_hooks = AsyncMock(side_effect=run_hooks)
    system_controller._state = LifecycleState.INITIALIZED
    startup = asyncio.create_task(system_controller.start())
    try:
        await asyncio.wait_for(bootstrap_entered.wait(), timeout=20)
        if not fatal:
            await system_controller._handle_signal(signal.SIGINT)
        await asyncio.wait_for(stop_entered.wait(), timeout=20)
        if fatal:
            with pytest.raises(asyncio.CancelledError, match="Failed"):
                await asyncio.wait_for(startup, timeout=20)
            failure_timeout.assert_called_once()
            assert stop_cancelled.is_set()
            assert system_controller.state is LifecycleState.FAILED
            assert any(
                "PROFILE_START failed" in error.error_details.message
                for error in system_controller._exit_errors
            )
        else:
            assert not startup.done()
            failure_timeout.assert_not_called()
            assert not stop_cancelled.is_set()
            release_stop.set()
            await asyncio.wait_for(startup, timeout=20)
        system_controller.stop.assert_awaited_once()
    finally:
        release_stop.set()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["bootstrap-done", "bootstrap-cleared"])
async def test_first_signal_during_startup_failure_does_not_stop_twice(
    system_controller: SystemController,
    monkeypatch: pytest.MonkeyPatch,
    window: str,
) -> None:
    paused = asyncio.Event()
    resume = asyncio.Event()
    signal_entered = asyncio.Event()
    stop_entered = asyncio.Event()
    release_stop = asyncio.Event()
    release_signal_records = asyncio.Event()
    signal_task: asyncio.Task | None = None
    original_wait = asyncio.wait

    async def bootstrap() -> None:
        raise ValueError("configure failed")

    async def wait_for_bootstrap(*args: object, **kwargs: object) -> object:
        result = await original_wait(*args, **kwargs)
        if (
            window == "bootstrap-done"
            and system_controller._service_startup_task in result[0]
        ):
            paused.set()
            await resume.wait()
        return result

    async def owner() -> None:
        try:
            await system_controller._start_services()
        except Exception as error:
            if window == "bootstrap-cleared":
                paused.set()
                await resume.wait()
            await system_controller._fail(error)

    async def send_cancel(*args: object, **kwargs: object) -> list:
        if asyncio.current_task() is signal_task:
            await release_signal_records.wait()
        return []

    async def run_hooks(*hooks: object, **kwargs: object) -> None:
        if AIPerfHook.ON_STOP in hooks:
            stop_entered.set()
            await release_stop.wait()

    monkeypatch.setattr(asyncio, "wait", wait_for_bootstrap)
    system_controller._bootstrap_services = bootstrap
    system_controller._print_cancel_warning = MagicMock(side_effect=signal_entered.set)
    system_controller._broadcast_control_command = AsyncMock()
    system_controller._send_control_command_to_all = AsyncMock(side_effect=send_cancel)
    system_controller._kill = AsyncMock()
    system_controller.run_hooks = AsyncMock(side_effect=run_hooks)
    system_controller.stop = AsyncMock(
        side_effect=BaseService.stop.__get__(system_controller)
    )
    startup = asyncio.create_task(owner())
    try:
        await asyncio.wait_for(paused.wait(), timeout=20)
        signal_task = asyncio.create_task(
            system_controller._handle_signal(signal.SIGINT)
        )
        await asyncio.wait_for(signal_entered.wait(), timeout=20)
        resume.set()
        await asyncio.wait_for(stop_entered.wait(), timeout=20)
        release_signal_records.set()
        await asyncio.wait_for(signal_task, timeout=20)
        system_controller._kill.assert_not_awaited()
        system_controller.stop.assert_awaited_once()
    finally:
        resume.set()
        release_stop.set()
        release_signal_records.set()
        await asyncio.gather(
            startup, *([signal_task] if signal_task else []), return_exceptions=True
        )
