# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Signals must unwind startup before entering graceful cancellation teardown."""

import asyncio
import signal
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest

from aiperf.common.control_structs import CommandOk
from aiperf.common.enums import CommandType, SystemState
from aiperf.common.environment import Environment
from aiperf.common.exceptions import AIPerfError
from aiperf.common.messages import SystemStateChangedMessage
from aiperf.common.models import (
    ErrorDetails,
    ExitErrorInfo,
    MetricResult,
    ProcessRecordsResult,
    ProfileResults,
)
from aiperf.controller.system_controller import SystemController


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_hook",
    ["_profile_configure_all_services", "_start_profiling_all_services"],
    ids=["profile-configure", "profile-start"],
)
@pytest.mark.parametrize("second_signal", [False, True], ids=["graceful", "force"])
async def test_signal_unwinds_startup_before_graceful_teardown(
    system_controller: SystemController,
    blocked_hook: str,
    second_signal: bool,
) -> None:
    entered = asyncio.Event()
    unwinding = asyncio.Event()
    release = asyncio.Event()
    unwound = asyncio.Event()
    cancellation_owner: asyncio.Task | None = None

    async def blocked() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            unwinding.set()
            await release.wait()
            unwound.set()

    async def broadcast_cancel(*args: object, **kwargs: object) -> None:
        nonlocal cancellation_owner
        cancellation_owner = asyncio.current_task()
        assert unwound.is_set(), "teardown ran before bootstrap finished unwinding"

    system_controller._is_kubernetes = MagicMock(return_value=True)
    system_controller._profile_configure_all_services = AsyncMock(return_value=set())
    system_controller._start_profiling_all_services = AsyncMock()
    system_controller._verify_pods_healthy = AsyncMock()
    system_controller._wait_for_dispatchable_worker_pods = AsyncMock()
    setattr(system_controller, blocked_hook, blocked)
    system_controller._broadcast_control_command = AsyncMock(
        side_effect=broadcast_cancel
    )
    system_controller._send_control_command_to_all = AsyncMock(return_value=[])
    system_controller._kill = AsyncMock()
    system_controller._print_cancel_warning = MagicMock()
    system_controller._print_force_quit_warning = MagicMock()

    startup_owner = asyncio.create_task(system_controller._start_services())
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        await system_controller._handle_signal(signal.SIGINT)
        await asyncio.wait_for(unwinding.wait(), timeout=20)
        assert system_controller._was_cancelled
        system_controller.stop.assert_not_awaited()
        system_controller._broadcast_control_command.assert_not_awaited()

        if second_signal:
            await system_controller._handle_signal(signal.SIGINT)
            system_controller._kill.assert_awaited_once()
            system_controller._print_force_quit_warning.assert_called_once()
        else:
            system_controller._kill.assert_not_awaited()

        release.set()
        await asyncio.wait_for(startup_owner, timeout=20)
        assert cancellation_owner is startup_owner
        assert system_controller._service_startup_task is None
        assert not system_controller._exit_errors
        system_controller.stop.assert_awaited_once()
        system_controller._broadcast_control_command.assert_awaited_once()
    finally:
        release.set()
        startup_owner.cancel()
        system_controller._disarm_pod_failure_watcher()
        await asyncio.gather(startup_owner, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_order,bootstrap_failure",
    [
        ("signal-first", False),
        ("failure-first", False),
        ("bootstrap-only", True),
        ("failure-first", True),
        ("failure-only", False),
    ],
)
async def test_failure_during_signal_unwind_collects_results_before_stopping(
    system_controller: SystemController,
    failure_order: str,
    bootstrap_failure: bool,
) -> None:
    entered = asyncio.Event()
    unwinding = asyncio.Event()
    release = asyncio.Event()

    async def blocked() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            unwinding.set()
            await release.wait()
            if bootstrap_failure:
                raise ValueError("bootstrap failed during unwind")

    system_controller._is_kubernetes = MagicMock(return_value=True)
    system_controller._profile_configure_all_services = AsyncMock(return_value=set())
    system_controller._verify_pods_healthy = AsyncMock()
    system_controller._wait_for_dispatchable_worker_pods = AsyncMock()
    system_controller._start_profiling_all_services = blocked

    async def publish(message: object) -> None:
        if (
            isinstance(message, SystemStateChangedMessage)
            and message.state is SystemState.STOPPING
        ):
            system_controller._profile_results = partial
            system_controller._result_join_coordinator.complete(
                "profile", "records_manager"
            )
            await system_controller._check_and_trigger_shutdown()

    system_controller.publish = AsyncMock(side_effect=publish)
    system_controller._print_cancel_warning = MagicMock()
    system_controller._broadcast_control_command = AsyncMock()
    partial = ProcessRecordsResult(
        results=ProfileResults(
            records=[
                MetricResult(
                    tag="request_count", header="Request Count", unit="requests", avg=1
                )
            ],
            completed=1,
            start_ns=1,
            end_ns=2,
            was_cancelled=True,
        )
    )
    system_controller._result_join_coordinator.register("profile", "records_manager")
    system_controller._records_manager_ids = MagicMock(return_value=["records_manager"])
    system_controller._send_control_command_to_all = AsyncMock(
        return_value=[
            CommandOk(
                cid="cancel",
                cmd=CommandType.PROFILE_CANCEL,
                sid="records_manager",
                payload=orjson.dumps(partial.model_dump(mode="json")),
            )
        ]
    )
    system_controller._print_post_benchmark_info_and_metrics = AsyncMock()
    system_controller._print_exit_errors_and_log_file = MagicMock()

    async def stop_after_cancel() -> None:
        system_controller._send_control_command_to_all.assert_awaited_once()
        await system_controller._report_post_shutdown_results_and_errors()

    system_controller.stop = AsyncMock(side_effect=stop_after_cancel)

    async def owner() -> None:
        try:
            await system_controller._start_services()
        except Exception as error:
            await system_controller._fail(error)

    startup = asyncio.create_task(owner())
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        if failure_order in {"failure-first", "failure-only"}:
            await system_controller._abort_for_required_service_failure(
                "worker pods failed"
            )
            await asyncio.wait_for(unwinding.wait(), timeout=20)
            if failure_order == "failure-first":
                await system_controller._handle_signal(signal.SIGINT)
        else:
            await system_controller._handle_signal(signal.SIGINT)
            await asyncio.wait_for(unwinding.wait(), timeout=20)
            if failure_order == "signal-first":
                await system_controller._abort_for_required_service_failure(
                    "worker pods failed"
                )
        release.set()
        with pytest.raises(asyncio.CancelledError, match="Failed"):
            await asyncio.wait_for(startup, timeout=20)
        system_controller._send_control_command_to_all.assert_awaited_once_with(
            CommandType.PROFILE_CANCEL,
            ["records_manager"],
            timeout=Environment.SERVICE.PROFILE_CANCEL_TIMEOUT,
        )
        assert system_controller._profile_results == partial
        if failure_order != "bootstrap-only":
            assert any(
                error.error_details.type == "AIPerfError"
                and "worker pods failed" in error.error_details.message
                for error in system_controller._exit_errors
            )
        if bootstrap_failure:
            assert any(
                error.operation == "startup"
                and error.error_details.type == "ValueError"
                and "bootstrap failed during unwind" in error.error_details.message
                for error in system_controller._exit_errors
            )
        system_controller.stop.assert_awaited_once()
        system_controller._print_post_benchmark_info_and_metrics.assert_awaited_once()
        system_controller._print_exit_errors_and_log_file.assert_called_once()
    finally:
        release.set()
        startup.cancel()
        system_controller._disarm_pod_failure_watcher()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.asyncio
async def test_service_abort_retains_bootstrap_failure_without_a_signal(
    system_controller: SystemController,
) -> None:
    entered = asyncio.Event()

    async def blocked() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            raise ValueError("bootstrap cleanup failed")

    system_controller._bootstrap_services = blocked
    startup = asyncio.create_task(system_controller._start_services())
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        await system_controller._abort_for_required_service_failure(
            "worker pods failed"
        )
        with pytest.raises(AIPerfError, match="worker pods failed"):
            await asyncio.wait_for(startup, timeout=20)
        assert any(
            error.operation == "startup" and error.error_details.type == "ValueError"
            for error in system_controller._exit_errors
        )
        assert not system_controller._was_cancelled
        system_controller.stop.assert_not_awaited()
    finally:
        startup.cancel()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("startup_cancel", [False, True])
@pytest.mark.parametrize("existing_failure", [False, True])
async def test_empty_startup_cancel_preserves_real_errors_without_export_failure(
    system_controller: SystemController,
    startup_cancel: bool,
    existing_failure: bool,
) -> None:
    system_controller._startup_cancel_requested = startup_cancel
    system_controller._was_cancelled = True
    system_controller._begin_results_export_transaction = AsyncMock(return_value=True)
    original_errors: list[ExitErrorInfo] = []
    if existing_failure:
        original_errors.append(
            ExitErrorInfo(
                error_details=ErrorDetails(message="existing startup failure"),
                operation="startup",
                service_id=system_controller.id,
            )
        )
    system_controller._exit_errors = original_errors.copy()

    await system_controller._print_post_benchmark_info_and_metrics()

    assert system_controller._exit_errors[: len(original_errors)] == original_errors
    assert len(system_controller._exit_errors) == len(original_errors) + (
        0 if startup_cancel else 1
    )
