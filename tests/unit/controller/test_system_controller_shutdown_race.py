# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for result-barrier readiness during startup."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import SystemState
from aiperf.controller.result_join_coordinator import ResultJoinCoordinator
from aiperf.controller.system_controller import SystemController
from aiperf.credit.messages import CreditsCompleteMessage


def _controller(state: SystemState) -> MagicMock:
    """Build a controller stub with the real shutdown check bound."""
    controller = MagicMock()
    controller._system_state = state
    controller.stop_requested = False
    controller._service_startup_task = None
    controller._startup_owner_task = None
    controller._startup_cancel_requested = False
    controller._shutdown_triggered = False
    controller._result_join_coordinator = ResultJoinCoordinator()
    controller.debug = MagicMock()
    controller.info = MagicMock()
    controller.stop = AsyncMock()
    controller._finalize_kubernetes_raw_artifacts = AsyncMock()
    controller._set_system_state = AsyncMock()
    controller._check_and_trigger_shutdown = (
        SystemController._check_and_trigger_shutdown.__get__(controller)
    )
    return controller


@pytest.mark.asyncio
async def test_early_results_wait_for_bootstrap_and_shutdown_from_startup_owner(
    system_controller: SystemController,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    unwound = asyncio.Event()
    shutdown_check_owner: asyncio.Task | None = None
    check = system_controller._check_and_trigger_shutdown

    async def profile_start() -> None:
        entered.set()
        try:
            await release.wait()
        finally:
            unwound.set()

    async def check_readiness() -> None:
        nonlocal shutdown_check_owner
        if system_controller._service_startup_task is None:
            shutdown_check_owner = asyncio.current_task()
        await check()

    async def stop() -> None:
        assert unwound.is_set(), "result readiness stopped pending bootstrap"
        assert system_controller._service_startup_task is None

    system_controller._is_kubernetes = MagicMock(return_value=True)
    system_controller._profile_configure_all_services = AsyncMock(return_value=set())
    system_controller._verify_pods_healthy = AsyncMock()
    system_controller._wait_for_dispatchable_worker_pods = AsyncMock()
    system_controller._finalize_kubernetes_raw_artifacts = AsyncMock()
    system_controller._start_profiling_all_services = profile_start
    system_controller._check_and_trigger_shutdown = check_readiness
    system_controller.stop = AsyncMock(side_effect=stop)
    system_controller._result_join_coordinator.register("profile", "records_manager")
    startup = asyncio.create_task(system_controller._start_services())
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        await system_controller._process_credits_complete_message(
            CreditsCompleteMessage(service_id="timing_manager")
        )
        system_controller._result_join_coordinator.complete(
            "profile", "records_manager"
        )
        await check_readiness()
        system_controller.stop.assert_not_awaited()
        assert not system_controller._shutdown_triggered

        release.set()
        await asyncio.wait_for(startup, timeout=20)
        assert shutdown_check_owner is startup
        system_controller.stop.assert_awaited_once()
        assert system_controller._shutdown_triggered
    finally:
        release.set()
        startup.cancel()
        system_controller._disarm_pod_failure_watcher()
        await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.asyncio
async def test_pending_startup_cancel_owns_shutdown_after_bootstrap_unwinds(
    system_controller: SystemController,
) -> None:
    system_controller._system_state = SystemState.PROCESSING
    system_controller._startup_cancel_requested = True
    assert system_controller._result_join_coordinator.ready

    await system_controller._check_and_trigger_shutdown()

    system_controller.stop.assert_not_awaited()
    assert not system_controller._shutdown_triggered


class TestVacuousResultBarrier:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state",
        [
            SystemState.INITIALIZING,
            SystemState.CONFIGURING,
            SystemState.READY,
        ],
    )
    async def test_empty_barrier_before_profiling_does_not_shut_down(
        self, state: SystemState
    ) -> None:
        controller = _controller(state)
        controller._result_join_coordinator.register(
            "telemetry", "gpu_telemetry_manager"
        )
        controller._result_join_coordinator.unregister(
            "telemetry", "gpu_telemetry_manager"
        )
        assert controller._result_join_coordinator.ready

        await controller._check_and_trigger_shutdown()

        controller.stop.assert_not_awaited()
        assert controller._shutdown_triggered is False

    @pytest.mark.asyncio
    async def test_satisfied_barrier_after_profiling_shuts_down(self) -> None:
        controller = _controller(SystemState.PROCESSING)
        controller._result_join_coordinator.register("profile", "records_manager")
        controller._result_join_coordinator.complete("profile", "records_manager")

        await controller._check_and_trigger_shutdown()

        controller._finalize_kubernetes_raw_artifacts.assert_awaited_once()
        controller.stop.assert_awaited_once()
        assert controller._shutdown_triggered is True

    @pytest.mark.asyncio
    async def test_all_producers_dying_after_profiling_shuts_down(self) -> None:
        controller = _controller(SystemState.PROFILING)
        controller._result_join_coordinator.register("profile", "records_manager")
        controller._result_join_coordinator.unregister_service("records_manager")

        await controller._check_and_trigger_shutdown()

        controller._finalize_kubernetes_raw_artifacts.assert_awaited_once()
        controller.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_result_domain_waits_start_concurrently() -> None:
    """Each result wait needs its peer to start before it can finish."""
    controller = _controller(SystemState.PROCESSING)
    controller._result_join_coordinator.register("accuracy", "records_manager")
    controller._result_join_coordinator.register("server_metrics", "metrics_manager")
    accuracy_started = asyncio.Event()
    metrics_started = asyncio.Event()

    async def wait_for_accuracy() -> None:
        accuracy_started.set()
        await metrics_started.wait()

    async def wait_for_metrics() -> None:
        metrics_started.set()
        await accuracy_started.wait()

    controller._await_accuracy_results_for_cancel = wait_for_accuracy
    controller._await_server_metrics_results_for_cancel = wait_for_metrics
    controller._await_cancel_result_domains = (
        SystemController._await_cancel_result_domains.__get__(controller)
    )

    await asyncio.wait_for(controller._await_cancel_result_domains(True), timeout=0.1)
