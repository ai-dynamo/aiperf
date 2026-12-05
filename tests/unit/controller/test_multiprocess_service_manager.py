# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import multiprocessing
import os
from collections import Counter
from collections.abc import Callable
from multiprocessing import Process
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from aiperf.common.constants import IS_LINUX
from aiperf.common.environment import Environment
from aiperf.common.exceptions import AIPerfError
from aiperf.controller.multiprocess_service_manager import (
    MultiProcessRunInfo,
    MultiProcessServiceManager,
)
from aiperf.plugin.enums import ServiceType


def _patch_service_process(
    monkeypatch: pytest.MonkeyPatch, process_cls: MagicMock
) -> None:
    """Patch the class services launch with under any default start method.

    Under a ``forkserver`` default (Linux on Python 3.14+), services launch
    through an explicit context rather than ``multiprocessing.Process``.
    """
    monkeypatch.setattr(
        "aiperf.controller.multiprocess_service_manager.Process", process_cls
    )
    for method in multiprocessing.get_all_start_methods():
        monkeypatch.setattr(multiprocessing.get_context(method), "Process", process_cls)


class TestForkProcessRemovalSmokeTest:
    """Bug 1 regression: ``ForkProcess`` import was Linux-only.

    The original ``Process | SpawnProcess | ForkProcess | None`` field type
    pulled ``ForkProcess`` from ``multiprocessing.context``, which fails at
    module-load time on Windows (``ImportError: cannot import name
    'ForkProcess'``). Replaced with ``Process | None`` — every Process
    subclass inherits from Process, no subclass dispatch in the codebase.
    """

    def test_module_imports_on_any_platform(self) -> None:
        """Importing this module must succeed on every platform AIPerf
        supports — ForkProcess is no longer in the import chain."""
        from aiperf.controller import multiprocess_service_manager

        assert multiprocess_service_manager.MultiProcessRunInfo is not None

    def test_field_accepts_a_plain_process(self) -> None:
        """The ``process`` field accepts any subclass of Process, including
        SpawnProcess (the actual runtime type AIPerf produces)."""
        from multiprocessing import Process

        info = MultiProcessRunInfo.model_construct(
            process=Process(target=lambda: None),
            service_type=ServiceType.SYSTEM_CONTROLLER,
            run_id="test",
        )
        assert info.process is not None
        # Don't actually start; just confirm assignment works.


class TestMultiProcessServiceManager:
    """Test MultiProcessServiceManager process failure scenarios."""

    @pytest.fixture
    def mock_dead_process(self) -> MagicMock:
        """Create a mock process that appears dead."""
        mock_process = MagicMock(spec=Process)
        mock_process.is_alive.return_value = False
        mock_process.pid = 12345
        return mock_process

    @pytest.fixture
    def mock_alive_process(self) -> MagicMock:
        """Create a mock process that appears alive."""
        mock_process = MagicMock(spec=Process)
        mock_process.is_alive.return_value = True
        mock_process.pid = 54321
        return mock_process

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        """Create a MultiProcessServiceManager instance for testing."""
        return MultiProcessServiceManager(
            required_services={
                ServiceType.DATASET_MANAGER: 1,
                ServiceType.TIMING_MANAGER: 1,
            },
            run=benchmark_run,
        )

    @pytest.mark.asyncio
    async def test_process_dies_before_registration_raises_error(
        self, service_manager: MultiProcessServiceManager, mock_dead_process: MagicMock
    ):
        """Test that MultiProcessServiceManager raises AIPerfError when a process dies before registering.

        This test verifies the critical safety mechanism where:
        1. A process is started but dies before it can register with the system controller
        2. During the registration wait loop, the service manager detects the dead process
        3. An AIPerfError is raised with a descriptive message about the failed process

        This prevents the system from hanging indefinitely waiting for a dead process to register.
        """
        # Create a process info with a dead process
        dead_process_info = MultiProcessRunInfo.model_construct(
            process=mock_dead_process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="dead_service_123",
        )
        service_manager.multi_process_info = [dead_process_info]

        # Expect an error due to the dead REQUIRED process. (DATASET_MANAGER
        # is in required_services via the service_manager fixture.)
        with pytest.raises(
            AIPerfError,
            match="Required service dead_service_123 died before registering",
        ):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(),
                timeout_seconds=1.0,
            )

    @pytest.mark.asyncio
    async def test_mixed_alive_and_dead_processes_raises_error_for_dead_one(
        self,
        service_manager: MultiProcessServiceManager,
        mock_alive_process: MagicMock,
        mock_dead_process: MagicMock,
    ):
        """Test that the manager raises error for dead process even when other processes are alive."""
        # Create mix of alive and dead processes
        alive_process_info = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.TIMING_MANAGER,
            service_id="alive_service_456",
        )
        dead_process_info = MultiProcessRunInfo.model_construct(
            process=mock_dead_process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="dead_service_789",
        )
        service_manager.multi_process_info = [alive_process_info, dead_process_info]

        # Should raise error about the dead REQUIRED process. (DATASET_MANAGER
        # is in required_services via the service_manager fixture.)
        with pytest.raises(
            AIPerfError,
            match="Required service dead_service_789 died before registering",
        ):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(), timeout_seconds=1.0
            )

    @pytest.mark.asyncio
    async def test_none_process_raises_error(
        self, service_manager: MultiProcessServiceManager
    ):
        """Test that a None process (failed to start) is treated as dead."""
        # Create a process info with None process (failed to start)
        none_process_info = MultiProcessRunInfo.model_construct(
            process=None,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="failed_to_start_service",
        )
        service_manager.multi_process_info = [none_process_info]

        # Should raise error: None process counts as dead, and DATASET_MANAGER
        # is in required_services. Optional services with None process would
        # be dropped with a warning instead (see test_optional_dead_drops_and_continues).
        with pytest.raises(
            AIPerfError,
            match="Required service failed_to_start_service died before registering",
        ):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(), timeout_seconds=1.0
            )

    @pytest.mark.asyncio
    async def test_run_service_passes_controller_pid_for_pdeathsig_guard(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Every child Process must receive the controller's PID so bootstrap
        can arm the PR_SET_PDEATHSIG parent-death guard against it (and detect
        the reparent race where the controller died before the guard armed)."""
        mock_process_cls = MagicMock(return_value=MagicMock(spec=Process))
        _patch_service_process(monkeypatch, mock_process_cls)

        await service_manager.run_service(ServiceType.DATASET_MANAGER)

        mock_process_cls.assert_called_once()
        launch_kwargs = mock_process_cls.call_args.kwargs
        assert launch_kwargs["daemon"] is True
        assert launch_kwargs["kwargs"]["controller_pid"] == os.getpid()
        mock_process_cls.return_value.start.assert_called_once()

    @pytest.mark.skipif(not IS_LINUX, reason="services fork only on Linux")
    @pytest.mark.asyncio
    async def test_forkserver_default_forks_services_on_linux(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Spawned workers and record processors boot slowly enough to register
        after PROFILE_CONFIGURE and miss it, so a forkserver default (Linux on
        Python 3.14+) must fork services, as the fork default did before it."""
        fork_cls = MagicMock(return_value=MagicMock(spec=Process))
        spawn_cls = MagicMock(return_value=MagicMock(spec=Process))
        monkeypatch.setattr(
            multiprocessing, "get_start_method", lambda *_: "forkserver"
        )
        monkeypatch.setattr(multiprocessing.get_context("fork"), "Process", fork_cls)
        monkeypatch.setattr(multiprocessing.get_context("spawn"), "Process", spawn_cls)

        await service_manager.run_service(ServiceType.DATASET_MANAGER)

        fork_cls.assert_called_once()
        spawn_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_optional_dead_drops_and_continues(
        self,
        service_manager: MultiProcessServiceManager,
        mock_alive_process: MagicMock,
        mock_dead_process: MagicMock,
    ):
        """Pins F-04: an optional service (not in required_services) dying
        before registering must drop the service from the wait set and let
        the benchmark continue, NOT raise AIPerfError. Required services
        dying remains fatal (covered by other tests in this class).
        """
        # GPU_TELEMETRY is not in required_services (fixture has only
        # DATASET_MANAGER + TIMING_MANAGER) — so a dead one should be
        # warning + drop, not fatal.
        alive_dataset = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="dataset_alive",
        )
        alive_timing = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.TIMING_MANAGER,
            service_id="timing_alive",
        )
        # SERVER_METRICS_MANAGER is an actual optional service started via
        # run_service() — not in the fixture's required_services.
        dead_optional = MultiProcessRunInfo.model_construct(
            process=mock_dead_process,
            service_type=ServiceType.SERVER_METRICS_MANAGER,
            service_id="server_metrics_dead",
        )
        service_manager.multi_process_info = [
            alive_dataset,
            alive_timing,
            dead_optional,
        ]
        # Mark the required services as registered so the wait loop succeeds
        # once the dead optional is dropped.
        from aiperf.common.enums import ServiceRegistrationStatus

        for info in (alive_dataset, alive_timing):
            registered = MagicMock()
            registered.service_type = info.service_type
            registered.registration_status = ServiceRegistrationStatus.REGISTERED
            service_manager.service_id_map[info.service_id] = registered

        # Should NOT raise — dead optional gets dropped, wait returns cleanly.
        await service_manager.wait_for_all_services_registration(
            stop_event=asyncio.Event(), timeout_seconds=2.0
        )

        # Dead optional was removed from the wait set.
        assert dead_optional not in service_manager.multi_process_info

    @pytest.mark.asyncio
    async def test_wait_blocks_until_optional_services_register(
        self, service_manager: MultiProcessServiceManager, mock_alive_process: MagicMock
    ):
        """Regression: optional services started via run_service() must also
        be waited for before PROFILE_CONFIGURE is fanned out.

        Failure mode: ServerMetricsManager (an optional service started via
        run_service, not part of required_services) registers ~1s later than
        the core services on slow Windows VDI. The SystemController previously
        only waited for required_services; it fanned out PROFILE_CONFIGURE
        before ServerMetricsManager had subscribed, leaving it un-configured
        and the JSON export file missing on disk.

        Now wait_for_all_services_registration derives its wait set from
        multi_process_info (every spawned service) instead of just
        required_services.
        """
        from aiperf.common.enums import ServiceRegistrationStatus
        from aiperf.common.models.service_models import ServiceRunInfo

        # required service already registered
        required_info = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="dataset_manager",
        )
        # optional service spawned via run_service() but not yet registered
        optional_info = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.SERVER_METRICS_MANAGER,
            service_id="server_metrics_manager",
        )
        service_manager.multi_process_info = [required_info, optional_info]
        # Mark only the required one as REGISTERED — optional is still spawning.
        service_manager.service_id_map = {
            "dataset_manager": ServiceRunInfo(
                service_type=ServiceType.DATASET_MANAGER,
                registration_status=ServiceRegistrationStatus.REGISTERED,
                service_id="dataset_manager",
            ),
            "timing_manager": ServiceRunInfo(
                service_type=ServiceType.TIMING_MANAGER,
                registration_status=ServiceRegistrationStatus.REGISTERED,
                service_id="timing_manager",
            ),
        }

        # Pre-fix: wait would return ~immediately because required_services
        # are all registered. Post-fix: wait times out because the optional
        # SERVER_METRICS_MANAGER in multi_process_info isn't in service_id_map.
        with pytest.raises(AIPerfError, match="failed to register within timeout"):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(), timeout_seconds=1.0
            )

    @pytest.mark.asyncio
    async def test_wait_blocks_until_all_replicas_of_a_type_register(
        self, service_manager: MultiProcessServiceManager, mock_alive_process: MagicMock
    ):
        """A scaled service type (e.g. RECORD_PROCESSOR, replicated based on
        worker count) must have every replica registered before the wait
        returns -- not just the first one."""
        from aiperf.common.enums import ServiceRegistrationStatus
        from aiperf.common.models.service_models import ServiceRunInfo

        replica_1 = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.RECORD_PROCESSOR,
            service_id="record_processor_1",
        )
        replica_2 = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.RECORD_PROCESSOR,
            service_id="record_processor_2",
        )
        service_manager.multi_process_info = [replica_1, replica_2]
        service_manager.service_id_map = {
            "record_processor_1": ServiceRunInfo(
                service_type=ServiceType.RECORD_PROCESSOR,
                registration_status=ServiceRegistrationStatus.REGISTERED,
                service_id="record_processor_1",
            ),
        }

        with pytest.raises(AIPerfError, match="failed to register within timeout"):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(), timeout_seconds=1.0
            )

    @pytest.mark.asyncio
    async def test_reaped_worker_registration_does_not_count_for_live_worker(
        self,
        service_manager: MultiProcessServiceManager,
        mock_alive_process: MagicMock,
        mock_dead_process: MagicMock,
    ) -> None:
        from aiperf.common.enums import ServiceRegistrationStatus
        from aiperf.common.models.service_models import ServiceRunInfo

        service_manager.multi_process_info = [
            MultiProcessRunInfo.model_construct(
                process=mock_dead_process,
                service_type=ServiceType.WORKER,
                service_id="dead_worker",
            ),
            MultiProcessRunInfo.model_construct(
                process=mock_alive_process,
                service_type=ServiceType.WORKER,
                service_id="live_worker",
            ),
        ]
        service_manager.service_id_map["dead_worker"] = ServiceRunInfo(
            service_type=ServiceType.WORKER,
            registration_status=ServiceRegistrationStatus.REGISTERED,
            service_id="dead_worker",
        )

        with pytest.raises(AIPerfError, match="failed to register within timeout"):
            await service_manager.wait_for_all_services_registration(
                stop_event=asyncio.Event(), timeout_seconds=1.0
            )

    @pytest.mark.asyncio
    async def test_stop_event_cancels_registration_wait(
        self, service_manager: MultiProcessServiceManager, mock_alive_process: MagicMock
    ):
        """Test that setting the stop event cancels the registration wait gracefully."""
        # Sleep for a fraction of the time for faster test execution
        # Create an alive process that won't register (to test cancellation)
        alive_process_info = MultiProcessRunInfo.model_construct(
            process=mock_alive_process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="alive_but_not_registering",
        )
        service_manager.multi_process_info = [alive_process_info]

        stop_event = asyncio.Event()

        # Set the stop event after a short delay (use longer delay for CI stability)
        async def set_stop_event():
            await asyncio.sleep(0.1)
            stop_event.set()

        asyncio.create_task(set_stop_event())

        # This should exit early when the stop event is set, not wait for full timeout
        await service_manager.wait_for_all_services_registration(
            stop_event=stop_event, timeout_seconds=5.0
        )


class TestWorkersDyingBeforeRegistration:
    """Workers are not in ``required_services`` in multi-process mode -- they
    are spawned later through ``SPAWN_WORKERS`` -- so the registration wait
    drops a dead one like an optional service and carries on.

    Whether the run can continue is the SystemController's decision: its
    start-up watcher sees a reaped worker as dead (spawned IDs and liveness
    persist past reaping) and aborts start-up once none can start. The manager
    making the same call separately, with its own timing and message, was
    redundant.
    """

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        return MultiProcessServiceManager(
            required_services={
                ServiceType.DATASET_MANAGER: 1,
                ServiceType.TIMING_MANAGER: 1,
            },
            run=benchmark_run,
        )

    @staticmethod
    def _process(*, alive: bool, exitcode: int | None = None) -> MagicMock:
        process = MagicMock(spec=Process)
        process.is_alive.return_value = alive
        process.exitcode = exitcode
        return process

    @staticmethod
    def _info(service_type, service_id: str, process) -> MultiProcessRunInfo:
        return MultiProcessRunInfo.model_construct(
            process=process, service_type=service_type, service_id=service_id
        )

    @staticmethod
    def _mark_registered(manager, *infos) -> None:
        from aiperf.common.enums import ServiceRegistrationStatus

        for info in infos:
            registered = MagicMock()
            registered.service_type = info.service_type
            registered.registration_status = ServiceRegistrationStatus.REGISTERED
            manager.service_id_map[info.service_id] = registered

    def _core(self, manager) -> tuple[MultiProcessRunInfo, MultiProcessRunInfo]:
        dataset = self._info(
            ServiceType.DATASET_MANAGER, "dataset", self._process(alive=True)
        )
        timing = self._info(
            ServiceType.TIMING_MANAGER, "timing", self._process(alive=True)
        )
        self._mark_registered(manager, dataset, timing)
        return dataset, timing

    @pytest.mark.asyncio
    async def test_losing_every_worker_leaves_the_decision_to_the_controller(
        self, service_manager: MultiProcessServiceManager
    ):
        dataset, timing = self._core(service_manager)
        dead_worker = self._info(
            ServiceType.WORKER, "worker_a", self._process(alive=False, exitcode=1)
        )
        service_manager.multi_process_info = [dataset, timing, dead_worker]
        service_manager._spawned_worker_ids.add("worker_a")

        await service_manager.wait_for_all_services_registration(
            stop_event=asyncio.Event(), timeout_seconds=2.0
        )

        assert dead_worker not in service_manager.multi_process_info
        assert "worker_a" in service_manager.spawned_worker_ids()
        assert service_manager.get_service_liveness("worker_a") is False

    @pytest.mark.asyncio
    async def test_a_worker_dying_while_another_lives_is_still_tolerated(
        self, service_manager: MultiProcessServiceManager
    ):
        dataset, timing = self._core(service_manager)
        dead_worker = self._info(
            ServiceType.WORKER, "worker_dead", self._process(alive=False, exitcode=1)
        )
        live_worker = self._info(
            ServiceType.WORKER, "worker_live", self._process(alive=True)
        )
        self._mark_registered(service_manager, live_worker)
        service_manager.multi_process_info = [dataset, timing, dead_worker, live_worker]

        await service_manager.wait_for_all_services_registration(
            stop_event=asyncio.Event(), timeout_seconds=2.0
        )

        assert dead_worker not in service_manager.multi_process_info
        assert live_worker in service_manager.multi_process_info

    @pytest.mark.asyncio
    async def test_losing_every_replica_of_an_optional_service_is_still_tolerated(
        self, service_manager: MultiProcessServiceManager
    ):
        """Only workers are fatal to lose entirely. GPU telemetry or server
        metrics disappearing must not abort a benchmark that can still run."""
        dataset, timing = self._core(service_manager)
        dead_metrics = self._info(
            ServiceType.SERVER_METRICS_MANAGER,
            "server_metrics",
            self._process(alive=False, exitcode=1),
        )
        service_manager.multi_process_info = [dataset, timing, dead_metrics]

        await service_manager.wait_for_all_services_registration(
            stop_event=asyncio.Event(), timeout_seconds=2.0
        )


async def _spawn_workers(manager, monkeypatch, count: int) -> list[MultiProcessRunInfo]:
    _patch_service_process(
        monkeypatch, MagicMock(side_effect=lambda **_: MagicMock(spec=Process))
    )
    await manager.run_service(ServiceType.WORKER, num_replicas=count)
    return list(manager.multi_process_info)


class TestSpawnedWorkerIdentitySurvivesReaping:
    """The registration-wait reaper drops a dead worker from
    ``multi_process_info``, but its SERVICE_ERROR can arrive after that. The
    controller asks ``spawned_worker_ids()`` whether the sender is one of its
    unregistered workers; if reaping erased that, the error took the generic
    path, where an unknown sender counts as required, and one flaky worker
    cancelled a run whose other workers were healthy."""

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        return MultiProcessServiceManager(required_services={}, run=benchmark_run)

    @pytest.mark.asyncio
    async def test_a_reaped_worker_is_still_a_spawned_worker(
        self, service_manager: MultiProcessServiceManager, monkeypatch
    ) -> None:
        dead, alive = await _spawn_workers(service_manager, monkeypatch, 2)
        dead.process.is_alive.return_value = False
        alive.process.is_alive.return_value = True

        service_manager._reap_dead_processes_during_registration(
            Counter({ServiceType.WORKER: 2})
        )

        assert dead not in service_manager.multi_process_info
        assert service_manager.spawned_worker_ids() == {
            dead.service_id,
            alive.service_id,
        }

    @pytest.mark.asyncio
    async def test_a_reaped_worker_reports_as_dead_not_unknown(
        self, service_manager: MultiProcessServiceManager, monkeypatch
    ) -> None:
        """``None`` means "not spawned here". The controller counts a spawned
        worker as viable unless it is known dead, so a reaped one answering
        ``None`` would hold the run open for a worker that no longer exists."""
        dead, alive = await _spawn_workers(service_manager, monkeypatch, 2)
        dead.process.is_alive.return_value = False
        alive.process.is_alive.return_value = True

        service_manager._reap_dead_processes_during_registration(
            Counter({ServiceType.WORKER: 2})
        )

        assert service_manager.get_service_liveness(dead.service_id) is False
        assert service_manager.get_service_liveness(alive.service_id) is True
        assert service_manager.get_service_liveness("worker_never_spawned") is None


class TestWaitForProcess:
    """Test _wait_for_process force-kill after bus shutdown grace.

    Children ``SIG_IGN`` SIGTERM (see ``bootstrap.py``), so this path must
    not call ``terminate()`` then wait — that only burned
    ``TASK_CANCEL_TIMEOUT_SHORT`` before ``kill()``. After ``kill()`` we
    still ``join()`` to reap the zombie.
    """

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        return MultiProcessServiceManager(
            required_services={ServiceType.DATASET_MANAGER: 1},
            run=benchmark_run,
        )

    @pytest.fixture
    def _make_process_info(self) -> "callable":
        def _factory(*, is_alive: bool = True, pid: int = 12345) -> MultiProcessRunInfo:
            mock_process = MagicMock(spec=Process)
            mock_process.is_alive.return_value = is_alive
            mock_process.pid = pid
            return MultiProcessRunInfo.model_construct(
                process=mock_process,
                service_type=ServiceType.DATASET_MANAGER,
                service_id="test_service",
            )

        return _factory

    @pytest.mark.asyncio
    async def test_skips_already_dead_process(
        self, service_manager: MultiProcessServiceManager
    ):
        """Process that is already dead should be skipped entirely."""
        info = MultiProcessRunInfo.model_construct(
            process=MagicMock(spec=Process, is_alive=MagicMock(return_value=False)),
            service_type=ServiceType.DATASET_MANAGER,
            service_id="already_dead",
        )
        await service_manager._wait_for_process(info)
        info.process.terminate.assert_not_called()
        info.process.kill.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_none_process(
        self, service_manager: MultiProcessServiceManager
    ):
        """None process (never started) should be skipped entirely."""
        info = MultiProcessRunInfo.model_construct(
            process=None,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="none_process",
        )
        await service_manager._wait_for_process(info)

    @pytest.mark.asyncio
    async def test_alive_process_skips_terminate_goes_straight_to_kill(
        self, service_manager: MultiProcessServiceManager, _make_process_info
    ):
        """Alive straggler is killed immediately; terminate must not run.

        ``join()`` still runs *after* ``kill()`` so the child is reaped.
        """
        info = _make_process_info(is_alive=True)
        # Initial is_alive gate is True; after kill the post-join check is False.
        info.process.is_alive.side_effect = [True, False]

        await service_manager._wait_for_process(info)

        info.process.terminate.assert_not_called()
        info.process.kill.assert_called_once()
        info.process.join.assert_called_once()
        method_names = [c[0] for c in info.process.method_calls]
        assert method_names.index("kill") < method_names.index("join")


class TestShutdownAllServicesWaitsForExit:
    """``shutdown_all_services`` gives services time to finish their own cleanup.

    A service's ``stop()`` can legitimately outlive the controller's delivery
    grace (the records manager waits up to 6s for its telemetry child). Killing
    it early orphans that child (NVBug 7067978), so stragglers are killed only
    after ``SERVICE.SHUTDOWN_EXIT_TIMEOUT``.
    """

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        return MultiProcessServiceManager(
            required_services={ServiceType.DATASET_MANAGER: 1},
            run=benchmark_run,
        )

    @pytest.fixture(autouse=True)
    def _frozen_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Freeze the manager's clock so the join timeout is exactly the deadline."""
        monkeypatch.setattr(
            "aiperf.controller.multiprocess_service_manager.time",
            SimpleNamespace(monotonic=lambda: 1000.0),
        )

    @staticmethod
    def _info(process: MagicMock) -> MultiProcessRunInfo:
        process.pid = 4242
        return MultiProcessRunInfo.model_construct(
            process=process,
            service_type=ServiceType.DATASET_MANAGER,
            service_id="svc",
        )

    @pytest.mark.asyncio
    async def test_shutdown_all_services_service_exiting_within_deadline_is_not_killed(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(Environment.SERVICE, "SHUTDOWN_EXIT_TIMEOUT", 8.0)
        process = MagicMock(spec=Process)
        alive = {"value": True}
        process.is_alive.side_effect = lambda: alive["value"]
        process.join.side_effect = lambda timeout=None: alive.update(value=False)
        service_manager.multi_process_info = [self._info(process)]

        await service_manager.shutdown_all_services()

        process.kill.assert_not_called()
        assert process.join.call_args_list[0].args[0] == 8.0

    @pytest.mark.asyncio
    async def test_shutdown_all_services_straggler_is_killed_after_deadline(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(Environment.SERVICE, "SHUTDOWN_EXIT_TIMEOUT", 8.0)
        process = MagicMock(spec=Process)
        process.is_alive.return_value = True
        service_manager.multi_process_info = [self._info(process)]

        await service_manager.shutdown_all_services()

        process.kill.assert_called_once()
        # The straggler is given the full deadline before it is killed, and
        # only then reaped with the short post-kill join.
        join_timeouts = [
            c.args[0] if c.args else c.kwargs["timeout"]
            for c in process.join.call_args_list
        ]
        assert join_timeouts == [8.0, Environment.SERVICE.TASK_CANCEL_TIMEOUT_SHORT]
        method_names = [c[0] for c in process.method_calls]
        assert [n for n in method_names if n in ("join", "kill")] == [
            "join",
            "kill",
            "join",
        ]

    @pytest.mark.asyncio
    async def test_shutdown_all_services_executor_queue_time_consumes_the_deadline(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A join that waits for an executor thread must not get a fresh budget.

        With more services than executor threads, later joins start only after
        earlier ones finish; the remaining time has to be measured when the
        join actually starts or the shared deadline compounds per wave.
        """
        monkeypatch.setattr(Environment.SERVICE, "SHUTDOWN_EXIT_TIMEOUT", 8.0)
        clock = SimpleNamespace(now=1000.0)
        monkeypatch.setattr(
            "aiperf.controller.multiprocess_service_manager.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        )

        async def _queued_to_thread(
            func: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> Any:
            clock.now += 5.0
            return func(*args, **kwargs)

        monkeypatch.setattr(
            "aiperf.controller.multiprocess_service_manager.asyncio.to_thread",
            _queued_to_thread,
        )
        process = MagicMock(spec=Process)
        process.is_alive.return_value = True
        service_manager.multi_process_info = [self._info(process)]

        await service_manager.shutdown_all_services()

        assert process.join.call_args_list[0].args[0] == 3.0

    @pytest.mark.asyncio
    async def test_shutdown_all_services_excluded_type_is_neither_joined_nor_killed(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The controller keeps the API alive through export by excluding it."""
        monkeypatch.setattr(Environment.SERVICE, "SHUTDOWN_EXIT_TIMEOUT", 8.0)
        straggler = MagicMock(spec=Process)
        straggler.is_alive.return_value = True
        api = MagicMock(spec=Process)
        api.is_alive.return_value = True
        api_info = MultiProcessRunInfo.model_construct(
            process=api, service_type=ServiceType.API, service_id="api"
        )
        service_manager.multi_process_info = [self._info(straggler), api_info]

        await service_manager.shutdown_all_services(exclude=(ServiceType.API,))

        straggler.kill.assert_called_once()
        api.join.assert_not_called()
        api.kill.assert_not_called()
        assert api_info in service_manager.multi_process_info

        await service_manager.shutdown_all_services()

        api.kill.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_all_services_cancelled_during_join_kills_survivors(
        self,
        service_manager: MultiProcessServiceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A cancel inside the join window must not skip the force-kill phase.

        ``_fail`` cancels the controller's ``stop()`` when its failure-shutdown
        bound expires; that can land while survivors are still being waited on.
        """
        joining = asyncio.Event()

        async def _blocked_to_thread(
            func: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> Any:
            joining.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(
            "aiperf.controller.multiprocess_service_manager.asyncio.to_thread",
            _blocked_to_thread,
        )
        survivor = MagicMock(spec=Process)
        survivor.is_alive.return_value = True
        exited = MagicMock(spec=Process)
        exited.is_alive.return_value = False
        api = MagicMock(spec=Process)
        api.is_alive.return_value = True
        api_info = MultiProcessRunInfo.model_construct(
            process=api, service_type=ServiceType.API, service_id="api"
        )
        service_manager.multi_process_info = [
            self._info(survivor),
            self._info(exited),
            api_info,
        ]

        task = asyncio.create_task(
            service_manager.shutdown_all_services(exclude=(ServiceType.API,))
        )
        await joining.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        survivor.kill.assert_called_once()
        exited.kill.assert_not_called()
        api.kill.assert_not_called()
        assert api_info in service_manager.multi_process_info


class TestGetServiceLiveness:
    """Local runs hold a real Process handle; the watchdog must consult it.

    Without this override the heartbeat watchdog can only infer death from
    silence, so a service that merely blocks its event loop past the stale
    threshold is reaped and its buffered results vanish from the run.
    """

    @pytest.fixture
    def manager(self) -> MultiProcessServiceManager:
        mgr = MultiProcessServiceManager.__new__(MultiProcessServiceManager)
        mgr.multi_process_info = []
        mgr._spawned_worker_ids = set()
        mgr._reaped_exit_codes = {}
        return mgr

    def _add(self, manager, service_id: str, alive: bool | None) -> None:
        process = None
        if alive is not None:
            process = MagicMock(spec=Process)
            process.is_alive.return_value = alive
        manager.multi_process_info.append(
            MultiProcessRunInfo.model_construct(
                process=process,
                service_type=ServiceType.WORKER,
                service_id=service_id,
            )
        )

    def test_get_service_liveness_running_process_returns_true(self, manager) -> None:
        self._add(manager, "worker_1", alive=True)
        assert manager.get_service_liveness("worker_1") is True

    def test_get_service_liveness_exited_process_returns_false(self, manager) -> None:
        self._add(manager, "worker_1", alive=False)
        assert manager.get_service_liveness("worker_1") is False

    def test_get_service_liveness_missing_handle_returns_false(self, manager) -> None:
        """A None process means the spawn failed before producing a handle."""
        self._add(manager, "worker_1", alive=None)
        assert manager.get_service_liveness("worker_1") is False

    def test_live_worker_ids_lists_only_workers_whose_process_is_alive(
        self, manager
    ) -> None:
        self._add(manager, "worker_alive", alive=True)
        self._add(manager, "worker_dead", alive=False)
        self._add(manager, "worker_no_handle", alive=None)
        assert manager.live_worker_ids() == {"worker_alive"}

    def test_get_service_exit_code_reports_the_process_exit_code(self, manager) -> None:
        self._add(manager, "worker_1", alive=False)
        manager.multi_process_info[0].process.exitcode = -9
        assert manager.get_service_exit_code("worker_1") == -9
        assert manager.get_service_exit_code("worker_2") is None

    def test_get_service_liveness_unknown_service_returns_none(self, manager) -> None:
        """Services this manager never spawned have no ground truth to offer."""
        self._add(manager, "worker_1", alive=True)
        assert manager.get_service_liveness("worker_2") is None


class TestReapedWorkerExitCodeSurvives:
    """Reaping removes the process entry. The reaper's own warning reads the
    exit code first, but a later lookup -- the controller's watcher, and so the
    final exit panel -- found nothing and reported ``exit code None``."""

    @pytest.fixture
    def service_manager(self, benchmark_run) -> MultiProcessServiceManager:
        return MultiProcessServiceManager(required_services={}, run=benchmark_run)

    @pytest.mark.asyncio
    async def test_a_reaped_worker_keeps_its_exit_code(
        self, service_manager: MultiProcessServiceManager, monkeypatch
    ) -> None:
        (killed,) = await _spawn_workers(service_manager, monkeypatch, 1)
        killed.process.is_alive.return_value = False
        killed.process.exitcode = -9

        service_manager._reap_dead_processes_during_registration(
            Counter({ServiceType.WORKER: 1})
        )

        assert killed not in service_manager.multi_process_info
        assert service_manager.get_service_exit_code(killed.service_id) == -9
