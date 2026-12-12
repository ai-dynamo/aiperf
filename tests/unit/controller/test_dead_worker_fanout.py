# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A worker that dies after registering must not abort start-up fan-outs."""

from multiprocessing import Process
from unittest.mock import AsyncMock, MagicMock

import pytest
import zmq
from pytest import param

from aiperf.common.control_structs import CommandAck
from aiperf.common.enums import CommandType, ServiceRegistrationStatus
from aiperf.common.models import ServiceRunInfo
from aiperf.config import BenchmarkRun
from aiperf.controller.multiprocess_service_manager import (
    MultiProcessRunInfo,
    MultiProcessServiceManager,
)
from aiperf.controller.system_controller import SystemController
from aiperf.plugin.enums import ServiceType


def _process(*, alive: bool) -> MagicMock:
    process = MagicMock(spec=Process)
    process.is_alive.return_value = alive
    process.exitcode = None if alive else -9
    return process


def _register(
    manager: MultiProcessServiceManager,
    service_id: str,
    service_type: ServiceType,
    process: MagicMock,
) -> None:
    manager.multi_process_info.append(
        MultiProcessRunInfo.model_construct(
            process=process, service_type=service_type, service_id=service_id
        )
    )
    if service_type == ServiceType.WORKER:
        manager._spawned_worker_ids.add(service_id)
    manager.service_id_map[service_id] = ServiceRunInfo(
        service_type=service_type,
        registration_status=ServiceRegistrationStatus.REGISTERED,
        service_id=service_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_dies",
    [
        param(False, id="all-workers-alive"),
        param(True, id="one-worker-dies-after-registering"),
    ],
)  # fmt: skip
async def test_start_services_worker_dies_after_registering_skips_it(
    system_controller: SystemController,
    benchmark_run: BenchmarkRun,
    worker_dies: bool,
) -> None:
    manager = MultiProcessServiceManager(required_services={}, run=benchmark_run)
    manager.start = AsyncMock()
    manager.run_service = AsyncMock()
    _register(manager, "timing", ServiceType.TIMING_MANAGER, _process(alive=True))
    system_controller.service_manager = manager
    system_controller._is_kubernetes = lambda: False
    system_controller._verify_pods_healthy = AsyncMock()
    system_controller._wait_for_dispatchable_worker_pods = AsyncMock()
    system_controller._initial_workers_spawned.set()

    doomed = _process(alive=True)
    sends: list[tuple[str, str]] = []

    async def send(
        service_id: str, cmd: str, payload: bytes = b"", timeout: float = 0.0
    ) -> CommandAck:
        if service_id == "worker_doomed" and not doomed.is_alive():
            # ROUTER_MANDATORY answers a departed peer with EHOSTUNREACH.
            raise zmq.ZMQError(zmq.EHOSTUNREACH)
        sends.append((service_id, cmd))
        if service_id == "timing" and cmd == CommandType.PROFILE_CONFIGURE:
            _register(manager, "worker_doomed", ServiceType.WORKER, doomed)
            _register(manager, "worker_ok", ServiceType.WORKER, _process(alive=True))
            if worker_dies:
                doomed.is_alive.return_value = False
        return CommandAck(cid="c-1", cmd=cmd, sid=service_id)

    system_controller._send_control_command = send

    await system_controller._start_services()

    started = {sid for sid, cmd in sends if cmd == CommandType.PROFILE_START}
    expected = {"timing", "worker_ok"} | (set() if worker_dies else {"worker_doomed"})
    assert started == expected
    assert system_controller._exit_errors == []
