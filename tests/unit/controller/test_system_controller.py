# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import io
import logging
import os
import signal
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
from msgspec.structs import replace
from pytest import param

from aiperf.common.console import NonExitingConsole
from aiperf.common.control_structs import Command, CommandErr, CommandUnhandled
from aiperf.common.enums import (
    CommandType,
    LifecycleState,
    ServiceRegistrationStatus,
    SystemState,
)
from aiperf.common.environment import Environment
from aiperf.common.exceptions import LifecycleOperationError
from aiperf.common.messages import ProcessRecordsResultMessage
from aiperf.common.messages.service_messages import BaseServiceErrorMessage
from aiperf.common.models import (
    ErrorDetails,
    ExitErrorInfo,
    MetricResult,
    ProcessRecordsResult,
    ProfileResults,
)
from aiperf.controller.protocols import LocalProcessServiceManagerProtocol
from aiperf.controller.system_controller import SystemController
from aiperf.plugin.enums import AccuracyBenchmarkType, ServiceType
from tests.unit.controller.conftest import MockTestException


def assert_exit_error(
    system_controller: SystemController,
    expected_error_or_exception: ErrorDetails | LifecycleOperationError,
    operation: str,
    service_id: str | None,
) -> None:
    """Assert that an exit error was recorded with the proper details."""
    assert len(system_controller._exit_errors) == 1
    exit_error = system_controller._exit_errors[0]
    assert isinstance(exit_error, ExitErrorInfo)

    # Handle both ErrorDetails objects and LifecycleOperationError objects
    if isinstance(expected_error_or_exception, ErrorDetails):
        expected_error_details = expected_error_or_exception
    else:
        expected_error_details = ErrorDetails.from_exception(
            expected_error_or_exception
        )

    assert exit_error.error_details == expected_error_details
    assert exit_error.operation == operation
    assert exit_error.service_id == service_id


class TestSystemController:
    """Test SystemController."""

    @pytest.mark.asyncio
    async def test_system_controller_no_error_on_initialize_success(
        self, system_controller: SystemController, mock_service_manager: AsyncMock
    ):
        """Test that SystemController does not exit when initialize succeeds."""
        mock_service_manager.initialize.return_value = None
        await system_controller._initialize_system_controller()
        # Verify that no exit errors were recorded
        assert len(system_controller._exit_errors) == 0

    @pytest.mark.asyncio
    async def test_system_controller_no_error_on_start_success(
        self, system_controller: SystemController, mock_service_manager: AsyncMock
    ):
        """Test that SystemController does not exit when start services succeeds."""
        mock_service_manager.start.return_value = None
        mock_service_manager.wait_for_all_services_registration.return_value = None
        system_controller._start_profiling_all_services = AsyncMock(return_value=None)
        system_controller._profile_configure_all_services = AsyncMock(return_value=None)
        system_controller._initial_workers_spawned.set()

        await system_controller._start_services()
        # Verify that no exit errors were recorded
        assert len(system_controller._exit_errors) == 0

        assert mock_service_manager.start.called
        assert mock_service_manager.wait_for_all_services_registration.called
        assert system_controller._start_profiling_all_services.called
        assert system_controller._profile_configure_all_services.called

    @pytest.mark.asyncio
    async def test_local_configure_waits_for_worker_spawn_request(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ) -> None:
        registered = asyncio.Event()

        async def wait_for_registration(*, stop_event: asyncio.Event) -> None:
            registered.set()

        mock_service_manager.wait_for_all_services_registration.side_effect = (
            wait_for_registration
        )
        configure = AsyncMock(return_value=set())
        system_controller._profile_configure_all_services = configure
        system_controller._start_profiling_all_services = AsyncMock()

        startup = asyncio.create_task(system_controller._start_services())
        await registered.wait()
        await asyncio.sleep(0)
        configure.assert_not_awaited()

        system_controller._initial_workers_spawned.set()
        await asyncio.wait_for(startup, timeout=1)
        configure.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_spawn_failure_releases_startup_wait_with_original_error(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ) -> None:
        error = RuntimeError("worker spawn failed")
        mock_service_manager.run_service.side_effect = error
        with pytest.raises(RuntimeError, match="worker spawn failed"):
            await system_controller._handle_spawn_workers_command(
                Command(
                    cid="c-1",
                    cmd=CommandType.SPAWN_WORKERS,
                    payload=orjson.dumps({"num_workers": 1}),
                )
            )
        assert system_controller._initial_workers_spawned.is_set()
        mock_service_manager.run_service.side_effect = None
        system_controller._profile_configure_all_services = AsyncMock()

        with pytest.raises(LifecycleOperationError, match="worker spawn failed"):
            await asyncio.wait_for(system_controller._start_services(), timeout=1)

        assert_exit_error(
            system_controller,
            ErrorDetails.from_exception(error),
            "Register Services",
            system_controller.id,
        )
        system_controller._profile_configure_all_services.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_late_local_services_are_configured_before_profile_start(
        self, system_controller: SystemController
    ) -> None:
        manager = AsyncMock(spec=LocalProcessServiceManagerProtocol)
        manager.service_id_map = {}
        manager.service_map = {}
        system_controller.service_manager = manager
        system_controller._initial_workers_spawned.set()
        live_ids = ["initial"]
        system_controller._live_service_ids = MagicMock(
            side_effect=lambda: list(live_ids)
        )

        async def send_command(
            command: CommandType, service_ids: list[str], *, timeout: float
        ) -> list[object]:
            if service_ids == ["initial"]:
                live_ids.extend(["worker", "record_processor"])
            return []

        send = AsyncMock(side_effect=send_command)
        system_controller._send_control_command_to_all_fail_fast = send

        async def assert_configured_before_start() -> None:
            assert send.await_count == 2
            send.assert_any_await(
                CommandType.PROFILE_CONFIGURE,
                ["initial"],
                timeout=Environment.SERVICE.PROFILE_CONFIGURE_TIMEOUT,
            )
            send.assert_any_await(
                CommandType.PROFILE_CONFIGURE,
                ["record_processor", "worker"],
                timeout=Environment.SERVICE.PROFILE_CONFIGURE_TIMEOUT,
            )

        system_controller._start_profiling_all_services = AsyncMock(
            side_effect=assert_configured_before_start
        )

        await system_controller._start_services()

        assert manager.wait_for_all_services_registration.await_count == 2
        system_controller._start_profiling_all_services.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_kubernetes_does_not_repeat_registration_barrier(
        self, system_controller: SystemController
    ) -> None:
        manager = AsyncMock(spec=LocalProcessServiceManagerProtocol)
        manager.service_id_map = {}
        manager.service_map = {}
        system_controller.service_manager = manager
        system_controller._is_kubernetes = MagicMock(return_value=True)
        system_controller._profile_configure_all_services = AsyncMock(
            return_value={"initial"}
        )
        system_controller._verify_pods_healthy = AsyncMock()
        system_controller._wait_for_dispatchable_worker_pods = AsyncMock()
        system_controller._start_profiling_all_services = AsyncMock()

        await system_controller._start_services()

        manager.wait_for_all_services_registration.assert_awaited_once()
        system_controller._start_profiling_all_services.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_dispatchable_pod_wait_uses_configured_grace_period(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from aiperf.controller import system_controller as system_controller_module

        service_manager = MagicMock()
        # service_map is intentionally left empty: KubernetesServiceManager never
        # populates it, so the expected count must come from the k8s topology.
        service_manager.service_map = {}
        system_controller.service_manager = service_manager
        system_controller._k8s_topology = MagicMock(num_worker_pods=2)
        monkeypatch.setattr(system_controller, "_is_kubernetes", lambda: True)
        monkeypatch.setattr(
            system_controller, "_ready_worker_pod_count", MagicMock(return_value=1)
        )
        warning = MagicMock()
        monkeypatch.setattr(system_controller, "warning", warning)
        monkeypatch.setattr(Environment.DATASET, "CONFIGURATION_TIMEOUT", 100.0)
        monkeypatch.setattr(
            Environment.WORKER, "DISPATCHABLE_POD_GRACE_PERIOD_SECONDS", 11.0
        )
        monkeypatch.setattr(Environment.WORKER, "STATUS_SUMMARY_INTERVAL", 0.625)
        sleep = AsyncMock()
        monkeypatch.setattr(
            system_controller_module,
            "time",
            MagicMock(perf_counter=MagicMock(side_effect=[100.0, 107.0, 111.0])),
        )
        monkeypatch.setattr(system_controller_module, "asyncio", MagicMock(sleep=sleep))

        await system_controller._wait_for_dispatchable_worker_pods()

        sleep.assert_awaited_once_with(0.625)
        assert "after 11.0s" in warning.call_args.args[0]

    @pytest.mark.asyncio
    async def test_service_error_aborts_active_profiling(
        self, system_controller: SystemController
    ) -> None:
        """A service-reported fatal error must cancel the whole active benchmark."""
        system_controller._system_state = SystemState.PROFILING
        system_controller._cancel_profiling = AsyncMock()
        system_controller._check_and_trigger_shutdown = AsyncMock()

        await system_controller._process_service_error_message(
            BaseServiceErrorMessage(
                service_id="timing-manager",
                error=ErrorDetails(message="worker floor breached"),
            )
        )

        system_controller._cancel_profiling.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_start_realtime_telemetry_sends_command_to_records_managers(
        self, system_controller: SystemController
    ) -> None:
        """start_realtime_telemetry is the public entry point callers (e.g. the
        dashboard) use instead of reaching into the private control-command and
        records-manager-id internals directly."""
        system_controller._send_control_command_to_all = AsyncMock(return_value=[])
        system_controller._records_manager_ids = MagicMock(
            return_value=["records_manager_1"]
        )

        await system_controller.start_realtime_telemetry()

        system_controller._send_control_command_to_all.assert_awaited_once_with(
            CommandType.START_REALTIME_TELEMETRY, ["records_manager_1"]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reason", "expect_error"),
        [
            ("failed_request_threshold", True),
            ("warmup_failure", True),
            ("user", False),
            (None, False),
        ],
    )
    async def test_handle_profile_cancel_relay_records_exit_error_on_abort_reason(
        self,
        system_controller: SystemController,
        reason: str | None,
        expect_error: bool,
    ) -> None:
        """A service-originated PROFILE_CANCEL with an abort reason must fail
        the run's exit code; a user-initiated cancel must not."""
        system_controller.execute_async = MagicMock()
        payload_dict = {"origin_service_id": "records-1"}
        if reason is not None:
            payload_dict["reason"] = reason
        payload = orjson.dumps(payload_dict)

        await system_controller._handle_profile_cancel_relay(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL, payload=payload)
        )

        if expect_error:
            assert_exit_error(
                system_controller,
                ErrorDetails(
                    message=f"Run aborted by 'records-1': {reason}.",
                    type="ProfileCancelAbort",
                ),
                "profile_cancel_abort",
                "records-1",
            )
        else:
            assert len(system_controller._exit_errors) == 0
        system_controller.execute_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_profile_cancel_relay_prefers_reason_detail(
        self, system_controller: SystemController
    ) -> None:
        """An operator-facing reason_detail must replace the generic message."""
        system_controller.execute_async = MagicMock()
        payload = orjson.dumps(
            {
                "origin_service_id": "records-1",
                "reason": "failed_request_threshold",
                "reason_detail": "10/10 profiling requests failed (100.0%).",
            }
        )

        await system_controller._handle_profile_cancel_relay(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL, payload=payload)
        )

        assert_exit_error(
            system_controller,
            ErrorDetails(
                message="10/10 profiling requests failed (100.0%).",
                type="ProfileCancelAbort",
            ),
            "profile_cancel_abort",
            "records-1",
        )

    @pytest.mark.asyncio
    async def test_handle_profile_cancel_relay_unrecognized_reason_still_relays(
        self, system_controller: SystemController
    ) -> None:
        """An unrecognized ``reason`` must not prevent the peer fan-out.

        ``ProfileCancelReason(reason)`` raises ValueError for any value outside
        the enum; the handler must treat this the same as a malformed payload
        (log and relay) rather than letting the exception escape and turn the
        abort into a CommandErr back to the originator.
        """
        system_controller.execute_async = MagicMock()
        payload = orjson.dumps(
            {"origin_service_id": "records-1", "reason": "totally_bogus_reason"}
        )

        await system_controller._handle_profile_cancel_relay(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL, payload=payload)
        )

        assert len(system_controller._exit_errors) == 0
        system_controller.execute_async.assert_called_once()


class TestSystemControllerExitScenarios:
    """Test exit scenarios for the SystemController."""

    @pytest.mark.asyncio
    async def test_fatal_profile_result_validation_records_exit_error(
        self, system_controller: SystemController
    ) -> None:
        """A post-run coverage failure makes the final process exit non-zero."""
        fatal_error = ErrorDetails(
            type="ProfileMetricCoverageError",
            message="Profiling metric coverage below the required 98.0%.",
        )
        message = ProcessRecordsResultMessage(
            service_id="records_manager",
            results=ProcessRecordsResult(
                results=ProfileResults(
                    records=[],
                    completed=0,
                    start_ns=1,
                    end_ns=2,
                ),
                fatal_errors=[fatal_error],
            ),
        )
        system_controller._check_and_trigger_shutdown = AsyncMock()

        await system_controller._on_process_records_result_message(message)

        assert any(
            item.error_details == fatal_error
            and item.operation == "profile_results_validation"
            for item in system_controller._exit_errors
        )

    @pytest.mark.asyncio
    async def test_fatal_validation_exports_partial_results_before_error_report(
        self, system_controller: SystemController
    ) -> None:
        """A fatal post-run verdict retains aggregate artifacts for diagnosis."""
        system_controller._profile_results = ProcessRecordsResult(
            results=ProfileResults(
                records=[
                    MetricResult(
                        tag="request_count",
                        header="Request Count",
                        unit="requests",
                        avg=1.0,
                    )
                ],
                completed=1,
                start_ns=1,
                end_ns=2,
            )
        )
        system_controller._exit_errors = [
            ExitErrorInfo(
                error_details=ErrorDetails(
                    type="ProfileMetricCoverageError",
                    message="coverage failed",
                ),
                operation="profile_results_validation",
                service_id="records_manager",
            )
        ]
        call_order: list[str] = []

        async def record_export() -> None:
            call_order.append("export")

        def record_exit_error_report() -> None:
            call_order.append("exit_error_report")

        system_controller._print_post_benchmark_info_and_metrics = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics.side_effect = (
            record_export
        )
        system_controller._print_exit_errors_and_log_file = MagicMock(
            side_effect=record_exit_error_report
        )

        await system_controller._report_post_shutdown_results_and_errors()

        system_controller._print_post_benchmark_info_and_metrics.assert_awaited_once()
        system_controller._print_exit_errors_and_log_file.assert_called_once()
        assert call_order == ["export", "exit_error_report"]

    @pytest.mark.asyncio
    async def test_system_controller_exits_on_profile_configure_error_response(
        self,
        system_controller: SystemController,
        mock_exception: MockTestException,
        error_response: CommandErr,
    ):
        """Test that SystemController exits when receiving a CommandErr for profile_configure."""
        error_responses = [replace(error_response, cmd=CommandType.PROFILE_CONFIGURE)]
        # Mock the command responses (using fail-fast method)
        system_controller._send_control_command_to_all_fail_fast = AsyncMock(
            return_value=error_responses
        )

        with pytest.raises(
            LifecycleOperationError,
            match="Failed to perform operation 'Configure Profiling'",
        ):
            await system_controller._profile_configure_all_services()

        # Verify that exit errors were recorded
        assert_exit_error(
            system_controller,
            ErrorDetails(type="CommandError", message=error_response.error),
            "Configure Profiling",
            error_responses[0].sid,
        )

    @pytest.mark.asyncio
    async def test_system_controller_exits_on_profile_start_error_response(
        self,
        system_controller: SystemController,
        mock_exception: MockTestException,
        error_response: CommandErr,
    ):
        """Test that SystemController exits when receiving a CommandErr for profile_start."""
        error_responses = [replace(error_response, cmd=CommandType.PROFILE_START)]
        # Mock the command responses (using fail-fast method)
        system_controller._send_control_command_to_all_fail_fast = AsyncMock(
            return_value=error_responses
        )

        with pytest.raises(
            LifecycleOperationError,
            match="Failed to perform operation 'Start Profiling'",
        ):
            await system_controller._start_profiling_all_services()

        # Verify that exit errors were recorded
        assert_exit_error(
            system_controller,
            ErrorDetails(type="CommandError", message=error_response.error),
            "Start Profiling",
            error_responses[0].sid,
        )

    @pytest.mark.asyncio
    async def test_parse_responses_for_errors_does_not_raise_on_clean_batch_with_stale_exit_errors(
        self,
        system_controller: SystemController,
    ):
        """A clean batch (no errors) must not raise just because ``_exit_errors``
        already holds an unrelated entry from an earlier, optional-producer
        failure. Regression test: the check used to test the accumulated
        ``_exit_errors`` list instead of this batch's own errors, so a fully
        successful "Start Profiling" call raised ``LifecycleOperationError``
        whenever any earlier error (e.g. a reaped optional producer) had been
        recorded.
        """
        system_controller._exit_errors.append(
            ExitErrorInfo(
                error_details=ErrorDetails(message="unrelated prior failure"),
                operation="result_producer_reaped",
                service_id="gpu_telemetry_manager",
            )
        )

        # No exception should be raised for a batch containing zero errors.
        system_controller._parse_responses_for_errors([], "Start Profiling")

        # The pre-existing error must be untouched, and no new one added.
        assert len(system_controller._exit_errors) == 1
        assert system_controller._exit_errors[0].operation == "result_producer_reaped"

    @pytest.mark.asyncio
    async def test_system_controller_exits_on_service_manager_initialize_error(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
        mock_exception: MockTestException,
    ):
        """Test that SystemController exits when the service manager initialize fails."""
        mock_service_manager.initialize.side_effect = mock_exception
        with pytest.raises(LifecycleOperationError, match=str(mock_exception)):
            await system_controller._initialize_system_controller()

        # Verify that exit errors were recorded
        assert_exit_error(
            system_controller,
            mock_exception,
            "Initialize Service Manager",
            system_controller.id,
        )

    @pytest.mark.asyncio
    async def test_system_controller_exits_on_service_manager_start_error(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
        mock_exception: MockTestException,
    ):
        """Test that SystemController exits when the service manager start fails."""
        mock_service_manager.start.side_effect = LifecycleOperationError(
            operation="Start Service",
            original_exception=mock_exception,
            lifecycle_id=system_controller.id,
        )
        with pytest.raises(LifecycleOperationError, match="Test error"):
            await system_controller._start_services()

        # Verify that exit errors were recorded
        assert_exit_error(
            system_controller,
            LifecycleOperationError(
                operation="Start Service",
                original_exception=mock_exception,
                lifecycle_id=system_controller.id,
            ),
            "Start Service Manager",
            system_controller.id,
        )

    @pytest.mark.asyncio
    async def test_system_controller_exits_on_wait_for_all_services_registration_error(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
        mock_exception: MockTestException,
    ):
        """Test that SystemController exits when the service manager wait_for_all_services_registration fails."""
        mock_service_manager.start.return_value = None
        mock_service_manager.wait_for_all_services_registration.side_effect = (
            LifecycleOperationError(
                operation="Register Service",
                original_exception=mock_exception,
                lifecycle_id=system_controller.id,
            )
        )
        with pytest.raises(LifecycleOperationError, match="Test error"):
            await system_controller._start_services()

        # Verify that exit errors were recorded
        assert_exit_error(
            system_controller,
            LifecycleOperationError(
                operation="Register Service",
                original_exception=mock_exception,
                lifecycle_id=system_controller.id,
            ),
            "Register Services",
            system_controller.id,
        )


# =============================================================================
# Signal Handling Tests (Two-Stage Ctrl+C)
# =============================================================================


class TestSignalHandling:
    """Tests for two-stage Ctrl+C signal handling."""

    @pytest.mark.asyncio
    async def test_first_signal_calls_cancel_profiling(
        self, system_controller: SystemController
    ):
        """First Ctrl+C calls _cancel_profiling for graceful shutdown."""
        system_controller._cancel_profiling = AsyncMock()
        system_controller._kill = AsyncMock()

        # First signal - should trigger graceful cancel
        with patch.object(system_controller, "_print_cancel_warning"):
            await system_controller._handle_signal(signal.SIGINT)

        system_controller._cancel_profiling.assert_called_once()
        system_controller._kill.assert_not_called()

    @pytest.mark.asyncio
    async def test_second_signal_calls_kill(self, system_controller: SystemController):
        """Second Ctrl+C calls _kill for immediate termination."""
        system_controller._cancel_profiling = AsyncMock()
        system_controller._kill = AsyncMock()
        system_controller._was_cancelled = (
            True  # Simulate first Ctrl+C already happened
        )

        # Second signal - should trigger force quit
        with patch.object(system_controller, "_print_force_quit_warning"):
            await system_controller._handle_signal(signal.SIGINT)

        system_controller._kill.assert_called_once()
        system_controller._cancel_profiling.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "print_error",
        [
            param(BrokenPipeError(32, "Broken pipe"), id="broken-pipe"),
            # Rich converts BrokenPipeError into SystemExit(1) (Console.on_broken_pipe).
            param(SystemExit(1), id="rich-system-exit"),
        ],
    )
    async def test_first_signal_cancels_even_if_stderr_is_broken(
        self, system_controller: SystemController, print_error: BaseException
    ) -> None:
        """`aiperf ... | tee log` + Ctrl+C kills tee too; the notice must not abort cancellation."""
        system_controller._cancel_profiling = AsyncMock()
        system_controller._kill = AsyncMock()

        with patch.object(
            system_controller, "_print_cancel_warning", side_effect=print_error
        ):
            await system_controller._handle_signal(signal.SIGINT)

        system_controller._cancel_profiling.assert_called_once()
        system_controller._kill.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "print_error",
        [
            param(BrokenPipeError(32, "Broken pipe"), id="broken-pipe"),
            param(SystemExit(1), id="rich-system-exit"),
        ],
    )
    async def test_second_signal_kills_even_if_stderr_is_broken(
        self, system_controller: SystemController, print_error: BaseException
    ) -> None:
        system_controller._cancel_profiling = AsyncMock()
        system_controller._kill = AsyncMock()
        system_controller._was_cancelled = True

        with patch.object(
            system_controller, "_print_force_quit_warning", side_effect=print_error
        ):
            await system_controller._handle_signal(signal.SIGINT)

        system_controller._kill.assert_called_once()
        system_controller._cancel_profiling.assert_not_called()

    def test_notice_console_leaves_stdout_alone_on_broken_stderr(self) -> None:
        """Rich's default handler would dup2 /dev/null over stdout here."""
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        broken_stderr = os.fdopen(write_fd, "w")
        try:
            with patch("aiperf.controller.system_controller.os.dup2") as mock_dup2:
                console = NonExitingConsole(file=broken_stderr, force_terminal=True)
                with pytest.raises(BrokenPipeError):
                    console.print("BENCHMARK CANCELLED")
                    console.file.flush()
            mock_dup2.assert_not_called()
        finally:
            with contextlib.suppress(OSError):
                broken_stderr.close()

    @pytest.mark.asyncio
    async def test_first_signal_sets_was_cancelled_flag(
        self, system_controller: SystemController, mock_service_manager: AsyncMock
    ):
        """First Ctrl+C sets _was_cancelled flag via _cancel_profiling."""
        # Mock the command response
        system_controller._send_control_command_to_all = AsyncMock(return_value=[])
        system_controller.stop = AsyncMock()  # Prevent actual stop

        assert system_controller._was_cancelled is False

        with patch.object(system_controller, "_print_cancel_warning"):
            await system_controller._handle_signal(signal.SIGINT)

        assert system_controller._was_cancelled is True

    @pytest.mark.asyncio
    async def test_cancel_profiling_sends_profile_cancel_command(
        self, system_controller: SystemController, mock_service_manager: AsyncMock
    ):
        """_cancel_profiling sends PROFILE_CANCEL to every service.

        The RecordsManagers are awaited (their response carries the final
        ProcessRecordsResult); every other service gets the same command
        fire-and-forget, exactly as the pub/sub broadcast this replaced did.
        """
        system_controller._send_control_command_to_all = AsyncMock(return_value=[])
        system_controller._broadcast_control_command = AsyncMock()
        system_controller.stop = AsyncMock()

        await system_controller._cancel_profiling()

        system_controller._send_control_command_to_all.assert_called_once()
        assert (
            system_controller._send_control_command_to_all.call_args[0][0]
            == CommandType.PROFILE_CANCEL
        )
        system_controller._broadcast_control_command.assert_awaited_once()
        assert (
            system_controller._broadcast_control_command.await_args[0][0]
            == CommandType.PROFILE_CANCEL
        )

    def test_consume_profile_cancel_responses_warns_on_unhandled(
        self, system_controller: SystemController
    ):
        """A RecordsManager with no PROFILE_CANCEL hook must not report clean.

        CommandUnhandled is ack-shaped: nothing else in the loop distinguishes
        it from success. Swallowing it silently turns "this RecordsManager
        never had a chance to flush its final summary" into a clean-looking
        cancel with ``_profile_results`` left as None -- exactly the failure
        mode the other PROFILE_CANCEL/PROFILE_COMPLETE relay and finalize call
        sites already guard against.
        """
        with patch.object(system_controller, "warning") as mock_warning:
            system_controller._consume_profile_cancel_responses(
                [
                    CommandUnhandled(
                        cid="c-1", cmd=CommandType.PROFILE_CANCEL, sid="rm-1"
                    )
                ]
            )

        assert system_controller._profile_results is None
        warnings = [str(call) for call in mock_warning.call_args_list]
        assert any("rm-1" in w and "unhandled" in w for w in warnings), warnings

    def test_print_cancel_warning_uses_console(
        self, system_controller: SystemController
    ):
        """_print_cancel_warning prints to console."""
        with patch(
            "aiperf.controller.system_controller.NonExitingConsole"
        ) as mock_console_class:
            mock_console = MagicMock()
            mock_console_class.return_value = mock_console

            system_controller._print_cancel_warning()

            # Should have printed something
            assert mock_console.print.call_count >= 2  # Panel and newlines
            mock_console.file.flush.assert_called_once()

    def test_print_force_quit_warning_uses_console(
        self, system_controller: SystemController
    ):
        """_print_force_quit_warning prints to console."""
        with patch(
            "aiperf.controller.system_controller.NonExitingConsole"
        ) as mock_console_class:
            mock_console = MagicMock()
            mock_console_class.return_value = mock_console

            system_controller._print_force_quit_warning()

            # Should have printed something
            assert mock_console.print.call_count >= 2  # Panel and newlines
            mock_console.file.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_sequential_signals_go_graceful_then_force(
        self, system_controller: SystemController
    ):
        """Sequential signals: first graceful cancel, second force quit."""

        # Mock _cancel_profiling to set _was_cancelled flag (mimicking real behavior)
        async def cancel_side_effect():
            system_controller._was_cancelled = True

        system_controller._cancel_profiling = AsyncMock(side_effect=cancel_side_effect)
        system_controller._kill = AsyncMock()

        # First signal
        with patch.object(system_controller, "_print_cancel_warning"):
            await system_controller._handle_signal(signal.SIGINT)

        assert system_controller._was_cancelled is True
        system_controller._cancel_profiling.assert_called_once()
        system_controller._kill.assert_not_called()

        # Second signal
        with patch.object(system_controller, "_print_force_quit_warning"):
            await system_controller._handle_signal(signal.SIGINT)

        system_controller._kill.assert_called_once()


class TestStopHookHardening:
    """Regression: _stop_system_controller must always reach os._exit() even
    if post-shutdown reporting raises.

    The concrete failure mode was a UnicodeEncodeError from a Rich
    `console.print()` of a non-cp1252 char on Windows under PIPE'd stdout
    (mooncake integration tests, OSL warning panel containing U+2192). When
    `_print_post_benchmark_info_and_metrics` raised, the stop hook abandoned
    cleanup + os._exit, leaving the parent process alive with all services
    already stopped — the integration runner's `process.communicate()` then
    blocked on EOF until pytest's 450s timeout.
    """

    @pytest.mark.asyncio
    async def test_stop_hook_exits_when_post_print_raises(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ):
        system_controller._exit_errors = []
        system_controller.publish = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.comms = AsyncMock()
        system_controller.proxy_manager = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics = AsyncMock(
            side_effect=UnicodeEncodeError(
                "charmap", "->", 1, 2, "character maps to <undefined>"
            )
        )

        with (
            patch(
                "aiperf.controller.system_controller.cleanup_global_log_queue",
                new_callable=AsyncMock,
            ) as mock_cleanup,
            patch("aiperf.controller.system_controller.os._exit") as mock_exit,
        ):
            await system_controller._stop_system_controller()

            # Cleanup must run despite the print failure, else the
            # multiprocessing log-queue semaphore leaks.
            mock_cleanup.assert_awaited_once()
            # os._exit must fire — this is the load-bearing assertion.
            mock_exit.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_hook_cleans_up_when_post_print_raises_system_exit(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ) -> None:
        """Rich raises SystemExit(1) when stdout's reader is gone (e.g. `| head`)."""
        system_controller._exit_errors = []
        system_controller.publish = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.comms = AsyncMock()
        system_controller.proxy_manager = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics = AsyncMock(
            side_effect=SystemExit(1)
        )
        system_controller._announce_benchmark_complete = AsyncMock()
        system_controller._retire_api_service = AsyncMock()

        with (
            patch(
                "aiperf.controller.system_controller.cleanup_global_log_queue",
                new_callable=AsyncMock,
            ) as mock_cleanup,
            patch("aiperf.controller.system_controller.os._exit") as mock_exit,
        ):
            await system_controller._stop_system_controller()

            system_controller._announce_benchmark_complete.assert_awaited_once()
            system_controller._retire_api_service.assert_awaited_once()
            system_controller.comms.stop.assert_awaited_once()
            system_controller.proxy_manager.stop.assert_awaited_once()
            mock_cleanup.assert_awaited_once()
            mock_exit.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_hook_cleans_up_when_reporting_log_hits_failing_stream(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
        monkeypatch,
        caplog,
    ) -> None:
        """The guard's own error log must not skip cleanup when the console is gone."""
        caplog.set_level(logging.ERROR, logger=system_controller.logger.logger_name)
        from rich.console import Console

        from aiperf.common.logging import CustomRichHandler

        class FailingStream(io.StringIO):
            def write(self, s: str) -> int:
                raise OSError(5, "Input/output error")

        handler = CustomRichHandler(
            console=Console(file=FailingStream(), force_terminal=True),
            show_time=False,
            show_level=False,
            show_path=False,
        )
        handle_error = []
        monkeypatch.setattr(handler, "handleError", handle_error.append)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)

        system_controller._exit_errors = []
        system_controller.publish = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.comms = AsyncMock()
        system_controller.proxy_manager = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics = AsyncMock(
            side_effect=OSError(5, "Input/output error")
        )
        system_controller._announce_benchmark_complete = AsyncMock()
        system_controller._retire_api_service = AsyncMock()

        try:
            with (
                patch(
                    "aiperf.controller.system_controller.cleanup_global_log_queue",
                    new_callable=AsyncMock,
                ) as mock_cleanup,
                patch("aiperf.controller.system_controller.os._exit") as mock_exit,
            ):
                await system_controller._stop_system_controller()
        finally:
            root_logger.removeHandler(handler)

        assert handle_error, "the reporting failure was not logged"
        system_controller._announce_benchmark_complete.assert_awaited_once()
        system_controller._retire_api_service.assert_awaited_once()
        system_controller.comms.stop.assert_awaited_once()
        system_controller.proxy_manager.stop.assert_awaited_once()
        mock_cleanup.assert_awaited_once()
        mock_exit.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_hook_exits_when_exit_error_print_raises(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ):
        # Force the _exit_errors branch (line 887): non-empty list triggers
        # _print_exit_errors_and_log_file instead of the post-benchmark path.
        system_controller._exit_errors = [MagicMock()]
        system_controller.publish = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.comms = AsyncMock()
        system_controller.proxy_manager = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller._print_exit_errors_and_log_file = MagicMock(
            side_effect=UnicodeEncodeError(
                "charmap", "->", 1, 2, "character maps to <undefined>"
            )
        )

        with (
            patch(
                "aiperf.controller.system_controller.cleanup_global_log_queue",
                new_callable=AsyncMock,
            ) as mock_cleanup,
            patch("aiperf.controller.system_controller.os._exit") as mock_exit,
        ):
            await system_controller._stop_system_controller()

            mock_cleanup.assert_awaited_once()
            mock_exit.assert_called_once()
            # exit code reflects the recorded error
            assert mock_exit.call_args[0][0] == 1

    @pytest.mark.asyncio
    async def test_stop_hook_propagates_reporting_cancellation(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ) -> None:
        """Cancellation must not be converted into a successful process exit."""
        system_controller._exit_errors = []
        system_controller.publish = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.comms = AsyncMock()
        system_controller.proxy_manager = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics = AsyncMock(
            side_effect=asyncio.CancelledError
        )

        with (
            patch(
                "aiperf.controller.system_controller.asyncio.sleep",
                new=AsyncMock(),
            ),
            patch(
                "aiperf.controller.system_controller.cleanup_global_log_queue",
                new_callable=AsyncMock,
            ) as mock_cleanup,
            patch("aiperf.controller.system_controller.os._exit") as mock_exit,
            pytest.raises(asyncio.CancelledError),
        ):
            await system_controller._stop_system_controller()

        mock_cleanup.assert_not_awaited()
        mock_exit.assert_not_called()

    @pytest.mark.asyncio
    async def test_stop_hook_stops_children_before_exporting(
        self,
        system_controller: SystemController,
        mock_service_manager: AsyncMock,
    ) -> None:
        """Result export starts only after inference children have stopped."""
        order: list[str] = []
        system_controller._exit_errors = []
        system_controller._set_system_state = AsyncMock()
        system_controller.ui = AsyncMock()
        system_controller.service_manager = mock_service_manager
        system_controller.proxy_manager = AsyncMock()
        system_controller.comms = AsyncMock()
        system_controller._print_post_benchmark_info_and_metrics = AsyncMock(
            side_effect=lambda: order.append("export")
        )
        system_controller._announce_benchmark_complete = AsyncMock(
            side_effect=lambda *_a: order.append("benchmark_complete")
        )
        system_controller._broadcast_control_command = AsyncMock(
            side_effect=lambda *_a, **_kw: order.append("shutdown_broadcast")
        )
        system_controller.publish = AsyncMock()
        mock_service_manager.shutdown_all_services.side_effect = (
            lambda **_kw: order.append("services_stopped")
        )
        system_controller.comms.stop.side_effect = lambda: order.append("comms_stopped")

        with (
            patch(
                "aiperf.controller.system_controller.asyncio.sleep",
                new=AsyncMock(),
            ) as sleep,
            patch("aiperf.controller.system_controller.os._exit"),
        ):
            await system_controller._stop_system_controller()

        sleep.assert_any_await(0.1)
        assert order == [
            "shutdown_broadcast",
            "services_stopped",
            "export",
            "benchmark_complete",
            "comms_stopped",
        ]


class TestAccuracyTemperatureWarning:
    """Tests for _should_warn_accuracy_temperature."""

    def _make_controller_with_accuracy(
        self,
        system_controller: SystemController,
        extra_inputs=None,
    ) -> SystemController:
        from aiperf.config.accuracy import AccuracyConfig as V2AccuracyConfig

        system_controller.run.cfg.accuracy = V2AccuracyConfig(
            benchmark=AccuracyBenchmarkType.MMLU
        )
        # extra_inputs in v1 is list[tuple[str, Any]]; v2 endpoint.extra mirrors
        # the same shape (Pydantic validator coerces dict if needed).
        system_controller.run.cfg.endpoint.extra = extra_inputs
        return system_controller

    def test_no_warning_when_accuracy_disabled(
        self, system_controller: SystemController
    ) -> None:
        assert not system_controller._should_warn_accuracy_temperature()

    def test_warning_when_accuracy_enabled_no_extra_inputs(
        self, system_controller: SystemController
    ) -> None:
        self._make_controller_with_accuracy(system_controller, extra_inputs=None)
        assert system_controller._should_warn_accuracy_temperature()

    def test_warning_when_temperature_nonzero(
        self, system_controller: SystemController
    ) -> None:
        self._make_controller_with_accuracy(
            system_controller, extra_inputs=[("temperature", 1.0)]
        )
        assert system_controller._should_warn_accuracy_temperature()

    def test_no_warning_when_temperature_zero(
        self, system_controller: SystemController
    ) -> None:
        self._make_controller_with_accuracy(
            system_controller, extra_inputs=[("temperature", 0)]
        )
        assert not system_controller._should_warn_accuracy_temperature()

    def test_no_warning_when_temperature_stringified_zero(
        self, system_controller: SystemController
    ) -> None:
        self._make_controller_with_accuracy(
            system_controller, extra_inputs=[("temperature", "0")]
        )
        assert not system_controller._should_warn_accuracy_temperature()

    def test_warning_when_temperature_stringified_nonzero(
        self, system_controller: SystemController
    ) -> None:
        self._make_controller_with_accuracy(
            system_controller, extra_inputs=[("temperature", "0.5")]
        )
        assert system_controller._should_warn_accuracy_temperature()


class TestSSLVerificationWarning:
    """Test SSL verification warning in SystemController."""

    @pytest.mark.asyncio
    async def test_warning_logged_when_ssl_verify_disabled(
        self, system_controller: SystemController, monkeypatch
    ):
        """Test that a warning is logged when SSL verification is disabled."""
        monkeypatch.setattr(Environment.HTTP, "SSL_VERIFY", False)

        system_controller._send_control_command_to_all_fail_fast = AsyncMock(
            return_value=[]
        )

        with patch.object(system_controller, "warning") as mock_warning:
            await system_controller._profile_configure_all_services()

            mock_warning.assert_called_once()
            warning_message = mock_warning.call_args[0][0]
            assert "SSL certificate verification is DISABLED" in warning_message

    @pytest.mark.asyncio
    async def test_no_warning_logged_when_ssl_verify_enabled(
        self, system_controller: SystemController, monkeypatch
    ):
        """Test that no warning is logged when SSL verification is enabled."""
        monkeypatch.setattr(Environment.HTTP, "SSL_VERIFY", True)

        system_controller._send_control_command_to_all_fail_fast = AsyncMock(
            return_value=[]
        )

        with patch.object(system_controller, "warning") as mock_warning:
            await system_controller._profile_configure_all_services()

            mock_warning.assert_not_called()


class TestShutdownDeliveryGrace:
    """Regression for NVBugs 7073234: the API stays up through results
    publication and the completion handshake, and its POST_COMPLETE_GRACE
    window starts only after them.
    """

    API_ID = "api-1"
    WORKER_ID = "worker-1"

    def _register_api_service(
        self,
        controller: SystemController,
        state: LifecycleState = LifecycleState.RUNNING,
    ) -> None:
        """Register the API in both the registry and the manager's service_map."""
        from aiperf.common.models import ServiceRunInfo
        from aiperf.common.service_registry import ServiceRegistry

        ServiceRegistry.register(
            self.API_ID, ServiceType.API, first_seen_ns=1, state=state
        )
        info = ServiceRunInfo(
            service_type=ServiceType.API,
            registration_status=ServiceRegistrationStatus.REGISTERED,
            service_id=self.API_ID,
            state=state,
        )
        controller.service_manager.service_map = {ServiceType.API: [info]}

    async def _drive_stop(
        self,
        controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        *,
        report_error: BaseException | None = None,
        announce_error: BaseException | None = None,
        cancel_on_sleep: float | None = None,
        cancel_at: str | None = None,
    ) -> list[tuple]:
        """Run _stop_system_controller and return the ordered shutdown events.

        Events also land on ``self.events`` so a test whose stop raises can
        still inspect them. ``cancel_on_sleep`` raises CancelledError from the
        first sleep of that duration, standing in for the failure-shutdown
        deadline expiring mid-hold. ``cancel_at`` does the same from the first
        call of a named step (``shutdown_all``, ``ui_stop`` or ``ui_wait``).
        """
        import aiperf.controller.system_controller as sc_module
        from aiperf.common.service_registry import ServiceRegistry

        ServiceRegistry.register(
            self.WORKER_ID,
            ServiceType.WORKER,
            first_seen_ns=1,
            state=LifecycleState.RUNNING,
        )
        self.events: list[tuple] = []
        events = self.events
        cancelled: set[str] = set()

        def maybe_cancel(step: str) -> None:
            """Raise CancelledError the first time ``step`` is reached."""
            if step == cancel_at and step not in cancelled:
                cancelled.add(step)
                raise asyncio.CancelledError

        async def fake_sleep(seconds: float) -> None:
            """Record the sleep; optionally stand in for a cancel at that point."""
            events.append(("sleep", seconds))
            if seconds == cancel_on_sleep:
                raise asyncio.CancelledError

        async def fake_broadcast(cmd: str, service_ids, payload: bytes = b"") -> None:
            events.append(("broadcast", cmd, frozenset(service_ids)))

        async def fake_shutdown(**kwargs) -> list:
            events.append(("shutdown_all", tuple(kwargs.get("exclude", ()))))
            maybe_cancel("shutdown_all")
            return []

        async def fake_ui_stop() -> None:
            events.append(("ui_stop",))
            maybe_cancel("ui_stop")

        async def fake_ui_wait() -> None:
            events.append(("ui_wait",))
            maybe_cancel("ui_wait")

        async def fake_report() -> None:
            """Record the export; optionally fail it."""
            events.append(("export",))
            if report_error is not None:
                raise report_error

        async def fake_announce(api_ids: set[str]) -> None:
            """Record the handshake target; optionally fail it."""
            events.append(("benchmark_complete", frozenset(api_ids)))
            if announce_error is not None:
                raise announce_error

        monkeypatch.setattr(sc_module.asyncio, "sleep", fake_sleep)
        # _stop_system_controller ends in os._exit(); mute it so the test process survives.
        monkeypatch.setattr(sc_module.os, "_exit", lambda code: None)

        controller.publish = AsyncMock()
        controller.ui = AsyncMock()
        controller.ui.stop.side_effect = fake_ui_stop
        controller.ui.wait_for_tasks.side_effect = fake_ui_wait
        controller.comms = AsyncMock()
        controller.proxy_manager = AsyncMock()
        controller._broadcast_control_command = fake_broadcast
        controller.service_manager.shutdown_all_services.side_effect = fake_shutdown
        controller._report_post_shutdown_results_and_errors = fake_report
        controller._announce_benchmark_complete = fake_announce

        await controller._stop_system_controller()
        return events

    @staticmethod
    def _index(events: list[tuple], event: tuple) -> int:
        return events.index(event)

    def _api_shutdown(self) -> tuple:
        return ("broadcast", CommandType.SHUTDOWN, frozenset({self.API_ID}))

    def _api_announced(self) -> tuple:
        return ("benchmark_complete", frozenset({self.API_ID}))

    @pytest.mark.asyncio
    async def test_api_disabled_waits_only_for_delivery(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        system_controller._api_enabled = False
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        events = await self._drive_stop(system_controller, monkeypatch)

        assert [e[1] for e in events if e[0] == "sleep"] == [0.5, 0.1]
        assert [e for e in events if e[0] == "shutdown_all"] == [
            ("shutdown_all", (ServiceType.API,))
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("grace", "expected_hold"),
        [
            param(7.0, 7.0, id="grace-above-zero"),
            param(0.1, 0.5, id="grace-below-delivery-floor"),
            param(0.0, 0.5, id="grace-zero"),
        ],
    )  # fmt: skip
    async def test_api_is_retired_and_held_only_after_results_are_published(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        grace: float,
        expected_hold: float,
    ) -> None:
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", grace)

        events = await self._drive_stop(system_controller, monkeypatch)

        assert events[0] == (
            "broadcast",
            CommandType.SHUTDOWN,
            frozenset({self.WORKER_ID}),
        )
        assert events[1:3] == [("sleep", 0.5), ("shutdown_all", (ServiceType.API,))]
        assert events[-3:] == [
            self._api_shutdown(),
            ("sleep", expected_hold),
            ("shutdown_all", ()),
        ]
        assert (
            self._index(events, ("export",))
            < self._index(events, self._api_announced())
            < self._index(events, self._api_shutdown())
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "report_error",
        [
            param(RuntimeError("exporter blew up"), id="unexpected-error"),
            param(OSError("disk full"), id="os-error"),
            param(
                UnicodeEncodeError("charmap", "->", 1, 2, "undefined"),
                id="console-encoding-error",
            ),
        ],
    )  # fmt: skip
    async def test_failed_export_still_announces_then_holds_the_listener(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        report_error: BaseException,
    ) -> None:
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        events = await self._drive_stop(
            system_controller, monkeypatch, report_error=report_error
        )

        assert events[-4:] == [
            self._api_announced(),
            self._api_shutdown(),
            ("sleep", 7.0),
            ("shutdown_all", ()),
        ]
        system_controller.comms.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancelled_reporting_still_retires_the_api_without_holding(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Cancellation must not strand the API process it kept alive for export."""
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        with pytest.raises(asyncio.CancelledError):
            await self._drive_stop(
                system_controller,
                monkeypatch,
                report_error=asyncio.CancelledError(),
            )

        assert self.events[-3:] == [
            ("export",),
            self._api_shutdown(),
            ("shutdown_all", ()),
        ]
        assert not any(e[0] == "benchmark_complete" for e in self.events)
        system_controller.comms.stop.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cancelled_handshake_still_retires_the_api_without_holding(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The failure-shutdown deadline can land while the controller awaits the API's ack."""
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        with pytest.raises(asyncio.CancelledError):
            await self._drive_stop(
                system_controller,
                monkeypatch,
                announce_error=asyncio.CancelledError(),
            )

        assert self.events[-3:] == [
            self._api_announced(),
            self._api_shutdown(),
            ("shutdown_all", ()),
        ]
        assert ("sleep", 7.0) not in self.events
        system_controller.comms.stop.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cancelled_grace_hold_still_reaps_the_api(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A cancel mid-hold must not skip the final shutdown_all_services."""
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        with pytest.raises(asyncio.CancelledError):
            await self._drive_stop(system_controller, monkeypatch, cancel_on_sleep=7.0)

        hold = self._index(self.events, ("sleep", 7.0))
        assert self.events[hold - 1] == self._api_shutdown()
        assert self.events[hold + 1 :] == [self._api_shutdown(), ("shutdown_all", ())]
        system_controller.comms.stop.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("cancel_at", "last_step"),
        [
            param("shutdown_all", ("shutdown_all", (ServiceType.API,)), id="first-shutdown"),
            param("ui_stop", ("ui_stop",), id="ui-stop"),
            param("ui_wait", ("ui_wait",), id="ui-wait"),
        ],
    )  # fmt: skip
    async def test_cancel_before_reporting_still_retires_the_api_without_holding(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        cancel_at: str,
        last_step: tuple,
    ) -> None:
        """The API is kept alive past the first shutdown, so every later cancel
        point (a wedged ui.stop() included) must retire it."""
        system_controller._api_enabled = True
        self._register_api_service(system_controller)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        with pytest.raises(asyncio.CancelledError):
            await self._drive_stop(system_controller, monkeypatch, cancel_at=cancel_at)

        assert self.events[-3:] == [
            last_step,
            self._api_shutdown(),
            ("shutdown_all", ()),
        ]
        assert ("export",) not in self.events
        assert ("sleep", 7.0) not in self.events
        system_controller.comms.stop.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state",
        [
            param(LifecycleState.FAILED, id="api-failed"),
            param(LifecycleState.STOPPED, id="api-stopped"),
        ],
    )  # fmt: skip
    async def test_dead_api_is_retired_without_the_grace_hold(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        state: LifecycleState,
    ) -> None:
        system_controller._api_enabled = True
        self._register_api_service(system_controller, state)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        events = await self._drive_stop(system_controller, monkeypatch)

        assert events[-2:] == [("sleep", 0.5), ("shutdown_all", ())]

    @pytest.mark.asyncio
    async def test_api_that_never_registered_is_still_reaped(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """API startup failure: no SHUTDOWN target, but its process is still joined."""
        system_controller._api_enabled = True
        system_controller.service_manager.service_map = {}
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        events = await self._drive_stop(system_controller, monkeypatch)

        assert events[-3:] == [
            ("broadcast", CommandType.SHUTDOWN, frozenset()),
            ("sleep", 0.5),
            ("shutdown_all", ()),
        ]

    @staticmethod
    def _set_api_process_liveness(controller: SystemController, alive: bool) -> None:
        """Populate multi_process_info with an API process record reporting `alive`."""

        proc = MagicMock()
        proc.is_alive.return_value = alive
        rec = MagicMock()
        rec.service_type = ServiceType.API
        rec.process = proc
        controller.service_manager.multi_process_info = [rec]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("alive", "expected_hold"),
        [
            param(True, 7.0, id="process-alive"),
            param(False, 0.5, id="process-dead-despite-running-state"),
        ],
    )  # fmt: skip
    async def test_hold_follows_api_process_liveness(
        self,
        system_controller: SystemController,
        monkeypatch: pytest.MonkeyPatch,
        alive: bool,
        expected_hold: float,
    ) -> None:
        """service_map stays frozen at RUNNING after the API exits.

        BaseComponentService._on_state_change suppresses StatusUpdate sends
        once stop_requested is set, so process.is_alive() is the authoritative
        signal on the multiprocess backend.
        """
        system_controller._api_enabled = True
        self._register_api_service(system_controller, LifecycleState.RUNNING)
        self._set_api_process_liveness(system_controller, alive=alive)
        monkeypatch.setattr(Environment.API_SERVER, "POST_COMPLETE_GRACE", 7.0)

        events = await self._drive_stop(system_controller, monkeypatch)

        assert events[-2:] == [("sleep", expected_hold), ("shutdown_all", ())]


class TestFailureShutdownTimeoutStaysFinite:
    """The controller widens the failure-path bound; it must not remove it."""

    def test_timeout_is_finite_and_wider_than_the_global_default(
        self, system_controller: SystemController
    ) -> None:
        """``None`` here reinstates the hang the bound exists to prevent.

        ``_stop_system_controller`` *is* the exit path: it exports artifacts,
        broadcasts shutdown, reaps every child, and only then calls
        ``os._exit()``. Every await before that is unbounded, starting with
        ``ui.stop()``. With no wait_for around ``stop()``, one wedged await
        means the controller never reaches ``_set_state(FAILED)`` nor the
        ``os._exit()`` -- a zombie holding its container open indefinitely.

        The bound must still be generous enough that a large export never
        trips it, which is the reason the global per-service default is
        overridden at all.
        """
        timeout = system_controller.failure_shutdown_timeout

        assert timeout is not None, "an unbounded failure teardown is a zombie"
        assert timeout == Environment.SERVICE.CONTROLLER_FAILURE_SHUTDOWN_TIMEOUT
        assert timeout > Environment.SERVICE.FAILURE_SHUTDOWN_TIMEOUT, (
            "the override exists to widen the global bound, not to match it"
        )
