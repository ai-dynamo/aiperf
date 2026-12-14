# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from aiperf.common.control_structs import Command
from aiperf.common.enums import CommandType
from aiperf.common.environment import Environment
from aiperf.common.messages import (
    TelemetryRecordsMessage,
    TelemetryStatusMessage,
)
from aiperf.common.models import ErrorDetails
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.gpu_telemetry.constants import (
    AMDSMI_SOURCE_IDENTIFIER,
    PYNVML_SOURCE_IDENTIFIER,
)
from aiperf.gpu_telemetry.dcgm_collector import DCGMTelemetryCollector
from aiperf.gpu_telemetry.manager import GPUTelemetryManager
from aiperf.plugin.enums import GPUTelemetryCollectorType
from tests.harness import mock_plugin
from tests.unit.conftest import make_run_from_cli


def _create_cfg(
    gpu_telemetry: list[str] | None = None,
    no_gpu_telemetry: bool = False,
) -> CLIConfig:
    """Helper to create real CLIConfig with GPU telemetry settings."""
    kwargs: dict = {
        "urls": ["http://localhost:8000"],
        "model_names": ["test-model"],
    }
    if gpu_telemetry is not None:
        kwargs["gpu_telemetry"] = gpu_telemetry
    if no_gpu_telemetry:
        kwargs["no_gpu_telemetry"] = no_gpu_telemetry
    return CLIConfig(**kwargs)


class TestTelemetryManagerInitialization:
    """Test TelemetryManager initialization and configuration."""

    def _create_manager_with_mocked_base(self, cli_config: CLIConfig):
        """Helper to create TelemetryManager with mocked BaseComponentService."""
        run = make_run_from_cli(cli_config)

        with patch(
            "aiperf.common.base_component_service.BaseComponentService.__init__",
            return_value=None,
        ):
            # Create manager and manually set up comms
            manager = object.__new__(GPUTelemetryManager)
            manager.comms = MagicMock()
            manager.comms.create_push_client = MagicMock(return_value=MagicMock())
            manager.run = run

            # Call actual __init__ to run real initialization logic
            GPUTelemetryManager.__init__(
                manager,
                run=run,
            )

        return manager

    def test_initialization_default_endpoint(self):
        """Test initialization with no user-provided endpoints uses defaults."""
        cli_config = _create_cfg()

        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._dcgm_endpoints == list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)

    def test_initialization_custom_endpoints(self):
        """Test initialization with custom user-provided endpoints."""
        custom_endpoint = "http://gpu-node-01:9401/metrics"
        cli_config = _create_cfg(gpu_telemetry=[custom_endpoint])

        manager = self._create_manager_with_mocked_base(cli_config)

        # Should have both defaults + custom endpoint
        for default_endpoint in Environment.GPU.DEFAULT_DCGM_ENDPOINTS:
            assert default_endpoint in manager._dcgm_endpoints
        assert custom_endpoint in manager._dcgm_endpoints
        assert len(manager._dcgm_endpoints) == 3

    def test_initialization_filters_invalid_urls(self):
        """Test initialization with only valid URLs (invalid ones filtered by cli_config validator)."""
        valid_urls = [
            "http://valid:9401/metrics",
            "http://another-valid:9401/metrics",
        ]
        cli_config = _create_cfg(gpu_telemetry=valid_urls)

        manager = self._create_manager_with_mocked_base(cli_config)

        # Should have 2 defaults + 2 valid URLs
        assert len(manager._dcgm_endpoints) == 4
        for default_endpoint in Environment.GPU.DEFAULT_DCGM_ENDPOINTS:
            assert default_endpoint in manager._dcgm_endpoints
        assert "http://valid:9401/metrics" in manager._dcgm_endpoints
        assert "http://another-valid:9401/metrics" in manager._dcgm_endpoints

    def test_initialization_deduplicates_endpoints(self):
        """Test initialization removes duplicate endpoints while preserving order."""
        urls_with_duplicates = [
            "http://node1:9401/metrics",
            "http://node2:9401/metrics",
            "http://node1:9401/metrics",  # Duplicate
        ]
        cli_config = _create_cfg(gpu_telemetry=urls_with_duplicates)

        manager = self._create_manager_with_mocked_base(cli_config)

        # Should have 2 defaults + 2 unique user endpoints (duplicate removed)
        assert len(manager._dcgm_endpoints) == 4
        assert manager._dcgm_endpoints[0] == Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0]
        assert manager._dcgm_endpoints[1] == Environment.GPU.DEFAULT_DCGM_ENDPOINTS[1]
        assert manager._dcgm_endpoints[2] == "http://node1:9401/metrics"
        assert manager._dcgm_endpoints[3] == "http://node2:9401/metrics"

    def test_user_provides_default_endpoint(self):
        """Test that explicitly providing a default endpoint doesn't duplicate it."""
        urls = [
            "http://localhost:9400/metrics",  # This is a default
            "http://node1:9401/metrics",
            "http://localhost:9401/metrics",  # This is also a default
        ]
        cli_config = _create_cfg(gpu_telemetry=urls)

        manager = self._create_manager_with_mocked_base(cli_config)

        # Should have 2 defaults + 1 unique user endpoint (defaults not duplicated)
        assert len(manager._dcgm_endpoints) == 3
        assert manager._dcgm_endpoints[0] == Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0]
        assert manager._dcgm_endpoints[1] == Environment.GPU.DEFAULT_DCGM_ENDPOINTS[1]
        assert manager._dcgm_endpoints[2] == "http://node1:9401/metrics"
        # Verify user_provided_endpoints excludes the defaults
        assert len(manager._user_provided_endpoints) == 1
        assert "http://node1:9401/metrics" in manager._user_provided_endpoints
        assert "http://localhost:9400/metrics" not in manager._user_provided_endpoints
        assert "http://localhost:9401/metrics" not in manager._user_provided_endpoints


class TestUrlNormalization:
    """Test _normalize_dcgm_url static method."""

    def test_normalize_adds_metrics_suffix(self):
        """Test normalization adds /metrics suffix when missing."""
        url = "http://localhost:9401"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://localhost:9401/metrics"

    def test_normalize_preserves_metrics_suffix(self):
        """Test normalization preserves existing /metrics suffix."""
        url = "http://localhost:9401/metrics"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://localhost:9401/metrics"

    def test_normalize_removes_trailing_slash(self):
        """Test normalization removes trailing slash."""
        url = "http://localhost:9401/"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://localhost:9401/metrics"

    def test_normalize_trailing_slash_with_metrics(self):
        """Test normalization handles trailing slash after /metrics."""
        url = "http://localhost:9401/metrics/"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://localhost:9401/metrics"

    def test_normalize_complex_path(self):
        """Test normalization with complex URL paths."""
        url = "http://node1:9401/dcgm"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://node1:9401/dcgm/metrics"


class TestCallbackFunctions:
    """Test callback functions for receiving telemetry data."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance for testing."""
        # Create minimal manager instance without full initialization
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = []
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._records_push_lock = asyncio.Lock()
        manager._telemetry_records_closed = False
        manager._completion_marker_sent = False
        manager._telemetry_sequence = 0
        manager.debug = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_on_telemetry_records_valid(self, sample_telemetry_records):
        """Test _on_telemetry_records with valid records."""
        manager = self._create_test_manager()
        manager._collector_id_to_url["test_collector"] = "http://localhost:9400/metrics"

        # Mock the push client
        mock_push_client = AsyncMock()
        manager.records_push_client = mock_push_client

        # Call the callback
        await manager._on_telemetry_records(sample_telemetry_records, "test_collector")

        # Verify push was called with correct message
        mock_push_client.push.assert_called_once()
        call_args = mock_push_client.push.call_args[0][0]
        assert isinstance(call_args, TelemetryRecordsMessage)
        assert call_args.service_id == "test_manager"
        assert call_args.collector_id == "test_collector"
        assert call_args.telemetry_source_url == "http://localhost:9400/metrics"
        assert call_args.records == sample_telemetry_records
        assert call_args.error is None
        assert call_args.sequence == 1

    @pytest.mark.asyncio
    async def test_on_telemetry_records_empty(self):
        """Test _on_telemetry_records with empty records list skips sending."""
        manager = self._create_test_manager()

        # Mock the push client
        mock_push_client = AsyncMock()
        manager.records_push_client = mock_push_client

        # Call with empty records
        await manager._on_telemetry_records([], "test_collector")

        # Verify push was NOT called
        mock_push_client.push.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_telemetry_records_exception_handling(
        self, sample_telemetry_records
    ):
        """Test _on_telemetry_records handles exceptions gracefully."""
        manager = self._create_test_manager()

        # Mock the push client to raise exception
        mock_push_client = AsyncMock()
        mock_push_client.push.side_effect = Exception("Network error")
        manager.records_push_client = mock_push_client
        manager.error = MagicMock()  # Mock error logging

        # Should not raise exception
        await manager._on_telemetry_records(sample_telemetry_records, "test_collector")

        # Verify error was logged
        manager.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_telemetry_error(self):
        """Test _on_telemetry_error callback."""
        manager = self._create_test_manager()
        manager._collector_id_to_url["test_collector"] = "http://localhost:9400/metrics"

        # Mock the push client
        mock_push_client = AsyncMock()
        manager.records_push_client = mock_push_client

        error_details = ErrorDetails(message="Collection failed")

        # Call the error callback
        await manager._on_telemetry_error(error_details, "test_collector")

        # Verify push was called with error message
        mock_push_client.push.assert_called_once()
        call_args = mock_push_client.push.call_args[0][0]
        assert isinstance(call_args, TelemetryRecordsMessage)
        assert call_args.service_id == "test_manager"
        assert call_args.collector_id == "test_collector"
        assert call_args.telemetry_source_url == "http://localhost:9400/metrics"
        assert call_args.records == []
        assert call_args.error == error_details
        assert call_args.sequence == 1

    @pytest.mark.asyncio
    async def test_completion_marker_follows_accepted_records_and_closes_admission(
        self, sample_telemetry_records
    ) -> None:
        manager = self._create_test_manager()
        manager.records_push_client = AsyncMock()

        await manager._on_telemetry_records(sample_telemetry_records, "collector")
        await manager._on_telemetry_error(
            ErrorDetails(message="collector warning"), "collector"
        )
        await manager._send_collection_complete_marker()
        await manager._on_telemetry_records(sample_telemetry_records, "collector")
        await manager._send_collection_complete_marker()

        messages = [
            call.args[0] for call in manager.records_push_client.push.await_args_list
        ]
        assert [message.sequence for message in messages] == [1, 2, 2]
        assert [message.collection_complete for message in messages] == [
            False,
            False,
            True,
        ]

    @pytest.mark.asyncio
    async def test_completion_marker_waits_for_inflight_record_push(
        self, sample_telemetry_records
    ) -> None:
        manager = self._create_test_manager()
        record_push_started = asyncio.Event()
        release_record_push = asyncio.Event()
        pushed_messages: list[TelemetryRecordsMessage] = []

        async def push(message: TelemetryRecordsMessage) -> None:
            pushed_messages.append(message)
            if not message.collection_complete:
                record_push_started.set()
                await release_record_push.wait()

        manager.records_push_client = MagicMock(push=AsyncMock(side_effect=push))

        record_task = asyncio.create_task(
            manager._on_telemetry_records(sample_telemetry_records, "collector")
        )
        await record_push_started.wait()
        marker_task = asyncio.create_task(manager._send_collection_complete_marker())
        await asyncio.sleep(0)

        assert len(pushed_messages) == 1
        release_record_push.set()
        await asyncio.gather(record_task, marker_task)
        assert [message.collection_complete for message in pushed_messages] == [
            False,
            True,
        ]

    @pytest.mark.asyncio
    async def test_completion_marker_push_failure_leaves_admission_open(
        self, sample_telemetry_records
    ) -> None:
        """A failed completion-marker push must not latch admission closed.

        Otherwise later records/errors would be silently dropped by the
        ``_telemetry_records_closed`` guard even though the completion
        marker itself was never delivered.
        """
        manager = self._create_test_manager()
        manager.warning = MagicMock()
        mock_push_client = AsyncMock()
        mock_push_client.push.side_effect = Exception("Push failed")
        manager.records_push_client = mock_push_client

        await manager._send_collection_complete_marker()

        assert manager._telemetry_records_closed is False
        assert manager._completion_marker_sent is False
        manager.warning.assert_called_once()

        # A subsequent record must still be accepted, not silently dropped.
        mock_push_client.push.side_effect = None
        mock_push_client.push.reset_mock()
        await manager._on_telemetry_records(sample_telemetry_records, "collector")
        mock_push_client.push.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_telemetry_error_exception_handling(self):
        """Test _on_telemetry_error handles exceptions during message sending."""
        manager = self._create_test_manager()

        # Mock the push client to raise exception
        mock_push_client = AsyncMock()
        mock_push_client.push.side_effect = Exception("Push failed")
        manager.records_push_client = mock_push_client
        manager.error = MagicMock()  # Mock error logging

        error_details = ErrorDetails(message="Collection failed")

        # Should not raise exception
        await manager._on_telemetry_error(error_details, "test_collector")

        # Verify error was logged
        manager.error.assert_called_once()


class TestStatusMessaging:
    """Test status message sending functionality."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance for testing."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = []
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager.tasks = set()
        return manager

    @pytest.mark.asyncio
    async def test_send_telemetry_status_enabled(self):
        """Test _send_telemetry_status with enabled status."""
        manager = self._create_test_manager()

        # Mock publish method
        manager.publish = AsyncMock()

        endpoints_tested = ["http://node1:9401/metrics", "http://node2:9401/metrics"]
        endpoints_reachable = ["http://node1:9401/metrics"]

        await manager._send_telemetry_status(
            enabled=True,
            endpoints_configured=endpoints_tested,
            endpoints_reachable=endpoints_reachable,
        )

        # Verify publish was called
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is True
        assert call_args.reason is None
        assert call_args.endpoints_configured == endpoints_tested
        assert call_args.endpoints_reachable == endpoints_reachable

    @pytest.mark.asyncio
    async def test_send_telemetry_status_disabled_with_reason(self):
        """Test _send_telemetry_status with disabled status and reason."""
        manager = self._create_test_manager()

        # Mock publish method
        manager.publish = AsyncMock()

        reason = "no telemetry sources reachable"
        endpoints_tested = ["http://node1:9401/metrics"]

        await manager._send_telemetry_status(
            enabled=False,
            reason=reason,
            endpoints_configured=endpoints_tested,
            endpoints_reachable=[],
        )

        # Verify publish was called with disabled status
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is False
        assert call_args.reason == reason
        assert call_args.endpoints_reachable == []

    @pytest.mark.asyncio
    async def test_send_telemetry_status_exception_handling(self):
        """Test _send_telemetry_status handles exceptions during publish."""
        manager = self._create_test_manager()

        # Mock publish to raise exception
        manager.publish = AsyncMock(side_effect=Exception("Publish failed"))
        manager.error = MagicMock()  # Mock error logging

        # Should not raise exception
        await manager._send_telemetry_status(
            enabled=True, endpoints_configured=[], endpoints_reachable=[]
        )

        # Verify error was logged
        manager.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_sends_status_when_all_collectors_fail(self):
        """Test that status is sent and shutdown scheduled when all collectors fail to start."""

        # Side effect to close coroutines and prevent unawaited coroutine warnings
        def close_coroutine(coro):
            coro.close()
            return MagicMock()

        with patch(
            "asyncio.create_task", side_effect=close_coroutine
        ) as mock_create_task:
            manager = self._create_test_manager()
            manager.publish = AsyncMock()
            manager.warning = MagicMock()
            manager.error = MagicMock()  # Mock error logging

            # Add a mock collector that will fail to start
            mock_collector = AsyncMock(spec=DCGMTelemetryCollector)
            mock_collector.start.side_effect = Exception("Failed to start")
            manager._collectors["http://localhost:9400/metrics"] = mock_collector

            start_msg = Command(cid="c-1", cmd=CommandType.PROFILE_START)
            await manager._on_start_profiling(start_msg)

            # Should have published disabled status
            assert manager.publish.call_count == 1

            # Verify disabled status was published
            second_call = manager.publish.call_args_list[0][0][0]
            assert isinstance(second_call, TelemetryStatusMessage)
            assert second_call.enabled is False
            assert second_call.reason == "all collectors failed to start"

            # Verify shutdown was scheduled
            mock_create_task.assert_called_once()
            assert hasattr(manager, "_shutdown_task")


class TestCollectorManagement:
    """Test collector lifecycle management."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance for testing."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = []
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        return manager

    @pytest.mark.asyncio
    async def test_stop_all_collectors_success(self):
        """Test _stop_all_collectors successfully stops all collectors."""
        manager = self._create_test_manager()

        # Create mock collectors
        mock_collector1 = AsyncMock(spec=DCGMTelemetryCollector)
        mock_collector2 = AsyncMock(spec=DCGMTelemetryCollector)

        manager._collectors = {
            "http://node1:9401/metrics": mock_collector1,
            "http://node2:9401/metrics": mock_collector2,
        }

        await manager._stop_all_collectors()

        # Verify both collectors were stopped
        mock_collector1.stop.assert_called_once()
        mock_collector2.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_all_collectors_empty(self):
        """Test _stop_all_collectors with no collectors does nothing."""
        manager = self._create_test_manager()
        manager._collectors = {}

        # Should not raise exception
        await manager._stop_all_collectors()

    @pytest.mark.asyncio
    async def test_stop_all_collectors_handles_failures(self):
        """Test _stop_all_collectors continues despite individual collector failures."""
        manager = self._create_test_manager()

        # Create mock collectors - one fails, one succeeds
        mock_collector1 = AsyncMock(spec=DCGMTelemetryCollector)
        mock_collector1.stop.side_effect = Exception("Stop failed")
        mock_collector2 = AsyncMock(spec=DCGMTelemetryCollector)

        manager._collectors = {
            "http://node1:9401/metrics": mock_collector1,
            "http://node2:9401/metrics": mock_collector2,
        }
        manager.error = MagicMock()  # Mock error logging

        # Should not raise exception
        await manager._stop_all_collectors()

        # Verify both stop methods were called
        mock_collector1.stop.assert_called_once()
        mock_collector2.stop.assert_called_once()

        # Verify error was logged for the failed collector
        manager.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_delayed_shutdown(self):
        """Test _delayed_shutdown waits before calling stop."""
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            manager = self._create_test_manager()
            manager.stop = AsyncMock()
            manager._send_collection_complete_marker = AsyncMock()

            await manager._delayed_shutdown()

            # Verify sleep was called with 5 seconds
            mock_sleep.assert_called_once_with(5.0)

            # Verify stop was called
            manager.stop.assert_called_once()
            manager._send_collection_complete_marker.assert_awaited_once()


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def _create_manager_with_mocked_base(self, cli_config: CLIConfig):
        """Helper to create TelemetryManager with mocked BaseComponentService."""
        run = make_run_from_cli(cli_config)

        with patch(
            "aiperf.common.base_component_service.BaseComponentService.__init__",
            return_value=None,
        ):
            # Create manager and manually set up comms
            manager = object.__new__(GPUTelemetryManager)
            manager.comms = MagicMock()
            manager.comms.create_push_client = MagicMock(return_value=MagicMock())
            manager.run = run

            # Call actual __init__ to run real initialization logic
            GPUTelemetryManager.__init__(
                manager,
                run=run,
            )

        return manager

    def test_invalid_endpoints_filtered_during_init(self):
        """Test that only valid URLs reach telemetry_manager (invalid ones filtered by cli_config validator)."""
        cli_config = _create_cfg(gpu_telemetry=["http://valid:9401/metrics"])

        manager = self._create_manager_with_mocked_base(cli_config)

        # Only 2 defaults + valid endpoint should remain
        assert len(manager._dcgm_endpoints) == 3
        for default_endpoint in Environment.GPU.DEFAULT_DCGM_ENDPOINTS:
            assert default_endpoint in manager._dcgm_endpoints
        assert "http://valid:9401/metrics" in manager._dcgm_endpoints

    def test_normalize_url_preserves_valid_structure(self):
        """Test URL normalization only works with properly structured URLs."""
        # normalize_dcgm_url is a simple string operation that assumes valid input
        # Invalid inputs are filtered before normalization in __init__
        url = "http://localhost:9401"
        normalized = GPUTelemetryManager._normalize_dcgm_url(url)
        assert normalized == "http://localhost:9401/metrics"


class TestBothDefaultEndpoints:
    """Test that both default endpoints (9400 and 9401) are tried."""

    def _create_manager_with_mocked_base(self, cli_config: CLIConfig):
        """Helper to create TelemetryManager with mocked BaseComponentService."""
        run = make_run_from_cli(cli_config)

        with patch(
            "aiperf.common.base_component_service.BaseComponentService.__init__",
            return_value=None,
        ):
            manager = object.__new__(GPUTelemetryManager)
            manager.comms = MagicMock()
            manager.comms.create_push_client = MagicMock(return_value=MagicMock())
            manager.run = run

            GPUTelemetryManager.__init__(
                manager,
                run=run,
            )

        return manager

    def test_both_defaults_included_when_no_cli_config(self):
        """Test that both default endpoints (9400 and 9401) are included with no user config."""
        cli_config = _create_cfg()

        manager = self._create_manager_with_mocked_base(cli_config)

        assert len(Environment.GPU.DEFAULT_DCGM_ENDPOINTS) == 2
        assert "http://localhost:9400/metrics" in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
        assert "http://localhost:9401/metrics" in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
        assert manager._dcgm_endpoints == list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)

    def test_user_explicitly_configured_telemetry_flag(self):
        """Test that _user_explicitly_configured_telemetry flag is set correctly."""
        # Test with None (not configured)
        cli_config = _create_cfg()
        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._user_explicitly_configured_telemetry is False

        # Test with custom URL (configured)
        cli_config = _create_cfg(gpu_telemetry=["http://custom:9401/metrics"])
        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._user_explicitly_configured_telemetry is True

        # v2 collapses (gpu_telemetry=None) and (gpu_telemetry=[]) into the
        # same shape (urls=[]), so an explicit empty list is no longer
        # distinguishable from the default. The flag follows the v2
        # observable state (urls non-empty / metrics_file set).
        cli_config = _create_cfg(gpu_telemetry=[])
        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._user_explicitly_configured_telemetry is False

    def test_telemetry_disabled_flag(self):
        """Test that _telemetry_disabled flag is set correctly."""
        # Test with default (not disabled)
        cli_config = _create_cfg()
        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._telemetry_disabled is False

        # Test with disabled
        cli_config = _create_cfg(no_gpu_telemetry=True)
        manager = self._create_manager_with_mocked_base(cli_config)
        assert manager._telemetry_disabled is True
        assert manager._user_explicitly_configured_telemetry is False


class TestProfileConfigure:
    """Test profile configure command doesn't shutdown prematurely."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance for testing."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._collector_type = GPUTelemetryCollectorType.DCGM
        manager.error = MagicMock()
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_configure_no_shutdown_when_no_endpoints_reachable(self):
        """Test that configure phase sends disabled status but doesn't shutdown."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        # Mock DCGMTelemetryCollector to return unreachable
        with patch.object(
            DCGMTelemetryCollector, "is_url_reachable", return_value=False
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent disabled status
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert "no telemetry sources reachable" in call_args.reason

        # Should NOT have collectors
        assert len(manager._collectors) == 0

        # When user didn't explicitly configure and no defaults reachable, should report nothing
        assert len(call_args.endpoints_configured) == 0
        assert len(call_args.endpoints_reachable) == 0

    @pytest.mark.asyncio
    async def test_configure_sends_enabled_status_when_endpoints_reachable(self):
        """Test that configure phase sends enabled status with reachable endpoints."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()
        manager.info = Mock()  # Mock logging method
        manager.debug = Mock()

        # Mock DCGMTelemetryCollector methods for reachability and baseline capture
        with (
            patch.object(DCGMTelemetryCollector, "is_url_reachable", return_value=True),
            patch.object(DCGMTelemetryCollector, "initialize", new_callable=AsyncMock),
            patch.object(
                DCGMTelemetryCollector,
                "collect_and_process_metrics",
                new_callable=AsyncMock,
            ),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent enabled status
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is True
        assert call_args.reason is None

        # Should have collectors
        assert len(manager._collectors) == 2

        # Should report both default endpoints as configured and reachable
        assert len(call_args.endpoints_configured) == 2
        assert len(call_args.endpoints_reachable) == 2
        for endpoint in Environment.GPU.DEFAULT_DCGM_ENDPOINTS:
            assert endpoint in call_args.endpoints_configured
            assert endpoint in call_args.endpoints_reachable


class TestProfileStart:
    """Test profile start command acknowledgment and behavior."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance for testing."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._dcgm_endpoints = list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager.records_push_client = AsyncMock()
        manager._records_push_lock = asyncio.Lock()
        manager._telemetry_records_closed = False
        manager._completion_marker_sent = False
        manager._telemetry_sequence = 0
        manager.tasks = set()
        manager.error = MagicMock()
        manager.warning = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_start_triggers_shutdown_when_no_collectors(self):
        """Test that start triggers shutdown when no collectors available."""

        def close_coroutine(coro):
            coro.close()
            return MagicMock()

        with patch(
            "asyncio.create_task", side_effect=close_coroutine
        ) as mock_create_task:
            manager = self._create_test_manager()
            manager.publish = AsyncMock()
            manager._collectors = {}  # No collectors

            start_msg = Command(cid="c-1", cmd=CommandType.PROFILE_START)
            await manager._on_start_profiling(start_msg)

            # Verify shutdown was scheduled
            mock_create_task.assert_called_once()
            assert hasattr(manager, "_shutdown_task")

    @pytest.mark.asyncio
    async def test_start_no_redundant_reachability_check_or_initialize(self):
        """Test that collectors are started without re-checking reachability or re-initializing."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        # Add mock collector
        mock_collector = AsyncMock(spec=DCGMTelemetryCollector)
        manager._collectors["http://localhost:9400/metrics"] = mock_collector

        start_msg = Command(cid="c-1", cmd=CommandType.PROFILE_START)
        await manager._on_start_profiling(start_msg)

        # Verify start() was called without re-checking reachability or re-initializing
        mock_collector.is_url_reachable.assert_not_called()
        mock_collector.initialize.assert_not_called()
        mock_collector.start.assert_called_once()


class TestSmartDefaultVisibility:
    """Test smart default endpoint visibility in status messages."""

    def _create_test_manager(self, user_requested, user_endpoints):
        """Helper to create a minimal TelemetryManager instance for testing."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = (
            list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS) + user_endpoints
        )
        manager._user_provided_endpoints = user_endpoints
        manager._user_explicitly_configured_telemetry = user_requested
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._collector_type = GPUTelemetryCollectorType.DCGM
        manager.error = MagicMock()
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_hide_unreachable_defaults_when_one_default_reachable(self):
        """Test that unreachable defaults are hidden when at least one default is reachable."""
        manager = self._create_test_manager(user_requested=False, user_endpoints=[])
        manager.publish = AsyncMock()

        # Manually simulate one reachable default by adding to collectors
        # This tests the smart visibility logic without complex mocking
        manager._collectors[Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0]] = MagicMock()

        # Call the status reporting part directly
        reachable_endpoints = list(manager._collectors.keys())
        reachable_defaults = [
            ep
            for ep in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
            if ep in reachable_endpoints
        ]

        # Test the smart visibility logic
        if reachable_defaults:
            endpoints_to_report = reachable_endpoints
        elif manager._user_explicitly_configured_telemetry:
            endpoints_to_report = manager._dcgm_endpoints
        else:
            endpoints_to_report = manager._user_provided_endpoints

        # Should only report reachable endpoint
        assert len(endpoints_to_report) == 1
        assert Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0] in endpoints_to_report
        assert Environment.GPU.DEFAULT_DCGM_ENDPOINTS[1] not in endpoints_to_report

    @pytest.mark.asyncio
    async def test_show_custom_urls_when_defaults_unreachable(self):
        """Test that custom URLs are shown even when all defaults are unreachable (Scenario 3)."""
        manager = self._create_test_manager(
            user_requested=True, user_endpoints=["http://custom:9401/metrics"]
        )
        manager.publish = AsyncMock()

        # Mock all endpoints as unreachable
        with patch.object(
            DCGMTelemetryCollector, "is_url_reachable", return_value=False
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should report custom URLs only (no reachable defaults to add)
        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert len(call_args.endpoints_configured) == 1  # Just custom URL
        assert "http://custom:9401/metrics" in call_args.endpoints_configured
        # Defaults should NOT be in the tested list since they're unreachable
        for endpoint in Environment.GPU.DEFAULT_DCGM_ENDPOINTS:
            assert endpoint not in call_args.endpoints_configured

    @pytest.mark.asyncio
    async def test_endpoint_credentials_stay_out_of_status_keys_and_logs(self):
        """The source identifier keys records, logs and status messages, all of
        which reach artifacts, so it carries the redacted URL while the
        collector keeps the real one to authenticate its scrapes."""
        secret_url = "http://ops:s3cr3t@node-a:9401/metrics"
        manager = self._create_test_manager(
            user_requested=True, user_endpoints=[secret_url]
        )
        manager.publish = AsyncMock()

        with (
            patch.object(
                DCGMTelemetryCollector,
                "is_url_reachable",
                new=AsyncMock(side_effect=lambda: True),
            ),
            patch.object(DCGMTelemetryCollector, "initialize", new=AsyncMock()),
            patch.object(
                DCGMTelemetryCollector, "collect_and_process_metrics", new=AsyncMock()
            ),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        status = manager.publish.call_args[0][0]
        assert "s3cr3t" not in status.model_dump_json()
        assert "http://<redacted>@node-a:9401/metrics" in status.endpoints_reachable
        assert not any("s3cr3t" in url for url in manager._collector_id_to_url.values())
        assert not any("s3cr3t" in cid for cid in manager._collector_id_to_url)
        logged = [
            str(call)
            for log in (manager.info, manager.debug, manager.warning, manager.error)
            for call in log.call_args_list
        ]
        assert logged and not any("s3cr3t" in line for line in logged)
        assert any(
            c.endpoint_url == secret_url for c in manager._collectors.values()
        ), "the collector itself must still scrape with the credentials"

    @pytest.mark.asyncio
    async def test_endpoints_differing_only_in_credentials_both_collect(self):
        """Redaction must not merge two collectors whose URLs differ only in
        their credentials."""
        urls = [
            "http://ops:one@node-a:9401/metrics",
            "http://ops:two@node-a:9401/metrics",
        ]
        manager = self._create_test_manager(user_requested=True, user_endpoints=urls)
        manager.publish = AsyncMock()

        with (
            patch.object(
                DCGMTelemetryCollector,
                "is_url_reachable",
                new=AsyncMock(side_effect=lambda: True),
            ),
            patch.object(DCGMTelemetryCollector, "initialize", new=AsyncMock()),
            patch.object(
                DCGMTelemetryCollector, "collect_and_process_metrics", new=AsyncMock()
            ),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        assert {c.endpoint_url for c in manager._collectors.values()} >= set(urls)
        assert len(manager._collector_id_to_url) == len(manager._collectors)

    @pytest.mark.asyncio
    async def test_start_failure_status_carries_no_credentials(self):
        """The all-collectors-failed status is sent from a different path than
        the configure status and must be redacted too."""
        secret_url = "http://ops:s3cr3t@node-a:9401/metrics"
        manager = self._create_test_manager(
            user_requested=True, user_endpoints=[secret_url]
        )
        manager.publish = AsyncMock()
        manager.execute_async = MagicMock()
        failing = MagicMock()
        failing.start = AsyncMock(side_effect=RuntimeError("boom"))
        manager._collectors = {secret_url: failing}

        await manager._on_start_profiling(
            Command(cid="c-2", cmd=CommandType.PROFILE_START)
        )

        status = manager.publish.call_args[0][0]
        assert status.enabled is False
        assert "s3cr3t" not in status.model_dump_json()
        assert "http://<redacted>@node-a:9401/metrics" in status.endpoints_configured
        assert not any("s3cr3t" in str(c) for c in manager.error.call_args_list)

    @pytest.mark.asyncio
    async def test_exception_text_naming_the_url_is_redacted(self):
        """aiohttp errors embed the request URL, so a failing scrape must not
        carry the credentials into the log or the forwarded error."""
        secret_url = "http://ops:s3cr3t@node-a:9401/metrics"
        manager = self._create_test_manager(
            user_requested=True, user_endpoints=[secret_url]
        )
        manager.publish = AsyncMock()

        with (
            patch.object(
                DCGMTelemetryCollector,
                "is_url_reachable",
                new=AsyncMock(side_effect=lambda: True),
            ),
            patch.object(DCGMTelemetryCollector, "initialize", new=AsyncMock()),
            patch.object(
                DCGMTelemetryCollector,
                "collect_and_process_metrics",
                new=AsyncMock(side_effect=RuntimeError(f"503, url={secret_url}")),
            ),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        warnings = [str(c) for c in manager.warning.call_args_list]
        assert any("503" in w for w in warnings)
        assert not any("s3cr3t" in w for w in warnings)

        manager.records_push_client = AsyncMock()
        manager._records_push_lock = asyncio.Lock()
        manager._telemetry_records_closed = False
        manager._telemetry_sequence = 0
        await manager._on_telemetry_error(
            ErrorDetails(message=f"503, url={secret_url}", cause=secret_url),
            "collector_x",
        )
        pushed = manager.records_push_client.push.call_args[0][0]
        assert "s3cr3t" not in pushed.model_dump_json()
        assert "503" in pushed.error.message

    @pytest.mark.asyncio
    async def test_show_custom_and_reachable_defaults(self):
        """Test that both custom URLs and reachable defaults are shown (Scenario 3)."""
        manager = self._create_test_manager(
            user_requested=True, user_endpoints=["http://custom:9401/metrics"]
        )
        manager.publish = AsyncMock()

        # Simulate one reachable default
        manager._collectors[Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0]] = MagicMock()

        # Get the status logic results directly
        reachable_endpoints = list(manager._collectors.keys())
        reachable_defaults = [
            ep
            for ep in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
            if ep in reachable_endpoints
        ]

        # Scenario 3 logic
        endpoints_to_report = (
            list(manager._user_provided_endpoints) + reachable_defaults
        )

        # Should have both custom URL and reachable default
        assert len(endpoints_to_report) == 2
        assert "http://custom:9401/metrics" in endpoints_to_report
        assert Environment.GPU.DEFAULT_DCGM_ENDPOINTS[0] in endpoints_to_report
        assert Environment.GPU.DEFAULT_DCGM_ENDPOINTS[1] not in endpoints_to_report

    @pytest.mark.asyncio
    async def test_hide_defaults_when_not_requested_and_all_unreachable(self):
        """Test that defaults are hidden when user didn't request telemetry and all defaults are unreachable."""
        manager = self._create_test_manager(user_requested=False, user_endpoints=[])
        manager.publish = AsyncMock()

        # Mock all endpoints as unreachable
        with patch.object(
            DCGMTelemetryCollector, "is_url_reachable", return_value=False
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should report empty list (no user endpoints, defaults hidden)
        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert (
            len(call_args.endpoints_configured) == 0
        )  # No user endpoints, defaults hidden


class TestPynvmlCollectorIntegration:
    """Test PYNVML collector integration in manager's configure phase."""

    def _create_test_manager(self):
        """Helper to create a TelemetryManager instance configured for PYNVML."""
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._collector_type = GPUTelemetryCollectorType.PYNVML
        manager.info = MagicMock()
        manager.error = MagicMock()
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_configure_pynvml_collector_success(self):
        """Test successful PYNVML collector configuration when GPUs are available."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = PYNVML_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=True)

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent enabled status
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is True
        assert call_args.reason is None
        assert PYNVML_SOURCE_IDENTIFIER in call_args.endpoints_configured
        assert PYNVML_SOURCE_IDENTIFIER in call_args.endpoints_reachable

        # Should have collector registered and baseline-scraped before profiling.
        assert PYNVML_SOURCE_IDENTIFIER in manager._collectors
        assert (
            manager._collector_id_to_url["pynvml_collector"] == PYNVML_SOURCE_IDENTIFIER
        )
        mock_collector.initialize.assert_awaited_once()
        mock_collector.collect_and_process_metrics.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_configure_pynvml_collector_no_gpus_found(self):
        """Test PYNVML collector configuration when no GPUs are available."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = PYNVML_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=False)

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent disabled status
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is False
        assert call_args.reason == "pynvml not available or no GPUs found"
        assert PYNVML_SOURCE_IDENTIFIER in call_args.endpoints_configured
        assert call_args.endpoints_reachable == []

        # Should have no collectors registered
        assert len(manager._collectors) == 0

        # Should have logged warning
        manager.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_configure_pynvml_collector_package_not_installed(self):
        """Test PYNVML collector configuration when pynvml package is not installed."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        with patch(
            "aiperf.plugin.plugins.get_class",
            side_effect=RuntimeError(
                "pynvml package not installed. Install with: pip install nvidia-ml-py"
            ),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent disabled status with RuntimeError message
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is False
        assert "pynvml package not installed" in call_args.reason
        assert call_args.endpoints_configured == []
        assert call_args.endpoints_reachable == []

        # Should have logged error
        manager.error.assert_called_once()
        assert "pynvml package not installed" in str(manager.error.call_args)

    @pytest.mark.asyncio
    async def test_configure_pynvml_collector_general_exception(self):
        """Test PYNVML collector configuration handles unexpected exceptions."""
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        with patch(
            "aiperf.plugin.plugins.get_class",
            side_effect=ValueError("Unexpected initialization error"),
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        # Should have sent disabled status with general error message
        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is False
        assert "pynvml configuration failed" in call_args.reason
        assert call_args.endpoints_configured == []
        assert call_args.endpoints_reachable == []

        # Should have logged error about failed configuration
        manager.error.assert_called_once()
        assert "Failed to configure pynvml collector" in str(manager.error.call_args)


class TestGenericLocalCollectorIntegration:
    """Test plugin-defined local collector integration in manager configuration."""

    def _create_test_manager(
        self, collector_type: GPUTelemetryCollectorType
    ) -> GPUTelemetryManager:
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._collector_type = collector_type
        manager.error = MagicMock()
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_configure_runtime_local_collector_captures_baseline(
        self,
    ) -> None:
        fake_name = "fake_baseline_gpu"
        fake_enum_member = "FAKE_BASELINE_GPU"
        source_identifier = "fake-baseline://localhost"

        class FakeBaselineCollector:
            pass

        GPUTelemetryCollectorType.register(fake_enum_member, fake_name)
        try:
            with mock_plugin(
                "gpu_telemetry_collector",
                fake_name,
                FakeBaselineCollector,
                metadata={
                    "is_local": True,
                    "import_module": "json",
                    "install_hint": "fake collector not installed",
                },
            ):
                manager = self._create_test_manager(
                    GPUTelemetryCollectorType(fake_name)
                )
                manager.publish = AsyncMock()
                manager.info = MagicMock()

                mock_collector = AsyncMock()
                mock_collector.endpoint_url = source_identifier
                mock_collector.is_url_reachable = AsyncMock(return_value=True)
                mock_collector.initialize = AsyncMock()
                mock_collector.collect_and_process_metrics = AsyncMock()

                MockCollectorClass = MagicMock(return_value=mock_collector)
                with patch(
                    "aiperf.plugin.plugins.get_class",
                    return_value=MockCollectorClass,
                ):
                    await manager._profile_configure_command(
                        Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
                    )

                mock_collector.initialize.assert_awaited_once()
                mock_collector.collect_and_process_metrics.assert_awaited_once()
        finally:
            GPUTelemetryCollectorType.deregister(fake_enum_member)

    @pytest.mark.asyncio
    async def test_configure_runtime_local_collector_from_plugin_metadata(self) -> None:
        fake_name = "fake_local_gpu"
        fake_enum_member = "FAKE_LOCAL_GPU"
        source_identifier = "fake-local://localhost"

        class FakeLocalCollector:
            pass

        GPUTelemetryCollectorType.register(fake_enum_member, fake_name)
        try:
            with mock_plugin(
                "gpu_telemetry_collector",
                fake_name,
                FakeLocalCollector,
                metadata={
                    "is_local": True,
                    "import_module": "json",
                    "install_hint": "fake collector not installed",
                },
            ):
                manager = self._create_test_manager(
                    GPUTelemetryCollectorType(fake_name)
                )
                manager.publish = AsyncMock()

                mock_collector = AsyncMock()
                mock_collector.endpoint_url = source_identifier
                mock_collector.is_url_reachable = AsyncMock(return_value=True)

                MockCollectorClass = MagicMock(return_value=mock_collector)
                with patch(
                    "aiperf.plugin.plugins.get_class",
                    return_value=MockCollectorClass,
                ):
                    await manager._profile_configure_command(
                        Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
                    )

                manager.publish.assert_called_once()
                call_args = manager.publish.call_args[0][0]
                assert isinstance(call_args, TelemetryStatusMessage)
                assert call_args.enabled is True
                assert source_identifier in call_args.endpoints_configured
                assert source_identifier in call_args.endpoints_reachable
                assert manager._collectors[source_identifier] == mock_collector
                assert (
                    manager._collector_id_to_url[f"{fake_name}_collector"]
                    == source_identifier
                )
        finally:
            GPUTelemetryCollectorType.deregister(fake_enum_member)


class TestAmdsmiCollectorIntegration:
    """Test AMDSMI collector integration through the generic local configure path."""

    def _create_test_manager(self):
        manager = GPUTelemetryManager.__new__(GPUTelemetryManager)
        manager.service_id = "test_manager"
        manager._collectors = {}
        manager._collector_id_to_url = {}
        manager._dcgm_endpoints = list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
        manager._user_provided_endpoints = []
        manager._user_explicitly_configured_telemetry = False
        manager._telemetry_disabled = False
        manager._collection_interval = 0.333
        manager._collector_type = GPUTelemetryCollectorType.AMDSMI
        manager.error = MagicMock()
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_success(self):
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = AMDSMI_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=True)

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is True
        assert call_args.reason is None
        assert AMDSMI_SOURCE_IDENTIFIER in call_args.endpoints_configured
        assert AMDSMI_SOURCE_IDENTIFIER in call_args.endpoints_reachable
        assert AMDSMI_SOURCE_IDENTIFIER in manager._collectors
        assert (
            manager._collector_id_to_url["amdsmi_collector"] == AMDSMI_SOURCE_IDENTIFIER
        )

        # Baseline scrape: configure must call initialize() + one
        # collect_and_process_metrics() so counter deltas
        # (amd_energy_consumption, amd_ecc_uncorrectable) are computed
        # against a pre-profile reference, not the first in-window sample.
        mock_collector.initialize.assert_awaited_once()
        mock_collector.collect_and_process_metrics.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_continues_when_baseline_scrape_fails(
        self,
    ):
        # If only the baseline scrape raises (transient sensor read error
        # after a successful init), the collector is still usable — keep
        # it enabled and just lose the reference sample. The periodic
        # collection loop still runs; counter deltas degrade to the
        # first-in-window-sample fallback for the first interval.
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = AMDSMI_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=True)
        mock_collector.initialize = AsyncMock()  # init succeeds
        mock_collector.collect_and_process_metrics = AsyncMock(
            side_effect=RuntimeError("transient sensor read error")
        )

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            await manager._profile_configure_command(configure_msg)

        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is True
        assert AMDSMI_SOURCE_IDENTIFIER in manager._collectors
        manager.warning.assert_called()

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_disables_when_init_fails(self):
        # AIPerfLifecycleMixin re-raises hook failures as
        # ``asyncio.CancelledError`` (see test_amdsmi_collector.py
        # ``test_init_failure_propagates_via_lifecycle``). The baseline path
        # must catch that — letting it propagate would cancel the entire
        # PROFILE_CONFIGURE flow rather than gracefully disabling telemetry.
        # On init failure the collector is unusable, so it must be removed
        # from ``_collectors`` and disabled status reported.
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = AMDSMI_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=True)
        mock_collector.initialize = AsyncMock(
            side_effect=asyncio.CancelledError(
                "Failed to initialize amdsmi: driver gone"
            )
        )

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            configure_msg = Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            # Must NOT propagate CancelledError out of configure.
            await manager._profile_configure_command(configure_msg)

        manager.publish.assert_called_once()
        call_args = manager.publish.call_args[0][0]
        assert isinstance(call_args, TelemetryStatusMessage)
        assert call_args.enabled is False
        assert "amdsmi://localhost initialization failed" in call_args.reason
        assert AMDSMI_SOURCE_IDENTIFIER not in manager._collectors
        assert "amdsmi_collector" not in manager._collector_id_to_url
        # collect_and_process_metrics must NOT be invoked when init failed.
        mock_collector.collect_and_process_metrics.assert_not_called()

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_no_gpus_found(self):
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        mock_collector = AsyncMock()
        mock_collector.endpoint_url = AMDSMI_SOURCE_IDENTIFIER
        mock_collector.is_url_reachable = AsyncMock(return_value=False)

        MockCollectorClass = MagicMock(return_value=mock_collector)
        with patch(
            "aiperf.plugin.plugins.get_class",
            return_value=MockCollectorClass,
        ):
            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert call_args.reason == "amdsmi not available or no GPUs found"
        assert call_args.endpoints_reachable == []
        assert len(manager._collectors) == 0
        manager.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_package_not_installed(self):
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        with patch(
            "aiperf.plugin.plugins.get_class",
            side_effect=RuntimeError(
                "amdsmi Python bindings not installed. The amdsmi package ships with ROCm"
            ),
        ):
            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert "amdsmi" in call_args.reason
        manager.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_configure_amdsmi_collector_general_exception(self):
        manager = self._create_test_manager()
        manager.publish = AsyncMock()

        with patch(
            "aiperf.plugin.plugins.get_class",
            side_effect=ValueError("Unexpected initialization error"),
        ):
            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

        call_args = manager.publish.call_args[0][0]
        assert call_args.enabled is False
        assert "amdsmi configuration failed" in call_args.reason
        manager.error.assert_called_once()
        assert "Failed to configure amdsmi collector" in str(manager.error.call_args)


def test_prometheus_query_url_is_not_suffixed_with_metrics() -> None:
    from aiperf.gpu_telemetry.manager import GPUTelemetryManager

    url = "https://vmetrics/api/v1/query?nodes=node1&interval=60"
    assert GPUTelemetryManager._normalize_dcgm_url(url) == url
    assert GPUTelemetryManager._normalize_dcgm_url("http://node1:8082") == (
        "http://node1:8082/metrics"
    )


def test_npu_collector_candidates_use_only_explicit_urls() -> None:
    cli_config = _create_cfg(gpu_telemetry=["npu", "http://node1:8082/metrics"])
    manager = TestTelemetryManagerInitialization()._create_manager_with_mocked_base(
        cli_config
    )

    assert manager._dcgm_endpoints == ["http://node1:8082/metrics"]
    candidates = manager._collector_candidates()

    assert len(candidates) == 1
    assert candidates[0].collector_type == GPUTelemetryCollectorType.NPU
    assert candidates[0].url == "http://node1:8082/metrics"
