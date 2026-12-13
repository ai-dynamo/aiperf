# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
from aiohttp import web

from aiperf.cli import app as cli_app
from aiperf.common.control_structs import Command
from aiperf.common.enums import (
    BaselineKind,
    CommandType,
    CreditPhase,
    ServerMetricsDiscoveryMode,
)
from aiperf.common.environment import Environment
from aiperf.common.messages import (
    PhaseBaselineRequestMessage,
    ServerMetricsWarmupBoundaryReadyMessage,
)
from aiperf.common.models import CreditPhaseStats, ErrorDetails
from aiperf.common.models.server_metrics_models import ServerMetricsRecord
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.credit.messages import (
    CreditPhaseCompleteMessage,
    CreditPhaseStartMessage,
)
from aiperf.plugin.enums import EndpointType, TimingMode
from aiperf.server_metrics.manager import (
    ServerMetricsManager,
    _ServerMetricsPhaseIdentity,
)
from aiperf.timing.config import CreditPhaseConfig
from tests.unit.conftest import make_run_from_cli


@pytest.fixture
def cfg_with_endpoint() -> CLIConfig:
    """Create CLIConfig with inference endpoint."""
    return CLIConfig(
        model_names=["test-model"],
        endpoint_type=EndpointType.CHAT,
        urls=["http://localhost:8000/v1/chat"],
    )


@pytest.fixture
def cfg_with_server_metrics_urls() -> CLIConfig:
    """Create CLIConfig with custom server metrics URLs."""
    return CLIConfig(
        model_names=["test-model"],
        endpoint_type=EndpointType.CHAT,
        urls=["http://localhost:8000/v1/chat"],
        server_metrics=[
            "http://custom-endpoint:9400/metrics",
            "http://another-endpoint:8081",
        ],
    )


class TestServerMetricsManagerInitialization:
    """Test ServerMetricsManager initialization and endpoint discovery."""

    def test_initialization_basic(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test basic initialization with inference endpoint."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        assert manager._collectors == {}
        # Should include inference endpoint with /metrics appended
        assert list(manager._server_metrics_endpoints) == [
            "http://localhost:8000/v1/chat/metrics"
        ]
        assert manager._collection_interval == 0.333  # SERVER_METRICS default (333ms)

    def test_endpoint_discovery_from_inference_url(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that inference endpoint port is discovered by default."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        # Should include inference port (localhost:8000) by default
        assert list(manager._server_metrics_endpoints) == [
            "http://localhost:8000/v1/chat/metrics"
        ]

    def test_custom_server_metrics_urls_added(
        self,
        cli_config: CLIConfig,
        cfg_with_server_metrics_urls: CLIConfig,
    ):
        """Test that user-specified server metrics URLs are added to endpoint list."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_server_metrics_urls),
        )

        assert (
            "http://custom-endpoint:9400/metrics" in manager._server_metrics_endpoints
        )
        assert (
            "http://another-endpoint:8081/metrics" in manager._server_metrics_endpoints
        )

    def test_custom_server_metrics_url_preserves_explicit_path(self):
        cfg = CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            urls=["http://localhost:8000/v1/chat"],
            server_metrics=["https://metrics.example/prometheus"],
        )

        manager = ServerMetricsManager(run=make_run_from_cli(cfg))

        assert "https://metrics.example/prometheus" in manager._server_metrics_endpoints
        assert (
            "https://metrics.example/prometheus/metrics"
            not in manager._server_metrics_endpoints
        )

    def test_duplicate_urls_avoided(
        self,
        cli_config: CLIConfig,
        cfg_with_server_metrics_urls: CLIConfig,
    ):
        """Test that duplicate URLs are deduplicated."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_server_metrics_urls),
        )

        endpoint_counts = {}
        for endpoint in manager._server_metrics_endpoints:
            endpoint_counts[endpoint] = endpoint_counts.get(endpoint, 0) + 1

        for count in endpoint_counts.values():
            assert count == 1


class TestProfileConfigure:
    """Test profile configuration and endpoint reachability checking."""

    @pytest.mark.asyncio
    async def test_explicit_trailing_slash_url_scrapes_with_credentials(self) -> None:
        requests: list[str] = []
        metrics_text = "# TYPE requests_total counter\nrequests_total 1\n"

        async def metrics(request: web.Request) -> web.Response:
            requests.append(request.path)
            if request.path == "/prometheus":
                raise web.HTTPMovedPermanently(location="/prometheus/")
            if request.path != "/prometheus/":
                raise web.HTTPNotFound()
            if request.headers.get("Authorization") != "Bearer metrics-secret":
                raise web.HTTPUnauthorized()
            return web.Response(text=metrics_text, content_type="text/plain")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", metrics)
        runner = web.AppRunner(app)
        await runner.setup()
        manager = None
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            assert site._server is not None
            port = site._server.sockets[0].getsockname()[1]
            base_url = f"http://127.0.0.1:{port}"
            metrics_url = f"{base_url}/prometheus/"
            _, bound, _ = cli_app.parse_args(
                [
                    "profile",
                    "--model",
                    "test-model",
                    "--url",
                    f"{base_url}/inference",
                    "--server-metrics",
                    metrics_url,
                    "--server-metrics-header",
                    "Authorization:Bearer metrics-secret",
                ],
                exit_on_error=False,
                print_error=False,
            )
            run = make_run_from_cli(bound.arguments["cli_config"])
            run.cfg.server_metrics.discovery.mode = ServerMetricsDiscoveryMode.DISABLED
            manager = ServerMetricsManager(run=run)
            with patch.object(manager, "publish", new_callable=AsyncMock):
                await manager._profile_configure_command(
                    Command(cid="c-trailing-slash", cmd=CommandType.PROFILE_CONFIGURE)
                )

            assert metrics_url in manager._collectors
            result = await manager._collectors[metrics_url]._fetch_metrics_text()
            assert result.text == metrics_text
            assert "/prometheus" not in requests
        finally:
            if manager is not None:
                for collector in manager._collectors.values():
                    await collector._cleanup_http_client()
            await runner.cleanup()

    @pytest.mark.asyncio
    async def test_configure_with_reachable_endpoints(
        self,
        cli_config: CLIConfig,
        cfg_with_server_metrics_urls: CLIConfig,
    ):
        """Test configuration when all endpoints are reachable."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_server_metrics_urls),
        )

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector"
        ) as mock_collector_class:
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable = AsyncMock(return_value=True)
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

            assert len(manager._collectors) > 0

    @pytest.mark.asyncio
    async def test_configure_passes_headers_only_to_explicit_metrics_endpoints(self):
        cfg = CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            urls=["http://inference:8000", "https://metrics.example"],
            server_metrics=["https://metrics.example/metrics/"],
            server_metrics_headers=[("Authorization", "Bearer metrics-secret")],
        )
        manager = ServerMetricsManager(run=make_run_from_cli(cfg))

        with (
            patch(
                "aiperf.server_metrics.manager.ServerMetricsDataCollector"
            ) as mock_collector_class,
            patch.object(
                manager,
                "_run_metrics_discovery",
                new=AsyncMock(
                    return_value=[
                        "https://metrics.example/metrics",
                        "http://discovered:9090/prometheus",
                    ]
                ),
            ),
        ):
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable = AsyncMock(return_value=True)
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-headers", cmd=CommandType.PROFILE_CONFIGURE)
            )

        assert [
            (call.kwargs["endpoint_url"], call.kwargs["headers"])
            for call in mock_collector_class.call_args_list
        ] == [
            ("http://inference:8000/metrics", None),
            (
                "https://metrics.example/metrics/",
                {"Authorization": "Bearer metrics-secret"},
            ),
            ("http://discovered:9090/prometheus", None),
        ]

    @pytest.mark.asyncio
    async def test_configure_with_unreachable_endpoints(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test configuration when no endpoints are reachable."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector"
        ) as mock_collector_class:
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable = AsyncMock(return_value=False)
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

            assert len(manager._collectors) == 0

    @pytest.mark.asyncio
    async def test_configure_clears_existing_collectors(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that configuration clears previous collectors."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        manager._collectors["old_collector"] = AsyncMock()

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector"
        ) as mock_collector_class:
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable = AsyncMock(return_value=True)
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

            assert "old_collector" not in manager._collectors


class TestProfileStart:
    """Test profile start functionality."""

    @pytest.mark.asyncio
    async def test_start_initializes_and_starts_collectors(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that start command starts all collectors.

        Note: Collectors are initialized during configure phase, not start phase.
        This test only verifies that start() is called.
        """
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        manager._collectors["http://localhost:8081/metrics"] = mock_collector

        await manager._on_start_profiling(
            Command(cid="c-1", cmd=CommandType.PROFILE_START)
        )

        mock_collector.start.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_triggers_delayed_shutdown_when_no_collectors(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that start triggers delayed shutdown when no collectors available.

        When no endpoints are reachable, the manager should use delayed shutdown
        to allow the command response to be sent before stopping. This prevents
        timeout errors in the SystemController.
        """

        def close_coroutine(coro):
            coro.close()
            return MagicMock()

        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._collectors = {}  # No collectors

        with patch(
            "asyncio.create_task", side_effect=close_coroutine
        ) as mock_create_task:
            await manager._on_start_profiling(
                Command(cid="c-1", cmd=CommandType.PROFILE_START)
            )

            # Verify delayed shutdown was scheduled via asyncio.create_task
            mock_create_task.assert_called_once()
            assert hasattr(manager, "_shutdown_task")

    @pytest.mark.asyncio
    async def test_start_handles_initialization_failure(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test start command handles collector initialization failures."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        mock_collector.initialize.side_effect = Exception("Initialization failed")
        manager._collectors["http://localhost:8081/metrics"] = mock_collector

        await manager._on_start_profiling(
            Command(cid="c-1", cmd=CommandType.PROFILE_START)
        )

    @pytest.mark.asyncio
    async def test_start_triggers_delayed_shutdown_when_all_collectors_fail(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that start triggers delayed shutdown when all collectors fail to start.

        When all collectors fail to start, the manager should use delayed shutdown
        to allow the command response to be sent before stopping.
        """

        def close_coroutine(coro):
            coro.close()
            return MagicMock()

        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        mock_collector.start.side_effect = Exception("Start failed")
        manager._collectors["http://localhost:8081/metrics"] = mock_collector

        with patch(
            "asyncio.create_task", side_effect=close_coroutine
        ) as mock_create_task:
            await manager._on_start_profiling(
                Command(cid="c-1", cmd=CommandType.PROFILE_START)
            )

            # Verify delayed shutdown was scheduled via asyncio.create_task
            mock_create_task.assert_called_once()
            assert hasattr(manager, "_shutdown_task")


class TestManagerCallbackFunctionality:
    """Test callback handling for records and errors."""

    @pytest.mark.asyncio
    async def test_record_callback_processes_locally(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Raw records stay local to the manager-owned processors."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        processor = AsyncMock()
        manager._processors = [processor]
        manager.publish = AsyncMock()

        test_record = ServerMetricsRecord(
            endpoint_url="http://localhost:8081/metrics",
            timestamp_ns=1_000_000_000,
            endpoint_latency_ns=5_000_000,
            metrics={},
        )

        await manager._on_server_metrics_records([test_record], "test_collector")

        processor.process_record.assert_awaited_once_with(test_record)
        manager.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_record_callback_tags_active_phase(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that server metric records are tagged with the active phase."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP,
            phase_name="cache-prime",
            phase_kind="warmup",
        )
        processor = AsyncMock()
        manager._processors = [processor]

        test_record = ServerMetricsRecord(
            endpoint_url="http://localhost:8081/metrics",
            timestamp_ns=1_000_000_000,
            endpoint_latency_ns=5_000_000,
            metrics={},
        )

        await manager._on_server_metrics_records([test_record], "test_collector")

        processed = processor.process_record.await_args.args[0]
        assert processed.benchmark_phase == CreditPhase.WARMUP
        assert processed.phase_name == "cache-prime"

    @pytest.mark.asyncio
    async def test_scoped_collect_tags_records_with_captured_phase(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.PROFILING,
            phase_name="main",
            phase_kind="profiling",
        )
        processor = AsyncMock()
        manager._processors = [processor]

        test_record = ServerMetricsRecord(
            endpoint_url="http://localhost:8081/metrics",
            timestamp_ns=1_000_000_000,
            endpoint_latency_ns=5_000_000,
            metrics={},
        )

        class _Collector:
            async def collect_and_process_metrics(self):
                await manager._on_server_metrics_records(
                    [test_record], "test_collector"
                )

        await manager._collect_and_process_metrics_for_phase(
            _Collector(),
            _ServerMetricsPhaseIdentity(
                phase=CreditPhase.WARMUP,
                phase_name="cache-prime",
                phase_kind="warmup",
            ),
        )

        processed = processor.process_record.await_args.args[0]
        assert processed.benchmark_phase == CreditPhase.WARMUP
        assert processed.phase_name == "cache-prime"
        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING

    @pytest.mark.asyncio
    async def test_collect_snapshot_tags_records_with_start_phase_after_phase_flip(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP,
            phase_name="cache-prime",
            phase_kind="warmup",
        )
        processor = AsyncMock()
        manager._processors = [processor]

        test_record = ServerMetricsRecord(
            endpoint_url="http://localhost:8081/metrics",
            timestamp_ns=1_000_000_000,
            endpoint_latency_ns=5_000_000,
            metrics={},
        )

        class _Collector:
            async def collect_and_process_metrics(self):
                manager._active_phase = _ServerMetricsPhaseIdentity(
                    phase=CreditPhase.PROFILING,
                    phase_name="main",
                    phase_kind="profiling",
                )
                await manager._on_server_metrics_records(
                    [test_record], "test_collector"
                )

        collector = _Collector()
        manager._attach_phase_scoped_collection(collector)

        await collector.collect_and_process_metrics()

        processed = processor.process_record.await_args.args[0]
        assert processed.benchmark_phase == CreditPhase.WARMUP
        assert processed.phase_name == "cache-prime"
        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING

    @pytest.mark.asyncio
    async def test_error_callback_logs_error(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that error callback logs the error."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        test_error = ErrorDetails.from_exception(ValueError("Test error"))

        await manager._on_server_metrics_error(test_error, "test_collector")

    @pytest.mark.asyncio
    async def test_record_callback_tracks_processor_failure(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """One local processor failure is counted without escaping callback."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        processor = AsyncMock()
        processor.process_record.side_effect = Exception("process failed")
        manager._processors = [processor]

        test_records = [
            ServerMetricsRecord(
                endpoint_url="http://localhost:8081/metrics",
                timestamp_ns=1_000_000_000,
                endpoint_latency_ns=5_000_000,
                metrics={},
            )
        ]

        await manager._on_server_metrics_records(test_records, "test_collector")
        assert sum(manager._error_state.error_counts.values()) == 1


class TestPhaseTransitionRace:
    """Phase-tagging transitions must be compare-and-set: message handlers run
    as independent tasks, so CREDIT_PHASE_START(PROFILING) can interleave with
    the awaited warmup-final scrapes inside _on_credit_phase_complete."""

    @pytest.mark.asyncio
    async def test_profiling_start_during_warmup_final_scrape_survives(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        scrape_started = asyncio.Event()
        release_scrape = asyncio.Event()

        async def slow_scrape():
            scrape_started.set()
            await release_scrape.wait()

        mock_collector = MagicMock()
        mock_collector.collect_and_process_metrics = AsyncMock(side_effect=slow_scrape)
        manager._collectors = {"http://localhost:8000/metrics": mock_collector}

        complete_task = asyncio.create_task(
            manager._on_credit_phase_complete(
                CreditPhaseCompleteMessage(
                    service_id="timing-manager",
                    stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
                )
            )
        )
        await scrape_started.wait()
        # Profiling starts while the warmup-final scrape is still awaited.
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.PROFILING),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        release_scrape.set()
        await complete_task

        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING

    @pytest.mark.asyncio
    async def test_warmup_complete_without_race_clears_phase(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )
        manager._collectors = {"http://localhost:8000/metrics": AsyncMock()}

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
            )
        )

        assert manager._active_phase is None

    @pytest.mark.asyncio
    async def test_profiling_start_during_start_baseline_scrape_survives(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        scrape_started = asyncio.Event()
        release_scrape = asyncio.Event()

        async def slow_scrape():
            scrape_started.set()
            await release_scrape.wait()

        mock_collector = MagicMock()
        mock_collector.collect_and_process_metrics = AsyncMock(side_effect=slow_scrape)
        manager._collectors = {"http://localhost:8000/metrics": mock_collector}

        baseline_task = asyncio.create_task(
            manager.collect_baseline(
                PhaseBaselineRequestMessage(
                    service_id="timing-manager",
                    phase_id="phase-0",
                    phase_index=0,
                    profiling_index=0,
                    phase_name="first",
                    phase_kind="profiling",
                    kind=BaselineKind.START,
                )
            )
        )
        await scrape_started.wait()
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.PROFILING),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        release_scrape.set()
        await baseline_task

        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING

    @pytest.mark.asyncio
    async def test_warmup_start_during_start_baseline_scrape_survives_kind_change(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.PROFILING,
            phase_name="profiling",
            phase_kind="profiling",
        )

        scrape_started = asyncio.Event()
        release_scrape = asyncio.Event()

        async def slow_scrape():
            scrape_started.set()
            await release_scrape.wait()

        mock_collector = MagicMock()
        mock_collector.collect_and_process_metrics = AsyncMock(side_effect=slow_scrape)
        manager._collectors = {"http://localhost:8000/metrics": mock_collector}

        baseline_task = asyncio.create_task(
            manager.collect_baseline(
                PhaseBaselineRequestMessage(
                    service_id="timing-manager",
                    phase_id="phase-1",
                    phase_index=1,
                    profiling_index=None,
                    phase_name="gap",
                    phase_kind="warmup",
                    kind=BaselineKind.START,
                )
            )
        )
        await scrape_started.wait()
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        release_scrape.set()
        await baseline_task

        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.WARMUP


class TestRealtimePublication:
    """Test realtime summaries use the active profiling window."""

    @pytest.mark.asyncio
    async def test_realtime_publication_excludes_preprofiling_samples(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = MagicMock()
        accumulator.compute_endpoint_summaries.return_value = {}
        accumulator.realtime_snapshot.return_value = {"num_running": 1.0}
        manager._accumulator = accumulator
        manager.publish = AsyncMock()
        profiling_start_ns = 10_000_000_000
        now_ns = 12_000_000_000

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.PROFILING,
                    start_ns=profiling_start_ns,
                ),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        with patch("aiperf.server_metrics.manager.time.time_ns", return_value=now_ns):
            await manager._publish_realtime_server_metrics()

        accumulator.compute_endpoint_summaries.assert_called_once_with(
            profiling_start_ns, now_ns
        )
        accumulator.realtime_snapshot.assert_called_once_with(
            start_ns=profiling_start_ns
        )
        manager.publish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_realtime_publication_uses_configured_interval(
        self,
        cfg_with_endpoint: CLIConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = MagicMock()
        manager._accumulator = accumulator
        manager._profiling_started = True
        manager._profiling_start_ns = 1
        manager._last_realtime_publish_ns = 10_000_000_000
        manager.publish = AsyncMock()
        monkeypatch.setattr(
            Environment.SERVER_METRICS,
            "REALTIME_PUBLISH_INTERVAL_SECONDS",
            2.5,
        )

        with patch(
            "aiperf.server_metrics.manager.time.time_ns",
            return_value=12_000_000_000,
        ):
            await manager._publish_realtime_server_metrics()

        accumulator.compute_endpoint_summaries.assert_not_called()
        manager.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_realtime_publication_before_profiling_remains_suppressed(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = MagicMock()
        manager._accumulator = accumulator
        manager.publish = AsyncMock()

        await manager._publish_realtime_server_metrics()

        accumulator.compute_endpoint_summaries.assert_not_called()
        accumulator.realtime_snapshot.assert_not_called()
        manager.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_realtime_publication_suppressed_during_later_warmup(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = MagicMock()
        manager._accumulator = accumulator
        manager.publish = AsyncMock()

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.PROFILING,
                    start_ns=10_000_000_000,
                ),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        profiling_identity = manager._last_profiling_phase
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.WARMUP,
                    start_ns=20_000_000_000,
                ),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        await manager._publish_realtime_server_metrics()

        assert manager._profiling_started is False
        assert manager._profiling_start_ns is None
        assert manager._last_profiling_phase == profiling_identity
        accumulator.compute_endpoint_summaries.assert_not_called()
        accumulator.realtime_snapshot.assert_not_called()
        manager.publish.assert_not_awaited()


class TestDisabledServerMetrics:
    """Test server metrics disabled scenarios."""

    @pytest.mark.asyncio
    async def test_configure_when_server_metrics_disabled(
        self,
        cli_config: CLIConfig,
    ):
        """Test configuration when server metrics are disabled via CLI flag."""
        cli_config = CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            urls=["http://localhost:8000/v1/chat"],
            no_server_metrics=True,  # Disable server metrics
        )
        manager = ServerMetricsManager(
            run=make_run_from_cli(cli_config),
        )

        manager.publish = AsyncMock()

        await manager._profile_configure_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
        )

        # Should not create any collectors
        assert len(manager._collectors) == 0
        # Should publish disabled status
        manager.publish.assert_called_once()


class TestExceptionHandling:
    """Test exception handling in various scenarios."""

    @pytest.mark.asyncio
    async def test_exception_during_reachability_check(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that exceptions during reachability check are handled."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector"
        ) as mock_collector_class:
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable.side_effect = Exception("Network error")
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

            # Should handle exception and not add collector
            assert len(manager._collectors) == 0

    @pytest.mark.asyncio
    async def test_exception_during_baseline_capture(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that exceptions during baseline capture are logged but don't fail configuration."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector"
        ) as mock_collector_class:
            mock_collector = AsyncMock()
            mock_collector.is_url_reachable = AsyncMock(return_value=True)
            mock_collector.initialize = AsyncMock()
            mock_collector.collect_and_process_metrics.side_effect = Exception(
                "Baseline failed"
            )
            mock_collector_class.return_value = mock_collector

            await manager._profile_configure_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
            )

            # Collector should still be added despite baseline failure
            assert len(manager._collectors) > 0


class TestPartialStartup:
    """Test partial collector startup scenarios."""

    @pytest.mark.asyncio
    async def test_partial_collector_startup(
        self,
        cli_config: CLIConfig,
        cfg_with_server_metrics_urls: CLIConfig,
    ):
        """Test scenario where some collectors start successfully and some fail."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_server_metrics_urls),
        )

        # Create 2 collectors: one succeeds, one fails
        mock_collector1 = AsyncMock()
        mock_collector1.start = AsyncMock()  # Succeeds

        mock_collector2 = AsyncMock()
        mock_collector2.start.side_effect = Exception("Start failed")  # Fails

        manager._collectors = {
            "endpoint1": mock_collector1,
            "endpoint2": mock_collector2,
        }

        await manager._on_start_profiling(
            Command(cid="c-1", cmd=CommandType.PROFILE_START)
        )

        # Both should be called
        mock_collector1.start.assert_called_once()
        mock_collector2.start.assert_called_once()


class TestProfileCompleteAndCancel:
    """Test profile completion and cancellation scenarios."""

    @pytest.mark.asyncio
    async def test_profile_complete_triggers_final_scrape(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that profile complete triggers final metrics scrape."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        manager._collectors = {"endpoint1": mock_collector}
        manager.publish = AsyncMock()

        await manager._handle_profile_complete_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_COMPLETE)
        )

        # Should call final scrape
        mock_collector.collect_and_process_metrics.assert_called_once()
        # Should stop collector after final scrape
        mock_collector.stop.assert_called_once()
        published = manager.publish.await_args.args[0]
        assert published.message_type == "process_server_metrics_result"
        assert manager._result_published is True

        await manager._handle_profile_complete_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_COMPLETE)
        )
        manager.publish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_profile_complete_skips_scrape_after_trailing_warmup_phase(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """A cooldown must not be reattributed to the preceding named profile."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        profiling = manager.run.cfg.phases[0].model_copy(
            update={"name": "profile-a", "kind": "profiling"}
        )
        cooldown = profiling.model_copy(update={"name": "cooldown", "kind": "warmup"})
        manager.run.cfg.phases = [profiling, cooldown]
        manager._last_profiling_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.PROFILING,
            phase_index=0,
            profiling_index=0,
            phase_name="profile-a",
            phase_kind="profiling",
        )

        collector = AsyncMock()
        manager._collectors = {"endpoint1": collector}
        manager.publish = AsyncMock()

        await manager._handle_profile_complete_command(
            Command(
                cid="c-1",
                cmd=CommandType.PROFILE_COMPLETE,
                payload=orjson.dumps({"end_ns": 1}),
            )
        )

        collector.collect_and_process_metrics.assert_not_awaited()
        collector.stop.assert_awaited_once()
        manager.publish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_profile_complete_handles_final_scrape_failure(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that profile complete handles final scrape failures gracefully."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        mock_collector.collect_and_process_metrics.side_effect = Exception(
            "Final scrape failed"
        )
        manager._collectors = {"endpoint1": mock_collector}

        await manager._handle_profile_complete_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_COMPLETE)
        )

        # Should still stop collector even if final scrape fails
        mock_collector.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_profile_complete_final_scrape_timeout_surfaces_visible_warning(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """A timed-out PROFILE_COMPLETE scrape must not be silently swallowed.

        The final scrape exists specifically to capture accurate final
        counter/histogram deltas. If it times out, the run must not complete
        "successfully" with an undercounted result and only a log line -- the
        failure must be surfaced through the same visible-warning mechanism
        (``_error_state`` -> ``error_summary`` -> console error table) used
        elsewhere in this module, so it reaches the CLI summary.
        """
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        mock_collector.collect_and_process_metrics.side_effect = TimeoutError(
            "final scrape timed out"
        )
        manager._collectors = {"endpoint1": mock_collector}
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager.publish = AsyncMock()

        await manager._handle_profile_complete_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_COMPLETE)
        )

        # The timeout must be recorded as a visible warning, not just logged.
        assert sum(manager._error_state.error_counts.values()) >= 1

        # It must also reach the exported result's error_summary, which is
        # what ConsoleErrorExporter renders into the CLI summary table.
        export_ctx = accumulator.export_results.await_args.args[0]
        assert export_ctx.error_summary
        assert any(
            "final" in entry.error_details.message.lower()
            for entry in export_ctx.error_summary
        )

    @pytest.mark.asyncio
    async def test_profile_complete_when_already_stopped(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that profile complete is idempotent when collectors already stopped."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        manager._collectors = {}  # Already stopped

        # Should not raise exception
        await manager._handle_profile_complete_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_COMPLETE)
        )

    @pytest.mark.asyncio
    async def test_profile_complete_flushes_local_jsonl_before_export(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """The final result is the barrier for manager-owned raw artifacts."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        exporter = AsyncMock()
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._stream_exporters = [exporter]
        manager._accumulator = accumulator
        manager._collectors = {}
        manager.publish = AsyncMock()

        await manager._handle_profile_complete_command(
            Command(
                cid="c-1",
                cmd=CommandType.PROFILE_COMPLETE,
                payload=orjson.dumps(
                    {
                        "start_ns": 100,
                        "end_ns": 200,
                        "warmup_start_ns": 10,
                        "warmup_end_ns": 90,
                    }
                ),
            )
        )

        exporter.finalize.assert_awaited_once_with()
        context = accumulator.export_results.await_args.args[0]
        assert context.start_ns == 100
        assert context.end_ns == 200
        assert context.warmup_start_ns == 10
        assert context.warmup_end_ns == 90
        manager.publish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_profile_cancel(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that profile cancel stops all collectors."""

        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        manager._collectors = {"endpoint1": mock_collector}
        manager.publish = AsyncMock()

        await manager._handle_profile_cancel_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
        )

        mock_collector.stop.assert_called_once()
        assert manager._result_published is True

    @pytest.mark.asyncio
    async def test_profile_cancel_uses_recorded_profiling_window(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """The cancel path must exclude warmup like the non-cancel path does.

        PROFILE_CANCEL carries no window, and a null window collapses to
        ``start_ns=0`` in the accumulator, which excludes no sample at all.
        """

        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager._collectors = {}
        manager.publish = AsyncMock()

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP, start_ns=1_000),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP, timing_mode=TimingMode.REQUEST_RATE
                ),
            )
        )
        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.WARMUP, start_ns=1_000, requests_end_ns=2_000
                ),
            )
        )
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.PROFILING, start_ns=3_000),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING, timing_mode=TimingMode.REQUEST_RATE
                ),
            )
        )

        await manager._handle_profile_cancel_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
        )

        context = accumulator.export_results.await_args.args[0]
        assert context.start_ns == 3_000
        assert context.end_ns >= 3_000
        assert context.warmup_start_ns == 1_000
        assert context.warmup_end_ns == 2_000

    @pytest.mark.asyncio
    async def test_profile_cancel_during_warmup_anchors_window_past_warmup(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """Cancelled before profiling began: the window must start after warmup."""

        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager._collectors = {}
        manager.publish = AsyncMock()

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP, start_ns=1_000),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP, timing_mode=TimingMode.REQUEST_RATE
                ),
            )
        )
        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.WARMUP, start_ns=1_000, requests_end_ns=2_000
                ),
            )
        )

        await manager._handle_profile_cancel_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
        )

        context = accumulator.export_results.await_args.args[0]
        assert context.start_ns == 2_000
        assert context.warmup_start_ns == 1_000
        assert context.warmup_end_ns == 2_000

    @pytest.mark.asyncio
    async def test_profile_cancel_after_profiling_excludes_a_later_warmup(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """A phase that starts after profiling ended must stay out of the window.

        Ending at the cancel timestamp would fold the later warmup's traffic
        into the reported profiling deltas.
        """

        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager._collectors = {}
        manager.publish = AsyncMock()

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.PROFILING, start_ns=1_000),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING, timing_mode=TimingMode.REQUEST_RATE
                ),
            )
        )
        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.PROFILING, start_ns=1_000, requests_end_ns=2_000
                ),
            )
        )
        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP, start_ns=3_000),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP, timing_mode=TimingMode.REQUEST_RATE
                ),
            )
        )

        await manager._handle_profile_cancel_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
        )

        context = accumulator.export_results.await_args.args[0]
        assert context.start_ns == 1_000
        assert context.end_ns == 2_000, "the later warmup leaked into profiling"


class TestLifecycleHooks:
    """Test lifecycle hook handlers."""

    @pytest.mark.asyncio
    async def test_on_stop_hook(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that on_stop hook stops all collectors."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        manager._collectors = {"endpoint1": mock_collector}

        await manager._server_metrics_manager_stop()

        mock_collector.stop.assert_called_once()


class TestStopAllCollectors:
    """Test stopping all collectors."""

    @pytest.mark.asyncio
    async def test_stop_all_collectors_calls_stop(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that stop_all_collectors stops each collector."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector1 = AsyncMock()
        mock_collector2 = AsyncMock()
        manager._collectors = {
            "endpoint1": mock_collector1,
            "endpoint2": mock_collector2,
        }

        await manager._stop_all_collectors()

        mock_collector1.stop.assert_called_once()
        mock_collector2.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_all_collectors_handles_failure(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that stop_all_collectors handles failures gracefully."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        mock_collector = AsyncMock()
        mock_collector.stop.side_effect = Exception("Stop failed")
        manager._collectors = {"endpoint1": mock_collector}

        await manager._stop_all_collectors()

    @pytest.mark.asyncio
    async def test_stop_all_collectors_when_no_collectors(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that stop_all_collectors handles empty collectors dict."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        manager._collectors = {}

        # Should not raise exception
        await manager._stop_all_collectors()


class TestDelayedShutdown:
    """Test delayed shutdown functionality."""

    @pytest.mark.asyncio
    async def test_delayed_shutdown(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that delayed shutdown sleeps and then stops service."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        manager.stop = AsyncMock()

        with (
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            patch("asyncio.shield", new_callable=AsyncMock) as mock_shield,
        ):
            await manager._delayed_shutdown()

            # Should sleep before stopping
            mock_sleep.assert_called_once()
            # Should call stop with shield
            mock_shield.assert_called_once()


class TestCallbackEdgeCases:
    """Test callback edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_record_callback_with_empty_list(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that record callback handles empty record list."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        processor = AsyncMock()
        manager._processors = [processor]

        await manager._on_server_metrics_records([], "test_collector")

        processor.process_record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_error_callback_records_error_locally(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Collector failures are retained for the final local export."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        test_error = ErrorDetails.from_exception(ValueError("Test error"))

        await manager._on_server_metrics_error(test_error, "test_collector")
        assert manager._error_state.error_counts[test_error] == 1

    @pytest.mark.asyncio
    async def test_status_send_failure(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Test that status send failures are handled gracefully."""
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_endpoint),
        )

        manager.publish = AsyncMock(side_effect=Exception("Publish failed"))

        # Should not raise exception
        await manager._send_server_metrics_status(
            enabled=True,
            reason=None,
            endpoints_configured=[],
            endpoints_reachable=[],
        )


class TestWarmupPhaseCompleteScrape:
    """End-of-warmup scrape behavior on CREDIT_PHASE_COMPLETE."""

    def _make_manager(self, cfg_with_endpoint: CLIConfig) -> ServerMetricsManager:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager.publish = AsyncMock()
        return manager

    def _phase_complete(self, phase: CreditPhase) -> CreditPhaseCompleteMessage:
        # requests_end_ns far enough in the past that the flush deadline has
        # already elapsed, so boundary tests stay fast by default.
        end_ns = time.time_ns() - 60_000_000_000
        return CreditPhaseCompleteMessage(
            service_id="timing-manager",
            stats=CreditPhaseStats(
                phase=phase,
                start_ns=end_ns - 1_000_000_000,
                requests_end_ns=end_ns,
            ),
        )

    @pytest.mark.asyncio
    async def test_warmup_complete_scrapes_all_collectors(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """Warmup completion triggers a final scrape of every collector."""
        manager = self._make_manager(cfg_with_endpoint)
        collector_a = MagicMock()
        collector_a.collect_and_process_metrics = AsyncMock()
        collector_b = MagicMock()
        collector_b.collect_and_process_metrics = AsyncMock()
        manager._collectors = {
            "http://a:8081/metrics": collector_a,
            "http://b:8081/metrics": collector_b,
        }
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.WARMUP)
        )

        collector_a.collect_and_process_metrics.assert_awaited_once()
        collector_b.collect_and_process_metrics.assert_awaited_once()
        # WARMUP is a non-profiling phase, so the active phase is retired.
        assert manager._active_phase is None

    @pytest.mark.asyncio
    async def test_warmup_complete_one_endpoint_failure_does_not_skip_rest(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """A failing endpoint scrape must not prevent the remaining scrapes."""
        manager = self._make_manager(cfg_with_endpoint)
        failing = MagicMock()
        failing.collect_and_process_metrics = AsyncMock(
            side_effect=ConnectionError("scrape failed")
        )
        healthy = MagicMock()
        healthy.collect_and_process_metrics = AsyncMock()
        manager._collectors = {
            "http://bad:8081/metrics": failing,
            "http://good:8081/metrics": healthy,
        }

        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.WARMUP)
        )

        failing.collect_and_process_metrics.assert_awaited_once()
        healthy.collect_and_process_metrics.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_warmup_complete_without_collectors_skips_scrape(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """No collectors -> no scrape attempt, phase still retired."""
        manager = self._make_manager(cfg_with_endpoint)
        manager._collectors = {}
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.WARMUP)
        )

        assert manager._active_phase is None
        ready_messages = [
            call.args[0]
            for call in manager.publish.await_args_list
            if isinstance(call.args[0], ServerMetricsWarmupBoundaryReadyMessage)
        ]
        assert len(ready_messages) == 1

    @pytest.mark.asyncio
    async def test_profiling_complete_preserves_active_phase(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """PROFILE_COMPLETE owns the final profiling scrape; phase is kept."""
        manager = self._make_manager(cfg_with_endpoint)
        manager._collectors = {}
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.PROFILING,
            phase_name="profiling",
            phase_kind="profiling",
        )

        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.PROFILING)
        )

        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING

    @pytest.mark.asyncio
    async def test_warmup_complete_waits_for_flush_before_scrape(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        """Late warmup observations must settle before the final warmup scrape.

        Regression for #1435: an immediate end-of-warmup scrape lets a delayed
        histogram observation fall into the profiling delta.
        """
        manager = self._make_manager(cfg_with_endpoint)
        events: list[object] = []
        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 1.5

        async def record_sleep(delay: float) -> None:
            events.append(("flush", delay))

        async def record_scrape(*args, **kwargs) -> None:
            events.append("scrape")

        collector = MagicMock()
        collector.collect_and_process_metrics = AsyncMock(side_effect=record_scrape)
        manager._collectors = {"http://localhost:8000/metrics": collector}
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        try:
            with patch(
                "aiperf.server_metrics.manager.asyncio.sleep",
                side_effect=record_sleep,
            ):
                # requests_end_ns near "now" so the flush deadline is still in
                # the future and asyncio.sleep is actually entered.
                now_ns = time.time_ns()
                await manager._on_credit_phase_complete(
                    CreditPhaseCompleteMessage(
                        service_id="timing-manager",
                        stats=CreditPhaseStats(
                            phase=CreditPhase.WARMUP,
                            start_ns=now_ns - 1_000_000_000,
                            requests_end_ns=now_ns,
                        ),
                    )
                )
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush

        assert events[0][0] == "flush"
        assert events[0][1] == pytest.approx(1.5, abs=0.05)
        assert events[1] == "scrape"
        collector.collect_and_process_metrics.assert_awaited_once()
        assert manager._active_phase is None
        ready_messages = [
            call.args[0]
            for call in manager.publish.await_args_list
            if isinstance(call.args[0], ServerMetricsWarmupBoundaryReadyMessage)
        ]
        assert len(ready_messages) == 1
        assert ready_messages[0].phase_name == "warmup"

    @pytest.mark.asyncio
    async def test_warmup_complete_drains_in_flight_scrape_before_ready(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        """An in-flight warmup scrape must finish before boundary ready.

        Regression for the #1435 follow-up: a delayed periodic scrape tagged
        warmup can otherwise finish after profiling starts and double-count.
        """
        manager = self._make_manager(cfg_with_endpoint)
        events: list[str] = []
        release_scrape = asyncio.Event()

        async def delayed_in_flight_scrape() -> None:
            events.append("in_flight_started")
            await release_scrape.wait()
            events.append("in_flight_finished")

        async def record_final_scrape(*args, **kwargs) -> None:
            events.append("final_scrape")

        async def record_ready(phase_name: str | None) -> None:
            events.append("boundary_ready")

        in_flight = asyncio.create_task(delayed_in_flight_scrape())
        manager._in_flight_scrapes.add(in_flight)
        collector = MagicMock()
        manager._collectors = {"http://localhost:8000/metrics": collector}
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.0
        try:
            with (
                patch.object(
                    manager,
                    "_collect_and_process_metrics_for_phase",
                    side_effect=record_final_scrape,
                ),
                patch.object(
                    manager,
                    "_publish_warmup_boundary_ready",
                    side_effect=record_ready,
                ),
            ):
                complete_task = asyncio.create_task(
                    manager._on_credit_phase_complete(
                        self._phase_complete(CreditPhase.WARMUP)
                    )
                )
                # Allow the complete handler to reach the drain await.
                for _ in range(20):
                    await asyncio.sleep(0)
                    if "in_flight_started" in events:
                        break
                assert "final_scrape" not in events
                assert "boundary_ready" not in events
                release_scrape.set()
                await complete_task
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush
            if not in_flight.done():
                in_flight.cancel()

        assert events == [
            "in_flight_started",
            "in_flight_finished",
            "final_scrape",
            "boundary_ready",
        ]
        assert manager._active_phase is None
        assert manager._periodic_scrapes_suspended is False

    @pytest.mark.asyncio
    async def test_warmup_complete_bounds_drain_of_hung_scrape(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        """A hung in-flight scrape must not block boundary ready past SCRAPE_TIMEOUT.

        The hung periodic scrape is cancelled so it cannot record warmup-tagged
        observations after profiling starts. A hung manager-initiated scrape is
        waited on for the same bound but left running, since it lives inside a
        command handler task.
        """
        manager = self._make_manager(cfg_with_endpoint)
        manager._scrape_timeout = 0.05
        events: list[str] = []
        never = asyncio.Event()

        async def hung_scrape() -> None:
            await never.wait()

        async def record_final_scrape(*args, **kwargs) -> None:
            events.append("final_scrape")

        async def record_ready(phase_name: str | None) -> None:
            events.append("boundary_ready")

        hung_periodic = asyncio.create_task(hung_scrape())
        hung_manager_initiated = asyncio.create_task(hung_scrape())
        manager._in_flight_scrapes.update({hung_periodic, hung_manager_initiated})
        manager._periodic_in_flight_scrapes.add(hung_periodic)
        collector = MagicMock()
        manager._collectors = {"http://localhost:8000/metrics": collector}
        manager._active_phase = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.WARMUP, phase_name="warmup", phase_kind="warmup"
        )

        original_flush = Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD
        Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = 0.0
        try:
            with (
                patch.object(
                    manager,
                    "_collect_and_process_metrics_for_phase",
                    side_effect=record_final_scrape,
                ),
                patch.object(
                    manager,
                    "_publish_warmup_boundary_ready",
                    side_effect=record_ready,
                ),
                patch.object(manager, "warning") as warning,
            ):
                await asyncio.wait_for(
                    manager._on_credit_phase_complete(
                        self._phase_complete(CreditPhase.WARMUP)
                    ),
                    timeout=5.0,
                )
            assert hung_periodic.cancelled()
            assert not hung_manager_initiated.done()
            assert any(
                "did not finish within" in str(call.args[0])
                for call in warning.call_args_list
            )
        finally:
            Environment.SERVER_METRICS.COLLECTION_FLUSH_PERIOD = original_flush
            for task in (hung_periodic, hung_manager_initiated):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                hung_periodic, hung_manager_initiated, return_exceptions=True
            )

        assert events == ["final_scrape", "boundary_ready"]
        assert manager._active_phase is None
        assert manager._periodic_scrapes_suspended is False

    @pytest.mark.asyncio
    async def test_suspended_periodic_scrapes_skip_during_warmup_boundary(
        self,
        cfg_with_endpoint: CLIConfig,
    ):
        manager = self._make_manager(cfg_with_endpoint)
        events: list[str] = []

        class _Collector:
            async def collect_and_process_metrics(self) -> None:
                events.append("periodic_ran")

        real_collector = _Collector()
        manager._attach_phase_scoped_collection(real_collector)
        manager._periodic_scrapes_suspended = True
        await real_collector.collect_and_process_metrics()
        assert events == []

        manager._periodic_scrapes_suspended = False
        await real_collector.collect_and_process_metrics()
        assert events == ["periodic_ran"]


class TestKubernetesDiscoveryIntegration:
    """Manager discovery honors mode, timeout, merge, and dedup semantics."""

    @pytest.mark.asyncio
    async def test_forced_discovery_preserves_custom_path_and_deduplicates(
        self, cfg_with_endpoint: CLIConfig
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager.run.cfg.server_metrics.discovery.mode = "kubernetes"
        with (
            patch(
                "aiperf.server_metrics.manager.is_running_in_kubernetes",
                return_value=True,
            ),
            patch(
                "aiperf.server_metrics.discovery.kubernetes.discover_kubernetes_endpoints",
                new=AsyncMock(return_value=["http://discovered:9090/vllm/stats"]),
            ) as discover,
        ):
            await manager._merge_discovered_endpoints()
            await manager._merge_discovered_endpoints()

        assert list(manager._server_metrics_endpoints) == [
            "http://localhost:8000/v1/chat/metrics",
            "http://discovered:9090/vllm/stats",
        ]
        discover.assert_awaited()

    @pytest.mark.asyncio
    async def test_auto_discovery_skips_outside_cluster(
        self, cfg_with_endpoint: CLIConfig
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        with (
            patch(
                "aiperf.server_metrics.manager.is_running_in_kubernetes",
                return_value=False,
            ),
            patch(
                "aiperf.server_metrics.discovery.kubernetes.discover_kubernetes_endpoints",
                new_callable=AsyncMock,
            ) as discover,
        ):
            assert await manager._run_metrics_discovery() == []
        discover.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_discovery_timeout_degrades_to_explicit_endpoints(
        self, cfg_with_endpoint: CLIConfig
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager.run.cfg.server_metrics.discovery.mode = "kubernetes"
        manager.run.cfg.server_metrics.discovery.timeout_seconds = 0.001

        async def never_returns(**_: object) -> list[str]:
            await asyncio.Future()
            return []

        manager.warning = MagicMock()
        with (
            patch(
                "aiperf.server_metrics.manager.is_running_in_kubernetes",
                return_value=True,
            ),
            patch(
                "aiperf.server_metrics.discovery.kubernetes.discover_kubernetes_endpoints",
                new=never_returns,
            ),
        ):
            assert await manager._run_metrics_discovery() == []
        assert "timed out" in manager.warning.call_args.args[0]

    @pytest.mark.asyncio
    async def test_phase_start_tracks_active_phase(
        self,
        cli_config: CLIConfig,
        cfg_with_endpoint: CLIConfig,
    ):
        """CREDIT_PHASE_START updates the phase used to tag scrapes."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        assert manager._active_phase is None

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(
                    phase=CreditPhase.PROFILING, start_ns=1_000_000_000
                ),
                config=CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )

        assert manager._active_phase is not None
        assert manager._active_phase.phase == CreditPhase.PROFILING


class TestScrapeHangContainment:
    """Manager-initiated scrapes must never block the terminal result."""

    def _phase_start(
        self, phase: CreditPhase, start_ns: int
    ) -> CreditPhaseStartMessage:
        return CreditPhaseStartMessage(
            service_id="timing-manager",
            stats=CreditPhaseStats(phase=phase, start_ns=start_ns),
            config=CreditPhaseConfig(phase=phase, timing_mode=TimingMode.REQUEST_RATE),
        )

    def _phase_complete(
        self, phase: CreditPhase, start_ns: int, end_ns: int
    ) -> CreditPhaseCompleteMessage:
        return CreditPhaseCompleteMessage(
            service_id="timing-manager",
            stats=CreditPhaseStats(
                phase=phase, start_ns=start_ns, requests_end_ns=end_ns
            ),
        )

    @pytest.mark.asyncio
    async def test_profile_cancel_after_second_profiling_uses_active_window(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """profiling -> warmup -> profiling -> cancel must not reuse the first end."""

        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager._collectors = {}
        manager.publish = AsyncMock()

        await manager._on_credit_phase_start(
            self._phase_start(CreditPhase.PROFILING, 1_000)
        )
        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.PROFILING, 1_000, 2_000)
        )
        await manager._on_credit_phase_start(
            self._phase_start(CreditPhase.WARMUP, 3_000)
        )
        await manager._on_credit_phase_complete(
            self._phase_complete(CreditPhase.WARMUP, 3_000, 4_000)
        )
        await manager._on_credit_phase_start(
            self._phase_start(CreditPhase.PROFILING, 5_000)
        )

        await manager._handle_profile_cancel_command(
            Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
        )

        context = accumulator.export_results.await_args.args[0]
        assert context.start_ns == 1_000
        assert context.end_ns >= 5_000, (
            "the active profiling phase was truncated to the previous window end"
        )

    @pytest.mark.asyncio
    async def test_profile_complete_publishes_when_final_scrape_hangs(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """A headers-then-stall endpoint must not block the terminal result."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager._scrape_timeout = 0.05
        accumulator = AsyncMock()
        accumulator.export_results.return_value = None
        manager._accumulator = accumulator
        manager.publish = AsyncMock()

        never = asyncio.Event()

        async def _hang() -> None:
            await never.wait()

        hanging = MagicMock()
        hanging.collect_and_process_metrics = AsyncMock(side_effect=_hang)
        hanging.stop = AsyncMock()
        manager._collectors = {"http://stalled:8081/metrics": hanging}

        await asyncio.wait_for(
            manager._handle_profile_complete_command(
                Command(
                    cid="c-1",
                    cmd=CommandType.PROFILE_COMPLETE,
                    payload=orjson.dumps({"end_ns": 1}),
                )
            ),
            timeout=2.0,
        )

        manager.publish.assert_awaited_once()
        assert manager._result_published is True

    @pytest.mark.asyncio
    async def test_warmup_complete_scrape_is_bounded(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """A stalled warmup boundary scrape must not stall the phase handler."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager._scrape_timeout = 0.05

        never = asyncio.Event()

        async def _hang() -> None:
            await never.wait()

        hanging = MagicMock()
        hanging.collect_and_process_metrics = AsyncMock(side_effect=_hang)
        healthy = MagicMock()
        healthy.collect_and_process_metrics = AsyncMock()
        manager._collectors = {
            "http://stalled:8081/metrics": hanging,
            "http://good:8081/metrics": healthy,
        }

        await asyncio.wait_for(
            manager._on_credit_phase_complete(
                self._phase_complete(CreditPhase.WARMUP, 1_000, 2_000)
            ),
            timeout=2.0,
        )

        healthy.collect_and_process_metrics.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_baseline_scrape_is_bounded(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """A stalled baseline scrape must surface as an error, not a hang."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager._scrape_timeout = 0.05

        never = asyncio.Event()

        async def _hang() -> None:
            await never.wait()

        hanging = MagicMock()
        hanging.collect_and_process_metrics = AsyncMock(side_effect=_hang)
        manager._collectors = {"http://stalled:8081/metrics": hanging}

        with pytest.raises(RuntimeError):
            await asyncio.wait_for(
                manager.collect_baseline(
                    PhaseBaselineRequestMessage(
                        service_id="records-manager",
                        phase_id="phase-0",
                        phase_kind="warmup",
                        phase_index=0,
                        phase_name="warmup",
                        kind=BaselineKind.START,
                    )
                ),
                timeout=2.0,
            )

    @pytest.mark.asyncio
    async def test_init_time_baseline_scrape_is_bounded(
        self,
        cfg_with_server_metrics_urls: CLIConfig,
    ) -> None:
        """The configure-time baseline capture must not hang service startup.

        This is a separate call site from ``collect_baseline``: it runs inside
        ``_profile_configure_command`` before any phase exists. ``sock_read``
        bounds the gap between response chunks but not the whole scrape, so an
        endpoint dribbling bytes under that gap would stall startup forever.
        """
        manager = ServerMetricsManager(
            run=make_run_from_cli(cfg_with_server_metrics_urls)
        )
        manager._scrape_timeout = 0.05
        manager._send_server_metrics_status = AsyncMock()

        never = asyncio.Event()

        async def _hang() -> None:
            await never.wait()

        hanging = MagicMock()
        hanging.is_url_reachable = AsyncMock(return_value=True)
        hanging.initialize = AsyncMock()
        hanging.collect_and_process_metrics = AsyncMock(side_effect=_hang)

        with patch(
            "aiperf.server_metrics.manager.ServerMetricsDataCollector",
            return_value=hanging,
        ):
            await asyncio.wait_for(
                manager._profile_configure_command(
                    Command(cid="c-1", cmd=CommandType.PROFILE_CONFIGURE)
                ),
                timeout=2.0,
            )

        # The stall is swallowed as a per-endpoint warning, so configuration
        # still completes and reports the endpoint as reachable.
        manager._send_server_metrics_status.assert_awaited_once()
        assert manager._send_server_metrics_status.await_args.kwargs["enabled"] is True

    @pytest.mark.asyncio
    async def test_scrape_session_has_socket_read_timeout(self) -> None:
        """The scrape session must bound stalled reads, not just connects."""
        from aiperf.server_metrics.data_collector import ServerMetricsDataCollector

        collector = ServerMetricsDataCollector(
            endpoint_url="http://localhost:8081/metrics"
        )
        with patch(
            "aiperf.common.mixins.base_metrics_collector_mixin.create_tcp_connector",
            MagicMock(),
        ):
            await collector._initialize_http_client()
        try:
            assert collector._session is not None
            assert collector._session.timeout.sock_read is not None
        finally:
            await collector._session.close()


class TestPhaseOccurrenceIdReachesEveryScrape:
    """Every scrape identity must carry the occurrence id, not just the first.

    Only `_on_credit_phase_start` mints occurrence ids, but the end-of-warmup
    capture and the phase-boundary baseline each rebuild an identity from their
    own message. Leaving those unstamped drops them back onto the accumulator's
    arrival-contiguity fallback -- the heuristic the stamping exists to retire
    -- and the end-of-warmup scrape is precisely the one that tends to land
    after an intervening phase's records, splitting one warmup occurrence into
    two `phase_index=None` results.
    """

    @pytest.mark.asyncio
    async def test_end_of_warmup_scrape_carries_the_active_occurrence_id(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager._collectors = {"http://server:8000/metrics": MagicMock()}
        captured: list[_ServerMetricsPhaseIdentity] = []

        async def _capture(collector, identity):
            captured.append(identity)

        manager._collect_and_process_metrics_for_phase = _capture  # type: ignore[assignment]

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )
        minted = manager._active_phase.instance_id
        assert minted is not None, "phase start must mint an occurrence id"

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
            )
        )

        assert captured, "end-of-warmup scrape must have been taken"
        assert captured[0].instance_id == minted, (
            "the final warmup scrape belongs to the warmup occurrence that just "
            "ended; unstamped it falls back to arrival-contiguity and splits the "
            "occupancy in two"
        )

    @pytest.mark.asyncio
    async def test_phase_boundary_baseline_carries_the_active_occurrence_id(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))
        manager._collectors = {"http://server:8000/metrics": MagicMock()}
        captured: list[_ServerMetricsPhaseIdentity] = []

        async def _capture(collector, identity):
            captured.append(identity)

        manager._collect_and_process_metrics_for_phase = _capture  # type: ignore[assignment]

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP, phase_index=0),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                    phase_index=0,
                ),
            )
        )
        minted = manager._active_phase.instance_id
        # The two publishers disagree on the display name for this very phase:
        # the start path falls back to str(phase) -> "warmup", the baseline
        # path to f"{phase.value}_{phase_index}" -> "warmup_0". Matching on
        # the label would silently skip stamping here.
        assert manager._active_phase.phase_name == "warmup"

        await manager.collect_baseline(
            PhaseBaselineRequestMessage(
                service_id="timing-manager",
                phase_id="warmup-0",
                kind=BaselineKind.START,
                phase_kind="warmup",
                phase_index=0,
                profiling_index=None,
                phase_name=f"{CreditPhase.WARMUP.value}_0",
            )
        )

        assert captured, "baseline scrape must have been taken"
        assert captured[0].instance_id == minted
        assert captured[0].phase_name == "warmup", (
            "the occurrence id alone is not enough: ServerMetricsAccumulator "
            "keys its export captures on (sample_phase_index, phase_name), so a "
            "baseline scrape keeping its divergent label exports this one warmup "
            "twice -- see "
            "test_named_phase_results.test_divergent_phase_labels_split_one_occurrence"
        )

    @pytest.mark.asyncio
    async def test_identity_for_a_different_phase_is_not_stamped(
        self,
        cfg_with_endpoint: CLIConfig,
    ) -> None:
        """The id must travel only to the phase that owns it."""
        manager = ServerMetricsManager(run=make_run_from_cli(cfg_with_endpoint))

        await manager._on_credit_phase_start(
            CreditPhaseStartMessage(
                service_id="timing-manager",
                stats=CreditPhaseStats(phase=CreditPhase.WARMUP),
                config=CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                ),
            )
        )

        foreign = _ServerMetricsPhaseIdentity(
            phase=CreditPhase.PROFILING,
            phase_name="profiling",
            phase_kind="profiling",
        )
        assert manager._stamped_like_active(foreign).instance_id is None
