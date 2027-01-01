# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from aiperf.common.accumulator_protocols import SummaryContext
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.environment import Environment
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import MetricResult
from aiperf.common.models.telemetry_models import (
    GpuMetadata,
    GpuTelemetryData,
    TelemetryHierarchy,
    TelemetryRecord,
)
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.gpu_telemetry.accumulator import (
    GPUTelemetryAccumulator,
)
from aiperf.metrics.accumulator_models import AccumulatorMetricsSummary
from aiperf.metrics.energy_efficiency_analyzer import EnergyEfficiencyAnalyzer
from aiperf.plugin.enums import AccumulatorType, EndpointType
from tests.unit.post_processors.conftest import make_telemetry_record


@pytest.fixture
def mock_cfg() -> CLIConfig:
    """Provide minimal CLIConfig for testing."""
    return CLIConfig(
        model_names=["test-model"],
        endpoint_type=EndpointType.CHAT,
        streaming=False,
    )


@pytest.fixture
def mock_service_config() -> CLIConfig:
    """Provide minimal CLIConfig for testing."""
    return CLIConfig()


@pytest.fixture
def mock_run(mock_cfg, mock_service_config):
    """Provide v2 BenchmarkRun built from mock_cfg + mock_service_config."""
    from tests.unit.conftest import make_run_from_cli

    return make_run_from_cli(mock_cfg)


@pytest.fixture
def mock_pub_client():
    """Provide mock pub client for testing."""
    mock = Mock()
    mock.publish = AsyncMock()
    return mock


@pytest.fixture
def sample_telemetry_record() -> TelemetryRecord:
    """Create a sample TelemetryRecord with typical values."""
    return make_telemetry_record(
        timestamp_ns=1000000000,
        telemetry_source_url="http://node1:9401/metrics",
        gpu_index=0,
        gpu_uuid="GPU-ef6ef310-f8e2-cef9-036e-8f12d59b5ffc",
        gpu_model_name="NVIDIA RTX 6000 Ada Generation",
        pci_bus_id="00000000:02:00.0",
        device="nvidia0",
        hostname="node1",
        nvidia_power_usage=75.5,
        nvidia_energy_consumption=1000.0,
        nvidia_gpu_utilization=85.0,
        nvidia_memory_used=15.26,
        nvidia_temperature=70.0,
        nvidia_xid_errors=0.0,
        nvidia_power_violation=120.0,
    )


class TestGPUTelemetryAccumulator:
    """Test cases for GPUTelemetryAccumulator."""

    def test_initialization(
        self,
        mock_run,
        mock_pub_client,
    ) -> None:
        """Test processor initialization sets up hierarchy and metric units."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        assert isinstance(processor._hierarchy, TelemetryHierarchy)

    @pytest.mark.asyncio
    async def test_process_telemetry_record(
        self,
        mock_run,
        mock_pub_client,
        sample_telemetry_record: TelemetryRecord,
    ) -> None:
        """Test processing a telemetry record adds it to the hierarchy."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        await processor.process_telemetry_record(sample_telemetry_record)

        telemetry_source_url = sample_telemetry_record.telemetry_source_url
        gpu_uuid = sample_telemetry_record.gpu_uuid

        assert telemetry_source_url in processor._hierarchy.telemetry_source_endpoints
        assert (
            gpu_uuid
            in processor._hierarchy.telemetry_source_endpoints[telemetry_source_url]
        )

    @pytest.mark.asyncio
    async def test_get_hierarchy(
        self,
        mock_run,
        mock_pub_client,
        sample_telemetry_record: TelemetryRecord,
    ) -> None:
        """Test get_hierarchy returns accumulated data."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        # Add some records
        await processor.process_telemetry_record(sample_telemetry_record)

        # Get hierarchy
        hierarchy = processor._hierarchy

        assert isinstance(hierarchy, TelemetryHierarchy)
        assert (
            sample_telemetry_record.telemetry_source_url
            in hierarchy.telemetry_source_endpoints
        )
        assert (
            sample_telemetry_record.gpu_uuid
            in hierarchy.telemetry_source_endpoints[
                sample_telemetry_record.telemetry_source_url
            ]
        )

    @pytest.mark.asyncio
    async def test_summarize_with_valid_data(
        self,
        mock_run,
        mock_pub_client,
        sample_telemetry_record: TelemetryRecord,
    ) -> None:
        """Test summarize generates MetricResults for all metrics with data."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        for i in range(5):
            record = make_telemetry_record(
                timestamp_ns=1000000000 + i * 1000000,
                telemetry_source_url=sample_telemetry_record.telemetry_source_url,
                gpu_index=sample_telemetry_record.gpu_index,
                gpu_uuid=sample_telemetry_record.gpu_uuid,
                gpu_model_name=sample_telemetry_record.gpu_model_name,
                nvidia_power_usage=75.0 + i,
                nvidia_energy_consumption=1000.0 + i * 10,
                nvidia_gpu_utilization=80.0 + i,
                nvidia_memory_used=15.0 + i * 0.1,
            )
            await processor.process_telemetry_record(record)

        results = await processor.summarize()

        # Should have results for all metrics that had data
        assert len(results) > 0
        assert all(isinstance(r, MetricResult) for r in results)

        # Check that metrics are properly tagged
        result_tags = [r.tag for r in results]
        assert any("nvidia_power_usage" in tag for tag in result_tags)
        assert any("nvidia_energy_consumption" in tag for tag in result_tags)

    @pytest.mark.asyncio
    async def test_summarize_handles_no_metric_value(
        self,
        mock_run,
        mock_pub_client,
    ) -> None:
        """Test summarize logs debug message when metric has no data and continues."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        mock_metadata = GpuMetadata(
            gpu_index=0,
            gpu_uuid="GPU-12345678",
            gpu_model_name="Test GPU",
        )
        mock_telemetry_data = GpuTelemetryData(metadata=mock_metadata)
        processor._hierarchy.telemetry_source_endpoints = {
            "http://test:9401/metrics": {
                "GPU-12345678": mock_telemetry_data,
            }
        }

        with patch.object(processor, "debug") as mock_debug:
            results = await processor.summarize()

            # Should have logged debug messages for missing metrics
            assert mock_debug.call_count > 0
            debug_messages = [call[0][0] for call in mock_debug.call_args_list]
            assert any("No data available" in msg for msg in debug_messages)

            # Should return empty list when no data available
            assert results == []

    @pytest.mark.asyncio
    async def test_summarize_handles_unexpected_exception(
        self,
        mock_run,
        mock_pub_client,
    ) -> None:
        """Test summarize logs exception with stack trace on unexpected errors."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        mock_metadata = GpuMetadata(
            gpu_index=0,
            gpu_uuid="GPU-87654321",
            gpu_model_name="Test GPU",
        )
        mock_telemetry_data = Mock(spec=GpuTelemetryData)
        mock_telemetry_data.metadata = mock_metadata
        mock_telemetry_data.get_metric_result.side_effect = RuntimeError(
            "Unexpected error"
        )

        processor._hierarchy.telemetry_source_endpoints = {
            "http://test:9401/metrics": {
                "GPU-87654321": mock_telemetry_data,
            }
        }

        with patch.object(processor, "exception") as mock_exception:
            results = await processor.summarize()

            # Should have logged exception with context
            assert mock_exception.call_count > 0
            exception_messages = [call[0][0] for call in mock_exception.call_args_list]
            assert any(
                "Unexpected error generating metric result" in msg
                for msg in exception_messages
            )
            assert any(
                "GPU-87654321" in msg for msg in exception_messages
            )  # First 12 chars

            # Should return empty list when all metrics fail
            assert results == []

    @pytest.mark.asyncio
    async def test_summarize_continues_after_errors(
        self,
        mock_run,
        mock_pub_client,
    ) -> None:
        """Test summarize continues processing other metrics after encountering errors."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        mock_metadata = GpuMetadata(
            gpu_index=0,
            gpu_uuid="GPU-mixed-results",
            gpu_model_name="Test GPU",
        )

        mock_telemetry_data = Mock(spec=GpuTelemetryData)
        mock_telemetry_data.metadata = mock_metadata

        # First metric raises NoMetricValue, second succeeds, third raises unexpected error
        call_count = 0

        def side_effect_func(_metric_name, tag, header, unit):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise NoMetricValue("No data for first metric")
            elif call_count == 2:
                return MetricResult(
                    tag=tag, header=header, unit=unit, avg=50.0, count=10
                )
            else:
                raise ValueError("Unexpected error")

        mock_telemetry_data.get_metric_result.side_effect = side_effect_func

        processor._hierarchy.telemetry_source_endpoints = {
            "http://test:9401/metrics": {
                "GPU-mixed-results": mock_telemetry_data,
            }
        }

        with (
            patch.object(processor, "debug") as mock_debug,
            patch.object(processor, "exception") as mock_exception,
        ):
            results = await processor.summarize()

            # Should have logged both types of errors
            assert mock_debug.call_count > 0
            assert mock_exception.call_count > 0

            # Should have one successful result despite errors
            assert len(results) == 1
            assert results[0].avg == 50.0

    @pytest.mark.asyncio
    async def test_summarize_generates_correct_tags(
        self,
        mock_run,
        mock_pub_client,
        sample_telemetry_record: TelemetryRecord,
    ) -> None:
        """Test summarize generates properly formatted tags with DCGM URL and GPU info."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        for i in range(3):
            record = make_telemetry_record(
                timestamp_ns=1000000000 + i * 1000000,
                gpu_uuid="GPU-ef6ef310-f8e2-cef9-036e-8f12d59b5ffc",
                gpu_model_name="NVIDIA RTX 6000",
                nvidia_power_usage=75.0 + i,
            )
            await processor.process_telemetry_record(record)

        results = await processor.summarize()

        # Check tag format: metric_name_dcgm_TAG_gpuINDEX_UUID
        power_results = [r for r in results if "nvidia_power_usage" in r.tag]
        assert len(power_results) > 0

        tag = power_results[0].tag
        assert "nvidia_power_usage" in tag
        assert "dcgm_http" in tag  # URL gets sanitized
        assert "node1" in tag
        assert "gpu0" in tag
        assert "GPU-ef6ef310" in tag  # First 12 chars of UUID

    @pytest.mark.asyncio
    async def test_summarize_multiple_gpus(
        self,
        mock_run,
        mock_pub_client,
    ) -> None:
        """Test summarize handles multiple GPUs correctly."""
        processor = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        for gpu_index in range(2):
            for i in range(3):
                record = make_telemetry_record(
                    timestamp_ns=1000000000 + i * 1000000,
                    gpu_index=gpu_index,
                    gpu_uuid=f"GPU-0000000{gpu_index}-0000-0000-0000-000000000000",
                    gpu_model_name="NVIDIA RTX 6000",
                    nvidia_power_usage=75.0 + gpu_index * 10 + i,
                )
                await processor.process_telemetry_record(record)

        results = await processor.summarize()

        # Should have results for both GPUs
        gpu0_results = [r for r in results if "gpu0" in r.tag]
        gpu1_results = [r for r in results if "gpu1" in r.tag]

        assert len(gpu0_results) > 0
        assert len(gpu1_results) > 0


class TestAccumulatorProtocolSupport:
    """``AccumulatorProtocol`` alias and analyzer time-range query support."""

    @pytest.mark.asyncio
    async def test_process_record_alias_and_query_time_range(
        self, mock_run, mock_pub_client
    ):
        import numpy as np

        accumulator = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        empty = accumulator.query_time_range(0, 10_000_000_000)
        assert empty.dtype == bool
        assert len(empty) == 0

        for ts in (1_000_000_000, 2_000_000_000, 3_000_000_000):
            await accumulator.process_record(make_telemetry_record(timestamp_ns=ts))

        mask = accumulator.query_time_range(2_000_000_000, 3_000_000_000)
        assert mask.tolist() == [False, True, False]
        assert np.count_nonzero(accumulator.query_time_range(0, 4_000_000_000)) == 3


class TestTotalsAcrossEndpoints:
    """Fleet totals when several endpoints are scraped.

    localhost:9400/9401 are always scraped next to any custom URL, so the same
    physical GPU can be reported by more than one endpoint.
    """

    LOCAL = "http://localhost:9400/metrics"
    NODE = "http://node1:9400/metrics"

    @staticmethod
    async def _scrape(
        accumulator: GPUTelemetryAccumulator,
        url: str,
        gpu_uuid: str,
        *,
        energy_mj: tuple[float | None, ...] = (1.0, 1.001, 1.002),
    ) -> None:
        """Feed one scrape per second of a 200 W GPU."""
        for second, energy in enumerate(energy_mj, start=1):
            await accumulator.process_record(
                make_telemetry_record(
                    timestamp_ns=second * NANOS_PER_SECOND,
                    telemetry_source_url=url,
                    gpu_uuid=gpu_uuid,
                    nvidia_power_usage=200.0,
                    nvidia_energy_consumption=energy,
                )
            )

    @pytest.mark.asyncio
    async def test_analyze_same_gpu_on_two_endpoints_counted_once(
        self, mock_run, mock_pub_client
    ) -> None:
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)
        await self._scrape(accumulator, self.LOCAL, "GPU-aaa")
        await self._scrape(accumulator, self.NODE, "GPU-aaa")

        tokens = MetricResult(tag="total_osl", header="", unit="tokens", avg=4000.0)
        results = await EnergyEfficiencyAnalyzer(run=mock_run).analyze(
            SummaryContext(
                accumulators={AccumulatorType.GPU_TELEMETRY: accumulator},
                accumulator_outputs={
                    AccumulatorType.METRIC_RESULTS: AccumulatorMetricsSummary(
                        results={"total_osl": tokens}
                    )
                },
                start_ns=NANOS_PER_SECOND,
                end_ns=4 * NANOS_PER_SECOND,
            )
        )

        values = {r.tag: r.avg for r in results}
        assert values["nvidia_total_gpu_power"] == pytest.approx(200.0)
        assert values["nvidia_total_gpu_energy"] == pytest.approx(2000.0)
        assert values["nvidia_output_tokens_per_joule"] == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_totals_different_gpus_on_two_endpoints_are_summed(
        self, mock_run, mock_pub_client
    ) -> None:
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)
        await self._scrape(accumulator, self.LOCAL, "GPU-aaa")
        await self._scrape(accumulator, self.NODE, "GPU-bbb")

        assert accumulator.total_power_watts(None, None) == (pytest.approx(400.0), 2)
        assert accumulator.total_energy_joules(None, None) == (
            pytest.approx(4000.0),
            2,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "partial",
        [
            pytest.param((None, None, None), id="no_energy_field"),
            pytest.param((1.0, 1.001), id="stopped_early"),
        ],
    )
    @pytest.mark.parametrize("partial_first", [True, False])
    async def test_total_energy_same_gpu_uses_the_complete_endpoint(
        self,
        mock_run,
        mock_pub_client,
        partial: tuple[float | None, ...],
        partial_first: bool,
    ) -> None:
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)
        full = (1.0, 1.001, 1.002)
        first, second = (partial, full) if partial_first else (full, partial)
        await self._scrape(accumulator, self.LOCAL, "GPU-aaa", energy_mj=first)
        await self._scrape(accumulator, self.NODE, "GPU-aaa", energy_mj=second)

        assert accumulator.total_energy_joules(None, None) == (
            pytest.approx(2000.0),
            1,
        )


class TestRealtimeTelemetryTask:
    """Realtime telemetry background task interval gating."""

    @pytest.mark.asyncio
    async def test_zero_interval_dashboard_task_waits_for_enable_and_reports(
        self, mock_run, mock_pub_client, monkeypatch
    ) -> None:
        """Dashboard telemetry still polls when stats_interval=0.

        The task must stay alive until ``START_REALTIME_TELEMETRY`` toggles the
        panel on, then report once at the dashboard fallback cadence instead of
        exiting before the enable event can wake it.
        """
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.DASHBOARD
        mock_run.cfg.gpu_telemetry_mode = GPUTelemetryMode.SUMMARY
        accumulator = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        async def report_once_then_stop() -> None:
            accumulator.stop_requested = True

        accumulator._report_realtime_metrics = AsyncMock(
            side_effect=report_once_then_stop
        )
        monkeypatch.setattr(Environment.UI, "REALTIME_METRICS_INTERVAL", 0.0)

        with patch(
            "aiperf.gpu_telemetry.accumulator.asyncio.sleep",
            new=AsyncMock(),
        ):
            task = asyncio.create_task(
                accumulator._report_realtime_telemetry_metrics_task()
            )
            await asyncio.sleep(0)
            assert not task.done()

            accumulator.start_realtime_telemetry()
            await task

        accumulator._report_realtime_metrics.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_dashboard_realtime_mode_reports_each_tick(
        self, mock_run, mock_pub_client
    ):
        """In dashboard realtime mode the loop reports then sleeps per tick."""
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.DASHBOARD
        mock_run.cfg.gpu_telemetry_mode = GPUTelemetryMode.REALTIME_DASHBOARD
        accumulator = GPUTelemetryAccumulator(
            run=mock_run,
            pub_client=mock_pub_client,
        )

        async def report_once_then_stop() -> None:
            accumulator.stop_requested = True

        accumulator._report_realtime_metrics = AsyncMock(
            side_effect=report_once_then_stop
        )

        await accumulator._report_realtime_telemetry_metrics_task()

        accumulator._report_realtime_metrics.assert_awaited_once()


class TestRealtimeTelemetryPublishGate:
    """``--api-port``/Kubernetes headless runs must also enable realtime telemetry."""

    def test_dashboard_always_enabled(self, mock_run, mock_pub_client) -> None:
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.DASHBOARD
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)

        with patch.object(Environment.UI, "REALTIME_METRICS_ENABLED", False):
            assert accumulator._realtime_telemetry_publish_enabled()

    def test_none_ui_no_consumer_disabled(self, mock_run, mock_pub_client) -> None:
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.NONE
        mock_run.cfg.runtime.api_port = None
        mock_run.cfg.runtime.service_run_type = "multiprocessing"
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)

        with patch.object(Environment.UI, "REALTIME_METRICS_ENABLED", False):
            assert not accumulator._realtime_telemetry_publish_enabled()
        assert mock_run.cfg.gpu_telemetry_mode != GPUTelemetryMode.REALTIME_DASHBOARD

    def test_none_ui_with_api_port_enabled_and_forces_mode(
        self, mock_run, mock_pub_client
    ) -> None:
        # A local API server serves the web dashboard even with --ui-type none.
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.NONE
        mock_run.cfg.runtime.api_port = 9090
        mock_run.cfg.runtime.service_run_type = "multiprocessing"
        mock_run.cfg.gpu_telemetry_mode = GPUTelemetryMode.SUMMARY
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)

        with patch.object(Environment.UI, "REALTIME_METRICS_ENABLED", False):
            assert accumulator._realtime_telemetry_publish_enabled()
        assert mock_run.cfg.gpu_telemetry_mode == GPUTelemetryMode.REALTIME_DASHBOARD

    def test_none_ui_under_kubernetes_enabled(self, mock_run, mock_pub_client) -> None:
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.NONE
        mock_run.cfg.runtime.api_port = None
        mock_run.cfg.runtime.service_run_type = "kubernetes"
        mock_run.cfg.gpu_telemetry_mode = GPUTelemetryMode.SUMMARY
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)

        with patch.object(Environment.UI, "REALTIME_METRICS_ENABLED", False):
            assert accumulator._realtime_telemetry_publish_enabled()
        assert mock_run.cfg.gpu_telemetry_mode == GPUTelemetryMode.REALTIME_DASHBOARD

    def test_none_ui_env_override_enabled(self, mock_run, mock_pub_client) -> None:
        from aiperf.common.enums import GPUTelemetryMode
        from aiperf.plugin.enums import UIType

        mock_run.cfg.runtime.ui = UIType.NONE
        mock_run.cfg.runtime.api_port = None
        mock_run.cfg.runtime.service_run_type = "multiprocessing"
        mock_run.cfg.gpu_telemetry_mode = GPUTelemetryMode.SUMMARY
        accumulator = GPUTelemetryAccumulator(run=mock_run, pub_client=mock_pub_client)

        with patch.object(Environment.UI, "REALTIME_METRICS_ENABLED", True):
            assert accumulator._realtime_telemetry_publish_enabled()
        assert mock_run.cfg.gpu_telemetry_mode == GPUTelemetryMode.REALTIME_DASHBOARD
