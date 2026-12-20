# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from pytest import param

from aiperf.common.accumulator_protocols import ExportContext
from aiperf.common.control_structs import Command
from aiperf.common.enums import CommandType, CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.messages import BaseServiceErrorMessage
from aiperf.common.messages.inference_messages import (
    MetricRecordsData,
    RecordsMessage,
)
from aiperf.common.messages.telemetry_messages import TelemetryRecordsMessage
from aiperf.common.models import (
    BranchStats,
    CreditPhaseStats,
    MetricResult,
    PhaseRecordsStats,
    ProcessRecordsResult,
    ProfileResults,
    TelemetryMetrics,
    TelemetryRecord,
    TimesliceResult,
)
from aiperf.common.models.error_models import ErrorDetails
from aiperf.common.models.record_models import MetricRecordMetadata
from aiperf.common.types import MetricTagT
from aiperf.credit.messages import (
    CreditPhaseCompleteMessage,
    CreditPhaseProgressMessage,
    CreditPhaseSendingCompleteMessage,
    CreditPhaseStartMessage,
    CreditsCompleteMessage,
)
from aiperf.metrics.accumulator import MetricsAccumulator
from aiperf.metrics.accumulator_models import AccumulatorMetricsSummary
from aiperf.metrics.cache_reporting_hint import CACHE_REPORTING_HINT
from aiperf.plugin.enums import AccumulatorType, TimingMode, UIType
from aiperf.records import records_manager as records_manager_module
from aiperf.records import records_manager_processing
from aiperf.records.error_tracker import ErrorTracker
from aiperf.records.records_manager import ErrorTrackingState, RecordsManager
from aiperf.records.records_manager_processing import LoadedAnalyzer
from aiperf.records.records_tracker import RecordsTracker
from aiperf.timing.config import CreditPhaseConfig

# Helper functions


@pytest.mark.parametrize(
    "timestamps,expected",
    [
        param((100, 300), 300, id="latest-second"),
        param((300, 100), 300, id="latest-first"),
        param((None, 300), 300, id="missing-first"),
        param((None, None), None, id="no-content"),
    ],
)  # fmt: skip
def test_aggregate_stats_keep_latest_streaming_content(
    timestamps: tuple[int | None, int | None],
    expected: int | None,
) -> None:
    tracker = RecordsTracker()
    for phase_index, timestamp in enumerate(timestamps):
        tracker.update_phase_info(
            CreditPhaseStats(
                phase=CreditPhase.PROFILING,
                phase_index=phase_index,
                last_streaming_content_ns=timestamp,
            )
        )
    tracker.update_phase_info(
        CreditPhaseStats(
            phase=CreditPhase.WARMUP, phase_index=2, last_streaming_content_ns=900
        )
    )

    aggregate = tracker.create_aggregate_stats_for_phase(CreditPhase.PROFILING)

    assert aggregate.last_streaming_content_ns == expected


def test_orphan_phase_tracker_does_not_block_aggregate_completion() -> None:
    tracker = RecordsTracker()
    tracker.update_phase_info(
        CreditPhaseStats(
            phase=CreditPhase.PROFILING,
            phase_index=1,
            profiling_index=0,
            phase_name="load",
            phase_kind="profiling",
            start_ns=100,
            requests_end_ns=300,
            baseline_start_ns=90,
            baseline_end_ns=310,
            final_requests_completed=1,
        )
    )
    orphan_tracker = tracker._get_phase_tracker(CreditPhase.PROFILING, None)
    orphan_tracker.increment_error_records()
    tracker.update_from_request(
        MetricRecordMetadata(
            session_num=1,
            request_start_ns=101,
            request_end_ns=110,
            worker_id="worker",
            record_processor_id="processor",
            benchmark_phase=CreditPhase.PROFILING,
            phase_index=1,
        ),
        None,
    )

    aggregate = tracker.create_aggregate_stats_for_phase(CreditPhase.PROFILING)

    assert aggregate.success_records == 1
    assert aggregate.error_records == 1
    assert aggregate.baseline_start_ns == 90
    assert aggregate.baseline_end_ns == 310
    assert tracker.check_and_set_all_records_received_for_phase(CreditPhase.PROFILING)


def test_aggregate_stats_sums_truncation_early_end_counts() -> None:
    tracker = RecordsTracker()
    for phase_index, ended, skipped in ((1, 2, 3), (2, 1, 4)):
        tracker.update_phase_info(
            CreditPhaseStats(
                phase=CreditPhase.PROFILING,
                phase_index=phase_index,
                start_ns=100,
                sessions_ended_on_truncation=ended,
                turns_skipped_on_truncation=skipped,
            )
        )

    aggregate = tracker.create_aggregate_stats_for_phase(CreditPhase.PROFILING)

    assert aggregate.sessions_ended_on_truncation == 3
    assert aggregate.turns_skipped_on_truncation == 7


def test_indexed_phase_counter_accessors_aggregate_without_creating_orphan() -> None:
    """Counter reads must observe named phases without creating ``(phase, None)``."""
    tracker = RecordsTracker()
    for phase_index, error in (
        (1, None),
        (3, ErrorDetails(code=500, type="ServerError", message="failed")),
    ):
        tracker.update_from_request(
            MetricRecordMetadata(
                session_num=phase_index,
                request_start_ns=1,
                request_end_ns=2,
                worker_id="worker",
                record_processor_id="processor",
                benchmark_phase=CreditPhase.PROFILING,
                phase_index=phase_index,
            ),
            error,
        )

    assert tracker.total_records_for_phase(CreditPhase.PROFILING) == 2
    assert tracker.error_records_for_phase(CreditPhase.PROFILING) == 1
    assert tracker.total_records_for_phase(CreditPhase.PROFILING, phase_index=1) == 1
    assert tracker.error_records_for_phase(CreditPhase.PROFILING, phase_index=1) == 0
    assert (CreditPhase.PROFILING, None) not in tracker._phase_trackers


def create_metric_record_data(
    request_start_ns: int,
    request_end_ns: int,
    metrics: dict[MetricTagT, int | float] | None = None,
) -> MetricRecordsData:
    """Create a MetricRecordsData object with sensible defaults for testing."""
    return MetricRecordsData(
        metadata=MetricRecordMetadata(
            session_num=0,
            conversation_id="test",
            turn_index=0,
            request_start_ns=request_start_ns,
            request_end_ns=request_end_ns,
            worker_id="worker-1",
            record_processor_id="processor-1",
            benchmark_phase=CreditPhase.PROFILING,
        ),
        metrics=metrics or {},
    )


def _telemetry_record(gpu_index: int = 0) -> TelemetryRecord:
    return TelemetryRecord(
        timestamp_ns=1_000_000 + gpu_index,
        telemetry_source_url="http://localhost:9400/metrics",
        gpu_index=gpu_index,
        gpu_uuid=f"GPU-{gpu_index}",
        gpu_model_name="Test GPU",
        telemetry_data=TelemetryMetrics(gpu_power_usage=100.0),
    )


class TestRecordsManagerTelemetry:
    """Telemetry records route through the unified record dispatcher."""

    @staticmethod
    def _create_drain_manager() -> RecordsManager:
        manager = RecordsManager.__new__(RecordsManager)
        manager._telemetry_state = ErrorTrackingState()
        manager._telemetry_completion_expected = True
        manager._telemetry_final_sequence = None
        manager._telemetry_processed_high_water = 0
        manager._telemetry_processed_out_of_order = set()
        manager._telemetry_completion_event = asyncio.Event()
        manager.error = MagicMock()
        manager.warning = MagicMock()
        return manager

    @pytest.mark.asyncio
    async def test_on_telemetry_records_valid_dispatches_each_record(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._telemetry_state = ErrorTrackingState()
        manager._dispatch_record = AsyncMock(return_value=[])
        records = [_telemetry_record(0), _telemetry_record(1)]
        message = TelemetryRecordsMessage(
            service_id="test_service",
            collector_id="test_collector",
            telemetry_source_url="http://localhost:9400/metrics",
            records=records,
            error=None,
        )

        await manager._on_telemetry_records(message)

        assert manager._dispatch_record.await_args_list == [
            ((records[0],),),
            ((records[1],),),
        ]
        assert manager._telemetry_state.error_counts == {}

    @pytest.mark.asyncio
    async def test_on_telemetry_dispatch_errors_are_tracked(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._telemetry_state = ErrorTrackingState()
        dispatch_error = RuntimeError("telemetry writer failed")
        manager._dispatch_record = AsyncMock(return_value=[dispatch_error])

        await manager._on_telemetry_records(
            TelemetryRecordsMessage(
                service_id="test_service",
                collector_id="test_collector",
                telemetry_source_url="http://localhost:9400/metrics",
                records=[_telemetry_record()],
                error=None,
            )
        )

        tracked = ErrorDetails.from_exception(dispatch_error)
        assert manager._telemetry_state.error_counts[tracked] == 1

    @pytest.mark.asyncio
    async def test_on_telemetry_records_invalid_tracks_error(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._telemetry_state = ErrorTrackingState()
        manager._dispatch_record = AsyncMock(return_value=[])
        error = ErrorDetails(message="Test error", code=500)

        await manager._on_telemetry_records(
            TelemetryRecordsMessage(
                service_id="test_service",
                collector_id="test_collector",
                telemetry_source_url="http://localhost:9400/metrics",
                records=[],
                error=error,
            )
        )

        assert manager._telemetry_state.error_counts[error] == 1
        manager._dispatch_record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_completion_marker_waits_for_every_prior_sequence(self) -> None:
        manager = self._create_drain_manager()
        first_dispatch_started = asyncio.Event()
        release_first_dispatch = asyncio.Event()

        async def dispatch(record: TelemetryRecord) -> list[BaseException]:
            if record.gpu_index == 0:
                first_dispatch_started.set()
                await release_first_dispatch.wait()
            return []

        manager._dispatch_record = AsyncMock(side_effect=dispatch)
        first_task = asyncio.create_task(
            manager._on_telemetry_records(
                TelemetryRecordsMessage(
                    service_id="telemetry",
                    collector_id="collector",
                    telemetry_source_url="source",
                    records=[_telemetry_record(0)],
                    sequence=1,
                )
            )
        )
        await first_dispatch_started.wait()
        await manager._on_telemetry_records(
            TelemetryRecordsMessage(
                service_id="telemetry",
                collector_id="collector",
                telemetry_source_url="source",
                records=[_telemetry_record(1)],
                sequence=2,
            )
        )
        await manager._on_telemetry_records(
            TelemetryRecordsMessage(
                service_id="telemetry",
                collector_id="telemetry",
                telemetry_source_url="",
                records=[],
                sequence=2,
                collection_complete=True,
            )
        )

        assert not manager._telemetry_completion_event.is_set()
        assert manager._telemetry_processed_out_of_order == {2}

        release_first_dispatch.set()
        await first_task
        assert manager._telemetry_processed_high_water == 2
        assert manager._telemetry_completion_event.is_set()
        assert await manager._await_telemetry_ingest_complete() == []

    @pytest.mark.asyncio
    async def test_missing_sequence_fails_drain_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = self._create_drain_manager()
        manager._telemetry_final_sequence = 2
        manager._telemetry_processed_high_water = 1
        monkeypatch.setattr(Environment.SERVICE, "COMMAND_RESPONSE_TIMEOUT", 0.001)

        errors = await manager._await_telemetry_ingest_complete()

        assert len(errors) == 1
        # Reported, but explicitly non-fatal: a dead telemetry container must
        # not suppress the export of an otherwise valid record set.
        assert errors[0].details == {"stage": "gpu_telemetry_drain", "fatal": False}
        assert "producer ended at sequence 2" in errors[0].message


class TestRecordsManagerMetricRecordDispatchErrors:
    """Metric-handler failures must surface in the phase error summary rather
    than being silently dropped while the record is marked processed."""

    def _make_manager(self) -> RecordsManager:
        manager = RecordsManager.__new__(RecordsManager)
        manager.debug = MagicMock()
        manager.error = MagicMock()
        manager.trace = MagicMock()
        manager.is_enabled_for = MagicMock(return_value=False)
        manager._dataset_configured_event = asyncio.Event()
        manager._dataset_configured_event.set()
        manager._records_tracker = MagicMock()
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = False
        manager._error_tracker = ErrorTracker()
        manager._complete_credit_phases = set()
        manager._warned_missing_cache_reporting = False
        manager._failed_request_threshold = None
        manager._failed_request_thresholds = {}
        manager._failed_request_grace_floors = {}
        manager._failed_request_abort_triggered = False
        manager._skipped_context_overflow_counts_by_phase = {
            CreditPhase.WARMUP: 0,
            CreditPhase.PROFILING: 0,
        }
        return manager

    def _records_message(self) -> RecordsMessage:
        record = create_metric_record_data(1_000, 2_000)
        return RecordsMessage(
            service_id="rp", metadata=record.metadata, records=[record]
        )

    @pytest.mark.asyncio
    async def test_metric_dispatch_error_recorded_in_phase_error_summary(self) -> None:
        manager = self._make_manager()
        dispatch_error = RuntimeError("metric accumulator failed")
        manager._dispatch_record = AsyncMock(return_value=[dispatch_error])

        await manager._on_records(self._records_message())

        # Record is still counted, but the handler failure is not swallowed.
        manager._records_tracker.update_from_request.assert_called_once()
        summary = manager._error_tracker.get_error_summary_for_phase(
            CreditPhase.PROFILING
        )
        tracked = ErrorDetails.from_exception(dispatch_error)
        assert any(e.error_details == tracked for e in summary)

    @pytest.mark.asyncio
    async def test_on_records_tracks_errors_by_phase_index(self) -> None:
        manager = self._make_manager()
        dispatch_error = RuntimeError("metric accumulator failed")
        request_error = ErrorDetails(
            code=499, type="RequestCancellationError", message="cancelled"
        )
        manager._dispatch_record = AsyncMock(return_value=[dispatch_error])
        message = self._records_message()
        message.metadata.phase_index = 2
        message.error = request_error

        await manager._on_records(message)

        indexed_summary = manager._error_tracker.get_error_summary_for_phase(
            CreditPhase.PROFILING, phase_index=2
        )
        indexed_errors = {item.error_details: item.count for item in indexed_summary}
        assert indexed_errors[request_error] == 1
        assert indexed_errors[ErrorDetails.from_exception(dispatch_error)] == 1

    @pytest.mark.asyncio
    async def test_successful_metric_dispatch_records_no_phase_error(self) -> None:
        manager = self._make_manager()
        manager._dispatch_record = AsyncMock(return_value=[])

        await manager._on_records(self._records_message())

        assert (
            manager._error_tracker.get_error_summary_for_phase(CreditPhase.PROFILING)
            == []
        )

    @pytest.mark.asyncio
    async def test_context_overflow_skip_counts_as_success_not_error(self) -> None:
        """AGENTIC_REPLAY overflow skips must advance the success counter and
        must NOT inflate error_records (which would trip --failed-request-threshold).
        """
        manager = self._make_manager()
        manager._dispatch_record = AsyncMock(return_value=[])
        record = create_metric_record_data(1_000, 2_000)
        record.metadata.context_overflow_skip = True
        message = RecordsMessage(
            service_id="rp",
            metadata=record.metadata,
            records=[record],
            error=ErrorDetails(code=400, type="ContextOverflow", message="overflow"),
        )

        await manager._on_records(message)

        assert (
            manager._skipped_context_overflow_counts_by_phase[CreditPhase.PROFILING]
            == 1
        )
        manager._records_tracker.update_from_request.assert_called_once_with(
            message.metadata, None
        )
        manager._dispatch_record.assert_not_called()
        assert (
            manager._error_tracker.get_error_summary_for_phase(CreditPhase.PROFILING)
            == []
        )

    @pytest.mark.asyncio
    async def test_warmup_plus_single_profiling_builds_phase_results(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._records_tracker = MagicMock()
        warmup_tracker = MagicMock()
        warmup_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.WARMUP,
            phase_index=0,
            phase_name="warmup",
            phase_kind="warmup",
            start_ns=1_000,
            requests_end_ns=2_000,
        )
        profile_tracker = MagicMock()
        profile_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=1,
            profiling_index=0,
            phase_name="load",
            phase_kind="profiling",
            start_ns=3_000,
            requests_end_ns=4_000,
        )
        manager._records_tracker._phase_trackers = {
            (CreditPhase.WARMUP, 0): warmup_tracker,
            (CreditPhase.PROFILING, 1): profile_tracker,
        }
        manager._accumulators = {}
        manager._metric_record_accumulators = []
        manager._telemetry_state = ErrorTrackingState()
        manager._server_metrics_state = ErrorTrackingState()
        manager._gpu_telemetry_accumulator = None
        manager._server_metrics_accumulator = None
        manager._error_tracker = ErrorTracker()

        results = await RecordsManager._build_phase_profile_results(
            manager, CreditPhase.PROFILING, cancelled=False
        )

        assert results is not None
        assert [r.phase_name for r in results] == ["warmup", "load"]

    def test_phase_scoped_export_skips_timeslices(self) -> None:
        """Per-phase breakdowns only keep run-level results."""
        manager = RecordsManager.__new__(RecordsManager)
        manager._error_tracker = ErrorTracker()
        stats = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=1,
            profiling_index=0,
            phase_name="load",
            phase_kind="profiling",
            start_ns=3_000,
            requests_end_ns=4_000,
        )

        ctx = RecordsManager._phase_metric_export_context(
            manager, stats, cancelled=False
        )

        assert ctx.include_timeslices is False
        assert (ctx.start_ns, ctx.end_ns, ctx.phase_index) == (3_000, 4_000, 1)

    @pytest.mark.asyncio
    async def test_warmup_summary_skips_timeslices(self) -> None:
        base = [MetricResult(tag="request_latency", header="h", unit="ms", avg=1.0)]
        manager = self._warmup_summary_manager(warmup_overflow=0, base_metrics=base)

        await RecordsManager._summarize_warmup_metric_records(manager)

        manager._summarize_metric_record_accumulators.assert_awaited_once_with(
            CreditPhase.WARMUP, False, include_timeslices=False
        )

    @staticmethod
    def _warmup_summary_manager(
        warmup_overflow: int, base_metrics: list[MetricResult]
    ) -> RecordsManager:
        manager = RecordsManager.__new__(RecordsManager)
        manager.error = MagicMock()
        manager._records_tracker = MagicMock()
        manager._records_tracker.was_phase_cancelled = MagicMock(return_value=False)
        manager._has_records_for_phase = MagicMock(return_value=True)
        manager._summarize_metric_record_accumulators = AsyncMock(
            return_value=(list(base_metrics), None, [], None)
        )
        manager._skipped_context_overflow_counts_by_phase = {
            CreditPhase.WARMUP: warmup_overflow,
            CreditPhase.PROFILING: 7,
        }
        return manager

    @pytest.mark.asyncio
    async def test_warmup_summary_injects_context_overflow_metric(self) -> None:
        base = [MetricResult(tag="request_latency", header="h", unit="ms", avg=1.0)]
        manager = self._warmup_summary_manager(warmup_overflow=3, base_metrics=base)

        results = await RecordsManager._summarize_warmup_metric_records(manager)

        assert results is not None
        overflow = [r for r in results if r.tag == "context_overflow_count"]
        assert len(overflow) == 1
        # WARMUP count (3) is surfaced, not the PROFILING count (7).
        assert overflow[0].avg == 3.0
        assert overflow[0].count == 1
        assert overflow[0].unit == "requests"

    @pytest.mark.asyncio
    async def test_warmup_summary_omits_metric_when_no_overflow(self) -> None:
        base = [MetricResult(tag="request_latency", header="h", unit="ms", avg=1.0)]
        manager = self._warmup_summary_manager(warmup_overflow=0, base_metrics=base)

        results = await RecordsManager._summarize_warmup_metric_records(manager)

        assert results is not None
        assert all(r.tag != "context_overflow_count" for r in results)

    @pytest.mark.asyncio
    async def test_warmup_summary_surfaces_overflow_when_all_requests_skipped(
        self,
    ) -> None:
        """Even at 100% warmup overflow the count is still surfaced.

        Context-overflow skips are recorded as success via
        ``update_from_request(metadata, None)``, so ``_has_records_for_phase``
        (which reads the records tracker's ``total_records``, not the metric
        accumulator) returns True and the injection block is reached even when
        the metric accumulator collected nothing.
        """
        manager = RecordsManager.__new__(RecordsManager)
        manager.error = MagicMock()

        tracker = RecordsTracker()
        for i in range(3):
            tracker.update_from_request(
                MetricRecordMetadata(
                    session_num=i,
                    request_start_ns=1,
                    request_end_ns=2,
                    worker_id="w0",
                    record_processor_id="rp0",
                    benchmark_phase=CreditPhase.WARMUP,
                    phase_index=0,
                    context_overflow_skip=True,
                ),
                None,
            )
        manager._records_tracker = tracker
        # Metric accumulator collected nothing (every request was skipped).
        manager._summarize_metric_record_accumulators = AsyncMock(
            return_value=([], None, [], None)
        )
        manager._skipped_context_overflow_counts_by_phase = {
            CreditPhase.WARMUP: 3,
            CreditPhase.PROFILING: 0,
        }

        results = await RecordsManager._summarize_warmup_metric_records(manager)

        assert results is not None
        overflow = [r for r in results if r.tag == "context_overflow_count"]
        assert len(overflow) == 1
        assert overflow[0].avg == 3.0

    @pytest.mark.asyncio
    async def test_single_profiling_phase_does_not_build_duplicate_phase_results(
        self,
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._records_tracker = MagicMock()
        profile_tracker = MagicMock()
        profile_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=0,
            profiling_index=0,
            phase_name="profiling",
            phase_kind="profiling",
            start_ns=1_000,
            requests_end_ns=2_000,
        )
        manager._records_tracker._phase_trackers = {
            (CreditPhase.PROFILING, 0): profile_tracker,
        }

        results = await RecordsManager._build_phase_profile_results(
            manager, CreditPhase.PROFILING, cancelled=False
        )

        assert results is None

    @pytest.mark.asyncio
    async def test_phase_telemetry_export_uses_baseline_window(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._records_tracker = MagicMock()
        warmup_tracker = MagicMock()
        warmup_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.WARMUP,
            phase_index=0,
            phase_name="warmup",
            phase_kind="warmup",
            start_ns=100,
            requests_end_ns=200,
        )
        profile_tracker = MagicMock()
        profile_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=1,
            profiling_index=0,
            phase_name="load",
            phase_kind="profiling",
            start_ns=1_000,
            requests_end_ns=2_000,
            baseline_start_ns=900,
            baseline_end_ns=2_200,
        )
        manager._records_tracker._phase_trackers = {
            (CreditPhase.WARMUP, 0): warmup_tracker,
            (CreditPhase.PROFILING, 1): profile_tracker,
        }
        manager._accumulators = {}
        manager._metric_record_accumulators = []
        manager._telemetry_state = ErrorTrackingState()
        manager._server_metrics_state = ErrorTrackingState()
        manager._error_tracker = ErrorTracker()

        class _CaptureAccumulator:
            def __init__(self, result) -> None:
                self.result = result
                self.contexts: list[ExportContext] = []

            async def export_results(self, ctx: ExportContext):
                self.contexts.append(ctx)
                return self.result

        gpu_accumulator = _CaptureAccumulator(SimpleNamespace(endpoints={}))
        manager._gpu_telemetry_accumulator = gpu_accumulator

        results = await RecordsManager._build_phase_profile_results(
            manager, CreditPhase.PROFILING, cancelled=False
        )

        assert results is not None
        load_result = next(result for result in results if result.phase_name == "load")
        assert load_result.baseline_start_ns == 900
        assert load_result.baseline_end_ns == 2_200
        assert gpu_accumulator.contexts[1].start_ns == 900
        assert gpu_accumulator.contexts[1].end_ns == 2_200
        assert gpu_accumulator.contexts[1].is_phase_scoped is True
        assert load_result.telemetry_results is None
        assert load_result.server_metrics_results is None
        assert load_result.telemetry_warnings == []
        assert load_result.server_metrics_warnings == []

    @pytest.mark.asyncio
    async def test_root_telemetry_export_uses_bounded_profiling_window(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.debug = MagicMock()
        manager._telemetry_state = ErrorTrackingState()
        manager._records_tracker = MagicMock()
        manager._records_tracker.create_aggregate_stats_for_phase.return_value = (
            PhaseRecordsStats(
                phase=CreditPhase.PROFILING,
                start_ns=1_000,
                requests_end_ns=2_000,
            )
        )
        manager._gpu_telemetry_accumulator = MagicMock()
        manager._gpu_telemetry_accumulator.export_results = AsyncMock(return_value=None)

        result = await RecordsManager._process_telemetry_results(manager)

        assert result.results is None
        ctx = manager._gpu_telemetry_accumulator.export_results.await_args.args[0]
        assert ctx.start_ns == 1_000
        assert ctx.end_ns == 2_000 + Environment.GPU.FINAL_SCRAPE_GRACE_NS
        assert ctx.phase == CreditPhase.PROFILING

    def test_multi_profiling_aggregate_rates_use_active_phase_duration(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        first_tracker = MagicMock()
        first_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=0,
            profiling_index=0,
            phase_name="low",
            phase_kind="profiling",
            start_ns=1_000_000_000,
            requests_end_ns=2_000_000_000,
        )
        second_tracker = MagicMock()
        second_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=2,
            profiling_index=1,
            phase_name="storm",
            phase_kind="profiling",
            start_ns=7_000_000_000,
            requests_end_ns=9_000_000_000,
        )
        manager._has_multiple_phase_instances = lambda phase: (
            phase == CreditPhase.PROFILING
        )
        manager._records_tracker = MagicMock()
        manager._records_tracker._phase_trackers = {
            (CreditPhase.PROFILING, 0): first_tracker,
            (CreditPhase.PROFILING, 2): second_tracker,
        }
        records = [
            MetricResult(
                tag="benchmark_duration",
                header="Benchmark Duration",
                unit="sec",
                avg=8,
            ),
            MetricResult(
                tag="request_count", header="Request Count", unit="requests", avg=60
            ),
            MetricResult(
                tag="request_throughput",
                header="Request Throughput",
                unit="requests/sec",
                avg=7.5,
            ),
            MetricResult(tag="total_isl", header="Total ISL", unit="tokens", avg=120),
            MetricResult(tag="total_osl", header="Total OSL", unit="tokens", avg=30),
            MetricResult(
                tag="input_token_throughput",
                header="Input Token Throughput",
                unit="tokens/sec",
                avg=15,
            ),
            MetricResult(
                tag="output_token_throughput",
                header="Output Token Throughput",
                unit="tokens/sec",
                avg=3.75,
            ),
            MetricResult(
                tag="total_token_throughput",
                header="Total Token Throughput",
                unit="tokens/sec",
                avg=18.75,
            ),
        ]

        RecordsManager._adjust_multi_phase_aggregate_rates(
            manager, CreditPhase.PROFILING, records
        )

        by_tag = {result.tag: result for result in records}
        assert by_tag["benchmark_duration"].avg == 3
        assert by_tag["request_throughput"].avg == 20
        assert by_tag["input_token_throughput"].avg == 40
        assert by_tag["output_token_throughput"].avg == 10
        assert by_tag["total_token_throughput"].avg == 50

    def test_multi_warmup_aggregate_rates_use_active_phase_duration(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        first_tracker = MagicMock()
        first_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.WARMUP,
            phase_index=0,
            phase_name="prime",
            phase_kind="warmup",
            start_ns=1_000_000_000,
            requests_end_ns=2_000_000_000,
        )
        second_tracker = MagicMock()
        second_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.WARMUP,
            phase_index=2,
            phase_name="settle",
            phase_kind="warmup",
            start_ns=7_000_000_000,
            requests_end_ns=9_000_000_000,
        )
        manager._has_multiple_phase_instances = lambda phase: (
            phase == CreditPhase.WARMUP
        )
        manager._records_tracker = MagicMock()
        manager._records_tracker._phase_trackers = {
            (CreditPhase.WARMUP, 0): first_tracker,
            (CreditPhase.WARMUP, 2): second_tracker,
        }
        records = [
            MetricResult(
                tag="benchmark_duration",
                header="Benchmark Duration",
                unit="sec",
                avg=8,
            ),
            MetricResult(
                tag="request_count", header="Request Count", unit="requests", avg=24
            ),
            MetricResult(
                tag="request_throughput",
                header="Request Throughput",
                unit="requests/sec",
                avg=3,
            ),
            MetricResult(tag="total_isl", header="Total ISL", unit="tokens", avg=96),
            MetricResult(tag="total_osl", header="Total OSL", unit="tokens", avg=48),
            MetricResult(
                tag="input_token_throughput",
                header="Input Token Throughput",
                unit="tokens/sec",
                avg=12,
            ),
            MetricResult(
                tag="output_token_throughput",
                header="Output Token Throughput",
                unit="tokens/sec",
                avg=6,
            ),
            MetricResult(
                tag="total_token_throughput",
                header="Total Token Throughput",
                unit="tokens/sec",
                avg=18,
            ),
        ]

        RecordsManager._adjust_multi_phase_aggregate_rates(
            manager, CreditPhase.WARMUP, records
        )

        by_tag = {result.tag: result for result in records}
        assert by_tag["benchmark_duration"].avg == 3
        assert by_tag["request_throughput"].avg == 8
        assert by_tag["input_token_throughput"].avg == 32
        assert by_tag["output_token_throughput"].avg == 16
        assert by_tag["total_token_throughput"].avg == 48

    @pytest.mark.asyncio
    async def test_realtime_delta_resets_when_phase_index_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._records_tracker = MagicMock()
        manager._records_tracker.create_stats_for_phase.return_value = (
            PhaseRecordsStats(
                phase=CreditPhase.PROFILING,
                phase_index=2,
                phase_name="storm",
                phase_kind="profiling",
                start_ns=0,
                records_end_ns=1_000_000_000,
                success_records=1,
            )
        )
        manager._metric_record_accumulators = []
        manager._prev_realtime_snapshot = (10, 5.0)
        manager._prev_realtime_phase_index = 1
        manager._server_metrics_accumulator = None
        manager.publish = AsyncMock()
        manager.service_id = "records_manager"
        manager.run = SimpleNamespace(cfg=SimpleNamespace(ui_type=UIType.NONE))

        async def fake_generate_realtime_metrics(*args, **kwargs):
            return [
                MetricResult(
                    tag="request_throughput",
                    header="Request Throughput",
                    unit="requests/sec",
                    avg=1.0,
                )
            ]

        captured: dict[str, object] = {}

        def fake_render(
            metric_results, phase_stats, prev_snapshot, server_snapshot=None
        ):
            captured["prev_snapshot"] = prev_snapshot
            return "rendered"

        monkeypatch.setattr(
            records_manager_module,
            "generate_realtime_metrics",
            fake_generate_realtime_metrics,
        )
        monkeypatch.setattr(
            records_manager_processing,
            "filter_display_metrics",
            lambda metrics: metrics,
        )
        monkeypatch.setattr(
            records_manager_module, "_render_realtime_block", fake_render
        )

        await manager._report_realtime_metrics(emit_log_block=False)

        assert captured["prev_snapshot"] is None
        assert manager._prev_realtime_snapshot == (1, 1.0)
        assert manager._prev_realtime_phase_index == 2

    @pytest.mark.asyncio
    async def test_disabled_observability_skips_phase_exports(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.run = SimpleNamespace(
            cfg=SimpleNamespace(
                gpu_telemetry_disabled=True,
                server_metrics_disabled=True,
            )
        )
        manager._records_tracker = MagicMock()
        warmup_tracker = MagicMock()
        warmup_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.WARMUP,
            phase_index=0,
            phase_name="warmup",
            phase_kind="warmup",
            start_ns=100,
            requests_end_ns=200,
        )
        profile_tracker = MagicMock()
        profile_tracker.create_stats.return_value = PhaseRecordsStats(
            phase=CreditPhase.PROFILING,
            phase_index=1,
            profiling_index=0,
            phase_name="load",
            phase_kind="profiling",
            start_ns=1_000,
            requests_end_ns=2_000,
            baseline_start_ns=900,
            baseline_end_ns=2_200,
        )
        manager._records_tracker._phase_trackers = {
            (CreditPhase.WARMUP, 0): warmup_tracker,
            (CreditPhase.PROFILING, 1): profile_tracker,
        }
        manager._accumulators = {}
        manager._metric_record_accumulators = []
        manager._telemetry_state = ErrorTrackingState()
        manager._server_metrics_state = ErrorTrackingState()
        manager._error_tracker = ErrorTracker()

        class _UnexpectedAccumulator:
            async def export_results(self, ctx: ExportContext):
                raise AssertionError("disabled observability should not export")

        manager._gpu_telemetry_accumulator = _UnexpectedAccumulator()
        manager._server_metrics_accumulator = _UnexpectedAccumulator()

        results = await RecordsManager._build_phase_profile_results(
            manager, CreditPhase.PROFILING, cancelled=False
        )

        assert results is not None
        assert results[0].telemetry_results is None
        assert results[0].server_metrics_results is None
        assert results[0].telemetry_warnings == []
        assert results[0].server_metrics_warnings == []


class TestRecordsManagerTimeslice:
    """ProfileResults stores accumulator-backed timeslices."""

    def _timeslices(self, metric_result: MetricResult) -> list[TimesliceResult]:
        return [
            TimesliceResult(
                start_ns=1_000_000_000,
                end_ns=2_000_000_000,
                metric_results={metric_result.tag: metric_result},
            ),
            TimesliceResult(
                start_ns=2_000_000_000,
                end_ns=3_000_000_000,
                metric_results={metric_result.tag: metric_result},
            ),
        ]

    def test_process_records_result_with_both_records_and_timeslices(self) -> None:
        metric_result = MetricResult(
            tag="request_latency",
            header="Request Latency",
            unit="ms",
            avg=100.0,
            count=10,
        )

        result = ProcessRecordsResult(
            results=ProfileResults(
                records=[metric_result, metric_result],
                timeslices=self._timeslices(metric_result),
                completed=2,
                start_ns=1_000_000_000,
                end_ns=2_000_000_000,
            )
        )

        assert result.results.records is not None
        assert len(result.results.records) == 2
        assert result.results.timeslices is not None
        assert len(result.results.timeslices) == 2

    def test_profile_results_serialization_with_timeslices(self) -> None:
        metric_result = MetricResult(
            tag="request_latency",
            header="Request Latency",
            unit="ms",
            avg=100.0,
            count=10,
        )
        profile_results = ProfileResults(
            records=[metric_result],
            timeslices=self._timeslices(metric_result),
            completed=1,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
        )

        result_dict = profile_results.model_dump()

        assert "records" in result_dict
        assert "timeslices" in result_dict
        assert "timeslice_metric_results" not in result_dict
        assert len(result_dict["timeslices"]) == 2


def _create_credit_phase_stats() -> CreditPhaseStats:
    return CreditPhaseStats(
        phase=CreditPhase.PROFILING,
        start_ns=1_000_000_000,
        sent_end_ns=2_000_000_000,
        requests_end_ns=3_000_000_000,
        total_expected_requests=64,
        expected_duration_sec=60.0,
        expected_grace_period_sec=30.0,
        requests_sent=64,
        requests_completed=64,
        requests_cancelled=0,
        request_errors=0,
        sent_sessions=64,
        completed_sessions=64,
        cancelled_sessions=0,
        total_session_turns=64,
    )


def _create_manager_for_timing_dispatch() -> RecordsManager:
    manager = RecordsManager.__new__(RecordsManager)
    # Built via __new__, so __init__ never ran. The stall watchdog indexes
    # these by phase_index, which needs the containers to already exist.
    manager._latest_profiling_credit_stats = {}
    manager._progress_stall_last_total = {}
    manager._progress_stall_since = {}
    manager._progress_stall_triggered = False
    manager._dataset_configured_event = asyncio.Event()
    manager._dataset_configured_event.set()
    manager._records_tracker = MagicMock()
    manager._error_tracker = MagicMock()
    manager._complete_credit_phases = set()
    manager._phase_branch_stats = {}
    manager._latest_branch_stats = None
    manager._dispatch_record = AsyncMock(return_value=[])
    manager.info = MagicMock()
    manager.notice = MagicMock()
    manager.debug = MagicMock()
    manager.trace = MagicMock()
    manager.is_enabled_for = MagicMock(return_value=False)
    manager._handle_all_records_received = AsyncMock()
    manager._publish_processing_stats = AsyncMock()
    manager._credits_complete_received = False
    manager._all_records_received_phases = set()
    manager._warned_missing_cache_reporting = False
    manager._failed_request_threshold = None
    manager._failed_request_thresholds = {}
    manager._failed_request_grace_floors = {}
    manager._failed_request_abort_triggered = False
    manager._skipped_context_overflow_counts_by_phase = {
        CreditPhase.WARMUP: 0,
        CreditPhase.PROFILING: 0,
    }
    # Built via __new__, so TaskManagerMixin.__init__ never ran. The
    # failed-request self-abort path calls execute_async, which needs `tasks`.
    manager.tasks = set()
    manager._cancel_finalize_task = None
    manager._on_profile_cancel_command = AsyncMock()
    return manager


def _metric_records_message(
    phase: CreditPhase = CreditPhase.PROFILING,
    phase_index: int | None = None,
    profiling_index: int | None = None,
) -> RecordsMessage:
    metadata = MetricRecordMetadata(
        session_num=17,
        conversation_id="conv-2026-05-14-race",
        turn_index=0,
        request_start_ns=1_000_000_000,
        request_end_ns=1_250_000_000,
        worker_id="worker-a100-03",
        record_processor_id="record-processor-rp-7f2a",
        benchmark_phase=phase,
        phase_index=phase_index,
        profiling_index=profiling_index,
    )
    return RecordsMessage(
        service_id="record-processor-rp-7f2a",
        metadata=metadata,
        records=[
            MetricRecordsData(
                metadata=metadata, metrics={"request_latency": 250_000_000}
            )
        ],
    )


class TestRecordsManagerTimingDispatch:
    @pytest.mark.asyncio
    async def test_all_records_received_publishes_terminal_progress_once(self) -> None:
        """A duplicate completion signal must not republish terminal progress."""
        manager = _create_manager_for_timing_dispatch()
        progress = MagicMock()
        overall = MagicMock()
        manager._records_tracker.create_overall_worker_stats.return_value = overall
        manager._records_tracker.create_progress_stats_for_phase.return_value = [
            progress
        ]

        await manager._handle_all_records_received_once(CreditPhase.PROFILING)
        await manager._handle_all_records_received_once(CreditPhase.PROFILING)

        manager._publish_processing_stats.assert_awaited_once_with(progress, overall)
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_on_credit_phase_start_dispatches_timing_snapshot(self) -> None:
        manager = _create_manager_for_timing_dispatch()
        stats = _create_credit_phase_stats()
        message = CreditPhaseStartMessage(
            service_id="timing-manager",
            stats=stats,
            config=CreditPhaseConfig(
                phase=CreditPhase.PROFILING,
                timing_mode=TimingMode.REQUEST_RATE,
            ),
        )

        await manager._on_credit_phase_start(message)

        manager._records_tracker.update_phase_info.assert_called_once_with(stats)
        manager._dispatch_record.assert_awaited_once_with(stats, warn_if_unrouted=False)

    @pytest.mark.asyncio
    async def test_on_credit_phase_progress_dispatches_timing_snapshot(self) -> None:
        manager = _create_manager_for_timing_dispatch()
        stats = _create_credit_phase_stats()

        await manager._on_credit_phase_progress(
            CreditPhaseProgressMessage(service_id="timing-manager", stats=stats)
        )

        manager._records_tracker.update_phase_info.assert_called_once_with(stats)
        manager._dispatch_record.assert_awaited_once_with(stats, warn_if_unrouted=False)

    @pytest.mark.asyncio
    async def test_on_credit_phase_sending_complete_dispatches_timing_snapshot(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        stats = _create_credit_phase_stats().model_copy(
            update={"final_requests_sent": 64}
        )

        await manager._on_credit_phase_sending_complete(
            CreditPhaseSendingCompleteMessage(
                service_id="timing-manager",
                stats=stats,
            )
        )

        manager._records_tracker.update_phase_info.assert_called_once_with(stats)
        manager._dispatch_record.assert_awaited_once_with(stats, warn_if_unrouted=False)

    @pytest.mark.asyncio
    async def test_on_credit_phase_complete_dispatches_timing_snapshot(self) -> None:
        manager = _create_manager_for_timing_dispatch()
        stats = _create_credit_phase_stats().model_copy(
            update={"final_requests_completed": 64}
        )
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = False
        manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
            total_records=64,
            final_requests_completed=64,
        )

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(service_id="timing-manager", stats=stats)
        )

        manager._records_tracker.update_phase_info.assert_called_once_with(stats)
        manager._dispatch_record.assert_awaited_once_with(stats, warn_if_unrouted=False)

    @pytest.mark.asyncio
    async def test_on_credit_phase_complete_with_pending_final_count_does_not_raise(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        stats = _create_credit_phase_stats().model_copy(
            update={"final_requests_completed": None}
        )
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = False
        manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
            total_records=10,
            final_requests_completed=None,
        )

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(service_id="timing-manager", stats=stats)
        )

        manager._records_tracker.update_phase_info.assert_called_once_with(stats)
        manager._dispatch_record.assert_awaited_once_with(stats, warn_if_unrouted=False)
        manager._handle_all_records_received.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_on_metric_records_records_complete_before_phase_complete_defers_finalization(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = True
        manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
            total_records=64,
            final_requests_completed=64,
        )

        await manager._on_records(_metric_records_message())

        manager._records_tracker.update_from_request.assert_called_once()
        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_not_called()
        manager._handle_all_records_received.assert_not_awaited()

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=_create_credit_phase_stats().model_copy(
                    update={"final_requests_completed": 64}
                ),
            )
        )

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_not_called()
        manager._handle_all_records_received.assert_not_awaited()

        await manager._on_credits_complete(
            CreditsCompleteMessage(service_id="timing-manager")
        )

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_on_credits_complete_before_phase_complete_defers_finalization(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = True
        manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
            total_records=64,
            final_requests_completed=64,
        )

        await manager._on_credits_complete(
            CreditsCompleteMessage(service_id="timing-manager")
        )

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_not_called()
        manager._handle_all_records_received.assert_not_awaited()

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=_create_credit_phase_stats().model_copy(
                    update={"final_requests_completed": 64}
                ),
            )
        )

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_on_metric_records_after_phase_complete_finalization_observes_branch_stats(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        branch_stats = BranchStats(children_spawned=3, parents_resumed=1)
        observed_branch_stats: list[BranchStats | None] = []

        async def _record_branch_stats_at_finalization(phase: CreditPhase) -> None:
            assert phase == CreditPhase.PROFILING
            observed_branch_stats.append(manager._latest_branch_stats)

        manager._handle_all_records_received = AsyncMock(
            side_effect=_record_branch_stats_at_finalization
        )
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = False
        manager._records_tracker.create_stats_for_phase.return_value = MagicMock(
            total_records=63,
            final_requests_completed=64,
        )

        await manager._on_credit_phase_complete(
            CreditPhaseCompleteMessage(
                service_id="timing-manager",
                stats=_create_credit_phase_stats().model_copy(
                    update={"final_requests_completed": 64}
                ),
                branch_stats=branch_stats,
            )
        )

        assert manager._latest_branch_stats is branch_stats
        manager._handle_all_records_received.assert_not_awaited()

        manager._records_tracker.check_and_set_all_records_received_for_phase.reset_mock()
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = True

        await manager._on_records(_metric_records_message())

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_not_called()
        manager._handle_all_records_received.assert_not_awaited()

        await manager._on_credits_complete(
            CreditsCompleteMessage(service_id="timing-manager")
        )

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )
        assert observed_branch_stats == [branch_stats]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event_order",
        [
            ("phase_complete", "metric_record", "credits_complete"),
            ("phase_complete", "credits_complete", "metric_record"),
            ("metric_record", "phase_complete", "credits_complete"),
            ("metric_record", "credits_complete", "phase_complete"),
            ("credits_complete", "phase_complete", "metric_record"),
            ("credits_complete", "metric_record", "phase_complete"),
        ],
    )
    async def test_finalization_runs_once_for_all_terminal_event_orders(
        self, event_order: tuple[str, str, str]
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker = RecordsTracker()
        phase_complete = CreditPhaseCompleteMessage(
            service_id="timing-manager",
            stats=_create_credit_phase_stats().model_copy(
                update={"final_requests_completed": 1}
            ),
        )
        credits_complete = CreditsCompleteMessage(service_id="timing-manager")
        metric_record = _metric_records_message()

        for event in event_order:
            if event == "phase_complete":
                await manager._on_credit_phase_complete(phase_complete)
            elif event == "credits_complete":
                await manager._on_credits_complete(credits_complete)
            else:
                await manager._on_records(metric_record)

        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_finalization_runs_when_final_record_arrives_during_phase_complete_dispatch(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker = RecordsTracker()
        timing_dispatch_started = asyncio.Event()
        release_timing_dispatch = asyncio.Event()

        async def _block_timing_dispatch(record, **_kwargs) -> list[BaseException]:
            if isinstance(record, CreditPhaseStats):
                timing_dispatch_started.set()
                await release_timing_dispatch.wait()
            return []

        manager._dispatch_record = AsyncMock(side_effect=_block_timing_dispatch)
        phase_complete_task = asyncio.create_task(
            manager._on_credit_phase_complete(
                CreditPhaseCompleteMessage(
                    service_id="timing-manager",
                    stats=_create_credit_phase_stats().model_copy(
                        update={"final_requests_completed": 1}
                    ),
                )
            )
        )
        await timing_dispatch_started.wait()

        await manager._on_records(_metric_records_message())
        manager._handle_all_records_received.assert_not_awaited()

        release_timing_dispatch.set()
        await phase_complete_task

        manager._handle_all_records_received.assert_not_awaited()

        await manager._on_credits_complete(
            CreditsCompleteMessage(service_id="timing-manager")
        )

        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_dispatch_errors_still_update_tracker_and_converge_barrier(
        self,
    ) -> None:
        manager = _create_manager_for_timing_dispatch()
        manager._dispatch_record = AsyncMock(
            return_value=[RuntimeError("handler boom")]
        )
        manager._complete_credit_phases = {CreditPhase.PROFILING}
        manager._credits_complete_received = True
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = True

        await manager._on_records(_metric_records_message())

        manager._records_tracker.update_from_request.assert_called_once()
        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )

    @pytest.mark.asyncio
    async def test_failed_request_abort_counts_indexed_named_phase_records(
        self,
    ) -> None:
        """The abort ratio must read indexed records instead of an empty orphan."""
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker = RecordsTracker()
        manager._failed_request_threshold = 0.2
        manager._failed_request_grace_floor = 10
        manager.service_id = "records-manager"
        manager.warning = MagicMock()
        manager.publish = AsyncMock()
        manager.send_command_to_controller = AsyncMock()
        request_error = ErrorDetails(
            code=500,
            type="ServerError",
            message="inference failed",
        )

        for _ in range(10):
            message = _metric_records_message(phase_index=4)
            message.error = request_error
            await manager._on_records(message)

        assert manager._failed_request_abort_triggered
        manager.send_command_to_controller.assert_awaited_once()
        assert (
            manager.send_command_to_controller.await_args.args[0]
            == CommandType.PROFILE_CANCEL
        )
        assert orjson.loads(
            manager.send_command_to_controller.await_args.kwargs["payload"]
        ) == {
            "origin_service_id": "records-manager",
            "reason": "failed_request_threshold",
            "reason_detail": (
                "10/10 profiling requests failed (100.0%), exceeding the "
                "--failed-request-threshold limit of 20.0%. Check inference "
                "server logs."
            ),
        }
        assert (
            manager._records_tracker.total_records_for_phase(CreditPhase.PROFILING)
            == 10
        )
        assert (
            manager._records_tracker.error_records_for_phase(CreditPhase.PROFILING)
            == 10
        )
        phase_trackers = manager._records_tracker._phase_trackers
        assert (CreditPhase.PROFILING, None) not in phase_trackers

    @pytest.mark.asyncio
    async def test_failed_request_abort_scopes_ratio_to_current_phase(self) -> None:
        """A fully-failed second phase must abort despite a clean first phase.

        ``--failed-request-threshold`` is a per-phase field, so aggregating
        across every profiling-phase instance lets a large healthy phase mask a
        later phase that is failing every request.
        """
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker = RecordsTracker()
        manager._failed_request_threshold = 0.5
        manager._failed_request_grace_floor = 10
        manager.service_id = "records-manager"
        manager.warning = MagicMock()
        manager.publish = AsyncMock()
        manager.send_command_to_controller = AsyncMock()
        request_error = ErrorDetails(
            code=500,
            type="ServerError",
            message="inference failed",
        )

        for _ in range(20):
            await manager._on_records(
                _metric_records_message(phase_index=0, profiling_index=0)
            )
        assert not manager._failed_request_abort_triggered

        for _ in range(12):
            message = _metric_records_message(phase_index=1, profiling_index=1)
            message.error = request_error
            await manager._on_records(message)

        assert manager._failed_request_abort_triggered
        manager.send_command_to_controller.assert_awaited_once()
        assert (
            manager.send_command_to_controller.await_args.args[0]
            == CommandType.PROFILE_CANCEL
        )
        assert orjson.loads(
            manager.send_command_to_controller.await_args.kwargs["payload"]
        ) == {
            "origin_service_id": "records-manager",
            "reason": "failed_request_threshold",
            "reason_detail": (
                "10/10 profiling requests failed (100.0%), exceeding the "
                "--failed-request-threshold limit of 50.0%. Check inference "
                "server logs."
            ),
        }

    @pytest.mark.asyncio
    async def test_failed_request_threshold_read_from_owning_phase(self) -> None:
        """Each profiling phase contributes its own threshold and grace floor."""
        thresholds, grace_floors = (
            records_manager_module.build_failed_request_abort_config(
                [
                    SimpleNamespace(failed_request_threshold=None, concurrency=64),
                    SimpleNamespace(failed_request_threshold=0.5, concurrency=4),
                ]
            )
        )

        assert thresholds == {0: None, 1: 0.5}
        assert grace_floors == {0: 64, 1: 10}

    @pytest.mark.asyncio
    async def test_trailing_named_warmup_defers_profiling_finalization(
        self,
    ) -> None:
        """A ``profiling -> cooldown(warmup)`` run finalizes only after credits complete."""
        manager = _create_manager_for_timing_dispatch()
        manager._records_tracker = RecordsTracker()
        profiling_complete = CreditPhaseCompleteMessage(
            service_id="timing-manager",
            stats=_create_credit_phase_stats().model_copy(
                update={
                    "phase_index": 0,
                    "profiling_index": 0,
                    "phase_name": "measured-load",
                    "phase_kind": "profiling",
                    "final_requests_completed": 1,
                }
            ),
        )
        cooldown_complete = CreditPhaseCompleteMessage(
            service_id="timing-manager",
            stats=_create_credit_phase_stats().model_copy(
                update={
                    "phase": CreditPhase.WARMUP,
                    "phase_index": 1,
                    "profiling_index": None,
                    "phase_name": "cooldown",
                    "phase_kind": "warmup",
                    "final_requests_completed": 1,
                }
            ),
        )

        await manager._on_credit_phase_complete(profiling_complete)
        await manager._on_records(_metric_records_message(phase_index=0))

        finalized_phases = [
            awaited.args[0]
            for awaited in manager._handle_all_records_received.await_args_list
        ]
        assert CreditPhase.PROFILING not in finalized_phases

        await manager._on_credit_phase_complete(cooldown_complete)
        await manager._on_records(
            _metric_records_message(CreditPhase.WARMUP, phase_index=1)
        )

        finalized_phases = [
            awaited.args[0]
            for awaited in manager._handle_all_records_received.await_args_list
        ]
        assert CreditPhase.PROFILING not in finalized_phases

        await manager._on_credits_complete(
            CreditsCompleteMessage(service_id="timing-manager")
        )

        finalized_phases = [
            awaited.args[0]
            for awaited in manager._handle_all_records_received.await_args_list
        ]
        assert finalized_phases[-1] == CreditPhase.PROFILING
        assert finalized_phases.count(CreditPhase.PROFILING) == 1

    @pytest.mark.asyncio
    async def test_on_records_defers_profiling_finalization_until_credits_complete(
        self,
    ) -> None:
        """Profiling results cannot finalize before the run-level terminal signal."""
        manager = _create_manager_for_timing_dispatch()
        manager._complete_credit_phases = {CreditPhase.PROFILING}
        manager._credits_complete_received = False
        manager._records_tracker.check_and_set_all_records_received_for_phase.return_value = True

        await manager._on_records(_metric_records_message())

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_not_called()
        manager._handle_all_records_received.assert_not_awaited()

        manager._credits_complete_received = True
        await manager._on_records(_metric_records_message())

        manager._records_tracker.check_and_set_all_records_received_for_phase.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._handle_all_records_received.assert_awaited_once_with(
            CreditPhase.PROFILING
        )


class TestRecordsManagerErrorAccounting:
    @pytest.mark.parametrize(
        ("worker_errors", "worker_completed", "overflow_skips", "expected_accounting"),
        [
            param(1, 3, 0, "worker_errors=1, response_processing_errors=1, total_errors=2", id="processing-error"),
            param(0, 3, 0, "worker_errors=0, response_processing_errors=2, total_errors=2", id="processing-errors-only"),
            param(2, 3, 0, None, id="worker-errors-only"),
            param(None, 3, 0, None, id="unknown-worker-errors"),
            param(1, None, 0, None, id="unknown-worker-completions"),
            param(1, 4, 0, None, id="missing-records"),
            param(1, 2, 0, None, id="extra-records"),
            param(3, 3, 0, None, id="fewer-record-errors"),
            param(2, 4, 1, "worker_errors=1, response_processing_errors=1, total_errors=2", id="overflow-and-worker-error"),
            param(1, 4, 1, "worker_errors=0, response_processing_errors=2, total_errors=2", id="overflow-and-processing-errors-only"),
            param(3, 5, 2, "worker_errors=1, response_processing_errors=1, total_errors=2", id="multiple-overflow-skips"),
            param(3, 4, 1, None, id="overflow-and-worker-errors-only"),
            param(None, 4, 1, None, id="overflow-and-unknown-worker-errors"),
            param(0, 4, 1, None, id="overflow-exceeds-worker-errors"),
        ],
    )  # fmt: skip
    @pytest.mark.asyncio
    async def test_final_error_accounting_explains_only_reconciled_processing_errors(
        self,
        worker_errors: int | None,
        worker_completed: int | None,
        overflow_skips: int,
        expected_accounting: str | None,
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.info = MagicMock()
        manager.tasks = set()
        manager._finalize_and_process_results = AsyncMock()
        manager._records_tracker = RecordsTracker()
        manager._skipped_context_overflow_counts_by_phase = {}
        manager._complete_credit_phases = set()
        for phase, phase_index, errors in (
            (CreditPhase.WARMUP, 0, 3),
            (CreditPhase.PROFILING, 1, 2),
        ):
            manager._records_tracker.update_phase_info(
                CreditPhaseStats(
                    phase=phase,
                    phase_index=phase_index,
                    final_requests_completed=worker_completed,
                    final_request_errors=worker_errors,
                )
            )
            for index in range(3):
                manager._records_tracker.update_from_request(
                    MetricRecordMetadata(
                        session_num=index,
                        request_start_ns=1,
                        request_end_ns=2,
                        worker_id="worker",
                        record_processor_id="processor",
                        benchmark_phase=phase,
                        phase_index=phase_index,
                    ),
                    ErrorDetails(type="SyntheticError", message="failed")
                    if index < errors
                    else None,
                )
            for index in range(1 if phase == CreditPhase.WARMUP else overflow_skips):
                await manager._handle_context_overflow_skip(
                    RecordsMessage(
                        service_id="processor",
                        metadata=MetricRecordMetadata(
                            session_num=3 + index,
                            request_start_ns=1,
                            request_end_ns=2,
                            worker_id="worker",
                            record_processor_id="processor",
                            benchmark_phase=phase,
                            phase_index=phase_index,
                            context_overflow_skip=True,
                        ),
                        records=[],
                        error=ErrorDetails(type="ContextOverflow", message="overflow"),
                    ),
                    phase,
                )

        await manager._handle_all_records_received(CreditPhase.PROFILING)
        await manager.wait_for_tasks()

        messages = [
            arg() if callable(arg := call.args[0]) else arg
            for call in manager.info.call_args_list
        ]
        assert (
            f"Processed {1 + overflow_skips} valid requests and 2 errors ({3 + overflow_skips} total)."
            in messages
        )
        accounting = [msg for msg in messages if msg.startswith("Error accounting:")]
        assert accounting == (
            [f"Error accounting: {expected_accounting}."]
            if expected_accounting is not None
            else []
        )
        manager._finalize_and_process_results.assert_awaited_once_with(
            phase=CreditPhase.PROFILING, cancelled=False
        )

    @pytest.mark.parametrize(
        ("second_phase_index", "second_worker_errors"),
        [
            param(2, None, id="indexed-unknown"),
            param(None, None, id="unindexed-unknown"),
            param(2, 0, id="indexed-known-zero"),
            param(None, 0, id="unindexed-known-zero"),
            param(2, 1, id="indexed-known-error"),
            param(None, 1, id="unindexed-known-error"),
        ],
    )  # fmt: skip
    @pytest.mark.asyncio
    async def test_error_accounting_requires_all_profiling_worker_error_counts(
        self, second_phase_index: int | None, second_worker_errors: int | None
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.info = MagicMock()
        manager.tasks = set()
        manager._finalize_and_process_results = AsyncMock()
        manager._records_tracker = RecordsTracker()
        manager._skipped_context_overflow_counts_by_phase = {}
        manager._records_tracker.update_phase_info(
            CreditPhaseStats(phase=CreditPhase.WARMUP)
        )
        for phase_index, worker_errors, record_count in (
            (second_phase_index, second_worker_errors, 2),
            (1, 0, 1),
        ):
            manager._records_tracker.update_phase_info(
                CreditPhaseStats(
                    phase=CreditPhase.PROFILING,
                    phase_index=phase_index,
                    final_requests_completed=record_count,
                    final_request_errors=worker_errors,
                )
            )
            for index in range(record_count):
                manager._records_tracker.update_from_request(
                    MetricRecordMetadata(
                        session_num=index,
                        request_start_ns=1,
                        request_end_ns=2,
                        worker_id="worker",
                        record_processor_id="processor",
                        benchmark_phase=CreditPhase.PROFILING,
                        phase_index=phase_index,
                    ),
                    ErrorDetails(type="SyntheticError", message="failed")
                    if phase_index == second_phase_index
                    else None,
                )

        await manager._handle_all_records_received(CreditPhase.PROFILING)
        await manager.wait_for_tasks()

        accounting = [
            call.args[0]
            for call in manager.info.call_args_list
            if isinstance(call.args[0], str)
            and call.args[0].startswith("Error accounting:")
        ]
        assert accounting == (
            [
                f"Error accounting: worker_errors={second_worker_errors}, "
                f"response_processing_errors={2 - second_worker_errors}, total_errors=2."
            ]
            if second_worker_errors is not None
            else []
        )
        aggregate = manager._records_tracker.create_aggregate_stats_for_phase(
            CreditPhase.PROFILING
        )
        assert aggregate.final_request_errors == (second_worker_errors or 0)
        assert aggregate.final_requests_completed == 3
        assert aggregate.success_records == 1
        assert aggregate.error_records == 2


class TestRecordsManagerAnalyzerMetrics:
    @pytest.mark.parametrize(
        ("success_count", "error_count", "cancelled"),
        [
            param(3, 0, False, id="successful"),
            param(3, 1, False, id="mixed"),
            param(0, 3, False, id="errors-only"),
            param(1, 2, True, id="cancelled-partial"),
            param(0, 0, True, id="cancelled-empty"),
        ],
    )  # fmt: skip
    @pytest.mark.asyncio
    async def test_completed_counts_phase_requests_not_metric_summaries(
        self, success_count: int, error_count: int, cancelled: bool
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)

        manager.debug = MagicMock()
        manager.info = MagicMock()
        manager.error = MagicMock()
        manager.exception = MagicMock()
        manager.service_id = "records-manager-test"
        manager._latest_branch_stats = None
        manager._incomplete_reason = None
        manager._dataset_source_sha256 = None
        manager._dataset_source_hf_commit = None
        manager.publish = AsyncMock()
        manager._skipped_context_overflow_counts_by_phase = {
            CreditPhase.WARMUP: 0,
            CreditPhase.PROFILING: 0,
        }

        manager.run = MagicMock()
        manager.run.cfg.gpu_telemetry_disabled = True
        manager.run.cfg.server_metrics_disabled = True
        manager.run.cfg.network_latency.enabled = False
        manager.run.cfg.scenario = None

        summary_metrics = [
            MetricResult(tag="request_latency", header="h", unit="ms", avg=1.0),
            MetricResult(tag="output_token_count", header="h", unit="tokens", avg=2.0),
        ]
        metric_accumulator = MagicMock()
        metric_accumulator.summarize = AsyncMock(
            return_value=AccumulatorMetricsSummary(
                results={r.tag: r for r in summary_metrics},
            )
        )
        manager._accumulators = {AccumulatorType.METRIC_RESULTS: metric_accumulator}
        manager._metric_record_accumulators = [metric_accumulator]
        manager._stream_exporters = {}
        manager._gpu_telemetry_accumulator = None
        manager._server_metrics_accumulator = None

        analyzer_metrics = [
            MetricResult(tag="total_gpu_power", header="h", unit="W", avg=200.0),
            MetricResult(tag="total_gpu_energy", header="h", unit="J", avg=1000.0),
            MetricResult(
                tag="output_tokens_per_joule", header="h", unit="tokens/J", avg=0.002
            ),
        ]
        stub_analyzer = MagicMock()
        stub_analyzer.analyze = AsyncMock(return_value=analyzer_metrics)
        manager._analyzers = [
            LoadedAnalyzer(
                analyzer=stub_analyzer,
                required_accumulators=[],
                required_summaries=[],
            )
        ]
        manager._run_analyzers = RecordsManager._run_analyzers.__get__(manager)

        manager._records_tracker = RecordsTracker()
        manager._records_tracker.update_phase_info(
            CreditPhaseStats(
                phase=CreditPhase.PROFILING,
                start_ns=1_000_000_000,
                requests_end_ns=2_000_000_000,
            )
        )
        for phase, successes, errors in (
            (CreditPhase.WARMUP, 5, 1),
            (CreditPhase.PROFILING, success_count, error_count),
        ):
            for index in range(successes + errors):
                manager._records_tracker.update_from_request(
                    MetricRecordMetadata(
                        session_num=index,
                        request_start_ns=1_000_000_000,
                        request_end_ns=2_000_000_000,
                        worker_id="worker",
                        record_processor_id="processor",
                        benchmark_phase=phase,
                    ),
                    None
                    if index < successes
                    else ErrorDetails(code=500, type="ServerError", message="failed"),
                )
        manager._error_tracker = MagicMock()
        manager._error_tracker.get_error_summary_for_phase.return_value = []

        manager._process_results_lock = asyncio.Lock()
        manager._processed_results = {}
        manager._finalize_record_processor_artifacts = AsyncMock()
        manager._await_telemetry_ingest_complete = AsyncMock(return_value=[])

        result = await manager._process_results(
            CreditPhase.PROFILING, cancelled=cancelled
        )

        assert result.results.completed == success_count + error_count
        assert result.results.successful_request_count == success_count
        assert result.results.error_request_count == error_count
        assert result.results.was_cancelled is cancelled
        assert result.results.is_complete is not cancelled
        assert len(result.results.records) == len(summary_metrics) + len(
            analyzer_metrics
        )
        assert {r.tag for r in result.results.records} == {
            "request_latency",
            "output_token_count",
            "total_gpu_power",
            "total_gpu_energy",
            "output_tokens_per_joule",
        }
        stub_analyzer.analyze.assert_awaited_once()
        manager._finalize_record_processor_artifacts.assert_awaited_once()


class TestRecordsManagerArtifactFinalization:
    @pytest.mark.asyncio
    async def test_profile_cancel_waits_for_artifact_barrier(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.service_id = "records-manager-test"
        manager.warning = MagicMock()
        manager.debug = MagicMock()
        manager.info = MagicMock()
        manager._records_tracker = MagicMock()
        manager.run = SimpleNamespace(
            cfg=SimpleNamespace(runtime=SimpleNamespace(service_run_type="kubernetes"))
        )
        manager._process_results_lock = asyncio.Lock()
        manager._processed_results = {}
        manager._finalize_record_processor_artifacts = AsyncMock(
            side_effect=RuntimeError("artifact barrier failed")
        )

        with pytest.raises(RuntimeError, match="artifact barrier failed"):
            await manager._on_profile_cancel_command(
                Command(cid="c-1", cmd=CommandType.PROFILE_CANCEL)
            )

        manager._records_tracker.mark_phase_cancelled.assert_called_once_with(
            CreditPhase.PROFILING
        )
        manager._finalize_record_processor_artifacts.assert_awaited_once()


class TestMidRunCacheReportingHint:
    """MetricsAccumulator warns once when usage lacks prompt-cache read tokens."""

    def _accumulator(self) -> MetricsAccumulator:
        accumulator = MetricsAccumulator.__new__(MetricsAccumulator)
        accumulator.warning = MagicMock()
        accumulator._warned_missing_cache_reporting = False
        return accumulator

    def test_warns_once_on_first_qualifying_record(self) -> None:
        accumulator = self._accumulator()
        record_data = SimpleNamespace(metrics={"usage_prompt_tokens": 1024})
        accumulator._maybe_hint_missing_cache_reporting(record_data)
        accumulator._maybe_hint_missing_cache_reporting(record_data)
        accumulator.warning.assert_called_once_with(CACHE_REPORTING_HINT)

    def test_no_warning_when_cache_reported(self) -> None:
        accumulator = self._accumulator()
        record_data = SimpleNamespace(
            metrics={"usage_prompt_tokens": 1024, "usage_prompt_cache_read_tokens": 0}
        )
        accumulator._maybe_hint_missing_cache_reporting(record_data)
        accumulator.warning.assert_not_called()

    def test_no_warning_when_usage_absent(self) -> None:
        accumulator = self._accumulator()
        record_data = SimpleNamespace(metrics={"output_sequence_length": 32})
        accumulator._maybe_hint_missing_cache_reporting(record_data)
        accumulator.warning.assert_not_called()


class TestRealtimeUpdateGate:
    def _manager(self) -> RecordsManager:
        manager = RecordsManager.__new__(RecordsManager)
        manager._previous_realtime_records = None
        manager._previous_realtime_server_snapshot = None
        return manager

    def test_first_tick_is_an_update(self) -> None:
        m = self._manager()
        assert m._has_realtime_update(0, {}) is True

    def test_record_count_change_triggers_update(self) -> None:
        m = self._manager()
        m._previous_realtime_records = 10
        m._previous_realtime_server_snapshot = {"kv_cache_usage_pct": 50.0}
        assert m._has_realtime_update(11, {"kv_cache_usage_pct": 50.0}) is True

    def test_server_metric_change_triggers_update_even_with_static_records(
        self,
    ) -> None:
        m = self._manager()
        m._previous_realtime_records = 10
        m._previous_realtime_server_snapshot = {"kv_cache_usage_pct": 50.0}
        assert m._has_realtime_update(10, {"kv_cache_usage_pct": 72.0}) is True

    def test_no_change_skips_update(self) -> None:
        m = self._manager()
        m._previous_realtime_records = 10
        m._previous_realtime_server_snapshot = {"kv_cache_usage_pct": 50.0}
        assert m._has_realtime_update(10, {"kv_cache_usage_pct": 50.0}) is False


class _DatasetAwareHandler:
    def __init__(self) -> None:
        self.metadata = None

    def on_dataset_configured(self, metadata) -> None:
        self.metadata = metadata


class TestRecordsManagerDatasetConfiguredBarrier:
    @pytest.mark.asyncio
    async def test_on_dataset_configured_sets_event_and_notifies_handlers(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._dataset_configured_event = asyncio.Event()
        acc = _DatasetAwareHandler()
        exp = _DatasetAwareHandler()
        manager._accumulators = {AccumulatorType.METRIC_RESULTS: acc}
        manager._stream_exporters = {MagicMock(): exp}
        message = MagicMock()
        message.metadata = SimpleNamespace(
            task="accuracy", source_sha256=None, source_hf_commit=None
        )

        await manager._on_dataset_configured(message)

        assert manager._dataset_configured_event.is_set()
        assert acc.metadata == message.metadata
        assert exp.metadata == message.metadata

    @pytest.mark.asyncio
    async def test_on_metric_records_waits_for_dataset_configured(self) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager._dataset_configured_event = asyncio.Event()
        manager.is_enabled_for = MagicMock(return_value=False)
        manager._records_tracker = MagicMock()
        manager._error_tracker = MagicMock()
        manager._complete_credit_phases = set()
        manager._dispatch_record = AsyncMock(
            side_effect=RuntimeError("REACHED_PROCESSING")
        )
        manager._warned_missing_cache_reporting = False
        message = _metric_records_message()

        task = asyncio.create_task(manager._on_records(message))
        for _ in range(3):
            await asyncio.sleep(0)

        assert not task.done()
        manager._dispatch_record.assert_not_called()

        manager._dataset_configured_event.set()
        with pytest.raises(RuntimeError, match="REACHED_PROCESSING"):
            await asyncio.wait_for(task, timeout=1.0)

    @pytest.mark.asyncio
    async def test_on_metric_records_fails_run_on_config_timeout(
        self, monkeypatch
    ) -> None:
        manager = RecordsManager.__new__(RecordsManager)
        manager.service_id = "rm-test"
        manager._dataset_configured_event = asyncio.Event()
        manager.is_enabled_for = MagicMock(return_value=False)
        manager.publish = AsyncMock()
        manager._kill = AsyncMock()
        manager._dispatch_record = AsyncMock()
        message = _metric_records_message()

        async def _raise_timeout(coro, *args, **kwargs):
            coro.close()
            raise TimeoutError

        monkeypatch.setattr(
            "aiperf.records.dataset_gate.asyncio.wait_for", _raise_timeout
        )

        await manager._on_records(message)

        manager._kill.assert_awaited_once()
        published = manager.publish.await_args.args[0]
        assert isinstance(published, BaseServiceErrorMessage)
        # ... and the record is not processed.
        manager._dispatch_record.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_abort_request_clears_the_latch_so_a_later_record_retries() -> (
    None
):
    """A cancel that never left the process must not look like one in flight.

    ``_failed_request_abort_triggered`` is set before the request goes out, so
    leaving it set after a failed send would suppress every later attempt and
    the run would keep going past its own failure threshold in silence.
    """
    manager = _create_manager_for_timing_dispatch()
    manager._failed_request_threshold = 0.2
    manager._failed_request_grace_floor = 1
    manager.warning = MagicMock()
    manager._records_tracker.total_records_for_phase.return_value = 10
    manager._records_tracker.error_records_for_phase.return_value = 10
    manager._request_profile_cancel = AsyncMock(return_value=False)

    await RecordsManager._maybe_trigger_failed_request_abort(
        manager, CreditPhase.PROFILING, phase_index=0, profiling_index=0
    )

    manager._request_profile_cancel.assert_awaited_once()
    assert manager._failed_request_abort_triggered is False, (
        "a cancel that could not be sent must leave the abort retryable"
    )
