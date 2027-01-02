# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from pytest import param

from aiperf.common.constants import GOOD_REQUEST_COUNT_TAG
from aiperf.common.enums import MetricFlags, MetricType
from aiperf.metrics.metric_registry import MetricRegistry
from aiperf.metrics.types.error_request_count import ErrorRequestCountMetric
from aiperf.metrics.types.output_sequence_length_metric import (
    OutputSequenceLengthMetric,
)
from aiperf.metrics.types.replay_sched_lag_metrics import (
    ReplaySchedDegradedMetric,
    ReplaySchedLagP50Metric,
    ReplaySchedLagP90Metric,
    ReplaySchedLagP99Metric,
    ReplaySendScheduleOffsetMetric,
)
from aiperf.metrics.types.request_count_metric import RequestCountMetric
from aiperf.metrics.types.request_latency_metric import RequestLatencyMetric
from aiperf.metrics.types.request_throughput_metric import RequestThroughputMetric
from aiperf.metrics.types.usage_diff_metrics import UsageDiscrepancyCountMetric
from aiperf.metrics.types.usage_metrics import UsageCompletionTokensMetric
from aiperf.plugin.enums import EndpointType
from aiperf.post_processors.base_metrics_processor import BaseMetricsProcessor
from tests.unit.post_processors.conftest import (
    setup_mock_registry_for_metrics,
)


class TestBaseMetricsProcessor:
    """Test cases for BaseMetricsProcessor."""

    def test_initialization(self, mock_run) -> None:
        """Test processor initialization stores the run."""
        processor = BaseMetricsProcessor(mock_run)
        assert processor.run is mock_run

    @pytest.mark.parametrize(
        "endpoint_type,streaming,expected_supported_flags",
        [
            # Completions endpoint - supports tokens but streaming disabled
            (EndpointType.COMPLETIONS, False, [MetricFlags.PRODUCES_TOKENS_ONLY]),
            # Completions with streaming enabled - supports tokens and streaming
            (
                EndpointType.COMPLETIONS,
                True,
                [MetricFlags.PRODUCES_TOKENS_ONLY, MetricFlags.STREAMING_ONLY],
            ),
            # Embeddings endpoint - no tokens or streaming
            (EndpointType.EMBEDDINGS, False, []),
            # Chat endpoint without streaming - supports tokens, audio, and images but not streaming
            (
                EndpointType.CHAT,
                False,
                [
                    MetricFlags.PRODUCES_TOKENS_ONLY,
                    MetricFlags.SUPPORTS_AUDIO_ONLY,
                    MetricFlags.SUPPORTS_IMAGE_ONLY,
                ],
            ),
            # Chat endpoint with streaming - supports all capabilities
            (
                EndpointType.CHAT,
                True,
                [
                    MetricFlags.PRODUCES_TOKENS_ONLY,
                    MetricFlags.STREAMING_ONLY,
                    MetricFlags.SUPPORTS_AUDIO_ONLY,
                    MetricFlags.SUPPORTS_IMAGE_ONLY,
                ],
            ),
        ],
    )
    def test_get_filters(
        self,
        mock_run,
        endpoint_type: EndpointType,
        streaming: bool,
        expected_supported_flags: list[MetricFlags],
    ) -> None:
        """Test filter generation based on endpoint capabilities."""
        mock_run.cfg.endpoint.type = endpoint_type
        mock_run.cfg.endpoint.streaming = streaming

        processor = BaseMetricsProcessor(mock_run)
        required_flags, disallowed_flags = processor.get_filters()

        assert required_flags == MetricFlags.NONE

        # Check that expected supported flags are NOT in disallowed flags
        for supported_flag in expected_supported_flags:
            assert not (disallowed_flags & supported_flag), (
                f"Expected supported flag {supported_flag} should not be disallowed"
            )

    @pytest.mark.parametrize(
        "endpoint_type",
        [
            EndpointType.EMBEDDINGS,
            EndpointType.NIM_RANKINGS,
            EndpointType.IMAGE_GENERATION,
        ],
    )
    def test_setup_metrics_no_output_tokens_on_non_token_endpoints(
        self, mock_run, endpoint_type: EndpointType
    ) -> None:
        """Dependencies are added back after flag filtering, so a selected metric
        must not pull OSL into a run on an endpoint that generates no tokens.
        """
        mock_run.cfg.endpoint.type = endpoint_type

        tags = {
            metric.tag
            for metric in BaseMetricsProcessor(mock_run)._setup_metrics(
                MetricType.RECORD, MetricType.AGGREGATE, exclude_error_metrics=True
            )
        }

        assert OutputSequenceLengthMetric.tag not in tags
        assert UsageCompletionTokensMetric.tag not in tags

    def test_setup_metrics_keeps_usage_discrepancy_count_on_token_endpoints(
        self, mock_run
    ) -> None:
        mock_run.cfg.endpoint.type = EndpointType.CHAT

        tags = {
            metric.tag
            for metric in BaseMetricsProcessor(mock_run)._setup_metrics(
                MetricType.RECORD, MetricType.AGGREGATE, exclude_error_metrics=True
            )
        }

        assert UsageDiscrepancyCountMetric.tag in tags

    def test_setup_metrics_basic(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ) -> None:
        """Test basic metric setup."""
        metric_types = [RequestLatencyMetric, RequestCountMetric]
        metric_tags = setup_mock_registry_for_metrics(
            mock_metric_registry, metric_types
        )

        processor = BaseMetricsProcessor(mock_run)
        metrics = processor._setup_metrics(MetricType.RECORD, MetricType.AGGREGATE)

        assert len(metrics) == len(metric_tags)
        assert metrics[0].tag == RequestLatencyMetric.tag
        assert metrics[1].tag == RequestCountMetric.tag

        expected_required = MetricFlags.NONE
        expected_disallowed = (
            MetricFlags.SUPPORTS_AUDIO_ONLY
            | MetricFlags.SUPPORTS_IMAGE_ONLY
            | MetricFlags.SUPPORTS_VIDEO_ONLY
            | MetricFlags.PRODUCES_VIDEO_ONLY
            | MetricFlags.PRODUCES_AUDIO_ONLY
            | MetricFlags.STREAMING_ONLY
            | MetricFlags.FIXED_SCHEDULE_ONLY
            | MetricFlags.GOODPUT
            | MetricFlags.EXPERIMENTAL
        )

        # Verify registry calls
        mock_metric_registry.tags_applicable_to.assert_called_once_with(
            expected_required,
            expected_disallowed,
            MetricType.RECORD,
            MetricType.AGGREGATE,
        )
        mock_metric_registry.create_dependency_order_for.assert_called_once_with(
            metric_tags
        )

    @pytest.mark.parametrize(
        "error_metrics_only,exclude_error_metrics,expected_required,expected_disallowed",
        [
            # Test error_metrics_only=True
            (
                True,
                False,
                MetricFlags.ERROR_ONLY,
                MetricFlags.SUPPORTS_AUDIO_ONLY
                | MetricFlags.SUPPORTS_IMAGE_ONLY
                | MetricFlags.SUPPORTS_VIDEO_ONLY
                | MetricFlags.PRODUCES_VIDEO_ONLY
                | MetricFlags.PRODUCES_AUDIO_ONLY
                | MetricFlags.STREAMING_ONLY
                | MetricFlags.FIXED_SCHEDULE_ONLY
                | MetricFlags.GOODPUT,
            ),
            # Test exclude_error_metrics=True
            (
                False,
                True,
                MetricFlags.NONE,
                MetricFlags.SUPPORTS_AUDIO_ONLY
                | MetricFlags.SUPPORTS_IMAGE_ONLY
                | MetricFlags.SUPPORTS_VIDEO_ONLY
                | MetricFlags.PRODUCES_VIDEO_ONLY
                | MetricFlags.PRODUCES_AUDIO_ONLY
                | MetricFlags.STREAMING_ONLY
                | MetricFlags.FIXED_SCHEDULE_ONLY
                | MetricFlags.ERROR_ONLY
                | MetricFlags.GOODPUT,
            ),
            # Test both flags (error_metrics_only takes precedence)
            (
                True,
                True,
                MetricFlags.ERROR_ONLY,
                MetricFlags.SUPPORTS_AUDIO_ONLY
                | MetricFlags.SUPPORTS_IMAGE_ONLY
                | MetricFlags.SUPPORTS_VIDEO_ONLY
                | MetricFlags.PRODUCES_VIDEO_ONLY
                | MetricFlags.PRODUCES_AUDIO_ONLY
                | MetricFlags.STREAMING_ONLY
                | MetricFlags.FIXED_SCHEDULE_ONLY
                | MetricFlags.GOODPUT,
            ),
        ],
    )
    def test_setup_metrics_error_flag_scenarios(
        self,
        mock_metric_registry: Mock,
        mock_run,
        error_metrics_only: bool,
        exclude_error_metrics: bool,
        expected_required: MetricFlags,
        expected_disallowed: MetricFlags,
    ) -> None:
        """Test metric setup with various error flag combinations."""
        metric_type = (
            ErrorRequestCountMetric if error_metrics_only else RequestLatencyMetric
        )
        metric_tags = setup_mock_registry_for_metrics(
            mock_metric_registry, [metric_type]
        )

        processor = BaseMetricsProcessor(mock_run)
        metrics = processor._setup_metrics(
            MetricType.RECORD,
            error_metrics_only=error_metrics_only,
            exclude_error_metrics=exclude_error_metrics,
        )

        assert len(metrics) == len(metric_tags)
        assert isinstance(metrics[0], metric_type)

        mock_metric_registry.tags_applicable_to.assert_called_once_with(
            expected_required,
            expected_disallowed | MetricFlags.EXPERIMENTAL,
            MetricType.RECORD,
        )

    def test_setup_metrics_empty_result(
        self, mock_metric_registry: Mock, mock_run
    ) -> None:
        """Test metric setup when no applicable metrics found."""
        processor = BaseMetricsProcessor(mock_run)
        metrics = processor._setup_metrics(MetricType.RECORD)

        assert metrics == []

    def test_setup_metrics_multiple_types(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ) -> None:
        """Test metric setup with multiple metric types."""
        metric_tags = setup_mock_registry_for_metrics(
            mock_metric_registry,
            [
                RequestLatencyMetric,
                RequestCountMetric,
                RequestThroughputMetric,
            ],
        )

        processor = BaseMetricsProcessor(mock_run)
        metrics = processor._setup_metrics(
            MetricType.RECORD, MetricType.AGGREGATE, MetricType.DERIVED
        )

        assert len(metrics) == len(metric_tags)

        mock_metric_registry.tags_applicable_to.assert_called_once_with(
            MetricFlags.NONE,
            MetricFlags.SUPPORTS_AUDIO_ONLY
            | MetricFlags.SUPPORTS_IMAGE_ONLY
            | MetricFlags.SUPPORTS_VIDEO_ONLY
            | MetricFlags.PRODUCES_VIDEO_ONLY
            | MetricFlags.PRODUCES_AUDIO_ONLY
            | MetricFlags.STREAMING_ONLY
            | MetricFlags.FIXED_SCHEDULE_ONLY
            | MetricFlags.GOODPUT
            | MetricFlags.EXPERIMENTAL,
            MetricType.RECORD,
            MetricType.AGGREGATE,
            MetricType.DERIVED,
        )

    def test_setup_metrics_disallows_goodput_flag_when_no_slos(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ):
        mock_run.cfg.slos = None

        mock_metric_registry.tags_applicable_to.return_value = set()
        processor = BaseMetricsProcessor(mock_run)
        processor._setup_metrics(MetricType.RECORD)
        required_flags = mock_metric_registry.tags_applicable_to.call_args[0][0]
        disallowed_flags = mock_metric_registry.tags_applicable_to.call_args[0][1]

        assert required_flags == MetricFlags.NONE
        assert disallowed_flags & MetricFlags.GOODPUT

    def test_setup_metrics_calls_set_slos(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ):
        mock_run.cfg.slos = {"request_latency": 250.0}

        supported = {GOOD_REQUEST_COUNT_TAG, "request_latency"}
        mock_metric_registry.tags_applicable_to.return_value = supported
        mock_metric_registry.create_dependency_order_for.return_value = [
            "request_latency",
            GOOD_REQUEST_COUNT_TAG,
        ]

        GoodReqCountClass = type("GoodReqCountClass", (), {})
        GoodReqCountClass.set_slos = Mock()
        mock_metric_registry.get_class.return_value = GoodReqCountClass

        def _get_instance(tag):
            m = Mock()
            m.tag = tag
            return m

        mock_metric_registry.get_instance.side_effect = _get_instance

        processor = BaseMetricsProcessor(mock_run)
        metrics = processor._setup_metrics(MetricType.RECORD)

        GoodReqCountClass.set_slos.assert_called_once_with({"request_latency": 250.0})
        assert [m.tag for m in metrics] == ["request_latency", GOOD_REQUEST_COUNT_TAG]

    def test_setup_metrics_raises_runtimeerror_when_set_slos_invalid(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ):
        mock_run.cfg.slos = {"unknown_metric": 123.0}

        mock_metric_registry.tags_applicable_to.return_value = {GOOD_REQUEST_COUNT_TAG}
        mock_metric_registry.create_dependency_order_for.return_value = [
            GOOD_REQUEST_COUNT_TAG
        ]

        class GoodReqCountInvalidSLO:
            @classmethod
            def set_slos(cls, _):
                raise ValueError("Unknown metric tag(s) in --goodput: unknown_metric")

        mock_metric_registry.get_class.return_value = GoodReqCountInvalidSLO

        with pytest.raises(RuntimeError, match="Invalid --goodput:"):
            BaseMetricsProcessor(mock_run)._setup_metrics(MetricType.RECORD)

    def test_setup_metrics_raises_when_goodput_slo_tag_not_applicable(
        self,
        mock_metric_registry: Mock,
        mock_run,
    ):
        mock_run.cfg.slos = {"inter_token_latency": 10.0}

        mock_metric_registry.tags_applicable_to.return_value = {GOOD_REQUEST_COUNT_TAG}
        mock_metric_registry.create_dependency_order_for.return_value = [
            GOOD_REQUEST_COUNT_TAG
        ]
        GoodReqCountClass = type("GoodReqCountClass", (), {"set_slos": Mock()})
        mock_metric_registry.get_class.return_value = GoodReqCountClass

        with pytest.raises(RuntimeError, match="not applicable"):
            BaseMetricsProcessor(mock_run)._setup_metrics(MetricType.RECORD)

        GoodReqCountClass.set_slos.assert_not_called()


@pytest.fixture
def fixed_schedule_run():
    """BenchmarkRun whose profiling phase replays a fixed schedule."""
    import uuid

    from aiperf.config import BenchmarkConfig, BenchmarkRun

    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["test-model"],
            "endpoint": {
                "type": EndpointType.COMPLETIONS,
                "urls": ["http://localhost:8000/v1"],
                "streaming": False,
            },
            "datasets": [{"name": "default", "type": "synthetic"}],
            "phases": [{"name": "profiling", "type": "fixed_schedule"}],
        }
    )
    return BenchmarkRun(
        benchmark_id=uuid.uuid4().hex,
        cfg=cfg,
        artifact_dir=cfg.artifacts.dir,
        random_seed=None,
        variables={},
    )


class TestFixedScheduleOnlyGating:
    """The replay sched-lag family must activate only for fixed-schedule runs.

    Turn timestamps reach records under every timing mode (a timestamped
    trace swept with --no-fixed-schedule still stamps them), so the
    applicability filter has to gate on the run's timing mode.
    """

    REPLAY_SCHED_TAGS = frozenset(
        {
            ReplaySendScheduleOffsetMetric.tag,
            ReplaySchedLagP50Metric.tag,
            ReplaySchedLagP90Metric.tag,
            ReplaySchedLagP99Metric.tag,
            ReplaySchedDegradedMetric.tag,
        }
    )

    def test_replay_sched_family_inactive_on_non_fixed_schedule_run(
        self, mock_run
    ) -> None:
        processor = BaseMetricsProcessor(mock_run)

        applicable = set(MetricRegistry.tags_applicable_to(*processor.get_filters()))

        assert not (applicable & self.REPLAY_SCHED_TAGS)

    def test_replay_sched_family_active_on_fixed_schedule_run(
        self, fixed_schedule_run
    ) -> None:
        processor = BaseMetricsProcessor(fixed_schedule_run)

        applicable = set(MetricRegistry.tags_applicable_to(*processor.get_filters()))

        assert applicable >= self.REPLAY_SCHED_TAGS


@pytest.mark.parametrize(
    "endpoint_type",
    [
        param(EndpointType.SPEECH, id="speech"),
        param(EndpointType.CHAT, id="chat"),
        param(EndpointType.AUDIO_TRANSCRIPTION, id="audio-transcription"),
    ],
)  # fmt: skip
def test_output_audio_capability_is_independent_of_input_audio(
    mock_run: Mock, endpoint_type: EndpointType
) -> None:
    """Speech enables output-audio metrics while ASR retains input-audio semantics."""
    mock_run.cfg.endpoint.type = endpoint_type
    mock_run.cfg.endpoint.streaming = False
    _, disallowed = BaseMetricsProcessor(mock_run).get_filters()
    if endpoint_type == EndpointType.SPEECH:
        assert not disallowed & MetricFlags.PRODUCES_AUDIO_ONLY
        assert disallowed & MetricFlags.SUPPORTS_AUDIO_ONLY
        assert disallowed & MetricFlags.PRODUCES_TOKENS_ONLY
    else:
        assert disallowed & MetricFlags.PRODUCES_AUDIO_ONLY
