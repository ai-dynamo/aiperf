# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aiperf.common.enums import MetricFlags, MetricOverTimeUnit
from aiperf.common.exceptions import NoMetricValue
from aiperf.metrics.metric_dicts import MetricResultsDict
from aiperf.metrics.types.benchmark_duration_metric import BenchmarkDurationMetric
from aiperf.metrics.types.input_sequence_length_metric import (
    TotalInputSequenceLengthMetric,
)
from aiperf.metrics.types.input_token_throughput_metric import (
    InputTokenThroughputMetric,
)


class TestInputTokenThroughputMetric:
    def test_input_token_throughput_calculation(self) -> None:
        """Test basic throughput calculation: tokens / duration"""
        metric = InputTokenThroughputMetric()

        # 1000 tokens in 2 seconds = 500 tokens/second
        metric_results = MetricResultsDict()
        metric_results[TotalInputSequenceLengthMetric.tag] = 1000
        metric_results[BenchmarkDurationMetric.tag] = (
            2_000_000_000  # 2 seconds in nanoseconds
        )

        result = metric.derive_value(metric_results)
        assert result == 500.0

    def test_input_token_throughput_fractional_duration(self) -> None:
        """Test throughput with fractional duration"""
        metric = InputTokenThroughputMetric()

        # 750 tokens in 1.5 seconds = 500 tokens/second
        metric_results = MetricResultsDict()
        metric_results[TotalInputSequenceLengthMetric.tag] = 750
        metric_results[BenchmarkDurationMetric.tag] = (
            1_500_000_000  # 1.5 seconds in nanoseconds
        )

        result = metric.derive_value(metric_results)
        assert result == 500.0

    def test_input_token_throughput_zero_duration_error(self) -> None:
        """Test error when benchmark duration is zero"""
        metric = InputTokenThroughputMetric()

        metric_results = MetricResultsDict()
        metric_results[TotalInputSequenceLengthMetric.tag] = 1000
        metric_results[BenchmarkDurationMetric.tag] = 0.0

        with pytest.raises(NoMetricValue):
            metric.derive_value(metric_results)

    def test_input_token_throughput_none_duration_error(self) -> None:
        """Test error when benchmark duration is None"""
        metric = InputTokenThroughputMetric()

        metric_results = MetricResultsDict()
        metric_results[TotalInputSequenceLengthMetric.tag] = 1000
        metric_results[BenchmarkDurationMetric.tag] = None

        with pytest.raises(NoMetricValue):
            metric.derive_value(metric_results)

    def test_input_token_throughput_missing_total_isl_error(self) -> None:
        """Test error when total input tokens are missing"""
        metric = InputTokenThroughputMetric()

        metric_results = MetricResultsDict()
        metric_results[BenchmarkDurationMetric.tag] = 2_000_000_000

        with pytest.raises(NoMetricValue):
            metric.derive_value(metric_results)

    def test_input_token_throughput_metric_properties(self) -> None:
        """Test that metric properties are correctly defined"""
        metric = InputTokenThroughputMetric()

        assert metric.tag == "input_token_throughput"
        assert metric.unit == MetricOverTimeUnit.TOKENS_PER_SECOND
        assert metric.has_flags(MetricFlags.LARGER_IS_BETTER)
        assert metric.required_metrics == {
            TotalInputSequenceLengthMetric.tag,
            BenchmarkDurationMetric.tag,
        }
        assert metric.display_order == 805
