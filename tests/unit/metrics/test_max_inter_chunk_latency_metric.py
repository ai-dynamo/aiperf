# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from pytest import param

from aiperf.common.enums import MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.inter_chunk_latency_metric import (
    InterChunkLatencyMetric,
    MaxInterChunkLatencyMetric,
)
from tests.unit.metrics.conftest import create_record, run_simple_metrics_pipeline


class TestMaxInterChunkLatencyMetric:
    @pytest.mark.parametrize(
        "responses, expected",
        [
            param([110, 125], 15, id="single_gap"),
            param([110, 120, 135], 15, id="last_gap_longest"),
            param([100, 120, 125, 135], 20, id="first_gap_longest"),
            param([100, 110, 120], 10, id="equal_gaps"),
        ],
    )  # fmt: skip
    def test_max_inter_chunk_latency_returns_longest_gap(self, responses, expected):
        record = create_record(start_ns=50, responses=responses)

        metric_results = run_simple_metrics_pipeline(
            [record],
            MaxInterChunkLatencyMetric.tag,
        )

        assert metric_results[MaxInterChunkLatencyMetric.tag] == [expected]

    def test_max_inter_chunk_latency_one_value_per_record(self):
        records = [
            create_record(start_ns=100, responses=[110, 120, 130]),
            create_record(start_ns=200, responses=[205, 210, 400, 410]),
            create_record(start_ns=300, responses=[310, 325]),
        ]  # fmt: skip

        metric_results = run_simple_metrics_pipeline(
            records,
            InterChunkLatencyMetric.tag,
            MaxInterChunkLatencyMetric.tag,
        )

        assert metric_results[InterChunkLatencyMetric.tag] == [
            [10, 10],
            [5, 190, 10],
            [15],
        ]
        assert metric_results[MaxInterChunkLatencyMetric.tag] == [10, 190, 15]

    def test_max_inter_chunk_latency_single_response_has_no_value(self):
        record = create_record(start_ns=100, responses=[110])

        metric_results = run_simple_metrics_pipeline(
            [record],
            MaxInterChunkLatencyMetric.tag,
        )

        assert MaxInterChunkLatencyMetric.tag not in metric_results

    def test_max_inter_chunk_latency_missing_required_metric_raises(self):
        record = create_record(start_ns=100, responses=[110, 120])

        with pytest.raises(NoMetricValue):
            MaxInterChunkLatencyMetric().parse_record(record, MetricRecordDict())

    def test_max_inter_chunk_latency_flags(self):
        assert MaxInterChunkLatencyMetric.has_flags(MetricFlags.STREAMING_TOKENS_ONLY)
        assert MaxInterChunkLatencyMetric.has_flags(
            MetricFlags.PERCENTILE_INCLUDES_FAILED_REQUESTS
        )
        assert not MaxInterChunkLatencyMetric.has_flags(MetricFlags.LARGER_IS_BETTER)
