# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aiperf.common.exceptions import NoMetricValue
from aiperf.metrics.metric_dicts import MetricRecordDict, MetricResultsDict
from aiperf.metrics.types.rate_limit_retry_metrics import (
    RateLimitBackoffMetric,
    RateLimitRetriesMetric,
    TotalRateLimitRetriesMetric,
)
from tests.unit.metrics.conftest import create_record, run_simple_metrics_pipeline


def _record(retries: int | None, backoff_ns: int | None):
    record = create_record(output_tokens_per_response=4)
    record.request.rate_limit_retries = retries
    record.request.rate_limit_backoff_ns = backoff_ns
    return record


@pytest.mark.parametrize("metric", [RateLimitRetriesMetric, RateLimitBackoffMetric])
def test_absent_when_retry_is_off(metric):
    with pytest.raises(NoMetricValue):
        metric().parse_record(_record(None, None), MetricRecordDict())


def test_per_request_values_and_total():
    # The first record was served without a retry: it must count as 0, not drop out.
    records = [_record(0, 0), _record(2, 1_500_000_000), _record(1, 500_000_000)]

    results = run_simple_metrics_pipeline(
        records, RateLimitRetriesMetric.tag, RateLimitBackoffMetric.tag
    )

    assert results[RateLimitRetriesMetric.tag] == [0, 2, 1]
    assert results[RateLimitBackoffMetric.tag] == [0, 1_500_000_000, 500_000_000]
    summed = MetricResultsDict()
    summed[RateLimitRetriesMetric.tag] = sum(results[RateLimitRetriesMetric.tag])
    assert TotalRateLimitRetriesMetric().derive_value(summed) == 3
