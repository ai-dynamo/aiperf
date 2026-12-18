# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from pytest import param

from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ErrorDetails, MetricResult
from aiperf.exporters.console_metrics_exporter import ConsoleMetricsExporter
from aiperf.metrics.metric_dicts import MetricRecordDict, MetricResultsDict
from aiperf.metrics.types.rate_limit_retry_metrics import (
    ErrorRateLimitRetriesMetric,
    RateLimitRetriesMetric,
    RateLimitWaitMetric,
    TotalErrorRateLimitRetriesMetric,
    TotalRateLimitRetriesMetric,
)
from tests.unit.metrics.conftest import create_record, run_simple_metrics_pipeline


def _record(retries: int | None, wait_ns: int | None):
    record = create_record(output_tokens_per_response=4)
    record.request.rate_limit_retries = retries
    record.request.rate_limit_wait_ns = wait_ns
    return record


@pytest.mark.parametrize(
    "metric",
    [
        param(RateLimitRetriesMetric, id="retries"),
        param(RateLimitWaitMetric, id="wait"),
    ],
)  # fmt: skip
def test_absent_when_retry_is_off(metric):
    with pytest.raises(NoMetricValue):
        metric().parse_record(_record(None, None), MetricRecordDict())


def test_per_request_values_and_total():
    # The first record was served without a retry: it must count as 0, not drop out.
    records = [_record(0, 0), _record(2, 1_500_000_000), _record(1, 500_000_000)]

    results = run_simple_metrics_pipeline(
        records, RateLimitRetriesMetric.tag, RateLimitWaitMetric.tag
    )

    assert results[RateLimitRetriesMetric.tag] == [0, 2, 1]
    assert results[RateLimitWaitMetric.tag] == [0, 1_500_000_000, 500_000_000]
    summed = MetricResultsDict()
    summed[RateLimitRetriesMetric.tag] = sum(results[RateLimitRetriesMetric.tag])
    assert TotalRateLimitRetriesMetric().derive_value(summed) == 3


def test_retries_of_requests_still_rate_limited_are_counted_apart():
    # A request still 429 after its last retry is an error record. Record metrics of
    # served requests skip it, so its retries must reach the error-record total instead
    # (MetricRecordProcessor runs only ERROR_ONLY metrics on error records).
    failed = _record(2, 1_500_000_000)
    failed.request.error = ErrorDetails(code=429, message="overloaded")

    with pytest.raises(NoMetricValue):
        RateLimitRetriesMetric().parse_record(failed, MetricRecordDict())
    assert ErrorRateLimitRetriesMetric().parse_record(failed, MetricRecordDict()) == 2
    summed = MetricResultsDict()
    summed[ErrorRateLimitRetriesMetric.tag] = 2 + 3
    assert TotalErrorRateLimitRetriesMetric().derive_value(summed) == 5


@pytest.mark.parametrize(
    ("metric", "shown"),
    [
        param(TotalRateLimitRetriesMetric, True, id="total-retries"),
        param(RateLimitWaitMetric, True, id="wait"),
        param(TotalErrorRateLimitRetriesMetric, False, id="error-total-export-only"),
    ],
)  # fmt: skip
def test_console_shows_the_retry_total_and_wait(metric, shown):
    # Served-after-retry requests show normal latency and no error: these rows are the
    # console's sign of throttling. They are absent when retry is off.
    result = MetricResult(tag=metric.tag, header=metric.header, unit="ms", avg=1.0)

    assert ConsoleMetricsExporter()._should_show(result) is shown
