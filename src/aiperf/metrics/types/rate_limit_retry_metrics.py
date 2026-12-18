# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP 429 retries (AIPERF_HTTP_RATE_LIMIT_MAX_RETRIES).

TTFT and latency describe the attempt that answered, so the cost of being rate limited
shows here instead: how many 429s a request got before it was served, and how long they
held it up. Absent when 429 retry is off. The total and the wait are in the console.

A request still rate limited after its last retry is an error record with code 429; its
retries are counted apart, in ``total_error_rate_limit_retries``, since record metrics of
served requests skip error records.
"""

from aiperf.common.enums import (
    GenericMetricUnit,
    MetricConsoleGroup,
    MetricFlags,
    MetricTimeUnit,
)
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.derived_sum_metric import DerivedSumMetric
from aiperf.metrics.metric_dicts import MetricRecordDict


class RateLimitRetriesMetric(BaseRecordMetric[int]):
    """
    HTTP 429 responses a request got and retried before the response it was served by.

    Formula:
        ```
        Rate Limit Retries = Number of 429 retries of the request
        ```
    """

    tag = "rate_limit_retries"
    header = "Rate Limit Retries"
    short_header = "429 Retries"
    short_header_hide_unit = True
    unit = GenericMetricUnit.COUNT
    flags = MetricFlags.NONE
    console_group = MetricConsoleGroup.NONE
    required_metrics = None

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> int:
        if record.request.rate_limit_retries is None:
            raise NoMetricValue("429 retry is off.")
        return record.request.rate_limit_retries


class TotalRateLimitRetriesMetric(DerivedSumMetric[int, RateLimitRetriesMetric]):
    """
    HTTP 429 responses retried across all requests that were served.

    Formula:
        ```
        Total Rate Limit Retries = Sum(Rate Limit Retries)
        ```
    """

    tag = "total_rate_limit_retries"
    header = "Total Rate Limit Retries"
    short_header = "Total 429 Retries"
    short_header_hide_unit = True
    display_order = 1090  # after Request Error Rate (1080), before Request Count (1100)
    console_group = MetricConsoleGroup.DEFAULT


class RateLimitWaitMetric(BaseRecordMetric[int]):
    """
    Time from a request's first attempt to the attempt that answered it: its HTTP 429
    responses and the backoff between them. Not part of its latency or TTFT.

    Formula:
        ```
        Rate Limit Wait = Answering Attempt Start - First Attempt Start
        ```
    """

    tag = "rate_limit_wait"
    header = "Rate Limit Wait"
    short_header = "429 Wait"
    unit = MetricTimeUnit.NANOSECONDS
    display_unit = MetricTimeUnit.MILLISECONDS
    flags = MetricFlags.NONE
    display_order = 320  # after Request Latency (300) and its variants
    console_group = MetricConsoleGroup.DEFAULT
    required_metrics = None

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> int:
        if record.request.rate_limit_wait_ns is None:
            raise NoMetricValue("429 retry is off.")
        return record.request.rate_limit_wait_ns


class ErrorRateLimitRetriesMetric(RateLimitRetriesMetric):
    """
    HTTP 429 responses a request got and retried before it failed: for a request still
    rate limited after its last retry, the retries before the 429 that was recorded.

    Formula:
        ```
        Error Rate Limit Retries = Number of 429 retries of the failed request
        ```
    """

    tag = "error_rate_limit_retries"
    header = "Error Rate Limit Retries"
    short_header = "Error 429 Retries"
    flags = MetricFlags.ERROR_ONLY
    console_group = MetricConsoleGroup.NONE


class TotalErrorRateLimitRetriesMetric(
    DerivedSumMetric[int, ErrorRateLimitRetriesMetric]
):
    """
    HTTP 429 responses retried across all requests that failed.

    Formula:
        ```
        Total Error Rate Limit Retries = Sum(Error Rate Limit Retries)
        ```
    """

    tag = "total_error_rate_limit_retries"
    header = "Total Error Rate Limit Retries"
    short_header = "Total Error 429 Retries"
    short_header_hide_unit = True
    console_group = MetricConsoleGroup.NONE
