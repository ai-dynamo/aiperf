# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import MetricConsoleGroup, MetricFlags, MetricTimeUnit
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.metric_dicts import MetricRecordDict


class InterChunkLatencyMetric(BaseRecordMetric[list[int]]):
    """
    Calculates Inter Chunk Latency (ICL) for streaming responses.

    Inter Chunk Latency measures the time gaps between consecutive response chunks
    in a streaming response. For each request with multiple response chunks, this
    metric computes the time difference between each adjacent pair of chunks.

    Example:
        For a streaming response with chunks arriving at times [100ms, 150ms, 210ms]:
        ICL = [50ms, 60ms] (differences between consecutive timestamps)

    All ICL values from all requests are collected into a single list for
    statistical analysis across the entire benchmark run.

    Formula:
        ICL = [timestamps[i] - timestamps[i-1] for i in range(1, len(timestamps))]

    Note: Only applicable to streaming responses with at least 2 chunks.
    """

    tag = "inter_chunk_latency"
    header = "Inter Chunk Latency"
    short_header = "ICL"
    unit = MetricTimeUnit.NANOSECONDS
    display_unit = MetricTimeUnit.MILLISECONDS
    flags = MetricFlags.STREAMING_TOKENS_ONLY
    console_group = MetricConsoleGroup.NONE
    required_metrics = None

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> list[int]:
        """
        This method extracts the timestamps from the responses in the given
        ParsedResponseRecord object, computes the differences between consecutive responses (ICL),
        and returns the results.

        Note: Only includes content responses (with actual data), excluding usage-only or [DONE] chunks.

        Raises:
            NoMetricValue: If the record does not have at least two content responses
            ValueError: If any of the inter chunk latencies are not positive.
        """
        content_responses = record.content_responses

        if len(content_responses) < 2:
            raise NoMetricValue(
                "Record must have at least two content responses to calculate Inter Chunk Latency."
            )

        inter_chunk_latencies = []
        for i in range(1, len(content_responses)):
            chunk_latency_ns = (
                content_responses[i].perf_ns - content_responses[i - 1].perf_ns
            )
            if chunk_latency_ns < 0:
                raise ValueError(
                    f"Each inter chunk latency must be non-negative. got: {chunk_latency_ns}"
                )
            inter_chunk_latencies.append(chunk_latency_ns)

        return inter_chunk_latencies


class MaxInterChunkLatencyMetric(BaseRecordMetric[int]):
    """
    Longest gap between consecutive content chunks within one streaming response.

    Inter Chunk Latency pools every gap of every request before taking
    percentiles, so one long pause per request is a small fraction of all gaps
    and does not reach the run-wide p99. Taking the maximum per request first
    makes the percentiles answer how long the slowest pause of a request was.

    Formula:
        Max ICL = max(Inter Chunk Latency)
    """

    tag = "max_inter_chunk_latency"
    header = "Max Inter Chunk Latency"
    short_header = "Max ICL"
    unit = MetricTimeUnit.NANOSECONDS
    display_unit = MetricTimeUnit.MILLISECONDS
    display_order = 420
    flags = (
        MetricFlags.STREAMING_TOKENS_ONLY
        | MetricFlags.PERCENTILE_INCLUDES_FAILED_REQUESTS
    )
    required_metrics = {InterChunkLatencyMetric.tag}

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> int:
        return max(record_metrics.get_or_raise(InterChunkLatencyMetric))  # type: ignore
