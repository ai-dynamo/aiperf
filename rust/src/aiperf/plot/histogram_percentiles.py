# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prometheus histogram interpolation used by the Python plot command.

Server-metrics acquisition and aggregation are native, but plotting remains a
Python frontend concern. This small value-only helper consumes exported bucket
counts and performs no metric acquisition or runtime preparation.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EstimatedPercentiles:
    """Percentiles needed by the server-metric timeseries plot."""

    p50_estimate: float | None = None
    p95_estimate: float | None = None
    p99_estimate: float | None = None


def _sorted_bucket_keys(bucket_cumulative: dict[str, float]) -> list[str]:
    """Sort finite bounds numerically and place ``+Inf`` last."""

    def sort_key(bound: str) -> float:
        return float("inf") if bound == "+Inf" else float(bound)

    return sorted(bucket_cumulative, key=sort_key)


def _quantile(
    quantile: float,
    bucket_cumulative: dict[str, float],
    sorted_keys: list[str],
    total_count: float,
) -> float | None:
    """Interpolate one quantile using Prometheus histogram semantics."""
    if total_count <= 0:
        return None

    target_rank = quantile * total_count
    previous_bound = 0.0
    previous_count = 0.0
    for key in sorted_keys:
        current_count = bucket_cumulative[key]
        if key == "+Inf":
            return previous_bound
        current_bound = float(key)
        if current_count >= target_rank:
            # Prometheus assumes a zero lower bound only for a positive first bucket.
            if key == sorted_keys[0] and current_bound <= 0:
                return current_bound
            bucket_count = current_count - previous_count
            if bucket_count <= 0:
                return previous_bound
            fraction = (target_rank - previous_count) / bucket_count
            return previous_bound + (current_bound - previous_bound) * fraction
        previous_bound = current_bound
        previous_count = current_count
    return previous_bound


def compute_prometheus_percentiles(
    bucket_cumulative: dict[str, float],
    total_count: float | None = None,
) -> EstimatedPercentiles:
    """Compute the p50, p95, and p99 from cumulative exported buckets."""
    if not bucket_cumulative:
        return EstimatedPercentiles()
    try:
        sorted_keys = _sorted_bucket_keys(bucket_cumulative)
    except (TypeError, ValueError):
        return EstimatedPercentiles()
    if not sorted_keys:
        return EstimatedPercentiles()
    count = (
        bucket_cumulative.get("+Inf", bucket_cumulative[sorted_keys[-1]])
        if total_count is None
        else total_count
    )
    if count <= 0:
        return EstimatedPercentiles()
    return EstimatedPercentiles(
        p50_estimate=_quantile(0.50, bucket_cumulative, sorted_keys, count),
        p95_estimate=_quantile(0.95, bucket_cumulative, sorted_keys, count),
        p99_estimate=_quantile(0.99, bucket_cumulative, sorted_keys, count),
    )
