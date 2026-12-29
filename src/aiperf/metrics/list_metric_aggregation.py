# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional t-digest aggregator for list-valued record metrics.

:class:`aiperf.metrics.column_store.ColumnStore` selects the backend at
construction. The default is ``ragged``. With ``AIPERF_METRICS_LIST_BACKEND=tdigest``,
a bounded-memory :class:`crick.TDigest` estimates percentiles for unfiltered
summaries of ``inter_chunk_latency``.

At the default compression, the ICL trials in
``docs/reference/list-metric-aggregation.md`` measured maximum relative
percentile errors of 0.068% at 200 K samples and 0.012% at 50 M samples.
Errors depend on the workload.

Stats:
- ``count``, ``min`` and ``max`` are exact.
- ``sum``, ``avg`` and population ``std`` are computed from the samples and
  subject to floating-point rounding. Welford's algorithm keeps ``std``
  stable for large-offset, low-spread distributions.
- ``p1``..``p99`` are approximate via t-digest.

Implements :class:`aiperf.common.accumulator_protocols.MetricSeriesProtocol`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from crick import TDigest

from aiperf.common.environment import Environment
from aiperf.common.models import MetricResult
from aiperf.common.types import MetricTagT

__all__ = ["TDigestListMetricAggregator"]


class TDigestListMetricAggregator:
    """Bounded-memory aggregator backed by a t-digest sketch.

    Conforms to :class:`aiperf.common.accumulator_protocols.MetricSeriesProtocol`
    plus the :class:`aiperf.metrics.column_store.ColumnStore` list-backend
    contract: ``add_for_record(idx, values)`` ingest entry point and a
    ``SUPPORTS_PER_RECORD_REPLAY`` capability flag the
    :mod:`aiperf.metrics.accumulator_sweeps` helpers gate ICL-aware curves on.
    """

    SUPPORTS_PER_RECORD_REPLAY = False

    def __init__(self) -> None:
        self._td = TDigest(compression=Environment.METRICS.TDIGEST_COMPRESSION)
        self._count: int = 0
        self._sum: float = 0.0
        # Welford's online algorithm: running mean + sum-of-squared-deviations.
        # Numerically stable for large-offset distributions where the textbook
        # ``sum_sq/count - avg^2`` would suffer catastrophic cancellation.
        self._mean: float = 0.0
        self._m2: float = 0.0
        self._min: float | None = None
        self._max: float | None = None

    @property
    def sum(self) -> float:
        """Running floating-point sum for derived metrics."""
        return self._sum

    def __len__(self) -> int:
        """Return the number of observed samples."""
        return self._count

    def append(self, value: int | float) -> None:
        """Add a single sample."""
        v = float(value)
        self._td.update(v)
        self._count += 1
        self._sum += v
        delta = v - self._mean
        self._mean += delta / self._count
        delta2 = v - self._mean
        self._m2 += delta * delta2
        self._min = v if self._min is None else min(self._min, v)
        self._max = v if self._max is None else max(self._max, v)

    def extend(self, values: Iterable[int | float]) -> None:
        """Add many samples in a single C-level update.

        The numpy round-trip avoids per-sample Python overhead in the
        sketch path; the side-channel scalars use Welford's parallel
        combine so ``std`` stays numerically stable across batches.
        """
        arr = np.asarray(values, dtype=np.float64)
        n_b = int(arr.size)
        if n_b == 0:
            return
        self._td.update(arr)
        sum_b = float(arr.sum())
        mean_b = sum_b / n_b
        m2_b = float(((arr - mean_b) ** 2).sum())
        # Welford parallel combine: merge (n_b, mean_b, m2_b) into (count, mean, m2).
        n_a = self._count
        if n_a == 0:
            self._mean = mean_b
            self._m2 = m2_b
        else:
            new_count = n_a + n_b
            delta = mean_b - self._mean
            self._mean += delta * n_b / new_count
            self._m2 += m2_b + delta * delta * n_a * n_b / new_count
        self._count += n_b
        self._sum += sum_b
        batch_min = float(arr.min())
        batch_max = float(arr.max())
        self._min = batch_min if self._min is None else min(self._min, batch_min)
        self._max = batch_max if self._max is None else max(self._max, batch_max)

    def add_for_record(self, idx: int, values: list[float]) -> None:  # noqa: ARG002 - idx unused
        """Record-keyed ingest entry point shared with :class:`RaggedSeries`.

        ``idx`` is ignored: the t-digest is a global sketch with no per-record
        structure. The accumulator routes every list-valued metric through this
        method regardless of backend, which is why the signature has to match.
        """
        self.extend(values)

    def to_result(self, tag: MetricTagT, header: str, unit: str) -> MetricResult:
        """Return sample statistics alongside the sketch's percentile estimates."""
        if self._count == 0:
            return MetricResult(tag=tag, header=header, unit=unit, count=0)
        avg = self._sum / self._count
        # Population variance via Welford's M2; matches numpy's default
        # ``np.std(arr)``. ``max(0, ...)`` clamps tiny float underflow.
        var = max(0.0, self._m2 / self._count)
        std = math.sqrt(var)
        return MetricResult(
            tag=tag,
            header=header,
            unit=unit,
            count=self._count,
            sum=self._sum,
            min=self._min,
            max=self._max,
            avg=avg,
            std=std,
            p1=float(self._td.quantile(0.01)),
            p5=float(self._td.quantile(0.05)),
            p10=float(self._td.quantile(0.10)),
            p25=float(self._td.quantile(0.25)),
            p50=float(self._td.quantile(0.50)),
            p75=float(self._td.quantile(0.75)),
            p90=float(self._td.quantile(0.90)),
            p95=float(self._td.quantile(0.95)),
            p99=float(self._td.quantile(0.99)),
        )
