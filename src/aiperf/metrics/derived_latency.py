# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derived per-record latency metrics computed from the column store at
summarize-time.

These metrics are not part of the per-record metric set the worker submits;
they are reconstructed at the records-manager from stored timestamps and
metadata columns:

- ``credit_to_start_latency``: ``request_start_ns - credit_issued_ns``.
  Surface controller queue saturation.
- ``effective_latency``: ``end_ns - credit_issued_ns`` over successful records.
  Coordinated-omission-aware request latency that includes credit-queue wait
  time. Measures the latency a saturating user actually perceives.
- ``adj_effective_latency``: the same distribution with one ``+inf`` sample per
  errored record, mirroring the ``adj_<tag>`` treatment the registry latency
  metrics get from ``PERCENTILE_INCLUDES_FAILED_REQUESTS``.

All percentiles are computed exactly via numpy on the per-record arrays;
results are emitted in display units (milliseconds) so consumers don't need
the metric registry to convert them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from aiperf.common.enums import MetricConsoleGroup, MetricFlags
from aiperf.common.models import MetricResult

if TYPE_CHECKING:
    from aiperf.metrics.base_metric import BaseMetric
    from aiperf.metrics.column_store import ColumnStore


_NS_PER_MS = 1_000_000.0

_EFFECTIVE_LATENCY_TAG = "effective_latency"
_EFFECTIVE_LATENCY_HEADER = "Effective Latency (CO-aware)"
_EFFECTIVE_LATENCY_UNIT = "ms"


def _array_to_metric_result(
    *,
    tag: str,
    header: str,
    unit: str,
    values_ms: NDArray[np.float64],
    console_group: MetricConsoleGroup = MetricConsoleGroup.EFFECTIVE,
) -> MetricResult:
    """Build a fully-populated :class:`MetricResult` from a 1-D ndarray."""
    p1, p5, p10, p25, p50, p75, p90, p95, p99 = np.percentile(
        values_ms, [1, 5, 10, 25, 50, 75, 90, 95, 99]
    )
    return MetricResult(
        tag=tag,
        header=header,
        unit=unit,
        count=int(values_ms.size),
        sum=float(values_ms.sum()),
        avg=float(values_ms.mean()),
        std=float(values_ms.std()),
        min=float(values_ms.min()),
        max=float(values_ms.max()),
        p1=float(p1),
        p5=float(p5),
        p10=float(p10),
        p25=float(p25),
        p50=float(p50),
        p75=float(p75),
        p90=float(p90),
        p95=float(p95),
        p99=float(p99),
        console_group=console_group,
    )


def _delta_ms(
    end: NDArray[np.float64], begin: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute ``(end - begin) / 1e6`` and drop NaN entries.

    NaN propagates through the subtraction when either side has missing data
    (typically ``credit_issued_ns`` absent for fixed-schedule workloads), so a
    single ``isnan`` filter at the end suffices.
    """
    delta_ns = end - begin
    valid = delta_ns[~np.isnan(delta_ns)]
    # Latencies are physically non-negative. float64 epoch-ns quantization
    # (~256 ns ULP at ~1.75e18) plus cross-process wall-clock skew can push
    # a near-zero delta slightly negative; clamp to 0 before ms conversion.
    # np.maximum preserves the already-filtered array (no NaN reintroduced).
    return np.maximum(valid, 0.0) / _NS_PER_MS


def _record_window(store: ColumnStore, mask: NDArray[np.bool_] | None) -> int:
    """Number of leading records a derived metric may read.

    ``mask`` is snapshotted by the caller before summarization, which may run
    off the event loop (``asyncio.to_thread``) while ingestion keeps growing
    ``store.count``. Capping to the mask length keeps every column slice and the
    mask the same shape; the late records are simply outside this export.
    Read ``store.count`` once so all slices in a call agree even without a mask.
    """
    n = store.count
    return n if mask is None else min(n, len(mask))


def _success_mask(
    store: ColumnStore, mask: NDArray[np.bool_] | None, n: int
) -> NDArray[np.bool_]:
    """Combine ``mask`` with a not-errored filter over the first ``n`` records.

    ``has_error`` uses the uint8 encoding documented on
    ``ColumnStore.metadata_bool`` (0=False, 1=True, 255=missing), so comparing
    against 1 leaves uningested slots out of the error set. Those slots carry
    NaN timestamps that :func:`_delta_ms` drops regardless.
    """
    success = store.metadata_bool("has_error")[:n] != 1
    return success if mask is None else success & mask[:n]


def _error_mask(
    store: ColumnStore,
    mask: NDArray[np.bool_] | None,
    valid_col: NDArray[np.float64],
    n: int,
) -> NDArray[np.bool_]:
    """Errored records among the first ``n`` inside ``mask`` with ``valid_col`` populated.

    Restricting to finite ``valid_col`` entries keeps the failure count drawn
    from the same population as the success distribution it inflates: a record
    without ``credit_issued_ns`` contributes no success sample, so it must not
    contribute a failure sample either.
    """
    is_error = (store.metadata_bool("has_error")[:n] == 1) & ~np.isnan(valid_col[:n])
    return is_error if mask is None else is_error & mask[:n]


def compute_credit_to_start_latency(
    store: ColumnStore, mask: NDArray[np.bool_] | None = None
) -> MetricResult | None:
    """Per-record credit-queue wait — ``request_start_ns - credit_issued_ns``.

    A request retried after HTTP 429 starts at its answering attempt, so its
    ``rate_limit_wait_ns`` is taken off: the credit waited only until the first attempt.

    Returns ``None`` when no records have ``credit_issued_ns`` populated
    (e.g. fixed-schedule workloads that bypass the credit issuer).
    """
    n = _record_window(store, mask)
    if n == 0:
        return None
    issued_col = store.metadata_numeric("credit_issued_ns")
    if issued_col.size == 0:
        return None
    wait_ns = np.nan_to_num(store.metadata_numeric("rate_limit_wait_ns")[:n])
    start_ns = store.start_ns[:n] - wait_ns
    issued_col = issued_col[:n]
    if mask is not None:
        start_ns = start_ns[mask[:n]]
        issued_col = issued_col[mask[:n]]
    values_ms = _delta_ms(start_ns, issued_col)
    if values_ms.size == 0:
        return None
    return _array_to_metric_result(
        tag="credit_to_start_latency",
        header="Credit-to-Start Latency",
        unit="ms",
        values_ms=values_ms,
        console_group=MetricConsoleGroup.NONE,
    )


def _effective_samples(
    store: ColumnStore, mask: NDArray[np.bool_] | None
) -> tuple[NDArray[np.float64], int] | None:
    """Success-side effective-latency samples in ms, plus the errored-record count.

    ``effective_latency`` and ``adj_effective_latency`` share this population:
    the base metric reports it as-is and the adjusted metric appends one
    ``+inf`` per error. Computing it once per export keeps both views drawn
    from the same record window and avoids a second full-column pass.

    Returns ``None`` when the window is empty or no record carries
    ``credit_issued_ns`` (e.g. fixed-schedule workloads that bypass the
    credit issuer).
    """
    n = _record_window(store, mask)
    if n == 0:
        return None
    issued_col = store.metadata_numeric("credit_issued_ns")
    if issued_col.size == 0:
        return None
    success = _success_mask(store, mask, n)
    clean = _delta_ms(store.end_ns[:n][success], issued_col[:n][success])
    error_count = int(_error_mask(store, mask, issued_col, n).sum())
    return clean, error_count


def _effective_latency_result(clean: NDArray[np.float64]) -> MetricResult | None:
    if clean.size == 0:
        return None
    return _array_to_metric_result(
        tag=_EFFECTIVE_LATENCY_TAG,
        header=_EFFECTIVE_LATENCY_HEADER,
        unit=_EFFECTIVE_LATENCY_UNIT,
        values_ms=clean,
    )


def _adjusted_effective_latency_result(
    clean: NDArray[np.float64], error_count: int
) -> MetricResult | None:
    if error_count == 0 or clean.size == 0:
        return None
    return _inflated_metric_result(
        tag=_EFFECTIVE_LATENCY_TAG,
        header=_EFFECTIVE_LATENCY_HEADER,
        unit=_EFFECTIVE_LATENCY_UNIT,
        clean_sorted=np.sort(clean),
        error_count=error_count,
        console_group=MetricConsoleGroup.EFFECTIVE,
    )


def compute_effective_latency(
    store: ColumnStore, mask: NDArray[np.bool_] | None = None
) -> MetricResult | None:
    """Coordinated-omission-aware latency — ``end_ns - credit_issued_ns``.

    Captures the latency a user perceives under a saturating load generator:
    the request finishes at ``end_ns`` but the user issued it at
    ``credit_issued_ns``, so the queue wait is part of the perceived latency.
    Compare to ``request_latency`` (``end_ns - start_ns``) to see how much
    of perceived latency is queue-induced vs server-induced.

    Errored records are excluded. ``RequestRecord.valid`` is ``not has_error
    and ...``, so the registry latency metrics already draw from a
    success-only population; masking here gives ``effective_latency`` that
    same population rather than blending a failure's time-to-error into the
    success distribution at full weight. ``adj_effective_latency`` carries
    the failure-aware view — see :func:`compute_adjusted_effective_latency`.
    """
    samples = _effective_samples(store, mask)
    return None if samples is None else _effective_latency_result(samples[0])


def compute_adjusted_effective_latency(
    store: ColumnStore, mask: NDArray[np.bool_] | None = None
) -> MetricResult | None:
    """Failure-inflated companion to ``effective_latency``.

    Mirrors the ``adj_<tag>`` treatment ``PERCENTILE_INCLUDES_FAILED_REQUESTS``
    gives the registry latency metrics: the success-only distribution plus one
    ``+inf`` sample per errored record. ``effective_latency`` is not a registry
    metric so it cannot carry the flag, but a coordinated-omission metric with
    no failure-aware companion is the one gap that reporting the success-only
    view would otherwise open.

    Returns ``None`` when the window holds no errors (nothing to inflate) or no
    successes (no distribution to inflate) — matching the no-op that
    :func:`inject_adjusted_latency_metrics` applies at ``error_count == 0``.
    """
    samples = _effective_samples(store, mask)
    return None if samples is None else _adjusted_effective_latency_result(*samples)


def inject_derived_latency_metrics(
    store: ColumnStore,
    results: dict[str, MetricResult],
    mask: NDArray[np.bool_] | None = None,
) -> None:
    """Inject ``credit_to_start_latency``, ``effective_latency`` and
    ``adj_effective_latency`` into ``results`` if their prerequisite columns
    are populated. Pure side-effect.

    The two effective-latency views are built from one
    :func:`_effective_samples` pass rather than through their public
    ``compute_*`` wrappers, so a multi-million-record export walks the
    columns once.
    """
    credit = compute_credit_to_start_latency(store, mask)
    if credit is not None:
        results["credit_to_start_latency"] = credit
    samples = _effective_samples(store, mask)
    if samples is None:
        return
    clean, error_count = samples
    for tag, result in (
        (_EFFECTIVE_LATENCY_TAG, _effective_latency_result(clean)),
        (
            f"adj_{_EFFECTIVE_LATENCY_TAG}",
            _adjusted_effective_latency_result(clean, error_count),
        ),
    ):
        if result is not None:
            results[tag] = result


# Percentile points for the failure-inflated band — same as the regular band.
_ADJ_FULL_PERCENTILE_QS = np.array([1, 5, 10, 25, 50, 75, 90, 95, 99], dtype=np.float64)


def inject_adjusted_latency_metrics(
    results: dict[str, MetricResult],
    record_arrays: dict[str, tuple[NDArray[np.float64], float]],
    error_count: int,
    metric_classes: dict[str, type[BaseMetric]],
) -> None:
    """For each metric in ``results`` flagged with
    ``PERCENTILE_INCLUDES_FAILED_REQUESTS``, emit a separate ``adj_<tag>``
    MetricResult containing the failure-inflated distribution. Issue #688.

    Treating the adjusted view as its own MetricResult (rather than as
    sidecar fields on the base metric) matches the convention used by every
    load-testing and observability tool surveyed during design — k6 community
    workflow, HDR Histogram raw-vs-corrected pattern, Prometheus / OTel
    metric-name-as-key. Fields that don't fit the success-only model
    (``adj_avg``, ``adj_min``, ``adj_max``, ``adj_std``, ``adj_count``,
    plus the full p1/p5/p10/p25/p75 band) all populate naturally because
    the result is a regular ``MetricResult``.

    No-op when ``error_count == 0`` — there's nothing to inflate so the
    adjusted distribution would equal the success-only one.

    The success arrays in ``record_arrays`` are sorted ascending in-place by
    :func:`metric_result_from_array`, which the caller has already invoked.
    Appending ``+inf`` keeps the array sorted; ``np.percentile(..., method="nearest")``
    avoids the linear-interpolation NaN that hits ``inf - inf`` boundaries.
    """
    if error_count <= 0:
        return
    for tag, (clean, _arr_sum) in record_arrays.items():
        mc = metric_classes.get(tag)
        if mc is None:
            continue
        has_flags = getattr(mc, "has_flags", None)
        if not (
            has_flags and has_flags(MetricFlags.PERCENTILE_INCLUDES_FAILED_REQUESTS)
        ):
            continue
        adj = _build_adjusted_metric_result(tag, mc, clean, error_count)
        results[adj.tag] = adj


def _build_adjusted_metric_result(
    tag: str,
    metric_cls: type[BaseMetric],
    clean_sorted: NDArray[np.float64],
    error_count: int,
) -> MetricResult:
    """Compute the failure-inflated MetricResult for a flagged latency metric.

    ``clean_sorted`` is the success-only sample set (sorted ascending by the
    in-place sort inside :func:`metric_result_from_array`). The native unit
    is preserved on the returned MetricResult; ``to_display_unit`` later
    falls back to the parent tag for unit conversion (see
    :mod:`aiperf.metrics.display_units`).
    """
    return _inflated_metric_result(
        tag=tag,
        header=metric_cls.header,
        unit=str(metric_cls.unit),
        clean_sorted=clean_sorted,
        error_count=error_count,
    )


def _inflated_metric_result(
    *,
    tag: str,
    header: str,
    unit: str,
    clean_sorted: NDArray[np.float64],
    error_count: int,
    console_group: MetricConsoleGroup | None = None,
) -> MetricResult:
    """Build an ``adj_<tag>`` MetricResult from a success-only sample set.

    Shared by the registry-metric path (``PERCENTILE_INCLUDES_FAILED_REQUESTS``)
    and by ``effective_latency``, which is derived at summarize-time and so has
    no metric class to read ``header`` / ``unit`` off of.
    """
    inflated = np.concatenate(
        [clean_sorted, np.full(error_count, np.inf, dtype=np.float64)]
    )
    n = int(inflated.size)
    pcts = np.percentile(inflated, _ADJ_FULL_PERCENTILE_QS, method="nearest")
    # ``avg`` and ``sum`` correctly become ``inf`` when any failure is
    # present — that's the user-perceived-latency-under-failure reading
    # the metric is meant to surface. ``std`` is mathematically undefined
    # in a distribution containing ``inf`` (yields NaN through the
    # variance computation), so we clamp it to ``None`` to avoid emitting
    # a NaN that the JSON encoder may render as ``null`` or reject.
    return MetricResult(
        tag=f"adj_{tag}",
        header=f"{header} (error-adjusted)",
        unit=unit,
        count=n,
        console_group=console_group,
        sum=float(np.sum(inflated)),
        avg=float(np.mean(inflated)),
        min=float(np.min(inflated)),
        max=float(np.max(inflated)),
        std=None,
        p1=float(pcts[0]),
        p5=float(pcts[1]),
        p10=float(pcts[2]),
        p25=float(pcts[3]),
        p50=float(pcts[4]),
        p75=float(pcts[5]),
        p90=float(pcts[6]),
        p95=float(pcts[7]),
        p99=float(pcts[8]),
    )
