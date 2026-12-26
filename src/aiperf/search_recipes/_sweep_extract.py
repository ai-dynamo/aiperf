# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared sweep-aggregate point extraction for post-process handlers.

Lives in its own module so post-process handlers split across sibling
files (``_ttft_curve_fit``, plus the in-place :class:`DegradationKneeDetect`
defined in ``post_process.py``) can share the projection logic without
forming an import cycle through ``post_process.py``.
"""

from __future__ import annotations

from typing import Any

from aiperf.search_recipes._post_process_shared import StatLiteral


def _extract_points(
    sweep_aggregate: dict[str, Any],
    *,
    swept_param: str,
    metric_tag: str,
    stat: StatLiteral,
) -> list[tuple[float, float]]:
    """Pull ``(swept_value, metric_value)`` pairs from the sweep aggregate.

    Supports both per-combination layouts produced by ``SweepAnalyzer.compute``:

    - Multi-trial path: keys are flattened ``<metric_tag>_<stat>`` and the
      block carries ``{mean, std, min, max, cv, ci_low, ci_high, unit}`` --
      we read ``mean`` (the multi-trial average of the stat).
    - Single-trial path: read the requested statistic from the metric's
      block, falling back to its mean for older summaries.

    Skips rows missing the swept-parameter key or the requested metric;
    raises ``ValueError`` when nothing is left after filtering so handlers
    fail loudly rather than emit an empty artifact silently.
    """
    from aiperf.orchestrator.aggregation import sweep_sla_filter

    rows = sweep_aggregate.get("per_combination_metrics") or []
    # Recipes pass ``swept_param`` as a full dotted path
    # (``phases.profiling.concurrency``); the user-facing per-combination
    # ``parameters`` dict uses just the leaf name (``concurrency``).
    # Accept either form so recipes don't have to know which one
    # downstream code emits.
    short_key = swept_param.rsplit(".", 1)[-1]
    points: list[tuple[float, float]] = []
    for row in rows:
        params = row.get("parameters") or {}
        metrics = row.get("metrics") or {}
        if swept_param in params:
            param_value = params[swept_param]
        elif short_key in params:
            param_value = params[short_key]
        else:
            continue
        value = sweep_sla_filter.read_metric_value(metrics, metric_tag, stat)
        if value is not None:
            points.append((float(param_value), value))
    if not points:
        flat_key = f"{metric_tag}_{stat}"
        raise ValueError(
            f"post-process: sweep aggregate has no rows with parameter "
            f"{swept_param!r} and metric {metric_tag!r} (flat key {flat_key!r}); "
            f"check that the recipe swept that parameter and that the metric is "
            f"enabled (e.g. --streaming for time_to_first_token)."
        )
    points.sort(key=lambda pair: pair[0])
    return points
