# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Consumer contract for the native-v2 report metrics used by TTFT/ITL proofs.

The native-v2 report stores each metric as a ``MetricEntry``:

    {"type": "distribution"|"counter"|"scalar"|"histogram"|"ratio",
     "unit": "ms",
     "group": ...,
     "higher_is_better": ...,
     "series": [{"labels": null|{...}, "stats": {...}}]}

The summary value is the **sole series**, or the **unique series whose
``labels`` is null** when several labeled series exist. The stats object is
untagged, so the value field depends on the entry ``type``: ``counter`` carries
``total``, ``scalar`` carries ``value``, ``distribution`` carries ``avg``, and
``ratio`` carries ``avg``. This module owns exactly that rule so both the
integration proof and its unit controls read one contract.

Nothing here is a performance model: the values are finite numbers in the
report's display unit.
"""

from __future__ import annotations

import math
from typing import Any


class ReportContractError(ValueError):
    """The report entry does not satisfy the consumer contract."""


def select_summary_series(entry: Any) -> dict[str, Any]:
    """Return the sole series or the unique unlabeled aggregate.

    Mirrors ``summary_series`` in
    the ``core`` crate's report output module: a series is unlabeled
    when it carries no ``labels`` object (``labels`` is null or absent), not when
    its label map happens to be empty.
    """
    if not isinstance(entry, dict):
        raise ReportContractError(f"metric entry is not an object: {entry!r}")
    series = entry.get("series")
    if not isinstance(series, list) or not series:
        raise ReportContractError(f"metric entry has no series: {entry!r}")
    if len(series) == 1:
        return _series_object(series[0])
    unlabeled = [
        item for item in series if isinstance(item, dict) and item.get("labels") is None
    ]
    if len(unlabeled) == 1:
        return unlabeled[0]
    if not unlabeled:
        raise ReportContractError(
            "several labeled series and no unlabeled aggregate to summarize"
        )
    raise ReportContractError("several unlabeled aggregates make the summary ambiguous")


def _series_object(series: Any) -> dict[str, Any]:
    if not isinstance(series, dict):
        raise ReportContractError(f"series is not an object: {series!r}")
    if not isinstance(series.get("stats"), dict):
        raise ReportContractError(f"series has no stats object: {series!r}")
    return series


def series_stat_value(entry: dict[str, Any], series: dict[str, Any]) -> float:
    """Read the finite summary value from one series using the entry ``type``."""
    kind = entry.get("type")
    stats = series.get("stats")
    if not isinstance(stats, dict):
        raise ReportContractError(f"series has no stats object: {series!r}")
    if kind == "counter":
        raw = stats.get("total")
    elif kind == "scalar":
        raw = stats.get("value")
    elif kind == "distribution":
        raw = stats.get("avg")
    elif kind == "ratio":
        # RatioStats: count/sum are integers, avg/current are ReportValue.
        raw = stats.get("avg")
    else:
        raise ReportContractError(f"unsupported metric entry type: {kind!r}")
    return _finite_number(raw, kind)


def _finite_number(raw: Any, kind: Any) -> float:
    # bool is an int subclass; a boolean is never a metric value.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ReportContractError(f"{kind!r} summary is not a finite number: {raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ReportContractError(f"{kind!r} summary is not finite: {raw!r}")
    return value


def metric_value(report: Any, tag: str, *, expected_unit: str | None = None) -> float:
    """Return one metric's finite summary value from a native-v2 report.

    ``expected_unit`` pins the display unit (for TTFT/ITL this is ``"ms"``); a
    mismatch is a contract error, never a silent conversion.
    """
    if not isinstance(report, dict):
        raise ReportContractError("report is not an object")
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ReportContractError("report has no metrics object")
    if tag not in metrics:
        raise ReportContractError(f"report lacks metric {tag!r}")
    entry = metrics[tag]
    if not isinstance(entry, dict):
        raise ReportContractError(f"metric {tag!r} is not an object")
    if expected_unit is not None:
        unit = entry.get("unit")
        if unit != expected_unit:
            raise ReportContractError(
                f"metric {tag!r} unit is {unit!r}, expected {expected_unit!r}"
            )
    series = select_summary_series(entry)
    return series_stat_value(entry, series)


def validate_node_tenancy_proof(proof: Any, host: str) -> bool:
    """True only for a complete, node-scope, foreign-workload-free proof.

    ``foreign_workload`` must be **present and a list**; an absent key is not
    evidence of an empty node. A shared venue can never satisfy this, and this
    function never fabricates a proof.
    """
    if not isinstance(proof, dict):
        return False
    if proof.get("scope") != "node":
        return False
    if proof.get("node") != host:
        return False
    if "foreign_workload" not in proof:
        return False
    foreign = proof["foreign_workload"]
    if not isinstance(foreign, list):
        return False
    return len(foreign) == 0
