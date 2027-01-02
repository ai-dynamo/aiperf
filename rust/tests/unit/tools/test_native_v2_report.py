# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source controls for the native-v2 report consumer contract.

These are pure source tests: no binaries, no cluster, no timing. They pin the
summary-selection rule, the per-type value field, finiteness, display unit, and
the fail-closed tenancy-proof shape that the integration proof depends on.
"""

from __future__ import annotations

import math

import pytest

from tests.harness.ttft_itl_schedule_report import (
    ReportContractError,
    metric_value,
    select_summary_series,
    series_stat_value,
    validate_node_tenancy_proof,
)


def entry(
    kind: str,
    stats: dict,
    *,
    unit: str = "ms",
    series: list | None = None,
) -> dict:
    return {
        "type": kind,
        "unit": unit,
        "group": "default",
        "higher_is_better": False,
        "series": series if series is not None else [{"labels": None, "stats": stats}],
    }


def report(tag: str, entry_value: dict) -> dict:
    return {"schema_version": "2.0", "metrics": {tag: entry_value}}


def test_sole_series_is_selected() -> None:
    selected = select_summary_series(entry("distribution", {"avg": 12.5}))
    assert selected["stats"]["avg"] == 12.5


def test_unique_unlabeled_aggregate_is_selected_among_labeled_series() -> None:
    value = entry(
        "distribution",
        {},
        series=[
            {"labels": {"model": "a"}, "stats": {"avg": 1.0}},
            {"labels": None, "stats": {"avg": 9.0}},
            {"labels": {"model": "b"}, "stats": {"avg": 2.0}},
        ],
    )
    assert select_summary_series(value)["stats"]["avg"] == 9.0


def test_omitted_labels_counts_as_the_unlabelled_aggregate() -> None:
    """The writer emits ``labels: null``; the reader also accepts an absent key.

    Both mean unlabelled. A series that omits ``labels`` is therefore the
    unlabelled aggregate exactly like one carrying ``labels: null``; the helper
    must not require the key to be present.
    """
    value = entry(
        "distribution",
        {},
        series=[
            {"labels": {"model": "a"}, "stats": {"avg": 1.0}},
            {"stats": {"avg": 9.0}},
        ],
    )
    assert select_summary_series(value)["stats"]["avg"] == 9.0


def test_labeled_only_series_has_no_aggregate() -> None:
    value = entry(
        "distribution",
        {},
        series=[
            {"labels": {"model": "a"}, "stats": {"avg": 1.0}},
            {"labels": {"model": "b"}, "stats": {"avg": 2.0}},
        ],
    )
    with pytest.raises(ReportContractError, match="no unlabeled aggregate"):
        select_summary_series(value)


def test_several_unlabeled_aggregates_are_ambiguous() -> None:
    value = entry(
        "distribution",
        {},
        series=[
            {"labels": None, "stats": {"avg": 1.0}},
            {"labels": None, "stats": {"avg": 2.0}},
        ],
    )
    with pytest.raises(ReportContractError, match="ambiguous"):
        select_summary_series(value)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"series": []},
        {"series": "not-a-list"},
        {"series": [{"labels": None}], "type": "distribution"},
    ],
)
def test_malformed_entries_fail_closed(value: dict) -> None:
    with pytest.raises(ReportContractError):
        select_summary_series(value)


def test_counter_uses_total() -> None:
    value = entry("counter", {"total": 12.0, "rate": 4.0})
    assert series_stat_value(value, select_summary_series(value)) == 12.0


def test_scalar_uses_value() -> None:
    value = entry("scalar", {"value": 7.0})
    assert series_stat_value(value, select_summary_series(value)) == 7.0


def test_distribution_uses_avg() -> None:
    value = entry("distribution", {"avg": 3.5, "count": 4})
    assert series_stat_value(value, select_summary_series(value)) == 3.5


@pytest.mark.parametrize("kind", ["counter", "scalar", "distribution"])
@pytest.mark.parametrize("raw", [None, "+inf", math.inf, -math.inf, math.nan, True])
def test_non_finite_or_non_numeric_summaries_fail(kind: str, raw: object) -> None:
    field = {"counter": "total", "scalar": "value", "distribution": "avg"}[kind]
    value = entry(kind, {field: raw})
    with pytest.raises(ReportContractError, match="not a finite number|not finite"):
        series_stat_value(value, select_summary_series(value))


def test_ratio_uses_avg() -> None:
    value = entry(
        "ratio",
        {"count": 10, "sum": 4, "avg": 40.0, "current": 40.0},
    )
    assert series_stat_value(value, select_summary_series(value)) == 40.0


def test_unknown_entry_type_fails() -> None:
    value = entry("histogram", {"avg": 1.0})
    with pytest.raises(ReportContractError, match="unsupported"):
        series_stat_value(value, select_summary_series(value))


def test_unit_is_pinned_not_converted() -> None:
    value = report(
        "time_to_first_token", entry("distribution", {"avg": 10.0}, unit="s")
    )
    with pytest.raises(ReportContractError, match="unit is 's'"):
        metric_value(value, "time_to_first_token", expected_unit="ms")


def test_missing_unit_fails_when_one_is_expected() -> None:
    value = report("time_to_first_token", entry("distribution", {"avg": 10.0}, unit=""))
    with pytest.raises(ReportContractError, match="unit is ''"):
        metric_value(value, "time_to_first_token", expected_unit="ms")


def test_metric_value_reads_the_contract() -> None:
    value = report("time_to_first_token", entry("distribution", {"avg": 10.0}))
    assert metric_value(value, "time_to_first_token", expected_unit="ms") == 10.0


def test_missing_metric_fails() -> None:
    with pytest.raises(ReportContractError, match="lacks metric"):
        metric_value({"metrics": {}}, "time_to_first_token", expected_unit="ms")


def test_tenancy_proof_requires_a_present_foreign_workload_list() -> None:
    assert not validate_node_tenancy_proof({"scope": "node", "node": "n1"}, "n1"), (
        "a missing foreign_workload key is not evidence of an empty node"
    )


def test_tenancy_proof_accepts_a_verified_empty_node() -> None:
    assert validate_node_tenancy_proof(
        {"scope": "node", "node": "n1", "foreign_workload": []}, "n1"
    )


def test_tenancy_proof_rejects_foreign_workload_and_mismatches() -> None:
    assert not validate_node_tenancy_proof(
        {"scope": "node", "node": "n1", "foreign_workload": [{"pid": 1}]}, "n1"
    )
    assert not validate_node_tenancy_proof(
        {"scope": "pod", "node": "n1", "foreign_workload": []}, "n1"
    )
    assert not validate_node_tenancy_proof(
        {"scope": "node", "node": "n2", "foreign_workload": []}, "n1"
    )
    assert not validate_node_tenancy_proof(
        {"scope": "node", "node": "n1", "foreign_workload": "none"}, "n1"
    )
    assert not validate_node_tenancy_proof(None, "n1")
