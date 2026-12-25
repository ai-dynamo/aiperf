# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional edge-case tests for operator condition badge helpers."""

from __future__ import annotations

import json
from pathlib import Path

from tests.ui.node_utils import run_node

CONDITION_HELPERS_PATH = (
    Path(__file__).resolve().parents[2]
    / "crates"
    / "kube"
    / "assets"
    / "operator-ui"
    / "components"
    / "conditions-helpers.js"
)


def test_visible_condition_badges_hide_noisy_success_conditions_case_insensitively() -> (
    None
):
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'ConfigValid', status: 'True' }},
          {{ type: 'EndpointReachable', status: 'TRUE' }},
          {{ type: 'ResourcesCreated', status: 'true' }},
          {{ type: 'ResultsAvailable', status: 'False', reason: 'WaitingForArtifacts' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{ type: b.type, label: b.label, className: b.className }};
        }})));
    """

    assert json.loads(run_node(script)) == [
        {
            "type": "ResultsAvailable",
            "label": "Results",
            "className": "condition-badge--progress",
        }
    ]


def test_visible_condition_badges_hide_false_terminal_counterpart_conditions() -> None:
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'Complete', status: 'False', reason: 'FailedConditionFalse' }},
          {{ type: 'Failed', status: 'False', reason: 'CompleteConditionFalse' }},
          {{ type: 'ResultsAvailable', status: 'False', reason: 'WaitingForArtifacts' }},
        ]);
        console.log(JSON.stringify(badges.map(b => b.type)));
    """

    assert json.loads(run_node(script)) == ["ResultsAvailable"]


def test_warning_conditions_are_prettified_and_progress_classed() -> None:
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'PreflightHasWarnings', status: 'True', reason: 'PreflightWarnings' }},
          {{ type: 'EndpointHasWarnings', status: 'Unknown', message: 'TLS warning ignored' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{ type: b.type, label: b.label, className: b.className }};
        }})));
    """

    assert json.loads(run_node(script)) == [
        {
            "type": "PreflightHasWarnings",
            "label": "Preflight warnings",
            "className": "condition-badge--progress",
        },
        {
            "type": "EndpointHasWarnings",
            "label": "Endpoint Warnings",
            "className": "condition-badge--progress",
        },
    ]


def test_no_warnings_false_condition_is_hidden_as_healthy() -> None:
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'ConfigValid', status: 'True' }},
          {{ type: 'PreflightHasWarnings', status: 'False', reason: 'NoWarnings' }},
        ]);
        console.log(JSON.stringify(badges));
    """

    assert json.loads(run_node(script)) == []


def test_unknown_condition_type_falls_back_to_readable_label_and_unknown_class() -> (
    None
):
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'CacheHasWarmupDrift', status: 'Maybe', reason: 'ControllerDidNotSay' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{ type: b.type, label: b.label, className: b.className }};
        }})));
    """

    assert json.loads(run_node(script)) == [
        {
            "type": "CacheHasWarmupDrift",
            "label": "Cache Warmup Drift",
            "className": "condition-badge--unknown",
        }
    ]


def test_visible_condition_badge_summary_keeps_filtered_order_and_overflow_count() -> (
    None
):
    script = f"""
        import {{ visibleConditionBadgeSummary }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const summary = visibleConditionBadgeSummary([
          {{ type: 'ConfigValid', status: 'True' }},
          {{ type: 'FirstProblem', status: 'False' }},
          {{ type: 'EndpointReachable', status: 'True' }},
          {{ type: 'SecondProblem', status: 'Unknown' }},
          {{ type: 'ThirdProblem', status: 'False' }},
        ], 2);
        console.log(JSON.stringify({{
          types: summary.badges.map(b => b.type),
          overflow: summary.overflow,
        }}));
    """

    assert json.loads(run_node(script)) == {
        "types": ["FirstProblem", "SecondProblem"],
        "overflow": 1,
    }


def test_missing_status_reason_and_message_fields_do_not_break_badge_mapping() -> None:
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'ControllerHasNoOpinion' }},
          {{ type: 'WorkerNeedsRecords', status: 'False' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{
            type: b.type,
            label: b.label,
            className: b.className,
            hasMessage: Object.prototype.hasOwnProperty.call(b, 'message'),
          }};
        }})));
    """

    assert json.loads(run_node(script)) == [
        {
            "type": "ControllerHasNoOpinion",
            "label": "Controller No Opinion",
            "className": "condition-badge--unknown",
            "hasMessage": True,
        },
        {
            "type": "WorkerNeedsRecords",
            "label": "Worker Needs Records",
            "className": "condition-badge--false",
            "hasMessage": True,
        },
    ]


# Every `ConditionType` the operator writes, mirroring
# `crates/core/src/kubernetes_contracts/status.rs`. `healthy` is the status value
# that means "this condition is satisfied"; `count` is what the diagnostics
# warning badge must show for that single condition.
_CONDITION_POLARITY = [
    # type,                  healthy, unhealthy, warning-count-at-unhealthy, class
    ("ConfigValid", "True", "False", 1, "condition-badge--false"),
    ("EndpointReachable", "True", "False", 1, "condition-badge--false"),
    ("PreflightPassed", "True", "False", 1, "condition-badge--false"),
    ("ResourcesCreated", "True", "False", 1, "condition-badge--false"),
    ("WorkersReady", "True", "False", 1, "condition-badge--false"),
    ("WorkersStopped", "True", "False", 1, "condition-badge--false"),
    ("BenchmarkRunning", "True", "False", 1, "condition-badge--false"),
    ("ResultsAvailable", "True", "False", 1, "condition-badge--false"),
    ("IndexUpdated", "True", "False", 1, "condition-badge--false"),
    # Negative polarity: the operator reports the problem at `True`.
    ("PreflightHasWarnings", "False", "True", 1, "condition-badge--progress"),
    # `Complete=False` is the complement of a failure/cancellation, not news.
    ("Complete", "True", "False", 0, None),
    ("Failed", "False", "True", 1, "condition-badge--false"),
]


def test_every_condition_type_is_classified_by_its_own_polarity() -> None:
    """Enumerate the whole `ConditionType` enum, not just the warning instance.

    A single `status !== 'True'` / `=== 'True'` test assumes positive polarity.
    Two condition types are negative-polarity (`PreflightHasWarnings`, `Failed`)
    and a third (`Complete`) has a `False` value that is the complement of a
    failure rather than a warning of its own. This pins healthy, unhealthy and
    `Unknown` for every type so a future count, filter or colour cannot invert
    one of them silently.
    """
    rows = [
        {
            "type": type_name,
            "healthyStatus": healthy,
            "unhealthyStatus": unhealthy,
            "unhealthyCount": unhealthy_count,
            "unhealthyClass": unhealthy_class,
        }
        for type_name, healthy, unhealthy, unhealthy_count, unhealthy_class in _CONDITION_POLARITY
    ]
    script = f"""
        import {{ isConditionHealthy, visibleConditionBadges, visibleConditionCount }}
          from {CONDITION_HELPERS_PATH.as_uri()!r};
        const rows = {json.dumps(rows)};
        console.log(JSON.stringify(rows.map(row => {{
          const healthy = {{ type: row.type, status: row.healthyStatus }};
          const unhealthy = {{ type: row.type, status: row.unhealthyStatus }};
          const unknown = {{ type: row.type, status: 'Unknown' }};
          const badges = visibleConditionBadges([unhealthy]);
          return {{
            type: row.type,
            healthyIsHealthy: isConditionHealthy(healthy),
            healthyCount: visibleConditionCount([healthy]),
            unhealthyIsHealthy: isConditionHealthy(unhealthy),
            unhealthyCount: visibleConditionCount([unhealthy]),
            unknownIsHealthy: isConditionHealthy(unknown),
            unknownCount: visibleConditionCount([unknown]),
            unhealthyClass: badges.length > 0 ? badges[0].className : null,
          }};
        }})));
    """

    observed = json.loads(run_node(script))

    for row, (type_name, _healthy, _unhealthy, unhealthy_count, unhealthy_class) in zip(
        observed, _CONDITION_POLARITY, strict=True
    ):
        assert row["type"] == type_name
        assert row["healthyIsHealthy"] is True, type_name
        assert row["healthyCount"] == 0, type_name
        assert row["unhealthyIsHealthy"] is False, type_name
        assert row["unhealthyCount"] == unhealthy_count, type_name
        # `Unknown` is never healthy for either polarity: the operator has not
        # established the fact, so it must stay visible and counted.
        assert row["unknownIsHealthy"] is False, type_name
        assert row["unknownCount"] == 1, type_name
        assert row["unhealthyClass"] == unhealthy_class, type_name
