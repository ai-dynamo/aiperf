# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for job-detail chip cleanup helpers."""

from __future__ import annotations

import json
from pathlib import Path

from tests.ui.node_utils import run_node

UI_ROOT = (
    Path(__file__).resolve().parents[2] / "crates" / "kube" / "assets" / "operator-ui"
)
RUN_SELECTOR_PATH = UI_ROOT / "lib" / "run-selector.js"
CONDITION_HELPERS_PATH = UI_ROOT / "components" / "conditions-helpers.js"


def test_final_run_selector_uses_single_epoch_row_without_latest_pill() -> None:
    script = f"""
        import {{ buildRunSelectorRows }} from {RUN_SELECTOR_PATH.as_uri()!r};
        const rows = buildRunSelectorRows({{
          namespace: 'bench',
          name: 'job',
          hasLive: true,
          isRunning: false,
          current: '1779024475',
          epochs: [{{
            epoch: '1779024475',
            isLatest: true,
            mtimeEpoch: 1779024475,
            fileCount: 12,
          }}],
        }});
        console.log(JSON.stringify(rows));
    """

    rows = json.loads(run_node(script))

    assert rows == [
        {
            "kind": "epoch",
            "epoch": "1779024475",
            "label": "1779024475",
            "selected": True,
            "href": "#/jobs/bench/job/runs/1779024475",
            "fileCount": 12,
            "mtimeEpoch": 1779024475,
            "isLatest": False,
        }
    ]


def test_condition_chips_hide_success_noise_and_prettify_warnings() -> None:
    """A completed job shows the warning chip and no terminal chip.

    ``Failed=False`` is the healthy value for the negative-polarity ``Failed``
    condition (the producer stamps it alongside ``Complete=True``), so it must
    be hidden like every other healthy condition, never shown as a red
    ``condition-badge--false`` "Failed" chip on a successfully completed job.
    """
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'ConfigValid', status: 'True' }},
          {{ type: 'EndpointReachable', status: 'True' }},
          {{ type: 'PreflightPassed', status: 'True' }},
          {{ type: 'PreflightHasWarnings', status: 'True', reason: 'PreflightWarnings' }},
          {{ type: 'ResourcesCreated', status: 'True' }},
          {{ type: 'ResultsAvailable', status: 'True' }},
          {{ type: 'Failed', status: 'False', reason: 'JobCompleted' }},
          {{ type: 'Complete', status: 'True', reason: 'ResultsStored' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{ type: b.type, label: b.label, className: b.className }};
        }})));
    """

    badges = json.loads(run_node(script))

    assert badges == [
        {
            "type": "PreflightHasWarnings",
            "label": "Preflight warnings",
            "className": "condition-badge--progress",
        },
    ]


def test_failed_condition_is_the_red_chip_and_its_complement_is_hidden() -> None:
    """The producer stamps ``Failed=True`` with ``Complete=False``.

    The failure is the ``Failed`` condition, so it is the red chip; the
    complementary ``Complete=False`` must not be rendered as a red "Complete"
    chip while the actual failure is hidden.
    """
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'Complete', status: 'False', reason: 'JobFailed' }},
          {{ type: 'Failed', status: 'True', reason: 'JobFailed', message: 'OOMKilled' }},
        ]);
        console.log(JSON.stringify(badges.map(b => {{
          return {{ type: b.type, label: b.label, className: b.className }};
        }})));
    """

    assert json.loads(run_node(script)) == [
        {
            "type": "Failed",
            "label": "Failed",
            "className": "condition-badge--false",
        },
    ]


def test_cancelled_job_shows_neither_terminal_condition() -> None:
    """Cancellation stamps both terminal conditions ``False``."""
    script = f"""
        import {{ visibleConditionBadges }} from {CONDITION_HELPERS_PATH.as_uri()!r};
        const badges = visibleConditionBadges([
          {{ type: 'Complete', status: 'False', reason: 'JobCancelled' }},
          {{ type: 'Failed', status: 'False', reason: 'JobCancelled' }},
        ]);
        console.log(JSON.stringify(badges));
    """

    assert json.loads(run_node(script)) == []
