# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for dashboard pure helpers."""

from __future__ import annotations

import json
from pathlib import Path

from tests.ui.node_utils import run_node

DASHBOARD_HELPERS_PATH = (
    Path(__file__).resolve().parents[2]
    / "crates"
    / "kube"
    / "assets"
    / "operator-ui"
    / "pages"
    / "dashboard-helpers.js"
)


def test_recent_jobs_includes_failed_jobs_in_created_order() -> None:
    script = f"""
        import {{ recentJobs }} from {DASHBOARD_HELPERS_PATH.as_uri()!r};
        const jobs = [
          {{ name: 'old-completed', phase: 'Succeeded', created: '2026-05-17T10:00:00Z' }},
          {{ name: 'new-failed', phase: 'Failed', created: '2026-05-17T12:00:00Z' }},
          {{ name: 'running', phase: 'Running', created: '2026-05-17T13:00:00Z' }},
          {{ name: 'new-error', phase: 'Error', created: '2026-05-17T11:00:00Z' }},
        ];
        console.log(JSON.stringify(recentJobs(jobs).map(j => j.name)));
    """

    assert json.loads(run_node(script)) == [
        "new-failed",
        "new-error",
        "old-completed",
    ]


def test_group_jobs_by_model_keeps_peer_model_names_as_own_rows() -> None:
    # Peer JSON carries `__proto__` as an ordinary own key; `constructor` is an
    # inherited member of a plain object. Both must group like any other name.
    peer_json = (
        '[{"name":"a","model":"__proto__"},{"name":"b","model":"constructor"},'
        '{"name":"c","model":"constructor"},{"name":"d"}]'
    )
    script = f"""
        import {{ groupJobsByModel }} from {DASHBOARD_HELPERS_PATH.as_uri()!r};
        const groups = groupJobsByModel(JSON.parse({peer_json!r}));
        console.log(JSON.stringify({{
          keys: Object.keys(groups),
          protoOwn: Object.hasOwn(groups, '__proto__'),
          grouped: Object.entries(groups).map(([k, v]) => [k, v.map(j => j.name)]),
        }}));
    """

    assert json.loads(run_node(script)) == {
        "keys": ["__proto__", "constructor", "unknown"],
        "protoOwn": True,
        "grouped": [
            ["__proto__", ["a"]],
            ["constructor", ["b", "c"]],
            ["unknown", ["d"]],
        ],
    }


def test_summary_map_keeps_peer_job_ids_off_the_prototype_chain() -> None:
    peer_json = (
        '[{"job_id":"__proto__","request_throughput_avg":7},'
        '{"job_id":"run-1","request_throughput_avg":3}]'
    )
    script = f"""
        import {{
          emptySummaryMap, enrichJobsFromSummaries, summaryMapFromEntries,
        }} from {DASHBOARD_HELPERS_PATH.as_uri()!r};
        const map = summaryMapFromEntries(JSON.parse({peer_json!r}));
        const jobs = [{{ name: 'constructor' }}, {{ name: 'run-1' }}, {{ name: '__proto__' }}];
        const enriched = enrichJobsFromSummaries(jobs, map);
        // A job id with no entry must not read an inherited member of an empty map.
        const bare = enrichJobsFromSummaries([{{ name: 'constructor' }}], emptySummaryMap());
        console.log(JSON.stringify({{
          keys: Object.keys(map),
          throughput: enriched.map(j => j.throughputRps ?? null),
          bare: bare.map(j => Object.keys(j)),
        }}));
    """

    assert json.loads(run_node(script)) == {
        "keys": ["__proto__", "run-1"],
        "throughput": [None, 3, 7],
        "bare": [["name"]],
    }
