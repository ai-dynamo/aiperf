# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for seeding the on-PVC layout consumed by the operator results-server.

Designed to be the one source of truth for seeded data, so its shape stays
consistent across test files. Helpers
return paths so the caller can layer extra fixtures on top.

Every helper is a thin wrapper around the disk layout — no fancy state, no
hidden globals. Authoring an adversarial test should feel like::

    def test_partial_summary_renders_phase_unknown(harness):
        seed_run(
            harness.results_dir, ns="ns1", name="j", epoch="1714069323",
            summary={"status": "Cancelled"},
        )
        page = harness.goto_job_detail("ns1", "j", epoch="1714069323")
        assert "Operator API unreachable" not in page.locator("body").inner_text()
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def seed_run(
    base: Path,
    *,
    ns: str,
    name: str,
    epoch: str,
    summary: dict[str, Any] | None = None,
    conditions: list[dict[str, Any]] | None = None,
    extra_files: dict[str, bytes] | None = None,
    is_latest: bool = False,
    sweep_marker: dict[str, Any] | None = None,
    results_ready: bool = True,
) -> Path:
    """Create ``<base>/<ns>/<name>/<epoch>/`` with the requested artifacts.

    Args:
        base: Session-shared results directory.
        ns: Namespace component of the on-disk path.
        name: AIPerfJob name component of the on-disk path.
        epoch: Decimal-seconds run epoch (validated against EPOCH_RE upstream;
            must be 10 digits like "1714069323").
        summary: Body to write at ``profile_export_aiperf.json``. ``None``
            seeds a run dir with no summary.
        conditions: Optional list to write at ``conditions.json``.
        extra_files: Map of relative filename -> bytes. Useful for seeding
            run-scoped artifacts the results router serves (e.g.,
            ``profile_export_genai_perf.csv``).
        is_latest: If True, also write ``<base>/<ns>/<name>/latest.txt``
            pointing at this epoch.
        sweep_marker: Optional dict written to ``<base>/<ns>/<name>/sweep.json``
            for sweep-linkage tests. Reused across epochs of the same name.
        results_ready: Whether to write the ``.aiperf_results_ready.json``
            marker. The native results server gates both the archived job
            projection and top-level artifact GETs on this marker, so it
            defaults to True. Pass False only to exercise the un-ready path.

    Returns:
        The run directory path.
    """
    run = base / ns / name / epoch
    run.mkdir(parents=True, exist_ok=True)
    if summary is not None:
        (run / "profile_export_aiperf.json").write_text(json.dumps(summary))
    if conditions is not None:
        (run / "conditions.json").write_text(json.dumps(conditions))
    if extra_files:
        for rel, data in extra_files.items():
            target = run / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    if is_latest:
        (base / ns / name / "latest.txt").write_text(epoch)
    if sweep_marker is not None:
        (base / ns / name / "sweep.json").write_text(json.dumps(sweep_marker))
    if results_ready:
        seed_results_ready(run)
    return run


def seed_results_ready(run: Path) -> None:
    """Drop the ``.aiperf_results_ready.json`` marker so the results server
    will serve the archived job projection and top-level files. Without this
    marker the server refuses artifact GETs and reports the archived epoch as
    incomplete (see ``READY_MARKER`` in the kube crate's ``runs_index::schema``)."""
    (run / ".aiperf_results_ready.json").write_text(
        json.dumps({"ready_at": int(time.time())})
    )


def seed_sweep_aggregate(
    base: Path,
    *,
    ns: str,
    sweep: str,
    epoch: str,
    aggregate: dict[str, Any] | None = None,
    children: list[dict[str, Any]] | None = None,
    summary: dict[str, Any] | None = None,
    runs: list[dict[str, Any]] | None = None,
    is_latest: bool = False,
) -> Path:
    """Create ``<base>/<ns>/sweeps/<sweep>/<epoch>/`` with aggregate artifacts.

    Mirrors the layout the sweep-controller harvester writes — the operator
    reads ``aggregate.json`` and ``children.json`` (see the sweep-archive
    readers in the results crate's ``results_layout::sweep`` module).

    Args:
        aggregate: Body for ``aggregate.json`` — the cross-variation rollup the
            operator consumes.
        children: Body for ``children.json`` — per-variation slim summaries
            (``runs`` schema).
        summary, runs: Additional files: ``summary`` writes ``profile_export_aiperf.json`` and
            ``runs`` writes ``runs.json``. Prefer ``aggregate``/``children``
            for new tests — those are what the operator actually reads.
        is_latest: Also write ``latest.txt`` pointing at this epoch.
    """
    sweep_dir = base / ns / "sweeps" / sweep / epoch
    sweep_dir.mkdir(parents=True, exist_ok=True)
    if aggregate is not None:
        (sweep_dir / "aggregate.json").write_text(json.dumps(aggregate))
    if children is not None:
        (sweep_dir / "children.json").write_text(json.dumps(children))
    if summary is not None:
        (sweep_dir / "profile_export_aiperf.json").write_text(json.dumps(summary))
    if runs is not None:
        (sweep_dir / "runs.json").write_text(json.dumps(runs))
    if is_latest:
        (base / ns / "sweeps" / sweep / "latest.txt").write_text(epoch)
    return sweep_dir


# Canonical successful summary used as the baseline for "happy" tests.
def good_summary(
    *,
    throughput_rps: float = 100.0,
    latency_p99_ms: float = 50.0,
    model: str = "llama3-8b",
    endpoint: str = "http://srv:8000/v1",
    request_count: int = 1000,
) -> dict[str, Any]:
    """Return a profile_export-shaped dict that exercises all the KPI paths
    the dashboard reads. Use as a starting point and mutate from there.
    """
    return {
        "status": "Succeeded",
        "start_time": "2026-05-19T00:00:00Z",
        "end_time": "2026-05-19T00:05:00Z",
        "request_throughput": {"avg": throughput_rps, "unit": "requests/sec"},
        "request_latency": {"avg": latency_p99_ms / 2, "p99": latency_p99_ms},
        "time_to_first_token": {"avg": 30.0, "p99": 80.0},
        "output_token_throughput": {"avg": 800.0},
        "inter_token_latency": {"avg": 5.0},
        "request_count": {"avg": request_count, "unit": "count"},
        "input_config": {
            "models": {"items": [{"name": model}]},
            "endpoint": {"urls": [endpoint]},
        },
    }
