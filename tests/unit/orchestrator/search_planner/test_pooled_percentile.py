# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pooled-sample percentile helper used by the Optuna planner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.orchestrator.models import RunResult
from aiperf.orchestrator.search_planner._pooled_percentile import (
    percentile_from_stat,
    pooled_percentile_from_results,
)

TTFT = "time_to_first_token"


def _row(
    phase: str, value: Any, *, metric: str = TTFT, error: dict | None = None
) -> dict:
    return {
        "metadata": {"benchmark_phase": phase},
        "metrics": {metric: {"value": value, "unit": "ms"}},
        "error": error,
    }


def _trial(tmp_path: Path, name: str, rows: list[dict]) -> RunResult:
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "profile_export.jsonl").write_bytes(
        b"\n".join(orjson.dumps(row) for row in rows) + b"\n"
    )
    return RunResult(label=name, success=True, artifacts_path=run_dir)


@pytest.mark.parametrize(
    ("stat", "expected"),
    [("p50", 50.0), ("p90", 90.0), ("p95", 95.0), ("p99", 99.0), ("avg", None)],
)
def test_percentile_from_stat(stat: str, expected: float | None) -> None:
    assert percentile_from_stat(stat) == expected


def test_pools_samples_across_trials(tmp_path: Path) -> None:
    results = [
        _trial(tmp_path, "t0", [_row("profiling", v) for v in (1.0, 2.0)]),
        _trial(tmp_path, "t1", [_row("profiling", v) for v in (3.0, 4.0)]),
    ]
    assert pooled_percentile_from_results(results, TTFT, 50.0) == 2.5


def test_excludes_warmup_records(tmp_path: Path) -> None:
    rows = [_row("warmup", 5000.0)] * 2 + [_row("profiling", 100.0)] * 8
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 90.0) == 100.0


def test_excludes_error_records(tmp_path: Path) -> None:
    rows = [_row("profiling", 100.0)] * 4 + [
        _row("profiling", 9000.0, error={"code": 500, "message": "boom"})
    ]
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 99.0) == 100.0


def test_only_warmup_samples_returns_none(tmp_path: Path) -> None:
    results = [_trial(tmp_path, "t0", [_row("warmup", 5000.0)] * 3)]
    assert pooled_percentile_from_results(results, TTFT, 50.0) is None


def test_skips_non_numeric_and_other_metrics(tmp_path: Path) -> None:
    rows = [
        _row("profiling", 10.0),
        _row("profiling", [1.0, 2.0]),
        _row("profiling", 7.0, metric="request_latency"),
    ]
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 50.0) == 10.0


def test_missing_jsonl_returns_none(tmp_path: Path) -> None:
    present = _trial(tmp_path, "t0", [_row("profiling", 1.0)])
    missing_dir = tmp_path / "t1"
    missing_dir.mkdir()
    missing = RunResult(label="t1", success=True, artifacts_path=missing_dir)
    assert pooled_percentile_from_results([present, missing], TTFT, 50.0) is None


def test_ignores_failed_trials(tmp_path: Path) -> None:
    ok = _trial(tmp_path, "t0", [_row("profiling", 1.0)])
    failed = RunResult(label="t1", success=False, error="endpoint failed")
    assert pooled_percentile_from_results([ok, failed], TTFT, 50.0) == 1.0
