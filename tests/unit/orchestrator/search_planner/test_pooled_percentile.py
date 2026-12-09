# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pooled-sample percentile helper used by the Optuna planner."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import orjson
import pytest
from pytest import param

from aiperf.config.config import BenchmarkConfig
from aiperf.config.sweep import AdaptiveSearchSweep, Objective
from aiperf.config.sweep.adaptive import SearchSpaceDimension
from aiperf.orchestrator import jsonl_loader
from aiperf.orchestrator.aggregation.sweep import OptimizationDirection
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


def _trial(
    tmp_path: Path, name: str, rows: list[dict], *, success: bool = True
) -> RunResult:
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "profile_export.jsonl").write_bytes(
        b"\n".join(orjson.dumps(row) for row in rows) + b"\n"
    )
    return RunResult(label=name, success=success, artifacts_path=run_dir)


@pytest.mark.parametrize(
    ("stat", "expected"),
    [
        param("p50", 50.0, id="p50"),
        param("p90", 90.0, id="p90"),
        param("p95", 95.0, id="p95"),
        param("p99", 99.0, id="p99"),
        param("avg", None, id="avg_not_a_percentile"),
    ],
)  # fmt: skip
def test_percentile_from_stat_known_stats_map_to_numpy_percentile(
    stat: str, expected: float | None
) -> None:
    assert percentile_from_stat(stat) == expected


def test_pooled_percentile_two_trials_pools_all_samples(tmp_path: Path) -> None:
    results = [
        _trial(tmp_path, "t0", [_row("profiling", v) for v in (1.0, 2.0)]),
        _trial(tmp_path, "t1", [_row("profiling", v) for v in (3.0, 4.0)]),
    ]
    assert pooled_percentile_from_results(results, TTFT, 50.0) == 2.5


def test_pooled_percentile_warmup_rows_excluded_from_pool(tmp_path: Path) -> None:
    rows = [_row("warmup", 5000.0)] * 2 + [_row("profiling", 100.0)] * 8
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 90.0) == 100.0


def test_pooled_percentile_error_rows_excluded_from_pool(tmp_path: Path) -> None:
    rows = [_row("profiling", 100.0)] * 4 + [
        _row("profiling", 9000.0, error={"code": 500, "message": "boom"})
    ]
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 99.0) == 100.0


def test_pooled_percentile_only_warmup_rows_returns_none(tmp_path: Path) -> None:
    results = [_trial(tmp_path, "t0", [_row("warmup", 5000.0)] * 3)]
    assert pooled_percentile_from_results(results, TTFT, 50.0) is None


def test_pooled_percentile_non_numeric_and_other_metrics_skipped(
    tmp_path: Path,
) -> None:
    rows = [
        _row("profiling", 10.0),
        _row("profiling", [1.0, 2.0]),
        _row("profiling", 7.0, metric="request_latency"),
    ]
    results = [_trial(tmp_path, "t0", rows)]
    assert pooled_percentile_from_results(results, TTFT, 50.0) == 10.0


def test_pooled_percentile_missing_jsonl_returns_none(tmp_path: Path) -> None:
    present = _trial(tmp_path, "t0", [_row("profiling", 1.0)])
    missing_dir = tmp_path / "t1"
    missing_dir.mkdir()
    missing = RunResult(label="t1", success=True, artifacts_path=missing_dir)
    assert pooled_percentile_from_results([present, missing], TTFT, 50.0) is None


def test_pooled_percentile_failed_trial_excluded_from_pool(tmp_path: Path) -> None:
    ok = _trial(tmp_path, "t0", [_row("profiling", 1.0)])
    # The failed trial has a readable JSONL with a distinct sample, so only the
    # success check keeps it out of the pool.
    failed = _trial(tmp_path, "t1", [_row("profiling", 9.0)] * 3, success=False)
    assert pooled_percentile_from_results([ok, failed], TTFT, 50.0) == 1.0


class _FailingAfterFirstLine:
    """File stand-in that yields one line, then raises like a mid-read I/O error."""

    def __init__(self, path: Path) -> None:
        self._lines = path.read_bytes().splitlines(keepends=True)

    def __enter__(self) -> _FailingAfterFirstLine:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __iter__(self) -> Iterator[bytes]:
        yield self._lines[0]
        raise OSError(5, "Input/output error")


def test_pooled_percentile_read_error_mid_file_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = _trial(tmp_path, "t0", [_row("profiling", v) for v in (1.0, 2.0)])
    broken = _trial(tmp_path, "t1", [_row("profiling", v) for v in (50.0, 60.0)])
    real_open = open

    def fake_open(path: Path, *args: Any, **kwargs: Any) -> IO[bytes] | Any:
        if Path(path).parent == broken.artifacts_path:
            return _FailingAfterFirstLine(Path(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(jsonl_loader, "open", fake_open, raising=False)
    # A pool from the readable trial alone would reach the planner as a full
    # observation, so the read error degrades to mean like a missing file.
    assert pooled_percentile_from_results([ok, broken], TTFT, 100.0) is None


def test_pooled_percentile_jsonl_vanishes_before_read_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = _trial(tmp_path, "t0", [_row("profiling", 1.0)])
    gone = _trial(tmp_path, "t1", [_row("profiling", 9.0)])
    real_exists = Path.exists
    checks: dict[Path, int] = {}

    def exists_then_vanish(self: Path) -> bool:
        # First check (the caller's) sees the file; the loader's own check
        # runs after it was removed.
        if self.parent == gone.artifacts_path:
            checks[self] = checks.get(self, 0) + 1
            if checks[self] > 1:
                return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", exists_then_vanish)
    assert pooled_percentile_from_results([ok, gone], TTFT, 50.0) is None


def _prefixed_trial(
    tmp_path: Path, name: str, jsonl_filename: str, rows: list[dict]
) -> RunResult:
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / jsonl_filename).write_bytes(
        b"\n".join(orjson.dumps(row) for row in rows) + b"\n"
    )
    return RunResult(label=name, success=True, artifacts_path=run_dir)


def test_pooled_percentile_prefixed_jsonl_filename_pools_prefixed_file(
    tmp_path: Path,
) -> None:
    results = [
        _prefixed_trial(
            tmp_path, "t0", "run_a.jsonl", [_row("profiling", v) for v in (1.0, 2.0)]
        ),
        _prefixed_trial(
            tmp_path, "t1", "run_a.jsonl", [_row("profiling", v) for v in (3.0, 4.0)]
        ),
    ]
    assert (
        pooled_percentile_from_results(
            results, TTFT, 50.0, jsonl_filename="run_a.jsonl"
        )
        == 2.5
    )


def test_pooled_percentile_prefixed_jsonl_default_name_returns_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    results = [_prefixed_trial(tmp_path, "t0", "run_a.jsonl", [_row("profiling", 1.0)])]
    with caplog.at_level(logging.WARNING):
        assert pooled_percentile_from_results(results, TTFT, 50.0) is None
    # The warning names the file it looked for, so the user can tell a
    # prefix mismatch from a missing --export-level records.
    assert str(tmp_path / "t0" / "profile_export.jsonl") in caplog.text


def _prefixed_base_config(prefix: str | None) -> BenchmarkConfig:
    data: dict[str, Any] = {
        "models": ["m"],
        "endpoint": {"urls": ["http://x"], "type": "chat"},
        "datasets": [{"name": "profiling", "type": "synthetic"}],
        "phases": [
            {
                "name": "profiling",
                "type": "concurrency",
                "concurrency": 1,
                "requests": 10,
            }
        ],
    }
    if prefix is not None:
        data["artifacts"] = {"prefix": prefix}
    return BenchmarkConfig.model_validate(data)


def _pooled_sweep_cfg() -> AdaptiveSearchSweep:
    return AdaptiveSearchSweep(
        search_space=[
            SearchSpaceDimension(
                path="phases.profiling.concurrency", lo=1, hi=100, kind="int"
            )
        ],
        objectives=[
            Objective(
                metric=TTFT,
                stat="p90",
                direction=OptimizationDirection.MINIMIZE,
            )
        ],
        max_iterations=5,
        n_initial_points=2,
        random_seed=42,
        optuna_sampler="tpe",
        objective_pooling="pooled",
    )


@pytest.mark.parametrize(
    ("prefix", "expected_filename"),
    [
        param(None, "profile_export.jsonl", id="default_name"),
        param("run_a", "run_a.jsonl", id="prefixed_name"),
    ],
)  # fmt: skip
def test_optuna_planner_pooled_objective_uses_artifacts_jsonl_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str | None,
    expected_filename: str,
) -> None:
    pytest.importorskip("optuna")
    from aiperf.orchestrator.search_planner import optuna_planner

    seen: list[str | None] = []
    real = optuna_planner.pooled_percentile_from_results

    def spy(*args: Any, **kwargs: Any) -> float | None:
        seen.append(kwargs.get("jsonl_filename"))
        return real(*args, **kwargs)

    monkeypatch.setattr(optuna_planner, "pooled_percentile_from_results", spy)
    planner = optuna_planner.OptunaSearchPlanner(
        _prefixed_base_config(prefix), _pooled_sweep_cfg()
    )
    results = [
        _prefixed_trial(
            tmp_path,
            "t0",
            expected_filename,
            [_row("warmup", 5000.0)] + [_row("profiling", v) for v in (10.0, 20.0)],
        ),
        _prefixed_trial(
            tmp_path,
            "t1",
            expected_filename,
            [_row("profiling", v) for v in (30.0, 40.0)],
        ),
    ]
    # Pooled p90 over 10, 20, 30, 40 (warmup excluded) is 37; the mean of the
    # per-trial p90 summary values would be absent here, so a 37 result also
    # shows the pooled path ran instead of the mean fallback.
    assert planner._extract_objective_vector(results) == [pytest.approx(37.0)]
    assert seen == [expected_filename]
