# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restart determinism for Kubernetes adaptive sweeps."""

from __future__ import annotations

from types import SimpleNamespace

import orjson
import pytest

pytest.importorskip("optuna")

from aiperf.common.models.export_models import JsonMetricResult  # noqa: E402
from aiperf.orchestrator.models import RunResult  # noqa: E402
from aiperf.orchestrator.search_planner import (  # noqa: E402
    read_search_checkpoint,
    restore_planner_history,
)
from aiperf.orchestrator.search_planner.bayesian import (  # noqa: E402
    BayesianSearchPlanner,
)
from aiperf.orchestrator.search_planner.monotonic import (  # noqa: E402
    MonotonicSLASearchPlanner,
)
from aiperf.orchestrator.search_planner.multi_tier_planner import (  # noqa: E402
    MultiTierPlanner,
)
from aiperf.orchestrator.search_planner.optuna_planner import (  # noqa: E402
    OptunaSearchPlanner,
)
from aiperf.orchestrator.search_planner.recovery import (  # noqa: E402
    SEARCH_CHECKPOINT_FILENAME,
    SEARCH_CHECKPOINT_VERSION,
)
from aiperf.orchestrator.search_planner.smooth_isotonic import (  # noqa: E402
    SmoothIsotonicSLAPlanner,
)
from aiperf.sweep_controller.plan_builder import build_plan_from_sweep  # noqa: E402


def _adaptive_sweep_cr() -> dict:
    return {
        "metadata": {
            "name": "restartable-search",
            "namespace": "default",
            "uid": "f19bb6d7-2d91-4d04-a3c8-7b93724c7e42",
        },
        "spec": {
            "sweep": {
                "type": "adaptive_search",
                "planner": "optuna",
                "optunaSampler": "tpe",
                "searchSpace": [
                    {
                        "path": "phases.profiling.concurrency",
                        "lo": 1,
                        "hi": 64,
                        "kind": "int",
                    }
                ],
                "objectives": [
                    {
                        "metric": "output_token_throughput",
                        "stat": "avg",
                        "direction": "maximize",
                    }
                ],
                "maxIterations": 4,
                "nInitialPoints": 2,
            },
            "benchmark": {
                "models": "mock",
                "endpoint": {"urls": ["http://x"], "type": "chat"},
                "datasets": [{"name": "main", "type": "synthetic"}],
                "phases": [
                    {
                        "name": "profiling",
                        "type": "concurrency",
                        "requests": 1,
                        "concurrency": 1,
                    }
                ],
            },
        },
    }


def _result_for(values: dict[str, object]) -> list[RunResult]:
    concurrency = float(values["phases.profiling.concurrency"])
    return [
        RunResult(
            label="run_0000",
            success=True,
            summary_metrics={
                "output_token_throughput": JsonMetricResult(
                    unit="tok/s", avg=concurrency * 10.0
                )
            },
        )
    ]


def test_restarted_planner_replays_terminal_history_before_same_next_proposal():
    """Terminal child results reconstruct planner state before new child creation."""
    original_plan = build_plan_from_sweep(_adaptive_sweep_cr())
    assert original_plan.sweep is not None
    original = OptunaSearchPlanner(original_plan.configs[0], original_plan.sweep)
    terminal_history: list[tuple[dict[str, object], list[RunResult]]] = []

    for _ in range(2):
        proposal = original.ask()
        assert proposal is not None
        _, variation = proposal
        results = _result_for(variation.values)
        terminal_history.append((dict(variation.values), results))
        original.tell(variation, results)

    expected_next = original.ask()
    assert expected_next is not None

    restarted_plan = build_plan_from_sweep(_adaptive_sweep_cr())
    assert restarted_plan.sweep is not None
    restarted = OptunaSearchPlanner(restarted_plan.configs[0], restarted_plan.sweep)
    restore_planner_history(restarted, terminal_history)

    actual_next = restarted.ask()
    assert actual_next is not None
    assert actual_next[1].values == expected_next[1].values


def test_search_checkpoint_round_trips_terminal_results(tmp_path):
    """A container restart can rebuild planner inputs without re-fetching children."""
    from aiperf.orchestrator.search_planner import write_search_checkpoint

    terminal_history = [
        (
            {"phases.profiling.concurrency": 7},
            _result_for({"phases.profiling.concurrency": 7}),
        )
    ]

    write_search_checkpoint(tmp_path, terminal_history)

    checkpoint = read_search_checkpoint(tmp_path)
    assert checkpoint.version == SEARCH_CHECKPOINT_VERSION
    assert checkpoint.history == terminal_history


def test_missing_search_checkpoint_reads_as_empty_current_version(tmp_path):
    checkpoint = read_search_checkpoint(tmp_path)
    assert checkpoint.version == SEARCH_CHECKPOINT_VERSION
    assert checkpoint.history == []


def _write_legacy_checkpoint(tmp_path, history) -> None:
    """Write the version 1 layout: no ``version`` key."""
    payload = {
        "iterations": [
            {
                "variation_values": values,
                "results": [result.model_dump(mode="json") for result in results],
            }
            for values, results in history
        ]
    }
    (tmp_path / SEARCH_CHECKPOINT_FILENAME).write_bytes(orjson.dumps(payload))


def test_legacy_checkpoint_reads_as_version_1(tmp_path):
    history = [
        (
            {"phases.profiling.concurrency": 7},
            _result_for({"phases.profiling.concurrency": 7}),
        )
    ]
    _write_legacy_checkpoint(tmp_path, history)

    checkpoint = read_search_checkpoint(tmp_path)
    assert checkpoint.version == 1
    assert checkpoint.history == history


@pytest.mark.parametrize("version", ["2", 2.0, True, None])
def test_search_checkpoint_with_invalid_version_is_rejected(tmp_path, version):
    payload = {"version": version, "iterations": []}
    (tmp_path / SEARCH_CHECKPOINT_FILENAME).write_bytes(orjson.dumps(payload))

    with pytest.raises(ValueError, match="invalid version"):
        read_search_checkpoint(tmp_path)


def test_optuna_planner_rejects_pre_sobol_checkpoint_with_clear_error():
    """A version 1 checkpoint fails before replay, naming the Sobol change."""
    plan = build_plan_from_sweep(_adaptive_sweep_cr())
    assert plan.sweep is not None
    planner = OptunaSearchPlanner(plan.configs[0], plan.sweep)
    history = [
        (
            {"phases.profiling.concurrency": 7},
            _result_for({"phases.profiling.concurrency": 7}),
        )
    ]

    with pytest.raises(ValueError, match="version 1.*OptunaSearchPlanner.*Sobol"):
        restore_planner_history(planner, history, checkpoint_version=1)


async def test_sweep_controller_restart_rejects_pre_sobol_checkpoint(
    tmp_path, monkeypatch
):
    """The controller passes the on-disk version through to the planner."""
    from aiperf.sweep_controller import main as controller

    values = {"phases.profiling.concurrency": 7}
    _write_legacy_checkpoint(tmp_path, [(values, _result_for(values))])
    monkeypatch.setattr(controller, "RESULTS_DIR", tmp_path)
    plan = build_plan_from_sweep(_adaptive_sweep_cr())
    assert plan.sweep is not None
    planner = OptunaSearchPlanner(plan.configs[0], plan.sweep)

    with pytest.raises(ValueError, match="Sobol"):
        await controller._restore_adaptive_checkpoint(planner)


def test_optuna_planner_accepts_empty_pre_sobol_checkpoint():
    plan = build_plan_from_sweep(_adaptive_sweep_cr())
    assert plan.sweep is not None
    planner = OptunaSearchPlanner(plan.configs[0], plan.sweep)

    restore_planner_history(planner, [], checkpoint_version=1)


class _ReplayPlanner:
    """Planner that proposes a fixed list and accepts version 1 checkpoints."""

    min_checkpoint_version = 1

    def __init__(self, proposals: list[dict[str, object]]) -> None:
        self._proposals = list(proposals)
        self.told: list[dict[str, object]] = []

    def ask(self):
        values = self._proposals.pop(0)
        return None, SimpleNamespace(values=values)

    def tell(self, variation, results) -> None:
        self.told.append(variation.values)


def test_planner_without_sobol_change_still_replays_version_1_checkpoint():
    values = {"phases.profiling.concurrency": 7}
    planner = _ReplayPlanner([values])

    restore_planner_history(
        planner, [(values, _result_for(values))], checkpoint_version=1
    )

    assert planner.told == [values]


@pytest.mark.parametrize(
    "planner_cls",
    [MonotonicSLASearchPlanner, SmoothIsotonicSLAPlanner, MultiTierPlanner],
)
def test_non_optuna_planners_keep_accepting_version_1_checkpoints(planner_cls):
    assert planner_cls.min_checkpoint_version == 1


def test_bayesian_planner_inherits_the_sobol_checkpoint_floor():
    assert BayesianSearchPlanner.min_checkpoint_version == SEARCH_CHECKPOINT_VERSION
