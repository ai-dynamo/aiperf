# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planners judge a run with no failed requests as having zero errors.

Such a run omits ``error_request_count`` from its export, so reading the
metric as missing would mark the healthy run as breaking the limit.
"""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.common.enums import OptimizationDirection
from aiperf.common.models.export_models import JsonMetricResult
from aiperf.config import BenchmarkConfig
from aiperf.config.sweep import (
    AdaptiveSearchSweep,
    Objective,
    OutcomeConstraint,
    SearchSpaceDimension,
)
from aiperf.config.sweep.adaptive import SLAFilter
from aiperf.orchestrator.models import RunResult
from aiperf.orchestrator.search_planner._optuna_helpers import (
    build_outcome_constraints_func,
)
from aiperf.orchestrator.search_planner._sla_helpers import (
    averaged_metric_value,
    first_failing_filter,
    iteration_feasibility,
    run_metric,
    trial_satisfies,
)
from aiperf.orchestrator.search_planner.optuna_planner import OptunaSearchPlanner


def _base_config() -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(
        {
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
    )


def _run(errors: int = 0) -> RunResult:
    summary = {"request_count": JsonMetricResult(unit="requests", avg=20.0)}
    if errors:
        summary["error_request_count"] = JsonMetricResult(
            unit="requests", avg=float(errors)
        )
    return RunResult(label="run_0001", success=True, summary_metrics=summary)


def _sla(
    metric_tag: str = "error_request_count",
    stat: str = "avg",
    op: str = "le",
    threshold: float = 0.0,
) -> SLAFilter:
    return SLAFilter(metric_tag=metric_tag, stat=stat, op=op, threshold=threshold)


def test_clean_run_satisfies_an_error_limit() -> None:
    assert trial_satisfies(_run(), _sla())
    assert iteration_feasibility([_run()], [_sla()])


def test_run_with_errors_still_breaks_the_limit() -> None:
    assert not iteration_feasibility([_run(errors=3)], [_sla()])


def test_clean_run_breach_reports_zero_not_unmeasured() -> None:
    breach = first_failing_filter([_run()], [_sla(op="gt")])

    assert breach is not None
    assert breach["observed"] == 0.0


def test_average_counts_clean_runs_as_zero() -> None:
    results = [_run(), _run(errors=4)]

    assert averaged_metric_value(results, "error_request_count", "avg") == 2.0


@pytest.mark.parametrize(
    "metric_tag,stat",
    [
        param("error_request_count", "p95", id="percentile"),
        param("error_isl", "avg", id="per-request-metric"),
        param("time_to_first_token", "avg", id="unmeasured-latency"),
        param("not_a_metric", "avg", id="unknown-metric"),
    ],
)  # fmt: skip
def test_other_missing_values_stay_unmeasured(metric_tag: str, stat: str) -> None:
    assert not trial_satisfies(_run(), _sla(metric_tag=metric_tag, stat=stat))
    assert averaged_metric_value([_run()], metric_tag, stat) is None


def test_unknown_input_length_total_is_not_zero_when_requests_failed() -> None:
    assert run_metric(_run(errors=1), "total_error_isl") is None


def test_optuna_planner_marks_a_clean_iteration_feasible() -> None:
    limit = OutcomeConstraint(metric="error_request_count", op="<=", bound=0)
    cfg = AdaptiveSearchSweep(
        search_space=[
            SearchSpaceDimension(
                path="phases.profiling.concurrency", lo=1, hi=8, kind="int"
            )
        ],
        objectives=[
            Objective(metric="request_count", direction=OptimizationDirection.MAXIMIZE)
        ],
        max_iterations=5,
        n_initial_points=2,
        random_seed=42,
        sla_filters=[_sla()],
        outcome_constraints=[limit],
        optuna_sampler="tpe",
    )
    planner = OptunaSearchPlanner(_base_config(), cfg)
    _, variation = planner.ask()

    planner.tell(variation, [_run()])

    assert planner.history()[0].feasible is True
    trial = planner._study.trials[0]
    assert list(build_outcome_constraints_func([limit])(trial)) == [0.0]
