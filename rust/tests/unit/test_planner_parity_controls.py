# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the sweep/adaptive planners.

Each test pins the behavior of Python AIPerf
(ai-dynamo/aiperf @ da03753e8204) that the planner shim reproduces.  The tests drive the shim only through its protocol
(`PlannerShim.handle`) and the few private seams the neighboring suite already
uses (`_study`, `_scipy_policy`), so they fail semantically, not on a missing
symbol.

Python AIPerf references:

* `orchestrator/search_planner/_optuna_helpers.py` (`_UNMEASURABLE_VIOLATION`)
* `orchestrator/search_planner/optuna_planner.py` (`_failure_sentinel_vector`)
* `orchestrator/search_planner/_sla_helpers.py` (`PLATEAU_MEAN_EPSILON`,
  `evaluate_three_signal_convergence`)
* `orchestrator/search_planner/monotonic.py` / `smooth_isotonic.py`
  (`sla_filters` only; `outcome_constraints` are a BO-only gate)
* `orchestrator/search_planner/recovery.py` (replay calls a real `ask` per
  recorded iteration)
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

PATH = "phases.profiling.concurrency"


def _init_request() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "op": "init",
        "request_id": "request-1",
        "session_id": "session-1",
        "planner": "optuna",
        "planner_config": {"sampler": "tpe", "n_initial_points": 1},
        "seed": 7,
        "dimensions": [{"path": PATH, "kind": "int", "lo": 1, "hi": 2, "log": False}],
        "observation_schema": {
            "objectives": [
                {
                    "name": "throughput:avg",
                    "metric": "throughput",
                    "stat": "avg",
                    "direction": "maximize",
                    "threshold": None,
                }
            ],
            "constraints": [
                {
                    "key": "ttft_p95_ms",
                    "metric": "time_to_first_token",
                    "stat": "p95",
                    "operator": "lt",
                    "threshold": 200.0,
                    "tier": None,
                }
            ],
        },
    }


def _ask(shim: object, trial_id: str) -> dict[str, object]:
    return shim.handle(  # type: ignore[attr-defined,no-any-return]
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": f"ask-{trial_id}",
            "session_id": "session-1",
            "trial_id": trial_id,
        }
    )


def _tell(
    shim: object,
    trial_id: str,
    *,
    state: str = "complete",
    objective: float | None = 42.0,
    violations: dict[str, float | None] | None = None,
    trials: list[dict[str, float | None]] | None = None,
) -> None:
    shim.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": f"tell-{trial_id}",
            "session_id": "session-1",
            "trial_id": trial_id,
            "state": state,
            "objectives": (
                {"throughput:avg": objective} if state == "complete" else None
            ),
            "constraint_violations": violations if state == "complete" else None,
            "trial_constraint_violations": (
                (trials if trials is not None else [violations])
                if state == "complete"
                else None
            ),
        }
    )


# ---------------------------------------------------------------------------
# Finite handling of a missing objective / constraint
# ---------------------------------------------------------------------------


def test_missing_constraint_reaches_the_sampler_as_a_finite_violation() -> None:
    """Python AIPerf: an unmeasurable SLA filter contributes `_UNMEASURABLE_VIOLATION`.

    Python AIPerf hands Optuna the finite `1.0e6` so the constraint surrogate is
    steered away from the point.  The shim currently hands the sampler `inf`
    (`planner_shim.py` `constraints_func`), which TPE/GP surrogates and the
    BoTorch joint fit cannot consume.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    _tell(shim, "trial-0", violations={"ttft_p95_ms": None})

    constraints_func = getattr(shim._study.sampler, "_constraints_func", None)  # noqa: SLF001
    assert constraints_func is not None, "the constrained sampler must keep its func"
    values = list(constraints_func(shim._study.trials[0]))  # noqa: SLF001
    assert len(values) == 1
    assert math.isfinite(values[0]), f"sampler saw a non-finite violation: {values}"
    assert values[0] > 0.0, "a missing observation must read as a violation"


def test_failed_trial_teaches_the_sampler_a_finite_worse_than_worst_objective() -> None:
    """Python AIPerf: an iteration with no usable objective is told as a worse-than-worst value.

    With no prior history Python AIPerf tells `-NO_DATA_SENTINEL_LOSS` for a
    maximized objective (`optuna_planner._failure_sentinel_vector`), so the
    sampler learns to avoid the region.  The shim tells `TrialState.FAIL`,
    which TPE and BoTorch ignore, so a failing region can be proposed again.
    """
    import optuna

    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    _tell(shim, "trial-0", state="failed")

    trial = shim._study.trials[0]  # noqa: SLF001
    assert trial.state == optuna.trial.TrialState.COMPLETE, trial.state
    assert trial.values == [-1.0e6]


# ---------------------------------------------------------------------------
# Plateau epsilon and convergence precedence
# ---------------------------------------------------------------------------


def _convergence_request(*, window: int, patience: int) -> dict[str, object]:
    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        "plateau_window": window,
        "plateau_threshold": 0.01,
        "improvement_patience": patience,
    }
    return request


def test_plateau_is_not_declared_when_the_window_mean_collapses_below_epsilon() -> None:
    """Python AIPerf: `abs(mean) < PLATEAU_MEAN_EPSILON (1e-9)` refuses a plateau.

    The relative threshold is meaningless at a vanishing mean.  Two objectives
    around 1e-10 have a CV far under the threshold but a mean under Python AIPerf's
    1e-9 floor, so the search must continue.  The shim's floor is 1e-12.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_convergence_request(window=2, patience=10))["op"] == "ready"
    for index, objective in enumerate((1.0e-10, 1.0001e-10)):
        trial_id = f"trial-{index}"
        assert _ask(shim, trial_id)["op"] == "suggestion"
        _tell(shim, trial_id, objective=objective, violations={"ttft_p95_ms": -1.0})

    response = _ask(shim, "trial-next")
    assert response["op"] == "suggestion", response


def test_improvement_patience_takes_precedence_over_a_simultaneous_plateau() -> None:
    """Python AIPerf order: max_iterations, then improvement_patience, then plateau_cv.

    Three identical objectives with window 3 and patience 2 satisfy both rules.
    `evaluate_three_signal_convergence` reports `improvement_patience`; the shim
    evaluates the plateau first and reports `plateau_cv`.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_convergence_request(window=3, patience=2))["op"] == "ready"
    for index in range(3):
        trial_id = f"trial-{index}"
        assert _ask(shim, trial_id)["op"] == "suggestion"
        _tell(shim, trial_id, objective=100.0, violations={"ttft_p95_ms": -1.0})

    response = _ask(shim, "trial-next")
    assert response["op"] == "search_complete"
    assert response["reason"] == "improvement_patience"


# ---------------------------------------------------------------------------
# Monotonic / smooth constraint scope: `sla_filters` only
# ---------------------------------------------------------------------------

_OUTCOME = {
    "key": "outcome:throughput:ge:5",
    "metric": "throughput",
    "stat": "avg",
    "operator": "ge",
    "threshold": 5.0,
    "tier": None,
}
_SLA = {
    "key": "sla:time_to_first_token:p95:lt:200",
    "metric": "time_to_first_token",
    "stat": "p95",
    "operator": "lt",
    "threshold": 200.0,
    "tier": None,
}

_SCIPY_CONFIGS = {
    "monotonic_boundary": {"threshold": 0.0, "stability_trials": 2},
    "smooth_isotonic": {
        "target": 0.0,
        "replicates": 0,
        "precision": "normal",
        "warmup_seconds": None,
    },
}


def _scipy_request(
    planner: str, constraints: list[dict[str, object]]
) -> dict[str, object]:
    request = _init_request()
    request["planner"] = planner
    request["planner_config"] = dict(_SCIPY_CONFIGS[planner])
    request["dimensions"] = [
        {"path": PATH, "kind": "int", "lo": 1, "hi": 8, "log": False}
    ]
    request["observation_schema"]["constraints"] = constraints  # type: ignore[index]
    return request


@pytest.mark.parametrize("planner", sorted(_SCIPY_CONFIGS))
def test_one_dimensional_planners_refuse_outcome_constraints_without_sla_filters(
    planner: str,
) -> None:
    """Python AIPerf: these planners raise when `sla_filters` is empty.

    `outcome_constraints` are a BO-scoring gate; they never provide the SLA
    verdict a boundary search needs.  The shim counts the `outcome:` key as the
    required constraint and initializes.
    """
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    with pytest.raises(PlannerProtocolError):
        PlannerShim().handle(_scipy_request(planner, [_OUTCOME]))


def test_monotonic_verdict_ignores_a_violated_outcome_constraint() -> None:
    """Python AIPerf: `iteration_feasibility(results, cfg.sla_filters)` is the verdict.

    A violated `outcome:` gate must not turn an SLA-passing observation
    infeasible for the boundary bracket.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert (
        shim.handle(_scipy_request("monotonic_boundary", [_SLA, _OUTCOME]))["op"]
        == "ready"
    )
    feasible = shim._scipy_policy._monotonic_feasible(  # noqa: SLF001
        "complete", {_SLA["key"]: -1.0, _OUTCOME["key"]: 5.0}
    )
    assert feasible is True


# ---------------------------------------------------------------------------
# Multi-tier restore replays a real ask between recorded outcomes
# ---------------------------------------------------------------------------

_LATENCY_CHOICES = (50.0, 150.0, 300.0)  # passes both, lenient only, neither
_TTFT_CHOICES = (10.0, 90.0)  # passes / fails the independent tier


def _multi_tier_request() -> dict[str, object]:
    request = _init_request()
    request["planner"] = "multi_tier"
    request["planner_config"] = {
        "tiers": 3,
        "precision": "normal",
        "warmup_seconds": None,
    }
    request["dimensions"] = [
        {"path": PATH, "kind": "int", "lo": 1, "hi": 8, "log": False}
    ]
    tiers = [
        ("strict", "latency", "p95", "lt", 100.0),
        ("lenient", "latency", "p95", "lt", 200.0),
        ("independent", "ttft", "p95", "lt", 50.0),
    ]
    request["observation_schema"]["constraints"] = [  # type: ignore[index]
        {
            "key": f"tier:{label}:{metric}:{stat}:{operator}:{threshold}",
            "metric": metric,
            "stat": stat,
            "operator": operator,
            "threshold": threshold,
            "tier": label,
        }
        for label, metric, stat, operator, threshold in tiers
    ]
    return request


def _violations(
    request: dict[str, object], observed: dict[str, float]
) -> dict[str, float]:
    return {
        constraint["key"]: observed[constraint["metric"]]
        - float(constraint["threshold"])
        for constraint in request["observation_schema"]["constraints"]  # type: ignore[index]
    }


def _brackets(shim: object) -> list[tuple[object, ...]]:
    return [
        (b.label, b.feasible_max, b.infeasible_min, b.convergence_reason, b.probe_count)
        for b in shim._scipy_policy._mt_brackets  # type: ignore[attr-defined]
    ]


def _restore(
    request: dict[str, object], probes: list[int], table: dict[int, dict[str, float]]
) -> object:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(request)
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "rb",
            "session_id": "session-1",
        }
    )
    for index, value in enumerate(probes):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"rt-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {PATH: value},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": _violations(request, table[value]),
                "trial_constraint_violations": [_violations(request, table[value])],
            }
        )
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "rc",
            "session_id": "session-1",
        }
    )
    return shim


def _answer(response: dict[str, object]) -> tuple[object, object]:
    if response["op"] == "suggestion":
        return ("suggestion", response["parameters"])
    return (response["op"], response.get("reason"))


def test_multi_tier_restore_asks_the_same_next_probe_as_the_live_run_at_every_prefix() -> (
    None
):
    """Python AIPerf: `restore_planner_history` calls `ask()` before each replayed `tell()`.

    The shim replays tells only; its ask-side latches (missing-bound
    `no_failure_in_range`, the allocator's `gap <= 1`) are re-derived at the
    first post-restore ask, so a non-monotonic verdict after such a latch can
    send the live run and the restored run to different next probes (a known
    restore-fidelity limit).

    The differential below drives seeded random, deliberately non-monotonic
    verdict tables live, then restores every prefix of the recorded probes and
    requires the same next answer and the same brackets.
    """
    from aiperf.planner_shim import PlannerShim

    request = _multi_tier_request()
    rng = random.Random(20261114)
    for case in range(300):
        table = {
            value: {
                "latency": rng.choice(_LATENCY_CHOICES),
                "ttft": rng.choice(_TTFT_CHOICES),
            }
            for value in range(1, 9)
        }
        live = PlannerShim()
        live.handle(request)
        probes: list[int] = []
        answers: list[tuple[object, object]] = []
        snapshots: list[list[tuple[object, ...]]] = []
        for index in range(40):
            response = _ask(live, f"trial-{index}")
            answers.append(_answer(response))
            snapshots.append(_brackets(live))
            if response["op"] == "search_complete":
                break
            value = int(response["parameters"][PATH])  # type: ignore[index]
            probes.append(value)
            _tell(live, f"trial-{index}", violations=_violations(request, table[value]))
        else:
            raise AssertionError(f"case {case}: multi-tier search did not converge")

        for prefix in range(len(probes) + 1):
            restored = _restore(request, probes[:prefix], table)
            replayed = _ask(restored, f"trial-after-{prefix}")
            assert _answer(replayed) == answers[prefix], (
                f"case {case} prefix {prefix}: live asked {answers[prefix]} "
                f"but the restored policy asked {_answer(replayed)}; table={table}"
            )
            assert _brackets(restored) == snapshots[prefix], (
                f"case {case} prefix {prefix}: brackets diverged; table={table}"
            )


# ---------------------------------------------------------------------------
# Per-trial any-successful-trial SLA verdict (versioned tell / restore wire)
# ---------------------------------------------------------------------------

_SLA_B = {
    "key": "sla:request_latency:p95:lt:500",
    "metric": "request_latency",
    "stat": "p95",
    "operator": "lt",
    "threshold": 500.0,
    "tier": None,
}


def test_monotonic_cell_with_one_passing_trial_is_feasible_despite_a_positive_pooled_mean() -> (
    None
):
    """Python AIPerf `iteration_feasibility`: one passing trial makes the cell feasible.

    The pooled signed mean (+25) still reaches the sampler and the margins;
    the boundary verdict comes from the per-trial maps.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    request = _scipy_request("monotonic_boundary", [_SLA])
    request["planner_config"]["stability_trials"] = 1  # type: ignore[index]
    assert shim.handle(request)["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    _tell(
        shim,
        "trial-0",
        violations={_SLA["key"]: 25.0},
        trials=[{_SLA["key"]: -50.0}, {_SLA["key"]: 100.0}],
    )
    response = _ask(shim, "trial-1")
    assert response["op"] == "suggestion", response


def test_monotonic_cell_no_single_trial_satisfies_is_infeasible_despite_negative_pooled_means() -> (
    None
):
    """Each filter is met by a different trial: no trial meets both, so infeasible."""
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    request = _scipy_request("monotonic_boundary", [_SLA, _SLA_B])
    request["planner_config"]["stability_trials"] = 1  # type: ignore[index]
    assert shim.handle(request)["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    _tell(
        shim,
        "trial-0",
        violations={_SLA["key"]: -2.5, _SLA_B["key"]: -2.5},
        trials=[
            {_SLA["key"]: -10.0, _SLA_B["key"]: 5.0},
            {_SLA["key"]: 5.0, _SLA_B["key"]: -10.0},
        ],
    )
    response = _ask(shim, "trial-1")
    assert response["op"] == "search_complete"
    assert response["reason"] == "monotonic_no_pass_in_range"


@pytest.mark.parametrize(
    "trials",
    [
        None,
        [],
        [{"ttft_p95_ms": 1.0, "extra": 2.0}],
        [{}],
        [{"ttft_p95_ms": math.inf}],
    ],
)
def test_complete_tell_requires_exact_finite_trial_constraint_violations(
    trials: object,
) -> None:
    """The per-trial field is strict: present, non-empty, schema-exact and finite."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    with pytest.raises(PlannerProtocolError):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "tell",
                "request_id": "tell-0",
                "session_id": "session-1",
                "trial_id": "trial-0",
                "state": "complete",
                "objectives": {"throughput:avg": 1.0},
                "constraint_violations": {"ttft_p95_ms": 1.0},
                "trial_constraint_violations": trials,
            }
        )


def test_failed_tell_must_not_carry_trial_constraint_violations() -> None:
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    with pytest.raises(PlannerProtocolError):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "tell",
                "request_id": "tell-0",
                "session_id": "session-1",
                "trial_id": "trial-0",
                "state": "failed",
                "objectives": None,
                "constraint_violations": None,
                "trial_constraint_violations": [{"ttft_p95_ms": 1.0}],
            }
        )


# ---------------------------------------------------------------------------
# Recovery digest covers the per-trial maps; unconstrained searches
# ---------------------------------------------------------------------------


def _restore_digest(trials: list[dict[str, float | None]]) -> str:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "rb",
            "session_id": "session-1",
        }
    )
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_trial",
            "request_id": "rt",
            "session_id": "session-1",
            "trial_id": "trial-0",
            "state": "complete",
            "parameters": {PATH: 1},
            "objectives": {"throughput:avg": 12.0},
            "constraint_violations": {"ttft_p95_ms": -10.0},
            "trial_constraint_violations": trials,
        }
    )
    response = shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "rc",
            "session_id": "session-1",
        }
    )
    return str(response["history_digest"])


def test_restore_digest_covers_the_per_trial_constraint_maps() -> None:
    """Histories that differ only in their per-trial maps must not share a digest.

    The maps decide the any-successful-trial verdict, so a restore replaying
    different evidence than the journal recorded has to fail the parent's
    digest comparison.
    """
    passing = _restore_digest([{"ttft_p95_ms": -10.0}])
    failing = _restore_digest([{"ttft_p95_ms": 10.0}])
    assert passing != failing


def test_restore_digest_is_the_canonical_history_json() -> None:
    """Digest JSON v1: sorted keys and fixed-precision finite binary64 values."""
    import hashlib

    digest = _restore_digest([{"ttft_p95_ms": -10.0}])
    canonical = (
        '[{"constraint_violations":{"ttft_p95_ms":-1.0000000000000000e1},'
        '"objectives":{"throughput:avg":1.2000000000000000e1},'
        f'"parameters":{{"{PATH}":1}},'
        '"state":"complete",'
        '"trial_constraint_violations":[{"ttft_p95_ms":-1.0000000000000000e1}],'
        '"trial_id":"trial-0"}]'
    )
    assert digest == "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def test_canonical_digest_json_matches_native_rounding_tie_and_rejects_nonfinite() -> (
    None
):
    from aiperf.planner_shim import PlannerProtocolError, _canonical_digest_json

    assert _canonical_digest_json(1398641763891450.2) == b"1.3986417638914502e15"
    for value in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(PlannerProtocolError):
            _canonical_digest_json(value)


def test_ready_identity_binds_source_platform_and_effective_sampler() -> None:
    from aiperf.planner_shim import PlannerShim

    ready = PlannerShim().handle(_init_request())
    assert ready["op"] == "ready"
    assert ready["build_identity"].startswith("aiperf-planner-shim/4:sha256:")
    assert len(ready["build_identity"].rsplit(":", 1)[1]) == 64
    dependencies = ready["dependencies"]
    for key in [
        "python",
        "platform",
        "machine",
        "effective_sampler",
        "digest_json",
        "policy",
        "optuna",
        "scipy",
        "numpy",
    ]:
        assert dependencies[key], key
    assert dependencies["effective_sampler"]
    assert dependencies["digest_json"] == "1"
    assert dependencies["policy"] == "3"


def test_unconstrained_search_accepts_empty_per_trial_maps() -> None:
    """With no constraints each trial's map is empty; one map per trial is still required."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _init_request()
    request["observation_schema"]["constraints"] = []  # type: ignore[index]
    shim = PlannerShim()
    assert shim.handle(request)["op"] == "ready"
    assert _ask(shim, "trial-0")["op"] == "suggestion"
    _tell(shim, "trial-0", violations={}, trials=[{}, {}])
    assert _ask(shim, "trial-1")["op"] == "suggestion"
    with pytest.raises(PlannerProtocolError):
        _tell(shim, "trial-1", violations={}, trials=[])


def test_build_identity_covers_the_lazily_imported_botorch_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Editing the bundled BoTorch policy must change the resume identity."""
    import importlib.machinery
    import importlib.util

    from aiperf import planner_shim

    real_find_spec = importlib.util.find_spec
    policy = tmp_path / "planner_botorch.py"
    policy.write_text("POLICY = 1\n")

    def find_spec(name: str, *args: object) -> importlib.machinery.ModuleSpec | None:
        if name == "aiperf.planner_botorch":
            return importlib.util.spec_from_file_location(name, policy)
        return real_find_spec(name, *args)

    monkeypatch.setattr(planner_shim.importlib.util, "find_spec", find_spec)
    before = planner_shim._build_identity()
    assert planner_shim._build_identity() == before
    policy.write_text("POLICY = 2\n")
    after = planner_shim._build_identity()
    assert after != before
    assert after.startswith("aiperf-planner-shim/4:sha256:")

    # The real lazy import target is what the identity names by default.
    monkeypatch.setattr(planner_shim.importlib.util, "find_spec", real_find_spec)
    digests = planner_shim._policy_source_digests()
    assert set(digests) == {"aiperf.planner_shim", "aiperf.planner_botorch"}
    assert digests["aiperf.planner_botorch"] is not None
