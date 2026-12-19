# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private planner-shim protocol behavior."""

from __future__ import annotations

import io
import json
import math
import sys
import types
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _single_trial_per_trial_violations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give requests written before `trial_constraint_violations` one trial.

    The wire field is required for a complete outcome. These tests omit it
    and describe cells of a single trial, whose per-trial map is the pooled
    map, so the default is exact. Tests of mixed per-trial verdicts live in
    `test_planner_parity_controls.py` and send the field explicitly.
    """
    from aiperf.planner_shim import PlannerShim

    handle = PlannerShim.handle

    def with_trial(self: object, request: dict[str, object]) -> dict[str, object]:
        if (
            request.get("op") in {"tell", "restore_trial"}
            and "trial_constraint_violations" not in request
        ):
            pooled = request.get("constraint_violations")
            request = {
                **request,
                "trial_constraint_violations": (
                    None if pooled is None else [dict(pooled)]  # type: ignore[call-overload]
                ),
            }
        return handle(self, request)  # type: ignore[arg-type,no-any-return]

    monkeypatch.setattr(PlannerShim, "handle", with_trial)


def _init_request() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "op": "init",
        "request_id": "request-1",
        "session_id": "session-1",
        "planner": "optuna",
        "planner_config": {"sampler": "tpe", "n_initial_points": 1},
        "seed": 7,
        "dimensions": [
            {
                "path": "phases.profiling.concurrency",
                "kind": "int",
                "lo": 1,
                "hi": 2,
                "log": False,
            }
        ],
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


@pytest.mark.parametrize("seed", [0, 42, 2**32 - 1, 2**32, 2**64 - 1])
def test_optuna_seed_uses_low_32_bits_deterministically(seed: int) -> None:
    from aiperf.planner_shim import PlannerShim

    suggestions = []
    for initialized_seed in [seed, seed & 0xFFFFFFFF, seed]:
        request = _init_request()
        request["seed"] = initialized_seed
        shim = PlannerShim()
        assert shim.handle(request)["op"] == "ready"
        sequence = []
        for trial in range(3):
            trial_id = f"trial-{trial}"
            suggestion = shim.handle(
                {
                    "protocol_version": 2,
                    "op": "ask",
                    "request_id": f"ask-{trial}",
                    "session_id": "session-1",
                    "trial_id": trial_id,
                }
            )
            sequence.append(suggestion["parameters"])
            shim.handle(
                {
                    "protocol_version": 2,
                    "op": "tell",
                    "request_id": f"tell-{trial}",
                    "session_id": "session-1",
                    "trial_id": trial_id,
                    "state": "complete",
                    "objectives": {"throughput:avg": float(trial)},
                    "constraint_violations": {"ttft_p95_ms": -1.0},
                }
            )
        suggestions.append(sequence)
    assert suggestions[0] == suggestions[1] == suggestions[2]


@pytest.mark.parametrize("diagnostic", ["token=secret\nforged log", "x" * 10000])
def test_optuna_initialization_value_error_returns_protocol_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    diagnostic: str,
) -> None:
    import optuna

    import aiperf.planner_shim as planner_shim

    def refuse_sampler(**kwargs: object) -> None:
        raise ValueError(diagnostic)

    monkeypatch.setattr(optuna.samplers, "TPESampler", refuse_sampler)
    incoming = io.BytesIO(json.dumps(_init_request()).encode() + b"\n")
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        planner_shim.sys, "stdin", types.SimpleNamespace(buffer=incoming)
    )
    monkeypatch.setattr(
        planner_shim.sys, "stdout", types.SimpleNamespace(buffer=outgoing)
    )
    planner_shim.main()
    assert capsys.readouterr().err == (
        "Optuna initialization failed: ValueError (details redacted)\n"
    )
    assert json.loads(outgoing.getvalue()) == {
        "protocol_version": 2,
        "op": "error",
        "request_id": "request-1",
        "session_id": "session-1",
        "code": "invalid_request",
        "message": "Optuna rejected planner initialization",
    }


@pytest.mark.parametrize("seed", [-1, True, 1.5, 2**64, 2**128])
def test_seed_outside_u64_returns_protocol_error(
    monkeypatch: pytest.MonkeyPatch, seed: object
) -> None:
    import aiperf.planner_shim as planner_shim

    request = _init_request()
    request["seed"] = seed
    incoming = io.BytesIO(json.dumps(request).encode() + b"\n")
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        planner_shim.sys, "stdin", types.SimpleNamespace(buffer=incoming)
    )
    monkeypatch.setattr(
        planner_shim.sys, "stdout", types.SimpleNamespace(buffer=outgoing)
    )
    planner_shim.main()
    assert json.loads(outgoing.getvalue()) == {
        "protocol_version": 2,
        "op": "error",
        "request_id": "request-1",
        "session_id": "session-1",
        "code": "invalid_request",
        "message": "seed must be an unsigned 64-bit integer",
    }


def test_shim_owns_one_pending_trial_and_replays_terminal_history() -> None:
    """The helper accepts typed policy inputs, not an AIPerf config or artifacts."""
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    ready = shim.handle(_init_request())
    assert ready["op"] == "ready"
    assert ready["session_id"] == "session-1"

    suggestion = shim.handle(
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": "request-2",
            "session_id": "session-1",
            "trial_id": "trial-1",
        }
    )
    assert suggestion == {
        "protocol_version": 2,
        "op": "suggestion",
        "request_id": "request-2",
        "session_id": "session-1",
        "trial_id": "trial-1",
        "parameters": {"phases.profiling.concurrency": 1},
    }

    acknowledged = shim.handle(
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": "request-3",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "complete",
            "objectives": {"throughput:avg": 42.0},
            "constraint_violations": {"ttft_p95_ms": -1.0},
        }
    )
    assert acknowledged["op"] == "acknowledged"
    next_suggestion = shim.handle(
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": "request-4",
            "session_id": "session-1",
            "trial_id": "trial-2",
        }
    )
    assert next_suggestion["op"] == "suggestion"
    assert acknowledged["trial_id"] == "trial-1"

    restored = PlannerShim()
    restore_init = _init_request()
    restore_init["request_id"] = "restore-1"
    restored.handle(restore_init)
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-2",
            "session_id": "session-1",
        }
    )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_trial",
            "request_id": "restore-3",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "complete",
            "parameters": {"phases.profiling.concurrency": 1},
            "objectives": {"throughput:avg": 42.0},
            "constraint_violations": {"ttft_p95_ms": -1.0},
        }
    )
    complete = restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-4",
            "session_id": "session-1",
        }
    )
    assert complete["op"] == "restore_complete"
    assert complete["history_digest"]


def test_shim_rejects_unknown_policy_configuration_before_asking() -> None:
    """Policy configuration is closed; it cannot degrade to a random sampler."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _init_request()
    request["planner_config"] = {"sampler": "tpe", "unexpected": True}
    with pytest.raises(PlannerProtocolError, match="unknown"):
        PlannerShim().handle(request)


def test_shim_accepts_objective_threshold_and_equality_constraint_policy() -> None:
    """planner/v2 retains canonical Pareto reference and equality feasibility."""
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 4,
        "implicit_sampler": False,
        "terminator": "none",
        "plateau_window": 6,
        "plateau_threshold": 0.02,
        "improvement_patience": 7,
        "objective_pooling": "pooled",
        "constraint_mode": "eic",
    }
    request["observation_schema"] = {
        "objectives": [
            {
                "name": "throughput:avg",
                "metric": "throughput",
                "stat": "avg",
                "direction": "maximize",
                "threshold": 100.0,
            }
        ],
        "constraints": [
            {
                "key": "outcome:request_rate:eq:42",
                "metric": "request_rate",
                "stat": "avg",
                "operator": "eq",
                "threshold": 42.0,
                "tier": None,
            }
        ],
    }

    shim = PlannerShim()
    ready = shim.handle(request)

    assert ready["op"] == "ready"
    suggestion = _ask(shim, "request-2", "trial-1")
    assert suggestion["op"] == "suggestion"
    acknowledged = shim.handle(
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": "request-3",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "complete",
            "objectives": {"throughput:avg": 120.0},
            "constraint_violations": {"outcome:request_rate:eq:42": 0.0},
        }
    )
    assert acknowledged["op"] == "acknowledged"


def test_documented_init_and_tell_maps_run_through_shim_decoder() -> None:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request |= {
        "request_id": "opaque-rust-generated-request-id",
        "session_id": "opaque-rust-generated-id",
        "planner_config": {
            "sampler": "tpe",
            "n_initial_points": 8,
            "implicit_sampler": False,
            "terminator": "none",
            "plateau_window": 8,
            "plateau_threshold": 0.01,
            "improvement_patience": 10,
            "objective_pooling": "mean",
            "constraint_mode": "penalty",
        },
        "seed": 42,
        "dimensions": [
            {
                "path": "phases.profiling.concurrency",
                "kind": "int",
                "lo": 1,
                "hi": 1024,
                "log": True,
            }
        ],
        "observation_schema": {
            "objectives": [
                {
                    "name": "output_token_throughput:avg",
                    "metric": "output_token_throughput",
                    "stat": "avg",
                    "direction": "maximize",
                    "threshold": None,
                }
            ],
            "constraints": [
                {
                    "key": "outcome:request_error_rate:le:0.01",
                    "metric": "request_error_rate",
                    "stat": "avg",
                    "operator": "le",
                    "threshold": 0.01,
                    "tier": None,
                }
            ],
        },
    }
    shim = PlannerShim()
    assert shim.handle(request)["op"] == "ready"
    suggestion = shim.handle(
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": "ask-1",
            "session_id": "opaque-rust-generated-id",
            "trial_id": "opaque-rust-generated-trial-id",
        }
    )
    assert suggestion["op"] == "suggestion"
    tell = {
        "protocol_version": 2,
        "op": "tell",
        "request_id": "opaque-rust-generated-request-id",
        "session_id": "opaque-rust-generated-id",
        "trial_id": "opaque-rust-generated-trial-id",
        "state": "complete",
        "objectives": {"output_token_throughput:avg": 1234.5},
        "constraint_violations": {"outcome:request_error_rate:le:0.01": -0.005},
    }
    assert shim.handle(tell)["op"] == "acknowledged"


@pytest.mark.parametrize(
    ("planner", "planner_config"),
    [
        (
            "smooth_isotonic",
            {
                "target": 0.0,
                "replicates": 0,
                "precision": "normal",
                "warmup_seconds": None,
            },
        ),
        ("monotonic_boundary", {"threshold": 0.0, "stability_trials": 2}),
        (
            "multi_tier",
            {"tiers": 3, "precision": "normal", "warmup_seconds": None},
        ),
    ],
)
def test_scipy_policies_are_private_stateful_protocol_planners(
    planner: str, planner_config: dict[str, object]
) -> None:
    """Every declared SciPy policy can ask, consume a native outcome, and persist state."""
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = planner
    request["planner_config"] = planner_config
    request["observation_schema"] = {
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
    }
    violations: dict[str, float | None] = {"ttft_p95_ms": -1.0}
    if planner == "multi_tier":
        constraints = [
            {
                "key": f"tier-{index}",
                "metric": "latency",
                "stat": "p95",
                "operator": "le",
                "threshold": float(index),
                "tier": f"tier-{index}",
            }
            for index in range(3)
        ]
        request["observation_schema"]["constraints"] = constraints
        violations = {f"tier-{index}": -1.0 for index in range(3)}
    shim = PlannerShim()
    shim.handle(request)
    suggestion = shim.handle(
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": "request-2",
            "session_id": "session-1",
            "trial_id": "trial-1",
        }
    )
    assert suggestion["op"] == "suggestion"
    assert set(suggestion["parameters"]) == {"phases.profiling.concurrency"}
    acknowledged = shim.handle(
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": "request-3",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "complete",
            "objectives": {"throughput:avg": 42.0},
            "constraint_violations": violations,
        }
    )
    assert acknowledged["op"] == "acknowledged"


def _multi_tier_request() -> dict[str, object]:
    request = _init_request()
    request["planner"] = "multi_tier"
    request["planner_config"] = {
        "tiers": 2,
        "precision": "normal",
        "warmup_seconds": None,
    }
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": 1,
            "hi": 16,
            "log": False,
        }
    ]
    request["observation_schema"] = {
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
                "key": "sla:request_error_rate:avg:le:1.0",
                "metric": "request_error_rate",
                "stat": "avg",
                "operator": "le",
                "threshold": 1.0,
                "tier": None,
            },
            {
                "key": "preferred",
                "metric": "latency",
                "stat": "p95",
                "operator": "lt",
                "threshold": 100.0,
                "tier": "preferred",
            },
            {
                "key": "relaxed",
                "metric": "latency",
                "stat": "p95",
                "operator": "le",
                "threshold": 200.0,
                "tier": "relaxed",
            },
        ],
    }
    return request


def _ask(shim: object, request_id: str, trial_id: str) -> dict[str, object]:
    return shim.handle(  # type: ignore[attr-defined,no-any-return]
        {
            "protocol_version": 2,
            "op": "ask",
            "request_id": request_id,
            "session_id": "session-1",
            "trial_id": trial_id,
        }
    )


def _tell(
    shim: object,
    request_id: str,
    trial_id: str,
    violations: dict[str, float | None],
    objective: float = 42.0,
) -> None:
    shim.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": request_id,
            "session_id": "session-1",
            "trial_id": trial_id,
            "state": "complete",
            "objectives": {"throughput:avg": objective},
            "constraint_violations": violations,
        }
    )


def _seed_scipy_history(
    shim: object,
    rows: list[
        tuple[dict[str, Any], str, dict[str, Any] | None, dict[str, Any] | None]
    ],
) -> None:
    """Feed hand-authored terminal rows straight into the scipy policy.

    Durable restore replays the seeded live ask before every row and refuses a
    journal whose parameters differ (`history_mismatch`), so a history the live
    search would never produce cannot enter through `restore_trial`. Tests that
    pin how the policy reads such a history feed its own `tell` path, which is
    the same absorption a live or replayed outcome takes.
    """
    policy = shim._scipy_policy  # type: ignore[attr-defined]
    for parameters, state, objectives, violations in rows:
        policy.tell(parameters, state, objectives, violations)


def test_multi_tier_uses_ordered_outcomes_and_replays_the_same_boundary() -> None:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_multi_tier_request())
    first = _ask(shim, "ask-1", "trial-1")
    assert first["parameters"] == {"phases.profiling.concurrency": 1}
    _tell(
        shim,
        "tell-1",
        "trial-1",
        {"sla:request_error_rate:avg:le:1.0": -1.0, "preferred": -1.0, "relaxed": -1.0},
    )
    second = _ask(shim, "ask-2", "trial-2")
    assert second["parameters"] == {"phases.profiling.concurrency": 2}
    # Equality violates the strict preferred tier but passes the relaxed tier.
    _tell(
        shim,
        "tell-2",
        "trial-2",
        {"sla:request_error_rate:avg:le:1.0": -1.0, "preferred": 0.0, "relaxed": -1.0},
    )
    expected = _ask(shim, "ask-3", "trial-3")
    # Python AIPerf's allocator has no bracketed tier left (preferred converged at
    # feasible_max=1/infeasible_min=2), so the missing-bound heuristic doubles
    # the relaxed tier's feasible_max instead of doubling the ramp value.
    assert expected["parameters"] == {"phases.profiling.concurrency": 4}

    restored = PlannerShim()
    restored.handle(_multi_tier_request())
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for trial_id, concurrency, violations in [
        (
            "trial-1",
            1,
            {
                "sla:request_error_rate:avg:le:1.0": -1.0,
                "preferred": -1.0,
                "relaxed": -1.0,
            },
        ),
        (
            "trial-2",
            2,
            {
                "sla:request_error_rate:avg:le:1.0": -1.0,
                "preferred": 0.0,
                "relaxed": -1.0,
            },
        ),
    ]:
        restored.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{trial_id}",
                "session_id": "session-1",
                "trial_id": trial_id,
                "state": "complete",
                "parameters": {"phases.profiling.concurrency": concurrency},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": violations,
            }
        )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    replayed = _ask(restored, "ask-replayed", "trial-3")
    assert replayed["parameters"] == expected["parameters"]


def _restored_scipy_candidate(
    planner: str, journal: tuple[int, ...], violations: list[float]
) -> dict[str, object]:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = planner
    request["planner_config"] = (
        {
            "target": 0.0,
            "replicates": 0,
            "precision": "normal",
            "warmup_seconds": None,
        }
        if planner == "smooth_isotonic"
        else {"threshold": 0.0, "stability_trials": 2}
    )
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": 1,
            "hi": 10,
            "log": False,
        }
    ]
    shim = PlannerShim()
    shim.handle(request)
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, (concurrency, violation) in enumerate(
        zip(journal, violations, strict=True)
    ):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {"phases.profiling.concurrency": concurrency},
                # Objective observations are deliberately identical across the
                # two histories. Only native signed feasibility differs.
                "objectives": {"throughput:avg": float(100 + concurrency)},
                "constraint_violations": {"ttft_p95_ms": violation},
            }
        )
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    return _ask(shim, "ask-after-restore", "trial-next")["parameters"]


def test_multi_tier_reads_one_row_per_swept_value() -> None:
    """A repeated value with contradicting verdicts clears its failure bound.

    A history that records the same value twice with contradicting verdicts is
    a non-monotonic observation: the later infeasible verdict at 8 meets the
    earlier feasible one at 8, the stale failure bound is cleared as
    non-monotonic and the missing-bound probe doubles instead of bisecting.
    The live search never probes a value twice in this phase, so the history
    is fed to the policy directly; the same journal is refused by durable
    restore because it diverges from the seeded replay.
    """
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    feasible = {
        "sla:request_error_rate:avg:le:1.0": -1.0,
        "preferred": -1.0,
        "relaxed": -1.0,
    }
    infeasible = {
        "sla:request_error_rate:avg:le:1.0": 1.0,
        "preferred": 1.0,
        "relaxed": 1.0,
    }

    def candidate(probes: list[tuple[int, dict[str, float]]]) -> dict[str, object]:
        shim = PlannerShim()
        shim.handle(_multi_tier_request())
        _seed_scipy_history(
            shim,
            [
                (
                    {"phases.profiling.concurrency": concurrency},
                    "complete",
                    {"throughput:avg": 42.0},
                    violations,
                )
                for concurrency, violations in probes
            ],
        )
        return _ask(shim, "ask-next", "trial-next")["parameters"]

    collapsed = candidate([(1, feasible), (8, infeasible)])
    repeated = candidate([(1, feasible), (8, feasible), (8, infeasible)])

    restored = PlannerShim()
    restored.handle(_multi_tier_request())
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    with pytest.raises(PlannerProtocolError, match="seeded planner replay") as caught:
        for index, (concurrency, violations) in enumerate(
            [(1, feasible), (8, feasible), (8, infeasible)]
        ):
            restored.handle(
                {
                    "protocol_version": 2,
                    "op": "restore_trial",
                    "request_id": f"restore-{index}",
                    "session_id": "session-1",
                    "trial_id": f"trial-{index}",
                    "state": "complete",
                    "parameters": {"phases.profiling.concurrency": concurrency},
                    "objectives": {"throughput:avg": 42.0},
                    "constraint_violations": violations,
                }
            )
    # The refusal is a typed, actionable diagnostic: it says why resume is
    # refused and what the operator can do instead.
    assert caught.value.code == "history_mismatch"
    assert "cannot resume deterministically" in caught.value.message
    assert "start a new search" in caught.value.message

    # The collapsed bracket is [1, 8] and answers 4. A repeated value whose
    # later verdict contradicts an earlier one is a non-monotonic observation:
    # the later infeasible verdict at 8 is cleared against the earlier
    # feasible one and the missing-bound probe doubles to 16 instead of
    # bisecting.
    assert collapsed == {"phases.profiling.concurrency": 4}
    assert repeated == {"phases.profiling.concurrency": 16}


def test_multi_tier_keeps_the_latest_complete_row_at_a_repeated_value() -> None:
    """A failed row does not erase the complete row at a value.

    The multi-tier bracket reads the same latest-*complete*-row-per-value rule
    the fitting policies use. A failed trial carries no constraint observation,
    so it must not displace the complete row and leave the bracket reading
    nothing at a value the journal measured - that would drop the earlier
    infeasible observation and grow the search past the boundary.
    """
    from aiperf.planner_shim import PlannerShim

    feasible = {
        "sla:request_error_rate:avg:le:1.0": -1.0,
        "preferred": -1.0,
        "relaxed": -1.0,
    }
    infeasible = {
        "sla:request_error_rate:avg:le:1.0": 1.0,
        "preferred": 1.0,
        "relaxed": 1.0,
    }

    def candidate(probes: list[tuple[int, dict[str, float], str]]) -> dict[str, object]:
        shim = PlannerShim()
        shim.handle(_multi_tier_request())
        # The live search never re-probes a value in this phase, so the
        # hand-authored history is fed to the policy directly.
        _seed_scipy_history(
            shim,
            [
                (
                    {"phases.profiling.concurrency": concurrency},
                    state,
                    # A failed/pruned trial carries no observations.
                    {"throughput:avg": 42.0} if state == "complete" else None,
                    violations if state == "complete" else None,
                )
                for concurrency, violations, state in probes
            ],
        )
        return _ask(shim, "ask-next", "trial-next")["parameters"]

    complete_infeasible = candidate(
        [(1, feasible, "complete"), (8, infeasible, "complete")]
    )
    # A later failed row at 8 says nothing about feasibility. Ignoring it keeps
    # the complete infeasible verdict and answers 4; letting it win would drop
    # that observation and answer 16.
    failed_latest = candidate(
        [
            (1, feasible, "complete"),
            (8, infeasible, "complete"),
            (8, feasible, "failed"),
        ]
    )

    assert failed_latest == complete_infeasible
    assert failed_latest == {"phases.profiling.concurrency": 4}


def test_multi_tier_keeps_integer_coordinates_above_float_precision() -> None:
    """A float collapse key would merge two adjacent integers above 2**53.

    multi_tier requires an integer dimension, and its coordinates are exact
    integers. Keying the replay collapse by float folds ``2**53`` and
    ``2**53 + 1`` into one coordinate, drops the first row, and re-offers a
    value the journal already observed. The bracket below is adjacent, so the
    correct answer is convergence, not a suggestion.
    """
    from aiperf.planner_shim import PlannerShim

    lo = 2**53
    feasible = {
        "sla:request_error_rate:avg:le:1.0": -1.0,
        "preferred": -1.0,
        "relaxed": -1.0,
    }
    infeasible = {
        "sla:request_error_rate:avg:le:1.0": 1.0,
        "preferred": 1.0,
        "relaxed": 1.0,
    }

    request = _multi_tier_request()
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": lo,
            "hi": lo + 4,
            "log": False,
        }
    ]
    shim = PlannerShim()
    shim.handle(request)
    # Two adjacent integers above 2**53 are not a prefix the live search
    # produces from this range, so the history is fed to the policy directly.
    _seed_scipy_history(
        shim,
        [
            (
                {"phases.profiling.concurrency": concurrency},
                "complete",
                {"throughput:avg": 42.0},
                violations,
            )
            for concurrency, violations in [(lo, feasible), (lo + 1, infeasible)]
        ],
    )

    response = _ask(shim, "ask-after-restore", "trial-next")
    # The float key would have answered {"phases.profiling.concurrency": lo},
    # re-probing a value the journal already recorded. The tier bracket is
    # already adjacent, so the native state machine converges with the
    # Python AIPerf's own run-level reason.
    assert response["op"] == "search_complete"
    assert response["reason"] == "multi_tier_all_converged"


def test_smooth_isotonic_replays_the_bracket_and_fit_queue_after_recovery() -> None:
    """A restored smooth-isotonic history resumes Python AIPerf's phase machine.

    The journal is the policy's own exponential bracket from ``lo=1`` — 1, 2, 4
    feasible then 8 infeasible — so replay reconstructs the bracket [4, 8] and
    lands in the fit phase. Recovery must then return the first internal probe
    (5) rather than a grid candidate.
    """
    assert _restored_scipy_candidate(
        "smooth_isotonic", (1, 2, 4, 8), [-10.0, -1.0, -1.0, 1.0]
    ) == {"phases.profiling.concurrency": 5}


@pytest.mark.parametrize("planner", ["smooth_isotonic", "monotonic_boundary"])
def test_single_tier_scipy_planners_require_a_constraint(planner: str) -> None:
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _init_request()
    request["planner"] = planner
    request["planner_config"] = (
        {
            "target": 0.0,
            "replicates": 0,
            "precision": "normal",
            "warmup_seconds": None,
        }
        if planner == "smooth_isotonic"
        else {"threshold": 0.0, "stability_trials": 2}
    )
    request["observation_schema"] = {
        "objectives": request["observation_schema"]["objectives"],  # type: ignore[index]
        "constraints": [],
    }

    with pytest.raises(PlannerProtocolError, match="requires.*constraint"):
        PlannerShim().handle(request)


def _monotonic_shim(lo: int, hi: int, stability: int, seed: int = 7) -> object:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": stability}
    request["seed"] = seed
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": lo,
            "hi": hi,
            "log": False,
        }
    ]
    shim = PlannerShim()
    assert shim.handle(request)["op"] == "ready"  # type: ignore[attr-defined]
    return shim


def _monotonic_probes(
    lo: int, hi: int, stability: int, feasible_below: int | None, limit: int = 40
) -> tuple[list[int], str | None]:
    """Drive the shim to convergence and return its probe sequence.

    ``feasible_below`` is the highest feasible swept value; ``None`` means every
    probed value fails.
    """
    shim = _monotonic_shim(lo, hi, stability)
    probes: list[int] = []
    for index in range(limit):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            return probes, str(response["reason"])
        value = response["parameters"]["phases.profiling.concurrency"]  # type: ignore[index]
        probes.append(value)
        feasible = feasible_below is not None and value <= feasible_below
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            {"ttft_p95_ms": -1.0 if feasible else 1.0},
        )
    raise AssertionError(f"monotonic planner did not converge within {limit} probes")


@pytest.mark.parametrize(
    ("lo", "hi", "stability", "feasible_below", "expected_probes", "expected_reason"),
    [
        # Pinned against an executable transcription of
        # ``MonotonicSLASearchPlanner`` at Python AIPerf ea6756d171
        # (``monotonic.py`` and ``_sla_helpers.py`` are identical at
        # 62510dc2b): probe from lo doubling, then bisect the downward
        # integer midpoint until the gap is one or the bracket is under the 5%
        # relative precision. The stability window re-asks a value until
        # ``stability_trials`` observations agree.
        (
            1,
            1000,
            1,
            100,
            [1, 2, 4, 8, 16, 32, 64, 128, 96, 112, 104, 100],
            "monotonic_precision_reached",
        ),
        (
            1,
            1000,
            2,
            100,
            [
                1,
                1,
                2,
                2,
                4,
                4,
                8,
                8,
                16,
                16,
                32,
                32,
                64,
                64,
                128,
                128,
                96,
                96,
                112,
                112,
                104,
                104,
                100,
                100,
            ],
            "monotonic_precision_reached",
        ),
        (
            1,
            1000,
            3,
            100,
            [
                1,
                1,
                1,
                2,
                2,
                2,
                4,
                4,
                4,
                8,
                8,
                8,
                16,
                16,
                16,
                32,
                32,
                32,
                64,
                64,
                64,
                128,
                128,
                128,
                96,
                96,
                96,
                112,
                112,
                112,
                104,
                104,
                104,
                100,
                100,
                100,
            ],
            "monotonic_precision_reached",
        ),
        (1, 8, 2, None, [1, 1], "monotonic_no_pass_in_range"),
        (1, 8, 2, 8, [1, 1, 2, 2, 4, 4, 8, 8], "monotonic_no_failure_in_range"),
    ],
)
def test_monotonic_boundary_reproduces_python_aiperf_probe_sequence(
    lo: int,
    hi: int,
    stability: int,
    feasible_below: int | None,
    expected_probes: list[int],
    expected_reason: str,
) -> None:
    probes, reason = _monotonic_probes(lo, hi, stability, feasible_below)
    assert probes == expected_probes
    assert reason == expected_reason


def test_monotonic_boundary_starts_at_the_lower_bound_not_the_seed() -> None:
    """Python AIPerf's probe phase starts at ``lo``; the seed never picks a probe."""
    for seed in (0, 7, 2**64 - 1):
        shim = _monotonic_shim(1, 1000, 2, seed=seed)
        first = _ask(shim, "ask-first", "trial-first")
        assert first["parameters"] == {"phases.profiling.concurrency": 1}


def test_monotonic_boundary_replays_the_same_probe_after_restore() -> None:
    """A restored history produces the same next probe as a live one."""
    live = _monotonic_shim(1, 1000, 2)
    for index in range(4):
        _ask(live, f"ask-{index}", f"trial-{index}")
        _tell(live, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": -1.0})
    expected = _ask(live, "ask-next", "trial-next")["parameters"]

    restored = _monotonic_shim(1, 1000, 2)
    restored.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, concurrency in enumerate((1, 1, 2, 2)):
        restored.handle(  # type: ignore[attr-defined]
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {"phases.profiling.concurrency": concurrency},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": {"ttft_p95_ms": -1.0},
            }
        )
    restored.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    assert _ask(restored, "ask-next", "trial-next")["parameters"] == expected


def test_monotonic_boundary_treats_a_zero_violation_as_infeasible_for_a_strict_filter() -> (
    None
):
    """`lt` is strict, so a violation of exactly zero is infeasible.

    Python AIPerf's ``trial_satisfies`` calls ``value == threshold`` infeasible for
    a strict operator, which is a zero signed violation on this wire.
    """
    shim = _monotonic_shim(1, 8, 1)
    assert _ask(shim, "ask-1", "trial-1")["parameters"] == {
        "phases.profiling.concurrency": 1
    }
    _tell(shim, "tell-1", "trial-1", {"ttft_p95_ms": 0.0})
    complete = _ask(shim, "ask-2", "trial-2")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "monotonic_no_pass_in_range"


def test_monotonic_boundary_real_dimension_survives_the_stability_window() -> None:
    """A repeated real-valued probe must not reach the isotonic fit twice.

    The stability window re-asks the same swept value, so the isotonic fallback
    would otherwise receive duplicate coordinates and PCHIP would reject them.
    """
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": 2}
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "float",
            "lo": 1.0,
            "hi": 1000.0,
            "log": False,
        }
    ]
    shim = PlannerShim()
    assert shim.handle(request)["op"] == "ready"
    probes: list[float] = []
    for index in range(8):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        assert response["op"] == "suggestion", response
        probes.append(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": -1.0})
    # The window re-asks each value before the candidate advances.
    assert probes[0] == probes[1]
    assert len(set(probes)) >= 3


def test_monotonic_boundary_real_dimension_survives_an_all_infeasible_window() -> None:
    """Every value failing is also a repeated-coordinate history for the fit."""
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": 2}
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "float",
            "lo": 1.0,
            "hi": 1000.0,
            "log": False,
        }
    ]
    shim = PlannerShim()
    shim.handle(request)
    probes: list[float] = []
    for index in range(8):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        assert response["op"] == "suggestion", response
        probes.append(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": 1.0})
    assert probes[0] == probes[1]
    assert len(set(probes)) >= 3


def test_monotonic_boundary_real_dimension_brackets_feasible_and_infeasible() -> None:
    """The real-valued path bisects strictly inside a feasible/failing bracket.

    ``stability_trials`` is 2, so each recorded value is observed twice and the
    verdict latches. The next probe must land strictly between the highest
    feasible and the lowest infeasible value.
    """
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": 2}
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "float",
            "lo": 1.0,
            "hi": 1000.0,
            "log": False,
        }
    ]
    shim = PlannerShim()
    shim.handle(request)
    _seed_scipy_history(
        shim,
        [
            (
                {"phases.profiling.concurrency": value},
                "complete",
                {"throughput:avg": 42.0},
                {"ttft_p95_ms": violation},
            )
            for value, violation in [
                (50.0, -1.0),
                (50.0, -1.0),
                (200.0, 1.0),
                (200.0, 1.0),
            ]
        ],
    )
    response = _ask(shim, "ask-next", "trial-next")
    assert response["op"] == "suggestion", response
    probe = response["parameters"]["phases.profiling.concurrency"]  # type: ignore[index]
    assert 50.0 < probe < 200.0, probe


def test_monotonic_boundary_real_dimension_brackets_on_latched_verdicts() -> None:
    """A value that latches infeasible is not feasible evidence, even if one of
    its observations passed.

    At 50 the window sees one pass and two fails, so it latches infeasible with
    ``stability_trials`` 2. The bracket must then be [10, 50] and not [50, 200].
    """
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": 2}
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "float",
            "lo": 1.0,
            "hi": 1000.0,
            "log": False,
        }
    ]
    shim = PlannerShim()
    shim.handle(request)
    _seed_scipy_history(
        shim,
        [
            (
                {"phases.profiling.concurrency": value},
                "complete",
                {"throughput:avg": 42.0},
                {"ttft_p95_ms": violation},
            )
            for value, violation in [
                (10.0, -1.0),
                (10.0, -1.0),
                (50.0, -1.0),
                (50.0, 1.0),
                (50.0, 1.0),
                (200.0, 1.0),
                (200.0, 1.0),
            ]
        ],
    )
    response = _ask(shim, "ask-next", "trial-next")
    assert response["op"] == "suggestion", response
    probe = response["parameters"]["phases.profiling.concurrency"]  # type: ignore[index]
    assert 10.0 < probe < 50.0, probe


def test_monotonic_real_fit_excludes_a_value_latched_infeasible() -> None:
    """A value the window latched infeasible contributes no isotonic row.

    Its stale passing observation would otherwise pull the fit toward a value
    the stability window already rejected. The comparison history below has the
    same length and the same latched verdicts; only the stale passing row is
    replaced by a terminal that carries no observation.
    """
    from aiperf.planner_shim import PlannerShim

    def probe_after(rows: list[tuple[float, str, float | None]]) -> object:
        request = _init_request()
        request["planner"] = "monotonic_boundary"
        request["planner_config"] = {"threshold": 0.0, "stability_trials": 2}
        request["dimensions"] = [
            {
                "path": "phases.profiling.concurrency",
                "kind": "float",
                "lo": 1.0,
                "hi": 1000.0,
                "log": False,
            }
        ]
        shim = PlannerShim()
        shim.handle(request)
        _seed_scipy_history(
            shim,
            [
                (
                    {"phases.profiling.concurrency": value},
                    state,
                    {"throughput:avg": 42.0} if state == "complete" else None,
                    {"ttft_p95_ms": violation} if state == "complete" else None,
                )
                for value, state, violation in rows
            ],
        )
        response = _ask(shim, "ask-next", "trial-next")
        assert response["op"] == "suggestion", response
        return response["parameters"]["phases.profiling.concurrency"]  # type: ignore[index]

    # 2.0 passes once then fails twice, so it latches infeasible; 8.0 passes
    # once and does not latch. There is no feasible side, so the isotonic
    # fallback runs.
    with_stale = probe_after(
        [
            (2.0, "complete", -1.0),
            (2.0, "failed", None),
            (2.0, "failed", None),
            (8.0, "complete", -1.0),
        ]
    )
    without_stale = probe_after(
        [
            (2.0, "pruned", None),
            (2.0, "failed", None),
            (2.0, "failed", None),
            (8.0, "complete", -1.0),
        ]
    )
    assert with_stale == without_stale


def test_monotonic_boundary_treats_a_failed_trial_as_infeasible() -> None:
    """A non-complete terminal carries no observation and is infeasible."""
    shim = _monotonic_shim(1, 8, 1)
    assert _ask(shim, "ask-1", "trial-1")["parameters"] == {
        "phases.profiling.concurrency": 1
    }
    shim.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": "tell-1",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "failed",
            "objectives": None,
            "constraint_violations": None,
        }
    )
    complete = _ask(shim, "ask-2", "trial-2")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "monotonic_no_pass_in_range"


def test_smooth_isotonic_bracket_that_never_breaches_completes_the_search() -> None:
    """An all-feasible domain ends Python AIPerf's bracket with its own reason."""
    from aiperf.planner_shim import PlannerShim

    request = _smooth_isotonic_request(lo=1, hi=3)
    shim = PlannerShim()
    shim.handle(request)
    probes = []
    for index in range(1, 4):
        suggestion = _ask(shim, f"ask-{index}", f"trial-{index}")
        assert suggestion["op"] == "suggestion"
        probes.append(suggestion["parameters"]["phases.profiling.concurrency"])
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": -1.0})

    complete = _ask(shim, "ask-exhausted", "trial-exhausted")
    assert probes == [1, 2, 3]
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "smooth_isotonic_no_failure_in_range"


@pytest.mark.parametrize("seed", [7, 2**32, 2**64 - 1])
def test_seeded_optuna_restore_advances_the_sampler_like_live_history(
    seed: int,
) -> None:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["seed"] = seed
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": 1,
            "hi": 100,
            "log": False,
        }
    ]
    request["planner_config"] = {"sampler": "tpe", "n_initial_points": 10}

    live = PlannerShim()
    live.handle(request)
    durable: list[tuple[str, dict[str, object]]] = []
    for index in range(3):
        trial_id = f"trial-{index}"
        suggestion = _ask(live, f"live-ask-{index}", trial_id)
        parameters = suggestion["parameters"]
        assert isinstance(parameters, dict)
        durable.append((trial_id, parameters))
        _tell(live, f"live-tell-{index}", trial_id, {"ttft_p95_ms": -1.0})
    expected = _ask(live, "live-next", "trial-next")["parameters"]

    restored = PlannerShim()
    restored.handle(request)
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, (trial_id, parameters) in enumerate(durable):
        restored.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": trial_id,
                "state": "complete",
                "parameters": parameters,
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": {"ttft_p95_ms": -1.0},
            }
        )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )

    assert _ask(restored, "restored-next", "trial-next")["parameters"] == expected


def test_terminator_can_return_search_complete_after_two_observations() -> None:
    from aiperf.planner_shim import PlannerShim

    class Terminator:
        def should_terminate(self, *, study: object) -> bool:
            return study is shim._study  # noqa: SLF001

    shim = PlannerShim()
    shim.handle(_init_request())
    shim._terminator = Terminator()  # noqa: SLF001
    shim._terminator_reason = "posterior_regret_bound"  # noqa: SLF001
    for index in range(2):
        trial = f"trial-{index}"
        _ask(shim, f"ask-{index}", trial)
        _tell(shim, f"tell-{index}", trial, {"ttft_p95_ms": -1.0})
    complete = _ask(shim, "ask-complete", "trial-complete")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "posterior_regret_bound"


def test_plateau_policy_returns_search_complete_before_another_optuna_ask() -> None:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        "plateau_window": 2,
        "plateau_threshold": 0.01,
        "improvement_patience": 10,
    }
    shim = PlannerShim()
    shim.handle(request)
    for index, objective in enumerate((100.0, 100.0)):
        trial_id = f"trial-{index}"
        _ask(shim, f"ask-{index}", trial_id)
        _tell(
            shim,
            f"tell-{index}",
            trial_id,
            {"ttft_p95_ms": -1.0},
            objective,
        )

    complete = _ask(shim, "ask-complete", "trial-complete")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "plateau_cv"


def test_improvement_patience_returns_search_complete_after_non_improvements() -> None:
    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        "plateau_window": 8,
        "plateau_threshold": 0.01,
        "improvement_patience": 2,
    }
    shim = PlannerShim()
    shim.handle(request)
    for index, objective in enumerate((100.0, 90.0, 80.0)):
        trial_id = f"trial-{index}"
        _ask(shim, f"ask-{index}", trial_id)
        _tell(
            shim,
            f"tell-{index}",
            trial_id,
            {"ttft_p95_ms": -1.0},
            objective,
        )

    complete = _ask(shim, "ask-complete", "trial-complete")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "improvement_patience"


def _multi_objective_request() -> dict[str, object]:
    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        "plateau_window": 2,
        "plateau_threshold": 0.01,
        "improvement_patience": 2,
    }
    request["observation_schema"] = {
        "objectives": [
            {
                "name": "throughput:avg",
                "metric": "throughput",
                "stat": "avg",
                "direction": "maximize",
                "threshold": 0.0,
            },
            {
                "name": "goodput:avg",
                "metric": "goodput",
                "stat": "avg",
                "direction": "minimize",
                "threshold": 4.0,
            },
        ],
        "constraints": [],
    }
    return request


def _tell_multi_objective(
    shim: object, index: int, first: float, second: float
) -> None:
    shim.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": f"tell-{index}",
            "session_id": "session-1",
            "trial_id": f"trial-{index}",
            "state": "complete",
            "objectives": {
                "throughput:avg": first,
                "goodput:avg": second,
            },
            "constraint_violations": {},
        }
    )


def test_multi_objective_later_axis_improvement_resets_hypervolume_patience() -> None:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_multi_objective_request())
    for index, point in enumerate(((3.0, 3.0), (2.0, 2.0), (1.0, 1.0))):
        assert _ask(shim, f"ask-{index}", f"trial-{index}")["op"] == "suggestion"
        _tell_multi_objective(shim, index, *point)

    assert _ask(shim, "ask-next", "trial-next")["op"] == "suggestion"


def test_unthresholded_zero_axis_keeps_hypervolume_improvements_visible() -> None:
    from aiperf.planner_shim import PlannerShim

    request = _multi_objective_request()
    request["planner_config"]["plateau_window"] = 10  # type: ignore[index]
    objectives = request["observation_schema"]["objectives"]  # type: ignore[index]
    for objective in objectives:
        objective["direction"] = "maximize"
        objective["threshold"] = None

    shim = PlannerShim()
    shim.handle(request)
    for index, point in enumerate(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))):
        assert _ask(shim, f"ask-{index}", f"trial-{index}")["op"] == "suggestion"
        _tell_multi_objective(shim, index, *point)

    assert _ask(shim, "ask-next", "trial-next")["op"] == "suggestion"


def test_multi_objective_plateau_uses_hypervolume_window() -> None:
    from aiperf.planner_shim import PlannerShim

    request = _multi_objective_request()
    request["planner_config"]["improvement_patience"] = 10  # type: ignore[index]
    shim = PlannerShim()
    shim.handle(request)
    for index in range(2):
        assert _ask(shim, f"ask-{index}", f"trial-{index}")["op"] == "suggestion"
        _tell_multi_objective(shim, index, 1.0, 3.0)

    complete = _ask(shim, "ask-complete", "trial-complete")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "plateau_cv"


def test_acquisition_selects_a_real_botorch_candidates_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiperf.planner_botorch import resolve_candidates_func

    integration = types.ModuleType("optuna_integration")
    botorch = types.ModuleType("optuna_integration.botorch")
    sentinels = {
        name: object()
        for name in [
            "logei_candidates_func",
            "qehvi_candidates_func",
            "qnehvi_candidates_func",
            "qnei_candidates_func",
        ]
    }
    for name, value in sentinels.items():
        setattr(botorch, name, value)
    monkeypatch.setitem(sys.modules, "optuna_integration", integration)
    monkeypatch.setitem(sys.modules, "optuna_integration.botorch", botorch)

    assert resolve_candidates_func("logei", 1) is sentinels["logei_candidates_func"]
    assert resolve_candidates_func("qnei", 1) is sentinels["qnei_candidates_func"]
    assert resolve_candidates_func("qehvi", 2) is sentinels["qehvi_candidates_func"]


def test_authored_reference_points_replace_stock_qehvi_and_qnehvi_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aiperf.planner_botorch as planner_botorch

    integration = types.ModuleType("optuna_integration")
    botorch = types.ModuleType("optuna_integration.botorch")
    stock_qehvi = object()
    stock_qnehvi = object()
    botorch.logei_candidates_func = object()  # type: ignore[attr-defined]
    botorch.qehvi_candidates_func = stock_qehvi  # type: ignore[attr-defined]
    botorch.qnehvi_candidates_func = stock_qnehvi  # type: ignore[attr-defined]
    botorch.qnei_candidates_func = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "optuna_integration", integration)
    monkeypatch.setitem(sys.modules, "optuna_integration.botorch", botorch)
    qehvi_with_reference = object()
    qnehvi_with_reference = object()
    default_with_reference = object()
    monkeypatch.setattr(
        planner_botorch,
        "_build_qehvi_candidates_func",
        lambda objective_count, reference_point: qehvi_with_reference,
        raising=False,
    )
    monkeypatch.setattr(
        planner_botorch,
        "_build_qnehvi_candidates_func",
        lambda objective_count, reference_point: qnehvi_with_reference,
        raising=False,
    )
    monkeypatch.setattr(
        planner_botorch,
        "_build_qlognehvi_candidates_func",
        lambda objective_count, reference_point: default_with_reference,
    )

    reference = [100.0, -250.0]
    assert (
        planner_botorch.resolve_candidates_func("qehvi", 2, reference)
        is qehvi_with_reference
    )
    assert (
        planner_botorch.resolve_candidates_func("qnehvi", 2, reference)
        is qnehvi_with_reference
    )
    assert (
        planner_botorch.resolve_candidates_func(None, 2, reference)
        is default_with_reference
    )


def test_omitted_multiobjective_acquisition_routes_authored_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import optuna

    import aiperf.planner_botorch as planner_botorch
    from aiperf.planner_shim import PlannerShim

    captured: list[tuple[object, int, list[float | None]]] = []

    def resolve(
        acquisition: object,
        objective_count: int,
        reference_point: list[float | None],
    ) -> None:
        captured.append((acquisition, objective_count, reference_point))

    class BoTorchSampler(optuna.samplers.RandomSampler):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(seed=7)

    integration = types.ModuleType("optuna_integration")
    integration.BoTorchSampler = BoTorchSampler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botorch", types.ModuleType("botorch"))
    monkeypatch.setitem(sys.modules, "optuna_integration", integration)
    monkeypatch.setattr(planner_botorch, "resolve_candidates_func", resolve)

    request = _multi_objective_request()
    request["planner_config"] = {
        "sampler": "botorch",
        "n_initial_points": 1,
        "implicit_sampler": False,
    }
    objectives = request["observation_schema"]["objectives"]  # type: ignore[index]
    objectives[0]["threshold"] = 10.0
    objectives[1]["direction"] = "minimize"
    objectives[1]["threshold"] = 20.0

    assert PlannerShim().handle(request)["op"] == "ready"
    assert captured == [(None, 2, [10.0, -20.0])]


@pytest.mark.parametrize(
    ("key", "malformed"),
    [
        ("terminator", []),
        ("objective_pooling", {}),
        ("constraint_mode", []),
    ],
)
def test_malformed_container_policy_values_return_protocol_errors(
    monkeypatch: pytest.MonkeyPatch, key: str, malformed: object
) -> None:
    import aiperf.planner_shim as planner_shim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        key: malformed,
    }
    incoming = io.BytesIO(json.dumps(request, separators=(",", ":")).encode() + b"\n")
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        planner_shim.sys, "stdin", types.SimpleNamespace(buffer=incoming)
    )
    monkeypatch.setattr(
        planner_shim.sys, "stdout", types.SimpleNamespace(buffer=outgoing)
    )

    planner_shim.main()

    responses = outgoing.getvalue().splitlines()
    assert len(responses) == 1
    response = json.loads(responses[0])
    assert response["op"] == "error"
    assert response["code"] == "invalid_request"


def test_acquisition_is_rejected_for_non_botorch_sampler() -> None:
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "tpe",
        "n_initial_points": 1,
        "acquisition": "qlognei",
    }
    with pytest.raises(PlannerProtocolError, match="requires botorch"):
        PlannerShim().handle(request)


def test_qlognehvi_models_objectives_only_with_trailing_output_constraints() -> None:
    """The hypervolume path fits objective GPs only and reads trailing outputs."""

    class Vector:
        def __init__(self, values: list[float]) -> None:
            self.values = values

        def __getitem__(self, key: object) -> float:
            ellipsis, column = key  # type: ignore[misc]
            assert ellipsis is Ellipsis
            assert isinstance(column, int)
            return self.values[column]

    class Column:
        def __init__(self, start: int) -> None:
            self.start = start

    class Matrix:
        def __init__(self, columns: int) -> None:
            self.columns = columns

        def size(self, dimension: int) -> int:
            assert dimension == -1
            return self.columns

        def __getitem__(self, key: object) -> Column:
            ellipsis, column = key  # type: ignore[misc]
            assert ellipsis is Ellipsis
            assert isinstance(column, slice)
            assert column.stop == column.start + 1  # type: ignore[operator]
            return Column(column.start)  # type: ignore[arg-type]

    from aiperf.planner_botorch import _qlognehvi_model_outputs

    targets, acquisition_kwargs = _qlognehvi_model_outputs(
        Matrix(2), Matrix(1), objective_count=2
    )

    assert [target.start for target in targets] == [0, 1]
    # Python AIPerf passes no objective override on the hypervolume path.
    assert "objective" not in acquisition_kwargs
    # With two objectives and one constraint, Python AIPerf's callable indexes
    # the trailing objective output, never a constraint output.
    posterior = Vector([10.0, 20.0])
    assert [
        constraint(posterior) for constraint in acquisition_kwargs["constraints"]
    ] == [20.0]


def test_nullable_constraint_history_is_preserved() -> None:
    from aiperf.planner_shim import _record_optuna_terminal

    class Storage:
        def __init__(self) -> None:
            self.attributes: list[object] | None = None

        def set_trial_system_attr(
            self, trial_id: int, key: str, values: list[object]
        ) -> None:
            assert trial_id == 7
            assert key == "aiperf_constraint_violations"
            self.attributes = values

    class Study:
        def __init__(self) -> None:
            self._storage = Storage()

        def tell(self, trial: object, values: list[float]) -> None:
            assert values == [42.0]

    study = Study()
    trial = types.SimpleNamespace(_trial_id=7)
    _record_optuna_terminal(
        study,
        trial,
        {
            "state": "complete",
            "objectives": {"throughput:avg": 42.0},
            "constraint_violations": {"latency": None, "error_rate": -1.0},
        },
        ("throughput:avg",),
        ("latency", "error_rate"),
        [],
    )
    assert study._storage.attributes == [None, -1.0]


def test_qlognei_constraint_fit_drops_rows_with_missing_sla_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The qLogNEI joint GP drops rows whose SLA values were never measured."""
    import math

    class RowMask:
        def __init__(self, values: tuple[bool, ...]) -> None:
            self.values = values

        def any(self) -> bool:
            return any(self.values)

    class FiniteEntries:
        def __init__(self, rows: tuple[tuple[bool, ...], ...]) -> None:
            self.rows = rows

        def all(self, dim: int) -> RowMask:
            assert dim == -1
            return RowMask(tuple(all(row) for row in self.rows))

    class Rows:
        def __init__(self, name: str, rows: tuple[tuple[float, ...], ...]) -> None:
            self.name = name
            self.rows = rows

        def __getitem__(self, mask: RowMask) -> object:
            return self.name, tuple(
                row for row, keep in zip(self.rows, mask.values, strict=True) if keep
            )

    torch = types.ModuleType("torch")
    torch.isfinite = lambda matrix: FiniteEntries(  # type: ignore[attr-defined]
        tuple(tuple(math.isfinite(value) for value in row) for row in matrix.rows)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    from aiperf.planner_botorch import _finite_constraint_rows

    train_x, train_obj, train_con = _finite_constraint_rows(
        Rows("inputs", ((0.0,), (1.0,), (2.0,), (3.0,))),
        Rows("objective", ((0.5,), (0.6,), (0.7,), (0.8,))),
        Rows("constraints", ((1.0,), (math.inf,), (-1.0,), (math.nan,))),
    )
    assert train_x == ("inputs", ((0.0,), (2.0,)))
    assert train_obj == ("objective", ((0.5,), (0.7,)))
    assert train_con == ("constraints", ((1.0,), (-1.0,)))

    # Multi-column: a row is kept only when every constraint column is finite.
    train_x, train_obj, train_con = _finite_constraint_rows(
        Rows("inputs", ((0.0,), (1.0,), (2.0,))),
        Rows("objective", ((0.5,), (0.6,), (0.7,))),
        Rows("constraints", ((1.0, math.inf), (math.inf, -1.0), (-2.0, 2.0))),
    )
    assert train_x == ("inputs", ((2.0,),))
    assert train_obj == ("objective", ((0.7,),))
    assert train_con == ("constraints", ((-2.0, 2.0),))

    # Disjoint partial missingness: each column has finite observations, but
    # no row is complete, so the joint fit keeps nothing.
    with pytest.raises(ValueError, match="no rows with finite constraint"):
        _finite_constraint_rows(
            Rows("inputs", ((0.0,), (1.0,))),
            Rows("objective", ((0.5,), (0.6,))),
            Rows("constraints", ((1.0, math.inf), (math.inf, -1.0))),
        )

    with pytest.raises(ValueError, match="no rows with finite constraint"):
        _finite_constraint_rows(
            Rows("inputs", ((0.0,), (1.0,))),
            Rows("objective", ((0.5,), (0.6,))),
            Rows("constraints", ((math.inf,), (math.nan,))),
        )


def test_oversized_input_frame_is_a_terminal_protocol_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aiperf.planner_shim as planner_shim

    valid_init = json.dumps(_init_request(), separators=(",", ":")).encode() + b"\n"
    incoming = io.BytesIO(
        b"{" + b"x" * (planner_shim.MAX_FRAME_BYTES + 2) + b"\n" + valid_init
    )
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        planner_shim.sys, "stdin", types.SimpleNamespace(buffer=incoming)
    )
    monkeypatch.setattr(
        planner_shim.sys, "stdout", types.SimpleNamespace(buffer=outgoing)
    )

    planner_shim.main()

    responses = outgoing.getvalue().splitlines()
    assert len(responses) == 1
    assert json.loads(responses[0])["code"] == "frame_too_large"


def test_shutdown_is_closed_and_terminal() -> None:
    """A closed session cannot accept a later planning operation."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    shim = PlannerShim()
    shim.handle(_init_request())
    assert (
        shim.handle(
            {
                "protocol_version": 2,
                "op": "shutdown",
                "request_id": "request-2",
                "session_id": "session-1",
            }
        )["op"]
        == "acknowledged"
    )
    with pytest.raises(PlannerProtocolError, match="terminal"):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "ask",
                "request_id": "request-3",
                "session_id": "session-1",
                "trial_id": "trial-1",
            }
        )


def _ask_request() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "op": "ask",
        "request_id": "request-2",
        "session_id": "session-1",
        "trial_id": "trial-1",
    }


def _patch_study_raising(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    import aiperf.planner_shim as planner_shim

    class FakeSampler:
        pass

    class FakeStudy:
        # `ready` reports the effective sampler class in the session identity.
        sampler = FakeSampler()

        def ask(self) -> object:
            raise error

    monkeypatch.setattr(
        planner_shim,
        "_create_optuna_study",
        lambda *args: (FakeStudy(), None, None, None),
    )


def test_candidate_generation_refusal_is_a_wire_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing-observation refusal becomes an actionable protocol error."""
    import aiperf.planner_shim as planner_shim
    from aiperf.planner_botorch import MissingConstraintDataError

    _patch_study_raising(
        monkeypatch,
        MissingConstraintDataError(
            "qLogNEI has no rows with finite constraint observations; "
            "refusing unconstrained acquisition"
        ),
    )
    incoming = io.BytesIO(
        json.dumps(_init_request(), separators=(",", ":")).encode()
        + b"\n"
        + json.dumps(_ask_request(), separators=(",", ":")).encode()
        + b"\n"
    )
    outgoing = io.BytesIO()
    monkeypatch.setattr(
        planner_shim.sys, "stdin", types.SimpleNamespace(buffer=incoming)
    )
    monkeypatch.setattr(
        planner_shim.sys, "stdout", types.SimpleNamespace(buffer=outgoing)
    )

    planner_shim.main()

    responses = [json.loads(line) for line in outgoing.getvalue().splitlines()]
    assert [response["op"] for response in responses] == ["ready", "error"]
    assert responses[1]["code"] == "candidate_generation_failed"
    assert "no completed trial reported finite values" in responses[1]["message"]


def test_candidate_generation_row_level_refusal_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The joint-fit refusal has no single column to name; say so instead."""
    from aiperf.planner_botorch import MissingConstraintDataError
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    _patch_study_raising(
        monkeypatch,
        MissingConstraintDataError(
            "qLogNEI has no rows with finite constraint observations; "
            "refusing unconstrained acquisition"
        ),
    )
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    with pytest.raises(PlannerProtocolError) as caught:
        shim.handle(_ask_request())
    assert caught.value.code == "candidate_generation_failed"
    assert "no completed trial reported finite values" in caught.value.message


def test_candidate_generation_unexpected_failure_is_redacted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Third-party candidate failures surface a static diagnostic only."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    _patch_study_raising(monkeypatch, RuntimeError("secret policy value 12345"))
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    with pytest.raises(PlannerProtocolError) as caught:
        shim.handle(_ask_request())
    assert caught.value.code == "candidate_generation_failed"
    assert "secret policy value" not in caught.value.message
    stderr = capsys.readouterr().err
    assert "RuntimeError" in stderr
    assert "details redacted" in stderr
    assert "secret policy value" not in stderr


def test_real_botorch_missing_constraint_is_a_finite_violation_not_a_refusal() -> None:
    """End to end: an unmeasured SLA is a finite 1e6 violation, as in Python AIPerf.

    Python AIPerf never aborts the search on an unmeasurable filter: it warns,
    treats the iteration as infeasible and tells the sampler the finite
    `_UNMEASURABLE_VIOLATION`, so the constrained fit still runs and steers away
    from the point.
    """
    pytest.importorskip("botorch")
    pytest.importorskip("optuna_integration")

    from aiperf.planner_shim import PlannerShim

    request = _init_request()
    request["planner_config"] = {
        "sampler": "botorch",
        "n_initial_points": 1,
        "implicit_sampler": False,
        "acquisition": "qlognei",
    }
    shim = PlannerShim()
    assert shim.handle(request)["op"] == "ready"
    assert shim.handle(_ask_request())["op"] == "suggestion"
    tell = {
        "protocol_version": 2,
        "op": "tell",
        "request_id": "request-3",
        "session_id": "session-1",
        "trial_id": "trial-1",
        "state": "complete",
        "objectives": {"throughput:avg": 1.0},
        "constraint_violations": {"ttft_p95_ms": None},
    }
    assert shim.handle(tell)["op"] == "acknowledged"
    response = shim.handle(
        {**_ask_request(), "request_id": "request-4", "trial_id": "trial-2"}
    )
    assert response["op"] == "suggestion", response


def _multi_objective_constrained_botorch_request() -> dict[str, object]:
    request = _multi_objective_request()
    request["planner_config"] = {
        "sampler": "botorch",
        "n_initial_points": 1,
        "implicit_sampler": False,
        "acquisition": "qlognehvi",
    }
    observation_schema = request["observation_schema"]
    assert isinstance(observation_schema, dict)
    observation_schema["constraints"] = [
        {
            "key": "ttft_p95_ms",
            "metric": "time_to_first_token",
            "stat": "p95",
            "operator": "lt",
            "threshold": 200.0,
            "tier": None,
        }
    ]
    return request


def _tell_multi_objective_constraint(
    shim: object, index: int, violation: float | None
) -> None:
    shim.handle(  # type: ignore[attr-defined]
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": f"tell-{index}",
            "session_id": "session-1",
            "trial_id": f"trial-{index}",
            "state": "complete",
            "objectives": {"throughput:avg": 3.0, "goodput:avg": 3.0},
            "constraint_violations": {"ttft_p95_ms": violation},
        }
    )


@pytest.mark.slow
def test_real_botorch_qlognehvi_session_fits_objectives_only_gps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hypervolume path fits one GP per objective, never per constraint."""
    pytest.importorskip("botorch")
    pytest.importorskip("optuna_integration")

    import botorch
    from botorch.fit import fit_gpytorch_mll

    from aiperf.planner_shim import PlannerShim

    fitted: list[object] = []
    real_fit = fit_gpytorch_mll

    def capture_fit(mll, **kwargs):
        result = real_fit(mll, **kwargs)
        if isinstance(mll.model, botorch.models.ModelListGP):
            fitted.append(mll.model)
        return result

    monkeypatch.setattr(botorch.fit, "fit_gpytorch_mll", capture_fit)

    shim = PlannerShim()
    assert shim.handle(_multi_objective_constrained_botorch_request())["op"] == "ready"
    assert _ask(shim, "ask-0", "trial-0")["op"] == "suggestion"
    _tell_multi_objective_constraint(shim, 0, -1.0)
    assert _ask(shim, "ask-1", "trial-1")["op"] == "suggestion"

    assert len(fitted) == 1
    assert len(fitted[0].models) == 2


@pytest.mark.slow
def test_real_botorch_qlognehvi_session_does_not_abort_on_missing_constraints() -> None:
    """The hypervolume path never aborts on unmeasured constraint values."""
    pytest.importorskip("botorch")
    pytest.importorskip("optuna_integration")

    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    assert shim.handle(_multi_objective_constrained_botorch_request())["op"] == "ready"
    assert _ask(shim, "ask-0", "trial-0")["op"] == "suggestion"
    _tell_multi_objective_constraint(shim, 0, None)
    assert _ask(shim, "ask-1", "trial-1")["op"] == "suggestion"


def test_candidate_generation_failure_class_label_is_fixed_and_bounded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Subclass names are arbitrary text; the stderr label is a fixed mapping."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    hostile = type("secret=12345\nFORGED LOG LINE", (ValueError,), {})
    _patch_study_raising(monkeypatch, hostile("detail"))
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    with pytest.raises(PlannerProtocolError) as caught:
        shim.handle(_ask_request())
    assert caught.value.code == "candidate_generation_failed"
    assert "secret" not in caught.value.message
    stderr = capsys.readouterr().err
    assert stderr.strip() == (
        "Optuna candidate generation failed: ValueError (details redacted)"
    )

    oversized = type("A" * 10_000, (Exception,), {})
    _patch_study_raising(monkeypatch, oversized("detail"))
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    with pytest.raises(PlannerProtocolError):
        shim.handle(_ask_request())
    stderr = capsys.readouterr().err
    assert stderr.strip() == (
        "Optuna candidate generation failed: Exception (details redacted)"
    )


def _restore_trial_request() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "op": "restore_trial",
        "request_id": "request-3",
        "session_id": "session-1",
        "trial_id": "trial-1",
        "state": "complete",
        "parameters": {"phases.profiling.concurrency": 1},
        "objectives": {"throughput:avg": 1.0},
        "constraint_violations": {"ttft_p95_ms": -1.0},
    }


def test_restore_replay_translates_candidate_generation_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay-time generation failures get the same protocol translation."""
    from aiperf.planner_botorch import MissingConstraintDataError
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    _patch_study_raising(
        monkeypatch,
        MissingConstraintDataError(
            "qLogNEI has no rows with finite constraint observations; "
            "refusing unconstrained acquisition"
        ),
    )
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    assert (
        shim.handle(
            {
                "protocol_version": 2,
                "op": "restore_begin",
                "request_id": "request-2",
                "session_id": "session-1",
            }
        )["op"]
        == "acknowledged"
    )
    with pytest.raises(PlannerProtocolError) as caught:
        shim.handle(_restore_trial_request())
    assert caught.value.code == "candidate_generation_failed"
    assert "no completed trial reported finite values" in caught.value.message


def test_restore_replay_redacts_unexpected_candidate_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Replay-time third-party failures stay redacted to a fixed label."""
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    _patch_study_raising(monkeypatch, RuntimeError("secret policy value 12345"))
    shim = PlannerShim()
    assert shim.handle(_init_request())["op"] == "ready"
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "request-2",
            "session_id": "session-1",
        }
    )
    with pytest.raises(PlannerProtocolError) as caught:
        shim.handle(_restore_trial_request())
    assert caught.value.code == "candidate_generation_failed"
    assert "secret policy value" not in caught.value.message
    stderr = capsys.readouterr().err
    assert stderr.strip() == (
        "Optuna candidate generation failed: RuntimeError (details redacted)"
    )


# ---------------------------------------------------------------------------
# Multi-tier SLA-search state machine (Python AIPerf parity).
#
# The expected probe sequences, per-tier brackets and ordering pairs below were
# produced by Python AIPerf's own `MultiTierPlanner`
# (`ai-dynamo/aiperf@ea6756d17143497478de1490844f06a883451f1d`): the
# exponential bracket, the shared observation store, `TierOrderingDetector`'s
# inference propagation, `ProbeAllocator`'s widest-bracket bisection, the
# missing-bound heuristic, the non-monotonic/inverted-bracket handling and the
# bracket-precision termination.
# ---------------------------------------------------------------------------

_MULTI_TIER_PATH = "phases.profiling.concurrency"

#: ``(label, [(metric, stat, operator, threshold), ...])`` per tier.
_MultiTierTier = tuple[str, list[tuple[str, str, str, float]]]


def _multi_tier_case_request(
    *,
    lo: int,
    hi: int,
    tiers: list[_MultiTierTier],
    globals_: list[tuple[str, str, str, float]] = (),
) -> dict[str, object]:
    request = _init_request()
    request["planner"] = "multi_tier"
    request["planner_config"] = {
        "tiers": len(tiers),
        "precision": "normal",
        "warmup_seconds": None,
    }
    request["dimensions"] = [
        {"path": _MULTI_TIER_PATH, "kind": "int", "lo": lo, "hi": hi, "log": False}
    ]
    constraints: list[dict[str, object]] = [
        {
            "key": f"sla:{metric}:{stat}:{operator}:{threshold}",
            "metric": metric,
            "stat": stat,
            "operator": operator,
            "threshold": threshold,
            "tier": None,
        }
        for metric, stat, operator, threshold in globals_
    ]
    for label, filters in tiers:
        constraints.extend(
            {
                "key": f"tier:{label}:{metric}:{stat}:{operator}:{threshold}",
                "metric": metric,
                "stat": stat,
                "operator": operator,
                "threshold": threshold,
                "tier": label,
            }
            for metric, stat, operator, threshold in filters
        )
    request["observation_schema"]["constraints"] = constraints  # type: ignore[index]
    return request


def _multi_tier_violations(
    request: dict[str, object], observed: dict[str, float]
) -> dict[str, float | None]:
    """Normalize an observed metric series into the helper's violation map."""
    violations: dict[str, float | None] = {}
    for constraint in request["observation_schema"]["constraints"]:  # type: ignore[index]
        value = observed.get(constraint["metric"])
        threshold = float(constraint["threshold"])
        if value is None:
            violations[constraint["key"]] = None
        elif constraint["operator"] in {"lt", "le"}:
            violations[constraint["key"]] = value - threshold
        else:
            violations[constraint["key"]] = threshold - value
    return violations


def _drive_multi_tier(
    request: dict[str, object],
    series: object,
    *,
    max_iterations: int = 64,
) -> tuple[object, list[int], str]:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(request)
    probes: list[int] = []
    for index in range(max_iterations):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            return shim, probes, str(response["reason"])
        value = int(response["parameters"][_MULTI_TIER_PATH])  # type: ignore[index]
        probes.append(value)
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            _multi_tier_violations(request, series(value)),  # type: ignore[operator]
        )
    raise AssertionError("multi-tier search did not converge within the budget")


def _bracket_summary(
    shim: object,
) -> list[tuple[str, int | None, int | None, str | None, int]]:
    return [
        (
            bracket.label,
            bracket.feasible_max,
            bracket.infeasible_min,
            bracket.convergence_reason,
            bracket.probe_count,
        )
        for bracket in shim._scipy_policy._mt_brackets  # type: ignore[attr-defined]
    ]


def _ordered_pairs(shim: object) -> list[tuple[str, str]]:
    policy = shim._scipy_policy  # type: ignore[attr-defined]
    return [
        (policy.tier_labels[strict], policy.tier_labels[lenient])
        for strict, lenient in policy._mt_active_pairs()
    ]


_MULTI_TIER_PYTHON_AIPERF_CASES = [
    pytest.param(
        # The shim's own fixture: a strict `lt` tier and a relaxed `le` tier on
        # the same metric, plus a shared SLA filter. Different operators mean no
        # ordering pair is inferred.
        dict(
            lo=1,
            hi=16,
            tiers=[
                ("preferred", [("latency", "p95", "lt", 100.0)]),
                ("relaxed", [("latency", "p95", "le", 200.0)]),
            ],
            globals_=[("request_error_rate", "avg", "le", 1.0)],
        ),
        lambda value: {"latency": 25.0 * value, "request_error_rate": 0.0},
        [1, 2, 4, 3, 8, 16, 12, 10, 9],
        [
            ("preferred", 3, 4, "multi_tier_precision_reached", 4),
            ("relaxed", 8, 9, "multi_tier_precision_reached", 9),
        ],
        [],
        id="mixed-operators-no-ordering",
    ),
    pytest.param(
        # Ordered tiers (same key, same operator, stricter threshold): the
        # detector infers the pair, and the allocator bisects each bracket.
        dict(
            lo=1,
            hi=64,
            tiers=[
                ("strict", [("latency", "p95", "lt", 100.0)]),
                ("lenient", [("latency", "p95", "lt", 200.0)]),
            ],
        ),
        lambda value: {"latency": 25.0 * value},
        [1, 2, 4, 3, 8, 6, 7],
        [
            ("strict", 3, 4, "multi_tier_precision_reached", 4),
            ("lenient", 7, 8, "multi_tier_precision_reached", 7),
        ],
        [("strict", "lenient")],
        id="ordered-bisection",
    ),
    pytest.param(
        # The observed latency steps up by 500 ms above concurrency 8, so the
        # ramp breaches at 16 and both tiers bisect the same bracket from 8..16.
        dict(
            lo=1,
            hi=64,
            tiers=[
                ("strict", [("latency", "p95", "lt", 100.0)]),
                ("lenient", [("latency", "p95", "lt", 200.0)]),
            ],
        ),
        lambda value: {"latency": 12.0 * value if value <= 8 else 12.0 * value + 500.0},
        [1, 2, 4, 8, 16, 12, 10, 9],
        [
            ("strict", 8, 9, "multi_tier_precision_reached", 8),
            ("lenient", 8, 9, "multi_tier_precision_reached", 8),
        ],
        [("strict", "lenient")],
        id="late-breach-bisection",
    ),
    pytest.param(
        # Nothing ever breaches: the ramp caps at `hi` and both tiers latch
        # `no_failure_in_range`.
        dict(
            lo=1,
            hi=8,
            tiers=[
                ("strict", [("latency", "p95", "lt", 100.0)]),
                ("lenient", [("latency", "p95", "lt", 200.0)]),
            ],
        ),
        lambda value: {"latency": 1.0},
        [1, 2, 4, 8],
        [
            ("strict", 8, None, "no_failure_in_range", 4),
            ("lenient", 8, None, "no_failure_in_range", 4),
        ],
        [("strict", "lenient")],
        id="all-feasible",
    ),
    pytest.param(
        # Every tier fails at the lower bound: the bracket terminates with
        # `no_pass_in_range` after one probe.
        dict(
            lo=1,
            hi=16,
            tiers=[
                ("strict", [("latency", "p95", "lt", 100.0)]),
                ("lenient", [("latency", "p95", "lt", 200.0)]),
            ],
        ),
        lambda value: {"latency": 1e6},
        [1],
        [
            ("strict", None, 1, "no_pass_in_range", 1),
            ("lenient", None, 1, "no_pass_in_range", 1),
        ],
        [("strict", "lenient")],
        id="no-pass-in-range",
    ),
    pytest.param(
        # Tiers on different metrics share no (metric, stat) key, so no
        # ordering pair is inferred even though both use `lt`.
        dict(
            lo=1,
            hi=32,
            tiers=[
                ("strict", [("latency", "p95", "lt", 100.0)]),
                ("lenient", [("errors", "avg", "lt", 200.0)]),
            ],
        ),
        lambda value: {"latency": 25.0 * value, "errors": 100.0 * value},
        [1, 2, 4, 3],
        [
            ("strict", 3, 4, "multi_tier_precision_reached", 4),
            ("lenient", 1, 2, "multi_tier_precision_reached", 2),
        ],
        [],
        id="different-metrics-no-ordering",
    ),
    pytest.param(
        # `gt` tiers on a decreasing metric: the higher threshold is the stricter
        # tier, so the detector infers the pair (and reports it), and the
        # allocator bisects each bracket down to the 5% precision bound.
        dict(
            lo=1,
            hi=128,
            tiers=[
                ("lower", [("throughput", "avg", "gt", 100.0)]),
                ("higher", [("throughput", "avg", "gt", 200.0)]),
            ],
        ),
        lambda value: {"throughput": 1000.0 - 10.0 * value},
        [1, 2, 4, 8, 16, 32, 64, 128, 96, 80, 88, 72, 92, 76, 78],
        [
            ("lower", 88, 92, "multi_tier_precision_reached", 13),
            ("higher", 78, 80, "multi_tier_precision_reached", 15),
        ],
        # `higher` (gt 200) is strictly harder than `lower` (gt 100).
        [("higher", "lower")],
        id="ordered-gt-detection",
    ),
]


@pytest.mark.parametrize(
    (
        "request_kwargs",
        "series",
        "expected_probes",
        "expected_brackets",
        "expected_pairs",
    ),
    _MULTI_TIER_PYTHON_AIPERF_CASES,
)
def test_multi_tier_matches_python_aiperf_probe_sequence_and_boundaries(
    request_kwargs: dict[str, object],
    series: object,
    expected_probes: list[int],
    expected_brackets: list[tuple[str, int | None, int | None, str | None, int]],
    expected_pairs: list[tuple[str, str]],
) -> None:
    """The state machine emits Python AIPerf's probes and tier brackets."""
    shim, probes, reason = _drive_multi_tier(
        _multi_tier_case_request(**request_kwargs), series
    )
    assert probes == expected_probes
    assert reason == "multi_tier_all_converged"
    assert _bracket_summary(shim) == expected_brackets
    assert _ordered_pairs(shim) == expected_pairs


def test_multi_tier_replay_reproduces_python_aiperf_next_probe() -> None:
    """A restored history resumes the same phase and next probe.

    Recovery replays terminal outcomes only. Every multi-tier transition reads
    the recorded proposal, so the restored policy holds the same tell-path
    brackets, phase and next probe as the live one. This fixture converges every
    bracket on the tell path, so the ask-side latches are already settled; the
    outcome-exclusion test covers the case where they are not.
    """
    from aiperf.planner_shim import PlannerShim

    request = _multi_tier_case_request(
        lo=1,
        hi=64,
        tiers=[
            ("strict", [("latency", "p95", "lt", 100.0)]),
            ("lenient", [("latency", "p95", "lt", 200.0)]),
        ],
    )

    def series(value: int) -> dict[str, float]:
        return {"latency": 25.0 * value}

    live, probes, _reason = _drive_multi_tier(request, series)
    assert probes == [1, 2, 4, 3, 8, 6, 7]

    restored = PlannerShim()
    restored.handle(request)
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, value in enumerate(probes):
        restored.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {_MULTI_TIER_PATH: value},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": _multi_tier_violations(request, series(value)),
            }
        )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    assert _bracket_summary(restored) == _bracket_summary(live)
    complete = _ask(restored, "ask-after-restore", "trial-next")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "multi_tier_all_converged"


def test_multi_tier_replay_mid_search_asks_the_same_next_probe() -> None:
    """A partially replayed history resumes at the live run's next probe."""
    from aiperf.planner_shim import PlannerShim

    request = _multi_tier_case_request(
        lo=1,
        hi=64,
        tiers=[
            ("strict", [("latency", "p95", "lt", 100.0)]),
            ("lenient", [("latency", "p95", "lt", 200.0)]),
        ],
    )

    def series(value: int) -> dict[str, float]:
        return {"latency": 25.0 * value}

    live, probes, _reason = _drive_multi_tier(request, series)
    # Replay everything but the last probe, then ask again.
    restored = PlannerShim()
    restored.handle(request)
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, value in enumerate(probes[:-1]):
        restored.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {_MULTI_TIER_PATH: value},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": _multi_tier_violations(request, series(value)),
            }
        )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    assert _ask(restored, "ask-after-restore", "trial-next")["parameters"] == {
        _MULTI_TIER_PATH: probes[-1]
    }


def test_multi_tier_excludes_outcome_constraints_from_the_bracket() -> None:
    """Outcome constraints are a BO-scoring gate, not an SLA tier filter.

    Python AIPerf composes each tier's verdict from `tier.filters` plus the sweep's
    shared `sla_filters`; an `outcome:` constraint that fails must not move the
    bracket or appear as a tier's binding constraint.
    """
    shim, probes, reason = _drive_multi_tier(
        _outcome_exclusion_request(), _outcome_exclusion_series
    )
    assert probes == [1, 2, 4, 3]
    assert reason == "multi_tier_all_converged"
    assert _bracket_summary(shim) == [
        ("strict", 3, 4, "multi_tier_precision_reached", 4),
        ("lenient", 4, None, "no_failure_in_range", 4),
    ]


def test_multi_tier_refuses_an_unrecognized_tierless_constraint() -> None:
    """A tier-less key that is neither a shared SLA filter nor an outcome gate.

    The native history mirror composes a tier from `sla:` filters only, so a
    third tier-less kind would move the shim's bracket while the recorded
    `feasible` flag ignored it. Fail closed at init instead of diverging.
    """
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _multi_tier_case_request(
        lo=1,
        hi=4,
        tiers=[
            ("strict", [("latency", "p95", "lt", 100.0)]),
            ("lenient", [("latency", "p95", "lt", 200.0)]),
        ],
    )
    request["observation_schema"]["constraints"].append(  # type: ignore[index]
        {
            "key": "budget:requests",
            "metric": "request_count",
            "stat": "avg",
            "operator": "le",
            "threshold": 1.0,
            "tier": None,
        }
    )
    with pytest.raises(PlannerProtocolError) as caught:
        PlannerShim().handle(request)
    assert caught.value.code == "invalid_request"
    assert "budget:requests" in caught.value.message


def _outcome_exclusion_request() -> dict[str, object]:
    request = _multi_tier_case_request(
        lo=1,
        hi=4,
        tiers=[
            ("strict", [("latency", "p95", "lt", 100.0)]),
            ("lenient", [("latency", "p95", "lt", 200.0)]),
        ],
        globals_=[("request_error_rate", "avg", "le", 1.0)],
    )
    request["observation_schema"]["constraints"].append(  # type: ignore[index]
        {
            "key": "outcome:request_error_rate:le:0.01",
            "metric": "request_error_rate",
            "stat": "avg",
            "operator": "le",
            "threshold": 0.01,
            "tier": None,
        }
    )
    return request


def _outcome_exclusion_series(value: int) -> dict[str, float]:
    # The outcome constraint breaches at every probe (0.5 > 0.01) while the
    # shared SLA filter passes (0.5 <= 1.0).
    return {"latency": 25.0 * value, "request_error_rate": 0.5}


def test_multi_tier_replay_reproduces_an_ask_side_latch_terminal_response() -> None:
    """A replay that ends on an ask-side latch answers exactly as the live run.

    The lenient tier's `no_failure_in_range` latch happens inside the terminal
    `ask`, not on a tell, so a freshly restored policy holds the replayed
    brackets but not that latch until its own first ask. The observable
    contract is the response, and it must be identical.
    """
    from aiperf.planner_shim import PlannerShim

    request = _outcome_exclusion_request()
    live, probes, reason = _drive_multi_tier(request, _outcome_exclusion_series)
    assert probes == [1, 2, 4, 3]
    assert reason == "multi_tier_all_converged"

    restored = PlannerShim()
    restored.handle(request)
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, value in enumerate(probes):
        restored.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {_MULTI_TIER_PATH: value},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": _multi_tier_violations(
                    request, _outcome_exclusion_series(value)
                ),
            }
        )
    restored.handle(
        {
            "protocol_version": 2,
            "op": "restore_complete",
            "request_id": "restore-complete",
            "session_id": "session-1",
        }
    )
    replayed = _ask(restored, "ask-after-restore", "trial-next")
    assert replayed["op"] == "search_complete"
    assert replayed["reason"] == reason
    assert _bracket_summary(restored) == _bracket_summary(live)


def test_multi_tier_treats_a_failed_first_probe_as_infeasible_everywhere() -> None:
    """A failed/pruned observation is infeasible for every tier.

    Python AIPerf's `iteration_feasibility` treats an all-failed iteration as
    infeasible, so a single infrastructure failure on the ramp's first probe
    terminates the search as `no_pass_in_range` rather than being ignored.
    """
    from aiperf.planner_shim import PlannerShim

    request = _multi_tier_case_request(
        lo=1,
        hi=16,
        tiers=[
            ("strict", [("latency", "p95", "lt", 100.0)]),
            ("lenient", [("latency", "p95", "lt", 200.0)]),
        ],
    )
    shim = PlannerShim()
    shim.handle(request)
    assert _ask(shim, "ask-1", "trial-1")["parameters"] == {_MULTI_TIER_PATH: 1}
    shim.handle(
        {
            "protocol_version": 2,
            "op": "tell",
            "request_id": "tell-1",
            "session_id": "session-1",
            "trial_id": "trial-1",
            "state": "failed",
            "objectives": None,
            "constraint_violations": None,
        }
    )
    complete = _ask(shim, "ask-2", "trial-2")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == "multi_tier_all_converged"
    assert _bracket_summary(shim) == [
        ("strict", None, 1, "no_pass_in_range", 1),
        ("lenient", None, 1, "no_pass_in_range", 1),
    ]


# ---------------------------------------------------------------------------
# Smooth-isotonic SLA-search phase machine (Python AIPerf parity).
#
# The expected probe sequences below were produced by Python AIPerf's own
# `SmoothIsotonicSLAPlanner` phase machine
# (`ai-dynamo/aiperf@ea6756d17143497478de1490844f06a883451f1d`, identical to
# `62510dc2b` for `src/aiperf/orchestrator/search_planner/`): the exponential
# bracket, the three internal fit probes, the refit queue, the PAVA-residual
# cliff guard and the bracket-precision termination.
# ---------------------------------------------------------------------------


def _smooth_isotonic_request(
    *, lo: int = 1, hi: int = 64, threshold: float = 200.0, replicates: int = 0
) -> dict[str, object]:
    request = _init_request()
    request["planner"] = "smooth_isotonic"
    request["planner_config"] = {
        "target": 0.0,
        "replicates": replicates,
        "precision": "normal",
        "warmup_seconds": None,
    }
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "int",
            "lo": lo,
            "hi": hi,
            "log": False,
        }
    ]
    request["observation_schema"]["constraints"] = [  # type: ignore[index]
        {
            "key": "ttft_p95_ms",
            "metric": "time_to_first_token",
            "stat": "p95",
            "operator": "lt",
            "threshold": threshold,
            "tier": None,
        }
    ]
    return request


def _drive_smooth_isotonic(
    margin: object,
    *,
    lo: int = 1,
    hi: int = 64,
    max_iterations: int = 30,
    replicates: int = 0,
) -> tuple[list[int], str, str | None]:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(lo=lo, hi=hi, replicates=replicates))
    probes: list[int] = []
    for index in range(max_iterations):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            return probes, str(response["reason"]), shim._scipy_policy.boundary_type  # type: ignore[attr-defined]
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        probes.append(value)
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": margin(value)})  # type: ignore[operator]
    return probes, "max_iterations", shim._scipy_policy.boundary_type  # type: ignore[attr-defined]


def _restored_smooth_isotonic_shim(
    outcomes: list[tuple[int, float]], *, complete: bool = True, replicates: int = 0
) -> object:
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=replicates))
    shim.handle(
        {
            "protocol_version": 2,
            "op": "restore_begin",
            "request_id": "restore-begin",
            "session_id": "session-1",
        }
    )
    for index, (concurrency, violation) in enumerate(outcomes):
        shim.handle(
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": f"restore-{index}",
                "session_id": "session-1",
                "trial_id": f"trial-{index}",
                "state": "complete",
                "parameters": {"phases.profiling.concurrency": concurrency},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": {"ttft_p95_ms": violation},
            }
        )
    if complete:
        shim.handle(
            {
                "protocol_version": 2,
                "op": "restore_complete",
                "request_id": "restore-complete",
                "session_id": "session-1",
            }
        )
    return shim


def test_smooth_isotonic_restore_mid_fit_replays_the_same_next_probe() -> None:
    """Recovery must consume the probe queue exactly as the live asks did.

    The live run's first six probes are the bracket plus the first internal fit
    probe. A restored policy that replays only the outcomes would still hold
    that consumed probe at the head of its queue and re-ask it; the replayed
    policy must instead resume at the second internal probe.
    """

    def margin(x: int) -> float:
        return 10.0 + 12.0 * x - 200.0

    live_probes, _, _ = _drive_smooth_isotonic(margin)
    assert live_probes[:7] == [1, 2, 4, 8, 16, 10, 12]
    restored = _restored_smooth_isotonic_shim(
        [(value, margin(value)) for value in live_probes[:6]]
    )
    assert _ask(restored, "ask-after-restore", "trial-next")["parameters"] == {
        "phases.profiling.concurrency": 12
    }


def test_smooth_isotonic_restore_of_a_converged_history_relatches_the_reason() -> None:
    """A fully replayed converged search must answer `search_complete` again."""

    def margin(x: int) -> float:
        return 10.0 + 12.0 * x - 200.0

    live_probes, live_reason, _ = _drive_smooth_isotonic(margin)
    restored = _restored_smooth_isotonic_shim(
        [(value, margin(value)) for value in live_probes]
    )
    complete = _ask(restored, "ask-after-restore", "trial-next")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == live_reason


def test_smooth_isotonic_restore_rejects_a_proposal_that_disagrees_with_the_queue() -> (
    None
):
    """A journal that skips a queued probe is a hard failure, not a new search."""
    from aiperf.planner_shim import PlannerProtocolError

    shim = _restored_smooth_isotonic_shim(
        [(1, -178.0), (2, -166.0), (4, -142.0), (8, -94.0), (16, 2.0)],
        complete=False,
    )
    with pytest.raises(PlannerProtocolError, match="seeded planner replay"):
        shim.handle(  # type: ignore[attr-defined]
            {
                "protocol_version": 2,
                "op": "restore_trial",
                "request_id": "restore-extra",
                "session_id": "session-1",
                "trial_id": "trial-extra",
                "state": "complete",
                "parameters": {"phases.profiling.concurrency": 13},
                "objectives": {"throughput:avg": 42.0},
                "constraint_violations": {"ttft_p95_ms": -60.0},
            }
        )


def test_smooth_isotonic_restore_rejects_a_bracket_proposal_that_skips_a_step() -> None:
    """A bracket journal that diverges from the policy is a hard failure.

    The bracket phase re-proposes the latched value without queuing, so the
    expected proposal comes from ``_smooth_next_value`` rather than the queue.
    A journal that jumps 2 -> 3 where the policy planned 2 -> 4 must not replay
    silently: that would resume a different search than the one recorded.
    """
    from aiperf.planner_shim import PlannerProtocolError

    with pytest.raises(PlannerProtocolError, match="seeded planner replay"):
        _restored_smooth_isotonic_shim(
            [(1, -178.0), (2, -166.0), (3, -164.0)],
            complete=False,
        )


def test_smooth_isotonic_probe_sequence_matches_python_aiperf_linear_series() -> None:
    probes, reason, boundary_type = _drive_smooth_isotonic(
        lambda x: 10.0 + 12.0 * x - 200.0
    )
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15]
    assert reason == "smooth_isotonic_precision_reached"
    assert boundary_type == "smooth"


def test_smooth_isotonic_search_complete_carries_the_latched_boundary() -> None:
    """The terminal response projects the planner-latched boundary facts.

    The native exporter can only receive `boundary_type` / `binding_constraint`
    through the protocol, so the helper must put them on `search_complete`;
    otherwise `search_history.json` cannot carry Python AIPerf's extras.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request())
    complete: dict[str, object] | None = None
    for index in range(30):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            complete = response
            break
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            {"ttft_p95_ms": 10.0 + 12.0 * value - 200.0},
        )
    assert complete is not None
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    assert complete["boundary_type"] == "smooth"
    assert complete["binding_constraint"] == "ttft_p95_ms"


def test_non_smooth_search_complete_omits_the_boundary_extras() -> None:
    """Only the smooth-isotonic policy latches a single-boundary summary."""
    from aiperf.planner_shim import PlannerShim

    # A monotonic request reuses the same single-constraint shape.
    request = _smooth_isotonic_request()
    request["planner"] = "monotonic_boundary"
    request["planner_config"] = {"threshold": 0.0, "stability_trials": 1}
    shim = PlannerShim()
    shim.handle(request)
    complete: dict[str, object] | None = None
    for index in range(30):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            complete = response
            break
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": 5.0})
    assert complete is not None
    assert "boundary_type" not in complete
    assert "binding_constraint" not in complete


def test_smooth_isotonic_probe_sequence_matches_python_aiperf_stepped_series() -> None:
    def margin(x: int) -> float:
        if x <= 4:
            return -150.0
        if x <= 8:
            return -40.0
        if x <= 16:
            return 30.0
        return 120.0

    probes, reason, boundary_type = _drive_smooth_isotonic(margin)
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 9]
    assert reason == "smooth_isotonic_precision_reached"
    assert boundary_type == "smooth"


def test_smooth_isotonic_refit_series_matches_python_aiperf() -> None:
    """A PAVA collapse (two distinct values) queues Python AIPerf's refit probes.

    The bracket closes on a two-valued series, so the fit has fewer than three
    distinct PAVA values and the planner re-probes inside the bracket before it
    accepts a candidate.
    """

    def margin(x: int) -> float:
        return -150.0 if x <= 8 else 10.0

    probes, reason, boundary_type = _drive_smooth_isotonic(margin)
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 9, 9]
    assert reason == "smooth_isotonic_precision_reached"
    assert boundary_type == "smooth"


def test_smooth_isotonic_cliff_guard_switches_to_bracket_bisection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tripped cliff guard bisects the bracket and reports a cliff boundary.

    The detector itself is unit-tested below; this pins the phase transition it
    drives, with the guard forced on so Python AIPerf and the policy take the same
    branch on the same series.
    """
    from aiperf.planner_shim import _ScipyPolicy

    monkeypatch.setattr(_ScipyPolicy, "_smooth_check_cliff", lambda self: True)
    probes, reason, boundary_type = _drive_smooth_isotonic(
        lambda x: 10.0 + 12.0 * x - 200.0
    )
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15]
    assert reason == "smooth_isotonic_cliff_precision_reached"
    assert boundary_type == "cliff"


def test_smooth_isotonic_replicate_sequence_and_fallback_match_python_aiperf() -> None:
    """Three fixed replicates extend Python AIPerf's linear probe series at x=15.

    Scope is the probe sequence and the terminal reason. The CI assertion below
    is deliberately the degenerate case: every replicate repeats the same
    margin, so the sample has no variance, BCa is undefined, and the point
    interval collapses to ``lo == hi``. It therefore pins the no-bracket
    fallback decision only, not interval agreement — Python AIPerf records
    ``boundary_ci: null`` here rather than a point interval, and it seeds
    ``boundary_ci`` differently (see the finite-interval test below).
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=3))
    probes: list[int] = []
    complete: dict[str, object] | None = None
    for index in range(30):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            complete = response
            break
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        probes.append(value)
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            {"ttft_p95_ms": 10.0 + 12.0 * value - 200.0},
        )
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15, 15, 15]
    assert complete is not None
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    assert complete["boundary_ci"] == {"lo": -10.0, "hi": -10.0}


def test_smooth_isotonic_replicate_recovery_replays_the_seeded_ci() -> None:
    def margin(x: int) -> float:
        return 10.0 + 12.0 * x - 200.0

    probes, reason, _ = _drive_smooth_isotonic(margin, replicates=3)
    restored = _restored_smooth_isotonic_shim(
        [(value, margin(value)) for value in probes], replicates=3
    )
    complete = _ask(restored, "ask-after-restore", "trial-next")
    assert complete["op"] == "search_complete"
    assert complete["reason"] == reason
    assert complete["boundary_ci"] == {"lo": -10.0, "hi": -10.0}


def test_smooth_isotonic_degenerate_replicates_emit_a_finite_point_ci() -> None:
    """SciPy's BCa bootstrap returns NaN on a zero-variance sample.

    A deterministic mock repeats the same margin at the candidate, so every
    replicate sample is identical. Python AIPerf does not publish NaN here:
    `search_history.py` scrubs non-finite values to `null` before `orjson.dumps`,
    so both sides emit valid JSON and that is not the divergence. The difference
    is the value — Python AIPerf records `boundary_ci: null`, while the shim emits
    the finite point interval at the sample mean and keeps Python AIPerf's
    no-bracket decision, so the terminal reason is unchanged.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=3))
    complete: dict[str, object] | None = None
    for index in range(30):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            complete = response
            break
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        # Feasible below the boundary, infeasible above it; every replicate at
        # the candidate repeats the same margin, so its sample has no variance.
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            {"ttft_p95_ms": 10.0 + 12.0 * value - 200.0},
        )
    assert complete is not None
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    assert complete["boundary_ci"] == {"lo": -10.0, "hi": -10.0}
    policy = shim._scipy_policy  # type: ignore[attr-defined]
    assert math.isfinite(policy.boundary_ci_low)
    assert math.isfinite(policy.boundary_ci_high)


def _drive_varied_replicates(
    offsets: list[float],
) -> tuple[dict[str, object], object, list[int]]:
    """Drive the replicate phase with a per-probe margin offset.

    Every repeat at a value gets the next offset, so the candidate's replicate
    sample has variance instead of collapsing to the degenerate point interval
    the other CI tests exercise. Returns the terminal response, the shim, and
    the probe sequence.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=len(offsets)))
    seen: dict[int, int] = {}
    probes: list[int] = []
    for index in range(40):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            return response, shim, probes
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        probes.append(value)
        count = seen.get(value, 0)
        seen[value] = count + 1
        base = 10.0 + 12.0 * value - 200.0
        _tell(
            shim,
            f"tell-{index}",
            f"trial-{index}",
            {"ttft_p95_ms": base + offsets[count % len(offsets)]},
        )
    raise AssertionError("the planner did not terminate within 40 probes")


def _max_replicate_margins(shim: object) -> int:
    """The widest replicate sample any candidate reached, as an observable."""
    probes = shim._scipy_policy._smooth_raw_probes  # type: ignore[attr-defined]
    return max((len(samples) for samples in probes.values()), default=0)


def test_smooth_isotonic_nondegenerate_replicates_emit_a_finite_interval() -> None:
    """The branch the point-interval tests could not reach.

    Every earlier CI case repeated one margin, so BCa was undefined and only the
    fallback ran. Offsetting the replicate margins gives the sample variance, so
    SciPy returns a real interval. The exact pair is pinned because the bootstrap
    is seeded from the request seed: that makes it a determinism assertion, and
    `lo != hi` is what distinguishes a real interval from the point fallback,
    which emits the sample mean at both ends.
    """
    complete, shim, probes = _drive_varied_replicates([5.0, 5.4, 5.2])
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    ci = complete["boundary_ci"]
    assert isinstance(ci, dict), f"expected a finite interval: {complete}"
    # Pinned to this shim's seeded result, not to Python AIPerf's: its
    # bootstrap is unseeded. A SciPy upgrade can move these bounds, and that is
    # a real maintenance cost accepted for the determinism this buys.
    assert ci == {"lo": -5.0, "hi": -4.6}, f"seeded interval moved: {ci}"
    assert math.isfinite(ci["lo"]) and math.isfinite(ci["hi"])
    assert _max_replicate_margins(shim) == 3, "three replicates, no refit"
    # The probe sequence pins the post-fit transition, which the interval alone
    # does not: a refit arm that moved to the wrong phase would ask extra points
    # while leaving the interval, the reason and the margin count unchanged.
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15, 15, 15], f"probes: {probes}"


def test_smooth_isotonic_bracketing_ci_terminates_on_a_tightened_bracket() -> None:
    """A latched pair can outlive the refit it triggered.

    The replicate margins straddle the boundary at adjacent integer points, so
    the bracket tightens to gap == 1. The refit helper then queues nothing (gap
    is already tight) and a later fit step terminates on precision, leaving the
    latched pair in place. A bracketing CI is therefore not exclusive to
    `--search-max-iterations`.

    The offsets are chosen so the sample mean is *not* zero: the degenerate
    fallback emits the mean at both ends, so a point interval cannot satisfy
    both `lo <= 0 <= hi` and `lo != hi` here. That is the difference from a
    mean-zero sample, where the fallback would bracket zero and pass by accident.
    """
    complete, shim, probes = _drive_varied_replicates([9.5, 10.5, 10.2])
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    ci = complete["boundary_ci"]
    assert isinstance(ci, dict), f"expected a latched interval: {complete}"
    assert ci["lo"] <= 0.0 <= ci["hi"], f"expected a bracketing interval: {ci}"
    # `lo != hi` excludes every point interval unconditionally, so this cannot
    # pass on the degenerate fallback whatever the sample mean happens to be.
    assert ci["lo"] != ci["hi"], f"a point interval is not a BCa interval: {ci}"
    assert _max_replicate_margins(shim) == 4, "the refit decision asked a fourth time"
    # The fourth ask comes from the fit phase re-proposing the latched
    # candidate, not from a queued refit probe, so the sequence is what
    # distinguishes the two: a wrong post-refit phase asks extra points above
    # the bracket while leaving interval, reason and margin count identical.
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15, 15, 15, 15], f"probes: {probes}"


def test_smooth_isotonic_single_replicate_finalizes_without_a_ci() -> None:
    """Fewer than two replicate margins terminates before a CI exists.

    This is the other way a run can end without a freshly computed interval, and
    it leaves `boundary_ci` absent rather than stale.
    """
    complete, shim, probes = _drive_varied_replicates([5.0])
    assert complete["reason"] == "smooth_isotonic_precision_reached"
    assert "boundary_ci" not in complete, f"no interval was computed: {complete}"
    assert _max_replicate_margins(shim) == 1
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14, 15], f"probes: {probes}"


def test_smooth_isotonic_nondegenerate_replay_reproduces_the_seeded_interval() -> None:
    """Ordered replay reproduces a real BCa interval, not only the fallback.

    The existing recovery test drives identical margins, so SciPy returns NaN
    and the point-interval fallback does all the work; it cannot show that a
    seeded bootstrap survives replay. This drives a non-degenerate sample, then
    restores the same outcomes and asserts the restored shim emits the same
    seeded pair and terminal reason as live execution.
    """
    from aiperf.planner_shim import PlannerShim

    # Six replicates, not three: on a three-point sample the BCa percentiles
    # land on data values, so the interval is identical whether the bootstrap is
    # seeded or not, so the test could not distinguish them. With six the
    # interval does depend on the resampling RNG: a seeded run reproduces it and
    # an unseeded one does not. Against an unseeded bootstrap this fails on most
    # runs rather than every run, because the mutant occasionally resamples onto
    # the same percentiles; it is never flaky on the real code, which pins one
    # seeded value.
    offsets = [5.0, 5.4, 5.2, 5.6, 5.1, 5.3]
    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=len(offsets)))
    seen: dict[int, int] = {}
    outcomes: list[tuple[int, float]] = []
    complete: dict[str, object] | None = None
    for index in range(40):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        if response["op"] == "search_complete":
            complete = response
            break
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        count = seen.get(value, 0)
        seen[value] = count + 1
        margin = 10.0 + 12.0 * value - 200.0 + offsets[count % len(offsets)]
        outcomes.append((value, margin))
        _tell(shim, f"tell-{index}", f"trial-{index}", {"ttft_p95_ms": margin})
    assert complete is not None
    assert complete["boundary_ci"] == {
        "lo": -4.866666666666666,
        "hi": -4.533333333333334,
    }

    restored = _restored_smooth_isotonic_shim(outcomes, replicates=len(offsets))
    replayed = _ask(restored, "ask-after-restore", "trial-next")
    assert replayed["op"] == "search_complete"
    assert replayed["reason"] == complete["reason"]
    assert replayed["boundary_ci"] == complete["boundary_ci"], (
        f"replay moved the seeded interval: {replayed['boundary_ci']}"
    )


def test_smooth_isotonic_nonfinite_boundary_ci_is_not_published() -> None:
    """A non-finite pair never reaches the artifact.

    Intake validation rejects a non-finite margin, so no protocol-reachable run
    produces one today. A direct caller can, and the emission guard is what keeps
    that from becoming a `boundary_ci` object with null ends: serde_json and
    orjson both render non-finite floats as null, so publishing the pair would
    silently change its shape.
    """
    from aiperf.planner_shim import PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=3))
    policy = shim._scipy_policy  # type: ignore[attr-defined]

    policy.boundary_ci_low = float("nan")
    policy.boundary_ci_high = float("nan")
    assert "boundary_ci" not in policy.boundary_fields()

    policy.boundary_ci_low = float("inf")
    policy.boundary_ci_high = 1.0
    assert "boundary_ci" not in policy.boundary_fields()

    policy.boundary_ci_low = -1.0
    policy.boundary_ci_high = 1.0
    assert policy.boundary_fields()["boundary_ci"] == {"lo": -1.0, "hi": 1.0}


def test_smooth_isotonic_out_of_range_margin_is_refused() -> None:
    """A value that overflows a double is refused at intake, not carried.

    `1e400` parses to infinity, so the finite-number guard is what stops it from
    becoming a margin that later reaches the bootstrap.
    """
    import json as _json

    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request(replicates=3))
    _ask(shim, "ask-0", "trial-0")
    overflowed = _json.loads("1e400")
    assert overflowed == float("inf"), "the literal must parse to infinity"
    with pytest.raises(PlannerProtocolError, match="finite number"):
        _tell(shim, "tell-0", "trial-0", {"ttft_p95_ms": overflowed})


def test_smooth_isotonic_no_pass_in_range_matches_python_aiperf() -> None:
    probes, reason, boundary_type = _drive_smooth_isotonic(lambda _x: 300.0)
    assert probes == [1]
    assert reason == "smooth_isotonic_no_pass_in_range"
    # Python AIPerf latches this reason from the bracket directly, so no
    # boundary type is reported.
    assert boundary_type is None


def test_smooth_isotonic_no_failure_in_range_matches_python_aiperf() -> None:
    probes, reason, boundary_type = _drive_smooth_isotonic(lambda _x: -199.0)
    assert probes == [1, 2, 4, 8, 16, 32, 64]
    assert reason == "smooth_isotonic_no_failure_in_range"
    assert boundary_type is None


def test_smooth_isotonic_requires_an_integer_dimension() -> None:
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    request = _smooth_isotonic_request()
    request["dimensions"] = [
        {
            "path": "phases.profiling.concurrency",
            "kind": "float",
            "lo": 1.0,
            "hi": 64.0,
            "log": False,
        }
    ]
    with pytest.raises(PlannerProtocolError, match="integer dimension"):
        PlannerShim().handle(request)


def test_smooth_isotonic_planning_failure_is_a_bounded_redacted_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unexpected SciPy failure on the absorb path must not kill the helper.

    The fit runs while a `tell`/`restore_trial` is being absorbed, so an
    unhandled exception would end the process after the durable
    `tell_dispatched` record and replay identically on every resume. It is
    translated into the same fixed-label protocol error the Optuna path uses.
    """
    import aiperf.planner_shim as shim_module
    from aiperf.planner_shim import PlannerProtocolError, PlannerShim

    hostile = type("secret=12345\nFORGED LOG LINE", (ValueError,), {})

    def explode(*_args: object, **_kwargs: object) -> object:
        raise hostile("detail")

    monkeypatch.setattr(shim_module, "_smooth_isotonic_fit", explode)
    shim = PlannerShim()
    shim.handle(_smooth_isotonic_request())
    probes: list[int] = []
    caught: PlannerProtocolError | None = None
    for index in range(30):
        response = _ask(shim, f"ask-{index}", f"trial-{index}")
        assert response["op"] == "suggestion", "the search converged before the fit ran"
        value = int(response["parameters"]["phases.profiling.concurrency"])  # type: ignore[index]
        probes.append(value)
        try:
            _tell(
                shim,
                f"tell-{index}",
                f"trial-{index}",
                {"ttft_p95_ms": 10.0 + 12.0 * value - 200.0},
            )
        except PlannerProtocolError as error:
            caught = error
            break
    # The bracket plus the three internal probes drain before the first fit.
    assert probes == [1, 2, 4, 8, 16, 10, 12, 14]
    assert caught is not None
    assert caught.code == "candidate_generation_failed"
    assert "secret" not in caught.message
    stderr = capsys.readouterr().err
    assert stderr.strip() == (
        "Smooth-isotonic planning failed: ValueError (details redacted)"
    )


def test_smooth_isotonic_cliff_guard_matches_python_aiperf_detector() -> None:
    """The PAVA-residual guard flags a step the smooth fit cannot model."""
    from aiperf.planner_shim import _smooth_detect_cliff

    def flat_curve(_x: float) -> float:
        return 0.0

    # pstdev([50.0, 50.1, 100.0]) = 23.6, so 3*sigma = 70.8 < residual 100.0,
    # and the bracket gap 7 exceeds 0.05 * 64.
    assert _smooth_detect_cliff(
        [(1, 50.0), (2, 50.1), (3, 100.0)],
        flat_curve,
        feasible_max=1,
        infeasible_min=8,
        x_hi=64,
        precision=0.05,
    )
    # A zero local sigma is not enough evidence to call a discontinuity.
    assert not _smooth_detect_cliff(
        [(1, 5.0), (2, 5.0), (3, 5.0)],
        flat_curve,
        feasible_max=1,
        infeasible_min=8,
        x_hi=64,
        precision=0.05,
    )
    # Fewer than three raw points is likewise not enough evidence.
    assert not _smooth_detect_cliff(
        [(1, 5.0), (2, 100.0)],
        flat_curve,
        feasible_max=1,
        infeasible_min=8,
        x_hi=64,
        precision=0.05,
    )
