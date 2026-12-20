# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private ``planner/v2`` policy coprocessor.

This module deliberately imports no AIPerf authoring, execution, artifact, or
Kubernetes code.  It only maps a bounded initialized domain plus terminal
observations to suggestions.  The native parent remains the authority for every
runnable plan, trial, artifact, retry, and durable record.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NoReturn

PROTOCOL_VERSION: Final = 2
MAX_FRAME_BYTES: Final = 1024 * 1024
# Bundled policy modules the shim imports lazily; their sources are part of the
# build identity that guards resumed searches.
_LAZY_POLICY_MODULES: Final = ("aiperf.planner_botorch",)
_SUPPORTED_PLANNERS: Final = {
    "optuna",
    "smooth_isotonic",
    "monotonic_boundary",
    "multi_tier",
}
# Relative bracket width at which the monotonic bisection stops, mirroring
# ``Environment.SEARCH_PLANNER.SLA_PRECISION_DEFAULT`` (0.05) at the pinned
# oracle revision. The closed monotonic policy map carries no precision knob,
# so the oracle default is fixed here rather than read from the environment of
# a helper that deliberately imports no AIPerf code.
_MONOTONIC_PRECISION_DEFAULT: Final = 0.05
# Stable convergence reasons of ``MonotonicSLASearchPlanner``; they are the
# oracle's ``search_history.json`` ``convergence_reason`` vocabulary.
_MONOTONIC_PRECISION_REACHED: Final = "monotonic_precision_reached"
_MONOTONIC_NO_FAILURE: Final = "monotonic_no_failure_in_range"
_MONOTONIC_NO_PASS: Final = "monotonic_no_pass_in_range"


class PlannerProtocolError(ValueError):
    """One closed-protocol error safe to return to the native parent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _reject_constant(value: str) -> NoReturn:
    raise PlannerProtocolError("invalid_json", f"non-finite JSON number {value!r}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PlannerProtocolError("invalid_json", f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _decode_frame(frame: bytes) -> dict[str, Any]:
    if len(frame) > MAX_FRAME_BYTES:
        raise PlannerProtocolError(
            "frame_too_large", "planner frame exceeds 1048576 bytes"
        )
    try:
        value = json.loads(
            frame.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except UnicodeDecodeError as error:
        raise PlannerProtocolError(
            "invalid_json", "planner frame is not UTF-8"
        ) from error
    except json.JSONDecodeError as error:
        raise PlannerProtocolError(
            "invalid_json", "planner frame is not valid JSON"
        ) from error
    if not isinstance(value, dict):
        raise PlannerProtocolError(
            "invalid_json", "planner frame must be one JSON object"
        )
    return value


def _expect_exact(value: dict[str, Any], expected: set[str]) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing {sorted(missing)!r}")
        if extra:
            details.append(f"unknown {sorted(extra)!r}")
        raise PlannerProtocolError("invalid_request", "; ".join(details))


def _expect_required_and_allowed(
    value: dict[str, Any], required: set[str], allowed: set[str]
) -> None:
    """Reject missing required or unknown optional policy keys."""
    missing = required - set(value)
    extra = set(value) - allowed
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing {sorted(missing)!r}")
        if extra:
            details.append(f"unknown {sorted(extra)!r}")
        raise PlannerProtocolError("invalid_request", "; ".join(details))


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 4096:
        raise PlannerProtocolError(
            "invalid_request", f"{name} must be a non-empty bounded string"
        )
    return value


def _require_finite_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise PlannerProtocolError("invalid_request", f"{name} must be a finite number")
    return float(value)


def _validate_sla_probe_config(config: dict[str, Any]) -> None:
    precision = _require_string(config["precision"], "planner_config.precision")
    if precision not in {"tight", "normal", "coarse"}:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.precision is unsupported"
        )
    warmup = config["warmup_seconds"]
    if (
        warmup is not None
        and _require_finite_number(warmup, "planner_config.warmup_seconds") < 0
    ):
        raise PlannerProtocolError(
            "invalid_request", "planner_config.warmup_seconds must be non-negative"
        )


@dataclass(frozen=True)
class Dimension:
    """One native-owned legal proposal domain."""

    path: str
    kind: str
    lo: float | None = None
    hi: float | None = None
    log: bool = False
    values: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw: Any) -> Dimension:
        if not isinstance(raw, dict):
            raise PlannerProtocolError("invalid_request", "dimension must be an object")
        kind = raw.get("kind")
        if kind in {"int", "float"}:
            _expect_exact(raw, {"path", "kind", "lo", "hi", "log"})
            path = _require_string(raw["path"], "dimension.path")
            lo = _require_finite_number(raw["lo"], "dimension.lo")
            hi = _require_finite_number(raw["hi"], "dimension.hi")
            if lo > hi or (raw["log"] and lo <= 0):
                raise PlannerProtocolError(
                    "invalid_request", "dimension bounds are invalid"
                )
            if kind == "int" and (not lo.is_integer() or not hi.is_integer()):
                raise PlannerProtocolError(
                    "invalid_request", "integer dimensions require integral bounds"
                )
            if not isinstance(raw["log"], bool):
                raise PlannerProtocolError(
                    "invalid_request", "dimension.log must be boolean"
                )
            return cls(path=path, kind=kind, lo=lo, hi=hi, log=raw["log"])
        if kind == "categorical":
            _expect_exact(raw, {"path", "kind", "values"})
            path = _require_string(raw["path"], "dimension.path")
            values = raw["values"]
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(item, str) for item in values)
                or len(set(values)) != len(values)
            ):
                raise PlannerProtocolError(
                    "invalid_request", "categorical values must be unique strings"
                )
            return cls(path=path, kind=kind, values=tuple(values))
        raise PlannerProtocolError("invalid_request", "dimension.kind is unsupported")

    def validate(self, value: Any) -> None:
        if self.kind == "int":
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not self.lo <= value <= self.hi
            ):
                raise PlannerProtocolError(
                    "invalid_request", f"invalid value for {self.path}"
                )
        elif self.kind == "float":
            number = _require_finite_number(value, self.path)
            if not self.lo <= number <= self.hi:
                raise PlannerProtocolError(
                    "invalid_request", f"invalid value for {self.path}"
                )
        elif not isinstance(value, str) or value not in self.values:
            raise PlannerProtocolError(
                "invalid_request", f"invalid value for {self.path}"
            )


#: The oracle's `PLATEAU_MEAN_EPSILON` (`_sla_helpers.py`): a plateau is not
#: declared when the window mean's magnitude is below this floor.
_PLATEAU_MEAN_EPSILON = 1.0e-9


@dataclass(frozen=True)
class _ConvergencePolicy:
    plateau_window: int
    plateau_threshold: float
    improvement_patience: int
    objective_names: tuple[str, ...]
    directions: tuple[str, ...]
    thresholds: tuple[float | None, ...]
    n_initial_points: int

    def completion_reason(
        self, history: list[dict[str, Any]], feasible: list[bool]
    ) -> str | None:
        """The oracle's three-signal order after the iteration budget.

        `feasible[i]` is the native cell verdict of `history[i]` (at least one
        trial satisfied every SLA filter), which only the hypervolume series
        reads.

        `evaluate_three_signal_convergence` checks `improvement_patience`
        before `plateau_cv`, so a history satisfying both reports the patience
        reason. The native loop owns `max_iterations` and never asks past it.
        """
        multi_objective = len(self.objective_names) > 1
        signal = self._hypervolume_series(history, feasible) if multi_objective else []
        patience = (
            self._hypervolume_patience_reason(signal)
            if multi_objective
            else self._scalar_patience_reason(history)
        )
        if patience is not None:
            return patience
        if multi_objective:
            window = signal[-self.plateau_window :]
        else:
            recent = history[-self.plateau_window :]
            window = [
                float(item["objectives"][self.objective_names[0]])
                for item in recent
                if item["state"] == "complete"
            ]
        if len(window) == self.plateau_window:
            mean = sum(window) / len(window)
            # The threshold is a relative coefficient: below the oracle's
            # `PLATEAU_MEAN_EPSILON` the signal cannot be told from noise, so
            # no plateau is declared.
            if abs(mean) >= _PLATEAU_MEAN_EPSILON:
                variance = sum((value - mean) ** 2 for value in window) / (
                    len(window) - 1
                )
                if math.sqrt(variance) / abs(mean) < self.plateau_threshold:
                    return "plateau_cv"
        return None

    def _scalar_patience_reason(self, history: list[dict[str, Any]]) -> str | None:
        best: float | None = None
        stale = 0
        for item in history:
            if item["state"] != "complete":
                stale += 1
                continue
            value = float(item["objectives"][self.objective_names[0]])
            oriented = value if self.directions[0] == "maximize" else -value
            if best is None or oriented > best:
                best = oriented
                stale = 0
            else:
                stale += 1
        if stale >= self.improvement_patience:
            return "improvement_patience"
        return None

    def _hypervolume_series(
        self, history: list[dict[str, Any]], feasible: list[bool]
    ) -> list[float]:
        signs = tuple(
            1.0 if direction == "maximize" else -1.0 for direction in self.directions
        )
        points = [
            tuple(
                signs[index] * float(item["objectives"][name])
                for index, name in enumerate(self.objective_names)
            )
            for item, is_feasible in zip(history, feasible, strict=True)
            if item["state"] == "complete" and is_feasible
        ]
        if not points:
            return [0.0] * len(history)
        reference_values: list[float] = []
        for index, threshold in enumerate(self.thresholds):
            if threshold is not None:
                reference_values.append(signs[index] * threshold)
                continue
            worst = min(point[index] for point in points)
            reference_values.append(worst - 0.05 * max(abs(worst), 1.0e-12))
        reference = tuple(reference_values)
        observed: list[tuple[float, ...]] = []
        series: list[float] = []
        for item, is_feasible in zip(history, feasible, strict=True):
            if item["state"] == "complete" and is_feasible:
                observed.append(
                    tuple(
                        signs[index] * float(item["objectives"][name])
                        for index, name in enumerate(self.objective_names)
                    )
                )
            series.append(_maximization_hypervolume(observed, reference))
        return series

    def _hypervolume_patience_reason(self, signal: list[float]) -> str | None:
        best: float | None = None
        stale = 0
        for index, value in enumerate(signal, start=1):
            if index < self.n_initial_points:
                continue
            if best is None or value > best * (1.0 + 1.0e-6):
                best = value
                stale = 0
            else:
                stale += 1
        if stale >= self.improvement_patience:
            return "improvement_patience"
        return None


def _constraint_satisfied(value: Any, operator: str) -> bool:
    """One normalized violation against its operator, as the oracle's `trial_satisfies`.

    A missing observation is infeasible, and the strict operators (`lt`, `gt`)
    treat a violation of exactly zero as a breach.
    """
    if value is None:
        return False
    return float(value) < 0.0 if operator in {"lt", "gt"} else float(value) <= 0.0


def _any_trial_satisfies(
    trials: list[dict[str, Any]], constraints: list[dict[str, Any]]
) -> bool:
    """The oracle's `iteration_feasibility`: some trial passes every filter.

    An empty filter list is unconditionally feasible. `trials` are the per-trial
    normalized violation maps of one terminal cell; the pooled mean the sampler
    reads is a different statistic and never decides feasibility.
    """
    return any(
        all(
            _constraint_satisfied(trial.get(constraint["key"]), constraint["operator"])
            for constraint in constraints
        )
        for trial in trials
    )


class _PooledObservation(dict):  # type: ignore[type-arg]
    """A pooled constraint map that remembers the per-trial maps behind it.

    Margins, binding constraints and the sampler read it as the plain pooled
    mapping; the SLA verdict reads `trials`.
    """

    def __init__(
        self, pooled: dict[str, Any], trials: list[dict[str, Any]] | None
    ) -> None:
        super().__init__(pooled)
        self.trials = [dict(pooled)] if trials is None else trials


def _maximization_hypervolume(
    points: list[tuple[float, ...]], reference: tuple[float, ...]
) -> float:
    contributing = [
        point
        for point in points
        if all(value >= bound for value, bound in zip(point, reference, strict=True))
    ]
    if not contributing:
        return 0.0
    if len(reference) == 1:
        return max(point[0] for point in contributing) - reference[0]
    coordinates = sorted({reference[-1], *(point[-1] for point in contributing)})
    volume = 0.0
    for lower, upper in zip(coordinates, coordinates[1:], strict=False):
        active = [point[:-1] for point in contributing if point[-1] >= upper]
        volume += (upper - lower) * _maximization_hypervolume(active, reference[:-1])
    return volume


# Multi-tier SLA-search constants, copied from the oracle's `MultiTierPlanner`
# and its ordering/allocator modules
# (`aiperf@ea6756d1:src/aiperf/orchestrator/search_planner/multi_tier_planner.py`,
# `multi_tier_ordering.py`, `multi_tier_allocator.py`). The oracle reads the
# bracket precision from `Environment.SEARCH_PLANNER.SLA_PRECISION_DEFAULT`
# (5%); the native product exposes no such environment binding, so the default
# is inlined here.
_MULTI_TIER_PRECISION_DEFAULT = 0.05
#: The oracle's `_UNMEASURABLE_VIOLATION` (`_optuna_helpers.py`): the finite
#: violation a missing constraint observation contributes, large enough to
#: dominate any plausible signed violation yet safe for a GP/TPE surrogate.
_UNMEASURABLE_VIOLATION = 1.0e6
#: The oracle's `NO_DATA_SENTINEL_LOSS` (`optuna_planner.py`): the objective
#: magnitude told for an iteration with no usable objective and no history.
_NO_DATA_SENTINEL_LOSS = 1.0e6
#: The native parent keys outcome-constraint observations `outcome:...`; they
#: are a BO-scoring gate, not an SLA verdict input.
_OUTCOME_KEY_PREFIX = "outcome:"
_MULTI_TIER_HIGHER_IS_HARDER = frozenset({"gt", "ge"})
_MULTI_TIER_LOWER_IS_HARDER = frozenset({"lt", "le"})


@dataclass(slots=True)
class _TierBracket:
    """Per-tier mutable bracket state (oracle `BracketState`)."""

    label: str
    #: Effective filter keys in the oracle's `tier.filters + global_filters`
    #: order, which is also `first_failing_filter`'s reporting order.
    filters: tuple[str, ...]
    feasible_max: int | None = None
    infeasible_min: int | None = None
    converged: bool = False
    convergence_reason: str | None = None
    binding_constraint: dict[str, Any] | None = None
    probe_count: int = 0
    non_monotonic_warning: bool = False


# Smooth-isotonic SLA-search constants, copied verbatim from the oracle's
# `SmoothIsotonicSLAPlanner` and its phase modules
# (`aiperf@62510dc2b:src/aiperf/orchestrator/search_planner/smooth_isotonic.py`,
# `_smooth_isotonic_phases.py`, `_smooth_isotonic_fit.py`, `_cliff_detect.py`).
# The oracle reads the precision target from
# `Environment.SEARCH_PLANNER.SLA_PRECISION_DEFAULT` (5%); the native product
# exposes no such environment binding, so the default is inlined here.
_SMOOTH_FIT_INTERNAL_PROBES = 3
_SMOOTH_FIT_MIN_DISTINCT = 3
_SMOOTH_MAX_REFIT_CYCLES = 3
_SMOOTH_PRECISION_DEFAULT = 0.05
_SMOOTH_STRICTIFY_EPS_FRAC = 1e-9
_SMOOTH_CLIFF_RESIDUAL_SIGMA_MULTIPLIER = 3.0
_SMOOTH_CLIFF_LOCAL_WINDOW = 3
_SMOOTH_CLIFF_MIN_LOCAL_POINTS = 3


def _smooth_strictify(y_hat: Any) -> Any:
    """Add a strictly increasing range-scaled ramp to PAVA's flat runs.

    PAVA produces piecewise-constant fits, so PCHIP's derivative collapses to
    zero across a flat run and ``solve()`` returns the whole run as a
    degenerate root region. A ``1e-9 * span`` bump per index restores strict
    monotonicity without perturbing the fit beyond floating-point noise.
    """
    import numpy as np

    n = len(y_hat)
    if n == 0:
        return y_hat.copy()
    span = float(y_hat[-1] - y_hat[0])
    eps = (
        _SMOOTH_STRICTIFY_EPS_FRAC * span if span > 0.0 else _SMOOTH_STRICTIFY_EPS_FRAC
    )
    return y_hat + np.arange(n, dtype=float) * eps


def _smooth_isotonic_fit(xs: list[float], ys: list[float]) -> tuple[Any, list[float]]:
    """PAVA-denoise ``ys`` then interpolate the denoised points with PCHIP."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import isotonic_regression

    result = isotonic_regression(np.asarray(ys, dtype=float), increasing=True)
    y_hat = result.x
    spline = PchipInterpolator(np.asarray(xs, dtype=float), _smooth_strictify(y_hat))
    return spline, [float(value) for value in y_hat]


def _smooth_find_root(curve_fn: Any, x_lo: float, x_hi: float) -> float | None:
    """Solve ``curve_fn(x) == 0`` inside ``[x_lo, x_hi]``; None when it never crosses."""
    import numpy as np

    solve = getattr(curve_fn, "solve", None)
    if callable(solve):
        roots = solve(0.0, extrapolate=False)
        in_bracket = [
            float(root) for root in np.atleast_1d(roots) if x_lo <= float(root) <= x_hi
        ]
        return in_bracket[0] if in_bracket else None
    from scipy.optimize import brentq

    f_lo = curve_fn(x_lo)
    f_hi = curve_fn(x_hi)
    if f_lo == 0.0:
        return float(x_lo)
    if f_hi == 0.0:
        return float(x_hi)
    if f_lo * f_hi > 0.0:
        return None
    return float(brentq(curve_fn, x_lo, x_hi))


def _smooth_detect_cliff(
    raw_points: list[tuple[int, float]],
    fitted_curve: Any,
    *,
    feasible_max: int | None,
    infeasible_min: int | None,
    x_hi: int,
    precision: float,
) -> bool:
    """PAVA-residual cliff guard: flag a discontinuity the smooth fit cannot model."""
    from statistics import pstdev

    if len(raw_points) < _SMOOTH_CLIFF_MIN_LOCAL_POINTS:
        return False
    sigma_local = pstdev(
        [margin for _, margin in raw_points[-_SMOOTH_CLIFF_LOCAL_WINDOW:]]
    )
    if sigma_local == 0.0:
        return False
    x_last, margin_last = raw_points[-1]
    residual = abs(margin_last - float(fitted_curve(float(x_last))))
    if residual <= _SMOOTH_CLIFF_RESIDUAL_SIGMA_MULTIPLIER * sigma_local:
        return False
    bracket_gap = (
        infeasible_min - feasible_max
        if feasible_max is not None and infeasible_min is not None
        else 0
    )
    return bracket_gap > precision * x_hi


def _smooth_normalize_margins(
    margins: dict[str, float],
    sigmas: dict[str, float] | None,
    thresholds: dict[str, float],
    sigma_floor_frac: float = 0.01,
) -> tuple[float, str]:
    """Pick the binding constraint by worst sigma-normalized margin."""
    if not margins:
        raise ValueError("normalize_margins requires at least one constraint margin")
    if not sigmas:
        binding_key = max(margins, key=lambda key: margins[key])
        return (float(margins[binding_key]), binding_key)
    normalized: dict[str, float] = {}
    for key, raw_margin in margins.items():
        sigma = sigmas.get(key, 0.0)
        threshold = thresholds.get(key, 0.0)
        sigma_floored = max(sigma, sigma_floor_frac * abs(threshold))
        normalized[key] = (
            raw_margin if sigma_floored == 0.0 else raw_margin / sigma_floored
        )
    binding_key = max(normalized, key=lambda key: normalized[key])
    return (float(normalized[binding_key]), binding_key)


class _ScipyPolicy:
    """Deterministic stateful policy for the bundled SciPy search recipes.

    These policies receive only the declared dimension domain and native terminal
    observations.  Their candidate grid is intentionally generated in the
    helper, never from a Config-v2 document or artifact.
    """

    def __init__(
        self,
        planner: str,
        config: Any,
        seed: int,
        dimensions: tuple[Dimension, ...],
        objectives: tuple[str, ...],
        constraints: tuple[dict[str, Any], ...],
    ) -> None:
        if not isinstance(config, dict):
            raise PlannerProtocolError(
                "invalid_request", "planner_config must be an object"
            )
        if planner == "smooth_isotonic":
            _expect_exact(
                config, {"target", "replicates", "precision", "warmup_seconds"}
            )
        elif planner == "monotonic_boundary":
            _expect_exact(config, {"threshold", "stability_trials"})
        else:
            _expect_exact(config, {"tiers", "precision", "warmup_seconds"})
        if planner in {"smooth_isotonic", "multi_tier"}:
            _validate_sla_probe_config(config)
        if len(objectives) != 1:
            raise PlannerProtocolError(
                "unsupported_configuration", f"{planner} requires exactly one objective"
            )
        if len(dimensions) != 1:
            raise PlannerProtocolError(
                "unsupported_configuration", f"{planner} requires exactly one dimension"
            )
        if any(dimension.kind not in {"int", "float"} for dimension in dimensions):
            raise PlannerProtocolError(
                "unsupported_configuration", f"{planner} requires numeric dimensions"
            )
        if planner == "smooth_isotonic" and dimensions[0].kind != "int":
            # The oracle's `SmoothIsotonicSLAPlanner.__init__` refuses any
            # non-integer dimension: the bracket doubles the swept value and the
            # fit probes are integer lattice points, so a real-valued domain has
            # no defined probe sequence.
            raise PlannerProtocolError(
                "unsupported_configuration",
                "smooth_isotonic requires one integer dimension",
            )
        key = (
            "tiers"
            if planner == "multi_tier"
            else ("target" if planner == "smooth_isotonic" else "threshold")
        )
        value = config[key]
        if planner == "multi_tier":
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise PlannerProtocolError(
                    "invalid_request", "planner_config.tiers must be an integer >= 2"
                )
            if dimensions[0].kind != "int":
                raise PlannerProtocolError(
                    "unsupported_configuration",
                    "multi_tier requires one integer dimension",
                )
            tier_labels = tuple(
                dict.fromkeys(
                    constraint["tier"]
                    for constraint in constraints
                    if constraint["tier"] is not None
                )
            )
            if len(tier_labels) != value:
                raise PlannerProtocolError(
                    "invalid_request",
                    "planner_config.tiers must match ordered constraint tiers",
                )
            if any(
                not any(constraint["tier"] == label for constraint in constraints)
                for label in tier_labels
            ):
                raise PlannerProtocolError(
                    "invalid_request", "each multi_tier tier requires constraints"
                )
            self.tier_labels = tier_labels
            self.tier_only_filters = {
                label: tuple(
                    constraint
                    for constraint in constraints
                    if constraint["tier"] == label
                )
                for label in tier_labels
            }
            # The oracle composes a tier's verdict from `tier.filters` plus the
            # sweep's shared `sla_filters`. The native parent spells those
            # shared filters `sla:` and the separate BO-scoring gates
            # `outcome:`; anything else at the top level would silently move a
            # bracket the native history mirror excludes, so refuse it.
            unexpected = sorted(
                constraint["key"]
                for constraint in constraints
                if constraint["tier"] is None
                and not constraint["key"].startswith(("sla:", "outcome:"))
            )
            if unexpected:
                raise PlannerProtocolError(
                    "invalid_request",
                    "multi_tier requires every tier-less constraint to be a "
                    f"shared sla: filter or an outcome: gate; got {unexpected!r}",
                )
            self.global_filters = tuple(
                constraint
                for constraint in constraints
                if constraint["tier"] is None and constraint["key"].startswith("sla:")
            )
            self.constraint_tiers = {
                label: tuple(
                    constraint["key"]
                    for constraint in (
                        *self.tier_only_filters[label],
                        *self.global_filters,
                    )
                )
                for label in tier_labels
            }
            self.strict_constraints = {
                constraint["key"]
                for constraint in constraints
                if constraint["operator"] in {"lt", "gt"}
            }
        else:
            _require_finite_number(value, f"planner_config.{key}")
            if planner == "smooth_isotonic":
                replicates = config["replicates"]
                if (
                    isinstance(replicates, bool)
                    or not isinstance(replicates, int)
                    or replicates < 0
                ):
                    raise PlannerProtocolError(
                        "invalid_request",
                        "planner_config.replicates must be a non-negative integer",
                    )
                # Positive values are the fixed replicate budget, capped at 20
                # by the same phase transition as the oracle. Zero selects auto.

            elif planner == "monotonic_boundary":
                stability = config["stability_trials"]
                if (
                    isinstance(stability, bool)
                    or not isinstance(stability, int)
                    or stability < 1
                ):
                    raise PlannerProtocolError(
                        "invalid_request",
                        "planner_config.stability_trials must be a positive integer",
                    )
            # The oracle's 1-D boundary planners read `sla_filters` only
            # (`monotonic.py`, `smooth_isotonic.py`); `outcome_constraints` are
            # a BO-scoring gate and never move a boundary verdict. The native
            # parent spells them `outcome:`, so they stay in the wire schema
            # (every tell still carries them) but leave the verdict scope, and
            # a search whose only constraints are outcome gates has no SLA
            # filter to bracket.
            constraints = tuple(
                constraint
                for constraint in constraints
                if not constraint["key"].startswith(_OUTCOME_KEY_PREFIX)
            )
            if not constraints:
                raise PlannerProtocolError(
                    "unsupported_configuration",
                    f"{planner} requires at least one SLA constraint",
                )
            self.tier_labels = ()
            self.tier_only_filters = {}
            self.global_filters = ()
            self.constraint_tiers = {}
            self.strict_constraints = {
                constraint["key"]
                for constraint in constraints
                if constraint["operator"] in {"lt", "gt"}
            }
        try:
            from scipy.interpolate import PchipInterpolator  # noqa: F401
            from scipy.optimize import isotonic_regression  # noqa: F401
        except ImportError as error:
            raise PlannerProtocolError(
                "dependency_unavailable", "SciPy is not installed"
            ) from error
        self.planner = planner
        self.dimensions = dimensions
        self.objective = objectives[0]
        self.constraint_keys = tuple(constraint["key"] for constraint in constraints)
        self.constraint_thresholds = {
            constraint["key"]: float(constraint["threshold"])
            for constraint in constraints
        }
        # Native observations are already normalized signed violations, so
        # the feasibility boundary is always zero; ``target`` pins that
        # boundary as the fixed value candidate ranking measures distance
        # against.
        self.target = 0.0
        self.tiers = int(value) if planner == "multi_tier" else 0
        # Per-point stability-window size for the monotonic boundary planner:
        # a verdict is provisional until this many observations at the same
        # swept value agree.
        self.stability_trials = (
            int(config["stability_trials"]) if planner == "monotonic_boundary" else 0
        )
        self.seed = seed
        self.history: list[
            tuple[dict[str, Any], str, float | None, dict[str, float | None] | None]
        ] = []
        # Recovery drives the exact live ask/tell transitions, so ask-side
        # latches and RNG state are reconstructed along with terminal history.
        self._mt_brackets: list[_TierBracket] = (
            [
                _TierBracket(label=label, filters=self.constraint_tiers[label])
                for label in self.tier_labels
            ]
            if planner == "multi_tier"
            else []
        )
        self._mt_lo = int(dimensions[0].lo) if planner == "multi_tier" else 0
        self._mt_hi = int(dimensions[0].hi) if planner == "multi_tier" else 0
        self._mt_phase = "bracket"
        self._mt_next_value = self._mt_lo
        self._mt_convergence_reason: str | None = None
        self._mt_ordering_pairs = self._mt_detect_ordering()
        self._mt_disabled_pairs: set[tuple[int, int]] = set()
        # Smooth-isotonic phase state. The oracle's `SmoothIsotonicSLAPlanner`
        # carries exactly this state across `ask`/`tell`; replaying the recorded
        # terminal outcomes through the same transitions makes recovery
        # deterministic without persisting planner internals.
        self._smooth_phase = "bracket"
        self._smooth_next_value: int | None = (
            int(dimensions[0].lo) if planner == "smooth_isotonic" else None
        )
        self._smooth_hi = int(dimensions[0].hi) if planner == "smooth_isotonic" else 0
        self._smooth_probe_queue: list[int] = []
        # Candidate boundary whose repeated observations feed the replicate CI.
        self._smooth_candidate_x: int | None = None
        self._smooth_fit_count = 0
        self._smooth_feasible_max: int | None = None
        self._smooth_infeasible_min: int | None = None
        self._smooth_raw_probes: dict[int, list[dict[str, float]]] = {}
        self._smooth_convergence_reason: str | None = None
        self._smooth_replicates = (
            int(config["replicates"]) if planner == "smooth_isotonic" else 0
        )
        self.boundary_type: str | None = None
        self.binding_constraint: str | None = None
        self.boundary_ci_low: float | None = None
        self.boundary_ci_high: float | None = None

    def boundary_fields(self) -> dict[str, Any]:
        """Planner-latched boundary facts for the terminal `search_complete`.

        The oracle's `SmoothIsotonicSLAPlanner.boundary_summary()` projects
        these values into `search_history.json`; the native exporter can only
        receive them through the protocol, so the terminal response carries
        them when the smooth-isotonic policy latched them. Every other policy
        returns an empty mapping, keeping the response shape closed for
        planners with no single-boundary concept.
        """
        if self.planner != "smooth_isotonic":
            return {}
        fields: dict[str, Any] = {}
        if self.boundary_type is not None:
            fields["boundary_type"] = self.boundary_type
        if self.binding_constraint is not None:
            fields["binding_constraint"] = self.binding_constraint
        # Only a finite pair is publishable. Intake validation already refuses a
        # non-finite `constraint_violations` value (`_validate_terminal` calls
        # `_require_finite_number`), so no protocol-reachable margin is
        # non-finite today. This is the belt to that brace: `_smooth_absorb`
        # casts with `float(item)` and the point-interval fallback copies the
        # sample mean, so a future or direct caller that bypasses validation
        # would otherwise publish NaN that the protocol cannot carry. Omitting
        # the field keeps the artifact finite and keeps "no interval" honest.
        if (
            self.boundary_ci_low is not None
            and self.boundary_ci_high is not None
            and math.isfinite(self.boundary_ci_low)
            and math.isfinite(self.boundary_ci_high)
        ):
            fields["boundary_ci"] = {
                "lo": self.boundary_ci_low,
                "hi": self.boundary_ci_high,
            }
        return fields

    def tell(
        self,
        parameters: dict[str, Any],
        state: str,
        objectives: Any,
        violations: Any,
        trials: Any = None,
    ) -> None:
        self._absorb_outcome(parameters, state, objectives, violations, trials)

    def _cell_satisfies(self, observed: Any, keys: Any) -> bool:
        """Whether some trial of the cell satisfied every constraint in `keys`."""
        trials = getattr(observed, "trials", None) or [observed]
        for trial in trials:
            if all(
                trial.get(key) is not None
                and (
                    float(trial[key]) < 0.0
                    if key in self.strict_constraints
                    else float(trial[key]) <= 0.0
                )
                for key in keys
            ):
                return True
        return False

    def _absorb_outcome(
        self,
        parameters: dict[str, Any],
        state: str,
        objectives: Any,
        violations: Any,
        trials: Any,
    ) -> None:
        """Record the terminal outcome after a live or replayed ask."""
        value = None if state != "complete" else float(objectives[self.objective])
        if isinstance(violations, dict):
            violations = _PooledObservation(violations, trials)
        if self.planner == "multi_tier":
            self._mt_absorb(parameters, state, violations)
        if self.planner == "smooth_isotonic":
            self._smooth_absorb(parameters, state, violations)
        self.history.append((parameters, state, value, violations))

    def ask(self) -> dict[str, Any]:
        if self.planner == "multi_tier":
            return self._mt_ask()
        if self.planner == "smooth_isotonic":
            return self._smooth_ask()
        dimension = self.dimensions[0]
        if self.planner == "monotonic_boundary":
            return {dimension.path: self._monotonic_boundary_candidate(dimension)}
        seen = {float(item[0][dimension.path]) for item in self.history}
        candidates = self._numeric_grid(dimension, max(32, len(self.history) + 2))
        available = [value for value in candidates if value not in seen]
        if not available:
            # Grid exhaustion is a normal terminal condition, not a protocol
            # fault: the native caller owns budget and ends the search through
            # the same completion path as the sibling multi-tier planner.
            raise PlannerProtocolError(
                "search_complete", "SciPy planner exhausted its bounded candidate grid"
            )
        complete: list[tuple[float, float, bool]] = []
        for parameters, state, _value, violations in self.history:
            if state != "complete" or not isinstance(violations, dict):
                continue
            observed = [violations.get(key) for key in self.constraint_keys]
            if any(value is None for value in observed):
                continue
            signed = [float(value) for value in observed if value is not None]
            is_feasible = self._cell_satisfies(violations, self.constraint_keys)
            complete.append(
                (float(parameters[dimension.path]), max(signed), is_feasible)
            )
        return {
            dimension.path: self._boundary_candidate(dimension, available, complete)
        }

    def _numeric_grid(self, dimension: Dimension, count: int) -> list[float | int]:
        assert dimension.lo is not None and dimension.hi is not None
        if dimension.kind == "int":
            lo, hi = int(dimension.lo), int(dimension.hi)
            return list(range(lo, hi + 1))
        if count == 1:
            return [dimension.lo]
        return [
            dimension.lo + (dimension.hi - dimension.lo) * index / (count - 1)
            for index in range(count)
        ]

    def _isotonic_candidate(
        self,
        dimension: Dimension,
        available: list[float | int],
        complete: list[tuple[float, float]],
    ) -> float | int:
        # One coordinate per swept value: a replay can deliver the same swept
        # value under distinct trial ids, and PCHIP requires strictly
        # increasing coordinates. The oracle accumulates every probe at a
        # coordinate and fits their mean (``_raw_probes[value]`` is a list that
        # ``_build_fit`` averages); this policy has one row per trial and no
        # replicate phase, so it collapses deterministically to the latest
        # *complete* row at a value - the measured verdict the replayed journal
        # latched last.
        by_value: dict[float, float] = {}
        for point, violation in complete:
            by_value[point] = violation
        if len(by_value) < 2:
            return available[(self.seed + len(self.history)) % len(available)]
        from scipy.interpolate import PchipInterpolator
        from scipy.optimize import isotonic_regression

        xs = sorted(by_value)
        ys = [by_value[x] for x in xs]
        fitted = isotonic_regression(ys, increasing=True).x
        curve = PchipInterpolator(xs, fitted, extrapolate=False)
        return min(
            available, key=lambda value: abs(float(curve(float(value))) - self.target)
        )

    def _boundary_candidate(
        self,
        dimension: Dimension,
        available: list[float | int],
        complete: list[tuple[float, float, bool]],
    ) -> float | int:
        # One verdict per swept value, for the same reason the fit needs one
        # coordinate per value: a replay can repeat a value under distinct
        # trial ids with conflicting verdicts, and the latest *complete* row is
        # the one the bracket should read. A history that is non-monotonic across
        # distinct values can still invert the bracket; that is a property of
        # the observations, not of a repeated coordinate.
        by_value: dict[float, tuple[float, bool]] = {}
        for point, violation, is_feasible in complete:
            by_value[point] = (violation, is_feasible)
        complete = [
            (point, violation, is_feasible)
            for point, (violation, is_feasible) in sorted(by_value.items())
        ]
        feasible = [point[0] for point in complete if point[2]]
        infeasible = [point[0] for point in complete if not point[2]]
        if feasible and infeasible:
            lo, hi = max(feasible), min(infeasible)
            return min(available, key=lambda value: abs(float(value) - (lo + hi) / 2))
        return self._isotonic_candidate(
            dimension,
            available,
            [(point, violation) for point, violation, _feasible in complete],
        )

    def _monotonic_boundary_candidate(self, dimension: Dimension) -> float | int:
        """Reproduce ``MonotonicSLASearchPlanner``'s probe sequence.

        The oracle planner is stateful (probe phase, bracket, per-point verdict
        logs); this policy sees only the durable observation history, so it
        replays that state machine over the history instead of keeping it. A
        live search and a restored search therefore produce the same next
        probe, which is what the native caller's journal replay depends on.

        Feasibility per observation is the native signed-violation rule: a
        non-complete terminal or a missing constraint observation is infeasible,
        and every present violation must be on the feasible side of zero. The
        native caller pools a cell into one observation, so this is the oracle's
        ``iteration_feasibility`` only for a single-trial cell; a multi-trial
        cell whose trials disagree is judged by its pooled mean.
        """
        if dimension.kind == "int":
            # Keep the integer coordinate as an int: routing it through
            # ``float()`` first folds two adjacent integers above 2**53 into
            # one, so the replay would read a probe the journal never made.
            observations: list[tuple[int, bool]] = [
                (
                    int(parameters[dimension.path]),
                    self._monotonic_feasible(state, violations),
                )
                for parameters, state, _value, violations in self.history
            ]
            value, reason = self._monotonic_int_next(dimension, observations)
            if reason is not None:
                raise PlannerProtocolError("search_complete", reason)
            assert value is not None
            return int(value)
        real_observations = [
            (
                float(parameters[dimension.path]),
                self._monotonic_feasible(state, violations),
            )
            for parameters, state, _value, violations in self.history
        ]
        return self._monotonic_real_candidate(dimension, real_observations)

    def _monotonic_feasible(
        self, state: str, violations: dict[str, float | None] | None
    ) -> bool:
        """One observation's SLA verdict, matching the oracle's per-iteration one."""
        if state != "complete" or not isinstance(violations, dict):
            return False
        return self._cell_satisfies(violations, self.constraint_keys)

    def _monotonic_int_next(
        self,
        dimension: Dimension,
        observations: list[tuple[int, bool]],
    ) -> tuple[float | None, str | None]:
        """Exponential probe then bisection over an integer domain.

        Transcription of ``MonotonicSLASearchPlanner`` at the pinned oracle
        revision: ``_plan_probe_step`` doubles the swept value from ``lo``
        until a failure or ``hi``, ``_plan_bisect_step`` narrows
        ``[feasible_max, infeasible_min]`` by the downward integer midpoint
        until the gap is at most one or narrower than the relative precision,
        and ``_PointLog`` re-asks a value while its verdict is provisional.
        """
        assert dimension.lo is not None and dimension.hi is not None
        lo, hi = int(dimension.lo), int(dimension.hi)
        stability = self.stability_trials
        phase = "probe"
        next_value: float | None = float(lo)
        feasible_max: int | None = None
        infeasible_min: int | None = None
        logs: dict[int, list[int]] = {}
        reason: str | None = None
        for observed, feasible in observations:
            if reason is not None:
                # A latched reason ends the search; the oracle's ``ask`` returns
                # None from here on, so any trailing history is not a probe.
                break
            value = observed
            latched = self._monotonic_latch(logs, value, feasible, stability)
            if latched is None:
                next_value = float(value)
                continue
            feasible_max, infeasible_min = self._monotonic_bracket(
                latched, value, feasible_max, infeasible_min
            )
            if phase == "probe":
                if latched:
                    next_value, feasible_max, reason = self._monotonic_probe_pass(
                        value, hi, feasible_max, next_value
                    )
                else:
                    next_value, phase, reason = self._monotonic_probe_failure(
                        feasible_max, infeasible_min, next_value
                    )
                continue
            next_value, reason = self._monotonic_bisect(feasible_max, infeasible_min)
        return next_value, reason

    @staticmethod
    def _monotonic_latch(
        logs: dict[int, list[int]],
        value: int,
        feasible: bool,
        stability: int,
    ) -> bool | None:
        """Record one observation and return its latched verdict, if any.

        ``_PointLog`` in the oracle re-asks a value until ``stability_trials``
        observations agree; until then the verdict stays provisional.
        """
        log = logs.setdefault(value, [0, 0])
        log[0 if feasible else 1] += 1
        if log[0] >= stability:
            return True
        if log[1] >= stability:
            return False
        return None

    @staticmethod
    def _monotonic_bracket(
        latched: bool,
        value: int,
        feasible_max: int | None,
        infeasible_min: int | None,
    ) -> tuple[int | None, int | None]:
        """Fold one latched observation into the integer bracket.

        A feasible value only raises ``feasible_max`` while it stays below
        ``infeasible_min``, and an infeasible value only lowers
        ``infeasible_min`` while it stays above ``feasible_max``.
        """
        if latched:
            if (feasible_max is None or value > feasible_max) and (
                infeasible_min is None or value < infeasible_min
            ):
                feasible_max = value
        elif (infeasible_min is None or value < infeasible_min) and (
            feasible_max is None or value > feasible_max
        ):
            infeasible_min = value
        return feasible_max, infeasible_min

    @staticmethod
    def _monotonic_probe_pass(
        value: int,
        hi: int,
        feasible_max: int | None,
        next_value: float | None,
    ) -> tuple[float | None, int | None, str | None]:
        """One passing probe: double from ``lo``, then clamp to ``hi``.

        Returns ``(next_value, feasible_max, reason)``. A probe at ``hi`` that
        passes pins the upper bound and ends the search without a failure.
        """
        doubled = value * 2
        if doubled >= hi:
            if value >= hi:
                return next_value, hi, _MONOTONIC_NO_FAILURE
            return float(hi), feasible_max, None
        return float(doubled), feasible_max, None

    def _monotonic_probe_failure(
        self,
        feasible_max: int | None,
        infeasible_min: int | None,
        next_value: float | None,
    ) -> tuple[float | None, str, str | None]:
        """One failing probe: end the probe phase and start bisecting.

        Returns ``(next_value, phase, reason)``. Without a feasible point the
        oracle reports ``monotonic_no_pass_in_range`` and stops.
        """
        if feasible_max is None:
            return next_value, "probe", _MONOTONIC_NO_PASS
        next_value, reason = self._monotonic_bisect(feasible_max, infeasible_min)
        return next_value, "bisect", reason

    @staticmethod
    def _monotonic_bisect(
        feasible_max: int | None, infeasible_min: int | None
    ) -> tuple[float | None, str | None]:
        """One bisection step of the oracle's integer bracket."""
        if feasible_max is None or infeasible_min is None:
            return None, (
                _MONOTONIC_NO_PASS if feasible_max is None else _MONOTONIC_NO_FAILURE
            )
        gap = infeasible_min - feasible_max
        if gap <= 1:
            return None, _MONOTONIC_PRECISION_REACHED
        if gap / max(infeasible_min, 1) < _MONOTONIC_PRECISION_DEFAULT:
            return None, _MONOTONIC_PRECISION_REACHED
        midpoint = feasible_max + gap // 2
        if midpoint <= feasible_max:
            midpoint = feasible_max + 1
        if midpoint >= infeasible_min:
            midpoint = infeasible_min - 1
        return float(midpoint), None

    def _monotonic_real_candidate(
        self,
        dimension: Dimension,
        observations: list[tuple[float, bool]],
    ) -> float | int:
        """Real-valued monotonic boundary: bounded grid bisection plus the window.

        ``MonotonicSLASearchPlanner`` rejects ``kind='real'`` outright
        (``monotonic.py:156-161``), so a real-valued dimension has no oracle
        probe sequence to reproduce. The bounded-grid bisection this policy
        already used is retained, and the per-point stability window still
        applies so ``stability_trials`` is never silently inert.
        """
        stability = self.stability_trials
        logs: dict[float, list[int]] = {}
        for observed, feasible in observations:
            log = logs.setdefault(observed, [0, 0])
            log[0 if feasible else 1] += 1
        if observations:
            last = observations[-1][0]
            log = logs[last]
            if log[0] < stability and log[1] < stability:
                return last
        seen = {
            float(parameters[dimension.path]) for parameters, *_rest in self.history
        }
        candidates = self._numeric_grid(dimension, max(32, len(self.history) + 2))
        available = [value for value in candidates if float(value) not in seen]
        if not available:
            raise PlannerProtocolError(
                "search_complete", "SciPy planner exhausted its bounded candidate grid"
            )
        # The bracket uses each swept value's *latched* verdict, with the same
        # passes-before-fails precedence the window applies. A value whose
        # observations disagree and never latch is not evidence for either side,
        # and a failed or pruned terminal counts as a failing observation even
        # though it carries no numeric row to fit.
        latched = {
            value: log[0] >= stability
            for value, log in logs.items()
            if log[0] >= stability or log[1] >= stability
        }
        feasible = [value for value, is_feasible in latched.items() if is_feasible]
        infeasible = [
            value for value, is_feasible in latched.items() if not is_feasible
        ]
        if feasible and infeasible:
            lo, hi = max(feasible), min(infeasible)
            return min(available, key=lambda value: abs(float(value) - (lo + hi) / 2))
        # One row per swept value: the stability window can observe the same
        # value more than once, and the isotonic fit needs strictly increasing
        # coordinates. The latest numeric observation at a value is the row the
        # fit should see.
        by_value: dict[float, float] = {}
        for parameters, state, _value, violations in self.history:
            if state != "complete" or not isinstance(violations, dict):
                continue
            value = float(parameters[dimension.path])
            if latched.get(value) is False:
                # A value the window latched infeasible has no feasible row to
                # fit: keeping its stale passing observation would pull the fit
                # toward a value the stability window already rejected.
                continue
            observed = [violations.get(key) for key in self.constraint_keys]
            if any(value is None for value in observed):
                continue
            signed = [float(value) for value in observed if value is not None]
            by_value[value] = max(signed)
        return self._isotonic_candidate(
            dimension,
            available,
            sorted(by_value.items()),
        )

    # -- Multi-tier SLA search ------------------------------------------
    #
    # Port of the oracle's `MultiTierPlanner` composition layer
    # (`aiperf@ea6756d1:src/aiperf/orchestrator/search_planner/multi_tier_planner.py`,
    # `multi_tier_ordering.py`, `multi_tier_allocator.py`,
    # `multi_tier_store.py`): per-tier bracket state, shared observations,
    # tier-ordering inference, and probe allocation to the widest bracket.
    # Phases: an exponential ramp from `lo` until the first failure for any
    # tier, then bisection of the widest bracket across all tiers.
    # -- Smooth-isotonic SLA search -------------------------------------
    #
    # Port of the oracle's `SmoothIsotonicSLAPlanner` phase machine
    # (`aiperf@62510dc2b:src/aiperf/orchestrator/search_planner/smooth_isotonic.py`
    # and `_smooth_isotonic_phases.py`). Phases: exponential bracket, PAVA/PCHIP
    # fit with internal probes and refit cycles, replicate bootstrap CI,
    # PAVA-residual cliff guard, and bracket-precision termination. Per-probe
    # precision and warmup are applied by Rust during typed plan materialization,
    # preserving this helper's candidate-only boundary.

    def _smooth_ask(self) -> dict[str, Any]:
        if self._smooth_convergence_reason is not None:
            raise PlannerProtocolError(
                "search_complete", self._smooth_convergence_reason
            )
        if self._smooth_probe_queue:
            self._smooth_next_value = self._smooth_probe_queue.pop(0)
        return {self.dimensions[0].path: self._smooth_next_value}

    def _smooth_absorb(
        self, parameters: dict[str, Any], state: str, violations: Any
    ) -> None:
        """Absorb one terminal outcome and advance the phase machine."""
        value = int(parameters[self.dimensions[0].path])
        margins: dict[str, float] = {}
        feasible = False
        if state == "complete" and isinstance(violations, dict):
            observed = [violations.get(key) for key in self.constraint_keys]
            margins = {
                key: float(item)
                for key, item in zip(self.constraint_keys, observed, strict=True)
                if item is not None
            }
            # Margins stay the pooled mean; the verdict is the oracle's
            # any-successful-trial rule over the per-trial maps.
            feasible = self._cell_satisfies(violations, self.constraint_keys)
        self._smooth_raw_probes.setdefault(value, []).append(margins)
        self._smooth_absorb_verdict(value, feasible)
        try:
            if self._smooth_phase == "bracket":
                self._smooth_plan_bracket_step(value, feasible)
            elif self._smooth_phase == "fit":
                self._smooth_plan_fit_step()
            elif self._smooth_phase == "cliff_bisect":
                self._smooth_plan_cliff_bisect_step()
            else:
                self._smooth_plan_replicate_step()
        except PlannerProtocolError:
            raise
        except Exception as error:
            # The SciPy fit runs on the absorb path, so an unexpected numeric
            # failure would otherwise kill the helper after the durable
            # `tell_dispatched` record and replay it identically on every
            # resume. Translate it into the same bounded, redacted protocol
            # error the Optuna path uses, naming only a fixed class label.
            if isinstance(error, ValueError):
                label = "ValueError"
            elif isinstance(error, RuntimeError):
                label = "RuntimeError"
            else:
                label = "Exception"
            print(
                f"Smooth-isotonic planning failed: {label} (details redacted)",
                file=sys.stderr,
            )
            raise PlannerProtocolError(
                "candidate_generation_failed",
                "smooth-isotonic planning failed in the SciPy stack; the "
                "helper stderr names a fixed exception-class label (details "
                "redacted)",
            ) from error

    def _smooth_absorb_verdict(self, value: int, feasible: bool) -> None:
        """Latch the bracket bounds; a contradicting verdict is non-monotonic."""
        if feasible:
            if (
                self._smooth_infeasible_min is not None
                and value >= self._smooth_infeasible_min
            ):
                return
            if self._smooth_feasible_max is None or value > self._smooth_feasible_max:
                self._smooth_feasible_max = value
            return
        if self._smooth_feasible_max is not None and value <= self._smooth_feasible_max:
            return
        if self._smooth_infeasible_min is None or value < self._smooth_infeasible_min:
            self._smooth_infeasible_min = value

    def _smooth_plan_bracket_step(self, value: int, feasible: bool) -> None:
        if not feasible:
            if self._smooth_feasible_max is None:
                # The oracle latches the bracket-failure reason directly, so
                # `boundary_type` stays unset rather than defaulting to smooth.
                self._smooth_convergence_reason = "smooth_isotonic_no_pass_in_range"
                return
            self._smooth_enter_fit_phase()
            return
        next_value = value * 2
        if next_value >= self._smooth_hi:
            if value >= self._smooth_hi:
                self._smooth_feasible_max = self._smooth_hi
                self._smooth_convergence_reason = "smooth_isotonic_no_failure_in_range"
                return
            self._smooth_next_value = self._smooth_hi
            return
        self._smooth_next_value = next_value

    def _smooth_enter_fit_phase(self) -> None:
        self._smooth_phase = "fit"
        self._smooth_queue_internal_probes(_SMOOTH_FIT_INTERNAL_PROBES)

    def _smooth_queue_internal_probes(self, count: int) -> None:
        """Schedule ``count`` evenly spaced probes strictly inside the bracket."""
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return
        gap = self._smooth_infeasible_min - self._smooth_feasible_max
        if gap <= 1:
            return
        for index in range(1, count + 1):
            fraction = index / (count + 1)
            x = self._smooth_feasible_max + max(1, round(gap * fraction))
            x = min(x, self._smooth_infeasible_min - 1)
            x = max(x, self._smooth_feasible_max + 1)
            if x not in self._smooth_raw_probes:
                self._smooth_probe_queue.append(int(x))
        deduped: list[int] = []
        seen: set[int] = set()
        for x in self._smooth_probe_queue:
            if x not in seen:
                seen.add(x)
                deduped.append(x)
        self._smooth_probe_queue = deduped

    def _smooth_plan_fit_step(self) -> None:
        if self._smooth_probe_queue:
            return
        self._smooth_fit_count += 1
        candidate = self._smooth_fit_and_solve()
        if candidate is None:
            candidate = self._smooth_bisection_fallback()
            if candidate is None:
                self._smooth_finalize("smooth_isotonic_pchip_fallback_bisection")
                return
        if self._smooth_needs_more_fit_data():
            if self._smooth_fit_count >= _SMOOTH_MAX_REFIT_CYCLES:
                self._smooth_candidate_x = candidate
                self._smooth_enter_replicate_or_terminate(candidate)
                return
            self._smooth_queue_more_probes_for_refit()
            return
        self._smooth_candidate_x = candidate
        self._smooth_enter_replicate_or_terminate(candidate)

    def _smooth_fit_and_solve(self) -> int | None:
        xs, curves, margins, sigmas = self._smooth_build_fit()
        if not xs:
            return None
        binding = self._smooth_select_binding_constraint(margins, sigmas)
        self.binding_constraint = binding
        curve = curves.get(binding)
        if curve is None:
            return None
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return None
        root = _smooth_find_root(
            curve,
            float(self._smooth_feasible_max),
            float(self._smooth_infeasible_min),
        )
        if root is None:
            return None
        candidate = int(round(root))
        if candidate <= self._smooth_feasible_max:
            candidate = self._smooth_feasible_max + 1
        if candidate >= self._smooth_infeasible_min:
            candidate = self._smooth_infeasible_min - 1
        return candidate

    def _smooth_build_fit(
        self,
    ) -> tuple[
        list[int],
        dict[str, Any],
        dict[str, float],
        dict[str, float],
    ]:
        xs = sorted(self._smooth_raw_probes)
        if len(xs) < 2:
            return [], {}, {}, {}
        curves: dict[str, Any] = {}
        margins: dict[str, float] = {}
        sigmas: dict[str, float] = {}
        for key in self.constraint_keys:
            ys: list[float] = []
            for x in xs:
                samples = [
                    margin[key]
                    for margin in self._smooth_raw_probes[x]
                    if key in margin
                ]
                if not samples:
                    continue
                ys.append(sum(samples) / len(samples))
            if len(ys) < len(xs):
                curves[key] = None
                margins[key] = 0.0
                sigmas[key] = 0.0
                continue
            curve_fn, _ = _smooth_isotonic_fit(xs, ys)
            curves[key] = curve_fn
            margins[key] = ys[-1]
            samples_at_last = [
                margin[key]
                for margin in self._smooth_raw_probes[xs[-1]]
                if key in margin
            ]
            if len(samples_at_last) >= 2:
                mean = sum(samples_at_last) / len(samples_at_last)
                variance = sum((sample - mean) ** 2 for sample in samples_at_last) / (
                    len(samples_at_last) - 1
                )
                sigmas[key] = math.sqrt(variance)
            else:
                sigmas[key] = 0.0
        return xs, curves, margins, sigmas

    def _smooth_select_binding_constraint(
        self, margins: dict[str, float], sigmas: dict[str, float]
    ) -> str:
        sigmas_or_none = sigmas if any(value > 0 for value in sigmas.values()) else None
        _, binding = _smooth_normalize_margins(
            margins, sigmas_or_none, self.constraint_thresholds
        )
        return binding

    def _smooth_needs_more_fit_data(self) -> bool:
        if not self.binding_constraint:
            return False
        xs = sorted(self._smooth_raw_probes)
        ys: list[float] = []
        for x in xs:
            samples = [
                margin[self.binding_constraint]
                for margin in self._smooth_raw_probes[x]
                if self.binding_constraint in margin
            ]
            if samples:
                ys.append(sum(samples) / len(samples))
        if len(ys) < 4:
            return True
        from scipy.optimize import isotonic_regression

        fitted = isotonic_regression(ys, increasing=True).x
        distinct = len({round(float(value), 9) for value in fitted})
        return distinct < _SMOOTH_FIT_MIN_DISTINCT

    def _smooth_queue_more_probes_for_refit(self) -> None:
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return
        gap = self._smooth_infeasible_min - self._smooth_feasible_max
        if gap <= 1:
            return
        for fraction in (0.125, 0.625):
            x = self._smooth_feasible_max + max(1, round(gap * fraction))
            x = min(x, self._smooth_infeasible_min - 1)
            x = max(x, self._smooth_feasible_max + 1)
            if x not in self._smooth_raw_probes and x not in self._smooth_probe_queue:
                self._smooth_probe_queue.append(int(x))

    def _smooth_bisection_fallback(self) -> int | None:
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return None
        gap = self._smooth_infeasible_min - self._smooth_feasible_max
        if gap <= 1:
            return None
        return self._smooth_feasible_max + gap // 2

    def _smooth_enter_replicate_or_terminate(self, candidate: int) -> None:
        cliff = self._smooth_check_cliff()
        self.boundary_type = "cliff" if cliff else "smooth"
        if cliff:
            # A spline across a step is meaningless: bisect the bracket instead.
            if self._smooth_bracket_precision_reached():
                self._smooth_finalize("smooth_isotonic_cliff_precision_reached")
                return
            mid = self._smooth_cliff_bisect_midpoint()
            if mid is None:
                self._smooth_finalize("smooth_isotonic_cliff_precision_reached")
                return
            self._smooth_probe_queue.append(mid)
            self._smooth_phase = "cliff_bisect"
            return
        if self._smooth_bracket_precision_reached():
            self._smooth_finalize("smooth_isotonic_precision_reached")
            return
        budget = self._smooth_replicate_budget()
        if budget > 0:
            self._smooth_probe_queue.extend([candidate] * budget)
            self._smooth_phase = "replicate"
            return
        if candidate not in self._smooth_raw_probes:
            self._smooth_probe_queue.append(candidate)
            self._smooth_phase = "fit"
            return
        self._smooth_finalize("smooth_isotonic_precision_reached")

    def _smooth_plan_replicate_step(self) -> None:
        """Drain candidate replicates, then refit or terminate on their CI."""
        if self._smooth_probe_queue:
            return
        if self._smooth_candidate_x is None or not self.binding_constraint:
            self._smooth_finalize("smooth_isotonic_precision_reached")
            return
        margins = [
            margin[self.binding_constraint]
            for margin in self._smooth_raw_probes.get(self._smooth_candidate_x, [])
            if self.binding_constraint in margin
        ]
        if len(margins) < 2:
            self._smooth_finalize("smooth_isotonic_precision_reached")
            return

        import numpy as np
        from scipy.stats import bootstrap

        data = np.asarray(margins, dtype=float)
        # The oracle leaves SciPy's RNG unseeded, which makes its CI and any
        # marginal refit decision change across identical recovery replays.
        # Native replays must be deterministic, so seed the same 95% BCa
        # bootstrap from the initialized planner seed.
        result = bootstrap(
            (data,),
            statistic=np.mean,
            n_resamples=10_000,
            confidence_level=0.95,
            random_state=np.random.default_rng(self.seed),
        )
        ci_low = float(result.confidence_interval.low)
        ci_high = float(result.confidence_interval.high)
        if not (math.isfinite(ci_low) and math.isfinite(ci_high)):
            # SciPy's BCa bootstrap is undefined on a degenerate (zero-variance)
            # replicate sample and returns NaN with a `DegenerateDataWarning`.
            # The oracle does not publish NaN: `search_history.py` writes the
            # payload through `scrub_non_finite`, which replaces non-finite
            # numbers with `null` before `orjson.dumps` (the scrub exists to
            # keep "scored NaN" distinct from "not scored", and orjson would map
            # NaN to null anyway). So the emitted-JSON contract holds on both
            # sides and is not the difference. The real divergence is the value:
            # the oracle records `boundary_ci` as `{"lo": null, "hi": null}` —
            # `scrub_non_finite` nulls each non-finite end, it does not null the
            # object — for this iteration, while
            # this shim records the finite point interval
            # `{lo: mean, hi: mean}`. Emitting the point interval keeps the
            # finite-value guarantee for an interval field the downstream
            # protocol decodes as numbers, and keeps the oracle's NaN comparison
            # outcome (no bracket) so the refit decision is unchanged.
            brackets_zero = False
            ci_low = ci_high = float(data.mean())
        else:
            brackets_zero = ci_low <= 0.0 <= ci_high
        self.boundary_ci_low = ci_low
        self.boundary_ci_high = ci_high
        if brackets_zero:
            self._smooth_queue_more_probes_for_refit()
            self._smooth_phase = "fit"
            return
        self._smooth_finalize("smooth_isotonic_precision_reached")

    def _smooth_replicate_budget(self) -> int:
        """Oracle auto-budget, which needs two samples at one probe to be nonzero."""
        if self._smooth_replicates > 0:
            return min(20, self._smooth_replicates)
        if not self.binding_constraint or not self._smooth_raw_probes:
            return 0
        last_x = max(self._smooth_raw_probes)
        samples = [
            margin[self.binding_constraint]
            for margin in self._smooth_raw_probes[last_x]
            if self.binding_constraint in margin
        ]
        if len(samples) < 2:
            return 0
        mean = sum(samples) / len(samples)
        variance = sum((sample - mean) ** 2 for sample in samples) / (len(samples) - 1)
        sigma = math.sqrt(variance)
        threshold = self.constraint_thresholds[self.binding_constraint]
        denominator = max(abs(threshold), 1e-9)
        raw = math.ceil(4 * (sigma / denominator) ** 2)
        return min(20, max(3, int(raw)))

    def _smooth_plan_cliff_bisect_step(self) -> None:
        if self._smooth_probe_queue:
            return
        if self._smooth_bracket_precision_reached():
            self._smooth_finalize("smooth_isotonic_cliff_precision_reached")
            return
        mid = self._smooth_cliff_bisect_midpoint()
        if mid is None:
            self._smooth_finalize("smooth_isotonic_cliff_precision_reached")
            return
        self._smooth_probe_queue.append(mid)

    def _smooth_cliff_bisect_midpoint(self) -> int | None:
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return None
        gap = self._smooth_infeasible_min - self._smooth_feasible_max
        if gap <= 1:
            return None
        mid = self._smooth_feasible_max + gap // 2
        if mid <= self._smooth_feasible_max:
            mid = self._smooth_feasible_max + 1
        if mid >= self._smooth_infeasible_min:
            mid = self._smooth_infeasible_min - 1
        if mid <= self._smooth_feasible_max or mid >= self._smooth_infeasible_min:
            return None
        return int(mid)

    def _smooth_check_cliff(self) -> bool:
        if not self.binding_constraint:
            return False
        raw_points: list[tuple[int, float]] = []
        for x in sorted(self._smooth_raw_probes):
            samples = [
                margin[self.binding_constraint]
                for margin in self._smooth_raw_probes[x]
                if self.binding_constraint in margin
            ]
            if samples:
                raw_points.append((x, sum(samples) / len(samples)))
        if len(raw_points) < 2:
            return False
        try:
            curve_fn, _ = _smooth_isotonic_fit(
                [point for point, _ in raw_points],
                [margin for _, margin in raw_points],
            )
        except (ValueError, RuntimeError):
            return False
        return _smooth_detect_cliff(
            raw_points,
            curve_fn,
            feasible_max=self._smooth_feasible_max,
            infeasible_min=self._smooth_infeasible_min,
            x_hi=self._smooth_hi,
            precision=_SMOOTH_PRECISION_DEFAULT,
        )

    def _smooth_bracket_precision_reached(self) -> bool:
        if self._smooth_feasible_max is None or self._smooth_infeasible_min is None:
            return False
        gap = self._smooth_infeasible_min - self._smooth_feasible_max
        if gap <= 1:
            return True
        return gap / max(self._smooth_infeasible_min, 1) < _SMOOTH_PRECISION_DEFAULT

    def _smooth_finalize(self, reason: str) -> None:
        if self._smooth_convergence_reason is None:
            self._smooth_convergence_reason = reason
        if self.boundary_type is None:
            self.boundary_type = "smooth"

    def _mt_detect_ordering(self) -> list[tuple[int, int]]:
        """Return ``(strict_idx, lenient_idx)`` pairs the oracle would infer.

        Tier A is strictly harder than tier B when both declare the same set of
        ``(metric_tag, stat)`` filter keys, every operator matches, and A's
        threshold is harder for that operator. Only the tiers' own filters
        participate; the shared SLA filters are identical for every tier and
        carry no ordering information.
        """
        pairs: list[tuple[int, int]] = []
        tiers = [self.tier_only_filters[label] for label in self.tier_labels]
        for strict_idx, strict_filters in enumerate(tiers):
            keys = {(f["metric"], f["stat"]) for f in strict_filters}
            for lenient_idx, lenient_filters in enumerate(tiers):
                if strict_idx == lenient_idx:
                    continue
                if {(f["metric"], f["stat"]) for f in lenient_filters} != keys:
                    continue
                lenient_by_key = {(f["metric"], f["stat"]): f for f in lenient_filters}
                if all(
                    self._mt_strictly_harder(
                        f, lenient_by_key[(f["metric"], f["stat"])]
                    )
                    for f in strict_filters
                ):
                    pairs.append((strict_idx, lenient_idx))
        return pairs

    @staticmethod
    def _mt_strictly_harder(strict: dict[str, Any], lenient: dict[str, Any]) -> bool:
        if strict["operator"] != lenient["operator"]:
            return False
        if strict["operator"] in _MULTI_TIER_HIGHER_IS_HARDER:
            return float(strict["threshold"]) > float(lenient["threshold"])
        if strict["operator"] in _MULTI_TIER_LOWER_IS_HARDER:
            return float(strict["threshold"]) < float(lenient["threshold"])
        return False

    def _mt_active_pairs(self) -> list[tuple[int, int]]:
        return [
            pair
            for pair in self._mt_ordering_pairs
            if pair not in self._mt_disabled_pairs
        ]

    def _mt_ask(self) -> dict[str, Any]:
        if self._mt_is_converged():
            raise PlannerProtocolError("search_complete", self._mt_convergence_reason)
        if self._mt_phase == "bracket":
            value = self._mt_next_value
        else:
            value = self._mt_allocator_probe()
            if value is None:
                value = self._mt_missing_bound_probe()
                if value is None:
                    self._mt_convergence_reason = "multi_tier_all_converged"
                    raise PlannerProtocolError(
                        "search_complete", self._mt_convergence_reason
                    )
        return {self.dimensions[0].path: value}

    def _mt_is_converged(self) -> bool:
        if self._mt_convergence_reason is not None:
            return True
        if self._mt_brackets and all(
            bracket.converged for bracket in self._mt_brackets
        ):
            self._mt_convergence_reason = "multi_tier_all_converged"
            return True
        return False

    def _mt_absorb(
        self, parameters: dict[str, Any], state: str, violations: Any
    ) -> None:
        """Evaluate every tier against one cell observation and advance the phase.

        Every tier reads the same observation, which is the sharing the oracle's
        `SharedObservationStore` provides. A tier is feasible when some trial of
        the cell satisfies every one of its constraints, not when the pooled map
        does (see `_cell_satisfies`).
        """
        value = int(parameters[self.dimensions[0].path])
        observed = violations if isinstance(violations, dict) else {}
        verdicts = [
            state == "complete" and self._mt_tier_feasible(observed, bracket)
            for bracket in self._mt_brackets
        ]
        for bracket, feasible in zip(self._mt_brackets, verdicts, strict=True):
            if bracket.converged:
                continue
            bracket.probe_count += 1
            self._mt_update_bracket(bracket, value, feasible, observed)
        self._mt_propagate_ordering(value, verdicts)
        self._mt_check_bracket_convergence()
        if self._mt_phase == "bracket":
            self._mt_advance_bracket_phase(value, verdicts)

    def _mt_tier_feasible(
        self, violations: dict[str, float | None], bracket: _TierBracket
    ) -> bool:
        return self._cell_satisfies(violations, bracket.filters)

    def _mt_update_bracket(
        self,
        bracket: _TierBracket,
        value: int,
        feasible: bool,
        violations: dict[str, float | None],
    ) -> None:
        """Latch one tier's bounds from a verdict, flagging contradictions."""
        if feasible:
            # A feasible verdict at or above the known failure point means the
            # SLA boundary is non-monotonic for this tier; the oracle keeps the
            # observation and only warns.
            if bracket.infeasible_min is not None and value >= bracket.infeasible_min:
                bracket.non_monotonic_warning = True
            if bracket.feasible_max is None or value > bracket.feasible_max:
                bracket.feasible_max = value
            return
        if bracket.feasible_max is not None and value <= bracket.feasible_max:
            bracket.non_monotonic_warning = True
        if bracket.infeasible_min is None or value < bracket.infeasible_min:
            bracket.infeasible_min = value
            # The oracle keeps the previous binding constraint when this
            # observation breaches no filter (a non-``complete`` outcome can
            # carry a fully satisfied map), so only a real breach replaces it.
            breach = self._mt_first_failing_constraint(violations, bracket)
            if breach is not None:
                bracket.binding_constraint = breach

    def _mt_first_failing_constraint(
        self, violations: dict[str, float | None], bracket: _TierBracket
    ) -> dict[str, Any] | None:
        """Echo the first filter (in effective order) this observation breaches.

        The oracle reports the mean observed statistic across successful
        trials; the helper only receives the pooled normalized violation, so
        the observed value is recovered from it: ``violation + threshold`` for
        ``lt``/``le`` and ``threshold - violation`` for ``gt``/``ge``. An
        equality violation is an absolute difference, so its sign — and
        therefore its observed value — is not recoverable; the positive branch
        is reported.
        """
        by_key = {
            constraint["key"]: constraint
            for constraint in (
                *self.tier_only_filters[bracket.label],
                *self.global_filters,
            )
        }
        for key in bracket.filters:
            violation = violations.get(key)
            if violation is not None and (
                float(violation) < 0.0
                if key in self.strict_constraints
                else float(violation) <= 0.0
            ):
                continue
            constraint = by_key[key]
            threshold = float(constraint["threshold"])
            observed = (
                None
                if violation is None
                else self._mt_observed(constraint, float(violation))
            )
            return {
                "metric_tag": constraint["metric"],
                "stat": constraint["stat"],
                "op": constraint["operator"],
                "threshold": threshold,
                "observed": observed,
            }
        return None

    @staticmethod
    def _mt_observed(constraint: dict[str, Any], violation: float) -> float:
        threshold = float(constraint["threshold"])
        if constraint["operator"] in {"lt", "le", "eq"}:
            return threshold + violation
        return threshold - violation

    def _mt_propagate_ordering(self, value: int, verdicts: list[bool]) -> None:
        """Propagate ordering inferences from this probe's verdicts.

        The oracle evaluates every tier against every probe, so an inferred
        bound is always one the tier already observed: a lenient tier's failure
        at ``value`` implies the stricter tier's failure at the same ``value``,
        which the stricter tier's own verdict already latched. That makes the
        *bound* redundant, but not the inference: when the stricter tier passes
        and the lenient tier fails at the same ``value``, the propagated
        ``feasible_max`` meets the lenient tier's own ``infeasible_min`` and
        ``_mt_check_contradiction`` disables the pair, which stops every later
        inference between the two. The propagation is therefore load-bearing,
        and is ported so the detector's semantics stay identical to the
        oracle's.
        """
        for index, feasible in enumerate(verdicts):
            if self._mt_brackets[index].converged:
                continue
            if feasible:
                self._mt_propagate_pass(index, value)
            else:
                self._mt_propagate_fail(index, value)

    def _mt_propagate_fail(self, failed_idx: int, value: int) -> None:
        """A lenient tier's failure implies the same failure for stricter tiers."""
        for strict_idx, lenient_idx in self._mt_active_pairs():
            if lenient_idx != failed_idx:
                continue
            bracket = self._mt_brackets[strict_idx]
            if bracket.converged:
                continue
            if bracket.infeasible_min is None or value < bracket.infeasible_min:
                bracket.infeasible_min = value
                self._mt_check_contradiction(strict_idx, lenient_idx)

    def _mt_propagate_pass(self, passed_idx: int, value: int) -> None:
        """A strict tier's pass implies the same pass for more lenient tiers."""
        for strict_idx, lenient_idx in self._mt_active_pairs():
            if strict_idx != passed_idx:
                continue
            bracket = self._mt_brackets[lenient_idx]
            if bracket.converged:
                continue
            if bracket.feasible_max is None or value > bracket.feasible_max:
                bracket.feasible_max = value
                self._mt_check_contradiction(strict_idx, lenient_idx)

    def _mt_check_contradiction(self, strict_idx: int, lenient_idx: int) -> None:
        """Disable an ordering pair whose inferred bounds contradict the evidence."""
        strict = self._mt_brackets[strict_idx]
        lenient = self._mt_brackets[lenient_idx]
        if (
            (
                strict.feasible_max is not None
                and lenient.infeasible_min is not None
                and strict.feasible_max >= lenient.infeasible_min
            )
            or (
                lenient.feasible_max is not None
                and lenient.infeasible_min is not None
                and lenient.feasible_max >= lenient.infeasible_min
            )
            or (
                strict.feasible_max is not None
                and strict.infeasible_min is not None
                and strict.feasible_max >= strict.infeasible_min
            )
        ):
            self._mt_disabled_pairs.add((strict_idx, lenient_idx))

    def _mt_check_bracket_convergence(self) -> None:
        for bracket in self._mt_brackets:
            if bracket.converged:
                continue
            if bracket.feasible_max is None or bracket.infeasible_min is None:
                continue
            if bracket.feasible_max >= bracket.infeasible_min:
                # Non-monotonic evidence contradicts the boundary: the oracle
                # clears the stale failure point and keeps searching.
                bracket.non_monotonic_warning = True
                bracket.infeasible_min = None
                bracket.binding_constraint = None
                continue
            gap = bracket.infeasible_min - bracket.feasible_max
            if gap <= 1:
                bracket.converged = True
                bracket.convergence_reason = "multi_tier_precision_reached"
            elif bracket.infeasible_min > 0:
                relative = gap / bracket.infeasible_min
                if relative < _MULTI_TIER_PRECISION_DEFAULT:
                    bracket.converged = True
                    bracket.convergence_reason = "multi_tier_precision_reached"

    def _mt_advance_bracket_phase(self, value: int, verdicts: list[bool]) -> None:
        if all(verdicts):
            self._mt_handle_all_pass(value)
            return
        if not any(bracket.feasible_max is not None for bracket in self._mt_brackets):
            # Nothing passed anywhere: no boundary exists inside the domain.
            for bracket in self._mt_brackets:
                if not bracket.converged:
                    bracket.converged = True
                    bracket.convergence_reason = "no_pass_in_range"
            self._mt_convergence_reason = "multi_tier_all_converged"
            return
        self._mt_phase = "bisect"

    def _mt_handle_all_pass(self, value: int) -> None:
        next_value = max(value * 2, value + 1)
        if next_value >= self._mt_hi:
            if value >= self._mt_hi:
                for bracket in self._mt_brackets:
                    if not bracket.converged:
                        bracket.feasible_max = (
                            self._mt_hi
                            if bracket.feasible_max is None
                            else max(bracket.feasible_max, self._mt_hi)
                        )
                        bracket.converged = True
                        bracket.convergence_reason = "no_failure_in_range"
                self._mt_convergence_reason = "multi_tier_all_converged"
                return
            self._mt_next_value = self._mt_hi
            return
        self._mt_next_value = next_value

    def _mt_allocator_probe(self) -> int | None:
        """Midpoint of the widest bracket across the non-converged tiers.

        The `None` re-check and the `gap <= 1` latch-and-recurse below are
        unreachable in this port — the `candidates` filter already excludes
        both, and `_mt_check_bracket_convergence` converges every `gap <= 1`
        bracket after each absorb. They are kept because they mirror the
        oracle's `ProbeAllocator.select_next_probe` exactly; do not delete them
        without also changing the oracle.
        """
        candidates = [
            bracket
            for bracket in self._mt_brackets
            if not bracket.converged
            and bracket.feasible_max is not None
            and bracket.infeasible_min is not None
            and bracket.infeasible_min > bracket.feasible_max
        ]
        if not candidates:
            return None
        widest = max(
            candidates,
            key=lambda bracket: bracket.infeasible_min - bracket.feasible_max,
        )
        feasible_max = widest.feasible_max
        infeasible_min = widest.infeasible_min
        if feasible_max is None or infeasible_min is None:
            return None
        gap = infeasible_min - feasible_max
        if gap <= 1:
            widest.converged = True
            widest.convergence_reason = "multi_tier_precision_reached"
            return self._mt_allocator_probe()
        return feasible_max + gap // 2

    def _mt_missing_bound_probe(self) -> int | None:
        """Probe toward the missing bound of a tier the allocator cannot bracket."""
        for bracket in self._mt_brackets:
            if bracket.converged:
                continue
            if bracket.feasible_max is not None and bracket.infeasible_min is None:
                candidate = min(bracket.feasible_max * 2, self._mt_hi)
                if candidate > bracket.feasible_max:
                    return candidate
                bracket.feasible_max = self._mt_hi
                bracket.converged = True
                bracket.convergence_reason = "no_failure_in_range"
                continue
            if bracket.infeasible_min is not None and bracket.feasible_max is None:
                candidate = max(bracket.infeasible_min // 2, self._mt_lo)
                if candidate < bracket.infeasible_min:
                    return candidate
        return None


class PlannerShim:
    """One persistent, closed planner/v2 session."""

    def __init__(self) -> None:
        self._session_id: str | None = None
        self._planner: str | None = None
        self._dimensions: tuple[Dimension, ...] = ()
        self._objectives: tuple[str, ...] = ()
        self._constraints: tuple[str, ...] = ()
        self._constraint_schema: tuple[dict[str, Any], ...] = ()
        self._study: Any = None
        self._scipy_policy: _ScipyPolicy | None = None
        self._pending: str | None = None
        self._pending_parameters: dict[str, Any] | None = None
        self._pending_optuna_trial: Any = None
        self._restoring = False
        self._closed = False
        self._terminator: Any = None
        self._terminator_reason: str | None = None
        self._convergence_policy: _ConvergencePolicy | None = None
        self._completed_trials = 0
        self._history: list[dict[str, Any]] = []
        #: Native cell verdict per `_history` entry (some trial met every SLA filter).
        self._feasible_history: list[bool] = []
        self._seen_trial_ids: set[str] = set()

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "init":
            return self._initialize(request)
        if self._session_id is None:
            raise PlannerProtocolError(
                "invalid_state", "init must be the first request"
            )
        self._validate_session_request(request, op)
        if self._closed:
            raise PlannerProtocolError("invalid_state", "shutdown is terminal")
        if op == "ask":
            return self._ask(request)
        if op == "tell":
            return self._tell(request)
        if op == "restore_begin":
            return self._restore_begin(request)
        if op == "restore_trial":
            return self._restore_trial(request)
        if op == "restore_complete":
            return self._restore_complete(request)
        if op == "shutdown":
            _expect_exact(
                request, {"protocol_version", "op", "request_id", "session_id"}
            )
            if self._pending is not None or self._restoring:
                raise PlannerProtocolError(
                    "invalid_state", "shutdown requires no restore or pending trial"
                )
            self._closed = True
            return self._ack(request)
        raise PlannerProtocolError("invalid_request", "op is unsupported")

    def _initialize(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._session_id is not None:
            raise PlannerProtocolError("invalid_state", "init is only legal once")
        _expect_exact(
            request,
            {
                "protocol_version",
                "op",
                "request_id",
                "session_id",
                "planner",
                "planner_config",
                "seed",
                "dimensions",
                "observation_schema",
            },
        )
        self._validate_version(request)
        request_id = _require_string(request["request_id"], "request_id")
        self._session_id = _require_string(request["session_id"], "session_id")
        self._planner = _require_string(request["planner"], "planner")
        if self._planner not in _SUPPORTED_PLANNERS:
            raise PlannerProtocolError("unsupported_planner", "planner is not bundled")
        if (
            isinstance(request["seed"], bool)
            or not isinstance(request["seed"], int)
            or not 0 <= request["seed"] < 2**64
        ):
            raise PlannerProtocolError(
                "invalid_request", "seed must be an unsigned 64-bit integer"
            )
        dimensions = request["dimensions"]
        if not isinstance(dimensions, list) or not dimensions:
            raise PlannerProtocolError(
                "invalid_request", "dimensions must be a non-empty array"
            )
        self._dimensions = tuple(Dimension.parse(raw) for raw in dimensions)
        if len({dimension.path for dimension in self._dimensions}) != len(
            self._dimensions
        ):
            raise PlannerProtocolError(
                "invalid_request", "dimension paths must be unique"
            )
        schema = request["observation_schema"]
        if not isinstance(schema, dict):
            raise PlannerProtocolError(
                "invalid_request", "observation_schema must be an object"
            )
        _expect_exact(schema, {"objectives", "constraints"})
        objectives = schema["objectives"]
        if not isinstance(objectives, list) or not objectives:
            raise PlannerProtocolError(
                "invalid_request", "objectives must be a non-empty array"
            )
        names: list[str] = []
        for objective in objectives:
            if not isinstance(objective, dict):
                raise PlannerProtocolError(
                    "invalid_request", "objective must be an object"
                )
            _expect_exact(
                objective, {"name", "metric", "stat", "direction", "threshold"}
            )
            names.append(_require_string(objective["name"], "objective.name"))
            metric = _require_string(objective["metric"], "objective.metric")
            stat = _require_string(objective["stat"], "objective.stat")
            if objective["name"] != f"{metric}:{stat}":
                raise PlannerProtocolError(
                    "invalid_request", "objective.name must be canonical metric:stat"
                )
            if objective["direction"] not in {"maximize", "minimize"}:
                raise PlannerProtocolError(
                    "invalid_request", "objective.direction is invalid"
                )
            if objective["threshold"] is not None:
                _require_finite_number(objective["threshold"], "objective.threshold")
        constraints = schema["constraints"]
        if not isinstance(constraints, list):
            raise PlannerProtocolError(
                "invalid_request", "constraints must be an array"
            )
        constraint_keys: list[str] = []
        for constraint in constraints:
            if not isinstance(constraint, dict):
                raise PlannerProtocolError(
                    "invalid_request", "constraint must be an object"
                )
            _expect_exact(
                constraint,
                {"key", "metric", "stat", "operator", "threshold", "tier"},
            )
            constraint_keys.append(_require_string(constraint["key"], "constraint.key"))
            _require_string(constraint["metric"], "constraint.metric")
            _require_string(constraint["stat"], "constraint.stat")
            if constraint["operator"] not in {"lt", "le", "gt", "ge", "eq"}:
                raise PlannerProtocolError(
                    "invalid_request", "constraint.operator is invalid"
                )
            _require_finite_number(constraint["threshold"], "constraint.threshold")
            if constraint["tier"] is not None:
                _require_string(constraint["tier"], "constraint.tier")
        self._objectives = tuple(names)
        self._constraints = tuple(constraint_keys)
        self._constraint_schema = tuple(constraints)
        if len(set(self._objectives)) != len(self._objectives):
            raise PlannerProtocolError(
                "invalid_request", "objective names must be unique"
            )
        if len(set(self._constraints)) != len(self._constraints):
            raise PlannerProtocolError(
                "invalid_request", "constraint keys must be unique"
            )
        if self._planner == "optuna":
            try:
                (
                    self._study,
                    self._terminator,
                    self._terminator_reason,
                    self._convergence_policy,
                ) = _create_optuna_study(
                    request["planner_config"],
                    request["seed"],
                    self._dimensions,
                    self._objectives,
                    schema["objectives"],
                    bool(self._constraints),
                )
            except PlannerProtocolError:
                raise
            except ValueError as error:
                # Third-party text and subclass names may contain arbitrary
                # values; use the fixed caught class to bound and redact both.
                print(
                    "Optuna initialization failed: ValueError (details redacted)",
                    file=sys.stderr,
                )
                raise PlannerProtocolError(
                    "invalid_request", "Optuna rejected planner initialization"
                ) from error
        else:
            self._scipy_policy = _ScipyPolicy(
                self._planner,
                request["planner_config"],
                request["seed"],
                self._dimensions,
                self._objectives,
                self._constraint_schema,
            )
        effective_sampler = (
            type(self._study.sampler).__name__
            if self._planner == "optuna" and self._study is not None
            else self._planner
        )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "op": "ready",
            "request_id": request_id,
            "session_id": self._session_id,
            "build_identity": _build_identity(),
            "dependencies": _dependency_versions(effective_sampler),
        }

    def _validate_session_request(self, request: dict[str, Any], op: Any) -> None:
        if not isinstance(op, str):
            raise PlannerProtocolError("invalid_request", "op is required")
        self._validate_version(request)
        if request.get("session_id") != self._session_id:
            raise PlannerProtocolError(
                "invalid_session", "session_id does not match initialized session"
            )
        _require_string(request.get("request_id"), "request_id")

    @staticmethod
    def _validate_version(request: dict[str, Any]) -> None:
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise PlannerProtocolError(
                "unsupported_version", "unsupported planner protocol version"
            )

    def _ask(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(
            request, {"protocol_version", "op", "request_id", "session_id", "trial_id"}
        )
        if self._restoring or self._pending is not None:
            raise PlannerProtocolError(
                "invalid_state", "ask requires no restore or pending trial"
            )
        trial_id = _require_string(request["trial_id"], "trial_id")
        if trial_id in self._seen_trial_ids:
            raise PlannerProtocolError("invalid_request", "trial_id must be unique")
        if self._scipy_policy is None:
            if self._convergence_policy is not None:
                reason = self._convergence_policy.completion_reason(
                    self._history, self._feasible_history
                )
                if reason is not None:
                    return self._response(request, "search_complete", reason=reason)
            if self._terminator is not None and self._completed_trials >= 2:
                try:
                    if self._terminator.should_terminate(study=self._study):
                        return self._response(
                            request,
                            "search_complete",
                            reason=self._terminator_reason,
                        )
                except Exception as error:  # pragma: no cover - dependency-specific
                    print(
                        f"Optuna terminator raised {error!r}; continuing search",
                        file=sys.stderr,
                    )
            trial, candidate = _generate_candidate(self._study, self._dimensions)
        else:
            trial = None
            try:
                candidate = self._scipy_policy.ask()
            except PlannerProtocolError as error:
                if error.code != "search_complete":
                    raise
                return self._response(
                    request,
                    "search_complete",
                    reason=error.message,
                    **self._scipy_policy.boundary_fields(),
                )
        self._pending = trial_id
        self._pending_parameters = candidate
        self._pending_optuna_trial = trial
        return self._response(
            request, "suggestion", trial_id=trial_id, parameters=candidate
        )

    def _tell(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(
            request,
            {
                "protocol_version",
                "op",
                "request_id",
                "session_id",
                "trial_id",
                "state",
                "objectives",
                "constraint_violations",
                "trial_constraint_violations",
            },
        )
        trial_id = _require_string(request["trial_id"], "trial_id")
        if self._pending != trial_id:
            raise PlannerProtocolError(
                "invalid_state", "tell must match the one pending trial"
            )
        self._validate_terminal(request)
        if self._pending_parameters is None:
            raise PlannerProtocolError(
                "invalid_state", "pending trial has no parameters"
            )
        if self._scipy_policy is None:
            _record_optuna_terminal(
                self._study,
                self._pending_optuna_trial,
                request,
                self._objectives,
                self._constraints,
                self._history,
            )
        else:
            self._scipy_policy.tell(
                self._pending_parameters,
                request["state"],
                request["objectives"],
                request["constraint_violations"],
                request["trial_constraint_violations"],
            )
        if request["state"] == "complete":
            self._completed_trials += 1
        # The recovery digest covers the pooled terminal and the per-trial
        # maps the cell verdict was derived from.
        self._history.append(
            {
                key: request[key]
                for key in (
                    "trial_id",
                    "state",
                    "objectives",
                    "constraint_violations",
                    "trial_constraint_violations",
                )
            }
            | {"parameters": self._pending_parameters}
        )
        self._feasible_history.append(self._cell_is_feasible(request))
        self._seen_trial_ids.add(trial_id)
        self._pending = None
        self._pending_parameters = None
        self._pending_optuna_trial = None
        return self._ack(request, trial_id=trial_id)

    def _restore_begin(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(request, {"protocol_version", "op", "request_id", "session_id"})
        if self._pending is not None or self._restoring:
            raise PlannerProtocolError(
                "invalid_state", "restore_begin requires no pending trial"
            )
        self._restoring = True
        return self._ack(request)

    def _restore_trial(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(
            request,
            {
                "protocol_version",
                "op",
                "request_id",
                "session_id",
                "trial_id",
                "state",
                "parameters",
                "objectives",
                "constraint_violations",
                "trial_constraint_violations",
            },
        )
        if not self._restoring:
            raise PlannerProtocolError(
                "invalid_state", "restore_trial requires restore_begin"
            )
        trial_id = _require_string(request["trial_id"], "trial_id")
        if trial_id in self._seen_trial_ids:
            raise PlannerProtocolError(
                "invalid_request", "restore trial_id must be unique"
            )
        self._validate_parameters(request["parameters"])
        self._validate_terminal(request)
        # Recovery executes precisely the live ask/tell path, including RNG,
        # queue pops, fit counters, convergence and non-monotonic tier latches.
        # No parallel reconstruction algorithm is allowed to drift from it.
        self._restoring = False
        try:
            suggestion = self._ask(
                {
                    key: request[key]
                    for key in (
                        "protocol_version",
                        "request_id",
                        "session_id",
                        "trial_id",
                    )
                }
                | {"op": "ask"}
            )
            if suggestion["op"] != "suggestion" or _candidate_fingerprint(
                suggestion["parameters"]
            ) != _candidate_fingerprint(request["parameters"]):
                # Resume is a fail-closed integrity contract: a journal that
                # the seeded live path does not regenerate is never absorbed.
                raise PlannerProtocolError(
                    "history_mismatch",
                    "durable trial parameters do not match seeded planner "
                    "replay: the journal does not reproduce under this planner "
                    "build, seed and configuration, so the search cannot resume "
                    "deterministically; start a new search, or resume with the "
                    "planner build and dependency versions that recorded it",
                )
            self._tell(
                {key: value for key, value in request.items() if key != "parameters"}
                | {"op": "tell"}
            )
        finally:
            self._restoring = True
        return self._ack(request, trial_id=trial_id)

    def _restore_complete(self, request: dict[str, Any]) -> dict[str, Any]:
        _expect_exact(request, {"protocol_version", "op", "request_id", "session_id"})
        if not self._restoring:
            raise PlannerProtocolError(
                "invalid_state", "restore_complete requires restore_begin"
            )
        self._restoring = False
        return self._response(
            request, "restore_complete", history_digest=_history_digest(self._history)
        )

    def _validate_parameters(self, parameters: Any) -> None:
        if not isinstance(parameters, dict) or set(parameters) != {
            dimension.path for dimension in self._dimensions
        }:
            raise PlannerProtocolError(
                "invalid_request",
                "parameters must exactly match initialized dimensions",
            )
        for dimension in self._dimensions:
            dimension.validate(parameters[dimension.path])

    def _validate_terminal(self, request: dict[str, Any]) -> None:
        state = request["state"]
        if state not in {"complete", "failed", "pruned"}:
            raise PlannerProtocolError("invalid_request", "terminal state is invalid")
        objectives = request["objectives"]
        constraints = request["constraint_violations"]
        trials = request["trial_constraint_violations"]
        if state != "complete":
            if objectives is not None or constraints is not None or trials is not None:
                raise PlannerProtocolError(
                    "invalid_request", "failed/pruned outcomes carry no observations"
                )
            return
        self._validate_trial_constraints(trials)
        if not isinstance(objectives, dict) or set(objectives) != set(self._objectives):
            raise PlannerProtocolError(
                "invalid_request", "objectives must exactly match observation schema"
            )
        if not isinstance(constraints, dict) or set(constraints) != set(
            self._constraints
        ):
            raise PlannerProtocolError(
                "invalid_request", "constraints must exactly match observation schema"
            )
        for key, value in objectives.items():
            _require_finite_number(value, f"objectives.{key}")
        for key, value in constraints.items():
            if value is not None:
                _require_finite_number(value, f"constraint_violations.{key}")

    def _validate_trial_constraints(self, trials: Any) -> None:
        if not isinstance(trials, list) or not trials:
            raise PlannerProtocolError(
                "invalid_request",
                "trial_constraint_violations must be a non-empty array",
            )
        for trial in trials:
            if not isinstance(trial, dict) or set(trial) != set(self._constraints):
                raise PlannerProtocolError(
                    "invalid_request",
                    "trial_constraint_violations must exactly match observation schema",
                )
            for key, value in trial.items():
                if value is not None:
                    _require_finite_number(value, f"trial_constraint_violations.{key}")

    def _cell_is_feasible(self, request: dict[str, Any]) -> bool:
        """The cell verdict: some trial satisfied every SLA filter.

        `outcome:` constraints are a BO-scoring gate and never part of it.
        """
        if request["state"] != "complete":
            return False
        sla = [
            constraint
            for constraint in self._constraint_schema
            if not constraint["key"].startswith(_OUTCOME_KEY_PREFIX)
        ]
        return _any_trial_satisfies(request["trial_constraint_violations"], sla)

    def _ack(
        self, request: dict[str, Any], trial_id: str | None = None
    ) -> dict[str, Any]:
        return self._response(request, "acknowledged", trial_id=trial_id)

    def _response(
        self, request: dict[str, Any], op: str, **fields: Any
    ) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "op": op,
            "request_id": request["request_id"],
            "session_id": self._session_id,
            **fields,
        }


def _candidate_fingerprint(candidate: dict[str, Any]) -> str:
    return json.dumps(candidate, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _create_optuna_study(
    planner_config: Any,
    seed: int,
    dimensions: tuple[Dimension, ...],
    objectives: tuple[str, ...],
    raw_objectives: Any,
    constrained: bool,
) -> tuple[Any, Any, str | None, _ConvergencePolicy]:
    """Create the explicitly configured Optuna policy or fail before asking."""
    if not isinstance(planner_config, dict):
        raise PlannerProtocolError(
            "invalid_request", "planner_config must be an object"
        )
    _expect_required_and_allowed(
        planner_config,
        {"sampler", "n_initial_points"},
        {
            "sampler",
            "n_initial_points",
            "implicit_sampler",
            "acquisition",
            "terminator",
            "plateau_window",
            "plateau_threshold",
            "improvement_patience",
            "objective_pooling",
            "constraint_mode",
        },
    )
    sampler_name = _require_string(planner_config["sampler"], "planner_config.sampler")
    n_initial_points = planner_config["n_initial_points"]
    if (
        isinstance(n_initial_points, bool)
        or not isinstance(n_initial_points, int)
        or n_initial_points < 1
    ):
        raise PlannerProtocolError(
            "invalid_request",
            "planner_config.n_initial_points must be a positive integer",
        )
    try:
        import optuna
    except ImportError as error:
        raise PlannerProtocolError(
            "dependency_unavailable", "Optuna is not installed"
        ) from error

    def constraints_func(trial: Any) -> tuple[float, ...]:
        values = trial.system_attrs.get("aiperf_constraint_violations")
        if not isinstance(values, list):
            return ()
        # Optuna's constraints callback accepts only finite numerics a
        # surrogate can fit. Missingness stays visible in our own attribute
        # (and in the protocol history); the sampler sees the oracle's finite
        # `_UNMEASURABLE_VIOLATION`, which steers it away from the point.
        return tuple(
            _UNMEASURABLE_VIOLATION if value is None else float(value)
            for value in values
        )

    sampler_kwargs: dict[str, Any] = {
        "seed": seed & 0xFFFFFFFF,
        "n_startup_trials": n_initial_points,
    }
    if constrained:
        sampler_kwargs["constraints_func"] = constraints_func
    implicit_sampler = planner_config.get("implicit_sampler", False)
    if not isinstance(implicit_sampler, bool):
        raise PlannerProtocolError(
            "invalid_request", "planner_config.implicit_sampler must be boolean"
        )
    acquisition = planner_config.get("acquisition")
    if acquisition is not None and not isinstance(acquisition, str):
        raise PlannerProtocolError(
            "invalid_request", "planner_config.acquisition must be a string"
        )
    single_acquisitions = {"logei", "qlogei", "qnei", "qlognei"}
    multi_acquisitions = {"qehvi", "qnehvi", "qlognehvi"}
    if acquisition is not None:
        if acquisition not in single_acquisitions | multi_acquisitions:
            raise PlannerProtocolError(
                "invalid_request", "planner_config.acquisition is unsupported"
            )
        if sampler_name != "botorch":
            raise PlannerProtocolError(
                "invalid_request", "planner_config.acquisition requires botorch"
            )
        if (acquisition in single_acquisitions) != (len(objectives) == 1):
            raise PlannerProtocolError(
                "invalid_request",
                "planner_config.acquisition does not match objective count",
            )
    terminator = _require_string(
        planner_config.get("terminator", "none"), "planner_config.terminator"
    )
    if terminator not in {"none", "regret", "emmr"}:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.terminator is unsupported"
        )
    plateau_window = planner_config.get("plateau_window", 8)
    if (
        isinstance(plateau_window, bool)
        or not isinstance(plateau_window, int)
        or plateau_window < 2
    ):
        raise PlannerProtocolError(
            "invalid_request", "planner_config.plateau_window must be an integer >= 2"
        )
    plateau_threshold = _require_finite_number(
        planner_config.get("plateau_threshold", 0.01),
        "planner_config.plateau_threshold",
    )
    if plateau_threshold <= 0:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.plateau_threshold must be positive"
        )
    improvement_patience = planner_config.get("improvement_patience", 10)
    if (
        isinstance(improvement_patience, bool)
        or not isinstance(improvement_patience, int)
        or improvement_patience < 2
    ):
        raise PlannerProtocolError(
            "invalid_request",
            "planner_config.improvement_patience must be an integer >= 2",
        )
    objective_pooling = _require_string(
        planner_config.get("objective_pooling", "mean"),
        "planner_config.objective_pooling",
    )
    if objective_pooling not in {"mean", "pooled"}:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.objective_pooling is unsupported"
        )
    constraint_mode = _require_string(
        planner_config.get("constraint_mode", "penalty"),
        "planner_config.constraint_mode",
    )
    if constraint_mode not in {"penalty", "eic"}:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.constraint_mode is unsupported"
        )
    if sampler_name == "tpe":
        sampler = optuna.samplers.TPESampler(**sampler_kwargs)
    elif sampler_name == "gp":
        sampler = optuna.samplers.GPSampler(**sampler_kwargs)
    elif sampler_name == "botorch":
        try:
            import botorch  # noqa: F401
            from optuna_integration import BoTorchSampler

            candidates_func = None
            reference_point = [
                (
                    None
                    if objective["threshold"] is None
                    else (
                        -float(objective["threshold"])
                        if objective["direction"] == "minimize"
                        else float(objective["threshold"])
                    )
                )
                for objective in raw_objectives
            ]
            if acquisition is not None or (
                len(objectives) > 1
                and any(threshold is not None for threshold in reference_point)
            ):
                from aiperf.planner_botorch import resolve_candidates_func

                candidates_func = resolve_candidates_func(
                    acquisition, len(objectives), reference_point
                )

            sampler = BoTorchSampler(**sampler_kwargs, candidates_func=candidates_func)
        except (ImportError, ModuleNotFoundError) as error:
            if not implicit_sampler:
                raise PlannerProtocolError(
                    "dependency_unavailable",
                    "explicit BoTorch sampler is not installed",
                ) from error
            print(
                "implicit BoTorch sampler is unavailable; falling back to TPE",
                file=sys.stderr,
            )
            sampler = optuna.samplers.TPESampler(**sampler_kwargs)
    else:
        raise PlannerProtocolError(
            "invalid_request", "planner_config.sampler is unsupported"
        )
    directions = [objective["direction"] for objective in raw_objectives]
    terminator_policy, terminator_reason = _build_optuna_terminator(terminator)
    return (
        optuna.create_study(directions=directions, sampler=sampler),
        terminator_policy,
        terminator_reason,
        _ConvergencePolicy(
            plateau_window=plateau_window,
            plateau_threshold=plateau_threshold,
            improvement_patience=improvement_patience,
            objective_names=objectives,
            directions=tuple(directions),
            thresholds=tuple(
                None
                if objective["threshold"] is None
                else float(objective["threshold"])
                for objective in raw_objectives
            ),
            n_initial_points=n_initial_points,
        ),
    )


def _build_optuna_terminator(mode: str) -> tuple[Any, str | None]:
    if mode == "none":
        return None, None
    try:
        from optuna.terminator import EMMREvaluator, RegretBoundEvaluator, Terminator
    except ImportError as error:
        raise PlannerProtocolError(
            "dependency_unavailable", "configured Optuna terminator is unavailable"
        ) from error
    if mode == "regret":
        return (
            Terminator(improvement_evaluator=RegretBoundEvaluator()),
            "posterior_regret_bound",
        )
    if mode == "emmr":
        return Terminator(improvement_evaluator=EMMREvaluator()), "emmr"
    raise PlannerProtocolError("invalid_request", "unsupported Optuna terminator")


def _suggest_parameters(
    trial: Any, dimensions: tuple[Dimension, ...]
) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    for dimension in dimensions:
        if dimension.kind == "int":
            if dimension.lo is None or dimension.hi is None:
                raise PlannerProtocolError(
                    "invalid_state", "integer dimension has no bounds"
                )
            parameters[dimension.path] = trial.suggest_int(
                dimension.path, int(dimension.lo), int(dimension.hi), log=dimension.log
            )
        elif dimension.kind == "float":
            if dimension.lo is None or dimension.hi is None:
                raise PlannerProtocolError(
                    "invalid_state", "float dimension has no bounds"
                )
            parameters[dimension.path] = trial.suggest_float(
                dimension.path, dimension.lo, dimension.hi, log=dimension.log
            )
        else:
            parameters[dimension.path] = trial.suggest_categorical(
                dimension.path, dimension.values
            )
    return parameters


def _failure_sentinel_vector(
    study: Any, objectives: tuple[str, ...], history: list[dict[str, Any]]
) -> list[float]:
    """Finite worse-than-worst objective vector for an iteration without data.

    Mirrors `OptunaSearchPlanner._failure_sentinel_vector`: per objective, a
    value strictly worse than any completed observation so far (the worst plus
    a 10%-or-1.0 margin in the worse direction), or `+/- 1e6` before any
    history exists.  Telling Optuna a failed point as a bad completed one,
    instead of `TrialState.FAIL`, lets the sampler learn to avoid the region.
    """
    import optuna

    sentinels: list[float] = []
    for index, name in enumerate(objectives):
        maximize = study.directions[index] == optuna.study.StudyDirection.MAXIMIZE
        prior = [
            float(item["objectives"][name])
            for item in history
            if item["state"] == "complete"
            and isinstance(item["objectives"], dict)
            and math.isfinite(float(item["objectives"][name]))
        ]
        if not prior:
            sentinels.append(
                -_NO_DATA_SENTINEL_LOSS if maximize else _NO_DATA_SENTINEL_LOSS
            )
        elif maximize:
            worst = min(prior)
            sentinels.append(worst - max(abs(worst) * 0.1, 1.0))
        else:
            worst = max(prior)
            sentinels.append(worst + max(abs(worst) * 0.1, 1.0))
    return sentinels


def _record_optuna_terminal(
    study: Any,
    trial: Any,
    request: dict[str, Any],
    objectives: tuple[str, ...],
    constraints: tuple[str, ...],
    history: list[dict[str, Any]],
) -> None:
    """Finish the outstanding Optuna trial with its exact native observation.

    `history` is the terminal history recorded before this trial; a failed
    trial reads it for the worse-than-worst sentinel.
    """
    if trial is None:
        raise PlannerProtocolError(
            "invalid_state", "pending Optuna trial is unavailable"
        )
    if request["state"] == "complete":
        violations = request["constraint_violations"]
        if constraints:
            study._storage.set_trial_system_attr(
                trial._trial_id,
                "aiperf_constraint_violations",
                [violations[key] for key in constraints],
            )
        study.tell(trial, [request["objectives"][key] for key in objectives])
    elif request["state"] == "failed":
        # An iteration with no usable observation is still a point the sampler
        # must learn about: every constraint reads as unmeasurable and every
        # objective as worse than anything seen, both finite.
        if constraints:
            study._storage.set_trial_system_attr(
                trial._trial_id,
                "aiperf_constraint_violations",
                [None] * len(constraints),
            )
        study.tell(trial, _failure_sentinel_vector(study, objectives, history))
    else:
        import optuna

        study.tell(trial, state=optuna.trial.TrialState.PRUNED)


def _generate_candidate(
    study: Any, dimensions: tuple[Dimension, ...]
) -> tuple[Any, dict[str, Any]]:
    """Ask the study and materialize its suggestion under one translation.

    Optuna samples lazily at suggest time, so candidate-generation failures
    can surface from either call; both the live-ask and history-replay paths
    go through here so a failure becomes a bounded protocol diagnostic instead
    of an uncaught helper exit.
    """
    from aiperf.planner_botorch import MissingConstraintDataError

    try:
        trial = study.ask()
        candidate = _suggest_parameters(trial, dimensions)
    except PlannerProtocolError:
        raise
    except MissingConstraintDataError as error:
        # Shim-owned refusal: the message is fixed-shape and carries no
        # reported values or keys, so it is safe to surface as the protocol
        # diagnostic. Only the joint qLogNEI fit refuses; the hypervolume path
        # fits objectives-only GPs and never aborts.
        raise PlannerProtocolError(
            "candidate_generation_failed",
            "candidate generation refused: no completed trial reported finite "
            "values for every constraint; the joint constrained fit needs at "
            "least one completed trial that reports finite values for all of "
            "them together before the acquisition can run",
        ) from error
    except Exception as error:
        # The stderr label is a fixed mapping of the caught hierarchy — never
        # type(error).__name__, whose subclass names are arbitrary unbounded
        # text that could echo values or forge log lines. The protocol
        # diagnostic stays static (same contract as the initialization
        # failure translation).
        if isinstance(error, ValueError):
            label = "ValueError"
        elif isinstance(error, RuntimeError):
            label = "RuntimeError"
        else:
            label = "Exception"
        print(
            f"Optuna candidate generation failed: {label} (details redacted)",
            file=sys.stderr,
        )
        raise PlannerProtocolError(
            "candidate_generation_failed",
            "candidate generation failed in the Optuna/BoTorch stack; the "
            "helper stderr names a fixed exception-class label (details "
            "redacted)",
        ) from error
    return trial, candidate


def _canonical_digest_json(value: Any) -> bytes:
    """Digest JSON v1 shared with the native planner protocol (not frame JSON)."""

    def encode(item: Any) -> str:
        if item is None:
            return "null"
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, int):
            return str(item)
        if isinstance(item, float):
            if not math.isfinite(item):
                raise PlannerProtocolError("invalid_json", "non-finite digest number")
            mantissa, exponent = format(item, ".16e").split("e")
            return f"{mantissa}e{int(exponent)}"
        if isinstance(item, str):
            # Digest v1 pins the stdlib encoder's exact string escaping and errors.
            return json.dumps(item, ensure_ascii=False, separators=(",", ":"))  # noqa: TID251
        if isinstance(item, list):
            return "[" + ",".join(encode(entry) for entry in item) + "]"
        if isinstance(item, dict):
            return (
                "{"
                + ",".join(
                    encode(key) + ":" + encode(item[key]) for key in sorted(item)
                )
                + "}"
            )
        raise PlannerProtocolError("invalid_json", "unsupported digest value")

    return encode(value).encode("utf-8")


def _history_digest(history: list[dict[str, Any]]) -> str:
    return f"sha256:{hashlib.sha256(_canonical_digest_json(history)).hexdigest()}"


def _policy_source_digests() -> dict[str, str | None]:
    """SHA-256 of every bundled policy source this helper executes, by module.

    The shim lazily imports its BoTorch acquisition policy, so the identity
    must cover that module too: a resumed search must not replay history
    produced under different acquisition code. The module is located exactly
    as the lazy import resolves it; an absent module is recorded as absent
    rather than skipped, so its later appearance also changes the identity.
    """
    digests: dict[str, str | None] = {
        "aiperf.planner_shim": hashlib.sha256(
            Path(__file__).resolve().read_bytes()
        ).hexdigest()
    }
    for module in _LAZY_POLICY_MODULES:
        spec = importlib.util.find_spec(module)
        origin = None if spec is None else spec.origin
        digests[module] = (
            None
            if origin is None
            else hashlib.sha256(Path(origin).resolve().read_bytes()).hexdigest()
        )
    return digests


def _build_identity() -> str:
    """Content identity of the exact policy sources, with no wildcard fallback."""
    digest = hashlib.sha256(
        _canonical_digest_json(_policy_source_digests())
    ).hexdigest()
    return f"aiperf-planner-shim/4:sha256:{digest}"


def _dependency_versions(effective_sampler: str) -> dict[str, str]:
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "machine": platform.machine(),
        "effective_sampler": effective_sampler,
        "digest_json": "1",
        "policy": "3",
    }
    for package in (
        "optuna",
        "scipy",
        "numpy",
        "torch",
        "botorch",
        "gpytorch",
        "optuna-integration",
        "linear-operator",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def main() -> None:
    """Serve one bounded line-delimited planner/v2 session on stdio."""
    shim = PlannerShim()
    input_buffer = sys.stdin.buffer
    output = sys.stdout.buffer
    while True:
        line = input_buffer.readline(MAX_FRAME_BYTES + 2)
        if not line:
            return
        request_id = ""
        session_id = ""
        is_terminal_frame_error = False
        try:
            if not line.endswith(b"\n"):
                is_terminal_frame_error = True
                raise PlannerProtocolError(
                    "frame_too_large", "planner frame exceeds 1048576 bytes"
                )
            request = _decode_frame(line[:-1])
            request_id = (
                request.get("request_id", "")
                if isinstance(request.get("request_id"), str)
                else ""
            )
            session_id = (
                request.get("session_id", "")
                if isinstance(request.get("session_id"), str)
                else ""
            )
            response = shim.handle(request)
        except PlannerProtocolError as error:
            response = {
                "protocol_version": PROTOCOL_VERSION,
                "op": "error",
                "request_id": request_id,
                "session_id": session_id,
                "code": error.code,
                "message": error.message,
            }
        encoded = json.dumps(
            response, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        if len(encoded) > MAX_FRAME_BYTES:
            return
        output.write(encoded + b"\n")
        output.flush()
        if is_terminal_frame_error:
            return


if __name__ == "__main__":
    main()
