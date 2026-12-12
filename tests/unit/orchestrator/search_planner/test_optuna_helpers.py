# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for pure Optuna helper functions that do not require optional deps."""

from __future__ import annotations

import math
import warnings

import pytest
from scipy.stats import qmc

from aiperf.common.enums import OptimizationDirection
from aiperf.config.sweep import AdaptiveSearchSweep, Objective
from aiperf.config.sweep.adaptive import SearchSpaceDimension
from aiperf.orchestrator.search_planner._optuna_helpers import (
    derive_reference_point,
    sobol_initial_points,
)


def test_reference_point_uses_explicit_thresholds_when_set() -> None:
    objectives = [
        Objective(
            metric="a",
            direction=OptimizationDirection.MAXIMIZE,
            threshold=10.0,
        ),
        Objective(
            metric="b",
            direction=OptimizationDirection.MINIMIZE,
            threshold=200.0,
        ),
    ]
    rp = derive_reference_point(objectives, observed=[])
    assert rp == [10.0, 200.0]


def test_reference_point_auto_derives_from_observations_when_threshold_none() -> None:
    objectives = [
        Objective(metric="a", direction=OptimizationDirection.MAXIMIZE),
        Objective(metric="b", direction=OptimizationDirection.MINIMIZE),
    ]
    observed = [[10.0, 50.0], [20.0, 100.0], [15.0, 75.0]]
    rp = derive_reference_point(objectives, observed=observed)
    assert rp[0] == pytest.approx(9.5)
    assert rp[1] == pytest.approx(105.0)


def test_reference_point_mixed_explicit_and_auto() -> None:
    objectives = [
        Objective(
            metric="a",
            direction=OptimizationDirection.MAXIMIZE,
            threshold=5.0,
        ),
        Objective(metric="b", direction=OptimizationDirection.MINIMIZE),
    ]
    observed = [[10.0, 50.0], [20.0, 100.0]]
    rp = derive_reference_point(objectives, observed=observed)
    assert rp[0] == 5.0
    assert rp[1] == pytest.approx(105.0)


def test_reference_point_raises_when_no_threshold_and_no_observations() -> None:
    objectives = [
        Objective(metric="a", direction=OptimizationDirection.MAXIMIZE),
    ]
    with pytest.raises(ValueError, match="no threshold set"):
        derive_reference_point(objectives, observed=[])


# ---------------------------------------------------------------------------
# sobol_initial_points
# ---------------------------------------------------------------------------


def _sobol_cfg(
    dims: list[SearchSpaceDimension],
    *,
    n_initial_points: int = 8,
    random_seed: int | None = 0,
) -> AdaptiveSearchSweep:
    return AdaptiveSearchSweep(
        search_space=dims,
        objectives=[
            Objective(
                metric="output_token_throughput",
                stat="avg",
                direction=OptimizationDirection.MAXIMIZE,
            )
        ],
        max_iterations=max(n_initial_points + 2, 10),
        n_initial_points=n_initial_points,
        random_seed=random_seed,
    )


def _two_dims() -> list[SearchSpaceDimension]:
    return [
        SearchSpaceDimension(
            path="phases.profiling.concurrency", lo=1, hi=1000, kind="int"
        ),
        SearchSpaceDimension(
            path="phases.profiling.rate", lo=0.5, hi=50.0, kind="real"
        ),
    ]


def test_sobol_initial_points_returns_n_initial_points() -> None:
    points = sobol_initial_points(_sobol_cfg(_two_dims(), n_initial_points=7))
    assert len(points) == 7


def test_sobol_initial_points_stay_in_bounds_with_native_types() -> None:
    points = sobol_initial_points(_sobol_cfg(_two_dims(), n_initial_points=7))
    for p in points:
        assert set(p) == {"phases.profiling.concurrency", "phases.profiling.rate"}
        c = p["phases.profiling.concurrency"]
        r = p["phases.profiling.rate"]
        assert isinstance(c, int) and 1 <= c <= 1000
        assert isinstance(r, float) and 0.5 <= r <= 50.0


def test_sobol_initial_points_same_seed_same_points() -> None:
    a = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=123))
    b = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=123))
    assert a == b


def test_sobol_initial_points_different_seed_different_points() -> None:
    a = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=123))
    b = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=124))
    assert a != b


def test_sobol_initial_points_unset_seed_is_not_deterministic() -> None:
    a = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=None))
    b = sobol_initial_points(_sobol_cfg(_two_dims(), random_seed=None))
    assert a != b


def test_sobol_initial_points_match_scrambled_sobol_design() -> None:
    """The points are the scipy scrambled Sobol design mapped onto [lo, hi]."""
    dims = [SearchSpaceDimension(path="phases.profiling.rate", lo=2.0, hi=10.0)]
    points = sobol_initial_points(_sobol_cfg(dims, n_initial_points=8, random_seed=7))
    unit = qmc.Sobol(d=1, scramble=True, seed=7).random_base2(m=3)[:, 0]
    got = [p["phases.profiling.rate"] for p in points]
    assert got == pytest.approx(list(2.0 + unit * 8.0))


def test_sobol_initial_points_stratify_each_dimension() -> None:
    """A power-of-two Sobol block puts one point in each of n equal-width bins."""
    dims = [
        SearchSpaceDimension(path="phases.profiling.rate", lo=1.0, hi=9.0),
        SearchSpaceDimension(path="phases.warmup.rate", lo=1.0, hi=9.0),
    ]
    points = sobol_initial_points(_sobol_cfg(dims, n_initial_points=8))
    for path in ("phases.profiling.rate", "phases.warmup.rate"):
        bins = sorted(int(p[path] - 1.0) for p in points)
        assert bins == list(range(8))


def test_sobol_initial_points_narrow_int_range_covers_every_value() -> None:
    """Ints are padded by half a step so the end values get an equal share."""
    dims = [
        SearchSpaceDimension(
            path="phases.profiling.concurrency", lo=1, hi=4, kind="int"
        )
    ]
    points = sobol_initial_points(_sobol_cfg(dims, n_initial_points=8))
    values = [p["phases.profiling.concurrency"] for p in points]
    assert all(isinstance(v, int) for v in values)
    assert sorted(values) == [1, 1, 2, 2, 3, 3, 4, 4]


def test_sobol_initial_points_log_uniform_spreads_in_log_space() -> None:
    dims = [
        SearchSpaceDimension(
            path="phases.profiling.rate", lo=1.0, hi=10000.0, prior="log-uniform"
        )
    ]
    points = sobol_initial_points(_sobol_cfg(dims, n_initial_points=8))
    values = [p["phases.profiling.rate"] for p in points]
    assert all(1.0 <= v <= 10000.0 for v in values)
    # Linear spacing would put about 7 of 8 points above 1000; log spacing puts
    # two in each decade.
    decades = sorted(min(int(math.log10(v)), 3) for v in values)
    assert decades == [0, 0, 1, 1, 2, 2, 3, 3]


def test_sobol_initial_points_log_uniform_int_stays_in_bounds() -> None:
    dims = [
        SearchSpaceDimension(
            path="phases.profiling.concurrency",
            lo=1,
            hi=10000,
            kind="int",
            prior="log-uniform",
        )
    ]
    points = sobol_initial_points(_sobol_cfg(dims, n_initial_points=8))
    values = [p["phases.profiling.concurrency"] for p in points]
    assert all(isinstance(v, int) and 1 <= v <= 10000 for v in values)
    # 100 sits past the middle of the padded log range [0.5, 10000.5], so a
    # log-spaced design keeps at least half the points below it; a linear
    # design over [1, 10000] would keep none there.
    assert sum(v < 100 for v in values) >= 4


def test_sobol_initial_points_non_power_of_two_emits_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        points = sobol_initial_points(_sobol_cfg(_two_dims(), n_initial_points=5))
    assert len(points) == 5
