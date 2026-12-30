# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the per-variation MLflow run names in aiperf.config.sweep.naming."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.config.sweep import SweepVariation, expand_sweep
from aiperf.config.sweep.naming import (
    MAX_RUN_NAME_LENGTH,
    dimension_names,
    fit_run_name,
    variation_run_name,
)


def _grid_variation(parameters: dict[str, list[object]]) -> SweepVariation:
    return expand_sweep({"sweep": {"type": "grid", "parameters": parameters}})[0][1]


def test_variation_run_name_grid_variation_has_no_label_suffix() -> None:
    variation = _grid_variation({"phases.profiling.concurrency": [4, 8]})
    assert variation_run_name(variation, 0) == "Concurrency=4"


def test_variation_run_name_placeholder_returns_none() -> None:
    variation = expand_sweep({"benchmark": {}})[0][1]
    assert variation.is_placeholder
    assert variation_run_name(variation, 1) is None


def test_variation_run_name_scenario_named_base_is_a_sweep_variation() -> None:
    variation = SweepVariation(index=0, label="base", values={})
    assert variation_run_name(variation, 0) == "base"


def test_variation_run_name_configured_name_is_kept_as_prefix() -> None:
    variation = _grid_variation({"phases.profiling.concurrency": [4]})
    assert (
        variation_run_name(variation, 0, configured="nightly")
        == "nightly / Concurrency=4"
    )


def test_variation_run_name_known_secret_under_any_key_is_scrubbed() -> None:
    variation = _grid_variation({"variables.tenant_key": ["sk-live-0123456789"]})
    name = variation_run_name(variation, 0, secrets=["sk-live-0123456789"])
    assert name is not None
    assert "sk-live-0123456789" not in name
    assert name.startswith("TenantKey=")


@pytest.mark.parametrize(
    "label,trial,keeps_prefix",
    [
        param("search_iter_" + "9" * 300, 0, False, id="label-longer-than-limit"),
        param("search_iter_0007", 3, True, id="long-values-with-trial"),
    ],
)  # fmt: skip
def test_variation_run_name_never_exceeds_limit(
    label: str, trial: int, keeps_prefix: bool
) -> None:
    variation = SweepVariation(
        index=0, label=label, values={f"a.dim_{i}": "x" * 30 for i in range(20)}
    )
    name = variation_run_name(variation, trial, configured="nightly")
    assert name is not None
    assert len(name) <= MAX_RUN_NAME_LENGTH
    assert name.startswith("nightly / ") is keeps_prefix


def test_fit_run_name_clamps_to_limit() -> None:
    assert len(fit_run_name("n" * 400)) == MAX_RUN_NAME_LENGTH


def test_variation_run_name_long_prefix_keeps_disambiguating_suffix() -> None:
    variation = SweepVariation(
        index=7, label="search_iter_0007", values={"phases.profiling.concurrency": 4}
    )
    name = variation_run_name(variation, 1, configured="p" * 400)
    assert name is not None
    assert len(name) <= MAX_RUN_NAME_LENGTH
    assert name.endswith(" [search_iter_0007] (trial 2)")


def test_dimension_names_widen_until_unique() -> None:
    assert dimension_names({"a.x.mean": 1, "b.x.mean": 2, "c.y": 3}) == {
        "a.x.mean": "AXMean",
        "b.x.mean": "BXMean",
        "c.y": "Y",
    }
