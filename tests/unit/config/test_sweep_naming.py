# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the per-variation MLflow run names in aiperf.config.sweep.naming."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.config.sweep import SweepVariation, expand_sweep
from aiperf.config.sweep.expand_qmc import expand_qmc_sweep
from aiperf.config.sweep.naming import (
    MAX_RUN_NAME_LENGTH,
    fit_run_name,
    variation_run_name,
)
from aiperf.config.sweep.sampling import SamplingDimension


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
    "label,trial",
    [
        param("search_iter_" + "9" * 300, 0, id="label-longer-than-limit"),
        param("search_iter_0007", 3, id="long-values-with-trial"),
    ],
)  # fmt: skip
def test_variation_run_name_never_exceeds_limit(label: str, trial: int) -> None:
    variation = SweepVariation(
        index=0, label=label, values={f"a.dim_{i}": "x" * 30 for i in range(20)}
    )
    name = variation_run_name(variation, trial, configured="nightly")
    assert name is not None
    assert len(name) <= MAX_RUN_NAME_LENGTH
    assert name.startswith("nightly / ")


def test_fit_run_name_clamps_to_limit() -> None:
    assert len(fit_run_name("n" * 400)) == MAX_RUN_NAME_LENGTH


def test_expand_qmc_sweep_kv_duplicate_values_get_index_label() -> None:
    out = expand_qmc_sweep(
        {"benchmark": {}},
        sweep_type="sobol",
        samples=8,
        seed=42,
        dimensions=[SamplingDimension(path="model", choices=["a", "b"])],
        options={"scramble": True},
        label_format="kv",
    )
    variations = [variation for _, variation in out]
    labels = [variation.label for variation in variations]
    assert len(set(labels)) == len(labels)
    assert {"model=a", "model=b"} <= set(labels)
    names = {variation_run_name(variation, 0) for variation in variations}
    assert len(names) == len(variations)
