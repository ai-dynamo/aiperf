# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset sweep paths must resolve against the singular dataset shorthand."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from aiperf.cli_commands.config import expand
from aiperf.config.loader import build_benchmark_plan, load_config_from_string
from aiperf.config.sweep import expand_sweep

_BENCHMARK = {
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "endpoint": {"url": "http://localhost:8000/v1/chat/completions"},
    "dataset": {
        "type": "synthetic",
        "entries": 500,
        "prompts": {"isl": 512, "osl": 128},
    },
    "phases": [{"name": "profiling", "type": "poisson", "rate": 20.0, "duration": 120}],
}


def _sweep_data(sweep_type: str, name: str | None = None) -> dict:
    benchmark = copy.deepcopy(_BENCHMARK)
    if name is not None:
        benchmark["dataset"]["name"] = name
    path = f"datasets.{name or 'default'}.prompts.isl"
    if sweep_type in {"grid", "zip"}:
        sweep = {
            "type": sweep_type,
            "parameters": {path: [128, 512, 2048], "rate": [10.0, 30.0, 50.0]},
        }
    else:
        sweep = {
            "type": sweep_type,
            "samples": 4,
            "seed": 42,
            "dimensions": [{"path": path, "kind": "int", "lo": 128, "hi": 2048}],
        }
    return {"schemaVersion": "2.0", "benchmark": benchmark, "sweep": sweep}


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
@pytest.mark.parametrize("name", [None, "eval"])
def test_singular_dataset_sweep_expands_and_validates(
    sweep_type: str, name: str | None
) -> None:
    data = _sweep_data(sweep_type, name)
    original = copy.deepcopy(data)
    expanded = expand_sweep(data)
    assert data == original

    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert len(plan.configs) == {"grid": 9, "zip": 3}.get(sweep_type, 4)
    for (variant, variation), config in zip(expanded, plan.configs, strict=True):
        assert "dataset" not in variant["benchmark"]
        dataset = config.datasets[0]
        assert dataset.name == (name or "default")
        assert dataset.entries == 500
        assert dataset.prompts.osl.value == 128
        assert (
            dataset.prompts.isl.value
            == variation.values[f"datasets.{name or 'default'}.prompts.isl"]
        )
        if sweep_type in {"grid", "zip"}:
            assert config.phases[0].rate == variation.values["phases.profiling.rate"]


def test_singular_dataset_sweep_rejects_unknown_name() -> None:
    data = _sweep_data("grid", "eval")
    data["sweep"]["parameters"] = {"datasets.default.prompts.isl": [128]}
    with pytest.raises(ValueError, match="default.*eval"):
        expand_sweep(data)


@pytest.mark.parametrize("full,index", [(False, None), (True, None), (True, 2)])
def test_documented_dataset_sweep_cli_expand(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    full: bool,
    index: int | None,
) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(_sweep_data("grid")))
    expand(path, full=full, index=index)
    out = capsys.readouterr().out
    assert ("showing 1 of 9" if index is not None else "9 variations") in out
    if full:
        assert "datasets:" in out
        assert out.count("entries: 500") == (1 if index is not None else 9)
