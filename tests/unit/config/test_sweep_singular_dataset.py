# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset sweep paths must resolve against the singular dataset shorthand."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from aiperf.cli_commands.config import expand
from aiperf.config.loader import build_benchmark_plan, load_config_from_string
from aiperf.config.sweep import expand_sweep
from aiperf.config.sweep.expand import _set_nested_value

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


def _set_sweep_parameters(data: dict, parameters: dict[str, list[Any]]) -> None:
    if data["sweep"]["type"] in {"grid", "zip"}:
        data["sweep"]["parameters"] = parameters
    else:
        data["sweep"]["dimensions"] = [
            {"path": path, "choices": choices} for path, choices in parameters.items()
        ]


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


@pytest.mark.parametrize("sweep_type", ["sobol", "latin_hypercube"])
@pytest.mark.parametrize("canonical_first", [True, False])
def test_qmc_mixed_dataset_paths_preserve_values_and_label_order(
    sweep_type: str, canonical_first: bool
) -> None:
    data = _sweep_data(sweep_type)
    canonical_path = "datasets.default.prompts.isl"
    dimensions = [
        {"path": canonical_path, "kind": "int", "lo": 128, "hi": 2048},
        {"path": "dataset.prompts.osl", "kind": "int", "lo": 32, "hi": 256},
    ]
    if not canonical_first:
        dimensions.reverse()
    data["sweep"].update(dimensions=dimensions, label_format="kv")
    original = copy.deepcopy(data)
    expanded = expand_sweep(data)
    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert data == original
    for (variant, variation), config in zip(expanded, plan.configs, strict=True):
        assert "dataset" not in variant["benchmark"]
        assert list(variation.values) == [dim["path"] for dim in dimensions]
        assert variation.label == ", ".join(
            f"{path}={value}" for path, value in variation.values.items()
        )
        dataset = config.datasets[0]
        assert dataset.name == "default"
        assert dataset.entries == 500
        assert dataset.prompts.isl.value == variation.values[canonical_path]
        assert dataset.prompts.osl.value == variation.values["dataset.prompts.osl"]


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
@pytest.mark.parametrize("name", ["default", "eval"])
@pytest.mark.parametrize("canonical_first", [True, False, None])
@pytest.mark.parametrize("plural_base", [True, False])
def test_singular_path_targets_only_dataset(
    sweep_type: str, name: str, canonical_first: bool | None, plural_base: bool
) -> None:
    data = _sweep_data(sweep_type, name)
    if plural_base:
        dataset = data["benchmark"].pop("dataset")
        data["benchmark"]["datasets"] = [dataset]
    canonical_path = f"datasets.{name}.prompts.isl"
    paths = [canonical_path, "dataset.prompts.osl"]
    if canonical_first is False:
        paths.reverse()
    elif canonical_first is None:
        paths = ["dataset.prompts.osl"]
    if sweep_type in {"grid", "zip"}:
        data["sweep"]["parameters"] = {path: [64, 256] for path in paths}
    else:
        data["sweep"].update(
            dimensions=[
                {"path": path, "kind": "int", "lo": 64, "hi": 256} for path in paths
            ],
            label_format="kv",
        )
    original = copy.deepcopy(data)
    expanded = expand_sweep(data)
    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert data == original
    for (variant, variation), config in zip(expanded, plan.configs, strict=True):
        assert not {"dataset", "datasets"} <= variant["benchmark"].keys()
        assert len(config.datasets) == 1
        result = config.datasets[0]
        assert result.name == name
        assert result.entries == 500
        assert result.prompts.isl.value == variation.values.get(canonical_path, 512)
        assert result.prompts.osl.value == variation.values["dataset.prompts.osl"]
        if sweep_type in {"sobol", "latin_hypercube"}:
            assert list(variation.values) == paths
            assert variation.label == ", ".join(
                f"{path}={value}" for path, value in variation.values.items()
            )


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
def test_singular_sweep_path_rejects_multiple_datasets(sweep_type: str) -> None:
    data = _sweep_data(sweep_type, "default")
    dataset = data["benchmark"].pop("dataset")
    data["benchmark"]["datasets"] = [dataset, {**dataset, "name": "eval"}]
    if sweep_type in {"grid", "zip"}:
        data["sweep"]["parameters"] = {"dataset.prompts.osl": [64, 256]}
    else:
        data["sweep"]["dimensions"][0]["path"] = "dataset.prompts.osl"
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match=r"dataset\.prompts\.osl.*datasets\.<name>"):
        expand_sweep(data)
    assert data == original


@pytest.mark.parametrize("datasets", [[], None, {}, [None]])
def test_singular_path_rejects_invalid_plural_target(datasets: object) -> None:
    data = {"datasets": datasets}
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match=r"dataset\.prompts\.osl.*datasets\.<name>"):
        _set_nested_value(data, "dataset.prompts.osl", 64)
    assert data == original


def test_whole_singular_dataset_override_rejects_plural_base() -> None:
    data = {"datasets": [{"name": "eval", "entries": 500}]}
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match=r"dataset.*datasets\.<name>"):
        _set_nested_value(data, "dataset", {"entries": 100})
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip"])
def test_mapping_values_are_owned_by_each_variant(sweep_type: str) -> None:
    """A child override must not mutate another variation or its input values."""
    data = _sweep_data(sweep_type, "eval")
    data["sweep"]["parameters"] = {
        "dataset.prompts": [
            {"isl": 512, "osl": 128},
            {"isl": 512, "osl": 128},
        ],
        "datasets.eval.prompts.isl": [64, 256],
    }
    original = copy.deepcopy(data)
    expanded = expand_sweep(data)
    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert data == original
    for (variant, variation), config in zip(expanded, plan.configs, strict=True):
        assert variant["benchmark"]["datasets"][0]["prompts"] == {
            "isl": variation.values["datasets.eval.prompts.isl"],
            "osl": 128,
        }
        assert (
            config.datasets[0].prompts.isl.value
            == variation.values["datasets.eval.prompts.isl"]
        )
        assert variation.values["dataset.prompts"] == {"isl": 512, "osl": 128}
    expanded[0][0]["benchmark"]["datasets"][0]["prompts"]["osl"] = 999
    assert expanded[1][0]["benchmark"]["datasets"][0]["prompts"]["osl"] == 128
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
@pytest.mark.parametrize("name", [None, "eval"])
@pytest.mark.parametrize("plural_base", [True, False])
@pytest.mark.parametrize("canonical_first", [True, False])
def test_aliases_of_same_dataset_field_are_rejected(
    sweep_type: str, name: str | None, plural_base: bool, canonical_first: bool
) -> None:
    """Distinct spellings must not silently overwrite the same dataset field."""
    data = _sweep_data(sweep_type, name)
    if plural_base:
        dataset = data["benchmark"].pop("dataset")
        data["benchmark"]["datasets"] = [{"name": name or "default", **dataset}]
    paths = [f"datasets.{name or 'default'}.prompts.osl", "dataset.prompts.osl"]
    if not canonical_first:
        paths.reverse()
    if sweep_type in {"grid", "zip"}:
        data["sweep"]["parameters"] = {path: [64, 256] for path in paths}
    else:
        data["sweep"]["dimensions"] = [
            {"path": path, "kind": "int", "lo": 64, "hi": 256} for path in paths
        ]
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match="same dataset field") as exc:
        expand_sweep(data)
    assert all(path in str(exc.value) for path in paths)
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
@pytest.mark.parametrize("plural_base", [True, False])
def test_dataset_rename_cannot_hide_duplicate_field_targets(
    sweep_type: str, plural_base: bool
) -> None:
    """Collision checks must follow the dataset name of each variation."""
    data = _sweep_data(sweep_type, "eval")
    if plural_base:
        data["benchmark"]["datasets"] = [data["benchmark"].pop("dataset")]
    _set_sweep_parameters(
        data,
        {
            "dataset.name": ["renamed"],
            "dataset.prompts.osl": [256],
            "datasets.renamed.prompts.osl": [64],
        },
    )
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match="same dataset field"):
        expand_sweep(data)
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
def test_dataset_rename_aliases_cannot_hide_a_second_rename(sweep_type: str) -> None:
    """A final different name must not conceal two writes to the name field."""
    data = _sweep_data(sweep_type, "eval")
    _set_sweep_parameters(
        data, {"dataset.name": ["renamed"], "datasets.renamed.name": ["again"]}
    )
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match="same dataset field"):
        expand_sweep(data)
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip"])
def test_whole_dataset_override_cannot_hide_renamed_aliases(sweep_type: str) -> None:
    """Replacing the dataset mapping can also change its effective name."""
    data = _sweep_data(sweep_type, "eval")
    _set_sweep_parameters(
        data,
        {
            "dataset": [{**data["benchmark"]["dataset"], "name": "renamed"}],
            "dataset.prompts.osl": [256],
            "datasets.renamed.prompts.osl": [64],
        },
    )
    original = copy.deepcopy(data)
    with pytest.raises(ValueError, match="same dataset field"):
        expand_sweep(data)
    assert data == original


@pytest.mark.parametrize("sweep_type", ["grid", "zip", "sobol", "latin_hypercube"])
def test_dataset_rename_preserves_mixed_paths_to_distinct_fields(
    sweep_type: str,
) -> None:
    """Renaming remains supported when every swept field is distinct."""
    data = _sweep_data(sweep_type, "eval")
    _set_sweep_parameters(
        data,
        {
            "dataset.name": ["renamed"],
            "dataset.prompts.osl": [256],
            "datasets.renamed.prompts.isl": [64],
        },
    )
    original = copy.deepcopy(data)
    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert data == original
    for config in plan.configs:
        dataset = config.datasets[0]
        assert dataset.name == "renamed"
        assert dataset.entries == 500
        assert dataset.prompts.isl.value == 64
        assert dataset.prompts.osl.value == 256


@pytest.mark.parametrize("name", [None, "eval"])
def test_plural_scenario_override_merges_into_singular_base(
    name: str | None,
) -> None:
    data = _sweep_data("grid", name)
    data["sweep"] = {
        "type": "scenarios",
        "runs": [
            {
                "name": f"isl_{isl}",
                "benchmark": {
                    "datasets": [{"name": name or "default", "prompts": {"isl": isl}}]
                },
            }
            for isl in (128, 2048)
        ],
    }
    original = copy.deepcopy(data)
    expanded = expand_sweep(data)
    assert data == original
    plan = build_benchmark_plan(load_config_from_string(yaml.safe_dump(data)))
    assert len(plan.configs) == 2
    for (variant, _), config, isl in zip(
        expanded, plan.configs, (128, 2048), strict=True
    ):
        assert "dataset" not in variant["benchmark"]
        assert len(config.datasets) == 1
        dataset = config.datasets[0]
        assert dataset.name == (name or "default")
        assert dataset.entries == 500
        assert dataset.prompts.isl.value == isl
        assert dataset.prompts.osl.value == 128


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
