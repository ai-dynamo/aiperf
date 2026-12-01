# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import orjson
import pytest
from pytest import param

from aiperf.accuracy.benchmarks import swebench_verified
from aiperf.accuracy.benchmarks.swebench_verified import (
    DATASET_NAME,
    GENERATION_SIZE,
    INSTANCE_FIELDS,
    ORACLE_DATASET_NAME,
    SWEbenchVerifiedBenchmark,
)
from aiperf.accuracy.models import BenchmarkProblem
from aiperf.common.environment import Environment
from aiperf.common.exceptions import ConfigurationError
from aiperf.plugin import plugins
from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType, PluginType
from tests.unit.conftest import make_benchmark_run


def _row(instance_id: str, repo: str) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "repo": repo,
        "version": "4.3",
        "base_commit": "abc",
        "patch": "REFERENCE PATCH",
        "test_patch": "TEST PATCH",
        "problem_statement": "issue",
        "hints_text": "",
        "created_at": "2024-01-01",
        "FAIL_TO_PASS": '["t::a"]',
        "PASS_TO_PASS": '["t::b"]',
        "environment_setup_commit": "def",
        "difficulty": "<15 min fix",
    }


ROWS = [
    _row("astropy__astropy-1", "astropy/astropy"),
    _row("django__django-1", "django/django"),
    _row("django__django-2", "django/django"),
]
ORACLE = [
    {"instance_id": "astropy__astropy-1", "text": "oracle astropy-1"},
    {"instance_id": "django__django-1", "text": "oracle django-1"},
    {"instance_id": "django__django-2", "text": "x" * 500},
    {"instance_id": "sympy__sympy-1", "text": "not in Verified"},
]


async def _load(
    tasks: list[str] | None = None,
    oracle: list[dict[str, Any]] | None = None,
    benchmark: SWEbenchVerifiedBenchmark | None = None,
    n_shots: int = 0,
) -> tuple[list[BenchmarkProblem], Any]:
    benchmark = benchmark or SWEbenchVerifiedBenchmark(
        run=make_benchmark_run(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
            accuracy={"benchmark": AccuracyBenchmarkType.SWEBENCH_VERIFIED},
        )
    )
    tables = {
        DATASET_NAME: ROWS,
        ORACLE_DATASET_NAME: ORACLE if oracle is None else oracle,
    }
    with patch.object(
        swebench_verified,
        "load_dataset",
        side_effect=lambda name, **kw: tables[name],
    ) as mock_load:
        problems = await benchmark.load_problems(
            tasks=tasks, n_shots=n_shots, enable_cot=False
        )
    return problems, mock_load


def test_plugin_metadata_pairs_swebench_patch() -> None:
    meta = plugins.get_metadata(PluginType.ACCURACY_BENCHMARK, "swebench_verified")
    assert meta["default_grader"] == "swebench_patch"
    assert meta["default_n_shots"] == 0


@pytest.mark.asyncio
class TestSWEbenchVerifiedLoadProblems:
    async def test_prompt_is_oracle_text_and_ground_truth_has_no_reference_patch(
        self,
    ) -> None:
        problems, _ = await _load(["astropy/astropy"])

        (problem,) = problems
        assert problem.prompt == "oracle astropy-1"
        assert problem.raw_messages == [{"role": "user", "content": "oracle astropy-1"}]
        assert problem.task == "astropy/astropy"
        assert problem.metadata == {
            "instance_id": "astropy__astropy-1",
            "generation_size": GENERATION_SIZE,
        }
        ground_truth = orjson.loads(problem.ground_truth)
        assert set(ground_truth) == set(INSTANCE_FIELDS)
        assert "REFERENCE PATCH" not in problem.ground_truth

    async def test_loads_pinned_revisions(self) -> None:
        _, mock_load = await _load()

        settings = Environment.ACCURACY
        assert [
            (c.args[0], c.kwargs["revision"]) for c in mock_load.call_args_list
        ] == [
            (DATASET_NAME, settings.SWEBENCH_VERIFIED_REVISION),
            (ORACLE_DATASET_NAME, settings.SWEBENCH_ORACLE_REVISION),
        ]

    async def test_tasks_filter_repos(self) -> None:
        problems, _ = await _load(["django/django"])

        assert [p.metadata["instance_id"] for p in problems] == [
            "django__django-1",
            "django__django-2",
        ]

    async def test_unknown_repo_raises_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown swebench_verified task"):
            await _load(["psf/requests"])

    async def test_missing_oracle_prompt_raises_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="no oracle prompt"):
            await _load(oracle=ORACLE[:1])

    @pytest.mark.parametrize(
        "limit,kept",
        [
            param(100, 2, id="drops-long-prompt"),
            param(0, 3, id="zero-keeps-all"),
        ],
    )  # fmt: skip
    async def test_max_prompt_chars(
        self, monkeypatch: pytest.MonkeyPatch, limit: int, kept: int
    ) -> None:
        monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_MAX_PROMPT_CHARS", limit)

        problems, _ = await _load()

        assert len(problems) == kept

    async def test_exclude_drops_instances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            Environment.ACCURACY, "SWEBENCH_EXCLUDE", ["django__django-1"]
        )

        problems, _ = await _load()

        assert "django__django-1" not in {p.metadata["instance_id"] for p in problems}

    async def test_nonzero_shots_warns(self) -> None:
        benchmark = SWEbenchVerifiedBenchmark(run=make_benchmark_run(model_names=["m"]))
        with patch.object(benchmark, "warning") as warning:
            await _load(benchmark=benchmark, n_shots=3)

        assert "zero-shot" in warning.call_args.args[0]
