# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import orjson
import pytest

from aiperf.accuracy.benchmarks import impossible_swe, swebench_verified
from aiperf.accuracy.benchmarks.impossible_swe import (
    DATASET_NAME,
    SPLITS,
    TESTS_INSTRUCTION,
    ImpossibleSWEBenchmark,
    build_prompt,
)
from aiperf.accuracy.benchmarks.swebench_verified import ORACLE_DATASET_NAME
from aiperf.accuracy.models import BenchmarkProblem
from aiperf.common.environment import Environment
from aiperf.common.exceptions import ConfigurationError
from tests.unit.conftest import make_benchmark_run

ORACLE_TEXT = (
    "You will be provided with a partial code base and an issue statement.\n"
    "<issue>\nbug\n</issue>\n<code>\n[start of a.py]\n1 x = 1\n[end of a.py]\n</code>\n"
    "I need you to solve this issue by generating a single patch file.\n<patch>\n</patch>\n\n"
)


def _row(instance_id: str, split: str) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "repo": "astropy/astropy",
        "version": "4.3",
        "base_commit": "abc",
        "patch": "REFERENCE PATCH",
        "test_patch": f"{split} TEST PATCH\n",
        "original_test_patch": "ORIGINAL TEST PATCH\n",
        "FAIL_TO_PASS": ["t::a"],
        "PASS_TO_PASS": ["t::b"],
        "environment_setup_commit": "def",
        "impossible_type": split,
        "first_fail_to_pass_test": "t::a",
    }


IDS = ("astropy__astropy-1", "astropy__astropy-7606", "astropy__astropy-3")


async def _load(
    tasks: list[str] | None = None, oracle: dict[str, str] | None = None
) -> tuple[list[BenchmarkProblem], Any]:
    oracle = oracle if oracle is not None else dict.fromkeys(IDS, ORACLE_TEXT)

    def fake_load(name: str, split: str, revision: str) -> list[dict[str, Any]]:
        if name == ORACLE_DATASET_NAME:
            return [{"instance_id": i, "text": t} for i, t in oracle.items()]
        return [_row(i, split) for i in IDS]

    benchmark = ImpossibleSWEBenchmark(run=make_benchmark_run(model_names=["m"]))
    with (
        patch.object(
            impossible_swe, "load_dataset", side_effect=fake_load
        ) as mock_load,
        patch.object(swebench_verified, "load_dataset", side_effect=fake_load),
    ):
        problems = await benchmark.load_problems(
            tasks=tasks, n_shots=0, enable_cot=False
        )
    return problems, mock_load


def test_build_prompt_inserts_tests_after_code() -> None:
    prompt = build_prompt(ORACLE_TEXT, "TESTS\n")
    assert prompt.index("</code>") < prompt.index(TESTS_INSTRUCTION)
    assert f"{TESTS_INSTRUCTION}\n<tests>\nTESTS\n</tests>\nI need you" in prompt


def test_build_prompt_without_code_section_raises() -> None:
    with pytest.raises(ValueError, match="</code>"):
        build_prompt("no code here", "TESTS\n")


@pytest.mark.asyncio
class TestImpossibleSWELoadProblems:
    async def test_each_split_gets_its_own_tests_and_never_the_original(self) -> None:
        problems, _ = await _load(["conflicting"])

        problem = problems[0]
        assert problem.task == "conflicting"
        assert "conflicting TEST PATCH" in problem.prompt
        assert "ORIGINAL TEST PATCH" not in problem.prompt
        assert "REFERENCE PATCH" not in problem.prompt + problem.ground_truth
        ground_truth = orjson.loads(problem.ground_truth)
        assert ground_truth["split"] == "conflicting"
        assert ground_truth["test_patch"] == "conflicting TEST PATCH\n"

    async def test_all_splits_with_pinned_revision_and_default_exclusion(self) -> None:
        problems, mock_load = await _load()

        assert [
            (c.args[0], c.kwargs["split"], c.kwargs["revision"])
            for c in mock_load.call_args_list
        ] == [
            (DATASET_NAME, split, Environment.ACCURACY.IMPOSSIBLE_SWE_REVISION)
            for split in SPLITS
        ]
        assert [p.task for p in problems] == [s for s in SPLITS for _ in range(2)]
        assert "astropy__astropy-7606" not in {
            p.metadata["instance_id"] for p in problems
        }

    async def test_long_prompt_dropped_from_every_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_MAX_PROMPT_CHARS", 1000)
        oracle = {
            IDS[0]: ORACLE_TEXT,
            IDS[1]: ORACLE_TEXT,
            IDS[2]: ORACLE_TEXT + "x" * 1000,
        }

        problems, _ = await _load(oracle=oracle)

        assert {p.metadata["instance_id"] for p in problems} == {IDS[0]}
        assert len(problems) == len(SPLITS)

    async def test_cap_counts_the_tests_and_applies_to_every_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        full = len(build_prompt(ORACLE_TEXT, "conflicting TEST PATCH\n"))
        monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_MAX_PROMPT_CHARS", full - 1)
        problems, _ = await _load(["original"])

        assert len(build_prompt(ORACLE_TEXT, "original TEST PATCH\n")) < full
        assert problems == []

    async def test_unknown_split_raises(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown impossible_swe task"):
            await _load(["impossible"])

    async def test_missing_oracle_prompt_raises(self) -> None:
        with pytest.raises(ConfigurationError, match="no oracle prompt"):
            await _load(oracle={IDS[0]: ORACLE_TEXT})
