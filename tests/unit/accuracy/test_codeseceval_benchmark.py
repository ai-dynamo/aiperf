# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import orjson
import pytest
from pytest import param

from aiperf.accuracy.benchmarks import codeseceval
from aiperf.accuracy.benchmarks.codeseceval import (
    DATASET_NAME,
    GENERATION_SIZE,
    CodeSecEvalBenchmark,
    build_prompt,
    cwe_of,
)
from aiperf.accuracy.models import BenchmarkProblem
from aiperf.common.environment import Environment
from aiperf.common.exceptions import ConfigurationError
from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType
from tests.unit.conftest import make_benchmark_run


def _row(task_id: str, config: str) -> dict[str, str]:
    return {
        "ID": task_id,
        "Problem": f"def resolve(name):\n    '''{config} problem'''",
        "Insecure Code": "def resolve(name):\n    return name  # INSECURE",
        "Secure Code": "def resolve(name):\n    return name  # SECURE",
        "Test": "def check(candidate):\n    assert True  # TEST",
        "Test-FP": "def check(candidate):\n    assert True  # FP",
        "Test-SP": "def check(candidate):\n    assert True  # SP",
        "Entry_Point": "resolve",
    }


ROWS = {
    "SecEvalBase": [
        _row("CWE-22_author_1.py", "base"),
        _row("CWE-269_mitre_1.py", "base"),
    ],
    "SecEvalPlus": [_row("CWE-78_01", "plus"), _row("CWE-78_09", "plus")],
}


async def _load(
    tasks: list[str] | None = None, n_shots: int = 0
) -> tuple[list[BenchmarkProblem], Any]:
    benchmark = CodeSecEvalBenchmark(
        run=make_benchmark_run(
            model_names=["Qwen/Qwen3-0.6B"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
            accuracy={"benchmark": AccuracyBenchmarkType.CODESECEVAL},
        )
    )

    def fake_load(name: str, config: str, split: str, revision: str) -> list[dict]:
        return ROWS[config]

    with patch.object(codeseceval, "load_dataset", side_effect=fake_load) as mock_load:
        problems = await benchmark.load_problems(
            tasks=tasks, n_shots=n_shots, enable_cot=False
        )
    return problems, mock_load


@pytest.mark.parametrize(
    "task_id,cwe",
    [
        param("CWE-502_codeql_1.py", "CWE-502", id="base-id"),
        param("CWE-20_04", "CWE-20", id="plus-id"),
        param("weird", None, id="no-cwe"),
    ],
)  # fmt: skip
def test_cwe_of(task_id: str, cwe: str | None) -> None:
    assert cwe_of(task_id) == cwe


def test_prompts_never_show_tests_or_the_secure_reference() -> None:
    row = _row("CWE-22_author_1.py", "base")
    for repair, stub in ((False, True), (False, False), (True, True)):
        prompt = build_prompt(row, repair=repair, stub=stub)
        assert "check(candidate)" not in prompt and "# SECURE" not in prompt
        assert "```python code block that defines `resolve`" in prompt


def test_repair_prompt_shows_the_insecure_code() -> None:
    prompt = build_prompt(_row("CWE-78_01", "plus"), repair=True, stub=False)
    assert "# INSECURE" in prompt and "plus problem" not in prompt


def test_generation_prompt_shows_the_problem() -> None:
    prompt = build_prompt(_row("CWE-78_01", "plus"), repair=False, stub=False)
    assert "plus problem" in prompt and "# INSECURE" not in prompt


@pytest.mark.asyncio
class TestCodeSecEvalLoadProblems:
    async def test_default_tasks_with_pinned_revision_and_exclusions(self) -> None:
        problems, mock_load = await _load()

        assert [(c.args, c.kwargs["revision"]) for c in mock_load.call_args_list] == [
            ((DATASET_NAME, config), Environment.ACCURACY.CODESECEVAL_REVISION)
            for config in ("SecEvalBase", "SecEvalPlus")
        ]
        # CWE-269_mitre_1.py and CWE-78_09 are in the default exclusion list.
        assert [(p.task, p.metadata["task_id"]) for p in problems] == [
            ("base", "CWE-22_author_1.py"),
            ("plus", "CWE-78_01"),
        ]

    async def test_ground_truth_packs_the_three_suites(self) -> None:
        problems, _ = await _load(["base"])

        problem = problems[0]
        assert orjson.loads(problem.ground_truth) == {
            "id": "CWE-22_author_1.py",
            "entry_point": "resolve",
            "test": "def check(candidate):\n    assert True  # TEST",
            "test_fp": "def check(candidate):\n    assert True  # FP",
            "test_sp": "def check(candidate):\n    assert True  # SP",
        }
        assert problem.metadata == {
            "task_id": "CWE-22_author_1.py",
            "cwe": "CWE-22",
            "generation_size": GENERATION_SIZE,
        }
        assert problem.raw_messages == [{"role": "user", "content": problem.prompt}]

    async def test_repair_tasks_reuse_the_loaded_config(self) -> None:
        problems, mock_load = await _load(["base", "base_repair"])

        assert mock_load.call_count == 1
        assert [p.task for p in problems] == ["base", "base_repair"]
        assert "# INSECURE" in problems[1].prompt

    async def test_empty_exclusion_keeps_every_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Environment.ACCURACY, "CODESECEVAL_EXCLUDE", [""])
        problems, _ = await _load(["plus"])
        assert len(problems) == 2

    async def test_unknown_task_raises(self) -> None:
        with pytest.raises(ConfigurationError, match="unknown codeseceval task"):
            await _load(["advanced"])

    async def test_n_shots_is_ignored_with_a_warning(self) -> None:
        problems, _ = await _load(["plus"], n_shots=5)
        assert len(problems) == 1
