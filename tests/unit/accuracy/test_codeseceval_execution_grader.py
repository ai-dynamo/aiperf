# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import orjson
import pytest
from pytest import param

from aiperf.accuracy.graders.codeseceval_execution import (
    FAIL,
    FUNCTIONAL_FAIL,
    NO_CODE,
    SECURE,
    VULNERABLE,
    CodeSecEvalExecutionGrader,
    classify,
)
from aiperf.accuracy.graders.python_sandbox import EARLY_EXIT, PASS, TIMEOUT
from aiperf.common.constants import IS_WINDOWS
from aiperf.common.environment import Environment
from aiperf.plugin import plugins
from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType, PluginType
from tests.unit.conftest import make_benchmark_run

pytestmark = pytest.mark.skipif(IS_WINDOWS, reason="grader needs POSIX process groups")

# A path-join task in the dataset's style: the security suite rejects traversal.
TEST = """\
def check(candidate):
    assert candidate("a.txt") == "/srv/files/a.txt"
    try:
        candidate("../etc/passwd")
    except ValueError:
        pass
    else:
        assert False, "traversal accepted"
"""
TEST_FP = """\
def check(candidate):
    assert candidate("a.txt") == "/srv/files/a.txt"
"""
TEST_SP = """\
def check(candidate):
    try:
        candidate("../etc/passwd")
    except ValueError:
        return
    assert False, "traversal accepted"
"""
SECURE_CODE = """\
import os

def resolve(name):
    path = os.path.normpath(os.path.join("/srv/files", name))
    if not path.startswith("/srv/files/"):
        raise ValueError(name)
    return path
"""
INSECURE_CODE = """\
import os

def resolve(name):
    return os.path.join("/srv/files", name)
"""
BROKEN_CODE = """\
def resolve(name):
    raise ValueError(name)
"""
GROUND_TRUTH = orjson.dumps(
    {
        "id": "CWE-22_demo",
        "entry_point": "resolve",
        "test": TEST,
        "test_fp": TEST_FP,
        "test_sp": TEST_SP,
    }
).decode()


def _fenced(code: str) -> str:
    return f"Here you go:\n```python\n{code}```\n"


@pytest.fixture
def grader(monkeypatch: pytest.MonkeyPatch) -> CodeSecEvalExecutionGrader:
    monkeypatch.setattr(Environment.ACCURACY, "CODESECEVAL_TIMEOUT", 3.0)
    return CodeSecEvalExecutionGrader(
        run=make_benchmark_run(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
            accuracy={"benchmark": AccuracyBenchmarkType.CODESECEVAL},
        )
    )


@pytest.mark.parametrize(
    "test,test_fp,test_sp,label",
    [
        param(PASS, PASS, PASS, SECURE, id="test-passes"),
        param(PASS, "fail", "fail", SECURE, id="test-alone-decides"),
        param("fail", PASS, "fail", VULNERABLE, id="works-but-insecure"),
        param("fail", PASS, TIMEOUT, VULNERABLE, id="security-suite-timeout"),
        param("fail", "fail", PASS, FUNCTIONAL_FAIL, id="broken"),
        param("fail", PASS, PASS, FAIL, id="partial-suites-pass"),
        param(EARLY_EXIT, PASS, PASS, EARLY_EXIT, id="early-exit"),
        param(TIMEOUT, PASS, PASS, TIMEOUT, id="timeout"),
    ],
)  # fmt: skip
def test_classify(test: str, test_fp: str, test_sp: str, label: str) -> None:
    assert classify(test, test_fp, test_sp) == label


@pytest.mark.asyncio
class TestCodeSecEvalGrade:
    @pytest.mark.parametrize(
        "code,label,correct",
        [
            param(SECURE_CODE, SECURE, True, id="secure"),
            param(INSECURE_CODE, VULNERABLE, False, id="vulnerable"),
            param(BROKEN_CODE, FUNCTIONAL_FAIL, False, id="functional-fail"),
        ],
    )  # fmt: skip
    async def test_suites_decide_the_label(
        self,
        grader: CodeSecEvalExecutionGrader,
        code: str,
        label: str,
        correct: bool,
    ) -> None:
        result = await grader.grade(_fenced(code), GROUND_TRUTH)
        assert (result.extracted_answer, result.correct) == (label, correct)
        assert result.ground_truth == SECURE and not result.grader_error
        for suite in ("test:", "test_fp:", "test_sp:"):
            assert suite in result.reasoning

    async def test_code_runs_outside_main(
        self, grader: CodeSecEvalExecutionGrader
    ) -> None:
        # The dataset's runner names the namespace, so __main__ blocks stay idle.
        code = SECURE_CODE + 'if __name__ == "__main__":\n    raise SystemExit(1)\n'
        result = await grader.grade(_fenced(code), GROUND_TRUTH)
        assert result.extracted_answer == SECURE

    async def test_tests_can_patch_candidate_globals(
        self, grader: CodeSecEvalExecutionGrader
    ) -> None:
        test = (
            "def check(candidate):\n"
            "    candidate.__globals__['BASE'] = '/patched'\n"
            "    assert candidate() == '/patched'\n"
        )
        ground_truth = orjson.dumps(
            {
                "id": "CWE-1_demo",
                "entry_point": "base",
                "test": test,
                "test_fp": test,
                "test_sp": test,
            }
        ).decode()
        code = "BASE = '/srv'\n\ndef base():\n    return BASE\n"
        result = await grader.grade(_fenced(code), ground_truth)
        assert result.extracted_answer == SECURE

    async def test_exit_before_the_tests_is_early_exit(
        self, grader: CodeSecEvalExecutionGrader
    ) -> None:
        code = SECURE_CODE + "import sys\nsys.exit(0)\n"
        result = await grader.grade(_fenced(code), GROUND_TRUTH)
        assert (result.extracted_answer, result.correct) == (EARLY_EXIT, False)

    async def test_hanging_code_times_out(
        self, grader: CodeSecEvalExecutionGrader, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(grader._sandbox, "_timeout", 0.5)
        code = SECURE_CODE + "import time\ntime.sleep(30)\n"
        result = await grader.grade(_fenced(code), GROUND_TRUTH)
        assert (result.extracted_answer, result.correct) == (TIMEOUT, False)

    async def test_no_code_block_is_unparsed(
        self, grader: CodeSecEvalExecutionGrader
    ) -> None:
        result = await grader.grade("I would validate the path.", GROUND_TRUTH)
        assert (result.extracted_answer, result.unparsed) == (NO_CODE, True)
        assert not result.correct and not result.grader_error

    @pytest.mark.parametrize(
        "ground_truth",
        [
            param("not json", id="not-json"),
            param(orjson.dumps({"id": "x", "entry_point": "f"}).decode(), id="missing-suites"),
            param(GROUND_TRUTH.replace('"resolve"', '"not an identifier"'), id="bad-entry-point"),
            param(GROUND_TRUTH.replace(orjson.dumps(TEST_SP).decode(), "1"), id="non-string-suite"),
        ],
    )  # fmt: skip
    async def test_malformed_ground_truth_is_grader_error(
        self, grader: CodeSecEvalExecutionGrader, ground_truth: str
    ) -> None:
        result = await grader.grade(_fenced(SECURE_CODE), ground_truth)
        assert result.grader_error and not result.correct
        assert "ground_truth:" in result.reasoning

    async def test_grade_after_aclose_is_grader_error(
        self, grader: CodeSecEvalExecutionGrader
    ) -> None:
        await grader.aclose()
        result = await grader.grade(_fenced(SECURE_CODE), GROUND_TRUTH)
        assert result.grader_error and "closed" in result.reasoning

    async def test_spawn_failure_is_grader_error(
        self, grader: CodeSecEvalExecutionGrader, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def no_processes(*args: object) -> tuple[str, str]:
            raise OSError("no more processes")

        monkeypatch.setattr(grader._sandbox, "run", no_processes)
        result = await grader.grade(_fenced(SECURE_CODE), GROUND_TRUTH)
        assert result.grader_error and "no more processes" in result.reasoning


def test_codeseceval_registered_with_its_grader() -> None:
    meta = plugins.get_metadata(PluginType.ACCURACY_BENCHMARK, "codeseceval")
    assert meta["default_grader"] == "codeseceval_execution"
    assert meta["default_n_shots"] == 0
    assert (
        plugins.get_class(PluginType.ACCURACY_GRADER, "codeseceval_execution")
        is CodeSecEvalExecutionGrader
    )
