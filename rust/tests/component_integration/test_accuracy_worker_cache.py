# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real evaluator-process coverage with local MMLU-Pro rows, not a pinned install.

Only dataset acquisition and the evaluator's locked-environment check are
replaced. The loader, grader, public/private paging and import operations run
unchanged. Producer-identity rejection belongs to the supervisor, not this
protocol.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.component_integration

_SOURCE = Path(__file__).resolve().parents[2] / "src"
_IMPORT_TRAP = """
import importlib.abc
import sys

class NoCodegen(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("aiperf.accuracy.graders._codegen_worker"):
            raise AssertionError("text evaluator imported codegen: " + fullname)

sys.meta_path.insert(0, NoCodegen())
"""
_LOCAL_MMLU = """
import json
from pathlib import Path
from aiperf.accuracy.benchmarks import mmlu_pro
from aiperf.rust_shims import accuracy_worker as worker

source = Path(sys.argv[2])
restore_only = sys.argv[3] == "restore"

def local_dataset(*args, **kwargs):
    if restore_only:
        raise AssertionError("archive restoration reopened dataset acquisition")
    assert args == (mmlu_pro.DATASET_NAME,)
    assert kwargs == {"revision": worker._REGISTRATIONS["mmlu-pro"].dataset_revision}
    return json.loads(source.read_text())

mmlu_pro.load_dataset = local_dataset
# This fixture exercises worker semantics only; it skips the locked-environment check.
worker._verify_locked_environment = lambda: None
"""


def _exchange(
    script: str,
    requests: list[dict[str, Any]],
    *arguments: str,
    private_canary: str | None = None,
    expected_errors: frozenset[int] = frozenset(),
) -> tuple[int, list[dict[str, Any]]]:
    bootstrap = "import sys\nsys.path.insert(0, sys.argv[1])\n"
    with subprocess.Popen(
        [sys.executable, "-I", "-c", bootstrap + script, str(_SOURCE), *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(
                "".join(json.dumps(request) + "\n" for request in requests), timeout=30
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        assert process.returncode == 0, stderr
        lines = stdout.splitlines()
        replies = [json.loads(line) for line in lines]
        assert [reply["id"] for reply in replies] == [item["id"] for item in requests]
        assert {reply["id"] for reply in replies if not reply["ok"]} == expected_errors
        if private_canary is not None:
            assert private_canary not in stderr
            for request, line in zip(requests, lines, strict=True):
                if request["op"].strip() != "export_prepared":
                    assert private_canary not in line
        assert replies[-1]["result"] == {"shutdown": True}
        return process.pid, [
            reply["result"] if reply["ok"] else reply["error"] for reply in replies
        ]


def test_hello_shutdown_does_not_import_codegen_or_logger() -> None:
    script = (
        _IMPORT_TRAP
        + """
class NoCodegenDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"orjson", "aiperf.common.aiperf_logger"}:
            raise AssertionError("hello imported codegen dependency: " + fullname)

sys.meta_path.insert(0, NoCodegenDependencies())
from aiperf.rust_shims import accuracy_worker as worker
raise SystemExit(worker.serve())
"""
    )
    _, results = _exchange(
        script,
        [
            {"id": 1, "op": "hello", "protocol": 1},
            {"id": 2, "op": "shutdown"},
        ],
    )
    assert results[0]["worker_source_sha256"]
    assert "export_prepared" in results[0]["capabilities"]


def test_mmlu_pro_private_archive_survives_source_deletion_between_processes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mmlu-pro.json"
    source.write_text(
        json.dumps(
            {
                "validation": [],
                "test": [
                    {
                        "question": "Which option is the private answer?",
                        "options": ["one", "two", "three", "N/A"],
                        "answer": "B",
                        "category": "math",
                    }
                ],
            }
        )
    )
    script = _IMPORT_TRAP + _LOCAL_MMLU + "\nraise SystemExit(worker.serve())\n"
    config = {"seed": 17, "tasks": ["math"], "n_shots": 0, "enable_cot": False}
    creator_pid, created = _exchange(
        script,
        [
            {"id": 1, "op": "hello", "protocol": 1},
            {"id": 2, "op": "load", "benchmark": " MMLU_PRO ", "config": config},
            {"id": 3, "op": "next_problems", "offset": 0, "limit": 16},
            {"id": 4, "op": "export_prepared", "offset": 0, "limit": 16},
            {"id": 5, "op": "shutdown"},
        ],
        str(source),
        "create",
    )
    identity, loaded, public, private, _ = created
    assert loaded["benchmark"] == "mmlu-pro"
    assert loaded["grader"] == "MMLUProGrader"
    assert loaded["problem_count"] == 1
    assert private["done"] and private["next_offset"] == 1
    assert public["items"] == [item["problem"] for item in private["items"]]
    assert "ground_truth" not in json.dumps(public)
    assert private["items"][0]["ground_truth"] == "B"
    problem = public["items"][0]
    assert problem["task"] == "math"
    assert "Which option" in problem["prompt"]
    assert "D. N/A" not in problem["prompt"]
    archive_path = tmp_path / "prepared.json"
    archive_path.write_text(
        json.dumps(
            {"identity": identity, "loaded": loaded, "config": config, **private}
        )
    )
    source.unlink()
    archive = json.loads(archive_path.read_text())
    restorer_pid, restored = _exchange(
        script,
        [
            {"id": 1, "op": "hello", "protocol": 1},
            {
                "id": 2,
                "op": "import_prepared_begin",
                "benchmark": loaded["benchmark"],
                "dataset": loaded["dataset"],
                "problem_count": loaded["problem_count"],
                "config": archive["config"],
                "grader_override": None,
            },
            {"id": 3, "op": "import_prepared_page", "items": archive["items"]},
            {"id": 4, "op": "import_prepared_finish"},
            {"id": 5, "op": "next_problems", "offset": 0, "limit": 16},
            {
                "id": 6,
                "op": "grade_batch",
                "items": [{"problem_id": problem["problem_id"], "response": "B"}],
            },
            {"id": 7, "op": "shutdown"},
        ],
        str(source),
        "restore",
    )
    assert restorer_pid != creator_pid
    assert restored[0] == archive["identity"]
    assert restored[1] == {"ready": True}
    assert restored[2] == {"imported": 1}
    assert restored[3] == loaded
    assert restored[4] == public
    grade = restored[5]["items"][0]
    assert grade["problem_id"] == problem["problem_id"]
    assert grade["correct"] is True
    assert grade["confidence"] == 1.0
    assert grade["extracted_answer"] == "B"
    assert "ground_truth" not in grade


@pytest.mark.parametrize("failing_grader", [False, True])
def test_private_answer_never_enters_public_grades_or_diagnostics(
    tmp_path: Path, failing_grader: bool
) -> None:
    from types import SimpleNamespace

    from aiperf.accuracy.graders.exact_match import ExactMatchGrader

    canary = "PRIVATE_ANSWER_CANARY_78aeea9c"
    control = asyncio.run(ExactMatchGrader(run=SimpleNamespace()).grade("A", canary))
    assert canary in control.reasoning  # The Python AIPerf grader really exposes it.
    assert control.correct is False
    source = tmp_path / "private-mmlu-pro.json"
    source.write_text(
        json.dumps(
            {
                "validation": [],
                "test": [
                    {
                        "question": "Choose an option.",
                        "options": ["one", "two"],
                        "answer": canary,
                        "category": "math",
                    }
                ],
            }
        )
    )
    config = {"seed": 17, "tasks": ["math"], "n_shots": 0}
    main = "\nraise SystemExit(worker.serve())\n"
    _, created = _exchange(
        _IMPORT_TRAP + _LOCAL_MMLU + main,
        [
            {
                "id": 1,
                "op": "load",
                "benchmark": "mmlu-pro",
                "config": config,
                "grader": "exact_match",
            },
            {"id": 2, "op": "export_prepared", "offset": 0, "limit": 16},
            {"id": 3, "op": "shutdown"},
        ],
        str(source),
        "create",
        private_canary=canary,
    )
    loaded, private, _ = created
    assert loaded["grader"] == "ExactMatchGrader"
    assert private["items"][0]["ground_truth"] == canary
    source.unlink()
    failure = """
import logging
from aiperf.accuracy.graders.exact_match import ExactMatchGrader

async def fail_with_private_diagnostics(self, response, ground_truth):
    try:
        raise RuntimeError("private cause " + ground_truth)
    except RuntimeError as cause:
        logging.getLogger("aiperf.accuracy.graders.exact_match").debug(
            "private helper diagnostic %s", ground_truth, exc_info=True
        )
        raise ValueError("private grading error " + ground_truth) from cause

ExactMatchGrader.grade = fail_with_private_diagnostics
"""
    debug = "\nimport os\nos.environ['AIPERF_ACCURACY_WORKER_LOG_LEVEL'] = 'DEBUG'\n"
    _, restored = _exchange(
        _IMPORT_TRAP + _LOCAL_MMLU + debug + (failure if failing_grader else "") + main,
        [
            {
                "id": 1,
                "op": "import_prepared_begin",
                "benchmark": "mmlu-pro",
                "dataset": loaded["dataset"],
                "problem_count": 1,
                "config": config,
                "grader_override": "exact_match",
            },
            {"id": 2, "op": "import_prepared_page", "items": private["items"]},
            {"id": 3, "op": "import_prepared_finish"},
            {"id": 4, "op": "next_problems", "offset": 0, "limit": 16},
            {
                "id": 5,
                "op": " grade_batch ",
                "items": [
                    {
                        "problem_id": private["items"][0]["problem"]["problem_id"],
                        "response": "A",
                    }
                ],
            },
            {"id": 6, "op": "export_prepared", "offset": 0, "limit": 16},
            {"id": 7, "op": "shutdown"},
        ],
        str(source),
        "restore",
        private_canary=canary,
        expected_errors=frozenset({5}) if failing_grader else frozenset(),
    )
    assert restored[2] == loaded
    assert restored[5] == private
    if failing_grader:
        assert restored[4] == {
            "kind": "ValueError",
            "message": "private evaluator grading failed; details omitted",
            "retryable": False,
        }
    else:
        grade = restored[4]["items"][0]
        assert grade["correct"] is control.correct
        assert grade["confidence"] == control.confidence
        assert grade["unparsed"] is control.unparsed
        assert grade["extracted_answer"] == control.extracted_answer
        assert grade["reasoning"] == "private evaluator grader reasoning omitted"
