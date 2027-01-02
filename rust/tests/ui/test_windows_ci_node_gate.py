# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Windows CI legs must run tests/ui and prove Node.js is installed first.

tests/ui's Node-dependent cases SKIP when node is absent from PATH (see
tests/ui/conftest.py), so a node-less Windows runner would report the UI leg
green without executing a single JavaScript case. The unit-test consumers in
rust-python-tests-platform.yml (called once per platform by
rust-python-tests.yml) must
therefore gate the Windows test step behind an explicit Node-availability
check that FAILS the job, and must include tests/ui in what it runs.
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
_CALLER = _WORKFLOWS / "rust-python-tests.yml"
_WORKFLOW = _WORKFLOWS / "rust-python-tests-platform.yml"

_WINDOWS_CONDITION = "runner.os == 'Windows'"


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict[str, Any]]:
    return _workflow()["jobs"]["build"]["steps"]


def _condition_parts(step: dict[str, Any]) -> set[str]:
    """Read the workflow's explicit AND conjuncts, including step outcomes."""
    condition = str(step.get("if") or "")
    condition = condition.removeprefix("${{").removesuffix("}}")
    return {part.strip() for part in condition.split("&&")}


def _is_windows_gated(step: dict[str, Any]) -> bool:
    return _WINDOWS_CONDITION in _condition_parts(step)


def _pytest_command_line(step: dict[str, Any]) -> str:
    commands = [
        line
        for line in step.get("run", "").splitlines()
        if re.match(r"^[ \t]*uv[ \t]+run[ \t]+--no-sync[ \t]+pytest(?:[ \t]|$)", line)
    ]
    assert len(commands) == 1, (
        "the Windows test step must execute exactly one pytest command"
    )
    return commands[0]


def _windows_test_step_index(steps: list[dict[str, Any]]) -> int:
    # Diagnostic Python may mention pytest without executing it. The producer's
    # stable ID identifies the consumer; still verify its OS and real command.
    matches = [i for i, step in enumerate(steps) if step.get("id") == "windows-tests"]
    assert len(matches) == 1, "expected exactly one windows-tests step"
    index = matches[0]
    assert _is_windows_gated(steps[index]), "the Windows test step must be OS-gated"
    _pytest_command_line(steps[index])
    return index


def test_windows_leg_runs_ui_tests() -> None:
    steps = _steps()
    command = _pytest_command_line(steps[_windows_test_step_index(steps)])
    assert re.search(r"(?:^|[ \t])tests/ui(?:[ \t]|$)", command), (
        "the actual Windows pytest invocation must collect tests/ui"
    )


def test_node_availability_gate_fails_windows_job_before_ui_tests() -> None:
    steps = _steps()
    test_idx = _windows_test_step_index(steps)

    gates = [
        (i, step)
        for i, step in enumerate(steps)
        if step.get("id") == "windows-node-proof"
    ]
    assert len(gates) == 1, "expected exactly one windows-node-proof step"
    gate_idx, gate = gates[0]
    assert _is_windows_gated(gate), "the Node.js proof must be Windows-gated"
    assert gate_idx < test_idx, "the Node.js gate must run before the Windows test step"
    assert "steps.windows-node-proof.outcome == 'success'" in _condition_parts(
        steps[test_idx]
    ), "failed Node proof must prevent the Windows pytest step"
    assert gate.get("shell") == "bash", "Node availability must fail fast under Bash"
    assert gate.get("continue-on-error") is not True, (
        "the Node.js gate must be allowed to fail the job"
    )
    # `command -v node` exits nonzero when node is missing; under bash's
    # fail-fast default the step (and therefore the job) fails instead of
    # silently skipping every JavaScript case.
    assert re.search(r"(?m)^[ \t]*command[ \t]+-v[ \t]+node[ \t]*$", gate["run"])
    assert re.search(r"(?m)^[ \t]*node[ \t]+--version[ \t]*$", gate["run"])


def test_windows_matrix_keeps_x64_and_arm_legs() -> None:
    """The gate condition covers both legs only while both are called."""
    caller = yaml.safe_load(_CALLER.read_text(encoding="utf-8"))
    platforms = {
        job["with"]["os"]
        for job in caller["jobs"].values()
        if job.get("uses") == "./.github/workflows/rust-python-tests-platform.yml"
    }
    assert "windows" in platforms, "Windows x64 leg missing from the callers"
    assert "windows-arm" in platforms, "Windows ARM leg missing from the callers"
    # Both Windows platforms run the same consumer job, so the Node gate and
    # the pytest step above are exercised by every Windows Python leg.
    assert _workflow()["jobs"]["build"]["strategy"]["matrix"]["python-version"]


@pytest.mark.parametrize("host_platform", ["linux", "darwin", "win32"])
def test_diagnostic_text_never_becomes_a_windows_test_or_node_step(
    monkeypatch: pytest.MonkeyPatch,
    host_platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", host_platform)
    steps = _steps()
    expected = next(
        i for i, step in enumerate(steps) if step.get("id") == "windows-tests"
    )
    diagnostics = [
        {
            "if": _WINDOWS_CONDITION,
            "run": "python - <<'PY'\nprint(\"pytest tests/ui\")\nPY",
        },
        {
            "if": _WINDOWS_CONDITION,
            "run": "python - <<'PY'\nprint(\"command -v node; node --version\")\nPY",
        },
    ]
    mutated = diagnostics + steps
    assert _windows_test_step_index(mutated) == expected + len(diagnostics)
    monkeypatch.setattr(sys.modules[__name__], "_steps", lambda: mutated)
    test_windows_leg_runs_ui_tests()
    test_node_availability_gate_fails_windows_job_before_ui_tests()


@pytest.mark.parametrize("host_platform", ["linux", "darwin"])
@pytest.mark.parametrize("step_id", ["windows-tests", "windows-node-proof"])
@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_missing_or_duplicate_stable_gate_ids_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    host_platform: str,
    step_id: str,
    mutation: str,
) -> None:
    monkeypatch.setattr(sys, "platform", host_platform)
    test_windows_leg_runs_ui_tests()
    test_node_availability_gate_fails_windows_job_before_ui_tests()
    steps = copy.deepcopy(_steps())
    target = next(step for step in steps if step.get("id") == step_id)
    if mutation == "missing":
        steps.remove(target)
    else:
        steps.append(copy.deepcopy(target))
    monkeypatch.setattr(sys.modules[__name__], "_steps", lambda: steps)
    with pytest.raises(AssertionError, match="expected exactly one"):
        test_node_availability_gate_fails_windows_job_before_ui_tests()


@pytest.mark.parametrize("host_platform", ["linux", "darwin"])
@pytest.mark.parametrize(
    "mutation",
    [
        "node-can-fail",
        "node-after-tests",
        "node-not-windows",
        "node-wrong-shell",
        "node-command-missing",
        "node-command-only-diagnostic",
        "success-guard-missing",
        "test-not-windows",
        "pytest-command-missing",
        "ui-collection-missing",
        "ui-only-diagnostic",
    ],
)
def test_weakened_node_or_test_contract_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    host_platform: str,
    mutation: str,
) -> None:
    monkeypatch.setattr(sys, "platform", host_platform)
    test_windows_leg_runs_ui_tests()
    test_node_availability_gate_fails_windows_job_before_ui_tests()
    steps = copy.deepcopy(_steps())
    test = next(step for step in steps if step.get("id") == "windows-tests")
    node = next(step for step in steps if step.get("id") == "windows-node-proof")
    if mutation == "node-can-fail":
        node["continue-on-error"] = True
    elif mutation == "node-after-tests":
        steps.remove(node)
        steps.append(node)
    elif mutation == "node-not-windows":
        node["if"] = "${{ !cancelled() }}"
    elif mutation == "node-wrong-shell":
        node["shell"] = "pwsh"
    elif mutation == "node-command-missing":
        node["run"] = "echo node"
    elif mutation == "node-command-only-diagnostic":
        node["run"] = "python - <<'PY'\nprint(\"command -v node; node --version\")\nPY"
    elif mutation == "success-guard-missing":
        test["if"] = test["if"].replace(
            " && steps.windows-node-proof.outcome == 'success'", ""
        )
    elif mutation == "test-not-windows":
        test["if"] = test["if"].replace(_WINDOWS_CONDITION, "true")
    elif mutation == "pytest-command-missing":
        test["run"] = "python - <<'PY'\nprint(\"pytest tests/ui\")\nPY"
    elif mutation == "ui-only-diagnostic":
        test["run"] = (
            test["run"].replace("tests/ui", "tests/unit")
            + '\nprintf "%s\\n" "tests/ui"\n'
        )
    else:
        test["run"] = test["run"].replace("tests/ui", "tests/unit")
    monkeypatch.setattr(sys.modules[__name__], "_steps", lambda: steps)
    with pytest.raises(AssertionError):
        test_windows_leg_runs_ui_tests()
        test_node_availability_gate_fails_windows_job_before_ui_tests()
