# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the fixture-provenance guard.

The guard exists because fixture capture tooling can record the capture host's
absolute paths into committed fixtures. The properties that matter are
the ones a wrong answer would silently break: that a host path is found
wherever it sits, that the planted canaries are left alone, and that a
non-host absolute path is not mistaken for one.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools import check_fixture_provenance as guard

CI_PYTHON = "/work-data/ci-host/evidence/venv/bin/python"
HOME_PYTHON = "/home/someone/.cache/run-1234/scratch/venv/bin/python"
ORACLE_ROOT = "<oracle-root>"


def test_finds_a_host_path_with_its_key_trail() -> None:
    found = guard.host_paths({"provenance": {"python_executable": CI_PYTHON}})
    assert found == [("provenance.python_executable", CI_PYTHON)]


def test_finds_host_paths_inside_lists() -> None:
    found = guard.host_paths({"modules": [{"path": CI_PYTHON}, {"path": HOME_PYTHON}]})
    assert [t for t, _ in found] == ["modules[0].path", "modules[1].path"]


def test_finds_a_host_path_embedded_in_a_message() -> None:
    """A captured message names a path mid-sentence; that occurrence is the leak."""
    value = f"Configuration file not found: {CI_PYTHON}\nFile: {CI_PYTHON}"
    assert guard.host_paths({"stderr": value}) == [("stderr", value)]


def test_leaves_a_path_rooted_at_a_placeholder_alone() -> None:
    """`<RUN>/scratch/...` names a documented placeholder, not the host."""
    assert guard.host_paths({"trial_uri": "file://<RUN>/scratch/jobs/x/y"}) == []
    assert guard.host_paths({"path": "<RUN>/scratch/tasks/smoke"}) == []


def test_leaves_the_planted_canary_alone() -> None:
    """The canary is asserted by the eval-export tests; redacting it breaks them."""
    for canary in sorted(guard.CANARIES):
        assert guard.host_paths({"checkout": canary}) == []


def test_does_not_mistake_a_url_path_for_a_host_path() -> None:
    assert guard.host_paths({"endpoint": "/v1/chat/completions"}) == []
    assert guard.host_paths({"relative": "crates/aiperf/src/lib.rs"}) == []


def test_the_rule_matches_every_host_prefix_the_fixtures_carried() -> None:
    """Every mount prefix a capture host writes must be caught."""
    for value in (
        CI_PYTHON,
        HOME_PYTHON,
        "/nvme/tmp/config-validation-errors/x/config.yaml",
        "/mnt/4tb/docker",
    ):
        assert guard.HOST_PATH.search(value), value


def make_repo(root: Path, files: dict[str, str]) -> Path:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        subprocess.run(["git", "-C", str(root), "add", name], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "init",
        ],
        check=True,
    )
    return root


def test_guard_fails_on_a_fixture_carrying_a_host_path(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"f.json": json.dumps({"python_executable": CI_PYTHON})})
    # main() reads argv, so exercise the same path the CLI does.
    result = subprocess.run(
        [sys.executable, str(Path(guard.__file__)), "--root", str(root)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "python_executable" in result.stdout


def test_guard_passes_on_a_clean_fixture(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {"f.json": json.dumps({"python_executable": f"{ORACLE_ROOT}/python"})},
    )
    code = subprocess.run(
        [sys.executable, str(Path(guard.__file__)), "--root", str(root)],
        capture_output=True,
        text=True,
    ).returncode
    assert code == 0
