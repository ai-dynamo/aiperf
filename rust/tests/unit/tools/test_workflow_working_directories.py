# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No workflow `run:` step may start in a directory that checkout creates.

A job whose default `run.working-directory` is a repository subdirectory
(`rust`) cannot run a shell step before `actions/checkout`: the directory does
not exist yet and the runner fails to start bash ("An error occurred trying to
start process '/usr/bin/bash' with working directory '.../rust'. No such file
or directory"). Such a step must name its own working directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tools.repo_layout import REPO_ROOT as REPOSITORY_ROOT

_ROOT_DIRECTORIES = {None, ".", "./"}


def _workflows() -> list[Path]:
    directory = REPOSITORY_ROOT / ".github/workflows"
    return sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")])


def _run_directory(document: dict, job: dict) -> str | None:
    workflow_default = ((document.get("defaults") or {}).get("run") or {}).get(
        "working-directory"
    )
    return ((job.get("defaults") or {}).get("run") or {}).get(
        "working-directory", workflow_default
    )


def _pre_checkout_offenders(document: dict) -> list[str]:
    offenders = []
    for name, job in (document.get("jobs") or {}).items():
        directory = _run_directory(document, job)
        if directory in _ROOT_DIRECTORIES:
            continue
        for index, step in enumerate(job.get("steps") or []):
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                break
            if "run" in step and "working-directory" not in step:
                label = step.get("name", f"step {index}")
                offenders.append(f"{name}: {label!r} runs in {directory!r}")
    return offenders


@pytest.mark.parametrize("workflow", _workflows(), ids=lambda path: path.name)
def test_no_run_step_starts_in_a_directory_checkout_has_not_created(
    workflow: Path,
) -> None:
    assert _pre_checkout_offenders(yaml.safe_load(workflow.read_text())) == []


def test_pre_checkout_scan_reports_an_unscoped_step() -> None:
    document = {
        "jobs": {
            "build": {
                "defaults": {"run": {"working-directory": "rust"}},
                "steps": [
                    {"name": "Free disk space", "run": "df -h"},
                    {"name": "Scoped", "run": "df -h", "working-directory": "."},
                    {"uses": "actions/setup-python@v6"},
                    {"uses": "actions/checkout@v6"},
                    {"name": "After checkout", "run": "make"},
                ],
            },
            "root": {"steps": [{"name": "No default", "run": "true"}]},
        }
    }
    assert _pre_checkout_offenders(document) == [
        "build: 'Free disk space' runs in 'rust'"
    ]


def test_pre_checkout_scan_honours_a_workflow_level_default() -> None:
    document = {
        "defaults": {"run": {"working-directory": "rust"}},
        "jobs": {"job": {"steps": [{"name": "Early", "run": "true"}]}},
    }
    assert _pre_checkout_offenders(document) == ["job: 'Early' runs in 'rust'"]
