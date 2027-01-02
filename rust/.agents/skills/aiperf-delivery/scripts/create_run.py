#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create one private AIPerf delivery run directory and print its absolute path."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import time
from pathlib import Path
from types import ModuleType


def load_run_storage() -> ModuleType:
    """Load the sibling storage module by path so the script runs standalone."""
    path = Path(__file__).resolve().with_name("run_storage.py")
    spec = importlib.util.spec_from_file_location("aiperf_run_storage", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_storage = load_run_storage()

IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,127}$")
RUN_DIRECTORIES = (
    "commits",
    "journals",
    "logs",
    "receipts",
    "reports",
    "scratch",
    "scripts",
    "workers",
)


def validate_identifier(value: str, label: str) -> str:
    """Reject path-like names that would alter the durable run layout."""
    if not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(
            f"{label} must match {IDENTIFIER_PATTERN.pattern!r}: {value!r}"
        )
    return value


def git_project() -> str:
    """Return repository identity shared by ordinary linked worktrees."""
    completed = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ValueError(
            "cannot determine project outside a Git worktree; pass --project"
        )
    common = Path(completed.stdout.strip())
    if common.name != ".git":
        raise ValueError("ambiguous Git directory layout; pass --project")
    try:
        return validate_identifier(common.parent.name.lower(), "project")
    except ValueError as error:
        raise ValueError(f"{error}; pass --project with a valid identifier") from error


def create_run(project: str, name: str, configured: Path) -> Path:
    """Create a unique private run beneath the configured storage root."""
    validate_identifier(project, "project")
    validate_identifier(name, "run name")
    root, root_fd = run_storage.open_root(configured, create=True)
    try:
        project_fd = run_storage.open_child(root_fd, project, create=True)
    finally:
        os.close(root_fd)
    try:
        while True:
            run_name = f"{time.time_ns()}-{name}"
            try:
                os.mkdir(run_name, mode=0o700, dir_fd=project_fd)
            except FileExistsError:
                continue
            break
        run_fd = run_storage.open_child(project_fd, run_name)
        try:
            for directory in RUN_DIRECTORIES:
                os.mkdir(directory, mode=0o700, dir_fd=run_fd)
        finally:
            os.close(run_fd)
    finally:
        os.close(project_fd)
    return root / project / run_name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="run name: lowercase letters, digits and '-'")
    parser.add_argument(
        "--project",
        help="project identifier (default: the Git repository directory name)",
    )
    parser.add_argument(
        "--root",
        help=(
            "storage root (default: $"
            f"{run_storage.ROOT_ENVIRONMENT_VARIABLE}, else .agents/runs"
            " beside the skills directory)"
        ),
    )
    args = parser.parse_args()

    try:
        name = validate_identifier(args.name, "run name")
        project = (
            validate_identifier(args.project, "project")
            if args.project is not None
            else git_project()
        )
        run_dir = create_run(project, name, run_storage.configured_root(args.root))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
