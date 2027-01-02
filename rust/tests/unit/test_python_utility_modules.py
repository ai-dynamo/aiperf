# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-level contracts for Python-owned utility module entry points."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "arguments", "expected_help"),
    [
        ("aiperf.plot", ["--help"], ["--output", "--mlflow-run-id"]),
        (
            "aiperf.analyze",
            ["--help"],
            ["swim-lane", "turn-messages"],
        ),
        (
            "aiperf.analyze",
            ["swim-lane", "--help"],
            ["--concurrency", "--ramp", "--html"],
        ),
        (
            "aiperf.analyze",
            ["turn-messages", "--help"],
            ["--limit-conversations", "--max-turns", "--content-cap"],
        ),
    ],
)
def test_python_utility_module_exposes_command_help(
    module: str, arguments: list[str], expected_help: list[str]
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, *arguments],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    for fragment in expected_help:
        assert fragment in result.stdout
