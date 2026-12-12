# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CI recipe's test tiers and failure propagation."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import orjson
import pytest

from aiperf.common.constants import IS_WINDOWS

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX CI runs the Makefile recipe.")
@pytest.mark.parametrize("flatten_continuations", [False, True], ids=["gnu", "apple"])
@pytest.mark.parametrize("coverage", [0, 1], ids=["no-coverage", "coverage"])
@pytest.mark.parametrize(
    ("component_workers", "statuses"),
    [
        pytest.param(None, (0, 0, 0), id="parallel-all-pass"),
        pytest.param(None, (1, 0, 0), id="parallel-unit-fails"),
        pytest.param(None, (0, 2, 0), id="parallel-zmq-fails"),
        pytest.param(None, (0, 0, 5), id="parallel-component-fails"),
        pytest.param(None, (1, 2, 5), id="parallel-all-fail"),
        pytest.param("0", (0, 0, 0), id="serial-all-pass"),
    ],
)
def test_ci_recipe_runs_every_tier_and_preserves_failures(
    tmp_path: Path,
    flatten_continuations: bool,
    coverage: int,
    component_workers: str | None,
    statuses: tuple[int, int, int],
) -> None:
    """Apple make removes continued newlines before passing recipes to bash."""
    make = shutil.which("make")
    bash = shutil.which("bash")
    if make is None or bash is None:
        pytest.skip("The POSIX recipe requires make and bash.")

    (tmp_path / "Makefile").write_bytes((REPO_ROOT / "Makefile").read_bytes())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_path = tmp_path / "calls.jsonl"
    fake_pytest = bin_dir / "pytest"
    fake_pytest.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, orjson\n"
        "with open(os.environ['FAKE_PYTEST_CALLS'], 'ab') as calls:\n"
        "    calls.write(orjson.dumps(sys.argv[1:]) + b'\\n')\n"
        "statuses = orjson.loads(os.environ['FAKE_PYTEST_STATUSES'])\n"
        "sys.exit(statuses[sys.argv[1]])\n"
    )
    fake_pytest.chmod(0o755)
    tiers = ["tests/unit", "tests/zmq", "tests/component_integration"]
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "TERM": "dumb",
        "FAKE_PYTEST_CALLS": str(calls_path),
        "FAKE_PYTEST_STATUSES": orjson.dumps(
            dict(zip(tiers, statuses, strict=True))
        ).decode(),
    }
    for variable in (
        "COMPONENT_TEST_WORKERS",
        "MAKEFLAGS",
        "MAKEOVERRIDES",
        "MFLAGS",
        "GNUMAKEFLAGS",
    ):
        env.pop(variable, None)
    expanded = subprocess.run(
        [
            make,
            "--no-print-directory",
            "-n",
            "test-ci",
            "activate_venv=:",
            f"COV={coverage}",
            "args=--fake-option=value",
            *(
                [f"COMPONENT_TEST_WORKERS={component_workers}"]
                if component_workers is not None
                else []
            ),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert expanded.returncode == 0, expanded.stdout + expanded.stderr
    recipe = expanded.stdout
    if flatten_continuations:
        recipe = recipe.replace("\\\n", "")
    result = subprocess.run(
        [bash, "-c", recipe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    calls = [orjson.loads(line) for line in calls_path.read_text().splitlines()]
    assert [call[0] for call in calls] == tiers
    assert "tests/ui" in calls[0]
    assert calls[0][calls[0].index("-n") + 1] == "auto"
    assert calls[2][calls[2].index("-n") + 1] == (component_workers or "auto")
    assert result.returncode == sum(statuses), result.stdout + result.stderr
    assert "Running zmq real-transport tests" in result.stdout
    assert "Running component integration tests" in result.stdout
    assert ("--no-looptime" in calls[1]) and all(
        "--no-looptime" not in call for call in [calls[0], calls[2]]
    )
    for index, call in enumerate(calls):
        assert "--fake-option=value" in call
        assert (
            call[call.index("-m") + 1] == "not performance and not stress and not slow"
        )
        if coverage:
            assert "--cov=src/aiperf" in call
            assert "--cov-branch" in call
            assert ("--cov-append" in call) == (index > 0)
        else:
            assert not any(arg.startswith("--cov") for arg in call)
    if coverage:
        assert "--cov-report=" in calls[0]
        assert "--cov-report=" in calls[1]
        for report in ["html", "xml", "term"]:
            assert f"--cov-report={report}" in calls[2]
