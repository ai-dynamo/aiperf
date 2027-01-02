# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the baseline wrapper through its real subprocess boundary."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import orjson
import pytest

WRAPPER = Path(__file__).resolve().parents[3] / "tools/ruff_baselined.py"

# The fake console executable below uses a POSIX shebang and executable mode.
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux console fixture")


def run_wrapper(
    tmp_path: Path, body: str, *args: str
) -> subprocess.CompletedProcess[str]:
    """Run an isolated wrapper with a controlled replacement Ruff executable."""
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    shutil.copyfile(WRAPPER, tools / WRAPPER.name)
    fake = tmp_path / "fake"
    fake.mkdir(exist_ok=True)
    executable = fake / "ruff"
    executable.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "if '--show-files' in sys.argv:\n"
        "    print('src/aiperf/example.py')\n"
        "    sys.exit(0)\n" + body
    )
    executable.chmod(0o755)
    source = tmp_path / "src/aiperf"
    source.mkdir(parents=True, exist_ok=True)
    (tmp_path / "example.py").touch()
    env = {**os.environ, "PATH": str(fake)}
    return subprocess.run(
        [sys.executable, str(tools / WRAPPER.name), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("body", "cause"),
    [
        (
            "import sys; sys.stderr.write('No module named ruff\\n'); sys.exit(1)",
            "No module named ruff",
        ),
        ("import sys; sys.exit(1)", "no JSON output"),
        ("pass", "no JSON output"),
        (
            "import sys; sys.stderr.write('ruff failed: bad config\\n'); sys.exit(2)",
            "bad config",
        ),
        ("print('not JSON')", "invalid JSON"),
        ("print('{}')", "must be an array"),
        ("print('[{}]'); raise SystemExit(1)", "invalid violation record"),
        ("print('[]'); raise SystemExit(1)", "inconsistent"),
    ],
)
def test_tool_failure_is_not_a_clean_check(
    tmp_path: Path, body: str, cause: str
) -> None:
    """Absent, broken, and malformed Ruff results fail closed with their cause."""
    result = run_wrapper(tmp_path, body)
    assert result.returncode == 2, result.stderr
    assert cause in result.stderr
    assert "OK" not in result.stdout
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("field", ["filename", "code", "message", "row", "column"])
def test_wrong_type_violation_fails_closed(tmp_path: Path, field: str) -> None:
    """Malformed fields cannot escape later as an identifier-resolution error."""
    entry = {
        "filename": "example.py",
        "code": "TID251",
        "location": {"row": 1, "column": 1},
        "message": "`json.dumps` is banned",
    }
    if field in ("row", "column"):
        entry["location"][field] = None
    else:
        entry[field] = None
    body = f"print({orjson.dumps([entry]).decode()!r}); raise SystemExit(1)"
    result = run_wrapper(tmp_path, body)
    assert result.returncode == 2, result.stderr
    assert field in result.stderr
    assert "invalid violation record" in result.stderr
    assert "Traceback" not in result.stderr


def test_clean_ruff_is_success(tmp_path: Path) -> None:
    """A real JSON empty array with status zero remains a clean check."""
    result = run_wrapper(tmp_path, "print('[]')")
    assert result.returncode == 0, result.stderr
    assert "OK (0 total, 0 baselined, 0 new)" in result.stdout


@pytest.mark.parametrize("baselined", [False, True])
def test_violation_paths_unchanged(tmp_path: Path, baselined: bool) -> None:
    """Known violations pass and new violations still exit one."""
    source = tmp_path / "src/aiperf/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("def example():\n    pass\n")
    entry = {
        "filename": str(source),
        "code": "ANN201",
        "location": {"row": 1, "column": 1},
        "message": "Missing return type annotation",
    }
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ruff_baseline.json").write_bytes(
        orjson.dumps(
            {
                "violations": [["ANN201", "src/aiperf/example.py", "example"]]
                if baselined
                else []
            }
        )
    )
    body = f"print({orjson.dumps([entry]).decode()!r}); raise SystemExit(1)"
    result = run_wrapper(tmp_path, body)
    assert result.returncode == (0 if baselined else 1), result.stderr
    assert (
        ("1 baselined" in result.stdout)
        if baselined
        else ("1 NEW violation" in result.stderr)
    )


def test_regeneration_failure_preserves_baseline(tmp_path: Path) -> None:
    """The second full-tree invocation must also report a tool failure."""
    tools = tmp_path / "tools"
    tools.mkdir()
    baseline = tools / "ruff_baseline.json"
    baseline.write_text('{"violations": []}\n')
    original = baseline.read_bytes()
    result = run_wrapper(
        tmp_path,
        "import sys\nif 'example.py' in sys.argv: print('[]')\nelse: sys.exit(1)\n",
        "--regenerate-baseline",
        "example.py",
    )
    assert result.returncode == 2, result.stderr
    assert "no JSON output" in result.stderr
    assert baseline.read_bytes() == original


@pytest.mark.parametrize("path", ["missing.py", ""])
def test_missing_input_fails_closed(tmp_path: Path, path: str) -> None:
    """A typo or empty path must not report a clean lint run."""
    result = run_wrapper(tmp_path, "print('[]')", path)
    assert result.returncode == 2
    assert "input path does not exist" in result.stderr
    assert "OK" not in result.stdout


@pytest.mark.parametrize(
    "payload",
    ["not json", "[]", "{}", '{"violations": null}', '{"violations": [[1, 2, 3]]}'],
)
def test_corrupt_baseline_is_tool_failure(tmp_path: Path, payload: str) -> None:
    """Invalid baseline syntax and shape produce status two without a traceback."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ruff_baseline.json").write_text(payload)
    result = run_wrapper(tmp_path, "print('[]')")
    assert result.returncode == 2
    assert "could not load baseline" in result.stderr
    assert "Traceback" not in result.stderr


def test_empty_discovery_fails_closed(tmp_path: Path) -> None:
    """An existing directory with no Ruff-selected files is not a lint check."""
    run_wrapper(tmp_path, "print('[]')")
    executable = tmp_path / "fake/ruff"
    executable.write_text(f"#!{sys.executable}\n")
    result = subprocess.run(
        [sys.executable, str(tmp_path / "tools/ruff_baselined.py")],
        env={**os.environ, "PATH": str(executable.parent)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "discover any Python input files" in result.stderr


def test_unlaunchable_ruff_fails_closed(tmp_path: Path) -> None:
    """A selected executable that cannot start reports a tool failure."""
    run_wrapper(tmp_path, "print('[]')")
    (tmp_path / "fake/ruff").write_text("#!/nonexistent/python\n")
    result = subprocess.run(
        [sys.executable, str(tmp_path / "tools/ruff_baselined.py")],
        env={**os.environ, "PATH": str(tmp_path / "fake")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "could not start ruff" in result.stderr
    assert "Traceback" not in result.stderr
