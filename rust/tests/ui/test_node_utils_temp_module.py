# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run_node() executes scripts via a bounded-lifetime temporary .mjs module.

Windows caps a CreateProcess command line at ~32K characters, so the large
harness scripts in this directory cannot be passed via ``node -e`` there.
run_node() writes the script to a temporary .mjs file instead; these tests
pin that contract: over-limit scripts still run, the temp file is removed on
the success, failure, AND timeout paths, and module content with CRLF line
endings or space-bearing paths (the Windows path shapes) still imports.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.ui.node_utils import requires_node, run_node

# Comfortably over Windows's ~32K CreateProcess command-line limit; a script
# of this size could not survive as a `node -e` argument there.
_OVER_LIMIT_SCRIPT = f"// {'x' * 131072}\nconsole.log('over-limit-ok');"


@requires_node
def test_run_node_executes_script_beyond_windows_command_line_limit() -> None:
    assert run_node(_OVER_LIMIT_SCRIPT) == "over-limit-ok"


@requires_node
def test_run_node_executes_crlf_script_content() -> None:
    """CRLF content must survive: spliced sources can carry Windows endings."""
    script = "const answer = 6 * 7;\r\nconsole.log('crlf-ok', answer);\r\n"
    assert run_node(script) == "crlf-ok 42"


@requires_node
def test_run_node_imports_module_via_quoted_file_uri(tmp_path: Path) -> None:
    """The `from {path.as_uri()!r}` pattern resolves on space-bearing paths.

    Windows checkouts live under paths like ``C:\\Users\\runneradmin with
    space\\...``; a quoted ``file://`` URI is the only import specifier that
    survives them (a bare ``as_posix()`` path is not a valid module specifier).
    """
    module_dir = tmp_path / "checkout dir with spaces"
    module_dir.mkdir()
    helper = module_dir / "helper.mjs"
    helper.write_text("export const answer = 42;\n", encoding="utf-8")

    script = f"""
        import {{ answer }} from {helper.as_uri()!r};
        console.log('import-ok', answer);
    """
    assert run_node(script) == "import-ok 42"


def _capture_argv(monkeypatch: pytest.MonkeyPatch, run_side_effect) -> list[list[str]]:
    """Patch subprocess.run inside node_utils and record every argv it sees."""
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append(list(argv))
        return run_side_effect(argv)

    monkeypatch.setattr("tests.ui.node_utils.subprocess.run", fake_run)
    return seen


def test_run_node_removes_temp_module_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, str] = {}

    def ok(argv):
        held["path"] = argv[1]
        # The module file must exist for the duration of the node call.
        assert Path(held["path"]).read_text(encoding="utf-8") == "console.log(1);"
        return subprocess.CompletedProcess(argv, 0, stdout="done\n", stderr="")

    seen = _capture_argv(monkeypatch, ok)

    assert run_node("console.log(1);") == "done"
    assert seen == [["node", held["path"]]]
    assert held["path"].endswith(".mjs")
    assert not Path(held["path"]).exists(), "temp .mjs must be unlinked on success"


def test_run_node_removes_temp_module_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, str] = {}

    def fail(argv):
        held["path"] = argv[1]
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")

    _capture_argv(monkeypatch, fail)

    with pytest.raises(AssertionError, match="boom"):
        run_node("process.exit(1);")
    assert not Path(held["path"]).exists(), "temp .mjs must be unlinked on failure"


def test_run_node_removes_temp_module_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, str] = {}

    def hang(argv):
        held["path"] = argv[1]
        raise subprocess.TimeoutExpired(cmd=argv, timeout=1)

    _capture_argv(monkeypatch, hang)

    with pytest.raises(subprocess.TimeoutExpired):
        run_node("setInterval(() => {}, 1_000_000);", timeout=1)
    assert not Path(held["path"]).exists(), "temp .mjs must be unlinked on timeout"


def test_run_node_failure_still_raises_assertion_with_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nonzero exit raises AssertionError carrying stderr."""

    def fail(argv):
        return subprocess.CompletedProcess(argv, 2, stdout="partial stdout", stderr="")

    _capture_argv(monkeypatch, fail)

    # stderr empty -> falls back to stdout so the failure still carries output.
    with pytest.raises(AssertionError, match="partial stdout"):
        run_node("process.exit(2);")
