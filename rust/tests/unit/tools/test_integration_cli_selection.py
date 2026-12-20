# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check integration executable selection without importing workload fixtures."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/integration/conftest.py"


@pytest.mark.parametrize(
    "platform,name", [("linux", "aiperf"), ("win32", "aiperf.exe")]
)
@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("ambient", [False, True])
def test_native_cli_is_selected_from_the_test_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    name: str,
    installed: bool,
    ambient: bool,
) -> None:
    """Select the platform executable beside the test interpreter or fail clearly."""
    tree = ast.parse(SOURCE.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"get_native_cli", "get_venv_python"}
    ]
    assert len(functions) == 2
    selected_python = str(tmp_path / "python")
    if ambient:
        other = tmp_path / "other" / "bin"
        other.mkdir(parents=True)
        (other / "python").touch()
        (other / name).touch()
        monkeypatch.setenv("VIRTUAL_ENV", str(other.parent))
    else:
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    namespace = {
        "Path": Path,
        "sys": SimpleNamespace(platform=platform, executable=selected_python),
        "os": os,
    }
    # Exercise both actual selectors, not a stub that can hide ambient contamination.
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"),
        namespace,
    )
    assert namespace["get_venv_python"]() == selected_python
    executable = tmp_path / name
    if installed:
        executable.touch()
        assert namespace["get_native_cli"]() == str(executable)
    else:
        with pytest.raises(FileNotFoundError, match="run make setup"):
            namespace["get_native_cli"]()


def test_both_integration_runners_use_native_cli_and_current_python() -> None:
    """Keep both runner paths on the native CLI and selected utility interpreter."""
    source = SOURCE.read_text()
    assert source.count("cmd = [get_native_cli(), *full_args]") == 2
    assert source.count('"AIPERF_PYTHON": get_venv_python()') == 2
    assert '[python_exe, "-m", "aiperf"]' not in source
