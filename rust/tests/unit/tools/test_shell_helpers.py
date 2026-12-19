# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Negative controls for Windows shell selection, independent of the host OS."""

from pathlib import Path

import pytest

from tests.unit.tools import shell_helpers


@pytest.mark.parametrize("directory", ["cmd", "bin", "mingw64/bin"])
def test_windows_shell_uses_git_installation_not_wsl(tmp_path, monkeypatch, directory):
    installation = tmp_path / "Git installation"
    git = installation / directory / "git.exe"
    git.parent.mkdir(parents=True)
    git.touch()
    bash = installation / "bin/bash.exe"
    bash.parent.mkdir(parents=True, exist_ok=True)
    bash.touch()
    wsl = tmp_path / "Windows/System32/bash.exe"
    monkeypatch.setattr(shell_helpers.sys, "platform", "win32")
    monkeypatch.setattr(
        shell_helpers.shutil, "which", lambda name: str(git if name == "git" else wsl)
    )
    assert Path(shell_helpers.bash_executable()) == bash


def test_windows_shell_refuses_missing_git_bash(tmp_path, monkeypatch):
    git = tmp_path / "Git/cmd/git.exe"
    git.parent.mkdir(parents=True)
    git.touch()
    monkeypatch.setattr(shell_helpers.sys, "platform", "win32")
    monkeypatch.setattr(shell_helpers.shutil, "which", lambda name: str(git))
    with pytest.raises(AssertionError, match="refusing the WSL launcher"):
        shell_helpers.bash_executable()


def test_windows_shell_requires_git(monkeypatch):
    monkeypatch.setattr(shell_helpers.sys, "platform", "win32")
    monkeypatch.setattr(shell_helpers.shutil, "which", lambda name: None)
    with pytest.raises(AssertionError, match="require Git for Windows"):
        shell_helpers.bash_executable()
