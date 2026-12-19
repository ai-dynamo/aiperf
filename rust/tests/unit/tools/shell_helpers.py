# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run source-only shell controls with Git Bash, never the Windows WSL stub."""

import shutil
import sys
from pathlib import Path


def bash_executable() -> str:
    """Locate the shell belonging to the Git installation used by the tests."""
    if sys.platform != "win32":
        return "bash"
    git = shutil.which("git")
    assert git is not None, "shell controls require Git for Windows"
    directory = Path(git).resolve().parent
    candidates = [directory / "bash.exe"]
    for root in (directory.parent, directory.parent.parent):
        candidates.extend((root / "bin/bash.exe", root / "usr/bin/bash.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise AssertionError("Git for Windows Bash not found; refusing the WSL launcher")
