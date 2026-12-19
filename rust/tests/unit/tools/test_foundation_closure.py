# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The core crate's normal and build closure compiles none of the denied crates.

``aiperf-core`` carries the inference client (endpoints,
tokenizers, the HTTP wire client and the per-dialect gRPC messages) but never
the clap, tonic, axum, tower-http, tokio-tungstenite, kube, NVML or libloading
stacks, with every feature enabled, on every target. It asks Cargo for the resolved tree, so it needs
``cargo`` on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

DENIED = (
    "clap",
    "tonic",
    "tonic-prost",
    "tonic-prost-build",
    "axum",
    "tower-http",
    "tokio-tungstenite",
    "kube",
    "nvml-wrapper",
    "libloading",
)


def test_foundation_closure_has_no_denied_crate() -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo is not on PATH; the closure needs Cargo's resolver")
    tree = subprocess.run(
        [
            cargo,
            "tree",
            "--locked",
            "-p",
            "aiperf-core",
            "-e",
            "normal,build",
            "--all-features",
            # Target-specific dependencies count too, not only the host's.
            "--target",
            "all",
            "--prefix",
            "none",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    packages = {line.split(" ", 1)[0] for line in tree.stdout.splitlines() if line}
    assert "aiperf-core" in packages, "cargo tree did not resolve aiperf-core"
    assert sorted(packages.intersection(DENIED)) == []
