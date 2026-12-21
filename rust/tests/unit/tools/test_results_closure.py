# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The results crate's normal and build closure compiles none of the denied crates.

``aiperf-results`` is one of the two crates AISim names, so its
resolved normal and build closure, on every target, must contain no crate owned
above ``core`` other than itself (never ``workloads``, ``engine``, ``kube``,
``eval`` or the binary) and none of the clap, tonic, tokio-tungstenite, axum,
tower-http, kube, NVML, libloading or rusqlite stacks. The default build is checked
against the full deny list; each optional feature is checked too, and the only
denied crates a feature may add are the ones recorded in ``FEATURE_EXCEPTIONS``
(the native GPU bindings the ``nvml``/``amdsmi`` features exist to link,
``rusqlite`` for the ``server-metrics-storage`` history, and ``tower-http``
through the W&B sink's ``reqwest``), so a new leak fails. It asks
Cargo for the resolved tree, so it needs ``cargo`` on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

PACKAGE = "aiperf-results"

DENIED = (
    "clap",
    "tonic",
    "tokio-tungstenite",
    "axum",
    "tower-http",
    "kube",
    "nvml-wrapper",
    "libloading",
    "rusqlite",
)

# Owners a results build may compile: itself, the level below it, and the
# `macros` build tool every owner may name.
ALLOWED_OWNERS = frozenset({"core", "results", "macros"})

# Denied crates an optional feature is known to add. Anything else fails.
FEATURE_EXCEPTIONS = {
    "otel": frozenset(),
    "mlflow": frozenset(),
    "wandb": frozenset({"tower-http"}),
    "live-telemetry": frozenset(),
    "nvml": frozenset({"nvml-wrapper", "libloading"}),
    "amdsmi": frozenset({"libloading"}),
    "prototype-mathlex-symcas": frozenset(),
    "server-metrics-storage": frozenset({"rusqlite"}),
}


def _closure(cargo: str, *features: str) -> set[str]:
    command = [
        cargo,
        "tree",
        "--locked",
        "-p",
        PACKAGE,
        "-e",
        "normal,build",
        # Target-specific dependencies count too, not only the host's.
        "--target",
        "all",
        "--prefix",
        "none",
    ]
    if features:
        command += ["--features", ",".join(features)]
    tree = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    packages = {line.split(" ", 1)[0] for line in tree.stdout.splitlines() if line}
    assert PACKAGE in packages, f"cargo tree did not resolve {PACKAGE}"
    return packages


def _owners() -> dict[str, str | list[str]]:
    manifest = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text())
    return manifest["workspace"]["metadata"]["aiperf"]["owners"]


def _foreign_workspace_packages(packages: set[str]) -> list[str]:
    owners = _owners()
    foreign = []
    for package in packages:
        owner = owners.get(package)
        if owner is None:
            continue
        held = {owner} if isinstance(owner, str) else set(owner)
        if not held <= ALLOWED_OWNERS:
            foreign.append(package)
    return sorted(foreign)


@pytest.fixture(scope="module")
def cargo() -> str:
    found = shutil.which("cargo")
    if found is None:
        pytest.skip("cargo is not on PATH; the closure needs Cargo's resolver")
    return found


def test_results_declares_every_checked_feature() -> None:
    manifest = tomllib.loads((REPO_ROOT / "crates/results/Cargo.toml").read_text())
    features = set(manifest["features"]) - {"default", "test-util"}
    assert manifest["features"]["default"] == []
    assert features == set(FEATURE_EXCEPTIONS)


def test_results_default_closure_has_no_denied_crate(cargo: str) -> None:
    packages = _closure(cargo)
    assert sorted(packages.intersection(DENIED)) == []
    assert _foreign_workspace_packages(packages) == []


@pytest.mark.parametrize("feature", sorted(FEATURE_EXCEPTIONS))
def test_results_feature_closure_adds_only_recorded_denied_crates(
    cargo: str, feature: str
) -> None:
    packages = _closure(cargo, feature)
    assert sorted(packages.intersection(DENIED)) == sorted(FEATURE_EXCEPTIONS[feature])
    assert _foreign_workspace_packages(packages) == []


def test_foreign_owner_detection_negative_control() -> None:
    # The engine and the Kubernetes owner must be flagged;
    # core, results and the macros build tool must not.
    assert _foreign_workspace_packages(
        {
            "aiperf-engine",
            "aiperf-kube",
            "aiperf-core",
            PACKAGE,
            "aiperf-macros",
        }
    ) == ["aiperf-engine", "aiperf-kube"]
