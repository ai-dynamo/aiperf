# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``aiperf-workloads`` normal and build closure names no forbidden crate.

``workloads`` depends on ``core`` only (``workloads`` never names ``results``,
deciding never reaches ``engine``), and the AISim closure, of which
``workloads`` is half, contains neither ``engine``, ``kube``, ``eval`` nor
``aiperf``, nor any of ``clap``, ``tonic``, ``tokio-tungstenite``, ``axum``,
``tower-http``, ``kube`` (the Kubernetes client crate), ``nvml-wrapper`` or
``libloading``.

The closure is Cargo's own resolution (``cargo tree -e normal,build
--all-features``): every optional dependency is in, so a feature that enables a
denied crate fails, and build dependencies are in, so a build script that
reaches one fails. A workspace package is denied by owner through
``[workspace.metadata.aiperf.owners]``; a package split across owners is
allowed while any of its owners may be named (the edge checker's optimistic
split rule). The classifier's negative controls run without Cargo.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CRATE = "aiperf-workloads"
WORKLOADS_MANIFEST = REPO_ROOT / "crates/workloads/Cargo.toml"
DISTRIBUTED_MANIFEST = REPO_ROOT / "crates/engine/Cargo.toml"
BINARY_MANIFEST = REPO_ROOT / "crates/aiperf/Cargo.toml"
RUNTIME_MANIFEST = REPO_ROOT / "crates/engine/Cargo.toml"

# The AISim closure: the external crates no workloads build links.
DENIED_CRATES = frozenset(
    {
        "clap",
        "tonic",
        "tokio-tungstenite",
        "axum",
        "tower-http",
        "kube",
        "nvml-wrapper",
        "libloading",
    }
)
# Workloads depends on core only, and the AISim closure holds no engine, kube,
# eval or aiperf; results is a peer of workloads, never a dependency.
DENIED_OWNERS = frozenset({"results", "engine", "kube", "eval", "aiperf"})


def owners(root: Path = REPO_ROOT) -> dict[str, frozenset[str]]:
    """Each workspace package's owner set from the root owners map."""
    table = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["metadata"][
        "aiperf"
    ]["owners"]
    return {
        name: frozenset([owner] if isinstance(owner, str) else owner)
        for name, owner in table.items()
    }


def dependency_features(manifest: Path, dependency: str) -> list[str]:
    """Features a normal dependency explicitly selects in one manifest."""
    table = tomllib.loads(manifest.read_text())
    declaration = table["dependencies"][dependency]
    if isinstance(declaration, str):
        return []
    return declaration.get("features", [])


def test_streaming_alone_selects_tokio_full() -> None:
    """The streaming Tokio surface stays feature-gated."""
    manifest = tomllib.loads(WORKLOADS_MANIFEST.read_text())
    normal_tokio = dependency_features(WORKLOADS_MANIFEST, "tokio")
    assert "full" not in normal_tokio
    assert {"sync", "rt", "time", "macros", "fs", "io-util"} <= set(normal_tokio)
    assert "tokio/full" in manifest["features"]["streaming"]


def test_only_composition_roots_select_core_hub_download() -> None:
    """Libraries do not turn on core's tokenizer/model acquisition feature."""
    assert "hub-download" not in dependency_features(WORKLOADS_MANIFEST, "aiperf-core")
    assert "hub-download" not in dependency_features(
        DISTRIBUTED_MANIFEST, "aiperf-core"
    )
    assert "hub-download" in dependency_features(BINARY_MANIFEST, "aiperf-core")


def test_binary_selects_workloads_hub_download() -> None:
    """The shipped binary enables the live tokenizer resolver's download path."""
    assert "hub-download" in dependency_features(BINARY_MANIFEST, "aiperf-workloads")


def test_engine_forwards_the_live_tokenizer_download_prerequisite() -> None:
    """The engine always constructs the live resolver, so it forwards the download."""
    assert "hub-download" in dependency_features(
        DISTRIBUTED_MANIFEST, "aiperf-workloads"
    )


def test_every_library_declares_an_explicit_empty_default_feature_set() -> None:
    """The manifest contract is visible, not merely Cargo's implicit default."""
    for short in (
        "core",
        "results",
        "workloads",
        "engine",
        "kube",
        "eval",
        "macros",
        "test-support",
        "mock-server",
    ):
        manifest = tomllib.loads(
            (REPO_ROOT / "crates" / short / "Cargo.toml").read_text()
        )
        assert manifest["features"]["default"] == [], short


def test_distributed_remote_recognition_needs_no_product_feature() -> None:
    """Path-shape recognition is ungated; only remote resolution is a feature."""
    assert "remote-datasets" not in dependency_features(
        DISTRIBUTED_MANIFEST, "aiperf-workloads"
    )
    worker_group = (
        DISTRIBUTED_MANIFEST.parent / "src/distributed/worker_group.rs"
    ).read_text()
    selection = worker_group.split("pub fn distributed_file_dataset_path_for_run(", 1)[
        1
    ].split("\n}\n", 1)[0]
    # Check the predicate applied to the file path, not a call's argument spelling.
    assert (
        "file.path.as_deref().is_some_and("
        "aiperf_workloads::dataset::remote_ref::is_remote_ref)"
    ) in "".join(selection.split())


def test_native_sndfile_loading_is_engine_owned() -> None:
    """The workload manifest itself cannot reintroduce the denied native loader."""
    workloads = tomllib.loads(WORKLOADS_MANIFEST.read_text())
    assert "libloading" not in workloads["dependencies"]
    assert "libloading" not in workloads.get("build-dependencies", {})
    runtime = tomllib.loads(RUNTIME_MANIFEST.read_text())
    assert "libloading" in runtime["dependencies"]


def denied(packages: list[str], owner_map: dict[str, frozenset[str]]) -> list[str]:
    """Forbidden closure members, as ``name (reason)``, sorted."""
    found = []
    for name in sorted(set(packages)):
        if name in DENIED_CRATES:
            found.append(f"{name} (denied crate)")
        elif name in owner_map and owner_map[name] <= DENIED_OWNERS:
            owned = ", ".join(sorted(owner_map[name]))
            found.append(f"{name} (owned by {owned})")
    return found


def closure_packages(tree_output: str) -> list[str]:
    """Package names from ``cargo tree --prefix none --format {p}`` lines."""
    names = []
    for line in tree_output.splitlines():
        line = line.strip()
        if line:
            names.append(line.split()[0])
    return names


def cargo_tree_command() -> list[str]:
    """The resolution the closure test reads: normal and build, every feature."""
    return [
        "cargo",
        "tree",
        "--locked",
        "-p",
        CRATE,
        "-e",
        "normal,build",
        "--all-features",
        "--prefix",
        "none",
        "--format",
        "{p}",
    ]


def test_denied_external_crate_is_reported() -> None:
    assert denied(["aiperf-workloads", "serde", "libloading"], {}) == [
        "libloading (denied crate)"
    ]


def test_every_denied_crate_is_reported() -> None:
    assert len(denied(sorted(DENIED_CRATES), {})) == len(DENIED_CRATES)


def test_denied_owner_package_is_reported() -> None:
    owner_map = {
        "aiperf-alpha": frozenset({"results"}),
        "aiperf-beta": frozenset({"engine"}),
        "aiperf-gamma": frozenset({"core"}),
    }
    assert denied(["aiperf-alpha", "aiperf-beta", "aiperf-gamma"], owner_map) == [
        "aiperf-alpha (owned by results)",
        "aiperf-beta (owned by engine)",
    ]


def test_split_package_with_an_allowed_owner_passes() -> None:
    owner_map = {"aiperf-delta": frozenset({"workloads", "engine"})}
    assert denied(["aiperf-delta"], owner_map) == []


def test_closure_parse_reads_the_first_token() -> None:
    output = "aiperf-workloads v0.14.0 (/repo/crates/workloads)\nlibloading v0.8.9\n\n"
    assert closure_packages(output) == ["aiperf-workloads", "libloading"]


def test_command_covers_build_edges_and_every_feature() -> None:
    command = cargo_tree_command()
    assert command[command.index("-e") + 1] == "normal,build"
    assert "--all-features" in command


def test_workspace_owner_map_names_the_crate() -> None:
    assert owners()[CRATE] == frozenset({"workloads"})


@pytest.mark.skipif(
    shutil.which("cargo") is None,
    reason="needs the Rust toolchain that resolves the locked workspace graph",
)
def test_workloads_closure_has_no_denied_crate() -> None:
    result = subprocess.run(
        cargo_tree_command(),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    packages = closure_packages(result.stdout)
    assert CRATE in packages, "the closure must contain the crate itself"
    assert denied(packages, owners()) == []
