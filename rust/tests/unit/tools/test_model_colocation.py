# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resolved-metadata core closure gate.

``tools/check_model_metadata.py`` reads the packages the owners table maps to
``core`` and rejects a denied crate among their direct normal or build edges in
a resolved ``cargo metadata`` graph. The tests build synthetic resolve graphs
over a fixture workspace so each failure mode is demonstrated, not assumed: the
gate must fire on a denied edge, must fail closed when it has no subject, and
must never accept a graph it cannot classify.
"""

import json
from pathlib import Path

import pytest

from tools import check_model_metadata as gate

OWNERS = {"aiperf-core": "core", "aiperf-results": "results"}


def workspace(tmp_path: Path, owners: dict[str, object] = OWNERS) -> Path:
    members = {
        "aiperf-core": "crates/core",
        "aiperf-results": "crates/results",
    }
    lines = [
        "[workspace]",
        "members = " + json.dumps(list(members.values())),
        "[workspace.metadata.aiperf]",
        'levels = ["core", "results"]',
        "[workspace.metadata.aiperf.owners]",
    ]
    for package, owner in owners.items():
        lines.append(f"{package} = {json.dumps(owner)}")
    lines += ["[workspace.metadata.aiperf.edges]", "core = {}", "results = {}"]
    (tmp_path / "Cargo.toml").write_text("\n".join(lines) + "\n")
    for name, path in members.items():
        manifest = tmp_path / path / "Cargo.toml"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            f'[package]\nname = "{name}"\nversion = "0.1.0"\n'
            "[lints]\nworkspace = true\n"
        )
    return tmp_path


def graph(root: Path, edges: dict[str, list[dict]] | None = None) -> dict:
    """A resolve graph over the fixture members plus any external crates named."""
    names = ["aiperf-core", "aiperf-results"]
    externals = {dep["name"] for deps in (edges or {}).values() for dep in deps}
    packages = [
        {"id": name, "name": name, "manifest_path": str(root / "x/Cargo.toml")}
        for name in names
    ] + [
        {"id": f"{name}-id", "name": name, "manifest_path": "/registry/x/Cargo.toml"}
        for name in sorted(externals)
    ]
    nodes = [
        {
            "id": name,
            "deps": [
                {"pkg": f"{dep['name']}-id", "dep_kinds": [{"kind": dep["kind"]}]}
                for dep in (edges or {}).get(name, [])
            ],
        }
        for name in names
    ] + [{"id": f"{name}-id", "deps": []} for name in sorted(externals)]
    return {
        "workspace_members": names,
        "packages": packages,
        "resolve": {"nodes": nodes},
    }


def test_a_clean_core_passes(tmp_path):
    root = workspace(tmp_path)
    assert gate.validate_metadata(root, graph(root)) == []


@pytest.mark.parametrize(
    ("crate", "kind", "label"),
    [
        ("clap", None, "normal"),
        ("tonic", "build", "build"),
        ("tower-http", None, "normal"),
        ("tokio_tungstenite", None, "normal"),
        ("kube", None, "normal"),
        ("libloading", None, "normal"),
        ("nvml-wrapper", None, "normal"),
        ("axum", None, "normal"),
    ],
)
def test_a_denied_direct_edge_of_core_fails(tmp_path, crate, kind, label):
    """Every §9 family fires, by name and by `-`/`_` spelling, normal or build."""
    root = workspace(tmp_path)
    metadata = graph(root, {"aiperf-core": [{"name": crate, "kind": kind}]})
    lines = gate.validate_metadata(root, metadata)
    assert len(lines) == 1, lines
    assert lines[0].startswith(f"CORE aiperf-core -> {crate} [{label}] (denied family")


def test_a_dev_edge_and_a_denied_edge_of_another_owner_are_exempt(tmp_path):
    """Only core's normal and build edges are the subject."""
    root = workspace(tmp_path)
    metadata = graph(
        root,
        {
            "aiperf-core": [{"name": "clap", "kind": "dev"}],
            "aiperf-results": [{"name": "tonic", "kind": None}],
        },
    )
    assert gate.validate_metadata(root, metadata) == []


def test_a_split_package_counts_when_core_is_one_owner(tmp_path):
    root = workspace(tmp_path, {**OWNERS, "aiperf-results": ["results", "core"]})
    metadata = graph(root, {"aiperf-results": [{"name": "kube", "kind": None}]})
    assert gate.validate_metadata(root, metadata) == [
        "CORE aiperf-results -> kube [normal] (denied family 'kube')"
    ]


def test_no_core_package_in_the_owners_table_fails_closed(tmp_path):
    """Deleting the subject must not make the gate pass vacuously."""
    root = workspace(tmp_path, {"aiperf-core": "results", "aiperf-results": "results"})
    with pytest.raises(ValueError, match="maps no package to `core`"):
        gate.validate_metadata(root, graph(root))


def test_a_core_package_missing_from_the_metadata_fails_closed(tmp_path):
    root = workspace(tmp_path, {**OWNERS, "aiperf-ghost": "core"})
    with pytest.raises(ValueError, match="aiperf-ghost"):
        gate.validate_metadata(root, graph(root))


def test_missing_ownership_table_fails_closed(tmp_path):
    root = workspace(tmp_path)
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/core", "crates/results"]\n'
    )
    with pytest.raises(ValueError, match="owners"):
        gate.validate_metadata(root, graph(root))


def test_resolved_metadata_cannot_omit_resolve_or_a_member(tmp_path):
    root = workspace(tmp_path)
    metadata = graph(root)
    metadata["resolve"] = None
    with pytest.raises(ValueError, match="resolve"):
        gate.validate_metadata(root, metadata)
    metadata = graph(root)
    metadata["workspace_members"].remove("aiperf-results")
    with pytest.raises(ValueError, match="member"):
        gate.validate_metadata(root, metadata)


def test_real_workspace_has_no_physical_model_topic():
    from tools import workspace_packages

    root = Path(__file__).parents[3]
    roles = workspace_packages.logical_workspace(root)
    assert not roles.model_packages
    assert not (root / "crates" / "model").exists()


def test_resolved_metadata_requires_a_complete_resolve_node(tmp_path):
    """A core resolve node without a dependency array fails closed."""
    root = workspace(tmp_path)
    metadata = graph(root)
    del next(n for n in metadata["resolve"]["nodes"] if n["id"] == "aiperf-core")[
        "deps"
    ]
    with pytest.raises(ValueError, match="dependency array"):
        gate.validate_metadata(root, metadata)


@pytest.mark.parametrize(
    "broken",
    [
        {"pkg": "absent-id", "dep_kinds": [{"kind": None}]},
        {"pkg": "tokio-id", "dep_kinds": []},
        {"pkg": "tokio-id", "dep_kinds": [{"kind": "weak"}]},
    ],
    ids=["absent-package", "no-kinds", "unknown-kind"],
)
def test_resolved_metadata_rejects_an_incomplete_edge(tmp_path, broken):
    """A resolve edge the gate cannot classify is an error, never a silent pass."""
    root = workspace(tmp_path)
    metadata = graph(root, {"aiperf-results": [{"name": "tokio", "kind": None}]})
    next(n for n in metadata["resolve"]["nodes"] if n["id"] == "aiperf-core")[
        "deps"
    ].append(broken)
    with pytest.raises(ValueError):
        gate.validate_metadata(root, metadata)


def test_the_gate_matches_the_resolved_name_not_the_alias(tmp_path):
    """``resolve[].deps[].pkg`` is a package ID: judge the crate it names."""
    root = workspace(tmp_path)
    metadata = graph(root, {"aiperf-core": [{"name": "clap", "kind": "dev"}]})
    assert gate.validate_metadata(root, metadata) == []
    node = next(n for n in metadata["resolve"]["nodes"] if n["id"] == "aiperf-core")
    node["deps"][0]["dep_kinds"] = [{"kind": "build"}]
    assert gate.validate_metadata(root, metadata) == [
        "CORE aiperf-core -> clap [build] (denied family 'clap')"
    ]


def test_the_real_workspace_has_a_core_subject():
    """The real owners table names a core package, so the gate has a subject."""
    root = Path(__file__).resolve().parents[3]
    assert "aiperf-core" in gate.core_packages(root)


def test_every_watched_build_path_exists_in_the_real_tree():
    """A watched path that does not exist makes cargo rebuild on every check.

    `aiperf`'s build script emits `cargo:rerun-if-changed` for each
    path `watched_paths` returns, and cargo treats a listed path that is absent
    as permanently dirty, so a hard-coded path that does not resolve would keep
    the package and every dependent rebuilding on each no-op check. The
    recursive `crates` watch does not neutralise a missing individual file
    watch.
    """
    import re

    root = Path(__file__).resolve().parents[3]
    source = (root / "crates/aiperf/build_support.rs").read_text()
    body = source.split("pub fn watched_paths", 1)[1].split("}", 1)[0]
    literals = re.findall(r'root\.join\("([^"]+)"\)', body)
    assert literals, "watched_paths lists no literal path"
    missing = [name for name in literals if not (root / name).exists()]
    assert not missing, f"watched build paths do not exist: {missing}"
