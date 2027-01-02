#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate full Cargo metadata against ``core``'s denied dependencies.

Input is JSON from ``cargo metadata --locked --offline --format-version 1``,
with the feature and target selectors the caller chose (CI runs the default,
minimal and all-features profiles). This does not compile Rust or prove
transitive clock purity, shipped bytes or target execution.

Core closure rule: ``core`` carries tokio, the HTTP stack and the tokenizers but none of the
families of ``denied_crates.py``. The subjects are the workspace packages the
root ``[workspace.metadata.aiperf.owners]`` table maps to ``core``; this gate
reads their direct normal and build edges in the resolved graph, which is the
source-only core edge rule made from the resolver's point of view: a feature another member enables cannot add a denied crate to
``core`` without showing up here. The transitive closure is
``tests/unit/tools/test_foundation_closure.py``, which asks ``cargo tree`` for
every target; a resolved graph unifies features across the workspace, so a
transitive walk here would charge ``core`` for features its own build never
enables.

The gate fails closed: no ``core`` package in the owners table, a ``core``
package missing from the metadata, or an incomplete resolve graph is an error,
never an empty check.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

if __package__:
    from .denied_crates import denied_family
    from .workspace_packages import discover_workspace_packages
else:
    from denied_crates import denied_family
    from workspace_packages import discover_workspace_packages

CORE_OWNER = "core"


def core_packages(root: Path) -> frozenset[str]:
    """Cargo names of the workspace packages the owners table maps to ``core``.

    A split package names several owners and counts when ``core`` is one of
    them. An absent ownership table or an empty result is an error: the gate
    would otherwise have no subject and pass vacuously.
    """
    document = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    metadata = document.get("workspace", {}).get("metadata", {}).get("aiperf", {})
    owners = metadata.get("owners")
    if not isinstance(owners, dict) or not owners:
        raise ValueError(
            "[workspace.metadata.aiperf.owners] is required: the core closure "
            "gate reads which packages `core` owns from it"
        )
    names = frozenset(
        package
        for package, declared in owners.items()
        if CORE_OWNER in (declared if isinstance(declared, list) else [declared])
    )
    if not names:
        raise ValueError(
            "[workspace.metadata.aiperf.owners] maps no package to `core`; the "
            "core closure gate has no subject"
        )
    return names


def validate_metadata(root: Path, metadata: dict) -> list[str]:
    """Core's denied direct dependencies in one resolved metadata graph."""
    discovered = discover_workspace_packages(root)
    if discovered.errors:
        raise ValueError(f"workspace discovery failed: {discovered.errors}")
    packages = metadata.get("packages", [])
    by_id = {package["id"]: package for package in packages}
    if len(by_id) != len(packages):
        raise ValueError("duplicate Cargo metadata package IDs")
    member_ids = metadata.get("workspace_members", [])
    if len(set(member_ids)) != len(member_ids) or any(
        identity not in by_id for identity in member_ids
    ):
        raise ValueError("duplicate or missing Cargo metadata member identities")
    names = [by_id[identity]["name"] for identity in member_ids]
    if len(set(names)) != len(names) or set(names) != set(
        discovered.member_packages.values()
    ):
        raise ValueError(
            "Cargo metadata member identities disagree with source discovery"
        )
    resolve = metadata.get("resolve")
    if not isinstance(resolve, dict) or not isinstance(resolve.get("nodes"), list):
        raise ValueError("full Cargo metadata resolve graph required (not --no-deps)")
    nodes = {node["id"]: node for node in resolve["nodes"]}
    if len(nodes) != len(resolve["nodes"]) or set(nodes) != set(by_id):
        raise ValueError("incomplete or duplicate Cargo metadata resolve nodes")
    subjects = core_packages(root)
    missing = subjects - set(names)
    if missing:
        raise ValueError(
            f"core packages missing from Cargo metadata: {sorted(missing)}"
        )
    violations = []
    for identity in sorted(member_ids):
        source = by_id[identity]["name"]
        if source not in subjects:
            continue
        declared = nodes[identity].get("deps")
        if not isinstance(declared, list):
            raise ValueError(f"resolve node dependency array is missing: {source}")
        for dependency in declared:
            target_id = dependency["pkg"]
            if target_id not in nodes:
                raise ValueError(f"resolve dependency is absent: {target_id}")
            kinds = dependency.get("dep_kinds")
            if not isinstance(kinds, list) or not kinds:
                raise ValueError("resolve dependency kinds are missing")
            for edge in kinds:
                kind = edge.get("kind")
                if kind == "dev":
                    continue
                if kind not in (None, "build"):
                    raise ValueError(f"unknown resolve dependency kind: {kind}")
                target = by_id[target_id]["name"]
                family = denied_family(target)
                if family is not None:
                    violations.append(
                        f"CORE {source} -> {target} [{kind or 'normal'}] "
                        f"(denied family '{family}')"
                    )
    return sorted(set(violations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="full resolved Cargo metadata JSON")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    args = parser.parse_args()
    try:
        metadata = json.loads(args.metadata.read_text())
        violations = validate_metadata(args.root, metadata)
        subjects = core_packages(args.root)
    except (ValueError, KeyError, TypeError) as error:
        print(f"core metadata: FAIL: {error}", file=sys.stderr)
        return 1
    for line in violations:
        print(line)
    print(
        f"core metadata: members={len(metadata['workspace_members'])}; "
        f"core packages={len(subjects)}; violations={len(violations)}"
    )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
