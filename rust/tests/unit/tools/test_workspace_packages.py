# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the shared workspace package-set discovery."""

from __future__ import annotations

import sys
from pathlib import Path

from tools.workspace_packages import (
    crate_manifest_paths,
    discover_workspace_packages,
    exclusion_context,
)


def write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def write_crate(repo: Path, directory: str, package: str) -> None:
    """Add a minimal ``crates/<directory>`` package manifest."""
    write(
        repo / "crates" / directory / "Cargo.toml",
        f'[package]\nname = "{package}"\nversion = "0.1.0"\nedition = "2024"\n',
    )


def write_workspace(repo: Path, *, members: str, exclude: str | None = None) -> None:
    manifest = f"[workspace]\nmembers = {members}\n"
    if exclude is not None:
        manifest += f"exclude = {exclude}\n"
    write(repo / "Cargo.toml", manifest)


def test_crate_symlink_escaping_the_repository_is_an_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    write_workspace(repo, members='["crates/*"]')
    write(outside / "Cargo.toml", '[package]\nname = "aiperf-outside"\n')
    (repo / "crates").mkdir(parents=True, exist_ok=True)
    (repo / "crates" / "evil").symlink_to(outside, target_is_directory=True)

    package_set = discover_workspace_packages(repo)

    assert "aiperf-outside" not in package_set.packages.values()
    assert any(
        "resolves outside the repository" in message
        for _, message in package_set.errors
    ), package_set.errors


def test_workspace_manifests_include_a_root_package(tmp_path: Path) -> None:
    write(
        tmp_path / "Cargo.toml",
        '[workspace]\nmembers = ["crates/*"]\n\n'
        '[package]\nname = "aiperf-root"\nversion = "0.1.0"\n',
    )
    write_crate(tmp_path, "alpha", "aiperf-alpha")

    package_set = discover_workspace_packages(tmp_path)
    root_manifest = (tmp_path / "Cargo.toml").resolve()

    assert root_manifest not in package_set.packages
    assert package_set.workspace_manifests()[root_manifest] == "aiperf-root"


def test_nested_workspace_and_its_subtree_are_excluded(tmp_path: Path) -> None:
    """A parseable workspace at the pinned checkout excludes its subtree."""
    write_workspace(tmp_path, members='["crates/*/*/*"]')
    write(
        tmp_path / "crates/mock-server/tools/fastmock-uring/Cargo.toml",
        '[workspace]\n[package]\nname = "fastmock-uring"\nversion = "0.1.0"\n',
    )
    write_crate(tmp_path, "mock-server/tools/fastmock-uring/inner", "aiperf-inner")
    write_crate(tmp_path, "topic/sub-topic/crate", "aiperf-crate")

    naive = {
        path.relative_to(tmp_path).as_posix()
        for path in (tmp_path / "crates").rglob("Cargo.toml")
    }
    assert naive == {
        "crates/mock-server/tools/fastmock-uring/Cargo.toml",
        "crates/mock-server/tools/fastmock-uring/inner/Cargo.toml",
        "crates/topic/sub-topic/crate/Cargo.toml",
    }, "the fixture must reach the excluded checkout and the real crate"

    assert {
        path.relative_to(tmp_path).as_posix() for path in crate_manifest_paths(tmp_path)
    } == {"crates/topic/sub-topic/crate/Cargo.toml"}


def test_a_package_nested_more_than_one_level_down_is_discovered(
    tmp_path: Path,
) -> None:
    """The nested package need not sit immediately below its parent."""
    write_workspace(tmp_path, members='["crates/outer"]')
    write_crate(tmp_path, "outer", "aiperf-outer")
    write_crate(tmp_path, "outer/sub/deeper", "aiperf-deeper")

    assert sorted(discover_workspace_packages(tmp_path).packages.values()) == [
        "aiperf-deeper",
        "aiperf-outer",
    ]


def test_a_deep_directory_chain_does_not_exhaust_the_python_stack(
    tmp_path: Path,
) -> None:
    """The walk is iterative, so depth is not bounded by the call stack.

    The walk descends below a package directory, and a vendored or build tree
    can nest arbitrarily deep; a recursive traversal would raise
    ``RecursionError`` past the interpreter's limit. The chain is removed
    deepest-first here so the fixture's own cleanup does not recurse either;
    the original limit is restored on exit.
    """
    write_workspace(tmp_path, members='["crates/outer"]')
    write_crate(tmp_path, "outer", "aiperf-outer")

    original_limit = sys.getrecursionlimit()
    # Keep 100 levels of recursion margin without the default limit's 1100
    # components exceeding macOS's 1024-byte PATH_MAX.
    sys.setrecursionlimit(200)
    chain: list[Path] = []
    deepest = tmp_path / "crates" / "outer"
    try:
        # One level at a time: ``mkdir(parents=True)`` recurses in pathlib and
        # cannot build a chain this deep either.
        for _ in range(sys.getrecursionlimit() + 100):
            deepest = deepest / "d"
            deepest.mkdir()
            chain.append(deepest)
        assert {
            path.relative_to(tmp_path).as_posix()
            for path in crate_manifest_paths(tmp_path)
        } == {"crates/outer/Cargo.toml"}
    finally:
        sys.setrecursionlimit(original_limit)
        for directory in reversed(chain):
            directory.rmdir()


def test_an_excluded_package_does_not_hide_an_escaping_descendant(
    tmp_path: Path,
) -> None:
    """An excluded directory with its own manifest is still walked.

    The predicate rejects the excluded parent, but that must not stop the
    descent: a manifest below it that escapes the repository is still reported,
    the same fail-closed rule that applies when the excluded directory carries
    no manifest of its own.
    """
    outside = tmp_path / "outside"
    write(outside / "Cargo.toml", '[package]\nname = "aiperf-outside"\n')
    repo = tmp_path / "repo"
    write_workspace(repo, members="[]", exclude='["crates/z"]')
    write_crate(repo, "z", "aiperf-z")
    (repo / "crates" / "z" / "child").symlink_to(outside, target_is_directory=True)

    package_set = discover_workspace_packages(repo)

    assert any(
        "resolves outside the repository" in message
        for _, message in package_set.errors
    ), package_set.errors
    assert "aiperf-z" not in package_set.packages.values()


def test_exclusion_context_separates_two_prefixes_of_one_entry() -> None:
    """How much of an entry is still to be matched is part of the context.

    ``crates/a`` and ``crates/a/back`` are both prefixes of the entry
    ``crates/a/back/group``. A comparison that recorded only the entry would
    merge them, and a symlink making them the same directory would then hide a
    package that only one of the two paths excludes.
    """
    entries = ["crates/a/back/group"]

    assert exclusion_context("crates/a", entries) != exclusion_context(
        "crates/a/back", entries
    )
    assert exclusion_context("crates/a/back/back", entries) == exclusion_context(
        "crates/a/back/back/back", entries
    )


def test_an_escaping_manifest_under_an_excluded_directory_is_still_reported(
    tmp_path: Path,
) -> None:
    """Exclusion prunes discovery, not the containment diagnostic.

    An excluded subtree is still walked under its own bound, so a manifest that
    resolves outside the repository is reported rather than hidden by the
    exclusion -- the same fail-closed rule that applies elsewhere.
    """
    outside = tmp_path / "outside"
    write(outside / "Cargo.toml", '[package]\nname = "aiperf-outside"\n')
    repo = tmp_path / "repo"
    write_workspace(repo, members="[]", exclude='["crates/z"]')
    (repo / "crates" / "z").mkdir(parents=True)
    (repo / "crates" / "z" / "child").symlink_to(outside, target_is_directory=True)

    package_set = discover_workspace_packages(repo)

    assert any(
        "resolves outside the repository" in message
        for _, message in package_set.errors
    ), package_set.errors


def test_workspace_exclude_directory_is_excluded(tmp_path: Path) -> None:
    """Nothing under a ``workspace.exclude`` entry is a crate of the workspace."""
    write_workspace(tmp_path, members='["crates/*"]', exclude='["crates/vendor"]')
    write_crate(tmp_path, "alpha", "aiperf-alpha")
    write_crate(tmp_path, "vendor/nested", "aiperf-nested")

    assert {
        path.relative_to(tmp_path).as_posix() for path in crate_manifest_paths(tmp_path)
    } == {"crates/alpha/Cargo.toml"}


def test_external_symlink_declaring_workspace_is_still_rejected(
    tmp_path: Path,
) -> None:
    """Containment is decided before a ``[workspace]`` declaration can hide it.

    A ``crates/<name>`` symlink that leaves the repository must reach
    ``discover_workspace_packages`` so it can be rejected. A walk that reads
    the manifest and returns on ``[workspace]`` first would drop the escape
    silently.
    """
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    write_workspace(repo, members='["crates/*"]')
    write(
        outside / "Cargo.toml",
        '[workspace]\n\n[package]\nname = "aiperf-outside"\nversion = "0.1.0"\n',
    )
    (repo / "crates").mkdir(parents=True, exist_ok=True)
    (repo / "crates" / "external").symlink_to(outside, target_is_directory=True)

    package_set = discover_workspace_packages(repo)

    assert "aiperf-outside" not in package_set.packages.values()
    assert any(
        "resolves outside the repository" in message
        for _, message in package_set.errors
    ), package_set.errors


def test_real_tree_discovery_equals_the_declared_members() -> None:
    """Integration coverage: on the real tree the discovered set is the members.

    The equality is asserted rather than a fixed package count, so a crate added
    or removed with its ``workspace.members`` line does not rot the test. The
    fixture cases above distinguish the rule from a depth-limited walk; this
    pins the real-tree outcome they generalize.

    The nested-checkout half is asserted against a **recursive** walk, not a
    fixed-depth glob: a fixed depth silently stops reaching the checkout it
    names if the checkout sits deeper than the glob. ``fastmock`` is asserted to
    exist, so a stale path fails here instead of passing vacuously.
    """
    repo_root = Path(__file__).resolve().parents[3]
    package_set = discover_workspace_packages(repo_root)

    discovered = set(package_set.packages)
    members = set(package_set.member_manifests) - set(package_set.excluded_manifests)

    assert package_set.errors == ()
    assert members, "the root manifest must declare workspace members"
    assert discovered == members

    fastmock = (
        repo_root / "crates" / "mock-server" / "tools" / "fastmock-uring" / "Cargo.toml"
    ).resolve()
    assert fastmock.is_file(), (
        "the nested fastmock-uring checkout must exist where this test names it, "
        "or the exclusion below is asserted against a path that is not there"
    )
    assert fastmock not in discovered
    naive = {path.resolve() for path in (repo_root / "crates").rglob("Cargo.toml")}
    assert fastmock in naive, (
        "a recursive walk must reach fastmock-uring, or the exclusion is luck"
    )
