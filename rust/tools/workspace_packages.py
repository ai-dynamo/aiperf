# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared discovery of the ``crates/`` package set.

Every repository check that inspects the workspace must agree on which
packages exist.  Each derives that set from the filesystem -- every crate
manifest under ``crates/``, at any depth, that declares a ``[package]`` table
-- rather than from ``workspace.members`` alone.  Deriving the set from the
filesystem keeps a package that is missing from ``workspace.members`` visible
to every check, instead of silently dropping its edges from the policy gate.

The depth rule is one owner here, not a glob per consumer. ``crate_manifest_paths``
walks the tree; ``is_workspace_crate_manifest`` is the complete structural rule
over a path and a manifest read.
Only the path-pinned ``crates/mock-server/tools/fastmock-uring`` checkout and
package manifests below an adjacent ``tests/fixtures`` directory pair are outside
the closed package inventory. The fixture rule is shared with the ownership-policy
exemption so a test-only Cargo package cannot become a real workspace package.

The module reads manifests with ``tomllib`` only; it never invokes Cargo, so it
stays usable from the source-only checks.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

# A crate manifest sits at any depth under ``crates/``: the layout is
# ``crates/<topic>/[<sub-topic>/]<crate>/Cargo.toml``, so a fixed number of path
# segments cannot cover it. Depth is not the rule -- structure is, and
# ``is_workspace_crate_manifest`` is the one place that decides it.
_CRATE_MANIFEST = re.compile(r"^crates/(?:[^/]+/)*Cargo\.toml$")


def is_crate_manifest_path(relative_path: str) -> bool:
    """Whether a repository-relative path has the shape of a crate manifest."""
    return _CRATE_MANIFEST.match(relative_path) is not None


def ancestor_manifest_paths(relative_path: str) -> list[str]:
    """The ``Cargo.toml`` path of every directory above a crate manifest.

    ``crates/a/b/c/Cargo.toml`` yields ``crates/Cargo.toml``,
    ``crates/a/Cargo.toml`` and ``crates/a/b/Cargo.toml``.
    """
    parts = PurePosixPath(relative_path).parts
    return [
        PurePosixPath(*parts[:depth], "Cargo.toml").as_posix()
        for depth in range(1, len(parts) - 1)
    ]


def manifest_kind(manifest_text: str) -> str:
    """Classify a manifest's text.

    ``"workspace"`` declares only a ``[workspace]`` table. ``"package"``
    declares a ``[package]`` table, including a package that is also its own
    workspace root. Whether that package is an excluded nested checkout is a
    separate, path-pinned decision made by ``is_nested_checkout_manifest``.
    ``"neither"`` declares neither table and ``"invalid"`` does not parse or
    has a non-table ``workspace`` value.
    """
    try:
        parsed = tomllib.loads(manifest_text)
    except tomllib.TOMLDecodeError:
        return "invalid"
    if not isinstance(parsed, Mapping):
        return "invalid"
    if "workspace" in parsed and not isinstance(parsed["workspace"], Mapping):
        return "invalid"
    if "package" in parsed:
        return "package"
    if "workspace" in parsed:
        return "workspace"
    return "neither"


# The one actual nested checkout in the closed crate inventory. An arbitrary
# [workspace] table is not an exemption: a package beside it remains visible,
# and Rust source below an unapproved workspace-only manifest is orphaned.
NESTED_CHECKOUT_MANIFEST = "crates/mock-server/tools/fastmock-uring/Cargo.toml"


def is_nested_checkout_manifest(relative_path: str, manifest_text: str) -> bool:
    """Whether the pinned path declares a parseable ``[workspace]`` root.

    A package-only, malformed, or non-table ``workspace`` value does not qualify
    for exclusion.
    """
    if relative_path != NESTED_CHECKOUT_MANIFEST:
        return False
    try:
        parsed = tomllib.loads(manifest_text)
    except tomllib.TOMLDecodeError:
        return False
    if not isinstance(parsed, Mapping):
        return False
    return isinstance(parsed.get("workspace"), Mapping)


def _has_test_fixture_ancestor(parts: tuple[str, ...]) -> bool:
    """Whether exact adjacent ``tests/fixtures`` segments identify a fixture root."""
    return any(
        parts[index : index + 2] == ("tests", "fixtures")
        for index in range(len(parts) - 1)
    )


def ownership_exemption_allowed(root: Path) -> bool:
    """Limit the no-owner-policy fixture opt-out to test fixture roots."""
    return _has_test_fixture_ancestor(root.resolve().parts)


def workspace_exclude_entries(
    read_manifest: Callable[[str], str | None],
) -> list[str]:
    """The root manifest's ``workspace.exclude`` patterns, or ``[]``.

    A root manifest that is absent or malformed yields no entries here; the
    caller that reads it for membership reports the parse failure, so this
    helper stays silent rather than raising a second diagnostic.
    """
    text = read_manifest("Cargo.toml")
    if text is None:
        return []
    try:
        manifest = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    workspace = manifest.get("workspace")
    if not isinstance(workspace, Mapping):
        return []
    entries = workspace.get("exclude")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, str)]


def is_excluded_path(relative_path: str, entries: Sequence[str]) -> bool:
    """Whether a repository-relative path is under a ``workspace.exclude`` entry.

    An entry excludes its own directory and everything under it, so a path is
    excluded when the entry's pattern matches the path or any ancestor
    directory of it.
    """
    parts = PurePosixPath(relative_path).parts
    for entry in entries:
        if not entry:
            continue
        for depth in range(1, len(parts) + 1):
            if fnmatchcase(PurePosixPath(*parts[:depth]).as_posix(), entry):
                return True
    return False


# ``workspace.exclude`` entries are literal paths. A pattern is rejected rather
# than approximated: the walk tells a symlink alias apart from the real
# directory by comparing the entries that can still decide a path below each,
# and that comparison is only sound for literal entries.
_GLOB_METACHARACTERS = "*?["


def glob_exclude_entries(entries: Sequence[str]) -> list[str]:
    """``workspace.exclude`` entries that are patterns, not literal paths."""
    return [
        entry
        for entry in entries
        if any(character in entry for character in _GLOB_METACHARACTERS)
    ]


def exclusion_context(
    relative_path: str, entries: Sequence[str]
) -> frozenset[tuple[str, tuple[str, ...]]]:
    """The ``workspace.exclude`` entries that can still decide a path below.

    An entry belongs to the context when it already excludes the directory, or
    when it names a path below it -- paired with the components still to be
    matched, so two directories under the same entry are not confused. Two
    lexical paths with the same context answer ``is_excluded_path`` identically
    for every descendant, so one may stand in for the other: that is what lets
    the walk deduplicate a symlink alias against the real directory without
    losing a context that decides differently. The set is finite, so keying
    traversal on it terminates.

    Entries are compared literally, which is exact for the literal paths
    ``workspace.exclude`` holds. A pattern entry is rejected by
    ``discover_workspace_packages`` -- not here, and not before the walk, which
    still runs -- so the guarantee above holds for every configuration the
    aggregate gates accept rather than by approximation. Redundant entries can
    conservatively split two contexts that in fact decide alike, which costs
    traversal, never correctness.
    """
    parts = PurePosixPath(relative_path).parts
    context: set[tuple[str, tuple[str, ...]]] = set()
    for entry in entries:
        if not entry:
            continue
        entry_parts = PurePosixPath(entry).parts
        if entry_parts[: len(parts)] == parts:
            context.add((entry, entry_parts[len(parts) :]))
        elif parts[: len(entry_parts)] == entry_parts:
            context.add((entry, ()))
    return frozenset(context)


def is_workspace_crate_manifest(
    relative_path: str,
    read_manifest: Callable[[str], str | None],
) -> bool:
    """Whether a repository-relative path is a crate manifest of this workspace.

    The complete rule, in one place. ``read_manifest`` returns a
    repository-relative path's manifest text, or ``None`` when it is absent --
    the working tree for discovery, the tree the docs guard inspects for a
    changed path. A path is a crate manifest when it has the shape, is not
    below a ``tests/fixtures`` root or a ``workspace.exclude`` entry, and is not
    the path-pinned nested checkout or below it. Except for that pinned checkout,
    a manifest without a ``[package]`` table remains visible so the edge checker
    can diagnose it; an unreadable manifest likewise remains visible and fails
    closed. The fixture test uses exact adjacent path segments, the same rule as
    ``ownership_exemption_allowed``.

    A directory named ``target`` is not special to package-set discovery. By
    default Cargo writes a workspace's build output to the root ``target/``,
    outside ``crates/``, but ``CARGO_TARGET_DIR`` can relocate it and per-crate
    ``target/`` directories are not unique to nested checkouts. Some source and
    ownership walks skip ``target`` as build output; the repository-policy source
    walk does not. Name-based exclusion here would instead fail open: a package
    at ``crates/target/Cargo.toml`` or
    ``crates/<topic>/target/Cargo.toml`` would be invisible and an unlisted one
    would pass with no membership violation.

    An ancestor that is a *package* does not disqualify the path: a package
    nested inside another package is still a crate of this workspace, and
    treating it as invisible would let an unlisted nested package pass with no
    membership violation. Nesting is disallowed by convention, but nothing
    enforces that rule, so discovery cannot rely on it. An ancestor that cannot
    be parsed does not disqualify the path either -- only the path-pinned
    nested-checkout ancestor does -- so a package below a malformed manifest is still
    discovered; the malformed manifest is itself recorded, so the gate reports
    the parse failure and does not depend on the descendant being dropped. A
    manifest whose text cannot be read counts as a crate manifest: discovery
    fails closed rather than dropping it.
    """
    if not is_crate_manifest_path(relative_path):
        return False
    if _has_test_fixture_ancestor(PurePosixPath(relative_path).parts):
        return False
    if is_excluded_path(relative_path, workspace_exclude_entries(read_manifest)):
        return False
    text = read_manifest(relative_path)
    if text is not None and is_nested_checkout_manifest(relative_path, text):
        return False
    for ancestor in ancestor_manifest_paths(relative_path):
        ancestor_text = read_manifest(ancestor)
        if ancestor_text is not None and is_nested_checkout_manifest(
            ancestor, ancestor_text
        ):
            return False
    return True


@dataclass(frozen=True)
class WorkspacePackageSet:
    """The discovered crate package set and the root manifest's declarations.

    ``packages`` maps every resolved crate manifest path under ``crates/`` that
    declares a ``[package]`` table to its package name.  ``member_manifests``
    and ``excluded_manifests`` are the resolved manifest paths named by the root
    manifest's ``workspace.members`` and ``workspace.exclude`` (globs expanded).
    ``member_packages`` maps every declared member manifest (minus excluded
    entries) to its package name, including members that live outside
    ``crates/`` and a root ``[package]`` manifest.  ``errors`` carries
    ``(path relative to root, message)`` pairs for root manifests or crate
    manifests that could not be read as expected.
    """

    packages: dict[Path, str]
    # Every crate manifest the walk found, including ones without a [package]
    # table: callers that need the raw discovery reuse this instead of walking
    # crates/ again.
    crate_manifests: tuple[Path, ...]
    member_manifests: frozenset[Path]
    excluded_manifests: frozenset[Path]
    errors: tuple[tuple[Path, str], ...]
    member_packages: dict[Path, str]

    def non_member_packages(self) -> dict[Path, str]:
        """Discovered packages that are neither listed members nor excluded."""
        return {
            manifest: name
            for manifest, name in self.packages.items()
            if manifest not in self.member_manifests
            and manifest not in self.excluded_manifests
        }

    def workspace_manifests(self) -> dict[Path, str]:
        """The manifests the policy gate sees: discovery + members - exclude.

        Declared members that live outside ``crates/`` -- including a root
        ``[package]`` manifest -- keep their dependency edges visible to the
        policy gate alongside the ``crates/*`` discovery.
        """
        manifests = {**self.packages, **self.member_packages}
        return {
            manifest: name
            for manifest, name in manifests.items()
            if manifest not in self.excluded_manifests
        }


@dataclass(frozen=True)
class LogicalWorkspace:
    """Actual member identities, logical tiers and vocabulary roots, independent of topic."""

    root: Path
    manifests: Mapping[str, Path]
    tiers: tuple[str, ...]
    model_packages: frozenset[str]

    def tier(self, package: str) -> str:
        """Classify an actual Cargo identity, never a directory basename.

        Retained for the model co-location proof's classification check only.
        It is not a ranking path: owner levels come from
        ``[workspace.metadata.aiperf] levels``/``owners`` and are enforced by
        the workspace edge check. No gate derives a second tier order from
        a package's ``crates/<topic>`` directory.
        """
        path = self.manifests[package]
        relative = path.relative_to(self.root)
        topic = (
            relative.parts[1]
            if relative.parts[0] == "crates" and len(relative.parts) > 2
            else ""
        )
        if topic == "model":
            raise ValueError(
                f"model package {package} is declared under the disallowed model topic"
            )
        if topic not in self.tiers:
            raise ValueError(f"{package} has undeclared physical topic {topic!r}")
        return "model" if package in self.model_packages else topic

    def metadata_model_roots(self, metadata: Mapping[str, object]) -> frozenset[str]:
        """Join registered names to resolved Cargo member IDs; missing roots fail closed."""
        members = set(metadata.get("workspace_members", []))
        packages = metadata.get("packages", [])
        found: dict[str, str] = {}
        for package in packages:
            name = package.get("name")
            if name not in self.model_packages or package.get("id") not in members:
                continue
            if name in found:
                raise ValueError(f"duplicate model metadata identity: {name}")
            # Cargo on Windows emits backslashes; path spelling does not determine role.
            actual = str(package.get("manifest_path", "")).replace("\\", "/")
            expected = str(self.manifests[name]).replace("\\", "/")
            if actual != expected:
                raise ValueError(
                    f"model metadata manifest disagrees with source: {name}"
                )
            found[name] = package["id"]
        missing = self.model_packages - found.keys()
        if missing:
            raise ValueError(f"missing model metadata roots: {sorted(missing)}")
        return frozenset(found.values())


def logical_workspace(root: Path) -> LogicalWorkspace:
    """Read the sole root inventory and join it to actual workspace member names.

    Small non-product fixture workspaces without a model tier need no inventory.
    Declaring that tier or a vocabulary-suffixed member activates the same strict
    contract; a product cannot turn the check off by deleting the inventory.
    """
    root = root.resolve()
    discovered = discover_workspace_packages(root)
    if discovered.errors:
        raise ValueError(f"model discovery failed: {discovered.errors}")
    manifests: dict[str, Path] = {}
    for path, name in discovered.member_packages.items():
        if name in manifests:
            raise ValueError(f"duplicate model/workspace package identity: {name}")
        manifests[name] = path
    document = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    metadata = document.get("workspace", {}).get("metadata", {}).get("aiperf", {})
    tiers = metadata.get("tiers", [])
    if (
        not isinstance(tiers, list)
        or any(not isinstance(t, str) or not t for t in tiers)
        or len(set(tiers)) != len(tiers)
    ):
        raise ValueError("model classification requires unique nonempty tier names")
    inventory = metadata.get("model_packages")
    required = "model" in tiers or any(name.endswith("-model") for name in manifests)
    if inventory is None and not required:
        inventory = []
    if not isinstance(inventory, list) or any(
        not isinstance(name, str) or not name for name in inventory
    ):
        raise ValueError("model_packages must be a list of actual Cargo package names")
    if required and not inventory:
        raise ValueError("model_packages inventory must not be empty")
    if inventory and "model" not in tiers:
        raise ValueError("model_packages requires the logical model tier")
    if len(set(inventory)) != len(inventory):
        raise ValueError("duplicate model_packages inventory entry")
    stale = set(inventory) - manifests.keys()
    omitted = {name for name in manifests if name.endswith("-model")} - set(inventory)
    if stale or omitted:
        raise ValueError(
            f"model_packages stale={sorted(stale)} omitted={sorted(omitted)}"
        )
    return LogicalWorkspace(root, manifests, tuple(tiers), frozenset(inventory))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _expand_workspace_paths(
    root: Path,
    value: object,
    field: str,
    errors: list[tuple[Path, str]],
) -> set[Path]:
    """Resolve a ``workspace.<field>`` path list to manifest paths.

    Mirrors Cargo's own containment expectations: an absolute path or one that
    escapes the repository is a violation rather than a silently ignored entry.
    """
    paths: set[Path] = set()
    if value is None:
        return paths
    if not isinstance(value, list) or not all(
        isinstance(entry, str) for entry in value
    ):
        errors.append(
            (Path("Cargo.toml"), f"workspace.{field} must be a list of paths")
        )
        return paths
    resolved_root = root.resolve()
    for pattern in value:
        pattern_path = Path(pattern)
        if pattern_path.is_absolute() or ".." in pattern_path.parts:
            errors.append(
                (
                    Path("Cargo.toml"),
                    f"workspace.{field} path must stay within the repository: {pattern}",
                )
            )
            continue
        try:
            candidates = root.glob(pattern)
            for candidate in candidates:
                resolved = candidate.resolve()
                if not resolved.is_relative_to(resolved_root):
                    errors.append(
                        (
                            Path("Cargo.toml"),
                            f"workspace.{field} path resolves outside the repository: {pattern}",
                        )
                    )
                    continue
                manifest = (
                    resolved
                    if resolved.name == "Cargo.toml"
                    else resolved / "Cargo.toml"
                )
                if manifest.is_file():
                    paths.add(manifest.resolve())
        except (NotImplementedError, OSError, ValueError) as error:
            errors.append(
                (
                    Path("Cargo.toml"),
                    f"invalid workspace.{field} glob `{pattern}`: {error}",
                )
            )
    return paths


def _read_package_name(
    root: Path, manifest_path: Path, errors: list[tuple[Path, str]]
) -> str | None:
    """Read a manifest's ``package.name``, recording diagnostics on failure.

    A manifest without a ``[package]`` table is not a package at all and
    returns ``None`` without an error.
    """
    try:
        manifest = tomllib.loads(_read_text(manifest_path))
    except (OSError, tomllib.TOMLDecodeError) as error:
        errors.append((manifest_path.relative_to(root), f"invalid Cargo.toml: {error}"))
        return None
    package = manifest.get("package")
    if not isinstance(package, Mapping):
        return None
    name = package.get("name")
    if not isinstance(name, str):
        errors.append(
            (manifest_path.relative_to(root), "workspace crate has no package.name")
        )
        return None
    return name


def crate_manifest_paths(root: Path) -> list[Path]:
    """Every crate manifest under ``crates/``, at any depth, in stable order.

    The rule is structural, never a depth. The layout puts crates at
    ``crates/<topic>/[<sub-topic>/]<crate>/``, so no fixed set of globs covers
    it: a third glob would also match a nested checkout such as
    ``crates/mock-server/tools/fastmock-uring/Cargo.toml``; the final flat layout places that
    checkout at the top of ``crates/``, so a depth rule would change its verdict
    with the tree rather than with the workspace. Each directory's
    manifest is therefore put to ``is_workspace_crate_manifest``:

    * a manifest that is a crate of this workspace is recorded;
    * the path-pinned fastmock-uring manifest declares a parseable
      ``[workspace]`` root -- the walk stops, so it and everything under it are
      excluded;
    * any other non-exempt manifest without a ``[package]`` table is recorded
      for diagnostics rather than treated as a visibility boundary; the walk
      keeps going, so a package below it is still discovered;
    * a manifest below an adjacent ``tests/fixtures`` directory pair is test
      data, using the same path rule as the ownership-policy exemption;
    * ``workspace.exclude`` entries are excluded by the predicate, so nothing
      under one is recorded.

    The walk keeps descending below a crate directory rather than stopping
    there. Stopping would make a package nested inside another package
    invisible, and an unlisted nested package would then pass with no
    membership violation -- a fail-open gap that a glob over
    ``crates/<name>/<sub>/Cargo.toml`` would not have.
    Nesting is disallowed by convention, but nothing enforces that rule.
    A directory named ``target`` is not skipped: the shared predicate does not
    treat the name as special, and skipping it would fail open on a package at
    ``crates/target/Cargo.toml`` or ``crates/<topic>/target/Cargo.toml``. By
    default, build output lives in the root ``target/``, outside ``crates/``;
    ``CARGO_TARGET_DIR`` can relocate it but does not change this walk's root
    or its name rules.

    Deduplication is by (resolved path, lexical classification context), not
    by resolved path alone. Two lexical paths that resolve to the same
    directory are still distinct traversal contexts when a
    ``workspace.exclude`` entry or an adjacent ``tests/fixtures`` pair matches
    one and not the other. A path ending in ``tests`` also differs from one
    that does not: its child named ``fixtures`` completes the pair on the next
    descent. The literal nested-checkout manifest and its lexical ancestors
    are another context: an alias does not inherit the pinned path's exemption
    and must not be skipped when the real path was traversed first. An alias
    must not stand in
    for the real directory in any of these states, so the result must not
    depend on which alias is visited first. A symlink pointing back at an
    ancestor is therefore not automatically a
    cycle -- it is skipped only when its complete context matches one already
    traversed, and the contexts are finite, so the walk terminates. The exclusion
    comparison is sound only for literal ``workspace.exclude`` paths, so
    ``discover_workspace_packages`` rejects a pattern entry with an error rather
    than approximating it. This function does not itself reject: a caller that
    uses it directly receives no rejection and must not treat the set it returns
    as trustworthy for a pattern configuration. Every aggregate gate reads the
    rejection -- each repository check turns discovery errors into violations --
    so further inspection may produce incomplete diagnostics but cannot turn a
    rejected configuration into a successful result.

    A manifest this function misses is invisible to the policy gate, so a
    manifest that cannot be read is returned (fail closed) rather than skipped.
    Containment is decided before any structural exclusion: a manifest that
    resolves outside the repository is returned so
    ``discover_workspace_packages`` rejects it, instead of being hidden by a
    ``[workspace]`` declaration or an excluded parent.
    """
    root = root.resolve()
    crates = root / "crates"
    if not crates.is_dir():
        return []

    cache: dict[str, str | None] = {}

    def read(relative: str) -> str | None:
        """A repository-relative manifest's text, or None when absent/unreadable."""
        if relative not in cache:
            path = root / relative
            try:
                cache[relative] = _read_text(path) if path.is_file() else None
            except OSError:
                cache[relative] = None
        return cache[relative]

    found: list[Path] = []
    exclude_entries = workspace_exclude_entries(read)
    nested_checkout_directory = Path(NESTED_CHECKOUT_MANIFEST).parent

    # A directory is traversed once per distinct (resolved path, lexical
    # classification context). The resolved path alone is not a sound key:
    # two lexical paths that resolve to the same directory can still
    # exclude different descendants, because ``workspace.exclude`` patterns
    # and the adjacent ``tests/fixtures`` pair are matched against the path as
    # written. The prefix state includes both an already matched pair and a
    # trailing ``tests`` segment, whose ``fixtures`` child would match next.
    # The pinned nested-checkout ancestry is also lexical state: its real
    # manifest is exempt along that path while an alias's manifest is not.
    # So a symlink pointing back at an ancestor is not automatically a cycle --
    # it is a second context that may decide differently -- and it is only
    # skipped when its complete context matches one already traversed. Exclusion
    # contexts are subsets of the exclude entries and the other classification
    # components are booleans, so the walk still terminates.
    traversed: set[
        tuple[Path, frozenset[tuple[str, tuple[str, ...]]], bool, bool, bool]
    ] = set()

    # An explicit stack rather than recursion. The walk descends below a
    # package directory, and a vendored or build tree can nest arbitrarily
    # deep, so a recursive traversal can raise RecursionError.
    stack = [crates]
    while stack:
        directory = stack.pop()
        manifest = directory / "Cargo.toml"
        if manifest.is_file():
            if not manifest.resolve().is_relative_to(root):
                found.append(manifest)
                continue
            relative = manifest.relative_to(root).as_posix()
            if is_workspace_crate_manifest(relative, read):
                # A crate manifest is recorded and the walk still descends: a
                # package nested inside a package is still a crate of this
                # workspace, and stopping here would let an unlisted nested
                # package pass with no membership violation.
                found.append(manifest)
            else:
                text = read(relative)
                if text is not None and is_nested_checkout_manifest(relative, text):
                    # Only the named fastmock-uring checkout is out of scope.
                    # An arbitrary [workspace] package remains discoverable and
                    # an unapproved workspace-only directory does not hide source.
                    continue
        resolved = directory.resolve()
        if not resolved.is_relative_to(root):
            continue
        relative_directory = directory.relative_to(root)
        key = (
            resolved,
            exclusion_context(relative_directory.as_posix(), exclude_entries),
            _has_test_fixture_ancestor(relative_directory.parts),
            relative_directory.parts[-1:] == ("tests",),
            nested_checkout_directory.is_relative_to(relative_directory),
        )
        if key in traversed:
            continue
        traversed.add(key)
        # ``os.scandir`` reports the entry type from the directory record, so
        # descending does not stat every file in every crate directory.
        with os.scandir(directory) as entries:
            children = sorted(
                (Path(entry.path) for entry in entries if entry.is_dir()),
                key=lambda path: path.name,
            )
        stack.extend(children)

    # The same manifest reached through two lexical paths is one manifest.
    unique: dict[Path, Path] = {}
    for manifest in found:
        unique.setdefault(manifest.resolve(), manifest)
    return sorted(unique.values())


def discover_workspace_packages(root: Path) -> WorkspacePackageSet:
    """Discover every crate package under ``crates/`` and the member lists."""
    root = root.resolve()
    errors: list[tuple[Path, str]] = []

    packages: dict[Path, str] = {}
    attempted: set[Path] = set()
    crate_manifests = tuple(crate_manifest_paths(root))
    for manifest_path in crate_manifests:
        resolved = manifest_path.resolve()
        if not resolved.is_relative_to(root):
            # A crates/<name> symlink escaping the repository must fail closed
            # rather than contribute edges the policy gate never vetted.
            errors.append(
                (
                    manifest_path.relative_to(root),
                    "crate manifest resolves outside the repository",
                )
            )
            continue
        attempted.add(resolved)
        name = _read_package_name(root, resolved, errors)
        if name is not None:
            packages[resolved] = name

    def result(
        member_manifests: frozenset[Path] = frozenset(),
        excluded_manifests: frozenset[Path] = frozenset(),
        member_packages: dict[Path, str] | None = None,
    ) -> WorkspacePackageSet:
        return WorkspacePackageSet(
            packages=packages,
            crate_manifests=crate_manifests,
            member_manifests=member_manifests,
            excluded_manifests=excluded_manifests,
            errors=tuple(errors),
            member_packages=member_packages or {},
        )

    root_manifest_path = root / "Cargo.toml"
    if not root_manifest_path.is_file():
        return result()
    try:
        root_manifest = tomllib.loads(_read_text(root_manifest_path))
    except tomllib.TOMLDecodeError as error:
        errors.append((Path("Cargo.toml"), f"invalid Cargo.toml: {error}"))
        return result()

    workspace = root_manifest.get("workspace")
    if not isinstance(workspace, Mapping):
        return result()

    # A pattern entry cannot be reasoned about by the walk's alias
    # deduplication, so it is rejected rather than silently approximated.
    declared_exclude = workspace.get("exclude")
    if isinstance(declared_exclude, list):
        for entry in glob_exclude_entries(
            [item for item in declared_exclude if isinstance(item, str)]
        ):
            errors.append(
                (
                    Path("Cargo.toml"),
                    "workspace.exclude entry must be a literal path, not a "
                    f"pattern: {entry}",
                )
            )

    member_manifests = _expand_workspace_paths(
        root, workspace.get("members"), "members", errors
    )
    excluded_manifests = _expand_workspace_paths(
        root, workspace.get("exclude"), "exclude", errors
    )
    if isinstance(root_manifest.get("package"), Mapping):
        member_manifests.add(root_manifest_path.resolve())

    member_packages: dict[Path, str] = {}
    for manifest_path in sorted(member_manifests - excluded_manifests):
        if manifest_path in packages:
            member_packages[manifest_path] = packages[manifest_path]
            continue
        if manifest_path in attempted:
            # The crates/ loop already read this manifest; re-reading it here
            # would report an unparseable member's Cargo.toml twice.
            continue
        name = _read_package_name(root, manifest_path, errors)
        if name is not None:
            member_packages[manifest_path] = name

    return result(
        member_manifests=frozenset(member_manifests),
        excluded_manifests=frozenset(excluded_manifests),
        member_packages=member_packages,
    )
