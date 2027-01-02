# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two roots every repository tool resolves paths against.

The Git repository root holds governance, public documentation and CI:
``.github/``, ``docs/`` (the published user guide and generated CLI/config
references), ``llms.txt`` and ``.pre-commit-config.yaml``.

The native root, ``rust/`` beneath it, holds the Cargo workspace and its build
inputs: ``Cargo.toml``, ``crates/``, ``contracts/``, ``deploy/``, ``src/``,
``tests/`` and these tools, plus the native documentation under ``rust/docs/``
(the architecture and module maps, invariants and the native
environment-variable catalog).

Documentation therefore has two owners: :data:`REPO_DOCS` and
:data:`NATIVE_DOCS`. A tool that validates documentation scans both.

Both roots are derived from this file's location, never from the caller's cwd
or from Git, so a tool gives the same answer from the repository root, from
``make -C rust`` and from a checkout without ``.git``.

Tools that accept a ``--root`` option keep it as the native root and derive the
repository root with :func:`repo_root_for`, so a test fixture mirrors the real
layout: ``<tmp>/rust/...`` for native inputs and ``<tmp>/...`` for repository
inputs.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

NATIVE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = NATIVE_ROOT.parent

# The native root's path relative to the repository root, as Git names it.
NATIVE_DIR = NATIVE_ROOT.name

# The two documentation owners: published repository documentation and the
# native tree's own documentation (architecture maps).
REPO_DOCS = REPO_ROOT / "docs"
NATIVE_DOCS = NATIVE_ROOT / "docs"
# Published native pages. Generators write here, never to the Python
# product's pages in REPO_DOCS.
PUBLISHED_NATIVE_DOCS = REPO_DOCS / "rust"


def repo_root_for(native_root: Path) -> Path:
    """The repository root that contains ``native_root`` (which may be relative)."""
    return native_root.resolve().parent


def to_repo_path(native_relative: str) -> str:
    """A native-root-relative path as a repository-root-relative (Git) path."""
    return f"{NATIVE_DIR}/{native_relative}"


def to_native_path(repo_relative: str) -> str | None:
    """A repository-root-relative path as a native-root-relative path.

    Returns ``None`` for a path outside the native tree, such as ``docs/`` or
    ``.github/``. A repository-relative ``docs/...`` path names the repository's
    own docs; a native page is spelled ``rust/docs/...`` (see
    :func:`docs_git_path` for a ``docs/...`` spelling of unknown owner).
    """
    prefix = f"{NATIVE_DIR}/"
    if repo_relative.startswith(prefix):
        return repo_relative[len(prefix) :]
    return None


class DocsOwnerError(ValueError):
    """A ``docs/...`` path whose owner cannot be decided."""


def docs_git_path(
    path: str,
    *,
    absent: str | None = None,
    repository_root: Path | None = None,
    native_root: Path | None = None,
) -> str:
    """The Git (repository-relative) path of a ``docs/...`` path, at its real owner.

    ``docs/`` is mixed-owner: shared and published pages stay in the
    repository's ``docs/`` while native pages live in ``rust/docs/``, and some
    directories (``docs/diagrams``) are split between the two. ``docs`` is in
    both trees, so it is never in :func:`native_top_level` and a bare
    ``docs/...`` spelling cannot be rebased wholesale in either direction.

    The owner is decided by existence, deepest first: the path itself, then each
    ancestor below ``docs``. The first probe that exists under exactly one root
    decides it (``docs/x`` or ``rust/docs/x``). A probe that exists under BOTH
    roots -- a file present twice, or a split directory such as
    ``docs/diagrams`` for a path that exists in neither -- raises
    :class:`DocsOwnerError`: there is no right answer to pick. A path no probe
    decides (nothing under it exists anywhere) raises too, unless the caller
    names the owner of new files explicitly with ``absent`` (``"repository"`` or
    ``"native"``); ambiguity is never resolved by ``absent``.
    """
    repository = REPO_ROOT if repository_root is None else repository_root
    native = NATIVE_ROOT if native_root is None else native_root
    parts = path.strip("/").split("/")
    if parts[0] != "docs" or len(parts) < 2:
        raise DocsOwnerError(f"{path!r} is not a path below docs/")
    if absent not in (None, "repository", "native"):
        raise ValueError(f"absent must be 'repository' or 'native', not {absent!r}")
    for depth in range(len(parts), 1, -1):
        probe = "/".join(parts[:depth])
        in_repository = os.path.lexists(repository / probe)
        in_native = os.path.lexists(native / probe)
        if in_repository and in_native:
            raise DocsOwnerError(
                f"{path!r} is ambiguous: {probe!r} exists in both the repository "
                f"docs and {NATIVE_DIR}/docs"
            )
        if in_repository:
            return "/".join(parts)
        if in_native:
            return to_repo_path("/".join(parts))
    if absent == "repository":
        return "/".join(parts)
    if absent == "native":
        return to_repo_path("/".join(parts))
    raise DocsOwnerError(
        f"{path!r} exists under neither docs owner; name the owner of a new file"
    )


def in_git_work_tree(path: Path, timeout: float | None = None) -> bool:
    """Whether ``path`` is inside a Git work tree, at its top level or below it.

    The native root is a subdirectory of the repository, so it has no ``.git``
    entry of its own. A path with no ``.git`` entry (directory or file) at or
    above it is not in a work tree, and Git is not run; otherwise Git decides.
    """
    resolved = path.resolve()
    if not any(
        (directory / ".git").exists() for directory in (resolved, *resolved.parents)
    ):
        return False
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def native_top_level() -> frozenset[str]:
    """Top-level names that exist only in the native tree (``crates``, ``Makefile``).

    A repository-relative path whose first segment is one of these, but which
    lacks the ``rust/`` prefix, names nothing in the repository. ``docs`` exists
    in both trees and is therefore never included: its owner is per path
    (:func:`docs_git_path`).
    """
    repository = {entry.name for entry in REPO_ROOT.iterdir()}
    return frozenset(entry.name for entry in NATIVE_ROOT.iterdir()) - repository


def native_filter_path(repo_relative: str) -> str:
    """A repository-relative CI path filter entry, spelled native-relative.

    ``rust/crates/<crate>`` becomes ``crates/<crate>``; a repository-level
    entry such as ``.github/workflows/x.yml`` or ``docs/**`` is returned
    unchanged. An entry
    that names a native top-level path without the ``rust/`` prefix matches
    nothing in the repository, so it is returned marked as unprefixed and never
    equals a native-relative path.
    """
    native = to_native_path(repo_relative)
    if native is not None:
        return native
    if repo_relative.split("/", 1)[0] in native_top_level():
        return f"<unprefixed>/{repo_relative}"
    return repo_relative
