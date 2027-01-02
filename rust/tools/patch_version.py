#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a PEP 440 version into pyproject.toml and the root entry of uv.lock.

The nightly pipeline stamps a date-based version onto a checkout before
building. uv.lock records the root project's version too, so patching only
pyproject.toml leaves the lockfile stale: `uv sync --locked` rejects it and a
plain `uv run` rewrites it. Patching both keeps the tree lock-consistent.

Both rewrites are textual so each file keeps its formatting and line endings
apart from the one version string. The root lock entry is the `[[package]]`
whose name is the PEP 503 form of `[project].name` and whose source is
`{ editable = "." }` (a build-system-backed root). Both patched documents are
re-parsed with tomllib in memory to confirm the intended entries carry the new
version, then staged to temp files and swapped in last, so a parse or
verification failure never touches either file.

The two swaps are NOT an atomic pair: os.replace is atomic per file only. If
a swap fails after the other succeeded, every already-written file is
restored from its in-memory original (best effort) and the raised error
states whether the tree was fully rolled back or left in a mixed state with
recovery instructions.

Requires Python 3.11+ (tomllib).

Usage:
    python3 tools/patch_version.py 0.13.0.dev20260910 [--pyproject P] [--lock L]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path

# PEP 440: X.Y.Z[(a|b|rc)N][.postN][.devN][+local]; local segments are [a-zA-Z0-9] joined by dots.
_PEP440 = re.compile(
    r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?"
    r"(\+[a-zA-Z0-9]+(\.[a-zA-Z0-9]+)*)?"
)
# The [project] table body: from its header to the next table header or EOF.
_PROJECT_TABLE = re.compile(
    r"^\[project\][^\r\n]*\r?\n(.*?)(?=^\[|\Z)", re.MULTILINE | re.DOTALL
)
_VERSION_LINE = re.compile(r'^(version\s*=\s*")[^"]*(")', re.MULTILINE)


class PatchError(Exception):
    """A version patch could not be applied or verified."""


def _canonical(name: str) -> str:
    """PEP 503 normalized distribution name, which is what uv writes into uv.lock."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _root_package_pattern(name: str) -> re.Pattern[str]:
    """Match the uv.lock `[[package]]` block for the editable root project `name`."""
    return re.compile(
        r'(\[\[package\]\]\r?\nname = "'
        + re.escape(_canonical(name))
        + r'"\r?\nversion = ")[^"]*("\r?\nsource = \{ editable = "\." \})'
    )


def _read(path: Path) -> str:
    """Read text verbatim; newline="" keeps CRLF so the rewrite preserves it."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _tmp_path(path: Path) -> Path:
    """Same-directory temp path used to stage `path`'s replacement."""
    return path.with_name(path.name + ".tmp")


def _stage(path: Path, text: str) -> Path:
    """Write text verbatim to a same-directory temp file and return its path."""
    tmp = _tmp_path(path)
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return tmp


def _swap(tmp: Path, target: Path) -> None:
    """Replace `target` with the staged `tmp` (seam for failure injection in tests)."""
    os.replace(tmp, target)


def _patch_pyproject(text: str, version: str) -> tuple[str, str]:
    """Return the patched pyproject text and the project name it declares."""
    try:
        project = tomllib.loads(text)["project"]
    except tomllib.TOMLDecodeError as exc:
        raise PatchError(f"pyproject.toml is not valid TOML: {exc}") from exc
    except KeyError:
        raise PatchError("pyproject.toml has no [project] table") from None
    name = project.get("name")
    if not isinstance(name, str) or not name:
        raise PatchError("[project] has no name")
    table = _PROJECT_TABLE.search(text)
    if table is None:
        raise PatchError("Could not locate the [project] table in pyproject.toml")
    body, n = _VERSION_LINE.subn(rf"\g<1>{version}\g<2>", table.group(1), count=1)
    if n != 1:
        raise PatchError('[project] has no version = "..." line')
    return text[: table.start(1)] + body + text[table.end(1) :], name


def _patch_lock(text: str, name: str, version: str) -> str:
    """Return the lock text with the editable root entry for `name` at `version`."""
    patched, n = _root_package_pattern(name).subn(
        rf"\g<1>{version}\g<2>", text, count=1
    )
    if n != 1:
        raise PatchError(
            f"Could not find exactly one editable root package entry for {name!r} in uv.lock"
        )
    return patched


def _verify(pyproject_text: str, lock_text: str, name: str, version: str) -> None:
    """Re-parse both patched documents and confirm the intended entries carry `version`."""
    try:
        project_version = tomllib.loads(pyproject_text)["project"].get("version")
        packages = tomllib.loads(lock_text).get("package", [])
    except tomllib.TOMLDecodeError as exc:
        raise PatchError(f"patched document is not valid TOML: {exc}") from exc
    if project_version != version:
        raise PatchError(f"[project] version is not {version!r} after patching")
    roots = [
        p
        for p in packages
        if p.get("name") == _canonical(name)
        and p.get("source", {}).get("editable") == "."
    ]
    if len(roots) != 1 or roots[0].get("version") != version:
        raise PatchError(f"uv.lock root package {name!r} does not carry {version!r}")


def _install(staged: list[tuple[Path, Path]], originals: dict[Path, str]) -> None:
    """Swap each staged temp file into place, rolling back if a swap fails.

    os.replace is atomic per file, but the sequence of swaps is not: if one
    swap fails after an earlier one succeeded, restore every already-swapped
    target from its in-memory original (best effort) so the tree is not left
    half-patched without diagnostics. Raises PatchError describing whether
    rollback completed or the tree was left in a mixed state.
    """
    replaced: list[Path] = []
    try:
        for tmp, target in staged:
            _swap(tmp, target)
            replaced.append(target)
    except OSError as exc:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        unrecovered: list[Path] = []
        for done in replaced:
            try:
                _swap(_stage(done, originals[done]), done)
            except OSError:
                _tmp_path(done).unlink(missing_ok=True)
                unrecovered.append(done)
        if unrecovered:
            names = ", ".join(str(p) for p in unrecovered)
            raise PatchError(
                f"Failed to write {target}: {exc}. Rollback failed for {names}; "
                "the tree is left in a MIXED state (pyproject.toml and uv.lock "
                "may disagree). Recover with `git checkout -- pyproject.toml uv.lock`."
            ) from exc
        if replaced:
            raise PatchError(
                f"Failed to write {target}: {exc}. Rolled back the "
                f"{len(replaced)} already-patched file(s); the tree is unchanged."
            ) from exc
        raise PatchError(
            f"Failed to write {target}: {exc}. Nothing was written."
        ) from exc


def patch_version(version: str, pyproject: Path, lock: Path) -> str:
    """Write `version` into `pyproject` and the root package entry of `lock`.

    Both documents are patched and verified in memory, staged to temp files,
    and only then swapped into place. Returns the project name. Raises
    PatchError on an invalid version, a missing file, an entry that cannot be
    located, or a failed swap (in which case already-swapped files are rolled
    back best effort — see `_install`).
    """
    if not _PEP440.fullmatch(version):
        raise PatchError(f"Invalid PEP 440 version {version!r}")
    for path in (pyproject, lock):
        if path.exists() and not path.is_file():
            raise PatchError(f"{path} is not a regular file")
    if not pyproject.is_file():
        raise PatchError(f"{pyproject} not found")
    if not lock.is_file():
        raise PatchError(
            f"{lock} not found; run `uv lock` to create it, and check that the "
            "repository is checked out before this step"
        )

    pyproject_text = _read(pyproject)
    lock_text = _read(lock)
    pyproject_new, name = _patch_pyproject(pyproject_text, version)
    lock_new = _patch_lock(lock_text, name, version)
    _verify(pyproject_new, lock_new, name, version)
    staged: list[tuple[Path, Path]] = []
    try:
        staged.append((_stage(pyproject, pyproject_new), pyproject))
        staged.append((_stage(lock, lock_new), lock))
    except OSError:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    _install(staged, {pyproject: pyproject_text, lock: lock_text})
    return name


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; failures print a GitHub Actions `::error::` annotation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", help="PEP 440 version to write")
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    args = parser.parse_args(argv)
    try:
        name = patch_version(args.version, args.pyproject, args.lock)
    except (PatchError, OSError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    print(f'Patched {args.pyproject}: version = "{args.version}"')
    print(f'Patched {args.lock}: {name} version = "{args.version}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
