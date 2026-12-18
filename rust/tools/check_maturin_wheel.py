# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate an AIPerf wheel as a complete platform release artifact."""

from __future__ import annotations

import argparse
import ast
import base64
import configparser
import csv
import fnmatch
import hashlib
import hmac
import io
import itertools
import json
import os
import re
import stat
import subprocess
import tempfile
import tomllib
import zipfile
from collections import Counter, defaultdict
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from typing import Any

try:
    from tools.rename_wheel import patch_source_version_bytes
except ModuleNotFoundError as error:
    if error.name != "tools":
        raise
    from rename_wheel import patch_source_version_bytes

_NATIVE_COMMANDS = ("aiperf", "aiperf.exe")
_OBSOLETE_LAUNCHERS = ("aiperf-planner-shim", "aiperf-rust-shim")
_PRIVATE_MODULES = ("aiperf/planner_shim.py",)
_MACHO_MAGIC_PREFIXES = (
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)
_CONTROL_NAMES = ("WHEEL", "METADATA", "RECORD")
_CACHE_DIRECTORIES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
_METADATA_LIMIT = 1024 * 1024
_RECORD_LIMIT = 16 * 1024 * 1024
_ARCHIVE_MEMBER_LIMIT = 10_000
_ARCHIVE_UNCOMPRESSED_LIMIT = 2 * 1024 * 1024 * 1024
_MARKER_TOKEN_LIMIT = 256
_MARKER_TERM_LIMIT = 256
_GIT_INVENTORY_LIMIT = 16 * 1024 * 1024
_SOURCE_BLOB_LIMIT = 16 * 1024 * 1024
_SOURCE_TOTAL_LIMIT = 256 * 1024 * 1024
_SBOM_LIMIT = 16 * 1024 * 1024
# A Cargo (SemVer) prerelease and the PEP 440 pre/dev segment it corresponds to.
_SEMVER_VERSION = re.compile(
    r"(?P<release>\d+\.\d+\.\d+)(?:-(?P<label>dev|alpha|a|beta|b|rc)\.(?P<number>\d+))?"
)
_PEP440_PRERELEASE = {
    "dev": ".dev",
    "alpha": "a",
    "a": "a",
    "beta": "b",
    "b": "b",
    "rc": "rc",
}
# The nightly workflow rewrites only pyproject.toml, to <release>.dev<YYYYMMDD>
# with an optional local segment; Cargo keeps its declared version.
_NIGHTLY_PEP440 = re.compile(
    r"(?P<release>\d+\.\d+\.\d+)\.dev\d{8}(?:\+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?"
)
# The native executable is read whole for the platform-tag glibc floor check.
# Its dynamic section sits near the end of the file, so a bounded prefix cannot
# reach it; the shipped binary is a few hundred MiB.
_NATIVE_BINARY_LIMIT = 1024 * 1024 * 1024
# Version names in `.dynstr` are short; a name with no terminator inside
# this window is malformed, and scanning past it is unbounded work.
# Distinguishes a malformed parse from a well-formed binary that simply has
# no version requirements. `None` means the latter and is accepted.
_ELF_MALFORMED = object()
# `readelf` is the traversal owner; this is only a guard against a hung call.
_READELF_TIMEOUT_SECONDS = 120
# Only the `Version needs` section states requirements. The `Version definition`
# section lists what a library provides, and reading it as a requirement
# refuses a library for its own exports.
_READELF_NEEDS_HEADING = "Version needs section"
_READELF_DEFINITION_HEADING = "Version definition section"
_READELF_VERSION_NAME = re.compile(r"Name:\s+(\S+)")
# Only the diagnostics that mean the file could not be read as an ELF. Other
# readelf errors, such as a separate-debug file with no program interpreter,
# describe a legitimate file rather than an unreadable one.
_READELF_TRUNCATION_ERRORS = (
    "extends past end of file",
    "the file is not that big",
    "Not an ELF file",
    "Invalid ELF header",
    "the dynamic segment offset + size exceeds the size of the file",
)
# A partial reading is not a floor: readelf emits this when it cannot resolve
# every auxiliary, and the names it did print would understate the requirement.
_READELF_INCOMPLETE_WARNINGS = ("Missing Version Needs auxiliary information",)
_READELF_DYNAMIC_VERNEED = "(VERNEED)"
# `GLIBC_ABI_*` names state a requirement without being `GLIBC_<major>.<minor>`,
# and the loader enforces them, so ignoring one under-reports the floor.
#
# Only `GLIBC_ABI_DT_RELR` has a floor this check can state: glibc 2.35
# `elf/Versions` declares no `GLIBC_ABI_*` name and 2.36 declares that one.
#
# The others do not reduce to a release number at all. `GLIBC_ABI_DT_X86_64_PLT`
# (glibc 399384e0, 2025-08-14), `GLIBC_ABI_GNU2_TLS` (9df8fa39, 2025-07-28) and
# `GLIBC_ABI_GNU_TLS` (ed1b7a5a, 2025-07-28) are absent from the 2.36 and 2.42
# releases and are backported to maintained branches selectively, so no release
# is a safe lower bound: a real glibc 2.36 loader refuses a binary carrying
# `GLIBC_ABI_DT_X86_64_PLT` with "version ... not found". A guessed bound would
# be an under-report, so these fail closed instead.
_GLIBC_ABI_PREFIX = b"GLIBC_ABI_"
_GLIBC_ABI_FLOORS = {b"GLIBC_ABI_DT_RELR": (2, 36, 0)}
# Names that are not version requirements at all.
_GLIBC_IGNORED = frozenset({b"GLIBC_PRIVATE"})
_GLIBC_VERSION = re.compile(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?")
_MANYLINUX_GLIBC = re.compile(r"manylinux_2_(\d+)_")
# The pre-PEP-600 aliases, which carry the same promise under an older name.
_MANYLINUX_LEGACY = {
    "manylinux1": (2, 5, 0),
    "manylinux2010": (2, 12, 0),
    "manylinux2014": (2, 17, 0),
}
_WHEEL_FILENAME = re.compile(
    r"^(?P<distribution>[^-]+)-(?P<version>[^-]+)"
    r"(?:-(?P<build>\d[^-]*))?"
    r"-(?P<python>[^-]+)-(?P<abi>[^-]+)-(?P<platform>[^-]+)\.whl$"
)
_TAG_COMPONENT = re.compile(r"[A-Za-z0-9_]+")
_RECORD_DIGEST = re.compile(r"sha256=([A-Za-z0-9_-]{43})")
_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?:\s*\[(?P<extras>[^]]+)\])?(?P<constraint>.*)$"
)
_MARKER_TOKEN = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<logical>and\b|or\b)|"
    r"(?P<operator>===|==|!=|<=|>=|~=|<|>|not\s+in\b|in\b)|"
    r"(?P<quoted>'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")|"
    r"(?P<identifier>[A-Za-z_][A-Za-z0-9_.-]*))",
    re.IGNORECASE,
)
_BUILD_INFO = re.compile(
    rb"# SPDX-FileCopyrightText: Copyright \(c\) 2025-2026 NVIDIA CORPORATION & AFFILIATES\. All rights reserved\.\n"
    rb"# SPDX-License-Identifier: Apache-2\.0\n"
    rb"\"\"\"Build-time metadata\. Generated by the nightly pipeline; do not edit\.\"\"\"\n\n"
    rb'COMMIT_SHA = "[0-9a-f]{40}"\n'
)
_GENERATED_MEMBERS = {"aiperf/_build_info.py": _BUILD_INFO}


def _read_bounded(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int
) -> bytes | None:
    if info.file_size > limit:
        return None
    with archive.open(info) as member:
        contents = member.read(limit + 1)
    return contents if len(contents) <= limit else None


def _read_prefix(archive: zipfile.ZipFile, info: zipfile.ZipInfo, length: int) -> bytes:
    with archive.open(info) as member:
        return member.read(length)


def _message(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo
) -> tuple[object | None, str | None]:
    contents = _read_bounded(archive, info, _METADATA_LIMIT)
    if contents is None:
        return None, f"{info.filename} exceeds the metadata size limit"
    try:
        return BytesParser(policy=default).parsebytes(contents), None
    except (UnicodeError, ValueError) as error:
        return None, f"{info.filename} is malformed: {error}"


def _one_header(message: object, name: str) -> str | None:
    values = message.get_all(name, [])  # type: ignore[attr-defined]
    return str(values[0]).strip() if len(values) == 1 else None


def _canonical_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _wheel_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _safe_member_path(name: str) -> bool:
    if not name or name.startswith("/") or "\\" in name or "\0" in name:
        return False
    parts = name.removesuffix("/").split("/")
    return bool(parts) and all(part not in {"", ".", ".."} for part in parts)


def _is_cache_or_bytecode(name: str) -> bool:
    parts = name.removesuffix("/").split("/")
    leaf = parts[-1]
    return bool(_CACHE_DIRECTORIES.intersection(parts)) or leaf.endswith(
        (".pyc", ".pyo", "$py.class")
    )


def _git_output(
    project_root: Path,
    arguments: list[str],
    limit: int,
    operation: str,
) -> tuple[bytes | None, str | None]:
    """Run a fixed-argument Git read and bound the bytes accepted from stdout."""
    try:
        with subprocess.Popen(
            ["git", "-C", str(project_root), *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            assert process.stdout is not None
            output = process.stdout.read(limit + 1)
            if len(output) > limit:
                process.kill()
                process.wait()
                return None, f"{operation}: output exceeds its size limit"
            returncode = process.wait()
    except OSError as error:
        return None, f"{operation}: {error}"
    if returncode != 0:
        return None, f"{operation}: git exited with status {returncode}"
    return output, None


def _git_blob(
    project_root: Path, object_id: str, source_path: str
) -> tuple[bytes | None, list[str]]:
    """Read one indexed Git blob after checking its declared and actual size."""
    errors: list[str] = []
    raw_size, error = _git_output(
        project_root,
        ["cat-file", "-s", object_id],
        64,
        f"could not read tracked Git blob size for {source_path}",
    )
    if error is not None:
        return None, [error]
    assert raw_size is not None
    try:
        size_text = raw_size.decode("ascii").strip()
        size = int(size_text)
        if str(size) != size_text or size < 0:
            raise ValueError
    except (UnicodeDecodeError, ValueError):
        return None, [f"tracked Git blob has invalid size for {source_path}"]
    if size > _SOURCE_BLOB_LIMIT:
        return None, [f"tracked Git blob exceeds source size limit: {source_path}"]
    contents, error = _git_output(
        project_root,
        ["cat-file", "blob", object_id],
        _SOURCE_BLOB_LIMIT,
        f"could not read tracked Git blob for {source_path}",
    )
    if error is not None:
        return None, [error]
    assert contents is not None
    if len(contents) != size:
        errors.append(f"tracked Git blob size changed while reading: {source_path}")
    return contents, errors


def _tracked_file(
    project_root: Path, source_path: str
) -> tuple[dict[str, object] | None, list[str]]:
    """Resolve one exact regular stage-0 path to its authoritative Git blob."""
    tracked, error = _git_output(
        project_root,
        ["ls-files", "--stage", "-z", "--", source_path],
        4096,
        f"could not read tracked file inventory for {source_path}",
    )
    if error is not None:
        return None, [error]
    assert tracked is not None
    entries = [entry for entry in tracked.split(b"\0") if entry]
    if len(entries) != 1:
        return None, [f"tracked file must have one unconflicted entry: {source_path}"]
    try:
        metadata, raw_path = entries[0].split(b"\t", maxsplit=1)
        mode, raw_object_id, stage = metadata.split(b" ", maxsplit=2)
        object_id = raw_object_id.decode("ascii")
        indexed_path = raw_path.decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None, [f"tracked file has malformed index metadata: {source_path}"]
    if (
        indexed_path != source_path
        or stage != b"0"
        or mode not in {b"100644", b"100755"}
        or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", object_id) is None
    ):
        return None, [f"tracked file must be a regular stage-0 file: {source_path}"]
    contents, errors = _git_blob(project_root, object_id, source_path)
    if contents is None or errors:
        return None, errors
    return {
        "mode": mode.decode("ascii"),
        "object_id": object_id,
        "contents": contents,
    }, []


def _license_glob_matches(pattern: str, path: str) -> bool:
    """PEP 639 glob match: wildcards never cross a `/` separator."""
    pattern_parts = pattern.split("/")
    path_parts = path.split("/")
    return len(pattern_parts) == len(path_parts) and all(
        fnmatch.fnmatchcase(part, glob)
        for part, glob in zip(path_parts, pattern_parts, strict=True)
    )


def _expand_license_glob(
    project_root: Path, pattern: str
) -> tuple[list[str], list[str]]:
    """Expand one declared license-files glob against tracked regular files.

    Only Git-indexed, stage-0, regular (non-symlink) files match, so an
    untracked or symlinked file in the checkout can never widen the declared
    license set. Matches are returned sorted; a glob that matches nothing is an
    error, as PEP 639 requires.
    """
    parts = pattern.split("/")
    literal: list[str] = []
    for part in parts[:-1]:
        if any(character in part for character in "*?["):
            break
        literal.append(part)
    search_root = "/".join(literal) or "."
    tracked, error = _git_output(
        project_root,
        ["ls-files", "--stage", "-z", "--", search_root],
        _GIT_INVENTORY_LIMIT,
        f"could not read tracked license inventory for {pattern}",
    )
    if error is not None:
        return [], [error]
    assert tracked is not None
    matches: list[str] = []
    errors: list[str] = []
    for raw in tracked.split(b"\0"):
        if not raw:
            continue
        try:
            metadata, raw_path = raw.split(b"\t", maxsplit=1)
            mode, _object_id, stage = metadata.split(b" ", maxsplit=2)
            source_path = raw_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            errors.append(
                f"git returned a malformed license inventory entry for {pattern}"
            )
            continue
        if not _license_glob_matches(pattern, source_path):
            continue
        if stage != b"0" or mode not in {b"100644", b"100755"}:
            errors.append(
                f"license-files glob {pattern!r} matches a non-regular or "
                f"conflicted tracked path: {source_path}"
            )
            continue
        matches.append(source_path)
    if not matches and not errors:
        errors.append(
            f"pyproject.toml license-files glob matches no tracked file: {pattern!r}"
        )
    return sorted(set(matches)), errors


def cargo_version_as_pep440(cargo_version: str) -> str | None:
    """The PEP 440 spelling of a Cargo SemVer version, or None when unsupported.

    `0.16.0` stays `0.16.0`; `0.16.0-dev.0` becomes `0.16.0.dev0`, and the
    alpha/beta/rc prereleases become `aN`/`bN`/`rcN`.
    """
    match = _SEMVER_VERSION.fullmatch(cargo_version)
    if match is None:
        return None
    if match["label"] is None:
        return match["release"]
    return f"{match['release']}{_PEP440_PRERELEASE[match['label']]}{match['number']}"


def python_version_matches_cargo(python_version: str, cargo_version: str) -> bool:
    """Whether the wheel's PEP 440 version is the same release as the Cargo version.

    Either it is the exact PEP 440 spelling of the Cargo version, or it is the
    nightly workflow's rewrite (`<release>.dev<YYYYMMDD>[+local]`) of a Cargo
    release or `-dev.N` version with the same `X.Y.Z`.
    """
    pep440 = cargo_version_as_pep440(cargo_version)
    if pep440 is None:
        return False
    if python_version == pep440:
        return True
    cargo = _SEMVER_VERSION.fullmatch(cargo_version)
    nightly = _NIGHTLY_PEP440.fullmatch(python_version)
    return (
        cargo is not None
        and nightly is not None
        and cargo["label"] in (None, "dev")
        and nightly["release"] == cargo["release"]
    )


def _cargo_package_version(
    project_root: Path, manifest_path: str, package: dict[str, Any]
) -> tuple[str | None, list[str]]:
    """The package version, resolving `version.workspace = true` from the workspace root."""
    version = package.get("version")
    if isinstance(version, str):
        return version, []
    if version != {"workspace": True}:
        return None, ["Maturin Cargo manifest has no valid package version"]
    directory = Path(manifest_path).parent
    while True:
        directory = directory.parent
        candidate = (directory / "Cargo.toml").as_posix()
        if (project_root / candidate).is_file():
            tracked, errors = _tracked_file(project_root, candidate)
            if tracked is None or errors:
                return None, errors
            try:
                contents = tracked["contents"]
                assert isinstance(contents, bytes)
                document = tomllib.loads(contents.decode("utf-8"))
            except (AssertionError, UnicodeError, tomllib.TOMLDecodeError):
                return None, [f"workspace manifest is not valid TOML: {candidate}"]
            workspace = document.get("workspace")
            if isinstance(workspace, dict):
                package_table = workspace.get("package")
                inherited = (
                    package_table.get("version")
                    if isinstance(package_table, dict)
                    else None
                )
                if isinstance(inherited, str):
                    return inherited, []
                return None, [
                    f"workspace manifest declares no package version: {candidate}"
                ]
        if directory == Path("."):
            return None, [
                "Maturin Cargo manifest inherits a version but has no workspace root"
            ]


def _project_contract(project_root: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Read declarations and the exact Git-indexed Python package inventory."""
    errors: list[str] = []
    pyproject = project_root / "pyproject.toml"
    if not pyproject.is_file() or pyproject.is_symlink():
        return None, ["project root must contain a regular pyproject.toml"]
    try:
        declaration = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = declaration["project"]
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, KeyError) as error:
        return None, [f"could not read project metadata: {error}"]

    tracked, error = _git_output(
        project_root,
        ["ls-files", "--stage", "-z", "--", "src/aiperf"],
        _GIT_INVENTORY_LIMIT,
        "could not read tracked src/aiperf inventory",
    )
    if error is not None:
        return None, [error]
    assert tracked is not None

    inventory: dict[str, list[tuple[bytes, str, bytes]]] = defaultdict(list)
    for raw in tracked.split(b"\0"):
        if not raw:
            continue
        try:
            metadata, raw_path = raw.split(b"\t", maxsplit=1)
            mode, raw_object_id, stage = metadata.split(b" ", maxsplit=2)
            object_id = raw_object_id.decode("ascii")
            source_path = raw_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            errors.append("git returned a malformed src/aiperf inventory entry")
            continue
        prefix = "src/"
        if not source_path.startswith(prefix) or not _safe_member_path(source_path):
            errors.append(f"tracked source has an unsafe package path: {source_path}")
            continue
        inventory[source_path].append((mode, object_id, stage))

    package_files: dict[str, dict[str, object]] = {}
    source_total = 0
    for source_path, entries in sorted(inventory.items()):
        if len(entries) != 1:
            errors.append(f"tracked source has ambiguous index entries: {source_path}")
            continue
        mode, object_id, stage = entries[0]
        if (
            stage != b"0"
            or mode not in {b"100644", b"100755"}
            or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", object_id) is None
        ):
            errors.append(
                f"tracked source must be a regular unconflicted file: {source_path}"
            )
            continue
        contents, blob_errors = _git_blob(project_root, object_id, source_path)
        errors.extend(blob_errors)
        if contents is None or blob_errors:
            continue
        source_total += len(contents)
        if source_total > _SOURCE_TOTAL_LIMIT:
            errors.append("tracked Git package blobs exceed total source size limit")
            break
        package_files[source_path.removeprefix("src/")] = {
            "mode": mode.decode("ascii"),
            "object_id": object_id,
            "contents": contents,
        }
    if not package_files:
        errors.append("tracked src/aiperf inventory is empty")

    try:
        name = str(project["name"])
        version = str(project["version"])
        requires_python = str(project["requires-python"])
        dependencies = tuple(str(value) for value in project.get("dependencies", []))
        optional = {
            str(extra): tuple(str(value) for value in values)
            for extra, values in project.get("optional-dependencies", {}).items()
        }
    except (KeyError, TypeError) as error:
        errors.append(f"project metadata has an invalid release declaration: {error}")
        return None, errors

    license_expression = project.get("license")
    raw_license_files = project.get("license-files")
    if not isinstance(license_expression, str) or not isinstance(
        raw_license_files, list
    ):
        errors.append("pyproject.toml must declare a license and license-files list")
        return None, errors
    license_paths: list[str] = []
    for value in raw_license_files:
        if not isinstance(value, str) or not _safe_member_path(value) or "**" in value:
            errors.append(
                f"pyproject.toml has unsupported license file path: {value!r}"
            )
            continue
        if any(character in value for character in "*?["):
            expanded, glob_errors = _expand_license_glob(project_root, value)
            errors.extend(glob_errors)
            license_paths.extend(expanded)
            continue
        license_paths.append(value)
    if len(license_paths) != len(set(license_paths)) or not license_paths:
        errors.append("pyproject.toml license-files must be unique and nonempty")

    license_files: dict[str, dict[str, object]] = {}
    for license_path in license_paths:
        tracked_license, license_errors = _tracked_file(project_root, license_path)
        errors.extend(license_errors)
        if tracked_license is not None:
            license_files[license_path] = tracked_license

    try:
        maturin = declaration["tool"]["maturin"]
        manifest_path = str(maturin["manifest-path"])
    except (KeyError, TypeError) as error:
        errors.append(f"pyproject.toml has invalid Maturin manifest ownership: {error}")
        return None, errors
    if not _safe_member_path(manifest_path) or any(
        character in manifest_path for character in "*?["
    ):
        errors.append("pyproject.toml has an unsafe Maturin manifest path")
        return None, errors
    manifest, manifest_errors = _tracked_file(project_root, manifest_path)
    errors.extend(manifest_errors)
    cargo_package_name: str | None = None
    cargo_version: str | None = None
    if manifest is not None:
        try:
            manifest_contents = manifest["contents"]
            assert isinstance(manifest_contents, bytes)
            cargo_package = tomllib.loads(manifest_contents.decode("utf-8"))["package"]
            cargo_package_name = str(cargo_package["name"])
        except (
            AssertionError,
            KeyError,
            TypeError,
            UnicodeError,
            tomllib.TOMLDecodeError,
        ):
            errors.append("Maturin Cargo manifest has no valid package name")
        else:
            cargo_version, version_errors = _cargo_package_version(
                project_root, manifest_path, cargo_package
            )
            errors.extend(version_errors)
    if cargo_version is not None and not python_version_matches_cargo(
        version, cargo_version
    ):
        errors.append(
            f"pyproject.toml version {version!r} is not the PEP 440 form of the "
            f"Cargo package version {cargo_version!r}"
        )
    if not cargo_package_name or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", cargo_package_name
    ):
        errors.append("Maturin Cargo package name is invalid")

    entry_points: dict[str, dict[str, str]] = {}
    for group, values in project.get("entry-points", {}).items():
        entry_points[str(group)] = {
            str(key): str(value) for key, value in values.items()
        }
    if project.get("scripts"):
        entry_points["console_scripts"] = {
            str(key): str(value) for key, value in project["scripts"].items()
        }
    if project.get("gui-scripts"):
        entry_points["gui_scripts"] = {
            str(key): str(value) for key, value in project["gui-scripts"].items()
        }

    return {
        "name": name,
        "version": version,
        "requires_python": requires_python,
        "dependencies": dependencies,
        "optional_dependencies": optional,
        "entry_points": entry_points,
        "package_files": package_files,
        "license_expression": license_expression,
        "license_files": license_files,
        "cargo_package_name": cargo_package_name,
        "cargo_version": cargo_version,
    }, errors


class _MarkerParser:
    """Normalize the boolean marker forms emitted by Maturin without dependencies."""

    def __init__(self, marker: str):
        self.tokens: list[tuple[str, str]] = []
        position = 0
        while position < len(marker):
            match = _MARKER_TOKEN.match(marker, position)
            if match is None:
                raise ValueError(
                    f"unsupported marker syntax near {marker[position:]!r}"
                )
            kind = match.lastgroup
            assert kind is not None
            self.tokens.append((kind, match.group(kind)))
            if len(self.tokens) > _MARKER_TOKEN_LIMIT:
                raise ValueError("environment marker exceeds the complexity limit")
            position = match.end()
        self.position = 0

    def parse(self) -> frozenset[frozenset[tuple[str, str, str]]]:
        result = self._or_expression()
        if self.position != len(self.tokens):
            raise ValueError("unexpected trailing environment-marker tokens")
        return result

    def _peek(self, value: str) -> bool:
        return (
            self.position < len(self.tokens)
            and self.tokens[self.position][1].lower() == value
        )

    def _take(self) -> tuple[str, str]:
        if self.position >= len(self.tokens):
            raise ValueError("unexpected end of environment marker")
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _or_expression(self) -> frozenset[frozenset[tuple[str, str, str]]]:
        result = self._and_expression()
        while self._peek("or"):
            self._take()
            result = result.union(self._and_expression())
            if len(result) > _MARKER_TERM_LIMIT:
                raise ValueError("environment marker exceeds the complexity limit")
        return result

    def _and_expression(self) -> frozenset[frozenset[tuple[str, str, str]]]:
        result = self._term()
        while self._peek("and"):
            self._take()
            right = self._term()
            if len(result) * len(right) > _MARKER_TERM_LIMIT:
                raise ValueError("environment marker exceeds the complexity limit")
            result = frozenset(left.union(other) for left in result for other in right)
        return result

    def _term(self) -> frozenset[frozenset[tuple[str, str, str]]]:
        if self._peek("("):
            self._take()
            result = self._or_expression()
            if not self._peek(")"):
                raise ValueError("unclosed environment-marker parenthesis")
            self._take()
            return result
        left_kind, left = self._take()
        operator_kind, operator = self._take()
        right_kind, right = self._take()
        if left_kind not in {"identifier", "quoted"}:
            raise ValueError("marker comparison has an invalid left operand")
        if operator_kind != "operator":
            raise ValueError("marker comparison has an invalid operator")
        if right_kind not in {"identifier", "quoted"}:
            raise ValueError("marker comparison has an invalid right operand")
        normalized_left = self._operand(left_kind, left)
        normalized_right = self._operand(right_kind, right)
        atom = (
            normalized_left,
            re.sub(r"\s+", " ", operator.lower()),
            normalized_right,
        )
        return frozenset((frozenset((atom,)),))

    @staticmethod
    def _operand(kind: str, value: str) -> str:
        if kind == "identifier":
            return f"identifier:{value.lower()}"
        decoded = ast.literal_eval(value)
        if not isinstance(decoded, str):
            raise ValueError("marker string literal is not text")
        return f"string:{decoded}"


def _normalize_requirement(
    requirement: str,
    *,
    extra: str | None = None,
    rename_from: str | None = None,
    rename_to: str | None = None,
) -> tuple[object, ...]:
    """Normalize only names, formatting, and boolean marker ordering Maturin changes."""
    head, separator, marker = requirement.partition(";")
    match = _REQUIREMENT.fullmatch(head)
    if match is None:
        raise ValueError(f"unsupported requirement syntax: {requirement!r}")
    name = _canonical_distribution(match.group("name"))
    if rename_from is not None and name == _canonical_distribution(rename_from):
        assert rename_to is not None
        name = _canonical_distribution(rename_to)
    extras = tuple(
        sorted(
            _canonical_distribution(value.strip())
            for value in (match.group("extras") or "").split(",")
            if value.strip()
        )
    )
    constraint = re.sub(r"\s+", "", match.group("constraint"))
    marker_dnf = (
        _MarkerParser(marker).parse() if separator else frozenset((frozenset(),))
    )
    if extra is not None:
        extra_atom = (
            "identifier:extra",
            "==",
            f"string:{_canonical_distribution(extra)}",
        )
        marker_dnf = frozenset(term.union((extra_atom,)) for term in marker_dnf)
    canonical_dnf = tuple(sorted(tuple(sorted(term)) for term in marker_dnf))
    return name, extras, constraint, canonical_dnf


def _expected_requirements(
    contract: dict[str, Any], metadata_name: str
) -> tuple[Counter[tuple[object, ...]], list[str]]:
    errors: list[str] = []
    expected: Counter[tuple[object, ...]] = Counter()
    rename_to = (
        metadata_name
        if _canonical_distribution(metadata_name)
        != _canonical_distribution(contract["name"])
        else None
    )
    declarations = [(requirement, None) for requirement in contract["dependencies"]]
    declarations.extend(
        (requirement, extra)
        for extra, requirements in contract["optional_dependencies"].items()
        for requirement in requirements
    )
    for requirement, extra in declarations:
        try:
            expected[
                _normalize_requirement(
                    requirement,
                    extra=extra,
                    rename_from=contract["name"] if rename_to else None,
                    rename_to=rename_to,
                )
            ] += 1
        except ValueError as error:
            errors.append(f"pyproject.toml has an unsupported Requires-Dist: {error}")
    return expected, errors


def _actual_requirements(
    message: object,
) -> tuple[Counter[tuple[object, ...]], list[str]]:
    actual: Counter[tuple[object, ...]] = Counter()
    errors: list[str] = []
    for requirement in message.get_all("Requires-Dist", []):  # type: ignore[attr-defined]
        try:
            actual[_normalize_requirement(str(requirement))] += 1
        except ValueError as error:
            errors.append(f"METADATA has an unsupported Requires-Dist: {error}")
    return actual, errors


def _parse_entry_points(contents: bytes) -> dict[str, dict[str, str]]:
    parser = configparser.ConfigParser(
        interpolation=None, delimiters=("=",), strict=True
    )
    parser.optionxform = str
    parser.read_string(contents.decode("utf-8"))
    return {
        section: {key: value.strip() for key, value in parser.items(section)}
        for section in parser.sections()
    }


def _validate_sbom(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    cargo_package_name: str,
    version: str | None,
) -> list[str]:
    """Maturin writes the SBOM from Cargo metadata, so its component carries the
    Cargo (SemVer) version, not the wheel's PEP 440 version."""
    contents = _read_bounded(archive, info, _SBOM_LIMIT)
    if contents is None:
        return [f"SBOM exceeds its size limit: {info.filename}"]
    try:
        sbom = json.loads(contents)
        metadata = sbom["metadata"]
        component = metadata["component"]
        valid = (
            sbom["bomFormat"] == "CycloneDX"
            and isinstance(sbom["specVersion"], str)
            and re.fullmatch(r"1\.5", sbom["specVersion"]) is not None
            and type(sbom["version"]) is int
            and sbom["version"] == 1
            and component["name"] == cargo_package_name
            and isinstance(component["version"], str)
            and component["version"] == version
        )
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError):
        valid = False
    if not valid:
        return [f"SBOM does not describe the owned Cargo package: {info.filename}"]
    return []


def _expand_filename_tags(filename: re.Match[str]) -> set[str]:
    return {
        f"{python}-{abi}-{platform}"
        for python, abi, platform in itertools.product(
            filename.group("python").split("."),
            filename.group("abi").split("."),
            filename.group("platform").split("."),
        )
    }


def _platform_family(platform: str) -> str:
    """The native executable family a platform promises, case-insensitively.

    Platform strings are normalized by Python packaging, so `WIN_AMD64` and
    `win_amd64` are the same promise; classifying them differently both accepted
    incompatible families and rejected equivalent spellings.
    """
    lowered = platform.lower()
    if lowered.startswith("win_"):
        return "windows"
    if lowered.startswith("macosx_"):
        return "macos"
    return "unix"


def _is_windows_platform(platform: str) -> bool:
    return _platform_family(platform) == "windows"


def _is_linux_platform(platform: str) -> bool:
    """Whether a platform promises a Linux ELF.

    Case-insensitive, and the legacy aliases count: Python packaging normalizes
    platforms, so `MANYLINUX_2_28_X86_64` and `manylinux1_x86_64` are both
    installable Linux tags and must not fall through to accepting any magic.
    """
    lowered = platform.lower()
    if lowered.startswith(("manylinux_", "musllinux_", "linux_")):
        return True
    return any(lowered.startswith(f"{alias}_") for alias in _MANYLINUX_LEGACY)


def _native_command(platform: str) -> str:
    return "aiperf.exe" if _is_windows_platform(platform) else "aiperf"


def _native_magic_prefixes(platform: str) -> tuple[bytes, ...]:
    if _is_windows_platform(platform):
        return (b"MZ",)
    if platform.lower().startswith("macosx_"):
        return _MACHO_MAGIC_PREFIXES
    if _is_linux_platform(platform):
        return (b"\x7fELF",)
    return (b"\x7fELF", b"MZ", *_MACHO_MAGIC_PREFIXES)


def _glibc_requirement_floor(
    name: bytes,
) -> tuple[int, int, int] | None | object:
    """The floor one version name states, or the sentinel when it cannot be stated.

    `None` means the name is not a glibc requirement at all.
    """
    match = _GLIBC_VERSION.fullmatch(name)
    if match is not None:
        return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))
    if name in _GLIBC_ABI_FLOORS:
        return _GLIBC_ABI_FLOORS[name]
    if name.startswith(_GLIBC_ABI_PREFIX):
        # An ABI marker with no release-number floor: the loader enforces it and
        # this check cannot say which glibc satisfies it.
        return _ELF_MALFORMED
    if name.startswith(b"GLIBC_") and name not in _GLIBC_IGNORED:
        # A glibc-specific requirement this check cannot express must not be
        # dropped: the loader enforces it, so ignoring it would report a floor
        # lower than the binary actually needs.
        return _ELF_MALFORMED
    return None


def _readelf_glibc_floor(binary: Path) -> tuple[int, int, int] | None | object:
    """The highest glibc version the binary requires, as `readelf` reports it.

    `readelf` reads version information through section headers
    (`binutils/readelf.c`: `process_version_sections` iterates `section_headers`),
    while the loader follows `DT_VERNEED` through dynamic information
    (`glibc elf/dl-version.c`). For an ordinary, consistently produced build
    artifact those agree, and that is the scope here: this checks the version
    needs of a wheel built by the normal pipeline, not arbitrary ELF input, and
    it is not a reimplementation of the loader. It also reports a binary with no
    version needs as such, which is the valid absence that must not be refused.

    `None` means the binary is well formed and declares no glibc requirements.
    The malformed sentinel means `readelf` could not read it, and the caller
    fails closed on that.
    """
    try:
        result = subprocess.run(
            ["readelf", "-WV", str(binary)],
            capture_output=True,
            text=True,
            timeout=_READELF_TIMEOUT_SECONDS,
            check=False,
            # The headings and field names this parses are translated, so a
            # non-English binutils would yield no names and the fallback would
            # then refuse a legitimate binary.
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return _ELF_MALFORMED
    # A zero exit status is not proof of a successful parse: readelf reports a
    # truncated or inconsistent file on stderr and still exits 0.
    if result.returncode != 0 or any(
        phrase in result.stderr
        for phrase in (*_READELF_TRUNCATION_ERRORS, *_READELF_INCOMPLETE_WARNINGS)
    ):
        return _ELF_MALFORMED
    names = _readelf_version_needs(result.stdout)
    if not names:
        # readelf reads version information through section headers, so it can
        # report none — or a section with zero entries — while the loader still
        # enforces requirements the dynamic segment records. An empty result is
        # therefore only a valid absence when the dynamic segment agrees.
        if _readelf_declares_version_need(binary):
            return _ELF_MALFORMED
        return None
    floor: tuple[int, int, int] | None = None
    for name in names:
        stated = _glibc_requirement_floor(name.encode("ascii", "replace"))
        if stated is _ELF_MALFORMED:
            return _ELF_MALFORMED
        if stated is not None:
            floor = stated if floor is None else max(floor, stated)
    return floor


def _readelf_version_needs(output: str) -> list[str]:
    """The glibc names readelf lists as *needs*, never as definitions.

    `readelf -WV` prints both a `Version needs` and a `Version definition`
    section, and both contain `Name:` lines. A definition says what the library
    provides, so treating it as a requirement refuses a library for its own
    exports — which is how `libc.so.6` was refused for the `GLIBC_ABI_*` names
    it defines.
    """
    names: list[str] = []
    in_needs = False
    for line in output.splitlines():
        if _READELF_NEEDS_HEADING in line:
            in_needs = True
            continue
        if _READELF_DEFINITION_HEADING in line:
            in_needs = False
            continue
        if in_needs:
            names.extend(_READELF_VERSION_NAME.findall(line))
    return names


def _readelf_declares_version_need(binary: Path) -> bool:
    """Whether the dynamic segment still records a version-needs table."""
    try:
        result = subprocess.run(
            ["readelf", "-dW", str(binary)],
            capture_output=True,
            text=True,
            timeout=_READELF_TIMEOUT_SECONDS,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return result.returncode == 0 and _READELF_DYNAMIC_VERNEED in result.stdout


def _manylinux_glibc_floor(platform: str) -> tuple[int, int, int] | None:
    """The lowest glibc floor a platform string advertises.

    A platform may be compound — `manylinux_2_17_x86_64.manylinux2014_x86_64` —
    and every component is a promise that the wheel installs there, so the floor
    is the lowest of them. The legacy aliases carry their own floors. Reading
    only one component would let a compound tag skip the check entirely.
    """
    floors: list[tuple[int, int, int]] = []
    for component in platform.split("."):
        # Tag validation permits uppercase, but Python packaging normalizes
        # platforms to lowercase, so `MANYLINUX_2_39_X86_64` is still installable
        # and must still be read. Matching case-sensitively let it skip both the
        # binary-vs-tag check and the ceiling.
        component = component.lower()
        match = _MANYLINUX_GLIBC.match(component)
        if match is not None:
            floors.append((2, int(match.group(1)), 0))
            continue
        for alias, floor in _MANYLINUX_LEGACY.items():
            if component.startswith(f"{alias}_"):
                floors.append(floor)
                break
    return min(floors) if floors else None


def _platform_tag_floor_errors(
    archive: zipfile.ZipFile,
    native_info: zipfile.ZipInfo,
    platforms: list[str],
    native_command: str,
    maximum: tuple[int, int, int] | None = None,
) -> list[str]:
    """Refuse a wheel whose binary needs a newer glibc than its tags advertise.

    A wheel tagged `manylinux_2_28` that actually requires `GLIBC_2.39` installs
    nowhere the tag promises: pip rejects it as an unsupported platform, and
    unpacking it by hand fails at load with `version 'GLIBC_2.39' not found`.

    Every advertised platform is a promise that the wheel installs there, so the
    floor is the lowest of them — not whichever one happens to sort first, which
    is how `linux_x86_64.manylinux_2_17_x86_64` and
    `manylinux_2_28_x86_64.manylinux_2_5_x86_64` escaped this check.

    `maximum` is the floor the project intends to support. Without it this only
    catches a tag that *understates* its binary; it cannot catch an honest tag
    that is simply too high, which is exactly how the shipped `manylinux_2_39`
    wheels went unnoticed. It is evaluated before the binary is read, so a wheel
    whose ELF cannot be parsed still cannot escape the ceiling.
    """
    errors: list[str] = []
    floors = [floor for floor in map(_manylinux_glibc_floor, platforms) if floor]
    if not floors:
        # A Linux wheel whose tag carries no readable glibc floor cannot be
        # checked at all. Under a ceiling that is a failure rather than a pass:
        # a build that fell back to a plain `linux_<arch>` tag — which is what
        # happens if the manylinux container is not used — would otherwise sail
        # through with its binary never read.
        if maximum is not None and any(_is_linux_platform(p) for p in platforms):
            errors.append(
                f"the wheel advertises {', '.join(sorted(platforms))}, which names no "
                "glibc floor, so it cannot be checked against the supported floor "
                f"manylinux_2_{maximum[1]}; build inside the manylinux image so the "
                "tag states the floor it has"
            )
        return errors
    advertised = min(floors)
    if maximum is not None and advertised > maximum:
        errors.append(
            f"the wheel advertises glibc "
            f"{'.'.join(str(part) for part in advertised)}, above the supported "
            f"floor manylinux_2_{maximum[1]}; the floor is the glibc of the "
            "linking host, so build on one no newer than the intended floor"
        )
    contents = _read_bounded(archive, native_info, _NATIVE_BINARY_LIMIT)
    if contents is None:
        errors.append(
            f"native {native_command} exceeds the size limit for the "
            "platform-tag glibc floor check"
        )
        return errors
    # `readelf` reads a path, so the member is staged once. It reports a binary
    # with no version needs as such, which is the valid absence that must not be
    # refused; only a binary it cannot read at all fails closed.
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / native_command
        try:
            binary.write_bytes(contents)
        except OSError:
            errors.append(
                f"native {native_command} could not be staged for the "
                "platform-tag glibc floor check"
            )
            return errors
        required = _readelf_glibc_floor(binary)
    if required is _ELF_MALFORMED:
        errors.append(
            f"native {native_command} could not be read for the platform-tag "
            "glibc floor check; refusing to treat an unreadable floor as satisfied"
        )
        return errors
    if required is None:
        # A well-formed binary that declares no glibc requirements. Nothing to
        # compare, and nothing to refuse.
        return errors
    if required > advertised:
        errors.append(
            f"native {native_command} requires glibc "
            f"{'.'.join(str(part) for part in required)} but the wheel advertises "
            f"glibc {'.'.join(str(part) for part in advertised)}; the floor is "
            "the glibc of the linking host, so build on one no newer than the tag's"
        )
    return errors


def _is_executable(info: zipfile.ZipInfo) -> bool:
    return bool((info.external_attr >> 16) & stat.S_IXUSR)


def _validate_record(
    archive: zipfile.ZipFile,
    record: zipfile.ZipInfo,
    members: dict[str, zipfile.ZipInfo],
) -> list[str]:
    contents = _read_bounded(archive, record, _RECORD_LIMIT)
    if contents is None:
        return ["RECORD exceeds the metadata size limit"]
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        return ["RECORD is not valid UTF-8"]

    errors: list[str] = []
    rows: list[tuple[str, str, str]] = []
    try:
        for index, row in enumerate(csv.reader(io.StringIO(text, newline="")), start=1):
            if len(row) != 3:
                errors.append(f"RECORD row {index} must contain exactly three columns")
                continue
            rows.append((row[0], row[1], row[2]))
    except csv.Error as error:
        return [f"RECORD is malformed CSV: {error}"]

    row_counts = Counter(path for path, _, _ in rows)
    for path, count in sorted(row_counts.items()):
        if count != 1:
            errors.append(f"RECORD contains duplicate path {path}")
    if set(row_counts) != set(members):
        missing = sorted(set(members) - set(row_counts))
        unknown = sorted(set(row_counts) - set(members))
        errors.append(
            "RECORD inventory does not match archive members"
            f" (missing={missing}, unknown={unknown})"
        )

    for path, digest, size in rows:
        info = members.get(path)
        if info is None or row_counts[path] != 1:
            continue
        if path == record.filename:
            if digest or size:
                errors.append("RECORD self-row hash and size must be blank")
            continue
        digest_match = _RECORD_DIGEST.fullmatch(digest)
        if digest_match is None:
            errors.append(f"RECORD entry {path} has an invalid sha256 digest")
        try:
            declared_size = int(size)
            if str(declared_size) != size or declared_size < 0:
                raise ValueError
        except ValueError:
            errors.append(f"RECORD entry {path} has an invalid size")
            declared_size = None
        if declared_size is not None and declared_size != info.file_size:
            errors.append(f"RECORD entry {path} size does not match archive member")
        if digest_match is None:
            continue
        try:
            decoded = base64.b64decode(
                digest_match.group(1) + "=", altchars=b"-_", validate=True
            )
        except (ValueError, base64.binascii.Error):
            errors.append(f"RECORD entry {path} has an invalid sha256 digest")
            continue
        if len(decoded) != hashlib.sha256().digest_size:
            errors.append(f"RECORD entry {path} has an invalid sha256 digest")
            continue
        canonical = base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii")
        if canonical != digest_match.group(1):
            errors.append(f"RECORD entry {path} has an invalid sha256 digest")
            continue
        with archive.open(info) as member:
            actual = hashlib.file_digest(member, "sha256").digest()
        if not hmac.compare_digest(actual, decoded):
            errors.append(f"RECORD entry {path} sha256 digest does not match")
    return errors


def _validate_open_wheel(
    archive: zipfile.ZipFile,
    wheel: Path,
    contract: dict[str, Any],
    allowed_generated: frozenset[str],
    maximum_glibc: tuple[int, int, int] | None = None,
) -> list[str]:
    infos = archive.infolist()
    if len(infos) > _ARCHIVE_MEMBER_LIMIT:
        return ["archive exceeds the member-count limit"]
    if sum(info.file_size for info in infos) > _ARCHIVE_UNCOMPRESSED_LIMIT:
        return ["archive exceeds the uncompressed-size limit"]
    names = [info.filename for info in infos]
    duplicate_names = [name for name, count in Counter(names).items() if count != 1]
    if duplicate_names:
        return [
            f"archive contains duplicate member {name}"
            for name in sorted(duplicate_names)
        ]
    errors = [
        f"unsafe archive member path {name}"
        for name in names
        if not _safe_member_path(name)
    ]
    for info in infos:
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if info.is_dir():
            errors.append(f"archive directory members are forbidden: {info.filename}")
        elif file_type == stat.S_IFLNK:
            errors.append(f"archive symlink members are forbidden: {info.filename}")
        elif file_type not in {0, stat.S_IFREG}:
            errors.append(
                f"archive special-file members are forbidden: {info.filename}"
            )
    errors.extend(
        f"cache or bytecode member is forbidden: {name}"
        for name in names
        if _is_cache_or_bytecode(name)
    )
    members = dict(zip(names, infos, strict=True))

    unsupported_generated = allowed_generated - _GENERATED_MEMBERS.keys()
    errors.extend(
        f"unsupported allowed generated member: {name}"
        for name in sorted(unsupported_generated)
    )
    allowed_generated = allowed_generated.intersection(_GENERATED_MEMBERS)

    package_members = {
        name
        for name, info in members.items()
        if name.startswith("aiperf/") and not info.is_dir()
    }
    expected_package = set(contract["package_files"]).union(allowed_generated)
    if package_members != expected_package:
        errors.append("package payload does not match tracked src/aiperf inventory")
        missing = sorted(expected_package - package_members)
        extra = sorted(package_members - expected_package)
        if missing:
            errors.append(f"package payload is missing tracked files: {missing}")
        if extra:
            errors.append(f"package payload contains untracked files: {extra}")
    for name in sorted(allowed_generated.intersection(package_members)):
        contents = _read_bounded(archive, members[name], _METADATA_LIMIT)
        if contents is None or _GENERATED_MEMBERS[name].fullmatch(contents) is None:
            errors.append(f"generated member has invalid contents: {name}")

    filename = _WHEEL_FILENAME.fullmatch(wheel.name)
    if filename is None:
        errors.append("wheel filename is malformed")

    dist_info_directories = {
        name.split("/", maxsplit=1)[0]
        for name in names
        if name.split("/", maxsplit=1)[0].endswith(".dist-info")
    }
    if len(dist_info_directories) != 1:
        errors.append("wheel must contain exactly one top-level dist-info directory")
        return errors
    dist_info = next(iter(dist_info_directories))
    control_infos: dict[str, zipfile.ZipInfo] = {}
    for control in _CONTROL_NAMES:
        matches = [info for info in infos if info.filename == f"{dist_info}/{control}"]
        if len(matches) != 1:
            errors.append(f"dist-info directory must contain exactly one {control}")
        else:
            control_infos[control] = matches[0]
    for info in infos:
        parts = info.filename.split("/")
        if parts[-1] in _CONTROL_NAMES and info.filename != f"{dist_info}/{parts[-1]}":
            errors.append(f"unowned dist-info control member {info.filename}")
    if "WHEEL" not in control_infos or "METADATA" not in control_infos:
        return errors

    wheel_message, error = _message(archive, control_infos["WHEEL"])
    if error is not None:
        errors.append(error)
        return errors
    assert wheel_message is not None
    root_is_purelib = _one_header(wheel_message, "Root-Is-Purelib")
    if root_is_purelib is None or root_is_purelib.lower() != "false":
        errors.append("WHEEL Root-Is-Purelib must be false")
    tags = [str(value).strip() for value in wheel_message.get_all("Tag", [])]
    parsed_tags: list[tuple[str, str, str]] = []
    for tag in tags:
        components = tag.split("-")
        if len(components) != 3 or any(
            _TAG_COMPONENT.fullmatch(component) is None for component in components
        ):
            errors.append(f"WHEEL Tag must be uncompressed and well formed: {tag}")
            continue
        parsed_tags.append((components[0], components[1], components[2]))
    if len(tags) != len(set(tags)):
        errors.append("WHEEL contains duplicate Tag headers")
    if not parsed_tags or any(
        python != "py3" or abi != "none" or platform == "any"
        for python, abi, platform in parsed_tags
    ):
        errors.append("wheel must declare platform-specific py3-none tags")
    platforms = {platform for _, _, platform in parsed_tags}

    if filename is not None:
        filename_components = [
            filename.group(name).split(".") for name in ("python", "abi", "platform")
        ]
        if any(
            len(components) != len(set(components))
            or any(_TAG_COMPONENT.fullmatch(value) is None for value in components)
            for components in filename_components
        ):
            errors.append("wheel filename tag components are malformed or duplicate")
        expected_tags = _expand_filename_tags(filename)
        if set(tags) != expected_tags or len(tags) != len(expected_tags):
            errors.append("WHEEL Tag headers do not equal expanded filename tags")

    metadata_message, error = _message(archive, control_infos["METADATA"])
    if error is not None:
        errors.append(error)
        return errors
    assert metadata_message is not None
    metadata_name = _one_header(metadata_message, "Name")
    metadata_version = _one_header(metadata_message, "Version")
    requires_python = _one_header(metadata_message, "Requires-Python")
    accepted_names = {
        _canonical_distribution(contract["name"]),
        _canonical_distribution(f"{contract['name']}-nightly"),
    }
    if (
        metadata_name is None
        or _canonical_distribution(metadata_name) not in accepted_names
    ):
        errors.append("METADATA Name is not the expected release distribution")
    if metadata_version is None or metadata_version != contract["version"]:
        errors.append("METADATA Version does not match pyproject.toml")
    if requires_python is None or re.sub(r"\s+", "", requires_python) != re.sub(
        r"\s+", "", contract["requires_python"]
    ):
        errors.append("METADATA Requires-Python does not match pyproject.toml")
    license_expression = _one_header(metadata_message, "License-Expression")
    if license_expression != contract["license_expression"]:
        errors.append("METADATA License-Expression does not match pyproject.toml")
    metadata_license_files = Counter(
        str(value).strip() for value in metadata_message.get_all("License-File", [])
    )
    if metadata_license_files != Counter(contract["license_files"].keys()):
        errors.append("METADATA License-File headers do not match pyproject.toml")

    nightly_name = _canonical_distribution(f"{contract['name']}-nightly")
    is_nightly = (
        metadata_name is not None
        and _canonical_distribution(metadata_name) == nightly_name
    )
    for name, source in sorted(contract["package_files"].items()):
        info = members.get(name)
        if info is None:
            continue
        contents = _read_bounded(archive, info, _SOURCE_BLOB_LIMIT)
        if contents is None:
            errors.append(f"package member exceeds source size limit: {name}")
            continue
        expected = source["contents"]
        if is_nightly and name.endswith(".py"):
            expected, _ = patch_source_version_bytes(
                expected, contract["name"], metadata_name
            )
        if not hmac.compare_digest(contents, expected):
            errors.append(
                f"package member does not match authoritative Git blob: {name}"
            )

    if metadata_name is not None:
        expected_requirements, requirement_errors = _expected_requirements(
            contract, metadata_name
        )
        actual_requirements, actual_errors = _actual_requirements(metadata_message)
        errors.extend(requirement_errors)
        errors.extend(actual_errors)
        if actual_requirements != expected_requirements:
            errors.append("METADATA Requires-Dist does not match pyproject.toml")
        expected_extras = Counter(
            _canonical_distribution(value)
            for value in contract["optional_dependencies"]
        )
        actual_extras = Counter(
            _canonical_distribution(str(value).strip())
            for value in metadata_message.get_all("Provides-Extra", [])
        )
        if actual_extras != expected_extras:
            errors.append("METADATA Provides-Extra does not match pyproject.toml")

    entry_point_path = f"{dist_info}/entry_points.txt"
    entry_point_infos = [
        info for info in infos if info.filename.endswith("/entry_points.txt")
    ]
    expected_entry_points = contract["entry_points"]
    if not expected_entry_points and not entry_point_infos:
        pass
    elif len(entry_point_infos) != 1 or entry_point_path not in members:
        errors.append("dist-info entry_points.txt does not match pyproject.toml")
    else:
        contents = _read_bounded(archive, members[entry_point_path], _METADATA_LIMIT)
        try:
            actual_entry_points = (
                _parse_entry_points(contents) if contents is not None else None
            )
        except (UnicodeError, configparser.Error):
            actual_entry_points = None
        if actual_entry_points != expected_entry_points:
            errors.append("dist-info entry_points.txt does not match pyproject.toml")

    if filename is not None:
        filename_distribution = filename.group("distribution")
        filename_version = filename.group("version")
        if metadata_name is not None and filename_distribution != _wheel_distribution(
            metadata_name
        ):
            errors.append("wheel filename distribution does not match METADATA Name")
        if filename_version != contract["version"] or (
            metadata_version is not None and filename_version != metadata_version
        ):
            errors.append("wheel filename version does not match release metadata")
        expected_dist_info = f"{filename_distribution}-{filename_version}.dist-info"
        if dist_info != expected_dist_info:
            errors.append("dist-info directory does not match wheel filename identity")
        owned_data = f"{filename_distribution}-{filename_version}.data"
        for directory in {
            name.split("/", maxsplit=1)[0]
            for name in names
            if name.split("/", maxsplit=1)[0].endswith(".data")
        }:
            if directory != owned_data:
                errors.append(f"unowned data directory {directory}")

    owned_script: str | None = None
    if platforms and filename is not None:
        platform_families = {_platform_family(value) for value in platforms}
        if len(platform_families) != 1:
            errors.append(
                "wheel platform tags span incompatible native executable families"
            )
        platform = sorted(platforms)[0]
        scripts_directory = (
            f"{filename.group('distribution')}-{filename.group('version')}.data/scripts"
        )
        native_command = _native_command(platform)
        owned_script = f"{scripts_directory}/{native_command}"
        commands: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
        for info in infos:
            name = info.filename.rsplit("/", maxsplit=1)[-1]
            if name in _OBSOLETE_LAUNCHERS and ".data/scripts/" in info.filename:
                errors.append(
                    f"obsolete private launcher {name} is present in wheel scripts"
                )
            if name not in _NATIVE_COMMANDS:
                continue
            if name != native_command:
                if ".data/scripts/" in info.filename:
                    errors.append(
                        f"unexpected native command {name} for platform {platform}"
                    )
            elif info.filename == f"{scripts_directory}/{name}":
                commands[name].append(info)
            elif ".data/scripts/" in info.filename:
                errors.append(f"required command {name} is outside {scripts_directory}")
        native = commands[native_command]
        if len(native) > 1:
            errors.append(f"duplicate required command {native_command}")
        elif not native:
            errors.append(f"missing native {native_command} executable")
        else:
            native_info = native[0]
            magic = _read_prefix(archive, native_info, 4)
            if not _is_windows_platform(platform) and not _is_executable(native_info):
                errors.append(f"native {native_command} executable is not executable")
            elif not magic.startswith(_native_magic_prefixes(platform)):
                errors.append(f"{native_command} is not a native executable")
            else:
                errors.extend(
                    _platform_tag_floor_errors(
                        archive,
                        native_info,
                        sorted(platforms),
                        native_command,
                        maximum_glibc,
                    )
                )

    owned_members = set(contract["package_files"]).union(allowed_generated)
    owned_members.update(f"{dist_info}/{control}" for control in _CONTROL_NAMES)
    if expected_entry_points:
        owned_members.add(entry_point_path)
    for license_path, tracked_license in contract["license_files"].items():
        member = f"{dist_info}/licenses/{license_path}"
        owned_members.add(member)
        info = members.get(member)
        if info is None:
            continue
        contents = _read_bounded(archive, info, _SOURCE_BLOB_LIMIT)
        if contents is None or not hmac.compare_digest(
            contents, tracked_license["contents"]
        ):
            errors.append(
                f"license member does not match authoritative Git blob: {member}"
            )
    cargo_package_name = contract["cargo_package_name"]
    sbom_path = f"{dist_info}/sboms/{cargo_package_name}.cyclonedx.json"
    owned_members.add(sbom_path)
    if sbom_path in members:
        errors.extend(
            _validate_sbom(
                archive,
                members[sbom_path],
                cargo_package_name,
                contract["cargo_version"],
            )
        )
    if owned_script is not None:
        owned_members.add(owned_script)

    for name in sorted(set(members) - owned_members):
        errors.append(f"archive contains unowned member: {name}")
    for name in sorted(owned_members - set(members)):
        errors.append(f"archive is missing owned member: {name}")

    for module in _PRIVATE_MODULES:
        if module not in members:
            errors.append(f"missing private Python module {module}")
    if "RECORD" in control_infos:
        errors.extend(_validate_record(archive, control_infos["RECORD"], members))
    return errors


def validate_wheel(
    wheel: Path,
    project_root: Path | None = None,
    allowed_generated: frozenset[str] = frozenset(),
    maximum_glibc: tuple[int, int, int] | None = None,
) -> list[str]:
    """Return contract violations found in one built AIPerf wheel."""
    root = project_root or Path(__file__).resolve().parents[1]
    contract, errors = _project_contract(root)
    if contract is None or errors:
        return errors
    try:
        with zipfile.ZipFile(wheel) as archive:
            return _validate_open_wheel(
                archive, wheel, contract, allowed_generated, maximum_glibc
            )
    except (OSError, zipfile.BadZipFile) as error:
        return [f"could not read wheel archive: {error}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Checkout whose pyproject.toml and tracked src/aiperf inventory are authoritative.",
    )
    parser.add_argument(
        "--allow-generated",
        action="append",
        choices=sorted(_GENERATED_MEMBERS),
        default=[],
        help="Permit one known, schema-validated generated package member.",
    )
    parser.add_argument(
        "--max-glibc",
        metavar="MAJOR.MINOR",
        default=None,
        help=(
            "Fail when the wheel's platform tag advertises a glibc newer than "
            "this. The tag is honest in that case but still excludes every "
            "older base, which is the failure this guards."
        ),
    )
    arguments = parser.parse_args()
    maximum_glibc: tuple[int, int, int] | None = None
    if arguments.max_glibc is not None:
        parts = arguments.max_glibc.split(".")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            parser.error("--max-glibc must be MAJOR.MINOR, for example 2.28")
        maximum_glibc = (int(parts[0]), int(parts[1]), 0)
    errors = validate_wheel(
        arguments.wheel,
        arguments.project_root,
        frozenset(arguments.allow_generated),
        maximum_glibc,
    )
    if not errors:
        return 0
    for error in errors:
        print(f"{arguments.wheel}: {error}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
