# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the Maturin wheel artifact contract."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import os
import re
import shlex
import stat
import struct
import subprocess
import tomllib
import warnings
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import orjson
import pytest
import yaml

from tools.repo_layout import NATIVE_DIR, NATIVE_ROOT, REPO_ROOT, to_repo_path

# The native tree (pyproject, Cargo, Dockerfile, tools) and the repository root
# (.github, .gitattributes, CONTRIBUTING.md) are distinct directories.
_REPO_ROOT = REPO_ROOT
_NATIVE_ROOT = NATIVE_ROOT
_VERSION = "7.8.9"
_REQUIRES_PYTHON = ">=3.11,<3.14"
_DIST_INFO = f"aiperf-{_VERSION}.dist-info"
_SCRIPT_DIRECTORY = f"aiperf-{_VERSION}.data/scripts"
_PLATFORM_TAG = "py3-none-manylinux_2_34_x86_64"
_SOURCE_FILES = {
    "aiperf/__init__.py": (
        b'from importlib.metadata import version\n__version__ = version("aiperf")\n'
    ),
    "aiperf/planner_shim.py": b"# planner module\n",
    "aiperf/plot/plugins.yaml": b"plugins: []\n",
    "aiperf/assets/schema.json": b"{}\n",
    "aiperf/assets/binary-sentinel.bin": b"\x00binary\r\nasset\xff",
}
_METADATA_REQUIRES_DIST = (
    "demo-dep>=1 ; platform_machine != 'ARM64' or platform_system != 'Windows'",
    "plain-pkg~=2.0",
    "extra-dep>=3 ; extra == 'feature'",
    "marked>=1 ; extra == 'feature' and python_version >= '3.11'",
)
_ENTRY_POINTS = b"[aiperf.plugins]\naiperf=aiperf.plot:plugins.yaml\n"
_LICENSE_FILES = {
    "LICENSE": b"Synthetic Apache-2.0 license\n",
    "ATTRIBUTIONS.md": b"Synthetic attributions\n",
}


def _sbom(
    *, spec_version: object = "1.5", component_version: object = _VERSION
) -> bytes:
    return orjson.dumps(
        {
            "bomFormat": "CycloneDX",
            "specVersion": spec_version,
            "version": 1,
            "metadata": {
                "component": {
                    "type": "application",
                    "name": "aiperf-cli",
                    "version": component_version,
                }
            },
            "components": [],
            "dependencies": [],
        }
    )


_SBOM = _sbom()

WheelMember = tuple[str, bytes, int]
RecordRow = tuple[str, str, str]


@dataclass(frozen=True)
class SyntheticProject:
    """A minimal tracked mixed-language project used by release-gate fixtures."""

    root: Path


def _load_validator(*, real_reader: bool = False):
    """The validator, with the floor reader stubbed unless a test asks for it.

    The packaging-contract tests build synthetic manylinux wheels on every host,
    including Windows and macOS runners where `readelf` does not exist. They are
    about the wheel contract, not about reading ELF, so the reader is stubbed to
    the valid absence. The tests that do exercise the reader pass
    `real_reader=True` and skip when the host has no suitable binary.
    """
    spec = importlib.util.spec_from_file_location(
        "check_maturin_wheel", _NATIVE_ROOT / "tools" / "check_maturin_wheel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not real_reader:
        module._readelf_glibc_floor = lambda binary: None
    return module


@pytest.fixture
def project(tmp_path: Path) -> SyntheticProject:
    """Create a self-contained Git inventory and independently authored metadata.

    The project is the native subdirectory of its repository, as the real
    checkout's ``rust/`` tree is, so Git paths are read from a subdirectory.
    """
    root = tmp_path / "project" / NATIVE_DIR
    for relative, contents in _SOURCE_FILES.items():
        path = root / "src" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    for relative, contents in _LICENSE_FILES.items():
        (root / relative).write_bytes(contents)
    manifest = root / "crates/aiperf/Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[package]\nname = "aiperf-cli"\nversion = "7.8.9"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        """\
[project]
name = "aiperf"
version = "7.8.9"
requires-python = ">=3.11,<3.14"
license = "Apache-2.0"
license-files = ["LICENSE", "ATTRIBUTIONS.md"]
dependencies = [
  "demo_dep>=1; platform_system != 'Windows' or platform_machine != 'ARM64'",
  "plain-pkg~=2.0",
]

[project.optional-dependencies]
feature = [
  "extra_dep>=3",
  "marked>=1; python_version >= '3.11'",
]

[project.entry-points."aiperf.plugins"]
aiperf = "aiperf.plot:plugins.yaml"

[tool.maturin]
manifest-path = "crates/aiperf/Cargo.toml"
targets = [{ name = "aiperf", kind = "bin" }]
""",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(root.parent)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "add",
            "pyproject.toml",
            "src/aiperf",
            "crates/aiperf/Cargo.toml",
            "LICENSE",
            "ATTRIBUTIONS.md",
        ],
        check=True,
    )
    return SyntheticProject(root)


def _elf_without_version_needs() -> bytes:
    """A minimal ELF64 readelf reads, declaring no version requirements.

    The contract tests need a native member the floor gate accepts. This one has
    a dynamic segment with `DT_NEEDED` and no `DT_VERNEED`, which is the valid
    absence the gate must not refuse.
    """
    library = b"libc.so.6"
    string_table = b"\0" + library + b"\0"
    header_size, phdr_size, phnum = 64, 56, 2
    string_table_offset = header_size + phdr_size * phnum
    dynamic_offset = string_table_offset + len(string_table)
    entries = ((1, 1), (0, 0))
    total = dynamic_offset + 16 * len(entries)
    elf = bytearray(total)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        elf,
        0,
        b"\x7fELF\x02\x01\x01" + b"\0" * 9,
        1,
        62,
        1,
        0,
        header_size,
        0,
        0,
        header_size,
        phdr_size,
        phnum,
        0,
        0,
        0,
    )
    struct.pack_into("<IIQQQQQQ", elf, header_size, 1, 5, 0, 0, 0, total, total, 0x1000)
    struct.pack_into(
        "<IIQQQQQQ",
        elf,
        header_size + phdr_size,
        2,
        6,
        dynamic_offset,
        dynamic_offset,
        dynamic_offset,
        16 * len(entries),
        16 * len(entries),
        8,
    )
    elf[string_table_offset : string_table_offset + len(string_table)] = string_table
    for index, entry in enumerate(entries):
        struct.pack_into("<qQ", elf, dynamic_offset + 16 * index, *entry)
    return bytes(elf)


def _native_script(
    name: str = "aiperf", contents: bytes | None = None, mode: int = 0o755
) -> tuple[str, bytes, int]:
    if contents is None:
        contents = _elf_without_version_needs()
    return name, contents, mode


def _record_hash(contents: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(contents).digest()).rstrip(b"=")
    return f"sha256={digest.decode('ascii')}"


def _record_contents(
    members: Iterable[WheelMember],
    record_path: str,
    transform: Callable[[list[RecordRow]], list[RecordRow]] | None,
) -> bytes:
    rows = [
        (name, _record_hash(contents), str(len(contents)))
        for name, contents, _ in members
    ]
    rows.append((record_path, "", ""))
    if transform is not None:
        rows = transform(rows)
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue().encode()


def _write_wheel(
    project: SyntheticProject,
    scripts: Iterable[tuple[str, bytes, int]] = (_native_script(),),
    *,
    tag: str = _PLATFORM_TAG,
    wheel_tags: Iterable[str] | None = None,
    omit_package: Iterable[str] = (),
    extra_package: Iterable[WheelMember] = (),
    package_overrides: Mapping[str, bytes] | None = None,
    script_directory: str = _SCRIPT_DIRECTORY,
    metadata_name: str = "aiperf",
    metadata_version: str = _VERSION,
    requires_python: str = _REQUIRES_PYTHON,
    requires_dist: Iterable[str] = _METADATA_REQUIRES_DIST,
    provides_extra: Iterable[str] = ("feature",),
    entry_points: bytes | None = _ENTRY_POINTS,
    omit_owned_metadata: Iterable[str] = (),
    owned_metadata_overrides: Mapping[str, bytes] | None = None,
    root_is_purelib: str = "false",
    filename_distribution: str = "aiperf",
    filename_version: str = _VERSION,
    dist_info: str = _DIST_INFO,
    omit_controls: Iterable[str] = (),
    extra_members: Iterable[WheelMember] = (),
    duplicate_members: Iterable[WheelMember] = (),
    member_attributes: Mapping[str, int] | None = None,
    record_transform: Callable[[list[RecordRow]], list[RecordRow]] | None = None,
    license_files: Mapping[str, bytes] = _LICENSE_FILES,
) -> Path:
    wheel = project.root / f"{filename_distribution}-{filename_version}-{tag}.whl"
    wheel_metadata = (
        "Wheel-Version: 1.0\n"
        "Generator: maturin (1.15.0)\n"
        f"Root-Is-Purelib: {root_is_purelib}\n"
        + "".join(f"Tag: {value}\n" for value in (wheel_tags or (tag,)))
    ).encode()
    metadata = (
        "Metadata-Version: 2.4\n"
        f"Name: {metadata_name}\n"
        f"Version: {metadata_version}\n"
        f"Requires-Python: {requires_python}\n"
        "Summary: Synthetic release-gate fixture\n"
        + "".join(f"License-File: {name}\n" for name in license_files)
        + "License-Expression: Apache-2.0\n"
        + "".join(f"Requires-Dist: {value}\n" for value in requires_dist)
        + "".join(f"Provides-Extra: {value}\n" for value in provides_extra)
    ).encode()
    controls = {"WHEEL": wheel_metadata, "METADATA": metadata}
    members: list[WheelMember] = [
        (f"{dist_info}/{name}", contents, 0o644)
        for name, contents in controls.items()
        if name not in omit_controls
    ]
    for name, contents, mode in scripts:
        members.append((f"{script_directory}/{name}", contents, mode))
    omitted = set(omit_package)
    overrides = package_overrides or {}
    members.extend(
        (name, overrides.get(name, contents), 0o644)
        for name, contents in _SOURCE_FILES.items()
        if name not in omitted
    )
    members.extend(extra_package)
    if entry_points is not None:
        members.append((f"{dist_info}/entry_points.txt", entry_points, 0o644))
    owned_metadata = {
        **{
            f"{dist_info}/licenses/{name}": contents
            for name, contents in license_files.items()
        },
        f"{dist_info}/sboms/aiperf-cli.cyclonedx.json": _SBOM,
    }
    owned_metadata.update(owned_metadata_overrides or {})
    omitted_owned = set(omit_owned_metadata)
    members.extend(
        (name, contents, 0o644)
        for name, contents in owned_metadata.items()
        if name not in omitted_owned
    )
    members.extend(extra_members)

    record_path = f"{dist_info}/RECORD"
    if "RECORD" not in omit_controls:
        members.append(
            (
                record_path,
                _record_contents(members, record_path, record_transform),
                0o644,
            )
        )

    with zipfile.ZipFile(wheel, "w") as archive:
        attributes = member_attributes or {}
        for name, contents, mode in [*members, *duplicate_members]:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = attributes.get(name, (stat.S_IFREG | mode) << 16)
            archive.writestr(info, contents)
    return wheel


def _errors(
    project: SyntheticProject,
    wheel: Path,
    allowed_generated: frozenset[str] = frozenset(),
) -> list[str]:
    return _load_validator().validate_wheel(wheel, project.root, allowed_generated)


def test_validator_accepts_release_wheel_with_complete_project_contract(
    project: SyntheticProject,
):
    assert _errors(project, _write_wheel(project)) == []


def test_validator_accepts_nightly_distribution_identity(project: SyntheticProject):
    wheel = _write_wheel(
        project,
        metadata_name="aiperf-nightly",
        filename_distribution="aiperf_nightly",
        dist_info=f"aiperf_nightly-{_VERSION}.dist-info",
        script_directory=f"aiperf_nightly-{_VERSION}.data/scripts",
        package_overrides={
            "aiperf/__init__.py": (
                b"from importlib.metadata import version\n"
                b'__version__ = version("aiperf-nightly")\n'
            )
        },
    )
    assert _errors(project, wheel) == []


@pytest.mark.parametrize(
    ("member", "mutated"),
    (
        (
            "aiperf/__init__.py",
            b"from importlib.metadata import version\n__version__ = 'forged'\n",
        ),
        ("aiperf/planner_shim.py", b"# forged planner module\n"),
        ("aiperf/assets/schema.json", b'{"forged": true}\n'),
    ),
)
def test_validator_rejects_tracked_package_bytes_that_differ_from_git_blob(
    project: SyntheticProject, member: str, mutated: bytes
):
    wheel = _write_wheel(project, package_overrides={member: mutated})

    errors = _errors(project, wheel)

    assert f"package member does not match authoritative Git blob: {member}" in errors


def test_validator_rejects_extra_nightly_source_change(project: SyntheticProject):
    wheel = _write_wheel(
        project,
        metadata_name="aiperf-nightly",
        filename_distribution="aiperf_nightly",
        dist_info=f"aiperf_nightly-{_VERSION}.dist-info",
        script_directory=f"aiperf_nightly-{_VERSION}.data/scripts",
        package_overrides={
            "aiperf/__init__.py": (
                b"from importlib.metadata import version\n"
                b'__version__ = version("aiperf-nightly")\n'
            ),
            "aiperf/planner_shim.py": b"# forged planner module\n",
        },
    )

    errors = _errors(project, wheel)

    assert (
        "package member does not match authoritative Git blob: aiperf/planner_shim.py"
    ) in errors


def test_validator_uses_git_blob_not_modified_worktree(project: SyntheticProject):
    (project.root / "src/aiperf/planner_shim.py").write_bytes(
        b"# mutable working-tree contents\n"
    )

    assert _errors(project, _write_wheel(project)) == []


def test_release_payload_checkout_is_blob_exact_with_autocrlf(
    project: SyntheticProject, tmp_path: Path
):
    repository = project.root.parent
    attributes = (_REPO_ROOT / ".gitattributes").read_bytes()
    (repository / ".gitattributes").write_bytes(attributes)
    subprocess.run(
        ["git", "-C", str(project.root), "config", "user.name", "AIPerf Test"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(project.root),
            "config",
            "user.email",
            "aiperf-test@example.invalid",
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(project.root), "config", "commit.gpgsign", "false"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repository), "add", ".gitattributes"], check=True)
    subprocess.run(
        ["git", "-C", str(project.root), "commit", "-qm", "fixture"],
        check=True,
    )

    checkout = tmp_path / "autocrlf-checkout"
    subprocess.run(
        ["git", "clone", "-q", "--no-checkout", str(repository), str(checkout)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "core.autocrlf", "true"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "reset", "--hard", "-q", "HEAD"],
        check=True,
    )

    compared_paths = [
        *(to_repo_path(f"src/{name}") for name in _SOURCE_FILES),
        *(to_repo_path(name) for name in _LICENSE_FILES),
    ]
    mismatches: list[str] = []
    for relative in compared_paths:
        object_id = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", f"HEAD:{relative}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        blob = subprocess.run(
            ["git", "-C", str(checkout), "cat-file", "blob", object_id],
            check=True,
            capture_output=True,
        ).stdout
        if (checkout / relative).read_bytes() != blob:
            mismatches.append(relative)

    checkout_project = SyntheticProject(checkout / NATIVE_DIR)
    package_overrides = {
        name: (checkout_project.root / "src" / name).read_bytes()
        for name in _SOURCE_FILES
    }
    license_overrides = {
        f"{_DIST_INFO}/licenses/{name}": (checkout_project.root / name).read_bytes()
        for name in _LICENSE_FILES
    }
    wheel = _write_wheel(
        checkout_project,
        package_overrides=package_overrides,
        owned_metadata_overrides=license_overrides,
    )

    assert mismatches == []
    assert _errors(checkout_project, wheel) == []


def test_validator_rejects_tracked_git_blob_over_bound(
    project: SyntheticProject, monkeypatch: pytest.MonkeyPatch
):
    validator = _load_validator()
    monkeypatch.setattr(validator, "_SOURCE_BLOB_LIMIT", 8, raising=False)

    errors = validator.validate_wheel(_write_wheel(project), project.root)

    assert "tracked Git blob exceeds source size limit" in "\n".join(errors)


def test_validator_accepts_windows_native_command_and_modules(
    project: SyntheticProject,
):
    wheel = _write_wheel(
        project,
        (_native_script("aiperf.exe", b"MZ-native-aiperf", 0o644),),
        tag="py3-none-win_amd64",
    )
    assert _errors(project, wheel) == []


def test_validator_expands_compressed_filename_tags(project: SyntheticProject):
    tag = "py3-none-manylinux_2_34_x86_64.manylinux2014_x86_64"
    tags = (
        "py3-none-manylinux_2_34_x86_64",
        "py3-none-manylinux2014_x86_64",
    )
    assert _errors(project, _write_wheel(project, tag=tag, wheel_tags=tags)) == []


@pytest.mark.parametrize(
    ("wheel_tags", "expected_error"),
    [
        (
            ("py3-none-manylinux_2_34_x86_64.manylinux2014_x86_64",),
            "WHEEL Tag must be uncompressed",
        ),
        (("py3-none-manylinux_2_34_x86_64",), "expanded filename tags"),
        (
            (
                "py3-none-manylinux_2_34_x86_64",
                "py3-none-manylinux2014_x86_64",
                "py3-none-manylinux_2_35_x86_64",
            ),
            "expanded filename tags",
        ),
    ],
)
def test_validator_rejects_invalid_compressed_tag_headers(
    project: SyntheticProject,
    wheel_tags: tuple[str, ...],
    expected_error: str,
):
    tag = "py3-none-manylinux_2_34_x86_64.manylinux2014_x86_64"
    assert expected_error in "\n".join(
        _errors(project, _write_wheel(project, tag=tag, wheel_tags=wheel_tags))
    )


def test_validator_uses_cartesian_filename_tag_expansion(project: SyntheticProject):
    tag = "py3.py4-none.abi-manylinux_2_34_x86_64.manylinux2014_x86_64"
    incomplete_zip_style_tags = (
        "py3-none-manylinux_2_34_x86_64",
        "py4-abi-manylinux2014_x86_64",
    )
    errors = _errors(
        project,
        _write_wheel(project, tag=tag, wheel_tags=incomplete_zip_style_tags),
    )
    assert "expanded filename tags" in "\n".join(errors)


def test_validator_rejects_duplicate_filename_tag_alternatives(
    project: SyntheticProject,
):
    tag = "py3-none-manylinux_2_34_x86_64.manylinux_2_34_x86_64"
    errors = _errors(
        project,
        _write_wheel(
            project,
            tag=tag,
            wheel_tags=("py3-none-manylinux_2_34_x86_64",),
        ),
    )
    assert "wheel filename tag components are malformed or duplicate" in errors


def test_validator_rejects_duplicate_wheel_tag_headers(project: SyntheticProject):
    errors = _errors(
        project,
        _write_wheel(project, wheel_tags=(_PLATFORM_TAG, _PLATFORM_TAG)),
    )
    assert "WHEEL contains duplicate Tag headers" in errors


@pytest.mark.parametrize(
    ("tag", "scripts", "expected_error"),
    [
        ("py3-none-win_amd64", (_native_script(),), "missing native aiperf.exe"),
        (
            "py3-none-macosx_11_0_arm64",
            (_native_script("aiperf.exe", b"MZ-native-aiperf"),),
            "missing native aiperf executable",
        ),
        (
            _PLATFORM_TAG,
            (_native_script(contents=b"MZ-native-aiperf"),),
            "not a native",
        ),
        (
            "py3-none-win_arm64",
            (_native_script("aiperf.exe", b"not-native", 0o644),),
            "not a native",
        ),
        (_PLATFORM_TAG, (_native_script(mode=0o644),), "not executable"),
    ],
)
def test_validator_rejects_platform_incompatible_native_command(
    project: SyntheticProject,
    tag: str,
    scripts: tuple[tuple[str, bytes, int], ...],
    expected_error: str,
):
    assert expected_error in "\n".join(
        _errors(project, _write_wheel(project, scripts, tag=tag))
    )


@pytest.mark.parametrize(
    "missing",
    ("aiperf/__init__.py", "aiperf/planner_shim.py", "aiperf/assets/schema.json"),
)
def test_validator_rejects_missing_tracked_package_file(
    project: SyntheticProject, missing: str
):
    errors = _errors(project, _write_wheel(project, omit_package=(missing,)))
    assert "package payload does not match tracked src/aiperf inventory" in errors
    assert missing in "\n".join(errors)


def test_validator_rejects_untracked_package_payload(project: SyntheticProject):
    wheel = _write_wheel(
        project,
        extra_package=(("aiperf/untracked-host-state.txt", b"host state\n", 0o644),),
    )
    errors = _errors(project, wheel)
    assert "package payload does not match tracked src/aiperf inventory" in errors
    assert "aiperf/untracked-host-state.txt" in "\n".join(errors)


@pytest.mark.parametrize(
    "member",
    (
        f"{_SCRIPT_DIRECTORY}/unexpected-helper",
        "unexpected_startup.pth",
        "foreign_package/__init__.py",
        f"{_DIST_INFO}/unexpected.json",
        f"aiperf-{_VERSION}.data/purelib/injected.py",
        f"foreign-{_VERSION}.data/scripts/foreign-helper",
    ),
)
def test_validator_rejects_unowned_archive_member(
    project: SyntheticProject, member: str
):
    wheel = _write_wheel(
        project,
        extra_members=((member, b"\x7fELF-forged archive member", 0o755),),
    )

    errors = _errors(project, wheel)

    assert f"archive contains unowned member: {member}" in errors


@pytest.mark.parametrize(
    "member",
    (
        f"{_DIST_INFO}/licenses/LICENSE",
        f"{_DIST_INFO}/licenses/ATTRIBUTIONS.md",
        f"{_DIST_INFO}/sboms/aiperf-cli.cyclonedx.json",
    ),
)
def test_validator_rejects_missing_owned_metadata(
    project: SyntheticProject, member: str
):
    wheel = _write_wheel(project, omit_owned_metadata=(member,))

    errors = _errors(project, wheel)

    assert f"archive is missing owned member: {member}" in errors


def test_validator_rejects_license_that_differs_from_git_blob(
    project: SyntheticProject,
):
    member = f"{_DIST_INFO}/licenses/LICENSE"
    wheel = _write_wheel(
        project,
        owned_metadata_overrides={member: b"forged license\n"},
    )

    errors = _errors(project, wheel)

    assert f"license member does not match authoritative Git blob: {member}" in errors


_NOTICE_FILES = {
    "tools/notices/alpha-1.0.0/LICENSE": b"alpha license\n",
    "tools/notices/beta-2.0.0/NOTICE": b"beta notice\n",
}


def _declare_license_glob(project: SyntheticProject) -> dict[str, bytes]:
    """Declare a PEP 639 glob over tracked notices, as the real pyproject does."""
    for relative, contents in _NOTICE_FILES.items():
        path = project.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    pyproject = project.root / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            'license-files = ["LICENSE", "ATTRIBUTIONS.md"]',
            'license-files = ["LICENSE", "ATTRIBUTIONS.md", "tools/notices/*/*"]',
        ),
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "-C", str(project.root), "add", "pyproject.toml", "tools/notices"],
        check=True,
    )
    return {**_LICENSE_FILES, **dict(sorted(_NOTICE_FILES.items()))}


def test_validator_expands_declared_license_glob_to_tracked_files(
    project: SyntheticProject,
):
    license_files = _declare_license_glob(project)
    # An untracked file under the glob must not widen the declared set.
    untracked = project.root / "tools/notices/gamma-3.0.0/LICENSE"
    untracked.parent.mkdir(parents=True)
    untracked.write_bytes(b"untracked\n")

    errors = _errors(project, _write_wheel(project, license_files=license_files))

    assert errors == []


def test_validator_requires_every_glob_matched_license_in_the_wheel(
    project: SyntheticProject,
):
    license_files = _declare_license_glob(project)
    member = f"{_DIST_INFO}/licenses/tools/notices/beta-2.0.0/NOTICE"

    errors = _errors(
        project,
        _write_wheel(
            project, license_files=license_files, omit_owned_metadata=(member,)
        ),
    )

    assert f"archive is missing owned member: {member}" in errors


def test_validator_rejects_glob_matched_license_that_differs_from_git_blob(
    project: SyntheticProject,
):
    license_files = _declare_license_glob(project)
    member = f"{_DIST_INFO}/licenses/tools/notices/alpha-1.0.0/LICENSE"

    errors = _errors(
        project,
        _write_wheel(
            project,
            license_files=license_files,
            owned_metadata_overrides={member: b"forged\n"},
        ),
    )

    assert f"license member does not match authoritative Git blob: {member}" in errors


def test_validator_rejects_license_glob_matching_a_tracked_symlink(
    project: SyntheticProject,
):
    license_files = _declare_license_glob(project)
    link = project.root / "tools/notices/link-0.1.0/LICENSE"
    link.parent.mkdir(parents=True)
    link.symlink_to(project.root / "LICENSE")
    subprocess.run(["git", "-C", str(project.root), "add", str(link)], check=True)

    errors = _errors(project, _write_wheel(project, license_files=license_files))

    assert any(
        "matches a non-regular or conflicted tracked path: "
        "tools/notices/link-0.1.0/LICENSE" in error
        for error in errors
    ), errors


def test_validator_rejects_license_glob_that_matches_nothing(
    project: SyntheticProject,
):
    pyproject = project.root / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            'license-files = ["LICENSE", "ATTRIBUTIONS.md"]',
            'license-files = ["LICENSE", "ATTRIBUTIONS.md", "tools/absent/*/*"]',
        ),
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "-C", str(project.root), "add", "pyproject.toml"], check=True
    )

    errors = _errors(project, _write_wheel(project))

    assert (
        "pyproject.toml license-files glob matches no tracked file: 'tools/absent/*/*'"
        in errors
    )


@pytest.mark.skipif(
    subprocess.run(
        ["git", "-C", str(_NATIVE_ROOT), "rev-parse", "--git-dir"],
        capture_output=True,
        check=False,
    ).returncode
    != 0,
    reason="the real license inventory is read from the Git index",
)
def test_real_pyproject_license_globs_expand_to_tracked_notices():
    validator = _load_validator()
    expanded, errors = validator._expand_license_glob(
        _NATIVE_ROOT, "tools/cargo_notices/*/*"
    )
    assert errors == []
    assert expanded and expanded == sorted(expanded)
    assert all(path.startswith("tools/cargo_notices/") for path in expanded)


@pytest.mark.parametrize(
    ("member", "attributes", "expected_error"),
    (
        (
            "unexpected-directory/",
            (stat.S_IFDIR | 0o755) << 16,
            "archive directory members are forbidden",
        ),
        (
            "unexpected-symlink",
            (stat.S_IFLNK | 0o777) << 16,
            "archive symlink members are forbidden",
        ),
        (
            "unexpected-fifo",
            (stat.S_IFIFO | 0o644) << 16,
            "archive special-file members are forbidden",
        ),
    ),
)
def test_validator_rejects_non_regular_archive_member(
    project: SyntheticProject,
    member: str,
    attributes: int,
    expected_error: str,
):
    wheel = _write_wheel(
        project,
        extra_members=((member, b"target", 0o644),),
        member_attributes={member: attributes},
    )

    errors = _errors(project, wheel)

    assert expected_error in "\n".join(errors)


def test_validator_rejects_sbom_with_wrong_owned_component(
    project: SyntheticProject,
):
    member = f"{_DIST_INFO}/sboms/aiperf-cli.cyclonedx.json"
    wheel = _write_wheel(
        project,
        owned_metadata_overrides={member: b'{"bomFormat": "CycloneDX"}'},
    )

    errors = _errors(project, wheel)

    assert f"SBOM does not describe the owned Cargo package: {member}" in errors


@pytest.mark.parametrize(
    ("spec_version", "component_version"),
    (
        ("future-arbitrary-string", _VERSION),
        ("1.5", True),
        ("1.5", 789),
    ),
)
def test_validator_rejects_invalid_sbom_versions(
    project: SyntheticProject,
    spec_version: object,
    component_version: object,
):
    member = f"{_DIST_INFO}/sboms/aiperf-cli.cyclonedx.json"
    wheel = _write_wheel(
        project,
        owned_metadata_overrides={
            member: _sbom(
                spec_version=spec_version,
                component_version=component_version,
            )
        },
    )

    errors = _errors(project, wheel)

    assert f"SBOM does not describe the owned Cargo package: {member}" in errors


def _set_versions(
    project: SyntheticProject, *, cargo_version: str, python_version: str
) -> None:
    """Declare the Cargo version on the workspace root, inherited by the maturin
    manifest, and the PEP 440 version in pyproject.toml, as the real tree does."""
    (project.root / "Cargo.toml").write_text(
        "[workspace]\n"
        'members = ["crates/aiperf"]\n\n'
        "[workspace.package]\n"
        f'version = "{cargo_version}"\n',
        encoding="utf-8",
    )
    (project.root / "crates/aiperf/Cargo.toml").write_text(
        '[package]\nname = "aiperf-cli"\nversion.workspace = true\n',
        encoding="utf-8",
    )
    pyproject = project.root / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            f'version = "{_VERSION}"', f'version = "{python_version}"', 1
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(project.root),
            "add",
            "Cargo.toml",
            "crates/aiperf/Cargo.toml",
            "pyproject.toml",
        ],
        check=True,
    )


def _versioned_wheel(
    project: SyntheticProject, *, python_version: str, sbom_version: str
) -> tuple[Path, str]:
    dist_info = f"aiperf-{python_version}.dist-info"
    member = f"{dist_info}/sboms/aiperf-cli.cyclonedx.json"
    wheel = _write_wheel(
        project,
        metadata_version=python_version,
        filename_version=python_version,
        dist_info=dist_info,
        script_directory=f"aiperf-{python_version}.data/scripts",
        owned_metadata_overrides={member: _sbom(component_version=sbom_version)},
    )
    return wheel, member


@pytest.mark.parametrize(
    ("cargo_version", "python_version"),
    (
        ("0.16.0-dev.0", "0.16.0.dev0"),
        ("0.16.0-rc.2", "0.16.0rc2"),
        ("0.16.0", "0.16.0"),
        # A nightly build rewrites pyproject.toml only.
        ("0.16.0-dev.0", "0.16.0.dev20261217"),
        ("0.16.0-dev.0", "0.16.0.dev20261217+manual.123456"),
        ("0.16.0", "0.16.0.dev20261217"),
    ),
)
def test_validator_accepts_cargo_semver_sbom_with_pep440_wheel_version(
    project: SyntheticProject, cargo_version: str, python_version: str
):
    _set_versions(project, cargo_version=cargo_version, python_version=python_version)
    wheel, _ = _versioned_wheel(
        project, python_version=python_version, sbom_version=cargo_version
    )

    assert _errors(project, wheel) == []


def test_validator_rejects_sbom_that_carries_the_pep440_spelling(
    project: SyntheticProject,
):
    _set_versions(project, cargo_version="0.16.0-dev.0", python_version="0.16.0.dev0")
    wheel, member = _versioned_wheel(
        project, python_version="0.16.0.dev0", sbom_version="0.16.0.dev0"
    )

    errors = _errors(project, wheel)

    assert f"SBOM does not describe the owned Cargo package: {member}" in errors


@pytest.mark.parametrize(
    ("cargo_version", "python_version"),
    (
        ("0.16.0-dev.0", "0.17.0.dev0"),
        ("0.16.0-dev.0", "0.16.0.dev1"),
        ("0.16.0-dev.0", "0.16.0"),
        ("0.16.0-rc.1", "0.16.0.dev20261217"),
    ),
)
def test_validator_rejects_pyproject_version_that_is_not_the_cargo_release(
    project: SyntheticProject, cargo_version: str, python_version: str
):
    _set_versions(project, cargo_version=cargo_version, python_version=python_version)
    wheel, _ = _versioned_wheel(
        project, python_version=python_version, sbom_version=cargo_version
    )

    errors = _errors(project, wheel)

    assert (
        f"pyproject.toml version {python_version!r} is not the PEP 440 form of the "
        f"Cargo package version {cargo_version!r}"
    ) in errors


@pytest.mark.parametrize(
    "workspace_package",
    ('package = "bad"\n', "[workspace.package]\nversion = 7\n", ""),
)
def test_validator_rejects_malformed_workspace_package_without_a_traceback(
    project: SyntheticProject, workspace_package: str
):
    _set_versions(project, cargo_version="0.16.0-dev.0", python_version="0.16.0.dev0")
    (project.root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/aiperf"]\n' + workspace_package,
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(project.root), "add", "Cargo.toml"], check=True)
    wheel, _ = _versioned_wheel(
        project, python_version="0.16.0.dev0", sbom_version="0.16.0-dev.0"
    )

    errors = _errors(project, wheel)

    assert "workspace manifest declares no package version: Cargo.toml" in errors


@pytest.mark.parametrize(
    ("cargo_version", "expected"),
    (
        ("0.16.0", "0.16.0"),
        ("0.16.0-dev.0", "0.16.0.dev0"),
        ("1.2.3-alpha.4", "1.2.3a4"),
        ("1.2.3-beta.1", "1.2.3b1"),
        ("1.2.3-rc.0", "1.2.3rc0"),
        ("1.2.3-nightly.1", None),
        ("1.2", None),
    ),
)
def test_cargo_version_as_pep440(cargo_version: str, expected: str | None):
    assert _load_validator().cargo_version_as_pep440(cargo_version) == expected


def test_validator_accepts_only_the_schema_validated_nightly_build_info(
    project: SyntheticProject,
):
    generated = (
        b"# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        b"# SPDX-License-Identifier: Apache-2.0\n"
        b'"""Build-time metadata. Generated by the nightly pipeline; do not edit."""\n\n'
        b'COMMIT_SHA = "0123456789abcdef0123456789abcdef01234567"\n'
    )
    wheel = _write_wheel(
        project,
        extra_package=(("aiperf/_build_info.py", generated, 0o644),),
    )
    allowed = frozenset(("aiperf/_build_info.py",))
    assert _errors(project, wheel, allowed) == []


def test_validator_rejects_malformed_allowed_nightly_build_info(
    project: SyntheticProject,
):
    wheel = _write_wheel(
        project,
        extra_package=(
            ("aiperf/_build_info.py", b"COMMIT_SHA = 'host-state'\n", 0o644),
        ),
    )
    errors = _errors(project, wheel, frozenset(("aiperf/_build_info.py",)))
    assert "generated member has invalid contents: aiperf/_build_info.py" in errors


def test_validator_rejects_tracked_source_symlink(
    project: SyntheticProject,
):
    target = project.root / "src/aiperf/assets/schema.json"
    symlink = project.root / "src/aiperf/tracked-link"
    symlink.symlink_to(target)
    subprocess.run(
        ["git", "-C", str(project.root), "add", "src/aiperf/tracked-link"],
        check=True,
    )
    errors = _errors(project, _write_wheel(project))
    assert "tracked source must be a regular unconflicted file" in "\n".join(errors)


@pytest.mark.parametrize(
    "member",
    (
        "aiperf/__pycache__/planner_shim.cpython-313.pyc",
        "other/nested/cache/module.pyc",
        "aiperf/module.pyo",
        "aiperf/nested/Jython$py.class",
        "aiperf/.pytest_cache/v/cache/nodeids",
    ),
)
def test_validator_rejects_cache_or_bytecode_member_anywhere(
    project: SyntheticProject, member: str
):
    wheel = _write_wheel(
        project,
        extra_members=((member, b"not release payload", 0o644),),
    )
    assert "cache or bytecode member" in "\n".join(_errors(project, wheel))


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"requires_dist": _METADATA_REQUIRES_DIST[1:]}, "Requires-Dist"),
        (
            {"requires_dist": (*_METADATA_REQUIRES_DIST, "surprise>=1")},
            "Requires-Dist",
        ),
        (
            {
                "requires_dist": (
                    *_METADATA_REQUIRES_DIST[:-1],
                    "marked>=99 ; extra == 'feature'",
                )
            },
            "Requires-Dist",
        ),
        ({"provides_extra": ()}, "Provides-Extra"),
        ({"provides_extra": ("feature", "surprise")}, "Provides-Extra"),
        ({"entry_points": None}, "entry_points.txt"),
        (
            {"entry_points": b"[aiperf.plugins]\naiperf=wrong.module:value\n"},
            "entry_points.txt",
        ),
        (
            {"entry_points": b"[wrong.plugins]\naiperf=aiperf.plot:plugins.yaml\n"},
            "entry_points.txt",
        ),
    ],
)
def test_validator_rejects_declared_metadata_drift(
    project: SyntheticProject, kwargs: dict[str, object], expected_error: str
):
    assert expected_error in "\n".join(
        _errors(project, _write_wheel(project, **kwargs))
    )


def test_validator_rejects_duplicate_archive_member_names(project: SyntheticProject):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wheel = _write_wheel(
            project,
            duplicate_members=(
                (f"{_SCRIPT_DIRECTORY}/aiperf", b"\x7fELF-second", 0o755),
            ),
        )
    assert "archive contains duplicate member" in "\n".join(_errors(project, wheel))


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"omit_controls": ("WHEEL",)}, "exactly one WHEEL"),
        ({"omit_controls": ("METADATA",)}, "exactly one METADATA"),
        ({"omit_controls": ("RECORD",)}, "exactly one RECORD"),
        ({"root_is_purelib": "true"}, "Root-Is-Purelib must be false"),
        ({"tag": "py3-none-any"}, "platform-specific py3-none"),
        ({"filename_distribution": "wrong"}, "filename distribution"),
        ({"filename_version": "99.0"}, "filename version"),
        ({"metadata_name": "wrong"}, "METADATA Name"),
        ({"metadata_version": "99.0"}, "METADATA Version"),
        ({"requires_python": ">=3.12"}, "METADATA Requires-Python"),
        ({"dist_info": f"wrong-{_VERSION}.dist-info"}, "dist-info directory"),
        (
            {"extra_members": (("other-1.0.dist-info/WHEEL", b"bad", 0o644),)},
            "exactly one top-level dist-info directory",
        ),
        (
            {"extra_members": (("other-1.0.data/data/payload", b"bad", 0o644),)},
            "unowned data directory",
        ),
        ({"extra_members": (("../outside", b"bad", 0o644),)}, "unsafe archive"),
    ],
)
def test_validator_rejects_malformed_or_unowned_wheel_structure(
    project: SyntheticProject, kwargs: dict[str, object], expected_error: str
):
    assert expected_error in "\n".join(
        _errors(project, _write_wheel(project, **kwargs))
    )


def test_validator_rejects_filename_and_wheel_tag_disagreement(
    project: SyntheticProject,
):
    wheel = _write_wheel(
        project,
        tag="py3-none-win_amd64",
        wheel_tags=(_PLATFORM_TAG,),
        scripts=(_native_script("aiperf.exe", b"MZ-native-aiperf", 0o644),),
    )
    assert "expanded filename tags" in "\n".join(_errors(project, wheel))


def _drop_payload_row(rows: list[RecordRow]) -> list[RecordRow]:
    return [row for row in rows if row[0] != "aiperf/planner_shim.py"]


def _add_unknown_row(rows: list[RecordRow]) -> list[RecordRow]:
    return [*rows, ("not-in-wheel", _record_hash(b"ghost"), "5")]


def _duplicate_payload_row(rows: list[RecordRow]) -> list[RecordRow]:
    return [*rows, rows[0]]


def _make_digest_noncanonical(rows: list[RecordRow]) -> list[RecordRow]:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    transformed = []
    for path, digest, size in rows:
        if path == "aiperf/planner_shim.py":
            token = digest.removeprefix("sha256=")
            index = alphabet.index(token[-1])
            digest = f"sha256={token[:-1]}{alphabet[index + 1]}"
        transformed.append((path, digest, size))
    return transformed


def _replace_planner_row(
    rows: list[RecordRow], hash_value: str | None = None, size: str | None = None
) -> list[RecordRow]:
    return [
        (
            path,
            hash_value
            if path == "aiperf/planner_shim.py" and hash_value is not None
            else digest,
            size if path == "aiperf/planner_shim.py" and size is not None else length,
        )
        for path, digest, length in rows
    ]


@pytest.mark.parametrize(
    ("transform", "expected_error"),
    [
        (_drop_payload_row, "RECORD inventory does not match archive members"),
        (_add_unknown_row, "RECORD inventory does not match archive members"),
        (_duplicate_payload_row, "RECORD contains duplicate path"),
        (
            lambda rows: _replace_planner_row(rows, hash_value="md5=deadbeef"),
            "invalid sha256 digest",
        ),
        (
            lambda rows: _replace_planner_row(rows, hash_value=f"sha256={'A' * 43}"),
            "sha256 digest does not match",
        ),
        (_make_digest_noncanonical, "invalid sha256 digest"),
        (lambda rows: _replace_planner_row(rows, size="NaN"), "invalid size"),
        (lambda rows: _replace_planner_row(rows, size="999"), "size does not match"),
        (
            lambda rows: [
                (path, "sha256=AAAA", "1") if path.endswith("/RECORD") else row
                for row in rows
                for path in (row[0],)
            ],
            "RECORD self-row hash and size must be blank",
        ),
        (lambda rows: [*rows, ("malformed", "only-two")], "exactly three columns"),
    ],
)
def test_validator_rejects_invalid_record_contract(
    project: SyntheticProject,
    transform: Callable[[list[RecordRow]], list[RecordRow]],
    expected_error: str,
):
    assert expected_error in "\n".join(
        _errors(project, _write_wheel(project, record_transform=transform))
    )


def test_cargo_config_statically_links_pcre2():
    cargo_config = tomllib.loads(
        (_NATIVE_ROOT / ".cargo" / "config.toml").read_text(encoding="utf-8")
    )
    assert cargo_config["env"]["PCRE2_SYS_STATIC"] == {
        "value": "1",
        "force": False,
    }


def test_docker_and_maturin_recursively_exclude_python_caches():
    required = {
        "**/__pycache__/**",
        "**/*.pyc",
        "**/*.pyo",
        "**/*$py.class",
        "**/.pytest_cache/**",
        "**/.ruff_cache/**",
        "**/.mypy_cache/**",
    }
    dockerignore = {
        line.strip()
        # The Docker build context is the native tree.
        for line in (_NATIVE_ROOT / ".dockerignore")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    maturin = tomllib.loads(
        (_NATIVE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["tool"]["maturin"]
    assert required <= dockerignore
    assert required <= set(maturin["exclude"])


def test_docker_wheel_builder_has_all_repository_relative_build_inputs():
    dockerfile = (_NATIVE_ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied_sources: set[str] = set()
    for line in dockerfile.splitlines():
        if not line.startswith("COPY ") or line.startswith("COPY --from="):
            continue
        fields = shlex.split(line)
        if fields[-1].startswith("/workspace"):
            copied_sources.update(fields[1:-1])

    assert "packaging" not in copied_sources
    assert {
        "pyproject.toml",
        "uv.lock",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "contracts",
        ".cargo",
        "crates",
        "tests/fixtures/declaration-extension",
    } <= copied_sources


def test_docker_online_profile_enables_http_grpc_with_parquet_always_on():
    dockerfile = (_NATIVE_ROOT / "Dockerfile").read_text(encoding="utf-8")
    online = re.search(r'online\)\s+CLI_FEATURES="([^"]+)"', dockerfile)
    assert online is not None
    # `parquet` is not a crate feature: the `aiperf` package always builds it
    # in, so the online profile must not name it.
    assert online.group(1).split() == [
        "--no-default-features",
        "--features",
        "remote-datasets,grpc,distributed,eval,kube,eval-kubernetes,server-metrics-storage",
    ]
    # `server-metrics-storage` is the SQLite-backed history the online image
    # needs: production always requests storage, and without the feature the
    # history fails closed with `StorageUnavailable`, silently dropping
    # server-metrics collection from the supported image.
    assert "server-metrics-storage" in online.group(1).split()[2].split(",")


def test_parquet_is_an_unconditional_dependency_of_the_shipped_packages() -> None:
    """Parquet is always on: no feature may gate it away again."""
    results = tomllib.loads(
        (_NATIVE_ROOT / "crates/results/Cargo.toml").read_text(encoding="utf-8")
    )
    binary = tomllib.loads(
        (_NATIVE_ROOT / "crates/aiperf/Cargo.toml").read_text(encoding="utf-8")
    )
    assert "parquet" not in results.get("features", {})
    assert "parquet" not in binary.get("features", {})
    # The results crate owns the Parquet exporter and depends on the crate
    # unconditionally; the binary reaches it through that owner.
    parquet = results["dependencies"]["parquet"]
    assert parquet.get("optional") is not True
    assert "aiperf-results" in binary["dependencies"]


def test_unit_wheel_macos_installs_command_authority_target_before_build():
    workflow = yaml.load(
        (_REPO_ROOT / ".github/workflows/rust-python-tests-platform.yml").read_text(
            encoding="utf-8"
        ),
        Loader=yaml.BaseLoader,
    )
    steps = workflow["jobs"]["wheel"]["steps"]
    target_index = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Install the macOS command-authority target"
    )
    assert steps[target_index]["if"] == "runner.os == 'macOS'"
    assert steps[target_index]["run"] == "rustup target add aarch64-unknown-linux-musl"
    build_index = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Build the native wheel"
    )
    assert target_index < build_index


def _real_elf_with_version_needs() -> Path | None:
    """A system binary that really declares glibc version needs.

    The default fixture declares none, so a test using it cannot tell a working
    reader from a disabled one. This finds a real one; the tests skip when the
    host has none.

    Eligibility is established with `readelf` directly, never with the reader
    under test: asking that reader would turn the disabled-reader control into
    skips, which is the gap these tests exist to close. Readability alone is not
    enough either — a Mach-O `/usr/bin/true` or a static binary would be
    selected and then fail rather than skip.
    """
    for candidate in ("/usr/bin/true", "/bin/true", "/usr/bin/ls", "/bin/ls"):
        path = Path(candidate)
        if not (path.is_file() and os.access(path, os.R_OK)):
            continue
        try:
            if path.read_bytes()[:4] != b"\x7fELF":
                continue
        except OSError:
            continue
        try:
            reported = subprocess.run(
                ["readelf", "-WV", str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if "Version needs section" in reported.stdout and "GLIBC_2." in reported.stdout:
            return path
    return None


needs_reader = pytest.mark.skipif(
    _real_elf_with_version_needs() is None,
    reason="no system ELF with glibc version needs on this host",
)


@needs_reader
def test_reader_reports_a_real_binarys_glibc_floor():
    # Fails if the reader is disabled or returns nothing.
    floor = _load_validator(real_reader=True)._readelf_glibc_floor(
        _real_elf_with_version_needs()
    )
    assert floor is not None, "a real binary's needs must produce a floor"
    assert floor >= (2, 2, 5), floor


@needs_reader
def test_validator_rejects_a_wheel_below_a_real_binarys_floor(
    project: SyntheticProject,
):
    binary = _real_elf_with_version_needs()
    floor = _load_validator(real_reader=True)._readelf_glibc_floor(binary)
    assert floor is not None
    below = f"py3-none-manylinux_2_{floor[1] - 1}_x86_64"
    wheel = _write_wheel(
        project,
        (_native_script("aiperf", binary.read_bytes()),),
        tag=below,
    )
    errors = _load_validator(real_reader=True).validate_wheel(wheel, project.root)
    assert "requires glibc" in "\n".join(errors)


@pytest.mark.skipif(
    _real_elf_with_version_needs() is None
    or _load_validator(real_reader=True)._readelf_glibc_floor(
        _real_elf_with_version_needs()
    )
    is None
    or _load_validator(real_reader=True)._readelf_glibc_floor(
        _real_elf_with_version_needs()
    )
    <= (2, 28, 0),
    reason="no host binary with a floor above the supported ceiling",
)
def test_validator_enforces_the_ceiling_on_a_real_binary(project: SyntheticProject):
    binary = _real_elf_with_version_needs()
    floor = _load_validator(real_reader=True)._readelf_glibc_floor(binary)
    assert floor is not None
    tag = f"py3-none-manylinux_2_{floor[1]}_x86_64"
    wheel = _write_wheel(
        project,
        (_native_script("aiperf", binary.read_bytes()),),
        tag=tag,
    )
    # The tag is honest, so only the supported-floor ceiling can refuse it.
    assert _errors(project, wheel) == []
    errors = _load_validator(real_reader=True).validate_wheel(
        wheel, project.root, frozenset(), (2, 28, 0)
    )
    assert "above the supported floor" in "\n".join(errors)


def test_validator_refuses_a_linux_tag_with_no_readable_floor_under_a_ceiling(
    project: SyntheticProject,
):
    # A build that falls back to a plain `linux_<arch>` tag names no glibc
    # floor, so neither the binary check nor the ceiling can run. Under a
    # ceiling that must fail rather than pass silently: it is exactly what a
    # build outside the manylinux image produces.
    wheel = _write_wheel(project, tag="py3-none-linux_x86_64")
    assert _errors(project, wheel) == []
    errors = _load_validator().validate_wheel(
        wheel, project.root, frozenset(), (2, 28, 0)
    )
    assert "names no glibc floor" in "\n".join(errors)
