# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the native vLLM source and generated descriptor verifier."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_vllm_descriptor as checker
from tools.repo_layout import NATIVE_DIR, NATIVE_ROOT
from tools.repo_layout import REPO_ROOT as GIT_ROOT

# The checker's repository root is the native tree; `.gitattributes` lives at
# the Git repository root above it.
REPO_ROOT = NATIVE_ROOT
CHECKER = REPO_ROOT / "tools/check_vllm_descriptor.py"
SCHEMA_DIRECTORY = Path("crates/core/proto/vllm")
PIN_MANIFEST = SCHEMA_DIRECTORY / "upstream.toml"


def write_schema_graph(repository: Path) -> None:
    """Copy the real immutable upstream inputs, not a synthetic protocol."""

    shutil.copytree(REPO_ROOT / SCHEMA_DIRECTORY, repository / SCHEMA_DIRECTORY)


def run_checker(repository: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the real command against a controlled repository root."""

    return subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--repository-root",
            str(repository),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_autocrlf_checkout_preserves_pinned_schema_bytes(tmp_path: Path) -> None:
    """Exercise Git's real Windows-style checkout conversion on any host."""
    checkout = tmp_path / "checkout"
    repository = checkout / NATIVE_DIR
    repository.mkdir(parents=True)
    shutil.copyfile(GIT_ROOT / ".gitattributes", checkout / ".gitattributes")
    write_schema_graph(repository)

    def git(*arguments: str) -> None:
        subprocess.run(
            ["git", "-c", "core.autocrlf=true", "-C", str(checkout), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )

    git("init")
    git("add", ".gitattributes", str(Path(NATIVE_DIR) / SCHEMA_DIRECTORY))
    shutil.rmtree(repository / SCHEMA_DIRECTORY)
    git("checkout-index", "--all", "--force")

    checked = run_checker(repository)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    for name in checker._SCHEMA_HASHES:
        assert (repository / SCHEMA_DIRECTORY / name).read_bytes() == (
            REPO_ROOT / SCHEMA_DIRECTORY / name
        ).read_bytes()


def test_crlf_schema_is_drift_not_normalized_away(tmp_path: Path) -> None:
    write_schema_graph(tmp_path)
    source = tmp_path / SCHEMA_DIRECTORY / "control.proto"
    source.write_bytes(source.read_bytes().replace(b"\n", b"\r\n"))

    checked = run_checker(tmp_path)

    assert checked.returncode == 1
    assert "does not match pinned upstream sha256" in checked.stderr


def test_default_checks_the_real_generated_protocol_source_contract() -> None:
    checked = run_checker(REPO_ROOT)

    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "matches the pinned vLLM sources" in checked.stdout
    assert "generated descriptor not checked" in checked.stdout


@pytest.mark.parametrize("arguments", [(), ("--sources-only",)])
def test_source_check_needs_no_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...]
) -> None:
    write_schema_graph(tmp_path)
    monkeypatch.setenv("PATH", "")

    checked = run_checker(tmp_path, *arguments)

    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "matches the pinned vLLM sources" in checked.stdout
    assert "generated descriptor not checked" in checked.stdout


@pytest.mark.parametrize(
    "filename", ["control.proto", "inference.proto", "upstream.toml"]
)
def test_missing_source_or_manifest_fails_cleanly(
    tmp_path: Path, filename: str
) -> None:
    write_schema_graph(tmp_path)
    (tmp_path / SCHEMA_DIRECTORY / filename).unlink()

    checked = run_checker(tmp_path, "--sources-only")

    assert checked.returncode == 1
    assert filename in checked.stderr
    assert "Traceback" not in checked.stderr
    assert "matches" not in checked.stdout


@pytest.mark.parametrize("arguments", [(), ("--sources-only",)])
def test_an_entirely_missing_graph_fails(
    tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    checked = run_checker(tmp_path, *arguments)

    assert checked.returncode == 1
    assert "pinned source manifest" in checked.stderr
    assert "Traceback" not in checked.stderr


@pytest.mark.parametrize("filename", ["control.proto", "inference.proto"])
def test_schema_tampering_fails(tmp_path: Path, filename: str) -> None:
    write_schema_graph(tmp_path)
    source = tmp_path / SCHEMA_DIRECTORY / filename
    source.write_bytes(source.read_bytes() + b"\n// local tampering\n")

    checked = run_checker(tmp_path, "--sources-only")

    assert checked.returncode == 1
    assert "does not match pinned upstream sha256" in checked.stderr
    assert checker.source_integrity_violation(tmp_path) is not None


def test_deleting_the_entire_schema_directory_is_an_integrity_violation(
    tmp_path: Path,
) -> None:
    write_schema_graph(tmp_path)
    assert checker.source_integrity_violation(tmp_path) is None
    shutil.rmtree(tmp_path / SCHEMA_DIRECTORY)

    assert checker.source_integrity_violation(tmp_path) is not None


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        (
            'repository = "https://github.com/vllm-project/vllm"',
            'repository = "https://example.invalid/fork"',
            "repository must be the reviewed pin",
        ),
        (checker.PINNED_REVISION, "0" * 40, "revision must be the reviewed pin"),
        (
            checker.PINNED_DESCRIPTOR_SHA256,
            "0" * 64,
            "descriptor_sha256 must be the reviewed pin",
        ),
        ('path = "control.proto"', 'path = "../control.proto"', "not a pinned schema"),
        (
            'source = "https://raw.githubusercontent.com/',
            'source = "https://example.invalid/',
            ".source must be",
        ),
        (
            "219297a28bc59092f7eeb89be2e1e423f6efc6a837ed6d8159afaa17a04604d8",
            "0" * 64,
            ".sha256 must be the reviewed pin",
        ),
        ("[[schema]]", "[[other]]", "missing pinned schemas"),
        ("[[schema]]", "[[schema]", "invalid or missing pinned source manifest"),
    ],
)
def test_manifest_tampering_fails(
    tmp_path: Path, old: str, new: str, diagnostic: str
) -> None:
    write_schema_graph(tmp_path)
    manifest = tmp_path / PIN_MANIFEST
    original = manifest.read_text(encoding="utf-8")
    assert old in original
    manifest.write_text(original.replace(old, new, 1), encoding="utf-8")

    checked = run_checker(tmp_path, "--sources-only")

    assert checked.returncode == 1
    assert diagnostic in checked.stderr
    assert "Traceback" not in checked.stderr


def test_duplicate_manifest_schema_is_rejected(tmp_path: Path) -> None:
    write_schema_graph(tmp_path)
    manifest = tmp_path / PIN_MANIFEST
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text(original + "\n[[schema]]" + original.split("[[schema]]")[1])

    checked = run_checker(tmp_path, "--sources-only")

    assert checked.returncode == 1
    assert "duplicate pinned schema path" in checked.stderr


def test_schema_and_manifest_cannot_be_rehashed_together(tmp_path: Path) -> None:
    write_schema_graph(tmp_path)
    source = tmp_path / SCHEMA_DIRECTORY / "control.proto"
    source.write_bytes(b"tampered source")
    manifest = tmp_path / PIN_MANIFEST
    original = manifest.read_text(encoding="utf-8")
    # The review pin is independent of this mutable manifest.
    manifest.write_text(
        original.replace(
            "219297a28bc59092f7eeb89be2e1e423f6efc6a837ed6d8159afaa17a04604d8",
            hashlib.sha256(source.read_bytes()).hexdigest(),
        ),
        encoding="utf-8",
    )

    checked = run_checker(tmp_path, "--sources-only")

    assert checked.returncode == 1
    assert ".sha256 must be the reviewed pin" in checked.stderr


def test_explicit_descriptor_rejects_tampered_bytes(tmp_path: Path) -> None:
    write_schema_graph(tmp_path)
    descriptor = tmp_path / "vllm_descriptor.bin"
    descriptor.write_bytes(b"tampered descriptor")

    checked = run_checker(tmp_path, "--descriptor", str(descriptor))

    assert checked.returncode == 1
    assert "descriptor does not match pinned sha256" in checked.stderr
    assert "matches the pinned" not in checked.stdout


def test_explicit_descriptor_rejects_missing_artifact(tmp_path: Path) -> None:
    write_schema_graph(tmp_path)

    checked = run_checker(tmp_path, "--descriptor", str(tmp_path / "missing.bin"))

    assert checked.returncode == 1
    assert "descriptor is missing or unreadable" in checked.stderr
    assert "Traceback" not in checked.stderr


def test_descriptor_hash_check_accepts_exact_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A SHA-256 known-answer vector tests the byte comparison without pretending
    # to compile a descriptor. The Rust provenance test checks real protox output.
    descriptor = tmp_path / "known-answer.bin"
    descriptor.write_bytes(b"abc")
    monkeypatch.setattr(
        checker,
        "PINNED_DESCRIPTOR_SHA256",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )

    checker.validate_descriptor(descriptor)
    descriptor.write_bytes(b"abc\n")
    with pytest.raises(
        checker.DescriptorVerificationError, match="descriptor does not match"
    ):
        checker.validate_descriptor(descriptor)
