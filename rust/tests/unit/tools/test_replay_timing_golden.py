# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Custody controls for the replay-timing golden generator's Python AIPerf pin.

`verify_checkout` must fail CLOSED: when the Python AIPerf copy carries git
metadata, both `rev-parse` and a clean `git status --porcelain` must SUCCEED --
a broken index (for example `GIT_INDEX_FILE=/dev/null`) makes `git status` exit 128
with empty stdout, which is a custody failure, never a silent skip. A copy
with no `.git` at all is a metadata-free bare copy whose custody is the
content manifest alone.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/fixtures/agentx/replay_timing_golden.py"
SPEC = importlib.util.spec_from_file_location(
    "replay_timing_golden_source_controls", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)

WRONG_PIN = "0" * 40


def _oracle_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal pinned Python AIPerf tree, hash-pinned by a patched manifest."""
    tree = tmp_path / "oracle"
    tree.mkdir()
    payload = tree / "oracle.py"
    payload.write_text("# stand-in oracle module\n")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    monkeypatch.setattr(GEN, "C625_FILE_SHA256", {"oracle.py": digest})
    return tree


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _git_commit(repo: Path) -> str:
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(
        repo,
        "-c",
        "user.email=oracle-custody@test",
        "-c",
        "user.name=oracle-custody",
        "commit",
        "-q",
        "-m",
        "pinned",
    )
    return _git(repo, "rev-parse", "HEAD")


def test_bare_copy_without_git_metadata_relies_on_content_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tree = _oracle_tree(tmp_path, monkeypatch)
    assert GEN.verify_checkout(tree, WRONG_PIN) == WRONG_PIN
    # Tampered content fails the manifest before any git question.
    (tree / "oracle.py").write_text("# tampered\n")
    with pytest.raises(SystemExit, match="content mismatch"):
        GEN.verify_checkout(tree, WRONG_PIN)


def test_clean_checkout_at_the_expected_pin_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tree = _oracle_tree(tmp_path, monkeypatch)
    head = _git_commit(tree)
    assert GEN.verify_checkout(tree, head) == head


def test_pin_mismatch_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _oracle_tree(tmp_path, monkeypatch)
    _git_commit(tree)
    with pytest.raises(SystemExit, match="pin mismatch"):
        GEN.verify_checkout(tree, WRONG_PIN)


def test_dirty_checkout_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _oracle_tree(tmp_path, monkeypatch)
    head = _git_commit(tree)
    (tree / "notes.txt").write_text("untracked dirt\n")
    with pytest.raises(SystemExit, match="not clean"):
        GEN.verify_checkout(tree, head)


def test_broken_git_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The review demonstration: GIT_INDEX_FILE=/dev/null makes `git status`
    exit 128 (empty stdout) while `rev-parse` still succeeds — the pin check
    alone would accept a checkout whose cleanliness cannot be established."""
    tree = _oracle_tree(tmp_path, monkeypatch)
    head = _git_commit(tree)
    monkeypatch.setenv("GIT_INDEX_FILE", "/dev/null")
    with pytest.raises(SystemExit, match="status failed"):
        GEN.verify_checkout(tree, head)
