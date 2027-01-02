# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tracked-blob and tracked-origin controls for the trace-hash golden capture.

The capture reads native fixtures and executes Python AIPerf sources. Directory
containment alone is not origin validation: an untracked, ignored, missing,
outside-tree, symlink-escaped, or content-diverging input must fail closed.
These controls exercise the positive path (an exact tracked blob is accepted)
and each negative class, including the ignored bytecode cache that
``git status --untracked-files=all`` does not report and the ``assume-unchanged``
modification that hides content divergence from the status check.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import py_compile
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import generate_trace_hash_goldens as tool
from tools.repo_layout import NATIVE_DIR

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX no-follow opens and directory descriptors",
)

SCALAR = "contracts/dataset/v1/trace_hash_scalar_goldens.json"
WIRE = "contracts/dataset/v1/trace_hash_wire_goldens.json"
ORACLE_SOURCES = {
    "src/aiperf/__init__.py",
    "src/aiperf/mod.py",
    "tests/__init__.py",
    "tests/conftest.py",
    "tests/aiperf_mock_server/__init__.py",
    "tests/zmq/__init__.py",
}


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(root: Path, *paths: str) -> str:
    git(root, "add", *paths)
    git(
        root,
        "-c",
        "user.email=aiperf-test@example.invalid",
        "-c",
        "user.name=AIPerf Test",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "pin",
    )
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def native_repo(tmp_path: Path) -> tuple[Path, str]:
    """A real Git worktree holding the two tracked fixture inputs."""
    root = tmp_path / "native"
    root.mkdir()
    (root / ".gitignore").write_text("*.ignored\n__pycache__/\n", encoding="utf-8")
    fixtures = root / "contracts" / "dataset" / "v1"
    fixtures.mkdir(parents=True)
    (fixtures / "trace_hash_scalar_goldens.json").write_text(
        '{"scalar": true}\n', encoding="utf-8"
    )
    (fixtures / "trace_hash_wire_goldens.json").write_text(
        '{"wire": true}\n', encoding="utf-8"
    )
    git(root, "-c", "init.defaultBranch=main", "init", "-q")
    return root, commit(root, ".gitignore", "contracts")


@pytest.fixture
def oracle_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    """A real Git checkout standing in for the pinned Python AIPerf import surface."""
    oracle = tmp_path / "oracle"
    (oracle / "src/aiperf").mkdir(parents=True)
    (oracle / "tests/aiperf_mock_server").mkdir(parents=True)
    (oracle / "tests/zmq").mkdir(parents=True)
    (oracle / ".gitignore").write_text(
        "__pycache__/\n*.pyc\nsrc/aiperf/shadow.py\ntests/tiktoken.py\n",
        encoding="utf-8",
    )
    (oracle / "src/aiperf/__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (oracle / "src/aiperf/mod.py").write_text("VALUE = 2\n", encoding="utf-8")
    (oracle / "tests/__init__.py").write_text("", encoding="utf-8")
    (oracle / "tests/conftest.py").write_text("", encoding="utf-8")
    (oracle / "tests/aiperf_mock_server/__init__.py").write_text("", encoding="utf-8")
    (oracle / "tests/zmq/__init__.py").write_text("", encoding="utf-8")
    git(oracle, "-c", "init.defaultBranch=main", "init", "-q")
    revision = commit(oracle, ".gitignore", "src", "tests")
    monkeypatch.setattr(tool, "ORACLE_REVISION", revision[:12])
    return oracle, revision


def test_tracked_exact_blob_is_accepted(native_repo: tuple[Path, str]) -> None:
    root, revision = native_repo
    assert tool.read_tracked_json(root, revision, SCALAR) == {"scalar": True}
    assert tool.read_tracked_json(root, revision, WIRE) == {"wire": True}


def test_untracked_input_inside_the_tree_is_rejected(
    native_repo: tuple[Path, str],
) -> None:
    root, revision = native_repo
    planted = root / "contracts/dataset/v1/planted.json"
    planted.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must be tracked"):
        tool.read_tracked_json(root, revision, "contracts/dataset/v1/planted.json")


def test_ignored_input_inside_the_tree_is_rejected(
    native_repo: tuple[Path, str],
) -> None:
    root, revision = native_repo
    planted = root / "contracts/dataset/v1/planted.ignored"
    planted.write_text("{}\n", encoding="utf-8")
    assert git(root, "check-ignore", "contracts/dataset/v1/planted.ignored")
    with pytest.raises(RuntimeError, match="must be tracked"):
        tool.read_tracked_json(root, revision, "contracts/dataset/v1/planted.ignored")


def test_missing_tracked_input_is_rejected(native_repo: tuple[Path, str]) -> None:
    root, revision = native_repo
    (root / SCALAR).unlink()
    with pytest.raises(RuntimeError, match="cannot open input without following"):
        tool.read_tracked_json(root, revision, SCALAR)


def test_content_divergent_input_is_rejected(native_repo: tuple[Path, str]) -> None:
    root, revision = native_repo
    (root / SCALAR).write_text('{"scalar": false}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the tracked blob"):
        tool.read_tracked_json(root, revision, SCALAR)


def test_symlinked_input_is_rejected(
    native_repo: tuple[Path, str], tmp_path: Path
) -> None:
    root, revision = native_repo
    outside = tmp_path / "outside.json"
    outside.write_text('{"scalar": true}\n', encoding="utf-8")
    (root / SCALAR).unlink()
    os.symlink(outside, root / SCALAR)
    with pytest.raises(RuntimeError, match="cannot open input without following"):
        tool.read_tracked_json(root, revision, SCALAR)


def test_symlinked_parent_directory_is_rejected(
    native_repo: tuple[Path, str], tmp_path: Path
) -> None:
    root, revision = native_repo
    outside = tmp_path / "outside"
    (outside / "v1").mkdir(parents=True)
    (outside / "v1" / "trace_hash_scalar_goldens.json").write_text(
        '{"scalar": true}\n', encoding="utf-8"
    )
    dataset = root / "contracts" / "dataset"
    shutil.rmtree(dataset)
    os.symlink(outside, dataset)
    with pytest.raises(RuntimeError, match="traverses a missing or symlinked"):
        tool.read_tracked_json(root, revision, SCALAR)


@pytest.mark.parametrize(
    "relative",
    ["../outside.json", "/etc/passwd", "contracts/../outside.json", ""],
)
def test_outside_tree_paths_are_rejected(
    native_repo: tuple[Path, str], relative: str
) -> None:
    root, revision = native_repo
    with pytest.raises(RuntimeError, match="unsafe input path"):
        tool.read_tracked_json(root, revision, relative)


def test_directory_input_is_rejected(native_repo: tuple[Path, str]) -> None:
    root, revision = native_repo
    (root / SCALAR).unlink()
    (root / SCALAR).mkdir()
    with pytest.raises(RuntimeError, match="not a regular file"):
        tool.read_tracked_json(root, revision, SCALAR)


def test_oversized_input_is_rejected(
    native_repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, revision = native_repo
    monkeypatch.setattr(tool, "MAX_FIXTURE_BYTES", 8)
    with pytest.raises(RuntimeError, match="exceeds its size limit"):
        tool.read_tracked_json(root, revision, SCALAR)


def test_native_checkout_returns_head(native_repo: tuple[Path, str]) -> None:
    root, revision = native_repo
    assert tool.verify_native_checkout(root) == revision


def test_native_checkout_must_be_the_worktree_root(
    native_repo: tuple[Path, str],
) -> None:
    root, _ = native_repo
    with pytest.raises(RuntimeError, match="must be the worktree root"):
        tool.verify_native_checkout(root / "contracts")


def test_native_checkout_accepts_the_repository_native_tree(tmp_path: Path) -> None:
    """The repository keeps the native tree in ``rust/`` below the worktree root."""
    repository = tmp_path / "repository"
    root = repository / NATIVE_DIR
    fixtures = root / "contracts" / "dataset" / "v1"
    fixtures.mkdir(parents=True)
    (fixtures / "trace_hash_scalar_goldens.json").write_text(
        '{"scalar": true}\n', encoding="utf-8"
    )
    git(repository, "-c", "init.defaultBranch=main", "init", "-q")
    revision = commit(repository, NATIVE_DIR)
    assert tool.verify_native_checkout(root) == revision
    assert tool.read_tracked_json(root, revision, SCALAR) == {"scalar": True}
    with pytest.raises(RuntimeError, match="must be the worktree root"):
        tool.verify_native_checkout(root / "contracts")


def test_native_checkout_rejects_non_repository(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="could not inspect native worktree"):
        tool.verify_native_checkout(tmp_path)


def test_oracle_source_accepts_clean_pinned_tree(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, revision = oracle_repo
    resolved, manifest = tool.verify_oracle_source(oracle)
    assert resolved == revision
    assert set(manifest) == ORACLE_SOURCES
    assert manifest["src/aiperf/mod.py"] == hashlib.sha256(b"VALUE = 2\n").hexdigest()


def test_oracle_source_rejects_ignored_bytecode_cache(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    cache = oracle / "src/aiperf/__pycache__/mod.cpython-312.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"\x6f\x0d\x0d\x0a planted cache")
    with pytest.raises(RuntimeError, match="bytecode caches"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_untracked_shadow_module(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    (oracle / "src/aiperf/untracked.py").write_text("VALUE = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_ignored_shadow_module(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    (oracle / "src/aiperf/shadow.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert git(oracle, "check-ignore", "src/aiperf/shadow.py")
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_hidden_content_divergence(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    (oracle / "src/aiperf/mod.py").write_text("VALUE = 99\n", encoding="utf-8")
    git(oracle, "update-index", "--assume-unchanged", "src/aiperf/mod.py")
    assert (
        git(
            oracle,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src/aiperf",
        )
        == ""
    )
    with pytest.raises(RuntimeError, match="differs from the pinned blob"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_untracked_top_level_shadow(
    oracle_repo: tuple[Path, str],
) -> None:
    """Both exposed directories are import roots, not only the imported packages."""
    oracle, _ = oracle_repo
    (oracle / "src/sitecustomize.py").write_text("VALUE = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_ignored_top_level_shadow(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    (oracle / "tests/tiktoken.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert git(oracle, "check-ignore", "tests/tiktoken.py")
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_top_level_bytecode(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    (oracle / "src/sitecustomize.pyc").write_bytes(b"\x6f\x0d\x0d\x0a planted")
    with pytest.raises(RuntimeError, match="bytecode caches"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_symlinked_ancestor(
    oracle_repo: tuple[Path, str], tmp_path: Path
) -> None:
    """A symlinked package directory is rejected before any source is trusted."""
    oracle, _ = oracle_repo
    outside = tmp_path / "outside_aiperf"
    shutil.copytree(oracle / "src/aiperf", outside)
    shutil.rmtree(oracle / "src/aiperf")
    os.symlink(outside, oracle / "src/aiperf")
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_no_follow_read_rejects_symlinked_ancestor(
    oracle_repo: tuple[Path, str], tmp_path: Path
) -> None:
    oracle, _ = oracle_repo
    outside = tmp_path / "outside_aiperf"
    shutil.copytree(oracle / "src/aiperf", outside)
    shutil.rmtree(oracle / "src/aiperf")
    os.symlink(outside, oracle / "src/aiperf")
    with pytest.raises(RuntimeError, match="traverses a missing or symlinked"):
        tool.read_regular_no_follow(oracle, "src/aiperf/mod.py", 1024)


def test_oracle_source_rejects_tracked_symlink(
    oracle_repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    oracle, _ = oracle_repo
    (oracle / "src/aiperf/link.py").symlink_to("mod.py")
    revision = commit(oracle, "src/aiperf/link.py")
    monkeypatch.setattr(tool, "ORACLE_REVISION", revision[:12])
    with pytest.raises(RuntimeError, match="not a regular tracked file"):
        tool.verify_oracle_source(oracle)


def test_oracle_source_rejects_tracked_non_python_symlink(
    oracle_repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every tracked inventory entry must be regular, not only the `.py` ones."""
    oracle, _ = oracle_repo
    (oracle / "tests/fixture.json").symlink_to("conftest.py")
    revision = commit(oracle, "tests/fixture.json")
    monkeypatch.setattr(tool, "ORACLE_REVISION", revision[:12])
    with pytest.raises(RuntimeError, match="not a regular tracked file"):
        tool.verify_oracle_source(oracle)


def test_oracle_imports_ignore_external_bytecode_cache(
    oracle_repo: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`sys.pycache_prefix` can execute unverified bytecode under a verified `.py`."""
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    source = oracle / "src/aiperf/mod.py"
    cache_root = tmp_path / "external-cache"
    monkeypatch.setattr(sys, "pycache_prefix", str(cache_root))
    cache = Path(importlib.util.cache_from_source(str(source)))
    cache.parent.mkdir(parents=True)
    injected = tmp_path / "injected.py"
    injected.write_text("VALUE = 99", encoding="utf-8")
    assert injected.stat().st_size == source.stat().st_size
    os.utime(injected, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    py_compile.compile(
        str(injected),
        cfile=str(cache),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    monkeypatch.syspath_prepend(str(oracle / "src"))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    saved_modules = {
        name: sys.modules[name]
        for name in ("aiperf", "aiperf.mod")
        if name in sys.modules
    }
    for name in ("aiperf", "aiperf.mod"):
        sys.modules.pop(name, None)
    try:
        control = importlib.import_module("aiperf.mod")
        assert control.VALUE == 99
        sys.modules.pop("aiperf.mod", None)
        tool.verify_oracle_imports(oracle, manifest, {"aiperf.mod": "src/aiperf"})
        assert sys.modules["aiperf.mod"].VALUE == 2
        assert sys.pycache_prefix is None
    finally:
        for name in ("aiperf", "aiperf.mod"):
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_capture_environment_removes_external_cache_prefix(
    oracle_repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    oracle, _ = oracle_repo
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", "/tmp/external-cache")
    env, profile_env = tool.capture_environment(oracle)
    assert "PYTHONPYCACHEPREFIX" not in env
    assert "PYTHONPYCACHEPREFIX" not in profile_env
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONSAFEPATH"] == "1"
    assert profile_env["PYTHONPATH"] == str(oracle / "src")


def test_tracked_origin_is_accepted(oracle_repo: tuple[Path, str]) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    tool.require_tracked_origin(
        oracle, "aiperf.mod", oracle / "src/aiperf/mod.py", manifest, "src/aiperf"
    )


def test_untracked_origin_inside_the_tree_is_rejected(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    evil = oracle / "src/aiperf/evil.py"
    evil.write_text("VALUE = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not a tracked file"):
        tool.require_tracked_origin(oracle, "aiperf.evil", evil, manifest, "src/aiperf")


def test_bytecode_origin_is_rejected(oracle_repo: tuple[Path, str]) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    bytecode = oracle / "src/aiperf/mod.pyc"
    bytecode.write_bytes(b"\x6f\x0d\x0d\x0a planted")
    with pytest.raises(RuntimeError, match="not a source file"):
        tool.require_tracked_origin(
            oracle, "aiperf.mod", bytecode, manifest, "src/aiperf"
        )


def test_content_diverging_origin_is_rejected(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    (oracle / "src/aiperf/mod.py").write_text("VALUE = 99\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="content differs from the pinned blob"):
        tool.require_tracked_origin(
            oracle,
            "aiperf.mod",
            oracle / "src/aiperf/mod.py",
            manifest,
            "src/aiperf",
        )


def test_origin_outside_the_tree_is_rejected(
    oracle_repo: tuple[Path, str], tmp_path: Path
) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    outside = tmp_path / "elsewhere.py"
    outside.write_text("VALUE = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not loaded from pinned oracle"):
        tool.require_tracked_origin(
            oracle, "aiperf.foreign", outside, manifest, "src/aiperf"
        )


def test_origin_from_the_wrong_import_root_is_rejected(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    with pytest.raises(RuntimeError, match="outside its expected import root"):
        tool.require_tracked_origin(
            oracle,
            "aiperf.mod",
            oracle / "tests/conftest.py",
            manifest,
            "src/aiperf",
        )


def test_symlinked_ancestor_outside_the_tree_is_rejected(
    oracle_repo: tuple[Path, str], tmp_path: Path
) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    link = tmp_path / "link"
    os.symlink(oracle / "src", link)
    with pytest.raises(RuntimeError, match="not loaded from pinned oracle"):
        tool.require_tracked_origin(
            oracle,
            "aiperf",
            link / "aiperf/__init__.py",
            manifest,
            "src/aiperf",
        )


def test_origin_with_parent_traversal_is_rejected(
    oracle_repo: tuple[Path, str],
) -> None:
    """`abspath` must not erase a `..` that follows a symlinked component."""
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    with pytest.raises(RuntimeError, match="parent traversal"):
        tool.require_tracked_origin(
            oracle,
            "aiperf.mod",
            oracle / "src/aiperf/../aiperf/mod.py",
            manifest,
            "src/aiperf",
        )


def test_missing_origin_is_rejected(oracle_repo: tuple[Path, str]) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    with pytest.raises(RuntimeError, match="no origin file"):
        tool.require_tracked_origin(
            oracle, "aiperf.synthetic", None, manifest, "src/aiperf"
        )


def test_symlinked_origin_is_rejected(oracle_repo: tuple[Path, str]) -> None:
    oracle, _ = oracle_repo
    _, manifest = tool.verify_oracle_source(oracle)
    link = oracle / "src/aiperf/link.py"
    os.symlink(oracle / "src/aiperf/mod.py", link)
    with pytest.raises(RuntimeError, match="origin is a symlink"):
        tool.require_tracked_origin(oracle, "aiperf.link", link, manifest, "src/aiperf")


def test_probe_origins_ignores_unrelated_output(tmp_path: Path) -> None:
    log = tmp_path / "probe.log"
    log.write_text(
        "warning: unrelated\n"
        f"{tool.ORIGIN_SENTINEL} /oracle/src/aiperf/__init__.py\n"
        "another warning\n",
        encoding="utf-8",
    )
    assert tool.probe_origins(log, ("aiperf",)) == [
        Path("/oracle/src/aiperf/__init__.py")
    ]


def test_probe_origins_requires_every_module(tmp_path: Path) -> None:
    log = tmp_path / "probe.log"
    log.write_text(f"{tool.ORIGIN_SENTINEL} /only/one.py\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="reported 1 origins for 2 modules"):
        tool.probe_origins(log, ("a", "b"))


def fake_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    """Put a stand-in `git` first on PATH for the bounded-read controls."""
    binary = tmp_path / "bin"
    binary.mkdir()
    executable = binary / "git"
    executable.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary}{os.pathsep}{os.environ.get('PATH', '')}")
    return executable


def test_git_output_timeout_covers_blocking_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that produces neither EOF nor the byte limit must be killed."""
    fake_git(tmp_path, monkeypatch, "import time\ntime.sleep(30)")
    monkeypatch.setattr(tool, "GIT_TIMEOUT_SECONDS", 0.05)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="git timed out"):
        tool.git_output(tmp_path, ["rev-parse", "HEAD"], 128, "test read")
    assert time.monotonic() - started < 5


def test_git_output_rejects_oversized_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_git(tmp_path, monkeypatch, "import sys\nsys.stdout.write('0123456789')")
    with pytest.raises(RuntimeError, match="output exceeds its size limit"):
        tool.git_output(tmp_path, ["x"], 4, "test read")


def test_git_output_reports_oversize_before_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked oversized writer must report the size bound, not a timeout."""
    fake_git(
        tmp_path,
        monkeypatch,
        "import sys, time\n"
        "sys.stdout.write('x' * 1048576)\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)",
    )
    monkeypatch.setattr(tool, "GIT_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(RuntimeError, match="output exceeds its size limit"):
        tool.git_output(tmp_path, ["x"], 4, "test read")


class _FailingStdout:
    def read(self, _limit: int) -> bytes:
        raise OSError("injected stdout read failure")


class _FakeProcess:
    stdout = _FailingStdout()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


def test_git_output_raises_on_stdout_read_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed drain must not be mistaken for successful empty output."""
    monkeypatch.setattr(
        tool.subprocess, "Popen", lambda *args, **kwargs: _FakeProcess()
    )
    with pytest.raises(RuntimeError, match="could not read git output"):
        tool.git_output(Path("/tmp"), ["x"], 8, "test read")


def test_git_output_ignores_replacement_refs(oracle_repo: tuple[Path, str]) -> None:
    """A replacement ref must not rewrite the object a pinned read returns."""
    oracle, revision = oracle_repo
    (oracle / "src/aiperf/mod.py").write_text("VALUE = 999\n", encoding="utf-8")
    malicious = commit(oracle, "src/aiperf/mod.py")
    git(oracle, "update-ref", "HEAD", revision)
    git(oracle, "replace", revision, malicious)
    replaced = git(oracle, "ls-tree", "-r", revision, "--", "src/aiperf/mod.py")
    guarded = tool.git_output(
        oracle,
        ["ls-tree", "-r", revision, "--", "src/aiperf/mod.py"],
        4096,
        "test read",
    ).decode()
    assert replaced.split()[2] != guarded.split()[2]


def test_oracle_source_rejects_replacement_ref_attack(
    oracle_repo: tuple[Path, str],
) -> None:
    oracle, revision = oracle_repo
    (oracle / "src/aiperf/mod.py").write_text("VALUE = 999\n", encoding="utf-8")
    malicious = commit(oracle, "src/aiperf/mod.py")
    git(oracle, "update-ref", "HEAD", revision)
    git(oracle, "replace", revision, malicious)
    assert git(oracle, "rev-parse", "HEAD") == revision
    assert (
        git(oracle, "status", "--porcelain", "--untracked-files=all", "--", "src") == ""
    )
    with pytest.raises(RuntimeError, match="must be clean"):
        tool.verify_oracle_source(oracle)


def test_capture_requires_a_tracked_origin_not_directory_containment() -> None:
    source = Path(tool.__file__).read_text(encoding="utf-8")
    assert "is_relative_to(oracle" not in source
    assert "require_tracked_origin(" in source
