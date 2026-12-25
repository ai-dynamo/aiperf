# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discriminatory byte/path lifetime and fail-closed snapshot-owner tests."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import native_executable_snapshot as owner

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux invocation owner"
)


def executable(tmp_path: Path) -> Path:
    path = tmp_path / "source" / "aiperf"
    path.parent.mkdir()
    path.write_bytes(b"#!/bin/sh\nprintf pinned\\n\n")
    path.chmod(0o755)
    return path


def test_one_snapshot_survives_source_unlink_across_multiple_legs(
    tmp_path: Path,
) -> None:
    source = executable(tmp_path)
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        pinned = snapshot.binary
        lease = snapshot.lease
        assert source.stat().st_ino != pinned.stat().st_ino
        assert snapshot.manifest["copy_method"] in {"reflink", "streamed"}
        source.unlink()
        assert snapshot.run(["{aiperf}"]) == 0
        assert snapshot.run(["{aiperf}"]) == 0
        assert pinned.exists() and lease.exists()
    assert not pinned.exists() and not lease.exists()


@pytest.mark.parametrize("error", [errno.EOPNOTSUPP, errno.EXDEV, errno.ENOTTY])
def test_clone_unavailable_is_recorded_streamed_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    import fcntl

    def unsupported(*_args: object) -> None:
        raise OSError(error, "injected clone unavailable")

    monkeypatch.setattr(fcntl, "ioctl", unsupported)
    source = executable(tmp_path)
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        assert snapshot.manifest["copy_method"] == "streamed"
        assert snapshot.binary.read_bytes() == source.read_bytes()


def test_unexpected_clone_error_refuses_and_removes_own_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    def denied(*_args: object) -> None:
        raise OSError(errno.EACCES, "injected permission denial")

    monkeypatch.setattr(fcntl, "ioctl", denied)
    source = executable(tmp_path)
    with pytest.raises(OSError), owner.ExecutableSnapshot(source, root=tmp_path):
        pytest.fail("must not consume an unbound copy")
    assert not list(tmp_path.glob("aiperf-proof-exe-*"))
    assert source.exists()


@pytest.mark.parametrize(
    "kind", ["symlink", "fifo", "empty", "directory", "nonexecutable", "oversize"]
)
def test_hostile_source_refused(tmp_path: Path, kind: str) -> None:
    source = tmp_path / "aiperf"
    if kind == "symlink":
        source.symlink_to(executable(tmp_path))
    elif kind == "fifo":
        os.mkfifo(source, 0o755)
    elif kind == "directory":
        source.mkdir()
    else:
        source.write_bytes(b"" if kind == "empty" else b"bytes")
        source.chmod(0o644 if kind == "nonexecutable" else 0o755)
        if kind == "oversize":
            with source.open("r+b") as handle:
                handle.truncate(owner.MAX_BYTES + 1)
    with (
        pytest.raises((OSError, ValueError)),
        owner.ExecutableSnapshot(source, root=tmp_path),
    ):
        pytest.fail("must reject input before consumer")
    assert not list(tmp_path.glob("aiperf-proof-exe-*"))


def test_source_replacement_during_copy_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = executable(tmp_path)
    original = owner._copy

    def replace(source_handle: object, destination: object) -> str:
        method = original(source_handle, destination)
        source.unlink()
        source.write_bytes(b"different")
        source.chmod(0o755)
        return method

    monkeypatch.setattr(owner, "_copy", replace)
    with (
        pytest.raises(ValueError, match="source.*changed"),
        owner.ExecutableSnapshot(source, root=tmp_path),
    ):
        pytest.fail("must reject replaced source")
    assert not list(tmp_path.glob("aiperf-proof-exe-*"))


def test_snapshot_mutation_retains_evidence(tmp_path: Path) -> None:
    source = executable(tmp_path)
    snapshot = owner.ExecutableSnapshot(source, root=tmp_path)
    with pytest.raises(ValueError, match="identity changed"), snapshot:
        snapshot.binary.chmod(0o755)
        snapshot.binary.write_bytes(b"changed")
    assert snapshot.directory is not None and snapshot.directory.exists()
    assert snapshot.lock is not None
    snapshot.lock.close()
    shutil.rmtree(snapshot.directory)


def test_timeout_reaps_child_before_cleanup(tmp_path: Path) -> None:
    source = executable(tmp_path)
    marker = tmp_path / "pid"
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        pinned = snapshot.binary
        status = snapshot.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import os,pathlib,time; pathlib.Path(__import__('sys').argv[1]).write_text(str(os.getpid())); time.sleep(60)",
                str(marker),
            ],
            timeout=1,
        )
        assert status == 124
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)
        assert pinned.exists()
    assert not pinned.exists()


def test_orphaned_detached_grandchild_is_reaped(tmp_path: Path) -> None:
    source = executable(tmp_path)
    marker = tmp_path / "orphan-pid"
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        assert (
            snapshot.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import pathlib,subprocess,sys; p=subprocess.Popen([sys.executable,'-I','-c','import time; time.sleep(60)'],start_new_session=True); pathlib.Path(sys.argv[1]).write_text(str(p.pid))",
                    str(marker),
                ]
            )
            == 0
        )
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)


def test_cargo_selection_requires_completed_unique_artifact(tmp_path: Path) -> None:
    log = tmp_path / "cargo.jsonl"
    artifact = {
        "reason": "compiler-artifact",
        "target": {"name": "aiperf", "kind": ["bin"]},
        "profile": {"test": False},
        "executable": "/exact/debug/aiperf",
    }
    finished = {"reason": "build-finished", "success": True}
    log.write_text(json.dumps(artifact) + "\n" + json.dumps(finished) + "\n")
    assert owner.select_cargo_binary(log) == Path("/exact/debug/aiperf")
    for messages in (
        [],
        [artifact],
        [finished],
        [artifact, {**artifact, "executable": "/different/aiperf"}, finished],
    ):
        log.write_text("".join(json.dumps(message) + "\n" for message in messages))
        with pytest.raises(ValueError):
            owner.select_cargo_binary(log)


def test_native_reexec_barrier_discriminates_mutable_path(tmp_path: Path) -> None:
    # Scratch-only executable: never unlink an actual Cargo product.
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.fail("cc is required for the native self-reexec discriminator")
    source = tmp_path / "reexec.c"
    source.write_text(r"""// SPDX-License-Identifier: Apache-2.0
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <limits.h>
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "child")) { puts("ORIGINAL_CHILD"); return 0; }
    char path[PATH_MAX]; ssize_t n = readlink("/proc/self/exe", path, sizeof(path)-1);
    if (n < 0) return 10; path[n] = 0;
    int fd = open(argv[1], O_WRONLY|O_CREAT|O_EXCL, 0600); if (fd < 0) return 11; close(fd);
    while (access(argv[2], F_OK)) usleep(1000);
    execl(path, path, "child", (char *)0); perror("native child spawn"); return 12;
}
""")
    mutable = tmp_path / "native"
    subprocess.run([compiler, "-o", str(mutable), str(source)], check=True)
    (tmp_path / "source-files").mkdir()
    for pinned in (False, True):
        mutable_source = (
            tmp_path
            / "source-files"
            / ("pinned-source" if pinned else "mutable-source")
        )
        shutil.copy2(mutable, mutable_source)
        ready = tmp_path / f"ready-{pinned}"
        release = tmp_path / f"release-{pinned}"
        snapshot = (
            owner.ExecutableSnapshot(mutable_source, root=tmp_path) if pinned else None
        )
        executable_path = snapshot.__enter__().binary if snapshot else mutable_source
        proc = subprocess.Popen(
            [str(executable_path), str(ready), str(release)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # Bounded barrier, no blind timing assumption about parent startup.
            import time

            deadline = time.monotonic() + 5
            while (
                not ready.exists()
                and proc.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert ready.exists()
            mutable_source.unlink()
            release.touch()
            stdout, stderr = proc.communicate(timeout=5)
            assert proc.returncode == (0 if pinned else 12)
            if pinned:
                assert stdout == b"ORIGINAL_CHILD\n"
            else:
                assert b"No such file or directory" in stderr
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if snapshot:
                snapshot.__exit__(None, None, None)


def test_lexical_cli_executable_sites_are_all_routed() -> None:
    """Check every product executable site while recognizing mock-only provenance."""
    root = Path(__file__).resolve().parents[3]
    needle = re.compile(r'env!\(\s*"CARGO_BIN_EXE_aiperf"\s*\)')
    routed = re.compile(
        r'(?:crate::)?native_executable::binary\(\s*env!\(\s*"CARGO_BIN_EXE_aiperf"\s*\)\s*\)'
    )
    sites = 0
    for source in (root / "crates/aiperf/tests").rglob("*.rs"):
        if source.name == "native_executable_lease.rs":
            continue  # Resolver discrimination deliberately supplies raw Cargo provenance.
        text = source.read_text()
        if source.name == "e2e_mock.rs":
            # One producer identity feeds both lease-routed product spawns and
            # an independently Cargo-owned mock sibling; it is not a raw product spawn.
            binding = 'const CARGO_AIPERF: &str = env!("CARGO_BIN_EXE_aiperf");'
            assert text.count(binding) == 1
            assert len(re.findall(r"\bCARGO_AIPERF\b", text)) == 3
            assert "crate::native_executable::binary(CARGO_AIPERF)" in text
            assert (
                'Path::new(CARGO_AIPERF).with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX))'
                in text
            )
            assert "aiperf_bin().parent()" not in text
            text = text.replace(binding, "")
            sites += 1
        if source.name == "kube_native_surface.rs":
            # Mock provenance is owned by e2e_mock; this helper must delegate
            # rather than reviving a second raw product-binary lookup.
            helper = text.split("fn mock_server_bin()", 1)[1].split("\n    }", 1)[0]
            assert "crate::e2e_mock::mock_server_bin()" in helper
        found = list(needle.finditer(text))
        covered = list(routed.finditer(text))
        assert len(found) == len(covered), source
        sites += len(found)
    assert (
        sites > 0
    )  # Every discovered site is checked above; additions are not failures.
    # The shared helper crate must not resolve the product binary itself: only
    # the package that owns `[[bin]] aiperf` receives CARGO_BIN_EXE_aiperf, so
    # its one routed site lives in crates/aiperf/tests/support/ (scanned above).
    for source in (root / "crates/test-support").rglob("*.rs"):
        assert not needle.search(source.read_text()), source


@pytest.mark.parametrize("filename", ["kube_native_surface.rs", "e2e_mock.rs"])
def test_mock_routing_rejects_extra_raw_product_uses(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    """Mock delegation must not conceal a new raw product spawn."""
    original_read = Path.read_text

    def read_text(path: Path, *args, **kwargs) -> str:
        """Inject an extra raw use in memory, without changing Rust source files."""
        source = original_read(path, *args, **kwargs)
        if path.name != filename:
            return source
        if filename == "kube_native_surface.rs":
            return source + (
                "\nfn unowned_probe() { let _ = std::process::Command::new("
                'env!("CARGO_BIN_EXE_aiperf")).arg("--help").output(); }\n'
            )
        return (
            source
            + '\nfn unowned_probe() { let _ = std::process::Command::new(CARGO_AIPERF).arg("--help").output(); }\n'
        )

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(AssertionError):
        test_lexical_cli_executable_sites_are_all_routed()


def test_indirect_shared_harness_roots_import_the_executable_owner() -> None:
    """Require each discovered shared-harness consumer to import its owner."""
    root = Path(__file__).resolve().parents[3] / "crates/aiperf/tests"
    for name in ("integration", "e2e", "dry_run"):
        source = root / f"{name}.rs"
        text = source.read_text()
        assert "use aiperf_test_support::native_executable;" in text, source


@pytest.mark.parametrize("operation", ["hash", "stream"])
def test_growing_source_is_bounded_during_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    import fcntl
    import io

    monkeypatch.setattr(owner, "MAX_BYTES", 32)

    class Growing(io.BytesIO):
        consumed = 0

        def read(self, size: int = -1) -> bytes:
            assert 0 < size <= 32
            data = super().read(size)
            self.consumed += len(data)
            return data

    growing = Growing(b"x" * 100)
    with pytest.raises(ValueError, match="grew"):
        owner._digest(growing, 32)
    assert growing.consumed == 33
    if operation == "hash":
        return
    source = tmp_path / "growing"
    source.write_bytes(b"x" * 32)

    def unavailable(*_args: object) -> None:
        with source.open("ab") as handle:
            handle.write(b"y" * 100)
        raise OSError(errno.EOPNOTSUPP, "injected growth before fallback")

    monkeypatch.setattr(fcntl, "ioctl", unavailable)
    with source.open("rb") as input_file, (tmp_path / "copy").open("w+b") as output:
        with pytest.raises(ValueError, match="grew"):
            owner._copy(input_file, output)
        output.flush()
        assert output.seek(0, os.SEEK_END) == 32


def test_hash_mismatch_refuses_partial_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = executable(tmp_path)
    original = owner._copy

    def corrupt(input_file: object, destination: object) -> str:
        method = original(input_file, destination)
        destination.seek(0)
        destination.write(b"?")
        return method

    monkeypatch.setattr(owner, "_copy", corrupt)
    with (
        pytest.raises(ValueError, match="hash differs"),
        owner.ExecutableSnapshot(source, root=tmp_path),
    ):
        pytest.fail("cannot publish mismatched bytes")
    assert not list(tmp_path.glob("aiperf-proof-exe-*"))


@pytest.mark.parametrize("exit_status", [0, 7])
def test_command_result_does_not_release_lease_until_context_exit(
    tmp_path: Path, exit_status: int
) -> None:
    source = executable(tmp_path)
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        assert (
            snapshot.run(
                [sys.executable, "-I", "-c", f"raise SystemExit({exit_status})"]
            )
            == exit_status
        )
        assert snapshot.binary.exists() and snapshot.lease.exists()
        assert snapshot.lock is not None and not snapshot.lock.closed
    assert not snapshot.binary.exists()


def test_dead_adoptee_is_reaped_while_its_observer_command_is_running(
    tmp_path: Path,
) -> None:
    source = executable(tmp_path)
    release = tmp_path / "release-orphan"
    grandchild = "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]);\nwhile not p.exists(): time.sleep(0.01)"
    intermediate = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-I','-c',sys.argv[1],sys.argv[2]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); print(p.pid,flush=True)"
    observer = """import os,pathlib,subprocess,sys,time
pid=int(subprocess.check_output([sys.executable,'-I','-c',sys.argv[1],sys.argv[2],sys.argv[3]]))
pathlib.Path(sys.argv[3]).touch()
deadline=time.monotonic()+5
while time.monotonic()<deadline:
    try: os.kill(pid,0)
    except ProcessLookupError:
        print('ADOPTEE_REAPED_WHILE_COMMAND_ACTIVE',flush=True)
        raise SystemExit(0)
    time.sleep(0.01)
raise RuntimeError('dead adoptee remained visible until observer completion')
"""
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        assert (
            snapshot.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    observer,
                    intermediate,
                    grandchild,
                    str(release),
                ],
                timeout=10,
            )
            == 0
        )
        assert snapshot.binary.exists()


def test_owner_lock_and_process_identity_are_bound(tmp_path: Path) -> None:
    import fcntl

    source = executable(tmp_path)
    with owner.ExecutableSnapshot(source, root=tmp_path) as snapshot:
        assert snapshot.manifest["owner"] == owner.process_identity(os.getpid())
        assert snapshot.manifest["version"] == 2
        with (
            (snapshot.directory / "owner.lock").open("rb") as contender,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert snapshot.lock is not None and not snapshot.lock.closed
    assert snapshot.lock.closed


def test_libc_pidfds_preserve_descriptor_authority_without_python_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    fd = owner._pidfd_open(os.getpid())
    try:
        owner._pidfd_signal(fd, 0)
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    "script",
    [
        "native_executable_snapshot.py",
        "cli_suites_nightly.py",
        "cargo_test_suites.py",
    ],
)
def test_isolated_direct_script_imports_owned_siblings_not_ambient_cwd(
    tmp_path: Path, script: str
) -> None:
    marker = tmp_path / "ambient-imported"
    (tmp_path / "build_input_freshness.py").write_text(
        f"from pathlib import Path; Path({str(marker)!r}).touch(); raise RuntimeError('ambient sibling must not load')\n"
    )
    tool = Path(owner.__file__).resolve().with_name(script)
    result = subprocess.run(
        [sys.executable, "-I", str(tool), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()
    assert not marker.exists()


def test_producer_records_artifact_receipt_head_lock_and_features(
    tmp_path: Path,
) -> None:
    log = tmp_path / "producer.jsonl"
    log.write_text('{"reason":"build-finished","success":true}\n')
    command = ["cargo", "test", "--features", "distributed", "--release", "--no-run"]
    record = owner.producer_provenance(command, artifact_log=log)
    assert record["producer_argv"] == command
    assert record["features"] == ["distributed"]
    assert record["observed_head"] is None or len(record["observed_head"]) == 40
    assert len(record["cargo_lock_sha256"]) == 64
    assert len(record["artifact_log_sha256"]) == 64
    assert record["producer_receipt"]["exit_status"] == 0
    assert record["producer_receipt"]["raw_sha256"] == record["artifact_log_sha256"]
    assert record["freshness_claim"].startswith("none;")
    assert (
        record["build_input_freshness"] is None
    )  # successful Cargo alone is not a gate verdict
    assert owner.producer_provenance()["build_input_freshness"] is None


def test_snapshot_consumes_bound_typed_input_verdict_without_inventing_freshness(
    tmp_path: Path,
) -> None:
    from tools.build_input_freshness import BuildInputGate, FreshnessError

    root = tmp_path / "source"
    root.mkdir()
    source = root / "source.rs"
    source.write_text("repository input\n")
    declaration = tmp_path / "manifest.json"
    import hashlib
    import stat

    declaration.write_text(
        json.dumps(
            {
                "head": "fixture-manifest-label",
                "entries": [
                    {
                        "path": "source.rs",
                        "kind": "file",
                        "mode": stat.S_IMODE(source.stat().st_mode),
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    log = tmp_path / "producer.jsonl"
    log.write_text(
        '{"reason":"compiler-artifact","target":{"name":"fixture"}}\n{"reason":"build-finished","success":true}\n'
    )
    command = ["cargo", "test", "--no-run"]
    with BuildInputGate(
        command,
        root=root,
        target=tmp_path / "target",
        context={"fixture": True},
        source_manifest=declaration,
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ) as gate:
        verdict = gate.producer_completed(log, 0)
        record = owner.producer_provenance(
            command, cwd=root, artifact_log=log, freshness_gate=verdict
        )
        assert (
            record["build_input_freshness"]["source_head"] == "fixture-manifest-label"
        )
        assert record["build_input_freshness"]["sha256"] == verdict.sha256
        assert record["freshness_claim"].startswith(
            "none;"
        )  # snapshot scope remains independent
        with pytest.raises(FreshnessError, match="source root"):
            owner.producer_provenance(
                command, cwd=tmp_path, artifact_log=log, freshness_gate=verdict
            )
        with pytest.raises(ValueError, match="typed verdict"):
            owner.producer_provenance(
                command,
                cwd=root,
                artifact_log=log,
                freshness_gate={"verdict": "trust me"},
            )


@pytest.mark.parametrize("signal_number", [signal.SIGINT, signal.SIGTERM])
def test_owner_cancellation_reaps_and_cleans_before_exit(
    tmp_path: Path, signal_number: int
) -> None:
    source = executable(tmp_path)
    marker = tmp_path / "child.pid"
    command = [
        sys.executable,
        "-I",
        str(Path(owner.__file__).resolve()),
        "--binary",
        str(source),
        "--",
        sys.executable,
        "-I",
        "-c",
        "import os,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid()) + '\\n'); time.sleep(60)",
        str(marker),
    ]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        marker_text = ""
        child_pid = None
        while proc.poll() is None and time.monotonic() < deadline:
            with contextlib.suppress(FileNotFoundError):
                marker_text = marker.read_text()
            if marker_text.endswith("\n"):
                child_pid = int(marker_text)
                break
            time.sleep(0.01)
        assert child_pid is not None and child_pid > 0, (
            "child did not publish a complete PID before cancellation: "
            f"owner_returncode={proc.poll()}, marker={marker_text!r}"
        )
        proc.send_signal(signal_number)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 128 + signal_number, (stdout, stderr)
        manifests = [
            json.loads(line.split(" ", 1)[1])
            for line in stderr.decode().splitlines()
            if line.startswith("EXECUTABLE_SNAPSHOT ")
        ]
        assert len(manifests) == 1
        assert not Path(manifests[0]["snapshot"]).exists()
        assert b"EXECUTABLE_SNAPSHOT_CLEANED" in stderr
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


@pytest.mark.parametrize("cargo_flags", [[], ["--locked"], ["--frozen"]])
def test_cargo_owner_locks_build_and_test_without_duplicate_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cargo_flags: list[str]
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    commands: list[list[str]] = []

    def capture(command: list[str], **_kwargs: object) -> int:
        commands.append(list(command))
        return 0

    gate = SimpleNamespace(
        root=tmp_path, producer_completed=lambda *_: None, abort=lambda: None
    )
    monkeypatch.setattr(owner, "BuildInputGate", lambda _: nullcontext(gate))
    monkeypatch.setattr(owner, "_subreaper", lambda: None)
    provenance = dict.fromkeys(
        ("cwd", "observed_head", "observed_worktree", "cargo_lock_sha256"), "fixed"
    )
    monkeypatch.setattr(owner, "producer_provenance", lambda *_, **__: provenance)
    monkeypatch.setattr(owner, "run_command", capture)
    monkeypatch.setattr(owner, "select_cargo_binary", lambda _: tmp_path / "aiperf")
    monkeypatch.setattr(
        owner,
        "ExecutableSnapshot",
        lambda *_, **__: nullcontext(SimpleNamespace(run=capture)),
    )
    # The harness-side --locked must not be mistaken for a Cargo flag.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "snapshot",
            "--cargo-test",
            "--",
            "cargo",
            "test",
            *cargo_flags,
            "--",
            "--locked",
        ],
    )
    assert owner.main() == 0
    assert len(commands) == 2
    for command in commands:
        cargo_args = command[: command.index("--")] if "--" in command else command
        assert cargo_args.count("--locked") == 1
    assert commands[1][-2:] == ["--", "--locked"]
