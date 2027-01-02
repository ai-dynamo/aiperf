#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own one independent executable snapshot for a complete Linux proof invocation.

This pins bytes/path lifetime, not Cargo build-input freshness. Bare cargo test
remains unpinned. Snapshots are never hardlinks, and crash leftovers are retained,
not age-reaped. Private/read-only files are not same-UID security isolation.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import IO

if __package__:
    from .build_input_freshness import (
        BuildInputGate,
        BuildInputVerdict,
        FreshnessError,
        _pidfd_open,
    )
else:
    # Isolated direct-script invocations exclude the script directory from
    # sys.path. Add only this explicitly selected repository tool directory,
    # never the ambient cwd or an environment-supplied search path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_input_freshness import (
        BuildInputGate,
        BuildInputVerdict,
        FreshnessError,
        _pidfd_open,
    )

LEASE_ENV = "AIPERF_TEST_EXECUTABLE_LEASE"
TOKEN_ENV = "AIPERF_TEST_EXECUTABLE_TOKEN"
MAX_BYTES = 8 * 1024**3
MAX_JSON_LINE = 1024**2
FICLONE = 0x40049409
CLONE_UNAVAILABLE = {
    errno.EXDEV,
    errno.EOPNOTSUPP,
    errno.ENOTTY,
    errno.EINVAL,
    errno.ENOSYS,
}


def identity(info: os.stat_result) -> dict[str, int]:
    return {
        "dev": info.st_dev,
        "ino": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
    }


def _bounded_chunks(handle: IO[bytes], expected_bytes: int):
    """Read exactly the observed size plus at most one overflow-detection byte."""
    if not 0 < expected_bytes <= MAX_BYTES:
        raise ValueError("executable read exceeds the finite byte bound")
    handle.seek(0)
    remaining = expected_bytes
    while remaining:
        chunk = handle.read(min(remaining, 1024**2))
        if not chunk:
            raise ValueError("executable truncated during bounded read")
        remaining -= len(chunk)
        yield chunk
    if handle.read(1):
        raise ValueError("executable grew during bounded read")


def _digest(handle: IO[bytes], expected_bytes: int) -> str:
    digest = hashlib.sha256()
    for chunk in _bounded_chunks(handle, expected_bytes):
        digest.update(chunk)
    return digest.hexdigest()


def _copy(source: IO[bytes], destination: IO[bytes]) -> str:
    import fcntl

    size = os.fstat(source.fileno()).st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError("executable copy exceeds the finite byte bound")
    try:
        fcntl.ioctl(destination.fileno(), FICLONE, source.fileno())
        if os.fstat(destination.fileno()).st_size != size:
            raise ValueError("executable changed during clone")
        return "reflink"
    except OSError as error:
        if error.errno not in CLONE_UNAVAILABLE:
            raise
        # A failed ioctl is not evidence that the destination stayed empty.
        destination.seek(0)
        destination.truncate()
        for chunk in _bounded_chunks(source, size):
            destination.write(chunk)
        return "streamed"


def process_identity(pid: int) -> dict[str, object]:
    """Bind a Linux PID to its boot and start time, never PID existence alone."""
    if sys.platform != "linux" or pid <= 0:
        raise ValueError("executable lifetime ownership currently requires Linux")
    # comm can contain spaces and parentheses; starttime is field 22.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "start_ticks": int(fields[19]),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def producer_provenance(
    command: list[str] | None = None,
    *,
    artifact_log: Path | None = None,
    cwd: Path | None = None,
    freshness_gate: BuildInputVerdict | None = None,
) -> dict[str, object]:
    """Record observed inputs, with explicit unknowns rather than freshness claims."""
    cwd = cwd if cwd is not None else Path.cwd()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True
    )
    lock = cwd / "Cargo.lock"
    record: dict[str, object] = {
        "kind": "cargo-test-artifact" if command else "explicit-source",
        "freshness_claim": "none; source-build freshness requires its own proof",
        "cwd": str(cwd),
        "observed_head": head.stdout.strip() if head.returncode == 0 else None,
        "observed_worktree": ("dirty" if status.stdout else "clean")
        if status.returncode == 0
        else "non-git",
        "cargo_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.is_file()
        else None,
        "producer_argv": command,
        "features": [
            value
            for index, value in enumerate(command or [])
            if value.startswith("--features=")
            or (index > 0 and command[index - 1] == "--features")
            or value in {"--all-features", "--no-default-features"}
        ],
        "artifact_log_sha256": None,
        "producer_receipt": None,
        "build_input_freshness": None,
    }
    if freshness_gate is not None:
        if (
            not isinstance(freshness_gate, BuildInputVerdict)
            or artifact_log is None
            or command is None
        ):
            raise ValueError(
                "snapshot provenance requires a typed verdict bound to this producer log and argv"
            )
        record["build_input_freshness"] = freshness_gate.provenance(
            artifact_log, command, source_root=cwd
        )
    if artifact_log is not None:
        with artifact_log.open("rb") as handle:
            record["artifact_log_sha256"] = hashlib.file_digest(
                handle, "sha256"
            ).hexdigest()
        record["producer_receipt"] = {
            "kind": "owner-cargo-producer",
            "exit_status": 0,
            "command": command,
            "input_revision": record["observed_head"],
            "raw_sha256": record["artifact_log_sha256"],
            "cargo_lock_sha256": record["cargo_lock_sha256"],
        }
    return record


def _pidfd_signal(fd: int, signum: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, signum)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        call = libc.pidfd_send_signal
    except AttributeError as error:
        raise RuntimeError(
            "proof ownership requires Linux pidfd signal support"
        ) from error
    call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    call.restype = ctypes.c_int
    if call(fd, signum, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "signal owned child pidfd")


def _subreaper() -> None:
    # Adopt escaped/orphaned grandchildren so cleanup waits for them too.
    # This invocation is a private harness process, not an application's runtime.
    if sys.platform != "linux":
        raise RuntimeError("snapshot command ownership currently requires Linux")
    fd = _pidfd_open(os.getpid())
    try:
        _pidfd_signal(fd, 0)
    finally:
        os.close(fd)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "enable proof-owner child subreaper")


def _reap_finished_adoptees(command_pid: int) -> None:
    """Reap dead adopted children during a command without stealing its status."""
    children = (
        Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children").read_text().split()
    )
    for raw in children:
        pid = int(raw)
        if pid != command_pid:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)


def _reap_children() -> None:
    """Kill/reap only this private owner's remaining children, using pidfds."""
    deadline = time.monotonic() + 10
    while True:
        try:
            child, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if child:
            continue
        if time.monotonic() >= deadline:
            raise RuntimeError("live descendants remain; retaining executable lease")
        children = (
            Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children").read_text().split()
        )
        for raw in children:
            try:
                fd = _pidfd_open(int(raw))
            except ProcessLookupError:
                continue
            try:
                with contextlib.suppress(ProcessLookupError):
                    _pidfd_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
        # WNOHANG keeps the deadline effective even for an uninterruptible task.
        time.sleep(0.05)


def run_command(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    stdout: IO[bytes] | None = None,
    stderr: int | IO[bytes] | None = None,
    timeout: float | None = None,
    cwd: Path | None = None,
) -> int:
    """Forward cancellation, terminate the owned group, and reap descendants."""
    _subreaper()
    cancellation: list[int] = []
    proc: subprocess.Popen | None = None
    old_handlers = {}

    def forward(signum: int, _frame: object) -> None:
        if not cancellation:
            cancellation.append(signum)
        if proc is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.signal(signum, forward)
    started = time.monotonic()
    cancel_deadline: float | None = None
    try:
        proc = subprocess.Popen(
            command,
            env=env,
            stdout=stdout,
            stderr=stderr,
            cwd=cwd,
            start_new_session=True,
        )
        if cancellation:
            forward(cancellation[0], None)
        while True:
            _reap_finished_adoptees(proc.pid)
            if cancellation and cancel_deadline is None:
                cancel_deadline = time.monotonic() + 5
            expired = timeout is not None and time.monotonic() - started >= timeout
            if expired or (
                cancel_deadline is not None and time.monotonic() >= cancel_deadline
            ):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return 128 + cancellation[0] if cancellation else 124
            try:
                status = proc.wait(timeout=0.1)
                return (
                    128 + cancellation[0]
                    if cancellation
                    else (128 - status if status < 0 else status)
                )
            except subprocess.TimeoutExpired:
                continue
    finally:
        try:
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            _reap_children()
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


class ExecutableSnapshot:
    """Private invocation-owned copy. Explicit cleanup; no destructor GC."""

    def __init__(
        self,
        source: Path,
        *,
        root: Path | None = None,
        producer: dict[str, object] | None = None,
    ) -> None:
        self.source = source.absolute()
        self.directory: Path | None = None
        self.manifest: dict[str, object] = {}
        self.root = root
        self.producer = producer if producer is not None else producer_provenance()
        self.owner = process_identity(os.getpid())
        self.lock: IO[bytes] | None = None

    def __enter__(self) -> ExecutableSnapshot:
        started = time.monotonic()
        fd = os.open(self.source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            with os.fdopen(fd, "rb") as source:
                before = os.fstat(source.fileno())
                if (
                    not stat.S_ISREG(before.st_mode)
                    or not 0 < before.st_size <= MAX_BYTES
                ):
                    raise ValueError(
                        "snapshot source must be a bounded nonempty regular file"
                    )
                if not before.st_mode & 0o111:
                    raise ValueError("snapshot source is not executable")
                self.directory = Path(
                    tempfile.mkdtemp(prefix="aiperf-proof-exe-", dir=self.root)
                )
                # Do not put a lease beneath any mutable Cargo profile directory.
                if self.directory.resolve().is_relative_to(
                    self.source.parent.resolve()
                ):
                    raise ValueError(
                        "snapshot root must be outside the source profile directory"
                    )
                import fcntl

                self.lock = (self.directory / "owner.lock").open("x+b")
                fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_info = os.fstat(self.lock.fileno())
                self.binary = self.directory / self.source.name
                with self.binary.open("x+b") as destination:
                    method = _copy(source, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
                    source_hash = _digest(source, before.st_size)
                    copied_hash = _digest(destination, before.st_size)
                    if copied_hash != source_hash:
                        raise ValueError("snapshot content hash differs from source")
                    if identity(before) != identity(os.fstat(source.fileno())):
                        raise ValueError("snapshot source changed during creation")
                    if identity(before) != identity(self.source.lstat()):
                        raise ValueError(
                            "snapshot source pathname changed during creation"
                        )
                os.chmod(self.binary, 0o555)
                copied = self.binary.lstat()
                if copied.st_size != before.st_size or (
                    copied.st_dev,
                    copied.st_ino,
                ) == (before.st_dev, before.st_ino):
                    raise ValueError(
                        "snapshot must have independent inode and complete content"
                    )
                # Preserve installed-helper behavior without inventing a PATH fallback.
                sibling = self.source.parent / "python"
                if sibling.exists():
                    os.symlink(sibling.absolute(), self.directory / "python")
                self.token = uuid.uuid4().hex
                self.lease = self.directory / "lease.json"
                self.manifest = {
                    "version": 2,
                    "token": self.token,
                    "owner": self.owner,
                    "lock_identity": {"dev": lock_info.st_dev, "ino": lock_info.st_ino},
                    "producer": self.producer,
                    "source": str(self.source),
                    "snapshot": str(self.binary),
                    "source_identity": identity(before),
                    "snapshot_identity": identity(copied),
                    "sha256": source_hash,
                    "copy_method": method,
                    "creation_seconds": time.monotonic() - started,
                }
                with self.lease.open("x", encoding="utf-8") as handle:
                    json.dump(self.manifest, handle, sort_keys=True)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(self.lease, 0o444)
                directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                print(
                    "EXECUTABLE_SNAPSHOT " + json.dumps(self.manifest, sort_keys=True),
                    file=sys.stderr,
                    flush=True,
                )
                return self
        except BaseException:
            if self.directory is not None:
                shutil.rmtree(self.directory)
            if self.lock is not None:
                self.lock.close()
            raise

    def environment(self) -> dict[str, str]:
        return {**os.environ, LEASE_ENV: str(self.lease), TOKEN_ENV: self.token}

    def run(self, command: list[str], *, timeout: float | None = None) -> int:
        expanded = [
            str(self.binary) if argument == "{aiperf}" else argument
            for argument in command
        ]
        return run_command(expanded, env=self.environment(), timeout=timeout)

    def __exit__(self, _kind: object, _value: object, _traceback: object) -> None:
        # No source-path lookup here: the mutable source may intentionally be gone.
        # Retain on uncertain children or mutation instead of deleting live input.
        if (
            process_identity(os.getpid()) != self.owner
            or self.lock is None
            or self.lock.closed
        ):
            raise ValueError(
                "snapshot cleanup is restricted to its exact lifetime owner"
            )
        _reap_children()
        fd = os.open(self.binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            if (
                identity(os.fstat(handle.fileno()))
                != self.manifest["snapshot_identity"]
            ):
                raise ValueError("snapshot identity changed; retaining lease")
            if (
                _digest(handle, self.manifest["snapshot_identity"]["size"])
                != self.manifest["sha256"]
            ):
                raise ValueError("snapshot bytes changed; retaining lease")
            if (
                identity(os.fstat(handle.fileno()))
                != self.manifest["snapshot_identity"]
            ):
                raise ValueError(
                    "snapshot changed during post-chain hash; retaining lease"
                )
            if identity(self.binary.lstat()) != self.manifest["snapshot_identity"]:
                raise ValueError("snapshot pathname changed; retaining lease")
        assert self.directory is not None
        shutil.rmtree(self.directory)
        self.lock.close()
        print("EXECUTABLE_SNAPSHOT_CLEANED " + self.token, file=sys.stderr, flush=True)


def select_cargo_binary(log: Path) -> Path:
    """Select exactly one non-test aiperf artifact from Cargo's own messages."""
    selected: set[Path] = set()
    finished = False
    with log.open("rb") as handle:
        while line := handle.readline(MAX_JSON_LINE + 1):
            if len(line) > MAX_JSON_LINE:
                raise ValueError("Cargo JSON line exceeds bound")
            message = json.loads(line)
            if message.get("reason") == "build-finished":
                finished = message.get("success") is True
            if (
                message.get("reason") == "compiler-artifact"
                and message.get("target", {}).get("name") == "aiperf"
                and "bin" in message.get("target", {}).get("kind", [])
                and message.get("profile", {}).get("test") is False
                and message.get("executable")
            ):
                selected.add(Path(message["executable"]))
    if not finished or len(selected) != 1:
        raise ValueError(
            f"expected completed build and exactly one aiperf executable; found {len(selected)}"
        )
    return selected.pop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--cargo-test", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or bool(args.binary) == args.cargo_test:
        parser.error("choose --binary or --cargo-test and supply a command after --")
    _subreaper()
    binary = args.binary
    producer = producer_provenance()
    if args.cargo_test:
        if command[:2] != ["cargo", "test"]:
            parser.error(
                "--cargo-test requires cargo test with the selected family flags"
            )
        separator = command.index("--") if "--" in command else len(command)
        if "--locked" not in command[:separator]:
            command.insert(2, "--locked")
        build = command[: command.index("--")] if "--" in command else list(command)
        if "--no-run" in build or any(x.startswith("--message-format") for x in build):
            parser.error("the owner manages --no-run and Cargo JSON selection")
        build += ["--no-run", "--message-format=json-render-diagnostics"]
        with (
            BuildInputGate(build) as gate,
            tempfile.TemporaryDirectory(prefix="aiperf-proof-build-") as directory,
        ):
            log = Path(directory) / "cargo-artifacts.jsonl"
            print("SNAPSHOT_BUILD " + json.dumps(build), file=sys.stderr, flush=True)
            before = producer_provenance(build, cwd=gate.root)
            with log.open("wb") as output:
                status = run_command(build, stdout=output)
            # Complete producer output is preserved, not reduced to an artifact line.
            with log.open("rb") as raw:
                shutil.copyfileobj(raw, sys.stdout.buffer)
            sys.stdout.flush()
            if status:
                gate.abort()
                return status
            verdict = gate.producer_completed(log, status)
            producer = producer_provenance(
                build,
                cwd=gate.root,
                artifact_log=log,
                freshness_gate=verdict,
            )
            for field in (
                "cwd",
                "observed_head",
                "observed_worktree",
                "cargo_lock_sha256",
            ):
                if producer[field] != before[field]:
                    raise ValueError(f"producer input changed during build: {field}")
            binary = select_cargo_binary(log)
            with ExecutableSnapshot(binary, producer=producer) as snapshot:
                status = snapshot.run(command)
            if status:
                gate.abort()
            return status
    assert binary is not None
    # An explicit artifact has no invented build-input verdict. Lifetime pinning
    # remains useful while freshness is explicitly unknown.
    with ExecutableSnapshot(binary, producer=producer) as snapshot:
        return snapshot.run(command)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FreshnessError as error:
        print(f"BUILD_INPUT_REFUSED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None
