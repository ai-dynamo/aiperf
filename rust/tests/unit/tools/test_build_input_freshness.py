# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Input-gate decisions, safe metadata repair and real Cargo discrimination."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import build_input_freshness as gate
from tools.repo_layout import REPO_ROOT

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux proof owner")
COMMAND = ["cargo", "test", "--no-run", "--message-format=json-render-diagnostics"]


@pytest.fixture(autouse=True)
def _no_inherited_lease_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test states the declared owner it exercises; never inherit one."""
    monkeypatch.delenv(gate.LEASE_OWNER_ENV, raising=False)


def manifest(root: Path, output: Path) -> None:
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            entries.append(
                {
                    "path": str(path.relative_to(root)),
                    "kind": "file",
                    "mode": stat.S_IMODE(path.stat().st_mode),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    output.write_text(
        json.dumps({"head": "fixture-source-label-not-git", "entries": entries})
    )


@pytest.fixture
def inputs(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "dependency.rs").write_text("pub fn version() -> u32 { 1 }\n")
    (root / "included.json").write_text('{"value":1}\n')
    declared = tmp_path / "source-manifest.json"
    manifest(root, declared)
    return root, tmp_path / "target", declared, tmp_path / "locks"


def owner(inputs, *, context=None):
    root, target, declared, locks = inputs
    return gate.BuildInputGate(
        COMMAND,
        root=root,
        target=target,
        context=context or {"compiler": "fixture"},
        source_manifest=declared,
        lock_root=locks,
        receipt_root=locks.parent / "receipts",
    )


def producer(tmp_path: Path) -> Path:
    log = tmp_path / "cargo.jsonl"
    log.write_text(
        json.dumps(
            {
                "reason": "compiler-artifact",
                "package_id": "fixture",
                "target": {"name": "fixture"},
                "fresh": False,
                "features": [],
            }
        )
        + '\n{"reason":"build-finished","success":true}\n'
    )
    return log


def bless(inputs, tmp_path):
    with owner(inputs) as lease:
        verdict = lease.producer_completed(producer(tmp_path), 0)
    return lease, verdict


@pytest.mark.parametrize("features", [[], ["eval", "otel"], None])
def test_producer_receipt_preserves_resolved_features(inputs, tmp_path, features):
    log = producer(tmp_path)
    messages = [json.loads(line) for line in log.read_text().splitlines()]
    if features is None:
        messages[0].pop("features")
    else:
        messages[0]["features"] = features
    log.write_text("".join(json.dumps(message) + "\n" for message in messages))
    with owner(inputs) as lease:
        verdict = lease.producer_completed(log, 0)
        receipt = json.loads(verdict.path.read_text())
        assert receipt["artifacts"][0]["features"] == features
        assert (
            receipt["producer_log_sha256"]
            == hashlib.sha256(log.read_bytes()).hexdigest()
        )
    assert json.loads((lease.invocation / "final.json").read_text())["verdict"] == (
        "chain-source-verified"
    )


@pytest.mark.parametrize("features", ["eval", [1], [True], {}])
def test_producer_rejects_malformed_resolved_features(inputs, tmp_path, features):
    log = producer(tmp_path)
    messages = [json.loads(line) for line in log.read_text().splitlines()]
    messages[0]["features"] = features
    log.write_text("".join(json.dumps(message) + "\n" for message in messages))
    with (
        pytest.raises(gate.FreshnessError, match="artifact features"),
        owner(inputs) as lease,
    ):
        lease.producer_completed(log, 0)
    assert not (inputs[1] / ".aiperf-proof-inputs/last-success.json").exists()


def test_unknown_cache_refreshes_all_inputs_without_byte_mode_changes(
    inputs, tmp_path, capsys
):
    root, target, _, _ = inputs
    target.mkdir()
    (target / "old-artifact").write_text("preserve foreign cache bytes")
    before = {
        p.name: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode)) for p in root.iterdir()
    }
    lease, verdict = bless(inputs, tmp_path)
    assert lease.record["decision"] == "unknown-adopted-cache"
    assert lease.record["repaired_count"] == 2
    assert len(lease.record["repair_metadata"]) == 2
    assert all(
        row["after"]["mtime_ns"] > lease.record["watermark_ns"]
        for row in lease.record["repair_metadata"]
    )
    assert (
        lease.record["repair_content_digest_unchanged"] == lease.record["source_digest"]
    )
    assert before == {
        p.name: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode)) for p in root.iterdir()
    }
    assert (target / "old-artifact").read_text() == "preserve foreign cache bytes"
    assert verdict.provenance(producer(tmp_path), COMMAND)["input_count"] == 2
    assert (target / ".aiperf-proof-inputs/last-success.json").exists()
    lines = capsys.readouterr().out.splitlines()
    decision_lines = [
        line for line in lines if line.startswith("BUILD_INPUT_DECISION ")
    ]
    assert len(decision_lines) == 1
    assert len(decision_lines[0].encode()) <= gate.MAX_DECISION_STDOUT_BYTES
    summary = json.loads(decision_lines[0].split(" ", 1)[1])
    assert summary["decision"] == "unknown-adopted-cache"
    assert summary["input_count"] == summary["repaired_count"] == 2
    assert summary["source_state"] == "verified-supplied-manifest"
    assert summary["target"] == str(target)
    assert summary["manifest_sha256"] == lease.record["manifest_sha256"]
    assert summary["context_sha256"] == lease.record["context_sha256"]
    assert summary["source_digest"] == lease.record["source_digest"]
    assert (
        not {"repair_metadata", "changed_paths", "repaired_paths", "context"}
        & summary.keys()
    )
    full = json.loads(
        (Path(summary["receipt_directory"]) / "decision.json").read_text()
    )
    assert full["repair_metadata"] == lease.record["repair_metadata"]
    assert full["changed_paths"] == lease.record["changed_paths"]


def test_decision_stdout_is_bounded_for_large_arrays_and_escaped_paths(
    inputs, tmp_path
):
    lease, _ = bless(inputs, tmp_path)
    record = {
        **lease.record,
        "target": "\u0001" * 4096,
        "source_head": "\u0001" * 100_000,
    }
    record["changed_paths"] = ["large-input-" + str(index) for index in range(100_000)]
    record["repair_metadata"] = [
        {"before": {}, "after": {}, "path": name} for name in record["changed_paths"]
    ]
    line = gate._decision_stdout(record, Path("\u0001" * 4096))
    assert len(line.encode()) <= gate.MAX_DECISION_STDOUT_BYTES
    summary = json.loads(line.split(" ", 1)[1])
    assert summary["changed_count"] == 100_000
    assert summary["paths_truncated"] is True
    assert summary["target_sha256"] == gate._sha(record["target"])
    assert "repair_metadata" not in summary
    assert "large-input-99999" not in line


def test_durable_receipts_survive_removal_of_owned_fixture_target(inputs, tmp_path):
    lease, verdict = bless(inputs, tmp_path)
    target = inputs[1]
    assert target.parent == tmp_path and not verdict.path.is_relative_to(target)
    shutil.rmtree(target)  # exact test-owned fixture, never shared/product cache
    assert verdict.path.exists()
    assert Path(json.loads(verdict.path.read_text())["manifest"]).exists()
    assert (
        verdict.provenance(producer(tmp_path), COMMAND)["source_digest"]
        == lease.record["source_digest"]
    )


def test_receipt_root_inside_target_refuses(inputs):
    root, target, supplied, locks = inputs
    with (
        pytest.raises(gate.FreshnessError, match="durable receipts require"),
        gate.BuildInputGate(
            COMMAND,
            root=root,
            target=target,
            context={},
            source_manifest=supplied,
            lock_root=locks,
            receipt_root=target / "receipts",
        ),
    ):
        pytest.fail("target cleanup must not own durable receipts")


def test_same_manifest_context_and_target_reuses_without_touch(inputs, tmp_path):
    bless(inputs, tmp_path)
    before = {p.name: p.stat().st_mtime_ns for p in inputs[0].iterdir()}
    lease, _ = bless(inputs, tmp_path)
    assert lease.record["decision"] == "coherent-reuse"
    assert lease.record["repaired_count"] == 0
    assert before == {p.name: p.stat().st_mtime_ns for p in inputs[0].iterdir()}


@pytest.mark.parametrize("name", ["dependency.rs", "included.json"])
def test_changed_bytes_with_backdated_metadata_refresh_the_input(
    inputs, tmp_path, name
):
    bless(inputs, tmp_path)
    root, _, declaration, _ = inputs
    path = root / name
    old = path.stat().st_mtime_ns
    path.write_text("changed build input\n")
    os.utime(path, ns=(old - 1_000_000, old - 1_000_000))
    manifest(root, declaration)
    lease, _ = bless(inputs, tmp_path)
    assert lease.record["decision"] == "source-metadata-rolled-back"
    assert lease.record["repaired_count"] == 2
    assert name in lease.record["rolled_back_paths"]
    assert path.stat().st_mtime_ns > old
    assert path.read_text() == "changed build input\n"


def test_target_generation_change_conservatively_invalidates(inputs, tmp_path):
    bless(inputs, tmp_path)
    (inputs[1] / "foreign-write").write_text("unexpected other build")
    lease, _ = bless(inputs, tmp_path)
    assert lease.record["decision"] == "target-generation-changed"
    assert lease.record["repaired_count"] == 2
    assert (inputs[1] / "foreign-write").exists()


def test_context_transition_refreshes_all_inputs(inputs, tmp_path):
    bless(inputs, tmp_path)
    with owner(
        inputs, context={"compiler": "other", "features": ["-F", "full"]}
    ) as lease:
        assert lease.record["decision"] == "source-root-or-context-transition"
        assert lease.record["repaired_count"] == 2
        lease.producer_completed(producer(tmp_path), 0)


@pytest.mark.parametrize("unrelated_edit", [False, True])
def test_rolled_back_metadata_is_not_content_coherent_reuse(
    inputs, tmp_path, unrelated_edit
):
    bless(inputs, tmp_path)
    path = inputs[0] / "dependency.rs"
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns - 1_000_000))
    if unrelated_edit:
        (inputs[0] / "included.json").write_text('"unrelated edit"\n')
        manifest(inputs[0], inputs[2])
    lease, _ = bless(inputs, tmp_path)
    assert lease.record["decision"] == "source-metadata-rolled-back"
    assert lease.record["repaired_count"] == 2
    assert lease.record["rolled_back_paths"] == ["dependency.rs"]
    assert path.stat().st_mtime_ns >= before.st_mtime_ns
    reuse, _ = bless(inputs, tmp_path)
    assert reuse.record["decision"] == "coherent-reuse"
    assert reuse.record["repaired_count"] == 0


def test_deleted_input_conservatively_refreshes_survivors(inputs, tmp_path):
    bless(inputs, tmp_path)
    (inputs[0] / "included.json").unlink()
    manifest(inputs[0], inputs[2])
    lease, _ = bless(inputs, tmp_path)
    assert lease.record["removed_paths"] == ["included.json"]
    assert lease.record["repaired_count"] == 1


@pytest.mark.parametrize(
    "kind",
    [
        "future",
        "bad-stamp",
        "symlink-target",
        "input-symlink",
        "unsafe-path",
        "empty-manifest",
    ],
)
def test_ambiguous_inputs_refuse_without_certifying_state(inputs, tmp_path, kind):
    root, target, declared, _ = inputs
    target.mkdir()
    if kind == "future":
        path = target / "future-artifact"
        path.write_text("do not clean")
        future = time.time_ns() + 60_000_000_000
        os.utime(path, ns=(future, future))
    elif kind == "bad-stamp":
        state = target / ".aiperf-proof-inputs"
        state.mkdir(mode=0o700)
        (state / "last-success.json").write_text('{"schema":999}')
    elif kind == "symlink-target":
        target.rmdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        target.symlink_to(outside, target_is_directory=True)
    elif kind == "input-symlink":
        (root / "dependency.rs").unlink()
        (root / "dependency.rs").symlink_to(tmp_path / "outside.rs")
        (tmp_path / "outside.rs").write_text("untouched")
        declared.write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "path": "dependency.rs",
                            "kind": "symlink",
                            "target": str(tmp_path / "outside.rs"),
                        }
                    ]
                }
            )
        )
    elif kind == "unsafe-path":
        declared.write_text(json.dumps({"entries": [{"path": "../outside.rs"}]}))
    else:
        declared.write_text('{"entries":[]}')
    with pytest.raises((gate.FreshnessError, OSError, ValueError)), owner(inputs):
        pytest.fail("must refuse before producer")
    if kind == "future":
        assert (target / "future-artifact").read_text() == "do not clean"


def test_non_git_without_declared_manifest_refuses(inputs):
    root, target, _, locks = inputs
    with (
        pytest.raises(gate.FreshnessError, match="non-Git source requires"),
        gate.BuildInputGate(
            COMMAND,
            root=root,
            target=target,
            context={},
            lock_root=locks,
            receipt_root=locks.parent / "receipts",
        ),
    ):
        pytest.fail("must not invent source provenance")


def test_competing_gate_refuses_source_target_lock(inputs):
    with (
        owner(inputs),
        pytest.raises(gate.FreshnessError, match="already held"),
        owner(inputs),
    ):
        pytest.fail("must not overlap source or target ownership")


_HOLDER_SCRIPT = """
import os, pathlib, sys, time

# Load the gate module itself, not the `tools` package: the holder runs under
# `-I`, which ignores the caller's PYTHONPATH, and `tools/__init__.py` imports
# the console-only `rich` dependency that has nothing to do with lease custody.
sys.path.insert(0, os.path.join(os.environ["GATE_REPO_ROOT"], "tools"))
import build_input_freshness as gate

gate.BuildInputGate(
    ["cargo", "test", "--no-run"],
    root=pathlib.Path(os.environ["GATE_ROOT"]),
    target=pathlib.Path(os.environ["GATE_TARGET"]),
    context={"compiler": "fixture"},
    source_manifest=pathlib.Path(os.environ["GATE_MANIFEST"]),
    lock_root=pathlib.Path(os.environ["GATE_LOCKS"]),
    receipt_root=pathlib.Path(os.environ["GATE_RECEIPTS"]),
).__enter__()
pathlib.Path(os.environ["GATE_PID_FILE"]).write_text(str(os.getpid()))
time.sleep(600)
"""


def _lease_holder_is_gone(pid: int) -> bool:
    """A zombie has already exited, so its descriptors and leases are released."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return True
    return state == "Z"


def test_lease_holder_cannot_outlive_the_step_that_owns_it(inputs, tmp_path):
    """A killed proof step must not leave source/target custody held.

    A runner step timeout kills only the step's own process, so `make` and the
    proof harness survive as orphans. The harness holds both exclusive leases,
    so an orphan fails every later proof step in the job with
    BUILD_INPUT_REFUSED instead of reporting its own result.
    The lease holder must therefore die with the process that owns it.
    """
    root, target, declared, locks = inputs
    pid_file = tmp_path / "holder.pid"
    environment = {
        **os.environ,
        "GATE_REPO_ROOT": str(Path(gate.__file__).resolve().parents[1]),
        "GATE_ROOT": str(root),
        "GATE_TARGET": str(target),
        "GATE_MANIFEST": str(declared),
        "GATE_LOCKS": str(locks),
        "GATE_RECEIPTS": str(locks.parent / "receipts"),
        "GATE_PID_FILE": str(pid_file),
    }
    # An intermediate shell stands in for the step's own process: killing it
    # orphans the holder exactly as a runner step timeout does.
    step = subprocess.Popen(
        [
            "bash",
            "-c",
            f"{shlex.quote(sys.executable)} -I -c {shlex.quote(_HOLDER_SCRIPT)} & wait",
        ],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    holder: int | None = None
    try:
        deadline = time.monotonic() + 30
        while (
            not pid_file.exists()
            and step.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert pid_file.exists(), "the lease holder never took the lease"
        holder = int(pid_file.read_text())

        step.kill()
        step.wait(timeout=10)

        deadline = time.monotonic() + 30
        while True:
            try:
                with owner(inputs):
                    break
            except gate.FreshnessError:
                if time.monotonic() >= deadline:
                    pytest.fail(
                        "the lease holder outlived the step that owns it and kept "
                        "source/target custody"
                    )
                time.sleep(0.05)
        assert _lease_holder_is_gone(holder)
    finally:
        if step.poll() is None:
            step.kill()
        step.wait()
        if holder is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(holder, signal.SIGKILL)


@pytest.fixture
def process_watch(monkeypatch):
    """Exercise acquisition with real pollable FDs, but no signal-sending thread."""
    reader, writer = os.pipe()
    opened = []
    live = set()
    threads = []
    real_close = os.close

    def open_pidfd(pid):
        opened.append(pid)
        fd = os.dup(reader)
        live.add(fd)
        return fd

    def close(fd):
        live.discard(fd)
        real_close(fd)

    class Thread:
        def __init__(self, **kwargs):
            threads.append(kwargs)

        def start(self):
            pass

    monkeypatch.setattr(gate, "_lease_watch", None)
    # Replace acquisition seams, not the os module: a pre-existing live watch
    # must retain its real getpid/kill cancellation path throughout this fixture.
    monkeypatch.setattr(gate, "_pidfd_open", open_pidfd)
    monkeypatch.setattr(gate.os, "close", close)
    monkeypatch.setattr(
        gate, "threading", SimpleNamespace(Thread=Thread, Lock=threading.Lock)
    )
    try:
        yield SimpleNamespace(opened=opened, live=live, threads=threads, writer=writer)
    finally:
        for fd in live:
            real_close(fd)
        real_close(reader)
        real_close(writer)


def test_arm_lease_lifetime_refuses_an_owner_that_died_before_it_armed(
    monkeypatch, process_watch
):
    """Refuse reparenting between owner capture and pidfd acquisition."""
    reads: list[int] = []

    def owner_then_reaper() -> int:
        reads.append(len(reads))
        return 4242 if len(reads) == 1 else 1

    monkeypatch.setattr(gate.os, "getppid", owner_then_reaper)
    with pytest.raises(gate.FreshnessError, match="owner exited"):
        gate.arm_lease_lifetime()
    assert len(reads) == 2
    assert process_watch.live == set()
    assert process_watch.threads == []


def test_arm_lease_lifetime_refuses_an_already_reparented_owner(
    monkeypatch, process_watch
):
    monkeypatch.setattr(gate.os, "getppid", lambda: 1)
    with pytest.raises(gate.FreshnessError, match="owner exited"):
        gate.arm_lease_lifetime()
    assert process_watch.opened == []


def test_arm_lease_lifetime_accepts_a_live_owner(monkeypatch, process_watch):
    """Repeated arms retain one daemon thread and one owned descriptor."""
    monkeypatch.setattr(gate.os, "getppid", lambda: 4242)
    gate.arm_lease_lifetime()
    gate.arm_lease_lifetime()
    assert process_watch.opened == [4242]
    assert len(process_watch.live) == len(process_watch.threads) == 1
    assert process_watch.threads[0]["daemon"] is True


def test_arm_lease_lifetime_refuses_a_declared_owner_that_is_already_gone(
    monkeypatch, process_watch
):
    """A subreaper adoption must not silently replace an explicitly stated owner."""
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "4242")
    monkeypatch.setattr(gate.os, "getppid", lambda: 7777)
    with pytest.raises(gate.FreshnessError, match="owner exited"):
        gate.arm_lease_lifetime()
    assert process_watch.opened == []


def test_arm_lease_lifetime_accepts_a_declared_owner_that_is_present(
    monkeypatch, process_watch
):
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "4242")
    monkeypatch.setattr(gate.os, "getppid", lambda: 4242)
    gate.arm_lease_lifetime()
    assert process_watch.opened == [4242]


def test_arm_lease_lifetime_accepts_a_declared_container_entrypoint_owner(
    monkeypatch, process_watch
):
    """An explicitly declared PID 1 is an owner, not an inferred orphan reaper."""
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "1")
    monkeypatch.setattr(gate.os, "getppid", lambda: 1)
    gate.arm_lease_lifetime()
    assert process_watch.opened == [1]


def test_arm_lease_lifetime_rejects_a_malformed_declared_owner(
    monkeypatch, process_watch
):
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "not-a-pid")
    with pytest.raises(gate.FreshnessError, match="decimal process id"):
        gate.arm_lease_lifetime()
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "0")
    with pytest.raises(gate.FreshnessError, match="positive process id"):
        gate.arm_lease_lifetime()
    assert process_watch.opened == []


def test_arm_lease_lifetime_accepts_an_explicit_owner_argument(
    monkeypatch, process_watch
):
    monkeypatch.setattr(gate.os, "getppid", lambda: 4242)
    gate.arm_lease_lifetime(4242)
    with pytest.raises(gate.FreshnessError, match="owner exited"):
        gate.arm_lease_lifetime(9)
    assert process_watch.opened == [4242]


def test_arm_lease_lifetime_refuses_a_readable_pidfd(monkeypatch, process_watch):
    """A dead owner must be refused even before reparenting is visible."""
    monkeypatch.setattr(gate.os, "getppid", lambda: 4242)
    os.write(process_watch.writer, b"owner exited")
    with pytest.raises(gate.FreshnessError, match="owner exited"):
        gate.arm_lease_lifetime()
    assert process_watch.live == set()
    assert process_watch.threads == []


@pytest.mark.parametrize("code", [errno.ENOSYS, errno.EPERM, errno.ESRCH])
def test_arm_lease_lifetime_preserves_pidfd_errno(monkeypatch, process_watch, code):
    def unavailable(_pid):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(gate.os, "getppid", lambda: 4242)
    monkeypatch.setattr(gate, "_pidfd_open", unavailable)
    message = "owner exited" if code == errno.ESRCH else "via pidfd"
    with pytest.raises(gate.FreshnessError, match=message) as caught:
        gate.arm_lease_lifetime()
    assert f"errno {errno.errorcode[code]} ({code})" in str(caught.value)
    assert process_watch.live == set()
    assert process_watch.threads == []


def test_real_pidfd_libc_fallback_without_python_binding(monkeypatch):
    """The real Linux interpreter can omit os.pidfd_open without losing support."""
    monkeypatch.delattr(gate.os, "pidfd_open", raising=False)
    fd = gate._pidfd_open(os.getpid())
    try:
        assert f"Pid:\t{os.getpid()}\n" in Path(f"/proc/self/fdinfo/{fd}").read_text()
    finally:
        os.close(fd)


@pytest.mark.parametrize("code", [errno.ENOSYS, errno.EPERM, errno.ESRCH])
def test_pidfd_libc_fallback_preserves_errno(monkeypatch, code):
    class Call:
        def __call__(self, pid, flags):
            assert (pid, flags) == (4242, 0)
            gate.ctypes.set_errno(code)
            return -1

    monkeypatch.delattr(gate.os, "pidfd_open", raising=False)
    monkeypatch.setattr(
        gate.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(pidfd_open=Call())
    )
    with pytest.raises(OSError) as caught:
        gate._pidfd_open(4242)
    assert caught.value.errno == code


def test_pidfd_missing_libc_symbol_reports_enosys(monkeypatch):
    monkeypatch.delattr(gate.os, "pidfd_open", raising=False)
    monkeypatch.setattr(gate.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace())
    with pytest.raises(OSError) as caught:
        gate._pidfd_open(4242)
    assert caught.value.errno == errno.ENOSYS


def test_live_watcher_survives_acquisition_test_doubles(monkeypatch, process_watch):
    assert gate.os is os
    delivered = []
    monkeypatch.setattr(gate.os, "kill", lambda pid, sig: delivered.append((pid, sig)))
    fd = gate._pidfd_open(4242)
    readiness = gate.select.poll()
    readiness.register(fd, gate.select.POLLIN)
    watcher = threading.Thread(target=gate._watch_owner_process, args=(fd, readiness))
    watcher.start()
    assert watcher.is_alive()
    os.write(process_watch.writer, b"owner exited")
    watcher.join(timeout=2)
    assert not watcher.is_alive()
    assert delivered == [(os.getpid(), signal.SIGTERM)]
    assert process_watch.live == set()


@pytest.mark.parametrize(
    "entrypoint", ["ci_e2e_artifact", "native_executable_snapshot"]
)
@pytest.mark.parametrize("code", [errno.ENOSYS, errno.EPERM, errno.ESRCH])
def test_pidfd_errno_reaches_real_cli_boundaries(inputs, tmp_path, entrypoint, code):
    root, target, declared, locks = inputs
    tools = Path(gate.__file__).resolve().parent
    bootstrap = r"""
import errno, os, pathlib, runpy, sys
sys.path.insert(0, sys.argv[1])
import build_input_freshness as gate
original_open = gate._pidfd_open
code = int(sys.argv[3])
def unavailable_owner(pid):
    if pid == os.getpid():
        return original_open(pid)  # The snapshot's own subreaper capability probe.
    raise OSError(code, os.strerror(code))
gate._pidfd_open = unavailable_owner
original_gate = gate.BuildInputGate
base = pathlib.Path(sys.argv[4])
gate.BuildInputGate = lambda *_args, **_kwargs: original_gate(
    ["cargo", "test"], root=base / "repo", target=base / "target",
    context={"compiler": "fixture"}, source_manifest=base / "source-manifest.json",
    lock_root=base / "locks", receipt_root=base / "receipts")
entrypoint = sys.argv[2]
script = pathlib.Path(sys.argv[1]) / (entrypoint + ".py")
sys.argv = [str(script)] + (["build", "--out", str(base / "bundle")]
    if entrypoint == "ci_e2e_artifact" else ["--cargo-test", "--", "cargo", "test"])
runpy.run_path(str(script), run_name="__main__")
"""
    assert (root, target, declared, locks) == (
        tmp_path / "repo",
        tmp_path / "target",
        tmp_path / "source-manifest.json",
        tmp_path / "locks",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            bootstrap,
            str(tools),
            entrypoint,
            str(code),
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert "BUILD_INPUT_REFUSED:" in result.stderr
    assert f"errno {errno.errorcode[code]} ({code})" in result.stderr
    if code == errno.ESRCH:
        assert "owner exited" in result.stderr


def test_arm_lease_lifetime_is_a_noop_off_linux(monkeypatch, process_watch):
    monkeypatch.setattr(gate.sys, "platform", "win32")
    monkeypatch.setenv(gate.LEASE_OWNER_ENV, "not-a-pid")
    gate.arm_lease_lifetime()
    assert process_watch.opened == []
    assert process_watch.threads == []


@pytest.mark.parametrize(
    "reason", ["build-failed", "aborted", "empty-artifacts", "mutated-source"]
)
def test_failure_never_replaces_successful_stamp(inputs, tmp_path, reason):
    bless(inputs, tmp_path)
    stamp = inputs[1] / ".aiperf-proof-inputs/last-success.json"
    before = stamp.read_bytes()
    if reason in {"build-failed", "empty-artifacts", "mutated-source"}:
        with pytest.raises((gate.FreshnessError, ValueError)), owner(inputs) as lease:
            log = producer(tmp_path)
            if reason == "empty-artifacts":
                log.write_text('{"reason":"build-finished","success":true}\n')
            if reason == "mutated-source":
                (inputs[0] / "dependency.rs").write_text("changed during compilation")
            lease.producer_completed(log, 101 if reason == "build-failed" else 0)
    else:
        with owner(inputs) as lease:
            lease.producer_completed(producer(tmp_path), 0)
            lease.abort()
    assert stamp.read_bytes() == before


@pytest.mark.parametrize(
    "mutation", ["receipt", "log", "argv", "source-root", "manifest"]
)
def test_snapshot_cannot_consume_unbound_freshness_verdict(inputs, tmp_path, mutation):
    _, verdict = bless(inputs, tmp_path)
    log = producer(tmp_path)
    command = COMMAND
    if mutation == "receipt":
        verdict.path.write_text("{}")
    elif mutation == "log":
        log.write_text("unrelated producer")
    elif mutation == "argv":
        command = [*COMMAND, "--features", "other"]
    elif mutation == "manifest":
        record = json.loads(verdict.path.read_text())
        Path(record["manifest"]).write_text("{}")
    with pytest.raises(gate.FreshnessError):
        verdict.provenance(
            log,
            command,
            source_root=tmp_path if mutation == "source-root" else inputs[0],
        )


@pytest.mark.parametrize("subcommand", ["build", "test", "check", "clippy"])
def test_context_resolves_cli_config_and_short_features_without_building(
    tmp_path, monkeypatch, subcommand
):
    from types import SimpleNamespace

    root = tmp_path / "source"
    root.mkdir()
    calls = []

    def metadata(argv, **_kwargs):
        calls.append(argv)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "workspace_root": str(root),
                    "target_directory": str(tmp_path / "actual-target"),
                    "packages": [{"manifest_path": str(root / "Cargo.toml")}],
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(gate.subprocess, "run", metadata)
    monkeypatch.setattr(
        gate.subprocess,
        "check_output",
        lambda *_args, **_kwargs: "fixture tool identity",
    )
    command = [
        "cargo",
        subcommand,
        "-F",
        "full",
        "--no-default-features",
        "--config",
        "build.target-dir='actual-target'",
        "--profile",
        "release",
        "--target=x86_64-unknown-linux-gnu",
        "--locked",
        "--no-run" if subcommand == "test" else "--lib",
    ]
    actual_root, target, context = gate._cargo_context(command, root)
    assert actual_root == root and target == tmp_path / "actual-target"
    assert context["configuration"] == [
        "-F",
        "full",
        "--no-default-features",
        "--profile",
        "release",
        "--target=x86_64-unknown-linux-gnu",
    ]
    assert calls == [
        [
            "cargo",
            "metadata",
            "--no-deps",
            "--locked",
            "--format-version",
            "1",
            "--config",
            "build.target-dir='actual-target'",
        ]
    ]
    assert "build.target-dir" not in json.dumps(
        context
    )  # config content is digest-bound, not leaked


@pytest.mark.parametrize(
    "command", [[], ["cargo"], ["cargo", "run"], ["cargo", "install"]]
)
def test_context_rejects_unsupported_producers_before_metadata(
    tmp_path, monkeypatch, command
):
    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("unsupported producer reached metadata"),
    )
    with pytest.raises(
        gate.FreshnessError, match="requires cargo build, test, check or clippy"
    ):
        gate._cargo_context(command, tmp_path)


def test_build_producer_receipt_binds_full_command(inputs, tmp_path):
    root, target, declared, locks = inputs
    command = [
        "cargo",
        "build",
        "-p",
        "fixture",
        "--bin",
        "fixture",
        "--features=full",
        "--profile=release",
        "--target=x86_64-unknown-linux-gnu",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]
    with gate.BuildInputGate(
        command,
        root=root,
        target=target,
        context={"compiler": "fixture"},
        source_manifest=declared,
        lock_root=locks,
        receipt_root=tmp_path / "receipts",
    ) as lease:
        log = producer(tmp_path)
        verdict = lease.producer_completed(log, 0)
        assert json.loads(verdict.path.read_text())["command_sha256"] == gate._sha(
            command
        )
        assert (
            verdict.provenance(log, command)["source_digest"]
            == (lease.record["source_digest"])
        )
        with pytest.raises(gate.FreshnessError, match="does not bind"):
            verdict.provenance(log, [arg for arg in command if arg != "--locked"])


def test_environment_change_after_preparation_refuses_stamp(
    inputs, tmp_path, monkeypatch
):
    context = {"environment_hashes": gate._environment_hashes()}
    with (
        pytest.raises(gate.FreshnessError, match="configuration/environment"),
        owner(inputs, context=context) as lease,
    ):
        monkeypatch.setenv("RUSTFLAGS", "--cfg changed_after_prepare")
        lease.producer_completed(producer(tmp_path), 0)
    assert not (inputs[1] / ".aiperf-proof-inputs/last-success.json").exists()


@pytest.mark.skipif(
    os.environ.get("AIPERF_TEST_BUILD_FRESHNESS_CARGO") != "1",
    reason="explicit remote real-Cargo proof leg",
)
def test_real_cargo_backdated_dependency_control_and_gate(tmp_path):
    """Reproduce stale dependency API in scratch only, never product artifacts."""
    if shutil.which("cargo") is None:
        pytest.fail("Cargo required for selected discriminator")
    root = tmp_path / "source"
    (root / "dependency/src").mkdir(parents=True)
    (root / "consumer/src").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers=["dependency","consumer"]\nresolver="2"\n'
    )
    (root / "dependency/Cargo.toml").write_text(
        '[package]\nname="freshness_dependency"\nversion="0.0.0"\nedition="2024"\n'
    )
    (root / "consumer/Cargo.toml").write_text(
        '[package]\nname="freshness_consumer"\nversion="0.0.0"\nedition="2024"\n[dependencies]\nfreshness_dependency={path="../dependency"}\n'
    )
    dependency = root / "dependency/src/lib.rs"
    consumer = root / "consumer/src/lib.rs"
    dependency.write_text("pub fn old_api() -> u32 { 1 }\n")
    consumer.write_text("pub fn check() -> u32 { freshness_dependency::old_api() }\n")
    target = tmp_path / "target"
    command = [
        "cargo",
        "test",
        "--offline",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    env = {**os.environ, "CARGO_TARGET_DIR": str(target), "RUSTC_WRAPPER": ""}
    env.pop("RUSTFLAGS", None)
    first = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    original_time = dependency.stat().st_mtime_ns
    dependency.write_text("pub fn new_api() -> u32 { 2 }\n")
    os.utime(dependency, ns=(original_time - 1_000_000, original_time - 1_000_000))
    consumer.write_text("pub fn check() -> u32 { freshness_dependency::new_api() }\n")
    control = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    print("UNGATED_CONTROL_EXIT", control.returncode)
    print(control.stdout + control.stderr)
    assert control.returncode != 0 and "new_api" in control.stderr, (
        "this Cargo/config did not discriminate stale reuse; do not claim repair"
    )
    supplied = tmp_path / "manifest.json"
    manifest(root, supplied)
    body = dependency.read_bytes()
    with gate.BuildInputGate(
        command,
        root=root,
        target=target,
        context={"fixture": "real-cargo"},
        source_manifest=supplied,
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ) as lease:
        log = tmp_path / "producer.jsonl"
        with log.open("w") as output:
            rebuilt = subprocess.run(
                command,
                cwd=root,
                env=env,
                stdout=output,
                stderr=subprocess.PIPE,
                text=True,
            )
        print("GATED_PRODUCER_EXIT", rebuilt.returncode)
        print(log.read_text() + rebuilt.stderr)
        assert rebuilt.returncode == 0
        artifacts = [json.loads(line) for line in log.read_text().splitlines()]
        dependency_units = [
            m
            for m in artifacts
            if m.get("reason") == "compiler-artifact"
            and m.get("target", {}).get("name") == "freshness_dependency"
        ]
        assert dependency_units and all(m["fresh"] is False for m in dependency_units)
        lease.producer_completed(log, rebuilt.returncode)
        assert dependency.read_bytes() == body
    assert (target / ".aiperf-proof-inputs/last-success.json").exists()
    print(
        "REAL_CARGO_DISCRIMINATOR: ungated stale API failure; gated dependency recompiles; source bytes preserved"
    )


@pytest.mark.skipif(
    os.environ.get("AIPERF_TEST_BUILD_FRESHNESS_CARGO") != "1",
    reason="explicit remote real-Cargo proof leg",
)
@pytest.mark.parametrize("unrelated_edit", [False, True])
def test_real_cargo_rollback_rebuilds_unselected_family(
    tmp_path, monkeypatch, unrelated_edit
):
    root = tmp_path / "source"
    (root / "tests").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname="rollback_families"\nversion="0.0.0"\nedition="2024"\n'
    )
    common = root / "tests/common.rs"
    common.write_text("pub fn generation() -> u32 { 1 }\n")
    for family in ("x", "y"):
        (root / f"tests/{family}.rs").write_text(
            "mod common; #[test] fn generation() { assert_eq!(common::generation(), 2); }\n"
        )
    (root / "README.md").write_text("initial docs\n")
    target = tmp_path / "target"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(target))
    monkeypatch.setenv("RUSTC_WRAPPER", "")
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    command = [
        "cargo",
        "test",
        "--offline",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    control = subprocess.run(command, cwd=root, capture_output=True)
    assert control.returncode == 0, control.stderr
    old = common.stat().st_mtime_ns
    declared = tmp_path / "manifest.json"

    def build(family):
        manifest(root, declared)
        selected = [*command, "--test", family]
        with gate.BuildInputGate(
            selected,
            cwd=root,
            source_manifest=declared,
            lock_root=tmp_path / "locks",
            receipt_root=tmp_path / "receipts",
        ) as lease:
            log = tmp_path / f"{family}.jsonl"
            with log.open("wb") as output:
                result = subprocess.run(
                    selected, cwd=root, stdout=output, stderr=subprocess.PIPE
                )
            assert result.returncode == 0, result.stderr
            lease.producer_completed(log, result.returncode)
            artifacts = [json.loads(line) for line in log.read_text().splitlines()]
            units = [
                row
                for row in artifacts
                if row.get("reason") == "compiler-artifact"
                and row["target"]["name"] == family
            ]
            assert len(units) == 1
            assert units[0]["fresh"] is False
            execution = subprocess.run([units[0]["executable"]], capture_output=True)
            assert execution.returncode == 0, execution.stdout + execution.stderr
            return lease

    common.write_text("pub fn generation() -> u32 { 2 }\n")
    os.utime(common, ns=(old - 1_000_000, old - 1_000_000))
    build("x")
    repaired = common.stat().st_mtime_ns
    os.utime(common, ns=(old - 1_000_000, old - 1_000_000))
    if unrelated_edit:
        (root / "README.md").write_text("unrelated docs edit\n")
    lease = build("y")
    assert lease.record["decision"] == "source-metadata-rolled-back"
    assert lease.record["repaired_count"] == 6
    assert common.stat().st_mtime_ns >= repaired
    assert common.read_text() == "pub fn generation() -> u32 { 2 }\n"
    print(
        "ROLLBACK_REAL_CARGO_POSITIVE",
        unrelated_edit,
        "family_y_rebuilt_and_executed",
        lease.record["rolled_back_paths"],
    )


def test_environment_excludes_credentials_and_make_filters(monkeypatch):
    baseline = gate._environment_hashes()
    secrets = {
        "CARGO_REGISTRIES_PRIVATE_TOKEN": "registry-secret-sentinel",
        "CARGO_HTTP_PROXY": "https://user:proxy-secret-sentinel@example.invalid",
        "CC_AUTH_TOKEN": "compiler-secret-sentinel",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CARGO_TEST", "cargo test unrelated-filter")
    hashes = gate._environment_hashes()
    assert hashes == baseline
    output = json.dumps(hashes)
    assert all(
        value not in output and hashlib.sha256(value.encode()).hexdigest() not in output
        for value in secrets.values()
    )
    monkeypatch.setenv("CARGO_BUILD_RUSTFLAGS", "--cfg actual_cargo_build_setting")
    cargo_hashes = gate._environment_hashes()
    assert (
        cargo_hashes["CARGO_BUILD_RUSTFLAGS"]
        == hashlib.sha256(b"--cfg actual_cargo_build_setting").hexdigest()
    )
    monkeypatch.setenv("RUSTFLAGS", "--cfg actual_build_setting")
    assert gate._environment_hashes() != cargo_hashes


def test_supplied_manifest_checks_excluded_fixture_packages(inputs):
    root, _, declared, _ = inputs
    fixture = root / "tests/fixtures/declaration-extension"
    fixture.mkdir(parents=True)
    (fixture / "Cargo.toml").write_text('[package]\nname="fixture"\nversion="0.0.0"\n')
    manifest(root, declared)
    (fixture / "build.rs").write_text("fn main() {}\n")
    with (
        pytest.raises(gate.FreshnessError, match="unmanifested build-facing input"),
        owner(inputs),
    ):
        pytest.fail("retained excluded-package build input must refuse")


def test_linked_user_config_binds_link_target_and_contents(tmp_path, monkeypatch):
    home = tmp_path / "cargo-home"
    home.mkdir()
    real = tmp_path / "dotfiles/config.toml"
    real.parent.mkdir()
    real.write_text("[build]\njobs=2\n")
    config = home / "config.toml"
    config.symlink_to(real)
    monkeypatch.setenv("CARGO_HOME", str(home))
    before = gate._config_hashes(tmp_path)
    row = before[str(config)]
    assert row["resolved"] == str(real) and row["link"] == str(real)
    assert row["sha256"] == hashlib.sha256(real.read_bytes()).hexdigest()
    real.write_text("[build]\njobs=3\n")
    assert gate._config_hashes(tmp_path) != before


@pytest.mark.skipif(
    os.environ.get("AIPERF_TEST_BUILD_FRESHNESS_CARGO") != "1",
    reason="explicit remote real-Git/Cargo proof leg",
)
@pytest.mark.parametrize(
    "dirty_state", ["deleted", "renamed", "linked-config", "nested-checkout"]
)
def test_real_git_mode_dirty_states_are_classified(tmp_path, monkeypatch, dirty_state):
    # Reuse the real signed source HEAD without manufacturing fixture commits.
    # The tiny index/working tree is explicitly dirty relative to that HEAD.
    source = Path(gate.__file__).resolve().parents[1]
    root = tmp_path / "source"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", "--", str(REPO_ROOT), str(root)],
        check=True,
        capture_output=True,
    )
    (root / "src").mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname="git_mode_fixture"\nversion="0.0.0"\nedition="2024"\n'
    )
    (root / "src/lib.rs").write_text(
        "#[test] fn real_git_mode() { assert_eq!(2 + 2, 4); }\n"
    )
    (root / "NOTES.md").write_text("tracked auxiliary notes\n")
    monkeypatch.delenv(gate.MANIFEST_ENV, raising=False)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "target"))
    monkeypatch.setenv("RUSTC_WRAPPER", "")
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    subprocess.run(
        ["cargo", "generate-lockfile", "--offline"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "add", "Cargo.toml", "Cargo.lock", "src/lib.rs", "NOTES.md"],
        cwd=root,
        check=True,
    )
    if dirty_state == "deleted":
        (root / "NOTES.md").unlink()
    elif dirty_state == "renamed":
        (root / "NOTES.md").rename(root / "RENAMED.md")
    elif dirty_state == "linked-config":
        home = tmp_path / "cargo-home"
        home.mkdir()
        real = tmp_path / "dotfile-config.toml"
        real.write_text("[build]\njobs=1\n")
        (home / "config.toml").symlink_to(real)
        monkeypatch.setenv("CARGO_HOME", str(home))
    else:
        nested = root / "reference/other"
        nested.mkdir(parents=True)
        subprocess.run(
            ["git", "init", "--", str(nested)], check=True, capture_output=True
        )
        (nested / "README.md").write_text("untracked auxiliary checkout\n")
        tool = source / "tools/native_executable_snapshot.py"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                str(tool),
                "--cargo-test",
                "--",
                "cargo",
                "test",
                "--offline",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert (
            "BUILD_INPUT_REFUSED:" in result.stderr
            and "ignore auxiliary checkouts" in result.stderr
        )
        assert (
            "Traceback" not in result.stderr and "SNAPSHOT_BUILD" not in result.stderr
        )
        print(
            "REAL_GIT_MODE_CLASSIFIED",
            dirty_state,
            "actionable-refusal",
            result.returncode,
        )
        return
    command = [
        "cargo",
        "test",
        "--offline",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    with gate.BuildInputGate(
        command,
        cwd=root,
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ) as lease:
        assert lease.record["source_state"] == "dirty"
        if dirty_state in {"deleted", "renamed"}:
            assert lease.record["git_deleted_paths"] == ["NOTES.md"]
            assert "NOTES.md" not in lease.record["changed_paths"]
        log = tmp_path / "git-producer.jsonl"
        with log.open("wb") as output:
            result = subprocess.run(
                command, cwd=root, stdout=output, stderr=subprocess.PIPE
            )
        assert result.returncode == 0, result.stderr
        lease.producer_completed(log, result.returncode)
    print(
        "REAL_GIT_MODE_CLASSIFIED",
        dirty_state,
        "dirty-success",
        lease.record["input_count"],
    )


@pytest.mark.parametrize("field", ["filenames", "executable"])
def test_producer_artifacts_must_belong_to_inspected_target(inputs, tmp_path, field):
    with (
        pytest.raises(gate.FreshnessError, match="artifact escaped"),
        owner(inputs) as lease,
    ):
        log = producer(tmp_path)
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        outside = str(tmp_path / "uninspected-target/artifact")
        rows[0][field] = [outside] if field == "filenames" else outside
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        lease.producer_completed(log, 0)
    assert not (inputs[1] / ".aiperf-proof-inputs/last-success.json").exists()


@pytest.mark.skipif(
    os.environ.get("AIPERF_TEST_BUILD_FRESHNESS_CARGO") != "1",
    reason="explicit remote real-Cargo target relocation proof",
)
@pytest.mark.parametrize("selection", ["argv-separated", "argv-equals", "environment"])
def test_real_cargo_target_selection_binds_exact_output(
    tmp_path, monkeypatch, selection
):
    root = tmp_path / "source"
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname="target_fixture"\nversion="0.0.0"\nedition="2024"\n'
    )
    (root / "src/lib.rs").write_text("#[test] fn actual_target() {}\n")
    selected = tmp_path / "actual target"
    ignored = tmp_path / "ignored-env-target"
    monkeypatch.setenv(
        "CARGO_TARGET_DIR", str(selected if selection == "environment" else ignored)
    )
    monkeypatch.setenv("RUSTC_WRAPPER", "")
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    subprocess.run(
        ["cargo", "generate-lockfile", "--offline"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    declared = tmp_path / "manifest.json"
    manifest(root, declared)
    command = [
        "cargo",
        "test",
        "--offline",
        "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    if selection == "argv-separated":
        command += ["--target-dir", "../actual target"]
    elif selection == "argv-equals":
        command += ["--target-dir=../actual target"]
    with gate.BuildInputGate(
        command,
        cwd=root,
        source_manifest=declared,
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ) as lease:
        assert lease.target == selected
        assert lease.context["target_directory"] == str(selected)
        log = tmp_path / "selected-producer.jsonl"
        with log.open("wb") as output:
            result = subprocess.run(
                command, cwd=root, stdout=output, stderr=subprocess.PIPE
            )
        assert result.returncode == 0, result.stderr
        verdict = lease.producer_completed(log, 0)
        assert verdict.provenance(log, command)["target"] == str(selected)
    assert (selected / ".aiperf-proof-inputs/last-success.json").exists()
    assert not ignored.exists() and not (root / "target").exists()
    with gate.BuildInputGate(
        command,
        cwd=root,
        source_manifest=declared,
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ) as reuse:
        assert (
            reuse.record["decision"] == "coherent-reuse"
            and reuse.record["repaired_count"] == 0
        )
    print(
        "TARGET_SELECTION_REAL_CARGO_POSITIVE",
        selection,
        selected,
        "exact-artifacts-and-stamp",
    )


@pytest.mark.parametrize(
    "cargo_args", ["--target-dir elsewhere", "--target-dir=elsewhere"]
)
def test_make_proof_namespace_rejects_conflicting_target_arguments(
    cargo_args: str,
) -> None:
    """Do not silently let additional Cargo flags redirect an owned proof into a shared target."""
    root = Path(gate.__file__).resolve().parents[1]
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "test-e2e",
            "PYTHON=/bin/false",
            # Isolate proof-target ownership from the tokenizer preflight.
            "TOKENIZER_PREFLIGHT=skip",
            f"CARGO_ARGS={cargo_args}",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Set RUST_PROOF_TARGET instead" in result.stderr


@pytest.mark.parametrize(
    "target",
    [
        "test-e2e",
        "test-e2e-rust",
        "test-dry-run",
        "test-dry-run-rust",
        "test-e2e-rust-timing-serial",
        "test-e2e-rust-eval-fake",
        "test-e2e-rust-eval-docker",
        "test-e2e-rust-eval-replay-docker",
        "test-e2e-rust-harbor-docker",
        "test-config-schema-codegen",
        "test-clap-surface-grammar",
    ],
)
@pytest.mark.parametrize("profile", ["dev", "release"])
@pytest.mark.parametrize("custom_proof_target", [False, True])
@pytest.mark.parametrize("ordinary_name", ["ordinary-target", "ordinary target"])
def test_make_proof_leaves_use_owned_namespace(
    tmp_path: Path,
    target: str,
    profile: str,
    custom_proof_target: bool,
    ordinary_name: str,
) -> None:
    """Every proof leaf uses the owner and an isolated target, regardless of macro layout."""
    root = Path(gate.__file__).resolve().parents[1]
    log = tmp_path / "proof-targets.txt"
    recorder = tmp_path / "record-proof"
    recorder.write_text(
        f"#!{sys.executable}\n"
        "import os, re, sys\n"
        "# The tokenizer preflight is the one non-proof PYTHON call the e2e\n"
        "# targets make; record it so the case can prove it runs first.\n"
        "if sys.argv[1:2] == ['tools/prefetch_test_tokenizers.py']:\n"
        "    assert sys.argv[2:3] == ['--preflight']\n"
        "    with open(os.environ['MAKE_PROOF_LOG'], 'a') as output:\n"
        "        output.write('preflight\\n')\n"
        "    sys.exit(0)\n"
        "owner = sys.argv.index('tools/native_executable_snapshot.py')\n"
        "assert sys.argv[owner + 1] == '--cargo-test'\n"
        "separator = sys.argv.index('--', owner)\n"
        "assert sys.argv[separator + 1:separator + 3] == ['cargo', 'test']\n"
        "with open(os.environ['MAKE_PROOF_LOG'], 'a') as output:\n"
        "    output.write(os.environ.get('CARGO_TARGET_DIR', '<unset>') + '\\n')\n"
        "# Two guards list through this recorder. The Docker allowlist guard\n"
        "# lists every ignored e2e case at once (`--list --ignored`, no\n"
        "# `--exact`) and greps for each allowlisted name, so the fake must\n"
        "# echo the repository's declared ignored-e2e allowlist -- the same\n"
        "# list the guard itself iterates. The serial-timing guard lists one\n"
        "# case at a time with `--exact`: an unignored case appears in the\n"
        "# plain listing and must be absent from the `--ignored` one.\n"
        "if '--list' in sys.argv and '--exact' not in sys.argv:\n"
        "    declared = open('tools/ci_docker_tests.mk').read()\n"
        "    for case in sorted(set(re.findall(r'e2e::[A-Za-z0-9_:]+', declared))):\n"
        "        print(case + ': test')\n"
        "elif '--list' in sys.argv and '--ignored' not in sys.argv:\n"
        "    print(sys.argv[sys.argv.index('--exact') + 1] + ': test')\n"
    )
    recorder.chmod(0o755)
    # A bypass of the snapshot owner must fail here, never invoke real Cargo.
    (tmp_path / "cargo").symlink_to(recorder)
    ordinary = tmp_path / ordinary_name
    proof = (
        tmp_path / "custom proof" if custom_proof_target else ordinary / "aiperf-proof"
    )
    env = os.environ.copy()
    for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "RUST_TARGET", "RUST_PROOF_TARGET"):
        env.pop(key, None)
    env.update(
        CARGO_TARGET_DIR=str(ordinary),
        MAKE_PROOF_LOG=str(log),
        PATH=f"{tmp_path}{os.pathsep}{env.get('PATH', '')}",
    )
    arguments = [
        "make",
        "--no-print-directory",
        target,
        f"PYTHON={recorder}",
        f"PROFILE={profile}",
    ]
    if custom_proof_target:
        arguments.append(f"RUST_PROOF_TARGET={proof}")
    result = subprocess.run(
        arguments, cwd=root, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    entries = log.read_text().splitlines()
    targets = [entry for entry in entries if entry != "preflight"]
    assert targets and set(targets) == {str(proof)}
    if target in {"test-e2e", "test-e2e-rust"}:
        # The offline-cache gate must run before the proof owner compiles.
        assert entries[0] == "preflight"
        assert entries.count("preflight") == 1
    else:
        assert "preflight" not in entries
    assert proof != ordinary
    assert not ordinary.exists() and not proof.exists()
