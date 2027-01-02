# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real process/thread lifetime controls for the proof lease owner, without Cargo."""

from __future__ import annotations

import array
import contextlib
import hashlib
import json
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from tools import build_input_freshness as freshness
from tools import native_executable_snapshot as snapshot

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux proof owner")

# Each descendant transfers a pidfd for ITSELF before doing any blocking work.
# A queued SCM_RIGHTS descriptor still pins that birth if the process has exited
# by the time pytest receives it. Numeric PID files cannot provide that custody.
_CUSTODY_HELPER = r"""
import array, json, os, socket, sys, threading
sys.path.insert(0, os.environ["TOOLS"])
import native_executable_snapshot as snapshot

def publish(role):
    fd = snapshot._pidfd_open(os.getpid())
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
            channel.connect("\0" + os.environ["CUSTODY_SOCKET"])
            record = dict(role=role, pid=os.getpid(), ppid=os.getppid(), tid=threading.get_native_id())
            channel.sendmsg([json.dumps(record).encode()],
                [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
            if channel.recv(1) != b"K":
                raise RuntimeError("process custody was not acknowledged")
    finally:
        os.close(fd)
"""

# The creator thread waits until run_command's handlers and workload are ready.
_OWNER = r'''
import json, os, queue, subprocess, sys, threading
from pathlib import Path
holder_code = r"""
import json, os, sys, threading
from pathlib import Path
sys.path.insert(0, os.environ["CASE"])
from custody_helper import publish
publish("holder")
sys.path.insert(0, os.environ["TOOLS"])
import build_input_freshness as freshness
import native_executable_snapshot as snapshot
base = Path(os.environ["CASE"])
freshness.arm_lease_lifetime()
with freshness.BuildInputGate(
    ["cargo", "test", "--no-run"], root=base / "source",
    target=base / "target", context={"compiler": "fixture"},
    source_manifest=base / "manifest.json", lock_root=base / "locks",
    receipt_root=base / "receipts",
):
    freshness.arm_lease_lifetime()
    print(json.dumps({"event": "holder", "pid": os.getpid(), "ppid": os.getppid(),
        "watch_threads": sum(t.name == "aiperf-lease-owner" for t in threading.enumerate())}), flush=True)
    workload = (
        "import json,os,sys,time;sys.path.insert(0,os.environ['CASE']);"
        "from custody_helper import publish;publish('workload');"
        "print(json.dumps(dict(event='workload-ready',pid=os.getpid())),flush=True);"
        + ("time.sleep(60)" if os.environ["MODE"] == "death" else "sys.stdin.buffer.read(1)")
    )
    status = snapshot.run_command([sys.executable, "-I", "-c", workload])
(base / "result.json").write_text(json.dumps({"status": status, "pid": os.getpid()}))
sys.exit(status)
"""
ready = queue.Queue()
release = threading.Event()
def spawn():
    proc = subprocess.Popen([sys.executable, "-I", "-c", holder_code],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    records = []
    for line in proc.stdout:
        record = json.loads(line) if line.startswith(b"{") else None
        if record:
            records.append(record)
        if record and record.get("event") == "workload-ready":
            ready.put((proc, records, threading.get_native_id()))
            if os.environ["RETIRE"] == "0":
                release.wait(10)
            return
    ready.put(RuntimeError("holder exited before workload readiness"))
thread = threading.Thread(target=spawn)
thread.start()
result = ready.get(timeout=8)
if isinstance(result, BaseException):
    raise result
proc, records, tid = result
if os.environ["RETIRE"] == "1":
    thread.join(timeout=3)
    assert not thread.is_alive()
# Python retirement precedes kernel task teardown; /proc is corroboration only.
print(json.dumps({"event": "ready", "owner_pid": os.getpid(), "creator_tid": tid,
    "creator_alive": thread.is_alive(),
    "creator_task_present": Path(f"/proc/self/task/{tid}").exists(), "records": records}), flush=True)
if os.environ["MODE"] == "death":
    sys.stdin.buffer.read(1)
else:
    try:
        proc.stdin.write(b"x")
        proc.stdin.flush()
        status = proc.wait(timeout=5)
        print(json.dumps({"event": "finished", "status": status}), flush=True)
    finally:
        release.set()
        thread.join(timeout=3)
        proc.wait(timeout=5)
'''


class _ProcessCustody:
    """Pin exact process births; only failure paths signal these descriptors."""

    def __init__(self):
        self.address = "aiperf-lease-test-" + uuid.uuid4().hex
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.listener.bind("\0" + self.address)
        self.listener.listen(8)
        self.fds = {}
        self.records = {}
        self.signals = []
        self.closed = False

    def receive(self, roles, timeout=10):
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0, deadline - time.monotonic()) if roles else 0
            if not select.select([self.listener], [], [], remaining)[0]:
                assert not roles or roles <= self.fds.keys(), "missing process custody"
                return
            with self.listener.accept()[0] as channel:
                channel.settimeout(2)
                data, ancillary, flags, _ = channel.recvmsg(
                    4096,
                    socket.CMSG_SPACE(array.array("i").itemsize),
                    socket.MSG_CMSG_CLOEXEC,
                )
                received = []
                for level, kind, payload in ancillary:
                    if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                        descriptors = array.array("i")
                        descriptors.frombytes(payload)
                        received.extend(descriptors)
                try:
                    assert (
                        not flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
                        and len(received) == 1
                    )
                    record = json.loads(data)
                    role = record["role"]
                    assert (
                        role in {"holder", "workload", "fork-child"}
                        and role not in self.fds
                    )
                    self.fds[role] = received.pop()
                    self.records[role] = record
                    # The publisher cannot proceed until this registry owns its
                    # birth-bound descriptor, including during early cancel.
                    channel.sendall(b"K")
                finally:
                    for fd in received:
                        os.close(fd)
            if roles and roles <= self.fds.keys():
                return

    def exited(self, role):
        poller = select.poll()
        poller.register(self.fds[role], select.POLLIN)
        return bool(poller.poll(0))

    def send(self, role, signum):
        self.signals.append({"role": role, "signal": signum})
        snapshot._pidfd_signal(self.fds[role], signum)

    def cancel(self):
        # Late publishers wait for an ACK, so a connection queued after this
        # final drain cannot proceed after the listener closes without custody.
        try:
            if self.listener.fileno() >= 0:
                self.receive(set(), timeout=0)
        finally:
            self.listener.close()
            for role in ("workload", "fork-child", "holder", "owner"):
                if role in self.fds and not self.exited(role):
                    with contextlib.suppress(ProcessLookupError):
                        self.send(role, signal.SIGKILL)

    def wait_exited(self):
        poller = select.poll()
        pending = set(self.fds.values())
        for fd in pending:
            poller.register(fd, select.POLLIN)
        deadline = time.monotonic() + 5
        while pending:
            events = poller.poll(max(0, int((deadline - time.monotonic()) * 1000)))
            assert events, "owned processes did not exit after failure cleanup"
            for fd, _event in events:
                pending.remove(fd)
                poller.unregister(fd)

    def close(self):
        self.listener.close()
        for fd in self.fds.values():
            os.close(fd)
        self.closed = True


@contextlib.contextmanager
def _run_case(tmp_path, code, **variants):
    env = _inputs(tmp_path)
    custody = _ProcessCustody()
    env.update(CUSTODY_SOCKET=custody.address, **variants)
    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", code],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        # This direct child has not been reaped; its PID cannot be recycled.
        custody.fds["owner"] = snapshot._pidfd_open(proc.pid)
        custody.records["owner"] = {"pid": proc.pid}
        yield proc, custody
        assert proc.returncode is not None, "normal path must reap the owner"
    except BaseException:
        custody.cancel()
        if proc is not None:
            proc.wait(timeout=5)
        custody.wait_exited()
        raise
    finally:
        custody.close()  # Successful completion sends NO cleanup signals.


def _inputs(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "custody_helper.py").write_text(_CUSTODY_HELPER)
    source = tmp_path / "source"
    source.mkdir()
    item = source / "input.rs"
    item.write_text("pub fn fixture() {}\n")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "head": "fixture-source-label-not-git",
                "entries": [
                    {
                        "path": item.name,
                        "kind": "file",
                        "mode": stat.S_IMODE(item.stat().st_mode),
                        "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    env = {
        **os.environ,
        "CASE": str(tmp_path),
        "TOOLS": str(Path(freshness.__file__).parent),
    }
    env.pop(freshness.LEASE_OWNER_ENV, None)
    return env


def _assert_released(tmp_path: Path) -> None:
    with freshness.BuildInputGate(
        ["cargo", "test", "--no-run"],
        root=tmp_path / "source",
        target=tmp_path / "target",
        context={"compiler": "fixture"},
        source_manifest=tmp_path / "manifest.json",
        lock_root=tmp_path / "locks",
        receipt_root=tmp_path / "receipts",
    ):
        pass


def _receipt(custody, ready, **result):
    print(
        "LEASE_LIFETIME_RECEIPT "
        + json.dumps(
            {
                "ready": ready,
                "processes": custody.records,
                "signals": custody.signals,
                "exited": {role: custody.exited(role) for role in custody.fds},
                **result,
            },
            sort_keys=True,
        ),
        flush=True,
    )


@pytest.mark.parametrize("retire_creator", [False, True])
def test_live_owner_survives_creator_thread_retirement_and_exits_normally(
    tmp_path: Path, retire_creator: bool
) -> None:
    with _run_case(
        tmp_path, _OWNER, RETIRE=str(int(retire_creator)), MODE="normal"
    ) as (proc, custody):
        custody.receive({"holder", "workload"})
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 0, (stdout, stderr)
        records = [json.loads(line) for line in stdout.splitlines()]
        assert len(records) == 2, (stdout, stderr)
        ready, finished = records
        _receipt(custody, ready, result=finished, owner_exit=proc.returncode)
        assert ready["creator_alive"] is not retire_creator
        assert finished == {"event": "finished", "status": 0}, (stdout, stderr)
        # The status assertion holds for every watcher shape; watcher structure
        # is asserted by its separate registration test.
        assert json.loads((tmp_path / "result.json").read_text())["status"] == 0
        assert all(custody.exited(role) for role in custody.fds)
        _assert_released(tmp_path)
    assert custody.signals == []


def test_repeated_arms_register_one_real_watcher(tmp_path: Path) -> None:
    with _run_case(tmp_path, _OWNER, RETIRE="0", MODE="normal") as (proc, custody):
        custody.receive({"holder", "workload"})
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 0, (stdout, stderr)
        ready, finished = [json.loads(line) for line in stdout.splitlines()]
        _receipt(custody, ready, result=finished, owner_exit=proc.returncode)
        assert finished == {"event": "finished", "status": 0}
        holder, _workload = ready["records"]
        assert holder["watch_threads"] == 1  # Explicit arm, gate arm, repeated arm.
        assert all(custody.exited(role) for role in custody.fds)
    assert custody.signals == []


def test_real_owner_death_cancels_reaps_and_releases_leases(tmp_path: Path) -> None:
    with _run_case(tmp_path, _OWNER, RETIRE="0", MODE="death") as (proc, custody):
        custody.receive({"holder", "workload"})
        assert select.select([proc.stdout], [], [], 10)[0], "owner did not become ready"
        ready = json.loads(proc.stdout.readline())
        holder, _workload = ready["records"]
        assert ready["creator_alive"] is True
        custody.send("owner", signal.SIGKILL)  # Deliberate stimulus, birth-bound.
        proc.wait(timeout=5)
        deadline = time.monotonic() + 10
        result = None
        while time.monotonic() < deadline:
            with contextlib.suppress(FileNotFoundError, json.JSONDecodeError):
                result = json.loads((tmp_path / "result.json").read_text())
            if result and all(custody.exited(role) for role in custody.fds):
                break
            time.sleep(0.01)
        _receipt(custody, ready, result=result, owner_exit=proc.returncode)
        assert result == {"status": 143, "pid": holder["pid"]}
        assert all(custody.exited(role) for role in custody.fds)
        _assert_released(tmp_path)


def test_forked_holder_rearms_for_its_own_process_parent(tmp_path: Path) -> None:
    code = r"""
import os, sys, threading
sys.path.insert(0, os.environ["CASE"])
from custody_helper import publish
sys.path.insert(0, os.environ["TOOLS"])
import build_input_freshness as gate
gate.arm_lease_lifetime()
pid = os.fork()
if pid == 0:
    publish("fork-child")
    assert gate._lease_watch is None
    gate.arm_lease_lifetime(os.getppid())
    assert gate._lease_watch[0] == os.getppid()
    assert sum(t.name == "aiperf-lease-owner" for t in threading.enumerate()) == 1
    sys.exit(0)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
"""
    with _run_case(tmp_path, code) as (proc, custody):
        custody.receive({"fork-child"})
        stdout, stderr = proc.communicate(timeout=10)
        _receipt(custody, {"case": "fork-rearm"}, owner_exit=proc.returncode)
        assert proc.returncode == 0, (stdout, stderr)
        assert all(custody.exited(role) for role in custody.fds)
    assert custody.signals == []


def test_failure_cleanup_uses_received_pidfds(tmp_path: Path) -> None:
    with (
        pytest.raises(RuntimeError, match="forced test failure"),
        _run_case(tmp_path, _OWNER, RETIRE="0", MODE="death") as (proc, custody),
    ):
        custody.receive({"holder", "workload"})
        assert select.select([proc.stdout], [], [], 10)[0]
        ready = json.loads(proc.stdout.readline())
        raise RuntimeError("forced test failure")
    assert proc.returncode is not None and custody.closed
    assert custody.signals and all(
        entry["role"] in {"owner", "holder", "workload"} for entry in custody.signals
    )
    print(
        "LEASE_FAILURE_CLEANUP_RECEIPT "
        + json.dumps(
            {
                "ready": ready,
                "processes": custody.records,
                "signals": custody.signals,
                "owner_exit": proc.returncode,
                "all_pidfds_closed": custody.closed,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def test_early_cancel_refuses_offer_after_final_drain(
    tmp_path: Path, monkeypatch
) -> None:
    code = r"""
import os, socket, sys
from pathlib import Path
sys.path.insert(0, os.environ["CASE"])
from custody_helper import publish
class NotifyingSocket(socket.socket):
    def sendmsg(self, *args, **kwargs):
        result = super().sendmsg(*args, **kwargs)
        print("OFFERED", flush=True)
        return result
socket.socket = NotifyingSocket
sys.stdin.buffer.read(1)
publish("workload")
Path(os.environ["CASE"], "work-started").write_text("proceeded without custody")
sys.stdin.buffer.read(1)
"""
    with _run_case(tmp_path, code) as (proc, custody):
        receive = custody.receive
        send = custody.send
        window = {"offered_after_drain": False, "proceeded_without_custody": False}

        def offer_after_drain(roles, timeout=10):
            receive(roles, timeout)
            if not roles and not window["offered_after_drain"]:
                # The publisher's birth is rescue-pinned as our direct child,
                # but its workload handoff is deliberately NOT registered.
                assert set(custody.fds) == {"owner"}
                proc.stdin.write(b"x")
                proc.stdin.flush()
                assert select.select([proc.stdout], [], [], 10)[0]
                assert proc.stdout.readline() == b"OFFERED\n"
                window["offered_after_drain"] = True

        def observe_disconnect_before_cleanup(role, signum):
            assert role == "owner"
            try:
                # cancel has closed the listener. A correct publisher exits on
                # missing ACK; a sender that proceeds writes the marker and
                # blocks, so the negative control needs birth-bound cleanup.
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                window["proceeded_without_custody"] = True
                send(role, signum)

        monkeypatch.setattr(custody, "receive", offer_after_drain)
        monkeypatch.setattr(custody, "send", observe_disconnect_before_cleanup)
        custody.cancel()
        proc.wait(timeout=5)
        _receipt(
            custody,
            {"case": "early-cancel-handoff"},
            owner_exit=proc.returncode,
            **window,
        )
        assert window["offered_after_drain"]
        assert not window["proceeded_without_custody"]
        assert not (tmp_path / "work-started").exists()
        assert proc.returncode != 0
    assert custody.closed and custody.signals == []
