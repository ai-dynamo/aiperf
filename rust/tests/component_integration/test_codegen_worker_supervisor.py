# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic process-fork controls for the codegen worker supervisor.

These probes run the REAL hook installations (the supervisor's, and the Python
AIPerf worker module's as a negative control) in a subprocess that forks
twice: the first-generation child must close the parent-owned protocol/death
descriptors, then deliberately RECYCLES a freed descriptor number for an
unrelated pipe, and the second-generation child must NOT close that recycled
descriptor. Under the Python AIPerf worker module's captured-number callbacks
the recycled pipe is closed, which would false-zero correct programs; under the
supervisor's one-shot ownership it survives, so the control discriminates the
mechanism.

Also covers the supervisor's death watcher: abrupt parent death (death-pipe
write end closed) must reap the worker's whole session, including detached
sandbox stand-ins.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.component_integration

_SOURCE = Path(__file__).resolve().parents[2] / "src"

# The probe installs the real hooks (mode-selected), forks twice, and records
# descriptor state at each generation into JSON files. It never imports
# lighteval, so this control runs in the normal integration gate.
_NESTED_FORK_PROBE = """
import fcntl
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
mode = sys.argv[2]  # "supervisor" or "python_worker" (negative control)
result_path = sys.argv[3]

death_r, death_w = os.pipe()  # stands in for the client's death pipe
repl_r, repl_w = os.pipe()  # unrelated replacement pipe, inherited by children

from aiperf.accuracy.graders import _codegen_worker as python_worker
from aiperf.rust_shims import codegen_worker_supervisor as supervisor

os.environ[python_worker._DEATH_FD_ENV] = str(death_r)

if mode == "supervisor":
    protocol_out = supervisor._install_protocol_channel()
    supervisor._start_death_watcher()
    owned = list(supervisor._owned_child_close_fds)
elif mode == "python_worker":
    protocol_out = python_worker._install_stdout_guard()
    python_worker._start_death_watcher()
    owned = [protocol_out.fileno(), death_r]
else:
    raise SystemExit(f"unknown mode {mode!r}")

assert len(owned) == 2, f"expected protocol + death fds owned, got {owned!r}"


def fd_open(fd):
    try:
        fcntl.fcntl(fd, fcntl.F_GETFD)
        return True
    except OSError:
        return False


pid = os.fork()
if pid == 0:
    # First-generation child: the parent-owned descriptors must be closed here.
    gen1_open = {str(fd): fd_open(fd) for fd in owned}
    # Deliberately recycle the first owned descriptor number: the unrelated
    # replacement pipe's write end is forced onto the freed slot.
    target = owned[0]
    os.dup2(repl_w, target)
    if repl_w != target:
        os.close(repl_w)
    os.set_blocking(repl_r, False)
    pid2 = os.fork()
    if pid2 == 0:
        # Second-generation child: an inherited captured-number callback closes
        # the recycled descriptor here; the one-shot hook must not.
        open2 = fd_open(target)
        wrote = False
        if open2:
            try:
                os.write(target, b"X")
                wrote = True
            except OSError:
                wrote = False
        with open(result_path + ".gen2", "w") as handle:
            json.dump({"open": open2, "wrote": wrote}, handle)
        os._exit(0)
    os.waitpid(pid2, 0)
    try:
        byte = os.read(repl_r, 1).decode()
    except BlockingIOError:
        byte = ""
    with open(result_path, "w") as handle:
        json.dump({"gen1_open": gen1_open, "byte": byte}, handle)
    os._exit(0)
_, status = os.waitpid(pid, 0)
os._exit(0 if os.waitstatus_to_exitcode(status) == 0 else 1)
"""


@pytest.mark.skipif(
    not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
    reason="descriptor-inheritance control requires fork and register_at_fork",
)
@pytest.mark.parametrize(
    ("mode", "expect_recycled_open"),
    [
        # A nested fork must not close the recycled descriptor.
        ("supervisor", True),
        # Negative control: the Python AIPerf worker module's captured-number
        # callbacks close it.
        ("python_worker", False),
    ],
)
def test_nested_fork_never_closes_recycled_fd(
    tmp_path: Path, mode: str, expect_recycled_open: bool
) -> None:
    script = tmp_path / "nested_fork_probe.py"
    script.write_text(textwrap.dedent(_NESTED_FORK_PROBE))
    result_path = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, str(script), str(_SOURCE), mode, str(result_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"probe failed ({mode}):\n{proc.stderr}"
    gen1 = json.loads(result_path.read_text())
    gen2 = json.loads((tmp_path / "result.json.gen2").read_text())
    # Protection preserved in both modes: first-generation children close the
    # parent-owned protocol and death descriptors.
    assert gen1["gen1_open"] and all(
        open_ is False for open_ in gen1["gen1_open"].values()
    ), gen1
    # The discriminating assertion: the recycled descriptor in the grandchild.
    assert gen2["open"] is expect_recycled_open, (mode, gen1, gen2)
    if expect_recycled_open:
        assert gen2["wrote"] is True
        assert gen1["byte"] == "X", "recycled pipe must carry the grandchild's byte"


# The probe installs the supervisor's real death watcher, spawns a detached
# long-lived child (stand-in for lighteval's forked sandbox), then closes the
# death-pipe write end to simulate abrupt parent death: the watcher must
# killpg the probe's whole session, reaping the stand-in.
_DEATH_REAP_PROBE = """
import os
import subprocess
import sys
import time

sys.path.insert(0, sys.argv[1])
pidfile = sys.argv[2]

os.setsid()  # own session so killpg(0) cannot touch the test runner
death_r, death_w = os.pipe()

from aiperf.accuracy.graders import _codegen_worker as python_worker
from aiperf.rust_shims import codegen_worker_supervisor as supervisor

os.environ[python_worker._DEATH_FD_ENV] = str(death_r)
supervisor._start_death_watcher()

child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(300)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
with open(pidfile, "w") as handle:
    handle.write(str(child.pid))
os.close(death_w)  # simulate the parent's exit -> EOF -> watcher killpg(0)
time.sleep(300)  # busy; wait to be killed
"""


@pytest.mark.skipif(
    not hasattr(os, "killpg"), reason="process groups unavailable on this platform"
)
@pytest.mark.asyncio
async def test_supervisor_death_watcher_reaps_session_when_parent_dies(
    tmp_path: Path,
) -> None:
    pidfile = tmp_path / "gc.pid"
    script = tmp_path / "death_probe.py"
    script.write_text(textwrap.dedent(_DEATH_REAP_PROBE))
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(script), str(_SOURCE), str(pidfile)
    )
    rc = await asyncio.wait_for(proc.wait(), timeout=30)
    assert rc < 0, f"probe should have been signal-killed, got rc={rc}"

    gc_pid = int(pidfile.read_text().strip())
    reaped = False
    for _ in range(100):  # up to ~5s for the group-kill to reap the grandchild
        try:
            os.kill(gc_pid, 0)
        except ProcessLookupError:
            reaped = True
            break
        await asyncio.sleep(0.05)
    assert reaped, f"sandbox stand-in {gc_pid} survived the parent's death"
