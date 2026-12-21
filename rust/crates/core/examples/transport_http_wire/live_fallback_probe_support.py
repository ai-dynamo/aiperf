# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable provenance and bounded process supervision for the live witness.

This does not replace strace: missing tracing capability still fails closed.
The supervisor preserves timeout(1)'s 124 deadline status (137 on POSIX KILL
escalation) and five-second TERM grace, and forwards cancellation before reaping
its direct child.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def provenance(binary: Path) -> None:
    """Hash in bounded chunks; label unavailable observational metadata honestly."""
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"binary_sha256={digest}")
    print(f"nproc={os.cpu_count() or 'unknown'}")
    try:
        load = " ".join(str(value) for value in os.getloadavg())
    except (AttributeError, OSError):
        load = "unavailable"
    print(f"loadavg={load}")


class WindowsJob:
    """Own a non-breakaway command tree independently of its initial process.

    The command MUST be created suspended, assigned, and only then resumed.
    Neither the job handle nor breakaway permission is inherited by children.
    Explicit termination plus active-process accounting proves cleanup; closing
    the last job handle also kills members if an exceptional path unwinds.
    """

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", ctypes.c_uint32),
            ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t),
            ("active_limit", ctypes.c_uint32),
            ("affinity", ctypes.c_size_t),
            ("priority", ctypes.c_uint32),
            ("scheduling", ctypes.c_uint32),
        ]

    class Accounting(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_int64 * 4),
            ("page_faults", ctypes.c_uint32),
            ("total", ctypes.c_uint32),
            ("active", ctypes.c_uint32),
            ("terminated", ctypes.c_uint32),
        ]

    class ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("usage", ctypes.c_uint32),
            ("tid", ctypes.c_uint32),
            ("pid", ctypes.c_uint32),
            ("base_priority", ctypes.c_int32),
            ("delta_priority", ctypes.c_int32),
            ("flags", ctypes.c_uint32),
        ]

    def __init__(self) -> None:
        # Fixed-width fields matter: C long is 32-bit on Windows, even on arm64.
        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("basic", WindowsJob.BasicLimits),
                ("io_counters", ctypes.c_uint64 * 6),
                ("memory_limits", ctypes.c_size_t * 4),
            ]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = ctypes.c_void_p
        dword = ctypes.c_uint32
        boolean = ctypes.c_int32
        signatures = {
            "CreateJobObjectW": ([handle, ctypes.c_wchar_p], handle),
            "SetInformationJobObject": ([handle, ctypes.c_int, handle, dword], boolean),
            "AssignProcessToJobObject": ([handle, handle], boolean),
            "TerminateJobObject": ([handle, dword], boolean),
            "QueryInformationJobObject": (
                [handle, ctypes.c_int, handle, dword, handle],
                boolean,
            ),
            "CloseHandle": ([handle], boolean),
            "CreateToolhelp32Snapshot": ([dword, dword], handle),
            "Thread32First": ([handle, ctypes.POINTER(self.ThreadEntry)], boolean),
            "Thread32Next": ([handle, ctypes.POINTER(self.ThreadEntry)], boolean),
            "OpenThread": ([dword, boolean, dword], handle),
            "ResumeThread": ([handle], dword),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes = arguments
            function.restype = result
        self.handle = self.api.CreateJobObjectW(None, None)
        self.assigned = False
        self.check(self.handle, "CreateJobObjectW")
        try:
            limits = ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE only.
            self.check(
                self.api.SetInformationJobObject(
                    self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
                ),
                "SetInformationJobObject",
            )
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(result: object, operation: str) -> None:
        """Never silently downgrade when a Windows ownership operation fails."""
        if not result:
            raise OSError(ctypes.get_last_error(), f"{operation} failed")

    def assign_and_resume(self, process: subprocess.Popen[bytes]) -> None:
        """Assign the suspended process before any user instruction can execute."""
        self.check(
            self.api.AssignProcessToJobObject(self.handle, int(process._handle)),
            "AssignProcessToJobObject",
        )
        self.assigned = True
        # Popen closes CreateProcess's primary-thread handle. Locate that sole
        # initial thread while CREATE_SUSPENDED still prevents user execution.
        snapshot = self.api.CreateToolhelp32Snapshot(4, 0)  # TH32CS_SNAPTHREAD
        if snapshot == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_last_error(), "thread snapshot failed")
        self.check(snapshot, "CreateToolhelp32Snapshot")
        try:
            entry = self.ThreadEntry()
            entry.size = ctypes.sizeof(entry)
            found = self.api.Thread32First(snapshot, ctypes.byref(entry))
            while found:
                if entry.pid == process.pid:
                    thread = self.api.OpenThread(0x0002, False, entry.tid)
                    self.check(thread, "OpenThread")
                    try:
                        # Exactly one suspension belongs to CREATE_SUSPENDED.
                        if self.api.ResumeThread(thread) != 1:
                            raise RuntimeError(
                                "could not resume owned suspended command"
                            )
                    finally:
                        self.check(self.api.CloseHandle(thread), "CloseHandle(thread)")
                    return
                found = self.api.Thread32Next(snapshot, ctypes.byref(entry))
            raise RuntimeError("suspended command's initial thread was not found")
        finally:
            self.check(self.api.CloseHandle(snapshot), "CloseHandle(snapshot)")

    def terminate(self) -> None:
        """Terminate all members, including descendants whose parent has exited."""
        self.check(self.api.TerminateJobObject(self.handle, 137), "TerminateJobObject")
        deadline = time.monotonic() + 5
        while True:
            accounting = self.Accounting()
            self.check(
                self.api.QueryInformationJobObject(
                    self.handle,
                    1,
                    ctypes.byref(accounting),
                    ctypes.sizeof(accounting),
                    None,
                ),
                "QueryInformationJobObject",
            )
            if accounting.active == 0:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Windows command job still has active processes")
            time.sleep(0.01)

    def close(self) -> None:
        """Release the sole job handle; kill-on-close remains the final backstop."""
        if self.handle is not None:
            self.check(self.api.CloseHandle(self.handle), "CloseHandle(job)")
            self.handle = None


def signal_group(process: subprocess.Popen[bytes], signum: int) -> None:
    """Signal the owned POSIX group without masking a live child's EPERM."""
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError as error:
        # macOS can report EPERM as the group disappears after child exit.
        # Poll only after the failed signal: an exited leader alone must never
        # skip the attempt to clean up descendants that still own the group.
        if (
            sys.platform != "darwin"
            or error.errno != errno.EPERM
            or process.poll() is None
        ):
            raise


def stop(process: subprocess.Popen[bytes], job: WindowsJob | None = None) -> bool:
    """Reap the command tree; report whether the child resisted TERM's grace."""
    escalated = False
    if os.name == "posix":
        signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            escalated = True
        # Also remove descendants when the direct child exits first.
        signal_group(process, signal.SIGKILL)
    elif job is None:
        raise RuntimeError("Windows command tree has no job owner")
    elif job.assigned:
        # Never infer descendant liveness from the original process's status.
        job.terminate()
    else:
        # Assignment failed before resume. This suspended process has executed
        # no user code, so it cannot have created any descendants.
        process.kill()
    process.wait(timeout=5)
    return escalated


def bounded(
    seconds: float, bash: str, command: list[str], cancel: Path | None = None
) -> int:
    """Own the command before acting on signals or cooperative cancellation."""
    if os.name not in ("posix", "nt"):
        raise RuntimeError("bounded command-tree cleanup is unavailable")
    process = None
    job = None
    timed_out = False
    escalated = False
    interrupted_status = 0

    def interrupted(signum: int, _frame: object) -> None:
        # Raising here could unwind Popen after spawn but before its return value
        # transfers into process, abandoning a child we have no handle to reap.
        nonlocal interrupted_status
        interrupted_status = 128 + signum

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    try:
        if os.name == "nt":
            job = WindowsJob()  # Establish kill-on-close custody before spawn.
        process = subprocess.Popen(
            [bash, "-c", 'exec "$@"', "probe-command", *command],
            stdin=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=0x00000004 if job is not None else 0,  # CREATE_SUSPENDED
        )
        if job is not None:
            job.assign_and_resume(process)
        deadline = time.monotonic() + seconds
        while True:
            if interrupted_status or (cancel is not None and cancel.exists()):
                status = interrupted_status or 143
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                status = 124
                break
            try:
                status = process.wait(timeout=min(remaining, 0.05))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        # Repeated cancellation must not interrupt cleanup/reaping.
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        try:
            if process is not None:
                escalated = stop(process, job)
        finally:
            if job is not None:
                job.close()
    if interrupted_status:
        # A signal can also coincide with a successful wait return.
        return interrupted_status
    if timed_out:
        # GNU timeout returns 137, not 124, when its kill-after grace expires.
        status = 137 if escalated else 124
        print(f"probe command timed out (exit={status})", file=sys.stderr)
    return status if status >= 0 else 128 - status


def main() -> int:
    """Dispatch private runner operations; errors must remain visible."""
    if sys.argv[1] == "provenance":
        provenance(Path(sys.argv[2]))
        return 0
    if sys.argv[1] == "run":
        return bounded(float(sys.argv[2]), sys.argv[3], sys.argv[5:], Path(sys.argv[4]))
    raise ValueError("unknown probe support operation")


if __name__ == "__main__":
    sys.exit(main())
