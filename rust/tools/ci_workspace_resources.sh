#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Source once in a dedicated CI step, before its foreground Cargo/Make commands.
# Owns the step EXIT/INT/TERM traps and its only background job.
monitor_pid=''
cleanup() {
  status=$?
  trap - EXIT INT TERM
  # Also cover a signal between the async launch and the assignment.
  monitor_pid=${monitor_pid:-$!}
  if [[ -n "$monitor_pid" ]]; then
    # This is the shell's only background job. A job spec refuses
    # an already-completed child rather than signaling a reused PID.
    kill %1 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null ||
      echo '::warning::Workspace resource telemetry may be incomplete.'
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Stream to the live job log: runner shutdown can skip every post job.
# The monitor has no subprocesses, argv/environment dumps or raw errors.
python3 -u - <<'PY' &
import json
import math
import os
from pathlib import Path
import signal
import sys
import time


def emit_record(record):
    # print() writes its payload and newline separately, allowing foreground
    # output to splice into a JSON line. One write <= PIPE_BUF keeps the whole
    # record atomic relative to other writers on the runner's log pipe.
    descriptor = sys.stdout.fileno()
    limit = os.fpathconf(descriptor, "PC_PIPE_BUF")
    record = dict(record)
    # The caller already selects the top 20 processes; account for those
    # omissions even when no additional pipe-capacity trimming is needed.
    omitted = record.get("compiler_process_count", 0) - len(
        record.get("compiler_processes", [])
    )
    if omitted:
        record["compiler_processes_omitted"] = omitted
    while True:
        payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if len(payload) <= limit:
            break
        processes = record.get("compiler_processes", [])
        if not processes:
            raise ValueError("resource telemetry exceeds atomic pipe capacity")
        # Keep totals intact and label any omitted process detail. Never split
        # an oversized record into writes that can interleave with build output.
        record["compiler_processes"] = processes[:-1]
        record["compiler_processes_omitted"] = (
            record["compiler_process_count"] - len(record["compiler_processes"])
        )
    if os.write(descriptor, payload) != len(payload):
        raise OSError("incomplete resource telemetry record")


def read(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        return stream.read(65536).decode("ascii")


def fields(path, wanted):
    return {
        key.rstrip(":"): int(value.split()[0])
        for line in read(path).splitlines()
        for key, value in [line.split(":", 1)]
        if key.rstrip(":") in wanted
    }


def pressure(path):
    # Only numeric PSI fields: never emit raw kernel text or diagnostics.
    result = {}
    for line in read(path).splitlines():
        kind, *values = line.split()
        if kind not in {"some", "full"}:
            continue
        row = {}
        for item in values:
            key, value = item.split("=", 1)
            if key in {"avg10", "avg60", "avg300", "total"}:
                value = int(value) if key == "total" else float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("invalid pressure counter")
                row[key] = value
        result[kind] = row
    return result


def kernel_vmstat():
    # Global cumulative counters are context, not attribution to this build.
    # Do not invoke dmesg/journalctl: raw kernel logs can disclose host secrets.
    return {
        key: int(value)
        for line in read("/proc/vmstat").splitlines()
        for key, value in [line.split()]
        if key in {"oom_kill", "pgmajfault", "pswpin", "pswpout"}
    }


def cgroup_limit(path):
    value = read(path).strip()
    return "max" if value == "max" else int(value)


parent = os.getppid()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
try:
    while os.getppid() == parent:
        sample = {
            "event": "workspace-resources",
            "monitor_pid": os.getpid(),
            "monotonic_s": time.monotonic(),
            "cpus": os.cpu_count(),
            "loadavg": os.getloadavg(),
            "unavailable": [],
        }
        probes = {
            "cpu_ticks": lambda: [
                int(v) for v in read("/proc/stat").splitlines()[0].split()[1:]
            ],
            "meminfo_kib": lambda: fields(
                "/proc/meminfo", {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
            ),
            "cpu_pressure": lambda: pressure("/proc/pressure/cpu"),
            "memory_pressure": lambda: pressure("/proc/pressure/memory"),
            "kernel_vmstat": kernel_vmstat,
            # Explicitly the mounted cgroup root, not a claim that the
            # runner's process belongs to this exact leaf cgroup.
            "cgroup_root_memory_current_bytes": lambda: int(
                read("/sys/fs/cgroup/memory.current")
            ),
            "cgroup_root_memory_peak_bytes": lambda: int(
                read("/sys/fs/cgroup/memory.peak")
            ),
            "cgroup_root_memory_max_bytes": lambda: cgroup_limit(
                "/sys/fs/cgroup/memory.max"
            ),
            "cgroup_root_swap_current_bytes": lambda: int(
                read("/sys/fs/cgroup/memory.swap.current")
            ),
            "cgroup_root_swap_max_bytes": lambda: cgroup_limit(
                "/sys/fs/cgroup/memory.swap.max"
            ),
            "cgroup_root_memory_events": lambda: dict(
                (k, int(v))
                for k, v in (
                    line.split()
                    for line in read("/sys/fs/cgroup/memory.events").splitlines()
                )
            ),
        }
        for name, probe in probes.items():
            try:
                sample[name] = probe()
            except (OSError, ValueError, IndexError, UnicodeError):
                sample["unavailable"].append(name)
        processes = []
        for path in Path("/proc").iterdir():
            if not path.name.isdecimal():
                continue
            try:
                name = read(path / "comm").strip()
                if name not in {
                    "cargo",
                    "rustc",
                    "make",
                    "clang",
                    "mold",
                    "ld",
                    "ld.lld",
                    "cc",
                    "cc1",
                    "collect2",
                }:
                    continue
                process = fields(path / "status", {"PPid", "VmRSS"})
                processes.append(
                    {
                        "pid": int(path.name),
                        "name": name,
                        "ppid": process.get("PPid"),
                        "rss_kib": process.get("VmRSS", 0),
                    }
                )
            except (OSError, ValueError, UnicodeError):
                continue  # A process may exit between these reads.
        # RSS sums can double-count shared pages; these are samples,
        # not a measured aggregate peak or an OOM determination.
        sample["compiler_rss_sum_kib"] = sum(p["rss_kib"] for p in processes)
        sample["compiler_process_count"] = len(processes)
        sample["compiler_processes"] = sorted(
            processes, key=lambda p: (-p["rss_kib"], p["pid"])
        )[:20]
        emit_record(sample)
        time.sleep(10)
finally:
    emit_record(
        {"event": "workspace-resource-monitor-stopped", "monitor_pid": os.getpid()}
    )
PY
monitor_pid=$!
