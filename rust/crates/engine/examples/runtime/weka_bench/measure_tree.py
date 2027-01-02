# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample Linux PSS of a WEKA command and its owned descendants.

Usage: python3 -I measure_tree.py OUTPUT_PREFIX -- COMMAND ...
Run only on the granted AWS target after WEKA E2E succeeds. Samples are
non-atomic and can miss short-lived children; sampled PSS is not a kernel HWM.
Commands must not daemonize or escape the isolated process group.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def fields(path, names):
    try:
        result = {}
        for line in path.read_text().splitlines():
            key, separator, rest = line.partition(":")
            if separator and key in names:
                result[key] = int(rest.split()[0])
        return result
    except (OSError, ValueError, IndexError):
        return None


def identity(pid):
    try:
        # comm may contain spaces and closing parentheses; fields after its last
        # closing parenthesis start at stat field 3 (state).
        text = Path(f"/proc/{pid}/stat").read_text()
        parts = text[text.rindex(")") + 2 :].split()
        return (int(parts[1]), int(parts[19]))  # PPid, starttime
    except (OSError, ValueError, IndexError):
        return None


def snapshot(root):
    identities = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            pid = int(entry.name)
            value = identity(pid)
            if value is not None:
                identities[pid] = value
    owned = {root}
    while True:
        expanded = owned | {
            pid for pid, (parent, _) in identities.items() if parent in owned
        }
        if expanded == owned:
            break
        owned = expanded
    rows = []
    for pid in sorted(owned):
        expected = identities.get(pid)
        valid_before = expected is not None and identity(pid) == expected
        smaps = None
        status = None
        if valid_before:
            smaps = fields(
                Path(f"/proc/{pid}/smaps_rollup"),
                {
                    "Pss",
                    "Pss_Anon",
                    "Pss_File",
                    "Pss_Shmem",
                    "Rss",
                },
            )
            status = fields(Path(f"/proc/{pid}/status"), {"VmRSS", "VmHWM"})
        valid = valid_before and identity(pid) == expected
        rows.append(
            {
                "pid": pid,
                "identity_ppid_starttime": expected,
                "identity_stable": valid,
                "smaps_kib": smaps if valid else None,
                "status_kib": status if valid else None,
            }
        )
    # Reject the whole sample if an ancestor vanished/reparented/reused while
    # descendants were read, rather than summing a misattributed partial tree.
    stable = all(identity(pid) == identities.get(pid) for pid in owned)
    readable = [row["smaps_kib"] for row in rows if row["smaps_kib"] is not None]
    complete = (
        stable and len(readable) == len(rows) and all("Pss" in row for row in readable)
    )
    return {
        "monotonic_ns": time.monotonic_ns(),
        "processes": rows,
        "complete": complete,
        "tree_pss_kib": sum(row["Pss"] for row in readable) if complete else None,
    }


def exited(child):
    # Keep the root unreaped until group cleanup: its PID pins the group ID,
    # preventing a recycled ID from targeting an unrelated process group.
    return (
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    )


def stop_group(child):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            # Leave the root unreaped throughout the bounded grace period.
            time.sleep(0.2)
    try:
        return child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        return None


def interrupted(signum, _frame):
    raise InterruptedError(f"sampler received signal {signum}")


def main():
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        raise SystemExit("usage: measure_tree.py OUTPUT_PREFIX -- COMMAND ...")
    prefix = Path(sys.argv[1])
    interval = 0.05
    started = time.monotonic_ns()
    peak = None
    samples = 0
    incomplete = 0
    error = None
    exit_code = None
    # Exclusive creation preserves earlier evidence rather than overwriting it.
    with (
        Path(f"{prefix}.command.log").open("x") as output,
        Path(f"{prefix}.pss.jsonl").open("x") as log,
    ):
        child = None
        old_term = signal.signal(signal.SIGTERM, interrupted)
        try:
            child = subprocess.Popen(
                sys.argv[3:],
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while True:
                sample = snapshot(child.pid)
                log.write(json.dumps(sample) + "\n")
                log.flush()
                samples += 1
                incomplete += not sample["complete"]
                value = sample["tree_pss_kib"]
                if value is not None:
                    peak = value if peak is None else max(peak, value)
                if exited(child):
                    break
                time.sleep(interval)
        except (Exception, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            # A second interrupt must not skip worker cleanup or the summary.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                if child is not None:
                    exit_code = stop_group(child)
            except Exception as exc:
                error = f"{error or ''}; cleanup {type(exc).__name__}: {exc}"
            finally:
                signal.signal(signal.SIGINT, old_int)
                signal.signal(signal.SIGTERM, old_term)
        summary = {
            "argv": sys.argv[3:],
            "source_head_declared": os.environ.get("AIPERF_BENCH_SOURCE_HEAD"),
            "exit_code": exit_code,
            "sampler_error": error,
            "sample_interval_seconds": interval,
            "elapsed_ns": time.monotonic_ns() - started,
            "samples": samples,
            "incomplete_samples": incomplete,
            "sampled_process_tree_peak_pss_kib": peak,
            "scope": "observed descendants; sampler excluded; non-atomic snapshots; short-lived children may be missed; daemonization/group escape unsupported; not kernel PSS HWM",
        }
        log.write(json.dumps({"summary": summary}) + "\n")
        log.flush()
        print(json.dumps(summary))
    return 1 if error is not None or exit_code is None else exit_code


if __name__ == "__main__":
    sys.exit(main())
