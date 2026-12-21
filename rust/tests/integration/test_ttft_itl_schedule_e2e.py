# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TTFT/ITL functional measurement through the installed CLI.

This test drives one real ``aiperf profile`` run end to end against the in-repo
``aiperf-mock-server`` and checks that the report's TTFT and ITL *track the
server's declared schedule*.

Scope
-----
* Functional tracking, not performance. Two declared schedules are measured and
  compared for a differential; no throughput, latency-improvement, zero-copy or
  wire-byte-identity claim is made anywhere.
* The provenance file written next to the artifacts binds the binaries by path
  and SHA-256, the exact mock argv, the report, and a host/tenancy snapshot.
  ``latency_claimable`` is **always false on a shared venue**, regardless of how
  low the load looks: a container PID namespace cannot see foreign processes on
  the node, so a low ``load1`` plus an explicit flag never proves quiet. It can
  be true only for ``TTFT_ITL_SCHEDULE_VENUE_CLASS=dedicated`` with an
  operator-supplied node-wide tenancy proof
  (``TTFT_ITL_SCHEDULE_NODE_TENANCY_PROOF``, ``scope=node``) naming this host and
  showing no foreign workload. The functional assertions run and count under
  either label; only the latency-claimability marker changes.

Run:

    AIPERF_PROOF_HEAD=$(git rev-parse HEAD) \
    TTFT_ITL_SCHEDULE_VENUE_CLASS=shared \
    TTFT_ITL_SCHEDULE_REPORT_DIR=/reports \
    AIPERF_MOCK_SERVER_BIN=/path/to/aiperf-mock-server \
    PATH=/path/to/bin:$PATH \
        pytest -q tests/integration/test_ttft_itl_schedule_e2e.py -s

For a latency-claimable run, replace the venue line with
``TTFT_ITL_SCHEDULE_VENUE_CLASS=dedicated`` and add
``TTFT_ITL_SCHEDULE_NODE_TENANCY_PROOF=<proof>`` emitted by the dedicated host;
nothing in this harness can manufacture that proof. ``AIPERF_PROOF_HEAD`` is
recorded as an operator assertion; the provenance marks it ``verified: false``
unless it came from ``git rev-parse``.

An absent installed ``aiperf`` CLI skips (never passes), so a missing dependency
cannot be mistaken for a green run. An absent mock-server binary raises from
the shared fixture instead of skipping. Engine resolution is owned by the CLI;
a separate ``aiperf-engine`` install is not a precondition.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from tests.harness.ttft_itl_schedule_report import (
    metric_value,
    validate_node_tenancy_proof,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Two declared schedules. The high arm is deliberately far above the low arm so
# the differential is visible even under co-tenancy; neither value is a target.
HIGH_TTFT_MS = 140.0
HIGH_ITL_MS = 35.0
LOW_TTFT_MS = 40.0
LOW_ITL_MS = 8.0
OSL = 24
REQUEST_COUNT = 12
CONCURRENCY = 1
ARM_TIMEOUT_S = 240


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_binary(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        pytest.skip(
            f"installed {name!r} is absent from PATH; this TTFT/ITL test "
            "runs the public CLI end to end and cannot substitute a stub"
        )
    return found


def _loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except OSError:
        return "unavailable"


def _boot_id() -> str:
    try:
        return (
            Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return "unavailable"


def _mem_available_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        pass
    return None


def _foreign_workload() -> list[dict[str, str]]:
    """Best-effort census of foreign benchmark/build processes on this host.

    Reads ``/proc/*/comm`` only; unreadable entries are skipped. A container
    sees its own PID namespace, so this is honest about *this* view rather than
    a whole-node claim.
    """
    wanted = {
        "aiperf",
        "aiperf-engine",
        "aiperf-mock-server",
        "cargo",
        "rustc",
        "criterion",
    }
    found: list[dict[str, str]] = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if comm in wanted:
            found.append({"pid": entry.name, "comm": comm})
    return sorted(found, key=lambda row: int(row["pid"]))


def _host_snapshot() -> dict[str, object]:
    return {
        "hostname": platform.node(),
        "boot_id": _boot_id(),
        "uname": platform.platform(),
        "nproc": os.cpu_count(),
        "mem_available_mb": _mem_available_mb(),
        "loadavg": _loadavg(),
        "foreign_workload": _foreign_workload(),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _git_head_binding() -> dict[str, object]:
    """Record the candidate identity and how it was obtained.

    ``AIPERF_PROOF_HEAD`` is an operator assertion, not a verified binding: the
    harness records it as trusted input and marks ``verified`` false. Only a
    ``git rev-parse`` in the candidate worktree is reported as verified.
    """
    override = os.environ.get("AIPERF_PROOF_HEAD")
    if override:
        return {
            "value": override.strip(),
            "source": "AIPERF_PROOF_HEAD operator override",
            "verified": False,
        }
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    value = result.stdout.strip()
    return {
        "value": value or "unknown",
        "source": "git rev-parse in the candidate worktree",
        "verified": result.returncode == 0 and bool(value),
    }


def _run_profile(
    public_cli: str,
    artifact_dir: Path,
    *,
    server_url: str,
) -> subprocess.CompletedProcess[str]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    command = [
        public_cli,
        "profile",
        "--model",
        "openai/gpt-oss-120b",
        "--url",
        server_url,
        "--endpoint-type",
        "chat",
        "--streaming",
        "--osl",
        str(OSL),
        "--request-count",
        str(REQUEST_COUNT),
        "--concurrency",
        str(CONCURRENCY),
        "--workers-max",
        "1",
        "--ui",
        "simple",
        "--artifact-dir",
        str(artifact_dir),
    ]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=ARM_TIMEOUT_S,
        env=env,
        check=False,
    )


def _report_in(artifact_dir: Path) -> Path:
    matches = sorted(artifact_dir.glob("*aiperf-v2.json"))
    assert len(matches) == 1, (
        f"expected exactly one native-v2 report under {artifact_dir}, got {matches}"
    )
    return matches[0]


async def _measure_arm(
    mock_server_factory,
    public_cli: str,
    out_dir: Path,
    *,
    ttft_ms: float,
    itl_ms: float,
) -> dict[str, object]:
    before = _host_snapshot()
    async with mock_server_factory(
        ttft=ttft_ms,
        itl=itl_ms,
        ttft_jitter_cv=0.0,
        itl_jitter_cv=0.0,
        workers=1,
        processes=1,
    ) as server:
        before_profile = _host_snapshot()
        mock_binary = str(server.process.args[0])
        started = time.monotonic()
        completed = _run_profile(public_cli, out_dir, server_url=server.url)
        elapsed_s = time.monotonic() - started
        after_profile = _host_snapshot()

    assert completed.returncode == 0, (
        f"aiperf profile failed (exit {completed.returncode})\n"
        f"stdout={completed.stdout}\nstderr={completed.stderr}"
    )
    report_path = _report_in(out_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "declared": {"ttft_ms": ttft_ms, "itl_ms": itl_ms},
        "report_path": str(report_path),
        "report_sha256": _sha256(report_path),
        "ttft_ms": metric_value(report, "time_to_first_token", expected_unit="ms"),
        "itl_ms": metric_value(report, "inter_token_latency", expected_unit="ms"),
        "request_latency_ms": metric_value(
            report, "request_latency", expected_unit="ms"
        ),
        "request_count": metric_value(report, "request_count"),
        # The native-v2 report omits a zero error counter; completeness and
        # error-freedom are carried by these two present metrics instead.
        "completed_request_count": metric_value(report, "completed_request_count"),
        "request_error_rate": metric_value(report, "request_error_rate"),
        "wall_s": round(elapsed_s, 3),
        "host_before": before,
        "host_before_profile": before_profile,
        "host_after_profile": after_profile,
        "mock_binary": {"path": mock_binary, "sha256": _sha256(Path(mock_binary))},
        "mock_argv": list(server.process.args),
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ttft_itl_tracks_the_declared_schedule(
    mock_server_factory, tmp_path: Path
) -> None:
    """The CLI's TTFT/ITL must track two declared server schedules.

    What this proves: the streaming timing path reports values that move with the
    server's declared TTFT/ITL, with the expected ordering and a differential of
    the right sign and magnitude. What it never claims: a performance number, a
    zero-copy result, wire-byte identity, or a kernel invariant.
    """
    public_cli = _require_binary("aiperf")

    high = await _measure_arm(
        mock_server_factory,
        public_cli,
        tmp_path / "high",
        ttft_ms=HIGH_TTFT_MS,
        itl_ms=HIGH_ITL_MS,
    )
    low = await _measure_arm(
        mock_server_factory,
        public_cli,
        tmp_path / "low",
        ttft_ms=LOW_TTFT_MS,
        itl_ms=LOW_ITL_MS,
    )

    for arm in (high, low):
        assert arm["request_count"] == REQUEST_COUNT, arm
        assert arm["completed_request_count"] == REQUEST_COUNT, arm
        assert arm["request_error_rate"] == 0.0, arm
        assert arm["ttft_ms"] > 0.0, arm
        assert arm["itl_ms"] > 0.0, arm
        # Structural functional relation: a request cannot complete before its
        # first token. This is not a timing threshold and does not depend on load.
        assert arm["request_latency_ms"] >= arm["ttft_ms"], arm
        declared_ttft = arm["declared"]["ttft_ms"]
        declared_itl = arm["declared"]["itl_ms"]
        # The server sleeps at least the declared delay before the first token
        # and between decode tokens; the client can only add overhead.
        assert arm["ttft_ms"] >= declared_ttft * 0.8, arm
        assert arm["ttft_ms"] <= declared_ttft + 1000.0, arm
        assert arm["itl_ms"] >= declared_itl * 0.5, arm
        assert arm["itl_ms"] <= declared_itl * 4.0 + 5.0, arm

    # Differential: the high arm must read materially higher on both metrics.
    # Half the declared gap is the floor so co-tenancy jitter cannot fake it.
    ttft_gap = high["ttft_ms"] - low["ttft_ms"]
    itl_gap = high["itl_ms"] - low["itl_ms"]
    assert ttft_gap >= (HIGH_TTFT_MS - LOW_TTFT_MS) * 0.5, (high, low)
    assert itl_gap >= (HIGH_ITL_MS - LOW_ITL_MS) * 0.5, (high, low)

    venue_class = (
        os.environ.get("TTFT_ITL_SCHEDULE_VENUE_CLASS", "shared").strip().lower()
    )
    shared_venue = venue_class != "dedicated"
    node_proof_path = os.environ.get("TTFT_ITL_SCHEDULE_NODE_TENANCY_PROOF")
    node_proof, node_proof_error = _read_node_proof(node_proof_path)
    proof_valid = validate_node_tenancy_proof(node_proof, platform.node())
    latency_claimable = bool(
        not shared_venue and node_proof_error is None and proof_valid
    )

    provenance = {
        "schema": "ttft-itl-schedule-functional-v1",
        "head_binding": _git_head_binding(),
        "claim": (
            "functional TTFT/ITL tracking of the declared mock schedule through "
            "the installed CLI; NOT a performance, zero-copy or byte-identity claim"
        ),
        "performance_claim": False,
        "latency_improvement_claim": False,
        "zero_copy_claim": False,
        "wire_byte_identity_claim": False,
        "venue_class": venue_class,
        "shared_venue": shared_venue,
        "pod_pid_namespace_limit": (
            "a container PID namespace cannot see foreign processes on the node; "
            "a low load1 plus an explicit flag never proves quiet"
        ),
        "node_tenancy_proof": {
            "path": node_proof_path,
            "error": node_proof_error,
            "valid": proof_valid,
            "proof": node_proof,
        },
        "latency_claimable": latency_claimable,
        "venue_gate": (
            "latency_claimable is true only for TTFT_ITL_SCHEDULE_VENUE_CLASS=dedicated "
            "with an operator-supplied TTFT_ITL_SCHEDULE_NODE_TENANCY_PROOF (scope=node) "
            "that names this host, carries a present foreign_workload list, and "
            "shows it empty; a shared venue is always false regardless of load"
        ),
        "declared_schedule": {
            "mock_server": high["mock_binary"],
            "mock_argv": high["mock_argv"],
        },
        "binaries": {
            "aiperf": {"path": public_cli, "sha256": _sha256(Path(public_cli))},
            # Engine resolution is owned by the CLI; a separate aiperf-engine
            # install is not a precondition.
            "aiperf-engine": (
                {"path": engine, "sha256": _sha256(Path(engine))}
                if (engine := shutil.which("aiperf-engine"))
                else {
                    "path": None,
                    "note": "not installed; engine resolution is CLI-owned",
                }
            ),
        },
        "osl": OSL,
        "request_count": REQUEST_COUNT,
        "concurrency": CONCURRENCY,
        "arms": {"high": high, "low": low},
        "differentials": {"ttft_ms": ttft_gap, "itl_ms": itl_gap},
        "host_after": _host_snapshot(),
    }

    report_dir = os.environ.get("TTFT_ITL_SCHEDULE_REPORT_DIR")
    destination = Path(report_dir) if report_dir else tmp_path
    destination.mkdir(parents=True, exist_ok=True)
    provenance_path = destination / "ttft-itl-schedule-provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"TTFT/ITL provenance: {provenance_path}")
    if not latency_claimable:
        print(
            "TTFT/ITL: functional tracking proven under the "
            f"'{venue_class}' venue label; no latency claim is recorded"
        )


def _read_node_proof(path: str | None) -> tuple[dict | None, str | None]:
    """Read the operator-supplied node-wide tenancy proof, if any.

    The harness can validate the proof's shape and host binding, not its
    provenance: only a dedicated host can actually produce a node-scope census.
    A missing or malformed proof therefore fails closed.
    """
    if not path:
        return None, "TTFT_ITL_SCHEDULE_NODE_TENANCY_PROOF not supplied"
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, f"unreadable node tenancy proof: {error}"
    if not isinstance(data, dict):
        return None, "node tenancy proof is not a JSON object"
    return data, None
