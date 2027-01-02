# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure-time cluster diagnostics capture for Kubernetes E2E tests.

The CI workflows' "Collect cluster diagnostics on failure" step runs AFTER
the pytest session has torn down its fixtures — workloads deleted, operator
uninstalled, Kind cluster gone (``kind delete cluster --kubeconfig …`` also
prunes the context from the workflow's isolated kubeconfig) — so that step
alone captures nothing but empty output or ``connection refused to
localhost:8080``. This helper runs the
same capture from INSIDE the fixture teardown (operator fixture before
uninstall, cluster fixture before delete, where ``kind export logs`` still
finds terminated pods' container logs on the node filesystem), and only when
the session saw failures.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

from aiperf.common.aiperf_logger import AIPerfLogger

logger = AIPerfLogger(__name__)

_DIAG_TIMEOUT_SECONDS = 60


async def _run_capture(cmd: list[str], out_path: Path, timeout: int) -> None:
    """Run a command, writing combined stdout+stderr to ``out_path``.

    Best-effort by construction: every failure (timeout, non-zero exit,
    missing binary) is recorded in the output file, never raised — a
    diagnostics capture must not fail the test session's teardown.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            stdout = f"<timed out after {timeout}s: {' '.join(cmd)}>".encode()
    except Exception as exc:  # noqa: BLE001 — capture must never raise
        stdout = f"<capture failed: {exc}>".encode()
    out_path.write_bytes(stdout)


async def _capture_guarded(cmd: list[str], out_path: Path, timeout: int) -> None:
    """``_run_capture`` plus a last-resort guard: diagnostics must never break
    fixture teardown, even if the capture itself fails unexpectedly."""
    try:
        await _run_capture(cmd, out_path, timeout)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[diagnostics] capture failed for {out_path.name}: {exc}")


def _diagnostic_commands(context: str | None) -> list[tuple[str, list[str]]]:
    """(filename, kubectl command) pairs captured on every failure dump."""
    k = ["kubectl", *(["--context", context] if context else [])]
    return [
        ("all-resources.txt", [*k, "get", "all", "-A"]),
        ("events.txt", [*k, "get", "events", "-A", "--sort-by=.lastTimestamp"]),
        ("describe-nodes.txt", [*k, "describe", "nodes"]),
        ("describe-pods.txt", [*k, "describe", "pods", "-A"]),
        ("aiperfjobs.yaml", [*k, "get", "aiperfjobs", "-A", "-o", "yaml"]),
        ("aiperfsweeps.yaml", [*k, "get", "aiperfsweeps", "-A", "-o", "yaml"]),
        ("jobsets.yaml", [*k, "get", "jobsets", "-A", "-o", "yaml"]),
        ("pods.yaml", [*k, "get", "pods", "-A", "-o", "yaml"]),
    ]


async def dump_cluster_diagnostics(
    context: str | None,
    out_dir: Path,
    cluster_name: str | None = None,
    timeout: int = _DIAG_TIMEOUT_SECONDS,
) -> Path:
    """Dump cluster state and logs to ``out_dir``; never raises.

    Args:
        context: kubectl context of the cluster (None uses the default).
        out_dir: Destination directory (created if missing).
        cluster_name: When set (local Kind runs), also ``kind export logs``
            into ``out_dir/kind`` — that captures container logs of pods the
            test already deleted, which kubectl logs cannot reach.
        timeout: Per-command timeout in seconds.

    Returns:
        The output directory.
    """
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(f"[diagnostics] cannot create {out_dir}: {exc}")
        return out_dir
    logger.info(f"[diagnostics] Capturing cluster state to {out_dir}")

    for filename, cmd in _diagnostic_commands(context):
        await _capture_guarded(cmd, out_dir / filename, timeout)

    # Per-pod logs for everything still present.
    proc_out = out_dir / "_pod-index.txt"
    await _capture_guarded(
        [
            "kubectl",
            *(["--context", context] if context else []),
            "get",
            "pods",
            "-A",
            "-o",
            "jsonpath={range .items[*]}{.metadata.namespace} {.metadata.name}{'\\n'}{end}",
        ],
        proc_out,
        timeout,
    )
    for line in (proc_out.read_text() if proc_out.exists() else "").splitlines():
        namespace, _, pod = line.partition(" ")
        if not namespace or not pod:
            continue
        await _capture_guarded(
            [
                "kubectl",
                *(["--context", context] if context else []),
                "logs",
                "-n",
                namespace,
                pod,
                "--all-containers",
                "--prefix",
                "--tail=-1",
            ],
            out_dir / f"logs-{namespace}-{pod}.txt",
            timeout,
        )
    proc_out.unlink(missing_ok=True)

    # Previous instances of restarted containers. `kubectl logs` shows only the
    # live instance, but a container that crashed mid-run (Error exit, OOM) is
    # usually the one that explains the failure: a worker-group container that
    # exits 1 at the benchmark-duration boundary and restarts leaves the first
    # incarnation's log only in the previous instance.
    #
    # Scope: this pass only helps pods whose restartPolicy restarts containers
    # in place — the worker job uses OnFailure
    # (operator-objects crate, ``jobset`` module: build_worker_replicated_job), so a
    # crashed worker app container or bootstrap init container restarts in the
    # SAME pod and `--previous` reaches the dead instance. The controller job
    # uses Never (build_controller_replicated_job), so a crash of `controller`
    # or `results-sidecar` spawns a NEW pod with restartCount 0 that
    # `--previous` cannot help.
    #
    # Init containers restart counts live in .status.initContainerStatuses, so
    # both lists are indexed; init entries are marked `init/` (a container name
    # is a DNS_LABEL and can never contain '/', so the marker is unambiguous)
    # and get a `-previous-init` artifact suffix. Kubernetes admission enforces
    # unique container names across a pod's app and init containers, and the
    # distinct suffix keeps the artifact names disjoint regardless.
    #
    # The index query is filter-free jsonpath (restart counts are compared
    # here, not in the selector) so older kubectl clients still parse.
    restarted_out = out_dir / "_restarted-index.txt"
    await _capture_guarded(
        [
            "kubectl",
            *(["--context", context] if context else []),
            "get",
            "pods",
            "-A",
            "-o",
            "jsonpath={range .items[*]}{.metadata.namespace}{' '}{.metadata.name}{' '}"
            "{range .status.initContainerStatuses[*]}{'init/'}{.name}{':'}{.restartCount}{','}{end}"
            "{range .status.containerStatuses[*]}{.name}{':'}{.restartCount}{','}{end}"
            "{'\\n'}{end}",
        ],
        restarted_out,
        timeout,
    )
    for line in (
        restarted_out.read_text() if restarted_out.exists() else ""
    ).splitlines():
        namespace, _, rest = line.partition(" ")
        pod, _, containers = rest.partition(" ")
        if not namespace or not pod:
            continue
        for entry in containers.split(","):
            container, sep, restarts = entry.partition(":")
            if not sep or not container or not restarts.isdigit() or int(restarts) == 0:
                continue
            is_init = container.startswith("init/")
            container_name = container.removeprefix("init/")
            suffix = "-previous-init" if is_init else "-previous"
            await _capture_guarded(
                [
                    "kubectl",
                    *(["--context", context] if context else []),
                    "logs",
                    "-n",
                    namespace,
                    pod,
                    "-c",
                    container_name,
                    "--previous",
                    "--prefix",
                    "--tail=-1",
                ],
                out_dir / f"logs-{namespace}-{pod}-{container_name}{suffix}.txt",
                timeout,
            )
    restarted_out.unlink(missing_ok=True)

    if cluster_name:
        await _capture_guarded(
            ["kind", "export", "logs", str(out_dir / "kind"), "--name", cluster_name],
            out_dir / "kind-export.txt",
            timeout * 2,
        )

    logger.info(f"[diagnostics] Capture complete: {out_dir}")
    return out_dir


async def capture_job_pod_logs(
    namespace: str,
    job_id: str,
    *,
    out_dir: Path,
    context: str | None = None,
    timeout: int = _DIAG_TIMEOUT_SECONDS,
) -> Path:
    """Capture one job's pod logs while its pods still exist.

    ``capture_diagnostics`` runs from fixture teardown, which is too late for
    the chaos suites: each scenario deletes its AIPerfJob in the test's own
    ``finally``, and deleting the CR takes the JobSet and every controller and
    worker pod with it. By session teardown the logs of the test that actually
    hung are gone — only a worker that belongs to the last test in the file
    keeps its log, and even then its controller log is absent.

    Callers invoke this from the wait that times out, before that teardown.
    Pods are selected by ``aiperf.nvidia.com/job-id=<job_id>``, the label the
    operator stamps on every benchmark pod. The live container logs are written
    first; then, for every container whose ``restartCount`` is non-zero, the
    ``--previous`` log is written as well. A worker group that failed its run
    and was restarted by the JobSet is the usual explanation for a job that
    never reaches a terminal phase, and its terminal ``run_terminal`` line
    exists only in the dead instance.

    Best-effort by construction: every failure is written into the output file
    and never raised, so instrumentation cannot change a test's outcome.

    Args:
        namespace: Namespace holding the job's pods.
        job_id: Value of the ``aiperf.nvidia.com/job-id`` label (the CR name).
        out_dir: Destination directory (created if missing).
        context: Optional kubectl context.
        timeout: Per-command timeout in seconds.

    Returns:
        The output directory.
    """
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(f"[diagnostics] cannot create {out_dir}: {exc}")
        return out_dir
    logger.info(f"[diagnostics] Capturing job logs to {out_dir}")

    base = ["kubectl", *(["--context", context] if context else [])]

    # One index query for the pod names and per-container restart counts, so the
    # `--previous` pass needs no second API round trip per container. Init
    # container statuses live in their own list and are marked `init/` (a
    # container name is a DNS_LABEL and can never contain '/', so the marker is
    # unambiguous), matching the convention in `capture_diagnostics`.
    index_out = out_dir / "_job-pod-index.txt"
    await _capture_guarded(
        [
            *base,
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            f"aiperf.nvidia.com/job-id={job_id}",
            "-o",
            "jsonpath={range .items[*]}{.metadata.name}{' '}"
            "{range .status.initContainerStatuses[*]}{'init/'}{.name}{':'}{.restartCount}{','}{end}"
            "{range .status.containerStatuses[*]}{.name}{':'}{.restartCount}{','}{end}"
            "{'\\n'}{end}",
        ],
        index_out,
        timeout,
    )

    for line in (index_out.read_text() if index_out.exists() else "").splitlines():
        pod, _, containers = line.partition(" ")
        if not pod:
            continue
        await _capture_guarded(
            [
                *base,
                "logs",
                "-n",
                namespace,
                pod,
                "--all-containers",
                "--prefix",
                "--tail=-1",
            ],
            out_dir / f"logs-{namespace}-{pod}.txt",
            timeout,
        )
        for entry in containers.split(","):
            container, sep, restarts = entry.partition(":")
            if not sep or not container or not restarts.isdigit() or int(restarts) == 0:
                continue
            is_init = container.startswith("init/")
            container_name = container.removeprefix("init/")
            suffix = "-previous-init" if is_init else "-previous"
            await _capture_guarded(
                [
                    *base,
                    "logs",
                    "-n",
                    namespace,
                    pod,
                    "-c",
                    container_name,
                    "--previous",
                    "--prefix",
                    "--tail=-1",
                ],
                out_dir / f"logs-{namespace}-{pod}-{container_name}{suffix}.txt",
                timeout,
            )

    index_out.unlink(missing_ok=True)
    logger.info(f"[diagnostics] Job log capture complete: {out_dir}")
    return out_dir
