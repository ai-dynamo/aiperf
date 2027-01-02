# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kubectl wrapper utilities for Kubernetes E2E tests."""

from __future__ import annotations

import asyncio
import re
import subprocess
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import orjson

from aiperf.common.aiperf_logger import AIPerfLogger

logger = AIPerfLogger(__name__)


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    """Kill and reap a subprocess after its caller stops waiting."""
    with suppress(ProcessLookupError):
        proc.kill()
    await proc.wait()


async def run_argv(
    args: list[str], *, timeout: float = 120.0
) -> subprocess.CompletedProcess[str]:
    """Run a test-owned argv command with bounded capture and cleanup."""
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        await _terminate_process(proc)
        raise
    except asyncio.CancelledError:
        await _terminate_process(proc)
        raise
    return subprocess.CompletedProcess(
        args,
        proc.returncode,
        stdout.decode(errors="replace") if stdout else "",
        stderr.decode(errors="replace") if stderr else "",
    )


async def wait_for_cr_gone(
    kubectl: KubectlClient,
    kind: str,
    namespace: str,
    name: str,
    timeout: float,
) -> float:
    """Block until the CR is removed from the apiserver.

    Returns elapsed wall-clock seconds from call to disappearance, or
    raises ``TimeoutError`` after ``timeout`` seconds.

    Empty stdout only proves absence when kubectl actually succeeded. On a
    failed or timed-out get (RBAC revoked, apiserver paused, wrong context)
    stdout is also empty, which would report "the CR was cleaned up" for a
    call that never looked -- a false pass.
    """
    deadline = time.monotonic() + timeout
    start = time.monotonic()
    last_rc: int | None = None
    last_stderr = ""
    while time.monotonic() < deadline:
        res = await kubectl.run(
            "get",
            kind,
            name,
            "-n",
            namespace,
            "--ignore-not-found",
            "-o",
            "name",
            check=False,
        )
        last_rc, last_stderr = res.returncode, res.stderr.strip()
        if res.returncode == 0 and not res.stdout.strip():
            return time.monotonic() - start
        await asyncio.sleep(0.5)
    raise TimeoutError(
        f"{kind} {namespace}/{name} still present after {timeout} s "
        f"(last kubectl rc={last_rc}, stderr={last_stderr!r})"
    )


_FINALIZER_PATCH_ATTEMPTS = 5
"""Bounded read-modify-write attempts for a guarded finalizer patch.

Every attempt re-reads the object and re-issues a resourceVersion-guarded
JSON patch, so the only expected failure is a concurrent finalizer write
landing between the read and the patch — the operator's own release lands
in exactly that ~50 ms window after the first delete in
``delete_cr_twice``. Five attempts with a short backoff converge well
past that window; anything still failing then is a real error and raises.
"""

_FINALIZER_PATCH_RETRY_DELAY_S = 0.1


def _is_not_found(res: subprocess.CompletedProcess[str]) -> bool:
    """kubectl renders an apiserver NotFound as ``Error from server (NotFound)``."""
    return res.returncode != 0 and "(NotFound)" in res.stderr


_KUBECTL_INVALID_422_RE = re.compile(
    r'^(?:The request is invalid|The [^ \n]+ "[^"\n]+" is invalid)',
    re.MULTILINE,
)
"""kubectl's two stderr shapes for an apiserver 422 reason=Invalid.

kubectl handles a reason-Invalid StatusError in a dedicated ``checkErr``
branch (``pkg/cmd/util/helpers.go``, kubernetes/kubectl commit
6264485142) BEFORE the generic ``Error from server (%s)`` format, so a
422 NEVER prints ``(Invalid)``:

* no object details — a failed JSON-patch ``test`` op, which the
  apiserver answers via ``NewGenericServerResponse(422, ...)`` with an
  empty GroupResource and no name (``endpoints/handlers/patch.go``):
  ``The request is invalid: the server rejected our request due to an
  error in our request``
* with kind/name details — ``NewInvalid``, e.g. a finalizer add
  rejected on a terminating object:
  ``The <Kind> "<name>" is invalid: <field>: <cause>``

Both shapes are anchored at a line start because kubectl's error handler
prints the message as its own line (klog diagnostics get their own
``E<date>``-prefixed lines). Both verified byte-for-byte against kubectl
v1.37.1 replaying the apiserver's real 422 bodies.
"""


def _is_patch_conflict(res: subprocess.CompletedProcess[str]) -> bool:
    """kubectl renders 409 as ``(Conflict)``; 422 in its own two shapes.

    Both mean the guarded patch lost a race: the object changed between
    the read and the write (a failed ``test`` op on the resourceVersion,
    or the apiserver rejecting a finalizer add on a now-terminating
    object). The correct response is to re-read and retry — never to
    force the stale write through.

    A 409 renders through the generic branch as ``Error from server
    (Conflict): ...``. A 422 reason=Invalid is intercepted earlier by
    kubectl's dedicated branch and prints one of the two
    ``The ... invalid`` shapes above — kubectl never prints
    ``(Invalid)`` for it, so that marker is deliberately absent here.

    Over-broadening: a bare `` is invalid: `` substring could appear
    inside an unrelated message (e.g. an admission webhook's Forbidden
    text), but the anchored ``The <Kind> "<name>" is invalid`` shape
    cannot — such errors start their line with ``Error from server
    (<Reason>):``. And even a hypothetical false positive is bounded and
    safe: the retry re-reads and re-runs the same guarded patch, a
    deterministic rejection fails every attempt, and the helper raises
    with the real stderr — a misclassification can delay the raise by at
    most the retry budget, never turn a failure into a pass.
    """
    return res.returncode != 0 and (
        "(Conflict)" in res.stderr
        or _KUBECTL_INVALID_422_RE.search(res.stderr) is not None
    )


async def _read_finalizer_state(
    kubectl: KubectlClient, kind: str, namespace: str, name: str
) -> tuple[list[str], str] | None:
    """Read ``(finalizers, resourceVersion)`` in ONE get; None on NotFound.

    Both fields must come from the same object revision — a finalizer
    list from one read paired with a resourceVersion from another can
    straddle a concurrent write, which defeats the optimistic-concurrency
    guard the patch then relies on. Any get failure other than NotFound
    raises: a finalizer write based on an unreadable object is a guess.
    """
    res = await kubectl.run(
        "get",
        kind,
        name,
        "-n",
        namespace,
        "-o",
        "jsonpath={.metadata.resourceVersion}|{.metadata.finalizers}",
        check=False,
    )
    if res.returncode != 0:
        if _is_not_found(res):
            return None
        raise RuntimeError(
            f"kubectl get {kind} {namespace}/{name} failed "
            f"(rc={res.returncode}): {res.stderr.strip()!r}"
        )
    resource_version, _, raw = res.stdout.strip().partition("|")
    finalizers: list[str] = orjson.loads(raw) if raw else []
    return finalizers, resource_version


async def add_cr_finalizer(
    kubectl: KubectlClient,
    kind: str,
    namespace: str,
    name: str,
    finalizer: str,
) -> None:
    """Add ``finalizer`` to a CR's ``metadata.finalizers`` (idempotent).

    The write is a JSON patch that first ``test``s the just-read
    ``/metadata/resourceVersion`` — the same optimistic-concurrency guard
    the operator puts ahead of its own finalizer patches
    (``aiperf_kube::operator::engine``). A concurrent write
    (the operator attaching its finalizer during its first reconcile,
    another controller) then fails the precondition (409/422) instead of
    being silently overwritten by a stale whole-list merge, and the
    helper re-reads and retries. The JSON ``add`` replaces the whole
    member, which stays correct whether or not the array already exists
    (an ``add ... /metadata/finalizers/-`` append would fail when absent).

    Every failure other than a retryable conflict RAISES: a caller that
    pins an object with its own finalizer must know the pin actually
    landed before it relies on it — a silent failure here would turn a
    deterministic test back into a race.

    Note: a test-owned finalizer always carries a stuck-CR risk. If the
    test process is killed between this add and the matching
    :func:`remove_cr_finalizer` (CI timeout, SIGKILL), no ``finally``
    runs and the CR stays terminating, which hangs namespace teardown on
    it. The remedy is a manual strip (``kubectl patch <kind> <name> -n
    <ns> --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]'``)
    or ``KubectlClient.delete_namespace(wait=True)``, which strips
    finalizers off stuck CRs after 30 s.
    """
    last_error = ""
    for attempt in range(_FINALIZER_PATCH_ATTEMPTS):
        state = await _read_finalizer_state(kubectl, kind, namespace, name)
        if state is None:
            raise RuntimeError(
                f"cannot pin {kind} {namespace}/{name} with finalizer "
                f"{finalizer!r}: the object does not exist"
            )
        finalizers, resource_version = state
        if finalizer in finalizers:
            return
        patch = orjson.dumps(
            [
                {
                    "op": "test",
                    "path": "/metadata/resourceVersion",
                    "value": resource_version,
                },
                {
                    "op": "add",
                    "path": "/metadata/finalizers",
                    "value": [*finalizers, finalizer],
                },
            ]
        ).decode()
        res = await kubectl.run(
            "patch",
            kind,
            name,
            "-n",
            namespace,
            "--type=json",
            "-p",
            patch,
            check=False,
        )
        if res.returncode == 0:
            return
        if _is_not_found(res):
            raise RuntimeError(
                f"cannot pin {kind} {namespace}/{name} with finalizer "
                f"{finalizer!r}: the object disappeared mid-patch"
            )
        if not _is_patch_conflict(res):
            raise RuntimeError(
                f"kubectl patch {kind} {namespace}/{name} adding finalizer "
                f"{finalizer!r} failed (rc={res.returncode}): "
                f"{res.stderr.strip()!r}"
            )
        # Lost the race against a concurrent write: re-read and retry.
        last_error = res.stderr.strip()
        await asyncio.sleep(_FINALIZER_PATCH_RETRY_DELAY_S * (attempt + 1))
    raise RuntimeError(
        f"failed to add finalizer {finalizer!r} to {kind} {namespace}/{name} "
        f"after {_FINALIZER_PATCH_ATTEMPTS} guarded attempts; "
        f"last conflict: {last_error!r}"
    )


async def remove_cr_finalizer(
    kubectl: KubectlClient,
    kind: str,
    namespace: str,
    name: str,
    finalizer: str,
) -> None:
    """Remove ``finalizer`` from a CR's ``metadata.finalizers`` (idempotent).

    The write is a JSON patch that ``test``s the just-read
    ``/metadata/resourceVersion`` before the ``remove`` — the same guard
    the operator's own finalizer patches use. Without it, a whole-list
    merge can race the operator's finalizer release (in
    ``delete_cr_twice`` the removal runs ~50 ms after the first delete,
    exactly when the operator finishes its drain) and RE-ADD the released
    finalizer to the terminating object. The apiserver rejects that write
    (no new finalizers on a terminating object), and when the failure is
    swallowed the pin stays on the object: the caller's drain wait then
    reports a 60 s "operator wedged" timeout whose cause was this helper.
    The guarded patch instead fails its precondition (409/422) and is
    retried against a fresh read.

    Tolerates the object being already gone (NotFound on the read or the
    patch returns quietly): there is nothing left to release. Every other
    failure RAISES.
    """
    last_error = ""
    for attempt in range(_FINALIZER_PATCH_ATTEMPTS):
        state = await _read_finalizer_state(kubectl, kind, namespace, name)
        if state is None:
            return  # already gone -- nothing left to release
        finalizers, resource_version = state
        if finalizer not in finalizers:
            return
        patch = orjson.dumps(
            [
                {
                    "op": "test",
                    "path": "/metadata/resourceVersion",
                    "value": resource_version,
                },
                {
                    "op": "remove",
                    "path": f"/metadata/finalizers/{finalizers.index(finalizer)}",
                },
            ]
        ).decode()
        res = await kubectl.run(
            "patch",
            kind,
            name,
            "-n",
            namespace,
            "--type=json",
            "-p",
            patch,
            check=False,
        )
        if res.returncode == 0 or _is_not_found(res):
            return  # removed, or the object was reaped in between
        if not _is_patch_conflict(res):
            raise RuntimeError(
                f"kubectl patch {kind} {namespace}/{name} removing finalizer "
                f"{finalizer!r} failed (rc={res.returncode}): "
                f"{res.stderr.strip()!r}"
            )
        last_error = res.stderr.strip()
        await asyncio.sleep(_FINALIZER_PATCH_RETRY_DELAY_S * (attempt + 1))
    raise RuntimeError(
        f"failed to remove finalizer {finalizer!r} from {kind} "
        f"{namespace}/{name} after {_FINALIZER_PATCH_ATTEMPTS} guarded "
        f"attempts; last conflict: {last_error!r}"
    )


@asynccontextmanager
async def background_status(
    kubectl: KubectlClient,
    namespace: str,
    label: str = "STATUS",
    interval: int = 15,
):
    """Background task that periodically logs pod status and K8s events.

    Use as an async context manager around long-running waits to provide
    continuous visibility into cluster state without blocking the main flow.

    Args:
        kubectl: Kubectl client.
        namespace: Namespace to monitor.
        label: Log prefix label.
        interval: Seconds between status reports.
    """

    seen_events: set[str] = set()

    async def _report() -> None:
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    pods = await kubectl.get_pods(namespace)
                    if pods:
                        lines = [
                            f"  {p.name:<55} {p.phase:<12} "
                            f"ready={p.ready:<5} restarts={p.restarts}"
                            for p in pods
                        ]
                        logger.info(
                            f"[{label}] Pods in {namespace}:\n" + "\n".join(lines)
                        )
                    else:
                        logger.info(f"[{label}] No pods in {namespace} yet")
                except Exception:
                    pass

                try:
                    events = await kubectl.get_events(namespace, limit=8)
                    if events.strip():
                        raw_lines = events.rstrip().split("\n")
                        header = raw_lines[0] if raw_lines else ""
                        new_lines = []
                        for line in raw_lines[1:]:
                            stripped = line.strip()
                            if not stripped:
                                continue
                            # Strip the relative timestamp column (e.g. "15s", "2m30s")
                            # to avoid treating the same event as new when age changes.
                            parts = stripped.split(None, 1)
                            fingerprint = parts[1] if len(parts) > 1 else stripped
                            if fingerprint not in seen_events:
                                seen_events.add(fingerprint)
                                new_lines.append(line)
                        if new_lines:
                            logger.info(
                                f"[{label}] New events in {namespace}:\n"
                                + header
                                + "\n"
                                + "\n".join(new_lines)
                            )
                except Exception:
                    pass
        except asyncio.CancelledError:
            pass

    task = asyncio.create_task(_report(), name=f"status-reporter-{namespace}")
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@dataclass
class PodStatus:
    """Status of a Kubernetes pod."""

    name: str
    """Pod name."""

    namespace: str
    """Namespace the pod belongs to."""

    phase: str
    """Current pod phase (Running, Pending, Succeeded, Failed)."""

    ready: str
    """Ready container ratio string (e.g. '2/3')."""

    restarts: int
    """Total container restart count."""

    containers: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per-container status keyed by container name."""

    @property
    def is_ready(self) -> bool:
        """Check if pod is ready."""
        return (
            self.phase == "Running"
            and "/" in self.ready
            and self.ready.split("/")[0] == self.ready.split("/")[1]
        )

    @property
    def is_completed(self) -> bool:
        """Check if pod completed successfully."""
        return self.phase == "Succeeded" or self.phase == "Completed"

    @property
    def is_failed(self) -> bool:
        """Check if pod failed."""
        return self.phase == "Failed"


@dataclass
class JobSetStatus:
    """Status of a JobSet."""

    name: str
    """JobSet name."""

    namespace: str
    """Namespace the JobSet belongs to."""

    terminal_state: str | None
    """Terminal state (Completed, Failed) or None if still running."""

    completed: bool
    """Whether the JobSet has completed."""

    restarts: int
    """Number of JobSet restarts."""

    @property
    def is_completed(self) -> bool:
        """Check if JobSet completed."""
        return self.terminal_state == "Completed" or self.completed

    @property
    def is_failed(self) -> bool:
        """Check if JobSet failed."""
        return self.terminal_state == "Failed"


class KubectlClient:
    """Client for kubectl operations."""

    def __init__(
        self, context: str | None = None, kubeconfig: str | None = None
    ) -> None:
        """Initialize kubectl client.

        Args:
            context: Kubernetes context to use.
            kubeconfig: Path to kubeconfig file.
        """
        self.context = context
        self.kubeconfig = kubeconfig

    def _build_cmd(self, *args: str, namespace: str | None = None) -> list[str]:
        """Build kubectl command with common options."""
        cmd = ["kubectl"]

        if self.context:
            cmd.extend(["--context", self.context])

        if self.kubeconfig:
            cmd.extend(["--kubeconfig", self.kubeconfig])

        if namespace:
            cmd.extend(["-n", namespace])

        cmd.extend(args)
        return cmd

    async def run(
        self,
        *args: str,
        namespace: str | None = None,
        check: bool = True,
        capture_output: bool = True,
        timeout: int = 120,
    ) -> subprocess.CompletedProcess:
        """Run a kubectl command.

        Args:
            *args: Command arguments.
            namespace: Kubernetes namespace.
            check: Raise exception on failure.
            capture_output: Capture stdout/stderr.
            timeout: Timeout in seconds (prevents hangs on finalizers).

        Returns:
            Completed process result.
        """
        cmd = self._build_cmd(*args, namespace=namespace)
        logger.debug(lambda cmd=cmd: f"Running: {' '.join(cmd)}")

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE if capture_output else None,
            stderr=asyncio.subprocess.PIPE if capture_output else None,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            await _terminate_process(proc)
            logger.warning(f"kubectl timed out after {timeout}s: {' '.join(cmd)}")
            stdout = b""
            stderr = f"kubectl timed out after {timeout}s".encode()
        except asyncio.CancelledError:
            await _terminate_process(proc)
            raise

        result = subprocess.CompletedProcess(
            cmd,
            proc.returncode,
            stdout.decode() if stdout else "",
            stderr.decode() if stderr else "",
        )

        if check and result.returncode != 0:
            raise RuntimeError(f"kubectl command failed: {result.stderr}")

        return result

    async def apply(
        self,
        manifest: str,
        namespace: str | None = None,
        timeout: int = 120,
        field_validation: str | None = None,
    ) -> str:
        """Apply a YAML manifest.

        Args:
            manifest: YAML manifest content.
            namespace: Target namespace.
            timeout: Timeout in seconds (prevents hangs on finalizers/blocked
                admission webhooks).
            field_validation: Optional kubectl field-validation mode.

        Returns:
            Command output.
        """
        args = ["apply", "-f", "-"]
        if field_validation is not None:
            args.extend(["--field-validation", field_validation])
        cmd = self._build_cmd(*args, namespace=namespace)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=manifest.encode()), timeout=timeout
            )
        except TimeoutError:
            await _terminate_process(proc)
            logger.warning(f"kubectl apply timed out after {timeout}s: {' '.join(cmd)}")
            raise TimeoutError(
                f"kubectl apply timed out after {timeout}s: {' '.join(cmd)}"
            ) from None
        except asyncio.CancelledError:
            await _terminate_process(proc)
            raise

        if proc.returncode != 0:
            raise RuntimeError(f"Failed to apply manifest: {stderr.decode()}")

        return stdout.decode()

    async def apply_server_side(self, url: str) -> str:
        """Apply a manifest from URL with server-side apply.

        Args:
            url: URL to manifest.

        Returns:
            Command output.
        """
        result = await self.run("apply", "--server-side", "-f", url, check=True)
        return result.stdout

    async def apply_server_side_manifest(
        self,
        manifest: str,
        field_manager: str,
        force_conflicts: bool = False,
        timeout: int = 120,
    ) -> str:
        """Apply a YAML manifest from stdin with server-side apply.

        Args:
            manifest: YAML manifest content.
            field_manager: SSA field manager name taking ownership of the
                applied fields.
            force_conflicts: Take ownership of fields currently owned by
                other field managers (e.g. ``kubectl-client-side-apply``).
            timeout: Timeout in seconds (prevents hangs on finalizers/blocked
                admission webhooks).

        Returns:
            Command output.
        """
        args = ["apply", "--server-side", f"--field-manager={field_manager}"]
        if force_conflicts:
            args.append("--force-conflicts")
        args.extend(["-f", "-"])
        cmd = self._build_cmd(*args)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=manifest.encode()), timeout=timeout
            )
        except TimeoutError:
            await _terminate_process(proc)
            logger.warning(f"kubectl apply timed out after {timeout}s: {' '.join(cmd)}")
            raise TimeoutError(
                f"kubectl apply timed out after {timeout}s: {' '.join(cmd)}"
            ) from None
        except asyncio.CancelledError:
            await _terminate_process(proc)
            raise

        if proc.returncode != 0:
            raise RuntimeError(f"Failed to apply manifest: {stderr.decode()}")

        return stdout.decode()

    async def delete(
        self,
        resource: str,
        name: str | None = None,
        namespace: str | None = None,
        ignore_not_found: bool = True,
    ) -> None:
        """Delete a resource.

        Args:
            resource: Resource type (e.g., "deployment", "namespace").
            name: Resource name (optional).
            namespace: Namespace.
            ignore_not_found: Don't error if resource doesn't exist.
        """
        args = ["delete", resource]
        if name:
            args.append(name)
        if ignore_not_found:
            args.append("--ignore-not-found")

        await self.run(*args, namespace=namespace, check=True)

    async def get_json(
        self,
        resource: str,
        name: str | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Get resource as JSON.

        Args:
            resource: Resource type.
            name: Resource name (optional).
            namespace: Namespace.

        Returns:
            Resource data as dict or list.
        """
        args = ["get", resource, "-o", "json"]
        if name:
            args.append(name)

        result = await self.run(*args, namespace=namespace, check=True)
        return orjson.loads(result.stdout)

    async def get_pods(
        self, namespace: str, label_selector: str | None = None
    ) -> list[PodStatus]:
        """Get pods in a namespace, optionally filtered by label.

        Args:
            namespace: Kubernetes namespace.
            label_selector: Kubernetes label selector passed to ``kubectl -l``.

        Returns:
            List of pod statuses.
        """
        if label_selector:
            result = await self.run(
                "get",
                "pods",
                "-l",
                label_selector,
                "-o",
                "json",
                namespace=namespace,
            )
            data = orjson.loads(result.stdout)
        else:
            data = await self.get_json("pods", namespace=namespace)
        pods = []

        for item in data.get("items", []):
            metadata = item.get("metadata", {})
            status = item.get("status", {})

            containers = {}
            for cs in status.get("containerStatuses", []):
                containers[cs["name"]] = {
                    "ready": cs.get("ready", False),
                    "state": cs.get("state", {}),
                    "restartCount": cs.get("restartCount", 0),
                }

            ready_count = sum(1 for c in containers.values() if c["ready"])
            total_count = len(containers)
            ready_str = f"{ready_count}/{total_count}"

            total_restarts = sum(c["restartCount"] for c in containers.values())

            pods.append(
                PodStatus(
                    name=metadata.get("name", ""),
                    namespace=metadata.get("namespace", ""),
                    phase=status.get("phase", "Unknown"),
                    ready=ready_str,
                    restarts=total_restarts,
                    containers=containers,
                )
            )

        return pods

    @staticmethod
    def _parse_jobset_status(status: dict) -> tuple[str | None, bool, int]:
        """Parse terminal_state, completed, restarts from a JobSet .status dict.

        JobSet uses a conditions array (type=Completed/Failed, status=True/False)
        rather than a flat terminalState field.

        Returns:
            (terminal_state, completed, restarts)
        """
        terminal_state: str | None = None
        completed = False
        for condition in status.get("conditions", []):
            if condition.get("status") != "True":
                continue
            cond_type = condition.get("type", "")
            if cond_type == "Completed":
                terminal_state = "Completed"
                completed = True
            elif cond_type == "Failed":
                terminal_state = "Failed"
        return terminal_state, completed, status.get("restarts", 0)

    async def get_jobset(self, name: str, namespace: str) -> JobSetStatus:
        """Get JobSet status.

        Args:
            name: JobSet name.
            namespace: Kubernetes namespace.

        Returns:
            JobSet status.
        """
        data = await self.get_json("jobset", name, namespace=namespace)
        status = data.get("status", {})
        terminal_state, completed, restarts = self._parse_jobset_status(status)

        return JobSetStatus(
            name=data.get("metadata", {}).get("name", ""),
            namespace=namespace,
            terminal_state=terminal_state,
            completed=completed,
            restarts=restarts,
        )

    async def get_jobsets(self, namespace: str) -> list[JobSetStatus]:
        """Get all JobSets in a namespace.

        Args:
            namespace: Kubernetes namespace.

        Returns:
            List of JobSet statuses.
        """
        data = await self.get_json("jobset", namespace=namespace)
        jobsets = []

        for item in data.get("items", []):
            status = item.get("status", {})
            terminal_state, completed, restarts = self._parse_jobset_status(status)
            jobsets.append(
                JobSetStatus(
                    name=item.get("metadata", {}).get("name", ""),
                    namespace=namespace,
                    terminal_state=terminal_state,
                    completed=completed,
                    restarts=restarts,
                )
            )

        return jobsets

    async def get_logs(
        self,
        pod: str,
        container: str | None = None,
        namespace: str | None = None,
        tail: int | None = None,
    ) -> str:
        """Get pod logs.

        Args:
            pod: Pod name.
            container: Container name (optional).
            namespace: Namespace.
            tail: Number of lines to tail.

        Returns:
            Log content, or an inline ``<kubectl logs failed ...>`` marker when
            the fetch itself failed.

            A failed fetch is not returned as a bare ``""`` so diagnostic dumps
            stay informative: pod not found, container still ContainerCreating,
            a typo in the container name and "previous terminated container not
            found" are each distinguishable from a genuinely empty log.
        """
        args = ["logs", pod]
        if container:
            args.extend(["-c", container])
        if tail:
            args.extend(["--tail", str(tail)])

        result = await self.run(*args, namespace=namespace, check=False)
        if result.returncode != 0:
            target = f"{pod}/{container}" if container else pod
            return (
                f"<kubectl logs {target} failed rc={result.returncode}: "
                f"{result.stderr.strip()}>"
            )
        return result.stdout

    async def wait_for_rollout(
        self,
        resource: str,
        name: str,
        namespace: str | None = None,
        timeout: int = 120,
    ) -> bool:
        """Wait for a deployment rollout to complete.

        Args:
            resource: Resource type (e.g., "deployment").
            name: Resource name.
            namespace: Namespace.
            timeout: Timeout in seconds.

        Returns:
            True if rollout completed successfully.
        """
        result = await self.run(
            "rollout",
            "status",
            f"{resource}/{name}",
            f"--timeout={timeout}s",
            namespace=namespace,
            check=False,
            timeout=timeout + 10,
        )
        return result.returncode == 0

    async def wait_for_condition(
        self,
        resource: str,
        name: str,
        condition: str,
        namespace: str | None = None,
        timeout: int = 60,
    ) -> bool:
        """Wait for a resource condition.

        Args:
            resource: Resource type.
            name: Resource name.
            condition: Condition to wait for.
            namespace: Namespace.
            timeout: Timeout in seconds.

        Returns:
            True if condition met.
        """
        result = await self.run(
            "wait",
            f"--for=condition={condition}",
            f"--timeout={timeout}s",
            f"{resource}/{name}",
            namespace=namespace,
            check=False,
            timeout=timeout + 10,
        )
        return result.returncode == 0

    async def wait_for_jobset_completion(
        self,
        name: str,
        namespace: str,
        timeout: int = 300,
        poll_interval: int = 5,
    ) -> JobSetStatus:
        """Wait for a JobSet to complete.

        Args:
            name: JobSet name.
            namespace: Namespace.
            timeout: Timeout in seconds.
            poll_interval: Polling interval in seconds.

        Returns:
            Final JobSet status.

        Raises:
            TimeoutError: If timeout exceeded.
            RuntimeError: If JobSet failed.
        """
        start_time = asyncio.get_event_loop().time()

        while True:
            elapsed = asyncio.get_event_loop().time() - start_time

            if elapsed > timeout:
                raise TimeoutError(f"Timeout waiting for JobSet {name} completion")

            status = await self.get_jobset(name, namespace)

            if status.is_completed:
                return status

            if status.is_failed:
                raise RuntimeError(f"JobSet {name} failed")

            logger.info(
                f"JobSet {name}: state={status.terminal_state}, "
                f"restarts={status.restarts}, elapsed={elapsed:.0f}s"
            )
            await asyncio.sleep(poll_interval)

    async def namespace_exists(self, namespace: str) -> bool:
        """Check if a namespace exists.

        Args:
            namespace: Namespace name.

        Returns:
            True if namespace exists.
        """
        result = await self.run("get", "namespace", namespace, check=False)
        return result.returncode == 0

    async def create_namespace(self, namespace: str) -> None:
        """Create a namespace (idempotent - ignores AlreadyExists).

        Args:
            namespace: Namespace name.
        """
        result = await self.run("create", "namespace", namespace, check=False)
        if result.returncode != 0 and "AlreadyExists" not in result.stderr:
            raise RuntimeError(f"Failed to create namespace: {result.stderr}")

    async def delete_namespace(self, namespace: str, wait: bool = True) -> None:
        """Delete a namespace.

        Args:
            namespace: Namespace name.
            wait: Wait for deletion to complete.
        """
        logger.info(f"Deleting namespace {namespace} (wait={wait})")
        await self.delete("namespace", namespace, ignore_not_found=True)

        if wait:
            start = asyncio.get_event_loop().time()
            delay = 0.1
            finalizers_stripped = False
            while True:
                if not await self.namespace_exists(namespace):
                    elapsed = asyncio.get_event_loop().time() - start
                    logger.info(f"Namespace {namespace} deleted ({elapsed:.0f}s)")
                    return
                elapsed = asyncio.get_event_loop().time() - start
                if elapsed >= 30 and not finalizers_stripped:
                    finalizers_stripped = True
                    logger.warning(
                        f"Namespace {namespace} stuck after {elapsed:.0f}s, "
                        "stripping finalizers from remaining resources"
                    )
                    await self._force_remove_finalizers(namespace)
                if elapsed >= 90:
                    logger.warning(f"Namespace {namespace} still exists after 90s")
                    break
                if elapsed >= 10 and int(elapsed) % 10 < delay + 0.5:
                    logger.info(
                        f"Waiting for namespace {namespace} deletion ({elapsed:.0f}s)..."
                    )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 2.0)

    async def force_cleanup_namespace_pods(self, namespace: str) -> None:
        """Force-delete all pods in a namespace with finalizers stripped.

        Pods created by Jobs carry a `batch.kubernetes.io/job-tracking`
        finalizer held by the Job controller until the pod terminates
        gracefully. In tests we don't care about graceful shutdown, so we
        strip all pod finalizers and force-delete to unblock namespace
        termination immediately.
        """
        result = await self.run(
            "get",
            "pods",
            "-n",
            namespace,
            "-o",
            "jsonpath={.items[*].metadata.name}",
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return
        pod_names = result.stdout.strip().split()
        for name in pod_names:
            await self.run(
                "patch",
                "pod",
                name,
                "-n",
                namespace,
                "--type=json",
                '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                check=False,
            )
        await self.run(
            "delete",
            "pods",
            "--all",
            "-n",
            namespace,
            "--force",
            "--grace-period=0",
            "--ignore-not-found",
            check=False,
        )

    async def _force_remove_finalizers(self, namespace: str) -> None:
        """Remove finalizers from all resources in a namespace to unblock deletion."""
        for resource_type in (
            "aiperfjobs.aiperf.nvidia.com",
            "jobsets.jobset.x-k8s.io",
        ):
            result = await self.run(
                "get",
                resource_type,
                "-n",
                namespace,
                "-o",
                "jsonpath={.items[*].metadata.name}",
                check=False,
            )
            if result.returncode != 0 or not result.stdout.strip():
                continue
            for name in result.stdout.strip().split():
                patch_result = await self.run(
                    "patch",
                    resource_type.split(".")[0],
                    name,
                    "-n",
                    namespace,
                    "--type=json",
                    '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                    check=False,
                )
                if patch_result.returncode == 0:
                    logger.info(f"Removed finalizers from {resource_type}/{name}")

    async def get_configmap(
        self,
        name: str,
        namespace: str,
    ) -> dict[str, Any] | None:
        """Get ConfigMap data.

        Args:
            name: ConfigMap name.
            namespace: Namespace.

        Returns:
            ConfigMap data dict or None if not found.
        """
        result = await self.run(
            "get",
            "configmap",
            name,
            "-o",
            "json",
            namespace=namespace,
            check=False,
        )

        if result.returncode != 0:
            return None

        data = orjson.loads(result.stdout)
        return data.get("data", {})

    async def list_configmaps(self, namespace: str) -> list[str]:
        """List ConfigMap names in a namespace.

        Args:
            namespace: Namespace.

        Returns:
            List of ConfigMap names.
        """
        data = await self.get_json("configmap", namespace=namespace)
        return [
            item.get("metadata", {}).get("name", "") for item in data.get("items", [])
        ]

    async def get_events(
        self,
        namespace: str,
        sort_by: str = ".lastTimestamp",
        limit: int = 20,
    ) -> str:
        """Get namespace events.

        Args:
            namespace: Namespace.
            sort_by: Field to sort by.
            limit: Max events to return.

        Returns:
            Event output.
        """
        result = await self.run(
            "get",
            "events",
            f"--sort-by={sort_by}",
            namespace=namespace,
            check=False,
        )

        lines = result.stdout.strip().split("\n")
        if len(lines) > limit + 1:  # +1 for header
            lines = [lines[0]] + lines[-(limit):]

        return "\n".join(lines)

    @asynccontextmanager
    async def port_forward(
        self,
        pod: str,
        remote_port: int,
        local_port: int = 0,
        namespace: str | None = None,
    ):
        """Async context manager for kubectl port-forward to a pod.

        Args:
            pod: Pod name.
            remote_port: Port on the pod to forward.
            local_port: Local port to bind (0 = auto-select).
            namespace: Namespace.

        Yields:
            The local port that was bound.
        """
        import socket

        if local_port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", 0))
                local_port = s.getsockname()[1]

        cmd = self._build_cmd(
            "port-forward",
            pod,
            f"{local_port}:{remote_port}",
            namespace=namespace,
        )

        logger.info(f"Starting port-forward: {' '.join(cmd)}")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            await asyncio.sleep(2)
            if proc.returncode is not None:
                stderr = await proc.stderr.read() if proc.stderr else b""
                raise RuntimeError(f"Port-forward failed to start: {stderr.decode()}")

            yield local_port
        finally:
            if proc.returncode is None:
                proc.terminate()
                await proc.wait()
            else:
                logger.debug(f"Port-forward already exited (rc={proc.returncode})")

    async def wait_for_benchmark_api(
        self,
        pod: str,
        namespace: str,
        api_port: int = 9090,
        timeout: int = 300,
        poll_interval: int = 5,
    ) -> dict[str, Any]:
        """Wait for the benchmark API to report completion, fetch results, and shut down.

        Port-forwards to the controller pod's API, polls /api/results until the
        benchmark is complete, then calls POST /api/shutdown to let the pod exit.

        While polling, logs live progress (completed requests, throughput, errors)
        so operators can monitor the benchmark in real time.

        Args:
            pod: Controller pod name.
            namespace: Namespace.
            api_port: API port on the controller pod.
            timeout: Timeout in seconds.
            poll_interval: Polling interval in seconds.

        Returns:
            Results dict from /api/results.

        Raises:
            TimeoutError: If timeout exceeded waiting for benchmark completion.
        """
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        deadline = start_time + timeout
        max_consecutive_failures = 5

        while loop.time() < deadline:
            consecutive_failures = 0
            async with self.port_forward(
                pod, api_port, namespace=namespace
            ) as local_port:
                base_url = f"http://127.0.0.1:{local_port}"
                connector = aiohttp.TCPConnector()
                async with aiohttp.ClientSession(connector=connector) as session:
                    while loop.time() < deadline:
                        elapsed = loop.time() - start_time
                        api_status = None
                        try:
                            async with session.get(
                                f"{base_url}/api/results",
                                timeout=aiohttp.ClientTimeout(total=10),
                            ) as resp:
                                if resp.status == 200:
                                    data = await resp.json()
                                    api_status = data.get("status", "")
                                    consecutive_failures = 0
                                    if api_status in ("complete", "cancelled"):
                                        logger.info(
                                            f"Benchmark API reports status={api_status}"
                                        )
                                        await self._request_benchmark_shutdown(
                                            session, base_url
                                        )
                                        return data
                                    self._log_benchmark_progress(data, elapsed)
                        except aiohttp.ClientConnectorError:
                            consecutive_failures += 1
                            if consecutive_failures >= max_consecutive_failures:
                                logger.warning(
                                    f"Port-forward dead after {consecutive_failures} "
                                    "failures, restarting..."
                                )
                                break
                            logger.debug(lambda: "API not yet reachable, retrying...")
                        except Exception as e:
                            logger.debug(lambda e=e: f"API poll error: {e}")

                        if api_status == "running":
                            await self._log_live_progress(session, base_url, elapsed)
                        elif api_status != "connecting":
                            logger.info(
                                f"Benchmark in progress: elapsed={int(elapsed)}s, "
                                f"api={api_status or 'unknown'}"
                            )
                        remaining = deadline - loop.time()
                        if remaining > 0:
                            await asyncio.sleep(min(poll_interval, remaining))

        elapsed = loop.time() - start_time
        raise TimeoutError(
            f"Timeout waiting for benchmark completion via API "
            f"(pod={pod}, elapsed={elapsed:.0f}s)"
        )

    @staticmethod
    async def _request_benchmark_shutdown(
        session: aiohttp.ClientSession,
        base_url: str,
    ) -> None:
        """Request controller shutdown after its terminal result is captured."""
        try:
            async with session.post(
                f"{base_url}/api/shutdown",
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    logger.info("API shutdown requested successfully")
                else:
                    body = await resp.text()
                    logger.warning(f"API shutdown returned {resp.status}: {body}")
        except Exception as e:
            logger.warning(f"Failed to call /api/shutdown: {e}")

    @staticmethod
    def _log_benchmark_progress(data: dict[str, Any], elapsed: float) -> None:
        """Extract and log live progress from an /api/results response.

        Args:
            data: Response JSON from /api/results.
            elapsed: Seconds since benchmark started.
        """
        status = data.get("status", "unknown")
        inner = data.get("results", {})
        if isinstance(inner, dict):
            inner = inner.get("results", inner)

        if not isinstance(inner, dict):
            logger.info(f"[PROGRESS] elapsed={int(elapsed)}s status={status}")
            return

        completed = inner.get("completed")
        total = inner.get("total_expected")
        errors = inner.get("error_count", 0)

        # Extract throughput from records if available
        throughput = None
        records = inner.get("records", [])
        if isinstance(records, list):
            for rec in records:
                tag = rec.get("header", rec.get("tag", ""))
                if "request throughput" in tag.lower():
                    throughput = rec.get("avg")
                    break

        parts = [f"elapsed={int(elapsed)}s", f"status={status}"]
        if completed is not None and total is not None:
            parts.append(f"requests={completed}/{total}")
        elif completed is not None:
            parts.append(f"completed={completed}")
        if throughput is not None:
            parts.append(f"throughput={throughput:.1f} req/s")
        if errors:
            parts.append(f"errors={errors}")

        logger.info(f"[PROGRESS] {', '.join(parts)}")

    @staticmethod
    async def _log_live_progress(
        session: aiohttp.ClientSession,
        base_url: str,
        elapsed: float,
    ) -> None:
        """Fetch and log live progress from /api/progress endpoint.

        Args:
            session: Active aiohttp session.
            base_url: Base URL for the benchmark API.
            elapsed: Seconds since benchmark started.
        """
        try:
            async with session.get(
                f"{base_url}/api/progress",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status != 200:
                    return
                data = await resp.json()

            phases = data.get("phases", {})
            if not phases:
                return

            parts: list[str] = [f"elapsed={int(elapsed)}s"]
            for phase_name, stats in phases.items():
                completed = stats.get("requests_completed", 0)
                total = stats.get("total_expected_requests")
                pct = stats.get("requests_progress_percent")
                avg_lat = stats.get("avg_request_latency_ms")

                phase_parts = [f"phase={phase_name}"]
                if total:
                    phase_parts.append(f"requests={completed}/{total}")
                elif completed:
                    phase_parts.append(f"completed={completed}")
                if pct is not None:
                    phase_parts.append(f"progress={pct:.1f}%")
                if avg_lat is not None:
                    phase_parts.append(f"avg_latency={avg_lat:.0f}ms")

                parts.extend(phase_parts)

            logger.info(f"[LIVE] {', '.join(parts)}")
        except Exception:
            pass


async def assert_clusterrole_grants(
    kubectl: KubectlClient,
    name: str,
    *,
    api_group: str,
    resource: str,
    verbs: set[str],
) -> None:
    """Assert a ClusterRole grants ``verbs`` on ``api_group``/``resource``.

    ``kubectl auth can-i --as`` would be the direct check, but impersonation is
    commonly denied on shared clusters (403). Reading the ClusterRole rules is
    equivalent and works everywhere -- but only if the verbs are checked too:
    matching the apiGroup alone passes even when the granted verbs are
    read-only.
    """
    result = await kubectl.run("get", "clusterrole", name, "-o", "json", check=False)
    assert result.returncode == 0, (
        f"ClusterRole {name!r} is not readable: {result.stderr!r}"
    )

    granted: set[str] = set()
    for rule in orjson.loads(result.stdout).get("rules") or []:
        groups = rule.get("apiGroups") or []
        resources = rule.get("resources") or []
        if (api_group in groups or "*" in groups) and (
            resource in resources or "*" in resources
        ):
            granted.update(rule.get("verbs") or [])

    if "*" in granted:
        return
    missing = verbs - granted
    assert not missing, (
        f"ClusterRole {name!r} does not grant {sorted(missing)} on "
        f"{api_group}/{resource}; granted verbs: {sorted(granted)}"
    )
