# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chaos injection helper.

Wraps the raw kubectl surface with a narrow, intent-revealing API for
the fault scenarios exercised in this suite.

Usage::

    async def test_example(chaos_injector: ChaosInjector) -> None:
        await chaos_injector.delete_cr_no_wait("aiperf-jobs-master", "foo")
        await chaos_injector.wait_for_cr_gone("aiperf-jobs-master", "foo", timeout=30)
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE
from tests.kubernetes.helpers.diagnostics import capture_job_pod_logs
from tests.kubernetes.helpers.kubectl import (
    KubectlClient,
    add_cr_finalizer,
    remove_cr_finalizer,
    wait_for_cr_gone,
)

logger = logging.getLogger(__name__)


OPERATOR_NAMESPACE = DEFAULT_OPERATOR_NAMESPACE
"""Chart-default operator namespace; overridden per-instance via
``ChaosInjector(operator_namespace=...)`` so a cluster that installs the
operator elsewhere (``--k8s-operator-namespace``) is still targetable."""
OPERATOR_SELECTOR = "app.kubernetes.io/name=aiperf-operator"
AIPERF_CLAIM_ANNOTATION = "aiperf.nvidia.com/completion-claimed"
AIPERF_BENCHMARK_COMPLETE_ANNOTATION = "aiperf.nvidia.com/benchmark-complete"


def assert_second_delete_landed_on_pinned_cr(
    second_rc: int, second_stderr: str, hold_finalizer: str
) -> None:
    """The c3 assertion: the pinned CR must survive until the duplicate delete.

    The test-owned finalizer pins the CR across both deletes, so the
    duplicate MUST have landed on the terminating object (rc=0). Any
    non-zero rc -- including a NotFound -- means the object vanished
    despite the pin, which is the operator regression the c3 tests exist
    to catch; it must fail the run, not pass as a quiet timing-dependent
    branch.

    This is the single definition both c3 cluster tests (the direct-injector
    ``test_chaos_cancellation`` and its unified port) assert with, and
    the unit suite
    (``tests.unit.kubernetes.test_chaos_delete_twice_hold_finalizer``)
    drives it against a finalizer-aware fake so the regression path is
    proven against the REAL assertion, not a local paraphrase of it.
    """
    assert second_rc == 0, (
        f"Second delete rc={second_rc} stderr={second_stderr!r} -- the "
        f"test-owned finalizer {hold_finalizer!r} pinned the CR "
        f"across both deletes, so the duplicate delete must have landed "
        f"on the terminating object; the object disappearing early is "
        f"an operator regression"
    )


@dataclass(frozen=True)
class ChaosTimings:
    """Shared timeouts used by chaos scenarios."""

    cr_cleanup_seconds: float = 60.0
    """How long we wait for a deleted CR + JobSet + pods to vanish."""

    pod_termination_grace: float = 90.0
    """Pods can hold for ~30 s after SIGTERM + GC cascade latency on kind.

    Decomposed: 30 s terminationGracePeriodSeconds (default Kubernetes) +
    up to 60 s for the owner-reference GC controller to propagate the
    CR→JobSet→Job→Pod deletion cascade on a loaded kind cluster.  45 s
    was sufficient on idle clusters but failed intermittently when other
    chaos tests ran back-to-back and left the GC controller backlogged.
    """

    operator_recovery_seconds: float = 30.0
    """How long a new operator pod has to become Ready after a kill."""

    completion_wait_seconds: float = 180.0
    """Max wait for an AIPerfJob to reach a terminal phase."""


class ChaosInjector:
    """Inject faults against a running AIPerfJob deployment.

    Every method is async and delegates to ``KubectlClient``; no direct
    subprocess calls so the helper composes cleanly with the existing
    test harness.
    """

    def __init__(
        self,
        kubectl: KubectlClient,
        operator_namespace: str = OPERATOR_NAMESPACE,
        diagnostics_dir: str | None = None,
    ) -> None:
        """Initialize the injector.

        Args:
            kubectl: Async kubectl wrapper pinned to the chaos cluster.
            operator_namespace: Namespace hosting the operator Deployment.
                Defaults to the chart default; pass
                ``k8s_settings.operator_namespace`` to follow
                ``--k8s-operator-namespace``.
            diagnostics_dir: Directory to dump a stuck job's pod logs into
                when a phase wait times out, before the test's teardown
                deletes the CR and its pods. ``None`` disables the capture.
        """
        self.kubectl = kubectl
        self.operator_namespace = operator_namespace
        self.diagnostics_dir = diagnostics_dir
        self.timings = ChaosTimings()

    async def delete_cr_no_wait(self, namespace: str, name: str) -> float:
        """Delete an AIPerfJob CR without blocking on finalizer removal.

        Returns the monotonic timestamp at which the delete call was
        issued so tests can compute cleanup latency.
        """
        ts = time.monotonic()
        await self.kubectl.run(
            "delete",
            "aiperfjob",
            name,
            "-n",
            namespace,
            "--wait=false",
            "--ignore-not-found",
            check=False,
        )
        return ts

    async def delete_cr_twice(
        self, namespace: str, name: str, *, hold_finalizer: str | None = None
    ) -> tuple[int, int, str]:
        """Delete an AIPerfJob CR twice in rapid succession.

        Returns ``(first_rc, second_rc, second_stderr)``. The CR carries
        the operator finalizer, so the first delete only starts deletion —
        the object stays readable (terminating) until the operator
        releases the finalizer. The second delete fires WITHOUT waiting
        for that.

        When ``hold_finalizer`` is given, the caller's own finalizer is
        added to the CR BEFORE the first delete and removed only AFTER
        the second: the object is then guaranteed to still be
        terminating when the duplicate delete lands, so ``second_rc ==
        0`` (the apiserver accepts a duplicate delete of a terminating
        object) is deterministic rather than a race against the
        operator's finalizer release. A regression that lets the object
        disappear before the second delete — the operator stripping
        foreign finalizers, or reaping the object outright — surfaces as
        a non-zero ``second_rc`` the caller asserts on, instead of
        passing invisibly as a timing-dependent NotFound.

        Without ``hold_finalizer`` the second delete races the operator's
        finalizer release: rc=0 and a NotFound non-zero rc are both
        legitimate and the caller decides via the returned stderr.

        Only after both deletes (and the hold release) does this wait
        for the CR to disappear, so a duplicate delete that wedges the
        operator (finalizer never released) fails the caller as a
        timeout here instead of passing silently.

        Note: a test-owned finalizer always carries a stuck-CR risk — if
        the test process is killed between the add and the release (CI
        timeout, SIGKILL), no ``finally`` runs and the CR stays
        terminating, which hangs namespace teardown on it. See
        ``add_cr_finalizer`` for the remedy.
        """
        if hold_finalizer is not None:
            await add_cr_finalizer(
                self.kubectl, "aiperfjob", namespace, name, hold_finalizer
            )
        first = await self.kubectl.run(
            "delete",
            "aiperfjob",
            name,
            "-n",
            namespace,
            "--wait=false",
            check=False,
        )
        await asyncio.sleep(0.05)
        second = await self.kubectl.run(
            "delete",
            "aiperfjob",
            name,
            "-n",
            namespace,
            "--wait=false",
            check=False,
        )
        if hold_finalizer is not None:
            await remove_cr_finalizer(
                self.kubectl, "aiperfjob", namespace, name, hold_finalizer
            )
        await self.wait_for_cr_gone(namespace, name)
        return first.returncode, second.returncode, second.stderr.strip()

    async def kill_operator_pod(self, force: bool = True) -> None:
        """Force-delete the operator pod (ReplicaSet will spawn a new one)."""
        args = [
            "delete",
            "pod",
            "-l",
            OPERATOR_SELECTOR,
            "-n",
            self.operator_namespace,
            "--ignore-not-found",
        ]
        if force:
            args.extend(["--grace-period=0", "--force"])
        await self.kubectl.run(*args, check=False)

    async def stamp_completion_claim(
        self, namespace: str, name: str, timestamp_iso: str | None = None
    ) -> None:
        """Manually set the `completion-claimed` annotation on a CR.

        Simulates "operator crashed after claiming but before finishing
        handle_completion". Used to exercise the recovery path that
        new-process monitor ticks must take when the claim annotation
        is already present.
        """
        ts = timestamp_iso or datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%S.000000Z"
        )
        await self.kubectl.run(
            "annotate",
            "aiperfjob",
            name,
            "-n",
            namespace,
            f"{AIPERF_CLAIM_ANNOTATION}={ts}",
            "--overwrite",
            check=True,
        )

    async def kill_container_in_pod(
        self, namespace: str, pod: str, container: str
    ) -> None:
        """Kill a specific container inside a multi-container pod.

        Uses ``kubectl exec`` with ``kill -KILL 1`` against the target
        container. The JobSet Job spec decides whether kubelet restarts
        it; for AIPerf's controller pod none of the service containers
        restart by default, so this is effectively an unrecoverable fault.
        """
        await self.kubectl.run(
            "exec",
            pod,
            "-c",
            container,
            "-n",
            namespace,
            "--",
            "sh",
            "-c",
            "kill -KILL 1",
            check=False,
        )

    async def wait_for_cr_gone(
        self, namespace: str, name: str, timeout: float | None = None
    ) -> float:
        """Block until the CR is removed from the apiserver.

        Returns elapsed wall-clock seconds from call to disappearance,
        or raises ``TimeoutError`` after the timeout.
        """
        return await wait_for_cr_gone(
            self.kubectl,
            "aiperfjob",
            namespace,
            name,
            timeout or self.timings.cr_cleanup_seconds,
        )

    async def wait_for_pods_gone(
        self, namespace: str, timeout: float | None = None
    ) -> float:
        """Block until all pods in the namespace are reaped."""
        deadline = time.monotonic() + (timeout or self.timings.pod_termination_grace)
        start = time.monotonic()
        last_rc: int | None = None
        last_stderr = ""
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "pods",
                "-n",
                namespace,
                "-o",
                "name",
                check=False,
            )
            # See wait_for_cr_gone: absence is only believable when the get
            # succeeded, otherwise a broken kubectl call reads as "all reaped".
            last_rc, last_stderr = res.returncode, res.stderr.strip()
            if res.returncode == 0 and not res.stdout.strip():
                return time.monotonic() - start
            await asyncio.sleep(0.5)
        raise TimeoutError(
            f"Pods in namespace {namespace} still present after "
            f"{timeout or self.timings.pod_termination_grace} s "
            f"(last kubectl rc={last_rc}, stderr={last_stderr!r})"
        )

    async def wait_for_operator_ready(self, timeout: float | None = None) -> float:
        """Block until an operator pod is Ready (2/2)."""
        deadline = time.monotonic() + (
            timeout or self.timings.operator_recovery_seconds
        )
        start = time.monotonic()
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "pods",
                "-l",
                OPERATOR_SELECTOR,
                "-n",
                self.operator_namespace,
                "-o",
                "jsonpath={.items[*].status.containerStatuses[*].ready}",
                check=False,
            )
            readys = res.stdout.strip().split()
            if readys and all(r == "true" for r in readys):
                return time.monotonic() - start
            await asyncio.sleep(0.5)
        raise TimeoutError(
            f"Operator pod did not reach Ready within "
            f"{timeout or self.timings.operator_recovery_seconds} s"
        )

    _TERMINAL_PHASES: frozenset[str] = frozenset({"Completed", "Failed"})

    async def wait_for_phase(
        self,
        namespace: str,
        name: str,
        phases: tuple[str, ...],
        timeout: float | None = None,
        *,
        current_phase: str | None = None,
    ) -> str:
        """Block until CR ``.status.phase`` is one of ``phases``.

        When ``current_phase`` is set, also require ``.status.currentPhase``
        to match. Useful for ``wait_for_phase(..., ("Running",),
        current_phase="profiling")`` to catch actively-benchmarking state.
        Returns the phase that was observed.

        If the CR reaches a terminal phase (Completed or Failed) that is NOT
        in ``phases``, raises ``TimeoutError`` immediately rather than waiting
        out the full timeout — a terminal phase cannot transition away, so
        polling further is pointless.
        """
        deadline = time.monotonic() + (timeout or self.timings.completion_wait_seconds)
        observed_phase = ""
        observed_current_phase = ""
        polls = 0
        failed_polls = 0
        last_stderr = ""
        target_phases = frozenset(phases)
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "aiperfjob",
                name,
                "-n",
                namespace,
                "-o",
                "jsonpath={.status.phase}|{.status.currentPhase}",
                check=False,
            )
            polls += 1
            if res.returncode != 0:
                failed_polls += 1
                last_stderr = res.stderr.strip()
            phase, _, curr = res.stdout.strip().partition("|")
            observed_phase = phase
            observed_current_phase = curr
            if phase in phases and (current_phase is None or curr == current_phase):
                return phase
            # If we land on a terminal phase that is not one we're waiting for,
            # bail immediately — the CR cannot escape a terminal state.
            if phase in self._TERMINAL_PHASES and phase not in target_phases:
                # A job that failed rather than hung loses its pods to the
                # caller's teardown the same way — capture before raising.
                await self._capture_stuck_job_logs(namespace, name)
                raise TimeoutError(
                    f"AIPerfJob {namespace}/{name} reached terminal phase "
                    f"{phase!r} (currentPhase={curr!r}) but expected one of "
                    f"{phases} (currentPhase={current_phase!r}); aborting early"
                )
            await asyncio.sleep(1.0)
        # An empty phase is ambiguous on its own: the CR may not exist, may not
        # be readable, or may exist with no .status yet. Say which, otherwise
        # every one of those failures reads as phase='' and is undiagnosable.
        if polls and failed_polls == polls:
            detail = (
                f"the CR was never readable -- all {polls} kubectl get(s) "
                f"failed, last stderr={last_stderr!r}"
            )
        elif not observed_phase:
            detail = (
                "the CR was readable but never had .status.phase set "
                "(operator did not reconcile it)"
            )
        else:
            detail = (
                f"observed phase={observed_phase!r}, "
                f"currentPhase={observed_current_phase!r}"
            )
        await self._capture_stuck_job_logs(namespace, name)
        raise TimeoutError(
            f"AIPerfJob {namespace}/{name} did not reach phase "
            f"{phases} (currentPhase={current_phase!r}) within "
            f"{timeout or self.timings.completion_wait_seconds} s ({detail})"
        )

    async def _capture_stuck_job_logs(self, namespace: str, name: str) -> None:
        """Preserve a stuck job's pod logs before the caller's teardown deletes them.

        Same contract as ``OperatorDeployer._capture_stuck_job_logs``: every
        chaos scenario deletes its AIPerfJob in a ``finally``, taking the
        JobSet and its pods with it, so the session-level dump never sees the
        hang. Best-effort — a capture failure must never replace the
        ``TimeoutError`` the caller is about to raise.
        """
        if not self.diagnostics_dir:
            return
        out_dir = Path(self.diagnostics_dir) / "stuck-jobs" / f"{namespace}-{name}"
        try:
            await capture_job_pod_logs(namespace, name, out_dir=out_dir)
        except Exception as exc:  # noqa: BLE001 — diagnostics must never mask the timeout
            logger.warning(f"[diagnostics] stuck-job capture failed: {exc}")

    async def read_claim_annotation(self, namespace: str, name: str) -> str | None:
        """Return the current `completion-claimed` annotation value, or None.

        Uses `-o yaml` then greps for the key because kubectl's jsonpath
        does not handle annotation keys containing `/` cleanly.
        """
        res = await self.kubectl.run(
            "get",
            "aiperfjob",
            name,
            "-n",
            namespace,
            "-o",
            "yaml",
            check=False,
        )
        for line in res.stdout.splitlines():
            stripped = line.strip()
            prefix = f"{AIPERF_CLAIM_ANNOTATION}:"
            if stripped.startswith(prefix):
                value = stripped[len(prefix) :].strip()
                return value.strip('"').strip("'") or None
        return None

    async def get_controller_pod_name(
        self,
        namespace: str,
        job_name: str,
        *,
        timeout: float = 60.0,
    ) -> str:
        """Return the controller pod name for an AIPerfJob.

        The JobSet spawns a single controller replica named
        ``aiperf-<job>-controller-0-0-...``; we match the standard
        ``jobset.sigs.k8s.io/replicatedjob-name=controller`` label.

        Raises:
            RuntimeError: When no controller pod is present (e.g. job still
                Pending or already reaped).
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "pods",
                "-n",
                namespace,
                "-l",
                f"jobset.sigs.k8s.io/jobset-name=aiperf-{job_name},"
                "jobset.sigs.k8s.io/replicatedjob-name=controller",
                "-o",
                "jsonpath={.items[0].metadata.name}",
                check=False,
            )
            name = res.stdout.strip()
            if name:
                return name
            await asyncio.sleep(1.0)
        raise RuntimeError(
            f"no controller pod found for AIPerfJob {namespace}/{job_name} "
            f"(label jobset.sigs.k8s.io/jobset-name=aiperf-{job_name}); "
            "is the job still Pending?"
        )

    async def get_worker_pod_names(self, namespace: str, job_name: str) -> list[str]:
        """Return every worker pod name for an AIPerfJob.

        Matches the ``replicatedjob-name=workers`` label that the JobSet
        applies to every worker pod. Returns an empty list when the job
        has not yet created workers.
        """
        res = await self.kubectl.run(
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            f"jobset.sigs.k8s.io/jobset-name=aiperf-{job_name},"
            "jobset.sigs.k8s.io/replicatedjob-name=workers",
            "-o",
            "jsonpath={.items[*].metadata.name}",
            check=False,
        )
        names = res.stdout.strip().split()
        return [n for n in names if n]

    async def get_mock_server_pod_name(
        self, namespace: str = "default", deployment: str = "aiperf-mock-server"
    ) -> str:
        """Return the mock-server pod name that serves benchmark traffic.

        The k8s test harness runs a single-replica ``aiperf-mock-server``
        Deployment in the ``default`` namespace (see ``tests/kubernetes/conftest.py``).

        Raises:
            RuntimeError: When no pod matches (deployment missing or
                scaled to zero).
        """
        res = await self.kubectl.run(
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            f"app={deployment}",
            "-o",
            "jsonpath={.items[0].metadata.name}",
            check=False,
        )
        name = res.stdout.strip()
        if not name:
            raise RuntimeError(
                f"no pod found for mock-server deployment {namespace}/{deployment} "
                "(expected label app=aiperf-mock-server); has the fixture been deployed?"
            )
        return name

    async def kill_container_by_pid(
        self,
        pod: str,
        container_pid: int,
        namespace: str,
        exec_container: str,
    ) -> None:
        """Kill a sibling container by PID via shared-PID-namespace exec.

        Requires the pod to have been rendered with
        ``spec.shareProcessNamespace: true`` (see
        ``AIPERF_K8S_SHARE_PROCESS_NAMESPACE``). ``kubectl exec`` into
        ``exec_container`` and issue ``kill -9 <pid>`` against the target
        PID, which the kernel resolves to a sibling container because the
        PID namespace is shared.

        Args:
            pod: Pod name hosting both containers.
            container_pid: PID of the target process (obtain via
                ``kubectl exec <pod> -c <any> -- pgrep -n <name>`` upstream).
            namespace: Namespace of the pod.
            exec_container: Container to exec into to issue the kill
                (must have ``sh`` on PATH).
        """
        await self.kubectl.run(
            "exec",
            pod,
            "-c",
            exec_container,
            "-n",
            namespace,
            "--",
            "sh",
            "-c",
            f"kill -9 {container_pid}",
            check=False,
        )

    async def wait_for_container_restart(
        self,
        pod: str,
        container: str,
        namespace: str,
        *,
        since_count: int,
        timeout: float = 60.0,
    ) -> int:
        """Poll ``containerStatuses[].restartCount`` until it exceeds ``since_count``.

        Args:
            pod: Pod name.
            container: Container name within the pod.
            namespace: Namespace of the pod.
            since_count: Baseline restartCount captured before the fault
                injection (tests must snapshot this first).
            timeout: Max seconds to wait for a new restart to be observed.

        Returns:
            The observed restartCount (strictly greater than ``since_count``).

        Raises:
            TimeoutError: When ``restartCount`` does not advance within
                ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "pod",
                pod,
                "-n",
                namespace,
                "-o",
                "jsonpath={.status.containerStatuses[?(@.name=='"
                + container
                + "')].restartCount}",
                check=False,
            )
            raw = res.stdout.strip()
            if raw.isdigit():
                count = int(raw)
                if count > since_count:
                    return count
            await asyncio.sleep(0.5)
        raise TimeoutError(
            f"container {namespace}/{pod}:{container} did not restart "
            f"(restartCount still <= {since_count}) within {timeout} s"
        )

    async def create_invalid_cr(
        self,
        namespace: str,
        name: str,
        spec_patch: dict[str, Any],
    ) -> None:
        """Apply an AIPerfJob CR with a deliberately malformed spec patch.

        Builds a minimal benchmark spec, overlays ``spec_patch`` on top, and
        applies via ``kubectl apply -f -``. Used by chaos tests that assert
        the operator surfaces a validation error (Failed phase + status
        condition). The CR is intentionally accepted by the CRD OpenAPI
        schema — validation happens in the operator spec-converter.

        Args:
            namespace: Target namespace.
            name: CR name.
            spec_patch: Dict merged on top of a minimal valid spec. For
                example ``{"benchmark": {"endpoint": {"urls": ["not a url"]}}}``
                exercises the endpoint URL validator.
        """
        base_spec: dict[str, Any] = {
            "image": "aiperf:local",
            "imagePullPolicy": "Never",
            "benchmark": {
                "models": {"items": [{"name": "mock-model"}]},
                "endpoint": {
                    "urls": [
                        "http://aiperf-mock-server.default.svc.cluster.local:8000/v1"
                    ]
                },
                "datasets": [
                    {
                        "name": "main",
                        "type": "synthetic",
                        "entries": 1,
                        "prompts": {"isl": {"mean": 550}},
                    }
                ],
                "phases": [
                    {
                        "name": "profiling",
                        "type": "concurrency",
                        "dataset": "main",
                        "concurrency": 1,
                        "requests": 1,
                    }
                ],
                "tokenizer": {"name": "gpt2"},
                "runtime": {"ui": "none"},
            },
        }
        for key, value in spec_patch.items():
            base_spec[key] = value
        manifest = (
            "apiVersion: aiperf.nvidia.com/v1alpha1\n"
            "kind: AIPerfJob\n"
            "metadata:\n"
            f"  name: {name}\n"
            f"  namespace: {namespace}\n"
            "spec: " + orjson.dumps(base_spec).decode() + "\n"
        )
        await self.kubectl.apply(manifest, namespace=namespace)

    async def wait_for_pod_status_reason(
        self,
        namespace: str,
        label_selector: str,
        reason: str,
        timeout: float = 90.0,
    ) -> str:
        """Block until any pod matching ``label_selector`` has a container
        whose ``state.waiting.reason`` equals ``reason`` (e.g.
        ``ImagePullBackOff`` or ``ErrImagePull``).

        The poll inspects every pod in the selector and every container
        status; the first match wins. ``ErrImagePull`` is the transient
        pre-stage that kubelet flips to ``ImagePullBackOff`` after the
        first backoff window, so scenarios that care about "image pull
        is stuck" should accept either by calling this helper twice or
        by widening ``reason`` via an OR in the caller.

        Args:
            namespace: Namespace to scan.
            label_selector: kubectl ``-l`` selector.
            reason: Exact container-waiting reason to wait for.
            timeout: Max seconds to wait.

        Returns:
            The pod name where the reason was first observed.

        Raises:
            TimeoutError: When no pod surfaces ``reason`` within the
                timeout window.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            res = await self.kubectl.run(
                "get",
                "pods",
                "-n",
                namespace,
                "-l",
                label_selector,
                "-o",
                "json",
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                try:
                    data: dict[str, Any] = orjson.loads(res.stdout)
                except orjson.JSONDecodeError:
                    data = {}
                for item in data.get("items", []):
                    pod_name = item.get("metadata", {}).get("name", "")
                    statuses = item.get("status", {}).get("containerStatuses", []) or []
                    init_statuses = (
                        item.get("status", {}).get("initContainerStatuses", []) or []
                    )
                    for cs in (*statuses, *init_statuses):
                        waiting = (cs.get("state") or {}).get("waiting") or {}
                        if waiting.get("reason") == reason:
                            return pod_name
            await asyncio.sleep(1.0)
        raise TimeoutError(
            f"no pod in {namespace} matching {label_selector!r} reached "
            f"containerStatus.state.waiting.reason={reason!r} within {timeout} s"
        )

    async def apply_resource_quota(
        self,
        namespace: str,
        name: str,
        hard_limits: dict[str, str],
    ) -> None:
        """Apply a ``ResourceQuota`` to ``namespace``.

        Args:
            namespace: Target namespace. Must already exist.
            name: ResourceQuota resource name.
            hard_limits: Mapping of quota field to cap, e.g.
                ``{"requests.memory": "512Mi", "limits.memory": "512Mi"}``.
                Values are applied verbatim as the quota ``spec.hard`` block.
        """
        manifest = {
            "apiVersion": "v1",
            "kind": "ResourceQuota",
            "metadata": {"name": name, "namespace": namespace},
            "spec": {"hard": dict(hard_limits)},
        }
        await self.kubectl.apply(orjson.dumps(manifest).decode(), namespace=namespace)

    async def delete_resource_quota(self, namespace: str, name: str) -> None:
        """Idempotently delete a ``ResourceQuota`` by name.

        Swallows NotFound so it is safe to call from an unconditional
        ``finally`` even when the quota was never applied.
        """
        await self.kubectl.run(
            "delete",
            "resourcequota",
            name,
            "-n",
            namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )
