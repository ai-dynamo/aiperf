# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chaos: cancellation path (delete CR mid-benchmark).

Covers scenarios C1 and C3.
"""

from __future__ import annotations

import pytest

from tests.kubernetes.chaos.chaos_injector import (
    ChaosInjector,
    assert_second_delete_landed_on_pinned_cr,
)
from tests.kubernetes.conftest import _gpu_node_tolerations
from tests.kubernetes.helpers.kubectl import KubectlClient, remove_cr_finalizer
from tests.kubernetes.helpers.operator import AIPerfJobConfig, OperatorDeployer

pytestmark = [pytest.mark.asyncio, pytest.mark.k8s_slow]

_C3_HOLD_FINALIZER = "chaos.aiperf.nvidia.com/c3-double-delete-hold"
"""Test-owned finalizer pinning the c3 CR across both deletes.

Added before the first delete and released after the second, so the
duplicate delete deterministically lands on the terminating object
instead of racing the operator's finalizer release. The unified port in
``tests.kubernetes.chaos_aiperf.test_chaos_cancellation_unified`` keeps
its own copy because pytest does not share package-private fixtures or
constants across sibling test packages (``chaos/`` vs ``chaos_aiperf/``).
"""


@pytest.fixture
def longrun_config(k8s_settings) -> AIPerfJobConfig:
    """Duration-based benchmark so delete can land mid-profiling."""
    return AIPerfJobConfig(
        concurrency=3,
        request_count=None,
        benchmark_duration=120.0,
        warmup_request_count=5,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


async def test_c1_delete_aiperfjob_mid_ramp(
    operator_ready: OperatorDeployer,
    chaos_injector: ChaosInjector,
    longrun_config: AIPerfJobConfig,
    operator_job_namespace: str,
    kubectl: KubectlClient,
) -> None:
    """Delete the CR during profiling; finalizer must clear promptly.

    Verifies the cooperative-cancellation path in the native operator's
    delete handler (``on_delete``): `request_cancellation` latches
    the flag, `close_progress_client` releases the aiohttp session, and
    owner-ref GC reaps the JobSet + pods without operator intervention.
    """
    name = "chaos-c1"
    try:
        await operator_ready.create_job(
            config=longrun_config, name=name, namespace=operator_job_namespace
        )
        await chaos_injector.wait_for_phase(
            operator_job_namespace,
            name,
            phases=("Running",),
            current_phase="profiling",
            timeout=300.0,  # stressed kind cluster after prior chaos tests can exceed 180s
        )

        await chaos_injector.delete_cr_no_wait(operator_job_namespace, name)

        # CR should leave the apiserver within a few seconds (finalizer
        # removal is ~100 ms in practice).
        elapsed_cr = await chaos_injector.wait_for_cr_gone(
            operator_job_namespace, name, timeout=10.0
        )
        assert elapsed_cr < 10.0

        # Pods take longer due to SIGTERM grace; 45 s window is generous.
        await chaos_injector.wait_for_pods_gone(
            operator_job_namespace, timeout=chaos_injector.timings.pod_termination_grace
        )
    finally:
        # Belt-and-suspenders cleanup in case the assertion chain raised.
        await kubectl.run(
            "delete",
            "aiperfjob",
            name,
            "-n",
            operator_job_namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )
        await kubectl.run(
            "delete",
            "jobset",
            f"aiperf-{name}",
            "-n",
            operator_job_namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )


async def test_c3_rapid_double_delete_is_idempotent(
    operator_ready: OperatorDeployer,
    chaos_injector: ChaosInjector,
    longrun_config: AIPerfJobConfig,
    operator_job_namespace: str,
    kubectl: KubectlClient,
) -> None:
    """Two rapid deletes against the terminating CR; the operator must not wedge.

    The test pins the CR with its own finalizer (``_C3_HOLD_FINALIZER``)
    BEFORE the first delete, so the object is guaranteed to still be
    terminating -- finalizer-held -- when the second delete lands: the
    apiserver accepts a duplicate delete of a terminating object, so
    ``second_rc == 0`` is asserted outright. There is no acceptable
    NotFound branch. If the object is gone before the second delete, the
    operator reaped an object a foreign finalizer was still holding (or
    stripped the test's finalizer) -- the failure this test guards
    against -- and the assertion fails the run instead of passing
    invisibly as a timing-dependent branch. What must not happen is the
    operator erroring on the duplicate: `request_cancellation` +
    `close_progress_client` must stay idempotent. `delete_cr_twice`
    releases the test's finalizer after both calls and only then waits
    for the CR to disappear, so an operator wedged by the duplicate --
    its own finalizer never released -- fails this test as a drain
    timeout.
    """
    name = "chaos-c3"
    try:
        await operator_ready.create_job(
            config=longrun_config, name=name, namespace=operator_job_namespace
        )
        await chaos_injector.wait_for_phase(
            operator_job_namespace,
            name,
            phases=("Running",),
            current_phase="profiling",
            timeout=300.0,  # stressed kind cluster after prior chaos tests can exceed 180s
        )

        first_rc, second_rc, second_stderr = await chaos_injector.delete_cr_twice(
            operator_job_namespace, name, hold_finalizer=_C3_HOLD_FINALIZER
        )
        assert first_rc == 0, f"First delete rc={first_rc}"
        # The test-owned finalizer pins the CR across both deletes, so the
        # duplicate MUST have landed on the terminating object (rc=0). Any
        # non-zero rc -- including a NotFound -- means the object vanished
        # despite the pin, which is the operator failure this test
        # exists to catch; it must fail the run, not pass as a quiet
        # timing-dependent branch.
        assert_second_delete_landed_on_pinned_cr(
            second_rc, second_stderr, _C3_HOLD_FINALIZER
        )
    finally:
        # Strip the hold finalizer first so the belt-and-suspenders delete
        # can actually reap the CR when the assertion chain raised before
        # delete_cr_twice released the pin. Tolerates the CR already gone.
        await remove_cr_finalizer(
            kubectl, "aiperfjob", operator_job_namespace, name, _C3_HOLD_FINALIZER
        )
        await kubectl.run(
            "delete",
            "aiperfjob",
            name,
            "-n",
            operator_job_namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )
        await kubectl.run(
            "delete",
            "jobset",
            f"aiperf-{name}",
            "-n",
            operator_job_namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )
