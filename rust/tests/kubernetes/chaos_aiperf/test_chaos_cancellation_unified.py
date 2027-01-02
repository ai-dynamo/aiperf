# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""C1/C3 unified-API ports - see chaos/test_chaos_cancellation.py for the direct-injector version.

Exercises the cooperative-cancellation path
(the native operator's ``on_delete`` delete handler) through the
unified ``faults.inject(...)`` interface rather than the direct-injector
``chaos_injector`` direct calls.

The function-scope :py:data:`faults` registry inherited from
:py:mod:`tests.kubernetes.chaos_aiperf.conftest` already pre-registers an
AIPerfJob-shape :py:class:`CRDInjector` for the ``crd.*`` / ``operator.*``
namespaces (``crd.delete``, ``crd.delete_twice``, ``operator.kill``).
This module still requests it through the :py:data:`faults_with_crd`
function-scope fixture so the CR-level dependency is explicit at the call
site; tests use that name instead of ``faults``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from tests.kubernetes.chaos.chaos_injector import (
    OPERATOR_NAMESPACE,
    OPERATOR_SELECTOR,
    ChaosInjector,
    assert_second_delete_landed_on_pinned_cr,
)
from tests.kubernetes.chaos_common.injectors.crd import CRDInjector
from tests.kubernetes.chaos_common.registry import InjectorRegistry
from tests.kubernetes.conftest import _gpu_node_tolerations
from tests.kubernetes.helpers.kubectl import KubectlClient, remove_cr_finalizer
from tests.kubernetes.helpers.operator import AIPerfJobConfig, OperatorDeployer

pytestmark = [pytest.mark.k8s_slow, pytest.mark.asyncio]

_C3_HOLD_FINALIZER = "chaos.aiperf.nvidia.com/c3-double-delete-hold"
"""Test-owned finalizer pinning the c3 CR across both deletes.

Added before the first delete and released after the second, so the
duplicate delete deterministically lands on the terminating object
instead of racing the operator's finalizer release. Kept in sync with
the identically named constant in
``tests.kubernetes.chaos.test_chaos_cancellation``; duplicated because
pytest does not share package-private constants across sibling test
packages (``chaos/`` vs ``chaos_aiperf/``).
"""


@pytest.fixture
def longrun_config(k8s_settings) -> AIPerfJobConfig:
    """Duration-based benchmark so delete can land mid-profiling.

    Mirrors the identically named fixture in
    :py:mod:`tests.kubernetes.chaos.test_chaos_cancellation`; kept local
    because pytest does not share package-private fixtures across
    sibling test packages (``chaos/`` vs. ``chaos_aiperf/``).
    """
    return AIPerfJobConfig(
        concurrency=3,
        request_count=None,
        benchmark_duration=120.0,
        warmup_request_count=5,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest_asyncio.fixture
async def faults_with_crd(
    faults: InjectorRegistry,
    kubectl: KubectlClient,
) -> AsyncIterator[InjectorRegistry]:
    """Yield the inherited :py:data:`faults` registry with an AIPerf-shape CRDInjector.

    C1/C3 dispatch on the ``crd.*`` namespace. The conftest in
    :py:mod:`tests.kubernetes.chaos_aiperf.conftest` already registers a
    :py:class:`CRDInjector` parameterized for ``aiperfjob`` /
    ``aiperf.nvidia.com``, so this fixture appends an equivalent one only
    to make the requirement explicit -- registry dispatch keeps using the
    first-registered (conftest) instance.
    """
    faults.register(
        CRDInjector(
            kubectl,
            cr_kind="aiperfjob",
            cr_api_group="aiperf.nvidia.com",
            operator_namespace=OPERATOR_NAMESPACE,
            operator_selector=OPERATOR_SELECTOR,
        )
    )
    yield faults


@pytest.fixture
def waiter(kubectl: KubectlClient) -> ChaosInjector:
    """Plain-helper :py:class:`ChaosInjector` for ``wait_for_*`` calls.

    The unified API only exposes fault injection (``inject`` /
    ``compose``); polling helpers like ``wait_for_phase``,
    ``wait_for_cr_gone``, and ``wait_for_pods_gone`` remain on the
    direct-injector :py:class:`ChaosInjector`.
    """
    return ChaosInjector(kubectl)


async def test_c1_delete_aiperfjob_mid_ramp_unified(
    operator_ready: OperatorDeployer,
    faults_with_crd: InjectorRegistry,
    waiter: ChaosInjector,
    longrun_config: AIPerfJobConfig,
    operator_job_namespace: str,
    kubectl: KubectlClient,
) -> None:
    """C1 unified port: delete AIPerfJob mid-ramp via ``faults.inject('crd.delete')``.

    Verifies the cooperative-cancellation path on
    the native operator's ``on_delete`` delete handler:
    ``request_cancellation`` latches the flag,
    ``close_progress_client`` releases the aiohttp session, and
    owner-ref GC reaps the JobSet + pods without operator intervention.
    """
    name = "chaos-c1-unified"
    try:
        await operator_ready.create_job(
            config=longrun_config, name=name, namespace=operator_job_namespace
        )
        await waiter.wait_for_phase(
            operator_job_namespace,
            name,
            phases=("Running",),
            current_phase="profiling",
            timeout=180.0,
        )

        async with faults_with_crd.inject(
            "crd.delete",
            target={"ns": operator_job_namespace, "name": name},
        ):
            # The delete is fire-and-forget; assertions about cleanup
            # latency happen inside the block so the registry teardown
            # has nothing to restore (crd.delete has no restore path).
            elapsed_cr = await waiter.wait_for_cr_gone(
                operator_job_namespace, name, timeout=10.0
            )
            assert elapsed_cr < 10.0

            await waiter.wait_for_pods_gone(
                operator_job_namespace,
                timeout=waiter.timings.pod_termination_grace,
            )
    finally:
        # Belt-and-suspenders cleanup in case the assertion chain raised
        # before the inject block could observe pod teardown.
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


async def test_c3_rapid_double_delete_is_idempotent_unified(
    operator_ready: OperatorDeployer,
    faults_with_crd: InjectorRegistry,
    waiter: ChaosInjector,
    longrun_config: AIPerfJobConfig,
    operator_job_namespace: str,
    kubectl: KubectlClient,
) -> None:
    """C3 unified port: two rapid deletes via ``faults.inject('crd.delete_twice')``.

    The test pins the CR with its own finalizer (``_C3_HOLD_FINALIZER``,
    passed as the fault's ``hold_finalizer`` param) BEFORE the first
    delete, so the object is guaranteed to still be terminating --
    finalizer-held -- when the second delete lands: the apiserver accepts
    a duplicate delete of a terminating object, so ``second_rc == 0`` is
    asserted outright. There is no acceptable NotFound branch. If the
    object is gone before the second delete, the operator reaped an
    object a foreign finalizer was still holding (or stripped the test's
    finalizer) -- the failure this test detects -- and
    the assertion fails the run instead of passing invisibly as a
    timing-dependent branch. What must not happen is the operator
    erroring on the duplicate: ``request_cancellation`` +
    ``close_progress_client`` must stay idempotent. The injector releases
    the test's finalizer after both calls and only then waits for the CR
    to disappear, so an operator wedged by the duplicate -- its own
    finalizer never released -- fails this test as a drain timeout.
    """
    name = "chaos-c3-unified"
    try:
        await operator_ready.create_job(
            config=longrun_config, name=name, namespace=operator_job_namespace
        )
        await waiter.wait_for_phase(
            operator_job_namespace,
            name,
            phases=("Running",),
            current_phase="profiling",
            timeout=180.0,
        )

        async with faults_with_crd.inject(
            "crd.delete_twice",
            target={"ns": operator_job_namespace, "name": name},
            hold_finalizer=_C3_HOLD_FINALIZER,
        ) as applied:
            first_rc = applied.metadata["first_rc"]
            second_rc = applied.metadata["second_rc"]
            second_stderr = applied.metadata["second_stderr"]
            assert first_rc == 0, f"First delete rc={first_rc}"
            # The test-owned finalizer pins the CR across both deletes, so
            # the duplicate MUST have landed on the terminating object
            # (rc=0). Any non-zero rc -- including a NotFound -- means the
            # object vanished despite the pin, which is the operator
            # failure this test exists to catch; it must fail the run,
            # not pass as a quiet timing-dependent branch.
            assert_second_delete_landed_on_pinned_cr(
                second_rc, second_stderr, _C3_HOLD_FINALIZER
            )
    finally:
        # Strip the hold finalizer first so the belt-and-suspenders delete
        # can actually reap the CR when the assertion chain raised before
        # the injector released the pin. Tolerates the CR already gone.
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
