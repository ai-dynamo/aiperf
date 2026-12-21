# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live admission coverage for the Kubernetes workload update contract."""

from __future__ import annotations

import asyncio
import subprocess
import uuid
from collections.abc import AsyncGenerator
from copy import deepcopy
from typing import Any

import orjson
import pytest
import pytest_asyncio
import yaml

from tests.kubernetes.helpers.kubectl import KubectlClient
from tests.kubernetes.helpers.operator import AIPerfJobConfig, OperatorDeployer

# Use a unique namespace per fixture instance so teardown from an earlier test
# cannot reject creation while its identically named namespace is terminating.


@pytest_asyncio.fixture
async def immut_namespace(kubectl: KubectlClient) -> AsyncGenerator[str, None]:
    """Create a unique namespace for this test session and delete it afterward."""
    ns = f"aiperf-immut-{uuid.uuid4().hex[:8]}"
    await kubectl.run("create", "namespace", ns, check=False)
    yield ns
    await kubectl.run(
        "delete",
        "namespace",
        ns,
        "--ignore-not-found",
        "--wait=false",
        check=False,
    )


def _patch_body(body: dict[str, Any]) -> str:
    return orjson.dumps(body).decode()


async def _read_cr(
    kubectl: KubectlClient, kind: str, name: str, namespace: str
) -> dict[str, Any]:
    result = await kubectl.run("get", kind, name, "-o", "json", namespace=namespace)
    return orjson.loads(result.stdout)


async def _wait_for_observed_generation(
    kubectl: KubectlClient,
    kind: str,
    name: str,
    namespace: str,
    generation: int,
    *,
    timeout: float = 90.0,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        last = await _read_cr(kubectl, kind, name, namespace)
        if (last.get("status") or {}).get("observedGeneration") == generation:
            return last
        await asyncio.sleep(1)
    raise TimeoutError(
        f"{kind}/{namespace}/{name} did not observe generation {generation}; "
        f"last status={last.get('status')}"
    )


async def _patch(
    kubectl: KubectlClient,
    kind: str,
    name: str,
    namespace: str,
    body: dict[str, Any],
) -> subprocess.CompletedProcess[str]:
    return await kubectl.run(
        "patch",
        kind,
        name,
        "--type=merge",
        "-p",
        _patch_body(body),
        namespace=namespace,
        check=False,
    )


def _job_manifest(
    *, name: str, namespace: str, image: str, priority_class_name: str
) -> dict[str, Any]:
    config = AIPerfJobConfig(
        concurrency=1,
        request_count=100,
        warmup_request_count=0,
        image=image,
    )
    manifest = yaml.safe_load(config.to_cr_manifest(name, namespace))
    manifest["spec"]["skipEndpointCheck"] = True
    manifest["spec"]["ttlSecondsAfterFinished"] = 600
    # Keep this admission-focused test from consuming worker capacity. Kubernetes
    # leaves pods Pending when their native PriorityClass does not exist, while
    # the operator can still create and acknowledge the workload resources.
    manifest["spec"]["podTemplate"] = {
        "priorityClassName": priority_class_name,
    }
    return manifest


@pytest.mark.timeout(120)
@pytest.mark.asyncio
async def test_dataset_pins_are_immutable_after_creation(
    operator_ready: OperatorDeployer,
    k8s_settings: Any,
    immut_namespace: str,
) -> None:
    """Reject a valid pin mutation specifically at the admission fence."""
    suffix = uuid.uuid4().hex[:8]
    sweep_name = f"immutable-pins-{suffix}"
    missing_priority_class = f"aiperf-admission-only-{suffix}"
    kubectl = operator_ready.kubectl
    sweep = _job_manifest(
        name=sweep_name,
        namespace=immut_namespace,
        image=k8s_settings.aiperf_image,
        priority_class_name=missing_priority_class,
    )
    sweep["kind"] = "AIPerfSweep"
    sweep["spec"]["sweep"] = {
        "type": "grid",
        "parameters": {"phases.profiling.concurrency": [1, 2]},
    }
    sweep["spec"]["benchmark"]["datasets"] = [
        {
            "name": "main",
            "type": "file",
            "format": "single_turn",
            "sampling": "sequential",
            "path": "https://example.test/data.jsonl",
        }
    ]
    sweep["spec"]["datasetPins"] = [
        {
            "variationIndex": 0,
            "datasets": [
                {
                    "datasetIndex": 0,
                    "path": f"https://example.test/data.jsonl#sha256={'a' * 64}",
                    "format": "single_turn",
                }
            ],
        }
    ]

    # Admission is synchronous; no origin request or successful reconciliation
    # is needed to prove that the otherwise valid pin edit is refused by CEL.
    await kubectl.apply(yaml.safe_dump(sweep, sort_keys=False))
    try:
        created = await _read_cr(kubectl, "aiperfsweep", sweep_name, immut_namespace)
        rejected = await _patch(
            kubectl,
            "aiperfsweep",
            sweep_name,
            immut_namespace,
            {
                "spec": {
                    "datasetPins": [
                        {
                            "variationIndex": 0,
                            "datasets": [
                                {
                                    "datasetIndex": 0,
                                    "path": f"https://example.test/data.jsonl#sha256={'b' * 64}",
                                    "format": "single_turn",
                                }
                            ],
                        }
                    ]
                }
            },
        )
        assert rejected.returncode != 0
        assert "spec.datasetPins is immutable after creation" in (
            rejected.stdout + rejected.stderr
        )
        unchanged = await _read_cr(kubectl, "aiperfsweep", sweep_name, immut_namespace)
        assert unchanged["metadata"]["generation"] == created["metadata"]["generation"]
        assert unchanged["spec"]["datasetPins"] == created["spec"]["datasetPins"]
    finally:
        await kubectl.run(
            "delete",
            "aiperfsweep",
            sweep_name,
            "--ignore-not-found",
            "--wait=false",
            namespace=immut_namespace,
            check=False,
        )


@pytest.mark.timeout(120)
@pytest.mark.asyncio
async def test_dataset_pin_rejects_misspelled_block_size(
    operator_ready: OperatorDeployer,
    k8s_settings: Any,
    immut_namespace: str,
) -> None:
    """Reject snake_case Config-v2 keys in the CR-only pin carrier."""
    suffix = uuid.uuid4().hex[:8]
    sweep_name = f"invalid-pin-key-{suffix}"
    missing_priority_class = f"aiperf-admission-only-{suffix}"
    kubectl = operator_ready.kubectl
    sweep = _job_manifest(
        name=sweep_name,
        namespace=immut_namespace,
        image=k8s_settings.aiperf_image,
        priority_class_name=missing_priority_class,
    )
    sweep["kind"] = "AIPerfSweep"
    sweep["spec"]["sweep"] = {
        "type": "grid",
        "parameters": {"phases.profiling.concurrency": [1, 2]},
    }
    sweep["spec"]["benchmark"]["datasets"] = [
        {
            "name": "main",
            "type": "file",
            "format": "single_turn",
            "sampling": "sequential",
            "path": "https://example.test/data.jsonl",
        }
    ]
    sweep["spec"]["datasetPins"] = [
        {
            "variationIndex": 0,
            "datasets": [
                {
                    "datasetIndex": 0,
                    "path": f"https://example.test/data.jsonl#sha256={'a' * 64}",
                    "format": "single_turn",
                    "block_size": 128,
                }
            ],
        }
    ]

    try:
        with pytest.raises(RuntimeError) as rejected:
            await kubectl.apply(
                yaml.safe_dump(sweep, sort_keys=False), field_validation="Strict"
            )
        assert 'unknown field "block_size"' in str(rejected.value)
    finally:
        await kubectl.run(
            "delete",
            "aiperfsweep",
            sweep_name,
            "--ignore-not-found",
            "--wait=false",
            namespace=immut_namespace,
            check=False,
        )


@pytest.mark.timeout(300)
@pytest.mark.asyncio
async def test_create_time_fields_are_immutable_but_live_controls_reconcile(
    operator_ready: OperatorDeployer,
    k8s_settings: Any,
    immut_namespace: str,
) -> None:
    """Reject ignored edits while accepting and acknowledging live controls."""
    suffix = uuid.uuid4().hex[:8]
    job_name = f"immutable-job-{suffix}"
    sweep_name = f"immutable-sweep-{suffix}"
    missing_priority_class = f"aiperf-admission-only-{suffix}"
    kubectl = operator_ready.kubectl
    operator_job_namespace = immut_namespace

    job = _job_manifest(
        name=job_name,
        namespace=operator_job_namespace,
        image=k8s_settings.aiperf_image,
        priority_class_name=missing_priority_class,
    )
    sweep = deepcopy(job)
    sweep["kind"] = "AIPerfSweep"
    sweep["metadata"]["name"] = sweep_name
    sweep["spec"]["sweep"] = {
        "type": "grid",
        "parameters": {"phases.profiling.concurrency": [1, 2]},
    }

    priority_class = await kubectl.run(
        "get", "priorityclass", missing_priority_class, check=False
    )
    assert priority_class.returncode != 0

    await kubectl.apply(yaml.safe_dump(job, sort_keys=False))
    await kubectl.apply(yaml.safe_dump(sweep, sort_keys=False))
    try:
        job_cr = await _read_cr(kubectl, "aiperfjob", job_name, operator_job_namespace)
        sweep_cr = await _read_cr(
            kubectl, "aiperfsweep", sweep_name, operator_job_namespace
        )
        await _wait_for_observed_generation(
            kubectl,
            "aiperfjob",
            job_name,
            operator_job_namespace,
            job_cr["metadata"]["generation"],
        )
        await _wait_for_observed_generation(
            kubectl,
            "aiperfsweep",
            sweep_name,
            operator_job_namespace,
            sweep_cr["metadata"]["generation"],
        )

        phases = deepcopy(job["spec"]["benchmark"]["phases"])
        phases[0]["concurrency"] = 2
        rejected_job = await _patch(
            kubectl,
            "aiperfjob",
            job_name,
            operator_job_namespace,
            {"spec": {"benchmark": {"phases": phases}}},
        )
        assert rejected_job.returncode != 0
        assert "spec.benchmark is immutable after creation" in (
            rejected_job.stdout + rejected_job.stderr
        )
        unchanged_job = await _read_cr(
            kubectl, "aiperfjob", job_name, operator_job_namespace
        )
        assert (
            unchanged_job["metadata"]["generation"] == job_cr["metadata"]["generation"]
        )

        rejected_sweep = await _patch(
            kubectl,
            "aiperfsweep",
            sweep_name,
            operator_job_namespace,
            {"spec": {"childMetadata": {"labels": {"late": "true"}}}},
        )
        assert rejected_sweep.returncode != 0
        assert "spec.childMetadata is immutable after creation" in (
            rejected_sweep.stdout + rejected_sweep.stderr
        )
        unchanged_sweep = await _read_cr(
            kubectl, "aiperfsweep", sweep_name, operator_job_namespace
        )
        assert (
            unchanged_sweep["metadata"]["generation"]
            == sweep_cr["metadata"]["generation"]
        )

        accepted_job = await _patch(
            kubectl,
            "aiperfjob",
            job_name,
            operator_job_namespace,
            {"spec": {"timeoutSeconds": 900}},
        )
        assert accepted_job.returncode == 0, accepted_job.stderr
        job_cr = await _read_cr(kubectl, "aiperfjob", job_name, operator_job_namespace)
        assert job_cr["spec"]["timeoutSeconds"] == 900
        await _wait_for_observed_generation(
            kubectl,
            "aiperfjob",
            job_name,
            operator_job_namespace,
            job_cr["metadata"]["generation"],
        )

        accepted_sweep = await _patch(
            kubectl,
            "aiperfsweep",
            sweep_name,
            operator_job_namespace,
            {"spec": {"ttlSecondsAfterFinished": 601}},
        )
        assert accepted_sweep.returncode == 0, accepted_sweep.stderr
        sweep_cr = await _read_cr(
            kubectl, "aiperfsweep", sweep_name, operator_job_namespace
        )
        assert sweep_cr["spec"]["ttlSecondsAfterFinished"] == 601
        await _wait_for_observed_generation(
            kubectl,
            "aiperfsweep",
            sweep_name,
            operator_job_namespace,
            sweep_cr["metadata"]["generation"],
        )
    finally:
        for kind, name in (
            ("aiperfjob", job_name),
            ("aiperfsweep", sweep_name),
        ):
            await kubectl.run(
                "delete",
                kind,
                name,
                "--ignore-not-found",
                "--wait=false",
                namespace=operator_job_namespace,
                check=False,
            )
