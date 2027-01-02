# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Kind acceptance for live request checkpoints and telemetry failure."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import orjson
import pytest
import yaml

from tests.kubernetes.conftest import K8sTestSettings
from tests.kubernetes.helpers.images import ImageManager
from tests.kubernetes.helpers.kubectl import KubectlClient
from tests.kubernetes.helpers.operator import (
    AIPerfJobConfig,
    AIPerfJobStatus,
    OperatorDeployer,
    OperatorJobResult,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(1200)]

_PREFIX = "smcheckpoints"
_GAUGE_NAME = "aiperf_acceptance_gauge"
_CHECKPOINT_NAME = f"checkpoints/{_PREFIX}.jsonl"
_CANONICAL_NAME = f"{_PREFIX}.jsonl"
_SUMMARY_NAME = f"{_PREFIX}.json"
_SERVER_SUMMARY_NAME = f"{_PREFIX}_server_metrics.json"
_ORIGIN_PORT = 9100
_RESULTS_PORT = 9091
_HTTP_ATTEMPTS = 4
_HTTP_RETRY_STATUSES = frozenset({404, 503})
_REQUIRED_CONTAINERS = frozenset({"controller", "results-sidecar", "worker-group"})
_CACHE_ENV = {
    "HF_HOME": "/tmp/aiperf/hf_home",
    "AIPERF_CACHE_DIR": "/tmp/aiperf/cache",
    "AIPERF_DATASET_CACHE_DIR": "/tmp/aiperf/datasets",
}
_WRITE_PROBE = r"""set -euo pipefail
for path in \
  /results \
  /tmp \
  /tmp/aiperf/cache \
  /tmp/aiperf/hf_home \
  /tmp/aiperf/datasets
do
  mkdir -p "$path"
  printf ok > "$path/.smcheckpoints-write-probe"
  test "$(cat "$path/.smcheckpoints-write-probe")" = ok
  rm -f "$path/.smcheckpoints-write-probe"
done
if touch /.smcheckpoints-root-write-probe 2>/dev/null; then
  rm -f /.smcheckpoints-root-write-probe
  exit 1
fi
"""


@dataclass
class _CheckpointJobConfig(AIPerfJobConfig):
    metrics_url: str = ""
    exhaust_storage: bool = False

    def to_flat_spec(self) -> dict[str, Any]:
        spec = super().to_flat_spec()
        spec["artifacts"] = {"records": True, "prefix": _PREFIX}
        spec["tokenizer"] = {"name": "builtin"}
        spec["gpuTelemetry"] = {"enabled": False}
        spec["serverMetrics"] = {
            "enabled": True,
            "formats": ["json", "csv"],
            "urls": [self.metrics_url],
            "discovery": {"mode": "disabled"},
        }
        spec["runtime"]["workers"] = 2
        spec["runtime"]["workerGroups"] = 2
        return spec

    def to_cr_manifest(self, name: str, namespace: str) -> str:
        document = yaml.safe_load(super().to_cr_manifest(name, namespace))
        spec = document["spec"]
        spec["keepFailedPods"] = self.exhaust_storage
        pod_template = spec.setdefault("podTemplate", {})
        pod_template["containerSecurityContext"] = {"readOnlyRootFilesystem": True}
        env = pod_template.setdefault("env", [])
        env.extend(
            [
                {"name": "AIPERF_RECORD_CHECKPOINT_INTERVAL", "value": "0.05"},
                {
                    "name": "AIPERF_SERVER_METRICS_COLLECTION_INTERVAL",
                    "value": "0.05",
                },
            ]
        )
        if self.exhaust_storage:
            env.extend(
                [
                    {
                        "name": "AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES",
                        "value": "1048576",
                    },
                    {
                        "name": "AIPERF_SERVER_METRICS_STORAGE_FLUSH_BYTES",
                        "value": "4096",
                    },
                ]
            )
        return yaml.safe_dump(document, sort_keys=False)


@dataclass(frozen=True)
class _Origin:
    pod: str
    service: str
    url: str


def _job_config(
    base: AIPerfJobConfig,
    origin_url: str,
    duration_seconds: float,
    *,
    exhaust_storage: bool,
    request_count: int | None = None,
    concurrency: int = 1,
) -> _CheckpointJobConfig:
    return _CheckpointJobConfig(
        **{
            **vars(base),
            # The endpoint-derived and explicit scrape URLs both resolve to origin_url.
            "endpoint_url": origin_url.removesuffix("/metrics"),
            "request_count": request_count,
            "benchmark_duration": duration_seconds,
            "warmup_request_count": 0,
            "concurrency": concurrency,
        },
        metrics_url=origin_url,
        exhaust_storage=exhaust_storage,
    )


@asynccontextmanager
async def _origin(
    kubectl: KubectlClient,
    project_root: Path,
    namespace: str,
    config: AIPerfJobConfig,
    images: ImageManager,
    mode: str,
) -> AsyncIterator[_Origin]:
    """Run one uniquely owned origin with the shared tini fixture image."""
    suffix = uuid.uuid4().hex[:10]
    name = f"metrics-origin-{suffix}"
    configmap_name = f"{name}-script"
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/name": name},
        },
        "spec": {
            "automountServiceAccountToken": False,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": 10001,
                "runAsGroup": 10001,
            },
            "imagePullSecrets": [{"name": name} for name in config.image_pull_secrets],
            "nodeSelector": config.node_selector,
            "tolerations": config.tolerations,
            "containers": [
                {
                    "name": "origin",
                    "image": images.get_image_name("origin"),
                    "imagePullPolicy": config.image_pull_policy,
                    # The shared fixture Dockerfile installs this exact tini path.
                    "command": [
                        "/usr/bin/tini",
                        "--",
                        "python3",
                        "-I",
                        "/fixture/origin.py",
                    ],
                    "env": [
                        {"name": "ORIGIN_MODE", "value": mode},
                        {"name": "ORIGIN_PORT", "value": str(_ORIGIN_PORT)},
                    ],
                    "ports": [{"containerPort": _ORIGIN_PORT}],
                    "readinessProbe": {
                        "httpGet": {"path": "/healthz", "port": _ORIGIN_PORT},
                        "initialDelaySeconds": 0,
                        "periodSeconds": 1,
                        "timeoutSeconds": 1,
                        "failureThreshold": 120,
                    },
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "readOnlyRootFilesystem": True,
                        "capabilities": {"drop": ["ALL"]},
                    },
                    "resources": {
                        "requests": {"cpu": "50m", "memory": "64Mi"},
                        "limits": {"cpu": "500m", "memory": "256Mi"},
                    },
                    "volumeMounts": [
                        {
                            "name": "fixture",
                            "mountPath": "/fixture",
                            "readOnly": True,
                        },
                        {"name": "tmp", "mountPath": "/tmp"},
                    ],
                }
            ],
            "volumes": [
                {"name": "fixture", "configMap": {"name": configmap_name}},
                {"name": "tmp", "emptyDir": {}},
            ],
            "terminationGracePeriodSeconds": 10,
        },
    }
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "selector": {"app.kubernetes.io/name": name},
            "ports": [{"port": _ORIGIN_PORT, "targetPort": _ORIGIN_PORT}],
        },
    }
    fixture = (
        project_root / "tests/kubernetes/fixtures/server_metrics/origin.py"
    ).resolve()
    try:
        await kubectl.run(
            "create",
            "configmap",
            configmap_name,
            f"--from-file=origin.py={fixture}",
            namespace=namespace,
        )
        await kubectl.apply(yaml.safe_dump_all([pod, service]), namespace=namespace)
        assert await kubectl.wait_for_condition(
            "pod", name, "Ready", namespace=namespace, timeout=120
        ), f"Origin pod {namespace}/{name} did not become Ready"
        # Do not infer PID 1 from the manifest: prove it in the running image.
        await kubectl.run(
            "exec",
            name,
            "-c",
            "origin",
            "--",
            "/bin/sh",
            "-c",
            'test "$(cat /proc/1/comm)" = tini && test -x /usr/bin/tini',
            namespace=namespace,
        )
        yield _Origin(
            pod=name,
            service=name,
            url=(
                f"http://{name}.{namespace}.svc.cluster.local:{_ORIGIN_PORT}/v1/metrics"
            ),
        )
    finally:
        errors = []
        for resource, resource_name in (
            ("service", name),
            ("pod", name),
            ("configmap", configmap_name),
        ):
            result = await kubectl.run(
                "delete",
                resource,
                resource_name,
                "--ignore-not-found",
                namespace=namespace,
                check=False,
            )
            if result.returncode != 0:
                errors.append(f"{resource}/{resource_name}: {result.stderr.strip()}")
        if errors:
            raise RuntimeError("Origin cleanup failed: " + "; ".join(errors))


class _TransientHttpError(Exception):
    """A bounded startup/transport failure that a deadline poll may retry."""


async def _get_bytes(session: aiohttp.ClientSession, base_url: str, path: str) -> bytes:
    """Retry only bounded startup/transport conditions, never parsed content."""
    detail = "not requested"
    for attempt in range(_HTTP_ATTEMPTS):
        try:
            async with session.get(
                f"{base_url}{path}", headers={"Accept-Encoding": "identity"}
            ) as response:
                body = await response.read()
                if response.status == 200:
                    return body
                detail = f"HTTP {response.status}: {body[:512]!r}"
                if response.status not in _HTTP_RETRY_STATUSES:
                    raise AssertionError(f"GET {path} failed: {detail}")
        except (aiohttp.ClientError, TimeoutError) as exc:
            detail = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < _HTTP_ATTEMPTS:
            await asyncio.sleep(0.2)
    raise _TransientHttpError(f"GET {path} did not become available: {detail}")


async def _get_json(
    session: aiohttp.ClientSession, base_url: str, path: str
) -> dict[str, Any]:
    value = orjson.loads(await _get_bytes(session, base_url, path))
    assert isinstance(value, dict), f"GET {path} returned {type(value).__name__}"
    return value


@asynccontextmanager
async def _pod_http(
    kubectl: KubectlClient, pod: str, namespace: str, remote_port: int
) -> AsyncIterator[tuple[aiohttp.ClientSession, str]]:
    async with kubectl.port_forward(
        pod, remote_port=remote_port, namespace=namespace
    ) as local_port:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(trust_env=False, timeout=timeout) as session:
            yield session, f"http://127.0.0.1:{local_port}"


def _file_names(listing: dict[str, Any]) -> set[str]:
    return {entry["name"] for entry in listing.get("files", [])}


def _parse_jsonl(payload: bytes, *, live: bool) -> dict[str, dict[str, Any]]:
    """Map full rows by request ID, tolerating only a live trailing fragment."""
    lines = payload.split(b"\n")
    if lines[-1] == b"" or live:
        lines.pop()
    else:
        raise AssertionError("Canonical JSONL has an unterminated final row")

    rows: dict[str, dict[str, Any]] = {}
    for line in lines:
        row = orjson.loads(line)
        assert isinstance(row, dict), "JSONL row is not an object"
        metadata = row.get("metadata")
        assert isinstance(metadata, dict), f"JSONL row has no metadata object: {row}"
        request_id = metadata.get("x_request_id")
        assert isinstance(request_id, str) and request_id, (
            f"JSONL row has no non-empty metadata.x_request_id: {row}"
        )
        assert request_id not in rows, f"Duplicate x_request_id: {request_id}"
        rows[request_id] = row
    return rows


async def _wait_for_live_checkpoint(
    session: aiohttp.ClientSession, base_url: str, timeout: float
) -> tuple[bytes, dict[str, dict[str, Any]]]:
    deadline = asyncio.get_running_loop().time() + timeout
    last_listing: dict[str, Any] = {}
    last_transient = ""
    while asyncio.get_running_loop().time() < deadline:
        try:
            listing = await _get_json(session, base_url, "/api/results/list")
            last_listing = listing
            assert listing.get("ready") is not True, (
                f"Run became ready before two live rows were captured: {listing}"
            )
            if _CHECKPOINT_NAME in _file_names(listing):
                payload = await _get_bytes(
                    session, base_url, f"/api/results/files/{_CHECKPOINT_NAME}"
                )
                rows = _parse_jsonl(payload, live=True)
                if len(rows) >= 2:
                    return payload, rows
        except _TransientHttpError as exc:
            last_transient = str(exc)
        await asyncio.sleep(0.2)
    raise TimeoutError(
        f"No two-row live checkpoint before timeout: {last_listing}; {last_transient}"
    )


async def _wait_for_publication(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    expect_partial: bool,
    timeout: float,
) -> dict[str, Any]:
    """Wait for readiness and subsequent checkpoint retirement as one state."""
    deadline = asyncio.get_running_loop().time() + timeout
    listing: dict[str, Any] = {}
    last_transient = ""
    while asyncio.get_running_loop().time() < deadline:
        try:
            listing = await _get_json(session, base_url, "/api/results/list")
        except _TransientHttpError as exc:
            last_transient = str(exc)
            await asyncio.sleep(0.2)
            continue
        names = _file_names(listing)
        published = (
            listing.get("ready") is True
            and listing.get("partial") is expect_partial
            and _CHECKPOINT_NAME not in names
            and _CANONICAL_NAME in names
        )
        if expect_partial:
            published = (
                published
                and "server_metrics_collection_stopped"
                in listing.get("failed_exporters", [])
            )
        if published:
            return listing
        await asyncio.sleep(0.2)
    raise TimeoutError(
        "Results did not reach the expected publication state: "
        f"{listing}; {last_transient}"
    )


def _assert_rows_preserved(
    live_payload: bytes,
    live_rows: dict[str, dict[str, Any]],
    canonical_payload: bytes,
) -> None:
    assert live_payload
    canonical_rows = _parse_jsonl(canonical_payload, live=False)
    assert len(live_rows) >= 2
    assert len(canonical_rows) >= len(live_rows)
    assert all(
        canonical_rows.get(request_id) == row for request_id, row in live_rows.items()
    ), "Live checkpoint rows differ from canonical JSONL by ID or payload"


async def _jobset_pods(
    kubectl: KubectlClient, namespace: str, jobset_name: str
) -> list[dict[str, Any]]:
    selector = f"jobset.sigs.k8s.io/jobset-name={jobset_name}"
    result = await kubectl.run(
        "get", "pods", "-l", selector, "-o", "json", namespace=namespace
    )
    return orjson.loads(result.stdout).get("items", [])


async def _wait_for_jobset(
    operator_ready: OperatorDeployer, result: OperatorJobResult, timeout: float = 60
) -> AIPerfJobStatus:
    """Wait for the workload identity rather than a live-metrics phase."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        status = await operator_ready.get_job_status(result.job_name, result.namespace)
        if status.jobset_name:
            return status
        if status.is_terminal:
            raise RuntimeError(
                f"AIPerfJob {result.job_name} reached {status.phase} before exposing a JobSet"
            )
        await asyncio.sleep(0.5)
    raise TimeoutError(f"AIPerfJob {result.job_name} did not expose a JobSet")


async def _wait_for_controller(
    kubectl: KubectlClient, namespace: str, status: AIPerfJobStatus, timeout: float = 60
) -> tuple[str, list[dict[str, Any]]]:
    assert status.jobset_name, f"Running job has no JobSet name: {status}"
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        pods = await _jobset_pods(kubectl, namespace, status.jobset_name)
        controllers = [
            pod
            for pod in pods
            if pod.get("metadata", {})
            .get("labels", {})
            .get("jobset.sigs.k8s.io/replicatedjob-name")
            == "controller"
        ]
        if len(controllers) == 1:
            roles = {
                container["name"]
                for pod in pods
                for container in pod.get("spec", {}).get("containers", [])
            }
            running_roles = {
                container_status["name"]
                for pod in pods
                if pod.get("status", {}).get("phase") == "Running"
                for container_status in pod.get("status", {}).get(
                    "containerStatuses", []
                )
                if container_status.get("state", {}).get("running")
            }
            if _REQUIRED_CONTAINERS.issubset(roles) and _REQUIRED_CONTAINERS.issubset(
                running_roles
            ):
                return controllers[0]["metadata"]["name"], pods
        assert len(controllers) <= 1, (
            f"Expected one controller pod, found {controllers}"
        )
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Controller pod for JobSet {status.jobset_name} not found")


async def _assert_hardened_filesystem(
    kubectl: KubectlClient,
    namespace: str,
    controller_pod: str,
    pods: list[dict[str, Any]],
) -> None:
    assert pods
    seen_roles: set[str] = set()
    for pod in pods:
        for container in pod.get("spec", {}).get("containers", []):
            name = container["name"]
            if name not in _REQUIRED_CONTAINERS:
                continue
            seen_roles.add(name)
            security = container.get("securityContext", {})
            assert security.get("readOnlyRootFilesystem") is True, (
                f"{pod['metadata']['name']}/{name} has a writable root filesystem"
            )
    assert seen_roles == _REQUIRED_CONTAINERS

    controller = next(pod for pod in pods if pod["metadata"]["name"] == controller_pod)
    containers = {
        container["name"]: container for container in controller["spec"]["containers"]
    }
    controller_mounts = {
        mount["mountPath"]: mount
        for mount in containers["controller"].get("volumeMounts", [])
    }
    for path in ("/results", "/tmp"):
        assert path in controller_mounts
        assert controller_mounts[path].get("readOnly") is not True
    sidecar_mounts = {
        mount["mountPath"]: mount
        for mount in containers["results-sidecar"].get("volumeMounts", [])
    }
    assert sidecar_mounts["/results"].get("readOnly") is True
    env = {
        entry["name"]: entry.get("value")
        for entry in containers["controller"].get("env", [])
    }
    for name, expected in _CACHE_ENV.items():
        assert env.get(name) == expected

    await kubectl.run(
        "exec",
        controller_pod,
        "-c",
        "controller",
        "--",
        "/bin/bash",
        "-c",
        _WRITE_PROBE,
        namespace=namespace,
    )


async def _delete_job(
    operator_ready: OperatorDeployer, result: OperatorJobResult | None
) -> None:
    if result is not None:
        await operator_ready.delete_job(result.job_name, result.namespace)


async def test_checkpoint_sidecar_live_fetch_and_post_ready_retirement(
    operator_ready: OperatorDeployer,
    small_operator_config: AIPerfJobConfig,
    kubectl: KubectlClient,
    project_root: Path,
    operator_job_namespace: str,
    origin_images: ImageManager,
    k8s_settings: K8sTestSettings,
) -> None:
    """Serve two live rows, then retire their alias after healthy publication."""
    result: OperatorJobResult | None = None
    async with _origin(
        kubectl,
        project_root,
        operator_job_namespace,
        small_operator_config,
        origin_images,
        "small",
    ) as origin:
        try:
            result = await operator_ready.create_job(
                # Up to 2,000 requests at concurrency 64 across two workers
                # exercises the healthy live path. A separate Rust-mock
                # streamed run measures the achieved checkpoint row rate.
                _job_config(
                    small_operator_config,
                    origin.url,
                    20,
                    exhaust_storage=False,
                    request_count=2000,
                    concurrency=64,
                ),
                namespace=operator_job_namespace,
            )
            running = await _wait_for_jobset(operator_ready, result)
            controller_pod, pods = await _wait_for_controller(
                kubectl, result.namespace, running
            )
            await _assert_hardened_filesystem(
                kubectl, result.namespace, controller_pod, pods
            )
            async with _pod_http(
                kubectl, controller_pod, result.namespace, _RESULTS_PORT
            ) as (session, base_url):
                live_payload, live_rows = await _wait_for_live_checkpoint(
                    session, base_url, timeout=90
                )
                listing = await _wait_for_publication(
                    session,
                    base_url,
                    expect_partial=False,
                    timeout=k8s_settings.benchmark_timeout,
                )
                canonical, summary, server_summary = await asyncio.gather(
                    _get_bytes(
                        session, base_url, f"/api/results/files/{_CANONICAL_NAME}"
                    ),
                    _get_json(session, base_url, f"/api/results/files/{_SUMMARY_NAME}"),
                    _get_json(
                        session,
                        base_url,
                        f"/api/results/files/{_SERVER_SUMMARY_NAME}",
                    ),
                )
                _assert_rows_preserved(live_payload, live_rows, canonical)
                assert not summary.get("server_metrics_error_summary")
                general_errors = summary.get("error_summary") or []
                assert not any(
                    isinstance(error, dict)
                    and error.get("error_details", {}).get("type")
                    == "request_checkpoint_incomplete"
                    for error in general_errors
                ), general_errors
                series = server_summary["metrics"][_GAUGE_NAME]["series"]
                assert series
                assert series[0]["endpoint_url"] == origin.url
                assert series[0]["stats"]["max"] == 1
                assert listing["partial"] is False
            status = await operator_ready.wait_for_job_completion(
                result.job_name,
                result.namespace,
                timeout=k8s_settings.benchmark_timeout,
            )
            assert status.is_completed, status.error
        finally:
            await _delete_job(operator_ready, result)


async def test_storage_budget_failure_preserves_canonical_rows_and_retires_checkpoint(
    operator_ready: OperatorDeployer,
    small_operator_config: AIPerfJobConfig,
    kubectl: KubectlClient,
    project_root: Path,
    operator_job_namespace: str,
    origin_images: ImageManager,
    k8s_settings: K8sTestSettings,
) -> None:
    """Exhaust real history storage without losing inference rows or the alias."""
    result: OperatorJobResult | None = None
    async with _origin(
        kubectl,
        project_root,
        operator_job_namespace,
        small_operator_config,
        origin_images,
        "small_then_large",
    ) as origin:
        try:
            result = await operator_ready.create_job(
                _job_config(
                    small_operator_config, origin.url, 20, exhaust_storage=True
                ),
                namespace=operator_job_namespace,
            )
            running = await _wait_for_jobset(operator_ready, result)
            controller_pod, _ = await _wait_for_controller(
                kubectl, result.namespace, running
            )
            async with _pod_http(
                kubectl, controller_pod, result.namespace, _RESULTS_PORT
            ) as (session, base_url):
                live_payload, live_rows = await _wait_for_live_checkpoint(
                    session, base_url, timeout=90
                )
                await _wait_for_publication(
                    session,
                    base_url,
                    expect_partial=True,
                    timeout=k8s_settings.benchmark_timeout,
                )
                canonical = await _get_bytes(
                    session, base_url, f"/api/results/files/{_CANONICAL_NAME}"
                )
                _assert_rows_preserved(live_payload, live_rows, canonical)
                summary = await _get_json(
                    session, base_url, f"/api/results/files/{_SUMMARY_NAME}"
                )
                errors = summary.get("server_metrics_error_summary") or []
                error = next(
                    (
                        item["error_details"]
                        for item in errors
                        if item.get("error_details", {}).get("type")
                        == "server_metrics_collection_stopped"
                    ),
                    None,
                )
                assert error is not None, summary
                assert "1048576" in error["message"]

            async with _pod_http(
                kubectl, origin.pod, result.namespace, _ORIGIN_PORT
            ) as (session, base_url):
                state = await _get_json(session, base_url, "/admin/state")
                assert state["small_responses"] >= 1
                assert state["large_responses"] >= 1
                assert state["inference_responses"] >= 2
                assert state["first_response_bytes"] < 4096
                assert state["max_response_bytes"] > 1048576

            status = await operator_ready.wait_for_job_completion(
                result.job_name,
                result.namespace,
                timeout=k8s_settings.benchmark_timeout,
            )
            assert status.is_failed
            assert "server_metrics_collection_stopped" in (status.error or "")
        finally:
            await _delete_job(operator_ready, result)
