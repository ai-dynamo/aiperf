# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live controller-only remote-dataset custody and redaction acceptance."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import tempfile
import textwrap
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import orjson
import pytest
import yaml

from tests.kubernetes.helpers.cli import aiperf_argv
from tests.kubernetes.helpers.cluster import kind_cluster_node_names
from tests.kubernetes.helpers.kubectl import KubectlClient, run_argv
from tests.kubernetes.helpers.operator import AIPerfJobConfig, OperatorDeployer
from tests.kubernetes.helpers.origin import OriginDeployer

DATASET_CREDENTIAL = "named-dataset-credential"
ENDPOINT_CREDENTIAL = "primary-endpoint-credential"
WRONG_ENDPOINT_CREDENTIAL = "wrong-endpoint-credential"
ENDPOINT_SLOT = "/cfg/endpoint/api_key"
CHAT_ROUTE = "/v1/chat/completions"
CANARIES = (DATASET_CREDENTIAL, ENDPOINT_CREDENTIAL, WRONG_ENDPOINT_CREDENTIAL)
TERMINAL = {"Completed", "Failed", "Cancelled", "PartiallyFailed", "Succeeded"}
SECRET_OWNER_LABEL = "aiperf.nvidia.com/acceptance-owner"
SECRET_OWNER_ID = uuid.uuid4().hex
REMOTE_CACHE_ENV = "AIPERF_DATASET_REMOTE_CACHE_DIR"
DEFAULT_REMOTE_CACHE_DIR = "/run/aiperf/remote-cache"
SHARED_REMOTE_CACHE_DIR = "/run/aiperf/shared-remote-cache"


def _name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _url(origin: OriginDeployer, path: str, *, signed: bool = True) -> str:
    suffix = f"?X-Amz-Signature={DATASET_CREDENTIAL}" if signed else ""
    return f"{origin.url}{path}{suffix}"


def _redacted_url(url: str) -> str:
    return url.replace(
        f"X-Amz-Signature={DATASET_CREDENTIAL}",
        "X-Amz-Signature=<redacted>",
    )


def _pinned_url(url: str, body: bytes) -> str:
    return f"{_redacted_url(url)}#sha256={hashlib.sha256(body).hexdigest()}"


def _job_doc(
    name: str,
    namespace: str,
    image: str,
    url: str,
    *,
    origin: OriginDeployer,
    workers: int = 2,
) -> dict:
    config = AIPerfJobConfig(
        endpoint_url=f"{origin.url}/v1",
        model_name="mock",
        tokenizer_name="builtin",
        image=image,
        request_count=4,
        concurrency=2,
        warmup_request_count=0,
    )
    doc = yaml.safe_load(config.to_cr_manifest(name, namespace))
    benchmark = doc["spec"]["benchmark"]
    benchmark["datasets"] = [
        {
            "name": "main",
            "type": "file",
            "format": "random_pool",
            "sampling": "sequential",
            "path": _redacted_url(url),
        }
    ]
    benchmark["phases"] = [
        {
            "name": "profiling",
            "type": "concurrency",
            "concurrency": 2,
            "requests": 4,
            "excludeFromResults": False,
            "seamless": False,
        }
    ]
    benchmark["runtime"].update({"workers": workers, "workerGroups": workers})
    benchmark["artifacts"] = {"raw": True, "prefix": "remote-dataset"}
    doc["spec"]["ttlSecondsAfterFinished"] = 600
    doc["spec"]["randomSeed"] = 42
    return doc


def _fixed_schedule(doc: dict) -> None:
    doc["spec"]["benchmark"]["phases"] = [
        {
            "name": "profiling",
            "type": "fixed_schedule",
            "requests": 4,
            "excludeFromResults": False,
            "seamless": False,
        }
    ]


def _secret_env(
    doc: dict, dataset_secret: str, slot_secret: str, *, shared: bool
) -> None:
    template = doc["spec"].setdefault("podTemplate", {})
    env = template.setdefault("env", [])
    env.extend(
        [
            {
                "name": "AIPERF_INJECTED_DATASET_URLS",
                "valueFrom": {"secretKeyRef": {"name": dataset_secret, "key": "urls"}},
            },
            {
                "name": "AIPERF_INJECTED_SECRET_SLOTS",
                "valueFrom": {"secretKeyRef": {"name": slot_secret, "key": "slots"}},
            },
        ]
    )
    benchmark = doc["spec"]["benchmark"]
    benchmark["endpoint"].update(
        {
            "type": "chat",
            "streaming": True,
            "apiKey": "<redacted>",
        }
    )
    if shared:
        env.extend(
            [
                {"name": "AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", "value": "0"},
                {"name": REMOTE_CACHE_ENV, "value": SHARED_REMOTE_CACHE_DIR},
            ]
        )
        template.setdefault("volumes", []).append(
            {
                "name": "remote-cache",
                "hostPath": {
                    "path": f"/tmp/aiperf-remote-cache/{doc['metadata']['name']}",
                    "type": "DirectoryOrCreate",
                },
            }
        )
        template.setdefault("volumeMounts", []).append(
            {
                "name": "remote-cache",
                "mountPath": SHARED_REMOTE_CACHE_DIR,
            }
        )


async def _local_kind_node(kubectl: KubectlClient, settings: Any) -> str:
    # Never provision or clean up a root hostPath on an external/existing cluster,
    # even if its context/node names happen to look like Kind's.
    if settings.runtime != "kind" or settings.kube_context is not None:
        pytest.skip("shared-cache root hostPath acceptance requires managed local Kind")
    assert kubectl.context == f"kind-{settings.cluster}", kubectl.context
    local_nodes = await kind_cluster_node_names(settings.cluster)
    assert local_nodes, "local Kind CLI must establish the fixture-owned node set"
    result = await kubectl.run("get", "nodes", "-o", "json")
    nodes = orjson.loads(result.stdout)["items"]
    assert {node["metadata"]["name"] for node in nodes} == local_nodes, nodes
    assert all(
        node.get("spec", {}).get("providerID", "").startswith("kind://")
        for node in nodes
    ), nodes
    return min(local_nodes)


def _colocate(doc: dict, node: str) -> None:
    template = doc["spec"].setdefault("podTemplate", {})
    template["nodeSelector"] = {"kubernetes.io/hostname": node}
    # Explicit trusted-Kind fixture only: hostPath needs root preparation, unlike
    # the product's default non-root emptyDir cache. This is not restricted-PSA
    # acceptance. All workload roles share UID 1000 and a per-test private root.
    template.setdefault("initContainers", []).append(
        {
            "name": "prepare-shared-remote-cache",
            "image": "aiperf-k8s-origin:latest",
            "imagePullPolicy": "Never",
            "command": [
                "python",
                "-I",
                "-c",
                "import os, stat\n"
                f"path = {SHARED_REMOTE_CACHE_DIR!r}\n"
                "fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)\n"
                "try:\n"
                "    if os.fstat(fd).st_uid not in {0, 1000}:\n"
                "        raise RuntimeError('unexpected shared-cache owner')\n"
                "    os.fchown(fd, 1000, 1000)\n"
                "    os.fchmod(fd, 0o700)\n"
                "    info = os.fstat(fd)\n"
                "    if (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) != (1000, 1000, 0o700):\n"
                "        raise RuntimeError('shared cache is not owner-private')\n"
                "finally:\n"
                "    os.close(fd)\n",
            ],
            "securityContext": {
                "runAsNonRoot": False,
                "runAsUser": 0,
                "runAsGroup": 0,
                "allowPrivilegeEscalation": False,
                "readOnlyRootFilesystem": True,
                "capabilities": {
                    "drop": ["ALL"],
                    "add": ["CHOWN", "FOWNER", "DAC_OVERRIDE"],
                },
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "volumeMounts": [
                {
                    "name": "remote-cache",
                    "mountPath": SHARED_REMOTE_CACHE_DIR,
                }
            ],
        }
    )


async def _create_secret(
    kubectl: KubectlClient,
    namespace: str,
    name: str,
    key: str,
    value: str,
    created: list[str],
) -> None:
    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {SECRET_OWNER_LABEL: SECRET_OWNER_ID},
        },
        "type": "Opaque",
        "stringData": {key: value},
    }
    with tempfile.TemporaryDirectory(prefix="remote-datasets-secret-") as directory:
        path = Path(directory) / "secret.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        result = await kubectl.run(
            "create", "-f", str(path), namespace=namespace, check=False
        )
    if result.returncode == 0:
        created.append(name)
        return
    # A timeout can follow a successful apiserver commit. Reconcile by name and
    # owner label instead of assuming the create failed without side effects.
    existing = await kubectl.run(
        "get", "secret", name, "-o", "json", namespace=namespace, check=False
    )
    if existing.returncode == 0:
        document = orjson.loads(existing.stdout)
        owner = document.get("metadata", {}).get("labels", {}).get(SECRET_OWNER_LABEL)
        assert owner == SECRET_OWNER_ID, (
            f"secret {namespace}/{name} exists with different or missing ownership; "
            f"create failed: {result.stderr}"
        )
        created.append(name)
        return
    raise RuntimeError(
        f"secret {namespace}/{name} create failed and could not be reconciled: "
        f"{result.stderr}; get failed: {existing.stderr}"
    )


async def _create_secrets(
    kubectl: KubectlClient, namespace: str, url: str, created: list[str]
) -> tuple[str, str]:
    dataset = _name("dataset-urls")
    slots = _name("endpoint-slots")
    await _create_secret(
        kubectl, namespace, dataset, "urls", json.dumps([url]), created
    )
    payload = json.dumps({ENDPOINT_SLOT: ENDPOINT_CREDENTIAL})
    await _create_secret(kubectl, namespace, slots, "slots", payload, created)
    return dataset, slots


async def _assert_secret_urls(
    kubectl: KubectlClient,
    namespace: str,
    name: str,
    expected: list[str],
) -> None:
    secret = await kubectl.get_json("secret", name, namespace=namespace)
    original = json.loads(base64.b64decode(secret["data"]["urls"]))
    assert original == expected


async def _cleanup_secrets(
    kubectl: KubectlClient, namespace: str, secrets: list[str]
) -> None:
    for secret in secrets:
        await kubectl.run(
            "delete",
            "secret",
            secret,
            "--ignore-not-found",
            namespace=namespace,
            check=False,
        )
    await kubectl.run(
        "delete",
        "secret",
        "--selector",
        f"{SECRET_OWNER_LABEL}={SECRET_OWNER_ID}",
        "--ignore-not-found",
        namespace=namespace,
        check=False,
    )


async def _cleanup_secrets_and_origin(
    kubectl: KubectlClient,
    namespace: str,
    secrets: list[str],
    origin: OriginDeployer,
) -> None:
    try:
        await _cleanup_secrets(kubectl, namespace, secrets)
    finally:
        await origin.cleanup()


async def _origin(kubectl: KubectlClient, namespace: str) -> OriginDeployer:
    origin = OriginDeployer(kubectl, namespace, _name("remote-origin"))
    fixture = (
        Path(__file__).resolve().parent / "fixtures" / "remote_datasets" / "origin.py"
    )
    # Hold successful inference responses until the test has captured live
    # workload evidence. Dataset GETs and missing/wrong-key POST controls remain
    # unchanged. Four permits per worker cover this fixture's four requests;
    # a one-worker sweep child consumes all four before its IP can be reused.
    gated_origin = textwrap.dedent(
        """\
        # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
        # SPDX-License-Identifier: Apache-2.0
        import ipaddress
        import runpy
        import threading
        import time
        from pathlib import Path

        server = runpy.run_path('/fixture/server.py')
        gate_lock = threading.Lock()

        class Handler(server['Handler']):
            def _send(self, status, *args, **kwargs):
                if status == 200 and self.command == 'POST':
                    client = str(ipaddress.ip_address(self.client_address[0]))
                    gate = Path('/tmp') / ('inference-permits-' + client)
                    deadline = time.monotonic() + 300
                    while True:
                        with gate_lock:
                            permits = int(gate.read_text()) if gate.exists() else 0
                            if permits > 0:
                                gate.write_text(str(permits - 1))
                                break
                        if time.monotonic() >= deadline:
                            return super()._send(
                                503, 'live evidence was not captured\\n',
                                'text/plain', '"capture-timeout"',
                            )
                        time.sleep(0.1)
                return super()._send(status, *args, **kwargs)

        server['ThreadingHTTPServer'](('0.0.0.0', 8000), Handler).serve_forever()
        """
    )
    await origin.deploy(
        {"origin.py": gated_origin, "server.py": fixture.read_text(encoding="utf-8")}
    )
    try:
        await _assert_inference_auth_required(origin)
    except BaseException:
        await origin.cleanup()
        raise
    return origin


async def _release_inference(origin: OriginDeployer, workers: set[str]) -> None:
    assert workers, "inference may be released only for captured worker identities"
    await origin.kubectl.run(
        "exec",
        f"deployment/{origin.name}",
        "-c",
        "origin",
        "--",
        "python",
        "-I",
        "-c",
        "import ipaddress, os, sys, tempfile\n"
        "for address in sys.argv[1:]:\n"
        "    target = '/tmp/inference-permits-' + str(ipaddress.ip_address(address))\n"
        "    with tempfile.NamedTemporaryFile(mode='w', dir='/tmp', delete=False) as f:\n"
        "        f.write('4')\n"
        "    try:\n"
        "        os.replace(f.name, target)\n"
        "    finally:\n"
        "        if os.path.exists(f.name):\n"
        "            os.unlink(f.name)\n",
        *sorted(workers),
        namespace=origin.namespace,
    )


async def _assert_inference_auth_required(origin: OriginDeployer) -> None:
    """Probe only negative controls; successful hits must come from workers."""
    payload = orjson.dumps(
        {
            "model": "mock",
            "stream": True,
            "messages": [{"role": "user", "content": "auth control"}],
        }
    )

    def probe(port: int) -> None:
        for key in (None, WRONG_ENDPOINT_CREDENTIAL):
            headers = {"Content-Type": "application/json"}
            if key is not None:
                headers["Authorization"] = f"Bearer {key}"
            request = Request(
                f"http://127.0.0.1:{port}{CHAT_ROUTE}",
                data=payload,
                headers=headers,
                method="POST",
            )
            try:
                with urlopen(request, timeout=10):
                    pytest.fail("inference fixture accepted a missing or wrong key")
            except HTTPError as error:
                with error:
                    assert error.code == 401
                    assert error.read(1025) == b'{"error":"authentication required"}\n'

    async with origin.kubectl.port_forward(
        f"service/{origin.name}", origin.port, namespace=origin.namespace
    ) as port:
        await asyncio.to_thread(probe, port)


def _assert_worker_inference_hits(
    hits: list[dict[str, Any]], workers: set[str], *, requests: int = 4
) -> None:
    inference = [hit for hit in hits if hit["route"] == CHAT_ROUTE]
    assert all(hit["method"] == "POST" for hit in inference), inference
    denied = [hit for hit in inference if hit["status"] == 401]
    assert len(denied) == 2, inference  # missing/wrong-key preflight controls
    served = [hit for hit in inference if hit["status"] == 200]
    assert len(served) == requests, inference
    assert len(inference) == len(denied) + len(served), inference
    assert {hit["client"] for hit in served} <= workers, (inference, workers)
    assert not workers.intersection(hit["client"] for hit in denied), inference


async def _hits(origin: OriginDeployer) -> list[dict[str, Any]]:
    hits = []
    for text in (await origin.logs(tail=1000)).values():
        _assert_redacted(text)
        for line in text.splitlines():
            try:
                value = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            if isinstance(value, dict) and "route" in value:
                hits.append(value)
    return hits


async def _pods(kubectl: KubectlClient, namespace: str) -> list[dict]:
    result = await kubectl.run("get", "pods", "-n", namespace, "-o", "json")
    return orjson.loads(result.stdout)["items"]


def _job_pods(pods: list[dict], job_name: str) -> list[dict]:
    return [
        pod
        for pod in pods
        if pod.get("metadata", {}).get("labels", {}).get("aiperf.nvidia.com/job-id")
        == job_name
    ]


def _cache_workloads(pods: list[dict], job_name: str) -> list[tuple[dict, dict]]:
    workloads = [
        (pod, container)
        for pod in _job_pods(pods, job_name)
        for container in pod["spec"]["containers"]
        if container["name"] in {"controller", "worker-group", "worker"}
    ]
    assert sum(container["name"] == "controller" for _, container in workloads) == 1
    assert any(
        container["name"] in {"worker-group", "worker"} for _, container in workloads
    )
    return workloads


def _assert_cache_init_succeeded(pod: dict, name: str) -> None:
    statuses = {
        status["name"]: status
        for status in pod.get("status", {}).get("initContainerStatuses", [])
    }
    prepared = statuses[name]
    assert prepared["state"]["terminated"]["exitCode"] == 0, prepared


def _assert_default_empty_dir_cache_ready(pods: list[dict], job_name: str) -> None:
    # Inspect live pods at the inference barrier, not only rendered JobSets.
    # Successful jobs and origin/worker/artifact assertions supply mount proof;
    # this does not claim complete restricted-namespace admission.
    for pod, workload in _cache_workloads(pods, job_name):
        spec = pod["spec"]
        assert spec["securityContext"]["fsGroup"] == 1000
        assert {"name": "remote-cache", "emptyDir": {}} in spec["volumes"]
        env = {entry["name"]: entry for entry in workload["env"]}
        assert env[REMOTE_CACHE_ENV]["value"] == DEFAULT_REMOTE_CACHE_DIR
        mounts = [
            mount
            for mount in workload["volumeMounts"]
            if mount["name"] == "remote-cache"
        ]
        assert mounts == [
            {
                "name": "remote-cache",
                "mountPath": DEFAULT_REMOTE_CACHE_DIR,
                "subPath": "private",
            }
        ], mounts
        initializers = {
            container["name"]: container for container in spec["initContainers"]
        }
        assert "prepare-remote-cache" not in initializers
        init = initializers["remote-cache-init"]
        security = init["securityContext"]
        assert security == workload["securityContext"]
        assert security["runAsNonRoot"] is True
        assert security["runAsUser"] == security["runAsGroup"] == 1000
        assert security["allowPrivilegeEscalation"] is False
        assert security["readOnlyRootFilesystem"] is True
        assert security["capabilities"] == {"drop": ["ALL"]}
        assert security["seccompProfile"] == {"type": "RuntimeDefault"}
        assert not init.get("env") and not init.get("envFrom"), init
        # The apiserver may also inject its service-account projection.
        cache_mounts = [
            mount for mount in init["volumeMounts"] if mount["name"] == "remote-cache"
        ]
        assert cache_mounts == [{"name": "remote-cache", "mountPath": "/cache"}]
        assert init["command"][-1] == "/cache/private", init
        _assert_cache_init_succeeded(pod, "remote-cache-init")


def _assert_shared_cache_ready(pods: list[dict], doc: dict) -> None:
    # This no-channel test deliberately uses one node's private hostPath cache,
    # not default pod-local emptyDirs or the prepared-corpus HTTP channel.
    for pod, workload in _cache_workloads(pods, doc["metadata"]["name"]):
        spec = pod["spec"]
        assert spec["nodeSelector"] == doc["spec"]["podTemplate"]["nodeSelector"]
        cache = next(v for v in spec["volumes"] if v["name"] == "remote-cache")
        assert cache == doc["spec"]["podTemplate"]["volumes"][0], cache
        env = {entry["name"]: entry for entry in workload["env"]}
        assert env[REMOTE_CACHE_ENV]["value"] == SHARED_REMOTE_CACHE_DIR
        assert env["AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING"]["value"] == "0"
        mounts = [
            mount
            for mount in workload["volumeMounts"]
            if mount["name"] == "remote-cache"
        ]
        assert mounts == [
            {"name": "remote-cache", "mountPath": SHARED_REMOTE_CACHE_DIR}
        ], mounts  # custom storage must not gain a synthesized private subPath
        security = workload["securityContext"]
        assert security["runAsNonRoot"] is True
        assert security["runAsUser"] == security["runAsGroup"] == 1000
        initializers = {
            container["name"]: container for container in spec["initContainers"]
        }
        assert "remote-cache-init" not in initializers
        prepared = initializers["prepare-shared-remote-cache"]
        assert not prepared.get("env") and not prepared.get("envFrom"), prepared
        prepared_mounts = [
            mount
            for mount in prepared["volumeMounts"]
            if mount["name"] == "remote-cache"
        ]
        assert prepared_mounts == mounts
        _assert_cache_init_succeeded(pod, "prepare-shared-remote-cache")


async def _wait_job_pods_gone(
    kubectl: KubectlClient, namespace: str, job_name: str, timeout: int = 120
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        remaining = _job_pods(await _pods(kubectl, namespace), job_name)
        if not remaining:
            return
        await asyncio.sleep(1)
    raise TimeoutError(f"pods for {namespace}/{job_name} did not disappear")


def _controller_ip(pods: list[dict], job_name: str) -> str:
    for pod in pods:
        labels = pod.get("metadata", {}).get("labels", {})
        if (
            labels.get("aiperf.nvidia.com/job-id") == job_name
            and labels.get("aiperf.nvidia.com/role") == "controller"
        ):
            return pod.get("status", {}).get("podIP", "")
    for pod in pods:
        labels = pod.get("metadata", {}).get("labels", {})
        if labels.get(
            "aiperf.nvidia.com/job-id"
        ) == job_name and "-controller-" in pod.get("metadata", {}).get("name", ""):
            return pod.get("status", {}).get("podIP", "")
    raise AssertionError(f"no controller pod for {job_name} in {pods}")


def _worker_ips(pods: list[dict], controller: str, job_name: str) -> set[str]:
    return {
        pod.get("status", {}).get("podIP", "")
        for pod in pods
        if pod.get("status", {}).get("podIP")
        and pod.get("status", {}).get("podIP") != controller
        and pod.get("metadata", {}).get("labels", {}).get("aiperf.nvidia.com/job-id")
        == job_name
    }


async def _await_workload_pods(
    kubectl: KubectlClient,
    namespace: str,
    job_name: str,
    workers: int,
    timeout: int = 300,
) -> tuple[list[dict], str, set[str]]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        pods = await _pods(kubectl, namespace)
        try:
            controller = _controller_ip(pods, job_name)
        except AssertionError:
            controller = ""
        if controller:
            worker_ips = _worker_ips(pods, controller, job_name)
            workload_pods = _job_pods(pods, job_name)
            if len(worker_ips) == workers and len(workload_pods) == workers + 1:
                # A PodIP alone does not prove that /cache/private exists. The
                # origin response barrier keeps these pods alive while all
                # framework/user initializers finish and evidence is captured.
                initialized = True
                for pod in workload_pods:
                    statuses = {
                        status["name"]: status
                        for status in pod.get("status", {}).get(
                            "initContainerStatuses", []
                        )
                    }
                    for init in pod["spec"].get("initContainers", []):
                        state = statuses.get(init["name"], {}).get("state", {})
                        terminated = state.get("terminated")
                        if terminated is None:
                            initialized = False
                        else:
                            assert terminated["exitCode"] == 0, terminated
                if initialized:
                    return workload_pods, controller, worker_ips
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"workload pods did not settle for {namespace}/{job_name}"
            )
        await asyncio.sleep(2)


async def _await_adoption_state(
    kubectl: KubectlClient,
    namespace: str,
    job_name: str,
    secret_name: str,
    timeout: int = 180,
) -> tuple[dict, dict]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        job = await kubectl.get_json("aiperfjob", job_name, namespace=namespace)
        secret = await kubectl.run(
            "get", "secret", secret_name, "-o", "json", namespace=namespace, check=False
        )
        if (
            "kopf.zalando.org/last-handled-configuration"
            in job["metadata"].get("annotations", {})
            and secret.returncode == 0
        ):
            return job, orjson.loads(secret.stdout)
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"adoption state did not settle for {namespace}/{job_name}"
            )
        await asyncio.sleep(2)


async def _results(
    name: str,
    namespace: str,
    context: str,
    output: Path,
    *,
    direct: bool = False,
    operator_namespace: str | None = None,
) -> None:
    args = [
        *aiperf_argv(),
        "kube",
        "results",
        name,
        "--namespace",
        namespace,
        "--output",
        str(output),
        "--all",
        "--kube-context",
        context,
    ]
    if operator_namespace is not None:
        args.extend(["--operator-namespace", operator_namespace])
    if direct:
        # Download during the Running pod's results-serving window. Results
        # readiness is not terminal progress; shutdown is gated separately.
        args.append("--from-pods")
    result = await run_argv(args, timeout=180)
    assert result.returncode == 0, f"results failed: {result.stdout}\n{result.stderr}"


async def _shutdown_terminal_direct_controller(
    kubectl: KubectlClient, namespace: str, name: str, captured_pods: list[dict]
) -> None:
    pod = next(
        pod
        for pod in captured_pods
        if any(c["name"] == "controller" for c in pod["spec"]["containers"])
    )
    pod_name = pod["metadata"]["name"]
    controller = next(c for c in pod["spec"]["containers"] if c["name"] == "controller")
    api_port = next(
        p["containerPort"] for p in controller["ports"] if p["name"] == "api"
    )

    def progress(port: int) -> dict:
        with urlopen(f"http://127.0.0.1:{port}/api/progress", timeout=10) as response:
            body = response.read(1024 * 1024 + 1)
        assert len(body) <= 1024 * 1024, "controller progress exceeded the read bound"
        value = orjson.loads(body)
        assert isinstance(value, dict)
        return value

    deadline = asyncio.get_running_loop().time() + 300
    async with kubectl.port_forward(pod_name, api_port, namespace=namespace) as port:
        while True:
            observed = await asyncio.to_thread(progress, port)
            _assert_redacted(observed)
            assert observed.get("error") is None, observed
            if observed.get("system_state") == "shutdown":
                assert observed.get("results_exported") is True, observed
                break
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"controller terminal progress did not arrive for {name}"
                )
            await asyncio.sleep(1)
    current = await kubectl.get_json("pod", pod_name, namespace=namespace)
    assert current["metadata"]["uid"] == pod["metadata"]["uid"]
    assert current["status"]["phase"] == "Running", current["status"]
    result = await run_argv(
        [
            *aiperf_argv(),
            "kube",
            "shutdown",
            name,
            "--namespace",
            namespace,
            "--kube-context",
            kubectl.context,
        ],
        timeout=120,
    )
    _assert_redacted(result.stdout, result.stderr)
    # Standalone shutdown also exits zero on refusal; require its acceptance
    # confirmation rather than treating exit status alone as delivery proof.
    assert result.returncode == 0, result.stderr
    assert f"Shutdown requested for {name}" in result.stdout, result.stderr


def _initializing_log_error(text: str) -> bool:
    return any(
        marker in text
        for marker in (
            "PodInitializing",
            "ContainerCreating",
        )
    )


async def _pod_workload_logs(
    kubectl: KubectlClient, namespace: str, pod: dict, timeout: int = 300
) -> str:
    name = pod["metadata"]["name"]
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        current_pod = await kubectl.get_json("pod", name, namespace=namespace)
        statuses = [
            status
            for field in ("initContainerStatuses", "containerStatuses")
            for status in current_pod.get("status", {}).get(field, [])
        ]
        logs = []
        retry = not statuses
        for status in statuses:
            if status.get("state", {}).get("waiting", {}).get("reason") in {
                "PodInitializing",
                "ContainerCreating",
            }:
                retry = True
                continue
            container = status["name"]
            current = await kubectl.run(
                "logs",
                name,
                "-c",
                container,
                namespace=namespace,
                check=False,
            )
            if current.returncode != 0:
                assert _initializing_log_error(current.stderr), (
                    f"current logs failed for {namespace}/{name}/{container}: "
                    f"{current.stderr}"
                )
                retry = True
                continue
            logs.append(current.stdout)
            if status.get("restartCount", 0) > 0:
                previous = await kubectl.run(
                    "logs",
                    name,
                    "-c",
                    container,
                    "--previous",
                    namespace=namespace,
                    check=False,
                )
                if previous.returncode != 0:
                    assert _initializing_log_error(previous.stderr), (
                        f"previous logs failed for {namespace}/{name}/{container}: "
                        f"{previous.stderr}"
                    )
                    retry = True
                    continue
                logs.append(previous.stdout)
        if not retry:
            return "\n".join(logs)
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"containers did not finish initializing for {namespace}/{name}"
            )
        await asyncio.sleep(2)


async def _await_prepared_worker_logs(
    kubectl: KubectlClient, namespace: str, pod: dict, timeout: int = 300
) -> str:
    required = (
        "prepared corpus HTTP landing verified",
        "worker group prepared corpus available locally before START",
    )
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        logs = await _pod_workload_logs(kubectl, namespace, pod)
        if all(message in logs for message in required):
            return logs
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"prepared-corpus evidence did not arrive for {pod['metadata']['name']}"
            )
        await asyncio.sleep(2)


async def _await_direct_worker_logs(
    kubectl: KubectlClient, namespace: str, pod: dict, timeout: int = 300
) -> str:
    # fetch_worker_group_run emits the ready census after direct-read snapshot
    # verification, preflight, START and tokenizer setup. The execution marker
    # is later still: execute_native_inner already has its lowered dataset plan.
    # Both are per-worker and occur even when that worker receives no credits.
    name = pod["metadata"]["name"]
    worker = next(
        container["name"]
        for container in pod["spec"]["containers"]
        if container["name"] in {"worker", "worker-group"}
    )
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        result = await kubectl.run(
            "logs", name, "-c", worker, namespace=namespace, check=False
        )
        if result.returncode == 0:
            logs = result.stdout
            _assert_redacted(logs)
            assert "prepared corpus HTTP landing verified" not in logs
            ready = any(
                "distributed startup census" in line
                and 'role="worker_group"' in line
                and 'outcome="ready"' in line
                for line in logs.splitlines()
            )
            if ready and (
                "executing controller-issued credits instead of an autonomous phase loop"
                in logs
            ):
                current = await kubectl.get_json("pod", name, namespace=namespace)
                assert current["metadata"]["uid"] == pod["metadata"]["uid"]
                status = next(
                    entry
                    for entry in current["status"]["containerStatuses"]
                    if entry["name"] == worker
                )
                # Do not accept a previous process's ready line as evidence for
                # a replacement process that has not prepared its own dataset.
                assert status.get("restartCount", 0) == 0, status
                assert "running" in status["state"], status
                return logs
        else:
            assert _initializing_log_error(result.stderr), result.stderr
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"direct dataset startup evidence did not arrive for {name}"
            )
        await asyncio.sleep(2)


async def _workload_logs(
    kubectl: KubectlClient, namespace: str, job_name: str, timeout: int = 300
) -> str:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        pods = _job_pods(await _pods(kubectl, namespace), job_name)
        if pods:
            break
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(f"no workload pods found for {namespace}/{job_name}")
        await asyncio.sleep(2)
    logs = []
    for pod in pods:
        logs.append(await _pod_workload_logs(kubectl, namespace, pod))
    return "\n".join(logs)


@dataclass
class _LiveJobEvidence:
    pods: list[dict]
    controller: str
    workers: set[str]
    startup_logs: str
    jobset: dict
    config_map: dict


async def _capture_live_job(
    kubectl: KubectlClient,
    namespace: str,
    name: str,
    workers: int,
    *,
    via_http: bool = True,
) -> _LiveJobEvidence:
    # The origin holds every successful inference response until the caller
    # explicitly releases these worker IPs. Thus neither the worker Job's TTL=0
    # nor operator success cleanup can remove this job during capture.
    pods, controller, worker_ips = await _await_workload_pods(
        kubectl, namespace, name, workers
    )
    worker_pods = [
        pod for pod in pods if pod.get("status", {}).get("podIP") in worker_ips
    ]
    assert len(worker_pods) == workers, worker_pods
    capture_worker = (
        _await_prepared_worker_logs if via_http else _await_direct_worker_logs
    )
    worker_logs = await asyncio.gather(
        *(capture_worker(kubectl, namespace, pod) for pod in worker_pods)
    )
    jobset = await kubectl.get_json("jobset", f"aiperf-{name}", namespace=namespace)
    config_map = await kubectl.get_json(
        "configmap", f"aiperf-{name}-config", namespace=namespace
    )
    # This is a complete current/previous-container snapshot at the response
    # barrier, not a claim to have captured later shutdown/teardown messages.
    startup_logs = "\n".join(
        [*worker_logs, await _workload_logs(kubectl, namespace, name)]
    )
    if not via_http:
        assert "prepared corpus HTTP landing verified" not in startup_logs
    return _LiveJobEvidence(
        pods, controller, worker_ips, startup_logs, jobset, config_map
    )


async def _capture_sweep_jobs(
    origin: OriginDeployer, name: str
) -> dict[str, _LiveJobEvidence]:
    # Discover/capture/release children independently. Waiting for parent
    # success first loses fast children; waiting for both to run deadlocks a
    # sequential sweep. Each one-worker child consumes exactly four permits.
    tasks: dict[str, asyncio.Task[_LiveJobEvidence]] = {}

    async def capture(child: str) -> _LiveJobEvidence:
        evidence = await _capture_live_job(origin.kubectl, origin.namespace, child, 1)
        _assert_default_empty_dir_cache_ready(evidence.pods, child)
        await _release_inference(origin, evidence.workers)
        return evidence

    deadline = asyncio.get_running_loop().time() + 900
    try:
        while len(tasks) < 2:
            result = await origin.kubectl.run(
                "get",
                "aiperfjobs",
                "-l",
                f"aiperf.nvidia.com/sweep={name}",
                "-o",
                "json",
                namespace=origin.namespace,
            )
            for child in orjson.loads(result.stdout)["items"]:
                child_name = child["metadata"]["name"]
                if child_name not in tasks:
                    tasks[child_name] = asyncio.create_task(capture(child_name))
            assert len(tasks) <= 2, tasks.keys()
            # Surface capture errors while later coordinates are still queued.
            finished = [task for task in tasks.values() if task.done()]
            for task in finished:
                task.result()
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"sweep children did not appear for {name}")
            if len(tasks) < 2:
                await asyncio.sleep(1)
        results = await asyncio.gather(*tasks.values())
        return dict(zip(tasks, results, strict=True))
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


async def _operator_logs(operator_ready: OperatorDeployer) -> str:
    namespace = operator_ready.OPERATOR_NAMESPACE
    operator_pods = [
        pod
        for pod in await _pods(operator_ready.kubectl, namespace)
        if "aiperf-operator" in pod.get("metadata", {}).get("name", "")
    ]
    assert operator_pods, "no operator pods found for complete log collection"
    logs = []
    for pod in operator_pods:
        logs.append(await _pod_workload_logs(operator_ready.kubectl, namespace, pod))
    return "\n".join(logs)


async def _runs_index(
    kubectl: KubectlClient, namespace: str, job: str, operator_namespace: str
) -> str:
    pods = await _pods(kubectl, operator_namespace)
    operator = next(pod for pod in pods if "aiperf-operator" in pod["metadata"]["name"])
    async with kubectl.port_forward(
        operator["metadata"]["name"], 8081, namespace=operator_namespace
    ) as port:
        with urlopen(
            f"http://127.0.0.1:{port}/admin/index/run/{namespace}/{job}", timeout=30
        ) as response:
            return response.read().decode()


def _raw_files(output: Path) -> list[Path]:
    return sorted(output.rglob("*raw.jsonl"))


def _origin_body(canary: str) -> bytes:
    lines = []
    for index in range(4):
        text = canary if index == 0 else f"record {index}"
        lines.append(
            f'{{"session_id":"r{index}","timestamp":{index},"text":"{text}"}}\n'
        )
    return "".join(lines).encode()


def _assert_redacted(*values: Any) -> None:
    text = "\n".join(str(value) for value in values)
    for canary in CANARIES:
        if canary in text:
            pytest.fail("credential material leaked", pytrace=False)


def _assert_successful_inference_records(content: str) -> None:
    records = [orjson.loads(line) for line in content.splitlines()]
    assert len(records) == 4
    assert all(
        record["status"] == 200 and record.get("error") is None for record in records
    )


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_operator_workers_use_controller_materialized_dataset(
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
    tmp_path: Path,
) -> None:
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        name = _name("remote-op")
        signed_url = _url(origin, "/data.jsonl")
        public_pin = _pinned_url(signed_url, _origin_body("ORIGIN_A_CANARY"))
        doc = _job_doc(
            name,
            operator_job_namespace,
            k8s_settings.aiperf_image,
            signed_url,
            origin=origin,
        )
        # Only the public redacted reference carries the content pin. The
        # original Secret URL remains fragment-free for canonical restoration.
        doc["spec"]["benchmark"]["datasets"][0]["path"] = public_pin
        _fixed_schedule(doc)
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, signed_url, secrets
        )
        _secret_env(doc, dataset, slots, shared=False)
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        await kubectl.apply(yaml.safe_dump(doc, sort_keys=False))
        evidence = await _capture_live_job(kubectl, operator_job_namespace, name, 2)
        _assert_default_empty_dir_cache_ready(evidence.pods, name)
        controller, workers = evidence.controller, evidence.workers
        await _release_inference(origin, workers)
        status = await operator_ready.wait_for_job_completion(
            name, operator_job_namespace, timeout=600
        )
        assert status.phase == "Completed", status.raw_status
        # Successful result storage may already have deleted the JobSet and its
        # pods. All pod/cache/IP/startup-log evidence was captured before release.
        job = await kubectl.get_json(
            "aiperfjob", name, namespace=operator_job_namespace
        )
        assert job["spec"]["benchmark"]["datasets"][0]["path"] == public_pin
        await _assert_secret_urls(
            kubectl, operator_job_namespace, dataset, [signed_url]
        )
        all_hits = await _hits(origin)
        _assert_worker_inference_hits(all_hits, workers)
        hits = [hit for hit in all_hits if hit["route"] == "/data.jsonl"]
        assert len(hits) == 1, hits
        assert hits[0]["status"] == 200, hits
        assert hits[0]["client"] == controller, (hits, controller, workers)
        assert not workers.intersection(hit["client"] for hit in hits)
        workload_logs = evidence.startup_logs
        jobset = evidence.jobset
        config_map = evidence.config_map
        output = tmp_path / "operator-results"
        await _results(
            name,
            operator_job_namespace,
            kubectl.context,
            output,
            operator_namespace=k8s_settings.operator_namespace,
        )
        raw = _raw_files(output)
        assert len(raw) == 1, raw
        content = raw[0].read_text(encoding="utf-8")
        _assert_successful_inference_records(content)
        assert "ORIGIN_A_CANARY" in content
        runs_index = await _runs_index(
            kubectl, operator_job_namespace, name, k8s_settings.operator_namespace
        )
        operator_logs = await _operator_logs(operator_ready)
        origin_logs = await origin.logs(tail=1000)
        _assert_redacted(
            job,
            jobset,
            config_map,
            workload_logs,
            operator_logs,
            origin_logs,
            runs_index,
            "\n".join(
                path.read_text(encoding="utf-8", errors="replace")
                for path in output.rglob("*")
                if path.is_file()
            ),
        )
    finally:
        try:
            await kubectl.run(
                "delete",
                "aiperfjob",
                name,
                "--ignore-not-found",
                namespace=operator_job_namespace,
                check=False,
            )
        finally:
            await _cleanup_secrets_and_origin(
                kubectl, operator_job_namespace, secrets, origin
            )


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_direct_no_operator_uses_controller_materialized_dataset(
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
    tmp_path: Path,
) -> None:
    node = await _local_kind_node(kubectl, k8s_settings)
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        name = _name("remote-direct")
        url = _url(origin, "/data.jsonl")
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, url, secrets
        )
        doc = _job_doc(
            name, operator_job_namespace, k8s_settings.aiperf_image, url, origin=origin
        )
        # Custom-storage/no-channel control, not default-cache acceptance:
        # explicit env + mount select an owner-private shared hostPath cache.
        # Colocation makes controller-landed bytes visible to both workers.
        # Pin the supported dispatch mode whose execution-start marker proves
        # every worker lowered its dataset, even if it receives no requests.
        doc["spec"]["benchmark"]["runtime"]["dispatch"] = "centralized"
        _secret_env(doc, dataset, slots, shared=True)
        _colocate(doc, node)
        config = tmp_path / "direct.yaml"
        benchmark = doc["spec"]
        config.write_text(
            yaml.safe_dump(
                {
                    "schemaVersion": "2.0",
                    "benchmark": benchmark["benchmark"],
                    "podTemplate": benchmark["podTemplate"],
                    "randomSeed": 42,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        with patch.dict(
            os.environ,
            {
                "AIPERF_INJECTED_SECRET_SLOTS": json.dumps(
                    {ENDPOINT_SLOT: ENDPOINT_CREDENTIAL}
                )
            },
            clear=False,
        ):
            result = await run_argv(
                [
                    *aiperf_argv(),
                    "kube",
                    "profile",
                    "--no-operator",
                    "--config",
                    str(config),
                    "--name",
                    name,
                    "--namespace",
                    operator_job_namespace,
                    "--image",
                    k8s_settings.aiperf_image,
                    "--image-pull-policy",
                    k8s_settings.image_pull_policy,
                    # Explicit terminal results-serving window; fetch and
                    # shutdown below, rather than waiting for this to expire.
                    "--ttl-seconds",
                    "1800",
                    "--kube-context",
                    kubectl.context,
                ],
                timeout=180,
            )
        assert result.returncode == 0, (
            f"direct submit failed: {result.stdout}\n{result.stderr}"
        )
        evidence = await _capture_live_job(
            kubectl, operator_job_namespace, name, 2, via_http=False
        )
        _assert_shared_cache_ready(evidence.pods, doc)
        controller, workers = evidence.controller, evidence.workers
        await _release_inference(origin, workers)
        output = tmp_path / "direct-results"
        await _results(
            name, operator_job_namespace, kubectl.context, output, direct=True
        )
        await _shutdown_terminal_direct_controller(
            kubectl, operator_job_namespace, name, evidence.pods
        )
        await kubectl.wait_for_jobset_completion(
            f"aiperf-{name}", operator_job_namespace, timeout=300
        )
        all_hits = await _hits(origin)
        _assert_worker_inference_hits(all_hits, workers)
        hits = [hit for hit in all_hits if hit["route"] == "/data.jsonl"]
        controller_hits = [hit for hit in hits if hit["client"] == controller]
        assert len(controller_hits) == 1, (hits, controller)
        assert all(hit["status"] == 200 for hit in hits), hits
        # Submission may make one host-side resolution request. Only pod-side
        # acquisition is controller-only; do not claim a single global fetch.
        assert len(hits) - len(controller_hits) <= 1, hits
        assert not workers.intersection(hit["client"] for hit in hits)
        raw = _raw_files(output)
        assert len(raw) == 1, raw
        content = raw[0].read_text(encoding="utf-8")
        _assert_successful_inference_records(content)
        assert "ORIGIN_A_CANARY" in content
        bootstrap = await kubectl.get_json(
            "secret", f"aiperf-{name}-bootstrap", namespace=operator_job_namespace
        )
        controller_bundle = base64.b64decode(bootstrap["data"]["controller"])
        worker_bundle = base64.b64decode(bootstrap["data"]["worker"])
        assert DATASET_CREDENTIAL.encode() in controller_bundle
        assert DATASET_CREDENTIAL.encode() not in worker_bundle
        assert ENDPOINT_CREDENTIAL.encode() in worker_bundle
        assert ENDPOINT_SLOT.encode() in worker_bundle
        assert b"/cfg/datasets/0/path" not in worker_bundle
        assert b"/cfg/input_config_datasets/0/path" not in worker_bundle
        config_map = evidence.config_map
        workload_logs = evidence.startup_logs
        assert "prepared corpus HTTP landing verified" not in workload_logs
        _assert_redacted(
            config_map,
            workload_logs,
            "\n".join(
                path.read_text(encoding="utf-8", errors="replace")
                for path in output.rglob("*")
                if path.is_file()
            ),
        )
    finally:
        try:
            try:
                await kubectl.run(
                    "delete",
                    "jobset",
                    f"aiperf-{name}",
                    "--ignore-not-found",
                    namespace=operator_job_namespace,
                    check=False,
                )
                for kind, resource in (
                    ("role", f"aiperf-{name}"),
                    ("rolebinding", f"aiperf-{name}"),
                    ("configmap", f"aiperf-{name}-config"),
                    ("secret", f"aiperf-{name}-bootstrap"),
                ):
                    await kubectl.run(
                        "delete",
                        kind,
                        resource,
                        "--ignore-not-found",
                        namespace=operator_job_namespace,
                        check=False,
                    )
                try:
                    await _wait_job_pods_gone(kubectl, operator_job_namespace, name)
                    # Re-establish locality immediately before the destructive
                    # root hostPath cleanup, not only before fixture creation.
                    assert await _local_kind_node(kubectl, k8s_settings) == node
                except BaseException as error:
                    error.add_note(
                        f"Retained hostPath /tmp/aiperf-remote-cache/{name} on {node}: "
                        "pod disappearance and local Kind identity were not both "
                        "verified; no cache cleanup was attempted. Keep custody "
                        "until workloads are confirmed gone."
                    )
                    raise
                await _cleanup_host_path(kubectl, doc)
            finally:
                await _cleanup_secrets(kubectl, operator_job_namespace, secrets)
        finally:
            await origin.cleanup()


async def _cleanup_host_path(kubectl: KubectlClient, doc: dict) -> None:
    name = doc["metadata"]["name"]
    namespace = doc["metadata"]["namespace"]
    host_path = f"/tmp/aiperf-remote-cache/{name}"
    mounted_tmp = "/aiperf/host-tmp"
    mounted_parent = f"{mounted_tmp}/aiperf-remote-cache"
    cleanup_path = f"{mounted_parent}/{name}"
    cleanup = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": f"cache-clean-{name}", "namespace": namespace},
        "spec": {
            "nodeSelector": doc["spec"]["podTemplate"].get("nodeSelector", {}),
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "cleanup",
                    "image": "aiperf-k8s-origin:latest",
                    "imagePullPolicy": "Never",
                    "command": [
                        "python",
                        "-I",
                        "-c",
                        "import errno, os, shutil\n"
                        f"parent = {mounted_parent!r}\n"
                        f"path = {cleanup_path!r}\n"
                        "if os.path.lexists(path):\n"
                        "    shutil.rmtree(path)\n"
                        "try:\n"
                        "    os.rmdir(parent)\n"
                        "except OSError as error:\n"
                        "    if error.errno not in {errno.ENOENT, errno.ENOTEMPTY}:\n"
                        "        raise\n",
                    ],
                    "securityContext": {"runAsUser": 0, "runAsGroup": 0},
                    "volumeMounts": [
                        {
                            "name": "remote-cache",
                            "mountPath": mounted_tmp,
                        }
                    ],
                }
            ],
            "volumes": [
                {
                    "name": "remote-cache",
                    "hostPath": {"path": "/tmp", "type": "Directory"},
                }
            ],
        },
    }
    await kubectl.apply(yaml.safe_dump(cleanup, sort_keys=False))
    try:
        for _ in range(120):
            pod = await kubectl.get_json(
                "pod", cleanup["metadata"]["name"], namespace=namespace
            )
            phase = pod.get("status", {}).get("phase")
            if phase in {"Succeeded", "Failed"}:
                assert phase == "Succeeded", pod
                break
            await asyncio.sleep(1)
        else:
            raise TimeoutError(f"hostPath cleanup did not finish for {host_path}")
    finally:
        await kubectl.run(
            "delete",
            "pod",
            cleanup["metadata"]["name"],
            "--ignore-not-found",
            namespace=namespace,
            check=False,
        )


async def _wait_sweep(
    kubectl: KubectlClient, name: str, namespace: str, timeout: int = 900
) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        doc = await kubectl.get_json("aiperfsweep", name, namespace=namespace)
        status = doc.get("status", {})
        if status.get("phase") in TERMINAL:
            return doc
        await asyncio.sleep(2)
    raise TimeoutError(f"sweep {namespace}/{name} did not terminate")


@pytest.mark.timeout(1200)
@pytest.mark.asyncio
async def test_two_coordinate_sweep_applies_host_dataset_pins(
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
    tmp_path: Path,
) -> None:
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        name = _name("remote-sweep")
        signed_url = _url(origin, "/first.jsonl")
        public_pin = _pinned_url(signed_url, _origin_body("ORIGIN_A_CANARY"))
        doc = _job_doc(
            name,
            operator_job_namespace,
            k8s_settings.aiperf_image,
            signed_url,
            origin=origin,
            workers=1,
        )
        doc["kind"] = "AIPerfSweep"
        # Exercise the credential-free static CR contract after host resolution.
        # Both children share one Secret URL; unrelated injected URLs are refused.
        doc["spec"]["benchmark"]["datasets"][0].update(
            {"path": public_pin, "block_size": 128}
        )
        doc["spec"]["sweep"] = {
            "type": "grid",
            "parameters": {"phases.profiling.concurrency": [1, 2]},
        }
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, signed_url, secrets
        )
        _secret_env(doc, dataset, slots, shared=False)
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        await kubectl.apply(yaml.safe_dump(doc, sort_keys=False))
        parent = await kubectl.get_json(
            "aiperfsweep", name, namespace=operator_job_namespace
        )
        assert parent["spec"]["sweep"]["parameters"] == {
            "phases.profiling.concurrency": [1, 2]
        }
        parent_dataset = parent["spec"]["benchmark"]["datasets"][0]
        assert parent_dataset["path"] == public_pin
        assert parent_dataset["block_size"] == 128
        assert "datasetPins" not in parent["spec"]
        live_children = await _capture_sweep_jobs(origin, name)
        parent = await _wait_sweep(kubectl, name, operator_job_namespace)
        assert parent["status"]["phase"] == "Succeeded", parent["status"]
        children_result = await kubectl.run(
            "get",
            "aiperfjobs",
            "-n",
            operator_job_namespace,
            "-l",
            f"aiperf.nvidia.com/sweep={name}",
            "-o",
            "json",
        )
        children = orjson.loads(children_result.stdout)["items"]
        assert len(children) == 2, children
        assert {child["metadata"]["name"] for child in children} == set(live_children)
        assert all(child["status"]["phase"] == "Completed" for child in children)
        controllers = {}
        worker_ips = set()
        jobsets = []
        config_maps = []
        workload_logs = []
        runs_indices = []
        artifacts = []
        for child in children:
            variation = int(
                child["metadata"]["labels"]["aiperf.nvidia.com/variation-index"]
            )
            child_dataset = child["spec"]["benchmark"]["datasets"][0]
            assert child_dataset["path"] == public_pin, (variation, child_dataset)
            assert child_dataset["format"] == "random_pool"
            assert child_dataset["block_size"] == 128
            expected_concurrency = variation + 1
            profiling = child["spec"]["benchmark"]["phases"][0]
            assert profiling["concurrency"] == expected_concurrency
            child_name = child["metadata"]["name"]
            # Every child was captured independently before permitting its
            # inference responses, including children that finished before the
            # next coordinate was created. Never rediscover their deleted pods.
            evidence = live_children[child_name]
            controllers[variation] = evidence.controller
            assert len(evidence.workers) == 1, evidence.workers
            worker_ips.update(evidence.workers)
            workload_logs.append(evidence.startup_logs)
            jobsets.append(evidence.jobset)
            config_maps.append(evidence.config_map)
            output = tmp_path / "sweep-results" / child_name
            await _results(
                child_name,
                operator_job_namespace,
                kubectl.context,
                output,
                operator_namespace=k8s_settings.operator_namespace,
            )
            raw = _raw_files(output)
            assert len(raw) == 1, raw
            content = raw[0].read_text(encoding="utf-8")
            _assert_successful_inference_records(content)
            assert "ORIGIN_A_CANARY" in content, (variation, content)
            assert "ORIGIN_B_CANARY" not in content, (variation, content)
            artifacts.extend(
                path.read_text(encoding="utf-8", errors="replace")
                for path in output.rglob("*")
                if path.is_file()
            )
            runs_indices.append(
                await _runs_index(
                    kubectl,
                    operator_job_namespace,
                    child_name,
                    k8s_settings.operator_namespace,
                )
            )
        hits = await _hits(origin)
        route_hits = [hit for hit in hits if hit["route"] == "/first.jsonl"]
        assert len(route_hits) == 2, route_hits
        assert all(hit["status"] == 200 for hit in route_hits), route_hits
        assert {hit["client"] for hit in route_hits} == set(controllers.values()), (
            route_hits,
            controllers,
        )
        assert not worker_ips.intersection(hit["client"] for hit in route_hits)
        _assert_worker_inference_hits(hits, worker_ips, requests=8)
        await _assert_secret_urls(
            kubectl, operator_job_namespace, dataset, [signed_url]
        )
        operator_logs = await _operator_logs(operator_ready)
        origin_logs = await origin.logs(tail=1000)
        _assert_redacted(
            parent,
            children,
            jobsets,
            config_maps,
            workload_logs,
            runs_indices,
            artifacts,
            operator_logs,
            origin_logs,
        )
    finally:
        try:
            await kubectl.run(
                "delete",
                "aiperfsweep",
                name,
                "--ignore-not-found",
                "--wait=false",
                namespace=operator_job_namespace,
                check=False,
            )
        finally:
            await _cleanup_secrets_and_origin(
                kubectl, operator_job_namespace, secrets, origin
            )


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_secret_backed_dataset_adoption_retry_and_redaction(
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
    tmp_path: Path,
) -> None:
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        name = _name("remote-adopt")
        url = _url(origin, "/data.jsonl")
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, url, secrets
        )
        doc = _job_doc(
            name, operator_job_namespace, k8s_settings.aiperf_image, url, origin=origin
        )
        _secret_env(doc, dataset, slots, shared=False)
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        await kubectl.apply(yaml.safe_dump(doc, sort_keys=False))
        job = await kubectl.get_json(
            "aiperfjob", name, namespace=operator_job_namespace
        )
        uid = job["metadata"]["uid"]
        secret_name = f"aiperf-{name}.bootstrap.{uid}"
        job, before = await _await_adoption_state(
            kubectl, operator_job_namespace, name, secret_name
        )
        evidence = await _capture_live_job(kubectl, operator_job_namespace, name, 2)
        _assert_default_empty_dir_cache_ready(evidence.pods, name)
        controller = base64.b64decode(before["data"]["controller"])
        worker = base64.b64decode(before["data"]["worker"])
        assert DATASET_CREDENTIAL.encode() in controller
        assert ENDPOINT_CREDENTIAL.encode() in worker
        assert ENDPOINT_SLOT.encode() in worker
        assert DATASET_CREDENTIAL.encode() not in worker
        assert b"/cfg/datasets/0/path" not in worker
        assert b"/cfg/input_config_datasets/0/path" not in worker
        assert "kopf.zalando.org/last-handled-configuration" in job["metadata"].get(
            "annotations", {}
        )
        await kubectl.run(
            "patch",
            "aiperfjob",
            name,
            "--type=json",
            "-p",
            '[{"op":"remove","path":"/metadata/annotations/kopf.zalando.org~1last-handled-configuration"}]',
            namespace=operator_job_namespace,
        )
        deadline = asyncio.get_running_loop().time() + 180
        while asyncio.get_running_loop().time() < deadline:
            reconciled = await kubectl.get_json(
                "aiperfjob", name, namespace=operator_job_namespace
            )
            if "kopf.zalando.org/last-handled-configuration" in reconciled[
                "metadata"
            ].get("annotations", {}):
                break
            await asyncio.sleep(2)
        else:
            raise TimeoutError("same-incarnation reconcile was not observed")
        after = await kubectl.get_json(
            "secret", secret_name, namespace=operator_job_namespace
        )
        assert before["metadata"]["uid"] == after["metadata"]["uid"]
        assert (
            before["metadata"]["resourceVersion"]
            == after["metadata"]["resourceVersion"]
        )
        assert before["data"] == after["data"]
        await _release_inference(origin, evidence.workers)
        status = await operator_ready.wait_for_job_completion(
            name, operator_job_namespace, timeout=600
        )
        assert status.phase == "Completed", status.raw_status
        job = await kubectl.get_json(
            "aiperfjob", name, namespace=operator_job_namespace
        )
        workload_logs = evidence.startup_logs
        output = tmp_path / "adoption-results"
        await _results(
            name,
            operator_job_namespace,
            kubectl.context,
            output,
            operator_namespace=k8s_settings.operator_namespace,
        )
        raw = _raw_files(output)
        assert len(raw) == 1, raw
        _assert_successful_inference_records(raw[0].read_text(encoding="utf-8"))
        assert (output / "job_spec.json").exists(), list(output.rglob("*"))
        assert (output / "job_spec.json").read_text(encoding="utf-8")
        config_map = evidence.config_map
        runs_index = await _runs_index(
            kubectl, operator_job_namespace, name, k8s_settings.operator_namespace
        )
        operator_logs = await _operator_logs(operator_ready)
        _assert_redacted(
            job,
            config_map,
            workload_logs,
            operator_logs,
            runs_index,
            "\n".join(
                path.read_text(encoding="utf-8", errors="replace")
                for path in output.rglob("*")
                if path.is_file()
            ),
        )
        workers = evidence.workers
        assert len(workers) == 2, workers
        hits = await _hits(origin)
        _assert_worker_inference_hits(hits, workers)
        dataset_hits = [hit for hit in hits if hit["route"] == "/data.jsonl"]
        assert len(dataset_hits) == 1, dataset_hits
        assert dataset_hits[0]["status"] == 200, dataset_hits
        assert dataset_hits[0]["client"] == evidence.controller, dataset_hits
        assert not workers.intersection(hit["client"] for hit in dataset_hits)
    finally:
        try:
            await kubectl.run(
                "delete",
                "aiperfjob",
                name,
                "--ignore-not-found",
                namespace=operator_job_namespace,
                check=False,
            )
        finally:
            await _cleanup_secrets_and_origin(
                kubectl, operator_job_namespace, secrets, origin
            )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("expected_status", [401, 403])
@pytest.mark.asyncio
async def test_dataset_failure_is_terminal_and_redacted(
    expected_status: int,
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
) -> None:
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        route = "/unauthorized.jsonl" if expected_status == 401 else "/forbidden.jsonl"
        url = _url(origin, route)
        name = _name(f"remote-{expected_status}")
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, url, secrets
        )
        doc = _job_doc(
            name,
            operator_job_namespace,
            k8s_settings.aiperf_image,
            url,
            origin=origin,
            workers=1,
        )
        _fixed_schedule(doc)
        _secret_env(doc, dataset, slots, shared=False)
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        await kubectl.apply(yaml.safe_dump(doc, sort_keys=False))
        status = await operator_ready.wait_for_job_completion(
            name, operator_job_namespace, timeout=600
        )
        assert status.phase == "Failed", status.raw_status
        condition = next(c for c in status.conditions if c["type"] == "DatasetReady")
        assert condition["status"] == "False", condition
        assert condition["reason"] == "DatasetUnavailable", condition
        assert "[dataset-manager pod]" in (status.error or ""), status.error
        assert f"HTTP {expected_status}" in (status.error or ""), status.error
        assert status.results is None or not status.raw_status.get(
            "resultsAvailable", False
        )
        hits = [hit for hit in await _hits(origin) if hit["route"] == route]
        assert len(hits) == 1 and hits[0]["status"] == expected_status, hits
        config_map = await kubectl.get_json(
            "configmap", f"aiperf-{name}-config", namespace=operator_job_namespace
        )
        workload_logs = await _workload_logs(kubectl, operator_job_namespace, name)
        logs = await _operator_logs(operator_ready)
        _assert_redacted(status.raw_status, config_map, workload_logs, logs)
    finally:
        try:
            await kubectl.run(
                "delete",
                "aiperfjob",
                name,
                "--ignore-not-found",
                namespace=operator_job_namespace,
                check=False,
            )
        finally:
            await _cleanup_secrets_and_origin(
                kubectl, operator_job_namespace, secrets, origin
            )


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_fixed_schedule_timing_free_failure(
    operator_ready: OperatorDeployer,
    origin_images: Any,
    kubectl: KubectlClient,
    k8s_settings: Any,
    operator_job_namespace: str,
) -> None:
    origin = await _origin(kubectl, operator_job_namespace)
    secrets: list[str] = []
    try:
        url = _url(origin, "/timing-free.jsonl")
        name = _name("remote-timing")
        dataset, slots = await _create_secrets(
            kubectl, operator_job_namespace, url, secrets
        )
        doc = _job_doc(
            name,
            operator_job_namespace,
            k8s_settings.aiperf_image,
            url,
            origin=origin,
            workers=1,
        )
        _fixed_schedule(doc)
        _secret_env(doc, dataset, slots, shared=False)
    except Exception:
        await _cleanup_secrets_and_origin(
            kubectl, operator_job_namespace, secrets, origin
        )
        raise
    try:
        await kubectl.apply(yaml.safe_dump(doc, sort_keys=False))
        status = await operator_ready.wait_for_job_completion(
            name, operator_job_namespace, timeout=600
        )
        assert status.phase == "Failed", status.raw_status
        condition = next(c for c in status.conditions if c["type"] == "DatasetReady")
        assert condition["status"] == "False", condition
        assert condition["reason"] == "DatasetUnavailable", condition
        assert "[dataset-manager pod]" in (status.error or ""), status.error
        assert "remote first record has no timing data" in (status.error or ""), (
            status.error
        )
        assert status.results is None or not status.raw_status.get(
            "resultsAvailable", False
        )
        hits = [
            hit for hit in await _hits(origin) if hit["route"] == "/timing-free.jsonl"
        ]
        assert len(hits) == 1 and hits[0]["status"] == 200, hits
        config_map = await kubectl.get_json(
            "configmap", f"aiperf-{name}-config", namespace=operator_job_namespace
        )
        workload_logs = await _workload_logs(kubectl, operator_job_namespace, name)
        logs = await _operator_logs(operator_ready)
        _assert_redacted(status.raw_status, config_map, workload_logs, logs)
    finally:
        try:
            await kubectl.run(
                "delete",
                "aiperfjob",
                name,
                "--ignore-not-found",
                namespace=operator_job_namespace,
                check=False,
            )
        finally:
            await _cleanup_secrets_and_origin(
                kubectl, operator_job_namespace, secrets, origin
            )
