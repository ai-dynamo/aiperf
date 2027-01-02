# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real native PID1 -> Harbor tool/verifier -> receipts -> public CLI download.

Synthetic ordinary-live content follows the foreground Docker witness in
the native e2e ``test_harbor_ordinary_live_docker.rs``. This is not a Harbor
corpus parity gate. Both a passing and a failing verifier reward are required;
an unscheduled task, zero model requests, fabricated receipt or skip cannot pass.
Task storage is accounting only, not an enforced disk quota; the local Kind PVC
proves persistence across writer exit, not durability after cluster destruction.

Run only against an isolated local Docker/Kind venue:
  AIPERF_EXEC_BIN=<fresh binary> AIPERF_TEST_HELPER=<fresh static helper> \
    pytest -n 0 tests/kubernetes/test_eval_controller.py -v \
    --k8s-aiperf-image=<fresh mixed image labelled with source HEAD>
Missing prerequisites fail explicitly. This module overrides the generic broad
cleanup fixtures: it never uses --kube-context, reuse, quick or default-cluster
options to adopt an existing cluster. Native builds are the caller's prerequisite.
For an outside Docker daemon, set AIPERF_EVAL_TEST_API_RELAY and
AIPERF_EVAL_TEST_REGISTRY_RELAY to the actual TCP addresses of the relays you provide.
Their fixed loopback target ports default to 58111/58112; test-only overrides
are AIPERF_EVAL_TEST_API_PORT and AIPERF_EVAL_TEST_REGISTRY_PORT. No relay is
created or inferred by this test, and these are not public product options.
The alternative internal-client mode requires a trusted
runner already on a fresh owned Docker bridge: set AIPERF_EVAL_TEST_NETWORK_ID,
AIPERF_EVAL_TEST_NETWORK_OWNER and AIPERF_EVAL_TEST_CLIENT_ID to full inspected
IDs and the matching aiperf-test-owner label. Do not set either relay in this mode.
The outer owner creates/removes that bridge and runner, not this fixture. Running
inside a socket-mounted runner requires separate explicit Docker RW authority;
these variables do not grant it. The fixture never mounts a socket in any Pod.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from copy import deepcopy

import pytest
import pytest_asyncio

from tests.kubernetes.helpers.cluster import ClusterConfig
from tests.kubernetes.helpers.eval_controller import (
    FIXTURE,
    TASK_ID,
    TASK_URL,
    EvalKind,
    EvalKindBackend,
    encoded,
    sha256,
    write_json,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="session", autouse=True)
def _purge_stale_aiperf_resources():
    """Do not initialize or purge the generic benchmark cluster for this module."""


@pytest.fixture(scope="session", autouse=True)
def _cleanup_session_namespaces():
    """Only EvalKind's exact owned cluster is eligible for cleanup here."""


@pytest_asyncio.fixture
async def eval_kind(tmp_path, k8s_settings):
    # No skip/build shortcut: missing fresh executable inputs are test failures.
    venue = EvalKind(
        tmp_path,
        k8s_settings.aiperf_image,
        api_relay=os.environ.get("AIPERF_EVAL_TEST_API_RELAY"),
        registry_relay=os.environ.get("AIPERF_EVAL_TEST_REGISTRY_RELAY"),
        network_id=os.environ.get("AIPERF_EVAL_TEST_NETWORK_ID"),
        network_owner=os.environ.get("AIPERF_EVAL_TEST_NETWORK_OWNER"),
        client_id=os.environ.get("AIPERF_EVAL_TEST_CLIENT_ID"),
        api_host_port=int(os.environ.get("AIPERF_EVAL_TEST_API_PORT", "58111")),
        registry_host_port=int(
            os.environ.get("AIPERF_EVAL_TEST_REGISTRY_PORT", "58112")
        ),
    )
    try:
        await venue.setup()
        yield venue
    finally:
        await venue.close()


@pytest.mark.parametrize(
    "options",
    [
        {"network_id": ""},
        {"network_id": "a" * 64},
        {"network_owner": "unit-owner", "client_id": "b" * 64},
        {
            "network_id": "a" * 64,
            "network_owner": "unit-owner",
            "client_id": "b" * 64,
            "api_relay": "approved.invalid:1234",
            "registry_relay": "approved.invalid:1235",
        },
        {
            "network_id": "a" * 64,
            "network_owner": "unit-owner",
            "client_id": "b" * 64,
            "api_relay": "",
        },
        {
            "network_id": "network-name",
            "network_owner": "unit-owner",
            "client_id": "b" * 64,
        },
    ],
)
async def test_internal_client_selection_rejects_ambiguous_authority(tmp_path, options):
    # Pure controls: invalid authority fails before executable lookup or effects.
    with pytest.raises(AssertionError, match="internal client"):
        EvalKind(tmp_path, "unused-unit-image", **options)


@pytest.mark.parametrize("network", [None, "unit-owned-bridge"])
async def test_kind_network_selection_is_scoped_to_create_argv(
    tmp_path, monkeypatch, network
):
    monkeypatch.setenv("KIND_EXPERIMENTAL_DOCKER_NETWORK", "foreign-ambient-network")
    backend = EvalKindBackend(
        ClusterConfig(name="unit-cluster", node_image="unit-node@sha256:unused"),
        tmp_path / "kind.yaml",
        network,
    )
    command = backend._base_create_cmd()
    assert command[:3] == ["env", "-u", "KIND_EXPERIMENTAL_DOCKER_NETWORK"]
    offset = 3
    if network:
        assert command[offset] == f"KIND_EXPERIMENTAL_DOCKER_NETWORK={network}"
        offset += 1
    assert command[offset : offset + 3] == ["kind", "create", "cluster"]
    assert os.environ["KIND_EXPERIMENTAL_DOCKER_NETWORK"] == "foreign-ambient-network"


@pytest.mark.parametrize(
    "changed", [None, "network", "owner", "client", "membership", "hostname"]
)
async def test_internal_network_identity_controls(changed):
    venue = object.__new__(EvalKind)
    venue.network_id, venue.client_id = "a" * 64, "b" * 64
    venue.network_owner, venue.network_name = "unit-owner", "unit-owned-bridge"
    network = {
        "Id": venue.network_id,
        "Name": venue.network_name,
        "Driver": "bridge",
        "Labels": {"aiperf-test-owner": venue.network_owner},
        "Containers": {venue.client_id: {}},
    }
    client = {
        "Id": venue.client_id,
        "State": {"Running": True},
        "Config": {
            "Hostname": os.uname().nodename,
            "Labels": {"aiperf-test-owner": venue.network_owner},
        },
        "NetworkSettings": {
            "Networks": {venue.network_name: {"NetworkID": venue.network_id}}
        },
    }
    if changed == "network":
        network["Id"] = "c" * 64
    elif changed == "owner":
        network["Labels"]["aiperf-test-owner"] = "foreign-owner"
    elif changed == "client":
        client["Id"] = "c" * 64
    elif changed == "membership":
        client["NetworkSettings"]["Networks"][venue.network_name]["NetworkID"] = (
            "c" * 64
        )
    elif changed == "hostname":
        client["Config"]["Hostname"] = "foreign-runner"
    if changed:
        with pytest.raises(AssertionError, match="internal client"):
            venue.check_internal_network(network, client)
    else:
        venue.check_internal_network(network, client)


@pytest.mark.parametrize(
    "changed", [None, "endpoint", "ca", "credentials", "insecure", "sni", "proxy"]
)
async def test_internal_kubeconfig_retains_actual_kind_tls_identity(changed):
    venue = object.__new__(EvalKind)
    venue.context = "kind-unit"
    external = {
        "current-context": venue.context,
        "contexts": [
            {
                "name": venue.context,
                "context": {"cluster": venue.context, "user": venue.context},
            }
        ],
        "users": [
            {
                "name": venue.context,
                "user": {
                    "client-certificate-data": "unit-cert",
                    "client-key-data": "unit-key",
                },
            }
        ],
        "clusters": [
            {
                "name": venue.context,
                "cluster": {
                    "server": "https://127.0.0.1:58111",
                    "certificate-authority-data": "unit-ca",
                },
            }
        ],
    }
    internal = deepcopy(external)
    connection = internal["clusters"][0]["cluster"]
    connection["server"] = "https://unit-control-plane:6443"
    if changed == "endpoint":
        connection["server"] = "https://invented-authority:6443"
    elif changed == "ca":
        connection["certificate-authority-data"] = "different-ca"
    elif changed == "credentials":
        internal["users"][0]["user"]["client-certificate-data"] = "different-cert"
    elif changed == "insecure":
        connection["insecure-skip-tls-verify"] = True
    elif changed == "sni":
        connection["tls-server-name"] = "invented-authority"
    elif changed == "proxy":
        connection["proxy-url"] = "http://invented-proxy:1234"
    node = {"Config": {"Hostname": "unit-control-plane"}}
    if changed:
        with pytest.raises(AssertionError):
            venue.check_internal_kubeconfig(external, internal, node)
    else:
        venue.check_internal_kubeconfig(external, internal, node)
        assert (
            internal["clusters"][0]["cluster"]["server"]
            == "https://unit-control-plane:6443"
        )


@pytest.mark.parametrize("replacement", [False, True])
async def test_internal_network_name_must_resolve_to_exact_id(monkeypatch, replacement):
    venue = object.__new__(EvalKind)
    venue.network_id, venue.client_id = "a" * 64, "b" * 64
    calls = []

    async def inspect(*args):
        calls.append(args)
        if args == ("docker", "network", "inspect", venue.network_id):
            return encoded([{"Id": venue.network_id, "Name": "unit-owned-bridge"}])
        if args == ("docker", "inspect", venue.client_id):
            return encoded([{"Id": venue.client_id}])
        assert args == ("docker", "network", "inspect", "unit-owned-bridge")
        return encoded([{"Id": "c" * 64 if replacement else venue.network_id}])

    monkeypatch.setattr(venue, "run", inspect)
    monkeypatch.setattr(venue, "check_internal_network", lambda network, client: None)
    if replacement:
        with pytest.raises(AssertionError, match="name resolves to another ID"):
            await venue.inspect_internal_network()
    else:
        assert (await venue.inspect_internal_network())["Id"] == venue.network_id
    assert len(calls) == 3  # All commands are mocked inspect-only operations.


async def test_internal_kubeconfig_export_does_not_log_private_stdout(
    tmp_path, monkeypatch
):
    venue = object.__new__(EvalKind)
    venue.root, venue.kubeconfig = tmp_path, tmp_path / "kubeconfig"
    venue.sequence, venue.api_hostname = 0, None

    class Process:
        returncode = 0

        async def communicate(self, input):
            return b"unit-private-kubeconfig", b""

    async def spawn(*args, **kwargs):
        assert args == ("unit-no-process",)
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert (
        await venue.run("unit-no-process", sensitive_stdout=True)
        == b"unit-private-kubeconfig"
    )
    assert (tmp_path / "command-001.stdout").read_bytes() == (
        b"[redacted private kubeconfig]\n"
    )
    assert all(
        b"unit-private-kubeconfig" not in path.read_bytes()
        for path in tmp_path.iterdir()
    )


async def locked_inputs(venue: EvalKind, command: str) -> dict:
    await venue.create(
        venue.control,
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "model-script", "namespace": venue.control},
            "data": {"model.py": (FIXTURE / "model.py").read_text()},
        },
    )
    await venue.create(
        venue.control,
        {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": "model", "namespace": venue.control},
            "spec": {
                "automountServiceAccountToken": False,
                "restartPolicy": "Never",
                "securityContext": {
                    "runAsUser": 1000,
                    "runAsGroup": 1000,
                    "fsGroup": 1000,
                },
                "containers": [
                    {
                        "name": "model",
                        "image": venue.image_reference(venue.controller_image),
                        "command": ["python", "-I", "/fixture/model.py"],
                        "env": [{"name": "FIXTURE_COMMAND", "value": command}],
                        "ports": [{"containerPort": 8000}],
                        "readinessProbe": {
                            "httpGet": {"path": "/health", "port": 8000}
                        },
                        "volumeMounts": [
                            {
                                "name": "script",
                                "mountPath": "/fixture",
                                "readOnly": True,
                            },
                            {"name": "captures", "mountPath": "/captures"},
                        ],
                    }
                ],
                "volumes": [
                    {"name": "script", "configMap": {"name": "model-script"}},
                    {"name": "captures", "emptyDir": {}},
                ],
            },
        },
    )
    # Selector intentionally names only this test Pod, not the controller/task.
    await venue.kube(venue.control, "label", "pod/model", "eval-fixture=model")
    await venue.create(
        venue.control,
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "model", "namespace": venue.control},
            "spec": {
                "selector": {"eval-fixture": "model"},
                "ports": [{"port": 8000, "targetPort": 8000}],
            },
        },
    )
    await venue.kube(
        venue.control, "wait", "pod/model", "--for=condition=Ready", "--timeout=120s"
    )
    repository = venue.task.parents[1]
    for args in (
        ["init", "--quiet", "--object-format=sha1"],
        ["add", "tasks"],
        [
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "synthetic Harbor source",
        ],
    ):
        await venue.run("git", "-C", str(repository), *args)
    revision = (
        (await venue.run("git", "-C", str(repository), "rev-parse", "HEAD"))
        .decode()
        .strip()
    )
    registry = venue.root / "registry-repository"
    registry.mkdir()
    write_json(
        registry / "registry.json",
        [
            {
                "name": "controller-fixture",
                "version": "1.0",
                "description": "Synthetic, not corpus evidence",
                "tasks": [
                    {
                        "name": TASK_ID,
                        "git_url": TASK_URL,
                        "git_commit_id": revision,
                        "path": f"tasks/{TASK_ID}",
                    }
                ],
            }
        ],
    )
    for args in (
        ["init", "--quiet", "--object-format=sha1"],
        ["add", "registry.json"],
        [
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "synthetic registry",
        ],
    ):
        await venue.run("git", "-C", str(registry), *args)
    registry_revision = (
        (await venue.run("git", "-C", str(registry), "rev-parse", "HEAD"))
        .decode()
        .strip()
    )
    lock = venue.root / "lock.json"
    await venue.cli(
        "eval",
        "dataset",
        "lock",
        "-o",
        str(lock),
        "--repository",
        f"{TASK_URL}={repository}",
        "--max-source-bytes",
        "1048576",
        "--max-source-entries",
        "100",
        "--harbor-dataset",
        "controller-fixture@1.0",
        "--registry-repository",
        str(registry),
        "--registry-url",
        "https://example.invalid/controller-registry.git",
        "--registry-revision",
        registry_revision,
    )
    (member,) = json.loads(lock.read_bytes())["members"]
    prepared = write_json(
        venue.root / "prepared-images.json",
        {
            "schema": "aiperf.eval.prepared-registry-images/1",
            "entries": [
                {
                    "task": TASK_ID,
                    "source_digest": member["source_digest"],
                    "normalized_package_digest": member["normalized_package_digest"],
                    "image": venue.task_image,
                    "manifest_json": venue.task_manifest,
                    "config_json": venue.task_config,
                }
            ],
        },
    )
    config = write_json(
        venue.root / "eval.json",
        {
            "schema": "aiperf.eval/2",
            "dataset": {
                "kind": "harbor",
                "lock": str(lock),
                "repositories": {TASK_URL: str(repository)},
                "tasks": [TASK_ID],
                "max_source_bytes": 1048576,
                "max_source_entries": 100,
            },
            "endpoint_profiles": {
                "m": {
                    "urls": [f"http://model.{venue.control}.svc:8000/v1"],
                    "model": "fixture-model",
                    "streaming": True,
                }
            },
            "agent": {
                "kind": "native",
                "preset": "aiperf-shell-v1",
                "limits": {
                    "model_calls": 3,
                    "wall_time_seconds": 240.0,
                    "command_timeout_seconds": 10.0,
                },
                "sampling": {"temperature": 0.0, "max_output_tokens": 256},
            },
            "sandbox": {
                "backend": "kubernetes",
                "verify": "in_place",
                "kubernetes": {
                    "context": venue.context,
                    "namespace": venue.workload,
                    "helper": venue.helper,
                    "prepared_images": str(prepared),
                },
            },
            "run": {
                "seed": 17,
                "retry": {"max_trials": 1},
                "concurrency": {"trials": 1},
            },
        },
    )
    original = config.read_bytes()
    published = json.loads(
        await venue.cli(
            "kube",
            "eval",
            "inputs",
            "publish",
            "--config",
            str(config),
            "--lock",
            str(lock),
            "--prepared-images",
            str(prepared),
            "--repository",
            f"{venue.registry}/{venue.name}/inputs",
            "--registry-ca",
            str(venue.ca),
        )
    )
    assert published["published"] is True
    assert published["policySha256"] == sha256(original)
    assert published["preparedImagesSha256"] == sha256(prepared.read_bytes())
    assert config.read_bytes() == original
    write_json(venue.root / "published-input.json", published)
    return published


async def wait_terminal(venue: EvalKind, name: str, uid: str) -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status = json.loads(
            await venue.cli(
                "kube", "eval", "status", name, "--uid", uid, *venue.selection()
            )
        )
        if status["resultsSealed"] and status["resourcesReleased"]:
            return status
        assert status["phase"] not in {
            "Rejected",
            "ResumeRequired",
            "CleanupUncertain",
        }, status
        await asyncio.sleep(1)
    pytest.fail("real controller did not seal both independent receipts in 300s")


async def inspect_protected(venue: EvalKind, uid: str) -> dict:
    # Observe actual persisted bytes after the controller exits, not API status
    # masquerading as storage proof. This test-only Pod cannot alter the PVC.
    reader = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "proof-reader", "namespace": venue.control},
        "spec": {
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "reader",
                    "image": venue.image_reference(venue.controller_image),
                    "command": ["python", "-I", "-c", "import time; time.sleep(300)"],
                    "volumeMounts": [
                        {"name": "state", "mountPath": "/state", "readOnly": True}
                    ],
                }
            ],
            "volumes": [
                {
                    "name": "state",
                    "persistentVolumeClaim": {"claimName": "state", "readOnly": True},
                }
            ],
        },
    }
    await venue.create(venue.control, reader)
    await venue.kube(
        venue.control,
        "wait",
        "pod/proof-reader",
        "--for=condition=Ready",
        "--timeout=120s",
    )
    # contract_digest(String) hashes the JSON encoding, including quotes.
    epoch = f"/state/ae-{sha256(encoded(uid))[:32]}/epoch-1/run"
    script = """import json, pathlib, hashlib, sys
root = pathlib.Path(sys.argv[1])
files = {}
for name in ['detached/result-seal.json', 'detached/release-seal.json',
             'results.jsonl', 'trials/m/ordinary-live/rep-0/trial-0/trial.json',
             'trials/m/ordinary-live/rep-0/trial-0/verification-input/artifacts/descriptor.json',
             'trials/m/ordinary-live/rep-0/trial-0/verification-input/artifacts/payloads.bin',
             'trials/m/ordinary-live/rep-0/trial-0/verification-input/artifacts/names.bin',
             'trials/m/ordinary-live/rep-0/trial-0/verify-0/verification.json',
             'trials/m/ordinary-live/rep-0/trial-0/verify-0/stdout.txt',
             'trials/m/ordinary-live/rep-0/trial-0/verify-0/stderr.txt']:
    data = (root / name).read_bytes()
    files[name] = {'hex': data.hex(), 'sha256': hashlib.sha256(data).hexdigest()}
    if not name.endswith('.bin'):
        files[name]['text'] = data.decode()
print(json.dumps(files))
"""
    return json.loads(
        await venue.kube(
            venue.control,
            "exec",
            "proof-reader",
            "--",
            "python",
            "-I",
            "-c",
            script,
            epoch,
        )
    )


@pytest.mark.parametrize(
    ("content", "reward"),
    [("written-by-tool", 1.0), ("incorrect-by-tool", 0.0)],
    ids=["verifier-one", "verifier-zero"],
)
async def test_native_controller_harbor_reward_and_receipt_bound_download(
    eval_kind: EvalKind, content: str, reward: float
):
    venue = eval_kind
    command = f"printf %s {content} > result.txt; printf ordinary-tool-done"
    published = await locked_inputs(venue, command)
    deployment = {
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfEval",
        "metadata": {"name": "journey", "namespace": venue.control},
        "spec": {
            "input": published["input"],
            "runtime": {
                "slot": {
                    "namespace": venue.control,
                    "object": {"name": "slot", "uid": venue.slot_cm["metadata"]["uid"]},
                    "sha256": venue.slot_sha,
                },
                "preparedImagesSha256": published["preparedImagesSha256"],
                "helper": venue.helper,
            },
            "storage": {"pvc": venue.slot["pvc"]},
            "execution": {
                "topology": "controller_only",
                "controllerResources": {"cpuMillis": 1000, "memoryBytes": 2 << 30},
                "taskCapacity": venue.capacity,
                "policySha256": published["policySha256"],
            },
            "credentials": [],
            "registryAccess": venue.access,
            "cancel": False,
            "resumeEpoch": 0,
        },
    }
    path = write_json(venue.root / "deployment.json", deployment)
    submitted = json.loads(
        await venue.cli(
            "kube", "eval", "submit", *venue.selection(), "--file", str(path)
        )
    )
    uid = submitted["uid"]
    status = await wait_terminal(venue, "journey", uid)
    assert status["noExecutionReceipt"] is None
    result, release = status["resultReceipt"], status["releaseReceipt"]
    assert result["disposition"] == "completed"
    assert result["coverage"] == {
        "requested": 1,
        "inflight": 0,
        "terminal": 1,
        "scored": 1,
        "excluded": 0,
        "noTerminal": 0,
    }
    assert release["pendingCreates"] == release["unresolvedResources"] == 0
    assert release["releasedResources"] >= 1, (
        "zero-resource cleanup is not a live-task journey"
    )
    assert result["binding"] == release["binding"]
    assert result["binding"]["evalUid"] == uid
    assert result["binding"]["specSha256"] == submitted["specSha256"]
    writer = result["binding"]["sealingWriter"]
    pods = (await venue.get(venue.control, "pods"))["items"]
    controllers = [p for p in pods if p["metadata"]["uid"] == writer["podUid"]]
    (controller,) = controllers
    assert controller["spec"]["containers"][0]["command"] == [
        "aiperf",
        "--kube-eval-controller",
    ]
    assert not controller["spec"].get("shareProcessNamespace", False)
    assert controller["spec"]["restartPolicy"] == "Never"
    assert controller["spec"]["containers"][0]["image"] == venue.image_reference(
        venue.controller_image
    )
    await venue.kube(
        venue.control,
        "wait",
        f"pod/{controller['metadata']['name']}",
        "--for=jsonpath={.status.phase}=Succeeded",
        "--timeout=60s",
    )
    assert not (await venue.get(venue.workload, "pods"))["items"], (
        "release must leave no owned task Pods"
    )
    raw_cr = await venue.get(venue.control, "aiperfevals", "journey")
    references = [raw_cr["status"][key] for key in ("resultReceipt", "releaseReceipt")]
    assert references[0]["uid"] != references[1]["uid"]
    for reference, receipt in zip(references, [result, release], strict=True):
        stored = await venue.get(venue.control, "configmap", reference["name"])
        assert stored["metadata"]["uid"] == reference["uid"]
        assert stored["immutable"] is True
        assert json.loads(stored["data"]["receipt.json"]) == receipt
    bodies = [
        json.loads(line)
        for line in (
            await venue.kube(
                venue.control,
                "exec",
                "model",
                "--",
                "python",
                "-I",
                "-c",
                "from pathlib import Path; print(Path('/captures/requests.jsonl').read_text(), end='')",
            )
        ).splitlines()
    ]
    assert len(bodies) == 3, (
        "one actual bash call and the double-confirmed explicit submit; "
        "no silent no-model success"
    )
    assert all(
        body["model"] == "fixture-model" and body["stream"] is True for body in bodies
    )
    first, second, third = [body["messages"] for body in bodies]
    assert second[: len(first)] == first
    assert third[: len(second)] == second
    (reply,) = [message for message in second if message["role"] == "tool"]
    assert (
        reply["tool_call_id"] == "call_fixture_bash"
        and "ordinary-tool-done" in reply["content"]
    )
    # The shell preset's double-confirm: the first submit is answered with the
    # confirmation request, and the confirming submit rides a fresh tool-call
    # id (a reused id is the model's format error, never a settling submit).
    replies = [message for message in third if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in replies] == [
        "call_fixture_bash",
        "call_fixture_submit",
    ]
    assert "Are you sure" in replies[1]["content"]
    protected = await inspect_protected(venue, uid)
    write_json(venue.root / "protected-proof.json", protected)
    (row,) = [
        json.loads(line) for line in protected["results.jsonl"]["text"].splitlines()
    ]
    assert row["reward"] == reward and row["status"] == "finished"
    trial_root = "trials/m/ordinary-live/rep-0/trial-0/"
    trial = json.loads(protected[f"{trial_root}trial.json"]["text"])
    assert trial["verification_authority"] == "live_environment"
    assert trial.get("patch") is None
    captured = {}
    for key, leaf in [
        ("descriptor", "descriptor.json"),
        ("payloads", "payloads.bin"),
        ("names", "names.bin"),
    ]:
        data = bytes.fromhex(
            protected[f"{trial_root}verification-input/artifacts/{leaf}"]["hex"]
        )
        seal = trial["artifacts"][key]
        assert len(data) == seal["length"]
        assert sha256(data) == bytes(seal["sha256"]).hex()
        captured[key] = data
    descriptor = json.loads(captured["descriptor"])
    assert descriptor["version"] == trial["artifacts"]["version"] == 1
    (entry,) = [
        entry
        for entry in descriptor["artifacts"]
        if entry["declaration"]["source"] == "/testbed/result.txt"
    ]
    assert entry["outcome"] == "collected"
    capture = entry["capture"]
    assert capture["is_directory"] is False
    (member,) = capture["members"]
    assert member["kind"] == "file"
    assert member.get("link_target") is None
    assert member.get("hardlink_target") is None
    start, length = capture["payloads"]["offset"], capture["payloads"]["length"]
    assert 0 <= start <= len(captured["payloads"])
    assert 0 <= length <= len(captured["payloads"]) - start
    payload = captured["payloads"][start : start + length]
    start, length = member["offset"], member["length"]
    assert 0 <= start <= len(payload) and 0 <= length <= len(payload) - start
    actual = payload[start : start + length]
    assert actual == content.encode()
    assert sha256(actual) == bytes(member["sha256"]).hex()
    verify_root = "trials/m/ordinary-live/rep-0/trial-0/verify-0/"
    assert (
        json.loads(protected[f"{verify_root}verification.json"]["text"])["reward"]
        == reward
    )
    assert (
        protected[f"{verify_root}stdout.txt"]["text"]
        == f"verifier graded reward={int(reward)}\n"
    )
    assert (
        protected[f"{verify_root}stderr.txt"]["text"]
        == "verifier diagnostic on stderr\n"
    )
    assert protected["detached/result-seal.json"]["sha256"] == result["sealSha256"]
    release_seal = json.loads(protected["detached/release-seal.json"]["text"])
    assert release_seal["schema"] == "aiperf.eval.release-seal/1"
    assert (
        protected["detached/release-seal.json"]["sha256"]
        == release["releaseManifestSha256"]
    )
    assert release_seal["resultSha256"] == result["sealSha256"]
    assert release_seal["custody"]["journal"]["sha256"] == release["custodySha256"]
    output = venue.root / "download"
    downloaded = json.loads(
        await venue.cli(
            "kube",
            "eval",
            "results",
            "journey",
            "--uid",
            uid,
            *venue.selection(),
            "--output",
            str(output),
            "--results-service",
            "eval-operator",
            "--results-service-namespace",
            venue.operator,
        )
    )
    assert (
        downloaded["verified"] is True
        and downloaded["manifestSha256"] == result["report"]["manifest_sha256"]
    )
    manifest_bytes = (output / "manifest.json").read_bytes()
    assert sha256(manifest_bytes) == downloaded["manifestSha256"]
    manifest = json.loads(manifest_bytes)
    assert manifest["projection"]["journal_prefixes"] == result["journalPrefixes"]
    assert {p.name for p in output.iterdir()} == {
        "report.json",
        "report.md",
        "manifest.json",
        "result-receipt.json",
    }
    for name, identity in manifest["projection"]["members"].items():
        data = (output / name).read_bytes()
        assert sha256(data) == identity["sha256"] and len(data) == identity["bytes"]
    report = json.loads((output / "report.json").read_bytes())
    assert len(report["rows"]) == 1 and report["rows"][0]["selected_score"] == reward
    assert json.loads((output / "result-receipt.json").read_bytes()) == result
    # Wrong-incarnation download is a real negative CLI control and creates no output.
    wrong = venue.root / "wrong-uid"
    await venue.cli(
        "kube",
        "eval",
        "results",
        "journey",
        "--uid",
        "not-the-live-uid",
        *venue.selection(),
        "--output",
        str(wrong),
        "--results-service",
        "eval-operator",
        "--results-service-namespace",
        venue.operator,
        check=False,
    )
    assert venue.last_returncode != 0
    assert b"eval CR UID differs; refusing replacement incarnation" in venue.last_stderr
    assert not wrong.exists()
