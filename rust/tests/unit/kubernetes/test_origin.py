# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ownership and lifecycle contracts for the isolated origin fixture."""

import asyncio
import json
import os
import runpy
import shlex
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from email.message import Message
from http.client import HTTPConnection, HTTPResponse
from http.server import ThreadingHTTPServer
from pathlib import Path
from socket import SHUT_WR, create_connection
from subprocess import CompletedProcess
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import orjson
import pytest
import yaml

from tests.kubernetes import conftest as k8s_conftest
from tests.kubernetes.conftest import K8sTestSettings
from tests.kubernetes.helpers.cluster import ClusterRuntime
from tests.kubernetes.helpers.origin import OriginDeployer
from tools.repo_layout import REPO_ROOT

REMOTE_DATASET_CASE_NAMES = (
    "test_operator_workers_use_controller_materialized_dataset",
    "test_direct_no_operator_uses_controller_materialized_dataset",
    "test_two_coordinate_sweep_applies_host_dataset_pins",
    "test_secret_backed_dataset_adoption_retry_and_redaction",
    "test_dataset_failure_is_terminal_and_redacted[401]",
    "test_dataset_failure_is_terminal_and_redacted[403]",
    "test_fixed_schedule_timing_free_failure",
)
IMMUTABILITY_CASE_NAMES = (
    "test_dataset_pins_are_immutable_after_creation",
    "test_create_time_fields_are_immutable_but_live_controls_reconcile",
)
REMOTE_DATASET_JUNIT = (
    '<testsuite tests="9">'
    + "".join(
        f'<testcase classname="tests.kubernetes.test_remote_datasets" name="{name}"></testcase>'
        for name in REMOTE_DATASET_CASE_NAMES
    )
    + "".join(
        f'<testcase classname="tests.kubernetes.test_spec_immutability" name="{name}"></testcase>'
        for name in IMMUTABILITY_CASE_NAMES
    )
    + "</testsuite>"
)


@pytest.fixture
def remote_dataset_origin() -> Iterator[tuple[str, int]]:
    """Loopback-only probes; importing the fixture must not bind its main port."""
    root = Path(__file__).resolve().parents[3]
    fixture = root / "tests/kubernetes/fixtures/remote_datasets/origin.py"
    handler = runpy.run_path(str(fixture))["Handler"]
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def _probe_origin_chat(
    address: tuple[str, int], key: str | None, payload: bytes | None = None
) -> tuple[int, str, bytes]:
    if payload is None:
        payload = orjson.dumps(
            {
                "model": "mock",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "prompt-do-not-log"}],
            }
        )
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    with closing(HTTPConnection(*address, timeout=5)) as connection:
        connection.request("POST", "/v1/chat/completions", payload, headers)
        response = connection.getresponse()
        return (
            response.status,
            response.getheader("Content-Type", ""),
            response.read(8193),
        )


@pytest.mark.parametrize(
    "key",
    [None, "wrong-endpoint-credential", "<redacted>", "named-dataset-credential"],
    ids=["missing", "wrong", "unrestored", "dataset-is-not-endpoint-auth"],
)
def test_remote_dataset_origin_rejects_missing_or_wrong_inference_key(
    remote_dataset_origin: tuple[str, int],
    capsys: pytest.CaptureFixture[str],
    key: str | None,
) -> None:
    status, content_type, body = _probe_origin_chat(remote_dataset_origin, key)

    assert status == 401
    assert content_type == "application/json"
    assert body == b'{"error":"authentication required"}\n'
    captured = capsys.readouterr()
    assert captured.err == ""
    assert orjson.loads(captured.out) == {
        "method": "POST",
        "route": "/v1/chat/completions",
        "status": 401,
        "client": "127.0.0.1",
    }


def test_remote_dataset_origin_denies_before_draining_body(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = Path(__file__).resolve().parents[3]
    handler = runpy.run_path(
        str(root / "tests/kubernetes/fixtures/remote_datasets/origin.py")
    )["Handler"]
    finished = Event()
    unread = []

    class ObservedHandler(handler):
        def finish(self) -> None:
            try:
                self.connection.settimeout(5)
                unread.append(self.rfile.read(1))
            finally:
                super().finish()
                finished.set()

    payload = b"unauthorized-prompt-do-not-log"
    with ThreadingHTTPServer(("127.0.0.1", 0), ObservedHandler) as server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with create_connection(server.server_address, timeout=5) as connection:
                connection.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                )
                # Withhold the entire body until the complete denial arrives.
                with HTTPResponse(connection) as response:
                    response.begin()
                    assert response.status == 401
                    assert response.getheader("Content-Type") == "application/json"
                    assert response.read() == b'{"error":"authentication required"}\n'
                connection.sendall(payload)
                connection.shutdown(SHUT_WR)
                assert finished.wait(5)
                assert unread == [b""]
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    captured = capsys.readouterr()
    assert captured.err == ""
    assert orjson.loads(captured.out) == {
        "method": "POST",
        "route": "/v1/chat/completions",
        "status": 401,
        "client": "127.0.0.1",
    }


def _rejected_chat_handler(lengths: list[str], transfer_encoding: str | None = None):
    root = Path(__file__).resolve().parents[3]
    handler_class = runpy.run_path(
        str(root / "tests/kubernetes/fixtures/remote_datasets/origin.py")
    )["Handler"]
    handler = object.__new__(handler_class)
    handler.headers = Message()
    for length in lengths:
        handler.headers["Content-Length"] = length
    if transfer_encoding is not None:
        handler.headers["Transfer-Encoding"] = transfer_encoding
    handler.connection = Mock()
    handler.rfile = Mock()
    handler._send = Mock()
    return handler


@pytest.mark.parametrize(
    "lengths, transfer_encoding",
    [
        ([], None),
        (["1", "1"], None),
        (["１"], None),
        (["-1"], None),
        (["bad"], None),
        (["00000000001"], None),
        (["65537"], None),
        (["1"], "chunked"),
    ],
)
def test_remote_dataset_origin_drain_rejects_ambiguous_or_unbounded_framing(
    lengths: list[str],
    transfer_encoding: str | None,
) -> None:
    handler = _rejected_chat_handler(lengths, transfer_encoding)
    handler._discard_rejected_chat_body()
    handler.rfile.read1.assert_not_called()
    handler.connection.settimeout.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionResetError()])
def test_remote_dataset_origin_drain_ignores_disconnect_after_denial(error: OSError):
    handler = _rejected_chat_handler(["1"])
    handler.rfile.read1.side_effect = error
    handler._discard_rejected_chat_body()
    handler.rfile.read1.assert_called_once_with(1)
    handler._send.assert_not_called()


def test_remote_dataset_origin_drain_uses_total_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    handler = _rejected_chat_handler(["65536"])
    monotonic = Mock(side_effect=[0, 1, 5])
    monkeypatch.setitem(
        handler._discard_rejected_chat_body.__globals__, "monotonic", monotonic
    )
    handler.rfile.read1.return_value = b"a"
    handler._discard_rejected_chat_body()
    handler.connection.settimeout.assert_called_once_with(4)
    handler.rfile.read1.assert_called_once_with(8192)
    handler._send.assert_not_called()


@pytest.mark.parametrize("chunks", [[b"ab", b"c"], [b""]])
def test_remote_dataset_origin_drain_stops_at_declared_length_or_eof(
    chunks: list[bytes],
):
    handler = _rejected_chat_handler(["3"])
    handler.rfile.read1.side_effect = chunks
    handler._discard_rejected_chat_body()
    assert [call.args[0] for call in handler.rfile.read1.call_args_list] == (
        [3, 1] if len(chunks) == 2 else [3]
    )
    handler._send.assert_not_called()


def test_remote_dataset_origin_streams_authenticated_chat_and_usage(
    remote_dataset_origin: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    status, content_type, body = _probe_origin_chat(
        remote_dataset_origin, "primary-endpoint-credential"
    )

    assert status == 200
    assert content_type == "text/event-stream"
    events = body.decode().split("\n\n")
    assert events[-2:] == ["data: [DONE]", ""]
    frames = [orjson.loads(event.removeprefix("data: ")) for event in events[:-2]]
    assert len(frames) == 5
    assert all(frame["object"] == "chat.completion.chunk" for frame in frames)
    assert all(frame["id"] == "remote-fixture-chat" for frame in frames)
    assert all(frame["model"] == "mock" and frame["created"] == 0 for frame in frames)
    assert frames[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert (
        "".join(frame["choices"][0]["delta"]["content"] for frame in frames[1:3])
        == "ok"
    )
    assert frames[3]["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    assert frames[4]["choices"] == []
    assert frames[4]["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }
    assert b"prompt-do-not-log" not in body
    assert b"primary-endpoint-credential" not in body
    captured = capsys.readouterr()
    assert captured.err == ""
    assert orjson.loads(captured.out) == {
        "method": "POST",
        "route": "/v1/chat/completions",
        "status": 200,
        "client": "127.0.0.1",
    }
    root = Path(__file__).resolve().parents[3]
    fixture = root / "tests/kubernetes/fixtures/remote_datasets/origin.py"
    assert "primary-endpoint-credential" not in fixture.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [(b"{", 400), (b"[]", 400)],
    ids=["malformed-json", "non-chat-json"],
)
def test_remote_dataset_origin_bounds_authenticated_chat_requests(
    remote_dataset_origin: tuple[str, int],
    capsys: pytest.CaptureFixture[str],
    payload: bytes,
    expected_status: int,
) -> None:
    status, _, body = _probe_origin_chat(
        remote_dataset_origin, "primary-endpoint-credential", payload
    )

    assert status == expected_status
    assert len(body) < 100
    captured = capsys.readouterr()
    assert captured.err == ""
    assert orjson.loads(captured.out) == {
        "method": "POST",
        "route": "/v1/chat/completions",
        "status": expected_status,
        "client": "127.0.0.1",
    }


def test_remote_dataset_origin_refuses_oversized_chat_before_reading_body(
    remote_dataset_origin: tuple[str, int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The 413 is decided from the declared length, before any body byte.

    The body is withheld until the complete refusal has been read. Sending the
    body would race the server's close: the server never reads an oversized
    body, and closing a socket with unread received data resets the
    connection, so on Windows a still-running send can fail with WinError
    10053 before the status is observed. With only the headers sent, the
    server closes a fully read socket gracefully on every platform. A server
    that tried to read the body would hit its 5 s read timeout and answer 408;
    the client waits longer than that, so such a failure surfaces as a status
    mismatch rather than a client timeout.
    """
    declared = 64 * 1024 + 1
    # Longer than the origin's 5 s body-read timeout (see the docstring).
    with create_connection(remote_dataset_origin, timeout=15) as connection:
        connection.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Authorization: Bearer primary-endpoint-credential\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {declared}\r\n\r\n".encode()
        )
        with HTTPResponse(connection) as response:
            response.begin()
            assert response.status == 413
            assert response.read() == b"request too large\n"
    captured = capsys.readouterr()
    assert captured.err == ""
    assert orjson.loads(captured.out) == {
        "method": "POST",
        "route": "/v1/chat/completions",
        "status": 413,
        "client": "127.0.0.1",
    }


def _stage_remote_dataset_manifest(root: Path, workdir: Path) -> None:
    """Mirror the workflow's repository-root cwd for the checked-in manifest."""
    relative = Path("tests/kubernetes/acceptance_remote_datasets.txt")
    staged = workdir / relative
    staged.parent.mkdir(parents=True)
    staged.write_text((root / relative).read_text(encoding="utf-8"), encoding="utf-8")


@pytest.mark.asyncio
async def test_origin_deploy_creates_resources_and_cleans_by_owner() -> None:
    kubectl = AsyncMock()
    created: list[dict] = []

    async def _run(*args: str, **_: object) -> CompletedProcess[str]:
        if args[0] == "create":
            created.append(yaml.safe_load(Path(args[2]).read_text(encoding="utf-8")))
        return CompletedProcess(args, 0, stdout="", stderr="")

    kubectl.run.side_effect = _run
    kubectl.wait_for_rollout.return_value = True
    origin = OriginDeployer(kubectl, "acceptance-test", "remote-datasets-origin")

    await origin.deploy({"origin.py": "print('ready')\n", "items.json": "[]\n"})
    await origin.cleanup()

    assert [document["kind"] for document in created] == [
        "ConfigMap",
        "Deployment",
        "Service",
    ]
    assert created[0]["data"] == {
        "items.json": "[]\n",
        "origin.py": "print('ready')\n",
    }
    pod_spec = created[1]["spec"]["template"]["spec"]
    assert pod_spec["automountServiceAccountToken"] is False
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod_spec["containers"][0]["image"] == "aiperf-k8s-origin:latest"
    assert origin.url == (
        "http://remote-datasets-origin.acceptance-test.svc.cluster.local:8000"
    )
    kubectl.apply.assert_not_called()
    deletes = [call for call in kubectl.run.await_args_list if call.args[0] == "delete"]
    assert len(deletes) == 3
    for call in deletes:
        assert "--selector" in call.args
        assert "acceptance-owner" in call.args[call.args.index("--selector") + 1]
        assert origin.name not in call.args


@pytest.mark.asyncio
async def test_origin_create_race_never_adopts_or_deletes_foreign_object() -> None:
    kubectl = AsyncMock()
    created_kinds: list[str] = []

    async def _run(*args: str, **_: object) -> CompletedProcess[str]:
        if args[0] != "create":
            return CompletedProcess(args, 0, stdout="", stderr="")
        document = yaml.safe_load(Path(args[2]).read_text(encoding="utf-8"))
        kind = document["kind"]
        created_kinds.append(kind)
        if kind == "Deployment":
            return CompletedProcess(
                args,
                1,
                stdout="",
                stderr='Error from server (AlreadyExists): deployments.apps "origin" already exists',
            )
        return CompletedProcess(args, 0, stdout="", stderr="")

    kubectl.run.side_effect = _run
    origin = OriginDeployer(kubectl, "acceptance-test", "origin")

    with pytest.raises(RuntimeError, match="AlreadyExists"):
        await origin.deploy({"origin.py": "print('ready')\n"})

    assert created_kinds == ["ConfigMap", "Deployment"]
    kubectl.apply.assert_not_called()
    kubectl.wait_for_rollout.assert_not_called()
    deletes = [call for call in kubectl.run.await_args_list if call.args[0] == "delete"]
    assert [call.args[1] for call in deletes] == [
        "service",
        "deployment",
        "configmap",
    ]
    for call in deletes:
        assert "--selector" in call.args
        assert "acceptance-owner" in call.args[call.args.index("--selector") + 1]
        assert origin.name not in call.args


@pytest.mark.asyncio
async def test_origin_rollout_failure_returns_owned_logs_and_cleans_up() -> None:
    kubectl = AsyncMock()
    kubectl.run.return_value = CompletedProcess([], 0, stdout="", stderr="")
    kubectl.wait_for_rollout.return_value = False
    kubectl.get_pods.return_value = [SimpleNamespace(name="origin-pod")]
    kubectl.get_logs.return_value = "fixture failed to bind"
    origin = OriginDeployer(kubectl, "acceptance-test", "origin")

    with pytest.raises(RuntimeError, match="fixture failed to bind"):
        await origin.deploy({"origin.py": "print('ready')\n"})

    selector = kubectl.get_pods.await_args.kwargs["label_selector"]
    assert "acceptance-owner" in selector
    kubectl.get_logs.assert_awaited_once_with(
        "origin-pod", container="origin", namespace="acceptance-test", tail=100
    )
    deletes = [call for call in kubectl.run.await_args_list if call.args[0] == "delete"]
    assert len(deletes) == 3
    assert all("--selector" in call.args for call in deletes)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["create", "readiness"])
async def test_origin_cancellation_cleans_up_and_propagates(cancel_at: str) -> None:
    kubectl = AsyncMock()

    async def _run(*args: str, **_: object) -> CompletedProcess[str]:
        if cancel_at == "create" and args[0] == "create":
            document = yaml.safe_load(Path(args[2]).read_text(encoding="utf-8"))
            if document["kind"] == "Deployment":
                raise asyncio.CancelledError
        return CompletedProcess(args, 0, stdout="", stderr="")

    kubectl.run.side_effect = _run
    if cancel_at == "readiness":
        kubectl.wait_for_rollout.side_effect = asyncio.CancelledError
    origin = OriginDeployer(kubectl, "acceptance-test", "origin")

    with pytest.raises(asyncio.CancelledError):
        await origin.deploy({"origin.py": "print('ready')\n"})

    deletes = [call for call in kubectl.run.await_args_list if call.args[0] == "delete"]
    assert len(deletes) == 3
    assert all("--selector" in call.args for call in deletes)


@pytest.mark.asyncio
async def test_origin_cleanup_failures_do_not_mask_create_failure() -> None:
    kubectl = AsyncMock()

    async def _run(*args: str, **_: object) -> CompletedProcess[str]:
        if args[0] == "create":
            document = yaml.safe_load(Path(args[2]).read_text(encoding="utf-8"))
            if document["kind"] == "Deployment":
                return CompletedProcess(args, 1, stdout="", stderr="AlreadyExists")
            return CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "delete":
            return CompletedProcess(
                args, 1, stdout="", stderr=f"delete-{args[1]}-failed"
            )
        raise AssertionError(args)

    kubectl.run.side_effect = _run
    origin = OriginDeployer(kubectl, "acceptance-test", "origin")

    with pytest.raises(RuntimeError, match="AlreadyExists") as caught:
        await origin.deploy({"origin.py": "print('ready')\n"})

    deletes = [call for call in kubectl.run.await_args_list if call.args[0] == "delete"]
    assert len(deletes) == 3
    notes = "\n".join(caught.value.__notes__)
    for resource in ("service", "deployment", "configmap"):
        assert f"delete-{resource}-failed" in notes


@pytest.mark.asyncio
async def test_capture_kind_node_image_before_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Process:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"kindest/node:v1.35.0@sha256:abc123\n", b""

    async def _exec(*args: str, **_: object) -> _Process:
        assert args == (
            "docker",
            "inspect",
            "kind-test-control-plane",
            "--format",
            "{{.Image}}",
        )
        return _Process()

    monkeypatch.setattr(k8s_conftest.asyncio, "create_subprocess_exec", _exec)
    cluster = SimpleNamespace(name="kind-test", runtime=ClusterRuntime.KIND)

    await k8s_conftest._capture_kind_node_image(cluster, str(tmp_path))

    assert (tmp_path / "node-image.txt").read_text(encoding="utf-8") == (
        "kindest/node:v1.35.0@sha256:abc123\n"
    )


@pytest.mark.asyncio
async def test_capture_kind_node_image_write_failure_is_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Process:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"sha256:abc123\n", b""

    async def _exec(*_: str, **__: object) -> _Process:
        return _Process()

    def _raise_write(*_: object, **__: object) -> None:
        raise OSError("diagnostics filesystem full")

    monkeypatch.setattr(k8s_conftest.asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(Path, "mkdir", _raise_write)
    cluster = SimpleNamespace(name="kind-test", runtime=ClusterRuntime.KIND)

    await k8s_conftest._capture_kind_node_image(cluster, str(tmp_path))

    assert not (tmp_path / "node-image.txt").exists()


@pytest.mark.asyncio
async def test_capture_kind_node_image_tolerates_exited_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Process:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            raise TimeoutError

        def kill(self) -> None:
            raise ProcessLookupError

        async def wait(self) -> int:
            return 0

    async def _exec(*_: str, **__: object) -> _Process:
        return _Process()

    monkeypatch.setattr(k8s_conftest.asyncio, "create_subprocess_exec", _exec)
    cluster = SimpleNamespace(name="kind-test", runtime=ClusterRuntime.KIND)

    await k8s_conftest._capture_kind_node_image(cluster, str(tmp_path))

    assert not (tmp_path / "node-image.txt").exists()


@pytest.mark.asyncio
async def test_default_images_exclude_origin_and_origin_fixture_loads_on_demand() -> (
    None
):
    manager = Mock()
    manager.images = {"aiperf": object(), "mock-server": object(), "origin": object()}
    manager.image_exists = AsyncMock(return_value=True)
    manager.build = AsyncMock()
    manager.get_image_name = Mock(side_effect=lambda key: f"{key}:latest")
    cluster = AsyncMock()
    cluster.runtime = ClusterRuntime.KIND
    cluster.image_loaded.return_value = False
    kubectl = AsyncMock()
    kubectl.run.return_value = CompletedProcess([], 0, stdout="", stderr="")
    settings = K8sTestSettings(skip_build=True, skip_load=True)

    await k8s_conftest.built_images.__wrapped__(manager, settings, cluster)
    assert [call.args[0] for call in manager.image_exists.await_args_list] == [
        "aiperf",
        "mock-server",
    ]
    manager.image_exists.reset_mock()
    await k8s_conftest.loaded_images.__wrapped__(cluster, manager, settings, kubectl)
    assert not any(
        call.args[0] == "origin:latest" for call in cluster.image_loaded.await_args_list
    )

    cluster.load_image.reset_mock()
    result = await k8s_conftest.origin_images.__wrapped__(
        cluster, manager, settings, kubectl
    )
    assert result is manager
    manager.build.assert_not_called()
    cluster.load_image.assert_awaited_once_with("origin:latest")


def test_workflow_uploads_only_sanitized_acceptance_receipts() -> None:
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    job = document["jobs"]["kubernetes-tests"]
    assert job["defaults"]["run"]["working-directory"] == "rust"
    assert job["env"]["K8S_TEST_DIAGNOSTICS_DIR"] == ("artifacts/k8s-raw-diagnostics")
    steps = {step.get("name"): step for step in job["steps"]}

    dispatch = document[True]["workflow_dispatch"]["inputs"]["pytest_args"]
    assert "-k test_remote_datasets" in dispatch["description"]
    test_step = steps["Run Kubernetes tests"]
    assert "shlex.split" in test_step["run"]
    assert "suite in resolved.parents" in test_step["run"]
    assert (
        'make kubernetes-tests-ci args="--k8s-skip-build ${PYTEST_ARGS}"'
        in (test_step["run"])
    )
    assert steps["Write early-failure acceptance receipt"]["if"] == (
        "always() && steps.install.outcome != 'success'"
    )
    assert steps["Sanitize fixture diagnostics"]["if"] == (
        "always() && steps.install.outcome == 'success'"
    )
    runtime = steps["Record acceptance runtime"]["run"]
    assert "artifacts/k8s-raw-diagnostics/node-image.txt" in runtime
    assert "docker inspect" not in runtime

    targeted = steps["Upload targeted acceptance evidence"]
    assert targeted["if"] == (
        "always() && (inputs.pytest_args != '' || inputs.acceptance_suite != '')"
    )
    summary = steps["Write job summary"]
    assert summary["env"]["ACCEPTANCE_SUITE"] == "${{ inputs.acceptance_suite }}"
    assert summary["run"].startswith(
        'PYTEST_ARGS="${EFFECTIVE_PYTEST_ARGS-${PYTEST_ARGS}}"\n'
    )
    assert 'echo "- Pytest args: \\`${PYTEST_ARGS}\\`"' in summary["run"]
    assert (
        'echo "- Command: \\`make kubernetes-tests-ci '
        'args=\\"--k8s-skip-build ${PYTEST_ARGS}\\"\\`"' in summary["run"]
    )
    assert (
        'if [[ -n "${PYTEST_ARGS}" || -n "${ACCEPTANCE_SUITE}" ]]; then'
        in (summary["run"])
    )
    assert targeted["with"] == {
        "name": "k8s-acceptance-${{ github.run_id }}-${{ github.run_attempt }}",
        "path": "rust/artifacts/k8s-acceptance/",
        "if-no-files-found": "error",
        "retention-days": 7,
    }

    assert targeted["with"]["path"] == "rust/artifacts/k8s-acceptance/"
    failure_paths = set(
        steps["Upload cluster diagnostics"]["with"]["path"].splitlines()
    )
    assert failure_paths == {"rust/k8s-ci-logs/", "rust/artifacts/k8s-acceptance/"}
    assert "rust/artifacts/k8s-raw-diagnostics/" not in failure_paths
    assert "rust/artifacts/k8s-raw-results/" not in failure_paths
    assert "rust/artifacts/" not in failure_paths

    failure_collection = steps["Collect sanitized cluster diagnostics on failure"][
        "run"
    ]
    assert "kubectl logs" not in failure_collection
    assert "-o yaml" not in failure_collection
    assert "kind export logs" not in failure_collection


@pytest.mark.parametrize("path_spelling", ["native", "posix"])
def test_targeted_path_guard_normalizes_every_positional_suite_path(
    path_spelling: str,
) -> None:
    root = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(step for step in steps if step.get("name") == "Run Kubernetes tests")
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

    def shell_path(path: Path) -> str:
        value = str(path) if path_spelling == "native" else path.as_posix()
        # pytest_args is a POSIX shell string even when this test runs on
        # Windows. Bare native backslashes are escapes, not path separators.
        quoted = shlex.quote(value)
        assert shlex.split(quoted) == [value]
        return quoted

    absolute = shell_path(root / "tests/kubernetes/test_remote_datasets.py")
    cases = [
        ("-k test_remote_datasets", True),
        ("-k tests", True),
        ("-k 'tests and test_remote_datasets'", True),
        ("-n 0 -k tests", True),
        ("--ignore tests -k test_remote_datasets", True),
        ("-k 'remote or checkpoints' --tb=short", True),
        ("--collect-only -k test_remote_datasets", False),
        ("--co -k test_remote_datasets", False),
        ("--collectonly -k test_remote_datasets", False),
        (".", False),
        ("tests", False),
        ("tests/kubernetes/..", False),
        (shell_path(root), False),
        ("tests/kubernetes", False),
        ("tests//kubernetes/test_remote_datasets.py", False),
        (absolute, False),
        (shell_path(root / "tests/kubernetes/path with spaces.py"), False),
        ("-k remote tests/kubernetes/test_remote_datasets.py::test_remote", False),
        ("'unterminated", False),
    ]
    for arguments, valid in cases:
        result = subprocess.run(
            [sys.executable, "-I", "-", arguments, ""],
            input=script,
            text=True,
            cwd=root,
            capture_output=True,
            check=False,
        )
        assert (result.returncode == 0) is valid, (arguments, result.stderr)


@pytest.mark.parametrize(
    ("arguments", "expected", "valid"),
    [
        ("", "-k 'test_remote_datasets or immutable'", True),
        ("-n 0", "-n 0 -k 'test_remote_datasets or immutable'", True),
        (
            "-k 'test_remote_datasets or immutable'",
            "-k 'test_remote_datasets or immutable'",
            True,
        ),
        (
            "-k'test_remote_datasets or immutable'",
            "'-ktest_remote_datasets or immutable'",
            True,
        ),
        ("-k test_remote_datasets", "", False),
        ("-ktest_remote_datasets", "", False),
        ("-k 'test_remote_datasets or dataset_pin'", "", False),
        ("-k tests", "", False),
        ("-k test_remote_datasets -k tests", "", False),
    ],
)
def test_remote_dataset_profile_derives_or_enforces_pytest_selection(
    arguments: str, expected: str, valid: bool
) -> None:
    root = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(step for step in steps if step.get("name") == "Run Kubernetes tests")
    assert run["env"]["ACCEPTANCE_SUITE"] == "${{ inputs.acceptance_suite }}"
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

    result = subprocess.run(
        [sys.executable, "-I", "-", arguments, "remote_datasets"],
        input=script,
        text=True,
        cwd=root,
        capture_output=True,
        check=False,
    )

    assert (result.returncode == 0) is valid, (arguments, result.stderr)
    if valid:
        assert result.stdout == f"{expected}\n"
    elif arguments:
        assert "requires exactly -k 'test_remote_datasets or immutable'" in (
            result.stderr
        )


@pytest.mark.parametrize(
    "junit", ['<testsuite tests="0"/>', '<testsuite tests="1" skipped="1"/>']
)
def test_sanitizer_rejects_no_executed_tests(tmp_path: Path, junit: str) -> None:
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step for step in steps if step.get("name") == "Sanitize fixture diagnostics"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    raw_results = tmp_path / "artifacts/k8s-raw-results"
    raw_results.mkdir(parents=True)
    (raw_results / "junit.xml").write_text(junit, encoding="utf-8")
    env = os.environ.copy()
    env["PYTEST_ARGS"] = "-k definitely_not_a_test"
    env["PYTEST_OUTCOME"] = "success"
    env["JOB_STATUS"] = "success"
    env["INSTALL_OUTCOME"] = "success"

    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "positive executed-test count" in result.stderr


def test_remote_dataset_receipt_accepts_exact_nine(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step for step in steps if step.get("name") == "Sanitize fixture diagnostics"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    raw_results = tmp_path / "artifacts/k8s-raw-results"
    raw_results.mkdir(parents=True)
    (raw_results / "junit.xml").write_text(REMOTE_DATASET_JUNIT, encoding="utf-8")
    _stage_remote_dataset_manifest(root, tmp_path)
    env = os.environ.copy()
    env["PYTEST_ARGS"] = ""
    env["ACCEPTANCE_SUITE"] = "remote_datasets"
    env["PYTEST_OUTCOME"] = "success"
    env["JOB_STATUS"] = "success"
    env["INSTALL_OUTCOME"] = "success"

    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads(
        (tmp_path / "artifacts/k8s-acceptance/acceptance-receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["acceptance_suite"] == "remote_datasets"
    assert receipt["selection"] == ""
    assert receipt["selected_count"] == 9
    assert receipt["executed_count"] == 9
    assert receipt["skipped_count"] == 0
    assert receipt["failure_count"] == 0
    assert receipt["error_count"] == 0


@pytest.mark.parametrize(
    ("junit", "message"),
    [
        (
            '<testsuite tests="8"></testsuite>',
            "exactly the test IDs in its checked-in manifest",
        ),
        (
            REMOTE_DATASET_JUNIT.replace(
                '<testcase classname="tests.kubernetes.test_spec_immutability" name="test_dataset_pins_are_immutable_after_creation"></testcase>',
                "",
            ),
            "exactly the test IDs in its checked-in manifest",
        ),
        (
            REMOTE_DATASET_JUNIT.replace(
                '<testcase classname="tests.kubernetes.test_spec_immutability" name="test_create_time_fields_are_immutable_but_live_controls_reconcile"></testcase>',
                "",
            ),
            "exactly the test IDs in its checked-in manifest",
        ),
        (
            REMOTE_DATASET_JUNIT.replace(
                '<testcase classname="tests.kubernetes.test_remote_datasets" name="test_fixed_schedule_timing_free_failure"></testcase>',
                '<testcase classname="tests.kubernetes.test_remote_datasets" name="test_fixed_schedule_timing_free_failure"><skipped/></testcase>',
            ),
            "requires 9 selected and executed, zero skipped",
        ),
        (
            REMOTE_DATASET_JUNIT.replace("</testcase>", "<failure/></testcase>", 1),
            "requires 9 selected and executed, zero skipped",
        ),
        (
            REMOTE_DATASET_JUNIT.replace("</testcase>", "<error/></testcase>", 1),
            "requires 9 selected and executed, zero skipped",
        ),
    ],
)
def test_remote_dataset_receipt_rejects_wrong_ids_or_outcomes(
    tmp_path: Path, junit: str, message: str
) -> None:
    root = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step for step in steps if step.get("name") == "Sanitize fixture diagnostics"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    raw_results = tmp_path / "artifacts/k8s-raw-results"
    raw_results.mkdir(parents=True)
    (raw_results / "junit.xml").write_text(junit, encoding="utf-8")
    _stage_remote_dataset_manifest(root, tmp_path)
    env = os.environ.copy()
    env["PYTEST_ARGS"] = "-k 'test_remote_datasets or immutable'"
    env["ACCEPTANCE_SUITE"] = "remote_datasets"
    env["PYTEST_OUTCOME"] = "success"
    env["JOB_STATUS"] = "success"
    env["INSTALL_OUTCOME"] = "success"

    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert message in result.stderr


def test_early_receipt_uses_job_and_install_outcomes(tmp_path: Path) -> None:
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step
        for step in steps
        if step.get("name") == "Write early-failure acceptance receipt"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    env = os.environ.copy()
    env.pop("PYTEST_OUTCOME", None)
    env["PYTEST_ARGS"] = "-k test_remote_datasets"
    env["JOB_STATUS"] = "failure"
    env["INSTALL_OUTCOME"] = "failure"

    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads(
        (tmp_path / "artifacts/k8s-acceptance/acceptance-receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["outcome"] == "failure"
    assert receipt["install_outcome"] == "failure"
    assert receipt["selected_count"] is None
    assert receipt["executed_count"] is None
    assert receipt["resources"] == []


def test_full_receipt_falls_back_to_job_status_without_pytest(tmp_path: Path) -> None:
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step for step in steps if step.get("name") == "Sanitize fixture diagnostics"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    env = os.environ.copy()
    env["PYTEST_ARGS"] = "-k test_remote_datasets"
    env["PYTEST_OUTCOME"] = ""
    env["JOB_STATUS"] = "failure"
    env["INSTALL_OUTCOME"] = "success"

    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    receipt = json.loads(
        (tmp_path / "artifacts/k8s-acceptance/acceptance-receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["outcome"] == "failure"
    assert receipt["install_outcome"] == "success"
    assert receipt["selected_count"] is None
    assert receipt["executed_count"] is None
    assert receipt["resources"] == []


@pytest.mark.parametrize("with_resources", [False, True])
def test_sanitizer_emits_green_receipt_and_flattens_lists(
    tmp_path: Path, *, with_resources: bool
) -> None:
    document = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/rust-kubernetes-tests.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = document["jobs"]["kubernetes-tests"]["steps"]
    run = next(
        step for step in steps if step.get("name") == "Sanitize fixture diagnostics"
    )
    script = run["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

    raw_results = tmp_path / "artifacts/k8s-raw-results"
    raw_results.mkdir(parents=True)
    (raw_results / "junit.xml").write_text(
        '<testsuite tests="2"><system-out>canary-body</system-out></testsuite>',
        encoding="utf-8",
    )
    if with_resources:
        raw = tmp_path / "artifacts/k8s-raw-diagnostics"
        raw.mkdir(parents=True)
        resources = {
            "apiVersion": "v1",
            "kind": "List",
            "items": [
                {
                    "kind": "AIPerfJob",
                    "metadata": {
                        "name": "job",
                        "namespace": "acceptance",
                        "uid": "job-uid",
                        "generation": 3,
                    },
                    "spec": {
                        "apiKey": "secret-api-key",
                        "url": "https://signed.example/x",
                    },
                },
                {
                    "kind": "Pod",
                    "metadata": {
                        "name": "pod",
                        "namespace": "acceptance",
                        "uid": "pod-uid",
                        "generation": 1,
                    },
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "origin",
                                "image": "aiperf-k8s-origin:latest",
                                "imageID": "sha256:image",
                            }
                        ]
                    },
                    "spec": {"authHeader": "Bearer secret"},
                },
                {"kind": "Secret", "data": {"apiKey": "c2VjcmV0"}},
            ],
        }
        (raw / "aiperfjobs.yaml").write_text(
            yaml.safe_dump(resources), encoding="utf-8"
        )
        (raw / "malformed.yaml").write_text("not: [valid", encoding="utf-8")
        (raw / "capture-error.yaml").write_text(
            "error: the server doesn't have a resource type", encoding="utf-8"
        )
        (raw / "empty-list.yaml").write_text(
            "apiVersion: v1\nkind: List\nitems: []\n", encoding="utf-8"
        )

    env = os.environ.copy()
    env.pop("ACCEPTANCE_SUITE", None)
    env["PYTEST_ARGS"] = "-k test_remote_datasets"
    env["PYTEST_OUTCOME"] = "success"
    env["JOB_STATUS"] = "success"
    env["INSTALL_OUTCOME"] = "success"
    result = subprocess.run(
        [sys.executable, "-I", "-"],
        input=script,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    receipt_path = tmp_path / "artifacts/k8s-acceptance/acceptance-receipt.json"
    receipt_text = receipt_path.read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    assert receipt["selection"] == "-k test_remote_datasets"
    assert receipt["outcome"] == "success"
    assert receipt["install_outcome"] == "success"
    assert receipt["selected_count"] == 2
    assert receipt["skipped_count"] == 0
    assert receipt["executed_count"] == 2
    assert "canary-body" not in receipt_text
    assert "secret-api-key" not in receipt_text
    assert "signed.example" not in receipt_text
    assert "Bearer secret" not in receipt_text
    assert "c2VjcmV0" not in receipt_text

    if not with_resources:
        assert receipt["resources"] == []
        assert receipt["malformed_source_count"] == 0
        return
    assert receipt["malformed_source_count"] == 1
    assert receipt["degraded_source_count"] == 1
    assert [record["kind"] for record in receipt["resources"]] == [
        "AIPerfJob",
        "Pod",
    ]
    assert receipt["resources"][0] == {
        "source": "aiperfjobs.yaml",
        "kind": "AIPerfJob",
        "name": "job",
        "namespace": "acceptance",
        "uid": "job-uid",
        "generation": 3,
    }
    assert receipt["resources"][1]["containers"] == [
        {
            "name": "origin",
            "image": "aiperf-k8s-origin:latest",
            "imageID": "sha256:image",
        }
    ]
