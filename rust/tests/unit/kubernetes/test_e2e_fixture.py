# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Kubernetes end-to-end fixture recovery."""

import inspect
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
import yaml

from tests.kubernetes import conftest as e2e_conftest
from tests.kubernetes.conftest import (
    K8sTestSettings,
    _create_helm_values,
    _create_image_manager,
    _ensure_cluster_api_ready_after_image_setup,
    _ensure_cluster_api_stable,
    _ensure_jobset_controller_ready,
    _mock_server_deployment_is_healthy,
    _purge_reused_cluster_resources,
    _render_mock_server_manifest,
)
from tests.kubernetes.helpers.kubectl import KubectlClient
from tests.kubernetes.helpers.operator import KIND_JOB_POD_ENV, OperatorDeployer


class _OldOperatorKubectl(KubectlClient):
    """Ready old env stays live until real rollout-status handling succeeds."""

    def __init__(self, *, fail_rollout: bool = False) -> None:
        super().__init__(context="kind-owned-test")
        self.env = dict(pair.split("=", 1) for pair in KIND_JOB_POD_ENV)
        self.env.update(
            {
                "AIPERF_K8S_WORKER_POD_CPU": "500m",
                "AIPERF_K8S_WORKER_POD_MEMORY": "512Mi",
                "AIPERF_K8S_SYSTEM_CONTROLLER_CPU": "75m",
                "AIPERF_K8S_RESULTS_SIDECAR_CPU": "25m",
                "AIPERF_K8S_SWEEP_CONTROLLER_CPU": "75m",
            }
        )
        self.pending_env = dict(self.env)
        self.fail_rollout = fail_rollout
        self.rollouts = 0

    async def run(self, *args: str, **kwargs: object) -> SimpleNamespace:
        rc, output = 0, ""
        if args[:3] == ("get", "deployment", "aiperf-operator"):
            output = "1"  # Old replica and its RBAC are healthy.
        elif args[:2] in (("get", "clusterrole"), ("get", "clusterrolebinding")):
            pass
        elif args[:3] == ("set", "env", "deployment/aiperf-operator"):
            assert self.env["AIPERF_K8S_WORKER_POD_CPU"] == "500m"
            self.pending_env.update(
                pair.split("=", 1) for pair in args[3:] if "=" in pair
            )
        elif args[:3] == ("rollout", "status", "deployment/aiperf-operator"):
            self.rollouts += 1
            if self.fail_rollout:
                rc, output = 1, "new operator revision not ready"
            else:
                self.env = dict(self.pending_env)
        elif args[0] == "logs":
            output = "operator rollout pending"
        else:
            raise AssertionError(args)
        return SimpleNamespace(returncode=rc, stdout=output, stderr=output)


def _operator_fixture(
    backend: _OldOperatorKubectl, settings: K8sTestSettings, root: Path
) -> AsyncGenerator[OperatorDeployer, None]:
    deployer = OperatorDeployer(
        kubectl=backend,
        project_root=Path(__file__).resolve().parents[3],
        kind_sized_job_pods=settings.kind_sized_job_pods,
        strict_preflight=True,
    )
    return e2e_conftest.operator_ready.__wrapped__(
        operator_deployer=deployer,
        mock_server=None,
        k8s_settings=settings,
        tmp_path_factory=SimpleNamespace(getbasetemp=lambda: root / "worker"),
        worker_id="master",
        request=None,
    )


@pytest.mark.parametrize("mode", ["managed-kind", "default", "external"])
async def test_healthy_old_operator_reconciles_kind_env_before_reuse(
    tmp_path: Path, mode: str
) -> None:
    backend = _OldOperatorKubectl()
    settings = K8sTestSettings(
        kind_sized_job_pods=mode != "default",
        reuse_cluster=True,
        runtime="existing" if mode == "external" else "kind",
    )
    # Readiness was already true, but this old emitted job cannot fit.
    assert 1450 + 500 + 75 + 25 == 2050 > 2000
    fixture = _operator_fixture(backend, settings, tmp_path)
    await anext(fixture)
    if mode == "managed-kind":
        assert backend.rollouts == 1
        for key, value in (pair.split("=", 1) for pair in KIND_JOB_POD_ENV):
            assert backend.env[key] == value
        assert backend.env["AIPERF_PREFLIGHT_STRICT_RESOURCES"] == "true"
        job_cpu = sum(
            int(backend.env[f"AIPERF_K8S_{role}_CPU"][:-1])
            for role in ("WORKER_POD", "SYSTEM_CONTROLLER", "RESULTS_SIDECAR")
        )
        assert 1450 + job_cpu == 1520 < 2000
    else:
        # No implicit resize authority for production-shaped/external modes.
        assert backend.rollouts == 0
        assert backend.env["AIPERF_K8S_WORKER_POD_CPU"] == "500m"
    assert (tmp_path / ".aiperf_operator_ready").exists()
    with pytest.raises(StopAsyncIteration):
        await anext(fixture)


async def test_healthy_old_operator_failed_reconcile_cannot_mark_reuse_ready(
    tmp_path: Path,
) -> None:
    backend = _OldOperatorKubectl(fail_rollout=True)
    (tmp_path / ".aiperf_operator_ready").touch()  # Stale prior-session flag.
    fixture = _operator_fixture(
        backend,
        K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True),
        tmp_path,
    )
    with pytest.raises(RuntimeError, match="Operator deployment failed"):
        await anext(fixture)
    assert backend.rollouts == 1
    assert backend.env["AIPERF_K8S_WORKER_POD_CPU"] == "500m"
    assert not (tmp_path / ".aiperf_operator_ready").exists()


class _AdmissionKubectl(KubectlClient):
    """Deterministic controller/admission model, NOT live Kubernetes proof.

    Keep real wait_for_rollout/condition. The command boundary must actually
    release the old reservation before admitting a replacement; success is
    computed from the real 2000m budget, never an unconditional mocked bool.
    """

    def __init__(
        self,
        *,
        retain_rolling_update: bool = False,
        initially_unavailable_jobset: bool = False,
        retain_jobset_rolling_update: bool = False,
    ) -> None:
        super().__init__(context="kind-owned-test")
        self.cpu = {"aiperf-mock-server": 2000, "jobset-controller-manager": 500}
        self.desired = dict(self.cpu)
        self.strategy = dict.fromkeys(self.cpu, "RollingUpdate")
        self.retain_rolling_update = retain_rolling_update
        self.retain_jobset_rolling_update = retain_jobset_rolling_update
        self.jobset_needs_restart = initially_unavailable_jobset
        self.restart_pending = False
        self.rejected_totals = []
        self.events = []

    async def apply_server_side(self, url: str) -> None:
        assert url.startswith("https://github.com/kubernetes-sigs/jobset/")
        # Existing 500m replica remains reserved when the manifest is reapplied.
        self.strategy["jobset-controller-manager"] = "RollingUpdate"

    def _admit_replacement(self, name: str) -> tuple[int, str]:
        if self.strategy[name] == "Recreate":
            self.cpu[name] = 0
            self.events.append(("terminated", name))
        # Observed kube-system 950m plus unchanged operator 350m.
        total = 1300 + sum(self.cpu.values()) + self.desired[name]
        if total > 2000:
            self.rejected_totals.append(total)
            return 1, "OutOfcpu: old reservation blocks replacement"
        self.cpu[name] = self.desired[name]
        self.events.append(("admitted", name))
        return 0, ""

    async def run(
        self, *args: str, namespace: str | None = None, **kwargs: object
    ) -> SimpleNamespace:
        rc, output = 0, ""
        if args[0] == "get":
            assert args[1:3] == ("deployment", "aiperf-mock-server")
            assert namespace == "default"
            output = "deployment.apps/aiperf-mock-server"
        elif args[0] == "patch":
            name = args[1].split("/")[1]
            patch = json.loads(next(a[3:] for a in args if a.startswith("-p=")))
            strategy = patch["spec"]["strategy"]
            assert strategy == {"type": "Recreate", "rollingUpdate": None}
            if not self.retain_rolling_update and not (
                name == "jobset-controller-manager"
                and self.retain_jobset_rolling_update
            ):
                self.strategy[name] = strategy["type"]
        elif args[:2] == ("set", "resources"):
            name = args[2].split("/")[1]
            self.desired[name] = int(
                next(
                    a.split("=")[-1][:-1]
                    for a in args
                    if a.startswith("--requests=cpu=")
                )
            )
        elif args[:2] == ("rollout", "status"):
            name = args[2].split("/")[1]
            if self.desired[name] != self.cpu[name]:
                rc, output = self._admit_replacement(name)
        elif args[:2] == ("rollout", "restart"):
            assert args[2] == "deployment/jobset-controller-manager"
            self.restart_pending = True
        elif args[0] == "wait":
            if self.jobset_needs_restart:
                if not self.restart_pending:
                    rc, output = 1, "JobSet initially unavailable"
                else:
                    rc, output = self._admit_replacement("jobset-controller-manager")
                    self.jobset_needs_restart = rc != 0
        else:
            raise AssertionError(args)
        return SimpleNamespace(returncode=rc, stdout=output, stderr=output)


async def test_reuse_releases_mock_before_jobset_and_each_old_replica_before_replacement() -> (
    None
):
    backend = _AdmissionKubectl()
    settings = K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True)
    assert backend.wait_for_rollout.__func__ is KubectlClient.wait_for_rollout
    for fixture in (e2e_conftest.jobset_controller, e2e_conftest.mock_server):
        assert "kind_cpu_budget" in inspect.signature(fixture).parameters
    await e2e_conftest.kind_cpu_budget.__wrapped__(backend, settings)
    await e2e_conftest.jobset_controller.__wrapped__(backend, settings, None)
    assert backend.events == [
        ("terminated", "aiperf-mock-server"),
        ("admitted", "aiperf-mock-server"),
        ("terminated", "jobset-controller-manager"),
        ("admitted", "jobset-controller-manager"),
    ]
    assert backend.cpu == {"aiperf-mock-server": 50, "jobset-controller-manager": 100}


async def test_reuse_rolling_update_negative_control_exhausts_real_admission() -> None:
    backend = _AdmissionKubectl(retain_rolling_update=True)
    with pytest.raises(RuntimeError, match="existing mock rollout failed"):
        await e2e_conftest.kind_cpu_budget.__wrapped__(
            backend, K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True)
        )
    assert backend.events == []


async def test_reuse_jobset_first_negative_control_cannot_admit_beside_old_mock() -> (
    None
):
    backend = _AdmissionKubectl()
    with pytest.raises(RuntimeError, match="JobSet controller rollout failed"):
        await e2e_conftest.jobset_controller.__wrapped__(
            backend, K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True), None
        )
    assert backend.events == [("terminated", "jobset-controller-manager")]


async def test_initially_unavailable_reused_jobset_recovery_releases_old_500m_replica() -> (
    None
):
    backend = _AdmissionKubectl(initially_unavailable_jobset=True)
    settings = K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True)
    await e2e_conftest.kind_cpu_budget.__wrapped__(backend, settings)
    # Real readiness recovery must restart the old500m controller before the
    # later100m resize. Recreate is required at BOTH template transitions.
    await e2e_conftest.jobset_controller.__wrapped__(backend, settings, None)
    assert backend.restart_pending
    assert not backend.jobset_needs_restart
    assert backend.rejected_totals == []
    assert backend.events == [
        ("terminated", "aiperf-mock-server"),
        ("admitted", "aiperf-mock-server"),
        ("terminated", "jobset-controller-manager"),
        ("admitted", "jobset-controller-manager"),
        ("terminated", "jobset-controller-manager"),
        ("admitted", "jobset-controller-manager"),
    ]
    assert backend.cpu["jobset-controller-manager"] == 100


async def test_unavailable_reused_jobset_rolling_recovery_negative_control_needs_2350m() -> (
    None
):
    backend = _AdmissionKubectl(
        initially_unavailable_jobset=True,
        retain_jobset_rolling_update=True,
    )
    settings = K8sTestSettings(kind_sized_job_pods=True, reuse_cluster=True)
    await e2e_conftest.kind_cpu_budget.__wrapped__(backend, settings)
    with pytest.raises(RuntimeError, match="did not become available after restart"):
        await e2e_conftest.jobset_controller.__wrapped__(backend, settings, None)
    assert backend.rejected_totals == [2350]
    assert backend.cpu["jobset-controller-manager"] == 500


@pytest.mark.parametrize("kind_sized", [False, True])
def test_mock_sizing_preserves_everything_except_opted_in_cpu(kind_sized: bool) -> None:
    template = (
        Path(__file__).resolve().parents[3] / "dev/deploy/mock-server.yaml"
    ).read_text()
    rendered = list(
        yaml.safe_load_all(
            _render_mock_server_manifest(
                template, "aiperf-mock-server:latest", kind_sized=kind_sized
            )
        )
    )
    expected = list(yaml.safe_load_all(template))
    if kind_sized:
        deployment = next(d for d in expected if d and d["kind"] == "Deployment")
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        container["resources"]["requests"]["cpu"] = e2e_conftest.KIND_MOCK_CPU_REQUEST
        deployment["spec"]["strategy"] = {"type": "Recreate", "rollingUpdate": None}
    # Includes securityContext, memory requests, CPU/memory limits, probes and env.
    assert rendered == expected


@pytest.mark.parametrize("kind_sized", [False, True])
async def test_mock_fixture_applies_the_selected_cpu_request(
    tmp_path: Path,
    kind_sized: bool,
) -> None:
    kubectl = AsyncMock()
    kubectl.run.return_value = SimpleNamespace(returncode=1, stdout="")
    kubectl.wait_for_rollout.return_value = True
    project_root = Path(__file__).resolve().parents[3]
    fixture = e2e_conftest.mock_server.__wrapped__(
        kubectl=kubectl,
        kind_cpu_budget=None,
        loaded_images=None,
        project_root=project_root,
        k8s_settings=K8sTestSettings(kind_sized_job_pods=kind_sized, skip_cleanup=True),
        tmp_path_factory=SimpleNamespace(getbasetemp=lambda: tmp_path / "worker"),
        worker_id="master",
    )
    await anext(fixture)
    manifest = kubectl.apply.await_args.args[0]
    deployment = next(
        d for d in yaml.safe_load_all(manifest) if d and d["kind"] == "Deployment"
    )
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"]["requests"]["cpu"] == (
        "50m" if kind_sized else "2000m"
    )
    assert container["resources"]["requests"]["memory"] == "2Gi"
    assert container["securityContext"]["runAsNonRoot"] is True
    with pytest.raises(StopAsyncIteration):
        await anext(fixture)


@pytest.mark.parametrize("sized", [False, True])
@pytest.mark.parametrize("already_ready", [False, True])
async def test_jobset_kind_sizing_on_install_and_reuse(
    sized: bool, already_ready: bool
) -> None:
    kubectl = AsyncMock()
    kubectl.wait_for_condition.side_effect = [already_ready, True]
    kubectl.wait_for_rollout.return_value = True
    settings = K8sTestSettings(kind_sized_job_pods=sized)
    await e2e_conftest.jobset_controller.__wrapped__(kubectl, settings, None)
    if not already_ready:
        kubectl.apply_server_side.assert_awaited_once()
    else:
        kubectl.apply_server_side.assert_not_awaited()
    if sized:
        assert kubectl.run.await_count == (2 if already_ready else 3)
        kubectl.run.assert_awaited_with(
            "set",
            "resources",
            "deployment/jobset-controller-manager",
            "--containers=manager",
            "--requests=cpu=100m",
            namespace="jobset-system",
            check=True,
        )
        kubectl.wait_for_rollout.assert_awaited_once()
        if not already_ready:
            assert [c[0] for c in kubectl.mock_calls] == [
                "wait_for_condition",
                "apply_server_side",
                "run",
                "wait_for_condition",
                "run",
                "run",
                "wait_for_rollout",
            ]
    else:
        kubectl.run.assert_not_awaited()
        kubectl.wait_for_rollout.assert_not_awaited()


async def test_kind_sized_jobset_failed_rollout_is_not_success() -> None:
    kubectl = AsyncMock()
    kubectl.wait_for_condition.return_value = True
    kubectl.wait_for_rollout.return_value = False
    with pytest.raises(
        RuntimeError, match="Kind-sized JobSet controller rollout failed"
    ):
        await e2e_conftest.jobset_controller.__wrapped__(
            kubectl, K8sTestSettings(kind_sized_job_pods=True), None
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"runtime": "existing"},
        {"runtime": "minikube"},
        {"kube_context": "remote"},
        {"skip_operator_deploy": True},
        {"kind_sized_job_pods": False},
    ],
)
def test_shared_cpu_sizing_never_enabled_for_external_or_default_modes(
    overrides: dict,
) -> None:
    settings = {"kind_sized_job_pods": True, **overrides}
    assert not K8sTestSettings(**settings).kind_sized_cluster


@pytest.mark.parametrize("cpu, healthy", [("2", False), ("50m", True), ("", False)])
async def test_mock_reuse_requires_opted_in_cpu(cpu: str, healthy: bool) -> None:
    kubectl = AsyncMock()
    kubectl.run.return_value = SimpleNamespace(
        returncode=0, stdout=f"1|example/mock:test|{cpu}"
    )
    assert (
        await _mock_server_deployment_is_healthy(
            kubectl, "example/mock:test", expected_cpu="50m"
        )
        is healthy
    )


def test_create_image_manager_uses_resolved_custom_images(tmp_path: Path) -> None:
    settings = K8sTestSettings(
        aiperf_image="registry.example:5000/team/aiperf:dev-tag",
        mock_server_image="registry.example/team/mock-server:test",
    )

    manager = _create_image_manager(tmp_path, settings)

    assert manager.get_image_name("aiperf") == settings.aiperf_image
    assert manager.get_image_name("mock-server") == settings.mock_server_image


def test_create_helm_values_uses_resolved_custom_aiperf_image() -> None:
    settings = K8sTestSettings(aiperf_image="registry.example:5000/team/aiperf:dev-tag")

    values = _create_helm_values(settings)

    assert values.image_repository == "registry.example:5000/team/aiperf"
    assert values.image_tag == "dev-tag"
    assert values.default_image == settings.aiperf_image


def test_render_mock_server_manifest_replaces_default_image() -> None:
    template = "containers:\n        - name: mock-server\n          image: aiperf-mock-server:latest\n"

    rendered = _render_mock_server_manifest(template, "example/mock-server:test")

    assert "image: example/mock-server:test" in rendered
    assert "image: aiperf-mock-server:latest" not in rendered


@pytest.mark.asyncio
async def test_mock_server_deployment_healthy_requires_configured_image() -> None:
    kubectl = AsyncMock()
    kubectl.run.return_value = SimpleNamespace(
        returncode=0,
        stdout="1|example/mock-server:old",
    )

    healthy = await _mock_server_deployment_is_healthy(
        kubectl,
        "example/mock-server:new",
    )

    assert not healthy


@pytest.mark.asyncio
async def test_purge_reused_cluster_resources_includes_sweeps_and_worker_namespaces() -> (
    None
):
    kubectl = AsyncMock()

    operator_job_namespace = "aiperf-jobs-gw2-abc123"
    benchmark_namespace = "aiperf-bench-gw2-abc123"

    async def _run(*args: str, **_: object) -> SimpleNamespace:
        namespace = args[args.index("-n") + 1] if "-n" in args else ""
        if args[:2] == ("get", "aiperfsweeps") and namespace == operator_job_namespace:
            return SimpleNamespace(returncode=0, stdout="stale-sweep")
        return SimpleNamespace(returncode=0, stdout="")

    kubectl.run.side_effect = _run

    await _purge_reused_cluster_resources(
        kubectl, "gw2", operator_job_namespace, benchmark_namespace
    )

    assert (
        call(
            "patch",
            "aiperfsweep",
            "stale-sweep",
            "-n",
            operator_job_namespace,
            "--type=json",
            '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
            check=False,
        )
        in kubectl.run.await_args_list
    )
    deleted_namespaces = {
        invocation.args[4]
        for invocation in kubectl.run.await_args_list
        if invocation.args[:2] == ("delete", "aiperfjobs,aiperfsweeps,jobsets")
    }
    assert benchmark_namespace in deleted_namespaces
    assert operator_job_namespace in deleted_namespaces


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded_any", [False, True])
async def test_image_setup_always_checks_cluster_api_readiness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    loaded_any: bool,
) -> None:
    stable = AsyncMock()
    monkeypatch.setattr(e2e_conftest, "_ensure_cluster_api_stable", stable)
    kubectl = AsyncMock()

    await _ensure_cluster_api_ready_after_image_setup(
        kubectl,
        loaded_any=loaded_any,
    )

    if loaded_any:
        stable.assert_awaited_once_with(kubectl)
    else:
        assert stable.await_args is not None
        assert stable.await_args.kwargs == {
            "stable_probes": 1,
            "max_probes": 6,
            "interval": 2,
        }


@pytest.mark.asyncio
async def test_ensure_cluster_api_stable_requires_consecutive_successes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kubectl = AsyncMock()
    kubectl.run.side_effect = [
        SimpleNamespace(returncode=0),
        SimpleNamespace(returncode=0),
        SimpleNamespace(returncode=1),
        SimpleNamespace(returncode=0),
        SimpleNamespace(returncode=0),
        SimpleNamespace(returncode=0),
    ]
    sleep = AsyncMock()
    monkeypatch.setattr("tests.kubernetes.conftest.asyncio.sleep", sleep)

    await _ensure_cluster_api_stable(
        kubectl,
        stable_probes=3,
        max_probes=6,
        interval=0,
    )

    assert kubectl.run.await_count == 6
    assert sleep.await_count == 5


@pytest.mark.asyncio
async def test_ensure_cluster_api_stable_exhausted_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kubectl = AsyncMock()
    kubectl.run.return_value.returncode = 1
    monkeypatch.setattr("tests.kubernetes.conftest.asyncio.sleep", AsyncMock())

    with pytest.raises(RuntimeError, match="did not remain ready"):
        await _ensure_cluster_api_stable(
            kubectl,
            stable_probes=2,
            max_probes=3,
            interval=0,
        )


@pytest.mark.asyncio
async def test_ensure_jobset_controller_ready_available_does_not_restart() -> None:
    kubectl = AsyncMock()
    kubectl.wait_for_condition.return_value = True

    await _ensure_jobset_controller_ready(kubectl)

    kubectl.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_jobset_controller_ready_initial_race_restarts() -> None:
    kubectl = AsyncMock()
    kubectl.wait_for_condition.side_effect = [False, True]

    await _ensure_jobset_controller_ready(kubectl)

    kubectl.run.assert_awaited_once_with(
        "rollout",
        "restart",
        "deployment/jobset-controller-manager",
        namespace="jobset-system",
    )


@pytest.mark.asyncio
async def test_ensure_jobset_controller_ready_restart_still_unavailable_raises() -> (
    None
):
    kubectl = AsyncMock()
    kubectl.wait_for_condition.side_effect = [False, False]

    with pytest.raises(RuntimeError, match="did not become available after restart"):
        await _ensure_jobset_controller_ready(kubectl)
