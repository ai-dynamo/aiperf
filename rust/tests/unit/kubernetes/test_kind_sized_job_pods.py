# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chaos CI requests must fit the real 2 vCPU / ~8 GiB Kind node.

Without right-sizing, the kubelet rejects the operator with OutOfcpu (350m
requested, 3550m already used, 2000m capacity), despite the fixture's
advertised 32-core floor. That status patch races kubelet admission; it does not create capacity.
Opt-in fixture sizing must cover the mock and JobSet controller as well as
workloads. CPU requests are contended scheduling shares, not isolation or
production performance proof. Memory remains real too: a production-sized
job's ~6.5Gi never fits beside the fixed tenants.

The remedy is opt-in right-sizing: ``K8S_TEST_KIND_SIZED_JOB_PODS=true`` (set by
the cluster CI make targets) deploys the operator with ``KIND_JOB_POD_ENV``
instead of the production-sized requests. These tests pin the arithmetic so
the suite stays schedulable as manifests and sizes drift:

- fixed tenants are parsed from the real manifests (mock-server.yaml, the
  chart's values.yaml) or pinned to values measured on the live cluster;
- one kind-sized AIPerfJob must fit the headroom with margin (the common
  case — chaos scenarios are serial);
- two kind-sized jobs must fit (chaos-c11 runs a pair in parallel);
- all disjoint partial placements of the 8 eager sweep children must leave
  CPU AND memory for a missing counterpart, not merely space for one full
  job in an empty node; scheduled halves reserve resources too;
- the production-sized set must NOT fit, so dropping the opt-in from the
  make targets fails here as arithmetic, not as a 3-hour CI timeout.

The native operator reads only the four resource prefixes in
aiperf_kube::operator::objects::environment, and this runner is 2 vCPU / ~8 GiB,
which is why KIND_JOB_POD_ENV shrinks the worker pod below the 6Gi product
default (the native worker pod is a single worker-group container).
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.kubernetes.conftest import (
    KIND_JOBSET_CPU_REQUEST,
    _render_mock_server_manifest,
    _resolve_settings,
)
from tests.kubernetes.helpers.operator import KIND_JOB_POD_ENV
from tools.repo_layout import REPO_ROOT

_REPO_ROOT = Path(__file__).resolve().parents[3]

_NODE_ALLOCATABLE_MIB = 7932
"""Measured node memory allocatable on the chaos CI runner (8122104Ki)."""

_KUBE_SYSTEM_MIB = 290
"""Measured from the run's pods.yaml: coredns 2x70 + etcd 100 + kindnet 50."""

_JOBSET_CONTROLLER_MIB = 128
"""Measured from the run's pods.yaml: jobset-controller-manager request."""

_TOXIPROXY_MIB = 64
"""tests/kubernetes/chaos/fixtures/toxiproxy.yaml requests.memory."""

_SIZED_JOB_MIB = 480 + 192 + 128
"""One kind-sized AIPerfJob: worker pod + system controller + results sidecar
(must equal KIND_JOB_POD_ENV; a dedicated test enforces that)."""

_SIZED_SWEEP_CONTROLLER_POD_MIB = 256 + 128
"""Sweep-controller pod: sweep controller + its results sidecar."""

_PRODUCTION_JOB_MIB = 6144 + 256 + 128
"""One production-sized AIPerfJob: worker pod 6144Mi (the deployer's default
AIPERF_K8S_WORKER_POD_MEMORY) + system controller 256Mi + sidecar 128Mi."""

# The native operator's complete job-pod resource env surface
# (aiperf_kube::operator::objects::environment: ManifestEnvironment::from_map).
_NATIVE_RESOURCE_PREFIXES = (
    "AIPERF_K8S_SYSTEM_CONTROLLER_",
    "AIPERF_K8S_SWEEP_CONTROLLER_",
    "AIPERF_K8S_RESULTS_SIDECAR_",
    "AIPERF_K8S_WORKER_POD_",
)


class _FakeConfig:
    """Pytest-config-shaped stub with no explicit CLI options set."""

    def __init__(self) -> None:
        self.option = SimpleNamespace()

    def getoption(self, name: str, default: object = None) -> object:
        return getattr(self.option, name, default)


@pytest.fixture(autouse=True)
def _clear_kind_sized_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("K8S_TEST_KIND_SIZED_JOB_PODS", raising=False)


def _parse_memory_mib(quantity: str) -> int:
    """Parse a Kubernetes memory quantity into MiB."""
    if quantity.endswith("Mi"):
        return int(quantity[:-2])
    if quantity.endswith("Gi"):
        return int(quantity[:-2]) * 1024
    if quantity.endswith("Ki"):
        return int(quantity[:-2]) // 1024
    return int(quantity) // (1024 * 1024)


def _fixture_overrides() -> dict[str, str]:
    """KIND_JOB_POD_ENV as {AIPERF_K8S_<NAME>_<FIELD>: value}."""
    pairs = dict(entry.split("=", 1) for entry in KIND_JOB_POD_ENV)
    assert len(pairs) == len(KIND_JOB_POD_ENV), "duplicate keys in KIND_JOB_POD_ENV"
    return pairs


def _mock_server_mib() -> int:
    docs = yaml.safe_load_all(
        (_REPO_ROOT / "dev" / "deploy" / "mock-server.yaml").read_text()
    )
    deployment = next(d for d in docs if d and d.get("kind") == "Deployment")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    return _parse_memory_mib(container["resources"]["requests"]["memory"])


def _operator_pod_mib() -> int:
    values = yaml.safe_load(
        (_REPO_ROOT / "deploy" / "helm" / "aiperf-operator" / "values.yaml").read_text()
    )
    assert values["dashboard"]["enabled"] is False, (
        "dashboard sidecar adds requests this budget does not account for"
    )
    operator = _parse_memory_mib(values["operator"]["resources"]["requests"]["memory"])
    results_server = _parse_memory_mib(
        values["resultsServer"]["resources"]["requests"]["memory"]
    )
    return operator + results_server


def _fixed_tenants_mib() -> int:
    return (
        _KUBE_SYSTEM_MIB
        + _JOBSET_CONTROLLER_MIB
        + _TOXIPROXY_MIB
        + _mock_server_mib()
        + _operator_pod_mib()
    )


def test_kind_job_pod_env_targets_only_the_native_env_surface() -> None:
    """Every override must be a key the native operator actually reads —
    anything else is a silent no-op. The Rust source must mention each
    prefix so a native env rename breaks this test."""
    source = (
        _REPO_ROOT
        / "crates"
        / "kube"
        / "src"
        / "operator"
        / "objects"
        / "environment.rs"
    ).read_text()
    for prefix in _NATIVE_RESOURCE_PREFIXES:
        assert prefix in source, f"native operator does not read {prefix}"
    for key, value in _fixture_overrides().items():
        assert key.startswith(_NATIVE_RESOURCE_PREFIXES), (
            f"{key} is not in the native operator's env surface"
        )
        assert key.rsplit("_", 1)[-1] in ("CPU", "MEMORY")
        assert value


def test_kind_job_pod_env_matches_the_budget_constants() -> None:
    """The budget arithmetic below must describe the real overrides."""
    overrides = _fixture_overrides()
    sized_job = (
        _parse_memory_mib(overrides["AIPERF_K8S_WORKER_POD_MEMORY"])
        + _parse_memory_mib(overrides["AIPERF_K8S_SYSTEM_CONTROLLER_MEMORY"])
        + _parse_memory_mib(overrides["AIPERF_K8S_RESULTS_SIDECAR_MEMORY"])
    )
    assert sized_job == _SIZED_JOB_MIB
    sized_sweep_pod = _parse_memory_mib(
        overrides["AIPERF_K8S_SWEEP_CONTROLLER_MEMORY"]
    ) + _parse_memory_mib(overrides["AIPERF_K8S_RESULTS_SIDECAR_MEMORY"])
    assert sized_sweep_pod == _SIZED_SWEEP_CONTROLLER_POD_MIB


def test_single_kind_sized_job_fits_with_margin() -> None:
    """The serial chaos scenarios: one job beside the fixed tenants."""
    headroom = _NODE_ALLOCATABLE_MIB - _fixed_tenants_mib()
    assert headroom >= _SIZED_JOB_MIB * 3, (
        f"one kind-sized job ({_SIZED_JOB_MIB}Mi) should fit the ~8 GiB "
        f"runner with >=3x margin; headroom after fixed tenants "
        f"({_fixed_tenants_mib()}Mi) is {headroom}Mi"
    )


def test_two_parallel_kind_sized_jobs_fit() -> None:
    """chaos-c11 runs a pair of jobs concurrently."""
    headroom = _NODE_ALLOCATABLE_MIB - _fixed_tenants_mib()
    assert headroom >= _SIZED_JOB_MIB * 2, (
        f"two kind-sized jobs (2x{_SIZED_JOB_MIB}Mi) exceed the {headroom}Mi "
        "headroom; chaos-c11's parallel pair would sit Pending"
    )


def test_sweep_trial_fits_beside_sweep_controller() -> None:
    """A single-job sanity check, not the partial-placement progress proof."""
    headroom = (
        _NODE_ALLOCATABLE_MIB - _fixed_tenants_mib() - _SIZED_SWEEP_CONTROLLER_POD_MIB
    )
    assert headroom >= _SIZED_JOB_MIB, (
        f"one sweep trial ({_SIZED_JOB_MIB}Mi) does not fit beside the "
        f"sweep-controller pod ({_SIZED_SWEEP_CONTROLLER_POD_MIB}Mi) in the "
        f"{headroom}Mi headroom; the sweep could never make progress"
    )


def test_production_sized_job_does_not_fit() -> None:
    """The opt-in is load-bearing: the production-sized set must NOT fit, so
    removing K8S_TEST_KIND_SIZED_JOB_PODS from the cluster CI make targets
    fails here instead of as a CI timeout."""
    headroom = _NODE_ALLOCATABLE_MIB - _fixed_tenants_mib()
    assert headroom < _PRODUCTION_JOB_MIB, (
        f"production-sized job ({_PRODUCTION_JOB_MIB}Mi) unexpectedly fits "
        f"the {headroom}Mi headroom — re-evaluate whether the kind-sized "
        "opt-in is still required"
    )


def test_settings_default_is_opt_in_off() -> None:
    """Production-shaped suites keep production-sized requests by default."""
    assert _resolve_settings(_FakeConfig()).kind_sized_job_pods is False


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K8S_TEST_KIND_SIZED_JOB_PODS", "true")
    assert _resolve_settings(_FakeConfig()).kind_sized_job_pods is True


def test_cluster_ci_make_targets_opt_in() -> None:
    """Pin the wiring: the budget guards above are only load-bearing if the
    cluster CI make targets actually opt in. Dropping the env from a target
    must fail a unit test, not a 3-hour CI run."""
    makefile = (_REPO_ROOT / "Makefile").read_text()
    targets = (
        "kubernetes-tests-ci",
        "kubernetes-audit-tests-ci",
        "kubernetes-chaos-tests-ci",
        "kubernetes-chaos-aiperf-tests-ci",
    )
    recipes = {}
    current = None
    for line in makefile.splitlines():
        matched = next((t for t in targets if line.startswith(f"{t}:")), None)
        if matched:
            current = matched
        elif line and not line.startswith("\t") and not line.startswith("#"):
            current = None
        elif current and line.startswith("\t") and "pytest" in line:
            recipes[current] = line
    for target in targets:
        assert target in recipes, f"no pytest recipe found for {target}"
        assert "K8S_TEST_KIND_SIZED_JOB_PODS=true" in recipes[target], (
            f"{target} must opt into Kind-sized job pods on the 2 vCPU / "
            "~8 GiB CI runner"
        )
        assert "K8S_TEST_NODE_CPU_OVERCOMMIT=0" in recipes[target], (
            f"{target} must not race kubelet admission with fake CPU capacity"
        )


def _cpu_millis(quantity: str) -> int:
    return int(quantity[:-1]) if quantity.endswith("m") else int(quantity) * 1000


def _chart_values() -> dict:
    return yaml.safe_load(
        (_REPO_ROOT / "deploy/helm/aiperf-operator/values.yaml").read_text()
    )


def _fixed_tenants_cpu_millis() -> int:
    # Measured kube-system requests on the chaos Kind node: coredns 2x100, etcd 100,
    # kindnet 100, apiserver 250, controller-manager 200, scheduler 100.
    kube_system = 950
    values = _chart_values()
    operator = sum(
        _cpu_millis(values[name]["resources"]["requests"]["cpu"])
        for name in ("operator", "resultsServer")
    )
    template = (_REPO_ROOT / "dev/deploy/mock-server.yaml").read_text()
    documents = yaml.safe_load_all(
        _render_mock_server_manifest(template, "example/mock:test", kind_sized=True)
    )
    deployment = next(d for d in documents if d and d["kind"] == "Deployment")
    mock = deployment["spec"]["template"]["spec"]["containers"][0]
    return (
        kube_system
        + _cpu_millis(KIND_JOBSET_CPU_REQUEST)
        + operator
        + _cpu_millis(mock["resources"]["requests"]["cpu"])
    )


def _job_cpu_millis(controller: str = "SYSTEM_CONTROLLER") -> int:
    overrides = _fixture_overrides()
    return sum(
        _cpu_millis(overrides[f"AIPERF_K8S_{name}_CPU"])
        for name in ("WORKER_POD", controller, "RESULTS_SIDECAR")
    )


def test_bootstrap_and_parallel_jobs_fit_real_cpu_with_margin() -> None:
    """Includes both chart test-hook pods; do not hide them to fit the budget."""
    hook_cpu = _cpu_millis(_chart_values()["tests"]["resources"]["requests"]["cpu"])
    toxiproxy = list(
        yaml.safe_load_all(
            (_REPO_ROOT / "tests/kubernetes/chaos/fixtures/toxiproxy.yaml").read_text()
        )
    )
    proxy = next(d for d in toxiproxy if d and d["kind"] == "Deployment")
    proxy_cpu = _cpu_millis(
        proxy["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"][
            "cpu"
        ]
    )
    total = (
        _fixed_tenants_cpu_millis() + 2 * _job_cpu_millis() + 2 * hook_cpu + proxy_cpu
    )
    assert total <= 1900, f"{total}m leaves less than 100m on the real 2000m node"


def test_sweep_trial_fits_real_cpu_beside_sweep_controller() -> None:
    overrides = _fixture_overrides()
    sweep_cpu = sum(
        _cpu_millis(overrides[f"AIPERF_K8S_{name}_CPU"])
        for name in ("SWEEP_CONTROLLER", "RESULTS_SIDECAR")
    )
    total = _fixed_tenants_cpu_millis() + sweep_cpu + _job_cpu_millis()
    assert total <= 1900, f"{total}m does not fit the real 2000m node with margin"


def _eager_sweep_children() -> int:
    source = (
        _REPO_ROOT / "tests/kubernetes/chaos/test_sweep_controller_kill.py"
    ).read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "EXPECTED_CHILD_RUNS"
            for target in node.targets
        ):
            return int(ast.literal_eval(node.value))
    raise AssertionError("sweep child-count contract missing")


def _partial_pair_can_complete(
    workers: int,
    controllers: int,
    headroom: tuple[int, int],
    worker: tuple[int, int],
    controller: tuple[int, int],
) -> bool:
    def fits(request: tuple[int, int]) -> bool:
        return all(
            free >= needed for free, needed in zip(headroom, request, strict=True)
        )

    return (
        (workers > 0 and fits(controller))
        or (controllers > 0 and fits(worker))
        or (
            workers == controllers == 0
            and fits(tuple(a + b for a, b in zip(worker, controller, strict=True)))
        )
    )


def test_eager_sweep_every_disjoint_partial_placement_can_complete_a_pair() -> None:
    """A legal scheduler order must not fill the node with unrelated halves."""
    overrides = _fixture_overrides()
    worker = (
        _cpu_millis(overrides["AIPERF_K8S_WORKER_POD_CPU"]),
        _parse_memory_mib(overrides["AIPERF_K8S_WORKER_POD_MEMORY"]),
    )
    controller = (
        sum(
            _cpu_millis(overrides[f"AIPERF_K8S_{role}_CPU"])
            for role in ("SYSTEM_CONTROLLER", "RESULTS_SIDECAR")
        ),
        _SIZED_JOB_MIB - worker[1],
    )
    # Include the proxy even though sweep-kill itself does not require it.
    baseline = (
        _fixed_tenants_cpu_millis()
        + 50
        + sum(
            _cpu_millis(overrides[f"AIPERF_K8S_{role}_CPU"])
            for role in ("SWEEP_CONTROLLER", "RESULTS_SIDECAR")
        ),
        _fixed_tenants_mib() + _SIZED_SWEEP_CONTROLLER_POD_MIB,
    )
    children = _eager_sweep_children()
    checked = 0
    for workers in range(children + 1):
        for controllers in range(children + 1 - workers):
            headroom = tuple(
                capacity - fixed - workers * w - controllers * c
                for capacity, fixed, w, c in zip(
                    (2000, _NODE_ALLOCATABLE_MIB),
                    baseline,
                    worker,
                    controller,
                    strict=True,
                )
            )
            if min(headroom) < 0:
                continue  # An over-capacity placement is not legal admission.
            checked += 1
            assert _partial_pair_can_complete(
                workers, controllers, headroom, worker, controller
            ), (
                f"{workers} workers + {controllers} disjoint controllers leave {headroom}; no counterpart fits"
            )
    assert checked == (children + 1) * (children + 2) // 2


def test_cpu_partial_placement_is_a_real_deadlock_negative_control() -> None:
    # A single-pair check passes at 1650m, yet two 100m workers and six 50m
    # controllers from different children consume all 500m left by fixed
    # tenants+sweep.
    assert 1500 + 100 + 50 < 2000
    assert 1500 + 2 * 100 + 6 * 50 == 2000
    assert not _partial_pair_can_complete(2, 6, (0, 1306), (100, 512), (50, 320))


def test_memory_half_placement_is_a_deadlock_negative_control() -> None:
    # CPU-only reduction is insufficient: eight 512Mi workers leave 154Mi,
    # less than a 320Mi controller. The 480Mi request leaves 410Mi instead.
    assert (
        _NODE_ALLOCATABLE_MIB
        - (_fixed_tenants_mib() + _SIZED_SWEEP_CONTROLLER_POD_MIB)
        - 8 * 512
        == 154
    )
    assert not _partial_pair_can_complete(8, 0, (80, 154), (50, 512), (20, 320))


def test_chaos_summary_labels_contended_cpu_sizing() -> None:
    workflow = (
        REPO_ROOT / ".github/workflows/rust-kubernetes-chaos-tests.yml"
    ).read_text()
    assert "no CPU isolation or production performance comparability" in workflow
