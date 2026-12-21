# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pytest fixtures for Kubernetes E2E tests.

All settings can be configured via CLI options (``--k8s-*``) or environment
variables (``K8S_TEST_*``).  CLI takes precedence over environment.

Usage::

    uv run pytest tests/kubernetes/ -v --ignore=tests/kubernetes/gpu
    uv run pytest tests/kubernetes/ -v --k8s-reuse-cluster --k8s-skip-build
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console

import pytest
import pytest_asyncio
import yaml

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.path_safety import safe_read_template_path
from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE
from dev.versions import JOBSET_CRD_URL_TEMPLATE, JOBSET_VERSION, KUEUE_VERSION
from tests.kubernetes.helpers.benchmark import (
    BenchmarkConfig,
    BenchmarkDeployer,
    BenchmarkResult,
)
from tests.kubernetes.helpers.cluster import (
    ClusterConfig,
    ClusterRuntime,
    CpuOvercommitReconciler,
    LocalCluster,
    kind_cluster_node_names,
)
from tests.kubernetes.helpers.diagnostics import dump_cluster_diagnostics
from tests.kubernetes.helpers.helm import HelmClient, HelmDeployer, HelmValues
from tests.kubernetes.helpers.images import ImageConfig, ImageManager
from tests.kubernetes.helpers.kubectl import KubectlClient
from tests.kubernetes.helpers.operator import (
    AIPerfJobConfig,
    OperatorDeployer,
    OperatorJobResult,
)

logger = AIPerfLogger(__name__)

# Opt-in scheduling shares for the 2-CPU Kind CI node, not CPU isolation or
# comparable benchmark sizing. Memory requests/limits and security stay intact.
KIND_MOCK_CPU_REQUEST = "50m"
KIND_JOBSET_CPU_REQUEST = "100m"

# Limit concurrent image loads to prevent OOM from simultaneous 1.6GB image imports.
# Each xdist worker creates a cluster and loads images; with -n auto (18 workers),
# the system runs out of memory. This semaphore allows 4 concurrent loads.
# Recommended: run with -n 4 or -n 6 for Kubernetes tests instead of -n auto.
_IMAGE_LOAD_SEMAPHORE = asyncio.Semaphore(4)


def _is_tty() -> bool:
    """Detect whether stderr is a TTY (use plain logging otherwise)."""
    return sys.stderr.isatty()


# Stash key for K8sTestSettings on pytest.Config
_SETTINGS_KEY = pytest.StashKey["K8sTestSettings"]()
# Stash key for the session's failed-test node IDs (fixture teardown reads it)
_FAILED_TESTS_KEY = pytest.StashKey[list[str]]()


class _FailureTracker:
    """pytest plugin recording failed tests for package-fixture teardown.

    The diagnostics capture and keep-cluster-on-failure decisions in the
    fixtures need to know whether the session saw failures; hook callers
    cannot request fixtures, so the node IDs live on the config stash.

    Test failures are recorded via ``pytest_runtest_logreport`` (which fires
    before package-scope finalizers run). Failures raised INSIDE a
    package-fixture finalizer never produce a test report, so the destructive
    finalizers below also record through ``_record_failure`` at the moment
    they fail — before the next destructive finalizer runs.
    """

    def __init__(self) -> None:
        self.failed: list[str] = []

    def _record(self, nodeid: str) -> None:
        if nodeid not in self.failed:
            self.failed.append(nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self._record(report.nodeid)


def _record_failure(config: pytest.Config, label: str) -> None:
    """Record a failure label in the session stash (idempotent).

    Used by fixture finalizers: a failure inside one finalizer must be
    visible to the finalizers that run after it (the cluster teardown's
    dump/keep decisions), which pytest's test-report hooks cannot cover
    because finalizer failures produce no test report.
    """
    failures = config.stash.get(_FAILED_TESTS_KEY, None)
    if failures is not None and label not in failures:
        failures.append(label)


def _session_failures(config: pytest.Config) -> list[str]:
    """Node IDs of failed reports so far this session (empty when all green)."""
    return config.stash.get(_FAILED_TESTS_KEY, None) or []


# ============================================================================
# K8sTestSettings - single source of truth for all local test configuration
# ============================================================================


@dataclass(frozen=True)
class K8sTestSettings:
    """Resolved K8s test configuration (CLI > env > default)."""

    cluster: str = "aiperf-pytest"
    """Cluster name for identification and context."""

    runtime: str = "kind"
    """Cluster runtime backend (kind, minikube, or existing)."""

    node_image: str | None = None
    """Kind node image, or None to use the Kind release default."""

    quick: bool = False
    """Shorthand for reuse + skip build/load/cleanup/preflight."""

    skip_build: bool = False
    """Skip building Docker images."""

    skip_load: bool = False
    """Skip loading images into the cluster."""

    skip_cleanup: bool = False
    """Keep cluster and resources after tests."""

    reuse_cluster: bool = False
    """Reuse an existing cluster instead of creating a new one."""

    skip_preflight: bool = False
    """Skip preflight prerequisite checks."""

    stream_logs: bool = False
    """Stream pod logs in real time during deploys."""

    aiperf_image: str = "aiperf:local"
    """AIPerf container image name."""

    mock_server_image: str = "aiperf-mock-server:latest"
    """Mock server container image name."""

    jobset_version: str = JOBSET_VERSION
    """JobSet controller version to install."""

    kueue_version: str = KUEUE_VERSION
    """Kueue controller version to install."""

    benchmark_timeout: int = 1200
    """Benchmark completion timeout in seconds."""

    kube_context: str | None = None
    """Existing kubectl context for remote cluster mode (implies skip_build, skip_load, reuse_cluster, skip_preflight, existing runtime)."""

    operator_namespace: str = DEFAULT_OPERATOR_NAMESPACE
    """Operator namespace on the cluster."""

    skip_operator_deploy: bool = False
    """Skip deploying the operator (use existing deployment)."""

    image_pull_secret: str | None = None
    """imagePullSecret name to inject into benchmark pods."""

    image_pull_policy: str = "Never"
    """Image pull policy for benchmark and mock-server pods."""

    job_node_selector: str | None = None
    """Comma-separated key=value node selector labels for AIPerfJob and mock-server pods.

    Example: ``kubernetes.io/arch=amd64``.  When ``kube_context`` is set and
    this is not specified, defaults to ``kubernetes.io/arch=amd64`` so that
    benchmark pods land on CPU nodes rather than GPU nodes with taints.
    """

    tolerate_gpu_nodes: bool = False
    """When True, add tolerations for nvidia.com/gpu=present:NoSchedule and
    kubernetes.io/arch=arm64:NoSchedule so benchmark pods can run on GPU nodes.
    Auto-enabled when kube_context is set and CPU nodes have insufficient capacity.
    """

    allow_disruptive: bool = False
    """When True, allow tests marked k8s_disruptive (e.g. CRD deletion) to run.
    By default these are skipped to protect shared cluster state.
    """

    allow_toxiproxy: bool = False
    """When True, allow tests marked k8s_needs_toxiproxy to run.

    Those tests inject faults on the operator's apiserver and controller-HTTP
    links through an in-cluster toxiproxy (C15 apiserver disruption, C16
    controller-HTTP blackhole, B3 latency). They are skipped by default because
    the toxiproxy infrastructure is not present on every cluster.

    The opt-in exists because a SKIP IS NOT A PASS: without it a green chaos run
    looks like it proved apiserver-disruption resilience when those three tests
    never executed. Mirrors ``allow_disruptive``.
    """

    operator_strict_preflight: bool = False
    """Deploy the operator with AIPERF_PREFLIGHT_STRICT_RESOURCES=true.

    Strictly opt-in for CI chaos/audit paths: the operator's
    resource-capacity preflight FAILS the job fast when the cluster provably
    cannot fit the benchmark, instead of WARNing and letting pods sit Pending
    until the test timeout. Default off so production-shaped runs keep the
    flexible WARN-and-proceed behavior.
    """

    keep_cluster_on_failure: bool = False
    """Skip only the end-of-session cluster delete, and only when tests failed.

    For CI, where a post-pytest step collects diagnostics from the still-live
    cluster and a later always() step deletes it. Unlike skip_cleanup this
    leaves per-test resource cleanup and the operator uninstall intact, and
    unlike it the cluster is still torn down on success so shared/self-hosted
    runners are never left with stale clusters after a green run.
    """

    diagnostics_dir: str | None = None
    """When set and any test failed, dump cluster diagnostics here from within
    fixture teardown (resources, events, describes, per-pod logs, and a Kind
    log export at cluster teardown), BEFORE the fixtures uninstall the
    operator and delete the cluster — the CI diagnostics step runs after
    pytest exits and would otherwise capture nothing but connection-refused.
    """

    node_cpu_overcommit: int = 0
    """Opt-in fake CPU capacity floor (whole cores) for local Kind nodes.

    0 (default) disables. When > 0, the local_cluster fixture patches every
    Kind node's advertised capacity/allocatable up to the floor so the
    scheduler admits production-sized pod requests on small CI runners, and
    re-applies it on an interval (kubelet re-asserts real capacity within
    seconds). Applied only to fixture-managed Kind clusters whose nodes carry
    the kind:// providerID marker — never to existing/remote clusters. The
    CPU status patches do not bypass kubelet's real-capacity admission, so
    cluster CI uses real-budget sizing instead of this experimental floor.
    """

    kind_sized_job_pods: bool = False
    """Opt-in Kind-sized job-pod resource requests for small CI runners.

    False (default) keeps the operator's production-sized job-pod requests.
    When True, deploy_operator sets the KIND_JOB_POD_ENV overrides
    (helpers/operator.py) so one AIPerfJob requests ~800Mi of memory instead
    of ~6.5Gi — the production-sized set can never schedule on the chaos CI
    runner's 2 vCPU / ~8 GiB single-node Kind cluster. On managed Kind clusters
    the mock and JobSet controller CPU shares are also reduced to fit the real
    kubelet admission budget. This is contended resilience coverage, not
    production performance/comparability proof. The cluster CI make targets
    set K8S_TEST_KIND_SIZED_JOB_PODS=true.
    """

    @property
    def cluster_runtime(self) -> ClusterRuntime:
        """Get the cluster runtime enum value."""
        return ClusterRuntime(self.runtime)

    @property
    def kind_sized_cluster(self) -> bool:
        """Right-size shared fixtures only in the opted-in managed Kind mode."""
        return (
            self.kind_sized_job_pods
            and self.cluster_runtime == ClusterRuntime.KIND
            and self.kube_context is None
            and not self.skip_operator_deploy
        )


def _get_settings(config: pytest.Config) -> K8sTestSettings:
    """Retrieve K8sTestSettings from pytest config stash."""
    return config.stash[_SETTINGS_KEY]


# ============================================================================
# CLI options
# ============================================================================

# Option definitions: (cli_flag, env_var, default, type, help)
_OPTIONS: list[tuple[str, str, str | None, str, str]] = [
    ("--k8s-cluster", "K8S_TEST_CLUSTER", None, "str", "Cluster name (default: aiperf-<uuid>)"),
    ("--k8s-runtime", "K8S_TEST_RUNTIME", "kind", "str", "Cluster runtime: kind, minikube, or existing (default: kind)"),
    ("--k8s-node-image", "K8S_TEST_NODE_IMAGE", None, "str", "Kind node image (default: Kind release default)"),
    ("--k8s-quick", "K8S_TEST_QUICK", None, "bool", "Reuse cluster, skip build/load/cleanup/preflight"),
    ("--k8s-skip-build", "K8S_TEST_SKIP_BUILD", None, "bool", "Skip building Docker images (use existing)"),
    ("--k8s-skip-load", "K8S_TEST_SKIP_LOAD", None, "bool", "Skip loading images into cluster"),
    ("--k8s-skip-cleanup", "K8S_TEST_SKIP_CLEANUP", None, "bool", "Keep cluster and resources after tests"),
    ("--k8s-reuse-cluster", "K8S_TEST_REUSE_CLUSTER", None, "bool", "Reuse existing cluster"),
    ("--k8s-skip-preflight", "K8S_TEST_SKIP_PREFLIGHT", None, "bool", "Skip preflight checks"),
    ("--k8s-stream-logs", "K8S_TEST_STREAM_LOGS", None, "bool", "Stream pod logs in real time during deploys"),
    ("--k8s-aiperf-image", "K8S_TEST_AIPERF_IMAGE", "aiperf:local", "str", "AIPerf container image"),
    ("--k8s-mock-server-image", "K8S_TEST_MOCK_SERVER_IMAGE", "aiperf-mock-server:latest", "str", "Mock server container image"),
    ("--k8s-jobset-version", "K8S_TEST_JOBSET_VERSION", JOBSET_VERSION, "str", "JobSet controller version"),
    ("--k8s-kueue-version", "K8S_TEST_KUEUE_VERSION", KUEUE_VERSION, "str", "Kueue controller version"),
    ("--k8s-benchmark-timeout", "K8S_TEST_BENCHMARK_TIMEOUT", "1200", "int", "Benchmark completion timeout in seconds"),
    ("--k8s-kube-context", "K8S_TEST_CONTEXT", None, "str", "Use an existing kubectl context (remote cluster mode)"),
    ("--k8s-operator-namespace", "K8S_TEST_OPERATOR_NAMESPACE", DEFAULT_OPERATOR_NAMESPACE, "str", "Operator namespace on the cluster"),
    ("--k8s-skip-operator-deploy", "K8S_TEST_SKIP_OPERATOR_DEPLOY", None, "bool", "Skip deploying the operator (use existing deployment)"),
    ("--k8s-image-pull-secret", "K8S_TEST_IMAGE_PULL_SECRET", None, "str", "imagePullSecret name for benchmark and mock-server pods"),
    ("--k8s-image-pull-policy", "K8S_TEST_IMAGE_PULL_POLICY", "Never", "str", "Image pull policy for benchmark pods (Never, IfNotPresent, Always)"),
    ("--k8s-job-node-selector", "K8S_TEST_JOB_NODE_SELECTOR", None, "str", "Comma-separated key=value node selector for benchmark pods (e.g. kubernetes.io/arch=amd64)"),
    ("--k8s-tolerate-gpu-nodes", "K8S_TEST_TOLERATE_GPU_NODES", None, "bool", "Add tolerations for GPU node taints (nvidia.com/gpu, kubernetes.io/arch=arm64) so pods can run on GPU nodes"),
    ("--k8s-allow-disruptive", "K8S_TEST_ALLOW_DISRUPTIVE", None, "bool", "Allow tests marked k8s_disruptive that make cluster-wide mutations (e.g. CRD deletion); skipped by default"),
    ("--k8s-allow-toxiproxy", "K8S_TEST_ALLOW_TOXIPROXY", None, "bool", "Allow tests marked k8s_needs_toxiproxy (apiserver / controller-HTTP fault injection); skipped by default"),
    ("--k8s-node-cpu-overcommit", "K8S_TEST_NODE_CPU_OVERCOMMIT", "0", "int", "Opt-in fake CPU capacity floor (cores) for local Kind nodes so production-sized pod requests schedule on small CI runners; 0 (default) disables. Only nodes with the kind:// providerID marker are ever patched"),
    ("--k8s-kind-sized-job-pods", "K8S_TEST_KIND_SIZED_JOB_PODS", None, "bool", "Opt-in Kind-sized job-pod resource requests (KIND_JOB_POD_ENV) instead of the operator's production-sized set, for suites on small single-node Kind runners"),
    ("--k8s-operator-strict-preflight", "K8S_TEST_OPERATOR_STRICT_PREFLIGHT", None, "bool", "Deploy the operator with AIPERF_PREFLIGHT_STRICT_RESOURCES=true so provable capacity shortfalls fail fast instead of hanging at Pending (CI base/chaos/audit)"),
    ("--k8s-keep-cluster-on-failure", "K8S_TEST_KEEP_CLUSTER_ON_FAILURE", None, "bool", "Skip only the final cluster delete, and only when tests failed (CI diagnostics; a later workflow step deletes the cluster)"),
    ("--k8s-diagnostics-dir", "K8S_TEST_DIAGNOSTICS_DIR", None, "str", "Dump cluster diagnostics here from fixture teardown when any test failed, before fixtures uninstall the operator and delete the cluster"),
]  # fmt: skip


def _generate_cluster_name(worker_id: str | None = None) -> str:
    """Generate a unique cluster name using first segment of UUID4.

    When running under pytest-xdist, include worker_id so all tests in the
    same worker share the same cluster (avoiding 18 parallel clusters with OOM).
    """
    if worker_id and worker_id != "master":
        return f"aiperf-{worker_id}"
    uuid_prefix = str(uuid.uuid4()).split("-")[0]
    return f"aiperf-{uuid_prefix}"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --k8s-* CLI options."""
    group = parser.getgroup("k8s", "Kubernetes E2E test options")

    for cli_flag, _env_var, _default, typ, help_text in _OPTIONS:
        if typ == "bool":
            group.addoption(cli_flag, action="store_true", default=None, help=help_text)
        else:
            group.addoption(cli_flag, default=None, help=help_text)


def _resolve_settings(config: pytest.Config) -> K8sTestSettings:
    """Build K8sTestSettings from CLI options + env vars + defaults.

    Priority: CLI option > environment variable > default.
    """

    def _resolve(cli_flag: str, env_var: str, default: str | None, typ: str) -> object:
        attr = cli_flag.lstrip("-").replace("-", "_")
        cli_val = getattr(config.option, attr, None)

        if cli_val is not None:
            raw = cli_val
        else:
            env_val = os.environ.get(env_var, "")
            raw = env_val if env_val else default

        if raw is None:
            return None

        if typ == "bool":
            if isinstance(raw, bool):
                return raw
            return str(raw).lower() in ("1", "true", "yes")
        if typ == "int":
            return int(raw)
        return str(raw)

    resolved = {}
    for cli_flag, env_var, default, typ, _help in _OPTIONS:
        field_name = cli_flag.removeprefix("--k8s-").replace("-", "_")
        resolved[field_name] = _resolve(cli_flag, env_var, default, typ)

    # --k8s-quick implies reuse + skip build/load/cleanup/preflight
    if resolved.get("quick"):
        for key in (
            "reuse_cluster",
            "skip_build",
            "skip_load",
            "skip_cleanup",
            "skip_preflight",
        ):
            if resolved.get(key) is None:
                resolved[key] = True

    # --k8s-kube-context implies remote existing-cluster mode
    if resolved.get("kube_context"):
        if resolved.get("runtime") is None or resolved.get("runtime") == "kind":
            resolved["runtime"] = "existing"
        for key in (
            "skip_build",
            "skip_load",
            "reuse_cluster",
            "skip_preflight",
            "skip_operator_deploy",
        ):
            if not resolved.get(key):
                resolved[key] = True
        if resolved.get("cluster") is None:
            resolved["cluster"] = resolved["kube_context"]
        # Allow pods to run on GPU nodes (which have NoSchedule taints on remote clusters)
        if not resolved.get("tolerate_gpu_nodes"):
            resolved["tolerate_gpu_nodes"] = True
    # Use stable name when reusing, random name otherwise
    if resolved.get("cluster") is None:
        if resolved.get("reuse_cluster"):
            resolved["cluster"] = "aiperf-pytest"
        else:
            # Under xdist, include worker_id so tests in same worker share the cluster
            worker_id = os.environ.get("PYTEST_XDIST_WORKER")
            resolved["cluster"] = _generate_cluster_name(worker_id)

    # Booleans that resolved to None should be False
    for key in (
        "quick",
        "skip_build",
        "skip_load",
        "skip_cleanup",
        "reuse_cluster",
        "skip_preflight",
        "stream_logs",
        "skip_operator_deploy",
        "tolerate_gpu_nodes",
        "allow_disruptive",
        "allow_toxiproxy",
        "operator_strict_preflight",
        "keep_cluster_on_failure",
        "kind_sized_job_pods",
    ):
        if resolved.get(key) is None:
            resolved[key] = False

    return K8sTestSettings(**resolved)


@asynccontextmanager
async def timed_operation(operation: str):
    """Context manager that logs timing information for an operation."""
    logger.info(f"[START] {operation}")
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[DONE] {operation} ({elapsed:.2f}s)")


def _configure_rich_logging() -> None:
    """Attach a log handler to the ``tests.kubernetes`` logger hierarchy.

    When stderr is a TTY, uses Rich for colourised, structured output.
    Otherwise falls back to a plain ``StreamHandler`` so log lines render
    correctly in CI, piped output, and non-interactive terminals.
    """
    k8s_logger = logging.getLogger("tests.kubernetes")

    if k8s_logger.handlers:
        return

    if _is_tty():
        from rich.logging import RichHandler

        handler: logging.Handler = RichHandler(
            level=logging.DEBUG,
            show_time=True,
            show_path=False,
            markup=False,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            log_time_format="%Y-%m-%d %H:%M:%S",
            omit_repeated_times=False,
        )
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    k8s_logger.addHandler(handler)
    k8s_logger.setLevel(logging.DEBUG)
    k8s_logger.propagate = False


def _is_chaos_invocation(config: pytest.Config) -> bool:
    """Return True when the pytest command targets the chaos suite."""
    return any(
        "tests/kubernetes/chaos" in str(arg) for arg in config.invocation_params.args
    )


def _explicit_test_paths(config: pytest.Config) -> list[str]:
    """Return existing paths from positional pytest arguments and node IDs."""
    paths: list[str] = []
    for arg in config.invocation_params.args:
        path = str(arg).split("::", 1)[0]
        if Path(path).exists():
            paths.append(path)
    return paths


def _is_chaos_common_only(config: pytest.Config) -> bool:
    """Return True for the hermetic chaos-adapter contract suite."""
    test_paths = _explicit_test_paths(config)
    return bool(test_paths) and all(
        "tests/kubernetes/chaos_common" in path for path in test_paths
    )


def pytest_configure(config: pytest.Config) -> None:
    """Configure pytest for kubernetes tests."""
    # Resolve and stash settings
    settings = _resolve_settings(config)
    config.stash[_SETTINGS_KEY] = settings

    tracker = _FailureTracker()
    config.stash[_FAILED_TESTS_KEY] = tracker.failed
    config.pluginmanager.register(tracker, "aiperf-k8s-failure-tracker")

    if _is_chaos_invocation(config) and getattr(config.option, "dist", None):
        config.option.dist = "loadgroup"

    # Skip local preflight when only GPU tests are being collected
    # (GPU tests run their own preflight in gpu/conftest.py).
    test_paths = _explicit_test_paths(config)
    gpu_only = test_paths and all("kubernetes/gpu" in p for p in test_paths)
    if (
        not gpu_only
        and not _is_chaos_common_only(config)
        and not settings.skip_preflight
    ):
        _run_preflight_checks(settings)


def pytest_sessionstart(session: pytest.Session) -> None:
    """Set up Rich logging after pytest has configured its log handlers."""
    _configure_rich_logging()


def _run_preflight_checks(settings: K8sTestSettings) -> None:
    """Run preflight checks to verify all prerequisites are available.

    This runs at pytest collection time and will fail fast with helpful
    error messages if prerequisites are missing.
    """
    import json
    import shutil
    import subprocess

    from tests.kubernetes.helpers.preflight import PreflightChecker

    runtime = settings.cluster_runtime

    # Remote cluster mode: skip local docker/kind/minikube checks
    if runtime is ClusterRuntime.EXISTING:
        return

    checker = PreflightChecker(
        title="KUBERNETES E2E TEST",
        skip_message=(
            "Use --k8s-skip-preflight or K8S_TEST_SKIP_PREFLIGHT=1 to skip "
            "(not recommended)."
        ),
    )
    checker.set_mode(runtime.value, cluster=settings.cluster)
    checker.start(total_steps=6)

    # Check for the runtime CLI (kind or minikube)
    if runtime is ClusterRuntime.KIND:
        c = checker.check("kind CLI")
        kind_path = shutil.which("kind")
        if kind_path:
            result = subprocess.run(
                ["kind", "version"],
                capture_output=True,
                text=True,
                check=False,
            )
            version = result.stdout.strip() if result.returncode == 0 else "unknown"
            c.pass_(f"{kind_path} ({version})")
        else:
            c.fail(
                "not found in PATH - install from https://kind.sigs.k8s.io/docs/user/quick-start/"
            )
    else:
        c = checker.check("minikube CLI")
        minikube_path = shutil.which("minikube")
        if minikube_path:
            result = subprocess.run(
                ["minikube", "version", "--short"],
                capture_output=True,
                text=True,
                check=False,
            )
            version = result.stdout.strip() if result.returncode == 0 else "unknown"
            c.pass_(f"{minikube_path} ({version})")
        else:
            c.fail(
                "not found in PATH - install from https://minikube.sigs.k8s.io/docs/start/"
            )

    c = checker.check("Docker daemon")
    docker_path = shutil.which("docker")
    result = (
        subprocess.run(
            [docker_path, "info"], capture_output=True, text=True, check=False
        )
        if docker_path
        else None
    )
    if result is None:
        c.fail("docker not found in PATH")
    elif result.returncode == 0:
        c.pass_("Docker daemon is responsive")
    else:
        c.fail("Docker daemon not running - start Docker first")

    c = checker.check("kubectl CLI")
    kubectl_path = shutil.which("kubectl")
    if kubectl_path:
        result = subprocess.run(
            ["kubectl", "version", "--client", "--output=yaml"],
            capture_output=True,
            text=True,
            check=False,
        )
        version = "unknown"
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "gitVersion:" in line:
                    version = line.split(":")[-1].strip()
                    break
        c.pass_(f"{kubectl_path} ({version})")
    else:
        c.fail("kubectl not found in PATH")

    c = checker.check("Helm CLI")
    helm_path = shutil.which("helm")
    if helm_path:
        result = subprocess.run(
            ["helm", "version", "--short"],
            capture_output=True,
            text=True,
            check=False,
        )
        version = result.stdout.strip() if result.returncode == 0 else "unknown"
        c.pass_(f"{helm_path} ({version})")
    else:
        c.fail("helm not found in PATH")

    c = checker.check(f"aiperf image ({settings.aiperf_image})")
    result = (
        subprocess.run(
            [docker_path, "image", "inspect", settings.aiperf_image],
            capture_output=True,
            text=True,
            check=False,
        )
        if docker_path
        else None
    )
    if result is None:
        c.fail("cannot inspect image because docker is not installed")
    elif result.returncode == 0:
        try:
            info = json.loads(result.stdout)
            size_mb = info[0].get("Size", 0) / (1024 * 1024)
            created = info[0].get("Created", "")
            # Check if image is stale (older than src/ directory)
            from datetime import datetime

            src_dir = Path(__file__).parent.parent.parent / "src"
            if src_dir.exists():
                newest_src = max(
                    f.stat().st_mtime
                    for f in src_dir.rglob("*.py")
                    if "__pycache__" not in str(f)
                )
                try:
                    image_time = datetime.fromisoformat(
                        created.replace("Z", "+00:00")
                    ).timestamp()
                    if newest_src > image_time:
                        action = (
                            "stale image reuse requested"
                            if settings.skip_build
                            else "image will be rebuilt"
                        )
                        c.pass_(
                            f"found ({size_mb:.1f} MB) but STALE — source files are newer than image. "
                            f"{action}."
                        )
                    else:
                        c.pass_(f"found ({size_mb:.1f} MB, up to date)")
                except (ValueError, TypeError):
                    c.pass_(f"found ({size_mb:.1f} MB)")
            else:
                c.pass_(f"found ({size_mb:.1f} MB)")
        except (json.JSONDecodeError, IndexError, KeyError):
            c.pass_("found")
    elif settings.skip_build:
        c.fail(f"not found - run: docker build -t {settings.aiperf_image} .")
    else:
        c.pass_("not found; image will be built before cluster setup")

    c = checker.check(f"mock server image ({settings.mock_server_image})")
    result = (
        subprocess.run(
            [docker_path, "image", "inspect", settings.mock_server_image],
            capture_output=True,
            text=True,
            check=False,
        )
        if docker_path
        else None
    )
    if result is None:
        c.fail("cannot inspect image because docker is not installed")
    elif result.returncode == 0:
        try:
            info = json.loads(result.stdout)
            size_mb = info[0].get("Size", 0) / (1024 * 1024)
            c.pass_(f"found ({size_mb:.1f} MB)")
        except (json.JSONDecodeError, IndexError, KeyError):
            c.pass_("found")
    elif settings.skip_build:
        c.fail(
            f"not found - run: docker build -f dev/deploy/Dockerfile.mock-server "
            f"-t {settings.mock_server_image} ."
        )
    else:
        c.pass_("not found; image will be built before cluster setup")

    checker.finish(error_cls=pytest.UsageError if not settings.skip_preflight else None)


_TEST_START_TIMES: dict[str, float] = {}
_test_console: Console | None = None
_test_total: int = 0
_test_completed: int = 0


def _get_test_console() -> Console | None:
    """Lazily create a shared Rich Console for test banners.

    Returns ``None`` when stderr is not a TTY (plain mode).
    """
    global _test_console  # noqa: PLW0603
    if not _is_tty():
        return None
    if _test_console is None:
        from rich.console import Console

        _test_console = Console(stderr=True)
    return _test_console


def pytest_collection_finish(session: pytest.Session) -> None:
    """Capture total test count after collection."""
    global _test_total  # noqa: PLW0603
    _test_total = len(session.items)


def pytest_runtest_logstart(nodeid: str, location: tuple) -> None:
    """Log a banner when a test starts."""
    _TEST_START_TIMES[nodeid] = time.perf_counter()
    short = nodeid.split("::")[-1]
    console = _get_test_console()
    if console is not None:
        from rich.rule import Rule

        console.print()
        console.print(
            Rule(f"[bold cyan]START[/]  [bold white]{short}[/]", style="cyan")
        )
        console.print(f"  [dim]{nodeid}[/]")
    else:
        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"START  {short}", file=sys.stderr)
        print(f"  {nodeid}", file=sys.stderr)


def pytest_runtest_logfinish(nodeid: str, location: tuple) -> None:
    """Log a banner when a test finishes."""
    global _test_completed  # noqa: PLW0603
    _test_completed += 1
    elapsed = time.perf_counter() - _TEST_START_TIMES.pop(nodeid, 0)
    short = nodeid.split("::")[-1]
    pct = (_test_completed / _test_total * 100) if _test_total else 0
    progress = f"[{_test_completed}/{_test_total}] {pct:.0f}%"
    console = _get_test_console()
    if console is not None:
        from rich.rule import Rule

        console.print()
        console.print(
            Rule(
                f"[bold green]DONE[/]  [bold white]{short}[/]  "
                f"[bold yellow]{elapsed:.2f}s[/]  [bold magenta]{progress}[/]",
                style="green",
            )
        )
        console.print()
    else:
        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"DONE  {short}  {elapsed:.2f}s  {progress}", file=sys.stderr)
        print(f"{'=' * 60}\n", file=sys.stderr)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Add k8s marker to all tests in this directory."""
    try:
        settings = _get_settings(config)
        allow_disruptive = settings.allow_disruptive
        allow_toxiproxy = settings.allow_toxiproxy
    except KeyError:
        allow_disruptive = False
        allow_toxiproxy = False

    skip_disruptive = pytest.mark.skip(
        reason="k8s_disruptive: makes cluster-wide mutations (CRD deletion, etc). "
        "Pass --k8s-allow-disruptive or set K8S_TEST_ALLOW_DISRUPTIVE=1 to enable."
    )
    skip_needs_toxiproxy = pytest.mark.skip(
        reason="k8s_needs_toxiproxy: requires toxiproxy infrastructure not available on this cluster. "
        "Pass --k8s-allow-toxiproxy or set K8S_TEST_ALLOW_TOXIPROXY=1 to enable."
    )

    for item in items:
        path = str(item.fspath)
        if "kubernetes" in path:
            item.add_marker(pytest.mark.k8s)
        if "tests/kubernetes/chaos" in path:
            item.add_marker(pytest.mark.xdist_group("kubernetes-chaos"))
            if "@kubernetes-chaos" not in item.nodeid:
                item._nodeid = f"{item.nodeid}@kubernetes-chaos"
        elif "tests/kubernetes" in path:
            # Non-chaos k8s tests must always run on the non-chaos worker so
            # they are never co-located with fault-injection tests that stress
            # the same kind cluster.
            item.add_marker(pytest.mark.xdist_group("kubernetes"))

        if item.get_closest_marker("k8s_disruptive") and not allow_disruptive:
            item.add_marker(skip_disruptive)
        if item.get_closest_marker("k8s_needs_toxiproxy") and not allow_toxiproxy:
            item.add_marker(skip_needs_toxiproxy)


@pytest.fixture(scope="package")
def k8s_settings(request: pytest.FixtureRequest) -> K8sTestSettings:
    """Resolved K8s test settings (package-scoped)."""
    return _get_settings(request.config)


@pytest.fixture(scope="package")
def project_root() -> Path:
    """Get the project root directory."""
    # Navigate up from tests/kubernetes/conftest.py
    return Path(__file__).parent.parent.parent


@pytest.fixture(scope="package")
def cluster_config(k8s_settings: K8sTestSettings) -> ClusterConfig:
    """Create cluster configuration."""
    return ClusterConfig(
        name=k8s_settings.cluster,
        runtime=k8s_settings.cluster_runtime,
        wait_timeout=120,
        node_image=k8s_settings.node_image,
        context_override=k8s_settings.kube_context,
    )


async def _capture_kind_node_image(
    cluster: LocalCluster, diagnostics_dir: str | None
) -> None:
    """Record the node image while its control-plane container still exists."""
    if not diagnostics_dir or cluster.runtime != ClusterRuntime.KIND:
        return
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "inspect",
            f"{cluster.name}-control-plane",
            "--format",
            "{{.Image}}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        except TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            return
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
    except OSError:
        return
    if proc.returncode != 0:
        return
    image_ref = stdout.decode("utf-8", errors="replace").strip()
    if (
        not image_ref
        or "\n" in image_ref
        or not all(char.isalnum() or char in "._/@:-" for char in image_ref)
    ):
        logger.warning("[diagnostics] ignoring malformed Kind node image reference")
        return
    out_dir = Path(diagnostics_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "node-image.txt").write_text(f"{image_ref}\n", encoding="utf-8")
    except OSError as exc:
        logger.warning(f"[diagnostics] node-image capture failed: {exc}")


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def local_cluster(
    cluster_config: ClusterConfig,
    k8s_settings: K8sTestSettings,
    tmp_path_factory: pytest.TempPathFactory,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[LocalCluster, None]:
    """Create and manage a local K8s cluster for the test package.

    Uses Kind by default (faster) or Minikube via --k8s-runtime=minikube.
    Package-scoped so the cluster is shared across all tests in the package.
    Use --k8s-reuse-cluster to keep an existing cluster.

    Under pytest-xdist, serialize creation with a file lock so only one worker
    creates the cluster; others reuse it.
    """
    from filelock import FileLock

    s = k8s_settings
    cluster = LocalCluster(config=cluster_config)

    if cluster.runtime == ClusterRuntime.EXISTING:
        logger.info(f"Using existing remote cluster context: {cluster.context}")
        yield cluster
        return

    root_tmp = tmp_path_factory.getbasetemp().parent
    lock_path = root_tmp / f".aiperf_cluster_{cluster.name}.lock"

    with FileLock(str(lock_path)):
        if await cluster.exists():
            # Verify the cluster is actually healthy; the kind registry can list
            # a cluster whose control-plane container is stopped, which causes
            # `kind load` to fail with "container is not running".
            if len(await cluster.get_nodes()) > 0:
                logger.info(f"Reusing existing cluster: {cluster.name}")
            else:
                logger.warning(
                    f"Cluster {cluster.name} exists but has no ready nodes "
                    f"(stale/stopped container); force-recreating."
                )
                await cluster.create(force=True)
        else:
            await cluster.create(force=not s.reuse_cluster)

    # Opt-in (--k8s-node-cpu-overcommit / K8S_TEST_NODE_CPU_OVERCOMMIT, 0
    # disables): local Kind nodes on small CI runners cannot admit the
    # operator's production-sized pod requests (one AIPerfJob wants ~6 CPUs
    # across its controller and worker pods; a 2-vCPU ubuntu-latest runner
    # cannot fit that beside kube-system, the mock server's 2000m request,
    # and the operator pod itself). Suites may opt into raising the nodes'
    # advertised CPU floor experimentally. CI explicitly keeps
    # K8S_TEST_NODE_CPU_OVERCOMMIT=0 and uses Kind-sized CPU requests: fake
    # capacity races kubelet admission and cannot guarantee scheduling.
    # Kubelet re-asserts real capacity on every node-status sync, so a daemon-thread
    # reconciler re-applies the patch on an interval — it must not be an
    # asyncio task on this fixture's package-scoped loop, which is
    # suspended for the entire duration of each function-scoped test loop.
    # Only fixture-managed Kind clusters are patched, and
    # apply_cpu_overcommit_sync additionally requires each node's
    # providerID to carry the kind:// locality marker before touching it.
    overcommit_reconciler: CpuOvercommitReconciler | None = None
    if cluster.runtime == ClusterRuntime.KIND and s.node_cpu_overcommit > 0:
        # Locality anchor: the allowlist comes from `kind get nodes`, which
        # queries the LOCAL Docker daemon by container label — never the
        # Kubernetes API of the context under test. A kubectl context
        # repointed at a remote Kind cluster would list the remote nodes,
        # which are not in this allowlist, so nothing gets patched. Without
        # a locally verifiable node set there is no safe patch.
        expected_nodes = await kind_cluster_node_names(cluster.name)
        if not expected_nodes:
            raise RuntimeError(
                f"--k8s-node-cpu-overcommit={s.node_cpu_overcommit} was "
                f"requested but 'kind get nodes --name {cluster.name}' found "
                "no local Kind nodes; cannot verify patch locality, refusing "
                "to fake capacity"
            )
        overcommit_reconciler = CpuOvercommitReconciler(
            cluster.context, s.node_cpu_overcommit, expected_nodes
        )
        # Eager apply must succeed: without it the first benchmark pods race
        # kubelet's next capacity re-assertion and may never schedule.
        await asyncio.to_thread(overcommit_reconciler.start)

    try:
        yield cluster
    finally:
        if overcommit_reconciler is not None:
            await asyncio.to_thread(overcommit_reconciler.stop)

    failures = _session_failures(request.config)
    keep_for_failure = s.keep_cluster_on_failure and bool(failures)

    # Failure diagnostics must be captured HERE, before the cluster delete
    # below: `kind delete cluster --kubeconfig …` prunes the context from the
    # workflow's isolated kubeconfig, so the CI workflow's diagnostics step —
    # which runs after pytest exits — collects nothing but
    # connection-refused to localhost:8080.
    # `kind export logs` in particular still finds terminated pods' container
    # logs on the node filesystem, but only while the cluster is alive.
    if s.diagnostics_dir and failures:
        try:
            await dump_cluster_diagnostics(
                context=cluster.context,
                out_dir=Path(s.diagnostics_dir) / "cluster-teardown",
                cluster_name=cluster.name
                if cluster.runtime == ClusterRuntime.KIND
                else None,
            )
        except Exception as exc:  # noqa: BLE001 — never fail teardown on diagnostics
            logger.warning(f"[diagnostics] cluster-teardown capture failed: {exc}")

    # Preserve the actual node image before a successful teardown deletes the
    # control-plane container. The workflow copies only this sanitized reference.
    try:
        await _capture_kind_node_image(cluster, s.diagnostics_dir)
    except Exception as exc:  # noqa: BLE001 — never fail teardown on diagnostics
        logger.warning(f"[diagnostics] node-image capture failed: {exc}")

    # Cleanup
    if not s.skip_cleanup and not s.reuse_cluster and not keep_for_failure:
        try:
            await cluster.delete()
        except RuntimeError as exc:
            # Docker occasionally refuses to kill kind containers on Linux
            # (containerd cgroup race). Force-remove the container so the next
            # test run can create a new cluster with the same name; without
            # this, `kind create cluster` silently reuses the dead container.
            logger.warning(
                f"[cleanup] cluster delete failed (stale Docker state): {exc}"
            )
            node_container = f"{cluster.name}-control-plane"
            try:
                proc = await asyncio.create_subprocess_exec(
                    "docker",
                    "rm",
                    "-f",
                    node_container,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.wait()
                logger.info(
                    f"[cleanup] force-removed Docker container: {node_container}"
                )
            except Exception as docker_exc:
                logger.warning(
                    f"[cleanup] docker rm -f {node_container} also failed: {docker_exc}"
                )
    elif keep_for_failure:
        logger.info(
            f"Keeping cluster after {len(failures)} failed test(s): {cluster.name} "
            "(the CI diagnostics step reads it; the workflow's always() teardown "
            "deletes it)"
        )
    else:
        logger.info(f"Keeping cluster: {cluster.name}")


@pytest.fixture(scope="package")
def kubectl(local_cluster: LocalCluster) -> KubectlClient:
    """Create kubectl client configured for the local cluster."""
    return KubectlClient(context=local_cluster.context)


@pytest_asyncio.fixture(scope="package", loop_scope="package", autouse=True)
async def _purge_stale_aiperf_resources(
    kubectl: KubectlClient,
    k8s_settings: K8sTestSettings,
    worker_namespace_suffix: str,
    operator_job_namespace: str,
    benchmark_namespace: str,
) -> AsyncGenerator[None, None]:
    """Aggressively purge any stale AIPerf resources from prior aborted runs.

    When pytest is killed mid-run, finalizers pin AIPerfJob CRs, JobSets, and
    their pods. Those zombies then starve subsequent runs of scheduling
    capacity and cause mysterious 120s kubectl timeouts. We clear them before
    anything else touches the cluster, but only when the cluster is being
    reused: a freshly created cluster has nothing to purge.
    """
    if not k8s_settings.reuse_cluster:
        yield
        return

    await _purge_reused_cluster_resources(
        kubectl, worker_namespace_suffix, operator_job_namespace, benchmark_namespace
    )

    yield


async def _purge_reused_cluster_resources(
    kubectl: KubectlClient,
    worker_namespace_suffix: str,
    operator_job_namespace: str,
    benchmark_namespace: str,
) -> None:
    """Remove stale workloads from namespaces owned by this pytest session.

    Uses operator_job_namespace (which includes the session UUID) to avoid
    touching namespaces owned by other concurrently-running pytest sessions.
    Also purges stale operator namespaces (>2h old) left by killed sessions.
    """

    async def _purge_ns(ns: str) -> None:
        # Strip operator finalizer first so the CR delete actually completes.
        for plural, singular in (
            ("aiperfjobs", "aiperfjob"),
            ("aiperfsweeps", "aiperfsweep"),
        ):
            workloads = await kubectl.run(
                "get",
                plural,
                "-n",
                ns,
                "-o",
                "jsonpath={.items[*].metadata.name}",
                check=False,
            )
            if workloads.returncode == 0 and workloads.stdout.strip():
                for name in workloads.stdout.strip().split():
                    await kubectl.run(
                        "patch",
                        singular,
                        name,
                        "-n",
                        ns,
                        "--type=json",
                        '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                        check=False,
                    )
        await kubectl.run(
            "delete",
            "aiperfjobs,aiperfsweeps,jobsets",
            "--all",
            "-n",
            ns,
            "--ignore-not-found",
            check=False,
        )
        pods = await kubectl.run(
            "get",
            "pods",
            "-n",
            ns,
            "-o",
            "jsonpath={.items[*].metadata.name}",
            check=False,
        )
        if pods.returncode == 0 and pods.stdout.strip():
            for name in pods.stdout.strip().split():
                if name.startswith(
                    ("aiperf-bench", "aiperf-benchmark", "aiperf-unreachable")
                ):
                    await kubectl.run(
                        "patch",
                        "pod",
                        name,
                        "-n",
                        ns,
                        "--type=json",
                        '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                        check=False,
                    )
            await kubectl.run(
                "delete",
                "pods",
                "-l",
                "jobset.sigs.k8s.io/jobset-name",
                "-n",
                ns,
                "--force",
                "--grace-period=0",
                "--ignore-not-found",
                check=False,
            )

    # Purge only this session's own namespaces. Never touch "default" or any
    # other shared namespace — other concurrently-running pytest sessions may
    # own resources there (see docstring).
    for ns in (benchmark_namespace, operator_job_namespace):
        await _purge_ns(ns)

    # Also clean up operator namespaces from dead pytest sessions
    # (killed sessions leave stale resources behind under their PID-suffixed ns).
    await _purge_dead_session_operator_namespaces(
        kubectl, worker_namespace_suffix, operator_job_namespace
    )
    # Also clean up benchmark namespaces from dead pytest sessions.
    await _purge_dead_session_benchmark_namespaces(
        kubectl, worker_namespace_suffix, benchmark_namespace
    )


async def _purge_dead_session_operator_namespaces(
    kubectl: KubectlClient,
    worker_namespace_suffix: str,
    current_operator_ns: str,
) -> None:
    """Delete operator job namespaces left by killed pytest sessions.

    Namespaces matching ``aiperf-jobs-{suffix}-{8-hex}`` that are older than
    2 hours are safe to purge — their session is definitely gone.  This avoids
    PID-based dead-session detection which is unreliable due to PID reuse and
    the fact that xdist worker PIDs do not survive into the namespace name
    unambiguously (os.getpid() % 100000 can collide with unrelated processes).
    """
    result = await kubectl.run(
        "get",
        "namespaces",
        "-o",
        "jsonpath={range .items[*]}{.metadata.name}{'\\t'}{.metadata.creationTimestamp}{'\\n'}{end}",
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return
    prefix = f"aiperf-jobs-{worker_namespace_suffix}-"
    now = time.time()
    stale_ttl_seconds = (
        1800  # 30 minutes — recent sessions are unlikely to still be running
    )
    for line in result.stdout.strip().splitlines():
        parts = line.strip().split("\t", 1)
        if len(parts) != 2:
            continue
        ns, created_ts = parts[0], parts[1]
        if ns == current_operator_ns or not ns.startswith(prefix):
            continue
        suffix_part = ns[len(prefix) :]
        # Only touch UUID-style namespaces (8 lowercase hex chars); leave old
        # PID-suffixed ones alone since those are 5-digit numeric.
        if len(suffix_part) != 8 or not all(
            c in "0123456789abcdef" for c in suffix_part
        ):
            continue
        try:
            import datetime

            dt = datetime.datetime.fromisoformat(created_ts.replace("Z", "+00:00"))
            age_seconds = now - dt.timestamp()
        except (ValueError, AttributeError):
            continue
        if age_seconds < stale_ttl_seconds:
            continue
        # Namespace is stale (>2h old) — purge it.
        await kubectl.run(
            "delete",
            "aiperfjobs,aiperfsweeps,jobsets",
            "--all",
            "-n",
            ns,
            "--ignore-not-found",
            check=False,
        )
        await kubectl.run(
            "delete",
            "namespace",
            ns,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )


async def _purge_dead_session_benchmark_namespaces(
    kubectl: KubectlClient,
    worker_namespace_suffix: str,
    current_benchmark_ns: str,
) -> None:
    """Delete benchmark namespaces left by killed pytest sessions.

    Namespaces matching ``aiperf-bench-{suffix}-{8-hex}`` older than 2 hours
    are safe to purge — their session is definitely gone.
    """
    result = await kubectl.run(
        "get",
        "namespaces",
        "-o",
        "jsonpath={range .items[*]}{.metadata.name}{'\\t'}{.metadata.creationTimestamp}{'\\n'}{end}",
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return
    prefix = f"aiperf-bench-{worker_namespace_suffix}-"
    now = time.time()
    stale_ttl_seconds = (
        1800  # 30 minutes — recent sessions are unlikely to still be running
    )
    for line in result.stdout.strip().splitlines():
        parts = line.strip().split("\t", 1)
        if len(parts) != 2:
            continue
        ns, created_ts = parts[0], parts[1]
        if ns == current_benchmark_ns or not ns.startswith(prefix):
            continue
        suffix_part = ns[len(prefix) :]
        # Only touch UUID-style namespaces (8 lowercase hex chars).
        if len(suffix_part) != 8 or not all(
            c in "0123456789abcdef" for c in suffix_part
        ):
            continue
        try:
            import datetime

            dt = datetime.datetime.fromisoformat(created_ts.replace("Z", "+00:00"))
            age_seconds = now - dt.timestamp()
        except (ValueError, AttributeError):
            continue
        if age_seconds < stale_ttl_seconds:
            continue
        # Namespace is stale (>2h old) — purge it.
        await kubectl.run(
            "delete",
            "aiperfjobs,aiperfsweeps,jobsets",
            "--all",
            "-n",
            ns,
            "--ignore-not-found",
            check=False,
        )
        await kubectl.run(
            "delete",
            "namespace",
            ns,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )


def _image_config(
    reference: str,
    *,
    dockerfile: str | None,
    build_context: Path,
) -> ImageConfig:
    """Create a build configuration that preserves a complete image reference."""
    name, tag = _split_image_reference(reference)
    return ImageConfig(
        name=name,
        tag=tag,
        dockerfile=dockerfile,
        build_context=build_context,
    )


def _split_image_reference(reference: str) -> tuple[str, str]:
    """Split an image reference while preserving registry ports."""
    last_slash = reference.rfind("/")
    last_colon = reference.rfind(":")
    if last_colon > last_slash:
        return reference[:last_colon], reference[last_colon + 1 :]
    return reference, "latest"


_DEFAULT_IMAGE_KEYS = ("aiperf", "mock-server")
_ORIGIN_IMAGE_KEY = "origin"


def _create_image_manager(
    project_root: Path,
    k8s_settings: K8sTestSettings,
) -> ImageManager:
    """Create an image manager from the resolved pytest image options."""
    return ImageManager(
        project_root=project_root,
        images={
            "aiperf": _image_config(
                k8s_settings.aiperf_image,
                dockerfile=None,
                build_context=project_root,
            ),
            "mock-server": _image_config(
                k8s_settings.mock_server_image,
                dockerfile="dev/deploy/Dockerfile.mock-server",
                build_context=project_root,
            ),
            "origin": _image_config(
                "aiperf-k8s-origin:latest",
                dockerfile="tests/kubernetes/fixtures/origin/Dockerfile",
                build_context=project_root,
            ),
        },
    )


@pytest.fixture(scope="package")
def image_manager(
    project_root: Path,
    k8s_settings: K8sTestSettings,
) -> ImageManager:
    """Create an image manager from the resolved pytest image options."""
    return _create_image_manager(project_root, k8s_settings)


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def built_images(
    image_manager: ImageManager,
    k8s_settings: K8sTestSettings,
    local_cluster: LocalCluster,
) -> ImageManager:
    """Build the default AIPerf and mock-server images.

    Origin is deliberately lazy; origin acceptance tests request origin_images.
    Use --k8s-skip-build to skip building (use existing images).
    """
    if local_cluster.runtime == ClusterRuntime.EXISTING:
        logger.info("Skipping image build (existing remote cluster)")
        return image_manager

    if k8s_settings.skip_build:
        missing = [
            key
            for key in _DEFAULT_IMAGE_KEYS
            if not await image_manager.image_exists(key)
        ]
        if missing:
            names = ", ".join(image_manager.get_image_name(k) for k in missing)
            logger.info(
                f"--k8s-skip-build set but missing images: {names}; building them"
            )
            for key in missing:
                await image_manager.build(key)
        else:
            logger.info("Skipping image build (--k8s-skip-build, all images exist)")
    else:
        for key in _DEFAULT_IMAGE_KEYS:
            await image_manager.build(key, force=True)

    return image_manager


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def loaded_images(
    local_cluster: LocalCluster,
    built_images: ImageManager,
    k8s_settings: K8sTestSettings,
    kubectl: KubectlClient,
) -> ImageManager:
    """Load the default images; origin_images loads origin on demand.

    Use --k8s-skip-load to skip loading (images already in cluster).
    Falls back to loading any images not found in the cluster.
    """
    loaded_any = False
    if k8s_settings.skip_load:
        missing = [
            key
            for key in _DEFAULT_IMAGE_KEYS
            if not await local_cluster.image_loaded(built_images.get_image_name(key))
        ]
        if missing:
            names = ", ".join(built_images.get_image_name(k) for k in missing)
            logger.info(
                f"--k8s-skip-load set but missing in cluster: {names}; loading them"
            )
            for key in missing:
                async with _IMAGE_LOAD_SEMAPHORE:
                    await local_cluster.load_image(built_images.get_image_name(key))
                loaded_any = True
        else:
            logger.info("Skipping image load (--k8s-skip-load, all images in cluster)")
    else:
        for image_key in _DEFAULT_IMAGE_KEYS:
            async with _IMAGE_LOAD_SEMAPHORE:
                await local_cluster.load_image(built_images.get_image_name(image_key))
            loaded_any = True

    await _ensure_cluster_api_ready_after_image_setup(kubectl, loaded_any=loaded_any)

    return built_images


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def origin_images(
    local_cluster: LocalCluster,
    loaded_images: ImageManager,
    k8s_settings: K8sTestSettings,
    kubectl: KubectlClient,
) -> ImageManager:
    """Build and load the origin image only for tests that request this fixture.

    Other Kubernetes suites share this conftest but do not prebuild the origin
    image. Keeping its setup out of the default loops preserves their existing
    --k8s-skip-build contract and avoids an unnecessary image import.
    """
    if local_cluster.runtime == ClusterRuntime.EXISTING:
        return loaded_images

    if not k8s_settings.skip_build:
        await loaded_images.build(_ORIGIN_IMAGE_KEY, force=True)
    elif not await loaded_images.image_exists(_ORIGIN_IMAGE_KEY):
        await loaded_images.build(_ORIGIN_IMAGE_KEY)

    loaded_any = False
    origin_name = loaded_images.get_image_name(_ORIGIN_IMAGE_KEY)
    if not k8s_settings.skip_load or not await local_cluster.image_loaded(origin_name):
        async with _IMAGE_LOAD_SEMAPHORE:
            await local_cluster.load_image(origin_name)
        loaded_any = True

    await _ensure_cluster_api_ready_after_image_setup(kubectl, loaded_any=loaded_any)
    return loaded_images


async def _ensure_cluster_api_ready_after_image_setup(
    kubectl: KubectlClient,
    *,
    loaded_any: bool,
) -> None:
    """Use a sustained readiness window only when image imports can load etcd."""
    if loaded_any:
        await _ensure_cluster_api_stable(kubectl)
        return
    await _ensure_cluster_api_stable(
        kubectl,
        stable_probes=1,
        max_probes=6,
        interval=2,
    )


async def _ensure_cluster_api_stable(
    kubectl: KubectlClient,
    *,
    stable_probes: int = 6,
    max_probes: int = 30,
    interval: float = 10,
) -> None:
    """Require sustained API and etcd readiness after large image imports."""
    consecutive = 0
    for _ in range(max_probes):
        result = await kubectl.run(
            "--request-timeout=10s",
            "get",
            "--raw=/readyz",
            check=False,
            timeout=15,
        )
        if result.returncode == 0:
            consecutive += 1
            if consecutive >= stable_probes:
                return
        else:
            consecutive = 0
        await asyncio.sleep(interval)

    raise RuntimeError("Kubernetes API did not remain ready for the test session")


async def _kind_recreate_strategy(
    kubectl: KubectlClient,
    deployment: str,
    namespace: str,
) -> None:
    """Have the controller terminate old pods before admitting replacements."""
    await kubectl.run(
        "patch",
        f"deployment/{deployment}",
        "--type=merge",
        '-p={"spec":{"strategy":{"type":"Recreate","rollingUpdate":null}}}',
        namespace=namespace,
        check=True,
    )


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def kind_cpu_budget(
    kubectl: KubectlClient,
    k8s_settings: K8sTestSettings,
) -> None:
    """Shrink an existing mock FIRST: its old 2000m can starve even JobSet.

    Both infrastructure fixtures depend on this preparation. Recreate waits for
    old pods to terminate, rather than surging a smaller pod beside them. No
    external/default-mode deployment is touched; opted-in reuse is disruptive.
    """
    if not k8s_settings.kind_sized_cluster:
        return
    existing = await kubectl.run(
        "get",
        "deployment",
        "aiperf-mock-server",
        "--ignore-not-found",
        "-o",
        "name",
        namespace="default",
        check=True,
    )
    if not existing.stdout.strip():
        return
    await _kind_recreate_strategy(kubectl, "aiperf-mock-server", "default")
    await kubectl.run(
        "set",
        "resources",
        "deployment/aiperf-mock-server",
        "--containers=mock-server",
        f"--requests=cpu={KIND_MOCK_CPU_REQUEST}",
        namespace="default",
        check=True,
    )
    ready = await kubectl.wait_for_rollout(
        "deployment",
        "aiperf-mock-server",
        namespace="default",
        timeout=120,
    )
    if not ready:
        raise RuntimeError("Kind-sized existing mock rollout failed")


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def jobset_controller(
    kubectl: KubectlClient,
    k8s_settings: K8sTestSettings,
    kind_cpu_budget: None,
) -> None:
    """Install the JobSet controller.

    This fixture is package-scoped and installs JobSet once per test package.
    When targeting a remote cluster (skip_operator_deploy=True), the controller
    is assumed to already be installed; we only verify it is ready.
    """
    if k8s_settings.skip_operator_deploy:
        await _ensure_jobset_controller_ready(kubectl)
        return

    # Skip re-installation if the controller is already running; re-applying the
    # manifests triggers admission webhooks from concurrently-installed components
    # (e.g. Kueue) that may not yet be fully ready, causing spurious failures.
    already_ready = await kubectl.wait_for_condition(
        "deployment",
        "jobset-controller-manager",
        "available",
        namespace="jobset-system",
        timeout=5,
    )
    if already_ready:
        if k8s_settings.kind_sized_cluster:
            await _size_kind_jobset_controller(kubectl)
        return

    version = k8s_settings.jobset_version
    async with timed_operation(f"Installing JobSet controller {version}"):
        url = JOBSET_CRD_URL_TEMPLATE.format(version=version)
        await kubectl.apply_server_side(url)
        # Recovery may restart an existing, unavailable 500m replica in reuse
        # mode. Select Recreate BEFORE that restart, not only before resizing:
        # two 500m replicas plus the other tenants cannot fit the 2000m node.
        if k8s_settings.kind_sized_cluster:
            await _kind_recreate_strategy(
                kubectl, "jobset-controller-manager", "jobset-system"
            )
        # Preserve first-install certificate-race recovery before resizing.
        await _ensure_jobset_controller_ready(kubectl)
        if k8s_settings.kind_sized_cluster:
            await _size_kind_jobset_controller(kubectl)


async def _size_kind_jobset_controller(kubectl: KubectlClient) -> None:
    """Reduce CPU shares without surging old and new replicas together."""
    await _kind_recreate_strategy(kubectl, "jobset-controller-manager", "jobset-system")
    await kubectl.run(
        "set",
        "resources",
        "deployment/jobset-controller-manager",
        "--containers=manager",
        f"--requests=cpu={KIND_JOBSET_CPU_REQUEST}",
        namespace="jobset-system",
        check=True,
    )
    ready = await kubectl.wait_for_rollout(
        "deployment",
        "jobset-controller-manager",
        namespace="jobset-system",
        timeout=120,
    )
    if not ready:
        raise RuntimeError("Kind-sized JobSet controller rollout failed")


async def _ensure_jobset_controller_ready(kubectl: KubectlClient) -> None:
    """Wait for JobSet, restarting once after its initial certificate race."""
    ready = await kubectl.wait_for_condition(
        "deployment",
        "jobset-controller-manager",
        "available",
        namespace="jobset-system",
        timeout=60,
    )
    if ready:
        return

    logger.warning(
        "JobSet controller did not become available; restarting once after "
        "certificate initialization"
    )
    await kubectl.run(
        "rollout",
        "restart",
        "deployment/jobset-controller-manager",
        namespace="jobset-system",
    )

    ready = await kubectl.wait_for_condition(
        "deployment",
        "jobset-controller-manager",
        "available",
        namespace="jobset-system",
        timeout=60,
    )
    if not ready:
        raise RuntimeError("JobSet controller did not become available after restart")


def _parse_node_selector(raw: str | None) -> dict[str, str]:
    """Parse ``key=value[,key=value]`` node-selector string into a dict."""
    if not raw:
        return {}
    result: dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if "=" in pair:
            k, _, v = pair.partition("=")
            result[k.strip()] = v.strip()
    return result


def _gpu_node_tolerations() -> list[dict]:
    """Return tolerations that allow pods to run on GPU nodes with standard cloud taints."""
    return [
        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"},
        {"key": "kubernetes.io/arch", "operator": "Exists", "effect": "NoSchedule"},
    ]


async def _copy_pull_secret_to_namespace(
    kubectl: KubectlClient, secret_name: str, target_namespace: str
) -> None:
    """Copy ``secret_name`` from any accessible namespace into ``target_namespace``."""
    import re

    existing = await kubectl.run(
        "get", "secret", secret_name, "-n", target_namespace, check=False
    )
    if existing.returncode == 0:
        logger.info(f"Pull secret {secret_name!r} already in {target_namespace!r}")
        return

    ns_list = await kubectl.run(
        "get", "namespaces", "-o", "jsonpath={.items[*].metadata.name}", check=False
    )
    if ns_list.returncode != 0:
        logger.warning(
            f"Cannot list namespaces; pull secret {secret_name!r} may be missing "
            f"in {target_namespace!r}"
        )
        return

    for ns in ns_list.stdout.strip().split():
        if ns == target_namespace:
            continue
        fetch = await kubectl.run(
            "get", "secret", secret_name, "-n", ns, "-o", "yaml", check=False
        )
        if fetch.returncode != 0:
            continue
        raw = fetch.stdout
        raw = re.sub(r"\n\s+namespace:.*", "", raw)
        raw = re.sub(r"\n\s+resourceVersion:.*", "", raw)
        raw = re.sub(r"\n\s+uid:.*", "", raw)
        raw = re.sub(r"\n\s+creationTimestamp:.*", "", raw)
        logger.info(
            f"Copying pull secret {secret_name!r} from {ns!r} → {target_namespace!r}"
        )
        try:
            await kubectl.apply(raw, namespace=target_namespace)
            return
        except RuntimeError as exc:
            logger.warning(f"Failed to copy pull secret from {ns!r}: {exc}")

    logger.warning(
        f"Pull secret {secret_name!r} not found in any namespace; image pull may fail"
    )


def _render_mock_server_manifest(
    template: str,
    image: str,
    pull_policy: str = "Never",
    pull_secret: str | None = None,
    node_selector: dict[str, str] | None = None,
    tolerations: list[dict] | None = None,
    kind_sized: bool = False,
) -> str:
    """Render the configured mock image and opt-in CPU scheduling share."""
    if any(character.isspace() for character in image):
        raise ValueError("Mock server image reference must not contain whitespace")
    image_line = "          image: aiperf-mock-server:latest"
    if template.count(image_line) != 1:
        raise RuntimeError("Mock server manifest does not contain its expected image")
    manifest = template.replace(image_line, f"          image: {image}")
    # Also patch the imagePullPolicy line just below the image line
    manifest = manifest.replace(
        "          imagePullPolicy: Never",
        f"          imagePullPolicy: {pull_policy}",
    )
    if pull_secret:
        # Inject imagePullSecrets into the pod spec after the containers block ends
        secret_block = f"      imagePullSecrets:\n        - name: {pull_secret}\n"
        manifest = manifest.replace(
            "      containers:\n",
            f"{secret_block}      containers:\n",
            1,
        )
    if node_selector:
        ns_lines = "      nodeSelector:\n"
        for k, v in node_selector.items():
            ns_lines += f"        {k}: {v}\n"
        manifest = manifest.replace(
            "      containers:\n",
            f"{ns_lines}      containers:\n",
            1,
        )
    if tolerations:
        tol_lines = "      tolerations:\n"
        for t in tolerations:
            tol_lines += "        - "
            first = True
            for k, v in t.items():
                if first:
                    tol_lines += f"{k}: {v}\n"
                    first = False
                else:
                    tol_lines += f"          {k}: {v}\n"
        manifest = manifest.replace(
            "      containers:\n",
            f"{tol_lines}      containers:\n",
            1,
        )
    if kind_sized:
        documents = list(yaml.safe_load_all(manifest))
        mocks = [
            container
            for document in documents
            if document and document.get("kind") == "Deployment"
            for container in document["spec"]["template"]["spec"]["containers"]
            if container["name"] == "mock-server"
        ]
        if len(mocks) != 1:
            raise RuntimeError(
                "Expected exactly one mock-server container for Kind sizing"
            )
        mocks[0]["resources"]["requests"]["cpu"] = KIND_MOCK_CPU_REQUEST
        deployment = next(d for d in documents if d and d.get("kind") == "Deployment")
        deployment["spec"]["strategy"] = {"type": "Recreate", "rollingUpdate": None}
        manifest = yaml.safe_dump_all(documents, sort_keys=False)
    return manifest


async def _mock_server_deployment_is_healthy(
    kubectl: KubectlClient,
    expected_image: str,
    expected_cpu: str | None = None,
) -> bool:
    """Require the configured image and any explicitly requested CPU sizing."""
    projection = (
        "jsonpath={.status.availableReplicas}{'|'}"
        "{.spec.template.spec.containers[?(@.name=='mock-server')].image}"
    )
    if expected_cpu is not None:
        projection += "{'|'}{.spec.template.spec.containers[?(@.name=='mock-server')].resources.requests.cpu}"
    deployment = await kubectl.run(
        "get",
        "deployment",
        "aiperf-mock-server",
        "-n",
        "default",
        "-o",
        projection,
        check=False,
    )
    if deployment.returncode != 0:
        return False
    available, _, deployed = deployment.stdout.strip().partition("|")
    deployed_image, _, deployed_cpu = deployed.partition("|")
    return (
        available not in ("", "0")
        and deployed_image == expected_image
        and (expected_cpu is None or deployed_cpu == expected_cpu)
    )


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def mock_server(
    kubectl: KubectlClient,
    kind_cpu_budget: None,
    loaded_images: ImageManager,
    project_root: Path,
    k8s_settings: K8sTestSettings,
    tmp_path_factory: pytest.TempPathFactory,
    worker_id: str,
) -> AsyncGenerator[None, None]:
    """Deploy the mock LLM server.

    Package-scoped; under xdist, serialize deployment via filelock so only
    one worker deploys while the rest wait for readiness.
    """
    from filelock import FileLock

    root_tmp = tmp_path_factory.getbasetemp().parent
    lock_path = root_tmp / ".aiperf_mock_server_install.lock"
    flag_path = root_tmp / ".aiperf_mock_server_ready"

    async def _is_healthy() -> bool:
        return await _mock_server_deployment_is_healthy(
            kubectl,
            k8s_settings.mock_server_image,
            expected_cpu=(
                KIND_MOCK_CPU_REQUEST if k8s_settings.kind_sized_cluster else None
            ),
        )

    with FileLock(str(lock_path)):
        cluster_has_mock = await _is_healthy()
        if flag_path.exists() and not cluster_has_mock:
            flag_path.unlink(missing_ok=True)
        already_healthy = cluster_has_mock
        if already_healthy:
            logger.info(f"[{worker_id}] Reusing existing healthy mock server")
            flag_path.touch()
        else:
            async with timed_operation("Deploying mock LLM server"):
                # Ensure pull secret exists in default namespace for mock server pods.
                if k8s_settings.image_pull_secret:
                    await _copy_pull_secret_to_namespace(
                        kubectl, k8s_settings.image_pull_secret, "default"
                    )
                manifest_path = project_root / "dev" / "deploy" / "mock-server.yaml"
                manifest_template = safe_read_template_path(str(manifest_path))
                if manifest_template is None:
                    raise RuntimeError(
                        f"Unable to read mock server manifest: {manifest_path}"
                    )
                manifest = _render_mock_server_manifest(
                    manifest_template,
                    k8s_settings.mock_server_image,
                    pull_policy=k8s_settings.image_pull_policy,
                    pull_secret=k8s_settings.image_pull_secret,
                    node_selector=_parse_node_selector(k8s_settings.job_node_selector),
                    tolerations=(
                        _gpu_node_tolerations()
                        if k8s_settings.tolerate_gpu_nodes
                        else None
                    ),
                    kind_sized=k8s_settings.kind_sized_cluster,
                )

                await kubectl.apply(manifest)

                success = await kubectl.wait_for_rollout(
                    "deployment",
                    "aiperf-mock-server",
                    namespace="default",
                    timeout=120,
                )

                if not success:
                    raise RuntimeError("Mock server deployment failed")
            flag_path.touch()

    yield

    # Cleanup mock server (skip when reusing cluster so subsequent pytest
    # invocations avoid the ~30s redeploy cost).
    if not k8s_settings.skip_cleanup and not k8s_settings.reuse_cluster:
        async with timed_operation("Cleaning up mock server"):
            await kubectl.delete(
                "deployment", "aiperf-mock-server", namespace="default"
            )
            await kubectl.delete("service", "aiperf-mock-server", namespace="default")


@pytest.fixture(scope="package")
def k8s_ready(
    local_cluster: LocalCluster,
    loaded_images: ImageManager,
    jobset_controller: None,
    mock_server: None,
    operator_ready: None,
) -> LocalCluster:
    """Ensure all Kubernetes infrastructure is ready.

    This fixture combines all package-level setup:
    - Local cluster created (Kind or Minikube)
    - Images built and loaded
    - JobSet controller installed
    - Mock server deployed
    - AIPerf operator deployed (CRD + controller)

    Use this fixture when you need everything ready for benchmark tests.
    """
    return local_cluster


@pytest.fixture(scope="session")
def worker_id(request: pytest.FixtureRequest) -> str:
    """Fallback worker_id fixture for non-xdist runs.

    pytest-xdist provides a session-scoped ``worker_id`` fixture when running
    under ``-n <N>``; when running without xdist that fixture is absent and
    any conftest helper depending on it errors out. Provide a default so the
    targeted failure-rerun path works without xdist.
    """
    return getattr(request.config, "workerinput", {}).get("workerid", "master")


@pytest.fixture(scope="session")
def worker_namespace_suffix(worker_id: str) -> str:
    """Per-xdist-worker suffix used to build isolated namespaces."""
    return worker_id.replace("_", "-").lower()


@pytest.fixture(scope="session")
def _session_uuid() -> str:
    """Unique 8-char hex token for per-session namespace isolation.

    Using a UUID instead of a PID avoids false-positive dead-session detection:
    PIDs mod 100000 can collide with unrelated processes, causing a concurrent
    session's operator namespace to be incorrectly purged mid-run.
    """
    return uuid.uuid4().hex[:8]


@pytest.fixture(scope="session")
def benchmark_namespace(worker_namespace_suffix: str, _session_uuid: str) -> str:
    """Per-session namespace used by BenchmarkDeployer (xdist + session isolation).

    Includes a session UUID so concurrent pytest sessions cannot purge each
    other's live benchmarks via _ensure_clean_namespace in BenchmarkDeployer.
    """
    return f"aiperf-bench-{worker_namespace_suffix}-{_session_uuid}"


@pytest.fixture(scope="session")
def operator_job_namespace(worker_namespace_suffix: str, _session_uuid: str) -> str:
    """Per-session namespace used for AIPerfJob CRs.

    Includes a session UUID so concurrent pytest sessions cannot
    purge each other's live jobs via _purge_stale_aiperf_resources.
    """
    return f"aiperf-jobs-{worker_namespace_suffix}-{_session_uuid}"


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def _cleanup_session_namespaces(
    request: pytest.FixtureRequest,
    benchmark_namespace: str,
    operator_job_namespace: str,
) -> AsyncGenerator[None, None]:
    """Delete per-session namespaces at teardown to prevent cluster accumulation.

    Each test session creates UUID-suffixed namespaces (aiperf-bench-gw0-{uuid} and
    aiperf-jobs-gw0-{uuid}).  Without this fixture, reused-cluster runs accumulate
    many orphaned namespaces that backlog the GC controller and destabilize the
    jobset-controller's leader election heartbeat.

    Reads K8sTestSettings via request.config (session-level) to avoid a scope
    mismatch with the package-scoped ``k8s_settings`` fixture.
    """
    yield

    s = _get_settings(request.config)
    if not s.reuse_cluster:
        return  # Cluster will be deleted anyway

    # Derive the kubectl context without depending on package-scoped fixtures.
    if s.kube_context:
        context = s.kube_context
    elif s.runtime == "kind":
        context = f"kind-{s.cluster}"
    else:
        return  # Cannot determine context for this runtime

    kubectl = KubectlClient(context=context)
    for ns in (benchmark_namespace, operator_job_namespace):
        # Delete all workload resources so the jobset-controller stops reconciling
        # them.  We do NOT delete the namespace here — namespace deletion triggers
        # an API-server GC cascade that can crash the jobset-controller's leader
        # election.  Empty namespaces cause zero reconciliation load; the startup
        # stale-purge (_purge_dead_session_*_namespaces) deletes them on the next
        # test run, before any new tests start.
        await kubectl.run(
            "delete",
            "aiperfjobs,aiperfsweeps,jobsets,jobs",
            "--all",
            "-n",
            ns,
            "--ignore-not-found",
            check=False,
        )
        # Force-terminate any remaining pods so they don't hold finalizers that
        # block the next test from using the same namespace name.
        await kubectl.run(
            "delete",
            "pods",
            "--all",
            "-n",
            ns,
            "--ignore-not-found",
            "--grace-period=1",
            check=False,
        )


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def benchmark_deployer(
    kubectl: KubectlClient,
    project_root: Path,
    k8s_ready: LocalCluster,
    k8s_settings: K8sTestSettings,
    benchmark_namespace: str,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[BenchmarkDeployer, None]:
    """Create a benchmark deployer.

    This fixture is package-scoped and manages benchmark lifecycle.
    """
    deployer = BenchmarkDeployer(
        kubectl=kubectl,
        project_root=project_root,
        default_image=k8s_settings.aiperf_image,
        default_namespace=benchmark_namespace,
        default_timeout=k8s_settings.benchmark_timeout,
        default_image_pull_secrets=(
            [k8s_settings.image_pull_secret] if k8s_settings.image_pull_secret else []
        ),
        image_pull_policy=k8s_settings.image_pull_policy,
        default_tolerations=_gpu_node_tolerations()
        if k8s_settings.tolerate_gpu_nodes
        else None,
    )

    yield deployer

    # Cleanup all deployments. A finalizer failure produces its teardown
    # report only after ALL finalizers finish (pytest runs the whole stack
    # first), so record it now: the cluster teardown's dump/keep decisions
    # run later and must see the session as failed.
    if not k8s_settings.skip_cleanup:
        try:
            await deployer.cleanup_all()
        except Exception:
            _record_failure(request.config, "benchmark-deployer-cleanup")
            raise


# ============================================================================
# Function-scoped fixtures for individual tests
# ============================================================================


@pytest.fixture
def benchmark_config(k8s_settings: K8sTestSettings) -> BenchmarkConfig:
    """Create a default benchmark configuration."""
    return BenchmarkConfig(
        concurrency=5,
        request_count=50,
        warmup_request_count=5,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations()
        if k8s_settings.tolerate_gpu_nodes
        else None,
    )


@pytest.fixture
def small_benchmark_config(k8s_settings: K8sTestSettings) -> BenchmarkConfig:
    """Create a small/fast benchmark configuration for quick tests."""
    return BenchmarkConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations()
        if k8s_settings.tolerate_gpu_nodes
        else None,
    )


@pytest.fixture
def large_benchmark_config(k8s_settings: K8sTestSettings) -> BenchmarkConfig:
    """Create a larger benchmark configuration for stress tests."""
    return BenchmarkConfig(
        concurrency=10,
        request_count=200,
        warmup_request_count=10,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations()
        if k8s_settings.tolerate_gpu_nodes
        else None,
    )


@pytest_asyncio.fixture
async def deployed_benchmark(
    benchmark_deployer: BenchmarkDeployer,
    benchmark_config: BenchmarkConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[BenchmarkResult, None]:
    """Deploy a benchmark and wait for completion (function-scoped).

    Use this when you need a fresh benchmark for each test.
    For read-only tests, use deployed_small_benchmark_module instead.
    """
    result = await benchmark_deployer.deploy(
        config=benchmark_config,
        wait_for_completion=True,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result

    # Cleanup is handled by benchmark_deployer fixture


@pytest_asyncio.fixture
async def deployed_small_benchmark(
    benchmark_deployer: BenchmarkDeployer,
    small_benchmark_config: BenchmarkConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[BenchmarkResult, None]:
    """Deploy a small benchmark for quick tests (function-scoped).

    Use this when you need a fresh benchmark for each test.
    For read-only tests, use deployed_small_benchmark_module instead.
    """
    result = await benchmark_deployer.deploy(
        config=small_benchmark_config,
        wait_for_completion=True,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result


# Module-scoped benchmark fixtures for faster test runs
# Use these when tests only READ from the benchmark result


@pytest.fixture(scope="module")
def small_benchmark_config_module(k8s_settings: K8sTestSettings) -> BenchmarkConfig:
    """Module-scoped small benchmark configuration."""
    return BenchmarkConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        tolerations=_gpu_node_tolerations()
        if k8s_settings.tolerate_gpu_nodes
        else None,
    )


@pytest_asyncio.fixture(scope="module", loop_scope="package")
async def deployed_small_benchmark_module(
    benchmark_deployer: BenchmarkDeployer,
    small_benchmark_config_module: BenchmarkConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[BenchmarkResult, None]:
    """Deploy a small benchmark shared across tests in a module.

    This is much faster for tests that only need to read benchmark results.
    The benchmark is deployed once per test module and reused.
    """
    result = await benchmark_deployer.deploy(
        config=small_benchmark_config_module,
        wait_for_completion=True,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result


# ============================================================================
# Utility fixtures
# ============================================================================


@pytest.fixture
def assert_metrics():
    """Factory fixture for asserting benchmark metrics."""

    def _assert_metrics(
        result: BenchmarkResult,
        min_throughput: float | None = None,
        max_latency: float | None = None,
        expected_request_count: int | None = None,
        max_error_count: int = 0,
    ) -> None:
        """Assert benchmark metrics meet expectations.

        Args:
            result: Benchmark result to check.
            min_throughput: Minimum request throughput (req/s).
            max_latency: Maximum average latency (ms).
            expected_request_count: Expected number of completed requests.
            max_error_count: Maximum allowed error count.
        """
        assert result.success, f"Benchmark failed: {result.error_message}"
        assert result.metrics is not None, "No metrics collected"

        if min_throughput is not None:
            assert result.metrics.request_throughput is not None
            assert result.metrics.request_throughput >= min_throughput, (
                f"Throughput {result.metrics.request_throughput} < {min_throughput}"
            )

        if max_latency is not None:
            assert result.metrics.request_latency_avg is not None
            assert result.metrics.request_latency_avg <= max_latency, (
                f"Latency {result.metrics.request_latency_avg} > {max_latency}"
            )

        if expected_request_count is not None:
            assert result.metrics.request_count == expected_request_count, (
                f"Request count {result.metrics.request_count} != {expected_request_count}"
            )

        assert result.metrics.error_count <= max_error_count, (
            f"Error count {result.metrics.error_count} > {max_error_count}"
        )

    return _assert_metrics


@pytest.fixture
def get_pod_logs(kubectl: KubectlClient):
    """Factory fixture for getting pod logs."""

    async def _get_logs(
        result: BenchmarkResult,
        container: str = "controller",
        tail: int | None = 100,
    ) -> str:
        """Get logs from a benchmark pod.

        Args:
            result: Benchmark result.
            container: Container name (default: the native controller).
            tail: Number of lines to tail.

        Returns:
            Log content.
        """
        controller_pod = result.controller_pod
        if not controller_pod:
            return ""

        return await kubectl.get_logs(
            controller_pod.name,
            container=container,
            namespace=result.namespace,
            tail=tail,
        )

    return _get_logs


# ============================================================================
# Operator-specific fixtures
# ============================================================================


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def operator_deployer(
    kubectl: KubectlClient,
    project_root: Path,
    loaded_images: ImageManager,
    jobset_controller: None,
    k8s_settings: K8sTestSettings,
    operator_job_namespace: str,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[OperatorDeployer, None]:
    """Create an operator deployer (package-scoped).

    This fixture sets up the CRD but does NOT deploy the operator automatically.
    Use operator_ready fixture for tests that need the operator running.
    """
    deployer = OperatorDeployer(
        kubectl=kubectl,
        project_root=project_root,
        operator_image=k8s_settings.aiperf_image,
        default_job_namespace=operator_job_namespace,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secret=k8s_settings.image_pull_secret,
        operator_namespace=k8s_settings.operator_namespace,
        strict_preflight=k8s_settings.operator_strict_preflight,
        kind_sized_job_pods=k8s_settings.kind_sized_job_pods,
        diagnostics_dir=k8s_settings.diagnostics_dir,
    )

    # Skip CRD install when using an existing remote cluster (CRDs already present)
    if not k8s_settings.skip_operator_deploy:
        async with timed_operation("Installing AIPerfJob CRD"):
            await deployer.install_crd()

    # Ensure per-worker job namespace exists for xdist isolation.
    await kubectl.run("create", "namespace", operator_job_namespace, check=False)

    # Copy pull secret into the job namespace so pods can pull registry images.
    if k8s_settings.image_pull_secret:
        await _copy_pull_secret_to_namespace(
            kubectl, k8s_settings.image_pull_secret, operator_job_namespace
        )

    yield deployer

    # Cleanup all jobs. A failure inside this finalizer produces no test
    # report, so record it before it propagates: later finalizers (the
    # cluster teardown's dump/keep decisions) must still see the session as
    # failed.
    try:
        await deployer.cleanup_all()
    except Exception:
        _record_failure(request.config, "operator-deployer-cleanup")
        raise


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def operator_ready(
    operator_deployer: OperatorDeployer,
    mock_server: None,
    k8s_settings: K8sTestSettings,
    tmp_path_factory: pytest.TempPathFactory,
    worker_id: str,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[OperatorDeployer, None]:
    """Ensure operator is deployed and ready (package-scoped).

    Under pytest-xdist, serialize deployment with a file lock so only one
    worker installs the operator; the rest wait for it to become healthy.
    """
    from filelock import FileLock

    root_tmp = tmp_path_factory.getbasetemp().parent
    lock_path = root_tmp / ".aiperf_operator_install.lock"
    flag_path = root_tmp / ".aiperf_operator_ready"

    with FileLock(str(lock_path)):
        # Always verify against the live cluster — a stale flag file from a
        # previous session whose cluster was torn down must not trick us into
        # skipping deploy.
        cluster_has_operator = await operator_deployer.is_operator_healthy()
        if flag_path.exists() and not cluster_has_operator:
            flag_path.unlink(missing_ok=True)
        already_healthy = cluster_has_operator
        if already_healthy:
            if k8s_settings.kind_sized_cluster:
                # A ready old operator can still render oversized pod requests.
                # Reconcile and wait for the new serving revision before reuse.
                flag_path.unlink(missing_ok=True)
                await operator_deployer.reconcile_runtime_overrides()
            logger.info(f"[{worker_id}] Reusing existing healthy operator deployment")
            flag_path.touch()
        else:
            async with timed_operation("Deploying AIPerf operator"):
                await operator_deployer.deploy_operator()
            flag_path.touch()

    yield operator_deployer

    # Capture the operator's evidence BEFORE the uninstall below deletes its
    # pod: the CI workflow's diagnostics step runs after pytest exits, when
    # this fixture has already uninstalled the operator, so its per-pod log
    # collection found nothing. Only on failure and only when a diagnostics
    # dir is configured.
    if k8s_settings.diagnostics_dir and _session_failures(request.config):
        try:
            await dump_cluster_diagnostics(
                context=operator_deployer.kubectl.context,
                out_dir=Path(k8s_settings.diagnostics_dir) / "operator-teardown",
            )
        except Exception as exc:  # noqa: BLE001 — never fail teardown on diagnostics
            logger.warning(f"[diagnostics] operator-teardown capture failed: {exc}")

    if (
        not k8s_settings.skip_cleanup
        and not k8s_settings.reuse_cluster
        and not k8s_settings.skip_operator_deploy
    ):
        try:
            async with timed_operation("Uninstalling operator"):
                await operator_deployer.uninstall_operator()
        except Exception:
            # Destructive finalizer failure: no test report will carry it, so
            # record it before the remaining finalizers (job cleanup, cluster
            # teardown) make their keep/dump decisions.
            _record_failure(request.config, "operator-uninstall")
            raise


@pytest.fixture
def small_operator_config(k8s_settings: K8sTestSettings) -> AIPerfJobConfig:
    """Small configuration for quick operator tests."""
    return AIPerfJobConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        node_selector=_parse_node_selector(k8s_settings.job_node_selector),
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest.fixture
def large_operator_config(k8s_settings: K8sTestSettings) -> AIPerfJobConfig:
    """Larger configuration for cancellation and scaling tests."""
    return AIPerfJobConfig(
        concurrency=10,
        request_count=100,
        warmup_request_count=10,
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        node_selector=_parse_node_selector(k8s_settings.job_node_selector),
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest_asyncio.fixture
async def operator_deployed_job(
    operator_ready: OperatorDeployer,
    small_operator_config: AIPerfJobConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[OperatorJobResult, None]:
    """Deploy a job through the operator and wait for completion (function-scoped).

    Use this for tests that need a completed job.
    """
    result = await operator_ready.run_job(
        config=small_operator_config,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result

    # Cleanup is handled by operator_deployer fixture


@pytest.fixture(scope="module")
def small_operator_config_module(k8s_settings: K8sTestSettings) -> AIPerfJobConfig:
    """Module-scoped small operator configuration."""
    return AIPerfJobConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        node_selector=_parse_node_selector(k8s_settings.job_node_selector),
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest.fixture
def operator_audit_config(k8s_settings: K8sTestSettings):  # type: ignore[return]
    """OperatorAuditConfig built from the active K8sTestSettings.

    Injects the correct image, pull policy, pull secrets, and tolerations so
    audit tests use the same image as every other operator test.
    """
    from tests.kubernetes.audit.operator_runner import OperatorAuditConfig

    return OperatorAuditConfig(
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        node_selector=_parse_node_selector(k8s_settings.job_node_selector),
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
        operator_namespace=k8s_settings.operator_namespace,
    )


@pytest.fixture
def bare_pod_config(k8s_settings: K8sTestSettings):  # type: ignore[return]
    """BarePodConfig built from the active K8sTestSettings."""
    from tests.kubernetes.audit.bare_pod import BarePodConfig

    return BarePodConfig(
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        node_selector=_parse_node_selector(k8s_settings.job_node_selector),
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest_asyncio.fixture(scope="module", loop_scope="package")
async def operator_deployed_job_module(
    operator_ready: OperatorDeployer,
    small_operator_config_module: AIPerfJobConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[OperatorJobResult, None]:
    """Deploy a job through the operator (module-scoped for speed).

    Use this for read-only tests that need a completed job.
    """
    result = await operator_ready.run_job(
        config=small_operator_config_module,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result


# ============================================================================
# Helm-specific fixtures
# ============================================================================


@pytest.fixture(scope="module")
def helm_client(local_cluster: LocalCluster) -> HelmClient:
    """Create Helm client configured for the local cluster."""
    from tests.kubernetes.helpers.helm import HelmClient

    return HelmClient(kubecontext=local_cluster.context)


@pytest.fixture(scope="module")
def helm_values(k8s_settings: K8sTestSettings) -> HelmValues:
    """Default Helm values for testing."""

    return _create_helm_values(k8s_settings)


def _create_helm_values(k8s_settings: K8sTestSettings) -> HelmValues:
    """Build Helm values using the same configured AIPerf image that was loaded."""
    image_repository, image_tag = _split_image_reference(k8s_settings.aiperf_image)

    return HelmValues(
        image_repository=image_repository,
        image_tag=image_tag,
        image_pull_policy=k8s_settings.image_pull_policy,
        default_image=k8s_settings.aiperf_image,
        default_image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=(
            [k8s_settings.image_pull_secret] if k8s_settings.image_pull_secret else []
        ),
        storage_enabled=False,
    )


@pytest_asyncio.fixture(scope="module", loop_scope="package")
async def helm_deployer(
    kubectl: KubectlClient,
    helm_client: HelmClient,
    project_root: Path,
    loaded_images: ImageManager,
    jobset_controller: None,
    helm_values: HelmValues,
    operator_deployer: OperatorDeployer,
    worker_namespace_suffix: str,
    k8s_settings: K8sTestSettings,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[HelmDeployer, None]:
    """Create a Helm deployer (module-scoped).

    This fixture creates the HelmDeployer but does NOT install the chart automatically.
    Use helm_deployed fixture for tests that need the operator running.
    """
    from tests.kubernetes.helpers.helm import HelmDeployer

    # Install the helm-deployed operator into its OWN namespace so it does not
    # fight with the kubectl-deployed operator in aiperf-system (the
    # operator_ready fixture) and so xdist workers do not step on each other.
    helm_operator_namespace = f"aiperf-helm-{worker_namespace_suffix}"
    helm_job_namespace = f"aiperf-helm-jobs-{worker_namespace_suffix}"
    deployer = HelmDeployer(
        kubectl=kubectl,
        helm=helm_client,
        project_root=project_root,
        values=helm_values,
        operator_namespace=helm_operator_namespace,
        default_job_namespace=helm_job_namespace,
        kind_sized_job_pods=k8s_settings.kind_sized_job_pods,
    )
    await kubectl.run("create", "namespace", helm_operator_namespace, check=False)
    await kubectl.run("create", "namespace", helm_job_namespace, check=False)

    # Copy pull secret into both namespaces so image pulls succeed on remote clusters.
    if k8s_settings.image_pull_secret:
        await _copy_pull_secret_to_namespace(
            kubectl, k8s_settings.image_pull_secret, helm_operator_namespace
        )
        await _copy_pull_secret_to_namespace(
            kubectl, k8s_settings.image_pull_secret, helm_job_namespace
        )

    yield deployer

    # HelmDeployer suspends the package-scoped operator by removing its RBAC so
    # the two controllers cannot reconcile the same cluster-wide CR watches.
    # Tear down the Helm controller before restoring that shared operator.
    # Every failure in this destructive sequence is recorded immediately:
    # pytest reports teardown failures only after the whole finalizer stack
    # finishes, and the cluster teardown's dump/keep decisions must see them.
    try:
        try:
            await deployer.cleanup_all()
            if await deployer.is_installed():
                await deployer.uninstall_chart(wait=False)
        finally:
            if not await operator_deployer.is_operator_healthy():
                await operator_deployer.deploy_operator()
    except Exception:
        _record_failure(request.config, "helm-deployer-teardown")
        raise


@pytest_asyncio.fixture(scope="module", loop_scope="package")
async def helm_deployed(
    helm_deployer: HelmDeployer,
    mock_server: None,
    k8s_settings: K8sTestSettings,
    request: pytest.FixtureRequest,
) -> AsyncGenerator[HelmDeployer, None]:
    """Ensure operator is deployed via Helm and ready (module-scoped).

    Use this fixture for tests that need the Helm-deployed operator running.
    """
    async with timed_operation("Installing AIPerf operator via Helm"):
        await helm_deployer.install_chart()

    yield helm_deployer

    # Only clean up deployed jobs, NOT the Helm release.
    # The operator must persist across modules for tests that share
    # the package-scoped cluster.
    if not k8s_settings.skip_cleanup:
        try:
            await asyncio.wait_for(helm_deployer.cleanup_all(), timeout=120)
        except Exception as e:
            # Deliberately swallowed (cleanup must not mask test results), but
            # recorded so the cluster teardown still dumps/keeps evidence.
            _record_failure(request.config, "helm-job-cleanup")
            logger.warning(f"Job cleanup timed out: {e}")


@pytest.fixture
def small_helm_config(k8s_settings: K8sTestSettings) -> AIPerfJobConfig:
    """Small configuration for quick Helm tests."""
    return AIPerfJobConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest.fixture(scope="module")
def small_helm_config_module(k8s_settings: K8sTestSettings) -> AIPerfJobConfig:
    """Module-scoped small Helm configuration."""
    return AIPerfJobConfig(
        concurrency=2,
        request_count=10,
        warmup_request_count=2,
        image=k8s_settings.aiperf_image,
        image_pull_policy=k8s_settings.image_pull_policy,
        image_pull_secrets=[k8s_settings.image_pull_secret]
        if k8s_settings.image_pull_secret
        else [],
        tolerations=_gpu_node_tolerations() if k8s_settings.tolerate_gpu_nodes else [],
    )


@pytest_asyncio.fixture(scope="module", loop_scope="package")
async def helm_deployed_job_module(
    helm_deployed: HelmDeployer,
    small_helm_config_module: AIPerfJobConfig,
    k8s_settings: K8sTestSettings,
) -> AsyncGenerator[OperatorJobResult, None]:
    """Deploy a job through Helm-deployed operator (module-scoped for speed).

    Use this for read-only tests that need a completed job.
    """
    result = await helm_deployed.run_job(
        config=small_helm_config_module,
        timeout=k8s_settings.benchmark_timeout,
        stream_logs=k8s_settings.stream_logs,
    )

    yield result
