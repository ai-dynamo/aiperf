# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helm deployment helper for Kubernetes E2E tests."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import yaml

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE
from tests.kubernetes.helpers.cluster import _run_streaming
from tests.kubernetes.helpers.kubectl import KubectlClient, background_status
from tests.kubernetes.helpers.log_streamer import PodLogStreamer
from tests.kubernetes.helpers.operator import (
    KIND_JOB_POD_ENV,
    AIPerfJobConfig,
    AIPerfJobStatus,
    OperatorJobResult,
    wait_for_aiperf_crds_established,
)

logger = AIPerfLogger(__name__)


def _is_default_conversion(value: Any) -> bool:
    """True for the API server's default top-level CRD conversion stanza.

    apiextensions defaults an omitted top-level ``spec.conversion`` to
    ``{"strategy": "None"}`` (k8s.io/apiextensions-apiserver
    v1/defaults.go), which then serializes into API responses even though the
    chart manifest omits it entirely. Must only ever be applied to the CRD
    spec's top-level ``conversion`` key — a schema PROPERTY named
    ``conversion`` (e.g. ``{"type": "string"}``) is user schema content, not
    API defaulting.
    """
    return (
        isinstance(value, dict)
        and value.get("strategy") in (None, "None")
        and not value.get("webhook")
    )


def _normalize_crd_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Remove ONLY the API server's default top-level conversion stanza.

    Everything else — schema subtrees, nested properties (including any named
    ``conversion``), and null/default values inside schemas, which can carry
    meaning — is compared structurally by ``_crd_spec_values_equal`` (verbatim
    except for JSON numeric representation), so genuine drift cannot be masked
    by normalization.
    """
    if _is_default_conversion(spec.get("conversion")):
        return {k: v for k, v in spec.items() if k != "conversion"}
    return spec


_APISERVER_FLOAT64_SCHEMA_KEYS = frozenset({"maximum", "minimum", "multipleOf"})
"""JSONSchemaProps fields the API server routes through Go float64.

k8s.io/apiextensions-apiserver v1 types Maximum, Minimum and MultipleOf as
``*float64`` (ExclusiveMaximum/ExclusiveMinimum are bool in v1). The wire
consequence: a chart ``maximum: 1000.0`` is served back as ``1000``, and
``maximum: 18446744073709551615`` (u64 max) as ``1.8446744073709552e+19`` —
the float64 value 2^64, because 2^64-1 is not representable. Every other
numeric-looking schema field is either a Go integer type (served exactly) or
a raw-JSON field (``default``, ``enum``, ``example``) whose bytes are stored
verbatim, so under those keys an int/float split is GENUINE drift and must
fail closed.
"""

_APISERVER_RAW_JSON_SCHEMA_KEYS = frozenset({"default", "enum", "example"})
"""JSONSchemaProps fields the API server stores as verbatim raw JSON.

k8s.io/apiextensions-apiserver v1 types Default and Example as ``*JSON`` and
Enum as ``[]JSON`` (json.RawMessage): their bytes are kept exactly as
submitted, so a numeric representation split ANYWHERE beneath them —
including a nested key that happens to share a float64 field's name — is
genuine drift, not apiserver routing. Both the comparison
(``_crd_spec_values_equal``) and the diff rendering (``_crd_spec_diff_pair``)
therefore scope the float64 tolerance by schema POSITION: it is disabled for
the entire subtree under these keys.
"""


def _crd_spec_values_equal(
    live: Any,
    rendered: Any,
    key: str | None = None,
    _raw_json_subtree: bool = False,
) -> bool:
    """Structural equality tolerant ONLY of apiserver float64 number routing.

    Under ``maximum``/``minimum``/``multipleOf`` (see
    ``_APISERVER_FLOAT64_SCHEMA_KEYS``) an int may compare against a float by
    ``float(int) == float`` — precisely the conversion the API server
    performs, so it accepts only what the round-trip produces and still
    rejects 1000 vs 1000.5. Everywhere else numbers compare type-strictly:
    same-type numbers exactly (int 2^53 vs 2^53+1 stays drift), mixed
    int/float unequal. The tolerance is scoped by schema position, not by
    key name: under the raw-JSON fields (``default``/``enum``/``example``,
    see ``_APISERVER_RAW_JSON_SCHEMA_KEYS``), whose bytes the API server
    stores verbatim, the WHOLE subtree compares strictly, so a nested key
    coincidentally named ``maximum`` gets no tolerance.

    Booleans are never numbers (Python's bool subclasses int), list order is
    significant (``required``/``enum`` order is content), and dict keys must
    match exactly. An absurdly large int whose float64 conversion overflows
    compares UNEQUAL rather than raising, and the failure diff
    (``_crd_spec_diff_pair``) never raises either, so the guard always fails
    with a readable diff. Everything else compares by type and value.
    """
    if isinstance(live, bool) or isinstance(rendered, bool):
        return type(live) is type(rendered) and live == rendered
    if isinstance(live, (int, float)) and isinstance(rendered, (int, float)):
        if type(live) is type(rendered):
            return live == rendered
        if _raw_json_subtree or key not in _APISERVER_FLOAT64_SCHEMA_KEYS:
            return False
        try:
            return float(live) == float(rendered)
        except OverflowError:
            return False
    if isinstance(live, dict) and isinstance(rendered, dict):
        return live.keys() == rendered.keys() and all(
            _crd_spec_values_equal(
                live[child_key],
                rendered[child_key],
                child_key,
                _raw_json_subtree or child_key in _APISERVER_RAW_JSON_SCHEMA_KEYS,
            )
            for child_key in live
        )
    if isinstance(live, list) and isinstance(rendered, list):
        return len(live) == len(rendered) and all(
            _crd_spec_values_equal(live_item, rendered_item, None, _raw_json_subtree)
            for live_item, rendered_item in zip(live, rendered, strict=True)
        )
    return type(live) is type(rendered) and live == rendered


_INT64_JSON_RANGE = range(-(2**63), 2**64)
"""The integer range orjson (and the JSON the API server serves) can carry."""


def _crd_spec_diff_pair(
    live: Any,
    rendered: Any,
    key: str | None = None,
    _raw_json_subtree: bool = False,
) -> tuple[Any, Any]:
    """Render a (live, rendered) spec pair for the guard's failure diff.

    The rendering mirrors ``_crd_spec_values_equal`` exactly, so the diff
    shows precisely the differences the guard weighs:

    * the one pair shape the guard TOLERATES — a mixed int/float pair under
      the apiserver-float64 schema keys, outside any raw-JSON subtree, whose
      float64 forms are equal — renders both sides in that float64 form, so
      representation noise the guard ignores (``maximum: 1000`` vs
      ``1000.0``) never appears as a change;
    * everything the guard WEIGHS renders verbatim (type-strict), so a
      genuine drift — including an int/float split in a raw-JSON field like
      ``default`` — shows as itself and the diff can never come back empty;
    * structure mismatches (key sets, list lengths, container types) render
      verbatim on both sides.

    Never raises: numbers pass through ``_diff_safe_numbers``, so an int
    beyond orjson's 64-bit range renders as its decimal string, and an int
    whose float64 conversion overflows is by definition not a tolerated pair.
    """
    if (
        not _raw_json_subtree
        and key in _APISERVER_FLOAT64_SCHEMA_KEYS
        and not isinstance(live, bool)
        and not isinstance(rendered, bool)
        and isinstance(live, (int, float))
        and isinstance(rendered, (int, float))
        and type(live) is not type(rendered)
    ):
        try:
            live_float, rendered_float = float(live), float(rendered)
        except OverflowError:
            pass  # float64 cannot represent it: not a tolerated pair
        else:
            if live_float == rendered_float:
                return live_float, rendered_float
    if (
        isinstance(live, dict)
        and isinstance(rendered, dict)
        and live.keys() == rendered.keys()
    ):
        pairs = {
            child_key: _crd_spec_diff_pair(
                live[child_key],
                rendered[child_key],
                child_key,
                _raw_json_subtree or child_key in _APISERVER_RAW_JSON_SCHEMA_KEYS,
            )
            for child_key in live
        }
        return (
            {child_key: pair[0] for child_key, pair in pairs.items()},
            {child_key: pair[1] for child_key, pair in pairs.items()},
        )
    if (
        isinstance(live, list)
        and isinstance(rendered, list)
        and len(live) == len(rendered)
    ):
        pairs = [
            _crd_spec_diff_pair(live_item, rendered_item, None, _raw_json_subtree)
            for live_item, rendered_item in zip(live, rendered, strict=True)
        ]
        return [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    return _diff_safe_numbers(live), _diff_safe_numbers(rendered)


def _diff_safe_numbers(value: Any) -> Any:
    """``value`` verbatim, except ints outside orjson's 64-bit range.

    A chart-side YAML int can be arbitrary-precision (PyYAML) while orjson
    serializes only 64-bit ints, so an out-of-range int renders as its
    decimal string — the diagnostic diff is always produced instead of
    raising. Used for pairs the guard weighs (verbatim on purpose, so the
    diff shows the real values) and for subtrees whose structure already
    differs, where no pairwise walk is possible.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if value in _INT64_JSON_RANGE else str(value)
    if isinstance(value, dict):
        return {key: _diff_safe_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_diff_safe_numbers(item) for item in value]
    return value


def _operator_deployment_name(release_name: str) -> str:
    """The operator Deployment name the chart renders for a release.

    Mirrors the chart's fullname helper
    (deploy/helm/aiperf-operator/templates/_helpers.tpl, the
    ``aiperf-operator.fullname`` define): the release name verbatim when it
    already contains the chart name ``aiperf-operator``, otherwise
    ``<release>-aiperf-operator`` — with the helper's ``trunc 63 |
    trimSuffix "-"`` applied. The test fixtures never set
    ``fullnameOverride``/``nameOverride`` (verified: the values are empty in
    values.yaml and no ``--set`` installs them), so this derivation is exact.
    Chaos helm scenarios use release names like ``chaos-h1-<hex6>``, whose
    Deployment is ``chaos-h1-<hex6>-aiperf-operator`` — NOT the release name
    — so any kubectl targeting of the operator Deployment must go through
    this function rather than using the release name directly.
    """
    name = (
        release_name
        if "aiperf-operator" in release_name
        else f"{release_name}-aiperf-operator"
    )
    name = name[:63]
    if name.endswith("-"):
        name = name[:-1]
    return name


@dataclass
class HelmValues:
    """Helm values configuration for aiperf-operator chart."""

    image_repository: str = "aiperf"
    """Container image repository for the operator."""

    image_tag: str = "local"
    """Container image tag for the operator."""

    image_pull_policy: str = "Never"
    """Image pull policy for the operator pod."""

    operator_replicas: int = 1
    """Number of operator replicas."""

    operator_watch_namespaces: list[str] = field(default_factory=list)
    """Namespaces watched by the operator; empty watches the whole cluster."""

    benchmark_namespace: str = ""
    """Pre-existing namespace granted benchmark RBAC via benchmarkRbacNamespaces.

    The chart does not create namespaces, so there is no product-default value
    to fall back on: the caller must name a namespace it created itself.
    ``HelmDeployer`` fills this in from its ``default_job_namespace``. Empty
    means "grant no extra benchmark RBAC" and omits the --set entirely.
    """

    monitor_interval: str = "10.0"
    """Operator monitor polling interval in seconds."""

    monitor_initial_delay: str = "5.0"
    """Delay before first monitor poll in seconds."""

    storage_enabled: bool = False
    """Whether to enable persistent storage for results."""

    storage_size: str = "1Gi"
    """PVC size when storage is enabled."""

    default_image: str = "aiperf:local"
    """Default benchmark job container image."""

    default_image_pull_policy: str = "Never"
    """Default image pull policy for benchmark jobs."""

    resources_requests_cpu: str = "250m"
    """CPU request for the operator pod."""

    resources_requests_memory: str = "256Mi"
    """Memory request for the operator pod."""

    resources_limits_cpu: str = "500m"
    """CPU limit for the operator pod."""

    resources_limits_memory: str = "512Mi"
    """Memory limit for the operator pod."""

    image_pull_secrets: list[str] = field(default_factory=list)
    """imagePullSecrets names to inject into the operator pod."""

    controller_http_url_override: str = ""
    """Chaos-only controller HTTP base URL override."""

    apiserver_service_host_override: str = ""
    """Chaos-only KUBERNETES_SERVICE_HOST override for apiserver proxying."""

    apiserver_service_port_override: str = ""
    """Chaos-only KUBERNETES_SERVICE_PORT override for apiserver proxying."""

    apiserver_tls_server_name_override: str = ""
    """TLS server name used when apiserver traffic is routed through a proxy."""

    def to_set_args(self) -> list[str]:
        """Convert to helm --set arguments."""
        args = [
            f"image.repository={self.image_repository}",
            f"image.tag={self.image_tag}",
            f"image.pullPolicy={self.image_pull_policy}",
            f"operator.replicas={self.operator_replicas}",
            f"operator.env.monitorInterval={self.monitor_interval}",
            f"operator.env.monitorInitialDelay={self.monitor_initial_delay}",
            f"storage.enabled={str(self.storage_enabled).lower()}",
            f"storage.size={self.storage_size}",
            f"defaults.image={self.default_image}",
            f"defaults.imagePullPolicy={self.default_image_pull_policy}",
            f"operator.resources.requests.cpu={self.resources_requests_cpu}",
            f"operator.resources.requests.memory={self.resources_requests_memory}",
            f"operator.resources.limits.cpu={self.resources_limits_cpu}",
            f"operator.resources.limits.memory={self.resources_limits_memory}",
        ]
        if self.benchmark_namespace:
            args.append(f"benchmarkRbacNamespaces[0]={self.benchmark_namespace}")
        args.extend(
            f"operator.watchNamespaces[{index}]={namespace}"
            for index, namespace in enumerate(self.operator_watch_namespaces)
        )
        args.extend(
            f"imagePullSecrets[{index}].name={secret}"
            for index, secret in enumerate(self.image_pull_secrets)
        )
        if self.controller_http_url_override:
            args.append(
                f"chaos.controllerHttpUrlOverride={self.controller_http_url_override}"
            )
        if self.apiserver_service_host_override:
            args.append(
                "chaos.apiserverServiceHostOverride="
                f"{self.apiserver_service_host_override}"
            )
        if self.apiserver_service_port_override:
            args.append(
                "chaos.apiserverServicePortOverride="
                f"{self.apiserver_service_port_override}"
            )
        if self.apiserver_tls_server_name_override:
            args.append(
                "chaos.apiserverTlsServerNameOverride="
                f"{self.apiserver_tls_server_name_override}"
            )
        return args


@dataclass
class HelmRelease:
    """Information about a Helm release."""

    name: str
    """Release name."""

    namespace: str
    """Namespace the release is deployed in."""

    chart_path: Path
    """Path to the Helm chart directory."""

    values: HelmValues
    """Helm values used for this release."""

    status: str = "unknown"
    """Current release status."""

    revision: int = 0
    """Release revision number."""


class HelmClient:
    """Client for interacting with Helm CLI."""

    def __init__(self, kubecontext: str | None = None) -> None:
        """Initialize Helm client.

        Args:
            kubecontext: Kubernetes context to use.
        """
        self.kubecontext = kubecontext

    async def _run(
        self,
        *args: str,
        check: bool = True,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run a helm command.

        Args:
            *args: Helm command arguments.
            check: Raise on non-zero exit code.
            capture_output: Capture stdout/stderr.

        Returns:
            Completed process result.
        """
        cmd = ["helm"]
        if self.kubecontext:
            cmd.extend(["--kube-context", self.kubecontext])
        cmd.extend(args)

        logger.debug(lambda cmd=cmd: f"Running: {' '.join(cmd)}")

        if capture_output:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        else:
            proc = await asyncio.create_subprocess_exec(*cmd)

        stdout_bytes, stderr_bytes = await proc.communicate()

        stdout = stdout_bytes.decode() if stdout_bytes else ""
        stderr = stderr_bytes.decode() if stderr_bytes else ""

        result = subprocess.CompletedProcess(
            args=cmd,
            returncode=proc.returncode or 0,
            stdout=stdout,
            stderr=stderr,
        )

        if check and result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, cmd, stdout, stderr)

        return result

    async def install(
        self,
        release_name: str,
        chart_path: Path,
        namespace: str,
        values: HelmValues | None = None,
        wait: bool = True,
        timeout: str = "5m",
        create_namespace: bool = True,
    ) -> None:
        """Install a Helm chart.

        Args:
            release_name: Name of the release.
            chart_path: Path to the chart directory.
            namespace: Target namespace.
            values: Helm values to set.
            wait: Wait for resources to be ready.
            timeout: Timeout for wait.
            create_namespace: Create namespace if it doesn't exist.
        """
        args = [
            "install",
            release_name,
            str(chart_path),
            "--namespace",
            namespace,
        ]

        if create_namespace:
            args.append("--create-namespace")

        if wait:
            args.extend(["--wait", "--timeout", timeout])

        if values:
            for set_arg in values.to_set_args():
                args.extend(["--set", set_arg])

        logger.info(f"Installing Helm release: {release_name} in {namespace}")
        cmd = ["helm"]
        if self.kubecontext:
            cmd.extend(["--kube-context", self.kubecontext])
        cmd.extend(args)
        await _run_streaming(cmd, "HELM", f"Failed to install {release_name}")

    async def upgrade(
        self,
        release_name: str,
        chart_path: Path,
        namespace: str,
        values: HelmValues | None = None,
        wait: bool = True,
        timeout: str = "5m",
    ) -> None:
        """Upgrade a Helm release.

        Args:
            release_name: Name of the release.
            chart_path: Path to the chart directory.
            namespace: Target namespace.
            values: Helm values to set.
            wait: Wait for resources to be ready.
            timeout: Timeout for wait.
        """
        args = [
            "upgrade",
            release_name,
            str(chart_path),
            "--namespace",
            namespace,
        ]

        if wait:
            args.extend(["--wait", "--timeout", timeout])

        if values:
            for set_arg in values.to_set_args():
                args.extend(["--set", set_arg])

        logger.info(f"Upgrading Helm release: {release_name}")
        cmd = ["helm"]
        if self.kubecontext:
            cmd.extend(["--kube-context", self.kubecontext])
        cmd.extend(args)
        await _run_streaming(cmd, "HELM", f"Failed to upgrade {release_name}")

    async def uninstall(
        self,
        release_name: str,
        namespace: str,
        wait: bool = True,
        ignore_not_found: bool = True,
    ) -> None:
        """Uninstall a Helm release.

        Args:
            release_name: Name of the release.
            namespace: Namespace of the release.
            wait: Wait for resources to be deleted.
            ignore_not_found: Don't error if release doesn't exist.
        """
        args = ["uninstall", release_name, "--namespace", namespace]

        if wait:
            args.append("--wait")

        logger.info(f"Uninstalling Helm release: {release_name}")
        result = await self._run(*args, check=not ignore_not_found)

        if (
            result.returncode != 0
            and ignore_not_found
            and "not found" not in result.stderr.lower()
        ):
            raise subprocess.CalledProcessError(
                result.returncode, result.args, result.stdout, result.stderr
            )

    async def get_release_status(self, release_name: str, namespace: str) -> str:
        """Get the status of a Helm release.

        Args:
            release_name: Name of the release.
            namespace: Namespace of the release.

        Returns:
            Release status string.
        """
        result = await self._run(
            "status",
            release_name,
            "--namespace",
            namespace,
            "-o",
            "json",
            check=False,
        )
        if result.returncode != 0:
            return "not-found"

        try:
            data = orjson.loads(result.stdout)
            return data.get("info", {}).get("status", "unknown")
        except orjson.JSONDecodeError:
            return "unknown"

    async def list_releases(self, namespace: str | None = None) -> list[dict[str, Any]]:
        """List Helm releases.

        Args:
            namespace: Filter by namespace, or all if None.

        Returns:
            List of release info dicts.
        """
        args = ["list", "-o", "json"]
        if namespace:
            args.extend(["--namespace", namespace])
        else:
            args.append("--all-namespaces")

        result = await self._run(*args)

        try:
            return orjson.loads(result.stdout) or []
        except orjson.JSONDecodeError:
            return []

    async def template(
        self,
        release_name: str,
        chart_path: Path,
        namespace: str,
        values: HelmValues | None = None,
    ) -> str:
        """Render chart templates locally.

        Args:
            release_name: Name for the release.
            chart_path: Path to the chart directory.
            namespace: Target namespace.
            values: Helm values to set.

        Returns:
            Rendered YAML manifests.
        """
        args = [
            "template",
            release_name,
            str(chart_path),
            "--namespace",
            namespace,
        ]

        if values:
            for set_arg in values.to_set_args():
                args.extend(["--set", set_arg])

        result = await self._run(*args)
        return result.stdout


class HelmDeployer:
    """Manages Helm-based operator deployment and AIPerfJob lifecycle."""

    # Use a distinct release name from the kubectl-deployed operator so the
    # generated cluster-scoped resources (ClusterRole, ClusterRoleBinding)
    # have different names. Otherwise a helm test's CRB would clobber the
    # kubectl deploy's CRB and break cross-test RBAC checks.
    RELEASE_NAME = "aiperf-operator-helm"
    OPERATOR_NAMESPACE = DEFAULT_OPERATOR_NAMESPACE
    CRD_NAME = "aiperfjobs.aiperf.nvidia.com"

    def __init__(
        self,
        kubectl: KubectlClient,
        helm: HelmClient,
        project_root: Path,
        values: HelmValues | None = None,
        operator_namespace: str | None = None,
        default_job_namespace: str = "default",
        kind_sized_job_pods: bool = False,
    ) -> None:
        """Initialize Helm deployer.

        Args:
            kubectl: Kubectl client.
            helm: Helm client.
            project_root: Path to project root.
            values: Helm values for deployment.
            operator_namespace: Namespace for operator deployment. Defaults to
                OPERATOR_NAMESPACE. Use a unique namespace to avoid conflicts
                with the package-scoped OperatorDeployer.
            kind_sized_job_pods: When True, re-assert the KIND_JOB_POD_ENV
                job-pod requests on the operator Deployment after every
                install and upgrade (the chart has no values knob for them),
                so jobs run by this release's operator schedule on a small
                single-node Kind cluster. Mirrors OperatorDeployer's
                kind_sized_job_pods.
        """
        self.kubectl = kubectl
        self.helm = helm
        self.project_root = project_root
        self.chart_path = project_root / "deploy" / "helm" / "aiperf-operator"
        self.values = values or HelmValues()
        self._deployed_jobs: list[OperatorJobResult] = []
        self._release_installed = False
        self.default_job_namespace = default_job_namespace
        self.kind_sized_job_pods = kind_sized_job_pods
        self._scope_values(self.values)
        if operator_namespace:
            self.OPERATOR_NAMESPACE = operator_namespace

    def _scope_values(self, values: HelmValues) -> None:
        """Keep the test operator and its benchmark RBAC in its job namespace."""
        values.operator_watch_namespaces = [self.default_job_namespace]
        values.benchmark_namespace = self.default_job_namespace

    async def install_chart(self, wait: bool = True, timeout: str = "5m") -> None:
        """Install the aiperf-operator Helm chart.

        Idempotent: if a release already exists, it is uninstalled first.
        The package-scoped operator's RBAC is temporarily removed so two
        cluster-wide controllers cannot reconcile the same custom resources;
        the owning fixture restores that operator after this release exits.

        Args:
            wait: Wait for deployment to be ready.
            timeout: Timeout for wait.
        """
        logger.info(f"Installing Helm chart from {self.chart_path}")

        # Clean up any existing release for idempotent install
        if await self.is_installed():
            logger.info("Existing helm release found, uninstalling for clean install")
            await self.uninstall_chart(wait=False)
            await asyncio.sleep(3)

        # Clean up any non-helm resources that could conflict (PVCs, deployments, etc.)
        # Namespace-scoped resources
        await self.kubectl.run(
            "delete",
            "all,pvc,sa,roles,rolebindings",
            "--all",
            "-n",
            self.OPERATOR_NAMESPACE,
            check=False,
        )
        # Cluster-scoped resources from non-helm operator deployments
        for resource in ["clusterrole", "clusterrolebinding"]:
            await self.kubectl.run(
                "delete",
                resource,
                "aiperf-operator",
                check=False,
            )
        # Add Helm ownership metadata to ALL pre-existing resources that the
        # chart manages. The OperatorDeployer creates these via kubectl apply
        # (not helm), which leaves them without Helm metadata.
        # Rather than annotating each resource individually, render the chart
        # and annotate everything it would create.
        try:
            rendered = await self.helm.template(
                self.RELEASE_NAME,
                self.chart_path,
                self.OPERATOR_NAMESPACE,
                values=self.values,
            )
        except subprocess.CalledProcessError:
            rendered = ""
        if rendered:
            for doc in yaml.safe_load_all(rendered):
                if not doc or "kind" not in doc:
                    continue
                kind = doc["kind"]
                name = doc.get("metadata", {}).get("name", "")
                ns = doc.get("metadata", {}).get("namespace")
                if not name:
                    continue
                ns_args = ["-n", ns] if ns else []
                await self.kubectl.run(
                    "annotate",
                    kind.lower(),
                    name,
                    *ns_args,
                    "--overwrite",
                    f"meta.helm.sh/release-name={self.RELEASE_NAME}",
                    f"meta.helm.sh/release-namespace={self.OPERATOR_NAMESPACE}",
                    check=False,
                )
                await self.kubectl.run(
                    "label",
                    kind.lower(),
                    name,
                    *ns_args,
                    "--overwrite",
                    "app.kubernetes.io/managed-by=Helm",
                    check=False,
                )
        if rendered:
            # Helm 4 applies chart resources server-side and refuses to take
            # over fields owned by another field manager. The package-scoped
            # operator fixture pre-installs this chart's CRDs with kubectl
            # apply (manager kubectl-client-side-apply, release label
            # app.kubernetes.io/instance=aiperf-operator), so the install
            # below would fail with SSA conflicts on the CRD objects
            # (.metadata.labels.app.kubernetes.io/instance, .spec.versions).
            # Transfer field ownership to the "helm" manager for the CRD
            # objects only, re-applying the chart's own rendered CRDs with
            # the exact values helm is about to set. This is deliberately NOT
            # a release-wide `helm install --force-conflicts`: that would let
            # helm silently adopt stale field values on every resource in the
            # chart, while this only re-asserts the current chart's CRD
            # content under helm's ownership.
            crd_docs = [
                doc
                for doc in yaml.safe_load_all(rendered)
                if doc and doc.get("kind") == "CustomResourceDefinition"
            ]
            if crd_docs:
                await self._adopt_crds(crd_docs)
        await asyncio.sleep(3)

        await self.helm.install(
            self.RELEASE_NAME,
            self.chart_path,
            self.OPERATOR_NAMESPACE,
            values=self.values,
            wait=wait,
            timeout=timeout,
        )
        self._release_installed = True

        await self._wait_for_crd_established()
        await self._apply_kind_sized_job_pod_env()

    async def _apply_kind_sized_job_pod_env(self) -> None:
        """Re-assert the KIND_JOB_POD_ENV job-pod requests on the operator.

        The chart has no values knob for the AIPERF_K8S_* job-pod resource
        env, and helm install/upgrade re-renders the Deployment from the
        chart, dropping overrides set by an earlier patch — so this runs after
        BOTH install and upgrade. No-op unless kind_sized_job_pods is set;
        without it the isolated helm releases in the chaos helm scenarios
        render production-sized (~6.5Gi/job) pods that can never schedule on
        the ~8 GiB chaos CI runner.
        """
        if not self.kind_sized_job_pods:
            return
        deployment_name = _operator_deployment_name(self.RELEASE_NAME)
        await self.kubectl.run(
            "set",
            "env",
            f"deployment/{deployment_name}",
            *KIND_JOB_POD_ENV,
            "-n",
            self.OPERATOR_NAMESPACE,
            check=True,
        )
        await self.kubectl.wait_for_rollout(
            "deployment",
            deployment_name,
            namespace=self.OPERATOR_NAMESPACE,
            timeout=360,
        )

    async def _wait_for_crd_established(self, timeout: int = 60) -> None:
        """Wait for both AIPerf CRDs (AIPerfJob, AIPerfSweep) to be Established."""
        await wait_for_aiperf_crds_established(self.kubectl, timeout=timeout)

    async def _adopt_crds(self, crd_docs: list[dict[str, Any]]) -> None:
        """Force-adopt the chart's CRD objects into the helm field manager.

        Re-applies the chart's own rendered CRDs with server-side apply +
        force-conflicts so every field helm is about to set is already owned
        by the ``helm`` manager with the same value — the subsequent
        ``helm install`` finds nothing foreign-owned to conflict on.

        Drift guard: a live CRD whose ``spec`` differs from the chart's was
        not produced by this chart's own CRD install (only metadata ownership
        and labels legitimately differ after adoption), so overwriting it
        could silently replace a schema other consumers depend on. Specs are
        compared after stripping API-server defaulting noise (an omitted
        ``spec.conversion`` is stored as ``{"strategy": "None"}``; null fields
        are omitted) and ignoring JSON numeric representation (the API server
        round-trips schema numbers through Go float64: ``1000.0`` comes back
        as ``1000`` and u64-max ``18446744073709551615`` as
        ``1.8446744073709552e+19``; see ``_crd_spec_values_equal``), so a CRD
        installed from this exact chart compares equal. Real drift fails with
        a diff of the normalized specs rendered by ``_crd_spec_diff_pair``:
        tolerated int/float representation splits under the float64 keys
        render in the apiserver's float64 form (no noise), while every
        difference the guard actually weighs — including int/float splits in
        the verbatim raw-JSON fields — renders verbatim, so the diff shows
        exactly the weighed drift and can never come back empty. A genuinely
        missing CRD is the fresh-install case and adopts cleanly; a READ
        failure (RBAC, API error) is not proof of absence and fails closed.
        """
        for doc in crd_docs:
            name = doc.get("metadata", {}).get("name", "")
            if not name:
                continue
            existing = await self.kubectl.run(
                "get", "crd", name, "-o", "json", check=False
            )
            if existing.returncode != 0:
                if "NotFound" in existing.stderr:
                    continue  # genuinely absent — fresh install
                raise RuntimeError(
                    f"Cannot verify CRD {name} for safe adoption "
                    f"(kubectl get failed: {existing.stderr.strip()[:500]}); "
                    "refusing to force-adopt an unverified live schema"
                )
            live_spec = _normalize_crd_spec(
                orjson.loads(existing.stdout).get("spec") or {}
            )
            rendered_spec = _normalize_crd_spec(doc.get("spec") or {})
            if not _crd_spec_values_equal(live_spec, rendered_spec):
                live_display, rendered_display = _crd_spec_diff_pair(
                    live_spec, rendered_spec
                )
                diff = "\n".join(
                    difflib.unified_diff(
                        orjson.dumps(
                            live_display,
                            option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS,
                        )
                        .decode()
                        .splitlines(),
                        orjson.dumps(
                            rendered_display,
                            option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS,
                        )
                        .decode()
                        .splitlines(),
                        fromfile=f"live/{name}",
                        tofile=f"chart/{name}",
                        lineterm="",
                    )
                )
                raise RuntimeError(
                    f"Refusing to force-adopt CRD {name}: its live spec differs "
                    "from the chart's rendered spec (only metadata ownership "
                    "differences are expected after a fixture CRD install). "
                    f"Spec drift:\n{diff[:4000]}"
                )
        crd_manifest = "---\n".join(yaml.safe_dump(doc) for doc in crd_docs)
        await self.kubectl.apply_server_side_manifest(
            crd_manifest,
            field_manager="helm",
            force_conflicts=True,
        )
        logger.info(
            f"Adopted {len(crd_docs)} CRD(s) into the helm field manager "
            "(SSA force-conflicts scoped to CRD objects only, spec drift checked)"
        )

    async def upgrade_chart(
        self,
        values: HelmValues | None = None,
        wait: bool = True,
        timeout: str = "5m",
    ) -> None:
        """Upgrade the Helm release with new values.

        Args:
            values: New Helm values.
            wait: Wait for deployment to be ready.
            timeout: Timeout for wait.
        """
        use_values = values or self.values
        self._scope_values(use_values)
        await self.helm.upgrade(
            self.RELEASE_NAME,
            self.chart_path,
            self.OPERATOR_NAMESPACE,
            values=use_values,
            wait=wait,
            timeout=timeout,
        )
        if values:
            self.values = values
        await self._apply_kind_sized_job_pod_env()

    async def uninstall_chart(self, wait: bool = True) -> None:
        """Uninstall the Helm release."""
        logger.info("Uninstalling Helm release")
        await self.helm.uninstall(
            self.RELEASE_NAME,
            self.OPERATOR_NAMESPACE,
            wait=wait,
        )
        self._release_installed = False

    async def get_release_status(self) -> str:
        """Get the status of the Helm release."""
        return await self.helm.get_release_status(
            self.RELEASE_NAME, self.OPERATOR_NAMESPACE
        )

    async def is_installed(self) -> bool:
        """Check if the release exists in any state (deployed, failed, pending, etc.)."""
        status = await self.get_release_status()
        return status != "not-found"

    async def get_operator_logs(self, tail: int = 100) -> str:
        """Get operator logs.

        Args:
            tail: Number of lines to tail.

        Returns:
            Log content.
        """
        return await self.kubectl.get_logs(
            f"deployment/{_operator_deployment_name(self.RELEASE_NAME)}",
            namespace=self.OPERATOR_NAMESPACE,
            tail=tail,
        )

    async def create_job(
        self,
        config: AIPerfJobConfig,
        name: str | None = None,
        namespace: str | None = None,
    ) -> OperatorJobResult:
        """Create an AIPerfJob CR.

        Args:
            config: Job configuration.
            name: Job name (auto-generated if not provided).
            namespace: Target namespace. Defaults to the deployer's
                ``default_job_namespace`` so xdist workers stay isolated.

        Returns:
            OperatorJobResult with initial state.
        """
        import uuid

        if name is None:
            name = f"benchmark-{uuid.uuid4().hex[:8]}"
        if namespace is None:
            namespace = self.default_job_namespace

        manifest = config.to_cr_manifest(name, namespace)
        logger.info(f"Creating AIPerfJob {namespace}/{name}")

        await self.kubectl.apply(manifest)

        result = OperatorJobResult(
            namespace=namespace,
            job_name=name,
            config=config,
        )
        self._deployed_jobs.append(result)

        return result

    async def get_job_status(self, name: str, namespace: str) -> AIPerfJobStatus:
        """Get current status of an AIPerfJob.

        Args:
            name: Job name.
            namespace: Namespace.

        Returns:
            AIPerfJobStatus with current state.
        """
        data = await self.kubectl.get_json("aiperfjob", name, namespace=namespace)
        return AIPerfJobStatus.from_json(data)

    async def wait_for_job_completion(
        self,
        name: str,
        namespace: str,
        timeout: int = 300,
        poll_interval: int = 5,
    ) -> AIPerfJobStatus:
        """Wait for an AIPerfJob to reach terminal state.

        Args:
            name: Job name.
            namespace: Namespace.
            timeout: Timeout in seconds.
            poll_interval: Polling interval in seconds.

        Returns:
            Final job status.

        Raises:
            TimeoutError: If timeout exceeded.
        """
        start_time = asyncio.get_event_loop().time()

        while True:
            elapsed = asyncio.get_event_loop().time() - start_time

            if elapsed > timeout:
                status = await self.get_job_status(name, namespace)
                raise TimeoutError(
                    f"Timeout waiting for AIPerfJob {name} completion. "
                    f"Current phase: {status.phase}"
                )

            status = await self.get_job_status(name, namespace)

            if status.is_terminal:
                logger.info(f"AIPerfJob {name} reached terminal state: {status.phase}")
                return status

            logger.info(
                f"AIPerfJob {name}: phase={status.phase}, "
                f"workers={status.workers_ready}/{status.workers_total}, "
                f"elapsed={elapsed:.0f}s"
            )
            await asyncio.sleep(poll_interval)

    async def delete_job(self, name: str, namespace: str) -> None:
        """Delete an AIPerfJob CR.

        Args:
            name: Job name.
            namespace: Namespace.
        """
        logger.info(f"Deleting AIPerfJob {namespace}/{name}")
        await self.kubectl.delete("aiperfjob", name, namespace=namespace)

    async def run_job(
        self,
        config: AIPerfJobConfig,
        name: str | None = None,
        namespace: str | None = None,
        timeout: int = 300,
        stream_logs: bool = False,
    ) -> OperatorJobResult:
        """Create a job and wait for completion.

        Args:
            config: Job configuration.
            name: Job name (auto-generated if not provided).
            namespace: Target namespace.
            timeout: Timeout in seconds.
            stream_logs: If True, stream pod logs in the background.

        Returns:
            OperatorJobResult with final state.
        """
        start_time = asyncio.get_event_loop().time()

        result = await self.create_job(config, name, namespace)
        name = result.job_name
        namespace = result.namespace

        async with (
            PodLogStreamer(self.kubectl, namespace, prefix="HELM") as streamer,
            background_status(self.kubectl, namespace, label="HELM", interval=15),
        ):
            if stream_logs:
                streamer.watch()

            try:
                status = await self.wait_for_job_completion(name, namespace, timeout)
                result.status = status
                result.success = status.is_completed

                if status.is_failed:
                    result.error_message = status.error

            except TimeoutError as e:
                result.success = False
                result.error_message = str(e)
                result.status = await self.get_job_status(name, namespace)

        if result.status and result.status.jobset_name:
            with contextlib.suppress(Exception):
                result.jobset_status = await self.kubectl.get_jobset(
                    result.status.jobset_name, namespace
                )

            result.pods = await self.kubectl.get_pods(namespace)

        result.duration_seconds = asyncio.get_event_loop().time() - start_time

        return result

    async def cleanup_job(self, result: OperatorJobResult) -> None:
        """Clean up a job and its resources.

        Removes the AIPerfJob finalizer, the JobSet, and force-deletes any
        zombie benchmark pods so the next session starts on a clean cluster.
        """
        ns = result.namespace
        name = result.job_name
        try:
            await self.kubectl.run(
                "patch",
                "aiperfjob",
                name,
                "-n",
                ns,
                "--type=json",
                '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                check=False,
            )
            await self.kubectl.run(
                "delete",
                "aiperfjob",
                name,
                "-n",
                ns,
                "--ignore-not-found",
                check=False,
            )
            await self.kubectl.run(
                "delete",
                "jobsets",
                "--all",
                "-n",
                ns,
                "--ignore-not-found",
                check=False,
            )
            pods = await self.kubectl.run(
                "get",
                "pods",
                "-n",
                ns,
                "-l",
                "jobset.sigs.k8s.io/jobset-name",
                "-o",
                "jsonpath={.items[*].metadata.name}",
                check=False,
            )
            if pods.returncode == 0 and pods.stdout.strip():
                for pod in pods.stdout.strip().split():
                    await self.kubectl.run(
                        "patch",
                        "pod",
                        pod,
                        "-n",
                        ns,
                        "--type=json",
                        '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                        check=False,
                    )
                await self.kubectl.run(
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
        except Exception as e:
            logger.warning(f"Failed to delete job {name}: {e}")

    async def cleanup_all(self) -> None:
        """Clean up all deployed jobs in parallel."""
        if self._deployed_jobs:
            await asyncio.gather(*[self.cleanup_job(r) for r in self._deployed_jobs])
        self._deployed_jobs.clear()
