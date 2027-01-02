# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chart-rendering invariant tests for the aiperf-operator Helm chart.

These tests shell out to ``helm template`` and assert chart-output invariants
that are easy to miss in review because the chart YAML "looks right" while the
rendered Service/ServiceMonitor/Deployment combination silently breaks a
feature.

Specifically locks in:
- The results API base URL (``AIPERF_OPERATOR_BASE_URL``) is auto-templated
  from ``Release.Name`` + ``Release.Namespace`` + ``Values.resultsServer.port``.
- The Service exposes the metrics port when ``operator.metrics.port>0``,
  AND the ServiceMonitor scrapes ``port: metrics`` (not ``port: health``).

Each test is a pure ``helm template`` invocation; no kind cluster, no apply.
Runs as a unit test so a regression fails fast in pre-commit / CI.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jsonschema
import pytest
import yaml

CHART_PATH = Path(__file__).parents[3] / "deploy" / "helm" / "aiperf-operator"

# Release namespace used by `_helm_template` unless a test overrides it. Also the
# namespace benchmark RBAC lands in, since the chart owns none of its own.
DEFAULT_RENDER_NAMESPACE = "test-ns"


def _helm_available() -> bool:
    """Report whether the chart can be rendered here.

    Needs both the ``helm`` CLI and the chart itself (``deploy/helm/aiperf-operator``).
    """
    return shutil.which("helm") is not None and CHART_PATH.exists()


pytestmark = pytest.mark.skipif(
    not _helm_available(), reason="helm CLI not installed; chart-render tests skipped"
)


def _helm_template(
    *extra: str,
    namespace: str = DEFAULT_RENDER_NAMESPACE,
    release: str = "aiperf-operator",
) -> list[dict]:
    """Run ``helm template`` and return parsed YAML docs.

    Default release name is ``aiperf-operator`` (matches ``Chart.Name``) so
    the chart's ``fullname`` helper resolves to a clean ``aiperf-operator``
    instead of ``<release>-aiperf-operator``. Override per-test only when
    asserting fullname behavior under release-name divergence.

    ``--api-versions monitoring.coreos.com/v1`` is set so the ServiceMonitor
    template renders even on a stripped-down test environment without the
    Prometheus Operator CRDs.
    """
    cmd = [
        "helm",
        "template",
        release,
        str(CHART_PATH),
        "-n",
        namespace,
        "--api-versions",
        "monitoring.coreos.com/v1",
        *extra,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, check=False, env=os.environ.copy()
    )
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit={result.returncode}): {result.stderr}"
        )
    return [
        doc
        for doc in yaml.safe_load_all(result.stdout)
        if doc and isinstance(doc, dict)
    ]


def _find(docs: list[dict], kind: str, name: str) -> dict:
    """Return the first doc with matching kind+name; raise on miss."""
    for doc in docs:
        if doc.get("kind") == kind and doc.get("metadata", {}).get("name") == name:
            return doc
    available = [(d.get("kind"), d.get("metadata", {}).get("name")) for d in docs]
    raise AssertionError(f"{kind}/{name} not found in chart output. Got: {available}")


# ============================================================
# Benchmark namespace ownership and RBAC
# ============================================================


class TestBenchmarkNamespaceOwnership:
    """Namespace creation is always external while benchmark RBAC stays chart-owned.

    Benchmarks run in the release namespace and the chart emits no
    ``Namespace`` object at all, so installing the operator never provisions a
    namespace the user did not ask for and may not have rights to create.
    """

    def test_chart_creates_no_namespace_but_keeps_rbac_in_release_namespace(
        self,
    ) -> None:
        docs = _helm_template(namespace="team-benchmarks")

        assert [doc for doc in docs if doc.get("kind") == "Namespace"] == []

        role = _find(docs, "Role", "aiperf-operator-benchmark")
        role_binding = _find(docs, "RoleBinding", "aiperf-operator-benchmark")
        assert role["metadata"]["namespace"] == "team-benchmarks"
        assert role_binding["metadata"]["namespace"] == "team-benchmarks"

    def test_extra_rbac_namespaces_get_rbac_without_being_created(self) -> None:
        """The escape hatch grants RBAC in namespaces that must already exist."""
        docs = _helm_template(
            "--set",
            "benchmarkRbacNamespaces={vision-benchmarks}",
            namespace="team-benchmarks",
        )

        assert [doc for doc in docs if doc.get("kind") == "Namespace"] == []

        rbac_namespaces = {
            doc["metadata"]["namespace"]
            for doc in docs
            if doc.get("kind") in {"Role", "RoleBinding"}
            and doc.get("metadata", {}).get("name") == "aiperf-operator-benchmark"
        }
        assert rbac_namespaces == {"team-benchmarks", "vision-benchmarks"}


# ============================================================
# AIPERF_OPERATOR_BASE_URL auto-templated from Release identity
# ============================================================


class TestNativeEndpointProbeKnobs:
    """Accepted string values reach the environment inherited by native probes."""

    def test_operator_readiness_is_separate_from_liveness(self) -> None:
        docs = _helm_template()
        deploy = _find(docs, "Deployment", "aiperf-operator")
        pod = deploy["spec"]["template"]["spec"]
        operator = next(c for c in pod["containers"] if c["name"] == "operator")
        assert operator["livenessProbe"]["httpGet"]["path"] == "/healthz"
        assert operator["readinessProbe"]["httpGet"]["path"] == "/readyz"
        assert pod["terminationGracePeriodSeconds"] == 30
        assert deploy["spec"]["strategy"]["type"] == "Recreate"

    def test_operator_rejects_multiple_replicas_without_leader_election(self) -> None:
        with pytest.raises(AssertionError, match="replicas"):
            _helm_template("--set", "operator.replicas=2")

    @pytest.mark.parametrize(
        "overrides, expected",
        [
            ({}, {"TIMEOUT": "10.0", "DNS_RETRIES": "3", "DNS_RETRY_DELAY": "5.0"}),
            (
                {
                    "operator.env.endpointCheckTimeout": "30.0",
                    "operator.env.endpointCheckDnsRetries": "7",
                    "operator.env.endpointCheckDnsRetryDelay": "0.5",
                },
                {"TIMEOUT": "30.0", "DNS_RETRIES": "7", "DNS_RETRY_DELAY": "0.5"},
            ),
        ],
    )
    def test_deployment_forwards_native_probe_settings(
        self, overrides: dict, expected: dict
    ) -> None:
        args = [
            arg
            for key, value in overrides.items()
            for arg in ("--set-string", f"{key}={value}")
        ]
        docs = _helm_template(*args)
        deploy = _find(docs, "Deployment", "aiperf-operator")
        env = {
            item["name"]: item.get("value")
            for container in deploy["spec"]["template"]["spec"]["containers"]
            for item in container.get("env", [])
        }
        for suffix, value in expected.items():
            assert env[f"AIPERF_ENDPOINT_CHECK_{suffix}"] == value


class TestExtraEnvPassthrough:
    """``operator.extraEnv`` / ``resultsServer.extraEnv`` reach their container.

    The chart enumerates only a curated subset of the operator's environment;
    every other tunable in the environment-variables reference is set through
    this passthrough, which survives ``helm upgrade`` (a post-install
    ``kubectl set env`` would be reverted). The passthrough is opt-in and
    renders nothing by default.
    """

    def _containers(self, *args: str) -> dict[str, dict]:
        docs = _helm_template(*args)
        deploy = _find(docs, "Deployment", "aiperf-operator")
        return {
            container["name"]: container
            for container in deploy["spec"]["template"]["spec"]["containers"]
        }

    def test_default_install_renders_no_extra_env(self) -> None:
        containers = self._containers()
        for name in ("operator", "results-server"):
            assert "AIPERF_CLUSTER_NAME" not in {
                item["name"] for item in containers[name].get("env", [])
            }

    def test_operator_extra_env_reaches_the_operator_container(self) -> None:
        containers = self._containers(
            "--set-json",
            'operator.extraEnv=[{"name":"AIPERF_CLUSTER_NAME","value":"dgx-prod"}]',
        )
        env = {
            item["name"]: item.get("value") for item in containers["operator"]["env"]
        }
        assert env["AIPERF_CLUSTER_NAME"] == "dgx-prod"
        # The passthrough is per-container: the operator list does not leak
        # into the results-server container.
        results_env = {
            item["name"]: item.get("value")
            for item in containers["results-server"].get("env", [])
        }
        assert "AIPERF_CLUSTER_NAME" not in results_env

    def test_results_server_extra_env_reaches_the_results_server_container(
        self,
    ) -> None:
        containers = self._containers(
            "--set-json",
            'resultsServer.extraEnv=[{"name":"AIPERF_RESULTS_RETAIN_RUNS","value":"25"}]',
        )
        env = {
            item["name"]: item.get("value")
            for item in containers["results-server"]["env"]
        }
        assert env["AIPERF_RESULTS_RETAIN_RUNS"] == "25"
        operator_env = {
            item["name"]: item.get("value")
            for item in containers["operator"].get("env", [])
        }
        assert "AIPERF_RESULTS_RETAIN_RUNS" not in operator_env


class TestOperatorBaseUrlEnvInjection:
    """``AIPERF_OPERATOR_BASE_URL`` is auto-templated from chart values."""

    def test_default_install_uses_release_fullname_and_results_port(self) -> None:
        docs = _helm_template(namespace="aiperf-system")
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        env_by_name = {e["name"]: e["value"] for e in operator_container.get("env", [])}
        assert (
            env_by_name.get("AIPERF_OPERATOR_BASE_URL")
            == "http://aiperf-operator.aiperf-system:8081"
        )

    def test_custom_namespace_propagates(self) -> None:
        docs = _helm_template(namespace="perf-team-aiperf")
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        env_by_name = {e["name"]: e["value"] for e in operator_container.get("env", [])}
        assert (
            env_by_name.get("AIPERF_OPERATOR_BASE_URL")
            == "http://aiperf-operator.perf-team-aiperf:8081"
        )

    def test_fullname_override_propagates(self) -> None:
        docs = _helm_template("--set", "fullnameOverride=my-aiperf")
        deploy = _find(docs, "Deployment", "my-aiperf")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        env_by_name = {e["name"]: e["value"] for e in operator_container.get("env", [])}
        assert (
            env_by_name.get("AIPERF_OPERATOR_BASE_URL")
            == "http://my-aiperf.test-ns:8081"
        )

    def test_results_server_port_override_propagates(self) -> None:
        docs = _helm_template("--set", "resultsServer.port=9001")
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        env_by_name = {e["name"]: e["value"] for e in operator_container.get("env", [])}
        assert (
            env_by_name.get("AIPERF_OPERATOR_BASE_URL")
            == "http://aiperf-operator.test-ns:9001"
        )


class TestNoRuntimeUiOverride:
    """The operator UI is served only from the packaged static bundle."""

    def test_deployment_has_no_ui_override_runtime_plumbing(self) -> None:
        docs = _helm_template()
        deploy = _find(docs, "Deployment", "aiperf-operator")
        pod_spec = deploy["spec"]["template"]["spec"]
        assert "initContainers" not in pod_spec
        assert "ui-override" not in {v["name"] for v in pod_spec.get("volumes", [])}

        results_server = next(
            c for c in pod_spec["containers"] if c["name"] == "results-server"
        )
        env_names = {e["name"] for e in results_server.get("env", [])}
        volume_mount_names = {m["name"] for m in results_server.get("volumeMounts", [])}
        assert "AIPERF_DEV_UI_OVERRIDE_DIR" not in env_names
        assert "ui-override" not in volume_mount_names


# ============================================================
# Service / ServiceMonitor / NetworkPolicy metrics-port wiring
# ============================================================


class TestMetricsPortExposure:
    """The Service exposes the metrics port and the ServiceMonitor scrapes it,
    rather than ``port: health`` (8080), which serves no /metrics.
    """

    def test_service_exposes_metrics_port_by_default(self) -> None:
        docs = _helm_template()
        svc = _find(docs, "Service", "aiperf-operator")
        port_names = {p["name"]: p for p in svc["spec"]["ports"]}
        assert "metrics" in port_names, (
            f"Service missing 'metrics' port; got: {list(port_names)}"
        )
        assert port_names["metrics"]["port"] == 9090
        assert port_names["metrics"]["targetPort"] == "metrics"

    def test_service_omits_metrics_port_when_disabled(self) -> None:
        """Setting ``operator.metrics.port=0`` disables metrics; Service should
        not expose a port that isn't being listened on."""
        docs = _helm_template("--set", "operator.metrics.port=0")
        svc = _find(docs, "Service", "aiperf-operator")
        port_names = {p["name"] for p in svc["spec"]["ports"]}
        assert "metrics" not in port_names, (
            f"Service exposes metrics port even when disabled: {port_names}"
        )

    def test_deployment_omits_metrics_container_port_when_disabled(self) -> None:
        docs = _helm_template("--set", "operator.metrics.port=0")
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        port_names = {p["name"] for p in operator_container.get("ports", [])}
        assert "metrics" not in port_names

    def test_service_metrics_port_follows_override(self) -> None:
        docs = _helm_template("--set", "operator.metrics.port=9100")
        svc = _find(docs, "Service", "aiperf-operator")
        port_names = {p["name"]: p["port"] for p in svc["spec"]["ports"]}
        assert port_names["metrics"] == 9100

    def test_servicemonitor_scrapes_metrics_port_not_health(self) -> None:
        """ServiceMonitor scrapes ``port: metrics``, not ``port: health`` (the
        operator's healthz only, no /metrics)."""
        docs = _helm_template("--set", "serviceMonitor.enabled=true")
        sm = _find(docs, "ServiceMonitor", "aiperf-operator")
        endpoints = sm["spec"]["endpoints"]
        assert len(endpoints) == 1
        assert endpoints[0]["port"] == "metrics", (
            f"ServiceMonitor must scrape 'metrics', got '{endpoints[0]['port']}'"
        )
        assert endpoints[0]["path"] == "/metrics"

    def test_servicemonitor_omitted_when_metrics_disabled(self) -> None:
        docs = _helm_template(
            "--set",
            "serviceMonitor.enabled=true",
            "--set",
            "operator.metrics.port=0",
        )
        service_monitors = [doc for doc in docs if doc.get("kind") == "ServiceMonitor"]
        assert service_monitors == []

    def test_networkpolicy_allows_metrics_ingress(self) -> None:
        docs = _helm_template("--set", "networkPolicy.enabled=true")
        netpol = _find(docs, "NetworkPolicy", "aiperf-operator")
        all_ingress_ports = {
            p["port"]
            for rule in netpol["spec"]["ingress"]
            for p in rule.get("ports", [])
        }
        assert 9090 in all_ingress_ports, (
            f"NetworkPolicy ingress missing metrics port 9090; got: {all_ingress_ports}"
        )

    def test_networkpolicy_omits_metrics_when_disabled(self) -> None:
        docs = _helm_template(
            "--set",
            "networkPolicy.enabled=true",
            "--set",
            "operator.metrics.port=0",
        )
        netpol = _find(docs, "NetworkPolicy", "aiperf-operator")
        all_ingress_ports = {
            p["port"]
            for rule in netpol["spec"]["ingress"]
            for p in rule.get("ports", [])
        }
        assert 9090 not in all_ingress_ports, (
            "NetworkPolicy still allows 9090 ingress when metrics disabled"
        )


# ============================================================
# benchmarkRbacNamespaces propagates into NetworkPolicy
# ============================================================


class TestBenchmarkRbacNamespaceIngress:
    """``benchmarkRbacNamespaces`` (multi-tenant benchmark RBAC) must also be in
    the NetworkPolicy ingress allow-list, or sweep controllers in those
    namespaces cannot reach the operator's results-server.
    """

    def test_extra_benchmark_namespaces_in_ingress(self) -> None:
        docs = _helm_template(
            "--set",
            "networkPolicy.enabled=true",
            "--set",
            "benchmarkRbacNamespaces={team-a,team-b}",
        )
        netpol = _find(docs, "NetworkPolicy", "aiperf-operator")
        all_source_namespaces: set[str] = set()
        for rule in netpol["spec"]["ingress"]:
            for src in rule.get("from", []):
                ns = (
                    src.get("namespaceSelector", {})
                    .get("matchLabels", {})
                    .get("kubernetes.io/metadata.name")
                )
                if ns:
                    all_source_namespaces.add(ns)
        assert "team-a" in all_source_namespaces
        assert "team-b" in all_source_namespaces


# ============================================================
# helm-test pods cover BOTH HTTP surfaces
# ============================================================


class TestHelmTestCoverage:
    """The helm-test pods probe both the operator's :8080/healthz and the
    results-server API where every /api/v1/* route lives, and verify that both
    the AIPerfJob and AIPerfSweep CRDs are installed.
    """

    def test_health_test_probes_results_server_fastapi(self) -> None:
        docs = _helm_template()
        test_pod = _find(docs, "Pod", "aiperf-operator-test-health")
        args = test_pod["spec"]["containers"][0]["args"][0]
        assert "/api/v1/jobs" in args, (
            "helm-test must probe the results API, not just the operator health endpoint"
        )
        assert ":8080/healthz" in args, "operator health probe still required"

    def test_health_test_selector_targets_operator_component(self) -> None:
        docs = _helm_template()
        test_pod = _find(docs, "Pod", "aiperf-operator-test-health")
        args = test_pod["spec"]["containers"][0]["args"][0]
        assert "app.kubernetes.io/component=operator" in args

    def test_crd_test_covers_both_aiperfjob_and_aiperfsweep(self) -> None:
        docs = _helm_template()
        test_pod = _find(docs, "Pod", "aiperf-operator-test-crd")
        args = test_pod["spec"]["containers"][0]["args"][0]
        assert "aiperfjobs.aiperf.nvidia.com" in args
        assert "aiperfsweeps.aiperf.nvidia.com" in args


class TestClusterRolePrivileges:
    """ClusterRole grants only verbs the operator uses cluster-wide."""

    def test_serviceaccount_verbs_are_limited_to_create_and_reads(self) -> None:
        docs = _helm_template()
        cluster_role = _find(docs, "ClusterRole", "aiperf-operator")
        serviceaccount_rules = [
            rule
            for rule in cluster_role["rules"]
            if rule.get("apiGroups") == [""]
            and rule.get("resources") == ["serviceaccounts"]
        ]
        assert len(serviceaccount_rules) == 1
        assert set(serviceaccount_rules[0]["verbs"]) == {
            "create",
            "get",
            "list",
            "watch",
        }


# ============================================================
# AIPerfJob / AIPerfSweep CRD chart-default parity
# ============================================================


def _crd_spec_properties(docs: list[dict], crd_name: str) -> dict:
    """Return the openAPIV3Schema spec.properties map for a rendered CRD."""
    crd = _find(docs, "CustomResourceDefinition", crd_name)
    schema = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
    return schema["properties"]["spec"]["properties"]


class TestCrdChartDefaultParity:
    """Both CRDs must agree on the .Values-driven spec defaults.

    AIPerfJob and AIPerfSweep share the workload spec shape, so the
    defaults.image / defaults.imagePullPolicy substitutions must apply to both;
    otherwise a chart deployed with a custom image would give AIPerfSweep CRs
    the hardcoded nvcr.io:latest default silently.
    """

    BOTH_CRDS = ("aiperfjobs.aiperf.nvidia.com", "aiperfsweeps.aiperf.nvidia.com")

    def test_custom_image_repository_and_tag_propagate_to_both_crds(self) -> None:
        docs = _helm_template(
            "--set",
            "image.repository=example.com/custom/aiperf",
            "--set",
            "image.tag=v9.9.9",
        )
        for crd_name in self.BOTH_CRDS:
            props = _crd_spec_properties(docs, crd_name)
            assert props["image"]["default"] == "example.com/custom/aiperf:v9.9.9", (
                f"{crd_name} spec.image default must follow the chart image"
            )

    def test_defaults_image_override_propagates_to_both_crds(self) -> None:
        docs = _helm_template("--set", "defaults.image=ghcr.io/x/aiperf:dev")
        for crd_name in self.BOTH_CRDS:
            props = _crd_spec_properties(docs, crd_name)
            assert props["image"]["default"] == "ghcr.io/x/aiperf:dev"

    def test_defaults_image_pull_policy_propagates_to_both_crds(self) -> None:
        docs = _helm_template("--set", "defaults.imagePullPolicy=Always")
        for crd_name in self.BOTH_CRDS:
            props = _crd_spec_properties(docs, crd_name)
            assert props["imagePullPolicy"].get("default") == "Always"

    def test_unset_image_pull_policy_omits_default_on_both_crds(self) -> None:
        docs = _helm_template("--set", "defaults.imagePullPolicy=null")
        for crd_name in self.BOTH_CRDS:
            props = _crd_spec_properties(docs, crd_name)
            assert "default" not in props["imagePullPolicy"], (
                f"{crd_name} must defer imagePullPolicy to K8s when the chart "
                f"value is unset"
            )


# ============================================================
# serverMetricsDiscoveryNamespaces RoleBinding subjects
# ============================================================


class TestMetricsDiscoveryRoleBindingSubjects:
    """Cross-namespace discovery RoleBindings honor the entry's SA list.

    Plain string entries bind the benchmark namespaces' `default`
    ServiceAccount; the object form binds the listed
    ServiceAccounts instead so pods running under a custom
    podTemplate.serviceAccountName are not silently denied 'pods: list'.
    The benchmark namespace subject is the release namespace.
    """

    def test_plain_string_entry_binds_default_serviceaccount(self) -> None:
        docs = _helm_template(
            "--set", "serverMetricsDiscoveryNamespaces={dynamo-server}"
        )
        binding = _find(docs, "RoleBinding", "aiperf-operator-metrics-discovery")
        assert binding["metadata"]["namespace"] == "dynamo-server"
        assert {(s["name"], s["namespace"]) for s in binding["subjects"]} == {
            ("default", DEFAULT_RENDER_NAMESPACE)
        }

    def test_object_entry_binds_listed_serviceaccounts(self) -> None:
        docs = _helm_template(
            "--set",
            "serverMetricsDiscoveryNamespaces[0].namespace=dynamo-server",
            "--set",
            "serverMetricsDiscoveryNamespaces[0].serviceAccounts[0]=aiperf-bench",
            "--set",
            "serverMetricsDiscoveryNamespaces[0].serviceAccounts[1]=other-sa",
        )
        binding = _find(docs, "RoleBinding", "aiperf-operator-metrics-discovery")
        assert binding["metadata"]["namespace"] == "dynamo-server"
        assert {(s["name"], s["namespace"]) for s in binding["subjects"]} == {
            ("aiperf-bench", DEFAULT_RENDER_NAMESPACE),
            ("other-sa", DEFAULT_RENDER_NAMESPACE),
        }

    def test_object_entry_without_serviceaccounts_falls_back_to_default(self) -> None:
        docs = _helm_template(
            "--set", "serverMetricsDiscoveryNamespaces[0].namespace=dynamo-server"
        )
        binding = _find(docs, "RoleBinding", "aiperf-operator-metrics-discovery")
        assert {(s["name"], s["namespace"]) for s in binding["subjects"]} == {
            ("default", DEFAULT_RENDER_NAMESPACE)
        }


# ============================================================
# Opt-in AIPerfJob/AIPerfSweep ValidatingAdmissionWebhook
# ============================================================


class TestAdmissionWebhookDisabledByDefault:
    """``admissionWebhook.enabled`` defaults to false: the chart must emit none
    of the webhook's objects, ports, or pod wiring when left at its default.
    """

    def test_default_install_renders_no_webhook_objects_or_ports(self) -> None:
        docs = _helm_template()

        assert [
            doc for doc in docs if doc.get("kind") == "ValidatingWebhookConfiguration"
        ] == []
        assert [
            doc
            for doc in docs
            if doc.get("kind") == "Secret"
            and doc.get("metadata", {})
            .get("name", "")
            .endswith("admission-webhook-tls")
        ] == []
        assert [doc for doc in docs if doc.get("kind") == "Certificate"] == []

        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        port_names = {p["name"] for p in operator_container.get("ports", [])}
        env_names = {e["name"] for e in operator_container.get("env", [])}
        volume_names = {
            v["name"] for v in deploy["spec"]["template"]["spec"]["volumes"]
        }
        assert "admission" not in port_names
        assert not any(
            name.startswith("AIPERF_ADMISSION_WEBHOOK_") for name in env_names
        )
        assert "admission-webhook-tls" not in volume_names

        service = _find(docs, "Service", "aiperf-operator")
        assert "admission" not in {p["name"] for p in service["spec"]["ports"]}


class TestAdmissionWebhookSelfSignedMode:
    """Default TLS mode when the webhook is enabled: chart-generated self-signed cert."""

    def _render(self) -> list[dict]:
        return _helm_template("--set", "admissionWebhook.enabled=true")

    def test_webhook_configuration_covers_both_kinds_with_bounded_timeout(self) -> None:
        docs = self._render()
        webhook_config = _find(
            docs, "ValidatingWebhookConfiguration", "aiperf-operator-admission-webhook"
        )
        webhooks = webhook_config["webhooks"]
        assert len(webhooks) == 2
        by_name = {w["name"]: w for w in webhooks}
        assert set(by_name) == {
            "aiperfjob.admission.aiperf.nvidia.com",
            "aiperfsweep.admission.aiperf.nvidia.com",
        }
        for name, resource in (
            ("aiperfjob.admission.aiperf.nvidia.com", "aiperfjobs"),
            ("aiperfsweep.admission.aiperf.nvidia.com", "aiperfsweeps"),
        ):
            entry = by_name[name]
            # failurePolicy: Ignore is load-bearing -- an operator outage must
            # never block unrelated AIPerfJob/AIPerfSweep submissions.
            assert entry["failurePolicy"] == "Ignore"
            # Chart default stays well under the materializer's 60s budget.
            assert entry["timeoutSeconds"] == 10
            (rule,) = entry["rules"]
            assert rule["apiGroups"] == ["aiperf.nvidia.com"]
            assert rule["apiVersions"] == ["v1alpha1"]
            assert rule["resources"] == [resource]
            assert set(rule["operations"]) == {"CREATE", "UPDATE"}
            assert "caBundle" in entry["clientConfig"]

    def test_webhook_paths_equal_the_native_handler_ids(self) -> None:
        """The chart's ``clientConfig.service.path`` values ARE the operator's
        webhook handler ids: the webhook server routes ``POST /<id>`` to the handler
        registered with that exact id and ADMITS any request that selects no
        handler (empty outcome set). A drift between these paths and the
        operator's registered ids silently disables validation, so the two
        sides are pinned to the same constants here; the dispatch itself is
        covered by the admission tests in ``crates/kube``.

        The ids are read out of the Rust owner's source rather than
        hand-copied, because a hand-copied pair would stop being a cross-check.
        """
        source = (
            Path(__file__).parents[3]
            / "crates"
            / "kube"
            / "src"
            / "operator"
            / "http"
            / "admission.rs"
        ).read_text(encoding="utf-8")
        ids = re.findall(
            r'pub const WEBHOOK_HANDLER_ID_AIPERF(?:JOB|SWEEP): &str = "([^"]+)";',
            source,
        )
        assert sorted(ids) == ["aiperfjob", "aiperfsweep"], (
            "crates/kube/src/operator/http/admission.rs does not declare the two "
            f"webhook handler ids in the expected shape; found {ids}"
        )

        docs = self._render()
        webhook_config = _find(
            docs, "ValidatingWebhookConfiguration", "aiperf-operator-admission-webhook"
        )
        paths = {
            webhook["clientConfig"]["service"]["path"]
            for webhook in webhook_config["webhooks"]
        }
        assert paths == {f"/{handler_id}" for handler_id in ids}

    def test_self_signed_secret_cert_matches_webhook_cabundle(self) -> None:
        """The Secret's ca.crt and the webhook's caBundle must be the exact
        same bytes from one render -- genCA/genSignedCert are non-idempotent
        across separate template executions, so a regression here would mean
        the two files stopped sharing aiperf-operator.admissionWebhookCert.
        """
        docs = self._render()
        secret = _find(docs, "Secret", "aiperf-operator-admission-webhook-tls")
        assert secret["type"] == "kubernetes.io/tls"
        assert set(secret["data"]) == {"tls.crt", "tls.key", "ca.crt"}

        webhook_config = _find(
            docs, "ValidatingWebhookConfiguration", "aiperf-operator-admission-webhook"
        )
        for webhook in webhook_config["webhooks"]:
            assert webhook["clientConfig"]["caBundle"] == secret["data"]["ca.crt"]

    def test_operator_container_gets_bounded_port_env_and_tls_mount(self) -> None:
        docs = self._render()
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        ports_by_name = {p["name"]: p for p in operator_container["ports"]}
        # Port name is a Kubernetes IANA_SVC_NAME: max 15 characters. The
        # 17-character "admission-webhook" fails admission on a real
        # apiserver even though it renders fine in `helm template`.
        assert "admission" in ports_by_name
        assert len(ports_by_name["admission"]["name"]) <= 15
        assert ports_by_name["admission"]["containerPort"] == 8443

        env_by_name = {e["name"]: e for e in operator_container.get("env", [])}
        assert env_by_name["AIPERF_ADMISSION_WEBHOOK_ENABLED"]["value"] == "true"
        assert env_by_name["AIPERF_ADMISSION_WEBHOOK_PORT"]["value"] == "8443"
        assert (
            env_by_name["AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY"]["value"] == "Ignore"
        )
        assert (
            env_by_name["AIPERF_ADMISSION_WEBHOOK_CERT_FILE"]["value"]
            == "/etc/aiperf/admission-webhook-tls/tls.crt"
        )
        assert (
            env_by_name["AIPERF_ADMISSION_WEBHOOK_KEY_FILE"]["value"]
            == "/etc/aiperf/admission-webhook-tls/tls.key"
        )

        mount_paths = {
            m["name"]: m["mountPath"] for m in operator_container["volumeMounts"]
        }
        assert (
            mount_paths["admission-webhook-tls"] == "/etc/aiperf/admission-webhook-tls"
        )

        service = _find(docs, "Service", "aiperf-operator")
        service_port_names = {p["name"] for p in service["spec"]["ports"]}
        assert "admission" in service_port_names
        assert all(len(name) <= 15 for name in service_port_names)

    def test_pod_template_gets_tls_checksum_annotation(self) -> None:
        """A real cert change must roll the pod rather than rely on kubelet's
        Secret-volume sync and the operator's cert-file poll to eventually converge.
        """
        docs = self._render()
        deploy = _find(docs, "Deployment", "aiperf-operator")
        annotations = deploy["spec"]["template"]["metadata"].get("annotations") or {}
        assert "checksum/admission-webhook-tls" in annotations
        assert len(annotations["checksum/admission-webhook-tls"]) == 64  # sha256 hex

    def test_networkpolicy_allows_apiserver_to_reach_admission_port(self) -> None:
        """Without this, admissionWebhook.enabled=true + networkPolicy.enabled=true
        silently blocks the apiserver from ever reaching the webhook -- a
        totally silent no-op under failurePolicy: Ignore, with nothing in
        logs to explain why.
        """
        docs = _helm_template(
            "--set",
            "admissionWebhook.enabled=true",
            "--set",
            "networkPolicy.enabled=true",
        )
        netpol = _find(docs, "NetworkPolicy", "aiperf-operator")
        all_ingress_ports = {
            p["port"]
            for rule in netpol["spec"]["ingress"]
            for p in rule.get("ports", [])
        }
        assert 8443 in all_ingress_ports, (
            f"NetworkPolicy ingress missing admission-webhook port 8443; got: {all_ingress_ports}"
        )

    def test_networkpolicy_omits_admission_port_when_webhook_disabled(self) -> None:
        docs = _helm_template("--set", "networkPolicy.enabled=true")
        netpol = _find(docs, "NetworkPolicy", "aiperf-operator")
        all_ingress_ports = {
            p["port"]
            for rule in netpol["spec"]["ingress"]
            for p in rule.get("ports", [])
        }
        assert 8443 not in all_ingress_ports


class TestAdmissionWebhookFailPolicy:
    """``admissionWebhook.failurePolicy=Fail`` must reach BOTH the
    ``ValidatingWebhookConfiguration`` (so the apiserver rejects on a
    webhook-side error) AND the operator's
    ``AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY`` (so the webhook's own
    infrastructure-failure verdict is a denial, not an ``allowed: true``
    pass-through that would silently bypass the apiserver's Fail policy).
    """

    def _render(self) -> list[dict]:
        return _helm_template(
            "--set",
            "admissionWebhook.enabled=true",
            "--set",
            "admissionWebhook.failurePolicy=Fail",
        )

    def test_fail_policy_is_rendered_into_the_webhook_configuration(self) -> None:
        docs = self._render()
        webhook_config = _find(
            docs, "ValidatingWebhookConfiguration", "aiperf-operator-admission-webhook"
        )
        for webhook in webhook_config["webhooks"]:
            assert webhook["failurePolicy"] == "Fail"

    def test_fail_policy_is_passed_to_the_operator(self) -> None:
        docs = self._render()
        deploy = _find(docs, "Deployment", "aiperf-operator")
        operator_container = next(
            c
            for c in deploy["spec"]["template"]["spec"]["containers"]
            if c["name"] == "operator"
        )
        env_by_name = {e["name"]: e for e in operator_container.get("env", [])}
        assert env_by_name["AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY"]["value"] == "Fail"


class TestAdmissionWebhookCertManagerMode:
    """``admissionWebhook.certManager.enabled=true`` hands TLS to cert-manager."""

    def _render(self) -> list[dict]:
        return _helm_template(
            "--set",
            "admissionWebhook.enabled=true",
            "--set",
            "admissionWebhook.certManager.enabled=true",
            "--set",
            "admissionWebhook.certManager.issuerRef.name=my-issuer",
            "--set",
            "admissionWebhook.certManager.issuerRef.kind=ClusterIssuer",
            "--set",
            "admissionWebhook.certManager.issuerRef.group=cert-manager.io",
        )

    def test_renders_certificate_instead_of_chart_owned_secret(self) -> None:
        docs = self._render()
        assert [
            doc
            for doc in docs
            if doc.get("kind") == "Secret"
            and doc.get("metadata", {})
            .get("name", "")
            .endswith("admission-webhook-tls")
        ] == []

        cert = _find(docs, "Certificate", "aiperf-operator-admission-webhook")
        assert cert["spec"]["secretName"] == "aiperf-operator-admission-webhook-tls"
        assert cert["spec"]["issuerRef"] == {
            "name": "my-issuer",
            "kind": "ClusterIssuer",
            "group": "cert-manager.io",
        }

    def test_webhook_configuration_defers_cabundle_to_ca_injector(self) -> None:
        docs = self._render()
        webhook_config = _find(
            docs, "ValidatingWebhookConfiguration", "aiperf-operator-admission-webhook"
        )
        assert (
            webhook_config["metadata"]["annotations"]["cert-manager.io/inject-ca-from"]
            == f"{DEFAULT_RENDER_NAMESPACE}/aiperf-operator-admission-webhook"
        )
        for webhook in webhook_config["webhooks"]:
            assert "caBundle" not in webhook["clientConfig"]


class TestEndpointUrlsAdmission:
    """Neither CRD may require ``urls`` at admission.

    SageMaker endpoints, whose runtime URL derives from ``awsRegion``, must stay
    admissible; the contract is documented in the CRD validation reference. A
    URL-less non-SageMaker endpoint is refused later by the materializer with a
    clear message, so no endpoint shape is silently admitted.
    """

    @staticmethod
    def _endpoint_schema(docs: list[dict], kind: str) -> dict:
        crd = next(
            doc
            for doc in docs
            if doc.get("kind") == "CustomResourceDefinition"
            and doc["spec"]["names"]["kind"] == kind
        )
        schema = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        return schema["properties"]["spec"]["properties"]["benchmark"]["properties"][
            "endpoint"
        ]

    def test_aiperfjob_endpoint_does_not_require_urls(self) -> None:
        endpoint = self._endpoint_schema(_helm_template(), "AIPerfJob")
        assert "urls" not in endpoint.get("required", []), (
            "crd-aiperfjob.yaml must not require endpoint.urls: a SageMaker "
            "endpoint legitimately omits urls (URL derived from awsRegion at "
            "materialization)"
        )

    def test_aiperfsweep_endpoint_does_not_require_urls(self) -> None:
        endpoint = self._endpoint_schema(_helm_template(), "AIPerfSweep")
        assert "urls" not in endpoint.get("required", []), (
            "crd-aiperfsweep.yaml must not require endpoint.urls: a SageMaker "
            "endpoint legitimately omits urls (URL derived from awsRegion at "
            "materialization)"
        )

    def test_sagemaker_region_rule_is_pinned(self) -> None:
        """The SageMaker CEL rule must keep requiring a non-empty awsRegion.

        ``has()`` is true for ``awsRegion: ""``, so the rule must carry the
        explicit size check, or admission would let through a resource the
        materializer then fails.
        """
        for kind in ("AIPerfJob", "AIPerfSweep"):
            endpoint = self._endpoint_schema(_helm_template(), kind)
            rules = [
                rule["rule"]
                for rule in endpoint.get("x-kubernetes-validations", [])
                if "awsRegion" in rule.get("rule", "")
            ]
            assert rules, f"{kind} CRD must carry the SageMaker awsRegion CEL rule"
            for rule in rules:
                assert "size(self.awsRegion) > 0" in rule, rule


class TestWatchNamespacesWiring:
    """``operator.watchNamespaces`` must drive the operator's watch flags: a
    non-empty list passes one ``--namespace=<ns>`` per entry. Hardcoding ``--all-namespaces`` in ``deployment.yaml`` would
    make a set value silently dead — a privilege-scope surprise.

    The operator container is selected **by name**, not by matching a string in
    its ``command`` (``["aiperf", "--kube-operator", ...]`` in
    ``deployment.yaml``): the container name is the stable identity, and the
    argv is exactly what these tests exist to assert.
    """

    @staticmethod
    def _operator_command(docs: list[dict]) -> list[str]:
        deploy = _find(docs, "Deployment", "aiperf-operator")
        containers = deploy["spec"]["template"]["spec"]["containers"]
        operator = next(
            container for container in containers if container.get("name") == "operator"
        )
        return operator["command"]

    def test_default_watches_all_namespaces(self) -> None:
        command = self._operator_command(_helm_template())
        assert "--all-namespaces" in command
        assert not any(arg.startswith("--namespace=") for arg in command)

    def test_watch_namespaces_emit_namespace_flags(self) -> None:
        command = self._operator_command(
            _helm_template("--set", "operator.watchNamespaces={bench,other}")
        )
        assert "--namespace=bench" in command
        assert "--namespace=other" in command
        assert "--all-namespaces" not in command


def test_cert_manager_mode_requires_an_issuer_ref() -> None:
    """cert-manager mode with no issuerRef renders a Certificate that never becomes
    ready, so the webhook has no serving certificate. Refuse it at render time."""
    result = subprocess.run(
        [
            "helm",
            "template",
            "aiperf-operator",
            str(CHART_PATH),
            "--set",
            "admissionWebhook.enabled=true",
            "--set",
            "admissionWebhook.certManager.enabled=true",
            "--skip-schema-validation",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "issuerRef.name is required" in result.stdout + result.stderr


def _values_with(overrides: dict) -> dict:
    """Apply dotted overrides to defaults without Helm's scalar coercion."""
    values = yaml.safe_load((CHART_PATH / "values.yaml").read_text())
    for path, value in overrides.items():
        target = values
        *parents, key = path.split(".")
        for parent in parents:
            target = target[parent]
        target[key] = copy.deepcopy(value)
    return values


def _render_values(
    tmp_path: Path, values: dict, *extra: str
) -> subprocess.CompletedProcess:
    values_file = tmp_path / "values.yaml"
    values_file.write_text(yaml.safe_dump(values))
    return subprocess.run(
        [
            "helm",
            "template",
            "aiperf-operator",
            str(CHART_PATH),
            "-n",
            DEFAULT_RENDER_NAMESPACE,
            "-f",
            str(values_file),
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


# Each row must fail BOTH direct schema validation and Helm's schema-aware
# render. Cross-value comparisons unsupported by draft-07 have separate tests.
INVALID_VALUES = [
    pytest.param(
        {"operator.metrics.port": 65536}, "operator.metrics", id="metrics-u16"
    ),
    pytest.param({"resultsServer.port": 65536}, "resultsServer", id="results-u16"),
    pytest.param({"dashboard.port": 65536}, "dashboard", id="dashboard-u16"),
    pytest.param(
        {"admissionWebhook.port": 65536}, "admissionWebhook", id="admission-u16"
    ),
    pytest.param(
        {"operator.env.monitorIntervl": "10"}, "operator.env", id="unknown-env"
    ),
    pytest.param(
        {"operator.env.monitorInterval": 10}, "operator.env", id="env-number-not-string"
    ),
    pytest.param({"operator.env.monitorInterval": ""}, "operator.env", id="env-empty"),
    pytest.param({"operator.env.monitorInterval": "NaN"}, "operator.env", id="env-nan"),
    pytest.param(
        {"operator.env.monitorInitialDelay": "oops"},
        "operator.env",
        id="env-nonnumeric",
    ),
    pytest.param(
        {"operator.env.resultsMaxRetries": "1.5"},
        "operator.env",
        id="env-fractional-int",
    ),
    pytest.param(
        {"operator.env.resultsCompressOnDisk": "maybe"}, "operator.env", id="env-bool"
    ),
    pytest.param(
        {"operator.env.apiServicePort": "65536"}, "operator.env", id="api-port-range"
    ),
    pytest.param(
        {"operator.watchNamespaces": [""]}, "watchNamespaces", id="empty-watch"
    ),
    pytest.param(
        {"operator.watchNamespaces": ["team-*"]}, "watchNamespaces", id="watch-pattern"
    ),
    pytest.param(
        {"benchmarkRbacNamespaces": ["Not_A_Namespace"]},
        "benchmarkRbacNamespaces",
        id="rbac-namespace",
    ),
    pytest.param(
        {"benchmarkRbacNamespaces": ["a" * 64]},
        "benchmarkRbacNamespaces",
        id="long-namespace",
    ),
    pytest.param(
        {"serverMetricsDiscoveryNamespaces": [{"namespace": ""}]},
        "serverMetricsDiscoveryNamespaces",
        id="discovery-namespace",
    ),
    pytest.param(
        {"networkPolicy.allowedNamespaces": ["*"]},
        "allowedNamespaces",
        id="policy-namespace",
    ),
    pytest.param({"storage.size": ""}, "storage", id="pvc-size-empty"),
    pytest.param({"storage.size": "0Gi"}, "storage", id="pvc-size-zero"),
    pytest.param({"storage.size": "lots"}, "storage", id="pvc-size-invalid"),
    pytest.param({"storage.size": "1ki"}, "storage", id="quantity-invalid-ki"),
    pytest.param({"storage.size": "1K"}, "storage", id="quantity-invalid-K"),
    pytest.param(
        {"operator.env.resultsMaxRetries": "1e1"}, "operator.env", id="int-exponent"
    ),
    pytest.param(
        {"operator.env.monitorInterval": "1__0"}, "operator.env", id="double-underscore"
    ),
    pytest.param({"storage.mountPath": "data"}, "storage", id="mount-relative"),
    pytest.param({"storage.mountPath": "/data/../tmp"}, "storage", id="mount-parent"),
    pytest.param({"storage.mountPath": "/tmp"}, "storage", id="mount-conflict"),
    pytest.param(
        {"storage.emptyDirSizeLimit": "-1Gi"}, "storage", id="emptydir-negative"
    ),
    pytest.param(
        {"operator.tmpSizeLimit": "invalid"}, "tmpSizeLimit", id="tmp-invalid"
    ),
    pytest.param(
        {"serviceAccount.create": False}, "serviceAccount", id="external-sa-name"
    ),
    pytest.param(
        {"kueue.createQueues": True, "kueue.localQueueName": ""},
        "kueue",
        id="queue-name",
    ),
    pytest.param(
        {"kueue.createQueues": True, "kueue.resources.cpu": ""}, "kueue", id="queue-cpu"
    ),
    pytest.param(
        {"kueue.createQueues": True, "kueue.resources.memory": "-1Gi"},
        "kueue",
        id="queue-memory",
    ),
    pytest.param(
        {"kueue.createQueues": True, "kueue.resources.gpu": "no"},
        "kueue",
        id="queue-gpu",
    ),
    pytest.param({"kueue.resources.cup": "1"}, "kueue", id="queue-typo"),
    pytest.param(
        {"operator.extraEnv": [{"name": "X", "value": "a", "valueFrom": {}}]},
        "operator.extraEnv",
        id="env-both-sources",
    ),
    pytest.param(
        {"operator.extraEnv": [{"name": "X"}]}, "operator.extraEnv", id="env-no-source"
    ),
    pytest.param(
        {"operator.extraEnv": [{"name": "X", "valueFrom": {}}]},
        "operator.extraEnv",
        id="env-empty-source",
    ),
    pytest.param(
        {"resultsServer.extraEnv": [{"name": "X", "value": 1}]},
        "resultsServer.extraEnv",
        id="env-value-type",
    ),
    pytest.param(
        {
            "operator.extraEnv": [
                {"name": "X", "valueFrom": {"secretKeyRef": {"name": "secret"}}}
            ]
        },
        "operator.extraEnv",
        id="env-secret-key",
    ),
    pytest.param(
        {
            "operator.extraEnv": [
                {
                    "name": "X",
                    "valueFrom": {
                        "secretKeyRef": {"name": "secret", "key": "x"},
                        "fieldRef": {"fieldPath": "metadata.name"},
                    },
                }
            ]
        },
        "operator.extraEnv",
        id="env-two-selectors",
    ),
    pytest.param(
        {"operator.extraEnv": [{"name": "X", "value": "a", "typo": True}]},
        "operator.extraEnv",
        id="env-unknown-field",
    ),
    pytest.param(
        {"operator.extraEnv": [{"name": "AIPERF_METRICS_PORT", "value": "8081"}]},
        "operator.extraEnv",
        id="env-chart-override",
    ),
    pytest.param(
        {"ingress.enabled": True, "ingress.hosts": []}, "ingress", id="ingress-no-hosts"
    ),
    pytest.param(
        {
            "ingress.enabled": True,
            "ingress.hosts": [{"host": "example.test", "paths": []}],
        },
        "ingress",
        id="ingress-no-paths",
    ),
    pytest.param(
        {"ingress.hosts": [{"host": "example.test", "paths": [{"path": "relative"}]}]},
        "ingress",
        id="ingress-relative-path",
    ),
    pytest.param(
        {
            "ingress.hosts": [
                {"host": "example.test", "paths": [{"path": "/", "pathType": "Typo"}]}
            ]
        },
        "ingress",
        id="ingress-path-type",
    ),
    pytest.param(
        {
            "ingress.hosts": [
                {"host": "example.test", "paths": [{"path": "/", "portNumber": 65536}]}
            ]
        },
        "ingress",
        id="ingress-port-range",
    ),
    pytest.param({"ingress.tls": [{"hosts": []}]}, "ingress", id="ingress-tls-hosts"),
    pytest.param(
        {"admissionWebhook.certManager.enabled": True}, "issuerRef", id="issuer-empty"
    ),
    *[
        pytest.param(
            {
                "admissionWebhook.enabled": True,
                "admissionWebhook.certManager.enabled": True,
                "admissionWebhook.certManager.issuerRef": {
                    k: v
                    for k, v in {
                        "name": "issuer",
                        "kind": "ClusterIssuer",
                        "group": "cert-manager.io",
                    }.items()
                    if k != missing
                },
            },
            "issuerRef",
            id=f"issuer-missing-{missing}",
        )
        for missing in ("name", "kind", "group")
    ],
]


@pytest.mark.parametrize("overrides, diagnostic", INVALID_VALUES)
def test_invalid_values_fail_schema_and_render(
    tmp_path: Path,
    overrides: dict,
    diagnostic: str,
) -> None:
    values = _values_with(overrides)
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(values))
    assert errors, f"schema accepted {overrides}"
    result = _render_values(tmp_path, values)
    assert result.returncode != 0, result.stdout
    # Helm 3 uses dotted paths; Helm 4 prints JSON-pointer paths.
    assert diagnostic in result.stderr.replace("/", "."), result.stderr


@pytest.mark.parametrize(
    "overrides, diagnostic",
    [
        ({"resultsServer.port": 8080}, "collides"),
        ({"operator.metrics.port": 8081}, "collides"),
        ({"dashboard.enabled": True, "dashboard.port": 9090}, "collides"),
        ({"admissionWebhook.enabled": True, "admissionWebhook.port": 8081}, "collides"),
        ({"operator.env.monitorInterval": "0"}, "operator.env.monitorInterval"),
        (
            {"operator.env.monitorInitialDelay": "301"},
            "operator.env.monitorInitialDelay",
        ),
        (
            {"operator.env.endpointCheckTimeout": "301"},
            "operator.env.endpointCheckTimeout",
        ),
        (
            {"operator.env.endpointCheckDnsRetryDelay": "0.1"},
            "operator.env.endpointCheckDnsRetryDelay",
        ),
        ({"operator.env.resultsTtlDays": "3651"}, "operator.env.resultsTtlDays"),
        ({"operator.env.resultsRetryDelay": "31"}, "backoff cap"),
        ({"operator.env.jobTimeoutSeconds": "1e999"}, "finite numeric string"),
        ({"operator.env.resultsRetryDelay": "1e999"}, "finite numeric string"),
        ({"operator.env.resultsTtlDays": "9" * 1000}, "finite numeric string"),
        ({"operator.env.resultsMaxRetries": "51"}, "resultsMaxRetries"),
        ({"operator.env.endpointCheckDnsRetries": "0"}, "endpointCheckDnsRetries"),
        (
            {
                "operator.env.resultsRetryDelay": "31",
                "operator.extraEnv": [
                    {"name": "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS", "value": "1"},
                ],
            },
            "backoff cap",
        ),
        (
            {
                "operator.extraEnv": [
                    {
                        "name": "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS",
                        "value": "1e999",
                    },
                ]
            },
            "finite numeric string",
        ),
        (
            {
                "operator.extraEnv": [
                    {"name": "X", "value": "a"},
                    {"name": "X", "value": "b"},
                ]
            },
            "duplicate name X",
        ),
        ({"kueue.createQueues": True}, "install Kueue first"),
        (
            {
                "ingress.enabled": True,
                "ingress.hosts": [
                    {
                        "host": "example.test",
                        "paths": [{"path": "/", "portNumber": 9999}],
                    }
                ],
            },
            "enabled Service port",
        ),
        (
            {
                "admissionWebhook.enabled": True,
                "storage.mountPath": "/etc/aiperf/admission-webhook-tls",
            },
            "volume mount",
        ),
    ],
)
def test_cross_value_refusals(tmp_path: Path, overrides: dict, diagnostic: str) -> None:
    result = _render_values(tmp_path, _values_with(overrides))
    assert result.returncode != 0, result.stdout
    assert diagnostic in result.stderr, result.stderr


@pytest.mark.parametrize("missing", ["name", "kind", "group"])
def test_issuer_ref_template_guard_survives_schema_bypass(
    tmp_path: Path,
    missing: str,
) -> None:
    issuer = {"name": "issuer", "kind": "ClusterIssuer", "group": "cert-manager.io"}
    del issuer[missing]
    values = _values_with(
        {
            "admissionWebhook.enabled": True,
            "admissionWebhook.certManager.enabled": True,
            "admissionWebhook.certManager.issuerRef": issuer,
        }
    )
    result = _render_values(tmp_path, values, "--skip-schema-validation")
    assert result.returncode != 0
    assert f"issuerRef.{missing} is required" in result.stderr


def test_default_and_matched_values_stay_usable(tmp_path: Path) -> None:
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    jsonschema.Draft7Validator.check_schema(schema)
    defaults = _values_with({})
    jsonschema.validate(defaults, schema)
    assert defaults["operator"]["metrics"]["port"] == 9090
    # Same numeric port is valid across distinct operator/controller Pods.
    assert defaults["operator"]["env"]["apiServicePort"] == "9090"
    assert defaults["resultsServer"]["port"] == 8081
    assert defaults["dashboard"]["enabled"] is False
    assert defaults["admissionWebhook"]["enabled"] is False

    values = _values_with(
        {
            "dashboard.enabled": True,
            "dashboard.port": 9002,
            "resultsServer.port": 9001,
            "operator.metrics.port": 0,
            "admissionWebhook.enabled": True,
            "admissionWebhook.port": 65535,
            "admissionWebhook.certManager.enabled": True,
            "admissionWebhook.certManager.issuerRef": {
                "name": "issuer",
                "kind": "Issuer",
                "group": "cert-manager.io",
            },
            "operator.env.monitorInitialDelay": "0",
            "operator.env.jobTimeoutSeconds": "0",
            "operator.env.resultsMaxRetries": "0",
            "operator.env.resultsCompressOnDisk": "false",
            "operator.extraEnv": [
                {
                    "name": "POD_NAME",
                    "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
                }
            ],
            "resultsServer.extraEnv": [{"name": "OPTIONAL", "value": ""}],
            "kueue.createQueues": True,
            "operator.watchNamespaces": ["team-a"],
            "ingress.enabled": True,
        }
    )
    jsonschema.validate(values, schema)
    result = _render_values(
        tmp_path, values, "--api-versions", "kueue.x-k8s.io/v1beta1"
    )
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if isinstance(d, dict)]
    deploy = _find(docs, "Deployment", "aiperf-operator")
    operator = next(
        c
        for c in deploy["spec"]["template"]["spec"]["containers"]
        if c["name"] == "operator"
    )
    env = {e["name"]: e.get("value") for e in operator["env"]}
    assert env["AIPERF_RESULTS_COMPRESS_ON_DISK"] == "false"
    assert env["AIPERF_K8S_JOBSET_KUEUE_DEFAULT_QUEUE_NAME"] == "aiperf-local-queue"
    _find(docs, "LocalQueue", "aiperf-local-queue")
    ingress = _find(docs, "Ingress", "aiperf-operator")
    assert (
        ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]["port"][
            "number"
        ]
        == 9001
    )


def test_conditional_validation_preserves_inactive_and_byo_rbac_modes(
    tmp_path: Path,
) -> None:
    values = _values_with(
        {
            "rbac.create": False,
            "operator.watchNamespaces": ["team-*", "!kube-system"],
            "storage.enabled": False,
            "storage.size": "",
            "kueue.createQueues": False,
            "kueue.localQueueName": "",
            "ingress.enabled": False,
            "ingress.hosts": [],
            "dashboard.port": 8081,
            "admissionWebhook.port": 8081,
        }
    )
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    jsonschema.validate(values, schema)
    result = _render_values(tmp_path, values)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "overrides",
    [
        {"operator.env.resultsMaxRetries": "5.0"},
        {"operator.env.monitorInterval": " 10.0 "},
        {"operator.env.resultsRetryDelay": "1_0.5"},
        {"operator.env.resultsMaxRetries": " +0_5.00 "},
        {"operator.env.monitorInterval": "+0010.e+0"},
        {"operator.env.endpointCheckDnsRetryDelay": ".5"},
        {"operator.env.jobTimeoutSeconds": "inf"},
        {"storage.size": "+1Gi"},
        {
            "operator.env.resultsRetryDelay": "31",
            "operator.extraEnv": [
                {"name": "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS", "value": "60"},
            ],
        },
        {"ingress.enabled": True, "ingress.hosts": [{"paths": [{"path": "/"}]}]},
        {
            "ingress.enabled": True,
            "ingress.hosts": [{"host": "", "paths": [{"path": "/"}]}],
        },
    ],
)
def test_native_and_kubernetes_valid_spellings_remain_accepted(
    tmp_path: Path,
    overrides: dict,
) -> None:
    values = _values_with(overrides)
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    jsonschema.validate(values, schema)
    result = _render_values(tmp_path, values)
    assert result.returncode == 0, result.stderr


def test_network_policy_includes_watch_and_eval_peers(tmp_path: Path) -> None:
    values = _values_with(
        {
            "networkPolicy.enabled": True,
            "operator.watchNamespaces": ["watched"],
            "benchmarkRbacNamespaces": ["bench"],
            "eval.slots": [
                {
                    "name": "slot",
                    "controlNamespace": "eval-control",
                    "workloadNamespace": "eval-workload",
                    "pvcName": "eval-pvc",
                    "controllerServiceAccount": "eval-controller",
                    "leaseName": "lease",
                    "progressName": "progress",
                    "submissionNamespaces": ["eval-submit"],
                }
            ],
        }
    )
    result = _render_values(tmp_path, values)
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if isinstance(d, dict)]
    policy = _find(docs, "NetworkPolicy", "aiperf-operator")["spec"]
    expected = {
        DEFAULT_RENDER_NAMESPACE,
        "watched",
        "bench",
        "eval-control",
        "eval-workload",
        "eval-submit",
    }
    for rules, direction in ((policy["ingress"], "from"), (policy["egress"], "to")):
        peers = {
            peer["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"]
            for rule in rules
            for peer in rule.get(direction, [])
            if "namespaceSelector" in peer
        }
        assert expected <= peers
    assert (
        policy["podSelector"]["matchLabels"]["app.kubernetes.io/component"]
        == "operator"
    )


def test_explicit_dns_api_and_endpoint_egress(tmp_path: Path) -> None:
    values = _values_with(
        {
            "networkPolicy.enabled": True,
            "networkPolicy.dnsNamespaces": ["custom-dns"],
            "networkPolicy.dnsCIDRs": ["169.254.20.10/32"],
            "networkPolicy.apiServerCIDRs": ["198.51.100.1/32", "2001:db8::1/128"],
            "networkPolicy.endpointEgress": [
                {
                    "namespaces": ["inference"],
                    "cidrs": ["192.0.2.0/24"],
                    "ports": [8000],
                }
            ],
        }
    )
    result = _render_values(tmp_path, values)
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if isinstance(d, dict)]
    rules = _find(docs, "NetworkPolicy", "aiperf-operator")["spec"]["egress"]
    dns = next(r for r in rules if {p["port"] for p in r.get("ports", [])} == {53})
    assert {p["protocol"] for p in dns["ports"]} == {"TCP", "UDP"}
    assert {"ipBlock": {"cidr": "169.254.20.10/32"}} in dns["to"]
    assert {
        "namespaceSelector": {
            "matchLabels": {"kubernetes.io/metadata.name": "custom-dns"}
        }
    } in dns["to"]
    api = next(
        r for r in rules if {p["port"] for p in r.get("ports", [])} == {443, 6443}
    )
    assert {p["ipBlock"]["cidr"] for p in api["to"]} == {
        "198.51.100.1/32",
        "2001:db8::1/128",
    }
    endpoint = next(
        r for r in rules if {p["port"] for p in r.get("ports", [])} == {8000}
    )
    assert {"ipBlock": {"cidr": "192.0.2.0/24"}} in endpoint["to"]
    assert {
        "namespaceSelector": {
            "matchLabels": {"kubernetes.io/metadata.name": "inference"}
        }
    } in endpoint["to"]


def test_unscoped_admission_rule_cannot_expose_results_or_dashboard() -> None:
    docs = _helm_template(
        "--set",
        "networkPolicy.enabled=true",
        "--set",
        "admissionWebhook.enabled=true",
        "--set",
        "dashboard.enabled=true",
    )
    policy = _find(docs, "NetworkPolicy", "aiperf-operator")["spec"]
    unscoped = [r for r in policy["ingress"] if "from" not in r]
    assert unscoped == [{"ports": [{"protocol": "TCP", "port": 8443}]}]
    assert all(p["port"] != 8082 for r in policy["ingress"] for p in r.get("ports", []))


@pytest.mark.parametrize(
    "overrides",
    [
        {"networkPolicy.dnsNamespaces": ["invalid_underscore"]},
        {"networkPolicy.dnsCIDRs": ["169.254.20.10/99"]},
        {"networkPolicy.apiServerCIDRs": ["999.0.0.1/32"]},
        {"networkPolicy.apiServerCIDRs": ["2001:db8::/129"]},
        {"networkPolicy.endpointEgress": [{"ports": [8000]}]},
        {
            "networkPolicy.endpointEgress": [
                {"cidrs": [], "namespaces": [], "ports": [8000]}
            ]
        },
        {
            "networkPolicy.endpointEgress": [
                {"namespaces": ["inference"], "ports": [65536]}
            ]
        },
        {
            "networkPolicy.enabled": True,
            "rbac.create": False,
            "operator.watchNamespaces": ["team-*"],
        },
    ],
)
def test_invalid_network_policy_values_fail_schema_and_render(
    tmp_path: Path,
    overrides: dict,
) -> None:
    values = _values_with(overrides)
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    assert list(jsonschema.Draft7Validator(schema).iter_errors(values))
    result = _render_values(tmp_path, values)
    assert result.returncode != 0, result.stdout


@pytest.mark.parametrize("retained", [False, True])
def test_results_pvc_retention_is_explicit_opt_in(retained: bool) -> None:
    docs = _helm_template("--set", f"storage.retainOnDelete={str(retained).lower()}")
    pvc = _find(docs, "PersistentVolumeClaim", "aiperf-operator-results")
    keep = pvc["metadata"].get("annotations", {}).get("helm.sh/resource-policy")
    assert (keep == "keep") is retained
    for name in ("aiperfjobs", "aiperfsweeps", "aiperfevals"):
        crd = _find(docs, "CustomResourceDefinition", f"{name}.aiperf.nvidia.com")
        assert crd["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"


def test_chart_lifecycle_defaults_and_runbook_remain_explicit() -> None:
    defaults = _values_with({})
    assert defaults["storage"]["retainOnDelete"] is False
    docs = _helm_template()
    deploy = _find(docs, "Deployment", "aiperf-operator")
    assert deploy["spec"]["strategy"]["type"] == "Recreate"
    assert not any(d.get("kind") == "PodDisruptionBudget" for d in docs)
    readme = (CHART_PATH / "README.md").read_text()
    assert "default results PVC is not retained on uninstall" in readme
    assert "apiserver may prune fields" in readme
    assert "render-only GitOps" in readme


@contextmanager
def _lookup_api(tmp_path: Path, secrets: list[dict]) -> Iterator[tuple[str, ...]]:
    """Serve just discovery/Secret reads to Helm; never contact a real cluster."""
    by_name = {s["metadata"]["name"]: copy.deepcopy(s) for s in secrets}
    # Helm adds release ownership on installation, not during template rendering.
    for secret in by_name.values():
        metadata = secret["metadata"]
        metadata.setdefault("labels", {})["app.kubernetes.io/managed-by"] = "Helm"
        metadata.setdefault("annotations", {}).update(
            {
                "meta.helm.sh/release-name": "aiperf-operator",
                "meta.helm.sh/release-namespace": DEFAULT_RENDER_NAMESPACE,
            }
        )
    resources: dict[str, dict[str, dict]] = {}
    for manifest in _helm_template("--set", "admissionWebhook.enabled=true"):
        version, kind = manifest["apiVersion"], manifest["kind"]
        resources.setdefault(version, {})[kind] = {
            "name": kind.lower() + "s",
            "kind": kind,
            "namespaced": "namespace" in manifest.get("metadata", {}),
            "verbs": ["get", "list"],
        }
    groups = [
        {
            "name": version.split("/")[0],
            "versions": [{"groupVersion": version, "version": version.split("/")[1]}],
            "preferredVersion": {
                "groupVersion": version,
                "version": version.split("/")[1],
            },
        }
        for version in sorted(resources)
        if "/" in version
    ]

    class LookupHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            responses = {
                "/version": {"major": "1", "minor": "33", "gitVersion": "v1.33.0"},
                "/api": {"kind": "APIVersions", "versions": ["v1"]},
                "/apis": {"kind": "APIGroupList", "groups": groups},
            }
            for version, kinds in resources.items():
                discovery_path = (
                    f"/apis/{version}" if "/" in version else f"/api/{version}"
                )
                responses[discovery_path] = {
                    "kind": "APIResourceList",
                    "groupVersion": version,
                    "resources": list(kinds.values()),
                }
            prefix = f"/api/v1/namespaces/{DEFAULT_RENDER_NAMESPACE}/secrets/"
            response = (
                by_name.get(path.removeprefix(prefix))
                if path.startswith(prefix)
                else responses.get(path)
            )
            if response is None:
                response = {
                    "kind": "Status",
                    "apiVersion": "v1",
                    "status": "Failure",
                    "reason": "NotFound",
                    "code": 404,
                }
                self.send_response(404)
            else:
                self.send_response(200)
            body = json.dumps(response).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), LookupHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    kubeconfig = tmp_path / "fake-kubeconfig.yaml"
    kubeconfig.write_text(
        yaml.safe_dump(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "clusters": [
                    {
                        "name": "fake",
                        "cluster": {"server": f"http://127.0.0.1:{server.server_port}"},
                    }
                ],
                "users": [{"name": "fake", "user": {}}],
                "contexts": [
                    {"name": "fake", "context": {"cluster": "fake", "user": "fake"}}
                ],
                "current-context": "fake",
            }
        )
    )
    kubeconfig.chmod(0o600)
    try:
        yield (
            "--kubeconfig",
            str(kubeconfig),
            "--dry-run=server",
            "--disable-openapi-validation",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_lookup_reuses_secret_bytes_across_ordinary_renders(tmp_path: Path) -> None:
    initial = _helm_template(
        "--set",
        "admissionWebhook.enabled=true",
        "--set",
        "evalObservation.enabled=true",
    )
    secrets = [d for d in initial if d.get("kind") == "Secret"]
    values = _values_with(
        {"admissionWebhook.enabled": True, "evalObservation.enabled": True}
    )
    with _lookup_api(tmp_path, secrets) as args:
        first = _render_values(tmp_path, values, *args)
        second = _render_values(tmp_path, values, *args)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout == second.stdout
    docs = [d for d in yaml.safe_load_all(first.stdout) if isinstance(d, dict)]
    for secret in secrets:
        assert (
            _find(docs, "Secret", secret["metadata"]["name"])["data"] == secret["data"]
        )
    tls = _find(docs, "Secret", "aiperf-operator-admission-webhook-tls")["data"]
    public = {
        "mode": "reused",
        "cert": base64.b64decode(tls["tls.crt"]).decode(),
        "ca": base64.b64decode(tls["ca.crt"]).decode(),
    }
    expected = hashlib.sha256(
        json.dumps(public, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    deployment = _find(docs, "Deployment", "aiperf-operator")
    assert (
        deployment["spec"]["template"]["metadata"]["annotations"][
            "checksum/admission-webhook-tls"
        ]
        == expected
    )


@pytest.mark.parametrize("key", [b"short", b"x" * 4097])
def test_invalid_reused_session_key_fails_upgrade(tmp_path: Path, key: bytes) -> None:
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": "aiperf-operator-eval-observe-session",
            "namespace": DEFAULT_RENDER_NAMESPACE,
        },
        "data": {"session-key": base64.b64encode(key).decode()},
    }
    with _lookup_api(tmp_path, [secret]) as args:
        result = _render_values(
            tmp_path, _values_with({"evalObservation.enabled": True}), *args
        )
    assert result.returncode != 0
    assert "32..4096 bytes" in result.stderr


@pytest.mark.parametrize(
    "overrides",
    [
        {"renderOnly": True, "admissionWebhook.enabled": True},
        {"renderOnly": True, "evalObservation.enabled": True},
    ],
)
def test_render_only_requires_external_secret_owners(
    tmp_path: Path, overrides: dict
) -> None:
    values = _values_with(overrides)
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    assert list(jsonschema.Draft7Validator(schema).iter_errors(values))
    result = _render_values(tmp_path, values)
    assert result.returncode != 0
    result = _render_values(tmp_path, values, "--skip-schema-validation")
    assert result.returncode != 0
    assert "renderOnly=true requires" in result.stderr


def test_render_only_external_secret_references_are_stable(tmp_path: Path) -> None:
    values = _values_with(
        {
            "renderOnly": True,
            "evalObservation.enabled": True,
            "evalObservation.sessionSecret": "external-session",
            "admissionWebhook.enabled": True,
            "admissionWebhook.certManager.enabled": True,
            "admissionWebhook.certManager.issuerRef": {
                "name": "issuer",
                "kind": "ClusterIssuer",
                "group": "cert-manager.io",
            },
        }
    )
    first = _render_values(tmp_path, values)
    second = _render_values(tmp_path, values)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout == second.stdout
    docs = [d for d in yaml.safe_load_all(first.stdout) if isinstance(d, dict)]
    assert not any(d.get("kind") == "Secret" for d in docs)
    deployment = _find(docs, "Deployment", "aiperf-operator")
    volumes = {v["name"]: v for v in deployment["spec"]["template"]["spec"]["volumes"]}
    assert volumes["eval-observe-session"]["secret"]["secretName"] == "external-session"


def test_read_only_results_storage_is_refused(tmp_path: Path) -> None:
    values = _values_with({"storage.accessMode": "ReadOnlyMany"})
    schema = json.loads((CHART_PATH / "values.schema.json").read_text())
    assert list(jsonschema.Draft7Validator(schema).iter_errors(values))
    for args in ((), ("--skip-schema-validation",)):
        result = _render_values(tmp_path, values, *args)
        assert result.returncode != 0
        diagnostic = "ReadOnlyMany" if args else "storage.accessMode"
        assert diagnostic in result.stderr.replace("/", ".")


@pytest.mark.parametrize(
    "feature, secret_name, diagnostic",
    [
        (
            "admissionWebhook.enabled",
            "aiperf-operator-admission-webhook-tls",
            "TLS Secret is incomplete",
        ),
        (
            "evalObservation.enabled",
            "aiperf-operator-eval-observe-session",
            "missing session-key",
        ),
    ],
)
def test_incomplete_existing_secrets_are_not_silently_replaced(
    tmp_path: Path,
    feature: str,
    secret_name: str,
    diagnostic: str,
) -> None:
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": secret_name, "namespace": DEFAULT_RENDER_NAMESPACE},
        "data": {},
    }
    with _lookup_api(tmp_path, [secret]) as args:
        result = _render_values(tmp_path, _values_with({feature: True}), *args)
    assert result.returncode != 0
    assert diagnostic in result.stderr
