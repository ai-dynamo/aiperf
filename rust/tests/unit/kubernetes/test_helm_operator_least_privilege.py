# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chart-render invariants for operator least-privilege and index mount access.

Pins two invariants:
- The operator ClusterRole must not hold cluster-wide ``list``/``watch`` on
  secrets. Preflight only reads named secrets, so ``get`` is sufficient;
  ``resourcequotas`` genuinely needs ``list`` (namespaced resource-quota
  listing). ``create``/``patch`` are a different
  matter: the operator mints the bootstrap Secret in the *workload's* namespace,
  so the cluster-wide default scope (``--all-namespaces``) needs them
  cluster-wide, while the namespace-limited mode must not have them there.
- The results-server results mount must NOT be read-only: it opens the
  operator-written WAL-mode SQLite runs index, and a WAL reader has to be able
  to create the ``-shm`` sidecar.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pytest import param

from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE

CHART_PATH = Path(__file__).parents[3] / "deploy" / "helm" / "aiperf-operator"

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None or not CHART_PATH.exists(),
    reason="helm CLI and the aiperf-operator chart are required",
)


def _render(*extra: str) -> list[dict[str, Any]]:
    """Render the chart and return its YAML documents."""
    import yaml

    out = subprocess.check_output(
        [
            "helm",
            "template",
            "aiperf-operator",
            str(CHART_PATH),
            "-n",
            DEFAULT_OPERATOR_NAMESPACE,
            *extra,
        ],
        text=True,
    )
    return [doc for doc in yaml.safe_load_all(out) if isinstance(doc, dict)]


def _operator_cluster_role(docs: list[dict[str, Any]]) -> dict[str, Any]:
    for doc in docs:
        if (
            doc.get("kind") == "ClusterRole"
            and doc["metadata"]["name"] == "aiperf-operator"
        ):
            return doc
    raise AssertionError("operator ClusterRole not rendered")


def _rules_for(cluster_role: dict[str, Any], resource: str) -> list[dict[str, Any]]:
    return [
        rule
        for rule in cluster_role.get("rules", [])
        if resource in rule.get("resources", []) and "" in rule.get("apiGroups", [])
    ]


def _container(docs: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for doc in docs:
        if doc.get("kind") != "Deployment":
            continue
        for container in doc["spec"]["template"]["spec"]["containers"]:
            if container["name"] == name:
                return container
    raise AssertionError(f"container {name!r} not rendered")


def test_cluster_role_secret_verbs_match_the_operator_scope() -> None:
    """Cluster-wide Secret ``create`` is required in the default scope only.

    With an empty ``operator.watchNamespaces`` the deployment renders
    ``--all-namespaces`` and the bootstrap Secret is created in the *workload's*
    namespace (``aiperf_kube::operator::handlers::bootstrap``, reached
    with the reconciled job's namespace from ``create.rs`` and its callers),
    so no chart-time namespaced Role can cover it and ``create`` has to be
    cluster-wide. With a non-empty watch list the namespaced Role is the only
    grant and the ClusterRole must stay read-only on secrets.
    """
    default_verbs: set[str] = set()
    for rule in _rules_for(_operator_cluster_role(_render()), "secrets"):
        default_verbs |= set(rule["verbs"])
    assert default_verbs == {"get", "create", "patch"}, (
        "the cluster-wide default must be able to mint the bootstrap Secret in "
        f"the workload's namespace; got {sorted(default_verbs)}"
    )
    assert {"list", "watch", "update", "delete"}.isdisjoint(default_verbs), (
        "the operator never enumerates, rewrites or deletes Secrets; cleanup is "
        f"by OwnerReferences; got {sorted(default_verbs)}"
    )

    scoped_rules = _rules_for(
        _operator_cluster_role(_render("--set", "operator.watchNamespaces={team-a}")),
        "secrets",
    )
    assert scoped_rules, "no core/secrets rule rendered"
    for rule in scoped_rules:
        assert set(rule["verbs"]) == {"get"}, (
            "a namespace-limited operator must not hold cluster-wide Secret "
            f"create/patch; got {rule['verbs']}"
        )


def _operator_secret_docs(
    docs: list[dict[str, Any]], kind: str
) -> list[dict[str, Any]]:
    return [
        doc
        for doc in docs
        if doc.get("kind") == kind
        and doc["metadata"]["name"] == "aiperf-operator-operator-secrets"
    ]


def test_operator_secret_roles_grant_exactly_get_and_create() -> None:
    roles = _operator_secret_docs(_render(), "Role")
    assert roles, "operator secrets Role not rendered"
    for role in roles:
        assert role["rules"] == [
            {
                "apiGroups": [""],
                "resources": ["secrets"],
                "verbs": ["get", "create", "patch"],
            }
        ]


def test_operator_secret_roles_cover_deduplicated_namespaces_in_stable_order() -> None:
    docs = _render(
        "--set", "benchmarkRbacNamespaces={team-a,aiperf-system,team-b}",
        "--set", "operator.watchNamespaces={team-b,team-c,aiperf-system}",
    )  # fmt: skip
    for kind in ("Role", "RoleBinding"):
        namespaces = [
            d["metadata"]["namespace"] for d in _operator_secret_docs(docs, kind)
        ]
        assert namespaces == [
            DEFAULT_OPERATOR_NAMESPACE,
            "team-a",
            "team-b",
            "team-c",
        ]
    # No Namespace objects are ever created by the chart.
    assert not [d for d in docs if d.get("kind") == "Namespace"]


@pytest.mark.parametrize(
    "extra,expected_sa",
    [
        param((), "aiperf-operator", id="default-sa"),
        param(("--set", "serviceAccount.name=custom-op"), "custom-op", id="custom-sa"),
        param(
            (
                "--set", "serviceAccount.create=false",
                "--set", "serviceAccount.name=pre-provisioned",
            ),
            "pre-provisioned",
            id="pre-provisioned-sa",
        ),
    ],
)  # fmt: skip
def test_operator_secret_rolebinding_binds_only_operator_service_account(
    extra: tuple[str, ...], expected_sa: str
) -> None:
    docs = _render("--set", "operator.watchNamespaces={team-a}", *extra)
    bindings = _operator_secret_docs(docs, "RoleBinding")
    assert len(bindings) == 2
    for binding in bindings:
        assert binding["roleRef"] == {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": "aiperf-operator-operator-secrets",
        }
        # Subject lives in the release namespace even for other target namespaces.
        assert binding["subjects"] == [
            {
                "kind": "ServiceAccount",
                "name": expected_sa,
                "namespace": DEFAULT_OPERATOR_NAMESPACE,
            }
        ]


def test_rbac_create_false_emits_no_operator_secret_rbac() -> None:
    docs = _render(
        "--set", "rbac.create=false",
        "--set", "serviceAccount.create=false",
        "--set", "serviceAccount.name=pre-provisioned",
    )  # fmt: skip
    assert not _operator_secret_docs(docs, "Role")
    assert not _operator_secret_docs(docs, "RoleBinding")


@pytest.mark.parametrize(
    "extra",
    [
        param((), id="cluster-wide-default"),
        param(("--set", "operator.watchNamespaces={team-a}"), id="namespace-limited"),
    ],
)  # fmt: skip
def test_secret_write_verbs_never_reach_a_workload_service_account(
    extra: tuple[str, ...],
) -> None:
    """Only the operator ServiceAccount may mint or patch Secrets, in either mode.

    The cluster-wide grant lands on the operator ClusterRole and the namespaced
    grant on ``<fullname>-operator-secrets``; both bind the operator
    ServiceAccount alone. Benchmark, sweep-controller, metrics-discovery and
    helm-test identities never receive a Secret write verb.
    """
    docs = _render(
        "--set", "benchmarkRbacNamespaces={team-a}",
        "--set", "serverMetricsDiscoveryNamespaces={dynamo}",
        *extra,
    )  # fmt: skip
    for doc in docs:
        if doc.get("kind") not in {"Role", "ClusterRole"}:
            continue
        for rule in doc.get("rules", []):
            if "secrets" not in rule.get("resources", []) and "*" not in rule.get(
                "resources", []
            ):
                continue
            name = doc["metadata"]["name"]
            if name == "aiperf-operator-operator-secrets":
                assert set(rule["verbs"]) == {"get", "create", "patch"}
            elif name == "aiperf-operator":
                # The operator ClusterRole: read-only in the limited mode,
                # read + mint in the cluster-wide default.
                assert set(rule["verbs"]) <= {"get", "create", "patch"}, (
                    f"{doc['kind']}/{name}: {rule['verbs']}"
                )
            else:
                assert set(rule["verbs"]) <= {"get"}, f"{doc['kind']}/{name}"
            assert "*" not in rule["verbs"] and "*" not in rule["resources"]
    # Benchmark/default/sweep ServiceAccounts are never bound to the secrets Role.
    for binding in _operator_secret_docs(docs, "RoleBinding"):
        assert all(s["name"] == "aiperf-operator" for s in binding["subjects"]), (
            binding["subjects"]
        )


@pytest.mark.parametrize(
    "verb",
    [
        param("get", id="get"),
        param("list", id="list"),
    ],
)  # fmt: skip
def test_cluster_role_resourcequotas_keeps_enumeration_verbs(verb: str) -> None:
    rules = _rules_for(_operator_cluster_role(_render()), "resourcequotas")
    assert rules, "no core/resourcequotas rule rendered"
    assert any(verb in rule["verbs"] for rule in rules)


def test_results_server_results_mount_is_writable() -> None:
    mounts = _container(_render(), "results-server")["volumeMounts"]
    results = next(m for m in mounts if m["name"] == "results")
    assert not results.get("readOnly"), (
        "the results-server opens the WAL-mode runs index, which needs to create "
        "the -shm sidecar; a read-only mount silently disables the index"
    )


def test_dashboard_results_mount_stays_read_only() -> None:
    mounts = _container(_render("--set", "dashboard.enabled=true"), "dashboard")[
        "volumeMounts"
    ]
    results = next(m for m in mounts if m["name"] == "results")
    assert results.get("readOnly") is True


def _render_failure(*extra: str) -> str:
    """Render the chart expecting failure; return Helm's combined output."""
    result = subprocess.run(
        [
            "helm",
            "template",
            "aiperf-operator",
            str(CHART_PATH),
            "-n",
            DEFAULT_OPERATOR_NAMESPACE,
            *extra,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, "the chart rendered a namespace pattern"
    return result.stdout + result.stderr


@pytest.mark.parametrize(
    "setting",
    [
        param("operator.watchNamespaces={team-*}", id="glob"),
        param("operator.watchNamespaces={team-[ab]}", id="character-class"),
        param("operator.watchNamespaces={!kube-system}", id="exclusion"),
        param("operator.watchNamespaces={team-a\\,team-b}", id="comma-list"),
        param("benchmarkRbacNamespaces={bench-?}", id="benchmark-namespace-glob"),
    ],
)
def test_namespace_patterns_fail_the_render_instead_of_dropping_secret_rights(
    setting: str,
) -> None:
    """A pattern would render a Role matching no real namespace while also
    suppressing the cluster-wide Secret create/patch fallback, leaving the
    namespaces the pattern actually selects unable to mint the bootstrap Secret.
    The render must refuse it by name rather than ship that silent gap."""
    output = _render_failure("--set", setting)
    assert setting.split("=", 1)[0] in output.replace("/", "."), output
    # Schema-aware renders reject first; the original actionable template guard
    # must remain intact even when schema validation is explicitly bypassed.
    output = _render_failure("--set", setting, "--skip-schema-validation")
    assert "is a namespace pattern, not a literal namespace name" in output, output
    assert "leave operator.watchNamespaces empty" in output, output


def test_literal_namespaces_still_render_and_the_default_keeps_the_cluster_fallback() -> (
    None
):
    literal = _render("--set", "operator.watchNamespaces={team-a,team-b}")
    roles = {
        doc["metadata"]["namespace"]
        for doc in literal
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"].endswith("-operator-secrets")
    }
    assert {"team-a", "team-b"} <= roles
    assert not [
        rule
        for rule in _rules_for(_operator_cluster_role(literal), "secrets")
        if "create" in rule["verbs"]
    ], "a literal namespace list must keep the ClusterRole free of Secret writes"

    default_verbs = {
        verb
        for rule in _rules_for(_operator_cluster_role(_render()), "secrets")
        for verb in rule["verbs"]
    }
    assert {"create", "patch"} <= default_verbs, (
        "the empty-list cluster-wide default must keep its deliberate cluster-wide "
        "Secret create/patch grant"
    )


def test_patterns_are_allowed_when_rbac_is_provisioned_out_of_band() -> None:
    """``rbac.create=false`` renders no namespaced Secret Role, so a pattern cannot
    silently drop a grant; the documented out-of-band path stays usable."""
    docs = _render(
        "--set", "operator.watchNamespaces={team-*}", "--set", "rbac.create=false"
    )
    assert not [
        doc
        for doc in docs
        if doc.get("kind") == "Role"
        and doc["metadata"]["name"].endswith("-operator-secrets")
    ]
