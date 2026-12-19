# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity controls for the Kubernetes CRD, protocol, and documentation contracts.

Each test pins one expectation measured against the *current* Python main
(ai-dynamo/aiperf at ``da03753e8204471d88478e760821ea9bc168e235``). Controls the
native baseline meets pass; each still-open gap is a strict ``xfail`` naming the
gap, so the default suite stays green and closing a gap flips its control to
an unexpected pass that must drop the marker. They inspect files only, so they
fail on content, never on a missing symbol:

* unsupported runtime keys that the CRDs must refuse rather than silently prune;
* the remote-dataset spec's controller-owned acquisition and pinning contract;
* the Kubernetes condition/annotation vocabulary documentation.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tools.repo_layout import PUBLISHED_NATIVE_DOCS, REPO_ROOT  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]

TEMPLATES = ROOT / "deploy" / "helm" / "aiperf-operator" / "templates"
PRODUCTION_DOC = PUBLISHED_NATIVE_DOCS / "kubernetes" / "production.md"

CRD_NAMES = ("crd-aiperfjob.yaml", "crd-aiperfsweep.yaml")

_INLINE_DIRECTIVE = re.compile(r"\{\{[^}]*\}\}")


def _load_template(path: Path) -> dict:
    lines = [
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("{{-")
    ]
    return yaml.safe_load(_INLINE_DIRECTIVE.sub("PLACEHOLDER", "\n".join(lines)))


def _runtime_nodes(name: str) -> dict[str, dict]:
    schema = _load_template(TEMPLATES / name)["spec"]["versions"][0]["schema"][
        "openAPIV3Schema"
    ]
    spec = schema["properties"]["spec"]["properties"]
    return {
        "spec.runtime": spec["runtime"],
        "spec.benchmark.runtime": spec["benchmark"]["properties"]["runtime"],
    }


class TestUnsupportedRuntimeKeysAreRefusedNotPruned:
    """An undeclared key is pruned by the apiserver before any decoder sees it."""

    @pytest.mark.parametrize("name", CRD_NAMES)
    @pytest.mark.parametrize(
        "key",
        [
            "recordProcessors",
            "recordProcessorsPerPod",
            "workersPerPod",
            "datasetApiBaseUrl",
            "serviceRunType",
            "communication",
        ],
    )
    def test_unsupported_key_is_declared_and_refused(self, name: str, key: str) -> None:
        rule = f"!has(self.{key})"
        for placement, node in _runtime_nodes(name).items():
            assert key in node["properties"], (
                f"{name} {placement}: {key} must be declared to prevent pruning"
            )
            rules = [r["rule"] for r in node.get("x-kubernetes-validations", [])]
            assert rule in rules, (
                f"{name} {placement}: unsupported key {key} must be refused by `{rule}`"
            )


class TestKubernetesVocabularyDocumentation:
    def test_dataset_ready_condition_is_documented(self) -> None:
        assert "DatasetReady" in PRODUCTION_DOC.read_text(), (
            "docs/rust/kubernetes/production.md lists the status conditions but omits "
            "Python AIPerf's DatasetReady (False/DatasetUnavailable on a dataset "
            "failure)"
        )


class TestRuntimeUiEnumKeepsNativeAdditions:
    """Python main admits ``dashboard``/``none``/``simple``; native adds nothing,
    so the native enum must be a superset of Python AIPerf's."""

    @pytest.mark.xfail(
        strict=True,
        reason="open parity gap: the native CRDs refuse a Python AIPerf-authored runtime.ui: dashboard",
    )
    @pytest.mark.parametrize("name", CRD_NAMES)
    def test_runtime_ui_admits_the_python_aiperf_dashboard_value(
        self, name: str
    ) -> None:
        for placement, node in _runtime_nodes(name).items():
            members = set(node["properties"]["ui"].get("enum", []))
            assert {"dashboard", "none", "simple"} <= members, (
                f"{name} {placement}: runtime.ui admits {sorted(members)}; a "
                "Python-authored CR with `ui: dashboard` is refused at admission "
                "although the operator pins every in-cluster controller to simple"
            )


RBAC_DOC = PUBLISHED_NATIVE_DOCS / "kubernetes" / "rbac-security.md"
DASHBOARD_DOC = PUBLISHED_NATIVE_DOCS / "kubernetes" / "dashboard-ui.md"


class TestLeastPrivilegeAndDeploymentRecords:
    """Accepted deviations from the Python operator stay recorded, not implied."""

    def test_rbac_doc_records_the_python_get_only_baseline_and_the_alternative(
        self,
    ) -> None:
        text = RBAC_DOC.read_text()
        assert "Comparison with the Python chart" in text
        assert "`secrets: get` only" in text
        assert "operator.watchNamespaces" in text

    def test_dashboard_doc_records_limitations_without_claiming_plotly_parity(
        self,
    ) -> None:
        text = DASHBOARD_DOC.read_text()
        assert "Differences from the Python AIPerf dashboard sidecar" in text
        for limitation in ("PNG or HTML export", "custom plot configuration", "no-op"):
            assert limitation in text, limitation
        assert "is not a Plotly implementation" in text
        assert "Plotly parity" not in text

    def test_dashboard_refresh_stays_an_accepted_noop_in_source(self) -> None:
        source = (ROOT / "crates" / "aiperf" / "src" / "kube" / "roles.rs").read_text()
        assert '"/admin/refresh"' in source
        assert '"status": "no_op"' in source
