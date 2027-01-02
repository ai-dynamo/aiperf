# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for aiperf.kubernetes.cr_refs.

``cr_refs`` is the canonical source for (group, version, plural) CRD triples.
Any divergence between the constants and the CRD manifests means CustomObjectsApi
calls fail. These tests pin the values against the CRD manifest and against
their format.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from pytest import param

from aiperf.kubernetes import cr_refs

_CRD_TEMPLATES_DIR = (
    Path(__file__).resolve().parents[3]
    / "deploy"
    / "helm"
    / "aiperf-operator"
    / "templates"
)
_CRD_JOB_MANIFEST = _CRD_TEMPLATES_DIR / "crd-aiperfjob.yaml"
_CRD_SWEEP_MANIFEST = _CRD_TEMPLATES_DIR / "crd-aiperfsweep.yaml"
_CRD_EVAL_MANIFEST = _CRD_TEMPLATES_DIR / "crd-aiperfeval.yaml"


class TestAIPerfJobRefs:
    """AIPerfJob CRD coordinate literals."""

    def test_group_version_plural_values(self) -> None:
        assert cr_refs.AIPERF_JOB_GROUP == "aiperf.nvidia.com"
        assert cr_refs.AIPERF_JOB_VERSION == "v1alpha1"
        assert cr_refs.AIPERF_JOB_PLURAL == "aiperfjobs"

    def test_api_version_is_group_slash_version(self) -> None:
        assert cr_refs.AIPERF_JOB_API_VERSION == "aiperf.nvidia.com/v1alpha1"
        expected = f"{cr_refs.AIPERF_JOB_GROUP}/{cr_refs.AIPERF_JOB_VERSION}"
        assert expected == cr_refs.AIPERF_JOB_API_VERSION


class TestJobSetRefs:
    """JobSet CRD coordinates must match the upstream jobset-operator."""

    def test_group_version_plural_values(self) -> None:
        assert cr_refs.JOBSET_GROUP == "jobset.x-k8s.io"
        assert cr_refs.JOBSET_VERSION == "v1alpha2"
        assert cr_refs.JOBSET_PLURAL == "jobsets"

    def test_api_version_is_group_slash_version(self) -> None:
        assert cr_refs.JOBSET_API_VERSION == "jobset.x-k8s.io/v1alpha2"


class TestKueueRefs:
    """Kueue CRD coordinates (optional, used by operator preflight)."""

    def test_group_version_plural_values(self) -> None:
        assert cr_refs.KUEUE_GROUP == "kueue.x-k8s.io"
        assert cr_refs.KUEUE_VERSION == "v1beta1"
        assert cr_refs.KUEUE_LOCALQUEUE_PLURAL == "localqueues"


class TestFormatInvariants:
    """Every CRD triple must be shaped correctly to survive CustomObjectsApi."""

    @pytest.mark.parametrize(
        "group",
        [cr_refs.AIPERF_JOB_GROUP, cr_refs.JOBSET_GROUP, cr_refs.KUEUE_GROUP],
    )
    def test_group_is_dns_style_domain(self, group: str) -> None:
        """Kubernetes API groups are DNS-style — must have at least one dot and
        only lowercase letters, digits, dots, and hyphens."""
        assert "." in group
        assert re.fullmatch(r"[a-z0-9.\-]+", group)

    @pytest.mark.parametrize(
        "version",
        [cr_refs.AIPERF_JOB_VERSION, cr_refs.JOBSET_VERSION, cr_refs.KUEUE_VERSION],
    )
    def test_version_is_lowercase_v_prefixed(self, version: str) -> None:
        """API versions are always 'v<N>' optionally with 'alpha'/'beta' suffix."""
        assert re.fullmatch(r"v\d+((alpha|beta)\d+)?", version)

    @pytest.mark.parametrize(
        "plural",
        [
            cr_refs.AIPERF_JOB_PLURAL,
            cr_refs.JOBSET_PLURAL,
            cr_refs.KUEUE_LOCALQUEUE_PLURAL,
        ],
    )
    def test_plural_is_lowercase_ends_in_s(self, plural: str) -> None:
        """Plurals are routed into the REST URL path; kubectl convention is
        lowercase with a trailing 's'."""
        assert plural == plural.lower()
        assert plural.endswith("s")


def _load_crd_manifest(manifest: Path) -> dict:
    """Parse a Helm-templated CRD manifest into a dict.

    The generated CRDs are plain YAML except for a handful of Helm expressions.
    Two shapes appear: standalone control-flow lines (``{{- with ... }}``,
    ``{{- end }}``, ``{{- include ... }}``) that must be dropped entirely so
    they don't leave a dangling scalar, and inline expressions (the templated
    ``spec.image`` / ``spec.imagePullPolicy`` defaults) that are replaced with a
    scalar placeholder. The result is valid YAML.
    """
    assert manifest.exists(), f"CRD manifest not found at {manifest}"
    lines = [
        line
        for line in manifest.read_text().splitlines()
        if not line.lstrip().startswith("{{-")
    ]
    cleaned = re.sub(r"{{[^}]*}}", "PLACEHOLDER", "\n".join(lines))
    return yaml.safe_load(cleaned)


@pytest.mark.skipif(
    not _CRD_TEMPLATES_DIR.exists(),
    reason="deploy/helm/aiperf-operator is not present in this checkout",
)
class TestCRDManifestPinning:
    """cr_refs must stay in sync with every Helm CRD manifest."""

    @pytest.mark.parametrize(
        "manifest, expected_group",
        [
            param(_CRD_JOB_MANIFEST, cr_refs.AIPERF_JOB_GROUP, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, cr_refs.AIPERF_SWEEP_GROUP, id="aiperfsweep"),
            param(_CRD_EVAL_MANIFEST, cr_refs.AIPERF_EVAL_GROUP, id="aiperfeval"),
        ],
    )  # fmt: skip
    def test_group_matches_crd_manifest(
        self, manifest: Path, expected_group: str
    ) -> None:
        doc = _load_crd_manifest(manifest)
        assert doc["spec"]["group"] == expected_group

    @pytest.mark.parametrize(
        "manifest, expected_plural",
        [
            param(_CRD_JOB_MANIFEST, cr_refs.AIPERF_JOB_PLURAL, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, cr_refs.AIPERF_SWEEP_PLURAL, id="aiperfsweep"),
            param(_CRD_EVAL_MANIFEST, cr_refs.AIPERF_EVAL_PLURAL, id="aiperfeval"),
        ],
    )  # fmt: skip
    def test_plural_matches_crd_manifest(
        self, manifest: Path, expected_plural: str
    ) -> None:
        doc = _load_crd_manifest(manifest)
        assert doc["spec"]["names"]["plural"] == expected_plural

    @pytest.mark.parametrize(
        "manifest, expected_version",
        [
            param(_CRD_JOB_MANIFEST, cr_refs.AIPERF_JOB_VERSION, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, cr_refs.AIPERF_SWEEP_VERSION, id="aiperfsweep"),
            param(_CRD_EVAL_MANIFEST, cr_refs.AIPERF_EVAL_VERSION, id="aiperfeval"),
        ],
    )  # fmt: skip
    def test_version_served_by_crd_manifest(
        self, manifest: Path, expected_version: str
    ) -> None:
        """The CRD declares its served versions under spec.versions[*].name."""
        doc = _load_crd_manifest(manifest)
        names = [v.get("name") for v in doc["spec"]["versions"]]
        assert expected_version in names


_CONFIG_V2_SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "contracts"
    / "config"
    / "v2"
    / "aiperf-config.schema.json"
)


@pytest.mark.skipif(
    not _CRD_TEMPLATES_DIR.exists(),
    reason="deploy/helm/aiperf-operator is not present in this checkout",
)
class TestCRDConfigSchemaParity:
    """The CRDs embed the same Config-v2 authoring contract as the shared schema.

    ``spec.benchmark.endpoint.type`` must admit exactly the same endpoint ids in
    both surfaces; the operator passes ``spec.benchmark`` verbatim into native
    materialization, so a CRD-only rejection silently excludes ids the native
    CLI accepts.
    """

    @pytest.mark.parametrize(
        "manifest",
        [
            param(_CRD_JOB_MANIFEST, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, id="aiperfsweep"),
        ],
    )
    def test_endpoint_type_enum_matches_shared_schema(self, manifest: Path) -> None:
        doc = _load_crd_manifest(manifest)
        crd_enum = doc["spec"]["versions"][0]["schema"]["openAPIV3Schema"][
            "properties"
        ]["spec"]["properties"]["benchmark"]["properties"]["endpoint"]["properties"][
            "type"
        ]["enum"]
        schema = json.loads(_CONFIG_V2_SCHEMA.read_text())
        schema_enum = schema["$defs"]["EndpointType"]["enum"]
        assert sorted(crd_enum) == sorted(schema_enum)

    @pytest.mark.parametrize(
        "manifest",
        [
            param(_CRD_JOB_MANIFEST, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, id="aiperfsweep"),
        ],
    )
    def test_endpoint_transport_enum_matches_shared_schema(
        self, manifest: Path
    ) -> None:
        """``endpoint.transport`` admits exactly the schema's TransportType ids.

        The native authoring layer validates endpoint-level transport against
        that enum, so a broader CRD enum would admit values the
        native materializer rejects.
        """
        doc = _load_crd_manifest(manifest)
        crd_enum = doc["spec"]["versions"][0]["schema"]["openAPIV3Schema"][
            "properties"
        ]["spec"]["properties"]["benchmark"]["properties"]["endpoint"]["properties"][
            "transport"
        ]["enum"]
        schema = json.loads(_CONFIG_V2_SCHEMA.read_text())
        schema_enum = schema["$defs"]["TransportType"]["enum"]
        assert sorted(crd_enum) == sorted(schema_enum)

    @pytest.mark.parametrize(
        "manifest",
        [
            param(_CRD_JOB_MANIFEST, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, id="aiperfsweep"),
        ],
    )
    def test_benchmark_keys_are_schema_advertised(self, manifest: Path) -> None:
        """``spec.benchmark`` must not advertise keys the frozen schema dropped.

        The operator passes ``spec.benchmark`` verbatim into native
        materialization, so a CRD-only key green-lights authoring the native
        decoder rejects (a Python AIPerf-only ``logging`` block would be exactly
        that lie). The subset direction is the contract: the schema
        may advertise native-only keys the CRDs do not surface.
        """
        doc = _load_crd_manifest(manifest)
        crd_keys = set(
            doc["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"][
                "spec"
            ]["properties"]["benchmark"]["properties"]
        )
        schema = json.loads(_CONFIG_V2_SCHEMA.read_text())
        schema_keys = set(schema["$defs"]["BenchmarkConfig"]["properties"])
        assert crd_keys <= schema_keys, (
            "CRD-advertised benchmark keys missing from the frozen schema: "
            f"{sorted(crd_keys - schema_keys)}"
        )

    @pytest.mark.parametrize(
        "manifest",
        [
            param(_CRD_JOB_MANIFEST, id="aiperfjob"),
            param(_CRD_SWEEP_MANIFEST, id="aiperfsweep"),
        ],
    )
    def test_benchmark_runtime_keys_are_schema_advertised(self, manifest: Path) -> None:
        """Accepted runtime keys are schema-backed, including supported aliases.

        Six unsupported keys are absent from Config v2 but declared with refusing
        CEL rules so Kubernetes rejects them instead of silently pruning them.
        The prepared-corpus snake_case alias must survive with its null opt-out.
        Every other CRD key must still come from the shared schema.
        """
        doc = _load_crd_manifest(manifest)
        runtime = doc["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"][
            "spec"
        ]["properties"]["benchmark"]["properties"]["runtime"]
        properties = runtime["properties"]
        crd_keys = set(properties)
        schema = json.loads(_CONFIG_V2_SCHEMA.read_text())
        schema_keys = set(schema["$defs"]["RuntimeConfig"]["properties"])
        unsupported_keys = {
            "recordProcessors",
            "recordProcessorsPerPod",
            "workersPerPod",
            "datasetApiBaseUrl",
            "serviceRunType",
            "communication",
        }
        rules = {entry["rule"] for entry in runtime["x-kubernetes-validations"]}
        assert unsupported_keys <= crd_keys
        assert unsupported_keys.isdisjoint(schema_keys)
        assert {f"!has(self.{key})" for key in unsupported_keys} <= rules

        alias, canonical = "prepared_corpus_base_url", "preparedCorpusBaseUrl"
        assert canonical in schema_keys
        assert properties[alias] == properties[canonical]
        assert properties[alias]["nullable"] is True
        accepted_keys = crd_keys - unsupported_keys - {alias}
        assert accepted_keys <= schema_keys, (
            "CRD-advertised runtime keys missing from the frozen schema: "
            f"{sorted(accepted_keys - schema_keys)}"
        )
