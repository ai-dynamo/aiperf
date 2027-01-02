# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-only checks for the Config-v2 CRD projection in ``tools/generate_crds.py``.

The projection is the only thing standing between the committed Config-v2
schema and the schema the apiserver actually enforces, so a node it silently
drops is a node the apiserver silently prunes from every stored CR.
"""

import json
import re

import yaml

from tools import generate_crds
from tools.generate_crds import ROOT, _convert_schema
from tools.repo_layout import REPO_ROOT as REPOSITORY_ROOT

CRD_TEMPLATES = (
    ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml",
    ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfsweep.yaml",
)


def _config_schema() -> dict:
    return json.loads(
        (ROOT / "contracts/config/v2/aiperf-config.schema.json").read_text()
    )


def _load_crd(path) -> dict:
    """Load a CRD template, dropping the Helm directives the CRD body does not use.

    The CRD bodies carry templating only in the metadata ``labels`` block, in
    the two ``spec.properties.<field>.default`` values, and inside two quoted
    ``description`` scalars. Every Helm *directive* opens with ``{{-``; a
    continuation line of a quoted scalar opens with ``{{ "`` and is ordinary
    YAML content, so the two are distinguishable without tracking quoting.
    """
    kept = []
    for line in path.read_text().splitlines():
        if line.strip().startswith("{{-"):
            continue
        match = re.match(r"^(\s*[A-Za-z0-9_.-]+:)\s*\{\{.*$", line)
        kept.append(f"{match.group(1)} HELM" if match else line)
    return yaml.safe_load("\n".join(kept))


def _dataset_stream_config_nodes(crd: dict) -> list[dict]:
    """Every ``config`` node under ``datasetStreams``/``shadowReplay``."""
    spec = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"]
    benchmark = spec["properties"]["benchmark"]
    stream = benchmark["properties"]["datasetStreams"]["properties"]["items"]["items"][
        "properties"
    ]
    nodes = [
        stream[name]["properties"]["config"]
        for name in ("source", "format", "sessionProgram")
    ]
    actions = benchmark["properties"]["shadowReplay"]["properties"]["actions"]
    nodes.append(actions["additionalProperties"]["properties"]["config"])
    return nodes


def test_a_free_form_value_map_keeps_its_authored_keys() -> None:
    """``dict[str, Any]`` must project to a preserving node, not a bare object.

    ``StreamingComponentConfig.config`` is ``additionalProperties: {$ref:
    JsonValue}`` and ``JsonValue`` is the empty schema, so the converted
    ``additionalProperties`` is ``{}``. Emitting nothing there leaves
    ``type: object`` with no advertised key, which the apiserver prunes down to
    an empty map — the factory-owned payload the user authored never reaches
    the materializer.
    """
    schema = _config_schema()
    converted = _convert_schema(
        schema["$defs"]["StreamingComponentConfig"], schema["$defs"], 0
    )
    config = converted["properties"]["config"]
    assert config.get("x-kubernetes-preserve-unknown-fields") is True, config


def test_the_committed_crds_preserve_every_streaming_component_config() -> None:
    """The checked-in CRDs preserve every streaming-component config."""
    for template in CRD_TEMPLATES:
        for node in _dataset_stream_config_nodes(_load_crd(template)):
            assert node.get("x-kubernetes-preserve-unknown-fields") is True, (
                template.name,
                node,
            )


def test_the_projection_emits_no_bare_free_form_object() -> None:
    """No projected node may be ``type: object`` with nothing advertised.

    A bare object accepts any value and stores none of it, which is never the
    intended projection of a Config-v2 map.
    """
    schema = _config_schema()
    converted = _convert_schema(
        schema["$defs"]["StreamingComponentConfig"], schema["$defs"], 0
    )

    def walk(node, path):
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" and not any(
            key in node
            for key in (
                "properties",
                "additionalProperties",
                "x-kubernetes-preserve-unknown-fields",
            )
        ):
            raise AssertionError(f"bare free-form object at {path}: {node}")
        for name, child in (node.get("properties") or {}).items():
            walk(child, f"{path}.{name}")
        walk(node.get("items"), f"{path}[]")
        walk(node.get("additionalProperties"), f"{path}{{}}")

    walk(converted, "StreamingComponentConfig")


def test_committed_crds_never_forbid_unknown_fields_beside_named_fields() -> None:
    """Kubernetes rejects this combination before any workload can be admitted."""
    for template in CRD_TEMPLATES:
        crd = _load_crd(template)

        def walk(node, path="openAPIV3Schema", template=template):
            if not isinstance(node, dict):
                return
            assert not (
                "properties" in node and node.get("additionalProperties") is False
            ), (
                f"{template.name}: {path} combines properties with additionalProperties: false"
            )
            for name, child in (node.get("properties") or {}).items():
                walk(child, f"{path}.{name}")
            walk(node.get("items"), f"{path}[]")
            additional = node.get("additionalProperties")
            if isinstance(additional, dict):
                walk(additional, f"{path}{{}}")

        walk(crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"])


def test_rule_catalog_covers_every_kind_and_stays_generated() -> None:
    document = (REPOSITORY_ROOT / "docs/rust/kubernetes/crd-validation.md").read_text()
    assert generate_crds.splice_rule_catalog(document) == document
    catalog = generate_crds.render_rule_catalog()
    for kind in ("AIPerfJob", "AIPerfSweep", "AIPerfEval"):
        assert f"{kind}: " in catalog
    assert "self.input == oldSelf.input" in catalog
    assert "spec.runtime.helper.image.platform" in catalog
    assert "spec.runtime.dindImage.platform" in catalog
    assert "Resume requests must advance" not in catalog


def test_empty_validation_lists_are_never_rendered() -> None:
    node = {"type": "object"}
    generate_crds._add_validation_rules(node, ())
    assert "x-kubernetes-validations" not in node
    for template in CRD_TEMPLATES:
        assert "x-kubernetes-validations: []" not in template.read_text()


def test_worker_ordering_does_not_admit_or_cast_arbitrary_strings() -> None:
    schema = _config_schema()
    runtime = _convert_schema(schema["$defs"]["RuntimeConfig"], schema["$defs"], 0)
    for key in ("workers", "workersMin"):
        field = runtime["properties"][key]
        assert field["type"] == "integer"
        assert "x-kubernetes-int-or-string" not in field
    generate_crds._decorate_runtime_node(runtime)
    assert any(
        "int(self.workersMin)" in rule["rule"]
        for rule in runtime["x-kubernetes-validations"]
    )


def test_the_generator_module_is_importable_without_a_built_cli() -> None:
    """The projection helpers stay source-only; only ``main`` needs the binary."""
    assert callable(generate_crds.envelope_subtrees)


def _server_profiler_nodes(crd: dict) -> list[dict]:
    spec = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"]
    if "benchmark" in spec["properties"]:
        benchmark = spec["properties"]["benchmark"]
    else:
        benchmark = spec["properties"]["template"]["properties"]["spec"]["properties"][
            "benchmark"
        ]
    return [benchmark["properties"]["endpoint"]["properties"]["serverProfiler"]]


def test_server_profiler_union_has_structural_controls() -> None:
    """The open union still validates URL lists and preserves arbitrary bodies."""
    generated = generate_crds.envelope_subtrees()["benchmark"]["properties"][
        "endpoint"
    ]["properties"]["serverProfiler"]
    for template in CRD_TEMPLATES:
        for node in _server_profiler_nodes(_load_crd(template)) + [generated]:
            assert node.get("x-kubernetes-preserve-unknown-fields") is True
            assert "urls?" in node["description"]
            assert "start_body?" in node["description"]
            properties = node["properties"]
            assert properties["urls"]["type"] == "array"
            assert properties["urls"]["minItems"] == 1
            assert properties["urls"]["items"]["type"] == "string"
            for key in ("startBody", "start_body"):
                assert properties[key]["type"] == "object"
                assert properties[key]["x-kubernetes-preserve-unknown-fields"] is True
