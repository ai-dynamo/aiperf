# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CRD admission for the runtime API-host fields and the artifacts export level.

``spec.benchmark`` is a closed structural schema: a key the CRD does not
declare is pruned by the apiserver before the operator's Config-v2 decoder
ever sees it, with no error anywhere. ``runtime.apiPort``/``apiHost`` and
``artifacts.exportLevel`` are decode-accepted Config-v2 keys, so the generated
CRDs must declare them — otherwise an author's ``apiPort`` never binds the
live-view web surface, and ``exportLevel: raw`` silently exports fewer files
than requested.

Both sides are pinned here: the Config v2 schema (what the CRD generator
reads, so a regeneration keeps the properties) and the generated templates
(what the apiserver admits). The ``apiHost``-requires-``apiPort`` CEL rule is
pinned too, because the generator only emits it while the schema carries the
two fields.

``spec.imagePullPolicy`` is pinned here for the same reason: the operator's
decoder folds case, so ``always`` is a valid authored policy, and an
exact-match ``enum`` in the CRD would refuse it at ``kubectl apply`` before the
operator ever saw the document.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import pytest
import yaml

from tools.repo_layout import PUBLISHED_NATIVE_DOCS

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "deploy" / "helm" / "aiperf-operator" / "templates"
CONFIG_SCHEMA = ROOT / "contracts" / "config" / "v2" / "aiperf-config.schema.json"
CONFIG_V2_OPTIONS = PUBLISHED_NATIVE_DOCS / "config-v2-options.md"

CRD_TEMPLATES = {
    "aiperfjob": TEMPLATES / "crd-aiperfjob.yaml",
    "aiperfsweep": TEMPLATES / "crd-aiperfsweep.yaml",
}

# Python AIPerf's own rule strings (`generate_crd.py`
# `_decorate_runtime_node`).
API_HOST_RULE = "!has(self.apiHost) || has(self.apiPort)"
WORKERS_ORDER_RULE = "!has(self.workersMin) || !has(self.workers) || int(self.workersMin) <= int(self.workers)"

# One inline Go-template directive, including the chart's `{{ "{{" }}` escapes.
_INLINE_DIRECTIVE = re.compile(r"\{\{[^}]*\}\}")


def _load_template(path: Path) -> dict:
    """Parse a Helm CRD template, neutralizing Go-template directives.

    Control-flow lines are dropped and inline directives (the chart's
    ``default:`` substitutions and its brace escapes) collapse to one
    placeholder. Only chart metadata is templated, so the structural schema
    itself stays literal and every property asserted below is the generator's
    own output.
    """
    lines = [
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("{{-")
    ]
    return yaml.safe_load(_INLINE_DIRECTIVE.sub("PLACEHOLDER", "\n".join(lines)))


def _openapi_schema(name: str) -> dict:
    manifest = _load_template(CRD_TEMPLATES[name])
    return manifest["spec"]["versions"][0]["schema"]["openAPIV3Schema"]


def _benchmark_node(schema: dict, *path: str) -> dict:
    node = schema["properties"]["spec"]["properties"]["benchmark"]
    for segment in path:
        node = node["properties"][segment]
    return node


def _prune(node: object, value: object) -> object:
    """Apply Kubernetes structural-schema pruning to ``value`` under ``node``.

    A node that declares ``properties`` and does not preserve unknown fields
    drops every key it does not declare — the apiserver rule that silently
    swallows ``runtime.apiPort`` when the schema does not carry it. List
    payloads prune through ``items``.
    """
    if not isinstance(node, dict):
        return value
    for alternative in node.get("anyOf", ()):
        if isinstance(alternative, dict) and "properties" in alternative:
            node = alternative
            break
    if isinstance(value, dict):
        declared = node.get("properties")
        if not isinstance(declared, dict):
            return value
        return {
            key: _prune(declared[key], item)
            for key, item in value.items()
            if key in declared
        }
    if isinstance(value, list) and isinstance(node.get("items"), dict):
        return [_prune(node["items"], item) for item in value]
    return value


def _live_view_cr() -> dict:
    """A minimal AIPerfJob that authors both runtime fields plus the export level."""
    return {
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {"name": "live-view-admission"},
        "spec": {
            "benchmark": {
                "endpoint": {"url": "http://127.0.0.1:8000"},
                "runtime": {"apiPort": 8080, "apiHost": "0.0.0.0"},
                "artifacts": {"exportLevel": "raw"},
            }
        },
    }


@pytest.mark.parametrize("name", sorted(CRD_TEMPLATES))
class TestRuntimeApiHostAdmission:
    """Both CRDs must admit the runtime API-host fields."""

    def test_runtime_node_is_closed_so_undeclared_keys_are_pruned(
        self, name: str
    ) -> None:
        """The mechanism: an undeclared key under `runtime` is silently dropped.

        This is why the properties have to be declared rather than left to the
        decoder's camelCase acceptance.
        """
        runtime = _benchmark_node(_openapi_schema(name), "runtime")
        assert runtime.get("x-kubernetes-preserve-unknown-fields") is not True
        assert "additionalProperties" not in runtime

    def test_runtime_declares_the_live_view_bind_fields(self, name: str) -> None:
        runtime = _benchmark_node(_openapi_schema(name), "runtime")
        properties = runtime["properties"]

        assert properties["apiPort"]["type"] == "integer", (
            f"{name}: runtime.apiPort must be declared or the apiserver prunes it"
        )
        assert properties["apiPort"]["minimum"] == 1
        assert properties["apiPort"]["maximum"] == 65535
        assert properties["apiHost"]["type"] == "string", (
            f"{name}: runtime.apiHost must be declared or the apiserver prunes it"
        )

    def test_runtime_carries_the_cel_rules(self, name: str) -> None:
        """The generator emits these only while the schema carries both fields."""
        rules = {
            rule["rule"]: rule["message"]
            for rule in _benchmark_node(_openapi_schema(name), "runtime").get(
                "x-kubernetes-validations", ()
            )
        }
        assert (
            rules.get(API_HOST_RULE)
            == "runtime.apiHost requires runtime.apiPort to be set"
        )
        assert (
            rules.get(WORKERS_ORDER_RULE)
            == "runtime.workersMin must be <= runtime.workers"
        )

    def test_a_cr_carrying_the_fields_survives_admission(self, name: str) -> None:
        schema = _openapi_schema(name)
        document = _live_view_cr()

        # The document is a structurally valid CR ...
        jsonschema.Draft202012Validator(schema).validate(document)

        # ... and pruning leaves the authored fields in place.
        pruned = _prune(schema, document)
        runtime = pruned["spec"]["benchmark"]["runtime"]
        assert runtime["apiPort"] == 8080
        assert runtime["apiHost"] == "0.0.0.0"

    def test_pruning_drops_an_undeclared_runtime_key(self, name: str) -> None:
        """Fault injection: the prune above is not vacuous.

        A near-miss spelling is exactly what an author loses, so the
        survival assertion would fail if the properties were not declared.
        """
        document = _live_view_cr()
        document["spec"]["benchmark"]["runtime"] = {"apiPortTypo": 8080}
        pruned = _prune(_openapi_schema(name), document)
        assert pruned["spec"]["benchmark"]["runtime"] == {}


@pytest.mark.parametrize("name", sorted(CRD_TEMPLATES))
class TestExportLevelAdmission:
    """Both CRDs must admit the authored export depth."""

    def test_artifacts_declares_the_export_level(self, name: str) -> None:
        artifacts = _benchmark_node(_openapi_schema(name), "artifacts")
        assert artifacts.get("x-kubernetes-preserve-unknown-fields") is not True
        export_level = artifacts["properties"]["exportLevel"]
        assert export_level["type"] == "string", (
            f"{name}: artifacts.exportLevel must be declared or the apiserver prunes it"
        )
        assert export_level["enum"] == ["summary", "records", "raw"]

    def test_a_cr_carrying_the_export_level_survives_admission(self, name: str) -> None:
        schema = _openapi_schema(name)
        document = _live_view_cr()
        jsonschema.Draft202012Validator(schema).validate(document)
        pruned = _prune(schema, document)
        assert pruned["spec"]["benchmark"]["artifacts"]["exportLevel"] == "raw"


# The decoder's `spec.imagePullPolicy` domain: `IMAGE_PULL_POLICIES` in
# the core crate's `kubernetes_contracts` module, compared against
# `policy.to_ascii_lowercase()`. Every spelling below folds onto one member.
IMAGE_PULL_POLICY_ACCEPTED = (
    "Always",
    "always",
    "ALWAYS",
    "IfNotPresent",
    "ifnotpresent",
    "IFNOTPRESENT",
    "Never",
    "never",
    "nEvEr",
)
# Spellings the decoder refuses; admission must refuse them too.
IMAGE_PULL_POLICY_REFUSED = (
    "sometimes",
    "alwayss",
    "if-not-present",
    "",
    "always ",
    # Go's `(?i)` folds with `unicode.SimpleFold`, so it matches U+017F LONG S
    # against `s`. The Rust decoder lowercases ASCII only and rejects these, so
    # a Unicode-insensitive pattern would admit a default the operator refuses.
    # The pattern therefore spells the case alternatives out in ASCII.
    # Built from the accepted spelling so the long-s form is not a literal.
    "always".replace("s", "\u017f"),
    "ifnotpresent".replace("s", "\u017f"),
)


def _image_pull_policy_cr(kind: str, spelling: str) -> dict:
    """A minimal CR that authors one `spec.imagePullPolicy` spelling."""
    return {
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": kind,
        "metadata": {"name": "image-pull-policy-admission"},
        "spec": {
            "benchmark": {"endpoint": {"url": "http://127.0.0.1:8000"}},
            "imagePullPolicy": spelling,
        },
    }


@pytest.mark.parametrize("name", sorted(CRD_TEMPLATES))
class TestImagePullPolicyAdmission:
    """Both CRDs must admit the decoder's case-insensitive pull-policy domain.

    The decoder folds case, so `always` is a valid authored policy. An
    exact-match `enum` would refuse it at `kubectl apply` while the product accepts
    it on every other surface — the same value under two spellings.
    """

    def test_the_schema_is_not_an_exact_match_enum(self, name: str) -> None:
        node = _openapi_schema(name)["properties"]["spec"]["properties"][
            "imagePullPolicy"
        ]
        assert "enum" not in node, (
            f"{name}: an exact-match enum refuses spellings the decoder accepts"
        )
        # The ASCII case alternatives, not `(?i)`: Go folds `(?i)` with
        # `unicode.SimpleFold`, which matches U+017F LONG S against `s` and
        # would admit a spelling the decoder rejects.
        assert node["pattern"] == (
            r"^([Aa][Ll][Ww][Aa][Yy][Ss]"
            r"|[Nn][Ee][Vv][Ee][Rr]"
            r"|[Ii][Ff][Nn][Oo][Tt][Pp][Rr][Ee][Ss][Ee][Nn][Tt])$"
        )

    @pytest.mark.parametrize("spelling", IMAGE_PULL_POLICY_ACCEPTED)
    def test_a_spelling_the_decoder_accepts_is_admitted(
        self, name: str, spelling: str
    ) -> None:
        kind = "AIPerfJob" if name == "aiperfjob" else "AIPerfSweep"
        jsonschema.Draft202012Validator(_openapi_schema(name)).validate(
            _image_pull_policy_cr(kind, spelling)
        )

    @pytest.mark.parametrize("spelling", IMAGE_PULL_POLICY_REFUSED)
    def test_a_spelling_the_decoder_refuses_is_refused(
        self, name: str, spelling: str
    ) -> None:
        kind = "AIPerfJob" if name == "aiperfjob" else "AIPerfSweep"
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(_openapi_schema(name)).validate(
                _image_pull_policy_cr(kind, spelling)
            )


@pytest.fixture(scope="module")
def defs() -> dict:
    """The Config v2 schema's `$defs`, the generator's source of truth."""
    return json.loads(CONFIG_SCHEMA.read_text())["$defs"]


class TestConfigV2SchemaIsTheGeneratorSource:
    """The schema the CRD generator reads must carry the same fields.

    Without this, `make check-crds` demands a regeneration that deletes them.
    """

    def test_runtime_config_declares_the_bind_fields(self, defs: dict) -> None:
        properties = defs["RuntimeConfig"]["properties"]
        assert properties["apiPort"]["anyOf"][0]["type"] == "integer"
        assert properties["apiPort"]["anyOf"][0]["minimum"] == 1
        assert properties["apiPort"]["anyOf"][0]["maximum"] == 65535
        assert {"type": "string"} in properties["apiHost"]["anyOf"]

    def test_artifacts_config_declares_the_export_level(self, defs: dict) -> None:
        export_level = defs["ArtifactsConfig"]["properties"]["exportLevel"]
        assert export_level["type"] == "string"
        assert export_level["enum"] == ["summary", "records", "raw"]

    @pytest.mark.parametrize(
        ("option", "spelling"),
        [
            ("runtime.api_port", "apiPort"),
            ("runtime.api_host", "apiHost"),
            ("benchmark.artifacts.export_level", "exportLevel"),
        ],
    )
    def test_the_declarations_accept_the_advertised_spelling(
        self, option: str, spelling: str
    ) -> None:
        """Close the loop with the decode surface's own registry.

        `docs/rust/config-v2-options.md` is generated from the canonical option
        declarations — the decode surface the operator parses a CR spec with —
        and lists every accepted Config v2 spelling. The schema must advertise
        the camelCase one, or the CRD prunes a key the decoder accepts.
        """
        row = next(
            line
            for line in CONFIG_V2_OPTIONS.read_text().splitlines()
            if line.startswith(f"| `{option}` |")
        )
        assert f"`{spelling}`" in row, row
