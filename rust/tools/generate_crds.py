#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate Config-v2 CRD subtrees and the native AIPerfEval runtime schema.

Both CRDs' ``spec`` carries the authored Config v2 envelope (``benchmark``,
``schemaVersion``, ``sweep``, ``multiRun``, ``plot``, ``variables``,
``randomSeed``, ``noSweepTable``, ``runtime``). Those subtrees are a Kubernetes structural
projection of the committed Config v2 schema
(``contracts/config/v2/aiperf-config.schema.json``), so the two CRDs cannot
drift from it or from each other. The projection restores the oracle's
generator (pinned ai-dynamo/aiperf @ 62510dc2b, ``tools/generate_crd.py``):
``$ref`` inlined, nullable ``anyOf`` collapsed, mixed-type unions emitted as
``x-kubernetes-preserve-unknown-fields``, and the shape-detected CEL rules.

Recorded departure from the oracle CRDs: no ``default:`` is emitted under ``spec.benchmark``; each
default is stated in the description instead, so the native materializer
stays the only default owner and admission never writes authored values.

Everything else in the CRD templates (names, versions, lifecycle and
deployment fields, the status subresource, printer columns, Helm templating)
is the hand-written skeleton this tool splices into. The native AIPerfEval
runtime subtree comes from ``crates/aiperf/config-schema/kube_deployment/runtime.json``;
its shared wire fixture is checked separately by ``tools/check_eval_crd.py``.

Usage:
    tools/generate_crds.py            # rewrite generated subtrees in all three templates
    tools/generate_crds.py --check    # fail when any generated subtree is stale
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS, REPO_ROOT
else:
    # Direct and isolated (``python -I``) runs need the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from repo_layout import NATIVE_ROOT, PUBLISHED_NATIVE_DOCS, REPO_ROOT

# Schemas, CRD templates and Cargo live in the native tree; the CRD validation
# guide lives in the repository's docs tree.
ROOT = NATIVE_ROOT
SCHEMA = ROOT / "contracts/config/v2/aiperf-config.schema.json"
# The capability catalog is read from the built CLI rather than a committed
# snapshot, so the CRD rule always reflects the registry it ships with.
CAPABILITY_FEATURES = "full"
CRDS = (
    ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfjob.yaml",
    ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfsweep.yaml",
)
# The Config v2 envelope keys both CRDs carry under ``spec``, in CRD order.
ENVELOPE_KEYS = (
    "benchmark",
    "schemaVersion",
    "runtime",
    "sweep",
    "multiRun",
    "plot",
    "variables",
    "randomSeed",
    "noSweepTable",
)
# Indentation of a ``spec.properties`` key in both templates.
SPEC_PROPERTY_INDENT = 14


def _capability_catalog() -> dict[str, Any]:
    """Run the built CLI's ``--capabilities`` and parse its catalog.

    The binary must be built with ``--features full`` so the catalog matches
    the distribution the CRDs ship alongside. Point ``AIPERF_BIN`` at a
    specific executable to override the search.
    """
    override = os.environ.get("AIPERF_BIN")
    if override:
        candidates = [Path(override)]
    else:
        target = Path(os.environ.get("CARGO_TARGET_DIR") or (ROOT / "target"))
        candidates = [target / "debug/aiperf", target / "release/aiperf"]
    binary = next(
        (c for c in candidates if c.is_file() and os.access(c, os.X_OK)), None
    )
    if binary is None:
        raise SystemExit(
            "generate_crds.py reads the capability catalog from the built CLI; "
            f"none of {', '.join(str(c) for c in candidates)} exists. Build it "
            f"first: cargo build -p aiperf --features {CAPABILITY_FEATURES}"
        )
    completed = subprocess.run(
        [str(binary), "--capabilities"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def _form_data_endpoint_types() -> list[str]:
    """Endpoint types whose registry metadata sets ``requires_form_data``.

    Read from the built CLI's capability catalog rather than hardcoded, so a
    new form-data endpoint reaches the CRD rule with its registration.
    """
    endpoints = _capability_catalog().get("endpoint") or {}
    return sorted(
        name
        for name, entry in endpoints.items()
        if (entry.get("metadata") or {}).get("requires_form_data")
    )


# ---------------------------------------------------------------------------
# Oracle projection (ai-dynamo/aiperf @ 62510dc2b, tools/generate_crd.py)
# ---------------------------------------------------------------------------

# Keys to strip from JSON Schema that K8s CRDs don't support
_STRIP_KEYS = frozenset({"title", "examples", "$defs", "$schema"})


# Internal marker on nodes that came from a mixed-type ``anyOf``/``oneOf``
# (e.g. ``list[X] | Literal[False]``). The post-pass that defaults
# ``type: object`` on preserve-unknown nodes skips these — neither object nor
# any primitive matches every legal value. Stripped before serialization.
_MIXED_UNION_SENTINEL = "_aiperf_mixed_union"


# Maximum recursion depth before falling back to preserve-unknown-fields.
# AIPerfSweep wraps an AIPerfJob in spec.template.spec, adding 3 levels;
# the deepest legitimate path today is spec.template.spec.benchmark.runtime.<field>
# at depth 6, but ModelItem and other inner classes go several levels deeper.
_MAX_DEPTH = 16


def _resolve_ref(ref: str, defs: dict[str, Any]) -> dict[str, Any]:
    """Resolve a $ref string to its definition."""
    name = ref.rsplit("/", 1)[-1]
    if name not in defs:
        return {}
    return defs[name]


def _anyof_has_non_object_alt(alts: list[dict[str, Any]]) -> bool:
    """True if any alternative is structurally not an object.

    Used to distinguish two flavors of mixed-type ``anyOf``/``oneOf``:

    * ``list[ConcurrencyPhase | PoissonPhase | ...]`` items — each
      alternative is a ``$ref`` to an object type. ``type: object`` +
      preserve-unknown is the right K8s shape.
    * ``list[Format] | Literal[False]`` — at least one alternative is an
      array or primitive. No single ``type`` matches every legal value, so
      the leaf must stay typeless (with preserve-unknown) and rely on the
      operator's Pydantic validation.
    """
    for alt in alts:
        t = alt.get("type")
        if t is not None and t != "object":
            return True
        if "const" in alt and not isinstance(alt["const"], dict):
            return True
    return False


def _is_nullable_anyof(schema: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Check if schema is anyOf: [{real_type}, {type: null}]."""
    any_of = schema.get("anyOf")
    if not any_of or len(any_of) != 2:
        return False, None

    null_idx = None
    for i, item in enumerate(any_of):
        if item.get("type") == "null":
            null_idx = i

    if null_idx is None:
        return False, None

    real_schema = any_of[1 - null_idx]
    return True, real_schema


def _convert_schema(
    schema: dict[str, Any],
    defs: dict[str, Any],
    depth: int = 0,
) -> dict[str, Any]:
    """Convert a JSON Schema node to K8s-compatible OpenAPI v3.

    Recursively resolves $ref, handles anyOf-with-null (nullable),
    converts discriminated unions, and strips unsupported keys.
    Falls back to x-kubernetes-preserve-unknown-fields at max depth.
    """
    if not schema:
        return {}

    # ``x-kubernetes-preserve-unknown-fields: true`` set as ``json_schema_extra``
    # on a Pydantic field is the explicit author-side signal that the field is
    # polymorphic at the CRD layer (the Pydantic ``BeforeValidator`` accepts
    # string / list / object even though the type annotation is strict). Emit
    # a typeless polymorphic node with the mixed-union sentinel so admission
    # accepts every legal shape and the post-pass leaves it typeless. Without
    # this short-circuit the recursive walker would emit the resolved strict
    # shape (e.g. ``ModelsAdvanced.items``) and reject the list/string forms
    # that recipes use (``models: [<id>]``).
    if schema.get("x-kubernetes-preserve-unknown-fields") and (
        "$ref" in schema or "type" in schema or "properties" in schema
    ):
        result: dict[str, Any] = {
            "x-kubernetes-preserve-unknown-fields": True,
            _MIXED_UNION_SENTINEL: True,
        }
        if "description" in schema and schema["description"]:
            result["description"] = schema["description"]
        return result

    if "$ref" in schema:
        resolved = _resolve_ref(schema["$ref"], defs)
        merged = _convert_schema(resolved, defs, depth)
        if "description" in schema and schema["description"]:
            merged["description"] = schema["description"]
        # Preserve sibling x-kubernetes-preserve-unknown-fields markers
        # (Pydantic emits these alongside $ref via json_schema_extra to mark
        # narrow shorthand-accepting boundaries).
        if schema.get("x-kubernetes-preserve-unknown-fields"):
            merged["x-kubernetes-preserve-unknown-fields"] = True
        # Carry the sibling `default` across, as the nullable-anyOf branch
        # below already does. Enum-typed fields reach the CRD through a $ref
        # to their $defs entry, so without this every enum default
        # (urlStrategy, connectionReuse, logging.level, ...) would be dropped
        # and `kubectl explain` would disagree with the model.
        if (
            "default" in schema
            and schema["default"] is not None
            and "default" not in merged
        ):
            merged["default"] = schema["default"]
        return merged

    if depth > _MAX_DEPTH:
        result: dict[str, Any] = {
            "type": "object",
            "x-kubernetes-preserve-unknown-fields": True,
        }
        if "description" in schema:
            result["description"] = schema["description"]
        return result

    is_nullable, real_type = _is_nullable_anyof(schema)
    if is_nullable and real_type is not None:
        result = _convert_schema(real_type, defs, depth)
        if "description" in schema and "description" not in result:
            result["description"] = schema["description"]
        if (
            "default" in schema
            and schema["default"] is not None
            and "default" not in result
        ):
            result["default"] = schema["default"]
        # Preserve sibling x-kubernetes-preserve-unknown-fields marker
        # (Task 5 hoisted shortcuts like model/dataset/warmup/profiling use
        # anyOf:[{},{type:null}] with this marker to opt the field out of
        # strict apiserver validation while keeping it visible in the CRD).
        if schema.get("x-kubernetes-preserve-unknown-fields"):
            result["x-kubernetes-preserve-unknown-fields"] = True
            # ``Any | None`` (Pydantic emits anyOf:[{}, {type:null}]) means the
            # field genuinely accepts strings, lists, or objects — that's the
            # contract for shorthand siblings like ``model: "name"``,
            # ``model: ["a","b"]``, and ``warmup: {type: concurrency, ...}``.
            # Forcing ``type: object`` here would reject the scalar/list forms
            # at admission. Mark with the mixed-union sentinel so the post-pass
            # ``_ensure_type_on_preserve_unknown`` leaves the node typeless.
            if not real_type:
                result[_MIXED_UNION_SENTINEL] = True
                result.pop("type", None)
            else:
                result.setdefault("type", "object")
        return result

    if "anyOf" in schema and not is_nullable:
        any_of = schema["anyOf"]
        scalar_types = []
        for alt in any_of:
            if "type" in alt and alt["type"] not in ("object", "array"):
                scalar_types.append(alt["type"])
            elif "const" in alt:
                scalar_types.append(type(alt["const"]).__name__)
        if scalar_types and len(scalar_types) == len(any_of):
            result = _convert_schema(any_of[0], defs, depth)
            for key in ("default", "description"):
                if schema.get(key) is not None:
                    result[key] = schema[key]
            return result

        # Mixed-type anyOf: split into "all alternatives are objects (or $ref
        # to objects)" vs. "at least one alternative is array or primitive".
        # The first kind (e.g. ``phases: list[ConcurrencyPhase | PoissonPhase
        # | ...]`` items) is structurally an object — emit
        # ``type: object`` + preserve-unknown so K8s accepts dict values and
        # CEL rules can compile. The second kind (e.g.
        # ``artifacts.summary: list[Format] | Literal[False]``) cannot be
        # coerced to a single type — leave typeless and tag with
        # ``_MIXED_UNION_SENTINEL`` so the post-pass doesn't restore
        # ``type: object`` (which would reject every legal value at admission).
        if _anyof_has_non_object_alt(any_of):
            result = {
                "x-kubernetes-preserve-unknown-fields": True,
                _MIXED_UNION_SENTINEL: True,
            }
        else:
            result = {
                "type": "object",
                "x-kubernetes-preserve-unknown-fields": True,
            }
        if "description" in schema:
            result["description"] = schema["description"]
        return result

    if "oneOf" in schema:
        # Same split as anyOf above.
        if _anyof_has_non_object_alt(schema["oneOf"]):
            result = {
                "x-kubernetes-preserve-unknown-fields": True,
                _MIXED_UNION_SENTINEL: True,
            }
        else:
            result = {
                "type": "object",
                "x-kubernetes-preserve-unknown-fields": True,
            }
        if "description" in schema:
            result["description"] = schema["description"]
        return result

    ap = schema.get("additionalProperties", {})
    if isinstance(ap, dict) and "discriminator" in ap:
        result = {"type": "object", "x-kubernetes-preserve-unknown-fields": True}
        if "description" in schema:
            result["description"] = schema["description"]
        return result

    result = {}

    if "type" in schema:
        result["type"] = schema["type"]
    elif schema.get("x-kubernetes-preserve-unknown-fields"):
        # An ``Any``-typed field whose author explicitly marked it polymorphic
        # (``json_schema_extra``) really does accept a scalar, a list, or an
        # object — ``UserFile.content`` needs a bare string for ``format: text``
        # and a dict/list/scalar otherwise. Defaulting to ``type: object`` here
        # would reject the string and list forms at admission, so emit a
        # typeless preserve-unknown leaf and tag it so
        # ``_ensure_type_on_preserve_unknown`` leaves it alone.
        result["x-kubernetes-preserve-unknown-fields"] = True
        result[_MIXED_UNION_SENTINEL] = True
    else:
        # Pydantic emits an empty/no-type schema for ``Any``-typed fields and
        # for some discriminated-union leaves. K8s structural schemas reject
        # objects without `type`, so fall back to a permissive object shape.
        result["type"] = "object"
        result["x-kubernetes-preserve-unknown-fields"] = True

    if "description" in schema:
        result["description"] = schema["description"]

    if "enum" in schema:
        result["enum"] = schema["enum"]

    if "const" in schema:
        result["enum"] = [schema["const"]]
        if "type" not in result:
            val = schema["const"]
            if isinstance(val, str):
                result["type"] = "string"
            elif isinstance(val, bool):
                result["type"] = "boolean"
            elif isinstance(val, int):
                result["type"] = "integer"

    if "default" in schema and schema["default"] is not None:
        result["default"] = schema["default"]

    for key in ("minimum", "maximum"):
        if key in schema:
            result[key] = schema[key]

    # K8s CRDs use OpenAPI v3 where exclusiveMinimum/Maximum are booleans,
    # not numbers like JSON Schema Draft 2020-12. Convert by setting the
    # boolean flag and moving the value to minimum/maximum.
    if "exclusiveMinimum" in schema:
        val = schema["exclusiveMinimum"]
        if isinstance(val, bool):
            result["exclusiveMinimum"] = val
        else:
            result["exclusiveMinimum"] = True
            result.setdefault("minimum", val)
    if "exclusiveMaximum" in schema:
        val = schema["exclusiveMaximum"]
        if isinstance(val, bool):
            result["exclusiveMaximum"] = val
        else:
            result["exclusiveMaximum"] = True
            result.setdefault("maximum", val)

    for key in ("minLength", "maxLength", "pattern"):
        if key in schema:
            result[key] = schema[key]

    if "format" in schema and schema["format"] != "path":
        result["format"] = schema["format"]

    if schema.get("type") == "object" or "properties" in schema:
        result["type"] = "object"

        if "properties" in schema:
            props = {}
            for prop_name, prop_schema in schema["properties"].items():
                props[prop_name] = _convert_schema(prop_schema, defs, depth + 1)
            if props:
                result["properties"] = props

        # An empty ``required`` list is dropped: the apiserver normalizes it
        # away, so emitting it only causes GitOps drift.
        if schema.get("required"):
            result["required"] = schema["required"]

        if "additionalProperties" in schema:
            ap = schema["additionalProperties"]
            if isinstance(ap, bool):
                if ap:
                    # Pydantic emits ``additionalProperties: true`` for ``dict[str, Any]``.
                    # K8s structural-schema strict-decode rejects unknown nested keys
                    # under such items unless ``x-kubernetes-preserve-unknown-fields:
                    # true`` is also set — ``additionalProperties: true`` alone is not
                    # honored by the strict decoder. Translate so PodTemplateConfig
                    # list-of-dict fields (volumes, env, volumeMounts, tolerations,
                    # initContainers, hostAliases, topologySpreadConstraints,
                    # imagePullSecrets) survive strict-decode of corev1-shaped sub-keys
                    # (claimName, valueFrom.secretKeyRef, etc.).
                    result["x-kubernetes-preserve-unknown-fields"] = True
            elif isinstance(ap, dict):
                if "$ref" in ap or "type" in ap:
                    converted = _convert_schema(ap, defs, depth + 1)
                    if converted:
                        result["additionalProperties"] = converted
                    else:
                        # A free-form value schema — ``$ref`` to an empty
                        # ``JsonValue`` (``dict[str, Any]``) — converts to
                        # ``{}``: "any JSON value". ``additionalProperties``
                        # cannot carry an empty schema, and a bare
                        # ``type: object`` advertises no key, so the apiserver
                        # prunes every authored entry and the run sees an empty
                        # map. Preserve them, exactly as for
                        # ``additionalProperties: true`` above.
                        result["x-kubernetes-preserve-unknown-fields"] = True
                elif "discriminator" in ap:
                    result["x-kubernetes-preserve-unknown-fields"] = True
                else:
                    result["additionalProperties"] = _convert_schema(
                        ap, defs, depth + 1
                    )

        if schema.get("additionalProperties") is False:
            result.pop("additionalProperties", None)

    if schema.get("type") == "array" and "items" in schema:
        result["items"] = _convert_schema(schema["items"], defs, depth + 1)

    for key in ("minItems", "maxItems"):
        if key in schema:
            result[key] = schema[key]

    for key in _STRIP_KEYS:
        result.pop(key, None)

    # Preserve x-kubernetes-preserve-unknown-fields if explicitly set on the
    # source schema. Used by Pydantic fields with json_schema_extra to mark
    # narrow shorthand boundaries (e.g. EndpointConfig.urls is an array but
    # the before-validator also accepts a single string).
    if schema.get("x-kubernetes-preserve-unknown-fields"):
        result["x-kubernetes-preserve-unknown-fields"] = True

    return result


def _add_validation_rules(node: dict[str, Any], rules: tuple[dict, ...]) -> None:
    """Append ``rules`` to ``node['x-kubernetes-validations']`` (de-duped by rule text)."""
    if not rules:
        # Never materialize an empty ``x-kubernetes-validations: []``: the
        # Go field is ``json:"x-kubernetes-validations,omitempty"``, so the
        # API server drops the empty list on write and the served CRD then
        # differs from the chart render (the helm CRD-adoption drift guard
        # fails closed on exactly that key-set split).
        return
    bag = node.setdefault("x-kubernetes-validations", [])
    existing = {r.get("rule") for r in bag if isinstance(r, dict)}
    for r in rules:
        if r["rule"] not in existing:
            bag.append(r)
            existing.add(r["rule"])


def _decorate_aiperf_config_node(node: dict[str, Any]) -> None:
    """Attach CEL rules + relax ``required`` on AIPerfConfig-shaped nodes.

    Detected by shape (presence of all four shorthand-sibling keys in
    ``properties``) so AIPerfSweep's ``spec.benchmark`` is fixed up via
    the same walker as the AIPerfJob top-level benchmark.

    Shorthand siblings (``model``, ``dataset``, ``warmup``, ``profiling``)
    accept scalar / list / object values and are emitted as typeless
    ``x-kubernetes-preserve-unknown-fields`` so admission accepts all three
    shapes. CEL cannot ``has()`` a typeless field — the apiserver refuses
    to install rules that reference one. The shorthand-or-canonical
    OR-requirement and the shorthand-and-canonical mutual exclusion
    therefore stay in ``normalize_before_validation`` in
    ``src/aiperf/config/config.py``; the operator surfaces them on
    reconcile via ``status.phase=Failed``.

    The cross-field rules referencing envelope-level fields
    (``parameter_sweep_same_seed`` requires ``random_seed``; dashboard UI
    incompatible with sweeps) are not emitted here: the envelope is
    flat, so ``self.sweep`` / ``self.multiRun`` / ``self.randomSeed``
    are not in scope from a ``benchmark`` node — apiserver rejects
    such rules at install time. Both checks remain enforced via Pydantic
    ``@model_validator`` decorators on ``AIPerfConfig`` (see
    ``validate_sweep_no_dashboard_ui`` in ``src/aiperf/config/config.py``).
    """
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    if not (
        "model" in props
        and "dataset" in props
        and "warmup" in props
        and "profiling" in props
    ):
        return

    # Relax structural required: shorthand siblings cover models/datasets/phases
    # via the CEL OR-rules below. ``endpoint`` stays required (no shorthand).
    required = node.get("required")
    if isinstance(required, list):
        relaxable = {"models", "datasets", "phases"}
        node["required"] = [r for r in required if r not in relaxable]
        if not node["required"]:
            del node["required"]

    _add_validation_rules(
        node,
        (
            # Tier 1A shorthand rules skipped: ``model``/``dataset``/
            # ``warmup``/``profiling`` are typeless preserve-unknown siblings
            # (must accept scalar, list, or object). CEL ``has(self.X)`` won't
            # compile against a typeless field — the apiserver refuses the
            # CRD entirely. Shorthand-or-canonical OR-requirement and
            # shorthand-and-canonical mutual exclusion stay in
            # ``normalize_before_validation`` in
            # ``src/aiperf/config/config.py`` and surface as
            # ``status.phase=Failed`` after admission.
            #
            # Tier 4P/4Q/4R skipped: the array items for ``phases`` and
            # ``datasets`` are opaque (``x-kubernetes-preserve-unknown-fields``)
            # because their entries are heterogeneous Pydantic discriminated
            # unions. CEL can't dereference ``phases[].name``, ``datasets[].name``,
            # ``phases[].dataset``, or ``phases[0].seamless`` through opaque
            # items, so phase/dataset name uniqueness, phase→dataset
            # reference integrity, and "seamless not on first" stay enforced
            # in the operator-side Pydantic validators
            # (validate_phase_names_unique, validate_datasets_unique_names,
            # validate_dataset_references, validate_seamless_not_on_first_phase
            # in src/aiperf/config/config.py).
        ),
    )


def _decorate_endpoint_node(node: dict[str, Any]) -> None:
    """Attach CEL rules to EndpointConfig-shaped nodes.

    Detected by shape: presence of ``urls`` + ``apiKey`` + ``connectionReuse``
    (a combination unique to ``EndpointConfig``). Mirrors the
    ``_validate_template_required`` and ``_validate_request_content_type``
    Pydantic validators in ``src/aiperf/config/endpoint.py``.
    """
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    if not ("urls" in props and "apiKey" in props and "connectionReuse" in props):
        return
    # `endpoint.type` must stay absent when the user omits it: the before-validator
    # in config/endpoint.py auto-sets it to 'template' only when `type` is not in
    # the payload. An apiserver-injected default of 'chat' would silently defeat
    # that and then trip the type-vs-template rule attached just below.
    if isinstance(props.get("type"), dict):
        props["type"].pop("default", None)
    _add_validation_rules(
        node,
        (
            # Tier 1B — type=template requires template.
            {
                "rule": (
                    "!has(self.type) || self.type != 'template' || has(self.template)"
                ),
                "message": (
                    "endpoint.template is required when endpoint.type='template'"
                ),
            },
            {
                # An omitted `type` is the documented shorthand: the Pydantic
                # validator auto-sets type='template' when a template is given
                # without one (config/endpoint.py::_auto_detect_template). The
                # CRD has no `default:` for `type`, so requiring has(self.type)
                # here rejected exactly the config the shorthand produces.
                "rule": (
                    "!has(self.template) || !has(self.type) || self.type == 'template'"
                ),
                "message": (
                    "endpoint.template is only used when endpoint.type='template' "
                    "(omit type to have it inferred)"
                ),
            },
            # Tier 2J — multipart/form-data only on endpoints whose plugin
            # metadata declares requires_form_data. Derived from plugins.yaml
            # so this cannot drift from the Pydantic gate.
            {
                "rule": (
                    "!has(self.requestContentType) || "
                    "self.requestContentType != 'multipart/form-data' || "
                    "!has(self.type) || self.type in "
                    + repr(_form_data_endpoint_types())
                ),
                "message": (
                    "requestContentType='multipart/form-data' is only "
                    "supported on endpoint types that accept form data: "
                    + ", ".join(_form_data_endpoint_types())
                ),
            },
            # Tier 4O skipped: ``urls`` is a typeless preserve-unknown field
            # (recipes pass plain string URLs that the apiserver must accept
            # without structural validation). CEL ``self.urls.all(u, isURL(u))``
            # won't compile against a typeless field; URL well-formedness is
            # enforced by the Pydantic ``EndpointConfig`` validator.
            # Tier 4 — endpoint.path must be an absolute HTTP path.
            # A bare segment like ``v1/chat/completions`` (missing leading
            # slash) silently sends to the wrong URL and surfaces as a 404
            # at request time. Catching this at admission saves one round
            # of "why is my benchmark hitting the wrong endpoint" debugging.
            {
                "rule": "!has(self.path) || self.path.startsWith('/')",
                "message": (
                    "endpoint.path must start with '/' "
                    "(e.g. '/v1/chat/completions', not 'v1/chat/completions')"
                ),
            },
        ),
    )


def _decorate_profiler_node(
    node: dict[str, Any], profiler_properties: dict[str, Any]
) -> None:
    """Declare profiler controls without closing the bool-or-object union.

    The union itself stays preserve-unknown so ``false | true | {...}`` keeps
    working. Declaring the children adds structural validation when the object
    form is used and prevents either start-body spelling from being pruned.
    """
    if not isinstance(node, dict):
        return
    description = node.get("description", "")
    if not description.startswith("When enabled, start/stop the server profiler"):
        return
    if "{timeout_seconds?" in description:
        node["description"] = description.replace(
            "{timeout_seconds?", "{urls?, start_body?, timeout_seconds?", 1
        )
    properties = node.setdefault("properties", {})
    urls = profiler_properties["urls"]
    properties["urls"] = {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "description": urls["description"],
    }
    start_body = profiler_properties["startBody"]
    properties["startBody"] = {
        "type": "object",
        "x-kubernetes-preserve-unknown-fields": True,
        "description": start_body["description"],
    }
    properties["start_body"] = copy.deepcopy(properties["startBody"])


# Runtime keys the Config-v2 decoder refuses as retired
# (``RETIRED_RUNTIME_KEYS`` in ``crates/workloads/src/resolve/config/document.rs``). They are
# deliberately absent from the frozen schema — a config document carrying one is
# rejected with a named migration error — but a CRD cannot simply omit them.
# The apiserver PRUNES an undeclared field on write, so a client that does not
# run the strict decoder (Helm, client-go defaults) would have its value
# silently dropped. Keep each key DECLARED with a CEL rule that refuses its
# presence, so admission REJECTS the CR instead: a rejected key fails closed, a
# pruned key disappears.
RETIRED_RUNTIME_KEYS: dict[str, dict[str, Any]] = {
    "recordProcessors": {
        "type": "integer",
        "minimum": 1,
        "description": (
            "Retired Config-v2 key. The native runtime selects its own "
            "record-processor thread count, so admission rejects a CR that sets "
            "this. Use the --record-processors CLI flag (accepted and ignored)."
        ),
    },
    "recordProcessorsPerPod": {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
        "description": (
            "Retired Config-v2 key. The native runtime runs no record-processor "
            "pods, so admission rejects a CR that sets this."
        ),
    },
    "workersPerPod": {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
        "description": (
            "Retired Config-v2 key. Pod packing is the operator's fixed "
            "10-workers-per-pod factor, so admission rejects a CR that sets "
            "this. Scale with --total-workers instead."
        ),
    },
    "datasetApiBaseUrl": {
        "type": "string",
        "description": (
            "Retired Config-v2 key. The dataset-service URL is operator-managed "
            "and has no user-facing equivalent, so admission rejects a CR that "
            "sets this."
        ),
    },
    "serviceRunType": {
        "type": "string",
        "description": (
            "Retired Config-v2 key. The command and role select the execution "
            "mode (the Python AIPerf operator sets it on the controller pod), "
            "so admission rejects a CR that sets this."
        ),
    },
    "communication": {
        "type": "object",
        "x-kubernetes-preserve-unknown-fields": True,
        "description": (
            "Retired Config-v2 key. The service mesh it configured is retired "
            "and there is no inter-process communication section, so admission "
            "rejects a CR that sets this."
        ),
    },
}


def _is_runtime_node(node: dict[str, Any]) -> bool:
    """True for a RuntimeConfig-shaped node (``apiPort`` + ``apiHost`` + ``workers``).

    ``workersPerPod`` was the third discriminator until the retired runtime keys
    left the schema; ``workers`` is the surviving user-authored field of the
    same node. Shared by every runtime decorator so the shape cannot drift.
    """
    props = node.get("properties")
    return (
        isinstance(props, dict)
        and "apiPort" in props
        and "apiHost" in props
        and "workers" in props
    )


def _declare_retired_runtime_keys(node: dict[str, Any]) -> None:
    """Keep the retired runtime keys declared and REFUSE them at admission.

    Omitting a key from ``properties`` makes the apiserver prune it, so a
    client that skips the strict Config-v2 decoder loses the value silently.
    Declaring it with a ``!has(self.<key>)`` rule turns that silent drop into an
    admission rejection. Applied to every RuntimeConfig-shaped node, so both
    placements (envelope ``spec.runtime`` and ``spec.benchmark.runtime``) carry
    the same refusal.
    """
    if not isinstance(node, dict) or not _is_runtime_node(node):
        return
    props = node["properties"]
    rules = []
    for key, declared in RETIRED_RUNTIME_KEYS.items():
        props.setdefault(key, copy.deepcopy(declared))
        rules.append(
            {
                "rule": f"!has(self.{key})",
                "message": (
                    f"runtime.{key} is retired and is refused at admission; "
                    "remove the key"
                ),
            }
        )
    _add_validation_rules(node, tuple(rules))


# Runtime keys whose explicit YAML ``null`` is a distinct authored value from
# omission. Kubernetes CRD fields are non-nullable by default and the apiserver
# prunes ``null`` before the operator sees it, so each needs ``nullable: true``.
NULL_MEANINGFUL_RUNTIME_KEYS = ("preparedCorpusBaseUrl",)

# The Config-v2 decoder also accepts the canonical snake_case spelling of these
# keys (``runtime.prepared_corpus_base_url``). The CRD is structural, so an
# undeclared spelling is pruned before the operator reads the object; the
# snake_case spelling must therefore be declared (and nullable) beside the
# camelCase one or ``prepared_corpus_base_url: null`` silently becomes
# auto-enablement.
RUNTIME_KEY_SNAKE_ALIASES = {"preparedCorpusBaseUrl": "prepared_corpus_base_url"}


def _declare_null_meaningful_runtime_keys(node: dict[str, Any]) -> None:
    """Keep an authored ``null`` on keys where it differs from omission.

    ``preparedCorpusBaseUrl: null`` disables the automatic Kubernetes
    prepared-corpus delivery while omission enables it. The nullable-``anyOf``
    collapse drops the null alternative, so without ``nullable: true`` the
    apiserver prunes the key and the opt-out silently becomes the default.
    Applied to every RuntimeConfig-shaped node (both placements), and the
    canonical snake_case alias is declared identically so it survives too.
    """
    if not isinstance(node, dict) or not _is_runtime_node(node):
        return
    for key in NULL_MEANINGFUL_RUNTIME_KEYS:
        declared = node["properties"].get(key)
        if isinstance(declared, dict):
            declared["nullable"] = True
            alias = RUNTIME_KEY_SNAKE_ALIASES[key]
            node["properties"][alias] = copy.deepcopy(declared)


def _decorate_runtime_node(node: dict[str, Any]) -> None:
    """Attach CEL rules to RuntimeConfig-shaped nodes.

    Detected by shape: ``apiPort`` + ``apiHost`` + ``workers``. Mirrors
    ``_validate_api_host_requires_port`` (already on this file) plus
    workersMin/workers ordering. ``workersPerPod`` was the third discriminator
    until the retired runtime keys left the schema; ``workers`` is the
    surviving user-authored field of the same node.
    """
    if not isinstance(node, dict) or not _is_runtime_node(node):
        return
    _add_validation_rules(
        node,
        (
            # Tier 0 — apiHost requires apiPort (was inline; now centralized).
            {
                "rule": "!has(self.apiHost) || has(self.apiPort)",
                "message": ("runtime.apiHost requires runtime.apiPort to be set"),
            },
            # Both fields project to structural integers: quoted/template
            # strings must be resolved before submission and are not admitted.
            # int() is therefore an identity here, not a conversion policy for
            # arbitrary strings (the Python oracle's dyn casts can error).
            {
                "rule": (
                    "!has(self.workersMin) || !has(self.workers) || "
                    "int(self.workersMin) <= int(self.workers)"
                ),
                "message": ("runtime.workersMin must be <= runtime.workers"),
            },
        ),
    )


def _decorate_multirun_node(node: dict[str, Any]) -> None:
    """Attach CEL rules to AIPerfConfig.multiRun-shaped nodes.

    Detected by shape: ``numRuns`` + ``convergence`` (a combination unique to
    ``MultiRunConfig`` in ``src/aiperf/config/sweep/multi_run.py``).

    Convergence lives in its own nested ``ConvergenceConfig``; the
    ``repeated``/``independent`` distinction lives on the sweep, and
    ``ConvergenceConfig.mode`` is unrelated to it.

    The ``minRuns <= numRuns`` rule the oracle carries is NOT emitted: the
    native projection widens ``numRuns`` and ``convergence.minRuns`` to
    typeless number-or-``{{variable}}`` unions, and CEL cannot
    ``has()`` a typeless field — the apiserver refuses to install a rule
    that references one. The check is enforced materializer-side instead
    (the precedent of the Tier 1A/4P/4Q/4R notes in
    ``_decorate_aiperf_config_node``): the native rules phase refuses
    ``convergence.minRuns > numRuns`` when compiling a run
    (``crates/aiperf/src/profile.rs``, "convergence minRuns must not exceed
    numRuns"), and the operator surfaces it on reconcile. The same drop
    covers the AIPerfJob spec-level "one run without convergence" rule,
    which references the same typeless ``multiRun.numRuns``; that one is
    enforced in the native job materializer
    (``crates/aiperf/src/kube/roles.rs::materialize_admitted_job``).
    """
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    if not ("numRuns" in props and "convergence" in props):
        return
    # No rule is emitted; see the docstring.


def _ensure_type_on_preserve_unknown(node: dict[str, Any]) -> None:
    """Default ``type: object`` on preserve-unknown nodes that aren't union escapes.

    K8s structural-schema validation rejects ``x-kubernetes-preserve-unknown-fields:
    true`` without a declared ``type``, AND CEL field access compiles only on
    nodes where the apiserver knows the type. The Pydantic→OpenAPI walker leaves
    a few branches typeless (mixed-type anyOf, oneOf, sibling markers on $refs),
    so this pass closes the gap before CRD apply.

    Skips nodes flagged with ``_MIXED_UNION_SENTINEL`` — those came from
    ``anyOf``/``oneOf`` of mixed scalar/array types (e.g.
    ``artifacts.summary: list[X] | Literal[False]``) where neither
    ``type: object`` nor any single primitive type matches every legal value.
    K8s accepts the typeless preserve-unknown leaf for these. The sentinel is
    stripped by ``_strip_mixed_union_sentinels`` before serialization.
    """
    if not isinstance(node, dict):
        return
    if node.get("x-kubernetes-preserve-unknown-fields") is not True:
        return
    if "type" in node:
        return
    if node.get(_MIXED_UNION_SENTINEL):
        return
    node["type"] = "object"


def _strip_mixed_union_sentinels(node: dict[str, Any]) -> None:
    """Remove the internal mixed-union sentinel before serialization."""
    if isinstance(node, dict):
        node.pop(_MIXED_UNION_SENTINEL, None)


def _walk_dict_apply(node: Any, fn: Any) -> None:
    """Depth-first traversal that applies ``fn`` to every dict node."""
    if isinstance(node, dict):
        fn(node)
        for v in node.values():
            _walk_dict_apply(v, fn)
    elif isinstance(node, list):
        for item in node:
            _walk_dict_apply(item, fn)


class _CRDDumper(yaml.SafeDumper):
    """Custom YAML dumper for CRD output."""


def _str_representer(dumper: yaml.SafeDumper, data: str) -> Any:
    """Use literal block style for multi-line strings."""
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


def _bool_representer(dumper: yaml.SafeDumper, data: bool) -> Any:
    """Represent bools as true/false (not True/False)."""
    return dumper.represent_scalar(
        "tag:yaml.org,2002:bool", "true" if data else "false"
    )


def _none_representer(dumper: yaml.SafeDumper, data: None) -> Any:
    """Represent None as empty mapping for status: {}."""
    return dumper.represent_scalar("tag:yaml.org,2002:null", "")


_CRDDumper.add_representer(str, _str_representer)
_CRDDumper.add_representer(bool, _bool_representer)
_CRDDumper.add_representer(type(None), _none_representer)


# ---------------------------------------------------------------------------
# Native additions
# ---------------------------------------------------------------------------


def _decorate_sagemaker_endpoint_node(node: dict[str, Any]) -> None:
    """The native SageMaker transport requires a region with an endpoint name."""
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    if not ("urls" in props and "apiKey" in props and "sagemaker" in props):
        return
    _add_validation_rules(
        node,
        (
            {
                "rule": (
                    "!has(self.sagemaker) || !has(self.sagemaker.endpointName) || "
                    "size(self.sagemaker.endpointName) == 0 || "
                    "(has(self.awsRegion) && size(self.awsRegion) > 0)"
                ),
                "message": (
                    "endpoint.awsRegion is required when endpoint.sagemaker.endpointName is set"
                ),
            },
        ),
    )


def _move_defaults_into_descriptions(node: Any) -> None:
    """Drop every ``default:`` under ``spec.benchmark``, stating it instead.

    The apiserver writes a schema default into every admitted CR whose parent
    object is present, and the operator passes ``spec.benchmark`` verbatim to
    the native materializer: each admitted default would arrive as an
    authored value and override the binary's own default.
    """
    if isinstance(node, dict):
        if "default" in node:
            stated = json.dumps(node.pop("default"))
            description = node.get("description", "").rstrip()
            sentence = f"Default: {stated}."
            node["description"] = (
                f"{description} {sentence}".strip() if description else sentence
            )
        for value in node.values():
            _move_defaults_into_descriptions(value)
    elif isinstance(node, list):
        for item in node:
            _move_defaults_into_descriptions(item)


def envelope_subtrees() -> dict[str, Any]:
    """Project every Config v2 envelope key onto its CRD subtree."""
    schema = json.loads(SCHEMA.read_text())
    if set(ENVELOPE_KEYS) != set(schema["properties"]):
        raise ValueError(
            "CRD envelope projection must advertise every Config v2 root key"
        )
    defs = schema.get("$defs", {})
    subtrees = {}
    for key in ENVELOPE_KEYS:
        node = _convert_schema(schema["properties"][key], defs, depth=0)
        for decorate in (
            _decorate_aiperf_config_node,
            _decorate_endpoint_node,
            _decorate_sagemaker_endpoint_node,
            _decorate_runtime_node,
            _declare_retired_runtime_keys,
            _declare_null_meaningful_runtime_keys,
            _decorate_multirun_node,
        ):
            _walk_dict_apply(node, decorate)
        profiler_properties = defs.get("ServerProfilerConfig", {}).get("properties")
        if profiler_properties:
            _walk_dict_apply(
                node,
                lambda child, properties=profiler_properties: _decorate_profiler_node(
                    child, properties
                ),
            )
        _walk_dict_apply(node, _ensure_type_on_preserve_unknown)
        _walk_dict_apply(node, _strip_mixed_union_sentinels)
        if key == "benchmark":
            _move_defaults_into_descriptions(node)
        subtrees[key] = node
    return subtrees


def render_subtree(key: str, node: dict[str, Any]) -> list[str]:
    """Render one ``spec.properties`` entry at its template indentation."""
    text = yaml.dump(
        {key: copy.deepcopy(node)},
        Dumper=_CRDDumper,
        default_flow_style=False,
        sort_keys=False,
        width=120 - SPEC_PROPERTY_INDENT,
        allow_unicode=True,
    )
    # Literal braces in descriptions (Jinja2 examples) must not reach Helm's
    # Go templating.
    text = text.replace("{{", "\x00OPEN\x00").replace("}}", "\x00CLOSE\x00")
    text = text.replace("\x00OPEN\x00", '{{ "{{" }}').replace(
        "\x00CLOSE\x00", '{{ "}}" }}'
    )
    pad = " " * SPEC_PROPERTY_INDENT
    return [pad + line if line else line for line in text.rstrip("\n").split("\n")]


def splice(template: str, subtrees: dict[str, Any]) -> str:
    """Replace each envelope key's ``spec.properties`` block in a template."""
    lines = template.split("\n")
    for key, node in subtrees.items():
        header = " " * SPEC_PROPERTY_INDENT + f"{key}:"
        try:
            start = lines.index(header)
        except ValueError:
            # New envelope placements must be generated too, not seeded by hand
            # into each template before regeneration can work.
            start = lines.index(" " * SPEC_PROPERTY_INDENT + "benchmark:")
            lines[start:start] = render_subtree(key, node)
            continue
        end = start + 1
        while end < len(lines) and (
            not lines[end].strip()
            or len(lines[end]) - len(lines[end].lstrip()) > SPEC_PROPERTY_INDENT
        ):
            end += 1
        lines[start:end] = render_subtree(key, node)
    return "\n".join(lines)


def render_rule_catalog() -> str:
    """Inventory every rule placement from all three committed CRDs, not a list copy."""
    entries: dict[tuple[str, str, str], list[str]] = {}
    counts = []

    def walk(node: Any, path: str, kind: str) -> int:
        if not isinstance(node, dict):
            return 0
        rules = node.get("x-kubernetes-validations", [])
        count = len(rules)
        for rule in rules:
            key = (path, rule["rule"], rule["message"])
            entries.setdefault(key, []).append(kind)
        for name, child in node.get("properties", {}).items():
            count += walk(child, f"{path}.{name}" if path else name, kind)
        for name, suffix in (("items", "[]"), ("additionalProperties", "{}")):
            count += walk(node.get(name), path + suffix, kind)
        return count

    for path in (
        *CRDS,
        ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfeval.yaml",
    ):
        # Chart directives only affect metadata or scalar defaults, not CEL.
        lines = []
        for line in path.read_text().splitlines():
            if line.strip().startswith("{{-"):
                continue
            match = re.match(r"^(\s*[A-Za-z0-9_.-]+:)\s*\{\{.*$", line)
            lines.append(f"{match[1]} HELM" if match else line)
        resource = yaml.safe_load("\n".join(lines))
        kind = resource["spec"]["names"]["kind"]
        schema = resource["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        counts.append(f"{kind}: {walk(schema, '', kind)}")
    lines = [
        "## Rule catalog",
        "",
        "<!-- Generated by `make generate-crds`; do not edit this catalog. -->",
        "",
        "Every CEL placement is listed below, including lifecycle, retired-runtime",
        "and AIPerfEval rules. Shared placements are grouped only when path, expression",
        "and message are identical. Counts: " + "; ".join(counts) + ".",
        "",
        "| Kind | Schema path | CEL rule | Message |",
        "|---|---|---|---|",
    ]
    for (path, rule, message), kinds in entries.items():
        cells = (", ".join(kinds), path, rule, message)
        lines.append(
            "| "
            + " | ".join("`" + cell.replace("|", r"\|") + "`" for cell in cells)
            + " |"
        )
    lines.extend(
        [
            "",
            "### Enforcement boundaries",
            "",
            "Transition rules using `oldSelf` run on updates, not creation. Parent-spec",
            "presence checks prevent adding or removing immutable optional workload fields.",
            "Typeless authoring unions (including multi-run counts) remain native-materializer",
            "checks, not CEL rules. The structural integer worker fields reject quoted strings",
            "before the numeric `int()` identity comparison; no arbitrary string conversion is promised.",
            "",
            "AIPerfEval `resumeEpoch` is structurally restricted to zero. Resume is unsupported;",
            "there are no monotonic/advance CEL rules over that singleton domain. Native update",
            "validation also refuses nonzero epochs. `taskEnvironment` names are unbounded,",
            "so CEL cannot cost their equality: the operator spec-update handler invokes native",
            "`validate_update`, and reconcile verifies the retained semantic digest even after",
            "writer termination/restart. A direct edit may persist in the API but is refused by",
            "the operator; this is not a validating admission webhook. Cleanup is independent.",
            "",
        ]
    )
    return "\n".join(lines)


def splice_rule_catalog(document: str) -> str:
    """Replace the generated catalog while retaining the surrounding operator guide."""
    start = document.index("## Rule catalog\n")
    end = document.index("## Native materialization invariants\n", start)
    return document[:start] + render_rule_catalog() + "\n" + document[end:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail when a template is stale"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="project eval runtime and rule docs without a built Config-v2 capability catalog",
    )
    args = parser.parse_args()
    subtrees = {} if args.eval_only else envelope_subtrees()
    stale = []
    for path in () if args.eval_only else CRDS:
        current = path.read_text()
        generated = splice(current, subtrees)
        if generated != current:
            stale.append(path)
            if not args.check:
                path.write_text(generated)
    eval_path = ROOT / "deploy/helm/aiperf-operator/templates/crd-aiperfeval.yaml"
    runtime_path = ROOT / "crates/aiperf/config-schema/kube_deployment/runtime.json"
    runtime = json.loads(runtime_path.read_text())
    current = eval_path.read_text()
    lines = current.splitlines(keepends=True)
    start = lines.index("                runtime:\n")
    end = lines.index("                storage:\n", start)
    generated_runtime = yaml.dump(
        {"runtime": runtime}, Dumper=_CRDDumper, sort_keys=False, width=100
    )
    generated = (
        "".join(lines[:start])
        + "".join(" " * 16 + line + "\n" for line in generated_runtime.splitlines())
        + "".join(lines[end:])
    )
    if generated != current:
        stale.append(eval_path)
        if not args.check:
            eval_path.write_text(generated)
    docs_path = PUBLISHED_NATIVE_DOCS / "kubernetes/crd-validation.md"
    current_docs = docs_path.read_text()
    generated_docs = splice_rule_catalog(current_docs)
    if generated_docs != current_docs:
        stale.append(docs_path)
        if not args.check:
            docs_path.write_text(generated_docs)
    if args.check and stale:
        for path in stale:
            print(
                f"stale generated CRD subtree: {path.relative_to(REPO_ROOT)}",
                file=sys.stderr,
            )
        print("run tools/generate_crds.py and commit the result", file=sys.stderr)
        return 1
    if not args.check:
        for path in stale:
            print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
