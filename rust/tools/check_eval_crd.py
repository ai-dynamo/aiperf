# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-only AIPerfEval CRD/fixture checks; live API admission validates CEL."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
CRD = Path("deploy/helm/aiperf-operator/templates/crd-aiperfeval.yaml")
FIXTURE = Path("contracts/kubernetes/fixtures/aiperfeval-controller-only.json")


def load_contract(root: Path) -> tuple[dict, dict]:
    """Read the real CRD schema and the fixture also decoded by native Rust tests."""
    source = (root / CRD).read_text()
    # Only chart metadata labels are templated; the external schema is literal.
    lines = [
        line
        for line in source.splitlines()
        if '{{- include "aiperf-operator.labels"' not in line
    ]
    resource = yaml.safe_load("\n".join(lines))
    if resource["metadata"]["name"] != "aiperfevals.aiperf.nvidia.com":
        raise ValueError("unexpected eval CRD identity")
    version = resource["spec"]["versions"][0]
    if version["subresources"] != {"status": {}}:
        raise ValueError("eval CRD requires a status subresource")
    return version["schema"]["openAPIV3Schema"], json.loads(
        (root / FIXTURE).read_text()
    )


def _validate_set_list(
    validator: jsonschema.protocols.Validator,
    list_type: object,
    instance: object,
    schema: dict,
) -> Iterator[jsonschema.ValidationError]:
    """Check structural set uniqueness without claiming full API/CEL validation."""
    if list_type == "set":
        yield from jsonschema.Draft202012Validator.VALIDATORS["uniqueItems"](
            validator, True, instance, schema
        )


StructuralValidator = jsonschema.validators.extend(
    jsonschema.Draft202012Validator,
    {"x-kubernetes-list-type": _validate_set_list},
)


def assert_advertised(schema: dict, instance: object, path: str = "") -> None:
    """Reject fixture keys admission would prune (JSON Schema ignores extras)."""
    if isinstance(instance, dict):
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties")
        for key, value in instance.items():
            child_path = f"{path}.{key}" if path else key
            if key in properties:
                # Named objects reset an ancestor's preserve-unknown boundary.
                assert_advertised(properties[key], value, child_path)
            elif isinstance(additional, dict):
                assert_advertised(additional, value, child_path)
            elif not additional and not schema.get(
                "x-kubernetes-preserve-unknown-fields"
            ):
                raise ValueError(
                    f"eval CRD would prune decode-accepted fixture key {child_path}"
                )
    elif isinstance(instance, list):
        for index, value in enumerate(instance):
            assert_advertised(schema.get("items", {}), value, f"{path}[{index}]")


def check(root: Path = ROOT) -> None:
    """Validate common wire structure, immutable field coverage and rejection cases."""
    schema, fixture = load_contract(root)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = StructuralValidator(schema)
    validator.validate(fixture)
    # Kubernetes owns ObjectMeta's implicit schema; only our payloads are projected.
    for field in ("spec", "status"):
        if field in fixture:
            assert_advertised(schema["properties"][field], fixture[field], field)
    if not fixture["spec"]["runtime"].get("dindImage"):
        raise ValueError("eval fixture must exercise the optional DinD identity")
    status = schema["properties"]["status"]["properties"]
    # A declared object resets the parent's preserve-unknown boundary. Payloads
    # validated by their native/operator consumers must survive API pruning too.
    for field in ("writerTermination", "coverage", "noExecutionReceipt"):
        if status[field].get("x-kubernetes-preserve-unknown-fields") is not True:
            raise ValueError(f"eval CRD would prune acknowledged status.{field}")
    spec = schema["properties"]["spec"]
    if set(spec["required"]) != {"input", "runtime", "storage", "execution"}:
        raise ValueError("eval CRD required fields disagree with the native deployment")
    rules = {rule["rule"] for rule in spec["x-kubernetes-validations"]}
    for field in ["input", "runtime", "storage", "execution"]:
        if f"self.{field} == oldSelf.{field}" not in rules:
            raise ValueError("eval CRD is missing semantic immutability")
    if len(rules) != 7 or not any("oldSelf.cancel" in rule for rule in rules):
        raise ValueError("eval CRD is missing monotonic lifecycle admission")
    if not any("oldSelf.registryAccess" in rule for rule in rules):
        raise ValueError("eval CRD is missing registry access immutability")
    # taskEnvironment deliberately has no CEL immutability rule: OS-valid names
    # are unbounded and the apiserver cost model cannot price them; the native
    # spec-update handler invokes native validate_update; reconcile checks the
    # retained semantic digest. This refuses execution, not API persistence.
    resume = spec["properties"]["resumeEpoch"]
    if resume["minimum"] != 0 or resume["maximum"] != 0:
        raise ValueError("eval resume requires a new implemented domain")
    if any("resumeEpoch" in rule for rule in rules):
        raise ValueError("eval CRD must not advertise tautological resume CEL")
    # These checks concern schema shape; they intentionally do not claim CEL proof.
    for path, value in [
        (("input", "manifestDigest"), "mutable-tag"),
        (("input", "maxEntries"), 0),
        (("execution", "topology"), "distributed"),
        (("resumeEpoch",), 1),
        (("execution", "taskCapacity", "pods"), 0),
        (("credentials", 0, "origins"), []),
        (("credentials", 0, "origins"), ["http://model.eval.svc/path"]),
        (("credentials", 0, "origins"), ["http://model.eval.svc"] * 2),
    ]:
        candidate = copy.deepcopy(fixture)
        parent = candidate["spec"]
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = value
        if validator.is_valid(candidate):
            raise ValueError("eval CRD accepted an invalid native fixture mutation")


if __name__ == "__main__":
    check()
    print(
        "AIPerfEval CRD and shared native wire fixture agree (CEL requires API admission proof)"
    )
