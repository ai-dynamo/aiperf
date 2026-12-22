# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-only checks for the schema shared with native eval admission fixtures."""

import copy

import jsonschema
import pytest

from tools import check_eval_crd
from tools.check_eval_crd import ROOT, StructuralValidator, check, load_contract


def test_eval_crd_matches_the_native_fixture() -> None:
    check()


@pytest.mark.parametrize("field", ["dindImage", "manifest_digest", "architecture"])
def test_eval_nested_fixture_keys_cannot_be_silently_pruned(
    monkeypatch, field: str
) -> None:
    schema, fixture = load_contract(ROOT)
    properties = schema["properties"]["spec"]["properties"]["runtime"]["properties"]
    if field != "dindImage":
        properties = properties["dindImage"]["properties"]
    if field == "architecture":
        properties = properties["platform"]["properties"]
    del properties[field]
    monkeypatch.setattr(check_eval_crd, "load_contract", lambda root: (schema, fixture))
    with pytest.raises(ValueError, match="would prune decode-accepted fixture key"):
        check()


def test_eval_control_defaults_are_not_injected_into_semantic_authoring() -> None:
    schema, fixture = load_contract(ROOT)
    properties = schema["properties"]["spec"]["properties"]
    for field in ["credentials", "cancel", "resumeEpoch"]:
        assert "default" not in properties[field]
        fixture["spec"].pop(field)
    jsonschema.Draft202012Validator(schema).validate(fixture)


def test_eval_crd_rejects_inline_or_missing_immutable_inputs() -> None:
    schema, fixture = load_contract(ROOT)
    validator = jsonschema.Draft202012Validator(schema)
    for field in ["input", "runtime", "storage", "execution"]:
        changed = copy.deepcopy(fixture)
        del changed["spec"][field]
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(changed)


@pytest.mark.parametrize("field", ["credentials", "registryAccess"])
def test_origin_uniqueness_uses_kubernetes_structural_sets(field: str) -> None:
    schema, _ = load_contract(ROOT)
    properties = schema["properties"]["spec"]["properties"]
    origins = (
        properties["credentials"]["items"]["properties"]["origins"]
        if field == "credentials"
        else properties["registryAccess"]["properties"]["tokenOrigins"]
    )
    assert "uniqueItems" not in origins
    assert origins["x-kubernetes-list-type"] == "set"
    validator = StructuralValidator(origins)
    validator.validate(["https://registry.example"])
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(["https://registry.example"] * 2)


@pytest.mark.parametrize(
    "field", ["writerTermination", "coverage", "noExecutionReceipt"]
)
def test_eval_crd_rejects_pruning_acknowledged_payloads(
    monkeypatch, field: str
) -> None:
    schema, fixture = load_contract(ROOT)
    leaf = schema["properties"]["status"]["properties"][field]
    assert leaf["x-kubernetes-preserve-unknown-fields"] is True
    del leaf["x-kubernetes-preserve-unknown-fields"]
    monkeypatch.setattr(check_eval_crd, "load_contract", lambda root: (schema, fixture))
    with pytest.raises(ValueError, match=f"would prune acknowledged status.{field}"):
        check()


def test_eval_crd_rejects_resume_before_native_authority_can_change() -> None:
    schema, fixture = load_contract(ROOT)
    validator = StructuralValidator(schema)
    fixture["spec"]["resumeEpoch"] = 0
    validator.validate(fixture)
    fixture["spec"]["resumeEpoch"] = 1
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(fixture)
    assert "observedResumeEpoch" not in schema["properties"]["status"]["properties"]
    rules = schema["properties"]["spec"]["x-kubernetes-validations"]
    assert len(rules) == 7
    assert all("resumeEpoch" not in rule["rule"] for rule in rules)


def test_eval_crd_keeps_cleanup_independent_from_result_phase() -> None:
    schema, fixture = load_contract(ROOT)
    fixture["status"] = {
        "phase": "Completed",
        "writerEpoch": 1,
        "resultsSealed": True,
        "resourcesReleased": False,
        "conditions": [{"type": "CleanupUncertain", "status": "True"}],
    }
    jsonschema.Draft202012Validator(schema).validate(fixture)
