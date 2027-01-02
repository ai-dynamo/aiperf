# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit slot provisioning keeps eval role custody separate from task execution."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from tests.unit.kubernetes.test_helm_rbac_adversarial import (
    _helm_available,
    _helm_template,
    _run_helm_template,
)

pytestmark = pytest.mark.skipif(
    not _helm_available(), reason="Helm chart renderer is unavailable"
)


@pytest.fixture
def slot() -> dict:
    return {
        "name": "fixture-slot",
        "controlNamespace": "fixture-control",
        "workloadNamespace": "fixture-workload",
        "pvcName": "fixture-state",
        "controllerServiceAccount": "fixture-controller",
        "leaseName": "fixture-writer",
        "progressName": "fixture-progress",
        "submissionNamespaces": ["fixture-submission"],
    }


def values_file(tmp_path: Path, slots: list[dict]) -> str:
    path = tmp_path / "eval-values.yaml"
    path.write_text(yaml.safe_dump({"eval": {"slots": slots}}))
    return str(path)


def rules_for(
    docs: list[dict],
    account: str,
    namespace: str,
    *,
    subject_namespace: str = "fixture-control",
) -> list[dict]:
    roles = {
        (doc["kind"], doc["metadata"].get("namespace"), doc["metadata"]["name"]): doc[
            "rules"
        ]
        for doc in docs
        if doc["kind"] in {"Role", "ClusterRole"}
    }
    rules = []
    for binding in docs:
        if binding["kind"] not in {"RoleBinding", "ClusterRoleBinding"}:
            continue
        if (
            binding["kind"] == "RoleBinding"
            and binding["metadata"].get("namespace") != namespace
        ):
            continue
        if not any(
            subject.get("kind") == "ServiceAccount"
            and subject.get("name") == account
            and subject.get("namespace") == subject_namespace
            for subject in binding.get("subjects", [])
        ):
            continue
        reference = binding["roleRef"]
        role_namespace = (
            binding["metadata"].get("namespace")
            if reference["kind"] == "Role"
            else None
        )
        rules.extend(roles[(reference["kind"], role_namespace, reference["name"])])
    return rules


def verbs(rules: list[dict], resource: str) -> set[str]:
    return {
        verb
        for rule in rules
        if resource in rule.get("resources", [])
        for verb in rule["verbs"]
    }


def test_admission_fence_witness_survives_structural_status_pruning() -> None:
    crd = next(
        doc
        for doc in _helm_template()
        if doc["kind"] == "CustomResourceDefinition"
        and doc["metadata"]["name"] == "aiperfevals.aiperf.nvidia.com"
    )
    status = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"][
        "status"
    ]
    pointer = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "contracts/kubernetes/fixtures/eval-report-pointer.json"
        ).read_bytes()
    )
    assert set(status["properties"]["report"]["properties"]) == set(pointer)
    reservations = status["properties"]["controlCreatesDispatched"]["properties"]
    assert set(reservations) == {
        "bootstrap",
        "workloadAnchor",
        "lease",
        "progress",
        "intent",
    }
    assert all(value["type"] == "boolean" for value in reservations.values())
    closure = status["properties"]["controlCreatesClosed"]
    assert set(closure["required"]) == {"evalUid", "writerEpoch"}
    assert closure["properties"]["evalUid"]["minLength"] == 1
    assert closure["properties"]["writerEpoch"]["minimum"] == 1
    fence = status["properties"]["admissionFence"]
    assert set(fence["required"]) == {
        "epoch",
        "lease",
        "holderIdentity",
        "resourceVersion",
    }
    assert set(fence["properties"]["lease"]["required"]) == {"name", "namespace", "uid"}
    assert fence["properties"]["holderIdentity"]["pattern"] == (
        "^ae-no-admission-[0-9a-f]{64}$"
    )
    assert fence["properties"]["resourceVersion"]["minLength"] == 1
    assert "physical writer termination" in fence["description"]


def test_only_controller_has_task_create_exec_and_cleanup(
    tmp_path: Path, slot: dict
) -> None:
    docs = _helm_template("-f", values_file(tmp_path, [slot]))
    controller = rules_for(docs, "fixture-controller", "fixture-workload")
    assert {"create", "get", "delete", "patch"} <= verbs(controller, "pods")
    assert "create" in verbs(controller, "pods/exec")
    assert not verbs(controller, "secrets")
    assert not rules_for(docs, "fixture-custodian", "fixture-workload")


def test_receipt_creation_does_not_grant_update_delete_or_control_pod_creation(
    tmp_path: Path, slot: dict
) -> None:
    docs = _helm_template("-f", values_file(tmp_path, [slot]))
    rules = rules_for(docs, "fixture-controller", "fixture-control")
    assert "create" in verbs(rules, "configmaps")
    assert verbs(rules, "pods") == {"get"}
    assert not verbs(rules, "pods/exec")
    assert not verbs(rules, "pods/log")
    for rule in rules:
        if "configmaps" in rule.get("resources", []) and {
            "update",
            "patch",
            "delete",
        } & set(rule["verbs"]):
            assert rule["resourceNames"] == ["fixture-progress"]
            assert "delete" not in rule["verbs"]


def test_operator_can_delete_only_the_configured_slot_lease(
    tmp_path: Path, slot: dict
) -> None:
    from aiperf.kubernetes.constants import DEFAULT_OPERATOR_NAMESPACE

    docs = _helm_template("-f", values_file(tmp_path, [slot]))
    deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
    account = deployment["spec"]["template"]["spec"]["serviceAccountName"]
    rules = rules_for(
        docs,
        account,
        slot["controlNamespace"],
        subject_namespace=DEFAULT_OPERATOR_NAMESPACE,
    )
    deletion = [
        rule
        for rule in rules
        if "leases" in rule.get("resources", []) and "delete" in rule["verbs"]
    ]
    assert len(deletion) == 1
    assert deletion[0]["resourceNames"] == [slot["leaseName"]]
    assert deletion[0]["apiGroups"] == ["coordination.k8s.io"]
    workload = rules_for(
        docs,
        account,
        slot["workloadNamespace"],
        subject_namespace=DEFAULT_OPERATOR_NAMESPACE,
    )
    assert "delete" not in verbs(workload, "leases")
    controller = rules_for(docs, "fixture-controller", slot["controlNamespace"])
    assert "delete" not in verbs(controller, "leases")


def test_slots_do_not_create_namespaces_storage_or_task_credentials(
    tmp_path: Path, slot: dict
) -> None:
    docs = _helm_template("-f", values_file(tmp_path, [slot]))
    owned = [
        doc
        for doc in docs
        if doc.get("metadata", {}).get("namespace")
        in {"fixture-control", "fixture-workload"}
    ]
    assert owned
    assert all(
        doc["kind"] in {"Role", "RoleBinding", "ServiceAccount"} for doc in owned
    )
    accounts = [doc for doc in owned if doc["kind"] == "ServiceAccount"]
    assert {doc["metadata"]["name"] for doc in accounts} == {
        "fixture-controller",
    }
    assert all(doc["automountServiceAccountToken"] is False for doc in accounts)
    assert not any(doc["kind"] == "Namespace" for doc in docs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("workloadNamespace", "fixture-control"),
        ("controlNamespace", "default"),
        ("workloadNamespace", "kube-system"),
        ("custodianServiceAccount", "fixture-custodian"),
    ],
)
def test_invalid_slot_authority_bindings_refuse_before_render(
    tmp_path: Path, slot: dict, field: str, value: str
) -> None:
    slot[field] = value
    result = _run_helm_template("-f", values_file(tmp_path, [slot]))
    assert result.returncode != 0
    assert "eval" in result.stderr


def test_paired_namespaces_cannot_be_reused_by_another_slot(
    tmp_path: Path, slot: dict
) -> None:
    other = copy.deepcopy(slot)
    other["name"] = "other-slot"
    result = _run_helm_template("-f", values_file(tmp_path, [slot, other]))
    assert result.returncode != 0
    assert "exclusive" in result.stderr


def test_global_rbac_opt_out_never_creates_slot_cluster_roles(
    tmp_path: Path, slot: dict
) -> None:
    docs = _helm_template(
        "-f", values_file(tmp_path, [slot]), "--set", "rbac.create=false"
    )
    assert not any(doc["metadata"]["name"].startswith("ae-") for doc in docs)


def test_operator_receives_exact_slot_submission_authorization(
    tmp_path: Path, slot: dict
) -> None:
    import orjson

    docs = _helm_template("-f", values_file(tmp_path, [slot]))
    deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
    operator = next(
        container
        for container in deployment["spec"]["template"]["spec"]["containers"]
        if container["name"] == "operator"
    )
    registry = next(
        variable["value"]
        for variable in operator["env"]
        if variable["name"] == "AIPERF_OPERATOR_EVAL_SLOT_REGISTRY"
    )
    profiles = orjson.loads(registry)
    assert profiles == [
        {
            "name": slot["name"],
            "controlNamespace": slot["controlNamespace"],
            "submissionNamespaces": slot["submissionNamespaces"],
        }
    ]
    # The camelCase wire shape above is the contract `EvalSlotAdmissionWire`
    # deserializes in the kube crate's operator config module, which is where the
    # admission rules for these entries are validated.
    assert set(profiles[0]) == {"name", "controlNamespace", "submissionNamespaces"}
