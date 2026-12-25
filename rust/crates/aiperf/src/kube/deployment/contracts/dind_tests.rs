// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional immutable DinD identity is explicit, platform-bound and slot-admitted.

use aiperf_eval::model::wire::image::RegistryImageIdentity;
use serde_json::json;

use crate::kube::deployment::contracts::{
    allocation::{AllocationSlot, SLOT_SCHEMA},
    deployment::AIPerfEvalSpec,
};

fn slot() -> AllocationSlot {
    let resource =
        crate::kube::deployment::contracts::deployment::AIPerfEval::decode(include_bytes!(
            "../../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
        ))
        .unwrap();
    serde_json::from_value(json!({
        "schema":SLOT_SCHEMA,"name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":resource.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease","progressName":"fixture-progress",
        "controllerImage":resource.spec.runtime.helper.image,"helper":resource.spec.runtime.helper,
        "taskCapacity":resource.spec.execution.task_capacity,
        // The slot admits exactly the credentials the fixture spec selects;
        // membership stays strict rather than relaxing validation.
        "credentials":resource.spec.credentials,
        "results":{"url":"https://results.example","audience":"eval-results"}
    }))
    .unwrap()
}

fn spec(slot: &AllocationSlot) -> AIPerfEvalSpec {
    let mut resource =
        crate::kube::deployment::contracts::deployment::AIPerfEval::decode(include_bytes!(
            "../../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
        ))
        .unwrap();
    resource.spec.runtime.slot.namespace = slot.control_namespace.name.clone();
    resource.spec.runtime.slot.sha256 = slot.digest().unwrap();
    resource.spec.storage.pvc = slot.pvc.clone();
    resource.spec.runtime.helper = slot.helper.clone();
    // This helper builds the no-DinD baseline; the shared CRD fixture now
    // selects an image so pruning checks exercise the optional capability.
    resource.spec.runtime.dind_image = None;
    resource.spec
}

fn image(slot: &AllocationSlot) -> RegistryImageIdentity {
    RegistryImageIdentity {
        repository: "registry.example/eval/dind".into(),
        manifest_digest: format!("sha256:{}", "7".repeat(64)),
        config_digest: format!("sha256:{}", "8".repeat(64)),
        ..slot.helper.image.clone()
    }
}

#[test]
fn ordinary_none_omits_wire_fields_and_preserves_existing_identity_bytes() {
    let slot = slot();
    let spec = spec(&slot);
    spec.validate_slot(&slot).unwrap();
    assert!(slot.dind_image.is_none() && spec.runtime.dind_image.is_none());
    let slot_bytes = serde_json::to_vec(&slot).unwrap();
    let spec_bytes = serde_json::to_vec(&spec).unwrap();
    assert!(!String::from_utf8_lossy(&slot_bytes).contains("dindImage"));
    assert!(!String::from_utf8_lossy(&spec_bytes).contains("dindImage"));
    let mut slot_json = serde_json::to_value(&slot).unwrap();
    slot_json["dindImage"] = serde_json::Value::Null;
    let null_slot: AllocationSlot = serde_json::from_value(slot_json).unwrap();
    assert_eq!(serde_json::to_vec(&null_slot).unwrap(), slot_bytes);
    assert_eq!(null_slot.digest().unwrap(), slot.digest().unwrap());
    let mut spec_json = serde_json::to_value(&spec).unwrap();
    spec_json["runtime"]["dindImage"] = serde_json::Value::Null;
    let null_spec: AIPerfEvalSpec = serde_json::from_value(spec_json).unwrap();
    assert_eq!(serde_json::to_vec(&null_spec).unwrap(), spec_bytes);
    assert_eq!(
        null_spec.semantic_digest().unwrap(),
        spec.semantic_digest().unwrap()
    );
}

#[test]
fn selected_dind_requires_exact_slot_identity_and_is_immutable() {
    let mut slot = slot();
    let ordinary = spec(&slot);
    let identity = image(&slot);
    let mut selected = ordinary.clone();
    selected.runtime.dind_image = Some(identity.clone());
    assert!(
        selected.validate_slot(&slot).is_err(),
        "no implicit privileged capability"
    );
    slot.dind_image = Some(identity.clone());
    selected.runtime.slot.sha256 = slot.digest().unwrap();
    selected.validate_slot(&slot).unwrap();
    let mut unprivileged = selected.clone();
    unprivileged.runtime.dind_image = None;
    unprivileged.validate_slot(&slot).unwrap(); // Admitted capability is not mandatory use.
    assert_ne!(
        selected.semantic_digest().unwrap(),
        unprivileged.semantic_digest().unwrap()
    );
    assert!(selected.validate_update(&unprivileged).is_err());
    for field in ["manifest", "config", "repository"] {
        let mut changed = selected.clone();
        let dind = changed.runtime.dind_image.as_mut().unwrap();
        match field {
            "manifest" => dind.manifest_digest = format!("sha256:{}", "9".repeat(64)),
            "config" => dind.config_digest = format!("sha256:{}", "9".repeat(64)),
            _ => dind.repository = "registry.example/eval/other-dind".into(),
        }
        changed.validate().unwrap();
        assert!(changed.validate_slot(&slot).is_err());
        assert!(changed.validate_update(&selected).is_err());
    }
    let roundtrip: AIPerfEvalSpec =
        serde_json::from_slice(&serde_json::to_vec(&selected).unwrap()).unwrap();
    assert_eq!(roundtrip, selected);
}

#[test]
fn dind_identity_refuses_tags_bad_digests_and_helper_platform_mismatch() {
    let mut slot = slot();
    let identity = image(&slot);
    for case in 0..6 {
        let mut invalid = identity.clone();
        match case {
            0 => invalid.repository.push_str(":latest"),
            1 => invalid.manifest_digest = "sha256:short".into(),
            2 => invalid.config_digest = "sha256:short".into(),
            3 => invalid.platform.architecture = "arm64".into(),
            4 => invalid.platform.os = "windows".into(),
            _ => invalid.platform.variant = Some("v8".into()),
        }
        // Fixture helper is amd64/no variant. These are binding failures,
        // not a new whitelist forbidding authored platforms globally.
        assert_ne!(invalid, identity);
        let mut selected = spec(&slot);
        selected.runtime.dind_image = Some(invalid.clone());
        assert!(selected.validate().is_err());
        slot.dind_image = Some(invalid);
        assert!(slot.validate().is_err());
        slot.dind_image = None;
    }
}
