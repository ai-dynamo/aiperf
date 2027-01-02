// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Slot, credential, lifecycle and receipt admission invariants.

use serde_json::{Value, json};

use crate::kube::deployment::contracts::allocation::{AllocationSlot, SLOT_SCHEMA};
use crate::kube::deployment::contracts::deployment::AIPerfEvalSpec;
use crate::kube::deployment::contracts::receipt::EvalCoverage;

#[test]
fn shared_crd_fixture_decodes_through_the_native_admission_contract() {
    let bytes = include_bytes!(
        "../../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    );
    let resource =
        crate::kube::deployment::contracts::deployment::AIPerfEval::decode(bytes).unwrap();
    assert_eq!(
        resource.kind,
        crate::kube::deployment::contracts::deployment::EVAL_KIND
    );
    assert!(resource.spec.runtime.dind_image.is_some());
    let mut value: Value = serde_json::from_slice(bytes).unwrap();
    value["spec"]["unknownExecutionKnob"] = json!(true);
    assert!(
        crate::kube::deployment::contracts::deployment::AIPerfEval::decode(
            &serde_json::to_vec(&value).unwrap()
        )
        .is_err()
    );
}

fn image() -> Value {
    json!({
        "schema": "aiperf.eval.registry-image/1",
        "repository": "registry.example/eval/controller",
        "manifest_digest": format!("sha256:{}", "a".repeat(64)),
        "config_digest": format!("sha256:{}", "b".repeat(64)),
        "platform": {"os": "linux", "architecture": "amd64"}
    })
}

fn slot() -> AllocationSlot {
    serde_json::from_value(json!({
        "schema": SLOT_SCHEMA,
        "name": "eval-slot",
        "controlNamespace": {"name": "eval-control", "uid": "control-uid"},
        "workloadNamespace": {"name": "eval-workload", "uid": "workload-uid"},
        "pvc": {"name": "eval-state", "uid": "pvc-uid"},
        "controllerServiceAccount": "eval-controller",
        "leaseName": "eval-writer", "progressName": "eval-progress",
        "controllerImage": image(),
        "helper": {"image": image(), "binary_sha256": "c".repeat(64)},
        "taskCapacity": {"pods": 4, "cpuMillis": 16000, "memoryBytes": 1_u64 << 35, "storageBytes": 1_u64 << 40},
        "credentials": [{"environment": "MODEL_KEY", "secretName": "model-credentials", "secretKey": "key", "origins": ["http://model.eval.svc:8000"]}],
        "results": {"url": "https://results.eval.svc:8443", "audience": "aiperf-eval-results"}
    })).unwrap()
}

fn spec() -> AIPerfEvalSpec {
    let slot = slot();
    serde_json::from_value(json!({
        "input": {
            "repository": "registry.example/eval/input",
            "manifestDigest": format!("sha256:{}", "d".repeat(64)),
            "inputManifestSha256": "e".repeat(64),
            "maxCompressedBytes": 1_u64 << 30, "maxExpandedBytes": 1_u64 << 32, "maxEntries": 100000
        },
        "runtime": {
            "slot": {"namespace": "eval-control", "object": {"name": "eval-slot", "uid": "slot-uid"}, "sha256": slot.digest().unwrap()},
            "preparedImagesSha256": "f".repeat(64), "helper": slot.helper
        },
        "storage": {"pvc": slot.pvc},
        "execution": {
            "topology": "controller_only", "controllerResources": {"cpuMillis": 2000, "memoryBytes": 1_u64 << 32},
            "taskCapacity": slot.task_capacity, "policySha256": "a".repeat(64)
        },
        "credentials": slot.credentials
    })).unwrap()
}

#[test]
fn slot_pull_secret_allowlist_is_validated_and_digest_bound() {
    let mut selected = slot();
    let original = selected.digest().unwrap();
    selected.task_image_pull_secrets = vec!["nvcr-pull".into()];
    selected.validate().unwrap();
    assert_ne!(original, selected.digest().unwrap());
    assert_eq!(
        serde_json::to_value(&selected).unwrap()["taskImagePullSecrets"],
        json!(["nvcr-pull"])
    );
    selected.task_image_pull_secrets.push("nvcr-pull".into());
    assert!(selected.validate().is_err());
    selected.task_image_pull_secrets = vec!["other/secret".into()];
    assert!(selected.validate().is_err());
}

#[test]
fn strict_wire_roundtrip_binds_exact_slot_and_preserves_semantic_identity() {
    let spec = spec();
    spec.validate_slot(&slot()).unwrap();
    let roundtrip: AIPerfEvalSpec =
        serde_json::from_slice(&serde_json::to_vec(&spec).unwrap()).unwrap();
    assert_eq!(roundtrip, spec);
    assert_eq!(
        roundtrip.semantic_digest().unwrap(),
        spec.semantic_digest().unwrap()
    );
    let mut invalid = serde_json::to_value(&spec).unwrap();
    invalid["execution"]["groups"] = json!(4);
    assert!(serde_json::from_value::<AIPerfEvalSpec>(invalid).is_err());
}

#[test]
fn initial_controller_contract_rejects_unimplemented_custodian_authority() {
    use crate::kube::deployment::contracts::deployment::EvalRole;

    assert_eq!(
        serde_json::from_value::<EvalRole>(json!("controller")).unwrap(),
        EvalRole::Controller
    );
    assert!(serde_json::from_value::<EvalRole>(json!("custodian")).is_err());
    let mut descriptor = serde_json::to_value(slot()).unwrap();
    descriptor["custodianServiceAccount"] = json!("eval-custodian");
    assert!(serde_json::from_value::<AllocationSlot>(descriptor).is_err());
}

#[test]
fn lifecycle_updates_are_monotonic_without_rewriting_locked_inputs() {
    let old = spec();
    let mut cancel = old.clone();
    cancel.cancel = true;
    cancel.validate_update(&old).unwrap();
    assert_eq!(
        cancel.semantic_digest().unwrap(),
        old.semantic_digest().unwrap()
    );
    assert!(old.validate_update(&cancel).is_err());
    let mut resumed = old.clone();
    resumed.resume_epoch = 1;
    assert!(resumed.validate_update(&old).is_err());
    assert!(old.validate_update(&resumed).is_err());
    resumed.resume_epoch = 2;
    assert!(resumed.validate_update(&old).is_err());
    resumed.resume_epoch = 1;
    resumed.execution.policy_sha256 = "b".repeat(64);
    assert!(resumed.validate_update(&old).is_err());
    cancel.resume_epoch = 1;
    assert!(cancel.validate_update(&old).is_err());
}

#[test]
fn model_credential_origins_are_exact_and_every_destination_is_admitted() {
    let mut binding = slot().credentials.remove(0);
    assert!(binding.authorizes(&["http://model.eval.svc:8000/v1".into()]));
    assert!(!binding.authorizes(&[]));
    assert!(!binding.authorizes(&["https://model.eval.svc:8000/v1".into()]));
    assert!(!binding.authorizes(&[
        "http://model.eval.svc:8000/v1".into(),
        "http://other.svc/v1".into()
    ]));
    assert!(!binding.authorizes(&["http://user@model.eval.svc:8000/v1".into()]));
    for origin in [
        "http://model.eval.svc:8000/",
        "http://MODEL.eval.svc:8000",
        "https://model.example:443",
        "http://user@model.example",
        "http://model.example/path",
        "http://model.example?query",
        "http://model.example#fragment",
        "file:///tmp/value",
        "http://model.example\n",
    ] {
        binding.origins = vec![origin.into()];
        assert!(binding.validate().is_err(), "accepted {origin:?}");
    }
    binding.origins = vec![
        "https://model.example".into(),
        "https://model.example".into(),
    ];
    assert!(binding.validate().is_err());
    let base = spec();
    let mut changed = base.clone();
    changed.credentials[0].origins = vec!["https://other.example".into()];
    assert_ne!(
        changed.semantic_digest().unwrap(),
        base.semantic_digest().unwrap()
    );
    assert!(changed.validate_slot(&slot()).is_err());
}

#[test]
fn credentials_storage_helper_and_capacity_are_slot_admitted() {
    let base = spec();
    let slot = slot();
    let mut changed = base.clone();
    changed.credentials[0].secret_name = "other-credential".to_owned();
    assert!(changed.validate_slot(&slot).is_err());
    changed = base.clone();
    changed.storage.pvc.uid = "replacement-pvc".to_owned();
    assert!(changed.validate_slot(&slot).is_err());
    changed = base.clone();
    changed.runtime.helper.binary_sha256 = "d".repeat(64);
    assert!(changed.validate_slot(&slot).is_err());
    changed = base;
    changed.execution.task_capacity.pods += 1;
    assert!(changed.validate_slot(&slot).is_err());
}

#[test]
fn task_environment_bindings_are_exact_slot_membership_with_os_valid_names() {
    let mut slot = slot();
    slot.task_environment = vec![
        serde_json::from_value(json!({
            "environment": "TASK_CONFIG", "secretName": "task-env", "secretKey": "config"
        }))
        .unwrap(),
    ];
    slot.validate().unwrap();
    let mut spec = spec();
    spec.runtime.slot.sha256 = slot.digest().unwrap();
    spec.task_environment = slot.task_environment.clone();
    spec.validate_slot(&slot).unwrap();
    // A binding outside the slot allowlist is not admitted.
    let mut foreign = spec.clone();
    foreign.task_environment[0].secret_key = "other".to_owned();
    assert!(foreign.validate_slot(&slot).is_err());
    // Duplicate names are refused even when each entry is otherwise valid.
    let mut duplicate = slot.clone();
    duplicate
        .task_environment
        .push(duplicate.task_environment[0].clone());
    assert!(duplicate.validate().is_err());
    // OS-valid names: nonempty, no NUL, no `=`; anything else is accepted.
    for name in ["", "A=B", "NU\0L"] {
        let mut bad = slot.clone();
        bad.task_environment[0].environment = name.to_owned();
        assert!(bad.validate().is_err());
    }
    let mut legal = slot.clone();
    legal.task_environment[0].environment = "LD_PRELOAD-is.legal".to_owned();
    assert!(legal.validate().is_ok());
}

#[test]
fn task_environment_changes_are_semantically_immutable() {
    let mut slot = slot();
    slot.task_environment = vec![
        serde_json::from_value(json!({
            "environment": "TASK_CONFIG", "secretName": "task-env", "secretKey": "config"
        }))
        .unwrap(),
    ];
    let mut spec = spec();
    spec.runtime.slot.sha256 = slot.digest().unwrap();
    spec.task_environment = slot.task_environment.clone();
    spec.validate_slot(&slot).unwrap();
    // Any post-admission binding change breaks the semantic identity that the
    // bootstrap, receipts and authority revalidation all bind to.
    let mut changed = spec.clone();
    changed.task_environment[0].secret_key = "other".to_owned();
    assert!(changed.validate_update(&spec).is_err());
    assert_ne!(
        changed.semantic_digest().unwrap(),
        spec.semantic_digest().unwrap()
    );
}

#[test]
fn namespace_and_slot_identity_cannot_alias_trusted_and_task_workloads() {
    let mut slot = slot();
    slot.workload_namespace = slot.control_namespace.clone();
    assert!(slot.validate().is_err());
    slot.workload_namespace.name = "default".to_owned();
    assert!(slot.validate().is_err());
}

#[test]
fn unresolved_coverage_is_not_a_fabricated_terminal_or_zero_score() {
    let mut coverage = EvalCoverage {
        requested: 5,
        inflight: 1,
        terminal: 2,
        scored: 1,
        excluded: 1,
        no_terminal: 2,
    };
    coverage.validate().unwrap();
    coverage.scored = 3;
    assert!(coverage.validate().is_err());
    coverage.scored = 1;
    coverage.no_terminal = 1;
    assert!(coverage.validate().is_err());
}

#[test]
fn immutable_inputs_support_explicit_registry_ports_but_not_mutable_tags() {
    let mut value = serde_json::to_value(spec()).unwrap();
    let mut spec = spec();
    spec.input.repository = "localhost:5000/eval/input".to_owned();
    spec.validate().unwrap();
    spec.input.repository.push_str(":latest");
    assert!(spec.validate().is_err());
    value["execution"]["topology"] = json!("distributed");
    assert!(serde_json::from_value::<AIPerfEvalSpec>(value).is_err());
}

#[test]
fn bootstrap_and_claim_require_complete_bound_identity() {
    use crate::kube::deployment::contracts::allocation::{AllocationClaim, CLAIM_SCHEMA};
    use crate::kube::deployment::contracts::deployment::{
        BOOTSTRAP_SCHEMA, EvalBootstrap, EvalRole,
    };
    let spec = spec();
    let mut bootstrap = EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.to_owned(),
        role: EvalRole::Controller,
        submission_namespace: "eval-submission".to_owned(),
        eval: crate::kube::deployment::contracts::ObjectIdentity {
            name: "eval-run".to_owned(),
            uid: "eval-uid".to_owned(),
        },
        spec_sha256: spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec,
        slot: slot(),
    };
    bootstrap.validate().unwrap();
    bootstrap.writer_epoch = 0;
    assert!(bootstrap.validate().is_err());
    bootstrap.writer_epoch = 1;
    bootstrap.spec_sha256 = "f".repeat(64);
    assert!(bootstrap.validate().is_err());
    let mut claim = AllocationClaim {
        schema: CLAIM_SCHEMA.to_owned(),
        slot_sha256: slot().digest().unwrap(),
        owner_uid: Some("eval-uid".to_owned()),
        writer_epoch: 1,
    };
    claim.validate().unwrap();
    claim.writer_epoch = 0;
    assert!(claim.validate().is_err());
    claim.owner_uid = None;
    claim.validate().unwrap();
    claim.schema = "unknown".to_owned();
    assert!(claim.validate().is_err());
}

#[test]
fn pause_receipts_bind_one_writer_and_full_width_sequence_without_application_claims() {
    use crate::kube::deployment::contracts::receipt::{
        PAUSE_RECEIPT_SCHEMA, PauseReceipt, ReceiptBinding, WriterIdentity,
    };
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "controller-uid".into(),
    };
    let mut receipt = PauseReceipt {
        schema: PAUSE_RECEIPT_SCHEMA.into(),
        binding: ReceiptBinding {
            eval_uid: "eval-uid".into(),
            spec_sha256: "a".repeat(64),
            slot_sha256: "b".repeat(64),
            sealing_writer: writer.clone(),
            publishing_writer: writer,
        },
        sequence: u64::MAX,
        stopped_at_utc_ns: 1_700_000_000_000_000_000,
        excluded_ns: 0,
    };
    receipt.validate().unwrap();
    let first = receipt.object_name().unwrap();
    assert_eq!(first.len(), 62);
    assert!(first.ends_with(&u64::MAX.to_string()));
    let mut wire = serde_json::to_value(&receipt).unwrap();
    wire["applied"] = json!(true);
    assert!(serde_json::from_value::<PauseReceipt>(wire).is_err());
    receipt.binding.publishing_writer.epoch = 2;
    assert!(receipt.validate().is_err());
    receipt.binding.publishing_writer = receipt.binding.sealing_writer.clone();
    receipt.sequence = 0;
    assert!(receipt.validate().is_err());
    receipt.sequence = 1;
    receipt.excluded_ns = -1;
    assert!(receipt.validate().is_err());
    receipt.excluded_ns = 1;
    receipt.binding.sealing_writer.pod_uid = "different-writer".into();
    receipt.binding.publishing_writer = receipt.binding.sealing_writer.clone();
    assert_ne!(first, receipt.object_name().unwrap());
}

#[test]
fn receipt_publication_requires_the_exact_sealing_writer() {
    use crate::kube::deployment::contracts::receipt::{ReceiptBinding, WriterIdentity};
    let mut binding = ReceiptBinding {
        eval_uid: "eval-uid".to_owned(),
        spec_sha256: "a".repeat(64),
        slot_sha256: "b".repeat(64),
        sealing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "controller-uid".to_owned(),
        },
        publishing_writer: WriterIdentity {
            epoch: 2,
            pod_uid: "replacement-writer-uid".to_owned(),
        },
    };
    assert!(binding.validate().is_err());
    binding.publishing_writer.pod_uid = "controller-uid".to_owned();
    assert!(binding.validate().is_err());
    binding.publishing_writer.pod_uid = "replacement-writer-uid".to_owned();
    binding.publishing_writer.epoch = 1;
    assert!(binding.validate().is_err());
    binding.publishing_writer.pod_uid = "controller-uid".to_owned();
    binding.validate().unwrap();
    binding.publishing_writer.epoch = 0;
    assert!(binding.validate().is_err());
}

#[test]
fn release_and_no_execution_receipts_cannot_hide_unresolved_resources() {
    use crate::kube::deployment::contracts::receipt::*;
    let binding = ReceiptBinding {
        eval_uid: "eval-uid".to_owned(),
        spec_sha256: "a".repeat(64),
        slot_sha256: "b".repeat(64),
        sealing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "controller-uid".to_owned(),
        },
        publishing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "controller-uid".to_owned(),
        },
    };
    let mut receipt = ReleaseReceipt {
        schema: RELEASE_RECEIPT_SCHEMA.to_owned(),
        binding,
        custody_sha256: "c".repeat(64),
        release_manifest_sha256: "d".repeat(64),
        released_resources: 3,
        pending_creates: 0,
        unresolved_resources: 0,
    };
    receipt.validate().unwrap();
    receipt.pending_creates = 1;
    assert!(receipt.validate().is_err());
    receipt.pending_creates = 0;
    receipt.unresolved_resources = 1;
    assert!(receipt.validate().is_err());
    let mut admission = NoExecutionReceipt {
        schema: NO_EXECUTION_SCHEMA.to_owned(),
        eval_uid: "eval-uid".to_owned(),
        spec_sha256: Some("a".repeat(64)),
        submitted_spec_sha256: None,
        input_manifest_sha256: "b".repeat(64),
        writer_epoch: 0,
        cause: AdmissionCause::Cancelled,
        cleanup_manifest_sha256: "c".repeat(64),
        no_execution: true,
        unresolved_resources: 0,
    };
    admission.validate().unwrap();
    let valid_wire = serde_json::to_value(&admission).unwrap();
    assert_eq!(valid_wire["specSha256"], "a".repeat(64));
    assert!(valid_wire.get("submittedSpecSha256").is_none());
    assert_eq!(
        serde_json::from_value::<NoExecutionReceipt>(valid_wire.clone()).unwrap(),
        admission
    );
    admission.submitted_spec_sha256 = Some("d".repeat(64));
    assert!(admission.validate().is_err());
    admission.spec_sha256 = None;
    admission.validate().unwrap();
    let invalid_wire = serde_json::to_value(&admission).unwrap();
    assert!(invalid_wire.get("specSha256").is_none());
    assert_eq!(invalid_wire["submittedSpecSha256"], "d".repeat(64));
    assert_eq!(
        serde_json::from_value::<NoExecutionReceipt>(invalid_wire).unwrap(),
        admission
    );
    for digest in [None, Some("invalid".into()), Some("A".repeat(64))] {
        admission.submitted_spec_sha256 = digest;
        assert!(admission.validate().is_err());
    }
    admission.spec_sha256 = Some("a".repeat(64));
    admission.submitted_spec_sha256 = None;
    admission.no_execution = false;
    assert!(admission.validate().is_err());
    let mut unknown_wire = valid_wire;
    unknown_wire["unknown"] = json!(true);
    assert!(serde_json::from_value::<NoExecutionReceipt>(unknown_wire).is_err());
}
