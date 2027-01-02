// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native producer/consumer wire fixtures. These prove pure identity validation,
//! not API origin, fencing or protected-storage durability.

use super::*;
use crate::kube::deployment::contracts::{
    allocation::SLOT_SCHEMA,
    materialization::MaterializeEvalRequest,
    receipt::{
        AdmissionCause, EvalCoverage, NO_EXECUTION_SCHEMA, NoExecutionReceipt,
        RELEASE_RECEIPT_SCHEMA, RESULT_RECEIPT_SCHEMA, ResultDisposition, WriterIdentity,
    },
};
use aiperf_eval::model::report::generation::{
    JournalPrefix, POINTER_SCHEMA, PublicBlob, ReportPointer,
};
use serde_json::json;

fn fixture() -> (Value, AllocationSlot) {
    let mut resource: Value = serde_json::from_slice(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    resource["metadata"]["uid"] = json!("fixture-eval-uid");
    resource["metadata"]["generation"] = json!(1);
    resource["metadata"]["creationTimestamp"] = json!("2026-10-19T00:00:00Z");
    // Admission/receipt fixtures below intentionally use a slot without DinD.
    resource["spec"]["runtime"]
        .as_object_mut()
        .unwrap()
        .remove("dindImage");
    let spec = &resource["spec"];
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema": SLOT_SCHEMA, "name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":spec["storage"]["pvc"],
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease", "progressName":"fixture-progress",
        "controllerImage":spec["runtime"]["helper"]["image"], "helper":spec["runtime"]["helper"],
        "taskCapacity":spec["execution"]["taskCapacity"], "credentials":[],
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    }))
    .unwrap();
    resource["spec"]["credentials"] = json!([]);
    resource["spec"]["runtime"]["slot"]["sha256"] = json!(slot.digest().unwrap());
    (resource, slot)
}

fn admission_request() -> Value {
    let (resource, slot) = fixture();
    json!({"resource":resource,"slot":slot,"writerEpoch":0,"role":"controller","admissionOnly":true})
}

#[test]
fn never_admitted_submission_needs_no_slot_descriptor() {
    let mut request = admission_request();
    request["slot"] = Value::Null;
    let response = admission(&request).unwrap();
    let digest = &response["admission"];
    assert_eq!(digest["semanticallyValid"], false);
    assert!(digest.get("specSha256").is_none());
    assert_eq!(
        digest["submittedSpecSha256"],
        contract_digest(&request["resource"]["spec"]).unwrap()
    );
    assert!(digest.get("slotSha256").is_none());
    for namespace in ["default", "kube-system", "dynamo-system"] {
        request["resource"]["metadata"]["namespace"] = json!(namespace);
        assert!(admission(&request).is_ok());
    }
    request["resource"]["spec"]["input"]["inputManifestSha256"] = Value::Null;
    assert!(admission(&request).is_err());
    let mut bound = admission_request();
    bound["resource"]["metadata"]["namespace"] = json!("default");
    assert!(admission(&bound).is_err());
}

fn admission(request: &Value) -> Result<Value, ValidationError> {
    let input = serde_json::to_vec(request).unwrap();
    admission_digest_bytes(&input).map(|bytes| serde_json::from_slice(&bytes).unwrap())
}

fn binding(resource: &Value, slot: &AllocationSlot) -> ReceiptBinding {
    let request = MaterializeEvalRequest {
        resource: serde_json::from_value(resource.clone()).unwrap(),
        slot: slot.clone(),
        writer_epoch: 1,
        role: EvalRole::Controller,
    };
    let produced = crate::kube::deployment::materialize::materialize_role(&request).unwrap();
    ReceiptBinding {
        eval_uid: produced.bootstrap.eval.uid,
        spec_sha256: produced.bootstrap.spec_sha256,
        slot_sha256: produced.bootstrap.spec.runtime.slot.sha256,
        sealing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "original-controller-uid".into(),
        },
        publishing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "original-controller-uid".into(),
        },
    }
}

fn receipt_request(kind: &str) -> Value {
    let (resource, slot) = fixture();
    let binding = binding(&resource, &slot);
    let receipt = match kind {
        "result" => serde_json::to_value(ResultReceipt {
            schema: RESULT_RECEIPT_SCHEMA.into(),
            binding: binding.clone(),
            seal_sha256: "a".repeat(64),
            report: ReportPointer {
                schema: POINTER_SCHEMA.into(),
                generation: 0,
                manifest_sha256: "b".repeat(64),
            },
            journal_prefixes: vec![JournalPrefix {
                generation: 0,
                content: PublicBlob {
                    bytes: 32,
                    sha256: "c".repeat(64),
                },
            }],
            custody_sha256: "d".repeat(64),
            coverage: EvalCoverage {
                requested: 2,
                inflight: 0,
                terminal: 1,
                scored: 0,
                excluded: 0,
                no_terminal: 1,
            },
            disposition: ResultDisposition::Cancelled,
            cleanup_unresolved: 1,
            cleanup_manifest_sha256: "e".repeat(64),
        })
        .unwrap(),
        "release" => serde_json::to_value(ReleaseReceipt {
            schema: RELEASE_RECEIPT_SCHEMA.into(),
            binding: binding.clone(),
            custody_sha256: "d".repeat(64),
            release_manifest_sha256: "e".repeat(64),
            released_resources: 2,
            pending_creates: 0,
            unresolved_resources: 0,
        })
        .unwrap(),
        _ => panic!("unexpected test case"),
    };
    let identity = contract_digest(&(&binding.eval_uid, &binding.publishing_writer)).unwrap();
    json!({
        "resource":resource,"slotSha256":binding.slot_sha256,"specSha256":binding.spec_sha256,
        "writer":binding.publishing_writer,"expectedKind":kind,
        "receiptObject":{"name":format!("ae-{}-{kind}", &identity[..32]),"namespace":"fixture-control","uid":"immutable-receipt-uid"},
        "receiptJson":serde_json::to_string(&receipt).unwrap(),
    })
}

fn validate(request: &Value) -> Result<Value, ValidationError> {
    validate_receipt_bytes(&serde_json::to_vec(request).unwrap())
        .map(|bytes| serde_json::from_slice(&bytes).unwrap())
}

fn mutate_receipt(request: &mut Value, pointer: &str, value: Value) {
    let mut receipt: Value =
        serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
    *receipt.pointer_mut(pointer).unwrap() = value;
    request["receiptJson"] = json!(serde_json::to_string(&receipt).unwrap());
}

#[test]
fn materializer_identity_and_both_strict_receipt_producers_roundtrip() {
    for kind in ["result", "release"] {
        let request = receipt_request(kind);
        let response = validate(&request).unwrap();
        assert_eq!(response["validated"]["kind"], kind);
        let original: Value =
            serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
        assert_eq!(response["validated"]["receipt"], original);
        assert_eq!(
            response["sourceSha256"],
            source_digest(&serde_json::to_vec(&request).unwrap())
        );
    }
}

#[test]
fn actual_stdin_bytes_not_reserialization_define_source_hash() {
    let request = receipt_request("release");
    let compact = serde_json::to_vec(&request).unwrap();
    let mut pretty = serde_json::to_vec_pretty(&request).unwrap();
    pretty.push(b'\n');
    let first: Value = serde_json::from_slice(&validate_receipt_bytes(&compact).unwrap()).unwrap();
    let second: Value = serde_json::from_slice(&validate_receipt_bytes(&pretty).unwrap()).unwrap();
    assert_ne!(first["sourceSha256"], second["sourceSha256"]);
    assert_eq!(
        second["sourceSha256"],
        format!("{:x}", Sha256::digest(&pretty))
    );
    assert_eq!(first["validated"], second["validated"]);
    let input = serde_json::to_vec_pretty(&admission_request()).unwrap();
    let response: Value = serde_json::from_slice(&admission_digest_bytes(&input).unwrap()).unwrap();
    assert_eq!(
        response["sourceSha256"],
        format!("{:x}", Sha256::digest(&input))
    );
}

#[test]
fn receipt_rejects_each_cr_status_and_api_reference_substitution() {
    let base = receipt_request("release");
    for (pointer, value) in [
        ("/resource/metadata/uid", json!("recreated-eval")),
        (
            "/resource/spec/execution/policySha256",
            json!("f".repeat(64)),
        ),
        ("/slotSha256", json!("f".repeat(64))),
        ("/specSha256", json!("f".repeat(64))),
        ("/writer/epoch", json!(2)),
        ("/writer/epoch", json!(0)),
        ("/writer/podUid", json!("replacement-writer")),
        ("/writer/podUid", json!("invalid/uid")),
        ("/receiptObject/name", json!("other-name")),
        ("/receiptObject/namespace", json!("fixture-submission")),
        ("/receiptObject/uid", json!("")),
        ("/receiptObject/uid", json!("invalid/uid")),
        ("/expectedKind", json!("result")),
    ] {
        let mut request = base.clone();
        *request.pointer_mut(pointer).unwrap() = value;
        assert!(validate(&request).is_err(), "accepted {pointer}");
    }
    for (pointer, value) in [
        ("/binding/evalUid", json!("recreated-eval")),
        ("/binding/specSha256", json!("f".repeat(64))),
        ("/binding/slotSha256", json!("f".repeat(64))),
        ("/binding/sealingWriter/epoch", json!(3)),
        ("/binding/publishingWriter/epoch", json!(4)),
        (
            "/binding/publishingWriter/podUid",
            json!("replacement-writer"),
        ),
        ("/binding/sealingWriter/podUid", json!("invalid/uid")),
        ("/pendingCreates", json!(1)),
        ("/unresolvedResources", json!(1)),
    ] {
        let mut request = base.clone();
        mutate_receipt(&mut request, pointer, value);
        assert!(validate(&request).is_err(), "accepted receipt {pointer}");
    }
}

#[test]
fn cross_writer_receipts_refuse_even_with_the_exact_publication_object_name() {
    for kind in ["result", "release"] {
        for (epoch, pod_uid) in [
            (2, "original-controller-uid"),
            (1, "replacement-writer-uid"),
            (2, "replacement-writer-uid"),
        ] {
            let mut request = receipt_request(kind);
            mutate_receipt(
                &mut request,
                "/binding/publishingWriter/epoch",
                json!(epoch),
            );
            mutate_receipt(
                &mut request,
                "/binding/publishingWriter/podUid",
                json!(pod_uid),
            );
            let receipt: Value =
                serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
            let binding: ReceiptBinding =
                serde_json::from_value(receipt["binding"].clone()).unwrap();
            let identity =
                contract_digest(&(&binding.eval_uid, &binding.publishing_writer)).unwrap();
            request["receiptObject"]["name"] = json!(format!("ae-{}-{kind}", &identity[..32]));
            assert!(
                validate(&request).is_err(),
                "accepted {kind} with {epoch}/{pod_uid}"
            );
        }
    }
}

#[test]
fn self_consistent_receipts_still_require_the_acknowledged_writer() {
    for kind in ["result", "release"] {
        let mut request = receipt_request(kind);
        for field in ["sealingWriter", "publishingWriter"] {
            mutate_receipt(
                &mut request,
                &format!("/binding/{field}/podUid"),
                json!("replacement-writer-uid"),
            );
        }
        let receipt: Value =
            serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
        let binding: ReceiptBinding = serde_json::from_value(receipt["binding"].clone()).unwrap();
        binding.validate().unwrap();
        let identity = contract_digest(&(&binding.eval_uid, &binding.publishing_writer)).unwrap();
        request["receiptObject"]["name"] = json!(format!("ae-{}-{kind}", &identity[..32]));
        assert_eq!(validate(&request), Err(ValidationError::Receipt));
    }
}

#[test]
fn spec_update_validation_binds_task_environment_and_retained_semantics() {
    let mut request = admission_request();
    request["slot"] = Value::Null;
    let previous = request["resource"]["spec"].clone();
    let spec: crate::kube::deployment::contracts::deployment::AIPerfEvalSpec =
        serde_json::from_value(previous.clone()).unwrap();
    request["previousSpec"] = previous.clone();
    request["expectedSpecSha256"] = json!(spec.semantic_digest().unwrap());
    let accepted = admission(&request).unwrap();
    // Validation alone does not promote a no-slot submission to admission.
    assert_eq!(accepted["admission"]["semanticallyValid"], false);
    request["resource"]["spec"]["cancel"] = json!(true);
    admission(&request).unwrap();
    request["resource"]["spec"]["taskEnvironment"] = json!([{
        "environment": "TASK_TOKEN", "secretName": "task-token", "secretKey": "token"
    }]);
    assert_eq!(admission(&request), Err(ValidationError::Resource));
    // Even a substituted diff-base cannot replace an acknowledged allocation.
    request["previousSpec"] = request["resource"]["spec"].clone();
    assert_eq!(admission(&request), Err(ValidationError::Resource));
    request.as_object_mut().unwrap().remove("previousSpec");
    assert_eq!(admission(&request), Err(ValidationError::Resource));
    request["resource"]["spec"] = previous;
    admission(&request).unwrap();
    request["expectedSpecSha256"] = json!("bad-digest");
    assert_eq!(admission(&request), Err(ValidationError::Resource));
}

#[test]
fn explicit_null_cannot_disable_a_requested_update_check() {
    for field in ["previousSpec", "expectedSpecSha256"] {
        let mut request = admission_request();
        request[field] = Value::Null;
        assert_eq!(admission(&request), Err(ValidationError::Request));
    }
}

#[test]
fn spec_updates_accept_empty_binding_normalization_but_not_resume_or_cancel_clear() {
    let mut request = admission_request();
    request["previousSpec"] = request["resource"]["spec"].clone();
    request["resource"]["spec"]["taskEnvironment"] = json!([]);
    admission(&request).unwrap();
    request["resource"]["spec"]["resumeEpoch"] = json!(1);
    assert_eq!(admission(&request), Err(ValidationError::Resource));
    request["resource"]["spec"]["resumeEpoch"] = json!(0);
    request["previousSpec"]["cancel"] = json!(true);
    assert_eq!(admission(&request), Err(ValidationError::Resource));
}

#[test]
fn cancelled_and_resumed_semantics_are_valid_without_pod_materialization() {
    let base = admission_request();
    let identity = admission(&base).unwrap()["admission"].clone();
    for (cancel, resume_epoch) in [(true, 0), (false, 4), (true, 4)] {
        let mut request = base.clone();
        request["resource"]["spec"]["cancel"] = json!(cancel);
        request["resource"]["spec"]["resumeEpoch"] = json!(resume_epoch);
        let response = admission(&request).unwrap();
        assert_eq!(response["admission"], identity);
        assert!(response.get("materialized").is_none());
    }
    assert_eq!(identity["semanticallyValid"], true);
    assert_eq!(identity["schema"], ADMISSION_SCHEMA);
    assert!(identity.get("submittedSpecSha256").is_none());
    let receipt = receipt_request("result");
    let mut cancelled = receipt.clone();
    cancelled["resource"]["spec"]["cancel"] = json!(true);
    cancelled["resource"]["spec"]["resumeEpoch"] = json!(4);
    assert_eq!(
        validate(&receipt).unwrap()["validated"],
        validate(&cancelled).unwrap()["validated"]
    );
}

#[test]
fn invalid_submissions_have_only_submitted_identity_and_feed_strict_no_execution_receipt() {
    let mut request = admission_request();
    request["resource"]["spec"]["execution"]["controllerResources"]["cpuMillis"] = json!(0);
    let response = admission(&request).unwrap();
    let digest = &response["admission"];
    assert_eq!(digest["semanticallyValid"], false);
    assert!(digest.get("specSha256").is_none());
    assert_eq!(
        digest["submittedSpecSha256"],
        contract_digest(&request["resource"]["spec"]).unwrap()
    );
    let receipt: NoExecutionReceipt = serde_json::from_value(json!({
        "schema":NO_EXECUTION_SCHEMA,"evalUid":"fixture-eval-uid",
        "submittedSpecSha256":digest["submittedSpecSha256"],
        "inputManifestSha256":digest["inputManifestSha256"],"writerEpoch":0,"cause":"refused",
        "cleanupManifestSha256":"a".repeat(64),"noExecution":true,"unresolvedResources":0,
    }))
    .unwrap();
    receipt.validate().unwrap();
    assert_eq!(receipt.cause, AdmissionCause::Refused);
    request["resource"]["spec"]["unknownSemanticOption"] = json!(true);
    let changed = admission(&request).unwrap();
    assert_ne!(
        changed["admission"]["submittedSpecSha256"],
        digest["submittedSpecSha256"]
    );
    assert!(changed["admission"].get("specSha256").is_none());
}

#[test]
fn missing_or_mismatched_raw_input_and_slot_identities_never_mint_admission() {
    for (pointer, value) in [
        ("/resource/spec/input/inputManifestSha256", Value::Null),
        ("/resource/spec/input/inputManifestSha256", json!("invalid")),
        ("/resource/spec/runtime/slot/sha256", Value::Null),
        ("/resource/spec/runtime/slot/sha256", json!("f".repeat(64))),
        (
            "/slot/controlNamespace/uid",
            json!("replacement-slot-namespace"),
        ),
        ("/slot/schema", json!("unknown")),
    ] {
        let mut request = admission_request();
        *request.pointer_mut(pointer).unwrap() = value;
        assert!(admission(&request).is_err(), "accepted {pointer}");
    }
    let mut request = admission_request();
    request["resource"]["spec"]
        .as_object_mut()
        .unwrap()
        .remove("input");
    assert!(admission(&request).is_err());
}

#[test]
fn strict_projection_and_private_request_shapes_reject_unknown_or_unstable_fields() {
    for pointer in [
        "",
        "/resource",
        "/resource/metadata",
        "/writer",
        "/receiptObject",
    ] {
        let mut request = receipt_request("release");
        request.pointer_mut(pointer).unwrap()["unknown"] = json!("sensitive-value");
        let error = validate(&request).unwrap_err();
        assert!(!format!("{error:?} {error}").contains("sensitive-value"));
    }
    for key in ["status", "extra"] {
        let mut request = admission_request();
        request["resource"][key] = json!({});
        assert!(admission(&request).is_err());
    }
    for key in ["resourceVersion", "annotations", "deletionTimestamp"] {
        let mut request = admission_request();
        request["resource"]["metadata"][key] = json!("not-in-projection");
        assert!(admission(&request).is_err());
    }
    for (pointer, value) in [
        ("/resource/metadata/uid", json!("")),
        ("/resource/metadata/generation", json!(0)),
        ("/resource/metadata/creationTimestamp", json!("")),
        ("/resource/kind", json!("AIPerfJob")),
        ("/resource/apiVersion", json!("unknown")),
        ("/writerEpoch", json!(1)),
        ("/role", json!("custodian")),
        ("/admissionOnly", json!(false)),
    ] {
        let mut request = admission_request();
        *request.pointer_mut(pointer).unwrap() = value;
        assert!(admission(&request).is_err(), "accepted {pointer}");
    }
}

#[test]
fn strict_receipt_shape_and_result_coverage_cannot_be_laundered() {
    for (pointer, value) in [
        ("/schema", json!("unknown")),
        ("/coverage/inflight", json!(1)),
        ("/coverage/scored", json!(2)),
        ("/journalPrefixes/0/generation", json!(1)),
        ("/cleanupManifestSha256", json!("invalid")),
    ] {
        let mut request = receipt_request("result");
        mutate_receipt(&mut request, pointer, value);
        assert!(validate(&request).is_err(), "accepted {pointer}");
    }
    let mut request = receipt_request("release");
    let mut receipt: Value =
        serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
    receipt["authoredMessage"] = json!("sensitive-value");
    request["receiptJson"] = json!(serde_json::to_string(&receipt).unwrap());
    assert!(validate(&request).is_err());
}

#[test]
fn duplicate_keys_malformed_and_oversized_payloads_fail_content_free() {
    let mut request = admission_request();
    request["resource"]["spec"]["opaque"] = json!({"marker":"unique"});
    let text = serde_json::to_string(&request).unwrap();
    let duplicate = text.replace("\"marker\":\"unique\"", "\"marker\":1,\"marker\":2");
    assert_eq!(
        admission_digest_bytes(duplicate.as_bytes()),
        Err(ValidationError::Request)
    );
    for input in [b"not-json-sensitive-value".as_slice(), b"{}{}", b""] {
        for error in [
            admission_digest_bytes(input).unwrap_err(),
            validate_receipt_bytes(input).unwrap_err(),
        ] {
            assert!(!format!("{error:?} {error}").contains("sensitive-value"));
        }
    }
    let oversized = vec![b' '; MAX_BYTES + 1];
    assert_eq!(
        admission_digest_bytes(&oversized),
        Err(ValidationError::TooLarge)
    );
    assert_eq!(
        validate_receipt_bytes(&oversized),
        Err(ValidationError::TooLarge)
    );
}
