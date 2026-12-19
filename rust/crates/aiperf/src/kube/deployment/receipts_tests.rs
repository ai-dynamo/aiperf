// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native API publication binding: fixture responses never grant result/release authority.

use super::*;
use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
};

use crate::kube::deployment::contracts::{
    allocation::{AllocationSlot, SLOT_SCHEMA},
    deployment::{AIPerfEval, BOOTSTRAP_SCHEMA, EvalRole},
    receipt::{EvalCoverage, RELEASE_RECEIPT_SCHEMA, RESULT_RECEIPT_SCHEMA, ResultDisposition},
};
use aiperf_eval::model::report::generation::{
    JournalPrefix, POINTER_SCHEMA, PublicBlob, ReportPointer,
};
use bytes::Bytes;
use http::{Request, Response};
use http_body_util::{BodyExt, Full};
use kube::client::Body;
use serde_json::{Value, json};
use tower::service_fn;

fn fixture() -> (EvalBootstrap, WriterIdentity, ReceiptBinding) {
    let mut eval = AIPerfEval::decode(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    // This fixture exercises ordinary controller custody, not DinD execution.
    eval.spec.runtime.dind_image = None;
    let slot: AllocationSlot = serde_json::from_value(json!({
        "schema":SLOT_SCHEMA,"name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":eval.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease","progressName":"fixture-progress",
        "controllerImage":eval.spec.runtime.helper.image,"helper":eval.spec.runtime.helper,
        "taskCapacity":eval.spec.execution.task_capacity,"credentials":eval.spec.credentials,
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    }))
    .unwrap();
    eval.spec.runtime.slot.sha256 = slot.digest().unwrap();
    let bootstrap = EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.into(),
        role: EvalRole::Controller,
        submission_namespace: "fixture-submission".into(),
        eval: ObjectIdentity {
            name: eval.metadata.name,
            uid: "fixture-eval-uid".into(),
        },
        spec_sha256: eval.spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec: eval.spec,
        slot,
    };
    bootstrap.validate().unwrap();
    let writer = WriterIdentity {
        epoch: 1,
        pod_uid: "fixture-controller-uid".into(),
    };
    let binding = ReceiptBinding {
        eval_uid: bootstrap.eval.uid.clone(),
        spec_sha256: bootstrap.spec_sha256.clone(),
        slot_sha256: bootstrap.spec.runtime.slot.sha256.clone(),
        sealing_writer: writer.clone(),
        publishing_writer: writer.clone(),
    };
    (bootstrap, writer, binding)
}

fn result(binding: &ReceiptBinding) -> ResultReceipt {
    let receipt = ResultReceipt {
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
                sha256: "c".repeat(64),
                bytes: 19,
            },
        }],
        custody_sha256: "d".repeat(64),
        coverage: EvalCoverage {
            requested: 1,
            inflight: 0,
            terminal: 0,
            scored: 0,
            excluded: 0,
            no_terminal: 1,
        },
        disposition: ResultDisposition::Cancelled,
        cleanup_unresolved: 1,
        cleanup_manifest_sha256: "e".repeat(64),
    };
    receipt.validate().unwrap();
    receipt
}

fn release(binding: &ReceiptBinding) -> ReleaseReceipt {
    let receipt = ReleaseReceipt {
        schema: RELEASE_RECEIPT_SCHEMA.into(),
        binding: binding.clone(),
        custody_sha256: "f".repeat(64),
        release_manifest_sha256: "a".repeat(64),
        released_resources: 1,
        pending_creates: 0,
        unresolved_resources: 0,
    };
    receipt.validate().unwrap();
    receipt
}

#[derive(Clone, Copy, Debug)]
enum Mutation {
    None,
    Bytes,
    Whitespace,
    ExtraData,
    MissingUid,
    EmptyUid,
    Namespace,
    Name,
    Deleting,
    Mutable,
    IdentityLabel,
    KindLabel,
    BinaryData,
    Owner,
}

#[derive(Default)]
struct ApiState {
    stored: Option<Value>,
    requests: Vec<(String, String, Value)>,
}

fn client(conflict: bool, mutation: Mutation) -> (Client, Arc<Mutex<ApiState>>) {
    let state = Arc::new(Mutex::new(ApiState::default()));
    let served = state.clone();
    let service = service_fn(move |request: Request<Body>| {
        let state = served.clone();
        async move {
            let method = request.method().to_string();
            let path = request.uri().path().to_owned();
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body: Value = if bytes.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&bytes).unwrap()
            };
            let mut state = state.lock().unwrap();
            state
                .requests
                .push((method.clone(), path.clone(), body.clone()));
            let (code, observed) = match method.as_str() {
                "POST" => {
                    assert_eq!(path, "/api/v1/namespaces/fixture-control/configmaps");
                    let mut stored = body;
                    stored["metadata"]["uid"] = json!("receipt-object-uid");
                    match mutation {
                        Mutation::None => {}
                        Mutation::Bytes => {
                            stored["data"]["receipt.json"] = json!("different private-canary bytes")
                        }
                        Mutation::Whitespace => {
                            let original = stored["data"]["receipt.json"].as_str().unwrap();
                            stored["data"]["receipt.json"] = json!(format!("{original}\n"));
                        }
                        Mutation::ExtraData => stored["data"]["extra"] = json!("unexpected"),
                        Mutation::MissingUid => {
                            stored["metadata"].as_object_mut().unwrap().remove("uid");
                        }
                        Mutation::EmptyUid => stored["metadata"]["uid"] = json!(""),
                        Mutation::Namespace => {
                            stored["metadata"]["namespace"] = json!("other-control")
                        }
                        Mutation::Name => stored["metadata"]["name"] = json!("other-receipt"),
                        Mutation::Deleting => {
                            stored["metadata"]["deletionTimestamp"] = json!("2026-10-19T00:00:00Z")
                        }
                        Mutation::Mutable => stored["immutable"] = json!(false),
                        Mutation::IdentityLabel => {
                            stored["metadata"]["labels"][IDENTITY_LABEL] = json!("wrong-identity")
                        }
                        Mutation::KindLabel => {
                            stored["metadata"]["labels"][KIND_LABEL] = json!("other-kind")
                        }
                        Mutation::BinaryData => stored["binaryData"] = json!({"unexpected":"YQ=="}),
                        Mutation::Owner => {
                            stored["metadata"]["ownerReferences"] = json!([{"apiVersion":"v1","kind":"Pod","name":"owner","uid":"foreign-owner"}])
                        }
                    }
                    state.stored = Some(stored.clone());
                    if conflict {
                        (
                            409,
                            json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"AlreadyExists","code":409,"message":"private-conflict-canary"}),
                        )
                    } else {
                        (201, stored)
                    }
                }
                "GET" => {
                    assert!(conflict, "read after acknowledged creation");
                    let stored = state.stored.as_ref().unwrap();
                    let name = state.requests[0].2["metadata"]["name"].as_str().unwrap();
                    assert_eq!(
                        path,
                        format!("/api/v1/namespaces/fixture-control/configmaps/{name}")
                    );
                    (200, stored.clone())
                }
                _ => panic!("receipt publication attempted mutation {method} {path}"),
            };
            Ok::<_, Infallible>(
                Response::builder()
                    .status(code)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(
                        serde_json::to_vec(&observed).unwrap(),
                    )))
                    .unwrap(),
            )
        }
    });
    (Client::new(service, "unused-default"), state)
}

async fn publish_fixture(
    publisher: &ReceiptPublisher,
    kind: &str,
    binding: &ReceiptBinding,
) -> Result<ObjectIdentity, ReceiptError> {
    // Public durable wrappers are exercised by the prepared-suite terminal
    // fixture. Here the private shared boundary is tested with valid typed DTOs.
    match kind {
        "result" => publisher.publish(kind, binding, &result(binding)).await,
        "release" => publisher.publish(kind, binding, &release(binding)).await,
        _ => panic!("unexpected test case"),
    }
}

#[tokio::test]
async fn acknowledged_creation_and_conflict_read_require_exact_immutable_receipt_bytes() {
    for conflict in [false, true] {
        for kind in ["result", "release"] {
            let (bootstrap, writer, binding) = fixture();
            let (client, state) = client(conflict, Mutation::None);
            let publisher = ReceiptPublisher::new(client, bootstrap.clone(), writer).unwrap();
            let observed = publish_fixture(&publisher, kind, &binding).await.unwrap();
            assert_eq!(observed.uid, "receipt-object-uid");
            assert_eq!(observed.name, receipt_name(kind, &binding).unwrap());
            let state = state.lock().unwrap();
            assert_eq!(state.requests.len(), if conflict { 2 } else { 1 });
            assert_eq!(state.requests[0].0, "POST");
            if conflict {
                assert_eq!(state.requests[1].0, "GET");
            }
            let body = &state.requests[0].2;
            assert_eq!(body["immutable"], true);
            assert_eq!(
                body["metadata"]["namespace"],
                bootstrap.slot.control_namespace.name
            );
            assert_eq!(
                body["metadata"]["labels"][IDENTITY_LABEL],
                contract_digest(&bootstrap.eval.uid).unwrap()[..32]
            );
            assert_eq!(body["metadata"]["labels"][KIND_LABEL], kind);
            assert_eq!(body["data"].as_object().unwrap().len(), 1);
            let encoded = body["data"]["receipt.json"].as_str().unwrap();
            if kind == "result" {
                assert_eq!(decode_result(encoded.as_bytes()).unwrap(), result(&binding));
                assert!(decode_release(encoded.as_bytes()).is_err());
            } else {
                assert_eq!(
                    decode_release(encoded.as_bytes()).unwrap(),
                    release(&binding)
                );
                assert!(decode_result(encoded.as_bytes()).is_err());
            }
        }
    }
}

#[tokio::test]
async fn malformed_acknowledgements_and_conflict_objects_never_confirm_publication() {
    for conflict in [false, true] {
        for kind in ["result", "release"] {
            for mutation in [
                Mutation::Bytes,
                Mutation::Whitespace,
                Mutation::ExtraData,
                Mutation::MissingUid,
                Mutation::EmptyUid,
                Mutation::Namespace,
                Mutation::Name,
                Mutation::Deleting,
                Mutation::Mutable,
                Mutation::IdentityLabel,
                Mutation::KindLabel,
                Mutation::BinaryData,
                Mutation::Owner,
            ] {
                let (bootstrap, writer, binding) = fixture();
                let (client, state) = client(conflict, mutation);
                let publisher = ReceiptPublisher::new(client, bootstrap, writer).unwrap();
                let error = publish_fixture(&publisher, kind, &binding)
                    .await
                    .unwrap_err();
                assert!(
                    matches!(error, ReceiptError::Binding),
                    "{conflict} {kind} {mutation:?}: {error:?}"
                );
                assert!(!format!("{error:?} {error}").contains("canary"));
                assert_eq!(
                    state.lock().unwrap().requests.len(),
                    if conflict { 2 } else { 1 }
                );
            }
        }
    }
}

#[tokio::test]
async fn binding_refusals_precede_api_effects_and_result_release_names_are_distinct() {
    let (bootstrap, writer, binding) = fixture();
    assert_ne!(
        receipt_name("result", &binding).unwrap(),
        receipt_name("release", &binding).unwrap()
    );
    assert!(receipt_name("pause", &binding).is_err());
    for field in ["evalUid", "specSha256", "slotSha256", "publishingWriter"] {
        let mut value = serde_json::to_value(&binding).unwrap();
        value[field] = if field == "publishingWriter" {
            json!({"epoch":2,"podUid":"other-writer"})
        } else if field == "evalUid" {
            json!("other-eval-uid")
        } else {
            json!("f".repeat(64))
        };
        let foreign: ReceiptBinding = serde_json::from_value(value).unwrap();
        if field == "publishingWriter" {
            // A foreign writer fails binding validation before a receipt can be constructed.
            assert!(foreign.validate().is_err());
            continue;
        }
        foreign.validate().unwrap();
        let (client, state) = client(false, Mutation::None);
        let publisher = ReceiptPublisher::new(client, bootstrap.clone(), writer.clone()).unwrap();
        assert!(matches!(
            publish_fixture(&publisher, "result", &foreign).await,
            Err(ReceiptError::Binding)
        ));
        assert!(state.lock().unwrap().requests.is_empty());
    }
    let (client, state) = client(false, Mutation::None);
    let mut wrong_epoch = writer;
    wrong_epoch.epoch += 1;
    assert!(matches!(
        ReceiptPublisher::new(client, bootstrap, wrong_epoch),
        Err(ReceiptError::Binding)
    ));
    assert!(state.lock().unwrap().requests.is_empty());
}
