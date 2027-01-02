// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Installed native eval role admission occurs before Python, kubeconfig or public parsing.

#![cfg(target_os = "linux")]

use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

use crate::kube::deployment::contracts::{
    contract_digest,
    deployment::AIPerfEval,
    receipt::{
        EvalCoverage, RELEASE_RECEIPT_SCHEMA, RESULT_RECEIPT_SCHEMA, ReceiptBinding,
        ReleaseReceipt, ResultDisposition, ResultReceipt, WriterIdentity,
    },
};
use aiperf_eval::model::report::generation::{
    JournalPrefix, POINTER_SCHEMA, PublicBlob, ReportPointer,
};
use serde_json::{Value, json};

fn invoke(arguments: &[&str]) -> Output {
    let root = tempfile::tempdir().unwrap();
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(arguments)
    .env("HOME", root.path())
    .env("PATH", root.path())
    .env("AIPERF_LOG", "trace")
    .env_remove("KUBECONFIG")
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .output()
    .unwrap()
}

fn receipt_request(kind: &str, publisher: WriterIdentity) -> Value {
    let mut resource: Value = serde_json::from_slice(include_bytes!(
        "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    resource["metadata"]["uid"] = json!("fixture-eval-uid");
    resource["metadata"]["generation"] = json!(1);
    resource["metadata"]["creationTimestamp"] = json!("2026-10-19T00:00:00Z");
    let decoded = AIPerfEval::decode(&serde_json::to_vec(&resource).unwrap()).unwrap();
    let binding = ReceiptBinding {
        eval_uid: "fixture-eval-uid".into(),
        spec_sha256: decoded.spec.semantic_digest().unwrap(),
        slot_sha256: decoded.spec.runtime.slot.sha256,
        sealing_writer: WriterIdentity {
            epoch: 1,
            pod_uid: "original-controller-uid".into(),
        },
        publishing_writer: publisher,
    };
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
        })
        .unwrap(),
        "release" => serde_json::to_value(ReleaseReceipt {
            schema: RELEASE_RECEIPT_SCHEMA.into(),
            binding: binding.clone(),
            custody_sha256: "d".repeat(64),
            release_manifest_sha256: "e".repeat(64),
            released_resources: 1,
            pending_creates: 0,
            unresolved_resources: 0,
        })
        .unwrap(),
        _ => unreachable!(),
    };
    let identity = contract_digest(&(&binding.eval_uid, &binding.publishing_writer)).unwrap();
    json!({
        "resource":resource, "slotSha256":binding.slot_sha256, "specSha256":binding.spec_sha256,
        "writer":binding.sealing_writer, "expectedKind":kind,
        "receiptObject":{"name":format!("ae-{}-{kind}", &identity[..32]), "namespace":"fixture-control", "uid":"receipt-uid"},
        "receiptJson":serde_json::to_string(&receipt).unwrap(),
    })
}

fn invoke_receipt_validator(request: &Value) -> Output {
    let root = tempfile::tempdir().unwrap();
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--kube-validate-eval-receipt")
    .env("HOME", root.path())
    .env("PATH", root.path())
    .env_remove("KUBECONFIG")
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(request).unwrap())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn registered_receipt_role_rejects_cross_writer_publication_and_stale_epochs() {
    for kind in ["result", "release"] {
        let original = WriterIdentity {
            epoch: 1,
            pod_uid: "original-controller-uid".into(),
        };
        let accepted = receipt_request(kind, original.clone());
        let output = invoke_receipt_validator(&accepted);
        assert_eq!(output.status.code(), Some(0), "{kind}: {output:?}");
        let response: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(response["validated"]["kind"], kind);

        for (epoch, pod_uid) in [
            (2, original.pod_uid.as_str()),
            (1, "private-writer-canary"),
            (2, "private-writer-canary"),
        ] {
            let request = receipt_request(
                kind,
                WriterIdentity {
                    epoch,
                    pod_uid: pod_uid.into(),
                },
            );
            let output = invoke_receipt_validator(&request);
            assert_eq!(output.status.code(), Some(2), "{kind}: {output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            assert_eq!(
                String::from_utf8(output.stderr).unwrap(),
                "native eval validation rejected the request\n"
            );
        }
        let mut stale = accepted;
        stale["writer"]["epoch"] = json!(2);
        let output = invoke_receipt_validator(&stale);
        assert_eq!(output.status.code(), Some(2), "{kind}: {output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
    }
}

#[test]
fn receipt_role_rejects_self_consistent_same_epoch_writer_substitution() {
    for kind in ["result", "release"] {
        let mut request = receipt_request(
            kind,
            WriterIdentity {
                epoch: 1,
                pod_uid: "original-controller-uid".into(),
            },
        );
        let mut receipt: Value =
            serde_json::from_str(request["receiptJson"].as_str().unwrap()).unwrap();
        for key in ["sealingWriter", "publishingWriter"] {
            receipt["binding"][key]["podUid"] = json!("replacement-writer-uid");
        }
        let binding: ReceiptBinding = serde_json::from_value(receipt["binding"].clone()).unwrap();
        binding.validate().unwrap();
        let identity = contract_digest(&(&binding.eval_uid, &binding.publishing_writer)).unwrap();
        request["receiptObject"]["name"] = json!(format!("ae-{}-{kind}", &identity[..32]));
        request["receiptJson"] = json!(serde_json::to_string(&receipt).unwrap());
        let output = invoke_receipt_validator(&request);
        assert_eq!(output.status.code(), Some(2), "{kind}: {output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            "native eval validation rejected the request\n"
        );
    }
}

#[test]
fn malformed_engine_transport_is_private_bounded_and_does_not_adopt_stdio() {
    let digest = "a".repeat(64);
    for arguments in [
        vec!["--kube-eval-engine"],
        vec!["--kube-eval-engine", "2", &digest],
        vec!["--kube-eval-engine", "private-fd-canary", &digest],
        vec!["--kube-eval-engine", "999999", &digest],
        vec!["--kube-eval-engine", "3", "private-hash-canary"],
        vec!["--kube-eval-engine", "3", &digest, "extra"],
    ] {
        let output = invoke(&arguments);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(output.stderr.len() < 1024, "{output:?}");
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains("native eval engine"), "{error}");
        assert!(!error.contains("canary"), "{error}");
        assert!(!error.contains("unexpected argument"), "{error}");
        assert!(!error.contains("kubeconfig"), "{error}");
    }
}

#[test]
fn controller_refuses_non_pid1_before_configuration_or_execution() {
    let output = invoke(&["--kube-eval-controller"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(
        error.contains("native eval role process topology is invalid"),
        "{error}"
    );
    assert!(!error.contains("kubeconfig"), "{error}");
    assert!(!error.contains("Python"), "{error}");
}
