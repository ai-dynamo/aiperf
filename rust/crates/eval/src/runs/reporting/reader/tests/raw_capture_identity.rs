// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
// Durable score-identity pin.
#[test]
fn raw_reconciliation_is_invisible_to_child_fault() {
    use aiperf_core::model::agent::stop::ProviderFailureClass;
    let labels = [
        Value::Null,
        serde_json::json!({"plane": "client", "raw_bytes": "absent",
                "raw": {"path": "raw.jsonl", "digest": "sha256:00", "rows": 3, "status": "complete"}}),
        serde_json::json!({"plane": "client", "raw_bytes": "absent",
                "raw": {"path": "raw.jsonl", "rows": 0, "status": "partial",
                    "partial_reasons": ["write_failed"]}}),
        serde_json::json!({"plane": "client", "raw_bytes": "absent",
                "raw": {"path": "raw.jsonl", "digest": "sha256:00", "rows": 2, "rows_skipped": 1,
                    "status": "partial", "partial_reasons": ["payload_missing", "directory_sync_failed"]}}),
        serde_json::json!({"plane": "client", "raw_bytes": "absent",
                "in_container_model_calls": "not_observed",
                "raw": {"path": "raw.jsonl", "digest": "sha256:00", "rows": 1,
                    "status": "partial", "partial_reasons": ["exchange_incomplete"]},
                "reconciliation": {"status": "matched", "model_calls": 1, "records": 1,
                    "raw_rows": 1, "rows_skipped": 0, "request_only_rows": 1, "completed_calls": 0}}),
        serde_json::json!({"plane": "client", "raw_bytes": "absent",
                "in_container_model_calls": "impossible",
                "raw": {"path": "raw.jsonl", "rows": 0,
                    "status": "partial", "partial_reasons": ["reconciliation_mismatch"]},
                "reconciliation": {"status": "mismatched", "model_calls": 2, "records": 1,
                    "raw_rows": 0, "rows_skipped": 0, "request_only_rows": 0, "completed_calls": 1,
                    "reasons": ["model_call_count", "raw_count", "usage"]}}),
    ];
    let key = crate::model::wire::trial::identity::TrialKey {
        repetition: crate::model::wire::trial::identity::RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "org__repo-1".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    for child_fault in [
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable,
        }),
        None,
    ] {
        let mut outcomes = Vec::new();
        for label in &labels {
            let document = crate::runs::scheduler::trial_worker::TrialDocument {
                verification_authority: None,
                schema: crate::model::core::TRIAL_SCHEMA.to_owned(),
                key: key.clone(),
                image_id: None,
                image_emulation: None,
                effective_workdir: None,
                selected_verifier_image_id: None,
                verifier_image_id: None,
                artifacts: None,
                base_commit: None,
                base_tree: None,
                agent: Some(
                    crate::model::wire::trial::record::agent::AgentOutcomeDocument {
                        stop: AgentStopReason::Submitted,
                        counters: AgentCounters::default(),
                        ledger: Default::default(),
                        trajectory: None,
                        submit_call: None,
                        child_fault,
                    },
                ),
                external_agent: None,
                provider_setup: None,
                patch: None,
                client_capture: (!label.is_null())
                    .then(|| serde_json::from_value(label.clone()).expect("label decodes")),
                token_source: None,
                clock: None,
            };
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("trial.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            std::fs::write(
                dir.path().join("raw.jsonl"),
                b"CANARY: not JSON and never report input",
            )
            .unwrap();
            let wire = read_trial_json(dir.path(), false).unwrap().expect("reads");
            outcomes.push(format!(
                "{:?}",
                classify_derived(
                    wire.stop,
                    wire.child_fault,
                    wire.verification.as_ref(),
                    false,
                    wire.completion_disposition,
                )
            ));
        }
        assert!(
            outcomes.windows(2).all(|pair| pair[0] == pair[1]),
            "{child_fault:?}: {outcomes:?}"
        );
    }
}
