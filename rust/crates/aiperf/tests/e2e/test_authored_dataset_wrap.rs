// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored-file reuse policy through the native CLI, HTTP and raw artifacts.

use std::collections::BTreeSet;

use crate::common::*;
use serde_json::{Value, json};

fn mock_request_arrivals(harness: &AIPerfHarness) -> u64 {
    harness
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_BY_MODEL
        .with_label_values(&[DEFAULT_MODEL, "/v1/chat/completions"])
        .get()
}

#[tokio::test]
async fn authored_formats_reuse_with_explicit_true_and_refuse_false_before_http() {
    for format in ["single_turn", "multi_turn", "random_pool"] {
        let harness = AIPerfHarness::new().await;
        let path = harness.artifact_path().join(format!("{format}.jsonl"));
        let row = if format == "multi_turn" {
            json!({"turns":[{"text":"wrap-policy prompt","output_length":1}]})
        } else if format == "single_turn" {
            json!({"text":"wrap-policy prompt","output_length":1})
        } else {
            json!({"text":"wrap-policy prompt"})
        };
        std::fs::write(&path, format!("{row}\n")).unwrap();
        let flags = format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type {format} \
             --num-dataset-entries 1 --request-count 3 --concurrency 1 \
             --workers-max 1 --random-seed 42 --tokenizer builtin \
             --osl 1 --export-level raw --ui simple",
            harness.mock.url,
            path.display()
        );
        let mut baseline_payloads: Option<Vec<Value>> = None;
        for (wrap_flag, directory) in [("", "omitted"), ("--allow-dataset-wrap", "enabled")] {
            let before = mock_request_arrivals(&harness);
            let result = harness.run_in(&format!("{flags} {wrap_flag}"), directory);
            assert!(result.success(), "{format}, {directory}: {}", result.stderr);
            assert_eq!(mock_request_arrivals(&harness) - before, 3);
            assert_eq!(result.artifacts.request_count(), 3.0);
            let records = result.artifacts.raw_records();
            assert_eq!(records.len(), 3);
            let ids: BTreeSet<_> = records
                .iter()
                .map(|record| record["metadata"]["conversation_id"].as_str().unwrap())
                .collect();
            assert_eq!(
                ids.len(),
                1,
                "{format}: the single conversation must be reused"
            );
            let payloads: Vec<_> = records
                .iter()
                .map(|record| record["payload"].clone())
                .collect();
            assert!(
                payloads
                    .iter()
                    .all(|payload| payload.to_string().contains("wrap-policy prompt"))
            );
            if let Some(expected) = &baseline_payloads {
                assert_eq!(
                    &payloads, expected,
                    "{format}: explicit true changes no request body"
                );
            } else {
                baseline_payloads = Some(payloads);
            }
        }
        let before = mock_request_arrivals(&harness);
        let refused = harness.run_in(&format!("{flags} --no-allow-dataset-wrap"), "disabled");
        assert!(!refused.success(), "{format}: disabling reuse must fail");
        let diagnostic = format!("stdout:\n{}\nstderr:\n{}", refused.stdout, refused.stderr);
        assert!(
            diagnostic.contains("--no-allow-dataset-wrap")
                && diagnostic.contains(format)
                && diagnostic.contains("may be reused"),
            "{diagnostic}"
        );
        assert_eq!(
            mock_request_arrivals(&harness),
            before,
            "{format}: refusal sent an inference request"
        );
        assert!(
            refused
                .artifacts
                .find_file("**/profile_export_raw.jsonl")
                .is_none()
        );
    }
}
