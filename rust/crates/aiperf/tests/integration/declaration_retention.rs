// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External-rlib declaration-retention coverage for the engine composition root.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

use crate::common;

fn retention_fixture_validation_request() -> Value {
    common::direct_request(json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": "retention-fixture-validation",
            "artifact_dir": "/tmp/aiperf-retention-fixture-never-created",
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
                "endpoint": {
                    "type": "retention_fixture",
                    "urls": ["http://127.0.0.1:9"],
                    "streaming": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                "phases": [{
                    "name": "profiling",
                    "type": "concurrency",
                    "exclude_from_results": false,
                    "concurrency": 1,
                    "requests": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    }))
}

fn validate_retention_fixture() -> Output {
    let request = retention_fixture_validation_request();
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--validate-v2")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("start native protocol validator");
    child
        .stdin
        .take()
        .expect("validator accepts request input")
        .write_all(
            serde_json::to_string(&request)
                .expect("encode request")
                .as_bytes(),
        )
        .expect("write validation request");
    child.wait_with_output().expect("collect validation result")
}

fn validation_response(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).expect("validator emits one JSON response")
}

#[cfg(not(feature = "declaration-retention-fixture"))]
#[test]
fn retention_fixture_endpoint_is_not_enabled_by_default() {
    let catalog = aiperf::execute_mode::capabilities_catalog().expect("stock capabilities catalog");

    assert!(!catalog.endpoint.contains_key("retention_fixture"));
}

#[cfg(not(feature = "declaration-retention-fixture"))]
#[test]
fn retention_fixture_endpoint_is_rejected_without_selection() {
    let output = validate_retention_fixture();
    let response = validation_response(&output);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], false);
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .is_some_and(|message| message.contains("retention_fixture"))
    );
}

#[cfg(feature = "declaration-retention-fixture")]
#[test]
fn retention_fixture_endpoint_is_selected_exactly_once() {
    let catalog = aiperf::execute_mode::capabilities_catalog()
        .expect("fixture-selected capabilities catalog");

    assert!(catalog.endpoint.contains_key("retention_fixture"));
    assert_eq!(
        catalog
            .endpoint
            .keys()
            .filter(|id| id.as_str() == "retention_fixture")
            .count(),
        1
    );
}

#[cfg(feature = "declaration-retention-fixture")]
#[test]
fn retention_fixture_endpoint_is_accepted_when_selected() {
    let output = validate_retention_fixture();

    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let response = validation_response(&output);
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], true);
    assert_eq!(response["completeness"], "static");
}
