// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay the pinned-oracle config-validation error golden through
//! the native binary.
//!
//! `fixtures/config_validate_oracle.json` is captured by a parity tool
//! driving the oracle's
//! `run_validate` at `ai-dynamo/aiperf@62510dc2b` over a battery of Config-v2
//! files (valid control, missing file, YAML syntax, non-mapping top level,
//! unknown field, type error, two-error aggregation). The native `config
//! validate` must agree on accept/refuse per case and name the violated
//! field; the two-error case pins the recorded divergence — the
//! oracle aggregates every field error, native reports the first in rule
//! order.

use crate::common;

use common::*;

use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/config_validate_oracle.json");
// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

fn fixture() -> Value {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    fixture
}

fn validate(path: &std::path::Path) -> std::process::Output {
    std::process::Command::new(exec_binary())
        .arg("config")
        .arg("validate")
        .arg(path)
        .output()
        .expect("spawn aiperf config validate")
}

#[test]
fn config_validate_errors_match_oracle_outcomes() {
    let fixture = fixture();
    let dir = tempfile::tempdir().expect("fixture dir");
    let mut seen = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        seen.push(id);
        let path = dir.path().join(format!("{id}.yaml"));
        if let Some(content) = case["content"].as_str() {
            std::fs::write(&path, content).expect("write config");
        }
        let output = validate(&path);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let all = format!("{stdout}\n{stderr}");

        // Exit codes agree with the oracle per case.
        let oracle_exit = case["exit_code"].as_i64().unwrap();
        assert_eq!(
            output.status.code(),
            Some(oracle_exit as i32),
            "{id}: exit code (native {:?} vs oracle {oracle_exit})\n{all}",
            output.status.code()
        );

        // Per-class content expectations (message phrasing is engine-local;
        // the violated field/invariant must be named).
        match id {
            "valid-minimal" => {
                assert!(all.to_lowercase().contains("valid"), "{id}: {all}");
            }
            "missing-file" => {
                // The message names the missing path (the golden's path was
                // the oracle-side tempdir).
                assert!(all.contains("missing-file.yaml"), "{id}: {all}");
            }
            "invalid-yaml" => {
                assert!(
                    all.to_lowercase().contains("yaml") || all.to_lowercase().contains("parse"),
                    "{id}: {all}"
                );
            }
            "non-mapping-top-level" => {
                assert!(all.to_lowercase().contains("mapping"), "{id}: {all}");
            }
            "unknown-top-level-field" => {
                assert!(all.contains("bogus_field"), "{id}: {all}");
            }
            "bad-type-concurrency" => {
                assert!(all.contains("concurrency"), "{id}: {all}");
            }
            "multi-error" => {
                // The oracle aggregates every field error; native
                // reports the first in rule order. The oracle's message names
                // both violated fields; the native message must not.
                let oracle_stderr = case["stderr"].as_str().unwrap();
                assert!(
                    oracle_stderr.contains("requests") && oracle_stderr.contains("concurrency"),
                    "{id}: oracle must aggregate both fields: {oracle_stderr}"
                );
                let native_names = ["requests", "concurrency"]
                    .iter()
                    .filter(|field| all.contains(*field))
                    .count();
                assert_eq!(
                    native_names, 1,
                    "{id}: native reports exactly one violated field: {all}"
                );
            }
            other => panic!("unexpected case {other}"),
        }
    }
    // Exact case membership: the battery is precisely these cases.
    let expected = [
        "valid-minimal",
        "missing-file",
        "invalid-yaml",
        "non-mapping-top-level",
        "unknown-top-level-field",
        "bad-type-concurrency",
        "multi-error",
    ];
    assert_eq!(seen, expected, "battery case membership");
}
