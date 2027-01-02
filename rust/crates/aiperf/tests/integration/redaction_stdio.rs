// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 credential-redaction process coverage.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use aiperf_core::model::exchange::redact::REDACTED_VALUE;
use serde_json::{Value, json};

use crate::common;

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn one_line(output: &Output) -> Value {
    let lines = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(
        lines.len(),
        1,
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(lines[0]).unwrap()
}

fn run(input: &Value, mode: &str) -> Output {
    let input = common::direct_request(input.clone());
    let mut child = Command::new(binary())
        .arg(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(serde_json::to_string(&input).unwrap().as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn protocol_diagnostics_redact_secret_assignments_and_url_userinfo() {
    for mode in ["--execute-v2", "--validate-v2"] {
        for (authored_field, secrets, should_have_marker) in [
            (
                "api_key=FAKE-CANARY-SECRET",
                &["FAKE-CANARY-SECRET"][..],
                true,
            ),
            (
                "https://fake-user:FAKE-CANARY-PASSWORD@host.test/private",
                &["fake-user", "FAKE-CANARY-PASSWORD"][..],
                true,
            ),
            ("bogus", &[][..], false),
        ] {
            let output = run(
                &json!({
                    "protocol_version": 2,
                    "operation": "execute",
                    "run": {
                        "benchmark_id": "redaction",
                        "artifact_dir": "/tmp/aiperf-redaction-never-created",
                        authored_field: true,
                        "cfg": {
                            "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
                            "endpoint": {
                                "type": "chat",
                                "urls": ["http://127.0.0.1:9"],
                                "streaming": true
                            },
                            "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                            "phases": [{
                                "name": "profiling",
                                "type": "concurrency",
                                "exclude_from_results": false,
                                "concurrency": 1
                            }],
                            "transport": {"type": "http"},
                            "runtime": {"workers": 1}
                        }
                    }
                }),
                mode,
            );
            assert_eq!(output.status.code(), Some(2));
            let stdout = String::from_utf8(output.stdout.clone()).unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            for &secret in secrets {
                assert!(
                    !stdout.contains(secret) && !stderr.contains(secret),
                    "credential leaked: stdout={stdout} stderr={stderr}"
                );
            }
            let response = one_line(&output);
            assert_eq!(response["success"], false);
            if mode == "--execute-v2" {
                assert_eq!(response["event"], "run_terminal");
                assert_eq!(response["stage"], "protocol");
            } else {
                assert_eq!(response["event"], "run_validation");
            }
            let message = response["errors"][0]["message"].as_str().unwrap();
            assert!(
                message.contains("`run.*`"),
                "protocol diagnostic lost the value-free field path: {message}"
            );
            assert_eq!(
                message.contains(REDACTED_VALUE),
                should_have_marker,
                "unexpected redaction marker state for {authored_field}: {message}"
            );
        }
    }
}
