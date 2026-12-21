// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end coverage that an unrecognized `dry_run` transport
//! option fails the real `aiperf` binary before execution instead of
//! silently landing in the unread options bag.

use crate::common;
use common::run_config;

#[test]
fn dry_run_transport_rejects_unknown_key() {
    let run = run_config(
        r#"schemaVersion: "2.0"
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {name: cl100k_base}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
    bogus_field: true
  endpoint:
    type: chat
    url: http://127.0.0.1:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {isl: 20, osl: 4}
  phases:
    type: concurrency
    requests: 1
    concurrency: 1
  artifacts:
    dir: $ARTIFACT_DIR
"#,
    );
    assert!(
        !run.success(),
        "an unknown dry_run transport field must fail the run before execution"
    );
    let stderr = String::from_utf8_lossy(&run.output.stderr);
    assert!(
        stderr.contains("bogus_field"),
        "expected the unknown field name in the error, got: {stderr}"
    );
}
