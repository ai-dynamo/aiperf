// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `generated_agent` acceptance that needs a service this repository does
//! not start: one run of the documented journey against a real
//! OpenAI-compatible frontend with chat-template validation.
//!
//! The mock server proves the wire shape — one message per planned segment,
//! roles fixed by the segment, consecutive `user` messages never merged. What
//! it cannot prove is that a frontend which renders the model's chat template
//! accepts that shape, because the mock server renders nothing. This suite
//! supplies that half and is therefore ignored by default: it needs a real
//! frontend, which the repository neither ships nor launches.
//!
//! Run it against any OpenAI-compatible server:
//!
//! ```text
//! AIPERF_GENERATED_AGENT_FRONTEND_URL=http://127.0.0.1:8000 \
//! AIPERF_GENERATED_AGENT_FRONTEND_MODEL=Qwen/Qwen3-0.6B \
//!   cargo test -p aiperf --test e2e -- --ignored \
//!     a_real_frontend_accepts_the_planned_messages
//! ```
//!
//! The claim is deliberately narrow: every planned request is accepted. The
//! run's exit status is not that verdict on its own — a `generated_agent` run
//! continues past a failed request and still exits 0 — so the suite reads the
//! per-request records: no row may carry an error, and the accepted rows must
//! cover the whole plan. A frontend that rejected a `user` message for having
//! no matching `tool_calls` id, or that refused the role sequence outright,
//! leaves an error row. It does not claim anything about the frontend's
//! tokenization or its prompt cache.

use std::process::Command;

use crate::common::{ArtifactReader, exec_binary};

/// One tree, two turns, no think time: the smallest plan that still carries
/// the shape under test, since every tree opens with the three consecutive
/// `user` segments (repository, environment, first user message) and follows
/// each assistant segment with a `user` tool result.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 1
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| {
        panic!(
            "{name} is required: point it at a running OpenAI-compatible frontend \
             with chat-template validation"
        )
    })
}

#[test]
#[ignore = "needs a real OpenAI-compatible frontend; see the module docs for the two env vars"]
fn a_real_frontend_accepts_the_planned_messages() {
    let url = required_env("AIPERF_GENERATED_AGENT_FRONTEND_URL");
    let model = required_env("AIPERF_GENERATED_AGENT_FRONTEND_MODEL");

    let temporary = tempfile::tempdir().unwrap();
    let profile = temporary.path().join("streams.toml");
    let artifacts = temporary.path().join("artifacts");
    std::fs::write(&profile, PROFILE).unwrap();

    let output = Command::new(exec_binary())
        .args([
            "profile",
            "--model",
            &model,
            "--url",
            &url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--input-file",
            profile.to_str().expect("profile path is UTF-8"),
            "--custom-dataset-type",
            "generated_agent",
            "--tokenizer",
            "builtin",
            "--artifact-dir",
            artifacts.to_str().expect("artifact path is UTF-8"),
            "--ui",
            "none",
        ])
        .output()
        .unwrap_or_else(|error| panic!("run the generated_agent journey against {url}: {error}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "the frontend at {url} refused the planned messages ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status,
    );

    let reader = ArtifactReader { dir: artifacts };
    let summary = reader.read_json_file("**/generated_agent_plan_summary.json");
    let planned = summary["expected_totals"]["requests"]
        .as_f64()
        .unwrap_or_else(|| panic!("the plan summary carries the request total: {summary}"));
    assert!(planned >= 2.0, "the plan has requests to send: {summary}");

    // Every planned request reached the frontend and was accepted. The exit
    // status above does not say so: a failed request does not fail a
    // `generated_agent` run, so an HTTP 400 still leaves exit 0 and one row
    // per planned request. Each row is therefore judged on its own — none may
    // carry an error — and the accepted rows must cover the whole plan, which
    // is what makes the verdict attributable to the whole plan rather than to
    // a truncated one.
    let records = reader.jsonl();
    let planned_rows: Vec<_> = records
        .iter()
        .filter(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .is_some_and(|correlation| correlation.contains("generated-agent-tree-"))
        })
        .collect();
    let rejected: Vec<_> = planned_rows
        .iter()
        .filter(|record| record.get("error").is_some_and(|error| !error.is_null()))
        .collect();
    assert!(
        rejected.is_empty(),
        "{} of {} planned requests were rejected by {url}: {rejected:#?}",
        rejected.len(),
        planned_rows.len(),
    );
    let accepted = planned_rows.len() - rejected.len();
    assert_eq!(
        accepted as f64, planned,
        "every planned request was accepted by {url}"
    );
}
