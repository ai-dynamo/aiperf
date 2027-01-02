// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf graph validate` contract for an authored `conditional_graph` node's
//! `max_tokens`, pinned on the spawned binary's exit code and console bytes.
//!
//! An llm node's `max_tokens` is bounded like a `dag_jsonl` turn's: zero and a
//! value past `u32::MAX` are refused by name at conversion, so the command
//! exits 1 rather than reporting the document as valid. A replay
//! node dispatches nothing, so `max_tokens` on one is refused instead of
//! silently dropped. The ceiling itself is still accepted, so the refusal is
//! narrow.

use std::process::{Command, Output};

/// A conditional graph the `conditional_graph` end-to-end suite runs cleanly.
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/conditional_shopping.yaml"
);

/// The `summarize` llm node's `output` line, an anchor for an llm field.
const LLM_ANCHOR: &str = "      output: summary\n";

/// The `tool_exec` replay node's outputs line, an anchor for a replay field.
const REPLAY_ANCHOR: &str = "      outputs: [raw_results, brand_cands]\n";

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

/// Validate the fixture with `field` appended after `anchor`.
fn validate_with(anchor: &str, field: &str) -> Output {
    let source = std::fs::read_to_string(FIXTURE).expect("read the conditional fixture");
    assert_eq!(
        source.matches(anchor).count(),
        1,
        "the anchor {anchor:?} names exactly one node line"
    );
    let document = source.replace(anchor, &format!("{anchor}      {field}\n"));
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("graph.yaml");
    std::fs::write(&path, document).unwrap();
    Command::new(binary())
        .args(["graph", "validate"])
        .arg(&path)
        .args(["--graph-format", "conditional_graph"])
        .output()
        .expect("spawn aiperf graph validate")
}

fn assert_refused(output: &Output, reason: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a refused document is a runtime failure, exit 1: {output:?}"
    );
    assert!(
        stderr.contains(reason),
        "the console reason names the node and the field ({reason:?}): {stderr}"
    );
}

#[test]
fn graph_validate_refuses_a_zero_llm_max_tokens_by_node() {
    let output = validate_with(LLM_ANCHOR, "max_tokens: 0");
    assert_refused(
        &output,
        r#"llm node "summarize" max_tokens must be positive"#,
    );
}

#[test]
fn graph_validate_refuses_an_llm_max_tokens_past_the_ceiling_by_node() {
    let output = validate_with(LLM_ANCHOR, "max_tokens: 4294967296");
    assert_refused(
        &output,
        r#"llm node "summarize" max_tokens (4294967296) exceeds the maximum of 4294967295"#,
    );
}

#[test]
fn graph_validate_refuses_max_tokens_on_a_replay_node() {
    let output = validate_with(REPLAY_ANCHOR, "max_tokens: 16");
    assert_refused(
        &output,
        r#"replay node "tool_exec" cannot set `max_tokens`"#,
    );
}

#[test]
fn graph_validate_accepts_an_llm_max_tokens_at_the_ceiling() {
    let output = validate_with(LLM_ANCHOR, "max_tokens: 4294967295");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the ceiling itself converts and validates: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
