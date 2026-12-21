// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf graph validate` contract for what an authored `conditional_graph`
//! trace may reference, pinned on the spawned binary's exit code and console
//! bytes through the production decode and conversion path.
//!
//! A trace's `selected_branches` and `branch_distributions` keys must name a
//! conditional edge source, its `replay_outputs` keys must name a replay node,
//! and a branch-weight map's keys must be declared branches. Each is refused by
//! name at conversion, so the command exits 1 rather than validating a typo.
//! A partial weight map (a subset of the declared branches) and a pin for only
//! some conditional sources stay valid, so the refusals are narrow.

use std::process::{Command, Output};

/// A conditional graph the `conditional_graph` end-to-end suite runs cleanly.
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/conditional_shopping.yaml"
);

/// The `t-non-shopping` trace's branch pins in the fixture, the one line this
/// suite rewrites.
const PINS: &str = "    selected_branches: {route: non_shopping, safety: safe}\n";

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

/// Validate the fixture with the `t-non-shopping` pins replaced by `lines`.
fn validate_with_pins(lines: &str) -> Output {
    let source = std::fs::read_to_string(FIXTURE).expect("read the conditional fixture");
    assert_eq!(
        source.matches(PINS).count(),
        1,
        "the pin line names exactly one trace"
    );
    let document = source.replace(PINS, lines);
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
        "the console reason names the trace and the key ({reason:?}): {stderr}"
    );
}

fn assert_accepted(output: &Output) {
    assert_eq!(
        output.status.code(),
        Some(0),
        "the document converts and validates: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn graph_validate_refuses_a_pin_for_an_unknown_edge_source_by_trace() {
    let output = validate_with_pins("    selected_branches: {rout: non_shopping, safety: safe}\n");
    assert_refused(
        &output,
        r#"trace "t-non-shopping" selected_branches key "rout" does not name a conditional edge source"#,
    );
}

#[test]
fn graph_validate_refuses_a_distribution_for_an_unknown_edge_source_by_trace() {
    let output = validate_with_pins(
        "    selected_branches: {safety: safe}\n    branch_distributions: {rout: {non_shopping: 1}}\n",
    );
    assert_refused(
        &output,
        r#"trace "t-non-shopping" branch_distributions key "rout" does not name a conditional edge source"#,
    );
}

#[test]
fn graph_validate_refuses_replay_outputs_for_a_node_that_is_not_a_replay_node() {
    let output = validate_with_pins(
        "    selected_branches: {route: non_shopping, safety: safe}\n    replay_outputs:\n      plan: {plan: x}\n",
    );
    assert_refused(
        &output,
        r#"trace "t-non-shopping" replay_outputs key "plan" does not name a replay node"#,
    );
}

#[test]
fn graph_validate_refuses_a_branch_weight_for_an_undeclared_branch_by_trace() {
    let output = validate_with_pins(
        "    selected_branches: {safety: safe}\n    branch_distributions: {route: {non_shopping: 1, typo: 1}}\n",
    );
    assert_refused(
        &output,
        r#"trace "t-non-shopping" branch weights for source "route" contain unknown branch key "typo""#,
    );
}

#[test]
fn graph_validate_accepts_a_partial_branch_weight_map_and_a_partial_pin_set() {
    let output = validate_with_pins(
        "    selected_branches: {safety: safe}\n    branch_distributions: {route: {non_shopping: 1}}\n",
    );
    assert_accepted(&output);
}
