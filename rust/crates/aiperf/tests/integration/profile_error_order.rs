// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-fault first-error order: the argument-validation sweep reports its
//! errors ahead of the overlay phase's parse and file-read failures, in the
//! hand-written order. Single-fault coverage cannot witness these orderings;
//! each case here pairs two faults and pins which one reports first.

use std::process::{Command, Output};

fn profile(extra: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--model", "mock-model", "--tokenizer", "builtin"])
    .args(extra)
    .env("HF_HUB_OFFLINE", "1")
    .env("TRANSFORMERS_OFFLINE", "1")
    .output()
    .expect("spawn native profile")
}

/// Invalid worker-group argv values are usage failures, before overlay parsing.
#[test]
fn worker_groups_range_is_a_usage_error_before_overlay_parse() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::worker_groups_range_is_a_usage_error_before_overlay_parse"
        ),
        &[],
    ) {
        return;
    }
    for (value, fragment) in [("0", ">= 1"), ("1025", "<= 1024"), ("2048", "<= 1024")] {
        let output = profile(&["--worker-groups", value, "--extra-inputs", "foo"]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(stderr.contains("--worker-groups"), "{stderr}");
        assert!(stderr.contains(fragment), "{stderr}");
        assert!(!stderr.contains("runtime.worker_groups"), "{stderr}");
        assert!(!stderr.contains("requires KEY:VALUE"), "{stderr}");
    }
}

/// `--request-timeout-seconds 0 --extra-inputs foo`: the declared timeout
/// validator (argument-validation sweep) reports before the overlay phase's
/// `--extra-inputs` KEY:VALUE parse failure.
#[test]
fn validation_error_precedes_overlay_parse_error() {
    let output = profile(&["--request-timeout-seconds", "0", "--extra-inputs", "foo"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--request-timeout-seconds must be positive"),
        "the validation error reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("requires KEY:VALUE"),
        "the overlay parse error must not preempt validation:\n{stderr}"
    );
}

/// `--fixed-schedule --input-file <missing> --request-rate 5`: the
/// fixed-schedule conflict rule reports before the trace record count's file
/// read fails on the missing input.
#[test]
fn fixed_schedule_conflict_precedes_trace_count_read() {
    let output = profile(&[
        "--fixed-schedule",
        "--input-file",
        "/nonexistent/aiperf-missing-trace.jsonl",
        "--request-rate",
        "5",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--request-rate cannot be combined with fixed-schedule profiling"),
        "the fixed-schedule conflict reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("trace dataset"),
        "the trace count read must not preempt the rule:\n{stderr}"
    );
}

/// `--concurrency 0 --sweep-type bogus`: the list-positivity check reports
/// before the static-coordinate build's sweep-type guard.
#[test]
fn list_positivity_precedes_sweep_type_guard() {
    let output = profile(&["--concurrency", "0", "--sweep-type", "bogus"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--concurrency must contain positive values"),
        "the positivity check reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("--sweep-type must be grid or zip"),
        "the sweep-type guard must not preempt positivity:\n{stderr}"
    );
}

/// `--network-latency-automatic --network-latency-mean 5 --concurrency 0`:
/// the hand-written sweep checked the network-latency mutex ahead of the
/// sweep-list positivity checks, so the mutex reports first.
#[test]
fn network_latency_mutex_precedes_list_positivity() {
    let output = profile(&[
        "--network-latency-automatic",
        "--network-latency-mean",
        "5",
        "--concurrency",
        "0",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains(
            "Cannot use both --network-latency-automatic and --network-latency-mean together"
        ),
        "the network-latency mutex reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("--concurrency must contain positive values"),
        "the positivity check must not preempt the mutex:\n{stderr}"
    );
}

/// `--network-latency-automatic --network-latency-mean=-1`: the hand-written
/// sweep checked the mutex ahead of the mean domain validator, so the mutex
/// reports first even though the mean value is also invalid.
#[test]
fn network_latency_mutex_precedes_mean_domain() {
    let output = profile(&["--network-latency-automatic", "--network-latency-mean=-1"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains(
            "Cannot use both --network-latency-automatic and --network-latency-mean together"
        ),
        "the network-latency mutex reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("--network-latency-mean must be finite and non-negative"),
        "the mean domain validator must not preempt the mutex:\n{stderr}"
    );
}

/// `--network-latency-mean=-1 --network-latency-ping-interval 5`: the
/// hand-written sweep checked the mean domain validator ahead of the
/// ping-interval gate, so the domain validator reports first.
#[test]
fn network_latency_mean_domain_precedes_ping_interval_gate() {
    let output = profile(&[
        "--network-latency-mean=-1",
        "--network-latency-ping-interval",
        "5",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--network-latency-mean must be finite and non-negative"),
        "the mean domain validator reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("only applies when --network-latency-automatic is set"),
        "the ping-interval gate must not preempt the domain validator:\n{stderr}"
    );
}

/// Both network-latency ping-interval diagnostics reach the native binary's
/// raw stderr with their oracle wording and distinct mean/non-mean paths.
#[test]
fn network_latency_ping_interval_diagnostics_reach_raw_stderr() {
    for (extra, expected) in [
        (
            &["--network-latency-ping-interval", "1"][..],
            "--network-latency-ping-interval only applies when --network-latency-automatic is set (or --network-latency-mean is provided).",
        ),
        (
            &[
                "--network-latency-mean",
                "5",
                "--network-latency-ping-interval",
                "1",
            ][..],
            "--network-latency-ping-interval only applies with --network-latency-automatic, not with --network-latency-mean.",
        ),
    ] {
        let output = profile(extra);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(stderr.contains(expected), "stderr:\n{stderr}");
    }
}

/// `--arrival-smoothness 2 --osl-stddev 5` (CLI-only): the hand-written
/// compiler built the CLI dataset ahead of the CLI phases, so the dataset
/// item's `--osl-stddev requires --osl` refusal reports before the phase
/// lowering's gamma-pattern gate.
#[test]
fn dataset_builder_precedes_phase_lowering() {
    let output = profile(&["--arrival-smoothness", "2", "--osl-stddev", "5"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--osl-stddev requires --osl"),
        "the dataset builder refusal reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("--arrival-smoothness requires --arrival-pattern gamma"),
        "the phase lowering gate must not preempt the dataset builder:\n{stderr}"
    );
}

/// `--model-selection-strategy fastest --extra-inputs foo`: the hand-written
/// sweep rejected a bad strategy ahead of the endpoint overlay's
/// `--extra-inputs` parse, so the strategy refusal reports first.
#[test]
fn strategy_fold_precedes_extra_inputs_parse() {
    let output = profile(&[
        "--model-selection-strategy",
        "fastest",
        "--extra-inputs",
        "foo",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("--model-selection-strategy must be round_robin, random, or weighted"),
        "the strategy refusal reports first:\n{stderr}"
    );
    assert!(
        !stderr.contains("requires KEY:VALUE"),
        "the extra-inputs parse must not preempt the strategy refusal:\n{stderr}"
    );
}
