// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A default synthetic run authors no OSL distribution: the oracle leaves
//! `PromptConfig.osl` unset unless `--osl` is explicitly given, and the
//! request then carries no output cap — "When not set, the model determines
//! output length" (pinned ai-dynamo/aiperf @ 62510dc2b). Explicit flags still
//! author the distribution.

use std::fs;
use std::process::Command;

use serde_json::Value;

/// Flag-only dry-run profile against the socket-free transport; returns the
/// parsed summary export and its raw serialized bytes.
fn flag_only_summary(extra: &[&str]) -> (Value, String) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let artifact_dir = scratch.path().join("artifacts");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--tokenizer",
        "cl100k_base",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--request-count",
        "2",
        "--concurrency",
        "1",
    ]);
    command.args(extra);
    command.args([
        "--artifact-dir",
        artifact_dir.to_str().expect("artifact dir utf8"),
    ]);
    let output = command.output().expect("spawn aiperf profile");
    assert!(
        output.status.success(),
        "flag-only dry run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let raw = fs::read_to_string(artifact_dir.join("profile_export_aiperf.json"))
        .expect("read summary export");
    let summary: Value = serde_json::from_str(&raw).expect("summary export is valid JSON");
    (summary, raw)
}

/// No output-length flags: the plan carries no `osl` key at all, so the
/// request goes out uncapped and the model determines output length.
#[test]
fn a_default_synthetic_run_authors_no_osl() {
    let (summary, raw) = flag_only_summary(&[]);
    let prompts = &summary["input_config"]["datasets"][0]["prompts"];
    assert!(
        prompts.get("osl").is_none(),
        "a default run must author no OSL distribution: {prompts}"
    );
    // Byte-level: the serialized export contains no `osl` key anywhere
    // (`osl_mismatch_*` export fields contain "osl" but never `"osl":`).
    assert!(
        !raw.contains("\"osl\":"),
        "the serialized export must not carry an osl key"
    );
    // The ISL sibling stays at the materialized oracle default: the oracle
    // converter injects isl.mean=550 for default synthetic runs, so 550 here is
    // parity, not a native invention.
    assert_eq!(prompts["isl"]["mean"], 550.0, "prompts: {prompts}");
    assert_eq!(prompts["isl"]["stddev"], 0.0, "prompts: {prompts}");
}

/// An explicit `--osl` authors the distribution; the engine's
/// `NormalDistributionSpec` requires `stddev`, so the oracle's materialized
/// 0.0 default rides along.
#[test]
fn an_explicit_osl_mean_authors_the_distribution() {
    let (summary, _) = flag_only_summary(&["--osl", "256"]);
    let osl = &summary["input_config"]["datasets"][0]["prompts"]["osl"];
    assert_eq!(osl["mean"], 256.0, "osl: {osl}");
    assert_eq!(osl["stddev"], 0.0, "osl: {osl}");
}

#[test]
fn an_explicit_osl_mean_and_stddev_author_the_distribution() {
    let (summary, _) = flag_only_summary(&["--osl", "256", "--osl-stddev", "12"]);
    let osl = &summary["input_config"]["datasets"][0]["prompts"]["osl"];
    assert_eq!(osl["mean"], 256.0, "osl: {osl}");
    assert_eq!(osl["stddev"], 12.0, "osl: {osl}");
}

/// File/public datasets carry `osl` at the dataset
/// level (not `prompts.osl`) — the export must retain the materialized
/// stddev there too once the mean is authored.
#[test]
fn an_explicit_osl_on_a_file_dataset_keeps_the_materialized_stddev() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let records = scratch.path().join("records.jsonl");
    fs::write(
        &records,
        r#"{"text":"hello world"}
"#,
    )
    .expect("write records fixture");
    let (summary, _) = flag_only_summary(&[
        "--input-file",
        records.to_str().expect("records path utf8"),
        "--custom-dataset-type",
        "single_turn",
        "--osl",
        "256",
    ]);
    let osl = &summary["input_config"]["datasets"][0]["osl"];
    assert_eq!(osl["mean"], 256.0, "osl: {osl}");
    assert_eq!(osl["stddev"], 0.0, "osl: {osl}");
}

/// Ratio mode needs both length means: with no default OSL, a lone
/// `--random-range-ratio` must be rejected — the oracle raises
/// `--random-range-ratio requires --osl to be set explicitly` ("There is no
/// safe default when a ratio window is requested"). The engine enforces the
/// same gate fail-closed.
#[test]
fn random_range_ratio_without_osl_is_rejected() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let artifact_dir = scratch.path().join("artifacts");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--tokenizer",
        "cl100k_base",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--request-count",
        "2",
        "--concurrency",
        "1",
        "--random-range-ratio",
        "0.25",
        "--artifact-dir",
        artifact_dir.to_str().expect("artifact dir utf8"),
    ])
    .output()
    .expect("spawn aiperf profile");
    assert!(
        !output.status.success(),
        "--random-range-ratio without --osl must be rejected"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("random_range_ratio requires an explicitly authored fixed OSL"),
        "stderr must name the missing OSL:\n{stderr}"
    );
}
