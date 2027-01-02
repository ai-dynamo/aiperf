// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Retired SPEED-Bench custom-format spellings fail with migration advice.
//!
//! The 11 qualitative category and 15 older throughput-tier selectors moved
//! from `--custom-dataset-type` / YAML `format:` to `--public-dataset` (upstream
//! e34f7e59). The three 100K tier spellings are reserved for that same migration
//! path. Every retired or reserved spelling must reject with advice naming the
//! replacement command. The seven aggregate split formats remain accepted
//! custom-file formats and must not claim a migration.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The returned `TempDir` guard removes the directory when the test ends;
/// binding it (`let (_dir, path) = ...`) is what keeps the file alive.
fn write_config(name: &str, body: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, body).expect("write config");
    (dir, path)
}

fn profile_with_custom_format(format: &str) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--input-file",
        "/nonexistent-speed-bench.jsonl",
        "--custom-dataset-type",
        format,
    ])
    .output()
    .expect("spawn aiperf profile")
}

fn config_with_format(format: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{type: file, path: /dev/null, format: {format}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
    )
}

fn config_validate(path: &Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config validate")
}

fn assert_migration_advice(text: &str, selector: &str) {
    assert!(
        text.contains(&format!(
            "'{selector}' is a public-dataset selector, not a custom dataset format"
        )),
        "{text}"
    );
    assert!(
        text.contains("--custom-dataset-type / YAML 'format:'"),
        "{text}"
    );
    assert!(
        text.contains(&format!("aiperf profile --public-dataset {selector} ...")),
        "{text}"
    );
    assert!(text.contains("docs/tutorials/speed-bench.md"), "{text}");
}

#[test]
fn custom_dataset_type_rejects_moved_category_names() {
    for name in ["speed_bench_math", "speed_bench_coding"] {
        let output = profile_with_custom_format(name);
        let text = combined(&output);
        assert!(
            !output.status.success(),
            "{name}: must fail closed:\n{text}"
        );
        assert_migration_advice(&text, name);
    }
}

#[test]
fn custom_dataset_type_rejects_moved_throughput_tier_names() {
    let output = profile_with_custom_format("speed_bench_throughput_32k_high_entropy");
    let text = combined(&output);
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert_migration_advice(&text, "speed_bench_throughput_32k_high_entropy");
}

/// Explicit aggregate split formats bypass automatic filename matching.
#[test]
fn custom_dataset_type_aggregate_names_are_accepted() {
    let (_dir, input) = write_config(
        "renamed.jsonl",
        "{\"question_id\":\"qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq\",\"category\":\"coding\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}\n",
    );
    for name in [
        "speed_bench_qualitative",
        "speed_bench_throughput_1k",
        "speed_bench_throughput_2k",
        "speed_bench_throughput_8k",
        "speed_bench_throughput_16k",
        "speed_bench_throughput_32k",
        "speed_bench_throughput_100k",
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "-m",
            "mock-model",
            "--endpoint-type",
            "chat",
            "--url",
            "http://127.0.0.1:9",
            "--dry-run",
            "--tokenizer",
            "cl100k_base",
            "--input-file",
            &input.to_string_lossy(),
            "--custom-dataset-type",
            name,
        ])
        .output()
        .expect("spawn aggregate profile");
        let text = combined(&output);
        assert!(output.status.success(), "{name}: {text}");
        assert!(
            !text.contains("is a public-dataset selector, not a custom dataset format"),
            "{name}: {text}"
        );
    }
}

/// `aiperf config validate` shares the Config-v2 preflight with profile, so a
/// moved YAML `format:` is refused there with the same advice.
#[test]
fn config_validate_rejects_moved_yaml_format() {
    let (_dir, path) = write_config("moved.yaml", &config_with_format("speed_bench_math"));
    let output = config_validate(&path);
    let text = combined(&output);
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert_migration_advice(&text, "speed_bench_math");
}

/// The profile `--config` path validates authored datasets itself (it does not
/// route through the materialize helpers), so it must reject independently.
#[test]
fn profile_config_rejects_moved_yaml_format() {
    let (_dir, path) = write_config(
        "moved.yaml",
        &config_with_format("speed_bench_throughput_1k_low_entropy"),
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config", &path.to_string_lossy(), "--dry-run"])
    .output()
    .expect("spawn aiperf profile --config");
    let text = combined(&output);
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert_migration_advice(&text, "speed_bench_throughput_1k_low_entropy");
}

/// A file dataset whose format was never a SPEED-Bench selector still
/// validates: the check fires only on the retired spellings.
#[test]
fn config_validate_accepts_unrelated_file_format() {
    let (_dir, path) = write_config("ok.yaml", &config_with_format("single_turn"));
    let output = config_validate(&path);
    let text = combined(&output);
    assert!(
        !text.contains("is a public-dataset selector, not a custom dataset format"),
        "{text}"
    );
}
