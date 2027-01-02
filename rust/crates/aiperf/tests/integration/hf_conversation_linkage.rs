// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked native-binary coverage for the HF conversation loader parity record.
//!
//! `hf_conversation` is a remote-HuggingFace-only format on the oracle (its
//! `HFConversationDatasetLoader` is a `BaseHFDatasetLoader`). The native loader
//! is source-agnostic — `load_public_rows` reads a local path — so a local-file
//! profile can exercise it through `--input-file --custom-dataset-type
//! hf_conversation` with the required column supplied by `--dataset-filter`
//! (`integration/hf_local_file_route.rs` proves that end to end). These runs
//! drive the real native binary's authoring path: the Config-v2 public-dataset
//! grammar must accept `conversation_column`/`multi_turn` options for
//! `hf_conversation`, and the Config-v2 file grammar must keep refusing an
//! authored options bag. Executed compose parity is the golden consumer
//! (`dataset-public-formats/src/test_hf_conversation_oracle_goldens.rs`); the
//! CLI option routing and refusal rules stay pinned in
//! `integration/hf_dataset_columns.rs`.

use std::process::{Command, Output};

fn write_config(name: &str, body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, body).expect("write config");
    (dir, path)
}

fn validate(path: &std::path::Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config validate")
}

fn config_with_options(options: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  \
         endpoint: {{type: chat, url: \"http://127.0.0.1:9\"}}\n  \
         dataset:\n    type: public\n    name: someorg/some-dataset\n    \
         format: hf_conversation\n    \
         source: {{type: hugging_face, dataset: someorg/some-dataset}}\n    \
         options: {options}\n  \
         phases: [{{name: profiling, type: concurrency, requests: 1, concurrency: 1}}]\n"
    )
}

/// The Config-v2 public-dataset grammar accepts the hf_conversation loader
/// options — including the boolean `multi_turn`, which `--dataset-filter`
/// cannot carry (its values are always strings).
#[test]
fn public_hf_conversation_options_validate() {
    let (_dir, path) = write_config(
        "pubconv.yaml",
        &config_with_options("{conversation_column: messages, multi_turn: true}"),
    );
    let out = validate(&path);
    assert!(
        out.status.success(),
        "hf_conversation options must validate: {out:?}"
    );
}

/// Boundary pin: omitting `conversation_column` is NOT a validation error —
/// the composer's required-option check fires at load time, after the
/// (remote) fetch, matching the oracle's late required-kwarg failure.
#[test]
fn missing_conversation_column_defers_to_load_time() {
    let (_dir, path) = write_config("pubconv-noopt.yaml", &config_with_options("{}"));
    let out = validate(&path);
    assert!(
        out.status.success(),
        "validation does not prepare the dataset, so the missing column is not checked: {out:?}"
    );
}

/// Boundary pin: the Config-v2 file grammar still refuses an authored options
/// bag (the oracle's `FileDataset` is `extra="forbid"`). A file dataset carries
/// its loader options through the CLI `--dataset-filter` channel instead, which
/// `integration/hf_local_file_route.rs` proves end to end.
#[test]
fn config_v2_file_grammar_rejects_authored_options() {
    let (_dir, path) = write_config(
        "file-options.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  \
         endpoint: {type: chat, url: \"http://127.0.0.1:9\"}\n  \
         dataset:\n    type: file\n    path: /tmp/rows.jsonl\n    \
         format: hf_conversation\n    \
         options: {conversation_column: messages}\n  \
         phases: [{name: profiling, type: concurrency, requests: 1, concurrency: 1}]\n",
    );
    let out = validate(&path);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.status.success(), "must fail closed:\n{text}");
    assert!(text.contains("file Config-v2 dataset rejects"), "{text}");
}
