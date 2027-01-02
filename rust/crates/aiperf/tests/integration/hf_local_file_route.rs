// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-path coverage for loading `hf_instruction_response` and
//! `hf_conversation` from a **local file**.
//!
//! Both loaders go through `load_public_rows`, whose `jsonl_or_json_rows`
//! branch reads a local path (and declares local Parquet support), so the
//! formats are source-agnostic. Their composers nonetheless require a column
//! option — `prompt_column` for `hf_instruction_response`,
//! `conversation_column` for `hf_conversation` — and a file dataset has no
//! authored options bag of its own: the Config-v2 file grammar rejects one (the
//! oracle's `FileDataset` is `extra="forbid"`). `--dataset-filter` is therefore
//! the only channel that can carry the required column to a file dataset.
//!
//! These runs drive the real native binary end to end. `--dry-run` still builds
//! the dataset (the phase issues requests from the composed conversations), so
//! a load or compose failure fails the run; the resolved `input_config` summary
//! pins that the option reached the loader options bag.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

/// One `aiperf profile` run against a local file, with the dry-run transport
/// and the simulated clock so the run is deterministic and needs no server.
fn run_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--concurrency",
        "1",
        "--request-count",
        "2",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ]);
    command.args(extra).output().expect("spawn native profile")
}

fn diagnostic(output: &Output) -> String {
    format!(
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The resolved `input_config` summary the run wrote into its artifact
/// directory. It is the *authored* projection, so it carries the dataset's
/// type/format but only the option keys the user authored by canonical path —
/// a `--dataset-filter` key lands on `filters`, not on `options`.
fn resolved_input(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

/// The composed prompt token count of every executed request, read from the
/// raw per-record export. A row the composer could not read produces no
/// conversation, so a missing column shows up here as a missing record.
fn input_sequence_lengths(artifact_dir: &Path) -> Vec<u64> {
    let text = fs::read_to_string(artifact_dir.join("profile_export.jsonl"))
        .expect("read per-record export");
    text.lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("decode one record"))
        .map(|record| {
            record["metrics"]["input_sequence_length"]["value"]
                .as_u64()
                .expect("record carries input_sequence_length")
        })
        .collect()
}

/// Two rows whose prompts differ in length, so the composed token counts prove
/// the named column was the one read.
fn write_instruction_rows(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("instruction_rows.jsonl");
    fs::write(
        &path,
        concat!(
            "{\"instruction\": \"Explain a four-stroke engine.\", \"response\": \"Intake, compression, power, exhaust.\"}\n",
            "{\"instruction\": \"What is a tokenizer?\", \"response\": \"It maps text to token ids.\"}\n",
        ),
    )
    .expect("write instruction fixture");
    path
}

/// A conversation-array row: the composer reads `conversation_column`.
fn write_conversation_rows(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("conversation_rows.jsonl");
    fs::write(
        &path,
        concat!(
            "{\"messages\": [{\"role\": \"user\", \"content\": \"Explain a four-stroke engine.\"}, ",
            "{\"role\": \"assistant\", \"content\": \"Intake, compression, power, exhaust.\"}]}\n",
            "{\"messages\": [{\"role\": \"user\", \"content\": \"What is a tokenizer?\"}, ",
            "{\"role\": \"assistant\", \"content\": \"It maps text to token ids.\"}]}\n",
        ),
    )
    .expect("write conversation fixture");
    path
}

/// `hf_instruction_response` loads a local JSONL file whose prompt column is
/// named by `--dataset-filter prompt_column=...`.
#[test]
fn hf_instruction_response_loads_from_a_local_file() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixtures = tempfile::tempdir().unwrap();
    let input = write_instruction_rows(fixtures.path());

    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "hf_instruction_response",
            "--dataset-filter",
            "prompt_column=instruction",
        ],
    );
    assert!(
        output.status.success(),
        "the local-file load must succeed: {}",
        diagnostic(&output)
    );

    let resolved = resolved_input(artifacts.path());
    assert_eq!(resolved["datasets"][0]["type"], "file");
    assert_eq!(resolved["datasets"][0]["format"], "hf_instruction_response");

    // The load composed one conversation per row from the named column: two
    // records, each carrying the prompt token count of its own instruction.
    let lengths = input_sequence_lengths(artifacts.path());
    assert_eq!(lengths.len(), 2, "one record per input row: {lengths:?}");
    assert_ne!(
        lengths[0], lengths[1],
        "the two rows have different prompts, so their composed lengths must differ: {lengths:?}"
    );
}

/// `hf_conversation` loads a local JSONL file whose conversation column is
/// named by `--dataset-filter conversation_column=...`.
#[test]
fn hf_conversation_loads_from_a_local_file() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixtures = tempfile::tempdir().unwrap();
    let input = write_conversation_rows(fixtures.path());

    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "hf_conversation",
            "--dataset-filter",
            "conversation_column=messages",
        ],
    );
    assert!(
        output.status.success(),
        "the local-file load must succeed: {}",
        diagnostic(&output)
    );

    let resolved = resolved_input(artifacts.path());
    assert_eq!(resolved["datasets"][0]["type"], "file");
    assert_eq!(resolved["datasets"][0]["format"], "hf_conversation");

    // The load composed the first user message of each row from the named
    // column: two records with the two different prompt lengths.
    let lengths = input_sequence_lengths(artifacts.path());
    assert_eq!(lengths.len(), 2, "one record per input row: {lengths:?}");
    assert_ne!(
        lengths[0], lengths[1],
        "the two rows have different prompts, so their composed lengths must differ: {lengths:?}"
    );
}

/// The column really is required: the same file without the filter fails at
/// compose time with the composer's own message. This pins that the successful
/// runs above succeed *because* the option reached the loader, not because the
/// composer tolerates a missing column.
#[test]
fn the_column_option_is_required_without_the_filter() {
    let fixtures = tempfile::tempdir().unwrap();
    let instruction = write_instruction_rows(fixtures.path());
    let conversation = write_conversation_rows(fixtures.path());

    for (format, input, missing) in [
        (
            "hf_instruction_response",
            &instruction,
            "prompt_column is required",
        ),
        (
            "hf_conversation",
            &conversation,
            "conversation_column is required",
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--input-file",
                input.to_str().unwrap(),
                "--custom-dataset-type",
                format,
            ],
        );
        let text = diagnostic(&output);
        assert!(
            !output.status.success(),
            "{format} must fail closed: {text}"
        );
        assert!(
            text.contains(missing),
            "{format} must report the missing column: {text}"
        );
    }
}

/// The relaxed gate is scoped to a file dataset: `--dataset-filter` with
/// neither a public dataset nor `--input-file` is still refused, so a filter
/// cannot silently ride a synthetic dataset.
#[test]
fn dataset_filter_without_a_dataset_still_fails_closed() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--dataset-filter", "prompt_column=instruction"],
    );
    let text = diagnostic(&output);
    assert!(!output.status.success(), "must fail closed: {text}");
    assert!(
        text.contains("--dataset-filter requires"),
        "the refusal must name the flag: {text}"
    );
}
