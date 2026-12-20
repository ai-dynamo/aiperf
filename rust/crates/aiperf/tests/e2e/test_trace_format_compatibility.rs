// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native trace-format compatibility contract end to end.
//!
//! A headered `mooncake_trace` file declares its format version and required
//! reader capabilities in a first-line `_format` record. A header this build
//! supports replays under both explicit `--custom-dataset-type mooncake_trace`
//! selection and auto-detection; a newer `format_version` or an unsupported
//! `required_reader_capabilities` entry fails the run at dataset build —
//! before any request is dispatched — with the declared and supported items
//! named on stdout.
//!
//! Auto-detection is exercised through a Config v2 `type: file` dataset that
//! omits `format`. Ordinary CLI `--input-file` also permits auto-detection;
//! this fixture exercises the Config-to-engine structural detection surface.

use crate::common;
use common::*;

/// Two recorded Mooncake turns behind the given `_format` header object.
fn headered_trace(path: &std::path::Path, filename: &str, header: serde_json::Value) -> String {
    write_jsonl(
        path,
        filename,
        &[
            header,
            serde_json::json!({
                "session_id": "fmt",
                "messages": [{"role": "user", "content": "first question"}],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "fmt",
                "messages": [{"role": "user", "content": "second question"}],
                "output_length": 4
            }),
        ],
    )
    .display()
    .to_string()
}

fn profile(h: &AIPerfHarness, input: &str, dataset_type: &str, artifact_subdir: &str) -> RunResult {
    let artifact_dir = h.artifact_path().join(artifact_subdir);
    h.run_timeout_in_artifact_dir(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {input} {dataset_type} \
             --concurrency 1 --request-count 2 --export-level raw \
             --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
        &artifact_dir,
    )
}

/// Run a headered trace with no authored dataset format: the Config v2 file
/// declares `type: file` without `format`, so the runtime auto-detects the
/// loader from the `_format` header.
fn profile_auto_detect(h: &AIPerfHarness, input: &str, artifact_subdir: &str) -> RunResult {
    let config = h.artifact_path().join(format!("{artifact_subdir}.yaml"));
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: {DEFAULT_MODEL}\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {input}\n\
             \x20 phases:\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 1\n\
             \x20     requests: 2\n\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n",
            h.mock.url
        ),
    )
    .expect("write auto-detect config");
    let artifact_dir = h.artifact_path().join(artifact_subdir);
    h.run_timeout_in_artifact_dir(
        &format!(
            "--config {} --export-level raw --ui simple --tokenizer builtin",
            config.display()
        ),
        300,
        &artifact_dir,
    )
}

#[tokio::test]
async fn supported_header_replays_under_explicit_selection_and_auto_detection() {
    let h = AIPerfHarness::new().await;
    let input = headered_trace(
        h.artifact_path(),
        "mooncake_headered_v1.jsonl",
        serde_json::json!({
            "_format": {
                "id": "mooncake_trace",
                "format_version": 1,
                "required_reader_capabilities": ["assistant_responses_live"]
            }
        }),
    );

    let explicit = profile(
        &h,
        &input,
        "--custom-dataset-type mooncake_trace",
        "header-v1-explicit",
    );
    assert!(
        explicit.success(),
        "a supported v1 header must load under explicit selection:\nstdout:\n{}\nstderr:\n{}",
        explicit.stdout,
        explicit.stderr
    );
    assert_eq!(
        explicit.artifacts.raw_records().len(),
        2,
        "the header line must not become a request (explicit)"
    );

    let auto = profile_auto_detect(&h, &input, "header-v1-auto-detect");
    assert!(
        auto.success(),
        "a supported v1 header must load under auto-detection:\nstdout:\n{}\nstderr:\n{}",
        auto.stdout,
        auto.stderr
    );
    assert_eq!(
        auto.artifacts.raw_records().len(),
        2,
        "the header line must not become a request (auto-detect)"
    );
}

#[tokio::test]
async fn newer_format_version_fails_the_run_before_dispatch() {
    let h = AIPerfHarness::new().await;
    let input = headered_trace(
        h.artifact_path(),
        "mooncake_headered_v2.jsonl",
        serde_json::json!({
            "_format": {
                "id": "mooncake_trace",
                "format_version": 2,
                "required_reader_capabilities": ["assistant_responses_live"]
            }
        }),
    );

    for (label, result) in [
        (
            "explicit",
            profile(
                &h,
                &input,
                "--custom-dataset-type mooncake_trace",
                "header-v2-explicit",
            ),
        ),
        (
            "auto-detect",
            profile_auto_detect(&h, &input, "header-v2-auto-detect"),
        ),
    ] {
        assert!(
            !result.success(),
            "a newer format_version must fail the run under {label}:\nstdout:\n{}",
            result.stdout
        );
        assert!(
            result.stdout.contains("format_version 2")
                && result.stdout.contains("format_version <= 1"),
            "{label}: stdout must name the declared version and the reader maximum:\n{}",
            result.stdout
        );
    }
}

#[tokio::test]
async fn unsupported_reader_capability_fails_the_run_before_dispatch() {
    let h = AIPerfHarness::new().await;
    let input = headered_trace(
        h.artifact_path(),
        "mooncake_headered_capability.jsonl",
        serde_json::json!({
            "_format": {
                "id": "mooncake_trace",
                "format_version": 1,
                "required_reader_capabilities": ["some_future_mode"]
            }
        }),
    );

    let result = profile(
        &h,
        &input,
        "--custom-dataset-type mooncake_trace",
        "header-capability",
    );
    assert!(
        !result.success(),
        "an unsupported required capability must fail the run:\nstdout:\n{}",
        result.stdout
    );
    assert!(
        result.stdout.contains("[\"some_future_mode\"]")
            && result.stdout.contains("[\"assistant_responses_live\"]"),
        "stdout must name the missing and supported capabilities:\n{}",
        result.stdout
    );
}
