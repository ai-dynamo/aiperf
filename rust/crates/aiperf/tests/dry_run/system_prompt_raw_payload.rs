// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A verbatim system prompt is refused when the dataset authors its own
//! request payloads.
//!
//! A raw body is dispatched byte-for-byte and bypasses endpoint formatting, so
//! a `--system-prompt` composed into the conversation would never reach the
//! wire. The refusal is content-based at dataset build: it covers every format
//! that produces raw bodies (`raw_payload`, `inputs_json`, and `mooncake_trace`
//! in payload mode), catches a mixed source, and leaves structured `messages`
//! rows supported.

use crate::common;

const REFUSAL: &str = "--system-prompt/--system-prompt-file is incompatible with a dataset whose turns carry their \
     own raw_payload";

fn assert_refused(run: &common::Run) {
    assert!(
        !run.success(),
        "a verbatim system prompt on a raw-payload dataset must fail:\n{}",
        run.diagnostics()
    );
    assert!(
        run.diagnostics().contains(REFUSAL),
        "the refusal must carry the oracle wording:\n{}",
        run.diagnostics()
    );
}

#[test]
fn raw_payload_dataset_with_system_prompt_is_refused() {
    let files = tempfile::tempdir().expect("payload directory");
    let path = files.path().join("payloads.jsonl");
    std::fs::write(
        &path,
        "{\"model\":\"openai/gpt-oss-120b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n",
    )
    .expect("write raw payloads");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "raw_payload",
        "--input-file",
        path.to_str().expect("UTF-8 payload path"),
        "--system-prompt",
        "host policy",
    ]);
    assert_refused(&run);
}

#[test]
fn inputs_json_dataset_with_system_prompt_is_refused() {
    let files = tempfile::tempdir().expect("payload directory");
    let path = files.path().join("inputs.json");
    std::fs::write(
        &path,
        concat!(
            "{\"data\":[{\"session_id\":\"s1\",\"payloads\":[",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}]}]}\n",
        ),
    )
    .expect("write inputs.json");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "inputs_json",
        "--input-file",
        path.to_str().expect("UTF-8 payload path"),
        "--system-prompt",
        "host policy",
    ]);
    assert_refused(&run);
}

#[test]
fn mooncake_payload_row_with_system_prompt_is_refused() {
    let files = tempfile::tempdir().expect("payload directory");
    let path = files.path().join("trace.jsonl");
    std::fs::write(
        &path,
        concat!(
            "{\"session_id\":\"a\",\"payload\":{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]},",
            "\"output_length\":1}\n",
        ),
    )
    .expect("write mooncake trace");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        path.to_str().expect("UTF-8 payload path"),
        "--system-prompt",
        "host policy",
    ]);
    assert_refused(&run);
}

#[test]
fn mixed_mooncake_payload_and_messages_rows_are_refused() {
    let files = tempfile::tempdir().expect("payload directory");
    let path = files.path().join("trace.jsonl");
    // Distinct sessions: Mooncake's own per-session mode check must not be
    // what rejects this file; the content-based guard must.
    std::fs::write(
        &path,
        concat!(
            "{\"session_id\":\"a\",\"payload\":{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]},",
            "\"output_length\":1}\n",
            "{\"session_id\":\"b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],",
            "\"output_length\":1}\n",
        ),
    )
    .expect("write mooncake trace");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        path.to_str().expect("UTF-8 payload path"),
        "--system-prompt",
        "host policy",
    ]);
    assert_refused(&run);
}

#[test]
fn mooncake_messages_row_with_system_prompt_still_succeeds() {
    let files = tempfile::tempdir().expect("payload directory");
    let path = files.path().join("trace.jsonl");
    std::fs::write(
        &path,
        concat!(
            "{\"session_id\":\"a\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],",
            "\"output_length\":1}\n",
        ),
    )
    .expect("write mooncake trace");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        path.to_str().expect("UTF-8 payload path"),
        "--system-prompt",
        "host policy",
    ]);
    run.assert_success();
}
