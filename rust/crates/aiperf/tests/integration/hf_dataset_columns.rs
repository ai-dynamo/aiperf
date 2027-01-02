// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `--hf-dataset` option and source-field resolution.
//!
//! `--hf-text-column`/`--hf-output-column`/`--hf-output-len` must route to
//! the option key each `--hf-format` composer actually reads
//! (the `aiperf_workloads::dataset::public_formats` composers): `hf` reads `text_column`/
//! `output_column`, `hf_instruction_response` reads `prompt_column`, and
//! `hf_conversation` reads `conversation_column`. `hf_instruction_response`
//! and `hf_conversation` never read `output_column`/`output_len` at all, so
//! those two flags must be refused rather than silently ignored.
//!
//! Separately, `subset`/`split` on the constructed HuggingFace source must
//! resolve without a decode error whether or not `--hf-subset`/`--hf-split`
//! are given, and a pinned `--hf-revision` must require both explicitly
//! since it can't auto-detect them.

use std::process::{Command, Output};

fn run_profile(extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--hf-dataset",
        "someorg/some-dataset",
    ]);
    command.args(extra);
    command.output().expect("spawn aiperf profile")
}

#[test]
fn hf_output_column_is_refused_on_hf_instruction_response() {
    let output = run_profile(&[
        "--hf-format",
        "hf_instruction_response",
        "--hf-output-column",
        "answer",
    ]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert!(text.contains("--hf-output-column"), "{text}");
}

#[test]
fn hf_output_len_is_refused_on_hf_conversation() {
    let output = run_profile(&["--hf-format", "hf_conversation", "--hf-output-len", "64"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert!(text.contains("--hf-output-len"), "{text}");
}

/// `--hf-text-column` routes to `prompt_column` for `hf_instruction_response`,
/// the same key `--dataset-filter prompt_column=...` can also target. The two
/// resolve through `AuthoredValue::overlay` (explicit-always-wins, no error
/// on collision), so this cross-flag collision is not refused — unlike a
/// repeated `--dataset-filter` key, which the fill loop rejects with
/// `Duplicate --dataset-filter key`.
///
/// This can't assert full run success: `--hf-dataset` always reaches a real
/// HuggingFace network call once past validation (no local dataset stub in
/// this crate), so a fictitious repository still fails downstream with an
/// HTTP error. The assertion instead pins down exactly what must NOT appear:
/// neither the collision this test targets nor the unrelated missing-field
/// decode failure that a genuine repository would also hit.
#[test]
fn hf_text_column_and_dataset_filter_prompt_column_resolve_without_error_on_hf_instruction_response()
 {
    let output = run_profile(&[
        "--hf-format",
        "hf_instruction_response",
        "--hf-text-column",
        "question",
        "--dataset-filter",
        "prompt_column=question",
    ]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !text.contains("duplicate"),
        "collision was not resolved:\n{text}"
    );
    assert!(
        !text.contains("missing field"),
        "source decode failed, unrelated to this test:\n{text}"
    );
}

/// `--hf-dataset <repo>` alone (no `--hf-subset`/`--hf-split`) must not fail
/// source decode: `PublicDatasetSourceSpec::HuggingFace`'s `subset`/`split`
/// fields are mandatory `String`s with no `#[serde(default)]`
/// (`aiperf_workloads::input::dataset_input`), so the CLI must seed them with
/// `""` — the sentinel `resolve_hf_coordinates`
/// (`aiperf_workloads::dataset::huggingface`) treats as "auto-detect via HF's
/// `/info` endpoint" — rather than omitting them.
#[test]
fn hf_dataset_alone_does_not_fail_source_decode_on_missing_subset_or_split() {
    let output = run_profile(&[]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !text.contains("missing field"),
        "source decode failed without --hf-subset/--hf-split:\n{text}"
    );
}

/// A revision-pinned `--hf-dataset` load reads repository artifacts directly
/// and never queries the `/info` endpoint (see the "Revision-pinned path"
/// comment in `aiperf_workloads::dataset::huggingface`), so it can't
/// auto-detect subset/split the way the unpinned REST path does. The CLI
/// must refuse this combination by naming both missing flags, rather than
/// surfacing the engine's generic "must be non-empty" validation error.
#[test]
fn hf_revision_without_hf_subset_and_hf_split_is_refused() {
    let output = run_profile(&["--hf-revision", "abc123"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert!(
        text.contains("--hf-revision")
            && text.contains("--hf-subset")
            && text.contains("--hf-split"),
        "{text}"
    );
}
