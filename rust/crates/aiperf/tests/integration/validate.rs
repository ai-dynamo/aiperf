// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf validate mooncake-trace` command contract coverage.

use std::process::Command;

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/validate/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn validate_pass_is_byte_exact() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "validate",
        "mooncake-trace",
        "--input",
        &fixture("valid.jsonl"),
    ])
    .output()
    .expect("run");
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "Validation passed: 5 rows are Mooncake-compatible.\n"
    );
}

#[test]
fn validate_fail_flags_all_rows() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "validate",
        "mooncake-trace",
        "--input",
        &fixture("invalid.jsonl"),
    ])
    .output()
    .expect("run");
    assert_eq!(out.status.code(), Some(1));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.starts_with("Validation failed with 4 error(s):"),
        "got: {s}"
    );
}

#[test]
fn validate_rejects_rows_the_loader_rejects() {
    // The validator shares the loader's row decoding, so a row the
    // loader refuses — a bad `assistant_responses` value, the unsupported
    // `message_mode` key, or a non-object `tools` element — cannot
    // report PASS.
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "validate",
        "mooncake-trace",
        "--input",
        &fixture("loader_row_rules.jsonl"),
    ])
    .output()
    .expect("run");
    assert_eq!(out.status.code(), Some(1));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.starts_with("Validation failed with 3 error(s):"),
        "got: {s}"
    );
    for fragment in [
        "must be the string 'recorded' or 'live'",
        "'message_mode'",
        "'assistant_responses'; use 'live' or 'recorded'",
        "non-empty array of objects",
    ] {
        assert!(s.contains(fragment), "got: {s}");
    }
}

#[test]
fn validate_accepts_universal_newlines() {
    // The JSONL loaders frame records on `\n`, `\r\n`, and a lone
    // `\r`. The validator must accept the same boundaries instead of reporting
    // a CR-only trace invalid while `aiperf profile` accepts it.
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("cr_only.jsonl");
    let content = concat!(
        "{\"timestamp\":0,\"input_length\":8,\"output_length\":1}\r",
        "{\"timestamp\":1,\"input_length\":8,\"output_length\":1}\r",
    );
    std::fs::write(&path, content.as_bytes()).expect("write");
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["validate", "mooncake-trace", "--input"])
    .arg(&path)
    .output()
    .expect("run");
    assert!(out.status.success(), "got: {out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "Validation passed: 2 rows are Mooncake-compatible.\n"
    );
}

#[test]
fn validate_accepts_control_character_padding_like_the_loader() {
    // Python `str.strip` — and the loader's `trim_jsonl_line` — also strip
    // U+001C..U+001F, which Unicode does not classify as whitespace. A corpus
    // padded with those bytes runs under `aiperf profile`, so the validator
    // must accept it instead of reporting invalid JSON or counting a
    // padding-only line as a record.
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("control_padded.jsonl");
    let content = concat!(
        "\u{1c}{\"timestamp\":0,\"input_length\":8,\"output_length\":1}\u{1f}\n",
        "\u{1f}\n",
        "{\"timestamp\":1,\"input_length\":8,\"output_length\":1}\n",
    );
    std::fs::write(&path, content.as_bytes()).expect("write");
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["validate", "mooncake-trace", "--input"])
    .arg(&path)
    .output()
    .expect("run");
    assert!(out.status.success(), "got: {out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "Validation passed: 2 rows are Mooncake-compatible.\n"
    );
}

#[test]
fn validate_accepts_a_leading_format_header() {
    // The streaming loader consumes a first-record `_format` header; the validator must
    // accept the same file instead of refusing the header as a mode-less row.
    // The header is metadata, not a data row, so it is not counted.
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "validate",
        "mooncake-trace",
        "--input",
        &fixture("format_header.jsonl"),
    ])
    .output()
    .expect("run");
    assert!(out.status.success(), "got: {out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "Validation passed: 2 rows are Mooncake-compatible.\n"
    );
}
