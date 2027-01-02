// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Byte-exact `aiperf analyze-trace` JSON golden coverage.

use std::process::Command;

#[test]
fn analyze_trace_json_matches_golden() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let trace = format!("{dir}/tests/fixtures/analyze_trace/trace.jsonl");
    let golden = format!("{dir}/tests/fixtures/analyze_trace/golden.json");
    let out = std::env::temp_dir().join("aiperf_at_parity.json");

    let status = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace,
        "--block-size",
        "512",
        "--output-file",
        out.to_str().unwrap(),
    ])
    .status()
    .expect("run native analyze-trace");
    assert!(status.success(), "analyze-trace exited nonzero");

    let got = std::fs::read_to_string(&out).expect("read native output");
    let want = std::fs::read_to_string(&golden).expect("read golden");
    assert_eq!(got, want, "analyze-trace JSON diverges from the golden");
}

#[test]
fn analyze_trace_integral_float_lengths_render_report_and_coerced_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let trace = dir.path().join("float.jsonl");
    let out = dir.path().join("report.json");
    std::fs::write(
        &trace,
        "{\"input_length\":2.0,\"output_length\":3.0,\"hash_ids\":[1.0,2.0]}\n",
    )
    .expect("write integral-float trace");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        trace.to_str().unwrap(),
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(output.status.code(), Some(0), "got: {output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    for expected in [
        "Trace Analysis Report",
        "Total requests:   1",
        "Trace Statistics",
        "Input Length",
        "Output Length",
    ] {
        assert!(stdout.contains(expected), "missing {expected}: {stdout}");
    }
    let raw = std::fs::read_to_string(&out).expect("read coerced artifact");
    assert!(raw.contains("\"min_isl\": 2"), "got: {raw}");
    assert!(raw.contains("\"max_osl\": 3"), "got: {raw}");
    let artifact: serde_json::Value = serde_json::from_str(&raw).expect("parse artifact");
    assert_eq!(artifact["min_isl"].as_i64(), Some(2));
    assert_eq!(artifact["max_osl"].as_i64(), Some(3));
    assert_eq!(artifact["unique_prefixes"].as_u64(), Some(2));
}

/// Pin both the shared numeric bound and the documented analyzer-specific
/// narrowings. Every refusal must stop before the report and output artifact.
#[test]
fn analyze_trace_number_only_refusals_keep_diagnostics_and_no_artifact() {
    let dir = tempfile::tempdir().expect("tempdir");
    let trace = dir.path().join("refused.jsonl");
    let out = dir.path().join("report.json");
    for (row, diagnostic) in [
        (
            "{\"input_length\":1.5}",
            "got a number with a fractional part",
        ),
        (
            "{\"output_length\":1.5}",
            "got a number with a fractional part",
        ),
        (
            "{\"input_length\":1e30}",
            "integer magnitude exceeds the i64 range",
        ),
        (
            "{\"input_length\":true}\n{\"input_length\":5}",
            "invalid type for an integer field: boolean",
        ),
        (
            "{\"input_length\":\"2\"}",
            "invalid type for an integer field: string",
        ),
        (
            "{\"input_length\":2,\"hash_ids\":[1.5]}",
            "got a number with a fractional part",
        ),
        (
            "{\"input_length\":2,\"hash_ids\":[1e19]}",
            "integer magnitude exceeds the i64 range",
        ),
        (
            "{\"input_length\":2,\"hash_ids\":[-9223372036854775808.0]}",
            "integer magnitude exceeds the i64 range",
        ),
        (
            "{\"input_length\":2,\"hash_ids\":[null]}",
            "invalid type for an integer field: null",
        ),
        (
            "{\"input_length\":2,\"hash_ids\":null}",
            "invalid type for a list field: null",
        ),
    ] {
        std::fs::write(&trace, format!("{row}\n")).expect("write refused trace");
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "analyze-trace",
            trace.to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
        ])
        .output()
        .expect("run native analyze-trace");

        assert_eq!(output.status.code(), Some(1), "row {row}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("bad trace line 1 at column "),
            "row {row}: {stderr}"
        );
        assert!(stderr.contains(diagnostic), "row {row}: {stderr}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(!stdout.contains("Trace Analysis Report"), "{stdout}");
        assert!(!out.exists(), "row {row} must not write an artifact");
    }
}

/// A fractional length that is neither the column min nor max still refuses.
/// Upstream only the extrema reach the pydantic `int` fields
/// (`prefix_analyzer.py:197-202` at pin `62510dc2b`) while every other
/// statistic is cast to `float` (`prefix_analyzer.py:153-177`), so this trace
/// analyzes there. Native refuses every fractional length uniformly; that
/// narrowing is deliberate and fail-closed.
#[test]
fn analyze_trace_interior_fractional_length_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let trace = dir.path().join("interior-fractional.jsonl");
    let out = dir.path().join("report.json");
    std::fs::write(
        &trace,
        "{\"input_length\":1}\n{\"input_length\":2.5}\n{\"input_length\":3}\n",
    )
    .expect("write interior-fractional trace");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        trace.to_str().unwrap(),
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("bad trace line 2 at column "), "{stderr}");
    assert!(
        stderr.contains("got a number with a fractional part"),
        "{stderr}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("Trace Analysis Report"), "{stdout}");
    assert!(!out.exists(), "refused trace must not write an artifact");
}

/// Regression lock: the pinned oracle prints "Error: Input file not
/// found" for a missing trace but exits 0 (an oracle defect, deliberately not
/// ported). The native keeps the correct behavior — a missing input is a
/// failure exit with the same message text.
#[test]
fn analyze_trace_missing_input_exits_one() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", "/nonexistent-trace.jsonl"])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a missing trace input must exit 1 (never regress toward the oracle's exit 0)"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Input file not found: /nonexistent-trace.jsonl"),
        "expected the oracle-matching message text, got: {text}"
    );
}

/// Red pins: the oracle's analyze-trace argv grammar (its own help
/// advertises INPUT-FILE --input-file, BLOCK-SIZE --block-size, OUTPUT-FILE
/// --output-file). Each test names the oracle's witnessed behavior.
fn trace_fixture() -> String {
    format!(
        "{}/tests/fixtures/analyze_trace/trace.jsonl",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn analyze_trace_positional_block_size() {
    // Oracle: `T 256` exits 0 with block size 256 applied.
    let out = std::env::temp_dir().join("aiperf_at_positional.json");
    let _ = std::fs::remove_file(&out);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "256",
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(0),
        "a numeric second positional is the block size (oracle exit 0), got: {output:?}"
    );
    // The block size was APPLIED, not merely accepted: prefix statistics at
    // 256 differ from the 512-token golden.
    let got = std::fs::read_to_string(&out).expect("read positional output");
    let golden = std::fs::read_to_string(format!(
        "{}/tests/fixtures/analyze_trace/golden.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("read golden");
    assert_ne!(
        got, golden,
        "block size 256 must change the prefix-reuse statistics vs the 512 golden"
    );
}

#[test]
fn analyze_trace_block_size_equals_form() {
    // Oracle: `T --block-size=256` exits 0.
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", &trace_fixture(), "--block-size=256"])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the --flag=value form must be accepted (oracle exit 0), got: {output:?}"
    );
}

#[test]
fn analyze_trace_input_file_long_flag() {
    // Oracle: `--input-file T` exits 0.
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", "--input-file", &trace_fixture()])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the --input-file long flag must be accepted (oracle exit 0), got: {output:?}"
    );
}

#[test]
fn analyze_trace_output_file_equals_form_writes_json() {
    let out = std::env::temp_dir().join("aiperf_at_eq.json");
    let _ = std::fs::remove_file(&out);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        &format!("--output-file={}", out.display()),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(output.status.code(), Some(0), "got: {output:?}");
    assert!(out.exists(), "the = form must write the report");
}

#[test]
fn analyze_trace_malformed_record_names_the_file_line_without_writing() {
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("malformed.jsonl");
    let report = dir.path().join("analysis.json");
    let valid = "{\"input_length\":8,\"output_length\":4,\"hash_ids\":[1]}\n";
    std::fs::write(&trace, format!("{valid}{valid}\nnot json\n")).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("analyze-trace")
    .arg(&trace)
    .arg("--output-file")
    .arg(&report)
    .output()
    .expect("run malformed trace refusal");

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("bad trace line 4 at column 2: expected ident"),
        "{stderr}"
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Total requests"));
    assert!(!report.exists());
}

/// The oracle's `AnalysisStats` declares every ISL/OSL statistic `ge=0`
/// in its dataset synthesis models, so a negative length makes
/// report construction raise inside `analyze_file` — before the console report
/// or the `--output-file` artifact exists. The native fails closed with the same
/// exit class and writes nothing, rather than emitting a report whose
/// `min_isl`/`min_osl` are negative.
#[test]
fn analyze_trace_negative_input_length_is_refused_without_an_artifact() {
    let trace = std::env::temp_dir().join("aiperf_at_neg_isl.jsonl");
    std::fs::write(
        &trace,
        "{\"input_length\": -1, \"output_length\": 1, \"hash_ids\": [1]}\n",
    )
    .expect("write negative-length trace");
    let out = std::env::temp_dir().join("aiperf_at_neg_isl.json");
    let _ = std::fs::remove_file(&out);

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        trace.to_str().unwrap(),
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(output.status.code(), Some(1), "got: {output:?}");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("input_length and output_length must be non-negative"),
        "expected the bounded refusal message, got: {text}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains("Total requests"),
        "a refused trace must not render the console report: {text}"
    );
    assert!(
        !out.exists(),
        "a refused trace must not write an analysis artifact"
    );
}

#[test]
fn analyze_trace_negative_output_length_is_refused() {
    let trace = std::env::temp_dir().join("aiperf_at_neg_osl.jsonl");
    std::fs::write(
        &trace,
        "{\"input_length\": 8, \"output_length\": -2, \"hash_ids\": [1]}\n",
    )
    .expect("write negative-length trace");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", trace.to_str().unwrap()])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(output.status.code(), Some(1), "got: {output:?}");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("input_length and output_length must be non-negative"),
        "expected the bounded refusal message, got: {text}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains("Total requests"),
        "a refused trace must not render the console report: {text}"
    );
}

/// Extreme but accepted magnitudes must not overflow the i64 sums: the oracle
/// computes with Python bignums and emits a valid artifact, so the native must
/// stay finite and contract-valid rather than panic (debug) or wrap negative
/// (release) into an `avg_isl` that violates the `ge=0` contract.
#[test]
fn analyze_trace_extreme_lengths_stay_finite() {
    // `[1, 2]` / `[1, 3]` share only hash 1, so each record takes the
    // non-all-repeated branch and the context-length product is computed.
    let trace = std::env::temp_dir().join("aiperf_at_extreme.jsonl");
    std::fs::write(
        &trace,
        format!(
            "{{\"input_length\": {}, \"output_length\": 1, \"hash_ids\": [1, 2]}}\n\
             {{\"input_length\": {}, \"output_length\": 1, \"hash_ids\": [1, 3]}}\n",
            i64::MAX,
            i64::MAX
        ),
    )
    .expect("write extreme-length trace");
    let out = std::env::temp_dir().join("aiperf_at_extreme.json");
    let _ = std::fs::remove_file(&out);

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        trace.to_str().unwrap(),
        "--block-size",
        "512",
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(
        output.status.code(),
        Some(0),
        "extreme lengths are accepted by the oracle: {output:?}"
    );
    // The artifact, not the console table, carries `avg_isl`: asserting on it
    // makes the pin build-mode independent (a release wrap is a finite
    // negative average, not an `inf`).
    let json = std::fs::read_to_string(&out).expect("read the analysis artifact");
    assert!(
        json.contains("\"min_isl\": 9223372036854775807"),
        "the artifact is the real report: {json}"
    );
    assert!(
        !json.contains("\"avg_isl\": -"),
        "the average must not wrap negative: {json}"
    );
    assert!(
        !json.contains("inf") && !json.contains("NaN"),
        "the artifact must stay finite: {json}"
    );
}

/// The context-length product is the other place the oracle's bignum
/// arithmetic can exceed `i64`. Two shared positions times a maximal
/// `--block-size` must produce the oracle's own numbers, not a saturated
/// approximation: the oracle multiplies unbounded Python integers
/// (`prefix_analyzer.py`), so the context length is `2 * i64::MAX`
/// and the unique prompt length is the negative remainder.
#[test]
fn analyze_trace_saturating_context_product_stays_finite() {
    let trace = std::env::temp_dir().join("aiperf_at_saturating.jsonl");
    std::fs::write(
        &trace,
        format!(
            "{{\"input_length\": {}, \"output_length\": 1, \"hash_ids\": [1, 2, 3]}}\n\
             {{\"input_length\": {}, \"output_length\": 1, \"hash_ids\": [1, 2, 4]}}\n",
            i64::MAX,
            i64::MAX
        ),
    )
    .expect("write saturating-product trace");
    let out = std::env::temp_dir().join("aiperf_at_saturating.json");
    let _ = std::fs::remove_file(&out);

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        trace.to_str().unwrap(),
        "--block-size",
        &i64::MAX.to_string(),
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");

    assert_eq!(output.status.code(), Some(0), "got: {output:?}");
    let json = std::fs::read_to_string(&out).expect("read the analysis artifact");
    assert!(
        !json.contains("inf") && !json.contains("NaN"),
        "a saturated context product must stay finite: {json}"
    );
    assert!(
        !json.contains("\"avg_isl\": -"),
        "the average must not wrap negative: {json}"
    );
    // Pin the two stats the product actually feeds. Both traces share the
    // same shape, so every statistic is the single value.
    let artifact: serde_json::Value = serde_json::from_str(&json).expect("parse artifact");
    let context = artifact["context_length_stats"]["mean"]
        .as_f64()
        .expect("context_length_stats.mean");
    let unique = artifact["unique_prompt_length_stats"]["mean"]
        .as_f64()
        .expect("unique_prompt_length_stats.mean");
    let expected_context = 2.0 * i64::MAX as f64;
    let expected_unique = i64::MAX as f64 - expected_context;
    assert_eq!(context, expected_context, "context length: {json}");
    assert_eq!(unique, expected_unique, "unique prompt length: {json}");
    assert!(unique < 0.0, "the oracle's remainder is negative: {json}");
}

#[test]
fn analyze_trace_second_nonnumeric_positional_errors_like_the_oracle() {
    // Oracle: `T other.jsonl` exits 1 with "Invalid value for BLOCK-SIZE:
    // unable to convert ... into int." — and NEVER silently analyzes the
    // second file.
    let bogus = std::env::temp_dir().join("aiperf_at_other.jsonl");
    std::fs::write(
        &bogus,
        "{\"timestamp\": 9, \"input_length\": 1, \"output_length\": 1, \"hash_ids\": [9]}\n",
    )
    .expect("write decoy trace");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", &trace_fixture(), bogus.to_str().unwrap()])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a non-numeric second positional must fail (oracle exit 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Invalid value for BLOCK-SIZE"),
        "expected the oracle's error class, got: {text}"
    );
    assert!(
        !text.contains("Total requests"),
        "the decoy file must never be analyzed: {text}"
    );
}

/// With --block-size AND --output-file both given by keyword, the oracle has no
/// open slot for the positional "256" at all — `Unused Tokens: ['256'].`,
/// exit 1 (witnessed against the pinned oracle).
#[test]
fn analyze_trace_positional_block_size_with_flag_is_rejected() {
    let out = std::env::temp_dir().join("aiperf_at_flagwins.json");
    let _ = std::fs::remove_file(&out);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "256",
        "--block-size",
        "128",
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a positional with no open slot must be rejected (oracle exit 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Unused Tokens") && text.contains("256"),
        "expected the oracle's Unused Tokens error class, got: {text}"
    );
    assert!(
        !out.exists(),
        "no analysis output may be produced for rejected argv"
    );
}

/// Bare form (witnessed): WITHOUT --output-file the positional can
/// still bind to output-file, so the oracle reports the blocked-positional
/// class instead — `Cannot specify token "256" positionally for parameter
/// output-file due to previously specified keyword --block-size. --block-size
/// must either be passed positionally, or "256" must be passed as a keyword
/// to --output-file.`, exit 1.
#[test]
fn analyze_trace_positional_block_size_with_flag_blocked_positional_class() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "256",
        "--block-size",
        "128",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a positional bound past a keyword'd slot must be rejected (oracle exit 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Cannot specify token")
            && text.contains("\"256\"")
            && text.contains("output-file")
            && text.contains("--block-size"),
        "expected the oracle's blocked-positional error class, got: {text}"
    );
}

/// With TWO keyword'd predecessors the oracle
/// names them all as a Python list in DECLARATION order (not argv order) —
/// `due to previously specified keywords ['--input-file', '--block-size']`.
#[test]
fn analyze_trace_two_keyword_slots_list_both_keywords() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        "--block-size",
        "128",
        "--input-file",
        &trace_fixture(),
        "256",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(output.status.code(), Some(1), "got: {output:?}");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("keywords ['--input-file', '--block-size']"),
        "expected the oracle's plural keyword list in declaration order, got: {text}"
    );
}

/// A blocked-positional violation is reported
/// BEFORE any unused-token report — `T 256 789 --block-size 128` names the
/// blocked "256", never the unbindable "789".
#[test]
fn analyze_trace_blocked_positional_precedes_unused_tokens() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "256",
        "789",
        "--block-size",
        "128",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(output.status.code(), Some(1), "got: {output:?}");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Cannot specify token") && text.contains("\"256\""),
        "expected the blocked-positional class to take precedence, got: {text}"
    );
    assert!(
        !text.contains("Unused Tokens"),
        "the unused token must not be reported first, got: {text}"
    );
}

/// With --input-file given by keyword, ANY positional token breaks
/// cyclopts' contiguous chain — the oracle rejects with "Cannot specify token
/// "256" positionally for parameter block-size due to previously specified
/// keyword --input-file", exit 1.
#[test]
fn analyze_trace_positional_after_input_file_flag_is_rejected() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", "--input-file", &trace_fixture(), "256"])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a positional after --input-file must be rejected (oracle exit 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Cannot specify token") && text.contains("256"),
        "expected the oracle's blocked-positional error class, got: {text}"
    );
}

/// The oracle accepts a THIRD positional as OUTPUT-FILE and writes
/// the report there.
#[test]
fn analyze_trace_third_positional_is_output_file() {
    let out = std::env::temp_dir().join("aiperf_at_third.json");
    let _ = std::fs::remove_file(&out);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "512",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the third positional must bind OUTPUT-FILE (oracle exit 0), got: {output:?}"
    );
    let got = std::fs::read_to_string(&out).expect("read third-positional output");
    let golden = std::fs::read_to_string(format!(
        "{}/tests/fixtures/analyze_trace/golden.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("read golden");
    assert_eq!(
        got, golden,
        "block size 512 via the positional form must produce the golden"
    );
}

/// A fourth positional is the oracle's "Unused Tokens" class, exit 1.
#[test]
fn analyze_trace_fourth_positional_is_unused_tokens() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "512",
        "/tmp/at-u1.json",
        "/tmp/at-u2.json",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a fourth positional must be rejected (oracle exit 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("Unused Tokens"),
        "expected the oracle's Unused Tokens class, got: {text}"
    );
}

/// The flag form of a negative block size is
/// refused with a clear error naming the bound; the positional -1 keeps its
/// flag-token rejection; --block-size 0 keeps its oracle-matched behavior.
#[test]
fn analyze_trace_negative_block_size_flag_is_refused() {
    for form in ["--block-size", "--block-size=-1"] {
        let mut args = vec!["analyze-trace".to_string(), trace_fixture()];
        if form.contains('=') {
            args.push(form.to_string());
        } else {
            args.extend([form.to_string(), "-1".to_string()]);
        }
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(&args)
        .output()
        .expect("run native analyze-trace");
        assert_ne!(
            output.status.code(),
            Some(0),
            "{form} must be refused (the Python AIPerf behavior is not ported), got: {output:?}"
        );
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            text.contains("block-size") && text.contains("-1"),
            "expected the bound error naming the value, got: {text}"
        );
    }
}

#[test]
fn analyze_trace_block_size_zero_keeps_oracle_matched_behavior() {
    // The zero case is NOT part of the negatives rejection and must keep working.
    let out = std::env::temp_dir().join("aiperf_at_zero.json");
    let _ = std::fs::remove_file(&out);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "--block-size",
        "0",
        "--output-file",
        out.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(output.status.code(), Some(0), "got: {output:?}");
    assert!(out.exists());
}

#[test]
fn analyze_trace_positional_negative_one_stays_a_flag_rejection() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["analyze-trace", &trace_fixture(), "-1"])
    .output()
    .expect("run native analyze-trace");
    assert_eq!(
        output.status.code(),
        Some(2),
        "a bare -1 stays the unknown-flag usage rejection (documented), got: {output:?}"
    );
}

/// Python AIPerf rejects every repeated flag ("Parameter --X specified
/// multiple times."); the native must never silently last-win — above all not
/// on --input-file, where last-win analyzes the WRONG file.
#[test]
fn analyze_trace_repeated_block_size_flag_is_rejected() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "--block-size",
        "256",
        "--block-size",
        "512",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_ne!(
        output.status.code(),
        Some(0),
        "a repeated --block-size must be rejected (the oracle exits 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("--block-size") && text.contains("multiple times"),
        "expected the repeated-parameter error, got: {text}"
    );
}

#[test]
fn analyze_trace_repeated_input_file_flag_is_rejected_never_silent() {
    let bogus = std::env::temp_dir().join("aiperf_at_repeat.jsonl");
    std::fs::write(
        &bogus,
        "{\"timestamp\": 9, \"input_length\": 1, \"output_length\": 1, \"hash_ids\": [9]}\n",
    )
    .expect("write decoy trace");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        "--input-file",
        &trace_fixture(),
        "--input-file",
        bogus.to_str().unwrap(),
    ])
    .output()
    .expect("run native analyze-trace");
    assert_ne!(
        output.status.code(),
        Some(0),
        "a repeated --input-file must be rejected (the oracle exits 1), got: {output:?}"
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("--input-file") && text.contains("multiple times"),
        "expected the repeated-parameter error, got: {text}"
    );
    assert!(
        !text.contains("Total requests"),
        "the decoy file must never be analyzed: {text}"
    );
}

#[test]
fn analyze_trace_repeated_output_file_flag_is_rejected() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "analyze-trace",
        &trace_fixture(),
        "--output-file",
        "/tmp/a1.json",
        "--output-file",
        "/tmp/a2.json",
    ])
    .output()
    .expect("run native analyze-trace");
    assert_ne!(
        output.status.code(),
        Some(0),
        "a repeated --output-file must be rejected (the oracle exits 1), got: {output:?}"
    );
}
