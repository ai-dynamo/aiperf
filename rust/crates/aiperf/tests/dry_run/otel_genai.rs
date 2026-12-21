// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dry-run profile proof for OTLP GenAI recorded graph input: the
//! ordinary CLI `--osl` distribution shape (mean/stddev) prepares through the
//! otel_genai adapter and lands as the deterministic expected-value fallback
//! for spans without recorded output usage. `--graph-format` and
//! `--custom-dataset-type` both lower to the dataset `format` field, so the
//! fixture prepares identically through either spelling.

use crate::common;

use common::{Artifacts, assert_credits_balanced, assert_request_count};

/// The checked-in fixture's single executable LLM span carries no recorded
/// output usage, so the harness's default `--output-tokens-mean 4
/// --output-tokens-stddev 0` becomes the request fallback: the constant
/// control resolves to the expected value 4.
#[test]
fn otel_genai_cli_osl_mean_stddev_prepares_with_expected_value_default() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/graph_tools/collapsed-replay.otel.json");
    let fixture = fixture.to_str().expect("UTF-8 OTLP fixture path");
    // File/trace datasets reject the harness's default synthetic ISL flags
    // (see `run_without_synthetic_input_tokens` in common.rs).
    let run = common::run_without_synthetic_input_tokens(&[
        "--graph-format",
        "otel_genai",
        "--input-file",
        fixture,
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
    ]);
    run.assert_success();
    assert_request_count(&run, 1, "the fixture's one executable LLM span")
        .expect("the OTLP request executes");
    assert_credits_balanced(&run).expect("graph credits balance");
    let output_lengths = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| Artifacts::metric(record, "output_sequence_length") as u64)
        .collect::<Vec<_>>();
    assert_eq!(
        output_lengths,
        [4],
        "the mean/stddev osl lands as the deterministic expected-value default"
    );
}

/// The sibling spelling reaches the same adapter through the real binary.
///
/// `--custom-dataset-type` and `--graph-format` author the same dataset
/// `format` field and are mutually exclusive, so a built-in graph format must
/// prepare identically through either spelling.
#[test]
fn otel_genai_cli_custom_dataset_type_spelling_prepares_identically() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/graph_tools/collapsed-replay.otel.json");
    let fixture = fixture.to_str().expect("UTF-8 OTLP fixture path");
    let run = common::run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "otel_genai",
        "--input-file",
        fixture,
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
    ]);
    run.assert_success();
    assert_request_count(&run, 1, "the fixture's one executable LLM span")
        .expect("the OTLP request executes");
    assert_credits_balanced(&run).expect("graph credits balance");
    let output_lengths = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| Artifacts::metric(record, "output_sequence_length") as u64)
        .collect::<Vec<_>>();
    assert_eq!(
        output_lengths,
        [4],
        "the same expected-value fallback applies through either spelling"
    );
}
