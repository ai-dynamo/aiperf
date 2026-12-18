// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

const WORKERS_MAX: u32 = 1;
const CONCURRENCY: u32 = 2;
const REQUEST_COUNT: u32 = 10;
const UI: &str = "simple";

const USAGE_METRIC_TAGS: [&str; 3] = [
    "usage_prompt_tokens",
    "usage_completion_tokens",
    "usage_total_tokens",
];

const USAGE_METRIC_CSV_NAMES: [&str; 3] = [
    "Usage Prompt Tokens",
    "Usage Completion Tokens",
    "Usage Total Tokens",
];

const COMPLETION_USAGE_METRICS: [(&str, &str); 5] = [
    ("output_sequence_length", "Output Sequence Length"),
    ("usage_completion_tokens", "Usage Completion Tokens"),
    (
        "total_usage_completion_tokens",
        "Total Usage Completion Tokens",
    ),
    (
        "usage_completion_tokens_diff_pct",
        "Usage Completion Diff %",
    ),
    ("usage_discrepancy_count", "Usage Discrepancy Count"),
];

fn metric_cell_matches(cell: &str, header: &str) -> bool {
    let cell = cell.trim().trim_matches('"').trim();
    cell == header || cell.starts_with(&format!("{header} ("))
}

fn csv_has_metric(csv: &str, header: &str) -> bool {
    csv.lines().any(|row| {
        row.split(',')
            .next()
            .is_some_and(|cell| metric_cell_matches(cell, header))
    })
}

fn console_has_metric(console: &str, header: &str) -> bool {
    console.lines().any(|line| {
        line.split(['│', '┃'])
            .nth(1)
            .is_some_and(|cell| metric_cell_matches(cell, header))
    })
}

fn record_metric_keys(record: &serde_json::Value) -> Vec<String> {
    record
        .get("metrics")
        .and_then(|m| m.as_object())
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

async fn usage_metrics_in_exports(endpoint_type: &str, model: &str) {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {model} --url {} --endpoint-type {endpoint_type} \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));

    assert_eq!(r.exit_code, 0);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);

    let json_data = r.artifacts.json();
    if let Some(obj) = json_data.as_object() {
        let found_metrics: Vec<&str> = USAGE_METRIC_TAGS
            .iter()
            .filter(|m| {
                obj.get(**m)
                    .map(|v| !v.is_null() && !is_falsy(v))
                    .unwrap_or(false)
            })
            .copied()
            .collect();
        assert!(!found_metrics.is_empty());
    }

    let csv_content = r.artifacts.csv();
    if !csv_content.is_empty() {
        let usage_cols: Vec<&str> = USAGE_METRIC_CSV_NAMES
            .iter()
            .filter(|col| csv_content.contains(**col))
            .copied()
            .collect();
        assert!(!usage_cols.is_empty());
    }

    let jsonl = r.artifacts.jsonl();
    if !jsonl.is_empty() {
        let records_with_usage: Vec<&serde_json::Value> = jsonl
            .iter()
            .filter(|record| {
                record_metric_keys(record)
                    .iter()
                    .any(|k| k.starts_with("usage_"))
            })
            .collect();
        assert!(!records_with_usage.is_empty());
    }
}

/// Matches the export contract that excludes null, zero, and empty metrics.
fn is_falsy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => true,
        serde_json::Value::Bool(b) => !b,
        serde_json::Value::Number(n) => n.as_f64().map(|f| f == 0.0).unwrap_or(false),
        serde_json::Value::String(s) => s.is_empty(),
        serde_json::Value::Array(a) => a.is_empty(),
        serde_json::Value::Object(o) => o.is_empty(),
    }
}

#[tokio::test]
async fn test_usage_metrics_in_exports_chat() {
    usage_metrics_in_exports("chat", "openai/gpt-oss-120b").await;
}

#[tokio::test]
async fn test_usage_metrics_in_exports_completions() {
    usage_metrics_in_exports("completions", "openai/gpt-oss-120b").await;
}

#[tokio::test]
async fn test_streaming_usage_passthrough() {
    let h = AIPerfHarness::new().await;
    // `--osl 512` must exceed the mock's default reasoning allocation (250
    // tokens, leaving 512 - 250 = 262 content tokens): with the default
    // synthetic OSL of 128, a reasoning model's entire output budget is
    // reasoning content, the visible output text is empty, and
    // `output_token_count` is contractually absent from the record — so no
    // record could carry both metric families.
    let r = h.run(&format!(
        "--model Qwen/Qwen2.5-32B-Instruct --url {} --endpoint-type chat --streaming \
         --extra-inputs '{{\"stream_options\": {{\"include_usage\": true}}}}' \
         --osl 512 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));

    assert_eq!(
        r.exit_code, 0,
        "streaming usage run failed:\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert_streaming_arrival_metrics_present(&r.artifacts);

    let jsonl = r.artifacts.jsonl();
    let records_with_both: Vec<&serde_json::Value> = jsonl
        .iter()
        .filter(|record| {
            let keys = record_metric_keys(record);
            keys.iter().any(|k| k == "output_token_count")
                && keys.iter().any(|k| k.starts_with("usage_"))
        })
        .collect();
    assert!(!records_with_both.is_empty());

    let summary = r.artifacts.json();
    for (tag, _) in COMPLETION_USAGE_METRICS {
        assert!(
            summary.get(tag).is_some_and(|value| !value.is_null()),
            "the generative control retains {tag}: {summary}"
        );
    }
    let csv = r.artifacts.csv();
    let console = std::fs::read_to_string(
        r.artifacts
            .find_file("**/profile_export_console.txt")
            .expect("profile console export"),
    )
    .unwrap();
    for header in [
        "Output Sequence Length",
        "Usage Completion Tokens",
        "Total Usage Completion Tokens",
    ] {
        assert!(
            csv_has_metric(&csv, header),
            "streaming chat CSV retains exact {header} row:\n{csv}"
        );
        assert!(
            console_has_metric(&console, header),
            "streaming chat console retains exact {header} row:\n{console}"
        );
    }
}

/// Upstream f6212f9b: usage on a response does not make completion-token
/// metrics meaningful for an endpoint that cannot generate tokens.
/// Embeddings and rankings discard parsed usage, so their raw responses pin
/// dependency/OSL gating; image generation additionally proves usage ingestion
/// with prompt-side summary and export controls.
#[tokio::test]
async fn test_non_token_endpoints_omit_completion_usage_metrics() {
    for (endpoint_type, model, endpoint_args) in [
        (
            "image_generation",
            "black-forest-labs/FLUX.1-dev",
            "--synthetic-input-tokens-mean 16 --synthetic-input-tokens-stddev 0",
        ),
        (
            "embeddings",
            "nomic-ai/nomic-embed-text-v1.5",
            "--synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0",
        ),
        (
            "nim_rankings",
            "test-reranker",
            "--rankings-passages-mean 2 --rankings-passages-stddev 0 \
             --rankings-passages-prompt-token-mean 8 --rankings-passages-prompt-token-stddev 0 \
             --rankings-query-prompt-token-mean 4 --rankings-query-prompt-token-stddev 0",
        ),
    ] {
        let h = AIPerfHarness::new().await;
        let r = h.run(&format!(
            "--model {model} --url {} --endpoint-type {endpoint_type} {endpoint_args} \
             --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
             --no-server-metrics --no-gpu-telemetry --export-level raw --ui simple",
            h.mock.url
        ));
        assert!(
            r.success(),
            "{endpoint_type} run failed:\nstdout:\n{}\nstderr:\n{}",
            r.stdout,
            r.stderr
        );

        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), 2, "{endpoint_type} raw-record witness");
        for record in &raw {
            let response = record["responses"]
                .as_array()
                .and_then(|responses| responses.last())
                .unwrap_or_else(|| panic!("{endpoint_type} response missing: {record}"));
            let wire: serde_json::Value = serde_json::from_str(
                response["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{endpoint_type} response text missing: {record}")),
            )
            .unwrap_or_else(|error| panic!("{endpoint_type} response JSON: {error}"));
            assert!(
                wire["usage"]["completion_tokens"].is_number(),
                "{endpoint_type} must exercise a usage-bearing response: {wire}"
            );
        }

        let summary = r.artifacts.json();
        let csv = r.artifacts.csv();
        let console = std::fs::read_to_string(
            r.artifacts
                .find_file("**/profile_export_console.txt")
                .expect("profile console export"),
        )
        .unwrap();
        if endpoint_type == "image_generation" {
            assert!(
                summary
                    .get("usage_prompt_tokens")
                    .is_some_and(|value| !value.is_null()),
                "image generation proves parsed usage ingestion: {summary}"
            );
            assert!(
                csv_has_metric(&csv, "Usage Prompt Tokens"),
                "image generation CSV retains exact prompt-usage row:\n{csv}"
            );
            assert!(
                console_has_metric(&console, "Usage Prompt Tokens"),
                "image generation console retains exact prompt-usage row:\n{console}"
            );
        }
        for (tag, header) in COMPLETION_USAGE_METRICS {
            assert!(
                summary.get(tag).is_none(),
                "{endpoint_type} summary omits {tag}: {summary}"
            );
            assert!(
                !csv_has_metric(&csv, header),
                "{endpoint_type} CSV omits exact {header} row:\n{csv}"
            );
            assert!(
                !console_has_metric(&console, header),
                "{endpoint_type} console omits exact {header} row:\n{console}"
            );
        }
    }
}
