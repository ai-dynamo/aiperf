// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive the native usage-metric pipeline (ingest → store →
//! projection/summary) over the pinned-oracle usage golden and compare the
//! produced metric values by tag — the per-record usage reads, the count
//! metrics, the derived totals, and the overall cache-read percent.
//!
//! The golden (the `aiperf-core` test fixture
//! `usage_metrics_oracle.json`, captured at
//! `ai-dynamo/aiperf@62510dc2b`) records the oracle's per-field resolutions,
//! per-record metric reads, count-metric reads, and derived reads (totals by
//! tag + the overall cache-read percent division).

use aiperf_core::model::exchange::usage::UsageView;
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::{CATALOG, RecordIngest, TokenCounts, UsageMetrics};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::MetricsAccumulator;
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../../core/tests/model/exchange/fixtures/usage_metrics_oracle.json");
// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

fn fixture() -> Value {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    fixture
}

/// Build the native ingest usage from a payload exactly as the transport
/// layer does (UsageView resolution, one accessor per UsageMetrics field).
fn usage_from(payload: &Value) -> UsageMetrics {
    let Some(view) = UsageView::from_value(payload) else {
        return UsageMetrics::default();
    };
    UsageMetrics {
        prompt_tokens: view.prompt_tokens(),
        completion_tokens: view.completion_tokens(),
        total_tokens: view.total_tokens(),
        reasoning_tokens: view.reasoning_tokens(),
        prompt_audio_tokens: view.prompt_audio_tokens(),
        completion_audio_tokens: view.completion_audio_tokens(),
        accepted_prediction_tokens: view.accepted_prediction_tokens(),
        rejected_prediction_tokens: view.rejected_prediction_tokens(),
        prompt_cache_read_tokens: view.prompt_cache_read_tokens(),
        prompt_cache_write_tokens: view.prompt_cache_write_tokens(),
        prompt_cache_miss_tokens: view.prompt_cache_miss_tokens(),
        tool_use_prompt_tokens: view.tool_use_prompt_tokens(),
        prompt_audio_seconds: view.prompt_audio_seconds(),
    }
}

fn record_with_usage(payload: &Value, seq: i64) -> RecordIngest {
    let start = seq * 1_000_000_000;
    let mut record = RecordIngest::minimal(start, start + 100_000_000, Phase::Profiling);
    // Per-record metrics compute only for records that delivered content.
    record.first_token_ns = Some(start + 1_000_000);
    record.tokens.input = Some(1);
    record.tokens.output = Some(1);
    record.usage = usage_from(payload);
    record
}

#[test]
fn nested_cache_write_aliases_reach_record_projection_and_derived_total() {
    let payloads = [
        (
            serde_json::json!({"prompt_tokens":20,"completion_tokens":4,"prompt_tokens_details":{"created_cache_tokens":0}}),
            Some(0.0),
        ),
        (
            serde_json::json!({"prompt_tokens":20,"completion_tokens":4,"input_tokens_details":{"cache_write_tokens":7}}),
            Some(7.0),
        ),
        (
            serde_json::json!({"prompt_tokens":20,"completion_tokens":4,"prompt_tokens_details":{"created_cache_tokens":13}}),
            Some(13.0),
        ),
        (
            serde_json::json!({"prompt_tokens":20,"completion_tokens":4,"prompt_tokens_details":{"created_cache_tokens":null},"cache_creation_input_tokens":99}),
            None,
        ),
    ];
    let mut accumulator = MetricsAccumulator::new();
    for (seq, (payload, expected)) in (1_i64..).zip(payloads.iter()) {
        let record = record_with_usage(payload, seq);
        let projected = accumulator
            .process_record_and_project_values(&record)
            .unwrap();
        let actual = projected
            .iter()
            .find(|(tag, _)| tag.as_str() == "usage_prompt_cache_write_tokens")
            .and_then(|(_, value)| value.as_f64());
        assert_eq!(actual, *expected, "{payload}");
    }
    let total = CATALOG
        .iter()
        .find(|spec| spec.def.id == "total_usage_prompt_cache_write_tokens")
        .unwrap()
        .tag;
    assert_eq!(accumulator.summarize().finite_value(total), Some(20.0));
}

/// The per-record usage reads: every battery payload's projected per-record
/// metric values match the oracle's field resolution — and the projected
/// usage-key set is exactly the set of present (metric-bearing) fields.
#[test]
fn per_record_usage_metrics_match_oracle_by_tag() {
    let fixture = fixture();
    let rows = fixture["usage_rows"].as_array().unwrap();
    assert_eq!(rows.len(), 11, "every battery case replays");
    let mut seen_ids = Vec::new();
    for row in rows {
        let id = row["id"].as_str().unwrap();
        seen_ids.push(id);
        let mut accumulator = MetricsAccumulator::new();
        let projected = accumulator
            .process_record_and_project_values(&record_with_usage(&row["payload"], 1))
            .expect("a record with any content projects a row");
        for (field, value) in row.as_object().unwrap() {
            if ["id", "payload", "is_empty"].contains(&field.as_str()) {
                continue;
            }
            // `prompt_uncached_tokens` is an intermediate resolution with no
            // per-record metric on either side — not projected.
            if field == "prompt_uncached_tokens" {
                continue;
            }
            // The oracle metric reads the property named by the field; the
            // native tag is `usage_<field>`.
            let tag = format!("usage_{field}");
            let expected = value.as_f64();
            let actual = projected
                .iter()
                .find(|(source, _)| source.as_str() == tag)
                .and_then(|(_, value)| value.as_f64());
            assert_eq!(
                actual, expected,
                "{id}: projected {tag} (native {actual:?} vs oracle {expected:?})"
            );
        }
        // Exact membership: the projected usage_* keys are precisely the
        // present metric-bearing fields (no spurious or missing projections).
        let mut projected_usage_keys: Vec<&str> = projected
            .iter()
            .map(|(tag, _)| tag.as_str())
            .filter(|key| key.starts_with("usage_") && !key.ends_with("_diff_pct"))
            .collect();
        projected_usage_keys.sort_unstable();
        let mut expected_keys: Vec<String> = row
            .as_object()
            .unwrap()
            .keys()
            .filter(|key| !["id", "payload", "is_empty"].contains(&key.as_str()))
            .filter(|key| key.as_str() != "prompt_uncached_tokens")
            .filter(|key| !row[*key].is_null())
            .map(|key| format!("usage_{key}"))
            .collect();
        expected_keys.sort();
        assert_eq!(projected_usage_keys, expected_keys, "{id}: projected keys");
    }
    let mut unique = seen_ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), seen_ids.len(), "duplicate case ids");
}

/// The derived layer: every per-record usage total sums its per-record
/// values, the count totals sum the count reads, and the overall cache-read
/// percent divides the two totals — each compared against the golden's
/// captured value, and each total's catalog binding asserted against the
/// per-record tag the golden names.
#[test]
fn derived_totals_and_cache_read_percent_match_oracle() {
    let fixture = fixture();
    let derived = fixture["derived_reads"].as_array().unwrap();
    assert_eq!(derived.len(), 18, "every derived read replays");

    // Usage totals: two records, each carrying every usage field the
    // golden's derived battery sums (per-record: prompt 10, completion 5,
    // total 15, reasoning 2, prompt-audio 1, completion-audio 1, accepted 1,
    // rejected 1, cache-read 3, cache-write 1, cache-miss 1, tool-use 4,
    // audio-seconds 1.5).
    let payload = serde_json::json!({
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 3, "audio_tokens": 1},
        "completion_tokens_details": {
            "reasoning_tokens": 2,
            "accepted_prediction_tokens": 1,
            "rejected_prediction_tokens": 1,
            "audio_tokens": 1
        },
        "cache_creation_input_tokens": 1,
        "prompt_cache_miss_tokens": 1,
        "toolUsePromptTokenCount": 4,
        "prompt_audio_seconds": 1.5,
    });
    let mut usage_acc = MetricsAccumulator::new();
    for seq in 1..=2 {
        usage_acc.process_record(&record_with_usage(&payload, seq));
    }
    let usage_summary = usage_acc.summarize();
    // Count totals: two records with input=10, output=5, reasoning=2 (the
    // golden's count battery shape).
    let mut count_acc = MetricsAccumulator::new();
    for seq in 1..=2 {
        let mut record = RecordIngest::minimal(
            seq * 1_000_000_000,
            seq * 1_000_000_000 + 100_000_000,
            Phase::Profiling,
        );
        record.first_token_ns = Some(seq * 1_000_000_000 + 1_000_000);
        record.tokens = TokenCounts {
            input: Some(10),
            client_input: Some(10),
            output: Some(5),
            reasoning: Some(2),
            ..TokenCounts::default()
        };
        count_acc.process_record(&record);
    }
    let count_summary = count_acc.summarize();

    // Binding + value for EVERY derived row: the golden names the summed
    // per-record tag; find the native total whose `required` contains it,
    // then compare the summary value (usage totals from the usage
    // accumulator, count totals from the count accumulator).
    for row in derived {
        let metric = row["metric"].as_str().unwrap();
        if metric == "OverallUsagePromptCacheReadPercentMetric" {
            continue; // compared below (a ratio, not a required-tag sum)
        }
        let record_tag = row["reads_tag"].as_str().unwrap();
        let record_spec = CATALOG
            .iter()
            .find(|spec| spec.def.id == record_tag)
            .unwrap_or_else(|| panic!("no catalog spec for {record_tag}"));
        let total_spec = CATALOG
            .iter()
            .find(|spec| {
                spec.def.id.starts_with("total_") && spec.required.contains(&record_spec.tag)
            })
            .unwrap_or_else(|| panic!("{metric}: no total requires {record_tag}"));
        let summary = if record_tag.starts_with("usage_") {
            &usage_summary
        } else {
            &count_summary
        };
        let actual = summary.finite_value(total_spec.tag);
        let expected = row["value"].as_f64().unwrap();
        assert_eq!(
            actual,
            Some(expected),
            "{metric}: total {} (native {actual:?} vs oracle {expected})",
            total_spec.def.id
        );
    }
    // The percent: 6 cache-read over 20 prompt tokens.
    let percent = derived
        .iter()
        .find(|row| row["metric"] == "OverallUsagePromptCacheReadPercentMetric")
        .and_then(|row| row["value"].as_f64())
        .unwrap();
    assert_eq!(
        usage_summary.finite_value(MetricTagId::OverallUsagePromptCacheReadPct),
        Some(percent),
        "overall cache-read percent"
    );
}

/// The count metrics read the record's token counts (client-authoritative
/// by default): compare each case's native result against its golden row.
#[test]
fn count_metrics_match_oracle_reads() {
    let fixture = fixture();
    let cases: Vec<_> = fixture["count_reads"].as_array().unwrap().to_vec();
    assert_eq!(cases.len(), 8, "every count-read case replays");
    let expected = |case: &str, metric: &str| {
        cases
            .iter()
            .find(|row| row["case"] == case && row["metric"] == metric)
            .map(|row| row.get("value").and_then(Value::as_f64))
            .unwrap_or_else(|| panic!("no golden row for {case}/{metric}"))
    };

    for (case, reasoning) in [("full-counts", Some(2)), ("missing-reasoning", None)] {
        let mut accumulator = MetricsAccumulator::new();
        let mut record = RecordIngest::minimal(1_000_000_000, 1_100_000_000, Phase::Profiling);
        record.first_token_ns = Some(1_001_000_000);
        record.tokens = TokenCounts {
            input: Some(10),
            client_input: Some(10),
            output: Some(5),
            reasoning,
            ..TokenCounts::default()
        };
        let projected = accumulator
            .process_record_and_project_values(&record)
            .expect("projected row");
        let at = |tag: &str| {
            projected
                .iter()
                .find(|(source, _)| source.as_str() == tag)
                .and_then(|(_, value)| value.as_f64())
        };
        for (tag, metric) in [
            ("input_sequence_length", "InputSequenceLengthMetric"),
            ("output_sequence_length", "OutputSequenceLengthMetric"),
            ("output_token_count", "OutputTokenCountMetric"),
            ("reasoning_token_count", "ReasoningTokenCountMetric"),
        ] {
            match expected(case, metric) {
                Some(golden) => assert_eq!(at(tag), Some(golden), "{case}/{tag}"),
                // The golden row recorded the oracle's NoMetricValue.
                None => assert_eq!(at(tag), None, "{case}/{tag} must be absent"),
            }
        }
    }
}

#[test]
fn mixed_profile_output_usage_stays_request_local() {
    let chat_payload = serde_json::json!({
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "completion_tokens_details": {
            "reasoning_tokens": 2,
            "accepted_prediction_tokens": 1,
            "rejected_prediction_tokens": 1,
            "audio_tokens": 1
        }
    });
    let embedding_payload = serde_json::json!({
        "prompt_tokens": 7,
        "completion_tokens": 90,
        "total_tokens": 97,
        "completion_tokens_details": {
            "reasoning_tokens": 8,
            "accepted_prediction_tokens": 3,
            "rejected_prediction_tokens": 2,
            "audio_tokens": 4
        }
    });

    let mut accumulator = MetricsAccumulator::new();
    let mut embedding = record_with_usage(&embedding_payload, 1);
    embedding.correlation_id = "chat_embeddings".to_owned();
    embedding.produces_tokens = Some(false);
    embedding.tokens.output = None;
    let projected = accumulator
        .process_record_and_project_values(&embedding)
        .expect("chat_embeddings row");
    let at = |tag: &str| {
        projected
            .iter()
            .find(|(source, _)| source.as_str() == tag)
            .and_then(|(_, value)| value.as_f64())
    };
    assert_eq!(at("usage_prompt_tokens"), Some(7.0));
    for tag in [
        "usage_completion_tokens",
        "usage_total_tokens",
        "usage_reasoning_tokens",
        "usage_completion_audio_tokens",
        "usage_accepted_prediction_tokens",
        "usage_rejected_prediction_tokens",
    ] {
        assert_eq!(at(tag), None, "{tag} leaked from the mixed run union");
    }

    let mut chat = record_with_usage(&chat_payload, 2);
    chat.correlation_id = "chat".to_owned();
    chat.produces_tokens = Some(true);
    accumulator.process_record(&chat);
    let summary = accumulator.summarize();
    for (tag, expected) in [
        (MetricTagId::TotalUsagePromptTokens, 17.0),
        (MetricTagId::TotalUsageCompletionTokens, 5.0),
        (MetricTagId::TotalUsageTotalTokens, 15.0),
        (MetricTagId::TotalUsageReasoningTokens, 2.0),
        (MetricTagId::TotalUsageCompletionAudioTokens, 1.0),
        (MetricTagId::TotalUsageAcceptedPredictionTokens, 1.0),
        (MetricTagId::TotalUsageRejectedPredictionTokens, 1.0),
    ] {
        assert_eq!(
            summary.finite_value(tag),
            Some(expected),
            "{tag:?} must include only the token-producing chat leg"
        );
    }
}
