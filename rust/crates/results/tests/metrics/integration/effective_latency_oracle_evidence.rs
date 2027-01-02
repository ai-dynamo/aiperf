// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Paired evidence: the store-derived `effective_latency` base population.
//!
//! Consumes the records and selected derived values in
//! `tests/metrics/fixtures/python_latency_effective_cells.json` (captured from
//! the Python oracle at pin 62510dc2b2d86a2d7a07be1a4eacdefb03369f89; the
//! source golden sha256 is recorded in the fixture's provenance block). The fixture carries the oracle's
//! captured `derived` values for the same records, so this test pairs the raw
//! oracle output with the native accumulation output cell by cell instead of
//! asserting the mask through unit expectations.
//!
//! Contract: the oracle success-masks the
//! `effective_latency` base population while `adj_effective_latency` inflates
//! the success population with one `+inf` per unsuccessful admitted record;
//! native applies the same mask at aggregation.
//!
//! The oracle's `cancelled` fixture
//! flag is its `was_cancelled` observation (`cancellation_perf_ns`), not a
//! terminal classification. A cancellation-observed timestamp never makes an
//! otherwise completed request unsuccessful; the fixture row's terminal facts
//! (no error, content, valid timestamps) decide Completed. The artificial
//! terminal-`Canceled` shape stays separately labelled in
//! `cancellation_admission.rs`; it is not producer-reachable and is not a
//! product divergence.

use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::accumulator::MetricResult;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::ingest::{RecordIngest, TokenCounts};
use aiperf_core::model::metrics::outcome::Outcome;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::MetricsAccumulator;
use serde_json::Value;

fn cells() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/metrics/fixtures/python_latency_effective_cells.json"
    )))
    .expect("effective-latency cells fixture is valid JSON")
}

/// Rebuild the native record from the fixture's shared input block, exactly as
/// the parity harness does.
fn build_ingest(input: &Value) -> RecordIngest {
    let start = input["start_ns"].as_i64().expect("start_ns");
    let frames = input["frames"].as_array().expect("frames");
    let last_frame = frames.last().map(|frame| frame["at_ns"].as_i64().unwrap());
    let end = input["end_ns"]
        .as_i64()
        .unwrap_or_else(|| last_frame.unwrap_or(start));
    let mut record = RecordIngest::minimal(start, end, Phase::Profiling);
    let content: Vec<i64> = frames
        .iter()
        .filter(|frame| frame["content"].as_bool().unwrap())
        .map(|frame| frame["at_ns"].as_i64().unwrap())
        .collect();
    if !content.is_empty() {
        record.set_token_arrivals(&content);
        record.last_content_ns = content.last().copied();
    }
    record.tokens = TokenCounts {
        input: input["input_tokens"].as_u64(),
        output: input["output_tokens"].as_u64(),
        reasoning: input["reasoning_tokens"].as_u64(),
        first_content_chunk_tokens: input["first_content_chunk_tokens"].as_u64(),
        ..TokenCounts::default()
    };
    record.errored = input["error"].as_bool().unwrap();
    // `cancelled` is the oracle's `was_cancelled` observation, not a
    // terminal classification. The generator anchors that synthetic instant at
    // the last content frame (`cancellation_perf_ns = frames[-1].at_ns`). The terminal facts must
    // justify Completed — no error, at least one content frame, and valid
    // start/end — or the fixture does not model this case, so fail rather
    // than coerce it.
    let cancelled = input["cancelled"].as_bool().unwrap();
    record.canceled = false;
    if cancelled {
        assert!(
            !record.errored,
            "a cancellation-observed fixture row must not carry an error"
        );
        assert!(
            !content.is_empty(),
            "a cancellation-observed fixture row must have content"
        );
        assert!(
            end > start,
            "a cancellation-observed fixture row must have valid terminal timestamps"
        );
        record.cancellation_observed_ns = last_frame;
    }
    if let Some(offset) = input["admit_offset_ns"].as_i64() {
        record.admit_ns = Some(start - offset);
    }
    record
}

fn run_capabilities(streaming: bool) -> Capabilities {
    let all = MetricsConfig::default().run_capabilities;
    if streaming {
        all
    } else {
        all & !Capabilities::STREAMING
    }
}

fn distribution_json(result: Option<&MetricResult>) -> Value {
    match result.and_then(MetricResult::distribution) {
        Some(stats) => serde_json::to_value(stats).expect("distribution serializes"),
        None => Value::Null,
    }
}

#[test]
fn effective_latency_cells_match_pinned_oracle() {
    let fixture = cells();
    assert_eq!(
        fixture["provenance"]["oracle_revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    assert_eq!(
        fixture["provenance"]["source_golden_sha256"],
        "ec41c94e995fbe8a391c8bf763b8cec0732e6e1d1b04f02355ac1c59dd43b1a6"
    );

    let mut matched_cells = 0_u32;

    for cell in fixture["cells"].as_array().expect("cells") {
        let name = cell["name"].as_str().expect("cell name");
        let streaming = cell["run"].as_str() == Some("streaming_chat");
        let mut accumulator = MetricsAccumulator::new();
        for record in cell["records"].as_array().expect("records") {
            accumulator.process_record_unindexed_with_run_capabilities(
                &build_ingest(record),
                run_capabilities(streaming),
            );
        }
        let summary = accumulator.summarize();
        let native_effective = distribution_json(summary.result(MetricTagId::EffectiveLatency));
        let native_adjusted = distribution_json(summary.result_map().get("adj_effective_latency"));
        let oracle_effective = cell["oracle"]["derived"]["effective_latency"].clone();
        let oracle_adjusted = cell["oracle"]["derived"]["adj_effective_latency"].clone();

        // Raw paired output, retained in `--nocapture` runs as the receipt.
        println!(
            "EFFECTIVE-LATENCY-CASE {name} native_effective={native_effective} \
             oracle_effective={oracle_effective} native_adj={native_adjusted} \
             oracle_adj={oracle_adjusted}"
        );

        if name == "cancelled_no_error" {
            // The observed cancellation instant is independent of the
            // terminal outcome. These rows completed (no error, content, valid
            // timestamps), so the observation must not classify them
            // `Outcome::Canceled`.
            for record in cell["records"].as_array().expect("records") {
                let ingest = build_ingest(record);
                if ingest.cancellation_observed_ns.is_some() {
                    // The observation carries the captured instant (the
                    // generator anchors it at the last content frame); it is
                    // not a terminal fact.
                    let expected = record["frames"]
                        .as_array()
                        .and_then(|frames| frames.last())
                        .and_then(|frame| frame["at_ns"].as_i64());
                    assert_eq!(
                        ingest.cancellation_observed_ns, expected,
                        "the observation must carry the captured instant"
                    );
                    assert_eq!(
                        Outcome::of_record(&ingest),
                        Outcome::Complete,
                        "a cancellation observation on a completed record is success"
                    );
                }
            }
            assert!(
                oracle_adjusted.is_null(),
                "cancelled_no_error: the pin emits no adjusted band"
            );
        }

        compare_distribution(
            &native_effective,
            &oracle_effective,
            &format!("{name} effective_latency"),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        compare_distribution(
            &native_adjusted,
            &oracle_adjusted,
            &format!("{name} adj_effective_latency"),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        matched_cells += 1;
    }

    // Every fixture cell is compared strictly, including the
    // cancellation-observed completed row. The artificial terminal-
    // `Canceled` shape is not producer-reachable and remains separately
    // labelled in `cancellation_admission.rs`; it is not exercised here.
    assert_eq!(
        fixture["cells"].as_array().expect("cells").len(),
        matched_cells as usize,
        "every fixture cell must be compared"
    );
    assert_eq!(matched_cells, 7, "matched cells");
}

/// Negative control: the comparison must fail on any unexpected drift, so a
/// green run cannot hide a changed native value behind an excepted cell.
#[test]
fn comparison_rejects_unexpected_drift() {
    let native = serde_json::json!({
        "tag": "effective_latency", "avg": 17.0, "min": 12.0, "max": 23.0,
        "std": 4.546060565661952, "sum": 51.0, "count": 3,
        "percentiles": {"1": 12.08, "50": 16.0, "99": 22.86}
    });
    let oracle = serde_json::json!({
        "avg": 17.0, "min": 12.0, "max": 23.0,
        "std": 4.546060565661952, "sum": 51.0, "count": 3,
        "p1": 12.08, "p50": 16.0, "p99": 22.86
    });
    compare_distribution(&native, &oracle, "control").expect("matching control passes");
    let mut drifted = oracle.clone();
    drifted["count"] = serde_json::json!(4);
    assert!(
        compare_distribution(&native, &drifted, "control").is_err(),
        "a drifted count must be rejected"
    );

    // Sentinel mapping is per-field and sign-exact. A null that the oracle does
    // NOT name in `nonfinite_fields` is absence, so a native `+inf` must fail.
    let mut absent_max = oracle.clone();
    absent_max["max"] = Value::Null;
    let mut native_inf = native.clone();
    native_inf["max"] = serde_json::json!("+inf");
    assert!(
        compare_distribution(&native_inf, &absent_max, "control").is_err(),
        "an unnamed null must not accept a native +inf"
    );
    // A field named in `nonfinite_fields` accepts only the +inf sentinel.
    let mut named_max = absent_max.clone();
    named_max["nonfinite_fields"] = serde_json::json!(["max"]);
    assert!(
        compare_distribution(&native, &named_max, "control").is_err(),
        "a +inf-named field must reject a finite native value"
    );
    assert!(
        compare_distribution(&native_inf, &named_max, "control").is_ok(),
        "a +inf-named field must accept the +inf sentinel"
    );
}

/// Relative budget the parity harness uses for derived bands.
const TOLERANCE: f64 = 1e-12;

/// Compare one distribution strictly: count exact, every value finite within
/// the harness tolerance, `+inf` matched as the string sentinel, absence
/// matched as absence, and the percentile set required on both sides.
fn compare_distribution(native: &Value, oracle: &Value, context: &str) -> Result<(), String> {
    if native.is_null() || oracle.is_null() {
        return if native.is_null() && oracle.is_null() {
            Ok(())
        } else {
            Err(format!("{context}: native={native} oracle={oracle}"))
        };
    }
    if native["count"].as_u64() != oracle["count"].as_u64() {
        return Err(format!(
            "{context}: count native={} oracle={}",
            native["count"], oracle["count"]
        ));
    }
    for (field, key) in [
        ("min", "min"),
        ("max", "max"),
        ("sum", "sum"),
        ("avg", "avg"),
    ] {
        compare_field(&native[field], oracle, key, field, context)?;
    }
    // Native `std` is an Option and the oracle omits it for +inf bands.
    match (native["std"].as_f64(), oracle["std"].as_f64()) {
        (Some(actual), Some(expected)) => {
            let limit = TOLERANCE * expected.abs().max(1.0);
            if !actual.is_finite() || (actual - expected).abs() > limit {
                return Err(format!("{context}: std native={actual} oracle={expected}"));
            }
        }
        (None, None) => {}
        (actual, expected) => {
            return Err(format!(
                "{context}: std presence native={actual:?} oracle={expected:?}"
            ));
        }
    }
    for percentile in [1_u32, 5, 10, 25, 50, 75, 90, 95, 99] {
        let key = percentile.to_string();
        let native_value = &native["percentiles"][key.as_str()];
        let label = format!("p{percentile}");
        compare_field(native_value, oracle, &label, &label, context)?;
    }
    Ok(())
}

/// The oracle emits `null` for a `+inf` field and names it in
/// `nonfinite_fields`; native emits the `+inf` string sentinel.
fn compare_field(
    native: &Value,
    oracle_root: &Value,
    oracle_key: &str,
    label: &str,
    context: &str,
) -> Result<(), String> {
    let nonfinite = oracle_root["nonfinite_fields"]
        .as_array()
        .is_some_and(|fields| {
            fields
                .iter()
                .any(|field| field.as_str() == Some(oracle_key))
        });
    if nonfinite {
        return if native == &Value::String("+inf".to_owned()) {
            Ok(())
        } else {
            Err(format!("{context} {label}: oracle +inf, native={native:?}"))
        };
    }
    compare_value(native, &oracle_root[oracle_key], context, label)
}

fn compare_value(native: &Value, oracle: &Value, context: &str, field: &str) -> Result<(), String> {
    match (native, oracle) {
        (Value::Null, Value::Null) => Ok(()),
        (Value::String(actual), Value::String(expected)) if actual == expected => Ok(()),
        (actual, expected) => match (actual.as_f64(), expected.as_f64()) {
            (Some(actual), Some(expected)) => {
                let limit = TOLERANCE * expected.abs().max(1.0);
                if actual.is_finite() && (actual - expected).abs() <= limit {
                    Ok(())
                } else {
                    Err(format!(
                        "{context} {field}: native={actual} oracle={expected}"
                    ))
                }
            }
            _ => Err(format!(
                "{context} {field}: native={actual:?} oracle={expected:?}"
            )),
        },
    }
}
