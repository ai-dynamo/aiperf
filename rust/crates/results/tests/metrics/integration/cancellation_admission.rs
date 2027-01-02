// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cancellation-admission comparison against ai-dynamo/aiperf@62510dc2b2d86a2d7a07be1a4eacdefb03369f89.
//!
//! The oracle validity gates (`RequestRecord.valid` /
//! `ParsedResponseRecord.valid`) check errors, content and timestamps but
//! never reject `cancellation_perf_ns`, and the pipeline routes purely on
//! `record.valid`. Native `Outcome::of_record` classifies `canceled` first
//! and `Outcome::Canceled.is_success()` is false, so
//! success-only metrics are always excluded. Expectations come from executing
//! the oracle, never from the native candidate.

use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::metrics::outcome::Outcome;
use aiperf_core::model::metrics::{Phase, RecordIngest};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::ColumnStore;
use aiperf_results::metrics::store::RaggedSeries;
use serde_json::Value;

fn fixture() -> Value {
    let fixture: Value =
        serde_json::from_str(include_str!("../fixtures/cancellation_admission.json")).unwrap();
    assert_eq!(
        fixture["oracle"]["revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    assert_eq!(fixture["oracle"]["packages"]["numpy"], "2.5.2");
    assert_eq!(fixture["oracle"]["packages"]["crick"], "0.0.8");
    assert_eq!(fixture["oracle"]["packages"]["pydantic"], "2.13.4");
    let hashes = fixture["oracle"]["source_sha256"].as_object().unwrap();
    assert_eq!(hashes.len(), 14, "curated provenance set changed");
    for path in [
        "src/aiperf/common/models/record_models.py",
        "src/aiperf/post_processors/metric_record_processor.py",
        "src/aiperf/transports/aiohttp_client.py",
        "src/aiperf/workers/worker.py",
    ] {
        assert!(hashes.contains_key(path), "missing provenance {path}");
    }
    for hash in hashes.values() {
        let hash = hash.as_str().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }
    // The capture byte-compares every tracked Python source under src/aiperf
    // against the pin (untracked-inclusive cleanliness) and records the whole
    // manifest digest; the pin binds this fixture to that exact tree.
    let tree = &fixture["oracle"]["source_tree"];
    assert_eq!(tree["files"], 1014);
    assert_eq!(
        tree["sha256"],
        "dd7b4b50f737a4f25b2dd7dd35942d3e37c799bde0feb95a9880b6eec64c3397"
    );
    fixture
}

/// Build the native record mirroring one fixture case. The oracle shapes map to
/// native flags as: `was_cancelled` -> `canceled` (terminal classification) with
/// `cancellation_observed_ns` carrying the oracle `cancellation_perf_ns` fact;
/// `has_error` -> `errored`; content -> first-token/last-content timestamps plus
/// an output token count.
fn native_record(case: &Value) -> RecordIngest {
    let mut record = RecordIngest::minimal(100, 200, Phase::Profiling);
    let name = case["name"].as_str().unwrap();
    let has_content = name != "canceled_without_error_no_content";
    if has_content {
        record.first_token_ns = Some(150);
        record.last_content_ns = Some(150);
        record.tokens.output = Some(1);
    }
    record.canceled = case["was_cancelled"].as_bool().unwrap();
    if record.canceled {
        record.cancellation_observed_ns = Some(200);
    }
    record.errored = case["has_error"].as_bool().unwrap();
    if record.errored {
        record.error_details = Some(ErrorDetails::cancelled(
            "Request cancelled by external signal".to_string(),
        ));
    }
    record
}

/// Per-metric admission for the gated shapes: where an error or missing
/// content gates the oracle's validity check, the native store admits exactly
/// what the oracle admitted. Success-only probes come from the pipeline's
/// valid set, the error counter from the error set.
#[test]
fn oracle_cancellation_admission_holds_for_gated_shapes() {
    let fixture = fixture();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        if name == "canceled_without_error" {
            // The divergent shape is pinned separately below.
            continue;
        }
        let record = native_record(case);
        let mut store = ColumnStore::<RaggedSeries>::new();
        let row = store.push_record(&record);
        for (tag, probe) in [
            (
                MetricTagId::RequestCount,
                &case["success_metrics"]["request_count"],
            ),
            (
                MetricTagId::RequestLatency,
                &case["success_metrics"]["request_latency"],
            ),
            (
                MetricTagId::TimeToFirstToken,
                &case["success_metrics"]["time_to_first_token"],
            ),
            (
                MetricTagId::ErrorRequestCount,
                &case["error_metrics"]["error_request_count"],
            ),
        ] {
            let native = store.metric_f64(row, tag);
            if probe["admitted"].as_bool().unwrap() {
                assert_eq!(
                    native,
                    Some(probe["value"].as_f64().unwrap()),
                    "{name}: oracle admitted {tag:?}, native excluded it"
                );
            } else {
                assert_eq!(
                    native, None,
                    "{name}: oracle excluded {tag:?}, native admitted {native:?}"
                );
            }
        }
    }
}

/// Artificial terminal-cancel probe: this pins the oracle's latent validity-gate behavior for a
/// synthetic record carrying `cancellation_perf_ns` with content, valid
/// timestamps and no error. It is NOT producer-reachable — both oracle
/// `cancellation_perf_ns` assignments pair the instant with a
/// `RequestCancellationError`, and a late cancellation that arrives after the
/// request finished records no instant at all. An observed cancellation
/// timestamp is not a terminal classification: an
/// otherwise completed record stays successful. The probe is kept so the
/// oracle's gate behavior stays pinned and a producer change that could make
/// the shape reachable forces a recapture; it is not a product divergence and
/// must not be read as native disagreement on a reachable run.
#[test]
fn canceled_without_error_is_an_artificial_probe() {
    let fixture = fixture();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "canceled_without_error")
        .unwrap();
    // Executed oracle facts at the pin: the shape is valid and admitted.
    assert_eq!(case["parsed_valid"], true);
    assert_eq!(case["was_cancelled"], true);
    assert_eq!(case["has_error"], false);
    assert_eq!(case["routed_set"].as_str().unwrap(), "valid");
    for tag in ["request_count", "request_latency", "time_to_first_token"] {
        assert_eq!(
            case["success_metrics"][tag]["admitted"], true,
            "oracle admission changed at the pin for {tag}; re-run the capture"
        );
    }
    // Native exclusion on the equivalent record.
    let record = native_record(case);
    let mut store = ColumnStore::<RaggedSeries>::new();
    let row = store.push_record(&record);
    assert_eq!(Outcome::of_record(&record), Outcome::Canceled);
    assert_eq!(store.metric_f64(row, MetricTagId::RequestCount), None);
    assert_eq!(store.metric_f64(row, MetricTagId::RequestLatency), None);
    assert_eq!(store.metric_f64(row, MetricTagId::TimeToFirstToken), None);
    assert_eq!(
        store.metric_f64(row, MetricTagId::ErrorRequestCount),
        Some(1.0)
    );
}

/// Reachability pin: the latent-divergence claim rests on
/// the oracle never producing the canceled-without-error shape. The capture
/// pins the producers directly: both `cancellation_perf_ns` assignments in
/// the transport client sit in `except` blocks that also set
/// `record.error`, and the worker credit-cancel path keeps its
/// no-record-emitted guard. Any producer change regenerates the fixture via
/// the source-tree digest and fails these assertions until the admission
/// evidence is recaptured.
#[test]
fn cancellation_producers_are_pinned() {
    let fixture = fixture();
    let client = &fixture["producers"]["src/aiperf/transports/aiohttp_client.py"];
    assert_eq!(client["sites"], 2, "cancellation producer count changed");
    assert_eq!(
        client["all_pair_error"], true,
        "a cancellation_perf_ns producer must pair with an error"
    );
    for site in client["assignments"].as_array().unwrap() {
        assert_eq!(site["pairs_error"], true, "line {}", site["line"]);
        let block = site["block"].as_str().unwrap();
        assert!(block.contains("except "), "line {}", site["line"]);
    }
    assert_eq!(
        fixture["producers"]["src/aiperf/workers/worker.py"]["cancelled_credits_emit_no_record"],
        true,
        "worker credit-cancel path now emits records"
    );
}

/// The terminal classification per shape: cancellation outranks a concurrent
/// error natively while the oracle's gate keys on the error — both exclude the
/// gated shapes from success-only metrics, as pinned above.
#[test]
fn cancellation_classification_is_recorded() {
    let fixture = fixture();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let record = native_record(case);
        let outcome = Outcome::of_record(&record);
        match name {
            "complete" => assert_eq!(outcome, Outcome::Complete, "{name}"),
            "canceled_with_error"
            | "canceled_without_error"
            | "canceled_without_error_no_content" => {
                assert_eq!(outcome, Outcome::Canceled, "{name}")
            }
            other => panic!("unknown case {other}"),
        }
    }
}
