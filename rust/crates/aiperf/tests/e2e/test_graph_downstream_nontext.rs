// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Witness pair: ordinary graph downstream consumption of a
//! known non-text-only producer output.
//!
//! GUARDED CONTRACT (both arms must satisfy): a two-turn `dag_jsonl` chain on
//! a `chat_embeddings` endpoint refuses BEFORE the producer's inference
//! dispatch — the producer's embedding output is spliced into the
//! successor's rendered message history while the selected endpoint declares
//! non-text-only output, so the run fails with a bounded error naming
//! node/channel/endpoint and no inference POST reaches the mock. The
//! terminal case (embedding output with no downstream consumer) succeeds
//! with the raw vectors preserved in the raw export.
//!
//! Refusal is asserted only alongside the exact zero-POST capture evidence,
//! never as a substitute for it. No vector-to-text semantics are invented
//! anywhere; mixed, streaming, unknown-endpoint, and count/timing-only
//! consumption stay out of scope.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use aiperf_mock_server::request::capture::RequestCapture;
use serde_json::Value;

/// Two-turn single-session chain: turn 2 splices turn 1's (vector) output.
const CHAIN_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/embedding_chain.dag.jsonl"
);

/// Two single-turn sessions: embedding output is terminal in both.
const TERMINAL_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/embedding_terminal.dag.jsonl"
);

/// chat_embeddings POSTs its messages-array body to the mock's dedicated
/// chat-shaped route (the descriptor default `/v1/embeddings` is overridden;
/// same override as test_chat_embeddings_endpoint.rs).
const EMBED_ROUTE: &str = "/v1/chat/embeddings";

fn args(url: &str, input: &str, conversations: usize) -> String {
    format!(
        "--model test-model --url {url} --endpoint-type chat_embeddings \
         --endpoint {EMBED_ROUTE} --input-file {input} \
         --custom-dataset-type dag_jsonl --num-conversations {conversations} \
         --concurrency 1 --workers-max 1 --random-seed 7 --tokenizer builtin \
         --export-level raw --ui simple"
    )
}

/// Both explicit switch arms; no proxies on the loopback mock. The switches
/// alone do not prove structural executor selection — they are run arms,
/// not evidence of flat/general routing.
fn arm_env(flat_disabled: &str) -> [(&'static str, &str); 2] {
    [
        ("AIPERF_DISABLE_FLATGRAPH", flat_disabled),
        ("NO_PROXY", "*"),
    ]
}

/// One arm's captured evidence: run outcome, bounded inference captures, the
/// raw export rows, and the metric records.
struct ArmEvidence {
    label: String,
    captures: Vec<RequestCapture>,
    raw: Vec<Value>,
    records: Vec<Value>,
}

/// A raw export row's response body, strictly: the row must carry exactly the
/// text projection and that text must parse as JSON (the mock's embedding
/// envelope). No tolerant fallback to any other shape.
fn response_json(row: &Value, label: &str) -> Value {
    let text = row["responses"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: raw response must carry a text body: {row}"));
    serde_json::from_str(text)
        .unwrap_or_else(|error| panic!("{label}: response text must parse as JSON: {error}"))
}

/// The request id a raw or metric record carries (both serialize it at
/// metadata.x_request_id).
fn row_request_id(row: &Value) -> &str {
    row["metadata"]["x_request_id"]
        .as_str()
        .expect("record must carry an x_request_id string")
}

/// Exact capture/raw/metric-record bijection on the client-stamped
/// x-request-id: unique on every side, equal counts, mutually matched.
fn assert_identity_bijection(evidence: &ArmEvidence) {
    let label = &evidence.label;
    let capture_ids: Vec<String> = evidence
        .captures
        .iter()
        .map(|capture| {
            capture
                .header("x-request-id")
                .map(|value| String::from_utf8_lossy(value).into_owned())
                .unwrap_or_default()
        })
        .collect();
    let raw_ids: Vec<String> = evidence
        .raw
        .iter()
        .map(|row| row_request_id(row).to_owned())
        .collect();
    let metric_ids: Vec<String> = evidence
        .records
        .iter()
        .map(|row| row_request_id(row).to_owned())
        .collect();
    for (kind, ids) in [
        ("capture", &capture_ids),
        ("raw", &raw_ids),
        ("metric", &metric_ids),
    ] {
        let mut unique = std::collections::BTreeSet::new();
        for id in ids {
            assert!(
                unique.insert(id),
                "{label}: duplicate {kind} x-request-id {id}"
            );
        }
    }
    assert_eq!(
        capture_ids.len(),
        raw_ids.len(),
        "{label}: captures and raw records must biject"
    );
    assert_eq!(
        capture_ids.len(),
        metric_ids.len(),
        "{label}: captures and metric records must biject"
    );
    for id in &capture_ids {
        assert!(
            raw_ids.iter().any(|raw| raw == id),
            "{label}: captured request {id} must join a raw record"
        );
        assert!(
            metric_ids.iter().any(|metric| metric == id),
            "{label}: captured request {id} must join a metric record"
        );
    }
    for id in &raw_ids {
        assert!(
            capture_ids.iter().any(|capture| capture == id),
            "{label}: raw record {id} must join a capture"
        );
    }
}

fn run_arm(h: &AIPerfHarness, input: &str, conversations: usize, label: &str) -> ArmEvidence {
    let result = h.run_env_in(
        &args(&h.mock.url, input, conversations),
        label,
        &arm_env(if label == "flat" { "0" } else { "1" }),
    );
    assert!(
        result.success(),
        "{label} arm profile failed:\n{}",
        result.stderr
    );
    let raw = result.artifacts.raw_records();
    let records = result.artifacts.jsonl();
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == EMBED_ROUTE && capture.method == "POST")
        .collect();
    // Bounded wire witness for independent inspection: each actual captured
    // request with its raw/metric join identity and the joined raw response
    // body (synthetic fixture content only; no auth or environment data).
    for capture in &captures {
        let request_id = capture
            .header("x-request-id")
            .map(|value| String::from_utf8_lossy(value).into_owned())
            .unwrap_or_else(|| "<missing>".to_owned());
        let raw_row = raw
            .iter()
            .find(|row| row["metadata"]["x_request_id"].as_str() == Some(request_id.as_str()));
        let metric_joined = records
            .iter()
            .any(|row| row["metadata"]["x_request_id"].as_str() == Some(request_id.as_str()));
        let response = raw_row
            .map(|row| row["responses"][0]["text"].clone())
            .unwrap_or(Value::Null);
        eprintln!(
            "wire-witness[{label}] route={} x-request-id={} raw-joined={} metric-joined={} \
             body={} response={}",
            capture.route,
            request_id,
            raw_row.is_some(),
            metric_joined,
            String::from_utf8_lossy(&capture.body),
            response
        );
    }
    ArmEvidence {
        label: label.to_owned(),
        captures,
        raw,
        records,
    }
}

/// Consumed case, guarded: the producer's `chat_embeddings` output is
/// spliced into the successor's rendered message history while the selected
/// endpoint declares non-text-only output, so BOTH arms must refuse the run
/// BEFORE the producer's inference dispatch — a bounded error naming
/// node/channel/endpoint, and no offending inference POST (neither the
/// refused producer nor a downstream prefix-only successor) reaches the
/// mock. A pre-dispatch refusal manufactures no per-request metric/raw rows;
/// the refusal evidence is the run failure, the retained diagnostic, and the
/// empty route capture.
#[tokio::test]
async fn consumed_chat_embedding_output_refuses_before_inference() {
    for label in ["flat", "full"] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            request_capture_capacity: 16,
            ..MockServerConfig::default()
        })
        .await;
        let result = h.run_env_in(
            &args(&h.mock.url, CHAIN_FIXTURE, 1),
            label,
            &arm_env(if label == "flat" { "0" } else { "1" }),
        );
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == EMBED_ROUTE && capture.method == "POST")
            .collect();
        assert!(
            !result.success(),
            "{label}: a consumed chat_embeddings output must refuse the run:\n{}",
            result.output()
        );
        assert!(
            captures.is_empty(),
            "{label}: no graph inference POST may fire — neither the refused producer nor a \
             downstream prefix-only successor: {:?}",
            captures
                .iter()
                .map(|capture| String::from_utf8_lossy(&capture.body).into_owned())
                .collect::<Vec<_>>()
        );
        let diagnostic = refusal_diagnostics(&result);
        for named in ["n00000000", "reply_00000000", "chat_embeddings"] {
            assert!(
                diagnostic.contains(named),
                "{label}: the refusal must name {named:?}: {diagnostic}"
            );
        }
        assert!(
            diagnostic.contains("no text or token output"),
            "{label}: the refusal must state the unsupported consumption: {diagnostic}"
        );
    }
}

/// Run output plus the retained native log, for refusal diagnostics.
fn refusal_diagnostics(result: &RunResult) -> String {
    let mut text = result.output();
    if let Some(path) = result.artifacts.find_file("**/aiperf.log")
        && let Ok(bytes) = std::fs::read(&path)
    {
        text.push_str(&String::from_utf8_lossy(&bytes));
    }
    text
}

/// Terminal control: embedding output with NO downstream consumer stays a
/// supported, successful, raw-preserving benchmark (the guard must never
/// refuse it). Passes today and must keep passing.
#[tokio::test]
async fn terminal_chat_embedding_output_preserves_raw_vectors() {
    let flat_h = AIPerfHarness::new_with(MockServerConfig {
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let flat = run_arm(&flat_h, TERMINAL_FIXTURE, 2, "flat");

    let full_h = AIPerfHarness::new_with(MockServerConfig {
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let full = run_arm(&full_h, TERMINAL_FIXTURE, 2, "full");

    for evidence in [&flat, &full] {
        let label = &evidence.label;
        assert_eq!(
            evidence.captures.len(),
            2,
            "{label}: terminal fixture must issue exactly two inference posts"
        );
        assert_eq!(
            evidence.raw.len(),
            2,
            "{label}: raw export must carry both terminal exchanges"
        );
        for row in &evidence.raw {
            assert_eq!(
                row["status"].as_u64(),
                Some(200),
                "{label}: terminal exchange status must be 200: {row}"
            );
            let body = response_json(row, label);
            let data = body["data"]
                .as_array()
                .unwrap_or_else(|| panic!("{label}: terminal response must carry data: {body}"));
            assert!(
                !data.is_empty()
                    && data
                        .iter()
                        .all(
                            |entry| entry["embedding"]
                                .as_array()
                                .is_some_and(|vector| !vector.is_empty()
                                    && vector.iter().all(Value::is_number))
                        ),
                "{label}: terminal raw responses must preserve valid numeric vectors: {body}"
            );
        }
        assert_identity_bijection(evidence);
        assert!(
            evidence
                .records
                .iter()
                .all(
                    |record| record["metadata"]["benchmark_phase"] == "profiling"
                        && record["error"].is_null()
                ),
            "{label}: terminal records must be clean profiling rows"
        );
    }
}
