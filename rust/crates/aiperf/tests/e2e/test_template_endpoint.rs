// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked native-binary E2E for the template endpoint parity record.
//!
//! The oracle-captured golden corpus
//! (`template_endpoint_oracle_62510dc2b.json`)
//! and its native consumer
//! (`template_endpoint_oracle_goldens.rs`)
//! prove per-case parse/init/format parity against pinned oracle
//! `ai-dynamo/aiperf@62510dc2b`. These runs drive the real native binary
//! against a fixed-response server to prove the same policies end to end —
//! explicit-selector extraction, auto-detection, and the explicit-selector
//! hard-miss failure policy — with the raw wire bytes retained for
//! comparison. The cited golden cases name the oracle outcome each run
//! replays.

use crate::common;
use common::*;

use axum::{Json, Router, http::header, routing::post};
use serde_json::{Value, json};
use std::net::TcpListener as StdTcpListener;

/// The golden corpus's fixed template body for the selector/parse cases.
const TEMPLATE_BODY: &str = "{\"text\": {{ texts|tojson }}}";

/// A server that answers every POST to `/v1/template-target` with one fixed
/// JSON body, so the exported records can be compared against the exact wire.
struct FixedTemplateServer {
    url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl FixedTemplateServer {
    fn start(body: Value) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind template fixture");
        let port = listener
            .local_addr()
            .expect("template fixture address")
            .port();
        listener
            .set_nonblocking(true)
            .expect("set template fixture nonblocking");
        let router = Router::new().route(
            "/v1/template-target",
            post(move || {
                let body = body.clone();
                async move { Json(body) }
            }),
        );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("start template fixture runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .expect("adopt template fixture listener");
            let _ = axum::serve(listener, router).await;
        });
        Self {
            url: format!("http://127.0.0.1:{port}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for FixedTemplateServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// A server that answers every POST to `/v1/template-target` with one fixed
/// `text/plain` body — JSON-parseable or not — so the exported records can be
/// compared against the exact wire text.
struct FixedPlainTextServer {
    url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl FixedPlainTextServer {
    fn start(body: &'static str) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind plain-text fixture");
        let port = listener
            .local_addr()
            .expect("plain-text fixture address")
            .port();
        listener
            .set_nonblocking(true)
            .expect("set plain-text fixture nonblocking");
        let router =
            Router::new().route(
                "/v1/template-target",
                post(move || async move {
                    ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], body)
                }),
            );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("start plain-text fixture runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .expect("adopt plain-text fixture listener");
            let _ = axum::serve(listener, router).await;
        });
        Self {
            url: format!("http://127.0.0.1:{port}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for FixedPlainTextServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn run_template(
    h: &AIPerfHarness,
    server_url: &str,
    template_file: &std::path::Path,
    selector: Option<&str>,
    extra_flags: &str,
) -> RunResult {
    let selector_args = selector
        .map(|field| format!("--extra-inputs response_field:{field}"))
        .unwrap_or_default();
    h.run(&format!(
        "--model {DEFAULT_MODEL} --url {server_url}/v1/template-target \
         --endpoint-type template \
         --extra-inputs payload_template:{} {selector_args} \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw {extra_flags} --ui none",
        template_file.display(),
    ))
}

/// The exported `outputs.json` rows must carry exactly this parsed text.
fn assert_response_texts(r: &RunResult, expected: &str) {
    let outputs = r.artifacts.read_json_file("**/outputs.json");
    let rows = outputs["data"].as_array().expect("outputs data rows");
    assert_eq!(rows.len(), 2, "lost outputs rows: {outputs}");
    for row in rows {
        assert_eq!(
            row["response_text"].as_str(),
            Some(expected),
            "exported response text must be exactly the extracted value: {row}"
        );
    }
}

/// Parsed output text is not exported in `profile_export.jsonl`; the
/// discriminating observable is the per-record `output_sequence_length`,
/// tokenized from the parsed text (the fixed body carries no `usage`). The
/// fallback is one token; the selected answer is deliberately long.
const LONG_ANSWER: &str = "the explicitly selected nested field carries this \
    deliberately long answer so that its token count towers far above the \
    one-token fallback on any tokenizer";

/// Explicit-selector precedence. The oracle suppresses a `response_field` of
/// exactly `"text"` (`response_field != "text"`; native mirror in
/// `template.rs`'s `filter`), so the golden
/// `sel_text` case exercises auto-detection, not selector precedence. This
/// run's `completion.generated_text` selector is the true precedence witness:
/// the compiled selector must beat the present top-level `text` field, and
/// the exported `response_text` must equal the selected value exactly.
#[tokio::test]
async fn template_explicit_selector_extracts_selected_text() {
    let body = json!({
        "text": "x",
        "completion": {"generated_text": LONG_ANSWER}
    });
    let server = FixedTemplateServer::start(body.clone());
    let h = AIPerfHarness::new().await;
    let template_file = write_text(h.artifact_path(), "template-body.json", TEMPLATE_BODY);
    let r = run_template(
        &h,
        &server.url,
        &template_file,
        Some("completion.generated_text"),
        "--export-outputs-json",
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    let inputs = r.artifacts.inputs();
    let payload = &inputs["data"][0]["payloads"][0];
    assert!(
        payload["text"].is_array(),
        "the payload must be template-shaped, got: {payload}"
    );
    assert!(
        payload.get("payload_template").is_none() && payload.get("response_field").is_none(),
        "template extras must not leak into the request body: {payload}"
    );
    // The exact parsed text is the primary witness; the one-token fallback
    // would export "x". `output_sequence_length` stays a supplemental check.
    assert_response_texts(&r, LONG_ANSWER);
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 2, "lost profiled records");
    for record in &records {
        assert!(record["error"].is_null(), "profile error: {record}");
        let osl = record["metrics"]["output_sequence_length"]["value"]
            .as_u64()
            .expect("output_sequence_length metric");
        assert!(
            osl >= 10,
            "the explicit selector must win over the one-token top-level text \
             fallback: output_sequence_length={osl} in {record}"
        );
    }
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "lost raw records");
    let expected_wire = serde_json::to_string(&body).expect("fixture body serializes");
    for record in &raw {
        assert_eq!(record["status"], 200, "response failed: {record}");
        assert_eq!(
            record["responses"][0]["text"].as_str(),
            Some(expected_wire.as_str()),
            "raw record must retain the exact wire bytes"
        );
    }
}

/// Golden case `text_simple`: with no selector, auto-detection extracts the
/// top-level `text` string. A nested decoy `completion.generated_text` is
/// not an auto-detection key, so a long-`text` measurement proves the probe
/// landed on `text`.
#[tokio::test]
async fn template_auto_detect_extracts_top_level_text() {
    let body = json!({
        "text": LONG_ANSWER,
        "completion": {"generated_text": "x"}
    });
    let server = FixedTemplateServer::start(body);
    let h = AIPerfHarness::new().await;
    let template_file = write_text(h.artifact_path(), "template-body.json", TEMPLATE_BODY);
    let r = run_template(
        &h,
        &server.url,
        &template_file,
        None,
        "--export-outputs-json",
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_response_texts(&r, LONG_ANSWER);
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 2, "lost profiled records");
    for record in &records {
        assert!(record["error"].is_null(), "profile error: {record}");
        let osl = record["metrics"]["output_sequence_length"]["value"]
            .as_u64()
            .expect("output_sequence_length metric");
        assert!(
            osl >= 10,
            "auto-detection must extract the long top-level text field, not \
             the one-token nested decoy: output_sequence_length={osl} in {record}"
        );
    }
}

/// Golden case `sel_no_match_hard_miss`: a compiled selector that matches
/// nothing is a hard miss for template (no auto-detect fallback), so every
/// HTTP-200 request fails at response parsing with the record-level
/// invalid-result classification and the wire bytes retained (failure-stage
/// attribution).
#[tokio::test]
async fn template_explicit_selector_miss_fails_each_request() {
    let body = json!({"text": "unreachable fallback"});
    let server = FixedTemplateServer::start(body.clone());
    let h = AIPerfHarness::new().await;
    let template_file = write_text(h.artifact_path(), "template-body.json", TEMPLATE_BODY);
    let r = run_template(&h, &server.url, &template_file, Some("missing_field"), "");
    assert!(
        !r.success(),
        "a hard selector miss must fail the all-failed run"
    );
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "failed requests still retain raw records");
    let expected_wire = serde_json::to_string(&body).expect("fixture body serializes");
    for record in &raw {
        assert_eq!(record["status"], 200, "server returned the body: {record}");
        assert_eq!(
            record["error"]["type"], "InvalidInferenceResultError",
            "an HTTP-200 selector miss fails at response handling: {record}"
        );
        assert!(
            record["error"]["message"]
                .as_str()
                .expect("error message")
                .contains("no supported response content"),
            "the native parse-miss message must be preserved: {record}"
        );
        assert_eq!(
            record["responses"][0]["text"].as_str(),
            Some(expected_wire.as_str()),
            "raw record must retain the exact wire bytes"
        );
    }
}

/// Oracle parity: a response body that is not JSON is the response text
/// (`template_endpoint.py:166-171` — `if not json_obj: if text :=
/// response.get_text()`). The run must succeed with the body as the measured
/// output, and the raw record must retain the exact wire text.
#[tokio::test]
async fn template_non_json_body_is_the_response_text() {
    const BODY: &str = "plain text body";
    let server = FixedPlainTextServer::start(BODY);
    let h = AIPerfHarness::new().await;
    let template_file = write_text(h.artifact_path(), "template-body.json", TEMPLATE_BODY);
    let r = run_template(
        &h,
        &server.url,
        &template_file,
        None,
        "--tokenizer builtin --export-outputs-json",
    );
    assert!(
        r.success(),
        "a non-JSON response body must parse as text (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_response_texts(&r, BODY);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "lost raw records");
    for record in &raw {
        assert_eq!(record["status"], 200, "response failed: {record}");
        assert!(record["error"].is_null(), "response errored: {record}");
        assert_eq!(
            record["responses"][0]["text"].as_str(),
            Some(BODY),
            "raw record must retain the exact wire text"
        );
    }
}

/// Documented divergence: the pinned oracle's
/// truthiness guard turns a `{}` body into the literal text `"{}"` (corpus case
/// `empty_object`, captured at pin `62510dc2b`), while native admits no content
/// and fails each request with the HTTP 200 wire retained. Native keeps the
/// stricter admission pending a product decision. This run pins the native side of the
/// split; it is not a parity claim.
#[tokio::test]
async fn template_empty_json_object_body_is_rejected_with_the_wire_retained() {
    const BODY: &str = "{}";
    let server = FixedPlainTextServer::start(BODY);
    let h = AIPerfHarness::new().await;
    let template_file = write_text(h.artifact_path(), "template-body.json", TEMPLATE_BODY);
    let r = run_template(&h, &server.url, &template_file, None, "--tokenizer builtin");
    assert!(
        !r.success(),
        "an empty JSON object body has no supported content and must fail the \
         all-failed run"
    );
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "failed requests still retain raw records");
    for record in &raw {
        assert_eq!(record["status"], 200, "server returned the body: {record}");
        assert_eq!(
            record["error"]["type"], "InvalidInferenceResultError",
            "an HTTP-200 empty-object body fails at response handling: {record}"
        );
        assert!(
            record["error"]["message"]
                .as_str()
                .expect("error message")
                .contains("no supported response content"),
            "the native parse-miss message must be preserved: {record}"
        );
        assert_eq!(
            record["responses"][0]["text"].as_str(),
            Some(BODY),
            "raw record must retain the exact wire text"
        );
    }
}
