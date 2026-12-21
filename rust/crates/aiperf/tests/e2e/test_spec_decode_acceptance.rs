// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-profile coverage for canonical speculative-decode acceptance metrics.

use crate::common;
use common::*;

use axum::{
    Json, Router,
    routing::{get, post},
};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const REQUESTS: usize = 2;
const SPEC_DECODE_HISTOGRAM_LINE: &str =
    "Accepted drafts per step (% of steps):  0: 0%   1: 50%   2: 50%";
const SUMMARY_METRICS: &[(&str, f64)] = &[
    ("spec_decode_acceptance_length", 2.5),
    ("spec_decode_token_weighted_acceptance_length", 2.5),
    ("spec_decode_draft_acceptance_rate", 50.0),
    ("spec_decode_overall_draft_acceptance_rate", 50.0),
    ("spec_decode_accepted_per_verified", 0.625),
    ("spec_decode_steps", 4.0),
    ("spec_decode_accepted_draft_tokens", 6.0),
    ("spec_decode_draft_tokens", 12.0),
    ("total_spec_decode_steps", 8.0),
    ("total_accepted_draft_tokens", 12.0),
    ("total_draft_tokens", 24.0),
];
const RECORD_METRICS: &[(&str, f64)] = &[
    ("spec_decode_acceptance_length", 2.5),
    ("spec_decode_draft_acceptance_rate", 50.0),
    ("spec_decode_accepted_per_verified", 0.625),
    ("spec_decode_steps", 4.0),
    ("spec_decode_accepted_draft_tokens", 6.0),
    ("spec_decode_draft_tokens", 12.0),
];

async fn harness(is_enabled: bool) -> AIPerfHarness {
    let mut config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        fixed_output_tokens: Some(10),
        ..Default::default()
    };
    if is_enabled {
        config.spec_decode_enabled = true;
    }
    AIPerfHarness::new_with(config).await
}

async fn sglang_harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        fixed_output_tokens: Some(10),
        spec_decode_enabled: true,
        spec_decode_flavor: aiperf_mock_server::config::SpecDecodeFlavor::Sglang,
        ..Default::default()
    })
    .await
}

fn run_case(h: &AIPerfHarness) -> RunResult {
    run_endpoint_case(h, "chat", true, REQUESTS)
}

fn run_endpoint_case(
    h: &AIPerfHarness,
    endpoint_type: &str,
    is_streaming: bool,
    request_count: usize,
) -> RunResult {
    let streaming = if is_streaming { "--streaming" } else { "" };
    h.run(&format!(
        "--model test-model --url {} --endpoint-type {endpoint_type} {streaming} \
         --request-count {request_count} --concurrency 1 \
         --workers-max 1 --export-level raw --ui simple --tokenizer builtin",
        h.mock.url
    ))
}

fn console_text(result: &RunResult) -> String {
    let path = result
        .artifacts
        .find_file("**/profile_export_console.txt")
        .expect("profile_export_console.txt");
    std::fs::read_to_string(path).expect("read console artifact")
}

fn csv_text(result: &RunResult) -> String {
    let path = result
        .artifacts
        .find_file("**/profile_export_aiperf.csv")
        .expect("profile_export_aiperf.csv");
    std::fs::read_to_string(path).expect("read CSV artifact")
}

fn metric_average(summary: &Value, name: &str) -> f64 {
    summary[name]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("missing numeric {name}.avg in aiperf.json"))
}

fn assert_per_record_stats_for_engine(record: &Value, engine: &str, num_spec_tokens: Option<u64>) {
    let acceptance = &record["spec_decode_acceptance"];
    assert_eq!(acceptance["engine"], engine);
    assert_eq!(acceptance["mean_acceptance_length"], 2.5);
    assert_eq!(acceptance["draft_acceptance_rate"], 0.5);
    assert_eq!(acceptance["acceptance_histogram"], json!({"1": 2, "2": 2}));
    assert_eq!(acceptance["num_accepted_draft_tokens"], 6);
    assert_eq!(acceptance["num_draft_tokens"], 12);
    assert_eq!(acceptance["num_spec_steps"], 4);
    let fields = acceptance
        .as_object()
        .expect("spec_decode_acceptance is an object");
    if let Some(expected) = num_spec_tokens {
        assert_eq!(acceptance["num_spec_tokens"], expected);
    } else {
        assert!(!fields.contains_key("num_spec_tokens"));
    }
    assert!(!fields.contains_key("per_step_accepted"));
    assert!(!fields.contains_key("per_step_drafted"));
    assert!(
        acceptance["completion_tokens"].as_u64().is_some(),
        "stream usage should reconcile completion_tokens"
    );
    for &(name, expected) in RECORD_METRICS {
        assert_eq!(record["metrics"][name]["value"].as_f64(), Some(expected));
    }
}

fn assert_standalone_sglang_stream_frame(result: &RunResult, expect_usage: bool) {
    for raw in result.artifacts.raw_records() {
        let mut saw_extension = false;
        let mut saw_usage = false;
        for response in raw["responses"].as_array().expect("raw responses") {
            for packet in response["packets"].as_array().expect("SSE packets") {
                if packet["name"] != "data" {
                    continue;
                }
                let text = packet["value"].as_str().expect("SSE data").trim();
                if text == "[DONE]" {
                    continue;
                }
                let frame: Value = serde_json::from_str(text).expect("SSE JSON frame");
                if frame.get("sglext").is_some() {
                    assert_eq!(frame["choices"], json!([]));
                    assert!(frame.get("usage").is_none());
                    assert!(!saw_usage, "sglext must precede the usage frame");
                    saw_extension = true;
                }
                if frame.get("usage").is_some() {
                    saw_usage = true;
                }
            }
        }
        assert!(saw_extension, "missing standalone sglext frame");
        assert_eq!(saw_usage, expect_usage, "usage presence diverged");
    }
}

#[tokio::test]
async fn canonical_stats_flow_through_real_profile_console_and_artifacts() {
    let h = harness(true).await;
    let result = run_case(&h);
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let summary = result.artifacts.json();
    for &(name, expected) in SUMMARY_METRICS {
        assert_eq!(metric_average(&summary, name), expected, "metric {name}");
    }
    assert_eq!(
        summary["pooled_spec_decode_acceptance_histogram"],
        json!({"1": 4, "2": 4})
    );

    let console = console_text(&result);
    assert!(
        console.contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"),
        "console artifact:\n{console}"
    );
    assert!(console.contains(SPEC_DECODE_HISTOGRAM_LINE));

    // The interactive front door echoes the same console export to stdout after
    // a successful run (mirroring the Kubernetes `print_results_summary` path).
    assert!(
        result
            .stdout
            .contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"),
        "profile stdout should echo the console results summary:\n{}",
        result.stdout
    );
    assert!(
        result.stdout.contains(SPEC_DECODE_HISTOGRAM_LINE),
        "profile stdout should echo the spec-decode histogram line:\n{}",
        result.stdout
    );

    let csv = csv_text(&result);
    assert!(
        csv.contains("Acceptance Length (ratio),"),
        "CSV artifact:\n{csv}"
    );
    assert!(
        csv.contains("Overall Draft Acceptance Rate (%),50"),
        "CSV artifact:\n{csv}"
    );
    assert!(
        csv.contains("Total Spec Decode Steps,8"),
        "CSV artifact:\n{csv}"
    );
    assert!(!csv.contains("spec_decode_acceptance_length"));
    assert!(!csv.contains("total_spec_decode_steps"));

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for record in &records {
        assert_per_record_stats_for_engine(record, "vllm", Some(3));
    }
}

#[tokio::test]
async fn root_metrics_flow_through_remaining_endpoint_and_stream_modes() {
    let h = harness(true).await;
    for (endpoint_type, is_streaming) in [
        ("chat", false),
        ("completions", false),
        ("completions", true),
    ] {
        let result = run_endpoint_case(&h, endpoint_type, is_streaming, 1);
        assert!(
            result.success(),
            "{endpoint_type} streaming={is_streaming} profile failed:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        let records = result.artifacts.jsonl();
        assert_eq!(records.len(), 1);
        assert_per_record_stats_for_engine(&records[0], "vllm", Some(3));
    }
}

// Rust-only fixture: the oracle mock floors verification steps at one.
struct ZeroStepServer {
    url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl ZeroStepServer {
    fn start(payloads: Vec<Value>) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let next = Arc::new(AtomicUsize::new(0));
        let router = Router::new()
            .route("/v1/chat/completions", post(move || {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let stats = payloads[index % payloads.len()].clone();
                async move { Json(json!({
                    "id": "fixture", "object": "chat.completion", "model": "test-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                    "metrics": {"speculative_decoding": stats}
                })) }
            }))
            .route("/v1/models", get(|| async { Json(json!({"data": [{"id": "test-model"}]})) }));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            axum::serve(listener, router)
                .await
                .expect("zero-step fixture server failed");
        });
        Self {
            url: format!("http://{address}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for ZeroStepServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn zero_step_payload(drafts: u64) -> Value {
    json!({
        "mean_acceptance_length": 1.0, "draft_acceptance_rate": 0.0,
        "acceptance_histogram": [0, 0, 0, 0], "num_spec_tokens": 3,
        "num_spec_steps": 0, "num_accepted_draft_tokens": 0, "num_draft_tokens": drafts
    })
}

async fn run_zero_step_fixture(
    payloads: Vec<Value>,
    requests: usize,
) -> (AIPerfHarness, RunResult) {
    let server = ZeroStepServer::start(payloads);
    let h = AIPerfHarness::new().await;
    let result = h.run(&format!(
        "--model test-model --url {} --endpoint-type chat --request-count {requests} \
         --concurrency 1 --workers-max 1 --export-level raw --ui simple --tokenizer builtin \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0",
        server.url
    ));
    (h, result)
}

#[tokio::test]
async fn zero_step_stats_are_counted_without_acceptance_and_raw_payload_survives() {
    let payload = zero_step_payload(0);
    let (_h, result) = run_zero_step_fixture(vec![payload.clone()], 2).await;
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    let summary = result.artifacts.json();
    assert_eq!(
        metric_average(&summary, "spec_decode_zero_step_requests"),
        2.0
    );
    for &(tag, _) in SUMMARY_METRICS {
        assert!(summary.get(tag).is_none(), "{tag}");
    }
    assert!(
        summary
            .get("pooled_spec_decode_acceptance_histogram")
            .is_none()
    );
    let console = console_text(&result);
    assert!(console.contains("Zero-Step Requests"));
    assert!(!console.contains("Acceptance Length"));
    assert!(!console.contains("Accepted drafts per step"));
    assert!(csv_text(&result).contains("Zero-Step Requests"));
    for row in result.artifacts.jsonl() {
        assert!(row.get("spec_decode_acceptance").is_none());
        assert!(
            row["metrics"].as_object().unwrap().keys().all(
                |key| !key.starts_with("spec_decode_") && !key.starts_with("total_spec_decode")
            )
        );
    }
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 2);
    for row in raw {
        let wire: Value =
            serde_json::from_str(row["responses"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(wire["metrics"]["speculative_decoding"], payload);
    }
}

#[tokio::test]
async fn malformed_zero_step_drafts_warn_without_incrementing_counter() {
    let (_h, result) = run_zero_step_fixture(vec![zero_step_payload(3)], 1).await;
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    assert!(
        result
            .artifacts
            .json()
            .get("spec_decode_zero_step_requests")
            .is_none()
    );
    assert!(
        result.artifacts.jsonl()[0]
            .get("spec_decode_acceptance")
            .is_none()
    );
    assert!(!console_text(&result).contains("Zero-Step Requests"));
    let log = std::fs::read_to_string(result.artifacts.dir.join("logs/aiperf.log")).unwrap();
    assert!(
        log.contains("ignoring malformed speculative-decoding statistics"),
        "{log}"
    );
    assert!(
        log.contains("draft tokens without verification steps"),
        "{log}"
    );
}

#[tokio::test]
async fn claimed_trtllm_zero_step_warns_without_incrementing_counter() {
    let (_h, result) = run_zero_step_fixture(
        vec![json!({
            "acceptance_rate": 0.0, "total_accepted_draft_tokens": 0,
            "total_draft_tokens": 0, "num_spec_steps": 0,
            "acceptance_histogram": [0, 0, 0, 0], "num_spec_tokens": 3
        })],
        1,
    )
    .await;
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    assert!(
        result
            .artifacts
            .json()
            .get("spec_decode_zero_step_requests")
            .is_none()
    );
    assert!(
        result.artifacts.jsonl()[0]
            .get("spec_decode_acceptance")
            .is_none()
    );
    let log = std::fs::read_to_string(result.artifacts.dir.join("logs/aiperf.log")).unwrap();
    assert!(
        log.contains("ignoring malformed speculative-decoding statistics"),
        "{log}"
    );
    assert!(log.contains("num_spec_steps must be positive"), "{log}");
}

#[tokio::test]
async fn mixed_requests_exclude_zero_steps_from_acceptance_means() {
    let accepted = json!({
        "mean_acceptance_length": 1.5, "draft_acceptance_rate": 0.16666666666666666,
        "acceptance_histogram": [1, 1, 0, 0], "num_spec_tokens": 3,
        "num_spec_steps": 2, "num_accepted_draft_tokens": 1, "num_draft_tokens": 6
    });
    let (_h, result) = run_zero_step_fixture(vec![zero_step_payload(0), accepted], 2).await;
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    let summary = result.artifacts.json();
    assert_eq!(
        metric_average(&summary, "spec_decode_zero_step_requests"),
        1.0
    );
    assert_eq!(metric_average(&summary, "spec_decode_steps"), 2.0);
    assert_eq!(
        metric_average(&summary, "spec_decode_acceptance_length"),
        1.5
    );
    assert_eq!(
        metric_average(&summary, "spec_decode_token_weighted_acceptance_length"),
        1.5
    );
    assert!(
        (metric_average(&summary, "spec_decode_draft_acceptance_rate") - 100.0 / 6.0).abs() < 1e-12
    );
    assert!(
        (metric_average(&summary, "spec_decode_overall_draft_acceptance_rate") - 100.0 / 6.0).abs()
            < 1e-12
    );
    assert_eq!(
        summary["pooled_spec_decode_acceptance_histogram"],
        json!({"0": 1, "1": 1})
    );
    assert_eq!(
        result
            .artifacts
            .jsonl()
            .iter()
            .filter(|row| row.get("spec_decode_acceptance").is_some())
            .count(),
        1
    );
}

#[tokio::test]
async fn default_mock_suppresses_all_spec_decode_stats_and_outputs() {
    let h = harness(false).await;
    let result = run_case(&h);
    assert!(
        result.success(),
        "aiperf profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let summary = result.artifacts.json();
    assert!(summary.get("spec_decode_zero_step_requests").is_none());
    for &(name, _) in SUMMARY_METRICS {
        assert!(
            summary.get(name).is_none(),
            "unexpected summary metric {name}"
        );
    }
    assert!(
        summary
            .get("pooled_spec_decode_acceptance_histogram")
            .is_none()
    );

    let console = console_text(&result);
    assert!(!console.contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"));
    assert!(!console.contains("Accepted drafts per step"));
    let csv = csv_text(&result);
    assert!(!csv.contains("Spec Decode"));
    assert!(!csv.contains("spec_decode"));

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS);
    for record in &records {
        assert!(record.get("spec_decode_acceptance").is_none());
        for &(name, _) in RECORD_METRICS {
            assert!(
                record["metrics"].get(name).is_none(),
                "unexpected record metric {name}"
            );
        }
    }
}

#[tokio::test]
async fn trtllm_chat_and_completions_matrix() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        fixed_output_tokens: Some(10),
        spec_decode_enabled: true,
        spec_decode_flavor: aiperf_mock_server::config::SpecDecodeFlavor::Trtllm,
        ..Default::default()
    })
    .await;
    for endpoint in ["chat", "completions"] {
        for streaming in [false, true] {
            let result = run_endpoint_case(&h, endpoint, streaming, REQUESTS);
            assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
            for &(name, expected) in SUMMARY_METRICS {
                assert_eq!(
                    metric_average(&result.artifacts.json(), name),
                    expected,
                    "{name}"
                );
            }
            assert!(console_text(&result).contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"));
            assert_eq!(result.artifacts.jsonl().len(), REQUESTS);
            for record in result.artifacts.jsonl() {
                assert_per_record_stats_for_engine(&record, "tensorrt_llm", Some(3));
            }
        }
    }
}

#[tokio::test]
async fn sglang_opt_in_chat_and_completions_matrix() {
    let h = sglang_harness().await;
    for endpoint in ["chat", "completions"] {
        for streaming in [false, true] {
            let streaming_flag = if streaming { "--streaming" } else { "" };
            let result = h.run(&format!(
                "--model test-model --url {} --endpoint-type {endpoint} {streaming_flag} \
                 --request-count {REQUESTS} --concurrency 1 --workers-max 1 \
                 --export-level raw --ui simple --tokenizer builtin \
                 --extra-inputs return_spec_tokens_details:true",
                h.mock.url
            ));
            assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
            if streaming {
                assert_standalone_sglang_stream_frame(&result, true);
            }
            for &(name, expected) in SUMMARY_METRICS {
                assert_eq!(
                    metric_average(&result.artifacts.json(), name),
                    expected,
                    "{endpoint} streaming={streaming} metric {name}"
                );
            }
            assert!(console_text(&result).contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"));
            assert_eq!(result.artifacts.jsonl().len(), REQUESTS);
            for record in result.artifacts.jsonl() {
                assert_per_record_stats_for_engine(&record, "sglang", None);
            }
        }
    }
}

#[tokio::test]
async fn sglang_without_opt_in_suppresses_all_acceptance_outputs() {
    let h = sglang_harness().await;
    for endpoint in ["chat", "completions"] {
        for streaming in [false, true] {
            let result = run_endpoint_case(&h, endpoint, streaming, 1);
            assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
            assert!(
                result.artifacts.jsonl()[0]
                    .get("spec_decode_acceptance")
                    .is_none()
            );
            assert!(
                result
                    .artifacts
                    .json()
                    .get("spec_decode_acceptance_length")
                    .is_none()
            );
            assert!(!console_text(&result).contains("NVIDIA AIPerf | LLM Metrics: Spec Decode"));
        }
    }
}

#[tokio::test]
async fn sglang_details_survive_without_a_usage_chunk() {
    let h = sglang_harness().await;
    for endpoint in ["chat", "completions"] {
        let extras = r#"--extra-inputs '{"return_spec_tokens_details":true,"stream_options":{"include_usage":false}}'"#;
        let result = h.run(&format!(
            "--model test-model --url {} --endpoint-type {endpoint} --streaming \
             --request-count 1 --concurrency 1 --workers-max 1 \
             --export-level raw --ui simple --tokenizer builtin {extras}",
            h.mock.url
        ));
        assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
        assert_standalone_sglang_stream_frame(&result, false);
        let record = &result.artifacts.jsonl()[0];
        let acceptance = &record["spec_decode_acceptance"];
        assert_eq!(acceptance["engine"], "sglang");
        assert_eq!(acceptance["mean_acceptance_length"], 2.5);
        assert_eq!(acceptance["num_spec_steps"], 4);
        assert!(
            !acceptance
                .as_object()
                .unwrap()
                .contains_key("completion_tokens")
        );
    }
}

#[tokio::test]
async fn authored_multiple_choices_suppresses_acceptance() {
    let h = harness(true).await;
    let command = format!(
        "--model test-model --url {} --endpoint-type chat --streaming --request-count 1 --workers-max 1 --export-level raw --ui none --tokenizer builtin",
        h.mock.url
    );
    let control = h.run(&command);
    assert!(control.success(), "{}\n{}", control.stdout, control.stderr);
    assert!(
        control.artifacts.jsonl()[0]
            .get("spec_decode_acceptance")
            .is_some()
    );
    assert!(
        control
            .artifacts
            .json()
            .get("spec_decode_acceptance_length")
            .is_some()
    );
    let result = h.run(&format!("{command} --extra-inputs n:2"));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    assert!(
        result.artifacts.jsonl()[0]
            .get("spec_decode_acceptance")
            .is_none()
    );
    assert!(
        result
            .artifacts
            .json()
            .get("spec_decode_acceptance_length")
            .is_none()
    );
}

#[tokio::test]
async fn sglang_batched_completions_prompts_suppress_acceptance() {
    let h = sglang_harness().await;
    for streaming in [false, true] {
        let streaming_flag = if streaming { "--streaming" } else { "" };
        let command = format!(
            "--model test-model --url {} --endpoint-type completions {streaming_flag} \
             --request-count 1 --workers-max 1 --export-level raw --ui none --tokenizer builtin",
            h.mock.url
        );
        let control = h.run(&format!(
            "{command} --extra-inputs return_spec_tokens_details:true"
        ));
        assert!(control.success(), "{}\n{}", control.stdout, control.stderr);
        assert!(
            control.artifacts.jsonl()[0]
                .get("spec_decode_acceptance")
                .is_some(),
            "single-prompt control must retain acceptance"
        );

        let extras =
            r#"--extra-inputs '{"prompt":["one","two"],"return_spec_tokens_details":true}'"#;
        let result = h.run(&format!("{command} {extras}"));
        assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
        assert!(
            result.artifacts.jsonl()[0]
                .get("spec_decode_acceptance")
                .is_none(),
            "batched prompts must not inherit the first prompt's acceptance"
        );
        assert!(
            result
                .artifacts
                .json()
                .get("spec_decode_acceptance_length")
                .is_none()
        );
    }
}
