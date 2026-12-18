// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--record-requests` pins: the flag law (tokenizer required,
//! workers/processes forced to 1), the JSONL record schema and key order, the
//! per-type encode dispatch (chat-template fallback, completion id arrays as
//! `prompt_token_ids`, Anthropic `unsupported_request`), and the shutdown
//! `<path>.summary.json` distribution shape — all anchored to the pinned
//! oracle (62510dc2b). Tests use the scalar test
//! tokenizer (1 byte = 1 token) so they run fully offline.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::ScalarOnlyTokenizer;
use aiperf_mock_server::MockServerConfig;
use aiperf_mock_server::request::recorder::RequestRecorder;
use serde_json::{Value, json};

fn test_tokenizer() -> Arc<dyn TextTokenizer> {
    Arc::new(ScalarOnlyTokenizer)
}

fn temp_path(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!(
        "aiperf-recorder-test-{}-{}",
        std::process::id(),
        name
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("requests.jsonl").to_string_lossy().into_owned()
}

async fn spawn_server_with_recorder(
    cfg: MockServerConfig,
    recorder: Arc<RequestRecorder>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let cfg = cfg.apply_flags();
    crate::in_process::serve(
        aiperf_mock_server::app::build_state_with_recorder(cfg, Some(recorder))
            .expect("mock-server state builds"),
    )
    .await
}

#[tokio::test]
async fn body_recording_captures_failed_calls_without_changing_summary_rows() {
    let path = temp_path("bodies");
    let body_path = format!("{path}.bodies.jsonl");
    // This fixture owns its isolated path; create_new deliberately refuses an
    // existing sidecar, including a symlink, so a rerun removes only this file.
    let _ = std::fs::remove_file(&body_path);
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), true).unwrap());
    let cfg = MockServerConfig {
        fast: true,
        record_request_bodies: true,
        fail_request: Some(1),
        ..Default::default()
    };
    let (addr, server) = spawn_server_with_recorder(cfg, recorder.clone()).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let payload = json!({"model":"mock", "input":"PRIVATE TEST PAYLOAD", "max_output_tokens":1});
    for expected in [400, 200] {
        assert_eq!(
            client
                .post(format!("http://{addr}/v1/responses"))
                .json(&payload)
                .send()
                .await
                .unwrap()
                .status(),
            expected
        );
    }
    let bodies = std::fs::read_to_string(&body_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["request_body"], payload);
    assert_eq!(bodies[0]["status"], 400);
    assert_eq!(bodies[1]["status"], 200);
    assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 1);
    let prior_records = std::fs::read(&path).unwrap();
    assert!(RequestRecorder::open(&path, test_tokenizer(), true).is_err());
    assert_eq!(
        std::fs::read(&path).unwrap(),
        prior_records,
        "a sidecar collision must preserve existing records"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&body_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    server.abort();
}

fn read_body_rows(body_path: &str) -> Vec<Value> {
    std::fs::read_to_string(body_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect()
}

/// `--record-request-headers` is opt-in and additive: enabled rows carry a
/// `headers` array of `[name, value]` pairs in wire order with repeated names
/// preserved and credential-bearing values redacted; disabled rows keep the
/// pre-existing three-field shape.
#[tokio::test]
async fn header_recording_is_opt_in_and_preserves_order_multiplicity_and_values() {
    let path = temp_path("headers");
    let body_path = format!("{path}.bodies.jsonl");
    let _ = std::fs::remove_file(&body_path);
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), true).unwrap());
    let cfg = MockServerConfig {
        fast: true,
        record_request_bodies: true,
        record_request_headers: true,
        ..Default::default()
    };
    let (addr, server) = spawn_server_with_recorder(cfg, recorder.clone()).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let payload = json!({"model":"mock","messages":[{"role":"user","content":"hi"}]});
    let status = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-request-id", "abc-123")
        .header("x-dup", "one")
        .header("x-dup", "two")
        .header("authorization", "Bearer super-secret")
        .json(&payload)
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(status, 200);
    drop(client);
    server.abort();

    let raw = std::fs::read_to_string(&body_path).unwrap();
    assert!(
        !raw.contains("super-secret"),
        "the Authorization value must never reach the sidecar: {raw}"
    );
    let rows = read_body_rows(&body_path);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["request_body"], payload);
    let headers = rows[0]["headers"]
        .as_array()
        .expect("enabled rows carry a headers array");
    let pairs: Vec<(String, String)> = headers
        .iter()
        .map(|pair| {
            assert_eq!(
                pair.as_array().map(Vec::len),
                Some(2),
                "pairs are [name, value]"
            );
            (
                pair[0].as_str().unwrap().to_owned(),
                pair[1].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    // Values survive the round trip verbatim; names are lowercased by the
    // HTTP layer and compared case-insensitively.
    assert!(
        pairs.contains(&("x-request-id".into(), "abc-123".into())),
        "{pairs:?}"
    );
    assert!(
        pairs.contains(&("authorization".into(), "[REDACTED]".into())),
        "{pairs:?}"
    );
    // Multiplicity and relative order of a repeated name are preserved.
    let dup: Vec<&str> = pairs
        .iter()
        .filter(|(name, _)| name == "x-dup")
        .map(|(_, value)| value.as_str())
        .collect();
    assert_eq!(dup, ["one", "two"], "{pairs:?}");
}

#[tokio::test]
async fn header_recording_is_absent_without_the_flag() {
    let path = temp_path("headers-off");
    let body_path = format!("{path}.bodies.jsonl");
    let _ = std::fs::remove_file(&body_path);
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), true).unwrap());
    let cfg = MockServerConfig {
        fast: true,
        record_request_bodies: true,
        ..Default::default()
    };
    let (addr, server) = spawn_server_with_recorder(cfg, recorder.clone()).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let status = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-request-id", "abc-123")
        .json(&json!({"model":"mock","messages":[{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(status, 200);
    drop(client);
    server.abort();

    let raw = std::fs::read_to_string(&body_path).unwrap();
    assert!(
        !raw.contains("x-request-id"),
        "no headers without the flag: {raw}"
    );
    let rows = read_body_rows(&body_path);
    assert_eq!(rows.len(), 1);
    assert!(
        rows[0].get("headers").is_none(),
        "the headers field must be absent, not null: {:?}",
        rows[0]
    );
}

#[test]
fn body_recording_startup_collision_preserves_existing_records() {
    let path = temp_path("startup_collision");
    let body_path = format!("{path}.bodies.jsonl");
    std::fs::write(&path, b"prior request records\n").unwrap();
    std::fs::write(&body_path, b"prior private bodies\n").unwrap();
    let mut child = std::process::Command::new(crate::binary::mock_server_bin())
        .args([
            "--fast",
            "--port",
            "0",
            "--record-requests",
            &path,
            "--record-request-bodies",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("mock failed to refuse the existing body sidecar before the deadline");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status.code(), Some(1));
    let mut stderr = String::new();
    std::io::Read::read_to_string(&mut child.stderr.take().unwrap(), &mut stderr).unwrap();
    assert!(
        stderr.contains(&body_path),
        "collision error must identify its sidecar: {stderr}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"prior request records\n");
    assert_eq!(
        std::fs::read(&body_path).unwrap(),
        b"prior private bodies\n"
    );
}

#[test]
fn body_recording_main_open_failure_removes_unused_sidecar_for_retry() {
    let path = temp_path("main_open_failure");
    let body_path = format!("{path}.bodies.jsonl");
    std::fs::create_dir(&path).unwrap();
    assert!(RequestRecorder::open(&path, test_tokenizer(), true).is_err());
    assert!(
        !std::path::Path::new(&body_path).exists(),
        "failed main open must not leave a sidecar blocking retry"
    );
    std::fs::remove_dir(&path).unwrap();
    let recorder = RequestRecorder::open(&path, test_tokenizer(), true)
        .expect("retry after correcting main path");
    drop(recorder);
    assert!(std::path::Path::new(&body_path).is_file());
}

#[test]
fn explicit_default_failure_status_requires_a_trigger() {
    use clap::Parser;
    assert!(
        MockServerConfig::try_parse_from(["mock"])
            .unwrap()
            .resolve()
            .is_ok()
    );
    let explicit = MockServerConfig::try_parse_from(["mock", "--fail-status", "400"]).unwrap();
    assert!(
        explicit
            .resolve()
            .unwrap_err()
            .to_string()
            .contains("require a deterministic failure trigger")
    );
    let armed =
        MockServerConfig::try_parse_from(["mock", "--fail-status", "400", "--fail-request", "1"])
            .unwrap();
    assert_eq!(armed.resolve().unwrap().fail_status, Some(400));
}

#[test]
fn deterministic_fault_configuration_rejects_unsupported_and_ambiguous_modes() {
    for cfg in [
        MockServerConfig {
            fail_request: Some(0),
            ..Default::default()
        },
        MockServerConfig {
            fail_request: Some(1),
            processes: 2,
            ..Default::default()
        },
        MockServerConfig {
            fail_request: Some(1),
            blocking: true,
            ..Default::default()
        },
        MockServerConfig {
            fail_when_input_contains: Some(String::new()),
            ..Default::default()
        },
        MockServerConfig {
            fail_request: Some(1),
            fail_status: Some(200),
            ..Default::default()
        },
        MockServerConfig {
            fail_request: Some(1),
            fail_endpoint: Some("/health".into()),
            ..Default::default()
        },
        MockServerConfig {
            record_request_bodies: true,
            ..Default::default()
        },
        MockServerConfig {
            record_request_headers: true,
            ..Default::default()
        },
    ] {
        assert!(cfg.resolve().is_err());
    }
}

#[test]
fn record_requests_requires_a_tokenizer_and_forces_single_producer() {
    // Oracle: the flag law, verbatim.
    let conflict = MockServerConfig {
        record_requests: Some("x.jsonl".into()),
        no_tokenizer: true,
        ..Default::default()
    };
    let error = conflict.resolve().expect_err("must reject --no-tokenizer");
    assert!(
        error
            .to_string()
            .contains("--record-requests requires a tokenizer"),
        "{error}"
    );

    let resolved = MockServerConfig {
        record_requests: Some("x.jsonl".into()),
        workers: 8,
        processes: 3,
        ..Default::default()
    }
    .resolve()
    .expect("resolves after forcing");
    assert_eq!(resolved.workers, 1);
    assert_eq!(resolved.processes, 1);
}

#[test]
fn record_requests_rejects_the_alternative_engines() {
    // `--blocking`/`--uring`/`--ludicrous-speed` dispatch before
    // `serve()` opens the recorder, so the flag would be silently ignored (no
    // JSONL, no summary). These engines are native-only (the oracle has no
    // such modes), so the honest behavior is a loud refusal — the same
    // fail-closed rule the crate applies to `--websocket-mode` and
    // `--chat-parallel-echo-script` combinations.
    for (name, cfg) in [
        (
            "--blocking",
            MockServerConfig {
                blocking: true,
                ..MockServerConfig::default()
            },
        ),
        (
            "--uring",
            MockServerConfig {
                uring: true,
                ..MockServerConfig::default()
            },
        ),
        (
            "--ludicrous-speed",
            MockServerConfig {
                ludicrous_speed: true,
                ..MockServerConfig::default()
            },
        ),
    ] {
        let error = MockServerConfig {
            record_requests: Some("x.jsonl".into()),
            ..cfg
        }
        .resolve()
        .expect_err(&format!("{name} must reject --record-requests"));
        assert!(
            error.to_string().contains("--record-requests"),
            "{name}: {error}"
        );
    }
}

#[tokio::test]
async fn records_chat_rows_with_the_oracles_schema_and_key_order() {
    let path = temp_path("chat-schema");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 4,
            "ignore_eos": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);
    recorder.close();

    let content = std::fs::read_to_string(&path).unwrap();
    let line = content.lines().next().expect("one record");
    // The oracle's orjson dict order (`_record_ids`).
    let key_order: Vec<&str> = line
        .trim_matches(|c| c == '{' || c == '}')
        .split(',')
        .map(|kv| kv.split(':').next().unwrap().trim().trim_matches('"'))
        .collect();
    assert_eq!(
        key_order,
        [
            "ts",
            "request_id",
            "endpoint",
            "model",
            "isl",
            "requested_osl",
            "max_tokens",
            "max_completion_tokens",
            "min_tokens",
            "ignore_eos",
            "reasoning_effort",
            "stream",
            "tokenization_mode"
        ],
        "record key order must match the oracle: {line}"
    );
    let record: Value = serde_json::from_str(line).unwrap();
    assert_eq!(record["endpoint"], json!("/v1/chat/completions"));
    assert_eq!(record["model"], json!("m"));
    assert_eq!(record["requested_osl"], json!(4));
    assert_eq!(record["max_tokens"], json!(4));
    assert_eq!(record["ignore_eos"], json!(false));
    assert_eq!(record["stream"], json!(false));
    assert_eq!(record["reasoning_effort"], Value::Null);
    // Scalar tokenizer, no chat template: the fallback render is
    // "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n"
    // and 1 byte = 1 token.
    let expected_render = "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(record["isl"], json!(expected_render.len()));
    assert_eq!(record["tokenization_mode"], json!("chat_template_fallback"));
    assert!(
        record["request_id"]
            .as_str()
            .unwrap()
            .starts_with("chatcmpl-")
    );
}

#[tokio::test]
async fn completion_id_arrays_record_as_prompt_token_ids() {
    // Oracle `_encode_completion_prompt_ids`: id arrays pass through as-is
    // (isl = array length, no tokenization).
    let path = temp_path("completion-ids");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({"model": "m", "prompt": [15496, 1917], "max_tokens": 2}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);
    recorder.close();

    let content = std::fs::read_to_string(&path).unwrap();
    let record: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();
    assert_eq!(record["isl"], json!(2));
    assert_eq!(record["tokenization_mode"], json!("prompt_token_ids"));
}

#[tokio::test]
async fn anthropic_records_as_unsupported_request() {
    // The oracle's encoder has no Anthropic arm: empty ids, isl 0,
    // `unsupported_request` — but the row still lands
    // (`_encode_request_prompt_ids` fallthrough).
    let path = temp_path("anthropic");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "m",
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);
    recorder.close();

    let content = std::fs::read_to_string(&path).unwrap();
    let record: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();
    assert_eq!(record["endpoint"], json!("/v1/messages"));
    assert_eq!(record["isl"], json!(0));
    assert_eq!(record["tokenization_mode"], json!("unsupported_request"));
}

#[tokio::test]
async fn unrecorded_routes_produce_no_rows() {
    // The oracle never records /v1/videos* (its handlers build no request
    // ctx); the native poll path builds one for latency, so this pins the
    // suppression.
    let path = temp_path("videos-skip");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .get(format!("http://{addr}/v1/videos/video-anything"))
        .send()
        .await
        .unwrap();
    // Unknown job → 404 natively;
    // either way the recorder must not see it.
    let _ = resp.status();
    drop(client);
    recorder.close();

    let content = std::fs::read_to_string(&path).unwrap();
    assert_eq!(content, "", "no rows for unrecorded routes: {content}");
}

#[tokio::test]
async fn summary_json_matches_the_oracles_distribution_shape() {
    let path = temp_path("summary");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    for (content, max_tokens) in [("hello world", 4), ("hello world", 4), ("a", 2)] {
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "m",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
    drop(client);
    recorder.close();

    let summary: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.summary.json")).unwrap())
            .unwrap();
    assert_eq!(summary["total_requests"], json!(3));
    let ep = &summary["per_endpoint"]["/v1/chat/completions"];
    assert_eq!(ep["count"], json!(3));
    assert_eq!(ep["streamed_count"], json!(0));
    assert_eq!(ep["ignore_eos_count"], json!(0));
    assert_eq!(ep["reasoning_effort_counts"], Value::Null);
    // ISL stats over the three fallback-rendered prompts.
    let isl = &ep["isl"];
    assert!(isl["min"].as_f64().unwrap() <= isl["max"].as_f64().unwrap());
    assert_eq!(isl["unique_values"], json!(2));
    assert!(isl["histogram"]["bin_edges"].as_array().unwrap().len() >= 2);
    // requested_osl: [4, 4, 2] — the request caps.
    let osl = &ep["requested_osl"];
    assert_eq!(osl["min"], json!(2.0));
    assert_eq!(osl["max"], json!(4.0));
    assert_eq!(osl["mean"], json!(10.0 / 3.0));
    // Scalar tokenizer reports no vocab size → observed derivation, and the
    // vocab total is the sum of all ISLs.
    let vd = &ep["vocab_distribution"];
    assert_eq!(vd["vocab_size_source"], json!("observed"));
    let render = |prompt: &str| {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n").len() as u64
    };
    let expected_total = 2 * render("hello world") + render("a");
    assert_eq!(vd["total_tokens"], json!(expected_total));
    assert!(vd["shape_80"].as_array().unwrap().len() == 80);
    assert!(!vd["top_tokens"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn solido_records_the_mapped_chat_like_the_oracle() {
    // Oracle witness (capture 2026-10-10): the solido handler records its
    // MAPPED chat request — the joined query as one user message through the
    // chat-template fallback, model = inference_model, stream false.
    let path = temp_path("solido");
    let recorder = Arc::new(RequestRecorder::open(&path, test_tokenizer(), false).unwrap());
    let (addr, _handle) =
        spawn_server_with_recorder(MockServerConfig::default(), recorder.clone()).await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{addr}/rag/api/prompt"))
        .json(&json!({"query": ["ab", "cd"], "inference_model": "m"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(client);
    recorder.close();

    let content = std::fs::read_to_string(&path).unwrap();
    let record: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();
    assert_eq!(record["model"], json!("m"));
    assert_eq!(record["stream"], json!(false));
    // Scalar tokenizer over the joined-message fallback render.
    let expected_render = "<|im_start|>user\nab cd<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(record["isl"], json!(expected_render.len()));
    assert_eq!(record["tokenization_mode"], json!("chat_template_fallback"));
}
