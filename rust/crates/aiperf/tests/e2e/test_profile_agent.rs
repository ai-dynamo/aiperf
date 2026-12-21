// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! J2: `aiperf profile` with a `benchmark.agent` block runs live agent
//! sessions as the phase load: the native
//! parent resolves Config v2 into the `agent` workload, crosses
//! `--execute-v2` into the engine, and each session runs the echo preset's
//! tool loop against the in-repo mock server through the ordinary request
//! plane. The raw per-record export and the mock's captured bodies are
//! inspected directly. The ignored Docker-lane proof runs the `aiperf-shell-v1`
//! preset in `alpine:3.20` sandboxes and inspects the daemon's containers.

#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::{AIPerfHarness, DEFAULT_MODEL};

/// Write the task corpus: one instruction per line.
fn write_tasks(dir: &Path, count: usize) -> std::path::PathBuf {
    let path = dir.join("tasks.jsonl");
    let body = (0..count)
        .map(|index| {
            json!({"task_id": format!("t{index}"), "instruction": "Call echo twice, then submit."})
                .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&path, body).unwrap();
    path
}

/// The Config v2 document for one agent run.
fn agent_config(url: &str, tasks: &Path, streaming: bool, workers: u32) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         \n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: {streaming}\n\
        \x20 agent:\n\
        \x20   kind: native\n\
        \x20   preset: echo\n\
        \x20   limits: {{ model_calls: 4 }}\n\
        \x20   sampling: {{ temperature: 0.0, max_output_tokens: 64 }}\n\
        \x20 dataset:\n\
        \x20   type: agent_tasks\n\
        \x20   path: {}\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: 4\n\
        \x20   concurrency: 2\n\
         \n\
         runtime:\n\
        \x20 workers: {workers}\n",
        tasks.display(),
    )
}

async fn echo_harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        chat_echo_script: true,
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await
}

/// Four sessions of the echo loop (echo, echo, submit) at concurrency 2: 12
/// standard records, three per session, each session one correlation id; the
/// mock saw every agent body carry the preset's tools and the run's model.
async fn run_agent_profile(workers: u32) {
    let harness = echo_harness().await;
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), 3);
    let config = dir.path().join("agent.yaml");
    fs::write(
        &config,
        agent_config(&harness.mock.url, &tasks, true, workers),
    )
    .unwrap();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    assert!(
        result.success(),
        "agent profile failed: {}\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.jsonl();
    let mut per_session: BTreeMap<String, usize> = BTreeMap::new();
    for record in &records {
        let correlation = record["metadata"]["x_correlation_id"]
            .as_str()
            .expect("every agent record carries its session's correlation id");
        *per_session.entry(correlation.to_owned()).or_default() += 1;
    }
    assert_eq!(
        records.len(),
        12,
        "four sessions of three model calls each: {per_session:?}\nrecord errors: {:?}\nstderr:\n{}",
        records
            .iter()
            .filter(|record| !record["error"].is_null())
            .map(|record| record["error"].to_string())
            .collect::<Vec<_>>(),
        result.stderr
    );
    assert_eq!(per_session.len(), 4, "four sessions: {per_session:?}");
    assert!(
        per_session.values().all(|calls| *calls == 3),
        "each session ran echo, echo, submit: {per_session:?}"
    );

    let bodies: Vec<Value> = harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    assert_eq!(bodies.len(), 12, "every model call reached the mock");
    for body in &bodies {
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["model"], json!(DEFAULT_MODEL));
        assert_eq!(body["tools"][0]["function"]["name"], json!("echo"));
        assert_eq!(body["messages"][0]["role"], json!("system"));
        assert_eq!(body["messages"][1]["role"], json!("user"));
        assert_eq!(
            body["messages"][1]["content"],
            json!("Call echo twice, then submit.")
        );
    }
}

/// The single-thread engine path.
#[tokio::test]
async fn profile_agent_echo_sessions_single_worker() {
    run_agent_profile(1).await;
}

/// The sharded thread-per-core path (`runtime.workers: 2`, independent
/// dispatch): each shard admits its slice of the sessions.
#[tokio::test]
async fn profile_agent_echo_sessions_sharded_workers() {
    run_agent_profile(2).await;
}

/// Two real worker-group processes execute controller-admitted task sessions.
/// Raw artifacts and captured bodies witness dynamic calls and corpus coverage.
#[tokio::test]
async fn profile_agent_two_worker_groups_session_and_duration_credits() {
    for (duration_bounded, artifact_transport, upload_enabled) in [
        (false, "http", "1"),
        (true, "http", "1"),
        (false, "velo", "1"),
        (true, "velo", "1"),
        (false, "http", "0"),
        (true, "http", "0"),
    ] {
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 2,
            chat_echo_script: true,
            request_capture_capacity: 8192,
            ..MockServerConfig::default()
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let tasks = dir.path().join("tasks.jsonl");
        // A duration run also proves a one-task corpus can serve two groups.
        let task_count = if duration_bounded { 1 } else { 3 };
        let instructions: Vec<String> = (0..task_count)
            .map(|index| format!("Call echo twice, then submit. Task {index}."))
            .collect();
        fs::write(
            &tasks,
            instructions
                .iter()
                .enumerate()
                .map(|(index, instruction)| {
                    json!({"task_id": format!("t{index}"), "instruction": instruction}).to_string()
                })
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let mut config = agent_config(&harness.mock.url, &tasks, true, 2);
        config.push_str("  worker_groups: 2\n  dispatch: centralized\n  ui: none\n");
        if duration_bounded {
            config = config.replace(
                "    sessions: 4\n",
                "    duration: 0.3\n    grace_period: 5.0\n",
            );
        }
        let config_path = dir.path().join("distributed-agent.yaml");
        fs::write(&config_path, config).unwrap();
        let result = harness.run_env(
            &format!(
                "--config {} --random-seed 7 --export-level raw --tokenizer builtin",
                config_path.display()
            ),
            &[
                ("AIPERF_ARTIFACT_TRANSPORT", artifact_transport),
                ("AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING", upload_enabled),
                ("AIPERF_DISTRIBUTED_COLLECT_TIMEOUT_SECS", "20"),
            ],
        );
        assert!(
            result.success(),
            "duration={duration_bounded}: {}\n{}",
            result.stdout,
            result.stderr
        );
        let records = result.artifacts.jsonl();
        assert!(
            !records.is_empty(),
            "the distributed phase admitted live sessions"
        );
        let mut sessions = BTreeMap::<String, usize>::new();
        for record in &records {
            assert!(record["error"].is_null(), "model call failed: {record}");
            *sessions
                .entry(
                    record["metadata"]["x_correlation_id"]
                        .as_str()
                        .unwrap()
                        .to_owned(),
                )
                .or_default() += 1;
        }
        assert!(
            sessions.values().all(|calls| *calls == 3),
            "all environment-free sessions drained their echo/echo/submit loop: {sessions:?}"
        );
        if !duration_bounded {
            assert_eq!(sessions.len(), 4);
            assert_eq!(
                records.len(),
                12,
                "session credits are not model-call credits"
            );
            let bodies: Vec<Value> = harness
                .mock
                .state
                .request_captures()
                .iter()
                .filter(|capture| capture.route == "/v1/chat/completions")
                .map(|capture| serde_json::from_slice(&capture.body).unwrap())
                .collect();
            assert_eq!(bodies.len(), 12);
            for instruction in &instructions {
                assert!(
                    bodies
                        .iter()
                        .any(|body| body["messages"][1]["content"].as_str()
                            == Some(instruction.as_str())),
                    "controller task-position coverage missed {instruction}"
                );
            }
        }
    }
}

/// Shared retention also applies to profile's cancellable agent workload,
/// on the single-thread and sharded compositions. Inspect the published files.
#[tokio::test]
async fn profile_agent_raw_capture_wall_cancel_retains_request_only_rows() {
    profile_agent_raw_capture_wall_cancel(false).await;
}

/// Streaming headers arrive before TTFT and survive cancellation independently
/// of response frames. They must not be discarded to manufacture request-only rows.
#[tokio::test]
async fn profile_agent_raw_capture_wall_cancel_retains_received_headers() {
    profile_agent_raw_capture_wall_cancel(true).await;
}

async fn profile_agent_raw_capture_wall_cancel(streaming: bool) {
    for workers in [1, 2] {
        let harness = AIPerfHarness::new_with(MockServerConfig {
            // Fast mode erases TTFT; park well beyond the session wall instead.
            workers: 2,
            ttft: 30_000.0,
            itl: 0.0,
            no_tokenizer: true,
            chat_echo_script: true,
            request_capture_capacity: 16,
            ..Default::default()
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let tasks = write_tasks(dir.path(), 1);
        let config = dir.path().join("cancel.yaml");
        // Non-streaming TTFT parks before headers, proving request-only retention.
        // Streaming parks after headers, proving partial wire evidence survives.
        // Leave admission time after the profile path's two-second stop guard.
        let authored = agent_config(&harness.mock.url, &tasks, streaming, workers).replace(
            "limits: { model_calls: 4 }",
            "limits: { model_calls: 4, wall_time_seconds: 5 }",
        );
        fs::write(&config, authored).unwrap();
        let result = harness.run(&format!(
            "--config {} --export-level raw --ui simple --tokenizer builtin",
            config.display()
        ));
        // No response succeeded: the existing all-cancelled exit is preserved.
        assert_eq!(
            result.exit_code, 1,
            "workers={workers}: {}\n{}",
            result.stdout, result.stderr
        );
        assert!(
            result
                .stdout
                .contains("all_requests_cancelled: All 4 inference request(s) were cancelled"),
            "workers={workers}: {}",
            result.stdout
        );
        let raw = result.artifacts.raw_records();
        let records = result.artifacts.jsonl();
        let received: Vec<Value> = harness
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .map(|capture| serde_json::from_slice(&capture.body).unwrap())
            .collect();
        assert_eq!(raw.len(), 4, "one cancelled model call per session");
        assert_eq!(records.len(), raw.len());
        assert_eq!(received.len(), raw.len(), "every request reached the mock");
        for row in raw {
            let record = records
                .iter()
                .find(|record| {
                    record["metadata"]["x_request_id"] == row["metadata"]["x_request_id"]
                })
                .expect("standard UUID join");
            assert!(
                received.contains(&row["payload"]),
                "workers={workers}: retained authored request; row={row}; received={received:?}"
            );
            let expected_message = if streaming {
                "HTTP operation cancelled"
            } else {
                "request cancelled before a completed transport exchange was retained"
            };
            assert_eq!(
                row["error"],
                json!({
                    "code": 499, "type": "RequestCancellationError",
                    "message": expected_message
                }),
                "workers={workers}, streaming={streaming}: retained cancellation row={row}"
            );
            // The oracle's raw writer suppresses response headers by
            // construction, streaming or not.
            assert!(row.get("response_headers").is_none());
            if streaming {
                assert_eq!(row["status"], 200);
            } else {
                assert!(row.get("status").is_none());
            }
            assert_eq!(row["responses"], json!([]));
            assert_eq!(record["error"]["message"], "HTTP operation cancelled");
            assert_eq!(
                row["metadata"]["was_cancelled"],
                record["metadata"]["was_cancelled"]
            );
            assert_eq!(
                row["metadata"]["request_end_monotonic_ns"],
                record["metadata"]["request_end_monotonic_ns"]
            );
            assert_eq!(
                row["metadata"]["cancellation_time_monotonic_ns"],
                record["metadata"]["cancellation_time_monotonic_ns"]
            );
            assert!(row["start_perf_ns"].is_i64());
        }
    }
}

/// Every agent model call carries the endpoint credential, exactly as a
/// dataset request on the same endpoint does (the seam, on the
/// `aiperf profile` side): the session envelope resolves the prepared
/// endpoint's headers, so an `apiKey` reaches the wire as the bearer
/// `Authorization` header. The key is wire state only: no artifact records it.
#[tokio::test]
async fn profile_agent_calls_carry_the_endpoint_credential() {
    const KEY: &str = "sk-profile-agent-probe";
    let harness = echo_harness().await;
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), 1);
    let config = dir.path().join("keyed.yaml");
    let document = agent_config(&harness.mock.url, &tasks, true, 1).replace(
        "    streaming: true\n",
        &format!("    streaming: true\n    apiKey: {KEY}\n"),
    );
    assert!(document.contains(KEY), "the key is authored");
    fs::write(&config, document).unwrap();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    assert!(
        result.success(),
        "keyed agent profile failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let chat: Vec<_> = harness
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(chat.len(), 12, "every agent model call reached the mock");
    let expected = format!("Bearer {KEY}");
    for capture in &chat {
        let authorization = capture
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| String::from_utf8_lossy(value).into_owned());
        assert_eq!(
            authorization.as_deref(),
            Some(expected.as_str()),
            "every agent model call carries the endpoint credential"
        );
    }
    let mut pending = vec![result.artifacts.dir.clone()];
    let mut scanned = 0_usize;
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                scanned += 1;
                let bytes = fs::read(entry.path()).unwrap();
                assert!(
                    !bytes
                        .windows(KEY.len())
                        .any(|window| window == KEY.as_bytes()),
                    "{} records the endpoint credential",
                    entry.path().display()
                );
            }
        }
    }
    assert!(scanned > 0, "the no-leak walk saw the run's artifacts");
}

/// Complete Chat JSON follows the same native tool loop without SSE-only fields.
#[tokio::test]
async fn profile_agent_accepts_non_streaming_chat_json() {
    let harness = echo_harness().await;
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), 1);
    let config = dir.path().join("agent.yaml");
    fs::write(&config, agent_config(&harness.mock.url, &tasks, false, 1)).unwrap();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    assert_eq!(
        result.artifacts.jsonl().len(),
        12,
        "four echo/echo/submit sessions"
    );
    let bodies: Vec<Value> = harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    assert_eq!(bodies.len(), 12);
    for body in bodies {
        assert_eq!(body["stream"], false);
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert!(body.get("stream_options").is_none());
    }
}

/// The Config v2 document for a session-arrival (poisson) agent phase.
fn arrival_config(url: &str, tasks: &Path, dispatch: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: 7\n\
         \n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 agent:\n\
        \x20   kind: native\n\
        \x20   preset: echo\n\
        \x20   limits: {{ model_calls: 4 }}\n\
        \x20   sampling: {{ temperature: 0.0, max_output_tokens: 64 }}\n\
        \x20 dataset:\n\
        \x20   type: agent_tasks\n\
        \x20   path: {}\n\
        \x20 profiling:\n\
        \x20   type: poisson\n\
        \x20   rate: {ARRIVAL_RATE}\n\
        \x20   duration: {ARRIVAL_SECONDS}\n\
        \x20 runtime:\n\
        \x20   workers: {ARRIVAL_WORKERS}\n\
        \x20   dispatch: {dispatch}\n",
        tasks.display(),
    )
}

/// Session arrivals per second in the arrival-rate proof.
const ARRIVAL_RATE: u32 = 20;
/// Phase duration (seconds) in the arrival-rate proof.
const ARRIVAL_SECONDS: u32 = 3;
/// Single-host worker threads in the arrival-rate proof.
const ARRIVAL_WORKERS: u32 = 4;

/// Claim 10: a `poisson` phase at rate `r` on `W = 4` single-host workers
/// admits sessions at the aggregate rate `r`, not `W·r`, under `independent`
/// (each worker paces a `1/W` slice, staggered). With `r = 20/s` for 3 s the expected
/// session count is 60; `W·r` would be 240. Session starts are the raw
/// records' first-call start times per correlation id.
async fn arrival_rate_is_global(dispatch: &str) {
    let harness = echo_harness().await;
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), 8);
    let config = dir.path().join("arrival.yaml");
    fs::write(&config, arrival_config(&harness.mock.url, &tasks, dispatch)).unwrap();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    assert!(
        result.success(),
        "agent arrival run failed ({dispatch}): {}\n{}",
        result.stdout,
        result.stderr
    );
    let mut first_start: BTreeMap<String, i64> = BTreeMap::new();
    for record in result.artifacts.jsonl() {
        let correlation = record["metadata"]["x_correlation_id"]
            .as_str()
            .expect("a correlation id")
            .to_owned();
        let start = record["metadata"]["request_start_ns"]
            .as_i64()
            .or_else(|| record["metadata"]["request_start_monotonic_ns"].as_i64())
            .expect("a request start");
        first_start
            .entry(correlation)
            .and_modify(|value| *value = (*value).min(start))
            .or_insert(start);
    }
    let sessions = first_start.len() as f64;
    let expected = f64::from(ARRIVAL_RATE * ARRIVAL_SECONDS);
    eprintln!("agent arrival ({dispatch}): {sessions} sessions, expected ~{expected}");
    assert!(
        sessions >= expected * 0.5 && sessions <= expected * 1.6,
        "{dispatch}: {sessions} sessions in {ARRIVAL_SECONDS}s at {ARRIVAL_RATE}/s across \
         {ARRIVAL_WORKERS} workers; the aggregate rate must be r, not W*r"
    );
}

#[tokio::test]
async fn profile_agent_session_arrivals_are_global_under_independent() {
    arrival_rate_is_global("independent").await;
}

/// The run label every agent sandbox carries (eval's Docker factory).
const RUN_LABEL: &str = "aiperf.agent.environment.run";

/// The `aiperf profile` run labels of every container still carrying one.
fn profile_sandbox_labels() -> std::collections::BTreeSet<String> {
    let output = std::process::Command::new("docker")
        .args([
            "ps",
            "--all",
            "--filter",
            &format!("label={RUN_LABEL}"),
            "--format",
            &format!("{{{{.Label \"{RUN_LABEL}\"}}}}"),
        ])
        .output()
        .expect("docker ps runs");
    assert!(output.status.success(), "docker ps failed: {output:?}");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|label| label.starts_with("aiperf-profile-"))
        .map(str::to_owned)
        .collect()
}

/// Docker lane: with `allow_docker: true` and a `requests:` stop,
/// the phase ends while a sandboxed session is inside a live tool call, so
/// the workload future is dropped mid-command and the
/// `AgentEnvironmentSidecar`'s finish must drain the reaper and sweep the
/// phase label.
///
/// The shape is load-bearing. Each session plans `model_calls: 3`, and the
/// mock scripts `true` then `sleep 120` per conversation. A `requests:`
/// budget completes at request issuance, so a session whose own request
/// ends the budget never launches its next tool; the live command must
/// belong to an earlier session. A `constant` session-arrival rate of 2/s
/// admits B under main's native `sent + owed < 4` predicate. Its first response is
/// held until the daemon witnesses session A's real `sleep 120`, so Docker
/// startup cannot let both sessions issue their second calls before either
/// tool starts. B's second call is the fourth request and stops A's live
/// sleep. One worker keeps the budget
/// whole. The test watches the daemon: a `sleep 120` launch must occur, the
/// run must end far below the preset's 60 s command timeout (so the stop
/// interrupted the live Docker command rather than waiting it out), exactly
/// two sessions run, and no container carrying this run's label survives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a Docker daemon, the static command authority and alpine:3.20"]
async fn profile_agent_docker_sandboxes_are_swept_when_a_requests_stop_drops_live_sessions() {
    use std::sync::{Arc, Mutex};

    use axum::{Router, body::Body, extract::State, http::HeaderMap, routing::post};

    #[derive(Clone)]
    struct Gate {
        first_session: Arc<Mutex<Option<String>>>,
        live_sleep: tokio::sync::watch::Receiver<bool>,
        client: reqwest::Client,
        upstream: String,
    }

    async fn forward(
        State(gate): State<Gate>,
        headers: HeaderMap,
        body: axum::body::Bytes,
    ) -> axum::http::Response<Body> {
        let session = headers["x-correlation-id"].to_str().unwrap();
        let is_second_session = {
            let mut first = gate.first_session.lock().unwrap();
            first.get_or_insert_with(|| session.to_owned()) != session
        };
        if is_second_session {
            let mut live_sleep = gate.live_sleep.clone();
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                while !*live_sleep.borrow_and_update() {
                    live_sleep
                        .changed()
                        .await
                        .expect("Docker witness stays live");
                }
            })
            .await
            .expect(
                "the first session must enter its real Docker sleep before the second responds",
            );
        }
        let response = gate
            .client
            .post(&gate.upstream)
            .headers(headers)
            .body(body)
            .send()
            .await
            .unwrap();
        let status = response.status();
        let mut headers = response.headers().clone();
        let body = response.bytes().await.unwrap();
        eprintln!(
            "Docker fixture forward status={status} upstream_length={:?} upstream_framing={:?} bytes={}",
            headers.get(axum::http::header::CONTENT_LENGTH),
            headers.get(axum::http::header::TRANSFER_ENCODING),
            body.len(),
        );
        // This hop owns an exact-size body; do not copy the upstream stream's
        // chunked framing alongside Axum's generated Content-Length.
        if let Some(connection) = headers.remove(axum::http::header::CONNECTION)
            && let Ok(connection) = connection.to_str()
        {
            for name in connection.split(',').map(str::trim) {
                headers.remove(name);
            }
        }
        for name in [
            "content-length",
            "transfer-encoding",
            "trailer",
            "keep-alive",
            "upgrade",
        ] {
            headers.remove(name);
        }
        let mut response = axum::http::Response::new(Body::from(body));
        *response.status_mut() = status;
        *response.headers_mut() = headers;
        response
    }
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["true".to_owned(), "sleep 120".to_owned()],
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    let (live_sleep, sleep_witness) = tokio::sync::watch::channel(false);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let gate = Gate {
        first_session: Arc::new(Mutex::new(None)),
        live_sleep: sleep_witness,
        client: reqwest::Client::builder().no_proxy().build().unwrap(),
        upstream: format!("{}/v1/chat/completions", harness.mock.url),
    };
    let router = Router::new()
        .route("/v1/chat/completions", post(forward))
        .with_state(gate);
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    struct FixtureImage(String);
    impl Drop for FixtureImage {
        fn drop(&mut self) {
            let _ = std::process::Command::new("docker")
                .args(["image", "rm", &self.0])
                .output();
        }
    }
    let image = FixtureImage(format!(
        "aiperf-hs11-witness:{}",
        uuid::Uuid::new_v4().simple()
    ));
    let tagged = std::process::Command::new("docker")
        .args(["tag", "alpine:3.20", &image.0])
        .output()
        .expect("tag the fixture image");
    assert!(
        tagged.status.success(),
        "fixture image tag failed: {tagged:?}"
    );
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), 2);
    let config = dir.path().join("docker.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             \n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20 agent:\n\
            \x20   kind: native\n\
            \x20   preset: aiperf-shell-v1\n\
            \x20   limits: {{ model_calls: 3 }}\n\
            \x20   sampling: {{ temperature: 0.0, max_output_tokens: 64 }}\n\
            \x20   environment: {{ kind: docker, allow_docker: true, image: \"{}\" }}\n\
            \x20 dataset:\n\
            \x20   type: agent_tasks\n\
            \x20   path: {}\n\
            \x20 profiling:\n\
            \x20   type: constant\n\
            \x20   rate: 2\n\
            \x20   requests: 4\n\
             \n\
             runtime:\n\
            \x20 workers: 1\n",
            url,
            image.0,
            tasks.display(),
        ),
    )
    .unwrap();
    let before = profile_sandbox_labels();
    let mut events = std::process::Command::new("docker")
        .args([
            "events",
            "--filter",
            &format!("label={RUN_LABEL}"),
            "--format",
            &format!(
                "{{{{.Action}}}}|{{{{index .Actor.Attributes \"{RUN_LABEL}\"}}}}|{{{{.Actor.ID}}}}"
            ),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("docker events runs");
    let event_stream = events.stdout.take().expect("docker events stdout");
    let known_labels = before.clone();
    let fixture_image = image.0.clone();
    let watcher = std::thread::spawn(move || {
        use std::io::BufRead;
        let mut run_events = Vec::new();
        let mut saw_live_sleep = false;
        for line in std::io::BufReader::new(event_stream)
            .lines()
            .map_while(Result::ok)
        {
            let Some((action, identity)) = line.split_once('|') else {
                continue;
            };
            let Some((label, container)) = identity.split_once('|') else {
                continue;
            };
            if !label.starts_with("aiperf-profile-") || known_labels.contains(label) {
                continue;
            }
            // Commands cross via a staged payload, not their text in exec argv.
            // Observe the actual process while this run's command is alive.
            if action.starts_with("exec_start") && !saw_live_sleep {
                let inspected = std::process::Command::new("docker")
                    .args(["inspect", "--format", "{{.Config.Image}}", container])
                    .output()
                    .expect("inspect fixture container image");
                if !inspected.status.success()
                    || String::from_utf8_lossy(&inspected.stdout).trim() != fixture_image
                {
                    continue;
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while std::time::Instant::now() < deadline {
                    let top = std::process::Command::new("docker")
                        .args(["top", container, "-eo", "pid,args"])
                        .output()
                        .expect("docker top runs");
                    if !top.status.success() {
                        break;
                    }
                    if String::from_utf8_lossy(&top.stdout)
                        .lines()
                        .any(|process| process.ends_with("sleep 120"))
                    {
                        saw_live_sleep = true;
                        live_sleep.send_replace(true);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            run_events.push(line);
        }
        (run_events, saw_live_sleep)
    });
    let started = std::time::Instant::now();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    let elapsed = started.elapsed();
    server.abort();
    // Let the daemon flush the teardown's events, then stop the watcher.
    std::thread::sleep(std::time::Duration::from_secs(1));
    events.kill().expect("stop docker events");
    events.wait().expect("docker events exit");
    let (run_events, saw_live_sleep) = watcher.join().expect("docker process witness");
    assert!(
        result.success(),
        "agent docker profile failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.jsonl();
    assert_eq!(
        records.len(),
        4,
        "the requests stop bounds the phase: {}",
        result.stderr
    );
    let sessions: std::collections::BTreeSet<&str> = records
        .iter()
        .map(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .expect("every agent record carries its session's correlation id")
        })
        .collect();
    assert_eq!(
        sessions.len(),
        2,
        "both sessions started: {sessions:?}\n{}",
        result.stderr
    );
    assert!(
        saw_live_sleep,
        "a session's sleep must be running when the budget ends: {run_events:#?}\n{}",
        result.stderr
    );
    assert!(
        run_events.iter().any(|event| event.starts_with("destroy")),
        "the teardown removed the sandboxes: {run_events:#?}"
    );
    // The preset's command timeout is 60 s: a run that waited the sleep out
    // would take at least that long.
    assert!(
        elapsed < std::time::Duration::from_secs(40),
        "the stop must interrupt the live sleep, not wait for the command timeout: \
         {elapsed:?}\n{}",
        result.stderr
    );
    // A `bash` reply reached the model: the commands ran in the sandboxes.
    assert!(
        harness.mock.state.request_captures().iter().any(|capture| {
            serde_json::from_slice::<Value>(&capture.body).is_ok_and(|body| {
                body["messages"]
                    .as_array()
                    .is_some_and(|messages| messages.iter().any(|m| m["role"] == "tool"))
            })
        }),
        "no sandbox tool reply reached the endpoint:\n{}",
        result.stderr
    );
    // The teardown's own account (reaper leaks, sweep removals or failures)
    // stays in the test log on success too, so a slow teardown is visible.
    for line in result
        .stderr
        .lines()
        .filter(|line| line.contains("sandbox") || line.contains("sweep"))
    {
        eprintln!("claim-9 teardown: {line}");
    }
    let leaked: Vec<String> = profile_sandbox_labels()
        .difference(&before)
        .cloned()
        .collect();
    assert!(
        leaked.is_empty(),
        "profile sandboxes survived the phase end: {leaked:?}\n{}",
        result.stderr
    );
}

/// Actual native-profile retry, admission and dead-endpoint behavior.
mod hs11_retry {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use axum::{Router, body::Body, extract::State, http::Response, routing::post};

    use super::*;

    async fn reply(State(calls): State<Arc<AtomicUsize>>) -> Response<Body> {
        let index = calls.fetch_add(1, Ordering::SeqCst);
        if index < 2 {
            return Response::builder()
                .status(429)
                .header("content-type", "application/json")
                .body(Body::from(r#"{"error":{"message":"scripted rate limit"}}"#))
                .unwrap();
        }
        let chunk = json!({"id":"retry-success","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"submit-1","type":"function","function":{"name":"submit","arguments":"{}"}}]},"finish_reason":"tool_calls"}]});
        let usage = json!({"id":"retry-success","choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}});
        Response::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from(format!(
                "data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n"
            )))
            .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hs11_native_profile_session_count_keeps_two_transient_retries() {
        let harness = echo_harness().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new()
            .route("/v1/chat/completions", post(reply))
            .with_state(calls.clone());
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let tasks = write_tasks(dir.path(), 1);
        let config = dir.path().join("agent.yaml");
        let document = agent_config(&url, &tasks, true, 1)
            .replace("model_calls: 4", "model_calls: 1")
            .replace(
                "    preset: echo\n",
                "    preset: echo\n    retry: { max_attempts: 3 }\n",
            )
            .replace("sessions: 4", "sessions: 1")
            .replace("concurrency: 2", "concurrency: 1");
        fs::write(&config, &document).unwrap();
        let result = harness.run(&format!(
            "--config {} --export-level raw --ui simple --tokenizer builtin",
            config.display()
        ));
        server.abort();
        let records = result.artifacts.jsonl();
        let summary: Vec<String> = records
            .iter()
            .map(|record| {
                format!(
                    "status={} error={} retry_of={} x_request_id={}",
                    record["metadata"]["http_status"],
                    record["error"],
                    record["retry_of"],
                    record["metadata"]["x_request_id"]
                )
            })
            .collect();
        let tail: Vec<&str> = result.stderr.lines().rev().take(60).collect();
        eprintln!(
            "HS11-REVIEW-CLI calls={} records={} success={}\n{summary:#?}\nconfig:\n{document}\nstderr tail (reversed):\n{tail:#?}",
            calls.load(Ordering::SeqCst),
            records.len(),
            result.success()
        );
        assert!(
            result.success(),
            "stdout={} stderr={}",
            result.stdout,
            result.stderr
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "both transient retries must reach the provider: {summary:#?}"
        );
        assert_eq!(records.len(), 3, "{summary:#?}");
        assert!(records[0].get("retry_of").is_none());
        for index in 1..3 {
            assert_eq!(
                records[index]["retry_of"],
                records[index - 1]["metadata"]["x_request_id"]
            );
            assert_eq!(
                records[index]["metadata"]["x_correlation_id"],
                records[0]["metadata"]["x_correlation_id"]
            );
        }
    }

    async fn always_unavailable(State(calls): State<Arc<AtomicUsize>>) -> Response<Body> {
        calls.fetch_add(1, Ordering::SeqCst);
        Response::builder()
            .status(503)
            .header("content-type", "application/json")
            .body(Body::from(r#"{"error":{"message":"scripted outage"}}"#))
            .unwrap()
    }

    /// A persistently unavailable endpoint (always 503) under a sessions-only
    /// profile with `concurrency < sessions` and no authored wall: pre-HS-11
    /// each session failed fast; the run must still end on its own.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hs11_native_profile_dead_endpoint_terminates_without_signal() {
        let harness = echo_harness().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new()
            .route("/v1/chat/completions", post(always_unavailable))
            .with_state(calls.clone());
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let tasks = write_tasks(dir.path(), 2);
        let config = dir.path().join("agent.yaml");
        let document = agent_config(&url, &tasks, true, 1)
            .replace("sessions: 4", "sessions: 2")
            .replace("concurrency: 2", "concurrency: 1");
        fs::write(&config, &document).unwrap();
        let started = std::time::Instant::now();
        let result = harness.run_timeout(
            &format!(
                "--config {} --export-level raw --ui simple --tokenizer builtin",
                config.display()
            ),
            20,
        );
        let elapsed = started.elapsed();
        server.abort();
        let tail: Vec<&str> = result.stderr.lines().rev().take(40).collect();
        eprintln!(
            "HS11-REVIEW-DEAD calls={} elapsed={elapsed:?} exit={}\nconfig:\n{document}\nstderr tail (reversed):\n{tail:#?}",
            calls.load(Ordering::SeqCst),
            result.exit_code
        );
        assert!(
            elapsed < std::time::Duration::from_secs(15),
            "the run must end on its own, not by the harness signal at 20 s: calls={} elapsed={elapsed:?}",
            calls.load(Ordering::SeqCst)
        );
        assert!(!result.stderr.contains("received termination signal"));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "default profile fails each session promptly"
        );
        let records = result.artifacts.jsonl();
        let sessions: std::collections::BTreeSet<_> = records
            .iter()
            .map(|record| record["metadata"]["x_correlation_id"].as_str().unwrap())
            .collect();
        assert_eq!(records.len(), 2);
        assert_eq!(sessions.len(), 2, "the second session must start");
    }
}
