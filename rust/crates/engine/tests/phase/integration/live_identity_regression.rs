// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real HTTP path with a deterministic measurement clock, not wall-time repeatability.
//!
//! The production colocated HTTP factory accepts the injected measurement clock;
//! it does not know which implementation it receives. No fake transport or
//! post-hoc measurement rewriting is used. Canonical raw JSONL is compared byte
//! for byte, replacing only the explicitly named identity metadata values.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::identity::{IdentityScope, absolute_lane};
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_engine::kernel::agent::runner::AgentRunResult;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_engine::phase::agent::plane::TrialRequestPlane;
use aiperf_engine::phase::agent::session_runner::{AgentSessionRequest, AgentTask};
use aiperf_results::records::OutputsWallClock;
use aiperf_workloads::agent::presets;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::post;
use bytes::Bytes;
use serde_json::value::RawValue;
use serde_json::{Value, json};

const DOCUMENT: &str = r#"{"seed":7,"model":"mock","instruction":"task"}"#;

fn profile(document: &Value, url: &str) -> PreparedEndpointProfile {
    let mut endpoint = serde_json::to_value(
        aiperf_core::config::model::endpoint::Endpoint::materialized("chat", Vec::new()),
    )
    .unwrap();
    endpoint.as_object_mut().unwrap().extend(
        json!({"type":"chat", "urls":[url], "streaming":true})
            .as_object()
            .unwrap()
            .clone(),
    );
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "u12".into(),
        artifact_dir: Default::default(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(serde_json::from_value(endpoint).unwrap()),
            ..Default::default()
        },
        cli_command: None,
        label: "u12".into(),
        random_seed: Some(document["seed"].as_u64().unwrap()),
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    PreparedEndpointProfile {
        profile: aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &run, &registry,
        )
        .unwrap()
        .remove(0),
        model: document["model"].as_str().unwrap().into(),
    }
}

async fn execute_document(document: &Value, url: &str) -> Vec<CapturedRecord> {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let identity = IdentityScope {
        seed: document["seed"].as_u64().unwrap(),
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    };
    let plane =
        TrialRequestPlane::open(&profile(document, url), clock, true, None, identity).unwrap();
    let runner = plane.session_runner(Rc::new(TrajectoryStore::new()));
    let task = AgentTask {
        task_id: "instruction".into(),
        instruction: document["instruction"].as_str().unwrap().into(),
        endpoint: plane.endpoint().clone(),
    };
    let attempt = tempfile::tempdir().unwrap();
    let outcome = runner
        .run(
            AgentSessionRequest {
                trajectory_metadata: None,
                spec: presets::echo_spec(4, document["instruction"].as_str().unwrap()).unwrap(),
                task: &task,
                tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                    Bytes::from_static(b"{}"),
                ))),
                cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                allowance: None,
            },
            attempt.path(),
        )
        .await;
    assert!(matches!(outcome, AgentRunResult::Stopped(_)), "{outcome:?}");
    let finished = plane.finish("u12").await.unwrap();
    assert_eq!(finished.records.len(), 1);
    assert!(
        finished.records[0].raw.is_some(),
        "raw HTTP exchange must survive"
    );
    finished.records
}

fn raw_row(record: &CapturedRecord) -> String {
    let mut bytes = Vec::new();
    aiperf_results::records::writers::write_raw_record_jsonl_row(
        &mut bytes,
        record,
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &OutputsWallClock::Virtual,
    )
    .unwrap();
    String::from_utf8(bytes).unwrap()
}

/// Replace exact borrowed JSON value spans, never deserialize/reserialize the
/// payload: whitespace, key ordering, content, measurements and response bytes
/// outside these spans remain part of the byte comparison.
fn normalize_identities(row: &str) -> String {
    let root: BTreeMap<&str, &RawValue> = serde_json::from_str(row).unwrap();
    let metadata: BTreeMap<&str, &RawValue> = serde_json::from_str(root["metadata"].get()).unwrap();
    let mut replacements = Vec::new();
    for (field, replacement) in [
        // Request UUID owns this request; it is not prompt content or a metric.
        ("x_request_id", "\"REQUEST_ID\""),
        // Correlation and lineage keys are session identities, not measurements.
        ("x_correlation_id", "\"SESSION_ID\""),
        ("root_correlation_id", "\"ROOT_SESSION_ID\""),
        ("parent_correlation_id", "\"PARENT_SESSION_ID\""),
    ] {
        if let Some(value) = metadata.get(field) {
            let raw = value.get();
            let start = raw.as_ptr() as usize - row.as_ptr() as usize;
            assert!(start + raw.len() <= row.len());
            replacements.push((start, start + raw.len(), replacement));
        }
    }
    // Virtual measurement has no epoch; no timestamp or duration is normalized.
    for field in [
        "credit_issued_ns",
        "request_start_ns",
        "request_ack_ns",
        "request_end_ns",
    ] {
        assert!(
            !metadata.contains_key(field),
            "virtual clock must not fabricate epochs"
        );
    }
    replacements.sort_unstable_by_key(|(start, _, _)| *start);
    let mut normalized = row.to_owned();
    for (start, end, replacement) in replacements.into_iter().rev() {
        normalized.replace_range(start..end, replacement);
    }
    normalized
}

async fn submit(State(bodies): State<Arc<Mutex<Vec<Bytes>>>>, body: Bytes) -> impl IntoResponse {
    bodies.lock().unwrap().push(body);
    let reply = concat!(
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"submit\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    ([("content-type", "text/event-stream")], reply)
}

struct Server(tokio::task::JoinHandle<()>);
impl Drop for Server {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Run the same assertion with AIPERF_TEST_IDENTITY_INJECT=content or body_identity
/// for the two injected-red receipts. This selector exists only in this test.
#[tokio::test(flavor = "current_thread")]
async fn same_seed_live_http_raw_records_repeat_without_identity_leaks() {
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let app = axum::Router::new()
        .route("/v1/chat/completions", post(submit))
        .with_state(bodies.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let _server = Server(tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    }));
    tokio::task::LocalSet::new()
        .run_until(async {
            let authored: Value = serde_json::from_str(DOCUMENT).unwrap();
            let first = execute_document(&authored, &url).await;
            let mut second_document = authored.clone();
            match std::env::var("AIPERF_TEST_IDENTITY_INJECT").as_deref() {
                Ok("content") => second_document["instruction"] = json!("perturbed task content"),
                Ok("body_identity") => {
                    second_document["instruction"] = json!(format!("task {}", first[0].uuid))
                }
                Err(std::env::VarError::NotPresent) => {}
                other => panic!("unknown test-only identity injection: {other:?}"),
            }
            let second = execute_document(&second_document, &url).await;
            assert_eq!(
                bodies.lock().unwrap().len(),
                2,
                "both independent runs crossed real TCP HTTP"
            );
            let first_raw = raw_row(&first[0]);
            let second_raw = raw_row(&second[0]);
            eprintln!("U12_FIRST_RAW={first_raw}");
            eprintln!("U12_SECOND_RAW={second_raw}");
            assert_eq!(
                normalize_identities(&first_raw),
                normalize_identities(&second_raw)
            );
        })
        .await;
}
