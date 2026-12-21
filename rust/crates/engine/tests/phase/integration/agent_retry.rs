// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fault-scripted HTTP proof of retries inside one native trial.

use std::num::NonZeroU64;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::{Router, body::Body, extract::State, http::Response, routing::post};
use bytes::Bytes;
use serde_json::{Value, json};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::identity::{IdentityScope, absolute_lane};
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_workloads::agent::cancel::SessionCancel;
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentTask,
};

fn identity_scope() -> IdentityScope {
    IdentityScope {
        seed: 5,
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    }
}

struct Finished {
    records: Vec<aiperf_core::model::metrics::captured::CapturedRecord>,
    metrics_config: aiperf_core::model::metrics::MetricsConfig,
    retire_errors: u64,
}

struct Script {
    statuses: Vec<u16>,
    retry_after: Option<String>,
    calls: AtomicUsize,
    requests: Mutex<Vec<Bytes>>,
}

// Test-only script opcodes, not statuses sent on the wire.
const PRECONTENT_RESET: u16 = 701;
const POSTCONTENT_RESET: u16 = 702;
const HANG_AFTER_HEADERS: u16 = 703;

fn with_retry_after(
    response: axum::http::response::Builder,
    value: Option<&str>,
) -> axum::http::response::Builder {
    match value {
        Some("script:nontext") => response.header(
            "Retry-After",
            axum::http::HeaderValue::from_bytes(b"\x80").unwrap(),
        ),
        Some("script:duplicate") => response
            .header("Retry-After", "1")
            .header("Retry-After", "2"),
        Some(value) => response.header("Retry-After", value),
        None => response,
    }
}

fn reset_response(has_content: bool, retry_after: Option<&str>) -> Response<Body> {
    let chunk = if has_content {
        json!({"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]})
    } else {
        json!({"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]})
    };
    let stream = futures::stream::unfold(0_u8, move |stage| {
        let chunk = chunk.clone();
        async move {
            match stage {
                0 => Some((
                    Ok::<_, std::io::Error>(Bytes::from(format!("data: {chunk}\n\n"))),
                    1,
                )),
                1 => {
                    // Let the first frame flush before tearing down the body.
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    Some((
                        Err(std::io::Error::new(
                            std::io::ErrorKind::ConnectionReset,
                            "scripted reset",
                        )),
                        2,
                    ))
                }
                _ => None,
            }
        }
    });
    with_retry_after(Response::builder(), retry_after)
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn reply(State(script): State<Arc<Script>>, body: Bytes) -> Response<Body> {
    script.requests.lock().unwrap().push(body);
    let index = script.calls.fetch_add(1, Ordering::SeqCst);
    let status = script.statuses.get(index).copied().unwrap_or(200);
    if status == PRECONTENT_RESET || status == POSTCONTENT_RESET {
        return reset_response(status == POSTCONTENT_RESET, script.retry_after.as_deref());
    }
    if status == HANG_AFTER_HEADERS {
        return Response::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(futures::stream::pending::<
                Result<Bytes, std::io::Error>,
            >()))
            .unwrap();
    }
    let mut response = Response::builder().status(status);
    if status != 200 {
        response = with_retry_after(response, script.retry_after.as_deref());
        let message = if status == 400 {
            "This model's maximum context length is 10 tokens"
        } else {
            "scripted fault"
        };
        return response
            .header("content-type", "application/json")
            .body(Body::from(json!({"error":{"message":message}}).to_string()))
            .unwrap();
    }
    let chunk = json!({"id":"reply", "choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"submit-1","type":"function","function":{"name":"submit","arguments":"{}"}}]},"finish_reason":"tool_calls"}]});
    let usage = json!({"id":"reply", "choices":[], "usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}});
    response
        .header("content-type", "text/event-stream")
        .body(Body::from(format!(
            "data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n"
        )))
        .unwrap()
}

fn profile(url: &str) -> PreparedEndpointProfile {
    // The strict endpoint wire requires every materialized member; the fixture
    // authors only the dialect, URL and streaming flag over the endpoint
    // owner's declared defaults.
    let mut endpoint =
        aiperf_core::config::model::endpoint::Endpoint::materialized("chat", vec![url.to_owned()]);
    endpoint.streaming = true;
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "retry-proof".into(),
        artifact_dir: Default::default(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(endpoint),
            ..Default::default()
        },
        cli_command: None,
        label: "test".into(),
        random_seed: None,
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
        model: "mock".into(),
    }
}

async fn run(
    statuses: Vec<u16>,
    retry_after: Option<String>,
    raw: bool,
    wall_ns: u64,
    cancel_after_call: usize,
) -> (AgentStopReason, Finished, Arc<Script>) {
    let script = Arc::new(Script {
        statuses,
        retry_after,
        calls: AtomicUsize::new(0),
        requests: Mutex::new(Vec::new()),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server_script = script.clone();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new()
                .route("/v1/chat/completions", post(reply))
                .with_state(server_script),
        )
        .await
        .unwrap();
    });
    let clock: Rc<dyn Clock> = RealClock::new();
    let plane = TrialRequestPlane::open(&profile(&url), clock.clone(), raw, None, identity_scope())
        .unwrap();
    let runner = plane.session_runner(Rc::new(
        aiperf_engine::kernel::agent::trajectory::TrajectoryStore::new(),
    ));
    let task = AgentTask {
        task_id: "retry-task".into(),
        instruction: "submit now".into(),
        endpoint: plane.endpoint().clone(),
    };
    let mut spec = aiperf_workloads::agent::presets::echo_spec(1, "task").unwrap();
    Arc::make_mut(&mut spec).limits.wall_time_ns = NonZeroU64::new(wall_ns);
    Arc::make_mut(&mut spec).model_retry.max_attempts = std::num::NonZeroU32::new(3).unwrap();
    Arc::make_mut(&mut spec).model_retry.seed = 7;
    let cancel = SessionCancel::eval();
    let cancellation = cancel.abort.clone();
    let dir = tempfile::tempdir().unwrap();
    let aborter = if cancel_after_call > 0 {
        let script = script.clone();
        let clock = clock.clone();
        Some(tokio::task::spawn_local(async move {
            while script.calls.load(Ordering::SeqCst) < cancel_after_call {
                tokio::task::yield_now().await;
            }
            clock.sleep(200_000_000).await;
            cancellation.fire(CancelSource::Operator);
        }))
    } else {
        None
    };
    let tools =
        aiperf_workloads::agent::presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
    let outcome = runner
        .run(
            AgentSessionRequest {
                trajectory_metadata: None,
                spec,
                task: &task,
                tools: Some(Rc::new(tools)),
                cancel,
                allowance: None,
            },
            dir.path(),
        )
        .await
        .into_outcome_without_admission();
    if let Some(aborter) = aborter {
        aborter.await.unwrap();
    }
    let finished = plane.finish("eval").await.unwrap();
    server.abort();
    (
        outcome.stop,
        Finished {
            records: finished.records,
            metrics_config: finished.metrics_config,
            retire_errors: finished.report.session_retire_errors,
        },
        script,
    )
}

fn rows(finished: &Finished) -> Vec<Value> {
    finished
        .records
        .iter()
        .map(|record| {
            let mut bytes = Vec::new();
            aiperf_results::records::write_record_jsonl_row(
                &mut bytes,
                record,
                &finished.metrics_config,
                false,
                &aiperf_results::records::OutputsWallClock::Virtual,
            )
            .unwrap();
            serde_json::from_slice(&bytes).unwrap()
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn same_conversation_429_twice_keeps_one_attempt_three_records_and_submit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (stop, finished, script) =
                run(vec![429, 429], None, false, 30_000_000_000, 0).await;
            assert_eq!(stop, AgentStopReason::Submitted);
            assert_eq!(script.calls.load(Ordering::SeqCst), 3);
            assert_eq!(finished.records.len(), 3);
            assert_eq!(finished.retire_errors, 0);
            let records = rows(&finished);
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
                assert!(
                    finished.records[index].ingest.start_ns
                        - finished.records[index - 1].ingest.end_ns
                        >= 4_000_000_000
                );
            }
            assert!(records[2]["error"].is_null());
            let requests = script.requests.lock().unwrap();
            assert!(
                requests.windows(2).all(|pair| pair[0] == pair[1]),
                "retry bodies retain one history"
            );
            assert!(finished.records.iter().all(|record| record.raw.is_none()));
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn transient_5xx_honors_retry_after_and_retains_raw_tries() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (stop, finished, _) =
                run(vec![503], Some("6".into()), true, 20_000_000_000, 0).await;
            assert_eq!(stop, AgentStopReason::Submitted);
            assert_eq!(finished.records.len(), 2);
            assert!(
                finished.records[1].ingest.start_ns - finished.records[0].ingest.end_ns
                    >= 6_000_000_000
            );
            assert!(finished.records.iter().all(|record| record.raw.is_some()));
            // The transport retains response headers in memory for decisions
            // like retry-after; the raw artifact omits them by construction
            // (the oracle's raw writer suppresses them).
            assert_eq!(
                finished.records[0]
                    .raw
                    .as_ref()
                    .unwrap()
                    .record
                    .response_headers
                    .get("retry-after")
                    .map(String::as_str),
                Some("6")
            );
            assert!(
                raw_rows(&finished)[0].get("response_headers").is_none(),
                "the raw artifact never persists response headers"
            );
            assert!(raw_rows(&finished)[0].get("retry_of").is_none());
            assert_eq!(
                raw_rows(&finished)[1]["retry_of"],
                rows(&finished)[0]["metadata"]["x_request_id"]
            );
            assert_eq!(
                rows(&finished)[1]["retry_of"],
                rows(&finished)[0]["metadata"]["x_request_id"]
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn nonretryable_auth_context_other_4xx_and_retry_after_refusals() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (status, header, wall) in [
                (401, None, 30_000_000_000),
                (403, None, 30_000_000_000),
                (400, None, 30_000_000_000),
                (422, None, 30_000_000_000),
                (429, Some("later".into()), 30_000_000_000),
                (429, Some("120".into()), 30_000_000_000),
                (503, None, 1_000_000_000),
            ] {
                let (stop, finished, script) = run(vec![status], header, false, wall, 0).await;
                let expected = match status {
                    400 => AgentStopReason::ContextOverflow,
                    401 | 403 => AgentStopReason::ProviderFailed {
                        class: aiperf_core::model::agent::stop::ProviderFailureClass::Auth,
                    },
                    422 => AgentStopReason::ProviderFailed {
                        class: aiperf_core::model::agent::stop::ProviderFailureClass::RequestRejected,
                    },
                    429 => AgentStopReason::ProviderFailed {
                        class: aiperf_core::model::agent::stop::ProviderFailureClass::RateLimitExhausted,
                    },
                    503 => AgentStopReason::ProviderFailed {
                        class: aiperf_core::model::agent::stop::ProviderFailureClass::Unavailable,
                    },
                    _ => unreachable!(),
                };
                assert_eq!(
                    stop, expected,
                    "retry refusal preserves the original typed failure"
                );
                assert_eq!(script.calls.load(Ordering::SeqCst), 1);
                assert_eq!(finished.records.len(), 1);
                assert!(rows(&finished)[0].get("retry_of").is_none());
                assert!(finished.records[0].ingest.end_ns < wall as i64);
            }
        })
        .await;
}

fn raw_rows(finished: &Finished) -> Vec<Value> {
    finished
        .records
        .iter()
        .map(|record| {
            let mut bytes = Vec::new();
            aiperf_results::records::write_raw_record_jsonl_row(
                &mut bytes,
                record,
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                &aiperf_results::records::OutputsWallClock::Virtual,
            )
            .unwrap();
            serde_json::from_slice(&bytes).unwrap()
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn precontent_reset_retries_but_partial_content_is_never_replayed() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (stop, finished, script) =
                run(vec![PRECONTENT_RESET], None, true, 20_000_000_000, 0).await;
            assert_eq!(stop, AgentStopReason::Submitted);
            assert_eq!(script.calls.load(Ordering::SeqCst), 2);
            assert_eq!(finished.records.len(), 2);
            assert_eq!(
                finished.records[0].raw.as_ref().unwrap().record.status,
                Some(200)
            );
            assert!(finished.records[0].ingest.first_token_ns.is_none());
            assert_eq!(
                raw_rows(&finished)[1]["retry_of"],
                rows(&finished)[0]["metadata"]["x_request_id"]
            );

            let (stop, finished, script) =
                run(vec![POSTCONTENT_RESET], None, true, 20_000_000_000, 0).await;
            assert!(matches!(stop, AgentStopReason::ProviderFailed { .. }));
            assert_eq!(script.calls.load(Ordering::SeqCst), 1);
            assert_eq!(finished.records.len(), 1);
            assert!(finished.records[0].ingest.first_token_ns.is_some());
            assert!(raw_rows(&finished)[0].get("retry_of").is_none());
            assert!(
                serde_json::to_string(&raw_rows(&finished)[0])
                    .unwrap()
                    .contains("partial")
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn precontent_2xx_reset_preserves_ambiguous_retry_after_and_refuses_retry() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for raw in [false, true] {
                for (header, representation) in
                    [("script:nontext", "\u{fffd}"), ("script:duplicate", "1, 2")]
                {
                    let (stop, finished, script) = run(
                        vec![PRECONTENT_RESET],
                        Some(header.into()),
                        raw,
                        20_000_000_000,
                        0,
                    )
                    .await;
                    assert!(matches!(stop, AgentStopReason::ProviderFailed { .. }));
                    assert_eq!(script.calls.load(Ordering::SeqCst), 1);
                    assert_eq!(finished.records.len(), 1);
                    assert!(finished.records[0].ingest.first_token_ns.is_none());
                    assert!(rows(&finished)[0].get("retry_of").is_none());
                    if raw {
                        // In-memory retention carries the wire header; the raw
                        // artifact omits response headers by construction.
                        assert_eq!(
                            finished.records[0]
                                .raw
                                .as_ref()
                                .unwrap()
                                .record
                                .response_headers
                                .get("retry-after")
                                .map(String::as_str),
                            Some(representation)
                        );
                        assert!(raw_rows(&finished)[0].get("response_headers").is_none());
                    }
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_inflight_retry_keeps_processed_and_raw_uuid_links() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (stop, finished, script) =
                run(vec![429, HANG_AFTER_HEADERS], None, true, 20_000_000_000, 2).await;
            assert_eq!(
                stop,
                AgentStopReason::Cancelled {
                    source: CancelSource::Operator
                }
            );
            assert_eq!(script.calls.load(Ordering::SeqCst), 2);
            assert_eq!(finished.records.len(), 2);
            // This pins retry identity/counts, not complete cancellation/raw
            // facts: a cancelled try can be a retained placeholder.
            assert_eq!(finished.retire_errors, 0);
            assert_eq!(
                rows(&finished)[1]["retry_of"],
                rows(&finished)[0]["metadata"]["x_request_id"]
            );
            assert_eq!(
                raw_rows(&finished)[1]["retry_of"],
                rows(&finished)[0]["metadata"]["x_request_id"]
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn nontext_and_duplicate_retry_after_headers_refuse_instead_of_retrying_early() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (script, representation) in
                [("script:nontext", "\u{fffd}"), ("script:duplicate", "1, 2")]
            {
                let (stop, finished, calls) =
                    run(vec![429], Some(script.into()), true, 10_000_000_000, 0).await;
                assert_eq!(
                    stop,
                    AgentStopReason::ProviderFailed {
                        class:
                            aiperf_core::model::agent::stop::ProviderFailureClass::RateLimitExhausted
                    }
                );
                assert_eq!(calls.calls.load(Ordering::SeqCst), 1);
                assert_eq!(finished.records.len(), 1);
                // In-memory retention carries the wire header (here with its
                // lossy non-text spelling); the raw artifact omits response
                // headers by construction.
                assert_eq!(
                    finished.records[0]
                        .raw
                        .as_ref()
                        .unwrap()
                        .record
                        .response_headers
                        .get("retry-after")
                        .map(String::as_str),
                    Some(representation)
                );
                assert!(raw_rows(&finished)[0].get("response_headers").is_none());
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn http_date_retry_after_is_honored_without_raw_capture() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let date = httpdate::fmt_http_date(
                std::time::SystemTime::now() + std::time::Duration::from_secs(8),
            );
            let (stop, finished, _) = run(vec![503], Some(date), false, 20_000_000_000, 0).await;
            assert_eq!(stop, AgentStopReason::Submitted);
            assert_eq!(finished.records.len(), 2);
            assert!(
                finished.records[1].ingest.start_ns - finished.records[0].ingest.end_ns
                    >= 6_000_000_000
            );
            assert!(finished.records.iter().all(|record| record.raw.is_none()));
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancel_mid_backoff_stops_promptly_without_new_request() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let start = std::time::Instant::now();
            let (stop, finished, script) = run(vec![429], None, false, 30_000_000_000, 1).await;
            assert_eq!(
                stop,
                AgentStopReason::Cancelled {
                    source: CancelSource::Operator
                }
            );
            assert!(start.elapsed().as_secs_f64() < 2.0);
            assert_eq!(script.calls.load(Ordering::SeqCst), 1);
            assert_eq!(finished.records.len(), 1);
        })
        .await;
}
