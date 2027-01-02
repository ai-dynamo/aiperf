// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real transport and terminal-capture request-plane proofs.

use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use std::{rc::Rc, sync::Arc};

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::identity::{IdentityMint, IdentityScope, absolute_lane};
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_engine::phase::agent::plane::TrialRequestPlane;
use anyhow::Result;

fn identity_scope() -> IdentityScope {
    IdentityScope {
        seed: 5,
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    }
}

/// The profile fixture at one endpoint URL (no dial at open).
fn test_profile_with_url(url: &str) -> PreparedEndpointProfile {
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "test".to_owned(),
        artifact_dir: std::path::PathBuf::new(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "chat",
                    "urls": [url],
                    "url_strategy": "round_robin",
                    "streaming": true,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "per_chunk_usage": false, "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "polling_interval_seconds": 0.1,
                    "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference", "proxy_from_env": false
                }))
                .expect("the endpoint profile decodes"),
            ),
            ..Default::default()
        },
        cli_command: None,
        label: "test".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let endpoints = EndpointRegistry::builtin().expect("builtin registry");
    let validated =
        aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(&run, &endpoints)
            .expect("the loopback profile validates")
            .into_iter()
            .next()
            .expect("one validated profile");
    PreparedEndpointProfile {
        profile: validated,
        model: "mock".to_owned(),
    }
}

/// Stand up the in-process mock server (echo script: two tool calls and a
/// submit = three chat completions per session) on an ephemeral loopback
/// port. In-process because the raw-row byte-equality proof needs the
/// mock's own `RequestCapture` bytes.
async fn spawn_echo_mock() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let config = aiperf_mock_server::MockServerConfig {
        fast: true,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..aiperf_mock_server::MockServerConfig::default()
    }
    .apply_flags();
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let address = std_listener.local_addr().expect("local addr");
    drop(std_listener);
    let state = aiperf_mock_server::app::build_state(config).expect("mock-server state builds");
    let app = aiperf_mock_server::build_router(state);
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .expect("bind tokio listener");
    let bound = listener.local_addr().expect("bound addr");
    let handle = tokio::spawn(async move {
        axum::serve(listener, app.into_make_service())
            .await
            .expect("mock server exited");
    });
    (bound, handle)
}

#[derive(Clone)]
struct CompletionCount(Rc<std::cell::Cell<usize>>);

impl aiperf_results::records::writers::CompletedRecordSink for CompletionCount {
    fn reserve(&self) -> aiperf_results::records::writers::RecordReservation<'_> {
        Box::pin(async move {
            Ok(Box::new(self.clone())
                as Box<
                    dyn aiperf_results::records::writers::CompletedRecordPermit,
                >)
        })
    }
}

impl aiperf_results::records::writers::CompletedRecordPermit for CompletionCount {
    fn publish(self: Box<Self>, row: aiperf_results::records::writers::CompletionRecord) {
        row.unwrap();
        self.0.set(self.0.get() + 1);
    }
}

struct GatedCaptureProcessor {
    inner: Rc<dyn TurnRecordProcessor>,
    entered: Rc<tokio::sync::Notify>,
    release: Rc<tokio::sync::Semaphore>,
    fail: bool,
}

#[async_trait::async_trait(?Send)]
impl TurnRecordProcessor for GatedCaptureProcessor {
    fn on_issue(&self, credit: &aiperf_core::model::exchange::credit::IssuedCredit) {
        self.inner.on_issue(credit);
    }

    async fn process(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) -> Result<()> {
        self.entered.notify_one();
        self.release.acquire().await.unwrap().forget();
        self.inner.process(credit, outcome).await?;
        if self.fail {
            anyhow::bail!("gated terminal processor failure");
        }
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn finish_joins_pending_terminal_processors_and_propagates_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (address, server) = spawn_echo_mock().await;
            for fail in [false, true] {
                let clock = aiperf_core::clock::RealClock::new();
                let rows = Rc::new(std::cell::Cell::new(0));
                let mut plane = TrialRequestPlane::open(
                    &test_profile_with_url(&format!("http://{address}/v1")),
                    clock.clone(),
                    false,
                    Some(Rc::new(CompletionCount(rows.clone()))),
                    identity_scope(),
                )
                .unwrap();
                // Replace only the unused runtime before traffic, retaining the
                // real prepared dispatcher/capture/backend and ingest demand.
                // The gate precedes the actual capture terminal owner.
                let entered = Rc::new(tokio::sync::Notify::new());
                let release = Rc::new(tokio::sync::Semaphore::new(0));
                plane
                    .gate_terminal_processor(|inner| {
                        Rc::new(GatedCaptureProcessor {
                            inner,
                            entered: entered.clone(),
                            release: release.clone(),
                            fail,
                        })
                    })
                    .expect("rebuild the gated runtime with the same identity scope");
                let runner = plane.session_runner(Rc::new(
                    aiperf_engine::kernel::agent::trajectory::TrajectoryStore::new(),
                ));
                let task = aiperf_engine::phase::agent::session_runner::AgentTask {
                    task_id: "terminal-join".into(),
                    instruction: "Call echo.".into(),
                    endpoint: plane.endpoint().clone(),
                };
                let dir = tempfile::tempdir().unwrap();
                let outcome = runner
                    .run(
                        aiperf_engine::phase::agent::session_runner::AgentSessionRequest {
                            trajectory_metadata: None,
                            spec: aiperf_workloads::agent::presets::echo_spec(1, "task").unwrap(),
                            task: &task,
                            tools: Some(Rc::new(
                                aiperf_workloads::agent::presets::EchoToolDispatcher::new(
                                    bytes::Bytes::from_static(b"{}"),
                                ),
                            )),
                            cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                            allowance: None,
                        },
                        dir.path(),
                    )
                    .await
                    .into_outcome_without_admission();
                assert_eq!(outcome.counters.model_calls, 1);
                // The session's settlement returned, but the genuine capture
                // terminal remains held. No row may be invented or abandoned.
                entered.notified().await;
                assert_eq!(rows.get(), 0);
                let finishing = plane.finish("eval");
                tokio::pin!(finishing);
                assert!(futures::poll!(&mut finishing).is_pending());
                assert_eq!(rows.get(), 0);
                release.add_permits(1);
                let finished = finishing.await;
                assert_eq!(rows.get(), 1);
                if fail {
                    let error = finished
                        .err()
                        .expect("processor failure must fail finalization");
                    assert!(format!("{error:#}").contains("gated terminal processor failure"));
                } else {
                    assert_eq!(finished.unwrap().records.len(), 1);
                }
            }
            server.abort();
        })
        .await;
}

/// Run one echo session through a freshly opened plane and finish it.
async fn run_echo_attempt(
    url: &str,
    raw_capture: bool,
) -> Vec<aiperf_core::model::metrics::captured::CapturedRecord> {
    run_scoped_attempt(url, raw_capture, identity_scope(), 4).await
}

async fn run_scoped_attempt(
    url: &str,
    raw_capture: bool,
    identity_scope: IdentityScope,
    model_calls: u32,
) -> Vec<aiperf_core::model::metrics::captured::CapturedRecord> {
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let profile = test_profile_with_url(url);
    let plane = TrialRequestPlane::open(&profile, clock, raw_capture, None, identity_scope)
        .expect("open the plane");
    assert_eq!(
        plane.runtime().identity_basis(),
        aiperf_workloads::multiturn::IdentityBasis::RunWide
    );
    let runner = plane.session_runner(Rc::new(
        aiperf_engine::kernel::agent::trajectory::TrajectoryStore::new(),
    ));
    let task = aiperf_engine::phase::agent::session_runner::AgentTask {
        task_id: "instruction".to_owned(),
        instruction: "Call echo twice, then submit.".to_owned(),
        endpoint: plane.endpoint().clone(),
    };
    let spec = aiperf_workloads::agent::presets::echo_spec(model_calls, "task")
        .expect("the echo spec resolves");
    let tools =
        aiperf_workloads::agent::presets::EchoToolDispatcher::new(bytes::Bytes::from_static(b"{}"));
    let dir = tempfile::tempdir().expect("attempt dir");
    let outcome = runner
        .run(
            aiperf_engine::phase::agent::session_runner::AgentSessionRequest {
                trajectory_metadata: None,
                spec,
                task: &task,
                tools: Some(Rc::new(tools)),
                cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                allowance: None,
            },
            dir.path(),
        )
        .await
        .into_outcome_without_admission();
    if model_calls == 1 {
        assert_eq!(outcome.counters.model_calls, 1);
    } else {
        assert_eq!(
            outcome.stop,
            aiperf_core::model::agent::stop::AgentStopReason::Submitted,
            "the echo loop submits"
        );
    }
    plane
        .finish("eval")
        .await
        .expect("finish the plane")
        .records
}

/// Cancellation pin: the endpoint receives the request and deliberately
/// never responds. The agent's own wall limit cancels the dispatch before
/// absorption, but finish retains the authored request with no response or
/// status. Report reconciliation freezes the cancellation terminal and end
/// timestamp without fabricating a completed exchange.
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn raw_capture_wall_limit_keeps_the_in_flight_sent_request() {
    let received = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let seen = received.clone();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |body: bytes::Bytes| {
            let seen = seen.clone();
            async move {
                *seen.lock().await = Some(body);
                std::future::pending::<String>().await
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}/v1", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let mut profile = test_profile_with_url(&url);
            profile
                .profile
                .config
                .headers
                .insert("authorization".to_owned(), "SECRET".to_owned());
            let plane = TrialRequestPlane::open(&profile, clock, true, None, identity_scope())
                .expect("open");
            let runner = plane.session_runner(Rc::new(
                aiperf_engine::kernel::agent::trajectory::TrajectoryStore::new(),
            ));
            let task = aiperf_engine::phase::agent::session_runner::AgentTask {
                task_id: "cancel".to_owned(),
                instruction: "Call echo.".to_owned(),
                endpoint: plane.endpoint().clone(),
            };
            let mut spec = aiperf_workloads::agent::presets::echo_spec(4, "task").expect("spec");
            Arc::make_mut(&mut spec).limits.wall_time_ns = std::num::NonZeroU64::new(1_000_000_000);
            let tools = aiperf_workloads::agent::presets::EchoToolDispatcher::new(
                bytes::Bytes::from_static(b"{}"),
            );
            let dir = tempfile::tempdir().expect("dir");
            let outcome = runner
                .run(
                    aiperf_engine::phase::agent::session_runner::AgentSessionRequest {
                        trajectory_metadata: None,
                        spec,
                        task: &task,
                        tools: Some(Rc::new(tools)),
                        cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                        allowance: None,
                    },
                    dir.path(),
                )
                .await
                .into_outcome_without_admission();
            assert_eq!(
                outcome.stop,
                aiperf_core::model::agent::stop::AgentStopReason::Limit {
                    limit: aiperf_core::model::agent::limits::AgentLimitKind::WallTime,
                }
            );
            assert_eq!(outcome.counters.model_calls, 1);
            let finished = plane.finish("eval").await.expect("finish");
            assert_eq!(finished.records.len(), 1);
            let raw = finished.records[0]
                .raw
                .as_ref()
                .expect("retained before dispatch");
            assert_eq!(
                Some(&raw.request_payload),
                received.lock().await.as_ref(),
                "exact sent body"
            );
            assert!(raw.record.responses.is_empty());
            assert!(raw.record.status.is_none());
            assert!(
                raw.record.cancellation_ns.is_some(),
                "cancel label retained"
            );
            assert!(raw.record.end_ns.is_none(), "no wire exchange completed");
            assert!(finished.records[0].ingest.canceled);
            assert!(!finished.records[0].ingest.errored);
            assert!(
                raw.record
                    .request_headers
                    .values()
                    .all(|value| value != "SECRET")
            );
        })
        .await;
    server.abort();
}

/// The one capture decision: opened with `raw_capture`
/// set, the plane sets the transport's `raw_capture` and the capture's
/// `is_raw_enabled` together, so every finalized record carries a retained
/// exchange whose request payload and responses are both non-empty —
/// without the transport flag the writer would see an empty payload, and
/// without the capture flag the retained exchange would be dropped. Opened
/// without it, no record retains an exchange at all.
#[tokio::test(flavor = "current_thread")]
async fn raw_capture_decision_produces_non_empty_payloads_and_responses() {
    let (address, _server) = spawn_echo_mock().await;
    let url = format!("http://{address}/v1");
    tokio::task::LocalSet::new()
        .run_until(async {
            let captured = run_echo_attempt(&url, true).await;
            assert_eq!(captured.len(), 3, "the echo loop is three calls");
            for record in &captured {
                let raw = record
                    .raw
                    .as_ref()
                    .expect("the raw decision retains an exchange per record");
                assert!(
                    !raw.request_payload.is_empty(),
                    "the transport flag took the payload handle"
                );
                assert!(
                    !raw.record.responses.is_empty(),
                    "the transport flag retained the streamed responses"
                );
                serde_json::from_slice::<serde_json::Value>(&raw.request_payload)
                    .expect("the retained payload is the JSON request body");
            }

            let plain = run_echo_attempt(&url, false).await;
            assert_eq!(plain.len(), 3);
            for record in &plain {
                assert!(
                    record.raw.is_none(),
                    "without the decision no exchange is retained"
                );
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn frozen_plan_lanes_have_distinct_stable_request_and_session_identities() {
    let (address, _server) = spawn_echo_mock().await;
    let url = format!("http://{address}/v1");
    tokio::task::LocalSet::new()
        .run_until(async {
            let run_mint = IdentityMint::shared();
            let mut attempts = Vec::new();
            for plan_position in [0, 1] {
                let scope = IdentityScope {
                    seed: 5,
                    phase: "eval".to_owned(),
                    lane: absolute_lane(plan_position, 0),
                    mint: Rc::new(std::cell::RefCell::new(
                        run_mint.shared_handle().expect("the run mint is shared"),
                    )),
                };
                attempts.push(run_scoped_attempt(&url, false, scope, 1).await);
            }
            let first = &attempts[0][0];
            let second = &attempts[1][0];
            assert_ne!(first.uuid, second.uuid);
            assert_ne!(first.x_correlation_id, second.x_correlation_id);

            let independent_mint = IdentityMint::shared();
            let replay = run_scoped_attempt(
                &url,
                false,
                IdentityScope {
                    seed: 5,
                    phase: "eval".to_owned(),
                    lane: absolute_lane(0, 0),
                    mint: Rc::new(std::cell::RefCell::new(independent_mint)),
                },
                1,
            )
            .await;
            assert_eq!(first.uuid, replay[0].uuid);
            assert_eq!(first.x_correlation_id, replay[0].x_correlation_id);
        })
        .await;
}
