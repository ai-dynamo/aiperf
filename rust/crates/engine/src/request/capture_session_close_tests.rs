// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session-close proof through the real configured/co-located/HTTP composition.

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use anyhow::Result;
use async_trait::async_trait;
#[cfg(feature = "grpc")]
use std::sync::Arc;
use std::{cell::RefCell, collections::HashMap, rc::Rc};
use uuid::Uuid;

use crate::request::turn_execution::local_backend::CoLocatedExecutor;
use crate::transports::http::TransportSink;
use crate::transports::http::TransportSinkConfig;
#[cfg(feature = "grpc")]
use aiperf_core::endpoints::RawCapturePolicy;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_workloads::multiturn::CreditMaterializer;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use tokio_util::sync::CancellationToken;
use url::Url;
use {
    crate::capture::execute::capture::ConfiguredDispatcher,
    crate::capture::execute::capture::RunCapture,
    crate::capture::execute::capture_service::RunCapturePolicy,
};
use {
    aiperf_core::transport_http_wire::client::pool::ConnectionLease,
    aiperf_core::transport_http_wire::client::pool::ConnectionManager,
    aiperf_core::transport_http_wire::client::pool::ConnectionPool,
};

#[cfg(feature = "streaming")]
#[path = "streaming_session_tests.rs"]
mod streaming_session_tests;

#[derive(Default)]
struct ObservedPool {
    pool: ConnectionPool,
    released: RefCell<Vec<String>>,
    worker_id: usize,
    events: Option<std::sync::mpsc::Sender<(usize, String)>>,
}

#[async_trait(?Send)]
impl ConnectionManager for ObservedPool {
    async fn acquire(
        &self,
        url: &Url,
        config: &ClientConfig,
        clock: Rc<dyn Clock>,
        reuse: ConnectionReuseStrategy,
        session: Option<&str>,
        trace: &mut TraceData,
    ) -> Result<ConnectionLease, ErrorDetails> {
        self.pool
            .acquire(url, config, clock, reuse, session, trace)
            .await
    }

    fn release_session(&self, session: &str) {
        self.released.borrow_mut().push(session.to_string());
        self.pool.release_session(session);
        if let Some(events) = &self.events {
            events.send((self.worker_id, session.to_string())).unwrap();
        }
    }
}

struct UnusedMaterializer;

impl CreditMaterializer for UnusedMaterializer {
    fn materialize(
        &self,
        _: CreditIdentity,
        _: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        anyhow::bail!("authored HTTP turns do not use the credit materializer")
    }
}

fn composition(
    clock: Rc<dyn Clock>,
    pool: Rc<ObservedPool>,
    reuse: ConnectionReuseStrategy,
    base_url: &str,
) -> (ConfiguredDispatcher, Rc<CoLocatedExecutor<TransportSink>>) {
    let sink = TransportSink::new_multi_configured_with_connections(
        clock.clone(),
        0,
        &[base_url.to_string()],
        "m",
        TransportSinkConfig {
            connection_reuse: reuse,
            ..Default::default()
        },
        pool,
    )
    .unwrap()
    .with_prepared_endpoints(chat_table());
    let executor = Rc::new(CoLocatedExecutor::new(
        sink,
        Some(Box::new(UnusedMaterializer)),
        clock.clone(),
    ));
    (configured(executor.clone(), clock), executor)
}

fn configured(
    execution_backend: Rc<dyn RequestExecutor>,
    clock: Rc<dyn Clock>,
) -> ConfiguredDispatcher {
    let capture = Rc::new(RunCapture::from_policy(
        clock.clone(),
        0,
        MetricsConfig::default(),
        RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: false,
            drops_agentic_overflow_records: false,
        },
        crate::kernel::distributed_hooks::issuance_authority_from_env(),
        HashMap::new(),
    ));
    let dispatcher = ConfiguredDispatcher::new(execution_backend, "m".into(), capture);
    dispatcher.reports.configure().unwrap();
    dispatcher
}

async fn finish_session_reports(
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
    reports: &Rc<crate::capture::execute::capture_service::reports::CaptureReportPump>,
    backend: &dyn RequestExecutor,
) {
    assert!(
        runtime
            .finalize_terminal_processing()
            .await
            .ordinary_error
            .is_none()
    );
    reports.seal_reports().await.unwrap();
    backend.shutdown().await.unwrap();
}

fn chat_table() -> Rc<aiperf_core::endpoints::PreparedEndpointTable> {
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::EndpointId::new("chat").unwrap(),
            Default::default(),
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    table.push(endpoint).unwrap();
    Rc::new(table)
}

async fn server() -> (Url, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let server = tokio::task::spawn_local(async move {
        let app =
            axum::Router::new().fallback(|| async { axum::Json(serde_json::json!({"ok": true})) });
        axum::serve(listener, app).await.unwrap();
    });
    (url, server)
}

/// No server is needed: populate the actual gRPC worker materializer, route
/// session close through the co-located executor, then reuse its fixed identity.
/// Calls `materialize_grpc` directly: this is materializer-level replay proof.
/// The sink is only a close observer; no transport operation is dispatched.
#[tokio::test]
#[cfg(feature = "grpc")]
async fn colocated_close_discards_real_incomplete_grpc_materializer_session() {
    assert_colocated_incomplete_grpc_replay(true).await;
}

/// Direct `materialize_grpc` replay needs no guard retirement or transport close;
/// this is materializer-level proof, without an executor dispatch or phase runner.
#[tokio::test]
#[cfg(feature = "grpc")]
async fn colocated_truncated_grpc_materializer_replays_without_close() {
    assert_colocated_incomplete_grpc_replay(false).await;
}

/// Populate and replay through direct materializer calls; only explicit close
/// traverses the executor seam. Request UUIDs distinguish the two incarnations.
#[cfg(feature = "grpc")]
async fn assert_colocated_incomplete_grpc_replay(explicit_close: bool) {
    use aiperf_core::grpc_protocols::vllm::GenerateRequest;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use prost::Message;
    use {aiperf_workloads::dataset::DatasetSource, aiperf_workloads::dataset::LoadConfig};
    use {
        aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        aiperf_workloads::multiturn::PreparedEndpointTableResolver,
        aiperf_workloads::multiturn::WorkerMaterializationRecipe,
        aiperf_workloads::multiturn::prepare_resident_dataset,
    };

    let endpoint_id = aiperf_core::registry::EndpointId::new("vllm_grpc_generate").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "grpc-session",
                "turns": [
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4}
                ]
            }]))),
            &ComposeConfig::new("test-model", aiperf_core::rng::RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let materializer = WorkerMaterializationRecipe::from_resident_view(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
        4,
    )
    .build(resolver);
    let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let pool = Rc::new(ObservedPool::default());
    let sink = TransportSink::new_multi_configured_with_connections(
        clock.clone(),
        0,
        &["http://127.0.0.1:1/".to_owned()],
        "test-model",
        TransportSinkConfig {
            connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
            ..Default::default()
        },
        pool.clone(),
    )
    .unwrap()
    .with_prepared_endpoints(chat_table());
    let executor = CoLocatedExecutor::new(sink, Some(Box::new(materializer)), clock.clone());
    let identity = CreditIdentity {
        cache_bust: None,
        conversation_id: "grpc-session".into(),
        x_correlation_id: "runtime-session".into(),
        turn_index: 0,
        num_turns: 2,
    };
    let first_request_id = uuid::Uuid::from_u128(301);
    let replay_request_id = uuid::Uuid::from_u128(302);
    let (_, first) = executor
        .materializer()
        .unwrap()
        .materialize_grpc(
            identity.clone(),
            first_request_id,
            RawCapturePolicy::Disabled,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap();
    executor
        .materializer()
        .unwrap()
        .record_completed_response(
            &identity,
            first_request_id,
            aiperf_core::model::exchange::credit::TurnResponse {
                text: "stale assistant".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: Some(vec![101, 102]),
                client_completion_tokens: None,
                completion_tokens: Some(2),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            },
            None,
        )
        .await
        .unwrap();
    if explicit_close {
        RequestExecutor::close_session(&executor, &identity.x_correlation_id);
        assert_eq!(pool.released.borrow().as_slice(), ["runtime-session"]);
    } else {
        assert!(pool.released.borrow().is_empty());
    }
    let (_, replay) = executor.materializer().unwrap().materialize_grpc(
        identity, replay_request_id, RawCapturePolicy::Disabled,
     aiperf_core::model::exchange::credit::CreditPhase::Profiling).unwrap_or_else(|error| panic!(
        "explicit close or turn-0 recovery must replace incomplete cursor/history before fixed-ID reuse: {error:#}"
    ));
    let mut first = GenerateRequest::decode(first.request().messages()[0].clone()).unwrap();
    let mut replay = GenerateRequest::decode(replay.request().messages()[0].clone()).unwrap();
    assert_eq!(first.request_id, first_request_id.to_string());
    assert_eq!(replay.request_id, replay_request_id.to_string());
    assert_ne!(first.request_id, replay.request_id);
    first.request_id.clear();
    replay.request_id.clear();
    assert_eq!(first, replay, "only the new request UUID differs");
}

#[tokio::test]
async fn configured_colocated_close_retires_real_sticky_pool_and_continuation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (first, first_server) = server().await;
            let (second, second_server) = server().await;
            let timeline = Rc::new(aiperf_core::clock::SimClock::new());
            timeline.advance_to(1_000_000_000);
            let clock: Rc<dyn Clock> = timeline;
            let pool = Rc::new(ObservedPool::default());
            let (dispatcher, executor) = composition(
                clock.clone(),
                pool.clone(),
                ConnectionReuseStrategy::StickyUserSessions,
                first.as_str(),
            );
            executor
                .sink()
                .seed_responses_continuation("retired", "response-1");
            executor
                .sink()
                .seed_responses_continuation("survivor", "response-2");
            let config = ClientConfig::default();
            let wire =
                HttpTransport::with_connection_manager(clock.clone(), config.clone(), pool.clone());
            let request = RequestConfig::new(first.as_str())
                .reuse(ConnectionReuseStrategy::StickyUserSessions)
                .correlation_id("retired")
                .final_turn(false);
            let first_record = wire.get(&request).await;
            assert!(!first_record.has_error(), "{:?}", first_record.error);
            let second_record = wire.get(&request).await;
            assert!(!second_record.has_error(), "{:?}", second_record.error);
            assert!(second_record.trace.unwrap().connection_reused_ns.is_some());
            // The actual pool, not just our forwarding spy, pins an active session.
            assert!(
                pool.acquire(
                    &second,
                    &config,
                    clock.clone(),
                    ConnectionReuseStrategy::StickyUserSessions,
                    Some("retired"),
                    &mut TraceData::default()
                )
                .await
                .is_err()
            );
            dispatcher.close_session("retired");
            assert_eq!(&*pool.released.borrow(), &["retired"]);
            assert!(!executor.sink().has_responses_continuation("retired"));
            assert!(executor.sink().has_responses_continuation("survivor"));
            // A different origin is now accepted, proving ConnectionPool removed its
            // sticky binding; recording a release call alone would not prove that.
            let restarted = wire
                .get(
                    &RequestConfig::new(second.as_str())
                        .reuse(ConnectionReuseStrategy::StickyUserSessions)
                        .correlation_id("retired")
                        .final_turn(false),
                )
                .await;
            assert!(!restarted.has_error(), "{:?}", restarted.error);
            assert!(restarted.trace.unwrap().connection_reused_ns.is_none());
            dispatcher.close_session("retired");
            // The rebind created a fresh sticky binding on the second origin;
            // the repeated close releases it too (idempotent double release).
            assert_eq!(&*pool.released.borrow(), &["retired", "retired"]);
            first_server.abort();
            second_server.abort();
            let _ = first_server.await;
            let _ = second_server.await;
        })
        .await;
}

#[tokio::test]
async fn configured_close_leaves_pooled_and_never_acquisition_unchanged() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (url, server) = server().await;
            let timeline = Rc::new(aiperf_core::clock::SimClock::new());
            timeline.advance_to(1_000_000_000);
            let clock: Rc<dyn Clock> = timeline;
            for reuse in [
                ConnectionReuseStrategy::Pooled,
                ConnectionReuseStrategy::Never,
            ] {
                let pool = Rc::new(ObservedPool::default());
                let (dispatcher, _) = composition(clock.clone(), pool.clone(), reuse, url.as_str());
                let wire = HttpTransport::with_connection_manager(
                    clock.clone(),
                    ClientConfig::default(),
                    pool.clone(),
                );
                let request = RequestConfig::new(url.as_str())
                    .reuse(reuse)
                    .correlation_id("ordinary")
                    .final_turn(false);
                let before = wire.get(&request).await;
                assert!(!before.has_error(), "{:?}", before.error);
                dispatcher.close_session("ordinary");
                dispatcher.close_session("absent");
                assert!(pool.released.borrow().is_empty());
                let after = wire.get(&request).await;
                assert!(!after.has_error(), "{:?}", after.error);
                assert_eq!(
                    after.trace.unwrap().connection_reused_ns.is_some(),
                    reuse == ConnectionReuseStrategy::Pooled
                );
            }
            server.abort();
            let _ = server.await;
        })
        .await;
}

#[tokio::test]
async fn issued_guard_retirement_cleans_transport_on_each_end_and_full_length() {
    use aiperf_workloads::timing::phase::SessionEnd;
    tokio::task::LocalSet::new()
        .run_until(async {
            let (url, server) = chat_server().await;
            for planned in [1, 3] {
                for end in [
                    SessionEnd::Finished,
                    SessionEnd::Cancelled,
                    SessionEnd::Aborted,
                ] {
                    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                    let pool = Rc::new(ObservedPool::default());
                    let (dispatcher, executor) = composition(
                        clock.clone(),
                        pool.clone(),
                        ConnectionReuseStrategy::StickyUserSessions,
                        url.as_str(),
                    );

                    let reports = dispatcher.reports.clone();
                    let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                        clock,
                        0,
                        Rc::new(dispatcher),
                        aiperf_workloads::timing::StopConfig::default(),
                        false,
                        aiperf_workloads::timing::cancellation::Phase::Profiling,
                    );
                    let guard = runtime
                        .open_session(std::num::NonZeroU32::new(planned).unwrap())
                        .unwrap();
                    let id = guard.id().to_string();
                    executor
                        .sink()
                        .seed_responses_continuation(&id, "response-1");
                    let (_, outcome) = runtime
                        .issue_turn_and_wait(
                            &guard,
                            authored_chat_turn(),
                            &CancellationToken::new(),
                            Box::new(|_| {}),
                        )
                        .await
                        .unwrap();
                    assert_eq!(
                        outcome.terminal,
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                    );
                    let already_released = pool.released.borrow().len();
                    assert_eq!(already_released, usize::from(planned == 1));
                    if end == SessionEnd::Aborted {
                        drop(guard);
                    } else {
                        guard.close(end).await.unwrap();
                    }
                    assert_eq!(pool.released.borrow().len(), already_released + 1);
                    assert!(
                        pool.released
                            .borrow()
                            .iter()
                            .all(|released| released == &id)
                    );
                    assert!(!executor.sink().has_responses_continuation(&id));
                    assert_eq!(runtime.total_session_turns(), 1);
                    assert_eq!(runtime.session_retire_errors(), 0);
                    finish_session_reports(&runtime, &reports, executor.as_ref()).await;
                }
            }
            server.abort();
            let _ = server.await;
        })
        .await;
}

struct RejectRetirement;

impl aiperf_workloads::scheduling::scheduled::TurnLifecycleObserver for RejectRetirement {
    fn on_issue(&self, _: &TurnToSend) -> bool {
        true
    }
    fn on_first_token(&self, _: Uuid) {}
    fn on_terminal(
        &self,
        _: &aiperf_core::model::exchange::credit::IssuedCredit,
        _: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) {
    }
    fn on_session_retired(
        &self,
        _: &aiperf_workloads::timing::phase::SessionRetirement<'_>,
    ) -> Result<
        aiperf_workloads::timing::phase::RetireOutcome,
        aiperf_workloads::timing::phase::RetireError,
    > {
        Err(aiperf_workloads::timing::phase::RetireError::AfterCompletion)
    }
}

#[tokio::test]
async fn transport_cleanup_does_not_mask_retirement_accounting_errors() {
    use {
        aiperf_workloads::timing::phase::RetireError, aiperf_workloads::timing::phase::SessionEnd,
    };
    tokio::task::LocalSet::new()
        .run_until(async {
            let (url, server) = chat_server().await;
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let pool = Rc::new(ObservedPool::default());
            let (dispatcher, executor) = composition(
                clock.clone(),
                pool.clone(),
                ConnectionReuseStrategy::StickyUserSessions,
                url.as_str(),
            );

            let reports = dispatcher.reports.clone();
            let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                clock.clone(),
                0,
                Rc::new(dispatcher),
                aiperf_workloads::timing::StopConfig::default(),
                false,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            runtime.set_turn_lifecycle_observer(Rc::new(RejectRetirement));
            let guard = runtime
                .open_session(std::num::NonZeroU32::new(3).unwrap())
                .unwrap();
            let id = guard.id().to_string();
            executor
                .sink()
                .seed_responses_continuation(&id, "response-1");
            let (_, outcome) = runtime
                .issue_turn_and_wait(
                    &guard,
                    authored_chat_turn(),
                    &CancellationToken::new(),
                    Box::new(|_| {}),
                )
                .await
                .unwrap();
            assert_eq!(
                outcome.terminal,
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
            );
            assert_eq!(
                guard.close(SessionEnd::Finished).await,
                Err(RetireError::AfterCompletion)
            );
            assert_eq!(&*pool.released.borrow(), std::slice::from_ref(&id));
            assert!(!executor.sink().has_responses_continuation(&id));
            assert_eq!(runtime.session_retire_errors(), 1);

            // Fault-inject the counter path without a prior reservation. This state
            // is crate-private: external callers still never supply issued counts.
            let counter_id = "counter-underflow";
            let wire = HttpTransport::with_connection_manager(
                clock,
                ClientConfig::default(),
                pool.clone(),
            );
            let record = wire
                .get(
                    &RequestConfig::new(url.as_str())
                        .reuse(ConnectionReuseStrategy::StickyUserSessions)
                        .correlation_id(counter_id)
                        .final_turn(false),
                )
                .await;
            assert!(!record.has_error());
            executor
                .sink()
                .seed_responses_continuation(counter_id, "response-2");
            let state = aiperf_workloads::scheduling::session::SessionState::new(
                counter_id.to_string(),
                std::num::NonZeroU32::new(3).unwrap(),
                0,
            );
            state.issued.set(1);
            // The prior close reduced the live reservation to one; retiring two
            // unsent turns underflows it, while cleanup must still run first.
            assert_eq!(
                runtime.retire_session_state(&state, SessionEnd::Finished),
                Err(RetireError::Underflow {
                    planned: 3,
                    issued: 1,
                    remaining: 1,
                })
            );
            assert_eq!(
                pool.released.borrow().last().map(String::as_str),
                Some(counter_id)
            );
            assert!(!executor.sink().has_responses_continuation(counter_id));
            finish_session_reports(&runtime, &reports, executor.as_ref()).await;
            server.abort();
            let _ = server.await;
        })
        .await;
}

fn authored_chat_turn() -> aiperf_workloads::multiturn::AuthoredTurn {
    aiperf_workloads::multiturn::AuthoredTurn {
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            },
        ),
        request_body: Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
            bytes::Bytes::from_static(
                br#"{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":1}"#,
            ),
        )),
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        effective_model: None,
        input_length: 1,
        max_output_tokens: 1,
        is_streaming: false,
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
    }
}

async fn chat_server() -> (Url, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let server = tokio::task::spawn_local(async move {
        let app = axum::Router::new().fallback(|| async {
            axum::Json(serde_json::json!({
                "id":"close-proof", "object":"chat.completion", "model":"m",
                "choices":[{"index":0,"message":{"role":"assistant","content":"x"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
            }))
        });
        axum::serve(listener, app).await.unwrap();
    });
    (url, server)
}
