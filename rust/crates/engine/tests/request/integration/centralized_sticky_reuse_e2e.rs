// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global-hop centralized worker-routing e2e: proves per-session
//! single-connection reuse under least-loaded sticky routing -- the sole
//! centralized worker-assignment policy.
//!
//! The `workers > 1` [`ThreadPerCoreExecutor`] (built by `HttpExecutionFactory`
//! for the [`DispatchMode::Centralized`] placement) routes each dispatched turn
//! to a worker OS thread through `CentralizedRouterAdapter`'s Python-parity
//! `StickyCreditRouter` port. Each worker owns a worker-local HTTP connection
//! pool keyed by `correlation_id` (see `aiperf_core::transport_http_wire::client::pool`): under
//! [`ConnectionReuseStrategy::StickyUserSessions`] a session holds ONE
//! connection for the lifetime of its non-final turns.
//!
//! Consequence this test asserts from raw per-record output (drained
//! [`RecordIngest`]s carrying the executing `worker_id`, the `correlation_id`,
//! and `http.connection_reused`): every turn of a session executes on ONE
//! worker (`worker_id` constant per `correlation_id`) AND every non-first turn
//! reports `connection_reused = true`: one connection per session.
//!
//! A real in-process HTTP server on `127.0.0.1` (NOT `localhost`: the client
//! connects to the first address `lookup_host` returns, which for `localhost`
//! can be `::1` while this listener binds IPv4 only) serves a fixed streaming
//! SSE completion over keep-alive connections, so a worker CAN reuse a pooled
//! connection.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::model::metrics::{MetricsConfig, RecordIngest};
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    IngestDemand, OperationControlPolicy, ReportDemand, RequestReportDelivery,
};
use aiperf_core::request_execution::{
    MeasuredContext, PreparedEndpointBinding, PreparedTurn, Request, RequestExecutor,
};
use aiperf_core::segment_store::RequestBody;
use {
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::ExecutionTransportPolicy,
    aiperf_engine::request::turn_execution::HttpExecutionFactory,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};

use axum::response::sse::{Event, Sse};
use axum::{Router, routing::post};
use uuid::Uuid;

const WORKERS: usize = 2;
const CONVERSATIONS: usize = 3;
const TURNS_PER_CONVERSATION: u32 = 3;

/// One conversation's turn as observed at the record boundary.
#[derive(Debug)]
struct ObservedTurn {
    correlation_id: String,
    turn_index: u32,
    worker_id: String,
    connection_reused: Option<bool>,
    errored: bool,
}

/// A keep-alive in-process streaming SSE inference endpoint on `127.0.0.1`.
///
/// Runs on its own OS thread with a multi-thread runtime so it never contends
/// with the coordinator's current-thread reactor. Persistent HTTP/1 keep-alive
/// (no `Connection: close`) is what lets a worker reuse a pooled connection for
/// consecutive same-session turns.
struct KeepAliveMock {
    base_url: String,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl KeepAliveMock {
    fn spawn() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("keepalive-mock".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .unwrap();
                runtime.block_on(async move {
                    let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                    let app = Router::new().route("/v1/chat/completions", post(handler));
                    axum::serve(listener, app)
                        .with_graceful_shutdown(async move {
                            let _ = shutdown_rx.await;
                        })
                        .await
                        .unwrap();
                });
            })
            .unwrap();
        Self {
            base_url,
            shutdown: Some(shutdown_tx),
            thread: Some(thread),
        }
    }
}

impl Drop for KeepAliveMock {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Fixed two-token streaming completion with authoritative usage and `[DONE]`.
async fn handler() -> Sse<impl futures::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let frames = vec![
        Event::default().data(
            serde_json::json!({
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]
            })
            .to_string(),
        ),
        Event::default().data(
            serde_json::json!({
                "choices": [{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}]
            })
            .to_string(),
        ),
        Event::default().data(
            serde_json::json!({
                "choices": [],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2}
            })
            .to_string(),
        ),
        Event::default().data("[DONE]"),
    ];
    Sse::new(futures::stream::iter(
        frames.into_iter().map(Ok::<_, std::convert::Infallible>),
    ))
}

/// Worker-local `chat` endpoint table bound to the mock's base URL, configured
/// for streaming with server-authoritative token counts.
#[derive(Clone)]
struct ChatEndpointTableFactory {
    registry: EndpointRegistry,
    url: String,
}

impl PreparedEndpointTableFactory for ChatEndpointTableFactory {
    fn prepare_worker(&self) -> anyhow::Result<PreparedEndpointTable> {
        let endpoint = self.registry.prepare(
            &EndpointId::new("chat")?,
            RawEndpointConfig {
                urls: vec![self.url.clone()],
                streaming: true,
                use_server_token_count: true,
                ..RawEndpointConfig::default()
            },
        )?;
        let mut table = PreparedEndpointTable::new();
        assert_eq!(table.push(endpoint)?, EndpointKey::from_index(0));
        Ok(table)
    }
}

/// Build a `workers > 1` centralized backend under `StickyUserSessions`
/// connection reuse.
fn build_backend(
    base_url: &str,
) -> (
    Rc<dyn RequestExecutor>,
    tokio::sync::mpsc::UnboundedReceiver<RequestReportDelivery>,
) {
    let anchor = RealClockAnchor::now();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
    let table_factory = Arc::new(ChatEndpointTableFactory {
        registry: EndpointRegistry::builtin().unwrap(),
        url: base_url.to_string(),
    });
    let transport = ExecutionTransportPolicy {
        connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
        ..ExecutionTransportPolicy::default()
    };
    let backend = HttpExecutionFactory
        .build(ExecutionBackendConfig {
            workers: WORKERS,
            coordinator_clock: clock.clone(),
            real_clock_anchor: anchor,
            base_urls: vec![base_url.to_string()],
            model: "fixture-model".to_string(),
            transport,
            prepared_endpoints: Some(table_factory),
            credit_materializer: None,
            virtual_worker_width: None,
            // This fixture reads `worker_id` back off the drained records to observe
            // routing, so it needs the labels a real single-coordinator run builds.
            // One worker group, so the grid index is just the thread id.
            worker_labels: Some(
                (0..WORKERS)
                    .map(|thread_id| std::sync::Arc::from(format!("rust-{thread_id}")))
                    .collect::<Vec<std::sync::Arc<str>>>()
                    .into(),
            ),
            token_accounting: None,
            // This fixture runs no content server, so no dispatch-time media
            // URL tagging applies.
            content_server_base: None,
        })
        .unwrap();
    let origin_ns = clock.now_ns();
    backend.set_run_origin(origin_ns).unwrap();
    let (reports, receiver) = tokio::sync::mpsc::unbounded_channel();
    backend
        .configure_measurement(MetricsConfig::default(), origin_ns, reports)
        .unwrap();
    (backend, receiver)
}

/// One streaming chat turn for `correlation_id`/`turn_index`; `is_final_turn`
/// releases the sticky connection so only the last turn of a session drops it.
fn streaming_turn(correlation_id: &str, is_final_turn: bool) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: correlation_id.to_owned(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::new_v4(),
            input_length: 5,
            max_output_tokens: 2,
            prompt_text: None,
            body: Some(RequestBody::Value(Box::new(serde_json::json!({
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2,
                "stream": true,
                "stream_options": {"include_usage": true}
            })))),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some(correlation_id.to_string()),
            is_final_turn,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "fixture-model".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").unwrap(),
        }),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

/// Coordinator-known arrival facts carrying the session correlation + turn index.
fn measured_context(correlation_id: &str, turn_index: u32) -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 5,
        requested_output_length: 2,
        metadata: RequestMetricMetadata {
            turn_index,
            correlation_id: Some(correlation_id.to_string()),
            conversation_id: Some(correlation_id.to_string()),
            ..RequestMetricMetadata::default()
        },
        report: ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: true,
            response_capture: false,
        },
        control_policy: OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    }
}

fn run_local<F: std::future::Future>(fut: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut)
}

/// Drive the multi-turn workload through the backend and return the drained
/// per-record observations.
fn run_workload(base_url: &str) -> Vec<ObservedTurn> {
    run_local(async {
        let (backend, mut reports) = build_backend(base_url);
        let mut issued = HashMap::new();
        // Each session issues its turns in order; the coordinator awaits every
        // turn before the next, so issuance order is deterministic. The final
        // turn releases the sticky connection.
        for conversation in 0..CONVERSATIONS {
            let correlation = format!("session-{conversation}");
            for turn_index in 0..TURNS_PER_CONVERSATION {
                let is_final = turn_index + 1 == TURNS_PER_CONVERSATION;
                let turn = streaming_turn(&correlation, is_final);
                assert!(
                    issued
                        .insert(turn.request.uuid, (correlation.clone(), turn_index))
                        .is_none()
                );
                let outcome = backend
                    .execute_measured(turn, measured_context(&correlation, turn_index), &|_| {})
                    .await
                    .expect("turn dispatch must complete");
                assert_eq!(
                    outcome.result.unwrap().outcome.terminal,
                    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                    "server delivered turn {turn_index} of {correlation}"
                );
            }
        }
        assert!(
            backend.drain_records(0).is_err(),
            "unsealed extraction is rejected"
        );
        let consume = async {
            for _ in 0..CONVERSATIONS * TURNS_PER_CONVERSATION as usize {
                let delivery = reports
                    .recv()
                    .await
                    .expect("one ready report per issued turn");
                let acknowledgement = delivery
                    .result
                    .as_ref()
                    .map(|ready| ready.receipt)
                    .map_err(Clone::clone);
                delivery
                    .accepted
                    .send(acknowledgement)
                    .expect("backend retains acknowledgement ownership");
                let ready = delivery.result.expect("requested raw exchange completes");
                assert_eq!(ready.uuid, delivery.uuid);
                let (correlation, turn_index) = issued
                    .remove(&ready.uuid)
                    .expect("unique issued report identity");
                assert_eq!(
                    ready.exchange.unwrap().record.status,
                    Some(200),
                    "server delivered turn {turn_index} of {correlation}"
                );
            }
            assert!(
                issued.is_empty(),
                "every issued turn has an accepted ready report"
            );
            assert!(reports.try_recv().is_err(), "no duplicate report");
        };
        let (sealed, ()) = tokio::join!(backend.seal_reports(), consume);
        sealed.expect("final report census sealed and acknowledged");
        let end_ns = RealClock::from_anchor(RealClockAnchor::now()).now_ns();
        let records = backend.drain_records(end_ns).expect("drain records");
        backend.shutdown().await.unwrap();
        records
            .into_iter()
            .map(|(_uuid, ingest): (Uuid, RecordIngest)| ObservedTurn {
                correlation_id: ingest.correlation_id,
                turn_index: ingest.turn_index,
                worker_id: ingest
                    .worker_id
                    .expect("hop worker stamps the executing worker id"),
                connection_reused: ingest.http.connection_reused,
                errored: ingest.errored,
            })
            .collect()
    })
}

/// Group observations by correlation id, each sorted by turn index.
fn by_correlation(observed: Vec<ObservedTurn>) -> HashMap<String, Vec<ObservedTurn>> {
    let mut grouped: HashMap<String, Vec<ObservedTurn>> = HashMap::new();
    for turn in observed {
        grouped
            .entry(turn.correlation_id.clone())
            .or_default()
            .push(turn);
    }
    for turns in grouped.values_mut() {
        turns.sort_by_key(|turn| turn.turn_index);
    }
    grouped
}

#[test]
fn centralized_keeps_one_connection_per_session() {
    let mock = KeepAliveMock::spawn();
    let observed = run_workload(&mock.base_url);
    assert_eq!(
        observed.len(),
        CONVERSATIONS * TURNS_PER_CONVERSATION as usize,
        "every dispatched turn produced a record"
    );
    let grouped = by_correlation(observed);
    assert_eq!(grouped.len(), CONVERSATIONS, "one group per session");

    for (correlation, turns) in &grouped {
        assert_eq!(
            turns.len(),
            TURNS_PER_CONVERSATION as usize,
            "session {correlation} has all turns"
        );
        assert!(
            turns.iter().all(|turn| !turn.errored),
            "session {correlation} turns all succeeded"
        );

        // Sticky binding honored: every turn of the session ran on ONE worker.
        let worker = &turns[0].worker_id;
        assert!(
            turns.iter().all(|turn| &turn.worker_id == worker),
            "session {correlation} must stay on one worker under centralized routing, got {:?}",
            turns.iter().map(|t| &t.worker_id).collect::<Vec<_>>()
        );

        // One connection per session: the first turn establishes it, every later
        // turn reuses it (worker-local pool keyed by correlation id).
        assert_eq!(
            turns[0].connection_reused,
            Some(false),
            "first turn of {correlation} establishes a fresh connection"
        );
        for turn in &turns[1..] {
            assert_eq!(
                turn.connection_reused,
                Some(true),
                "turn {} of {correlation} reuses the session connection",
                turn.turn_index
            );
        }
    }
}
