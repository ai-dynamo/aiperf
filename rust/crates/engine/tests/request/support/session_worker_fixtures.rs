// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original observed HTTP pools, native worker builders and session report fixtures.

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::dispatch::{RequestExecutor, RequestReportDelivery};
use aiperf_core::transport_http_wire::{
    client::pool::{ConnectionLease, ConnectionManager, ConnectionPool},
    config::ClientConfig,
};
use aiperf_engine::request::turn_execution::ExecutionSinkBuilder;
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::Result;
use async_trait::async_trait;
use std::{cell::RefCell, collections::HashMap, rc::Rc, sync::Arc};
use tokio::sync::mpsc;
use url::Url;
use uuid::Uuid;
use {
    aiperf_engine::capture::execute::capture::ConfiguredDispatcher,
    aiperf_engine::capture::execute::capture::RunCapture,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};
use {
    aiperf_engine::transports::http::sink::TransportSink,
    aiperf_engine::transports::http::sink::TransportSinkConfig,
};

#[derive(Default)]
pub(super) struct ObservedPool {
    pool: ConnectionPool,
    pub(super) released: RefCell<Vec<String>>,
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

pub(super) struct ObservedSinkBuilder {
    pub(super) base: String,
    pub(super) worker_id: usize,
    pub(super) releases: std::sync::mpsc::Sender<(usize, String)>,
}

impl ExecutionSinkBuilder for ObservedSinkBuilder {
    type Sink = TransportSink;

    fn label(&self) -> &'static str {
        "http"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _: usize) -> Result<TransportSink> {
        let pool = Rc::new(ObservedPool {
            worker_id: self.worker_id,
            events: Some(self.releases.clone()),
            ..ObservedPool::default()
        });
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()?.prepare(
            &aiperf_core::registry::EndpointId::new("chat")?,
            Default::default(),
        )?;
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        table.push(endpoint)?;
        Ok(TransportSink::new_multi_configured_with_connections(
            clock,
            0,
            std::slice::from_ref(&self.base),
            "m",
            TransportSinkConfig {
                connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
                // These fixtures run on `FrozenClock`, which rejects any
                // scheduled timer: the client's default six-hour total
                // deadline (the oracle's endpoint timeout) would arm a clock
                // sleep around every dispatch. The session-close proofs are
                // not deadline tests, so they explicitly opt out.
                client: ClientConfig {
                    total_timeout_ns: None,
                    ..Default::default()
                },
                ..Default::default()
            },
            pool,
        )?
        .with_prepared_endpoints(Rc::new(table)))
    }
}

/// Records every materializer session close a worker receives.
struct CloseObservingMaterializer {
    closes: std::sync::mpsc::Sender<String>,
}

impl CreditMaterializer for CloseObservingMaterializer {
    fn materialize(
        &self,
        _: CreditIdentity,
        _: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        anyhow::bail!("authored HTTP turns do not use the credit materializer")
    }

    fn close_session(&self, session_id: &str) {
        self.closes.send(session_id.to_owned()).unwrap();
    }
}

/// [`ObservedSinkBuilder`] plus a per-worker close-observing materializer.
pub(super) struct MaterializingSinkBuilder {
    pub(super) inner: ObservedSinkBuilder,
    pub(super) closes: std::sync::mpsc::Sender<String>,
}

impl ExecutionSinkBuilder for MaterializingSinkBuilder {
    type Sink = TransportSink;

    fn label(&self) -> &'static str {
        self.inner.label()
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, worker_id: usize) -> Result<TransportSink> {
        self.inner.build_sink(clock, worker_id)
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(CloseObservingMaterializer {
            closes: self.closes.clone(),
        })))
    }
}

pub(super) fn worker_turn(index: usize) -> TurnToSend {
    aiperf_workloads::multiturn::authored_turn(
        aiperf_workloads::multiturn::AuthoredTurnStamp {
            session_id: "shared-session".into(),
            correlation_id: "shared-session".into(),
            turn_index: index,
            planned_turns: 3,
            is_owner_managed: false,
        },
        authored_chat_turn(),
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid::Uuid::from_u128(index as u128 + 1),
    )
}

pub(super) fn authored_chat_turn() -> aiperf_workloads::multiturn::AuthoredTurn {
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

pub(super) async fn chat_server() -> (Url, tokio::task::JoinHandle<()>) {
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

pub(super) fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

pub(super) fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

pub(super) async fn accept_reports(
    receiver: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
    expected: usize,
) -> Vec<aiperf_core::request_execution::dispatch::ReadyRequestReport> {
    let mut seen = std::collections::HashSet::new();
    let mut reports = Vec::with_capacity(expected);
    for _ in 0..expected {
        let delivery = receiver
            .recv()
            .await
            .expect("accepted report was delivered");
        assert!(
            seen.insert(delivery.uuid),
            "report UUID was delivered twice"
        );
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        delivery
            .accepted
            .send(receipt)
            .expect("backend retained report acknowledgement");
        reports.push(delivery.result.expect("request report completed"));
    }
    reports
}

pub(super) struct UnusedMaterializer;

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

pub(super) fn configured(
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
        aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
        HashMap::new(),
    ));
    let dispatcher = ConfiguredDispatcher::new(execution_backend, "m".into(), capture);
    dispatcher.reports.configure().unwrap();
    dispatcher
}

pub(super) async fn finish_session_reports(
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
    reports: &Rc<aiperf_engine::capture::execute::capture_service::reports::CaptureReportPump>,
    backend: &dyn RequestExecutor,
) {
    assert!(
        aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(runtime).await.ordinary_error().is_none()
    );
    reports.seal_reports().await.unwrap();
    backend.shutdown().await.unwrap();
}

pub(super) async fn server() -> (Url, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let server = tokio::task::spawn_local(async move {
        let app =
            axum::Router::new().fallback(|| async { axum::Json(serde_json::json!({"ok": true})) });
        axum::serve(listener, app).await.unwrap();
    });
    (url, server)
}
