// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration-owned flat streaming actions, native sockets and report fixtures.

use crate::request_integration::session_capture;

use std::cell::RefCell;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_core::segment_store::{
    LayeredSegmentBuilder,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_core::transport_http_wire::client::pool::{
    ConnectionLease, ConnectionManager, ConnectionPool,
};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::request::streaming_session_lifecycle::StreamingSessionLifecycle;
use aiperf_workloads::multiturn::CreditMaterializer;
use aiperf_workloads::streaming::{
    action::{
        ActionExecutionEvent, OrderedDatasetAction, PreparedStreamingActionBinding,
        StreamingActionSinkFactory, StreamingActionSinkPrepareContext, canonical_action_schema,
    },
    budget::{BudgetLimits, StreamingResourceBudget},
    identity::{
        ContentDigest, GlobalSequence, ImmutableObjectIdentity, RunIncarnationId, StableActionId,
        StableOrderKey, StableSessionKey,
    },
    unit::{
        ActionContentLeaseSet, DatasetActionKind, DatasetActionV1, ExecutableDatasetAction,
        SessionRequestAction, SessionTerminalAction, SourcePosition, UnitProvenance,
    },
};
use anyhow::Result;
use async_trait::async_trait;
use url::Url;
use uuid::Uuid;
use {
    aiperf_engine::request::capture_probes::ColocatedSessionProbe,
    aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe,
    aiperf_engine::request::turn_execution::integration_support::session_terminal_submitter_for_probe,
};
use {
    aiperf_engine::request::streaming_action_binding::ReplaySchedule,
    aiperf_engine::request::streaming_action_binding::ScheduledRequestActionSinkFactory,
    aiperf_engine::request::streaming_action_binding::ScheduledRequestWorkerContext,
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

pub(super) fn composition(
    clock: Rc<dyn Clock>,
    pool: Rc<ObservedPool>,
    reuse: ConnectionReuseStrategy,
    base_url: &str,
) -> (ColocatedSessionProbe, Rc<dyn RequestExecutor>) {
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
    let capture = session_capture::capture(clock.clone());
    let configured = ColocatedSessionProbe::new(
        sink,
        Some(Box::new(UnusedMaterializer)),
        clock,
        capture,
        "m".into(),
    )
    .unwrap();
    let executor = configured.executor();
    (configured, executor)
}

pub(super) async fn finish_session_reports(
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
    reports: &ColocatedSessionProbe,
    backend: &dyn RequestExecutor,
) {
    assert!(
        finalize_terminal_processing_for_probe(runtime)
            .await
            .ordinary_error()
            .is_none()
    );
    reports.seal_reports().await.unwrap();
    backend.shutdown().await.unwrap();
}

pub(super) fn chat_table() -> Rc<aiperf_core::endpoints::PreparedEndpointTable> {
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

pub(super) fn budget(items: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: items,
        max_bytes: 1 << 20,
    })
    .unwrap()
}

pub(super) struct Actions {
    pub(super) builder: Rc<RefCell<LayeredSegmentBuilder>>,
    pub(super) programs: Rc<RefCell<ProgramBuilder>>,
    budget: StreamingResourceBudget,
}

impl Actions {
    pub(super) fn new() -> Self {
        Self {
            builder: Rc::new(RefCell::new(LayeredSegmentBuilder::new())),
            programs: Rc::new(RefCell::new(ProgramBuilder::default())),
            budget: budget(16),
        }
    }

    pub(super) fn action(
        &self,
        session: u8,
        id: u8,
        predecessor: Option<u8>,
        is_close: bool,
    ) -> OrderedDatasetAction {
        let payload = if is_close {
            DatasetActionV1::SessionTerminal(SessionTerminalAction {
                reason: "done".into(),
            })
        } else {
            let mut builder = self.builder.borrow_mut();
            let wire = builder
                .intern_raw(format!(r#"{{"role":"user","content":"request-{id}"}}"#))
                .unwrap();
            let request = self
                .programs
                .borrow_mut()
                .node(None, &[PromptItem::Transcript(wire)], 0, 0, &*builder)
                .unwrap();
            DatasetActionV1::Request(SessionRequestAction {
                request,
                request_token_limits: None,
            })
        };
        let position = SourcePosition::new(u64::from(id));
        let provenance = UnitProvenance {
            source_partition: ImmutableObjectIdentity::from_bytes([1; 32]),
            source_position: position,
            format_semantic_digest: ContentDigest::from_bytes([2; 32]),
        };
        let action = ExecutableDatasetAction::new(
            StableActionId::from_bytes([id; 32]),
            StableSessionKey::from_bytes([session; 32]),
            predecessor
                .into_iter()
                .map(|id| StableActionId::from_bytes([id; 32]))
                .collect(),
            None,
            StableOrderKey::from_bytes([id; 32]),
            position,
            provenance,
            payload,
            ActionContentLeaseSet::from_retained(
                aiperf_workloads::streaming::unit::SessionFragmentLease::try_from(
                    self.budget.try_acquire(1, 128).unwrap(),
                )
                .unwrap()
                .into_retained(),
            ),
        )
        .unwrap();
        OrderedDatasetAction::new(GlobalSequence::new(u64::from(id)), action)
    }
}

pub(super) fn bindings(
    runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    owner: Rc<StreamingSessionLifecycle>,
    actions: &Actions,
) -> (
    PreparedStreamingActionBinding,
    PreparedStreamingActionBinding,
) {
    let context = StreamingActionSinkPrepareContext {
        binding_semantic_digest: ContentDigest::from_bytes([8; 32]),
    };
    let factory = ScheduledRequestActionSinkFactory::new(ScheduledRequestWorkerContext {
        runtime,
        endpoint: TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            },
        ),
        request_headers: Default::default(),
        model: Some("m".into()),
        incarnation: RunIncarnationId::from_bytes([7; 32]),
        builder: actions.builder.clone(),
        programs: actions.programs.clone(),
        replay_schedule: ReplaySchedule::Relative { duration_ns: None },
        session_lifecycle: Some(owner.clone()),
    });
    let config = serde_json::value::RawValue::from_string(
        r#"{"is_streaming":false,"max_active_actions":1}"#.into(),
    )
    .unwrap();
    let validated = factory
        .validate_binding(
            &config,
            &canonical_action_schema(DatasetActionKind::Request),
        )
        .unwrap();
    let requests = factory.prepare(validated, &context).unwrap();
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let terminal_factory =
        aiperf_workloads::streaming::action::session_state::SessionStateActionSinkFactory;
    let validated = terminal_factory
        .validate_binding(
            &serde_json::value::RawValue::from_string("{}".into()).unwrap(),
            &canonical_action_schema(DatasetActionKind::SessionTerminal),
            &aiperf_core::model::exchange::catalog::ONLINE_HTTP_TRANSPORT_DESCRIPTOR,
            endpoints
                .resolve_factory(&aiperf_core::registry::EndpointId::new("chat").unwrap())
                .unwrap()
                .descriptor(),
        )
        .unwrap();
    let mut terminals = terminal_factory.prepare(validated, &context).unwrap();
    terminals.submitter = session_terminal_submitter_for_probe(terminals.submitter, owner);
    (requests, terminals)
}

pub(super) struct HttpTerminalDiagnostic;

#[async_trait(?Send)]
impl aiperf_core::model::exchange::dispatch::TurnRecordProcessor for HttpTerminalDiagnostic {
    async fn process(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        if outcome.terminal
            != aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
        {
            eprintln!(
                "HTTP_LIFECYCLE_FAILURE request={} terminal={:?} kind={:?} message={:?} http={:?}",
                credit.turn_uuid,
                outcome.terminal,
                outcome.model_response.error_kind,
                outcome.model_response.error_message,
                outcome.http,
            );
        }
        Ok(())
    }
}

pub(super) async fn settle(
    binding: &mut PreparedStreamingActionBinding,
    action: OrderedDatasetAction,
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
) {
    let id = action.action().action_id();
    binding.submitter.submit(action).await.unwrap();
    loop {
        if let ActionExecutionEvent::Terminal(receipt) = binding.driver.next_event().await.unwrap()
        {
            assert_eq!(receipt.event.action_id, id);
            if receipt.disposition
                != aiperf_workloads::streaming::action::ActionTerminalDisposition::Completed
            {
                let _ = finalize_terminal_processing_for_probe(runtime).await;
            }
            assert_eq!(
                receipt.disposition,
                aiperf_workloads::streaming::action::ActionTerminalDisposition::Completed
            );
            return;
        }
    }
}
