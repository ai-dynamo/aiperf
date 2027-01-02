// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Integration-owned session close transport fixtures.

use crate::request_integration::session_capture;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::{
    client::pool::{ConnectionLease, ConnectionManager, ConnectionPool},
    config::ClientConfig,
};
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::Result;
use async_trait::async_trait;
use std::{cell::RefCell, rc::Rc};
use url::Url;
use uuid::Uuid;
use {
    aiperf_engine::request::capture_probes::ColocatedSessionProbe,
    aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe,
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

pub(super) fn composition(
    clock: Rc<dyn Clock>,
    pool: Rc<ObservedPool>,
    reuse: ConnectionReuseStrategy,
    base_url: &str,
) -> ColocatedSessionProbe {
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
    ColocatedSessionProbe::new(
        sink,
        Some(Box::new(UnusedMaterializer)),
        clock,
        capture,
        "m".into(),
    )
    .unwrap()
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

pub(super) async fn finish_session(
    probe: &ColocatedSessionProbe,
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
) -> Result<()> {
    if let Some(error) = finalize_terminal_processing_for_probe(runtime)
        .await
        .into_ordinary_error()
    {
        return Err(error);
    }
    probe.seal_reports().await?;
    probe.executor().shutdown().await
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
