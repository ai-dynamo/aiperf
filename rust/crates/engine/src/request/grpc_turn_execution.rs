// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! gRPC transport sink for protocol-v2 turn execution.

use std::rc::Rc;
use std::sync::Arc;

use crate::grpc_wire::GrpcClientConfig;
use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::{Result, anyhow, ensure};
use async_trait::async_trait;
use {
    crate::transports::grpc::sink::GrpcTransportSink,
    crate::transports::grpc::sink::GrpcTransportSinkConfig,
};

use {
    crate::request::turn_execution::CreditMaterializerFactory,
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::ExecutionSinkBuilder,
    crate::request::turn_execution::RequestExecutorFactory,
    crate::request::turn_execution::WorkerSink, crate::request::turn_execution::build_native,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};

/// Native gRPC execution factory.
#[derive(Clone, Debug, Default)]
pub struct GrpcExecutionFactory;

impl GrpcExecutionFactory {
    /// Construct the native byte-native gRPC execution factory.
    pub const fn new() -> Self {
        Self
    }
}

impl RequestExecutorFactory for GrpcExecutionFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        ensure!(
            config.workers > 0,
            "gRPC execution workers must be positive"
        );
        ensure!(
            config.prepared_endpoints.is_some(),
            "native gRPC execution requires protocol-v2 prepared endpoints"
        );
        build_native(
            GrpcSinkBuilder::from_config(&config),
            config.workers,
            config.coordinator_clock.clone(),
            config.real_clock_anchor,
            config.worker_labels.clone(),
        )
    }

    fn requires_grpc_operation_materializer(&self) -> bool {
        true
    }
}

/// Constructs worker-local gRPC transport sinks.
pub struct GrpcSinkBuilder {
    base_urls: Vec<String>,
    model: String,
    transport: crate::request::turn_execution::ExecutionTransportPolicy,
    prepared_endpoints: Option<Arc<dyn PreparedEndpointTableFactory>>,
    token_accounting: Option<RecordTokenAccounting>,
    credit_materializer: Option<Arc<dyn CreditMaterializerFactory>>,
}

impl GrpcSinkBuilder {
    pub fn from_config(config: &ExecutionBackendConfig) -> Self {
        Self {
            base_urls: config.base_urls.clone(),
            model: config.model.clone(),
            transport: config.transport.clone(),
            prepared_endpoints: config.prepared_endpoints.clone(),
            token_accounting: config.token_accounting.clone(),
            credit_materializer: config.credit_materializer.clone(),
        }
    }
}

impl ExecutionSinkBuilder for GrpcSinkBuilder {
    type Sink = GrpcTransportSink;

    fn label(&self) -> &'static str {
        "grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<GrpcTransportSink> {
        prepare_grpc_sink(
            clock,
            0,
            &self.base_urls,
            self.model.clone(),
            self.transport.clone(),
            self.prepared_endpoints.as_deref(),
            self.token_accounting.clone(),
        )
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        self.credit_materializer
            .as_ref()
            .map(|factory| factory.build_worker())
            .transpose()
    }
}

#[async_trait(?Send)]
impl WorkerSink for GrpcTransportSink {
    fn set_run_origin(&self, origin_ns: i64) {
        GrpcTransportSink::set_run_origin(self, origin_ns);
    }

    fn clock(&self) -> &dyn Clock {
        GrpcTransportSink::clock(self)
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        self.turn_inference_dimensions(turn)
    }

    fn materialized_endpoint_url(
        &self,
        turn: &aiperf_core::request_execution::dispatch::PreparedTurn,
    ) -> crate::request::turn_execution::EndpointResolution {
        use crate::request::turn_execution::EndpointResolution;
        match self.selected_url(turn.request.url_index) {
            Some(url) => EndpointResolution::Resolved(url),
            None => EndpointResolution::Failed,
        }
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn grpc_materialization_policy(&self) -> Option<aiperf_core::endpoints::RawCapturePolicy> {
        Some(self.raw_capture_policy())
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_grpc_sink(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    base_urls: &[String],
    model: String,
    transport: crate::request::turn_execution::ExecutionTransportPolicy,
    prepared_endpoints: Option<&dyn PreparedEndpointTableFactory>,
    token_accounting: Option<RecordTokenAccounting>,
) -> Result<GrpcTransportSink> {
    let endpoints = prepared_endpoints
        .ok_or_else(|| anyhow!("gRPC execution requires a prepared endpoint table factory"))?
        .prepare_worker()?;
    grpc_sink_with_endpoints(
        clock,
        start_ns,
        base_urls,
        model,
        transport,
        Rc::new(endpoints),
        token_accounting,
    )
}

/// Assemble a gRPC sink from a worker-local prepared endpoint table.
///
/// The transport policy's raw-capture flag is the request payload's only
/// consumer; with it off the sink skips building the canonical payload entirely.
///
#[allow(clippy::too_many_arguments)]
pub fn grpc_sink_with_endpoints(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    base_urls: &[String],
    model: String,
    transport: crate::request::turn_execution::ExecutionTransportPolicy,
    endpoints: Rc<PreparedEndpointTable>,
    token_accounting: Option<RecordTokenAccounting>,
) -> Result<GrpcTransportSink> {
    let sink = GrpcTransportSink::new(
        clock,
        start_ns,
        base_urls,
        model,
        grpc_sink_config(transport),
    )?
    .with_prepared_endpoints(endpoints)?;
    Ok(sink.with_optional_token_accounting(token_accounting))
}

fn grpc_sink_config(
    transport: crate::request::turn_execution::ExecutionTransportPolicy,
) -> GrpcTransportSinkConfig {
    GrpcTransportSinkConfig {
        client: GrpcClientConfig {
            total_timeout_ns: transport.total_timeout_ns,
            trace_chunks: false,
            ssl_verify: transport.ssl_verify,
            max_connect_retries: transport.max_connect_retries,
            connect_retry_backoff_ns: transport.connect_retry_backoff_ns,
            uds_path: transport.uds_path,
            proxy: transport.proxy,
            ..GrpcClientConfig::default()
        },
        connection_reuse: transport.connection_reuse,
        session_header: transport.session_header,
        capture_raw: transport.raw_capture,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::turn_execution::ExecutionTransportPolicy;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;

    #[test]
    fn grpc_binds_all_neutral_execution_policy_fields() {
        let config = grpc_sink_config(ExecutionTransportPolicy {
            total_timeout_ns: Some(19),
            ssl_verify: false,
            max_connect_retries: 4,
            connect_retry_backoff_ns: 23,
            uds_path: Some("/tmp/aiperf-grpc.sock".into()),
            proxy: Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                host: "proxy.example.com".into(),
                port: 8443,
                auth_header: Some("Basic dXNlcjpwYXNz".into()),
            }),
            connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
            session_header: Some("x-session".into()),
            session_affinity_default: true,
            raw_capture: true,
            trace_export: false,
        });

        assert_eq!(config.client.total_timeout_ns, Some(19));
        assert!(!config.client.ssl_verify);
        assert_eq!(config.client.max_connect_retries, 4);
        assert_eq!(config.client.connect_retry_backoff_ns, 23);
        assert_eq!(
            config.client.uds_path.as_deref(),
            Some("/tmp/aiperf-grpc.sock")
        );
        assert_eq!(
            config.client.proxy,
            Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                host: "proxy.example.com".into(),
                port: 8443,
                auth_header: Some("Basic dXNlcjpwYXNz".into()),
            })
        );
        assert_eq!(
            config.connection_reuse,
            ConnectionReuseStrategy::StickyUserSessions
        );
        assert_eq!(config.session_header.as_deref(), Some("x-session"));
        assert!(config.capture_raw);
    }
}
