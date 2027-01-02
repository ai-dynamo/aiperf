// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration-owned native graph wire fixtures and full report finalization.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aiperf_core::endpoints::models::{EndpointResult, Turn};
use aiperf_core::endpoints::registry::MessageProgramPolicy;
use aiperf_core::endpoints::{
    EffectiveEndpointConfig, Endpoint, EndpointDescriptor, EndpointFactory, EndpointType,
    PreparedEndpoint, PreparedRequest, StatelessEndpointFactory,
};
use aiperf_core::model::graph::driver::TraceDriverSpec;
use aiperf_core::model::graph::model::{GraphTracePlan, GraphTraceProgram};
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_engine::graph::execution::integration_support::GraphWorkerProbe;
use aiperf_workloads::graph::driver::{
    TraceDriverCapabilities, TraceDriverContext, TraceDriverError, TraceIdentity, WorkerIdentity,
};
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::{TraceCancellation, TraceCompletion};
use aiperf_workloads::graph::supplement::TraceTerminalSupplement;
use aiperf_workloads::graph::tools::{TraceProgramDriver, TraceProgramDriverFactory};
use async_trait::async_trait;
use serde_json::Value;

#[async_trait(?Send)]
pub(super) trait CompleteTestTrace {
    async fn execute_test_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError>;
}

#[async_trait(?Send)]
impl CompleteTestTrace for GraphWorkerProbe {
    async fn execute_test_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let trace_id = program.profiling.trace.id.clone();
        let execution = self.execute_trace(program, cancellation).await;
        let finalized = self.finish_trace_reports(&trace_id, execution).await;
        let failure = TraceError::finalization_failures(
            finalized
                .execution
                .as_ref()
                .err()
                .cloned()
                .into_iter()
                .chain(finalized.reporting.err())
                .chain(finalized.retirement.err()),
        );
        failure.map_or(finalized.execution, Err)
    }
}

/// Authored-length accounting over the builtin tokenizer, in the optional form
/// the graph endpoint factory takes.
pub(super) fn authored_accounting() -> Option<RecordTokenAccounting> {
    Some(RecordTokenAccounting::new(
        Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        Arc::new(AuthoredInputTokenCounter),
    ))
}
pub(super) struct OrderedTraceDriverFactory(pub(super) Arc<Mutex<Vec<&'static str>>>);

impl TraceProgramDriverFactory for OrderedTraceDriverFactory {
    fn capabilities(
        &self,
        _spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        Ok(TraceDriverCapabilities::default())
    }

    fn create(
        &self,
        _worker: WorkerIdentity,
        _trace: &TraceIdentity,
        _spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        Ok(Box::new(OrderedTraceDriver(self.0.clone())))
    }
}

struct OrderedTraceDriver(Arc<Mutex<Vec<&'static str>>>);

#[async_trait(?Send)]
impl TraceProgramDriver for OrderedTraceDriver {
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        self.0.lock().unwrap().push("open");
        Ok(())
    }

    async fn close(&mut self) -> Result<(), TraceDriverError> {
        self.0.lock().unwrap().push("close");
        Ok(())
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        unreachable!("placement must use the owned-session lifecycle, not the prepass")
    }
}

pub(super) fn empty_recorded_program(trace_id: &str) -> GraphTraceProgram {
    let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
        graph: aiperf_core::model::graph::model::GraphRecord::default(),
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    });
    program.driver = TraceDriverSpec::recorded_replay();
    program
}

#[derive(Debug, Default)]
pub(super) struct AudioCompilationCalls {
    pub(super) compiled: AtomicUsize,
    pub(super) fallback_formatted: AtomicUsize,
    defer: std::sync::atomic::AtomicBool,
}

#[derive(Debug)]
pub(super) struct ObservedResponsesFactory(pub(super) Arc<AudioCompilationCalls>);

impl EndpointFactory for ObservedResponsesFactory {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        Endpoint::descriptor(&aiperf_core::endpoints::ResponsesEndpoint)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        Ok(Box::new(ObservedResponses {
            inner: EndpointFactory::prepare(
                &StatelessEndpointFactory::new(
                    aiperf_core::endpoints::ResponsesEndpoint,
                    EndpointType::Responses,
                ),
                config,
            )?,
            calls: self.0.clone(),
        }))
    }
}

#[derive(Debug)]
struct ObservedResponses {
    inner: Box<dyn PreparedEndpoint>,
    calls: Arc<AudioCompilationCalls>,
}

impl PreparedEndpoint for ObservedResponses {
    // Every PreparedEndpoint method where the inner
    // StatelessPreparedEndpoint deviates from the trait default is
    // forwarded here, so the observing wrapper is behaviorally invisible.
    // Methods where the inner itself keeps the trait default
    // (precomputable_body, requires_terminal_response,
    // validate_stream_responses, parse_stream_response_sequence,
    // prefers_server_completion_tokens, stream_output_mode,
    // response_framing, supports_grpc_*, prepare_grpc_operation) are
    // identical through either path and stay unforwarded.
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.inner.descriptor()
    }
    fn config(&self) -> &EffectiveEndpointConfig {
        self.inner.config()
    }
    fn message_program_policy(&self) -> Option<MessageProgramPolicy> {
        self.inner.message_program_policy()
    }
    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<aiperf_core::segment_store::body_plan::BodyPlan>> {
        self.inner.format_program_envelope(request)
    }
    fn format_payload(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<aiperf_core::segment_store::body_plan::BodyPlan> {
        self.calls.fallback_formatted.fetch_add(1, Ordering::SeqCst);
        self.inner.format_payload(request)
    }
    fn compile_body_program(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<aiperf_core::endpoints::registry::PreparedBodyCompilation> {
        self.calls.compiled.fetch_add(1, Ordering::SeqCst);
        if self.calls.defer.load(Ordering::SeqCst) {
            return Err(
                aiperf_core::endpoints::models::EndpointError::InvalidRequest(
                    "optional cold compilation unavailable".into(),
                ),
            );
        }
        self.inner.compile_body_program(request)
    }
    fn headers(&self) -> &aiperf_core::model::exchange::headers::HeaderList {
        self.inner.headers()
    }
    fn renders_all_turns(&self) -> bool {
        self.inner.renders_all_turns()
    }
    fn splices_lowered_wires(&self) -> bool {
        self.inner.splices_lowered_wires()
    }
    fn websocket_capabilities(
        &self,
    ) -> Option<aiperf_core::model::exchange::endpoint::WebSocketCapabilities> {
        self.inner.websocket_capabilities()
    }
    fn prepare_ws_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &aiperf_core::segment_store::body_plan::BodyPlan,
        store: &dyn aiperf_core::segment_store::segment::SegmentStore,
        overrides: &aiperf_core::model::exchange::endpoint::Overrides,
    ) -> EndpointResult<aiperf_core::model::exchange::endpoint::PreparedWsOperation> {
        self.inner
            .prepare_ws_operation(request, body, store, overrides)
    }
    fn readiness_policy(
        &self,
        model: &str,
    ) -> EndpointResult<aiperf_core::endpoints::ReadinessPolicy> {
        self.inner.readiness_policy(model)
    }
    fn parse_response(
        &self,
        response: &aiperf_core::model::exchange::endpoint_models::ServerResponse,
    ) -> EndpointResult<Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>> {
        self.inner.parse_response(response)
    }
    fn extract_response_data(
        &self,
        record: &aiperf_core::model::exchange::endpoint_models::RequestRecord,
    ) -> EndpointResult<Vec<aiperf_core::model::exchange::endpoint_models::ParsedResponse>> {
        self.inner.extract_response_data(record)
    }
    fn extract_payload_inputs(
        &self,
        body: &Value,
    ) -> aiperf_core::endpoints::models::ExtractedPayload {
        self.inner.extract_payload_inputs(body)
    }
    fn part_types(&self) -> aiperf_core::endpoints::PartTypes {
        self.inner.part_types()
    }
    fn build_assistant_turn(
        &self,
        record: &aiperf_core::model::exchange::endpoint_models::RequestRecord,
    ) -> EndpointResult<Option<Turn>> {
        self.inner.build_assistant_turn(record)
    }
    fn captures_assistant_turn(&self) -> bool {
        self.inner.captures_assistant_turn()
    }
    fn filters_replay_unsafe_output_items(&self) -> bool {
        self.inner.filters_replay_unsafe_output_items()
    }
}
