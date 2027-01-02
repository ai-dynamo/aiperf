// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual typed gRPC materialization and cancellation fixture used by native queues.

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{
    GrpcFrameDecode, GrpcOperationCleanup, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, RawCapturePolicy, models::EndpointResult, vllm_grpc_abort_request,
};
use aiperf_core::grpc_protocols::vllm::{ABORT_METHOD, AbortRequest};
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor, GrpcResponseFrame,
    GrpcTransportEnd,
};
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::request_execution::dispatch::{
    DispatchResult, Dispatcher, PendingRequestReport, PreparedGrpcDispatch, PreparedTurn,
    RawRequestExchange, Request,
};
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::{Result, bail};
use bytes::Bytes;
use prost::Message;
use std::{cell::Cell, collections::BTreeMap, rc::Rc};
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::WorkerSink,
};

#[derive(Debug)]
struct EmptySequence;

impl GrpcResponseSequence for EmptySequence {
    fn decode(&mut self, _frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        unreachable!("the materialization test does not dispatch a response")
    }

    fn finish(self: Box<Self>, _end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        Ok(GrpcSequenceCommit::default())
    }
}

struct GrpcOnlyMaterializer {
    turn: TurnToSend,
    seen_request_id: Rc<Cell<Option<Uuid>>>,
}

impl CreditMaterializer for GrpcOnlyMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        bail!("ordinary materialization must not run for a gRPC worker")
    }

    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        request_id: Uuid,
        _capture: RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        self.seen_request_id.set(Some(request_id));
        let request = GrpcApplicationRequest::new(
            &GrpcMethodDescriptor::new("/test.Runtime/Infer", GrpcMethodCardinality::Unary),
            [Bytes::copy_from_slice(request_id.as_bytes())],
        )?;
        Ok((
            self.turn.clone(),
            PreparedGrpcOperation::new(request, Default::default(), None, Box::new(EmptySequence))
                .with_cleanup_control(GrpcOperationCleanup::new(
                    vllm_grpc_abort_request(request_id),
                    BTreeMap::new(),
                    format!("{request_id}:abort"),
                )),
        ))
    }
}

fn materialized_turn(uuid: Uuid) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid,
        effective_model: Some("model".to_string()),
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 3,
        input_tokens: Some(3),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
        }),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoutedCancellationEvent {
    Generate(Uuid),
    Abort(Uuid),
}

pub(crate) struct RoutedCancellationSink {
    clock: Rc<dyn Clock>,
    events: mpsc::UnboundedSender<RoutedCancellationEvent>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for RoutedCancellationSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(
        &self,
        _turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        Some(RawCapturePolicy::Enabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for RoutedCancellationSink {
    fn inference_dimensions(
        &self,
        _request: &Request,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("centralized cancellable gRPC must retain the typed operation")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (turn, operation) = dispatch.into_parts();
        let uuid = turn.request.uuid;
        assert_eq!(
            operation.request().messages(),
            &[Bytes::copy_from_slice(uuid.as_bytes())],
            "the worker-local typed Generate operation must reach the sink"
        );
        let cleanup = operation
            .cleanup_control()
            .expect("the typed operation retains endpoint-owned Abort cleanup");
        assert_eq!(cleanup.application().method(), ABORT_METHOD);
        let abort = AbortRequest::decode(cleanup.application().messages()[0].clone())
            .expect("native Control.Abort request decodes");
        assert_eq!(abort.request_ids, vec![uuid.to_string()]);

        observer.on_admit(uuid, 0, 0);
        self.events
            .send(RoutedCancellationEvent::Generate(uuid))
            .expect("coordinator observes Generate submission");
        cancellation.cancelled().await;
        self.events
            .send(RoutedCancellationEvent::Abort(uuid))
            .expect("coordinator observes completed Abort cleanup");
        observer.on_terminal(
            uuid,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
        );
        Ok({
            let request_payload = Bytes::from_static(b"typed-generate");
            let record = RequestRecord {
                status: Some(499),
                ..RequestRecord::default()
            };
            report.freeze_control(record.error.as_ref()).unwrap();
            if report.demand.raw_exchange {
                report
                    .capture_exchange(RawRequestExchange {
                        request_payload,
                        record,
                    })
                    .unwrap();
            }
            DispatchResult {
                grpc_commit: None,
                provider_origin: None,
                outcome: TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

pub(crate) struct RoutedCancellationBuilder {
    pub(crate) request_id: Uuid,
    pub(crate) events: mpsc::UnboundedSender<RoutedCancellationEvent>,
}

impl ExecutionSinkBuilder for RoutedCancellationBuilder {
    type Sink = RoutedCancellationSink;

    fn label(&self) -> &'static str {
        "routed-cancellation-grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(RoutedCancellationSink {
            clock,
            events: self.events.clone(),
        })
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(GrpcOnlyMaterializer {
            turn: materialized_turn(self.request_id),
            seen_request_id: Rc::new(Cell::new(None)),
        })))
    }
}
