// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original typed command ownership when its coordinator completion is dropped.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{
    GrpcFrameDecode, GrpcResponseSequence, GrpcSequenceCommit, PreparedGrpcOperation,
    RawCapturePolicy, models::EndpointResult,
};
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
    DispatchResult, Dispatcher, MeasuredContext, PendingRequestReport, PreparedGrpcDispatch,
    PreparedTurn, RawRequestExchange, Request, RequestReportDelivery,
};
use aiperf_engine::request::turn_execution::WorkerSink;
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::Result;
use bytes::Bytes;
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
    aiperf_results::metrics::observer::NativeMetricsObserver,
};
use {
    aiperf_engine::request::turn_execution::integration_support::MaterializedGrpcCommandProbe,
    aiperf_engine::request::turn_execution::integration_support::WorkerReportsProbe,
    aiperf_engine::request::turn_execution::integration_support::worker_event_channel_for_probe,
};

#[derive(Clone, Debug)]
enum DroppedDeliveryEvent {
    DispatchCompleted(Uuid),
    SessionCommitted(CreditIdentity),
    SessionDiscarded(CreditIdentity),
}

struct DroppedDeliveryMaterializer {
    request_id: Uuid,
    events: mpsc::UnboundedSender<DroppedDeliveryEvent>,
}

#[async_trait::async_trait(?Send)]
impl CreditMaterializer for DroppedDeliveryMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        unreachable!("the dropped-delivery regression uses byte-native gRPC")
    }

    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        request_id: Uuid,
        _capture: RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        assert_eq!(request_id, self.request_id);
        let request = GrpcApplicationRequest::new(
            &GrpcMethodDescriptor::new("/test.Runtime/Infer", GrpcMethodCardinality::Unary),
            [Bytes::copy_from_slice(request_id.as_bytes())],
        )?;
        let mut turn = materialized_turn(request_id);
        turn.num_turns = 2;
        Ok((
            turn,
            PreparedGrpcOperation::new(request, Default::default(), None, Box::new(EmptySequence)),
        ))
    }

    async fn record_completed_response(
        &self,
        identity: &CreditIdentity,
        _request_id: Uuid,
        _response: aiperf_core::model::exchange::credit::TurnResponse,
        _grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> Result<()> {
        self.events
            .send(DroppedDeliveryEvent::SessionCommitted(identity.clone()))
            .expect("test observes committed session");
        Ok(())
    }

    fn discard_session(&self, identity: &CreditIdentity, _request_id: Uuid) {
        self.events
            .send(DroppedDeliveryEvent::SessionDiscarded(identity.clone()))
            .expect("test observes discarded session");
    }
}

struct DroppedDeliverySink {
    clock: Rc<dyn Clock>,
    events: mpsc::UnboundedSender<DroppedDeliveryEvent>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for DroppedDeliverySink {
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
        Some(RawCapturePolicy::Disabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for DroppedDeliverySink {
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
        unreachable!("the dropped-delivery regression must retain the typed operation")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let uuid = dispatch.turn().request.uuid;
        observer.on_admit(uuid, 0, 0);
        observer.on_terminal(
            uuid,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        );
        self.events
            .send(DroppedDeliveryEvent::DispatchCompleted(uuid))
            .expect("test observes completed transport dispatch");
        Ok({
            let request_payload = Bytes::new();
            let record = RequestRecord::default();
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
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                    response_text: "assistant".to_string(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dropped_cancellable_grpc_completion_discards_non_final_session() {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let request_id = Uuid::from_u128(0xd09);
        let (events_tx, mut events_rx) = mpsc::unbounded_channel();
        let identity = CreditIdentity {
            cache_bust: None,
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            turn_index: 0,
            num_turns: 2,
        };
        let materializer = Rc::new(DroppedDeliveryMaterializer {
            request_id,
            events: events_tx.clone(),
        });
        let (turn, operation) = materializer
            .materialize_grpc(identity.clone(), request_id, RawCapturePolicy::Disabled, aiperf_core::model::exchange::credit::CreditPhase::Profiling)
            .expect("worker materializes a non-final typed gRPC operation");
        let clock: Rc<dyn Clock> = RealClock::new();
        let observer = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            0,
            aiperf_core::model::metrics::MetricsConfig::default(),
        ));
        let sink = Rc::new(DroppedDeliverySink {
            clock,
            events: events_tx,
        });
        let (worker_events, coordinator_events) = worker_event_channel_for_probe();
        let registry = WorkerReportsProbe::default();
        let (sender, mut reports) = mpsc::unbounded_channel();
        registry.configure(sender).unwrap();
        let context = co_located_context();
        let ticket = registry.accept(request_id, context.report).unwrap();
        let prepared = MaterializedGrpcCommandProbe::new(
            PreparedGrpcDispatch::new(PreparedTurn::from_turn(turn, "model"), operation),
            materializer,
            identity.clone(),
            request_id,
        );
        let worker = prepared.run(
            sink,
            observer,
            request_id,
            context,
            worker_events,
            false,
            tokio_util::sync::CancellationToken::new(),
            0,
            ticket,
        );
        tokio::pin!(worker);

        let worker_completed = tokio::select! {
            biased;
            () = async {
                while coordinator_events.len() != 1 {
                    tokio::task::yield_now().await;
                }
            } => false,
            () = &mut worker => true,
        };
        assert_eq!(coordinator_events.len(), 1);
        drop(coordinator_events);
        if !worker_completed {
            let ((), ready) = tokio::join!(worker, accept_reports(&mut reports, 1));
            assert_eq!(ready.len(), 1);
        }

        assert!(matches!(
            events_rx.recv().await,
            Some(DroppedDeliveryEvent::DispatchCompleted(uuid)) if uuid == request_id
        ));
        let discarded = match events_rx.recv().await {
            Some(DroppedDeliveryEvent::SessionDiscarded(discarded)) => discarded,
            Some(DroppedDeliveryEvent::SessionCommitted(committed)) => panic!(
                "a completion the coordinator never takes committed the resident session: {committed:?}"
            ),
            event => panic!(
                "a completion the coordinator never takes must discard the resident session: {event:?}"
            ),
        };
        assert_eq!(discarded.conversation_id, identity.conversation_id);
        assert_eq!(discarded.x_correlation_id, identity.x_correlation_id);
        assert_eq!(discarded.turn_index, identity.turn_index);
        assert_eq!(discarded.num_turns, identity.num_turns);
    })
    .await
    .expect("dropped completion session lifecycle stays bounded");
}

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

fn co_located_context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 3,
        requested_output_length: 2,
        metadata: RequestMetricMetadata::default(),
        report: aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: control_policy(),
    }
}

fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

async fn accept_reports(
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
