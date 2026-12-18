// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal capture order and phase-axis controls for the production graph seam.

use super::*;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::model::exchange::measure::observe::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::observe::TurnDispatchOutcome;
use std::sync::Arc;
use {
    crate::graph::execution::tests::empty_engine_graph_sink,
    crate::graph::execution::tests::empty_node,
};
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
};

fn dispatch_result(status: ReplayTerminalStatus) -> DispatchResult {
    DispatchResult {
        outcome: TurnDispatchOutcome {
            completion_error: CompletionError::from_error_presence(
                status == ReplayTerminalStatus::Failed,
            ),
            start_ns: 0,
            end_ns: 2,
            last_content_ns: Some(1),
            terminal: status,
            response_text: "R1C1R2C2".into(),
            model_response: ModelResponseMetadata {
                content: Some("C1C2".into()),
                reasoning: Some("R1R2".into()),
                ..Default::default()
            },
            chat_capture: None,
            prompt_tokens: Some(1),
            completion_tokens: Some(2),
            http: Default::default(),
        },
        grpc_commit: None,
        provider_origin: None,
    }
}

/// A completed response that delivered no content, no reasoning, no token
/// frame and no usage: nothing measured its output.
fn empty_dispatch_result(status: ReplayTerminalStatus) -> DispatchResult {
    let mut result = dispatch_result(status);
    result.outcome.last_content_ns = None;
    result.outcome.response_text = "".into();
    result.outcome.model_response = ModelResponseMetadata::default();
    result.outcome.completion_tokens = None;
    result
}

fn capture_response(
    report: &mut PendingRequestReport,
    result: &DispatchResult,
    error: Option<ErrorDetails>,
    run_origin_ns: i64,
) {
    report
        .capture_response(ReportResponseCapture {
            flat_response_text: result.outcome.response_text.clone(),
            model_response: result.outcome.model_response.clone(),
        })
        .unwrap();
    report.native_response = Some(NativeResponseMetadata {
        start_ns: Some(result.outcome.start_ns),
        end_ns: Some(result.outcome.end_ns),
        last_content_ns: result.outcome.last_content_ns,
        prompt_tokens: result.outcome.prompt_tokens,
        completion_tokens: result.outcome.completion_tokens,
        ..Default::default()
    });
    report.freeze_control(error.as_ref()).unwrap();
    report.error_details = error;
    report
        .freeze_settlement(OperationSettlement {
            terminal: result.outcome.terminal,
            at_ns: result.outcome.end_ns.saturating_sub(run_origin_ns),
        })
        .unwrap();
}

async fn ready_response(
    sink: &EngineGraphSink,
    uuid: Uuid,
    status: ReplayTerminalStatus,
) -> ReadyRequestReport {
    sink.observer.register_metadata(
        uuid,
        RequestMetricMetadata {
            phase: sink.phase,
            ..Default::default()
        },
    );
    sink.request_observer.on_arrival(uuid, 0, 1, 2);
    sink.request_observer.on_admit(uuid, 0, 0);
    let mut pending = PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::Consume,
            raw_exchange: false,
            response_capture: true,
        },
        OperationControlPolicy {
            context_overflow_substrings: sink.context_overflow_substrings.clone(),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    capture_response(
        &mut pending,
        &dispatch_result(status),
        None,
        sink.run_origin_ns,
    );
    sink.request_observer.on_response_settled(uuid);
    let settlement = pending.settlement.unwrap();
    freeze_request_report(sink.observer.as_ref(), &mut pending, settlement).unwrap();
    complete_request_report(sink.observer.as_ref(), &mut pending)
        .await
        .unwrap()
}

struct TerminalRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
    uuid: Uuid,
    status: ReplayTerminalStatus,
    error: Option<ErrorDetails>,
    failure: Option<&'static str>,
    empty_response: bool,
    run_origin_ns: i64,
}

impl GraphEndpointRuntime for TerminalRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let mut dispatch = self.inner.materialize(input)?;
        dispatch.request.uuid = self.uuid;
        dispatch.transport = Rc::new(TerminalDispatcher {
            inner: dispatch.transport,
            status: self.status,
            error: self.error.clone(),
            failure: self.failure,
            empty_response: self.empty_response,
            run_origin_ns: self.run_origin_ns,
        });
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct TerminalDispatcher {
    inner: Rc<dyn Dispatcher>,
    status: ReplayTerminalStatus,
    error: Option<ErrorDetails>,
    failure: Option<&'static str>,
    empty_response: bool,
    run_origin_ns: i64,
}

#[async_trait(?Send)]
impl Dispatcher for TerminalDispatcher {
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        observer.on_admit(turn.request.uuid, 0, 0);
        if let Some(failure) = self.failure {
            report
                .prove_exchange_absent(PayloadAbsenceReason::NoExchangeProduced)
                .unwrap();
            report
                .prove_response_absent(PayloadAbsenceReason::NoResponseProduced)
                .unwrap();
            report.freeze_control(None).unwrap();
            report
                .freeze_settlement(OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: 2_i64.saturating_sub(self.run_origin_ns),
                })
                .unwrap();
            return Err(anyhow!(failure));
        }
        let result = if self.empty_response {
            empty_dispatch_result(self.status)
        } else {
            dispatch_result(self.status)
        };
        capture_response(report, &result, self.error.clone(), self.run_origin_ns);
        observer.on_response_settled(turn.request.uuid);
        Ok(result)
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        self.inner.inference_dimensions(request)
    }
}

fn configure_terminal_runtime(
    sink: &mut EngineGraphSink,
    uuid: Uuid,
    status: ReplayTerminalStatus,
    error: Option<ErrorDetails>,
    failure: Option<&'static str>,
) {
    install_terminal_runtime(sink, uuid, status, error, failure, false);
}

fn install_terminal_runtime(
    sink: &mut EngineGraphSink,
    uuid: Uuid,
    status: ReplayTerminalStatus,
    error: Option<ErrorDetails>,
    failure: Option<&'static str>,
    empty_response: bool,
) {
    let factory =
        crate::graph::execution::selected_outputs_tests::prepared_graph_endpoint_factory();
    sink.endpoint_runtime = Rc::new(TerminalRuntime {
        inner: factory
            .prepare_worker(sink.clock.clone(), sink.run_origin_ns, &sink.model)
            .unwrap(),
        uuid,
        status,
        error,
        failure,
        empty_response,
        run_origin_ns: sink.run_origin_ns,
    });
}

fn terminal_prompt(sink: &EngineGraphSink) -> GraphPrompt {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"hello"}"#))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let mut node = empty_node();
    node.program = programs
        .node(
            None,
            &[PromptItem::Seg(store.view(handle).unwrap())],
            1,
            0,
            &store,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: programs.finish(),
        nodes: BTreeMap::from([("n_1".into(), node.clone().into())]).into(),
        ..Default::default()
    };
    let store = Arc::new(store.freeze().unwrap());
    // The direct sink fixture bypasses graph admission. Supply the catalog
    // over this prompt's actual store, as the worker does before warmup dispatch.
    sink.prompt_variants
        .borrow_mut()
        .push(GraphPromptVariant::prepare(&graph, store.as_ref(), None).unwrap());
    SegmentItemsMaterializer::new(store)
        .build(&graph, &node, BTreeMap::new())
        .unwrap()
}

async fn operation_reply(
    sink: &Rc<EngineGraphSink>,
    node: &LlmNode,
    context: &GraphDispatchContext,
) -> Result<GraphReply<OpenAiChatMessage>> {
    sink.nodes.borrow_mut().insert(
        "n_1".into(),
        BoundGraphNode {
            node: Rc::new(node.clone()),
            known_image_count: None,
            spliced_replies: Rc::from(Vec::new()),
        },
    );
    let request = sink.publish_request(
        "n_1",
        aiperf_workloads::graph::materialize::MaterializedGraphRequest {
            token_ids: None,
            prompt: terminal_prompt(sink),
            current_turn_messages: None,
            uses_raw_messages: false,
            tools: None,
            model: None,
            additional_body: None,
            max_tokens: Some(2),
            streaming: true,
        },
        Some(context),
    );
    tokio::task::LocalSet::new()
        .run_until(async {
            let reply = sink
                .dispatch_request_with_context(
                    "n_1",
                    request,
                    context,
                    GraphDispatchOptions::default(),
                    &|| {},
                )
                .await;
            sink.reports.finish_operations().await;
            sink.reports.seal_reports().await.unwrap();
            reply
        })
        .await
}

fn next_record(receiver: &mut mpsc::UnboundedReceiver<GraphExecutionEvent>) -> CapturedRecord {
    loop {
        match receiver.try_recv().unwrap() {
            GraphExecutionEvent::Record { record, .. } => return *record,
            GraphExecutionEvent::NodeFinished { .. } => {}
            _ => panic!("unexpected graph event before terminal record"),
        }
    }
}

fn terminal<'a>(
    sink: &EngineGraphSink,
    node: &'a LlmNode,
    context: &'a GraphDispatchContext,
    uuid: Uuid,
) -> GraphTerminalContext<'a> {
    assert_eq!(sink.phase, context.phase);
    GraphTerminalContext {
        node_id: "n_1",
        node,
        context,
        uuid,
        issue: None,
        selected_text_authorized: true,
        max_output_tokens: 2,
        input_tokens: Some(1),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn response_capture_joins_reasoning_for_outputs_but_replays_only_the_answer() {
    let mut sink = empty_engine_graph_sink();
    let (sender, mut receiver) = mpsc::unbounded_channel();
    sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
    let node = empty_node();
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("trace-record-ordinal"),
    };
    let uuid = Uuid::new_v4();
    configure_terminal_runtime(&mut sink, uuid, ReplayTerminalStatus::Completed, None, None);
    let sink = sink.into_owned();
    let reply = operation_reply(&sink, &node, &context).await.unwrap();
    let record = next_record(&mut receiver);
    assert_eq!(record.uuid, uuid);
    // `outputs.json` `response_text` is the oracle's per-frame `get_text()` join;
    // the replay wire below keeps the visible answer only.
    assert_eq!(record.output.response_text.as_deref(), Some("R1C1R2C2"));
    assert_eq!(record.output.reasoning_text.as_deref(), Some("R1R2"));
    assert!(record.raw.is_none());
    let wire: Value = serde_json::from_slice(reply.wire.as_ref().unwrap()).unwrap();
    assert_eq!(wire["content"], "C1C2");
    assert_eq!(sink.replay_calls.borrow().len(), 1);
    assert_eq!(sink.terminal_records.get(), 1);
    sink.verify_finalized_records().unwrap();
}

// The production producer mapping for a completed response that measured
// nothing. The response has no content, reasoning, token frame or usage, so the
// installed tokenizer has no visible text to count and the empty frame log is
// unmeasured. Terminal capture must hand graph replay an absent `observed_osl`
// and TTFT. Replay normalization then reports `invalid_ttft` and
// `missing_observed_osl`, instead of normalizing a synthesized zero decode.
#[tokio::test(flavor = "current_thread")]
async fn completed_empty_response_reaches_graph_replay_without_an_observed_osl() {
    use aiperf_workloads::graph::replay::{ReplayMetricsPolicy, StockReplayMetricsPolicy};

    let mut sink = empty_engine_graph_sink();
    let (sender, mut receiver) = mpsc::unbounded_channel();
    sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
    let node = empty_node();
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("trace-empty-output"),
    };
    let uuid = Uuid::new_v4();
    install_terminal_runtime(
        &mut sink,
        uuid,
        ReplayTerminalStatus::Completed,
        None,
        None,
        true,
    );
    let sink = sink.into_owned();
    // The reply itself is not under test: only the record and the replay call
    // that terminal capture derives from it.
    let _reply = operation_reply(&sink, &node, &context).await;
    let record = next_record(&mut receiver);
    assert_eq!(record.uuid, uuid);
    assert_eq!(record.ingest.token_frame_count, 0);
    assert_eq!(record.ingest.first_token_ns, None);
    assert!(!record.ingest.tokens.uses_server_counts);
    assert_eq!(record.ingest.tokens.output, None);
    assert_eq!(record.ingest.tokens.output_sequence_length(), None);

    let calls = sink.replay_calls.borrow();
    let [call] = calls.as_slice() else {
        panic!("expected one replay call, got {}", calls.len());
    };
    assert_eq!(call.observed_osl, None);
    assert_eq!(call.ttft_ms, None);
    assert_eq!(call.sse_event_count, 0);
    let metrics = StockReplayMetricsPolicy
        .analyze_call(call)
        .expect("absent counts are anomalies, not hard errors");
    for reason in ["invalid_ttft", "missing_observed_osl"] {
        assert!(
            metrics.anomaly_reasons.iter().any(|seen| seen == reason),
            "missing {reason}: reasons={:?}",
            metrics.anomaly_reasons
        );
    }
    assert!(!metrics.is_valid());
    assert_eq!(metrics.normalized_end_to_end_ms, None);
}

#[test]
fn completed_reply_preserves_flat_tool_and_no_split_projections() {
    for (flat, content, reasoning, policy, expected) in [
        (
            "lookup{\"q\":1}",
            None,
            None,
            GraphReplayTextPolicy::AnswerElseReasoning,
            "lookup{\"q\":1}",
        ),
        (
            "thinklookup{\"q\":1}",
            Some("lookup{\"q\":1}"),
            Some("think"),
            GraphReplayTextPolicy::AnswerElseReasoning,
            "lookup{\"q\":1}",
        ),
        (
            "thinkanswer{\"q\":1}",
            Some("answer{\"q\":1}"),
            Some("think"),
            GraphReplayTextPolicy::Flat,
            "thinkanswer{\"q\":1}",
        ),
    ] {
        let mut result = dispatch_result(ReplayTerminalStatus::Completed);
        result.outcome.response_text = flat.into();
        result.outcome.model_response.content = content.map(str::to_string);
        result.outcome.model_response.reasoning = reasoning.map(str::to_string);
        let reply = completed_graph_reply(result.outcome, policy);
        let wire: Value = serde_json::from_slice(reply.wire.as_ref().unwrap()).unwrap();
        assert_eq!(wire["content"], expected);
    }

    let mut responses_fallback = dispatch_result(ReplayTerminalStatus::Completed);
    responses_fallback.outcome.response_text = "abXY".into();
    responses_fallback.outcome.model_response.content = Some("XY".into());
    responses_fallback.outcome.model_response.reasoning = Some("ab".into());
    responses_fallback
        .outcome
        .model_response
        .responses_plain_text_fallback = true;
    let reply = completed_graph_reply(responses_fallback.outcome, GraphReplayTextPolicy::Flat);
    let wire: Value = serde_json::from_slice(reply.wire.as_ref().unwrap()).unwrap();
    assert_eq!(wire["content"], "XY");
}

#[tokio::test(flavor = "current_thread")]
async fn failed_record_delivery_does_not_commit_terminal_accounting() {
    let sink = empty_engine_graph_sink();
    // The fixture's event receiver is already dropped, so publication fails.
    let node = empty_node();
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("trace-record-ordinal"),
    };
    let uuid = Uuid::new_v4();
    let ready = ready_response(&sink, uuid, ReplayTerminalStatus::Completed).await;
    sink.arrivals.set(1);

    let error = sink
        .finish_response_report(
            terminal(&sink, &node, &context, uuid),
            GraphResponseFacts {
                start_ns: 0,
                end_ns: 2,
                terminal: ReplayTerminalStatus::Completed,
                provider_origin: None,
            },
            ready,
            0,
        )
        .unwrap_err();
    assert!(error.to_string().contains("receiver closed"));
    assert_eq!(sink.replay_calls.borrow().len(), 1);
    assert_eq!(sink.terminal_records.get(), 0);
    assert_eq!(sink.profiling_records.get(), 0);
    assert!(sink.verify_finalized_records().is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn overflow_completion_requires_outer_warmup_and_failed_response() {
    for (phase, subphase, status, expected) in [
        (
            Phase::Warmup,
            TraceSubphase::Profiling,
            ReplayTerminalStatus::Failed,
            GraphReplyStatus::TraceCompleted,
        ),
        (
            Phase::Profiling,
            TraceSubphase::Warmup,
            ReplayTerminalStatus::Failed,
            GraphReplyStatus::Failed,
        ),
        (
            Phase::Warmup,
            TraceSubphase::Profiling,
            ReplayTerminalStatus::Canceled,
            GraphReplyStatus::Cancelled,
        ),
    ] {
        let mut sink = empty_engine_graph_sink();
        sink.phase = phase;
        sink.context_overflow_substrings = Arc::from(vec!["context window overflow".into()]);
        let (sender, mut receiver) = mpsc::unbounded_channel();
        sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
        let node = empty_node();
        let context = GraphDispatchContext {
            phase,
            trace_subphase: subphase,
            trace_instance: TraceInstanceId::new("trace-record-ordinal"),
        };
        let uuid = Uuid::new_v4();
        configure_terminal_runtime(
            &mut sink,
            uuid,
            status,
            Some(ErrorDetails::http(400, "context window overflow")),
            None,
        );
        let sink = sink.into_owned();
        let reply = operation_reply(&sink, &node, &context).await.unwrap();
        assert_eq!(reply.status, expected);
        if subphase == TraceSubphase::Profiling {
            let record = next_record(&mut receiver);
            assert_eq!(
                record.ingest.context_overflow_skip,
                status == ReplayTerminalStatus::Failed
            );
            assert!(
                record.raw.is_none(),
                "classification must not enable raw capture"
            );
        } else {
            assert!(receiver.try_recv().is_err());
            assert!(sink.replay_calls.borrow().is_empty());
            assert!(sink.replay_warmup.borrow().is_some());
        }
        sink.verify_finalized_records().unwrap();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn warmup_dispatch_fault_keeps_primary_error_without_response_capture() {
    let mut sink = empty_engine_graph_sink();
    sink.phase = Phase::Warmup;
    let node = empty_node();
    let context = GraphDispatchContext {
        phase: Phase::Warmup,
        trace_subphase: TraceSubphase::Warmup,
        trace_instance: TraceInstanceId::new("trace-record-ordinal"),
    };
    let uuid = Uuid::new_v4();
    configure_terminal_runtime(
        &mut sink,
        uuid,
        ReplayTerminalStatus::Failed,
        None,
        Some("original dispatch fault"),
    );
    let sink = sink.into_owned();
    let error = operation_reply(&sink, &node, &context).await.unwrap_err();
    assert_eq!(error.to_string(), "original dispatch fault");
    assert!(sink.replay_calls.borrow().is_empty());
    assert!(sink.replay_warmup.borrow().is_none());
    sink.verify_finalized_records().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn unauthorized_graph_text_revokes_output_before_acceptance_or_fanout() {
    use crate::kernel::output_worker::OutputWorker;
    use crate::kernel::selected_outputs::SelectedOutputCapture;
    use aiperf_core::fsio::results_root::PreparedResultsRoot;
    use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
    use aiperf_results::records::selected_outputs::FragmentPresence;

    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let handle = output.handle();
    let selected = SelectedOutputCapture::prepare(
        Some(Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap())),
        &aiperf_core::protocol::protocol_dto::ArtifactSpec {
            profile_contract: Some(ProfileArtifactContract::AgentX1_0_12),
            outputs_path: Some("outputs.json".into()),
            ..Default::default()
        },
        None,
        MetricsConfig::default(),
        true,
        FragmentPresence::Present,
        handle.clone(),
    )
    .unwrap()
    .unwrap();
    let mut sink = empty_engine_graph_sink();
    sink.selected_outputs = Some(selected.clone());
    let (sender, mut receiver) = mpsc::unbounded_channel();
    sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
    let node = empty_node();
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("restricted-trace"),
    };
    let uuid = Uuid::new_v4();
    let ready = ready_response(&sink, uuid, ReplayTerminalStatus::Completed).await;
    sink.arrivals.set(1);
    let mut terminal = terminal(&sink, &node, &context, uuid);
    terminal.selected_text_authorized = false;
    let error = sink
        .finish_response_report(
            terminal,
            GraphResponseFacts {
                start_ns: 0,
                end_ns: 2,
                terminal: ReplayTerminalStatus::Completed,
                provider_origin: None,
            },
            ready,
            0,
        )
        .unwrap_err();
    assert!(error.to_string().contains("not authorized"));
    assert!(receiver.try_recv().is_err());
    assert_eq!(sink.terminal_records.get(), 0);
    assert!(sink.replay_calls.borrow().is_empty());
    assert_eq!(handle.backlog().pending_records, 0);
    assert!(handle.failures().borrow().is_some());
    let pending = selected.close_shard().unwrap();
    assert!(pending.drain().await.is_err());
    assert!(selected.finish().await.is_err());
    assert!(!dir.path().join("outputs.json").exists());
    assert!(output.shutdown().await.is_err());
}
