// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-side construction of a dialect-bound graph executor for a
//! streaming run that opted into genuine graph-driven dispatch.
//!
//! The extension transaction itself is `aiperf-workloads`: the
//! [`aiperf_workloads::graph::executor::TraceExecutor`] validates, admits and
//! catch-up schedules each window delta or rejects it leaving state unchanged,
//! and the streaming session publishes accepted-node metadata only after that
//! admission (`aiperf_workloads::streaming::graph_dispatch`). This module is the
//! engine's live binding of that seam: it builds the executor, implements the
//! request sink and owns the report lifecycle. Dispatch runs through the
//! product's own [`GraphEndpointRuntime`] seam ([`StreamingGraphEndpointSink`])
//! — the same prepared-endpoint, dialect-bound, retry/SSL/session-header-aware
//! path the non-streaming graph workload uses — on the same `LocalSet` the
//! streaming pipeline itself runs on; `Handle::spawn` is a plain
//! `tokio::task::spawn_local` call, so no nested driver is needed here. A
//! streaming source does not have a complete `GraphRecord` up front, so the
//! executor built here starts from an empty
//! [`aiperf_core::model::graph::model::GraphRecord`] and grows through
//! `TraceExecutor::extend_window` as each session-program window discovers new
//! nodes, edges, and channels. The returned lifecycle guard owns physical graph
//! retirement and native report sealing after source seal; pipeline completion
//! alone does not satisfy either boundary.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
#[cfg(test)]
use bytes::Bytes;

use aiperf_core::clock::driver::Handle;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::SegmentStore;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::dataset::DatasetError;
use {
    aiperf_core::model::exchange::wire::OpenAiChatMessage,
    aiperf_core::model::exchange::wire::WireMessage,
};
use {
    aiperf_core::model::graph::model::ChannelSpec,
    aiperf_core::model::graph::model::ExecutableGraphNode,
    aiperf_core::model::graph::model::GraphRecord, aiperf_core::model::graph::model::LlmNode,
    aiperf_core::model::graph::model::StaticEdge, aiperf_core::model::graph::model::TraceRecord,
};
use {aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase};
use {
    aiperf_workloads::graph::executor::ExecutorFlags,
    aiperf_workloads::graph::executor::TraceExecutor,
};
use {
    aiperf_workloads::graph::materialize::GraphPrompt,
    aiperf_workloads::graph::materialize::GraphRequestMaterializationError,
    aiperf_workloads::graph::materialize::MaterializedGraphRequest,
    aiperf_workloads::graph::materialize::PromptMaterializer,
    aiperf_workloads::graph::materialize::SegmentItemsMaterializer,
};
use {
    aiperf_workloads::graph::sink::GraphDispatchContext,
    aiperf_workloads::graph::sink::GraphDispatchOptions, aiperf_workloads::graph::sink::GraphReply,
    aiperf_workloads::graph::sink::GraphSink, aiperf_workloads::graph::sink::TraceInstanceId,
    aiperf_workloads::graph::sink::TraceSubphase,
};

use crate::graph::execution::completed_graph_reply;
use crate::graph::execution::report_tasks::GraphTraceReports;
use aiperf_core::request_execution::dispatch::PreparedTurn;
use aiperf_workloads::input::graph_input::CacheBustTarget;
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use tokio_util::sync::CancellationToken;
use {
    crate::graph::execution::GraphEndpointRequest, crate::graph::execution::GraphEndpointRuntime,
    crate::graph::execution::materialized_graph_messages_turn,
    crate::graph::execution::metadata_string, crate::graph::execution::metadata_u64,
};
use {
    crate::graph::execution::operation::GraphOperationWaiter,
    crate::graph::execution::operation::GraphPreparedDispatch,
    crate::graph::execution::operation::GraphRequestReport,
};
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::PreparedGrpcDispatch,
    aiperf_core::request_execution::dispatch::ReportDemand,
};
use {
    aiperf_workloads::streaming::graph_dispatch::GraphNodeMetadataCache,
    aiperf_workloads::streaming::graph_dispatch::GraphWindowError,
    aiperf_workloads::streaming::graph_dispatch::GraphWindowSink,
};

/// Default generation cap handed to nodes whose graph program does not author
/// one explicitly. Matches the flat dispatch path's `--output-tokens-mean`
/// absence handling: bounded but generous, so a streaming graph-dispatch run
/// never issues an effectively unbounded generation request.
const DEFAULT_MAX_TOKENS: usize = 1024;

/// [`PromptMaterializer`] adapter over the streaming host's growing,
/// non-`Sync` segment builder.
///
/// Window admission pins the builder's current immutable snapshot and reserves
/// its program cursor. Node dispatch borrows that prepared materializer, without
/// freezing layers or rebuilding traversal state per request. The host builder
/// remains worker-local and may grow between admitted windows.
struct StreamingGraphMaterializer {
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    prepared: RefCell<Option<PreparedStreamingGraph>>,
    preparation_error: RefCell<Option<String>>,
}

struct PreparedStreamingGraph {
    programs: std::sync::Arc<aiperf_core::segment_store::program::ProgramArena>,
    channels: std::sync::Arc<Vec<String>>,
    materializer: SegmentItemsMaterializer,
}

impl PromptMaterializer for StreamingGraphMaterializer {
    fn prepare_graph(&self, graph: &GraphRecord) {
        let pair = match self
            .builder
            .borrow_mut()
            .freeze_with_programs(&mut self.programs.borrow_mut())
        {
            Ok(pair) => pair,
            Err(error) => {
                *self.prepared.borrow_mut() = None;
                *self.preparation_error.borrow_mut() = Some(error.to_string());
                return;
            }
        };
        if let Err(error) = graph.programs.validate(pair.store.as_ref()) {
            *self.prepared.borrow_mut() = None;
            *self.preparation_error.borrow_mut() = Some(error.to_string());
            return;
        }
        *self.preparation_error.borrow_mut() = None;
        let snapshot = pair.store;
        let materializer =
            SegmentItemsMaterializer::new(snapshot as std::sync::Arc<dyn SegmentStore>);
        // A window publishes a fresh arena over the same append-only program
        // layers, so carry the previous window's fragment classification into
        // this window's materializer instead of re-walking every ancestor chain
        // and re-parsing every earlier turn's wires. The successor's own
        // admission discards it if the arena is not a successor after all.
        if let Some(previous) = self.prepared.borrow().as_ref() {
            previous
                .materializer
                .transfer_fragment_memo_to(&materializer);
        }
        materializer.prepare_graph(graph);
        *self.prepared.borrow_mut() = Some(PreparedStreamingGraph {
            programs: graph.programs.clone(),
            channels: graph.program_channels.clone(),
            materializer,
        });
    }

    fn build(
        &self,
        graph: &GraphRecord,
        node: &LlmNode,
        inputs: aiperf_workloads::graph::channel_store::ChannelSnapshot,
    ) -> Result<GraphPrompt, DatasetError> {
        if let Some(error) = self.preparation_error.borrow().as_ref() {
            return Err(DatasetError::InvalidWire(error.clone()));
        }
        let prepared = self.prepared.borrow();
        let prepared = prepared.as_ref().ok_or_else(|| {
            DatasetError::InvalidWire("streaming graph prompt catalog was not admitted".into())
        })?;
        if !std::sync::Arc::ptr_eq(&prepared.programs, &graph.programs)
            || !std::sync::Arc::ptr_eq(&prepared.channels, &graph.program_channels)
        {
            return Err(DatasetError::InvalidWire(
                "streaming graph prompt catalog does not match its admitted snapshot".into(),
            ));
        }
        prepared.materializer.build(graph, node, inputs)
    }

    fn materialize_request(
        &self,
        node: &LlmNode,
        messages: GraphPrompt,
    ) -> Result<MaterializedGraphRequest, GraphRequestMaterializationError> {
        let prepared = self.prepared.borrow();
        prepared
            .as_ref()
            .ok_or_else(|| {
                GraphRequestMaterializationError(
                    "streaming graph prompt catalog was not admitted".into(),
                )
            })?
            .materializer
            .materialize_request(node, messages)
    }
}

/// The streaming run's live [`GraphSink`], dispatching every graph-owned node
/// through the product's prepared-endpoint [`GraphEndpointRuntime`] seam.
///
/// Deliberately narrower than `EngineGraphSink`
/// (`graph/execution.rs`), whose dispatch sequence this mirrors:
/// there is no cache-bust marker, no warmup subphase, no tool dispatch, and no
/// terminal-node invariant counter. `StreamingGraphMaterializer` already
/// produces a fully self-describing `MaterializedGraphRequest` per node, and
/// streaming closes execution through physical `Handle::wait_idle()`, then
/// seals its retained native report cohort before final evidence extraction.
///
/// One instance serves the whole run, not one per concurrent trace, so
/// per-dispatch identity is sourced from node metadata rather than from sink
/// state: `trace_id` comes from the node's `"conversation_id"` (the recorded
/// `chain_id`), never from `GraphDispatchContext::trace_instance`, which is one
/// run-wide value and would collapse every concurrent conversation onto a
/// single session-affinity identity.
pub struct StreamingGraphEndpointSink {
    run_seed: u64,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    nodes: GraphNodeMetadataCache,
    observer: Rc<NativeMetricsObserver>,
    reports: Rc<GraphTraceReports>,
    control_policy: OperationControlPolicy,
    /// Run-resolved model, used when a node authors none.
    model: String,
    /// Identity used when a node carries no `"conversation_id"` metadata.
    fallback_trace_id: String,
    default_max_tokens: usize,
    run_origin_ns: i64,
}

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for StreamingGraphEndpointSink {
    async fn dispatch(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.dispatch_request_with_context(
            node_id,
            MaterializedGraphRequest {
                token_ids: None,
                prompt: messages,
                current_turn_messages: None,
                uses_raw_messages: false,
                tools: None,
                model: None,
                additional_body: None,
                max_tokens,
                streaming: true,
            },
            &GraphDispatchContext {
                phase: Phase::Profiling,
                trace_subphase: TraceSubphase::Profiling,
                trace_instance: TraceInstanceId::new(self.fallback_trace_id.clone()),
            },
            GraphDispatchOptions::default(),
            on_first_token,
        )
        .await
    }

    async fn dispatch_request_with_context(
        &self,
        node_id: &str,
        request: MaterializedGraphRequest,
        _context: &GraphDispatchContext,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        let MaterializedGraphRequest {
            token_ids: _,
            prompt,
            current_turn_messages,
            uses_raw_messages,
            tools,
            model: model_override,
            additional_body,
            max_tokens,
            streaming,
        } = request;
        let node =
            self.nodes.borrow().get(node_id).cloned().ok_or_else(|| {
                anyhow!("streaming graph node {node_id:?} has no cached metadata")
            })?;
        let model = model_override
            .or_else(|| metadata_string(&node, "model").map(str::to_string))
            .unwrap_or_else(|| self.model.clone());
        // Streaming graph dispatch never rewrites message content (no cache-bust
        // marker, no warmup system prepend), so the already-serialized message
        // wires splice through `Turn.lowered` verbatim; the selected dialect's
        // replay-unsafe-item policy is applied by the helper when it filters.
        let turn = if uses_raw_messages {
            materialized_graph_messages_turn(
                node_id,
                &prompt,
                true,
                self.endpoint_runtime.filters_replay_unsafe_output_items(),
                None,
                CacheBustTarget::None,
            )?
        } else {
            aiperf_core::endpoints::models::Turn::default()
        };
        let turn = aiperf_core::endpoints::models::Turn {
            model: Some(model.clone()),
            max_tokens: max_tokens
                .map(u32::try_from)
                .transpose()
                .map_err(|error| anyhow!("graph max_tokens exceeds u32: {error}"))?,
            raw_tools: tools
                .as_deref()
                .map(serde_json::from_slice)
                .transpose()
                .map_err(|error| anyhow!("decoding typed graph tools: {error}"))?,
            extra_body: additional_body
                .as_deref()
                .map(serde_json::from_slice)
                .transpose()
                .map_err(|error| anyhow!("decoding typed graph additional body: {error}"))?,
            ..turn
        };
        // The recorded per-conversation identity, not the run-wide trace
        // instance: this flows onto `Request.x_correlation_id` and from there
        // into the default `X-Session-Affinity` header, so two concurrent
        // conversations must not share it.
        let trace_id = metadata_string(&node, "conversation_id")
            .unwrap_or(self.fallback_trace_id.as_str())
            .to_owned();
        let max_output_tokens = max_tokens.unwrap_or(self.default_max_tokens);
        // A later window can extend this conversation. Streaming refinement
        // keeps its binding until the native run's graph/report owners retire,
        // rather than treating the currently visible node as a terminal turn.
        let dispatch = self.endpoint_runtime.materialize(
            GraphEndpointRequest::new(
                aiperf_workloads::graph::request_identity::streaming_node_id(
                    self.run_seed,
                    metadata_string(&node, "conversation_id").unwrap_or("streaming"),
                    node_id,
                )
                .inspect_err(|error| self.reports.record_identity_failure(error))?,
                model.clone(),
                turn,
                streaming,
                max_output_tokens,
                trace_id.clone(),
                Phase::Profiling,
            )
            .with_program_prompt((!uses_raw_messages).then_some(prompt))
            .with_current_turn_messages(current_turn_messages)
            .with_streaming_source()
            .with_authored_input_tokens(metadata_u64(&node, "input_tokens"))
            .with_cancel_after_ns(options.cancel_after_ns),
        )?;
        let (transport, request, endpoint, input_tokens, grpc_operation) = dispatch.into_parts();
        let uuid = request.uuid;
        let registration = self.reports.register(uuid)?;
        let pending = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            self.control_policy.clone(),
        );
        // `dispatch_collect` drives `on_admit`/`on_token`/`on_terminal`, but all
        // three are no-ops until `on_arrival` creates the request's slot, and it
        // never calls `on_arrival` itself — that is the caller's job.
        let arrival_ns = self.clock.now_ns().saturating_sub(self.run_origin_ns);
        self.observer.register_metadata(
            uuid,
            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                dimensions: transport.inference_dimensions(&request),
                client_input_tokens: Some(input_tokens),
                ..Default::default()
            },
        );
        self.observer.on_arrival(
            uuid,
            arrival_ns,
            input_tokens
                .map(|count| usize::try_from(count).unwrap_or(usize::MAX))
                .unwrap_or_default(),
            max_output_tokens,
        );
        let turn = PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: trace_id.clone(),
            // Branch-scoped Responses continuation keys, mirroring the
            // collected-record graph sink.
            responses_continuation_keys: metadata_string(&node, "lineage_session").map(|session| {
                aiperf_core::request_execution::dispatch::ResponsesContinuationKeys {
                    session: format!("{}:{session}", trace_id),
                    fork_parent: (metadata_string(&node, "lineage_mode") == Some("fork"))
                        .then(|| metadata_string(&node, "lineage_parent"))
                        .flatten()
                        .map(|parent| format!("{}:{parent}", trace_id)),
                }
            }),
            request,
            model,
            endpoint,
            endpoint_aware: true,
            allows_response_chaining: true,
            data_policy: TurnDataPolicy::ordinary(),
            // Graph nodes are dispatched directly, never routed as credits.
            deferred: None,
        };
        let dispatch = match grpc_operation {
            Some(operation) => {
                GraphPreparedDispatch::Grpc(Box::new(PreparedGrpcDispatch::new(turn, operation)))
            }
            None => GraphPreparedDispatch::Http(Box::new(turn)),
        };
        let replay_text_policy = dispatch.replay_text_policy();
        let observer = self.observer.clone();
        let clock = self.clock.clone();
        let run_origin_ns = self.run_origin_ns;
        let cancellation = CancellationToken::new();
        let _waiter = GraphOperationWaiter(cancellation.clone());
        let (first, mut first_received) = tokio::sync::oneshot::channel();
        let (reply, mut execution) = tokio::sync::oneshot::channel();
        let mut report = GraphRequestReport::new(observer.clone(), pending);
        let owned_registration = registration.clone();
        self.reports.spawn(registration, async move {
            use futures::FutureExt;
            let result = std::panic::AssertUnwindSafe(async {
                let first = RefCell::new(Some(first));
                let first = |_: i64| {
                    if let Some(first) = first.borrow_mut().take() {
                        let _ = first.send(());
                    }
                };
                let (result, settlement, _) = report
                    .dispatch(
                        dispatch,
                        cancellation,
                        crate::graph::execution::operation::GraphDispatchEnvironment {
                            transport: transport.as_ref(),
                            observer: observer.as_ref(),
                            first: &first,
                            clock: clock.as_ref(),
                            run_origin_ns,
                        },
                    )
                    .await;
                owned_registration.set_retained_bytes(report.pending.retained_bytes());
                owned_registration.operation_finished();
                let result = match result {
                    Ok(collected) => Ok(match collected.outcome.terminal {
                        ReplayTerminalStatus::Completed => {
                            completed_graph_reply(collected.outcome, replay_text_policy)
                        }
                        ReplayTerminalStatus::Canceled => GraphReply::cancelled(),
                        // Same tail classification as the collected-record
                        // graph sink (graph_execution/node_task.rs): a
                        // post-send cancellation settles the record as an
                        // errored RequestCancellationError (499) at the
                        // transport boundary, but the graph resolves the node
                        // as cancelled, never failed — cancellation is neither
                        // errored nor completed.
                        ReplayTerminalStatus::Failed
                            if collected.outcome.model_response.error_kind.as_deref()
                                == Some("cancelled") =>
                        {
                            GraphReply::cancelled()
                        }
                        ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => {
                            GraphReply::failed()
                        }
                    }),
                    Err(_) if settlement.terminal == ReplayTerminalStatus::Canceled => {
                        Ok(GraphReply::cancelled())
                    }
                    Err(error) => Err(error),
                };
                let _ = reply.send(result);
                // Aggregate-only demand reconciles the native row without claiming
                // or draining a row that the accumulator still owns.
                let ready = report.complete(false).await?;
                Ok(ready.receipt)
            })
            .catch_unwind()
            .await
            .unwrap_or(Err(
                aiperf_core::request_execution::dispatch::RequestReportError::TaskPanicked,
            ));
            let reconciled = report.reconcile();
            match (result, reconciled) {
                (Ok(receipt), Ok(())) => Ok(receipt),
                (Err(error), _) | (Ok(_), Err(error)) => Err(error),
            }
        });
        let mut has_first = false;
        loop {
            tokio::select! {
                biased;
                first = &mut first_received, if !has_first => {
                    has_first = true;
                    if first.is_ok() { on_first_token(); }
                }
                result = &mut execution => return result.map_err(|_| anyhow!("streaming graph operation owner lost execution delivery"))?,
            }
        }
    }
}

/// Owns the exact graph's abort, physical retirement and final report cohort.
/// Outer Drop requests abort only; async finish is the acknowledgement boundary.
pub struct StreamingGraphRunGuard {
    context: Rc<aiperf_workloads::graph::context::TraceContext>,
    handle: Handle,
    reports: Rc<GraphTraceReports>,
    is_joined: bool,
}

impl StreamingGraphRunGuard {
    /// Census live UUID registrations. Single-fire graph nodes need no separate
    /// identity history or firing counters after their reports retire.
    pub fn record_identity_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        self.reports.record_memory(tracker);
    }

    fn abort(&self) {
        self.context
            .set_abort(aiperf_workloads::graph::errors::TraceError::Cancelled(
                "streaming graph run stopped".into(),
            ));
    }

    pub fn reports(&self) -> Rc<GraphTraceReports> {
        self.reports.clone()
    }

    /// Inspect the exact graph context retained by this lifecycle owner.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn context_for_probe(&self) -> Rc<aiperf_workloads::graph::context::TraceContext> {
        self.context.clone()
    }

    /// Retain the actual physical graph driver for integration observations.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn handle_for_probe(&self) -> Handle {
        self.handle.clone()
    }

    /// Retain the report cohort independently of dropping this outer owner.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn reports_for_probe(&self) -> StreamingGraphReportsProbe {
        StreamingGraphReportsProbe(self.reports.clone())
    }

    /// Finish every setup/pipeline exit without treating source seal as physical
    /// completion. An already idle graph wins a simultaneous stop notification.
    pub async fn finish(
        &mut self,
        mut result: Result<crate::request::streaming_pipeline::StreamingRunOutcome>,
        mut stop: aiperf_workloads::streaming::source::StreamingStopReceiver,
    ) -> Result<crate::request::streaming_pipeline::StreamingRunOutcome> {
        if result.is_err()
            || result
                .as_ref()
                .is_ok_and(crate::request::streaming_pipeline::StreamingRunOutcome::was_cancelled)
        {
            self.abort();
            self.handle.wait_idle().await;
        } else {
            tokio::select! {
                biased;
                () = self.handle.wait_idle() => {},
                error = self.reports.wait_failure() => {
                    self.abort();
                    self.handle.wait_idle().await;
                    result = Err(anyhow!("streaming graph report processing failed: {error}"));
                }
                _ = stop.stopped() => {
                    self.abort();
                    self.handle.wait_idle().await;
                    if let Ok(outcome) = &mut result {
                        outcome.terminal_reason = crate::request::streaming_pipeline::StreamingTerminalReason::Cancelled;
                    }
                }
            }
        }
        // Graph tasks have retired, including their cancellation-only waiters.
        // Native tasks still own original producer cleanup and count/report work.
        let sealed = self
            .reports
            .seal_reports()
            .await
            .map_err(anyhow::Error::from);
        self.is_joined = true;
        crate::kernel::shutdown::finish_with_shutdown(
            result,
            sealed,
            "streaming graph report finalization",
        )
    }
}

impl Drop for StreamingGraphRunGuard {
    fn drop(&mut self) {
        if !self.is_joined {
            self.abort();
        }
    }
}

/// Timing-free handle to the production report cohort for integration ownership proof.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub struct StreamingGraphReportsProbe(Rc<GraphTraceReports>);

#[cfg(feature = "test-util")]
impl StreamingGraphReportsProbe {
    /// Seal and join the same reports retained by the original lifecycle owner.
    pub async fn seal_reports(
        &self,
    ) -> Result<(), aiperf_core::request_execution::dispatch::RequestReportError> {
        self.0.seal_reports().await
    }
}

/// [`GraphWindowSink`] bound to one concrete `(executor, context)` pair.
///
/// Constructed once by [`build_graph_window_sink`], where the wire dialect is
/// known, then handed to the dialect-agnostic session coordinator as
/// `Rc<dyn GraphWindowSink>`. The executor's `TraceError` travels as the
/// [`GraphWindowError`]'s source.
pub struct BoundGraphWindowSink<M: WireMessage> {
    executor: Rc<TraceExecutor<M>>,
    ctx: Rc<aiperf_workloads::graph::context::TraceContext>,
}

impl<M: WireMessage> BoundGraphWindowSink<M> {
    /// Bind one already-constructed executor and its trace context.
    pub fn new(
        executor: Rc<TraceExecutor<M>>,
        ctx: Rc<aiperf_workloads::graph::context::TraceContext>,
    ) -> Self {
        Self { executor, ctx }
    }
}

impl<M: WireMessage> GraphWindowSink for BoundGraphWindowSink<M> {
    fn extend_window(
        &self,
        new_nodes: BTreeMap<String, ExecutableGraphNode>,
        new_edges: Vec<StaticEdge>,
        new_channel_specs: BTreeMap<String, ChannelSpec>,
        new_producers: BTreeMap<String, i64>,
        programs: std::sync::Arc<aiperf_core::segment_store::program::ProgramArena>,
        program_channels: std::sync::Arc<Vec<String>>,
    ) -> Result<(), GraphWindowError> {
        self.executor
            .extend_window(
                &self.ctx,
                new_nodes,
                new_edges,
                new_channel_specs,
                new_producers,
                programs,
                program_channels,
            )
            .map_err(GraphWindowError::new)
    }
}

/// Everything one graph-dispatch-enabled streaming run needs from
/// [`build_graph_window_sink`].
pub struct PreparedGraphWindowDispatch {
    /// Dialect-erased handle the session coordinator folds each window into.
    pub sink: Rc<dyn GraphWindowSink>,
    /// Abort and physical/report drain authority, retained through setup failures.
    pub lifecycle: StreamingGraphRunGuard,
    /// Node-metadata cache the window-fold call site must populate.
    pub nodes: GraphNodeMetadataCache,
    /// The run's measurement observer, finalized by the caller's report assembly.
    pub observer: Rc<NativeMetricsObserver>,
}

/// Construct a real, dialect-bound `TraceExecutor` + `TraceContext` for a
/// streaming run that opted into graph-driven dispatch, and wrap it as a
/// dialect-erased [`GraphWindowSink`].
///
/// The executor starts from an empty [`GraphRecord`] with no nodes, edges, or
/// entry points; the caller's session coordinator (currently only
/// `streaming_trie`) folds each window's newly discovered structure in
/// through [`GraphWindowSink::extend_window`], which also performs the
/// catch-up scheduling a late-arriving edge from an already-completed
/// predecessor needs (see `TraceExecutor::extend_window`'s doc comment).
///
/// Dispatch goes through [`StreamingGraphEndpointSink`] over the already
/// prepared `endpoint_runtime`, so the run gets the product's dialect,
/// retry/SSL, and session-header handling rather than a hand-built HTTP
/// binding.
///
/// The returned [`PreparedGraphWindowDispatch::nodes`] cache must be populated
/// by the same call site that folds a window, transactionally with the accepted
/// delta: the sink reads authored input tokens and the per-conversation identity
/// from it, and a node missing from the cache fails its dispatch.
///
/// `request_limit` is the run-wide wire-request cap shared by every discovered
/// node. Exhaustion truncates unscheduled work without cancelling requests
/// already admitted; `None` preserves source-seal-bounded dispatch.
///
/// [`PreparedGraphWindowDispatch::lifecycle`] retains the exact context, handle
/// and report cohort before downstream setup can fail. The caller passes its
/// setup/pipeline result to async finish before propagating errors or extracting
/// measurements. Source seal is not physical or report completion; stop/error
/// paths abort and join, while an outer Drop only requests cancellation.
#[allow(clippy::too_many_arguments)]
pub fn build_graph_window_sink(
    clock: Rc<dyn aiperf_core::clock::Clock>,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    model: &str,
    run: StreamRunIdentity,
    run_seed: u64,
    request_limit: Option<u64>,
) -> Result<PreparedGraphWindowDispatch> {
    let start_ns = clock.now_ns();
    let observer = Rc::new(NativeMetricsObserver::new_aggregate_only(
        clock.clone(),
        start_ns,
        MetricsConfig::default(),
    ));
    let nodes: GraphNodeMetadataCache = Rc::new(RefCell::new(BTreeMap::new()));
    let trace_id = format!("streaming/{:?}", run.logical_replay_run());
    let reports = Rc::new(GraphTraceReports::for_single_fire_nodes());
    let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(StreamingGraphEndpointSink {
        run_seed,
        clock: clock.clone(),
        endpoint_runtime,
        nodes: nodes.clone(),
        observer: observer.clone(),
        reports: reports.clone(),
        control_policy: OperationControlPolicy {
            context_overflow_substrings:
                aiperf_workloads::agentx::scenario::context_overflow_substrings_from_environment()
                    .into(),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
        model: model.to_owned(),
        fallback_trace_id: trace_id.clone(),
        default_max_tokens: DEFAULT_MAX_TOKENS,
        run_origin_ns: start_ns,
    });
    let materializer: Rc<dyn PromptMaterializer> = Rc::new(StreamingGraphMaterializer {
        builder,
        programs,
        prepared: RefCell::new(None),
        preparation_error: RefCell::new(None),
    });
    let handle = Handle::new(clock);
    let node_policy: Rc<dyn aiperf_workloads::graph::policy::NodeDispatchPolicy> =
        match request_limit {
            Some(limit) => Rc::new(
                aiperf_workloads::graph::policy::RequestBudgetNodePolicy::new(
                    aiperf_workloads::graph::policy::GraphRequestBudget::new(limit),
                    aiperf_workloads::graph::policy::DagChildTruncationLedger::default(),
                ),
            ),
            None => Rc::new(aiperf_workloads::graph::policy::NoopNodeDispatchPolicy),
        };
    let executor = TraceExecutor::new_with_policies(
        Rc::new(GraphRecord::default()),
        materializer,
        sink,
        node_policy,
        Rc::new(aiperf_workloads::graph::policy::ResilientNodeFailurePolicy),
        handle.clone(),
        ExecutorFlags::default(),
    )
    .map_err(|error| anyhow!("constructing the streaming graph-dispatch executor: {error}"))?;
    let ctx = executor
        .build_context(TraceRecord {
            id: trace_id,
            graph_ref: None,
            initial_state: BTreeMap::new(),
        })
        .map_err(|error| anyhow!("building the streaming graph-dispatch trace context: {error}"))?;
    let lifecycle = StreamingGraphRunGuard {
        context: ctx.clone(),
        handle,
        reports,
        is_joined: false,
    };
    executor.schedule_entries(&ctx);
    Ok(PreparedGraphWindowDispatch {
        sink: Rc::new(BoundGraphWindowSink::new(executor, ctx)),
        lifecycle,
        nodes,
        observer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };

    #[test]
    fn window_admission_refreshes_the_pin_without_borrowing_the_writer_at_dispatch() {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let materializer = StreamingGraphMaterializer {
            builder: builder.clone(),
            programs: programs.clone(),
            prepared: RefCell::new(None),
            preparation_error: RefCell::new(None),
        };
        let first_wire = Bytes::from_static(br#"{"role":"user","content":"first"}"#);
        let first = builder.borrow_mut().intern_raw(&first_wire).unwrap();
        let first_program = {
            let store = builder.borrow();
            programs
                .borrow_mut()
                .node(
                    None,
                    &[PromptItem::Seg(ByteView::new(&*store, first).unwrap())],
                    0,
                    0,
                    &*store,
                )
                .unwrap()
        };
        let graph = GraphRecord {
            programs: Arc::new(programs.borrow().arena().clone()),
            ..GraphRecord::default()
        };
        let node: LlmNode =
            serde_json::from_value(serde_json::json!({"output":"out","program":first_program}))
                .unwrap();
        assert!(materializer.build(&graph, &node, BTreeMap::new()).is_err());
        materializer.prepare_graph(&graph);
        let writer_pin = builder.borrow();
        let first_prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let first_array = first_prompt.message_array().unwrap();
        assert_eq!(
            first_array,
            Bytes::from_static(br#"[{"role":"user","content":"first"}]"#)
        );
        drop(writer_pin);

        let second_wire = Bytes::from_static(br#"{"role":"user","content":"second"}"#);
        let second = builder.borrow_mut().intern_raw(&second_wire).unwrap();
        let second_program = {
            let store = builder.borrow();
            programs
                .borrow_mut()
                .node(
                    Some(first_program),
                    &[PromptItem::Seg(ByteView::new(&*store, second).unwrap())],
                    0,
                    0,
                    &*store,
                )
                .unwrap()
        };
        let next_graph = GraphRecord {
            programs: builder
                .borrow_mut()
                .freeze_with_programs(&mut programs.borrow_mut())
                .unwrap()
                .programs,
            ..GraphRecord::default()
        };
        let next_node: LlmNode =
            serde_json::from_value(serde_json::json!({"output":"out","program":second_program}))
                .unwrap();
        assert!(
            materializer
                .build(&next_graph, &next_node, BTreeMap::new())
                .is_err()
        );
        materializer.prepare_graph(&next_graph);
        let _writer_pin = builder.borrow();
        assert_eq!(
            materializer
                .build(&next_graph, &next_node, BTreeMap::new())
                .unwrap()
                .message_array()
                .unwrap(),
            Bytes::from_static(
                br#"[{"role":"user","content":"first"},{"role":"user","content":"second"}]"#
            )
        );
        assert_eq!(first_prompt.message_array().unwrap(), first_array);
    }

    #[derive(Clone)]
    struct ScriptedReply {
        response_text: &'static str,
        content: Option<&'static str>,
        reasoning: Option<&'static str>,
    }

    /// Scripted transport returning either a normalized completed reply or a
    /// failed record carrying the supplied post-cancel/post-500 error kind.
    struct ScriptedTerminalDispatcher {
        inner: Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>,
        error_kind: Option<&'static str>,
        completed: Option<ScriptedReply>,
    }

    #[async_trait(?Send)]
    impl aiperf_core::request_execution::dispatch::Dispatcher for ScriptedTerminalDispatcher {
        async fn dispatch_collect(
            &self,
            turn: PreparedTurn,
            observer: &dyn RequestObserver,
            _on_first_token: &dyn Fn(i64),
            report: &mut PendingRequestReport,
        ) -> Result<aiperf_core::request_execution::dispatch::DispatchResult> {
            use aiperf_core::model::exchange::measure::ErrorDetails;
            use aiperf_core::model::exchange::measure::observe::CompletionError;
            use aiperf_core::model::exchange::measure::observe::ModelResponseMetadata;
            use aiperf_core::model::exchange::measure::observe::TurnDispatchOutcome;
            use {
                aiperf_core::request_execution::dispatch::DispatchResult,
                aiperf_core::request_execution::dispatch::OperationSettlement,
                aiperf_core::request_execution::dispatch::ReportResponseCapture,
            };

            observer.on_admit(turn.request.uuid, 0, 0);
            if let Some(reply) = &self.completed {
                let result = DispatchResult {
                    outcome: TurnDispatchOutcome {
                        completion_error: CompletionError::Absent,
                        start_ns: 0,
                        end_ns: 2,
                        last_content_ns: Some(1),
                        terminal: ReplayTerminalStatus::Completed,
                        response_text: reply.response_text.into(),
                        model_response: ModelResponseMetadata {
                            content: reply.content.map(str::to_string),
                            reasoning: reply.reasoning.map(str::to_string),
                            ..Default::default()
                        },
                        chat_capture: None,
                        prompt_tokens: Some(1),
                        completion_tokens: Some(2),
                        http: Default::default(),
                    },
                    grpc_commit: None,
                    provider_origin: None,
                };
                report
                    .capture_response(ReportResponseCapture {
                        flat_response_text: result.outcome.response_text.clone(),
                        model_response: result.outcome.model_response.clone(),
                    })
                    .unwrap();
                report.native_response = Some(
                    aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata {
                        start_ns: Some(0),
                        end_ns: Some(2),
                        last_content_ns: Some(1),
                        prompt_tokens: Some(1),
                        completion_tokens: Some(2),
                        ..Default::default()
                    },
                );
                report.freeze_control(None).unwrap();
                report
                    .freeze_settlement(OperationSettlement {
                        terminal: ReplayTerminalStatus::Completed,
                        at_ns: 2,
                    })
                    .unwrap();
                observer.on_response_settled(turn.request.uuid);
                return Ok(result);
            }
            let error = self.error_kind.map(|kind| match kind {
                "cancelled" => ErrorDetails::cancelled("scripted post-send cancellation"),
                _ => ErrorDetails::http(500, "scripted server failure"),
            });
            let result = DispatchResult {
                outcome: TurnDispatchOutcome {
                    completion_error: CompletionError::from_error_presence(true),
                    start_ns: 0,
                    end_ns: 2,
                    last_content_ns: None,
                    terminal: ReplayTerminalStatus::Failed,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata {
                        error_kind: self.error_kind.map(str::to_string),
                        ..Default::default()
                    },
                    chat_capture: None,
                    prompt_tokens: Some(1),
                    completion_tokens: Some(2),
                    http: Default::default(),
                },
                grpc_commit: None,
                provider_origin: None,
            };
            report
                .capture_response(ReportResponseCapture {
                    flat_response_text: result.outcome.response_text.clone(),
                    model_response: result.outcome.model_response.clone(),
                })
                .unwrap();
            report.native_response = Some(
                aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata {
                    start_ns: Some(0),
                    end_ns: Some(2),
                    last_content_ns: None,
                    prompt_tokens: Some(1),
                    completion_tokens: Some(2),
                    ..Default::default()
                },
            );
            report.freeze_control(error.as_ref()).unwrap();
            report.error_details = error;
            report
                .freeze_settlement(OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: 2,
                })
                .unwrap();
            observer.on_response_settled(turn.request.uuid);
            Ok(result)
        }

        fn inference_dimensions(
            &self,
            request: &aiperf_core::request_execution::dispatch::Request,
        ) -> aiperf_core::model::metrics::ModelEndpoint {
            self.inner.inference_dimensions(request)
        }
    }

    /// A post-send policy cancellation settles the record as an errored
    /// RequestCancellationError (499) at the transport boundary; the streaming
    /// reply tail must still resolve the node as cancelled — and must not
    /// absorb a real failure. The scripted dispatcher stands in for the
    /// transport at the exact post-cancel/post-500 settlement state.
    #[tokio::test(flavor = "current_thread")]
    async fn post_send_policy_cancel_resolves_cancelled_and_http_failure_stays_failed() {
        use crate::graph::execution::GraphEndpointRuntimeFactory;
        use aiperf_workloads::graph::errors::TraceError;
        use aiperf_workloads::timing::BernoulliFixedDelay;
        use {
            aiperf_core::model::graph::model::ChannelSpec,
            aiperf_core::model::graph::model::ExecutableGraphNode,
            aiperf_core::model::graph::model::START_NODE_ID,
            aiperf_core::model::graph::model::StaticEdge,
        };
        use {
            aiperf_workloads::graph::policy::AbortTraceNodeFailurePolicy,
            aiperf_workloads::graph::policy::CancellationNodePolicy,
            aiperf_workloads::graph::policy::NodeDispatchPolicy,
            aiperf_workloads::graph::policy::NoopNodeDispatchPolicy,
        };

        tokio::task::LocalSet::new()
            .run_until(async {
                for (policy_cancel, expect_cancelled) in [(true, true), (false, false)] {
                    let clock: Rc<dyn aiperf_core::clock::Clock> =
                        Rc::new(aiperf_core::clock::SimClock::new());
                    let factory =
                        crate::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory::new(
                            aiperf_core::endpoints::EndpointRegistry::builtin().unwrap(),
                            Arc::new(vec![aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                                profile_id: "default".into(),
                                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
                                config: aiperf_core::endpoints::RawEndpointConfig {
                                    urls: vec!["http://127.0.0.1:1".into()],
                                    ..Default::default()
                                },
                                connection_reuse:
                                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
                                client: Default::default(),
                                session_header: None,
                            }]),
                            Some(aiperf_core::request_execution::token_accounting::RecordTokenAccounting::new(
                                Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                                Arc::new(
                                    aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter,
                                ),
                            )),
                            crate::request::transport::dry_run::dry_run_native_execution(
                                &serde_json::from_value::<
                                    crate::request::transport::dry_run::DryRunTransportConfigV2,
                                >(serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0}))
                                .unwrap(),
                            )
                            .unwrap(),
                            None,
                            crate::graph::execution::GraphCaptureSwitches::default(),
                        )
                        .unwrap();
                    let inner = factory.prepare_worker(clock.clone(), 0, "m").unwrap();
                    let error_kind: Option<&'static str> =
                        Some(if policy_cancel { "cancelled" } else { "http_error" });
                    let endpoint_runtime = Rc::new(ScriptedTerminalRuntime {
                        inner,
                        error_kind,
                        completed: None,
                    });
                    let nodes: GraphNodeMetadataCache = Rc::new(RefCell::new(BTreeMap::new()));
                    let sink = Rc::new(StreamingGraphEndpointSink {
                        run_seed: 0,
                        clock: clock.clone(),
                        endpoint_runtime,
                        nodes: nodes.clone(),
                        observer: Rc::new(NativeMetricsObserver::new_aggregate_only(
                            clock.clone(),
                            0,
                            MetricsConfig::default(),
                        )),
                        reports: Rc::new(GraphTraceReports::default()),
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: Arc::from(Vec::<String>::new()),
                            classify_context_overflow:
                                aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                        model: "m".into(),
                        fallback_trace_id: "trace".into(),
                        default_max_tokens: 16,
                        run_origin_ns: 0,
                    });

                    let mut pool = LayeredSegmentBuilder::new();
                    let user_wire = Bytes::from_static(br#"{"role":"user","content":"x"}"#);
                    let user = pool.intern_raw(&user_wire).unwrap();
                    let store = Arc::new(pool.freeze().unwrap());
                    let mut programs = ProgramBuilder::default();
                    let program = programs
                        .node(
                            None,
                            &[PromptItem::Seg(ByteView::new(store.as_ref(), user).unwrap())],
                            0,
                            0,
                            store.as_ref(),
                        )
                        .unwrap();
                    let node: LlmNode = serde_json::from_value(serde_json::json!({
                        "output":"out","program":program,"streaming":true,
                        "metadata":{"conversation_id":"conversation","input_tokens":16}
                    }))
                    .unwrap();
                    nodes.borrow_mut().insert("n0".into(), node.clone());
                    let mut graph = GraphRecord::default();
                    Arc::make_mut(&mut graph.nodes).insert("n0".into(), ExecutableGraphNode::from(node));
                    Arc::make_mut(&mut graph.state).insert("out".into(), ChannelSpec::default());
                    graph.edges.push(StaticEdge {
                        source: START_NODE_ID.into(),
                        target: "n0".into(),
                        delay_after_predecessor_us: None,
                        min_start_delay_us: None,
                        delay_after_predecessor_start_us: None,
                        delay_after_predecessor_first_token_us: None,
                    });
                    graph.programs = programs.finish();
                    let materializer = Rc::new(SegmentItemsMaterializer::new(store));
                    let handle = Handle::new(clock.clone());
                    let policy: Rc<dyn NodeDispatchPolicy> = if policy_cancel {
                        Rc::new(CancellationNodePolicy::new(
                            Box::new(
                                BernoulliFixedDelay::new(
                                    Some(100.0),
                                    0.001,
                                    aiperf_core::rng::RngRoot::new(Some(11)),
                                )
                                .unwrap(),
                            ),
                            aiperf_workloads::timing::Phase::Profiling,
                        ))
                    } else {
                        Rc::new(NoopNodeDispatchPolicy)
                    };
                    let executor = TraceExecutor::new_with_policies_and_dispatch_context(
                        Rc::new(graph),
                        materializer,
                        sink.clone(),
                        policy,
                        Rc::new(AbortTraceNodeFailurePolicy),
                        handle.clone(),
                        ExecutorFlags::default(),
                        Phase::Profiling,
                        TraceSubphase::Profiling,
                    )
                    .unwrap();
                    let context = executor
                        .build_context(TraceRecord {
                            id: "trace".into(),
                            graph_ref: None,
                            initial_state: BTreeMap::new(),
                        })
                        .unwrap();
                    executor.schedule_entries(&context);
                    handle.wait_idle().await;
                    let result = context
                        .abort
                        .borrow()
                        .clone()
                        .map_or_else(|| TraceExecutor::<OpenAiChatMessage>::result(&context), Err);
                    sink.reports.finish_operations().await;
                    if expect_cancelled {
                        assert!(
                            matches!(result, Err(TraceError::Cancelled(_))),
                            "a post-send policy cancellation resolves the trace as cancelled: {result:?}"
                        );
                    } else {
                        let Err(error) = &result else {
                            panic!("a failed record must not complete the trace: {result:?}")
                        };
                        assert!(
                            !matches!(error, TraceError::Cancelled(_)),
                            "a real HTTP failure must not resolve as cancelled: {error:?}"
                        );
                    }
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn completed_replies_use_whole_answer_then_reasoning_at_the_streaming_sink() {
        use crate::graph::execution::GraphEndpointRuntimeFactory;

        tokio::task::LocalSet::new()
            .run_until(async {
                for (completed, expected) in [
                    (
                        ScriptedReply {
                            response_text: "abXY",
                            content: Some("XY"),
                            reasoning: Some("ab"),
                        },
                        "XY",
                    ),
                    (
                        ScriptedReply {
                            response_text: "ab",
                            content: Some(""),
                            reasoning: Some("ab"),
                        },
                        "ab",
                    ),
                ] {
                    let clock: Rc<dyn aiperf_core::clock::Clock> =
                        Rc::new(aiperf_core::clock::SimClock::new());
                    let factory =
                        crate::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory::new(
                            aiperf_core::endpoints::EndpointRegistry::builtin().unwrap(),
                            Arc::new(vec![aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                                profile_id: "default".into(),
                                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
                                config: aiperf_core::endpoints::RawEndpointConfig {
                                    urls: vec!["http://127.0.0.1:1".into()],
                                    ..Default::default()
                                },
                                connection_reuse:
                                    aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
                                client: Default::default(),
                                session_header: None,
                            }]),
                            Some(aiperf_core::request_execution::token_accounting::RecordTokenAccounting::new(
                                Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                                Arc::new(
                                    aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter,
                                ),
                            )),
                            crate::request::transport::dry_run::dry_run_native_execution(
                                &serde_json::from_value::<
                                    crate::request::transport::dry_run::DryRunTransportConfigV2,
                                >(serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0}))
                                .unwrap(),
                            )
                            .unwrap(),
                            None,
                            crate::graph::execution::GraphCaptureSwitches::default(),
                        )
                        .unwrap();
                    let inner = factory.prepare_worker(clock.clone(), 0, "m").unwrap();
                    let endpoint_runtime = Rc::new(ScriptedTerminalRuntime {
                        inner,
                        error_kind: None,
                        completed: Some(completed),
                    });
                    let nodes: GraphNodeMetadataCache = Rc::new(RefCell::new(BTreeMap::new()));
                    let sink = StreamingGraphEndpointSink {
                        run_seed: 0,
                        clock: clock.clone(),
                        endpoint_runtime,
                        nodes: nodes.clone(),
                        observer: Rc::new(NativeMetricsObserver::new_aggregate_only(
                            clock.clone(),
                            0,
                            MetricsConfig::default(),
                        )),
                        reports: Rc::new(GraphTraceReports::for_single_fire_nodes()),
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: Arc::from(Vec::<String>::new()),
                            classify_context_overflow:
                                aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                        model: "m".into(),
                        fallback_trace_id: "trace".into(),
                        default_max_tokens: DEFAULT_MAX_TOKENS,
                        run_origin_ns: 0,
                    };
                    let mut pool = LayeredSegmentBuilder::new();
                    let user_wire = Bytes::from_static(br#"{"role":"user","content":"x"}"#);
                    let user = pool.intern_raw(&user_wire).unwrap();
                    let store = Arc::new(pool.freeze().unwrap());
                    let mut programs = ProgramBuilder::default();
                    let program = programs
                        .node(
                            None,
                            &[PromptItem::Seg(ByteView::new(store.as_ref(), user).unwrap())],
                            0,
                            0,
                            store.as_ref(),
                        )
                        .unwrap();
                    let node: LlmNode = serde_json::from_value(serde_json::json!({
                        "output":"out","program":program,"streaming":true,
                    "metadata":{"conversation_id":"trace"}
                    }))
                    .unwrap();
                    nodes.borrow_mut().insert("n0".into(), node.clone());
                    let graph = GraphRecord {
                        programs: programs.finish(),
                        ..GraphRecord::default()
                    };
                    let prompt = SegmentItemsMaterializer::new(store)
                        .build(&graph, &node, BTreeMap::new())
                        .unwrap();
                    let reply = sink
                        .dispatch("n0", prompt, None, &|| {})
                        .await
                        .unwrap();
                    let wire: serde_json::Value =
                        serde_json::from_slice(reply.wire.as_ref().unwrap()).unwrap();
                    assert_eq!(wire["content"], expected);
                    sink.reports.finish_operations().await;
                }
            })
            .await;
    }

    struct ScriptedTerminalRuntime {
        inner: Rc<dyn GraphEndpointRuntime>,
        error_kind: Option<&'static str>,
        completed: Option<ScriptedReply>,
    }

    impl GraphEndpointRuntime for ScriptedTerminalRuntime {
        fn materialize(
            &self,
            input: GraphEndpointRequest,
        ) -> Result<crate::graph::execution::GraphEndpointDispatch> {
            let dispatch = self.inner.materialize(input)?;
            let (transport, request, endpoint, input_tokens, _) = dispatch.into_parts();
            Ok(crate::graph::execution::GraphEndpointDispatch::new(
                Rc::new(ScriptedTerminalDispatcher {
                    inner: transport,
                    error_kind: self.error_kind,
                    completed: self.completed.clone(),
                }),
                request,
                endpoint,
                input_tokens,
            ))
        }

        fn transport_label(&self) -> &'static str {
            "scripted-terminal"
        }
    }
}
