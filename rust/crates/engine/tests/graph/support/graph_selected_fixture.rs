// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual selected-output owners, interleaved graph transport and shard fixtures.

use crate::graph_integration::graph_wire_fixtures::authored_accounting;
use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::registry::MessageProgramPolicy;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode};
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::metrics::{MetricsConfig, ModelEndpoint, Phase};
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    DispatchResult, Dispatcher, OperationSettlement, PendingRequestReport, PreparedTurn, Request,
    RequestReportError, RequestTokenCounts,
};
use aiperf_core::segment_store::{
    LayeredSegmentBuilder, SegmentStore,
    program::{ProgramBuilder, PromptItem},
};
use aiperf_engine::kernel::selected_outputs::SelectedOutputCapture;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_results::playback::bundle::PlaybackArtifactFailure;
use aiperf_results::records::{selected_outputs::FragmentPresence, writers::OutputsWallClock};
use aiperf_workloads::graph::{
    errors::TraceError,
    execution::{LocalGraphTraceExecutionBackend, TraceCompletion, TracePlacement},
    materialize::SegmentItemsMaterializer,
    policy::NodeDispatchPolicy,
    sink::TraceSubphase,
};
use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::Arc,
};
use tokio::sync::mpsc;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointDispatch,
    aiperf_engine::graph::execution::GraphEndpointRequest,
    aiperf_engine::graph::execution::GraphEndpointRuntime,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    aiperf_engine::graph::phase_runtime::GraphPhaseBackendFactory,
    aiperf_engine::graph::phase_runtime::PreparedGraphPhaseBackend,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::phase_runtime::GraphPhaseBackendConfig,
};
use {
    aiperf_engine::graph::execution::SelectedShardHandoff,
    aiperf_engine::graph::execution::integration_support::GraphSinkProbe,
    aiperf_engine::graph::execution::integration_support::GraphSinkProbeParts,
    aiperf_engine::graph::execution::integration_support::channel_event_sink_for_probe,
    aiperf_engine::graph::execution::integration_support::replace_dispatch_transport_for_probe,
};

/// Fixed epoch so the wall-clock projection is deterministic.
const EPOCH: i64 = 1_700_000_000_000_000_000;

/// One authorized coordinator capture over a fresh rooted artifact directory,
/// mirroring the entrypoint's preparation contract (selected contract +
/// outputs path + existing content-retention authority + retained root).
pub(super) struct TestSelectedCoordinator {
    pub(super) capture: Rc<SelectedOutputCapture>,
    pub(super) output: Option<aiperf_engine::kernel::output_worker::OutputWorker>,
}

impl std::ops::Deref for TestSelectedCoordinator {
    type Target = Rc<SelectedOutputCapture>;

    fn deref(&self) -> &Self::Target {
        &self.capture
    }
}

pub(super) fn wait_output<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

impl TestSelectedCoordinator {
    pub(super) fn absorb(
        &self,
        output: aiperf_engine::kernel::output_worker::DrainedOutput,
    ) -> Result<()> {
        wait_output(self.capture.absorb_shard(output)).map(|_| ())
    }

    pub(super) fn publish(&self) -> Result<Option<()>> {
        wait_output(self.capture.finish()).map(|receipt| receipt.map(|_| ()))
    }
}

impl Drop for TestSelectedCoordinator {
    fn drop(&mut self) {
        let pending = self.capture.close_shard().ok();
        let output = self.output.take().unwrap();
        // Some controls run on a Tokio reactor and others drive SimClock's own
        // runtime. Join test teardown on a separate thread, never nest runtimes.
        std::thread::spawn(move || {
            wait_output(async move {
                if let Some(pending) = pending {
                    let _ = pending.drain().await;
                }
                let _ = output.shutdown().await;
            });
        })
        .join()
        .unwrap();
    }
}

pub(super) fn drain_selected(
    capture: &SelectedOutputCapture,
) -> aiperf_engine::kernel::output_worker::DrainedOutput {
    wait_output(capture.close_shard().unwrap().drain()).unwrap()
}

pub(super) fn selected_coordinator(root: &Arc<PreparedResultsRoot>) -> TestSelectedCoordinator {
    selected_coordinator_with_output(
        root,
        aiperf_engine::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap(),
    )
}

pub(super) fn selected_coordinator_with_output(
    root: &Arc<PreparedResultsRoot>,
    output: aiperf_engine::kernel::output_worker::OutputWorker,
) -> TestSelectedCoordinator {
    let wall_clock =
        OutputsWallClock::at_run_origin(&UtcMonotonicAnchor::new(EPOCH, 0, 0).unwrap(), 0).unwrap();
    let capture = SelectedOutputCapture::prepare(
        Some(root.clone()),
        &ArtifactSpec {
            profile_contract: Some(ProfileArtifactContract::AgentX1_0_12),
            outputs_path: Some(PathBuf::from("outputs.json")),
            ..ArtifactSpec::default()
        },
        Some(wall_clock),
        MetricsConfig::default(),
        true,
        FragmentPresence::Present,
        output.handle(),
    )
    .unwrap()
    .unwrap();
    TestSelectedCoordinator {
        capture,
        output: Some(output),
    }
}

/// Transport that completes every dispatch with an interleaved original flat
/// text ("R1C1R2C2": reasoning, content, reasoning, content in wire order)
/// whose normalized visible/reasoning split ("C1C2"/"R1R2") differs from it,
/// so a join that regrouped the split instead of consuming the original flat
/// text is detectable.
struct InterleavedRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
}

impl GraphEndpointRuntime for InterleavedRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let mut dispatch = self.inner.materialize(input)?;
        let transport = Rc::new(InterleavedDispatcher {
            inner: dispatch.transport().clone(),
        });
        replace_dispatch_transport_for_probe(&mut dispatch, transport);
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct InterleavedDispatcher {
    inner: Rc<dyn Dispatcher>,
}

#[async_trait(?Send)]
impl Dispatcher for InterleavedDispatcher {
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<aiperf_core::request_execution::dispatch::DispatchResult> {
        let mut result = self
            .inner
            .dispatch_collect(turn, observer, on_first_token, report)
            .await?;
        preserve_interleaved_response(&mut result, report);
        Ok(result)
    }

    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> Result<(), RequestReportError> {
        self.inner.finalize_dispatch_report(report, settlement)
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        self.inner.inference_dimensions(request)
    }
}

fn preserve_interleaved_response(result: &mut DispatchResult, report: &mut PendingRequestReport) {
    result.outcome.response_text = "R1C1R2C2".into();
    result.outcome.model_response.content = Some("C1C2".into());
    result.outcome.model_response.reasoning = Some("R1R2".into());
    if let Some(response) = report.response_mut() {
        response.flat_response_text = result.outcome.response_text.clone();
        response.model_response = result.outcome.model_response.clone();
    } else {
        report.latch_report_error(RequestReportError::MissingRequestedResponse);
    }
    let count_error = match &mut report.counts {
        RequestTokenCounts::Pending(counts) => {
            counts.set_response(&result.outcome.model_response).err()
        }
        _ => None,
    };
    if let Some(error) = count_error {
        report.latch_report_error(RequestReportError::TokenCounts(error));
    }
}

pub(super) fn prepared_graph_endpoint_factory() -> PreparedRunnerGraphEndpointRuntimeFactory {
    let transport_config: aiperf_engine::request::transport::dry_run::DryRunTransportConfigV2 =
        serde_json::from_value(serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0})).unwrap();
    let execution = aiperf_engine::request::transport::dry_run::dry_run_native_execution_for_probe(
        &transport_config,
    )
    .unwrap();
    PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            config: RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                ..RawEndpointConfig::default()
            },
            connection_reuse:
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }]),
        authored_accounting(),
        execution,
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap()
}

pub(super) struct DrivenTrace {
    pub(super) records: Vec<CapturedRecord>,
    pub(super) result: Result<(), String>,
    pub(super) playback_failure: Option<PlaybackArtifactFailure>,
}

pub(super) fn drive_flat_trace_on_clock(
    phase: Phase,
    trace_subphase: TraceSubphase,
    selected: Option<Rc<SelectedOutputCapture>>,
    policy: Option<Rc<dyn NodeDispatchPolicy>>,
    playback_budget: Option<aiperf_results::playback::capture::CaptureBudget>,
    clock: Rc<dyn Clock>,
) -> DrivenTrace {
    let records = Rc::new(RefCell::new(Vec::new()));
    let result = Rc::new(RefCell::new(None));
    let outcome = clock.clone().drive(Box::pin({
        let records = records.clone();
        let result = result.clone();
        async move {
            let factory = prepared_graph_endpoint_factory();
            let observer = Rc::new(NativeMetricsObserver::new(
                clock.clone(),
                0,
                MetricsConfig::default(),
            ));
            let worker_runtime = factory
                .prepare_worker(clock.clone(), 0, "test-model")
                .unwrap();
            let endpoint_runtime: Rc<dyn GraphEndpointRuntime> = Rc::new(InterleavedRuntime {
                inner: worker_runtime,
            });
            let mut pool = LayeredSegmentBuilder::new();
            let handle = pool
                .intern_raw(Bytes::from_static(
                    br#"{"role":"user","content":"selected witness"}"#,
                ))
                .unwrap();
            let mut programs = ProgramBuilder::new();
            let root_node = programs
                .node(
                    None,
                    &[PromptItem::Seg(pool.view(handle).unwrap())],
                    1,
                    0,
                    &pool,
                )
                .unwrap();
            let mut node = empty_node();
            node.program = root_node;
            node.max_tokens = Some(1);
            let mut successor = node.clone();
            successor.output = "next-out".into();
            let mut plan = GraphTracePlan {
                graph: GraphRecord {
                    nodes: BTreeMap::from([("same-node".into(), node.into())]).into(),
                    state: BTreeMap::from([("out".into(), Default::default())]).into(),
                    edges: vec![
                        serde_json::from_value(
                            serde_json::json!({"source":"START","target":"same-node"}),
                        )
                        .unwrap(),
                    ],
                    programs: programs.finish(),
                    ..GraphRecord::default()
                },
                trace: aiperf_core::model::graph::model::TraceRecord {
                    id: "selected-trace".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            };
            {
                Arc::make_mut(&mut plan.graph.nodes).insert("next-node".into(), successor.into());
                Arc::make_mut(&mut plan.graph.state).insert("next-out".into(), Default::default());
                plan.graph.edges.push(
                    serde_json::from_value(serde_json::json!({
                        "source":"same-node", "target":"next-node"
                    }))
                    .unwrap(),
                );
            }
            let segments: Arc<dyn aiperf_core::segment_store::SegmentStore> =
                Arc::new(pool.freeze().unwrap());
            let (sender, mut receiver) = mpsc::unbounded_channel();
            let sink = GraphSinkProbe::new(GraphSinkProbeParts {
                clock: clock.clone(),
                endpoint_runtime,
                trace_id: "selected-trace".into(),
                segments,
                observer: observer.clone(),
                request_observer: observer,
                idle_observer: None,
                phase,
                worker_id: 7,
                session_num: 0,
                report_session_num: 0,
                model: "test-model".into(),
                default_max_tokens: 1,
                // The hand-built selected-output probe is not the public
                // authored route, so it leaves the request body untouched.
                bind_default_output_tokens: false,
                run_origin_ns: 0,
                raw_enabled: false,
                selected_outputs: selected,
                events: channel_event_sink_for_probe(sender),
                cache_bust_marker: None,
                cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
                context_overflow_substrings: Arc::from(Vec::<String>::new()),
            });
            if let Some(budget) = playback_budget {
                sink.attach_playback_capture(budget).unwrap();
            }
            let local = LocalGraphTraceExecutionBackend::new(
                clock.clone(),
                Rc::new(SegmentItemsMaterializer::new(sink.segments())),
                sink.sink(),
            );
            let local = match policy {
                Some(policy) => local.with_node_policy(policy),
                None => local,
            };
            // configure_stage plus a real executor run is the actual stage
            // handoff, not a node-id-only mock join.
            sink.configure_stage(&plan, None);
            let outcome = local
                .execute_static_trace_result(plan, phase, trace_subphase, None)
                .await;
            *result.borrow_mut() = Some((
                outcome.map(|_| ()).map_err(|error| error.to_string()),
                sink.playback_capture_failure(),
            ));
            {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let sentinel = async {
                    let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
                    client.write_all(b"progress").await.unwrap();
                };
                let receive = async {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut bytes = [0; 8];
                    stream.read_exact(&mut bytes).await.unwrap();
                    assert_eq!(&bytes, b"progress");
                };
                tokio::join!(sentinel, receive);
            }
            sink.finish_operations().await;
            sink.seal_reports().await.unwrap();
            while let Ok(event) = receiver.try_recv() {
                if let GraphExecutionEvent::Record { record, .. } = event {
                    records.borrow_mut().push(*record);
                }
            }
        }
    }));
    assert!(!outcome.deadlocked);
    let (result, playback_failure) = Rc::try_unwrap(result).unwrap().into_inner().unwrap();
    DrivenTrace {
        records: Rc::try_unwrap(records).unwrap().into_inner(),
        result,
        playback_failure,
    }
}

pub(super) fn published_rows(root: &PreparedResultsRoot) -> Vec<serde_json::Value> {
    let content = std::fs::read_to_string(root.path().join("outputs.json")).unwrap();
    serde_json::from_str::<serde_json::Value>(&content).unwrap()["data"]
        .as_array()
        .unwrap()
        .clone()
}

struct ShardDropPlacement {
    pub(super) processor: Rc<SelectedOutputCapture>,
    shards: Option<std::sync::mpsc::SyncSender<SelectedShardHandoff>>,
    pub(super) dropped: Rc<Cell<usize>>,
    cancelled: Cell<bool>,
}

#[async_trait(?Send)]
impl TracePlacement for ShardDropPlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.cancelled.get() {
            return Err(TraceError::Cancelled(
                "selected-output fixture cancelled".into(),
            ));
        }
        Ok(TraceCompletion::completed_by_node())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // This fixture creates no request reports; its shard handoff is backend-scoped.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        // This placement never parks a trace; only future admissions need refusal.
        self.cancelled.set(true);
        Ok(())
    }
}

impl Drop for ShardDropPlacement {
    fn drop(&mut self) {
        if let Some(shards) = &self.shards {
            let _ = shards.try_send(
                self.processor
                    .close_shard()
                    .map_err(|error| error.to_string()),
            );
        }
        self.dropped.set(self.dropped.get() + 1);
    }
}

pub(super) struct ShardDropBackendFactory {
    pub(super) processor: Rc<SelectedOutputCapture>,
    pub(super) dropped: Rc<Cell<usize>>,
}

impl GraphPhaseBackendFactory for ShardDropBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        Ok(
            aiperf_engine::graph::phase_runtime::integration_support::PreparedBackendInputs {
                allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)?,
                placement: Rc::new(ShardDropPlacement {
                    processor: self.processor.clone(),
                    shards: Some(sender),
                    dropped: self.dropped.clone(),
                    cancelled: Cell::new(false),
                }),
                requires_node_records: false,
                selected_shards: Some(receiver),
            }
            .into_prepared_backend(),
        )
    }
}

pub(super) fn empty_node() -> LlmNode {
    LlmNode {
        output: "out".into(),
        streaming: true,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: None,
        program: Default::default(),
        request: None,
        recorded_assistant_response: None,
        current_turn_messages: None,
        metadata: BTreeMap::new(),
    }
}
