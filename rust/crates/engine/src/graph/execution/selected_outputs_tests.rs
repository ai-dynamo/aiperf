// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source controls for the graph producer's selected-output terminal join and
//! the bounded worker shard handoff.
//!
//! These controls prove: the original interleaved flat text is consumed by the
//! worker-local processor at the actual terminal join — before the normalized
//! split, native retention, event fanout, or the reply move can lose or clone
//! it; warmup-phase, cancelled, and transport-failed terminals keep exactly
//! their native record eligibility; and the coordinator intake fails closed on
//! a failed or missing worker handoff. The records owner, rooted authority and
//! spool algorithm are covered by their own owning suites; nothing here
//! re-implements them.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_core::request_execution::dispatch::DispatchResult;
use aiperf_results::records::selected_outputs::FragmentPresence;
use aiperf_results::records::writers::OutputsWallClock;
use {
    aiperf_core::segment_store::program::ProgramBuilder,
    aiperf_core::segment_store::program::PromptItem,
};

use super::*;
use crate::kernel::selected_outputs::SelectedOutputCapture;
use aiperf_core::clock::SimClock;
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_workloads::graph::policy::CancellationNodePolicy;
use aiperf_workloads::timing::BernoulliFixedDelay;
use {
    crate::graph::execution::tests::authored_accounting,
    crate::graph::execution::tests::empty_engine_graph_sink,
    crate::graph::execution::tests::empty_graph_worker_with_clock,
    crate::graph::execution::tests::empty_node,
};
use {
    crate::graph::phase_runtime::GraphPhaseBackendFactory,
    crate::graph::phase_runtime::PreparedGraphPhaseBackend,
    crate::graph::phase_runtime::run_graph_phases,
    crate::graph::phase_runtime::selected_outputs::collect_selected_shards,
    aiperf_workloads::graph::phase_runtime::GraphPhaseBackendConfig,
};

#[path = "selected_outputs_tests/controller.rs"]
mod controller;

/// Fixed epoch so the wall-clock projection is deterministic.
const EPOCH: i64 = 1_700_000_000_000_000_000;

/// One authorized coordinator capture over a fresh rooted artifact directory,
/// mirroring the entrypoint's preparation contract (selected contract +
/// outputs path + existing content-retention authority + retained root).
struct TestSelectedCoordinator {
    capture: Rc<SelectedOutputCapture>,
    output: Option<crate::kernel::output_worker::OutputWorker>,
}

impl std::ops::Deref for TestSelectedCoordinator {
    type Target = Rc<SelectedOutputCapture>;

    fn deref(&self) -> &Self::Target {
        &self.capture
    }
}

fn wait_output<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

impl TestSelectedCoordinator {
    fn absorb(&self, output: crate::kernel::output_worker::DrainedOutput) -> Result<()> {
        wait_output(self.capture.absorb_shard(output)).map(|_| ())
    }

    fn publish(&self) -> Result<Option<()>> {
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

fn drain_selected(capture: &SelectedOutputCapture) -> crate::kernel::output_worker::DrainedOutput {
    wait_output(capture.close_shard().unwrap().drain()).unwrap()
}

fn drain_census(
    intake: Vec<(usize, std::sync::mpsc::Receiver<SelectedShardHandoff>)>,
) -> Result<Vec<crate::kernel::output_worker::DrainedOutput>> {
    wait_output(collect_selected_shards(intake).drain())
}

fn selected_coordinator(root: &Arc<PreparedResultsRoot>) -> TestSelectedCoordinator {
    selected_coordinator_with_output(
        root,
        crate::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap(),
    )
}

fn selected_coordinator_with_output(
    root: &Arc<PreparedResultsRoot>,
    output: crate::kernel::output_worker::OutputWorker,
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

/// Which stub behavior replaces the worker's real dispatcher.
enum StubKind {
    /// The real (dry-run) dispatcher runs.
    None,
    /// Fail every dispatch after registering its terminal.
    FailTransport,
    /// Complete with an interleaved original flat text whose normalized
    /// visible/reasoning split differs from the flat wire order.
    InterleavedFlat,
}

/// Transport that fails every dispatch after registering its terminal, so the
/// sink's failure path drains a real terminal record with no response text.
struct FailTransportRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
}

impl GraphEndpointRuntime for FailTransportRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let mut dispatch = self.inner.materialize(input)?;
        dispatch.transport = Rc::new(FailingDispatcher {
            inner: dispatch.transport.clone(),
        });
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct FailingDispatcher {
    inner: Rc<dyn Dispatcher>,
}

#[async_trait(?Send)]
impl Dispatcher for FailingDispatcher {
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<aiperf_core::request_execution::dispatch::DispatchResult> {
        use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
        observer.on_admit(turn.request.uuid, 0, 0);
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
                at_ns: 0,
            })
            .unwrap();
        Err(anyhow!("injected selected-outputs transport failure"))
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        self.inner.inference_dimensions(request)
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
        dispatch.transport = Rc::new(InterleavedDispatcher {
            inner: dispatch.transport.clone(),
        });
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
    let transport_config: crate::request::transport::dry_run::DryRunTransportConfigV2 =
        serde_json::from_value(serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0})).unwrap();
    let execution =
        crate::request::transport::dry_run::dry_run_native_execution(&transport_config).unwrap();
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

struct DrivenTrace {
    records: Vec<CapturedRecord>,
    result: Result<(), String>,
    playback_failure: Option<PlaybackArtifactFailure>,
}

/// Drive one single-node flat trace through the actual sink terminal join on a
/// virtual clock, capturing every emitted record event.
fn drive_flat_trace(
    phase: Phase,
    trace_subphase: TraceSubphase,
    selected: Option<Rc<SelectedOutputCapture>>,
    policy: Option<Rc<dyn NodeDispatchPolicy>>,
    stub: StubKind,
    playback_budget: Option<aiperf_results::playback::capture::CaptureBudget>,
) -> DrivenTrace {
    drive_flat_trace_on_clock(
        phase,
        trace_subphase,
        selected,
        policy,
        stub,
        playback_budget,
        Rc::new(SimClock::new()),
    )
}

fn drive_flat_trace_on_clock(
    phase: Phase,
    trace_subphase: TraceSubphase,
    selected: Option<Rc<SelectedOutputCapture>>,
    policy: Option<Rc<dyn NodeDispatchPolicy>>,
    stub: StubKind,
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
            let mut sink = empty_engine_graph_sink();
            sink.clock = clock.clone();
            sink.run_origin_ns = 0;
            sink.trace_id = "selected-trace".into();
            sink.phase = phase;
            if let Some(budget) = playback_budget {
                *sink.playback_capture.borrow_mut() = Some(
                    playback_capture::RecordedReplayPlaybackCapture::attach_and_start(
                        clock.clone(),
                        budget,
                    )
                    .unwrap(),
                );
            }
            let observer = Rc::new(NativeMetricsObserver::new(
                clock.clone(),
                0,
                MetricsConfig::default(),
            ));
            sink.observer = observer.clone();
            sink.request_observer = observer;
            let worker_runtime = factory
                .prepare_worker(clock.clone(), 0, "test-model")
                .unwrap();
            let abort_transport_failure = matches!(stub, StubKind::FailTransport);
            sink.endpoint_runtime = match stub {
                StubKind::None => worker_runtime,
                StubKind::FailTransport => Rc::new(FailTransportRuntime {
                    inner: worker_runtime,
                }),
                StubKind::InterleavedFlat => Rc::new(InterleavedRuntime {
                    inner: worker_runtime,
                }),
            };
            sink.selected_outputs = selected;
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
            let plan = GraphTracePlan {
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

            sink.segments = Arc::new(pool.freeze().unwrap());
            let (sender, mut receiver) = mpsc::unbounded_channel();
            sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
            let sink = sink.into_owned();
            let local = LocalGraphTraceExecutionBackend::new(
                clock.clone(),
                Rc::new(SegmentItemsMaterializer::new(sink.segments.clone())),
                sink.clone(),
            );
            let local = match policy {
                Some(policy) => local.with_node_policy(policy),
                None => local,
            };
            // The failing-transport control asserts the native Abort policy,
            // not the local executor's resilient continue-with-empty default.
            let local = if abort_transport_failure {
                local.with_node_failure(Rc::new(
                    aiperf_workloads::graph::policy::AbortTraceNodeFailurePolicy,
                ))
            } else {
                local
            };
            // configure_stage plus a real executor run is the actual stage
            // handoff, not a node-id-only mock join.
            sink.configure_stage(&plan, None);
            let outcome = local
                .execute_static_trace_result(plan, phase, trace_subphase, None)
                .await;
            *result.borrow_mut() = Some((
                outcome.map(|_| ()).map_err(|error| error.to_string()),
                sink.playback_capture_failure.get(),
            ));

            sink.reports.finish_operations().await;
            sink.reports.seal_reports().await.unwrap();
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

/// The emitted record must carry exactly the native fields: had the selected
/// flat text lingered on it, the derived equality against a fresh native
/// construction would fail.
fn assert_native_record_is_untouched(record: &CapturedRecord) {
    let expected = CapturedModelOutput::from_parts(
        record.output.response_text.as_deref().unwrap_or(""),
        record.output.reasoning_text.as_deref(),
    )
    .with_output_token_ids(record.output.output_token_ids.as_deref());
    assert_eq!(
        record.output, expected,
        "selected flat text must be consumed at the terminal join, never retained on the emitted record"
    );
}

fn published_rows(root: &PreparedResultsRoot) -> Vec<serde_json::Value> {
    let content = std::fs::read_to_string(root.path().join("outputs.json")).unwrap();
    serde_json::from_str::<serde_json::Value>(&content).unwrap()["data"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn terminal_join_consumes_original_flat_into_worker_spool_preserving_native_fields() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();

    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        StubKind::None,
        None,
    );

    driven.result.unwrap();
    let [record] = driven.records.as_slice() else {
        panic!("exactly one terminal record must reach the phase event channel")
    };
    assert_native_record_is_untouched(record);
    let native_text = record
        .output
        .response_text
        .clone()
        .expect("native split text is retained");

    // The worker's stopped spool crosses to the coordinator intake exactly
    // once; publication is the coordinator's rooted authority alone.
    let shard = drain_selected(&worker);
    assert!(shard.selected.as_ref().unwrap().has_fragment().unwrap());
    coordinator.absorb(shard).unwrap();
    assert!(coordinator.publish().unwrap().is_some());

    let rows = published_rows(&root);
    assert_eq!(rows.len(), 1, "one profiling terminal row");
    assert_eq!(
        rows[0]["response_text"].as_str().unwrap(),
        native_text,
        "the selected row carries the original flat text, identical here to the visible split"
    );
    assert_eq!(
        rows[0]["x_request_id"].as_str().unwrap(),
        record.uuid.to_string(),
        "the row keeps the actual native request UUID"
    );
    assert_eq!(
        rows[0]["conversation_id"].as_str().unwrap(),
        "selected-trace",
        "the graph observer retains record dimensions, so the conversation identity is real"
    );
    assert_eq!(rows[0]["session_num"].as_u64().unwrap(), 0);
}

#[test]
fn warmup_phase_terminal_is_consumed_without_a_selected_row() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();

    // The profiling stretch of a WARMUP-phase trace still emits the native
    // record event, but its ingest phase is Warmup, so the spool consumes the
    // text and appends no row.
    let driven = drive_flat_trace(
        Phase::Warmup,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        StubKind::None,
        None,
    );

    driven.result.unwrap();
    let [record] = driven.records.as_slice() else {
        panic!("the warmup-phase terminal record still reaches the native event channel")
    };
    assert_eq!(record.ingest.phase, Phase::Warmup);
    assert_native_record_is_untouched(record);

    let shard = drain_selected(&worker);
    assert!(
        !shard.selected.as_ref().unwrap().has_fragment().unwrap(),
        "an all-warmup fragment is removed at processor stop"
    );
    coordinator.absorb(shard).unwrap();
    assert!(
        coordinator.publish().unwrap().is_none(),
        "no profiling rows means no selected document"
    );
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn cancelled_terminal_is_consumed_and_remains_a_selected_row() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();
    // A configured client cancellation fires on the node dispatch; the terminal
    // record is cancelled, never dropped from artifact retention. Only the
    // phase lane-return handoff is gated on `!canceled` (unchanged, covered by
    // the phase runtime's own controls).
    let policy = Rc::new(CancellationNodePolicy::new(
        Box::new(
            BernoulliFixedDelay::new(
                Some(100.0),
                0.0,
                RngRoot::new(Some(1))
                    .derive_indexed_root(namespace::GRAPH_NODE_CANCELLATION_WORKER, 7),
            )
            .unwrap(),
        ),
        aiperf_workloads::timing::Phase::Profiling,
    ));

    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        Some(policy),
        StubKind::None,
        None,
    );

    let [record] = driven.records.as_slice() else {
        panic!("a client-cancelled terminal still produces one native record")
    };
    assert!(
        record.ingest.canceled,
        "native cancellation marking is unchanged"
    );
    assert_native_record_is_untouched(record);

    let shard = drain_selected(&worker);
    coordinator.absorb(shard).unwrap();
    assert!(coordinator.publish().unwrap().is_some());
    let rows = published_rows(&root);
    assert_eq!(
        rows.len(),
        1,
        "cancellation gates the lane handoff only, never artifact retention"
    );
}

#[test]
fn failed_transport_terminal_feeds_spool_without_text_or_fabricated_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();

    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        StubKind::FailTransport,
        None,
    );

    assert!(
        driven.result.is_err(),
        "the transport failure still fails the trace"
    );
    let [record] = driven.records.as_slice() else {
        panic!("a failed dispatch retains its terminal record")
    };
    assert_eq!(
        record.output,
        CapturedModelOutput::default(),
        "a dispatch failure carries no response text and no fabricated fallback"
    );

    let shard = drain_selected(&worker);
    coordinator.absorb(shard).unwrap();
    assert!(coordinator.publish().unwrap().is_some());
    let rows = published_rows(&root);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0]["response_text"],
        serde_json::Value::Null,
        "the error row carries a null text, matching the records owner's eligibility"
    );
}

#[test]
fn native_only_run_retains_no_selected_text_and_publishes_nothing() {
    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        None,
        None,
        StubKind::None,
        None,
    );

    driven.result.unwrap();
    let [record] = driven.records.as_slice() else {
        panic!("exactly one terminal record")
    };
    assert_native_record_is_untouched(record);
}

#[test]
fn worker_teardown_hands_one_stopped_spool_and_empty_worker_finishes_clean() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let mut backend = empty_graph_worker_with_clock(
        Arc::new(aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory),
        Rc::new(SimClock::new()),
    );
    backend.selected_outputs = Some(coordinator.worker_input().prepare_processor().unwrap());
    backend.selected_shards = Some(sender);

    drop(backend);

    let spool = receiver
        .recv()
        .expect("the worker's one terminal handoff arrives at teardown")
        .expect("an unrecorded worker closes cleanly");
    let spool = wait_output(spool.drain()).unwrap();
    assert!(
        !spool.selected.as_ref().unwrap().has_fragment().unwrap(),
        "an unrecorded worker's fragment is removed at stop"
    );
    assert!(
        receiver.recv().is_err(),
        "exactly one handoff per worker, then disconnect"
    );
    coordinator.absorb(spool).unwrap();
    assert!(
        coordinator.publish().unwrap().is_none(),
        "an all-empty intake publishes nothing"
    );
    assert!(!dir.path().join("outputs.json").exists());
}

#[test]
fn aborted_worker_processor_surfaces_a_failed_handoff() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let mut backend = empty_graph_worker_with_clock(
        Arc::new(aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory),
        Rc::new(SimClock::new()),
    );
    backend.selected_outputs = Some(coordinator.worker_input().prepare_processor().unwrap());
    backend.selected_shards = Some(sender);

    // A capture/authority failure revokes the worker processor; teardown must
    // surface that failure on the channel, never silently drop the shard. The
    // backend's actual channel feeds the intake directly: the failed handoff
    // both satisfies the width census (exactly one delivery) and fails the run
    // with its own cause.
    backend.selected_outputs.as_ref().unwrap().abort();
    drop(backend);

    let error = drain_census(vec![(1, receiver)])
        .err()
        .expect("a revoked worker processor must fail the intake");
    assert!(
        error.to_string().contains("selected outputs worker"),
        "the intake reports the worker's revoked handoff or drain: {error}"
    );
}

struct StubEndpointRuntimeFactory;

impl GraphEndpointRuntimeFactory for StubEndpointRuntimeFactory {
    fn prepare_worker(
        &self,
        _clock: Rc<dyn Clock>,
        _run_origin_ns: i64,
        _model: &str,
    ) -> Result<Rc<dyn GraphEndpointRuntime>> {
        Ok(Rc::new(UnusedStubRuntime))
    }
}

struct UnusedStubRuntime;

impl GraphEndpointRuntime for UnusedStubRuntime {
    fn materialize(&self, _input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        panic!("selected-output handoff tests never dispatch a request")
    }

    fn transport_label(&self) -> &'static str {
        "selected-outputs-test"
    }
}

fn handoff_backend_config(
    coordinator: &Rc<SelectedOutputCapture>,
    shards: std::sync::mpsc::SyncSender<SelectedShardHandoff>,
) -> GraphBackendFactoryConfig {
    GraphBackendFactoryConfig {
        run_seed: 0,
        rng_root: aiperf_core::rng::RngRoot::new(Some(0)),
        phase_index: 0,
        identity_partition: None,
        real_clock_anchor: RealClockAnchor::now(),
        run_origin_ns: 0,
        model: "test-model".into(),
        default_max_tokens: 1,
        bind_default_output_tokens: false,
        system_message: None,
        endpoint_runtime_factory: Arc::new(StubEndpointRuntimeFactory),
        segments: Arc::new(LayeredSegmentStore::default()),
        catalog: None,
        replay_run_identity: None,
        metrics: MetricsConfig::default(),
        phase: Phase::Profiling,
        prefill_concurrency: None,
        cancellation: None,
        raw_enabled: false,
        events: Arc::new(ChannelRunnerGraphExecutionEventSink::new(
            mpsc::unbounded_channel().0,
        )),
        on_failure: OnFailure::Abort,
        cache_bust: None,
        ignore_trace_delays: false,
        absolute_start_offsets: false,
        recorded_schedule: aiperf_workloads::graph::executor::RecordedSchedule::Off,
        // Handoff tests never dispatch a request, so no source format applies
        // and the static-graph supplement is never consulted.
        trace_format: String::new(),
        phase_idle: None,
        trace_idle_gap_cap_seconds: None,
        trace_driver: Arc::new(
            aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory,
        ),
        dag_child_stop: None,
        playback_output: None,
        selected_outputs: Some(coordinator.worker_input()),
        selected_shards: Some(shards),
    }
}

#[test]
fn placement_teardown_delivers_worker_shards_only_after_last_handle_drop() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);

    // Inline owner: the single-reactor placement builds its one backend
    // eagerly on this thread.
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let factory = Arc::new(GraphBackendFactory::new(handoff_backend_config(
        &coordinator,
        sender,
    )));
    let placement = LocalTracePlacement::new(factory, Rc::new(SimClock::new())).unwrap();
    assert!(
        receiver.try_recv().is_err(),
        "no handoff while the placement retains the worker backend"
    );
    drop(placement);
    let spool = receiver
        .recv()
        .expect("the inline worker's handoff arrives at placement drop")
        .expect("inline worker closes cleanly");
    coordinator
        .absorb(wait_output(spool.drain()).unwrap())
        .unwrap();
    assert!(receiver.recv().is_err());

    // Threaded owner: the thread-per-core placement's worker thread owns the
    // backend; only the last placement handle's drop joins the thread.
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let factory = Arc::new(GraphBackendFactory::new(handoff_backend_config(
        &coordinator,
        sender,
    )));
    let placement = Rc::new(ThreadPerCoreTracePlacement::new(1, factory).unwrap());
    let retained = placement.clone();
    drop(placement);
    assert!(
        receiver.try_recv().is_err(),
        "a retained placement handle keeps the worker alive"
    );
    drop(retained);
    let spool = receiver
        .recv()
        .expect("the threaded worker's handoff arrives once its thread joins")
        .expect("threaded worker closes cleanly");
    coordinator
        .absorb(wait_output(spool.drain()).unwrap())
        .unwrap();
    assert!(receiver.recv().is_err());
    assert!(
        coordinator.publish().unwrap().is_none(),
        "both workers recorded nothing, so nothing publishes"
    );
}

#[test]
fn shard_intake_fails_closed_on_missing_or_failed_handoffs() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());

    // Missing worker: admitted width 2, only one handoff arrives.
    let (sender, receiver) = std::sync::mpsc::sync_channel(2);
    let spool = selected_coordinator(&root).close_shard().unwrap();
    assert!(sender.send(Ok(spool)).is_ok());
    drop(sender);
    let error = drain_census(vec![(2, receiver)])
        .err()
        .expect("a short intake must fail closed");
    assert!(
        error
            .to_string()
            .contains("1 worker handoff(s) for 2 admitted workers"),
        "the intake census fails closed on a missing worker: {error}"
    );

    // Failed worker: the failure travels on the channel and fails the intake.
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    assert!(
        sender
            .send(Err(
                "stopping selected outputs worker processor: injected".to_string()
            ))
            .is_ok()
    );
    drop(sender);
    let error = drain_census(vec![(1, receiver)])
        .err()
        .expect("a failed worker handoff must fail the intake");
    assert!(error.to_string().contains("handoff failed"));

    // Exact width succeeds.
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let spool = selected_coordinator(&root).close_shard().unwrap();
    assert!(sender.send(Ok(spool)).is_ok());
    drop(sender);
    assert_eq!(drain_census(vec![(1, receiver)]).unwrap().len(), 1);
}

#[test]
fn terminal_join_preserves_original_interleaved_flat_text_not_regrouped_split() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();

    // The stubbed endpoint's original flat text interleaves reasoning and
    // content (R1C1R2C2 in wire order) while its normalized split keeps them
    // apart (C1C2 / R1R2): a join that regrouped the split instead of
    // consuming the original flat text would be detected here.
    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        StubKind::InterleavedFlat,
        None,
    );

    driven.result.unwrap();
    let [record] = driven.records.as_slice() else {
        panic!("exactly one terminal record must reach the phase event channel")
    };
    assert_eq!(
        record.output.response_text.as_deref(),
        Some("R1C1R2C2"),
        "the native record keeps the original flat get_text join"
    );
    assert_eq!(
        record.output.reasoning_text.as_deref(),
        Some("R1R2"),
        "the native record keeps the normalized reasoning split"
    );
    assert_native_record_is_untouched(record);

    let shard = drain_selected(&worker);
    coordinator.absorb(shard).unwrap();
    assert!(coordinator.publish().unwrap().is_some());
    let rows = published_rows(&root);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0]["response_text"].as_str().unwrap(),
        "R1C1R2C2",
        "the selected row carries the original interleaved flat text, never a regrouped split"
    );
}

/// Inline placement whose one backend-scoped handoff fires at teardown, exactly
/// like a worker backend's `Drop` on a pooled placement thread.
struct ShardDropPlacement {
    processor: Rc<SelectedOutputCapture>,
    shards: Option<std::sync::mpsc::SyncSender<SelectedShardHandoff>>,
    dropped: Rc<Cell<usize>>,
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

struct ShardDropBackendFactory {
    processor: Rc<SelectedOutputCapture>,
    dropped: Rc<Cell<usize>>,
}

impl GraphPhaseBackendFactory for ShardDropBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        Ok(PreparedGraphPhaseBackend {
            allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)?,
            placement: Rc::new(ShardDropPlacement {
                processor: self.processor.clone(),
                shards: Some(sender),
                dropped: self.dropped.clone(),
                cancelled: Cell::new(false),
            }),
            requires_node_records: false,
            selected_shards: Some(receiver),
        })
    }
}

/// Inline placement that completes every trace without records, for the
/// native (no selected intake) pump control.
struct NoopInlinePlacement;

#[async_trait(?Send)]
impl TracePlacement for NoopInlinePlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        Ok(TraceCompletion::completed_by_node())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // This recordless inline fixture owns no deferred reports or evidence.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct NativeOnlyBackendFactory;

impl GraphPhaseBackendFactory for NativeOnlyBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        // The public constructor is the out-of-crate seam this factory models:
        // no selected intake is attached.
        Ok(PreparedGraphPhaseBackend::new(
            aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)?,
            Rc::new(NoopInlinePlacement),
            false,
        ))
    }
}

type SimPhaseResult = Result<crate::graph::phase_runtime::GraphPhaseRunOutput, String>;

/// Drive the real virtual-clock pump. Check ownership inside its body, before
/// dropping the LocalSet could disguise a stopped-but-retained task.
fn drive_sim_phase_run(
    factory: &dyn GraphPhaseBackendFactory,
    artifact_dir: &std::path::Path,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    expected_drops: Option<&Cell<usize>>,
) -> SimPhaseResult {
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
    let plan = GraphTracePlan {
        graph: GraphRecord {
            nodes: BTreeMap::from([("same-node".into(), node.into())]).into(),
            state: BTreeMap::from([("out".into(), Default::default())]).into(),
            edges: vec![
                serde_json::from_value(serde_json::json!({"source":"START","target":"same-node"}))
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
    let input = GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(plan)],
        segments: Arc::new(pool.freeze().unwrap()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: vec![],
        },
        concurrent_windows: None,
    };
    let phases = [serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false, "concurrency": 1, "sessions": 1,
    }))
    .unwrap()];
    let clock = Rc::new(SimClock::new());
    let slot = Rc::new(RefCell::new(None));
    let slot_for_body = slot.clone();
    let clock_for_body = clock.clone();
    let outcome = clock.drive(Box::pin(async move {
        let result = run_graph_phases(
            &phases,
            "benchmark",
            artifact_dir,
            &input,
            clock_for_body,
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![vec![]],
            factory,
            OnFailure::Abort,
            None,
            None,
            Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
            cancellation,
            None,
            None,
        )
        .await
        .map_err(|error| error.to_string());
        if let Some(dropped) = expected_drops {
            assert_eq!(
                dropped.get(),
                1,
                "placement drop must precede return inside the pump"
            );
        }
        *slot_for_body.borrow_mut() = Some(result);
    }));
    assert!(
        !outcome.deadlocked,
        "the virtual-clock pump must not deadlock"
    );
    let result = slot.borrow_mut().take();
    result.expect("the pump drove the body to completion")
}

/// Native runs carry no selected intake: under the virtual-clock pump with an
/// armed cancellation listener, finalization must complete with zero shards
/// and no pump deadlock (no non-clock wait may appear on the empty path).
#[test]
fn sim_drive_native_run_without_selected_intake_completes() {
    let dir = tempfile::tempdir().unwrap();
    let output = drive_sim_phase_run(
        &NativeOnlyBackendFactory,
        dir.path(),
        Some(aiperf_core::clock::cancellation::RunCancellation::new()),
        None,
    )
    .expect("the native run completes");
    assert!(
        output.selected_outputs.is_empty(),
        "a native run has no selected intake"
    );
}

/// Selected capture under the real pump must observe exactly one stopped
/// shard after all placement owners, including an armed listener, release.
#[test]
fn sim_drive_selected_intake_completes_with_armed_listener() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let worker = coordinator.worker_input().prepare_processor().unwrap();
    let dropped = Rc::new(Cell::new(0));
    let factory = ShardDropBackendFactory {
        processor: worker,
        dropped: dropped.clone(),
    };
    let output = drive_sim_phase_run(
        &factory,
        dir.path(),
        Some(aiperf_core::clock::cancellation::RunCancellation::new()),
        Some(dropped.as_ref()),
    )
    .expect("the selected run completes");
    assert_eq!(
        output.selected_outputs.len(),
        1,
        "one admitted worker, one handoff"
    );
    for shard in output.selected_outputs {
        coordinator.absorb(shard).unwrap();
    }
    assert!(
        coordinator.publish().unwrap().is_none(),
        "the shard recorded nothing, so nothing publishes"
    );
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn sim_drive_selected_intake_completes_without_listener() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let dropped = Rc::new(Cell::new(0));
    let factory = ShardDropBackendFactory {
        processor: coordinator.worker_input().prepare_processor().unwrap(),
        dropped: dropped.clone(),
    };
    let output = drive_sim_phase_run(&factory, dir.path(), None, Some(dropped.as_ref()))
        .expect("runner-owned progress teardown must not need a listener join");
    assert_eq!(output.selected_outputs.len(), 1);
    for shard in output.selected_outputs {
        coordinator.absorb(shard).unwrap();
    }
    assert!(coordinator.publish().unwrap().is_none());
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn sim_drive_native_intake_completes_without_listener() {
    let dir = tempfile::tempdir().unwrap();
    let output = drive_sim_phase_run(&NativeOnlyBackendFactory, dir.path(), None, None)
        .expect("native finalization must not add a non-clock wait");
    assert!(output.selected_outputs.is_empty());
}

#[test]
fn sim_drive_selected_intake_cancellation_and_force_release_placement() {
    for force in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
        let coordinator = selected_coordinator(&root);
        let dropped = Rc::new(Cell::new(0));
        let factory = ShardDropBackendFactory {
            processor: coordinator.worker_input().prepare_processor().unwrap(),
            dropped: dropped.clone(),
        };
        let source = aiperf_core::clock::cancellation::RunCancellation::new();
        if force {
            source.force();
        } else {
            source.cancel();
        }
        let output =
            drive_sim_phase_run(&factory, dir.path(), Some(source), Some(dropped.as_ref()))
                .expect("cancelled phase must still finalize its worker handoff");
        assert_eq!(output.phases.len(), 1);
        assert!(output.phases[0].was_cancelled);
        assert_eq!(output.selected_outputs.len(), 1);
        for shard in output.selected_outputs {
            coordinator.absorb(shard).unwrap();
        }
        assert!(coordinator.publish().unwrap().is_none());
        assert!(!root.path().join("outputs.json").exists());
    }
}

#[test]
fn sim_drive_failed_handoff_releases_placement_and_preserves_error() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let processor = coordinator.worker_input().prepare_processor().unwrap();
    processor.abort();
    let dropped = Rc::new(Cell::new(0));
    let factory = ShardDropBackendFactory {
        processor,
        dropped: dropped.clone(),
    };
    let error = drive_sim_phase_run(
        &factory,
        dir.path(),
        Some(aiperf_core::clock::cancellation::RunCancellation::new()),
        Some(dropped.as_ref()),
    )
    .err()
    .expect("failed teardown must not publish an incomplete selected document");
    assert!(error.contains("selected outputs worker"));
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn shard_intake_rejects_live_sender_without_waiting() {
    for buffered in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        if buffered {
            let spool = selected_coordinator(&root).close_shard().unwrap();
            assert!(sender.send(Ok(spool)).is_ok());
        }
        let error = drain_census(vec![(1, receiver)])
            .err()
            .expect("even a complete census must reject a still-connected sender");
        assert!(
            error
                .to_string()
                .contains("sender retained after placement teardown")
        );
        drop(sender);
        assert!(!root.path().join("outputs.json").exists());
    }
}

#[test]
fn shard_intake_rejects_excess_handoffs() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let (sender, receiver) = std::sync::mpsc::sync_channel(2);
    for _ in 0..2 {
        let spool = selected_coordinator(&root).close_shard().unwrap();
        assert!(sender.send(Ok(spool)).is_ok());
    }
    drop(sender);
    let error = drain_census(vec![(1, receiver)])
        .err()
        .expect("more than one handoff per admitted worker must fail closed");
    assert!(error.to_string().contains("more than 1 worker handoffs"));
}

#[test]
fn accepted_graph_output_writer_panic_is_latched_without_rewriting_node_completion() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator_with_output(
        &root,
        crate::kernel::output_worker::OutputWorker::start().unwrap(),
    );
    let worker = coordinator.worker_input().prepare_processor().unwrap();
    let handle = coordinator.output.as_ref().unwrap().handle();
    let (_, release) = wait_output(handle.gate_for_test()).unwrap();
    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(worker.clone()),
        None,
        StubKind::InterleavedFlat,
        None,
    );
    driven.result.unwrap();
    assert_eq!(driven.records.len(), 1);
    assert_eq!(handle.backlog().pending_records, 1);
    release.send(true).unwrap();
    if let Ok(pending) = worker.close_shard() {
        assert!(wait_output(pending.drain()).is_err());
    }
    wait_output(async {
        let mut failures = handle.failures();
        let has_failure = failures.borrow().is_some();
        if !has_failure {
            failures.changed().await.unwrap();
        }
    });
    assert!(handle.failures().borrow().is_some());
    assert!(coordinator.publish().is_err());
    assert!(!dir.path().join("outputs.json").exists());
}

struct ExecutionFaultPlacement(Rc<dyn TracePlacement>);

#[async_trait(?Send)]
impl TracePlacement for ExecutionFaultPlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        Err(TraceError::Other("injected graph execution failure".into()))
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        self.0.finish_trace_reports(trace_id, execution).await
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.0.cancel_inflight()
    }
}

struct ExecutionFaultBackend(ShardDropBackendFactory);

impl GraphPhaseBackendFactory for ExecutionFaultBackend {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let mut backend = self.0.prepare_backend(config)?;
        backend.placement = Rc::new(ExecutionFaultPlacement(backend.placement));
        Ok(backend)
    }
}

#[test]
fn execution_error_still_releases_placement_and_resolves_output_drain() {
    let dir = tempfile::tempdir().unwrap();
    let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
    let coordinator = selected_coordinator(&root);
    let handle = coordinator.output.as_ref().unwrap().handle();
    let dropped = Rc::new(Cell::new(0));
    let factory = ExecutionFaultBackend(ShardDropBackendFactory {
        processor: coordinator.worker_input().prepare_processor().unwrap(),
        dropped: dropped.clone(),
    });
    let error = drive_sim_phase_run(&factory, dir.path(), None, Some(dropped.as_ref()))
        .err()
        .expect("the injected execution fault remains a failure");
    assert!(error.contains("injected graph execution failure"));
    assert_eq!(dropped.get(), 1);
    assert!(
        handle.failures().borrow().is_none(),
        "drain custody must not be abandoned on the error exit"
    );
    assert!(coordinator.publish().unwrap().is_none());
}

#[test]
fn playback_capture_failure_preserves_original_model_terminal() {
    let driven = drive_flat_trace(
        Phase::Profiling,
        TraceSubphase::Profiling,
        None,
        None,
        StubKind::None,
        Some(aiperf_results::playback::capture::CaptureBudget {
            max_events: 1,
            ..Default::default()
        }),
    );

    assert_eq!(
        driven.playback_failure,
        Some(PlaybackArtifactFailure::CaptureFailed)
    );
    driven.result.unwrap();
    let [record] = driven.records.as_slice() else {
        panic!("exactly one terminal record")
    };
    assert_native_record_is_untouched(record);
}
