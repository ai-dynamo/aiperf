// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real HTTP and growing-window tests over the production graph lifecycle.

use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::graph::model::LlmNode;
use aiperf_core::request_execution::dispatch::PreparedTurn;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use anyhow::{Result, anyhow};
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};
use {
    aiperf_engine::graph::execution::GraphEndpointRequest,
    aiperf_engine::graph::execution::GraphEndpointRuntime,
};
use {
    aiperf_engine::graph::streaming_graph_dispatch::PreparedGraphWindowDispatch,
    aiperf_engine::graph::streaming_graph_dispatch::build_graph_window_sink,
};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::registry::MessageProgramPolicy;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::graph::model::{
    ChannelSpec, ExecutableGraphNode, START_NODE_ID, StaticEdge,
};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    OperationSettlement, PendingRequestReport, RequestReportError,
};
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem};
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::streaming::{identity::LogicalReplayRunId, source::streaming_stop_channel};
use futures::FutureExt;
use serde_json::json;

use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointDispatch,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
};
use {
    aiperf_engine::request::streaming_pipeline::StreamingPipelineError,
    aiperf_engine::request::streaming_pipeline::StreamingRunOutcome,
    aiperf_engine::request::streaming_pipeline::StreamingTerminalReason,
};

const DEADLINE: Duration = Duration::from_secs(30);

struct Server {
    url: String,
    admitted: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    arrivals: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl Server {
    async fn start(park: bool) -> Self {
        Self::start_after(if park { 0 } else { usize::MAX }).await
    }

    async fn start_after(completed: usize) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let admitted = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let arrivals = Arc::new(AtomicUsize::new(0));
        let (seen, resume, count) = (admitted.clone(), release.clone(), arrivals.clone());
        let router = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move |axum::Json(body): axum::Json<serde_json::Value>| {
            let (seen, resume, count) = (seen.clone(), resume.clone(), count.clone());
            async move {
                assert_eq!(body["messages"][0]["content"], "graph lifecycle");
                let ordinal = count.fetch_add(1, Ordering::SeqCst);
                seen.notify_one();
                if ordinal >= completed { resume.notified().await; }
                axum::Json(json!({"id":"r", "object":"chat.completion", "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}], "usage":{"prompt_tokens":16,"completion_tokens":1,"total_tokens":17}}))
            }
        }));
        let task = tokio::task::spawn_local(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            url,
            admitted,
            release,
            arrivals,
            task,
        }
    }

    async fn admitted(&self) {
        tokio::time::timeout(DEADLINE, self.admitted.notified())
            .await
            .expect("real HTTP admission latch");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // Releasing the server is test cleanup, not remote inference cancellation.
        self.release.notify_waiters();
        self.task.abort();
    }
}

struct GateClock {
    real: Rc<RealClock>,
    delayed: tokio::sync::Notify,
    delayed_started: Cell<usize>,
    delayed_retired: Cell<usize>,
}

struct GateRetirement(Rc<GateClock>);

impl Drop for GateRetirement {
    fn drop(&mut self) {
        self.0.delayed_retired.set(self.0.delayed_retired.get() + 1);
    }
}

impl Clock for GateClock {
    fn now_ns(&self) -> i64 {
        self.real.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        if duration_ns >= 1_000_000_000_000 {
            Box::pin(async move {
                self.delayed_started.set(self.delayed_started.get() + 1);
                let _retirement = GateRetirement(self.clone());
                self.delayed.notify_one();
                std::future::pending().await
            })
        } else {
            self.real.clone().sleep(duration_ns)
        }
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[derive(Default)]
struct PhysicalProbe {
    retired: tokio::sync::Notify,
    count: Cell<usize>,
}

struct PhysicalRetirement(Rc<PhysicalProbe>);

impl Drop for PhysicalRetirement {
    fn drop(&mut self) {
        self.0.count.set(self.0.count.get() + 1);
        self.0.retired.notify_one();
    }
}

struct ObservedDispatcher {
    inner: Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>,
    probe: Rc<PhysicalProbe>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::request_execution::dispatch::Dispatcher for ObservedDispatcher {
    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> Result<(), RequestReportError> {
        self.inner.finalize_dispatch_report(report, settlement)
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<aiperf_core::request_execution::DispatchResult> {
        let _retirement = PhysicalRetirement(self.probe.clone());
        self.inner
            .dispatch_collect(turn, observer, first, report)
            .await
    }

    fn inference_dimensions(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        self.inner.inference_dimensions(request)
    }
}

struct ObservedEndpoint {
    inner: Rc<dyn GraphEndpointRuntime>,
    probe: Rc<PhysicalProbe>,
}

impl GraphEndpointRuntime for ObservedEndpoint {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn prepare_current_input(&self, input: &GraphEndpointRequest) -> Result<()> {
        self.inner.prepare_current_input(input)
    }

    fn selected_endpoint_facts(
        &self,
        input: &GraphEndpointRequest,
    ) -> Option<aiperf_engine::graph::execution::SelectedGraphEndpointFacts> {
        self.inner.selected_endpoint_facts(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let (inner, request, endpoint, input_tokens, grpc_operation) =
            self.inner.materialize(input)?.into_parts();
        assert!(grpc_operation.is_none(), "this fixture selects HTTP chat");
        Ok(GraphEndpointDispatch::new(
            Rc::new(ObservedDispatcher {
                inner,
                probe: self.probe.clone(),
            }),
            request,
            endpoint,
            input_tokens,
        ))
    }

    fn filters_replay_unsafe_output_items(&self) -> bool {
        self.inner.filters_replay_unsafe_output_items()
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct Fixture {
    prepared: PreparedGraphWindowDispatch,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<ProgramBuilder>>,
    physical: Rc<PhysicalProbe>,
}

impl Fixture {
    fn new(clock: Rc<dyn Clock>, url: &str) -> Self {
        Self::with_seed(clock, url, 7)
    }

    fn with_seed(clock: Rc<dyn Clock>, url: &str, seed: u64) -> Self {
        Self::with_request_limit_and_seed(clock, url, seed, None)
    }

    fn with_request_limit(clock: Rc<dyn Clock>, url: &str, request_limit: Option<u64>) -> Self {
        Self::with_request_limit_and_seed(clock, url, 7, request_limit)
    }

    fn with_request_limit_and_seed(
        clock: Rc<dyn Clock>,
        url: &str,
        seed: u64,
        request_limit: Option<u64>,
    ) -> Self {
        let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec![url.into()],
                    streaming: false,
                    ..Default::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                // No total request deadline: the GateClock below treats every
                // very long clock sleep as the delayed window's firing gate,
                // and the client's default six-hour total timeout (the
                // oracle's endpoint default) would arm one per dispatch and
                // trip that latch before the gate. These windows complete or
                // park deterministically without a transport deadline.
                client: aiperf_core::transport_http_wire::config::ClientConfig {
                    total_timeout_ns: None,
                    ..Default::default()
                },
                session_header: None,
            }]),
            Some(RecordTokenAccounting::new(
                Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                Arc::new(AuthoredInputTokenCounter),
            )),
            Arc::new(
                aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
                    aiperf_engine::request::turn_execution::HttpExecutionFactory,
                )),
            ),
            None,
            GraphCaptureSwitches::default(),
        )
        .unwrap();
        let endpoint = GraphEndpointRuntimeFactory::prepare_worker(
            &factory,
            clock.clone(),
            clock.now_ns(),
            "mock",
        )
        .unwrap();
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let physical = Rc::new(PhysicalProbe::default());
        let endpoint = Rc::new(ObservedEndpoint {
            inner: endpoint,
            probe: physical.clone(),
        });
        let prepared = build_graph_window_sink(
            clock,
            builder.clone(),
            programs.clone(),
            endpoint,
            "mock",
            StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x61; 32])),
            seed,
            request_limit,
        )
        .unwrap();
        Self {
            prepared,
            builder,
            programs,
            physical,
        }
    }

    async fn window_completed(&self, id: &str) {
        let context = &self.prepared.lifecycle.context_for_probe();
        let output = format!("out-{id}");
        let count = aiperf_core::model::graph::model::Count::N(1);
        // Publication and finalization complete in the same graph-task poll.
        // Do not consume the Handle's prior-wave notification as a test latch.
        tokio::time::timeout(
            DEADLINE,
            context.store.await_inputs([(output.as_str(), &count)]),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(context.completed_node_ids.borrow().contains(id));
    }

    fn window(&self, id: &str, parent: Option<&str>) {
        let segment = self
            .builder
            .borrow_mut()
            .intern_raw(br#"{"role":"user","content":"graph lifecycle"}"#)
            .unwrap();
        let program = {
            let store = self.builder.borrow();
            self.programs
                .borrow_mut()
                .node(
                    None,
                    &[PromptItem::Seg(ByteView::new(&*store, segment).unwrap())],
                    0,
                    0,
                    &*store,
                )
                .unwrap()
        };
        let output = format!("out-{id}");
        let node: LlmNode = serde_json::from_value(json!({"output":output,"program":program,"streaming":false,"metadata":{"conversation_id":"conversation","input_tokens":16}})).unwrap();
        self.prepared
            .nodes
            .borrow_mut()
            .insert(id.into(), node.clone());
        let edge: StaticEdge = serde_json::from_value(json!({"source":parent.unwrap_or(START_NODE_ID),"target":id,"delay_after_predecessor_us":parent.map(|_| 3_600_000_000.0)})).unwrap();
        let arena = Arc::new(self.programs.borrow().arena().clone());
        self.prepared
            .sink
            .extend_window(
                BTreeMap::from([(id.into(), ExecutableGraphNode::from(node))]),
                vec![edge],
                BTreeMap::from([(output.clone(), ChannelSpec::default())]),
                BTreeMap::from([(output, 1)]),
                arena,
                Arc::new(Vec::new()),
            )
            .unwrap();
    }
}

fn outcome(reason: StreamingTerminalReason) -> StreamingRunOutcome {
    StreamingRunOutcome {
        terminal_reason: reason,
        observability: Default::default(),
        measurement: None,
    }
}

fn assert_counts(
    summary: &aiperf_core::model::metrics::AccumulatorSummary,
    successes: usize,
    errors: usize,
) {
    for (tag, expected) in [
        (MetricTagId::RequestCount, successes),
        (MetricTagId::ErrorRequestCount, errors),
    ] {
        let actual = summary.finite_value(tag);
        if expected == 0 {
            assert!(
                actual.is_none() || actual == Some(0.0),
                "zero counter may be absent: {tag:?}={actual:?}"
            );
        } else {
            assert_eq!(actual, Some(expected as f64), "{tag:?}");
        }
    }
    assert_eq!(
        summary.finite_value(MetricTagId::CompletedRequestCount),
        Some((successes + errors) as f64)
    );
    assert_eq!(
        summary.finite_value(MetricTagId::RequestErrorRate),
        Some(100.0 * errors as f64 / (successes + errors) as f64)
    );
}

fn assert_record(observer: &NativeMetricsObserver, cancelled: bool) {
    let collection = observer.finish_with_records();
    assert_counts(
        &collection.summary,
        usize::from(!cancelled),
        usize::from(cancelled),
    );
    assert_eq!(
        collection.records.len(),
        1,
        "one terminal observation, not duplicate cancellation"
    );
    assert_eq!(collection.records[0].1.canceled, cancelled);
}

#[tokio::test]
async fn graph_request_cap_truncates_second_window_and_preserves_first_success() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(false).await;
            let mut fixture = Fixture::with_request_limit(RealClock::new(), &server.url, Some(1));
            let context = fixture.prepared.lifecycle.context_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            fixture.window_completed("a").await;
            fixture.window("b", None);
            let (_control, stop) = streaming_stop_channel();
            let result = tokio::time::timeout(
                DEADLINE,
                fixture
                    .prepared
                    .lifecycle
                    .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(result.terminal_reason, StreamingTerminalReason::Sealed);
            assert!(context.is_truncated());
            assert_eq!(server.arrivals.load(Ordering::SeqCst), 1);
            let records = fixture.prepared.observer.finish_with_records();
            assert_eq!(records.records.len(), 1);
            assert!(!records.records[0].1.canceled);
            assert_counts(&records.summary, 1, 0);
        })
        .await;
}

#[tokio::test]
async fn graph_late_stop_aborts_parked_http_and_joins_actual_handle() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(true).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            assert!(handle.wait_idle().now_or_never().is_none());
            let (control, stop) = streaming_stop_channel();
            let finish = fixture
                .prepared
                .lifecycle
                .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop);
            tokio::pin!(finish);
            assert!(
                futures::poll!(&mut finish).is_pending(),
                "natural sealed graph drain is actually parked"
            );
            control.stop();
            let result = tokio::time::timeout(DEADLINE, finish)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(result.terminal_reason, StreamingTerminalReason::Cancelled);
            assert!(handle.wait_idle().now_or_never().is_some());
            assert_eq!(server.arrivals.load(Ordering::SeqCst), 1);
            assert_record(&fixture.prepared.observer, true);
        })
        .await;
}

#[tokio::test]
async fn graph_source_error_result_joins_before_propagating_original_classification() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(true).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            let (_, stop) = streaming_stop_channel();
            let error = StreamingPipelineError::Source(
                aiperf_workloads::streaming::failure::StreamSourceError::source(
                    aiperf_workloads::streaming::failure::SourceFailureCode::SourceUnavailable,
                ),
            );
            let result = tokio::time::timeout(
                DEADLINE,
                fixture.prepared.lifecycle.finish(Err(error.into()), stop),
            )
            .await
            .unwrap();
            assert!(matches!(
                result.unwrap_err().downcast_ref::<StreamingPipelineError>(),
                Some(StreamingPipelineError::Source(_))
            ));
            assert!(handle.wait_idle().now_or_never().is_some());
            assert_record(&fixture.prepared.observer, true);
        })
        .await;
}

#[tokio::test]
async fn graph_invariant_failure_keeps_its_identity_after_physical_abort() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(true).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            let (_, stop) = streaming_stop_channel();
            let reason = StreamingTerminalReason::FailedInvariant {
                issue_id: aiperf_workloads::streaming::identity::ContentDigest::from_bytes([7; 32]),
            };
            let result = tokio::time::timeout(
                DEADLINE,
                fixture.prepared.lifecycle.finish(Ok(outcome(reason)), stop),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(result.terminal_reason, reason);
            assert!(handle.wait_idle().now_or_never().is_some());
            assert_record(&fixture.prepared.observer, true);
        })
        .await;
}

#[tokio::test]
async fn graph_setup_error_joins_and_dropped_owner_requests_abort_without_joining() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for dropped in [false, true] {
                let server = Server::start(true).await;
                let mut fixture = Fixture::new(RealClock::new(), &server.url);
                let handle = fixture.prepared.lifecycle.handle_for_probe();
                let context = fixture.prepared.lifecycle.context_for_probe();
                fixture.window("a", None);
                server.admitted().await;
                if dropped {
                    let reports = fixture.prepared.lifecycle.reports_for_probe();
                    drop(fixture.prepared.lifecycle);
                    assert!(context.is_aborted());
                    // Drop requests abort; both owners still need async acknowledgement.
                    tokio::time::timeout(DEADLINE, handle.wait_idle())
                        .await
                        .unwrap();
                    tokio::time::timeout(DEADLINE, reports.seal_reports())
                        .await
                        .unwrap()
                        .unwrap();
                } else {
                    let (_, stop) = streaming_stop_channel();
                    let result = tokio::time::timeout(
                        DEADLINE,
                        fixture
                            .prepared
                            .lifecycle
                            .finish(Err(anyhow!("downstream setup refused")), stop),
                    )
                    .await
                    .unwrap();
                    assert_eq!(result.unwrap_err().to_string(), "downstream setup refused");
                }
                assert!(handle.wait_idle().now_or_never().is_some());
                assert_record(&fixture.prepared.observer, true);
            }
        })
        .await;
}

#[tokio::test]
async fn graph_outer_finish_future_drop_aborts_parked_dispatch_on_same_localset() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(true).await;
            let fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            let observer = fixture.prepared.observer.clone();
            let reports = fixture.prepared.lifecycle.reports_for_probe();
            let physical = fixture.physical.clone();
            fixture.window("a", None);
            server.admitted().await;
            let (_, stop) = streaming_stop_channel();
            let mut owner = Box::pin(async move {
                let mut lifecycle = fixture.prepared.lifecycle;
                lifecycle
                    .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop)
                    .await
            });
            assert!(futures::poll!(&mut owner).is_pending());
            drop(owner);
            tokio::time::timeout(DEADLINE, handle.wait_idle())
                .await
                .unwrap();
            tokio::time::timeout(DEADLINE, reports.seal_reports())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(physical.count.get(), 1, "original HTTP future retired");
            assert!(handle.wait_idle().now_or_never().is_some());
            assert_record(&observer, true);
        })
        .await;
}

#[tokio::test]
async fn graph_delayed_second_window_aborts_before_its_firing_gate() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(false).await;
            let clock = Rc::new(GateClock {
                real: RealClock::new(),
                delayed: tokio::sync::Notify::new(),
                delayed_started: Cell::new(0),
                delayed_retired: Cell::new(0),
            });
            let mut fixture = Fixture::new(clock.clone(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            let context = fixture.prepared.lifecycle.context_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            fixture.window_completed("a").await;
            fixture.window("b", Some("a"));
            // This is an injected firing-gate readiness latch, not a sleep-based race.
            tokio::time::timeout(DEADLINE, clock.delayed.notified())
                .await
                .unwrap();
            assert_eq!(clock.delayed_started.get(), 1);
            assert_eq!(clock.delayed_retired.get(), 0);
            assert!(handle.wait_idle().now_or_never().is_none());
            assert!(
                !context.completed_node_ids.borrow().contains("b"),
                "the latched gate is still pending before abort"
            );
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("b"));
            assert_eq!(fixture.physical.count.get(), 1);
            let (control, stop) = streaming_stop_channel();
            control.stop();
            let result = tokio::time::timeout(
                DEADLINE,
                fixture
                    .prepared
                    .lifecycle
                    .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(result.terminal_reason, StreamingTerminalReason::Cancelled);
            assert!(handle.wait_idle().now_or_never().is_some());
            assert_eq!(
                server.arrivals.load(Ordering::SeqCst),
                1,
                "no second HTTP dispatch past the firing gate"
            );
            assert!(matches!(
                context.abort.borrow().as_ref(),
                Some(TraceError::Cancelled(_))
            ));
            // Trace abort finalizes the parked fire task unsuccessfully; this
            // terminal set is not evidence of transport admission past the gate.
            assert!(context.completed_node_ids.borrow().contains("b"));
            assert!(context.node_finish_wall_us.borrow().contains_key("b"));
            assert!(!context.node_dispatch_wall_us.borrow().contains_key("b"));
            assert!(!context.node_first_token_wall_us.borrow().contains_key("b"));
            assert_eq!(clock.delayed_started.get(), 1);
            assert_eq!(clock.delayed_retired.get(), 1, "gate future dropped once");
            assert_eq!(
                fixture.physical.count.get(),
                1,
                "only the first dispatch ran"
            );
            assert_record(&fixture.prepared.observer, false);
        })
        .await;
}

#[derive(Clone, Copy)]
enum TwoWaveExit {
    Seal,
    Stop,
    SourceError,
}

async fn two_wave_http(exit: TwoWaveExit) {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start_after(1).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            // Native operation retirement and graph completion have separate owners.
            // Observe both without consuming the Handle's prior-wave notification.
            tokio::time::timeout(DEADLINE, fixture.physical.retired.notified())
                .await
                .unwrap();
            fixture.window_completed("a").await;
            assert!(
                fixture
                    .prepared
                    .lifecycle
                    .context_for_probe()
                    .completed_node_ids
                    .borrow()
                    .contains("a")
            );
            assert_eq!(fixture.physical.count.get(), 1);
            fixture.window("b", None);
            server.admitted().await;
            assert_eq!(server.arrivals.load(Ordering::SeqCst), 2);
            assert_eq!(
                fixture.physical.count.get(),
                1,
                "second physical future is still owned"
            );
            let (control, stop) = streaming_stop_channel();
            let input = if matches!(exit, TwoWaveExit::SourceError) {
                Err(StreamingPipelineError::Source(
                    aiperf_workloads::streaming::failure::StreamSourceError::source(
                        aiperf_workloads::streaming::failure::SourceFailureCode::SourceUnavailable,
                    ),
                )
                .into())
            } else {
                Ok(outcome(StreamingTerminalReason::Sealed))
            };
            let finish = fixture.prepared.lifecycle.finish(input, stop);
            tokio::pin!(finish);
            assert!(
                futures::poll!(&mut finish).is_pending(),
                "an earlier wave's notification must not release the parked second wave"
            );
            assert_eq!(fixture.physical.count.get(), 1);
            match exit {
                TwoWaveExit::Seal => server.release.notify_one(),
                TwoWaveExit::Stop => control.stop(),
                TwoWaveExit::SourceError => {}
            }
            let result = tokio::time::timeout(DEADLINE, finish).await.unwrap();
            match exit {
                TwoWaveExit::Seal => assert_eq!(
                    result.unwrap().terminal_reason,
                    StreamingTerminalReason::Sealed
                ),
                TwoWaveExit::Stop => assert_eq!(
                    result.unwrap().terminal_reason,
                    StreamingTerminalReason::Cancelled
                ),
                TwoWaveExit::SourceError => assert!(matches!(
                    result.unwrap_err().downcast_ref::<StreamingPipelineError>(),
                    Some(StreamingPipelineError::Source(_))
                )),
            }
            assert_eq!(
                fixture.physical.count.get(),
                2,
                "finish follows actual second dispatch future retirement"
            );
            assert!(handle.wait_idle().now_or_never().is_some());
            let records = fixture.prepared.observer.finish_with_records();
            assert_eq!(records.records.len(), 2);
            let cancelled = records
                .records
                .iter()
                .filter(|(_, row)| row.canceled)
                .count();
            assert_eq!(cancelled, usize::from(!matches!(exit, TwoWaveExit::Seal)));
            assert_counts(
                &records.summary,
                records.records.len() - cancelled,
                cancelled,
            );
        })
        .await;
}

#[tokio::test]
async fn graph_two_wave_seal_waits_for_second_physical_http_retirement() {
    two_wave_http(TwoWaveExit::Seal).await;
}

#[tokio::test]
async fn graph_two_wave_stop_cancels_second_physical_http_before_return() {
    two_wave_http(TwoWaveExit::Stop).await;
}

#[tokio::test]
async fn graph_two_wave_source_error_keeps_failure_and_joins_second_http() {
    two_wave_http(TwoWaveExit::SourceError).await;
}

#[tokio::test]
async fn graph_completed_terminal_wins_simultaneous_idle_stop_without_duplicate_cancel() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(false).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let handle = fixture.prepared.lifecycle.handle_for_probe();
            fixture.window("a", None);
            server.admitted().await;
            tokio::time::timeout(DEADLINE, handle.wait_idle())
                .await
                .unwrap();
            let (control, stop) = streaming_stop_channel();
            control.stop();
            let result = fixture
                .prepared
                .lifecycle
                .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop)
                .await
                .unwrap();
            assert_eq!(result.terminal_reason, StreamingTerminalReason::Sealed);
            assert_record(&fixture.prepared.observer, false);
        })
        .await;
}

#[tokio::test]
async fn streaming_graph_identity_state_retires_between_windows() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(false).await;
            let mut fixture = Fixture::new(RealClock::new(), &server.url);
            let mut samples = Vec::new();
            for index in 1..=128 {
                let id = format!("unique-node-{index}");
                fixture.window(&id, None);
                fixture.window_completed(&id).await;
                fixture
                    .prepared
                    .lifecycle
                    .reports()
                    .finish_reports()
                    .await
                    .unwrap();
                if [32, 64, 128].contains(&index) {
                    let mut tracker =
                        aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
                    fixture
                        .prepared
                        .lifecycle
                        .record_identity_memory(&mut tracker);
                    let census = tracker.finish();
                    let retained = census
                        .components
                        .iter()
                        .filter(|row| {
                            matches!(
                                row.name.as_str(),
                                "graph.identity.issued"
                                    | "graph.identity.occurrences"
                                    | "graph.identity.template"
                                    | "graph.runtime.reports.uuid_tombstones"
                            )
                        })
                        .map(|row| (row.name.clone(), row.elements))
                        .collect::<Vec<_>>();
                    println!(
                        "streaming identity state after {index} drained requests: {retained:?}"
                    );
                    samples.push(retained);
                }
            }
            for retained in samples {
                assert!(
                    !retained.is_empty(),
                    "the identity census must observe its owner"
                );
                assert!(
                    retained.iter().all(|(_, count)| *count == 0),
                    "completed requests cannot retain per-request identity state: {retained:?}"
                );
            }
            let (_, stop) = streaming_stop_channel();
            fixture
                .prepared
                .lifecycle
                .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop)
                .await
                .unwrap();
        })
        .await;
}

#[tokio::test]
async fn streaming_graph_native_request_ids_repeat_and_depend_on_seed() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = Server::start(false).await;
            let mut ids = Vec::new();
            for seed in [7, 7, 8] {
                let mut fixture = Fixture::with_seed(RealClock::new(), &server.url, seed);
                fixture.window("same-node", None);
                fixture.window_completed("same-node").await;
                let (_, stop) = streaming_stop_channel();
                fixture
                    .prepared
                    .lifecycle
                    .finish(Ok(outcome(StreamingTerminalReason::Sealed)), stop)
                    .await
                    .unwrap();
                let collection = fixture.prepared.observer.finish_with_records();
                assert_eq!(collection.records.len(), 1);
                ids.push(collection.records[0].0);
            }
            assert_eq!(ids[0], ids[1]);
            assert_ne!(ids[0], ids[2]);
        })
        .await;
}
