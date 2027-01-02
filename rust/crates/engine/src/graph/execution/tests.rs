// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter;
use aiperf_workloads::graph::policy::{
    DagChildTruncationLedger, GraphRequestBudget, StopConditionNodePolicy,
};
use aiperf_workloads::input::graph_input::CacheBustTarget;
use aiperf_workloads::timing::StopChecker;

struct StartupProbe(std::sync::atomic::AtomicUsize);

impl TracePlacementFactory for StartupProbe {
    fn create_backend(
        &self,
        _: usize,
        _: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(GraphPlacementError("startup probe reached".into()))
    }
}

/// Models a clock that does not need the virtual idle pump, without reading
/// wall time or starting a real reactor in a unit test.
struct NonVirtualStartupClock;
impl Clock for NonVirtualStartupClock {
    fn now_ns(&self) -> i64 {
        0
    }
    fn sleep(self: Rc<Self>, _: i64) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        panic!("startup must not sleep")
    }
    fn drive(
        self: Rc<Self>,
        _: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        panic!("startup must not drive time")
    }
}

#[test]
fn virtual_clock_thread_per_core_refuses_before_worker_startup() {
    let probe = Arc::new(StartupProbe(AtomicUsize::new(0)));
    let error = NativeRunnerGraphPlacementFactory
        .build(1, probe.clone(), Rc::new(SimClock::new()))
        .err()
        .expect("virtual thread-per-core must fail closed");
    assert!(error.to_string().contains("virtual clock"), "{error}");
    assert_eq!(probe.0.load(Ordering::SeqCst), 0);
}

#[test]
fn nonvirtual_clock_thread_per_core_reaches_worker_startup() {
    let probe = Arc::new(StartupProbe(AtomicUsize::new(0)));
    let error = NativeRunnerGraphPlacementFactory
        .build(1, probe.clone(), Rc::new(NonVirtualStartupClock))
        .err()
        .expect("probe intentionally refuses startup");
    assert!(
        error.to_string().contains("startup probe reached"),
        "{error}"
    );
    assert_eq!(probe.0.load(Ordering::SeqCst), 1);
}

#[test]
fn virtual_clock_inline_reaches_worker_startup() {
    let probe = Arc::new(StartupProbe(AtomicUsize::new(0)));
    let error = InlineGraphPlacementFactory
        .build(1, probe.clone(), Rc::new(SimClock::new()))
        .err()
        .expect("probe intentionally refuses startup");
    assert!(
        error.to_string().contains("startup probe reached"),
        "{error}"
    );
    assert_eq!(probe.0.load(Ordering::SeqCst), 1);
}

/// The static-graph terminal supplement is emitted for `generated_agent` and
/// `weka_trace`. Both lower to the same static-graph program and stamp the same
/// loader metadata. The remaining recorded-trace formats still do not emit it.
#[test]
fn static_graph_terminal_supplement_formats_are_generated_agent_and_weka_trace() {
    for emitting in ["generated_agent", "weka_trace"] {
        assert!(
            emits_static_graph_terminal_supplement(emitting),
            "{emitting} must emit the static-graph terminal supplement"
        );
    }
    for recorded in ["tracelab", "dynamo_trace", "aiperf_trace"] {
        assert!(
            !emits_static_graph_terminal_supplement(recorded),
            "{recorded} must not emit the static-graph terminal supplement"
        );
    }
}

#[async_trait(?Send)]
trait CompleteTestTrace: TracePlacement {
    /// Existing full-lifecycle fixtures await both explicit native boundaries.
    async fn execute_test_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let trace_id = program.profiling.trace.id.clone();
        let execution = TracePlacement::execute_trace(self, program, cancellation).await;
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

impl<T: TracePlacement + ?Sized> CompleteTestTrace for T {}

/// Authored-length accounting over the builtin tokenizer.
pub(super) fn authored_accounting() -> Option<RecordTokenAccounting> {
    Some(RecordTokenAccounting::new(
        Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        Arc::new(AuthoredInputTokenCounter),
    ))
}
use aiperf_core::endpoints::models::EndpointResult;
#[cfg(feature = "grpc")]
use aiperf_core::endpoints::models::Media;
use aiperf_core::model::graph::driver::TraceDriverSpec;
use aiperf_core::model::graph::model::ExecutableGraphNode;
use aiperf_workloads::graph::supplement::TraceTerminalSupplement;
use {
    aiperf_core::endpoints::ChatEndpoint, aiperf_core::endpoints::EffectiveEndpointConfig,
    aiperf_core::endpoints::Endpoint, aiperf_core::endpoints::EndpointDescriptor,
    aiperf_core::endpoints::EndpointFactory, aiperf_core::endpoints::EndpointRegistry,
    aiperf_core::endpoints::EndpointRegistryBuilder, aiperf_core::endpoints::EndpointType,
    aiperf_core::endpoints::PreparedEndpoint, aiperf_core::endpoints::RawEndpointConfig,
    aiperf_core::endpoints::StatelessEndpointFactory,
};
use {
    aiperf_core::model::graph::input::GraphInputBundle,
    aiperf_core::model::graph::input::GraphInputMetadata,
};
use {aiperf_core::segment_store::LayeredSegmentBuilder, aiperf_core::segment_store::SegmentStore};
use {
    aiperf_workloads::graph::driver::TraceDriverCapabilities,
    aiperf_workloads::graph::driver::TraceDriverContext,
    aiperf_workloads::graph::driver::TraceDriverError,
    aiperf_workloads::graph::driver::TraceIdentity,
    aiperf_workloads::graph::driver::TraceStageDirective,
    aiperf_workloads::graph::driver::TraceStageResult,
    aiperf_workloads::graph::driver::WorkerIdentity,
};
use {aiperf_workloads::graph::tools, aiperf_workloads::graph::tools::agent};
use {
    aiperf_workloads::graph::tools::RecordedReplayAgentLoopFactories,
    aiperf_workloads::graph::tools::RecordedReplayTraceProgramDriverFactory,
    aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory,
    aiperf_workloads::graph::tools::TraceProgramDriver,
    aiperf_workloads::graph::tools::TraceProgramDriverFactory,
};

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

/// Lower a `dag_jsonl` source through the production loader so roster tests
/// exercise the graph shape production actually emits.
fn lowered_dag_jsonl(value: serde_json::Value) -> (GraphTraceProgram, Arc<dyn SegmentStore>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");
    let bundle = runtime.block_on(async {
        aiperf_workloads::graph::input::compile_dag_jsonl_input(
            aiperf_workloads::dataset::graph_input_config::GraphInputConfig {
                load: aiperf_workloads::dataset::loader::LoadConfig::new(
                    aiperf_workloads::dataset::loader::DatasetSource::Inline(value),
                ),
                root_limit: None,
            },
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .expect("dag_jsonl lowers")
    });
    drop(runtime);
    let program = bundle.programs.into_iter().next().expect("one root trace");
    (program, bundle.segments)
}

/// The lowered node id for one lineage session's turn.
fn lowered_node_id(
    graph: &aiperf_core::model::graph::model::GraphRecord,
    session: &str,
    turn: u64,
) -> String {
    graph
        .nodes
        .iter()
        .find_map(|(node_id, node)| {
            let node = node.as_llm()?;
            (metadata_string(node, "lineage_session") == Some(session)
                && metadata_u64(node, "turn_index") == Some(turn))
            .then(|| node_id.clone())
        })
        .unwrap_or_else(|| panic!("no lowered node for {session:?} turn {turn}"))
}

#[test]
fn branch_roster_marks_production_dag_jsonl_joins_without_counting_authored_delays() {
    let (program, _segments) = lowered_dag_jsonl(serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["child-a","child-b"],"join_at":1}]},
            {"messages":[{"role":"user","content":"root-1"}]}
        ]},
        {"session_id":"child-a","turns":[
            {"messages":[{"role":"user","content":"a-0"}],"delay":60}
        ]},
        {"session_id":"child-b","turns":[
            {"messages":[{"role":"user","content":"b-0"}]}
        ]}
    ]));
    let graph = &program.profiling.graph;
    let roster = build_branch_roster(graph);
    let join = lowered_node_id(graph, "root", 1);
    let delayed_child = lowered_node_id(graph, "child-a", 0);
    assert!(
        roster[&join].join,
        "the child-terminal ChannelRequirement join is a join turn"
    );
    assert_eq!(
        roster[&join].prerequisites.len(),
        2,
        "both child sessions are join prerequisites"
    );
    assert!(
        !roster[&delayed_child].delayed,
        "an authored delay is not a recorded turn-0 start offset"
    );
    assert!(!roster[&lowered_node_id(graph, "child-b", 0)].join);
    assert!(!roster[&lowered_node_id(graph, "root", 0)].join);
}

/// The generated-agent shape: a blocking parent turn depends only on its
/// child's final request, so when the children are cut off mid-tree the join
/// node never reaches readiness. The oracle's `on_child_stopped` still releases
/// the gate, so the refused join dispatch counts.
#[test]
fn a_join_released_by_a_stopped_child_counts_even_when_it_never_scheduled() {
    let (program, _segments) = lowered_dag_jsonl(delayed_child_dag());
    let graph = &program.profiling.graph;
    let roster = build_branch_roster(graph);
    let join = lowered_node_id(graph, "root", 1);
    let entry = &roster[&join];
    assert!(entry.join);
    let activated = HashSet::new();
    let dispatched = HashSet::new();
    let child = |terminal_ok: bool, activated: bool| BranchSessionOutcome {
        depth: 1,
        terminal_ok,
        activated,
        ..BranchSessionOutcome::default()
    };
    let stopped = HashMap::from([
        ("child-a".to_owned(), child(false, true)),
        ("child-b".to_owned(), child(true, true)),
    ]);
    assert!(
        join_is_released(entry, &join, &activated, &dispatched, &stopped, true),
        "a stopped child satisfies the gate and the refused join is suppressed"
    );
    let never_spawned = HashMap::from([
        (
            "child-a".to_owned(),
            BranchSessionOutcome {
                depth: 1,
                ..BranchSessionOutcome::default()
            },
        ),
        ("child-b".to_owned(), child(true, true)),
    ]);
    assert!(
        !join_is_released(entry, &join, &activated, &dispatched, &never_spawned, true),
        "a child whose spawn point was never reached leaves the gate unreleased"
    );
    let dispatched_join: HashSet<String> = [join.clone()].into_iter().collect();
    assert!(
        !join_is_released(entry, &join, &activated, &dispatched_join, &stopped, true),
        "a join that fired is never suppressed"
    );
}

#[test]
fn graph_profile_binding_refuses_ws_only_endpoint_over_http() {
    let bind = |endpoint_id: &str| {
        PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![
                aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                    profile_id: "default".into(),
                    endpoint_id: EndpointId::new(endpoint_id).unwrap(),
                    config: RawEndpointConfig {
                        urls: vec!["http://127.0.0.1:1".into()],
                        ..RawEndpointConfig::default()
                    },
                    connection_reuse: ConnectionReuseStrategy::Pooled,
                    client: Default::default(),
                    session_header: None,
                },
            ]),
            authored_accounting(),
            Arc::new(crate::request::http_execution::HttpNativeExecution::new(
                Arc::new(crate::request::turn_execution::HttpExecutionFactory),
            )),
            None,
            GraphCaptureSwitches::default(),
        )
    };
    // A WebSocket-only endpoint over the HTTP transport fails at profile
    // binding rather than sending a Responses-shaped request to a realtime
    // provider; the refusal keys on the declared fallback capability.
    let error = match bind("realtime") {
        Ok(_) => panic!("realtime over HTTP must be refused at profile binding"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("no HTTP/SSE fallback") && error.contains("realtime"),
        "unexpected refusal text: {error}"
    );
    // Capability-keyed, not family-keyed: an ordinary HTTP endpoint binds.
    bind("chat").unwrap_or_else(|error| panic!("chat over HTTP must still bind: {error}"));
    // Responses declares WebSocket capabilities WITH fallback support, so
    // it enters the capability branch and is admitted over HTTP.
    bind("responses").unwrap_or_else(|error| {
        panic!("responses over HTTP must bind via declared HTTP/SSE fallback: {error}")
    });
}

struct RecordingTraceDriverFactory {
    created: Arc<AtomicUsize>,
    ran: Arc<AtomicUsize>,
}

impl TraceProgramDriverFactory for RecordingTraceDriverFactory {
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
        self.created.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(RecordingTraceDriver {
            ran: self.ran.clone(),
        }))
    }
}

struct RecordingTraceDriver {
    ran: Arc<AtomicUsize>,
}

struct StagedTraceDriverFactory {
    observations: Arc<Mutex<Vec<String>>>,
    dispatches: Arc<Mutex<Vec<String>>>,
    blocks_open: bool,
    blocks_stage: bool,
    feedback_stage: bool,
    executes_after_completion: bool,
}

impl TraceProgramDriverFactory for StagedTraceDriverFactory {
    fn capabilities(
        &self,
        _spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        Ok(TraceDriverCapabilities {
            has_live_turns: true,
            ..TraceDriverCapabilities::default()
        })
    }

    fn create(
        &self,
        _worker: WorkerIdentity,
        trace: &TraceIdentity,
        _spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        Ok(Box::new(StagedTraceDriver {
            trace: trace.clone(),
            observations: self.observations.clone(),
            dispatcher: Rc::new(OrderedToolDispatcher(self.dispatches.clone())),
            blocks_open: self.blocks_open,
            blocks_stage: self.blocks_stage,
            feedback_stage: self.feedback_stage,
            executes_after_completion: self.executes_after_completion,
            state: 0,
        }))
    }
}

struct StagedTraceDriver {
    trace: TraceIdentity,
    observations: Arc<Mutex<Vec<String>>>,
    dispatcher: Rc<dyn tools::ToolDispatcher>,
    blocks_open: bool,
    blocks_stage: bool,
    feedback_stage: bool,
    executes_after_completion: bool,
    state: u8,
}

struct TerminalOutputStagedTraceDriverFactory {
    observations: Arc<Mutex<Vec<TraceStageResult>>>,
}

impl TraceProgramDriverFactory for TerminalOutputStagedTraceDriverFactory {
    fn capabilities(
        &self,
        _spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        Ok(TraceDriverCapabilities {
            has_live_turns: true,
            ..TraceDriverCapabilities::default()
        })
    }

    fn create(
        &self,
        _worker: WorkerIdentity,
        trace: &TraceIdentity,
        _spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        Ok(Box::new(TerminalOutputStagedTraceDriver {
            trace: trace.clone(),
            observations: self.observations.clone(),
            dispatcher: Rc::new(TerminalOutputToolDispatcher),
            terminal_outputs: vec!["tool-output".into()],
            selected_outputs: BTreeMap::new(),
            state: 0,
        }))
    }
}

struct TerminalOutputStagedTraceDriver {
    trace: TraceIdentity,
    observations: Arc<Mutex<Vec<TraceStageResult>>>,
    dispatcher: Rc<dyn tools::ToolDispatcher>,
    terminal_outputs: Vec<String>,
    selected_outputs: BTreeMap<String, Handle>,
    state: u8,
}

#[async_trait(?Send)]
impl TraceProgramDriver for TerminalOutputStagedTraceDriver {
    fn tool_dispatcher(&self) -> Option<Rc<dyn tools::ToolDispatcher>> {
        Some(self.dispatcher.clone())
    }

    fn stage_bound(&self) -> Option<std::num::NonZeroU32> {
        std::num::NonZeroU32::new(2)
    }

    fn terminal_output_channels(&self) -> &[String] {
        &self.terminal_outputs
    }

    async fn next_stage(
        &mut self,
        _context: &TraceDriverContext<'_>,
    ) -> Result<Option<TraceStageDirective>, TraceDriverError> {
        match self.state {
            0 => {
                self.state = 1;
                Ok(Some(TraceStageDirective::Execute(tool_only_plan(
                    &self.trace.trace_id,
                    &["static-terminal"],
                ))))
            }
            2 => {
                self.state = 3;
                Ok(Some(TraceStageDirective::Execute(tool_only_plan(
                    &self.trace.trace_id,
                    &["dynamic-terminal"],
                ))))
            }
            4 => {
                self.state = 5;
                Ok(Some(TraceStageDirective::Complete(
                    TraceTerminalSupplement::new(
                        self.trace.run_id.clone(),
                        self.trace.trajectory_id.clone(),
                        self.trace.trace_id.clone(),
                        7,
                        "terminal-output-staged-test",
                    )
                    .with_terminal_outputs(self.selected_outputs.clone()),
                )))
            }
            _ => Err(TraceDriverError::new(
                "terminal-output staged test driver advanced out of order",
            )),
        }
    }

    async fn observe_stage(&mut self, result: TraceStageResult) -> Result<(), TraceDriverError> {
        if !matches!(self.state, 1 | 3) || result.terminal_status != GraphReplyStatus::Completed {
            return Err(TraceDriverError::new(
                "terminal-output staged test driver observed an invalid result",
            ));
        }
        let handle = result
            .output_handles
            .get("tool-output")
            .copied()
            .ok_or_else(|| {
                TraceDriverError::new("executor did not provide the declared terminal output")
            })?;
        self.selected_outputs.insert("tool-output".into(), handle);
        self.observations.lock().unwrap().push(result);
        self.state += 1;
        Ok(())
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        panic!("terminal-output staged driver must execute through the stage loop")
    }
}

struct TerminalOutputToolDispatcher;

#[async_trait(?Send)]
impl tools::ToolDispatcher for TerminalOutputToolDispatcher {
    async fn open_trace(
        &self,
        _context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }

    async fn dispatch(
        &self,
        request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        Ok(tools::ToolDispatchResult::completed(
            request.call_id,
            0,
            Bytes::from(request.command),
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }
}

#[async_trait(?Send)]
impl TraceProgramDriver for StagedTraceDriver {
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        if self.blocks_open {
            std::future::pending::<()>().await;
        }
        Ok(())
    }

    fn tool_dispatcher(&self) -> Option<Rc<dyn tools::ToolDispatcher>> {
        Some(self.dispatcher.clone())
    }

    fn stage_bound(&self) -> Option<std::num::NonZeroU32> {
        std::num::NonZeroU32::new(if self.executes_after_completion { 2 } else { 1 })
    }

    async fn next_stage(
        &mut self,
        _context: &TraceDriverContext<'_>,
    ) -> Result<Option<TraceStageDirective>, TraceDriverError> {
        if self.blocks_stage {
            std::future::pending::<()>().await;
        }
        match self.state {
            0 => {
                self.state = 1;
                let command = if self.executes_after_completion {
                    "complete"
                } else {
                    "inspect"
                };
                let mut plan = tool_only_plan(&self.trace.trace_id, &[command]);
                if self.executes_after_completion {
                    let Some(ExecutableGraphNode::Tool(tool)) =
                        Arc::make_mut(&mut plan.graph.nodes).get_mut("tool")
                    else {
                        panic!("tool-only test plan has one tool node")
                    };
                    tool.execution_semantics =
                        aiperf_core::model::graph::model::ToolExecutionSemantics::OpenlabRecordedReplay;
                }
                if self.feedback_stage {
                    plan.graph.edges[0].source = "tool".into();
                }
                Ok(Some(TraceStageDirective::Execute(plan)))
            }
            2 if self.executes_after_completion => {
                self.state = 3;
                Ok(Some(TraceStageDirective::Execute(tool_only_plan(
                    &self.trace.trace_id,
                    &["must-not-dispatch"],
                ))))
            }
            2 | 4 => {
                self.state += 1;
                Ok(Some(TraceStageDirective::Complete(
                    TraceTerminalSupplement::new(
                        self.trace.run_id.clone(),
                        self.trace.trajectory_id.clone(),
                        self.trace.trace_id.clone(),
                        7,
                        "staged-test",
                    ),
                )))
            }
            _ => Err(TraceDriverError::new(
                "staged test driver advanced out of order",
            )),
        }
    }

    async fn observe_stage(&mut self, result: TraceStageResult) -> Result<(), TraceDriverError> {
        if !matches!(
            (
                self.executes_after_completion,
                self.state,
                result.terminal_status
            ),
            (false, 1, GraphReplyStatus::Completed)
                | (true, 1, GraphReplyStatus::TraceCompleted)
                | (true, 3, GraphReplyStatus::Completed)
        ) {
            return Err(TraceDriverError::new(
                "staged test driver observed an invalid result",
            ));
        }
        self.observations.lock().unwrap().push(result.plan_identity);
        self.state += 1;
        Ok(())
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        panic!("staged driver must execute through the stage loop")
    }
}

struct PendingOpenDriverFactory {
    dropped: Arc<AtomicUsize>,
}

impl TraceProgramDriverFactory for PendingOpenDriverFactory {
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
        Ok(Box::new(PendingOpenDriver {
            dropped: self.dropped.clone(),
        }))
    }
}

struct PendingOpenDriver {
    dropped: Arc<AtomicUsize>,
}

impl Drop for PendingOpenDriver {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait(?Send)]
impl TraceProgramDriver for PendingOpenDriver {
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        std::future::pending::<()>().await;
        Ok(())
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        panic!("permanently pending driver never reaches graph execution")
    }
}

struct DelayedDispatcherOpenTraceDriverFactory {
    events: Arc<Mutex<Vec<String>>>,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl TraceProgramDriverFactory for DelayedDispatcherOpenTraceDriverFactory {
    fn capabilities(
        &self,
        _spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        Ok(TraceDriverCapabilities::default())
    }

    fn create(
        &self,
        _worker: WorkerIdentity,
        trace: &TraceIdentity,
        _spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        Ok(Box::new(DelayedDispatcherOpenTraceDriver {
            trace: trace.clone(),
            dispatcher: Rc::new(DelayedOpenToolDispatcher {
                events: self.events.clone(),
                started: self.started.clone(),
                release: self.release.clone(),
            }),
        }))
    }
}

struct DelayedDispatcherOpenTraceDriver {
    trace: TraceIdentity,
    dispatcher: Rc<dyn tools::ToolDispatcher>,
}

#[async_trait(?Send)]
impl TraceProgramDriver for DelayedDispatcherOpenTraceDriver {
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        let execution = context.execution.as_ref().ok_or_else(|| {
            TraceDriverError::new("delayed dispatcher test requires worker execution context")
        })?;
        self.dispatcher
            .open_trace(tools::TraceOpenContext {
                trace: &self.trace,
                environment: None,
                workspace: None,
                clock: execution.clock,
                segments: execution.segments,
                invocation: execution.invocation,
            })
            .await
            .map_err(|error| TraceDriverError::new(error.to_string()))
    }

    async fn close(&mut self) -> Result<(), TraceDriverError> {
        self.dispatcher
            .close_trace(&self.trace)
            .await
            .map_err(|error| TraceDriverError::new(error.to_string()))
    }

    async fn abort_open(&mut self) -> Result<(), TraceDriverError> {
        self.close().await
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        panic!("aborted delayed dispatcher test never runs the graph")
    }
}

struct DelayedOpenToolDispatcher {
    events: Arc<Mutex<Vec<String>>>,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait(?Send)]
impl tools::ToolDispatcher for DelayedOpenToolDispatcher {
    async fn open_trace(
        &self,
        _context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        self.events
            .lock()
            .expect("dispatcher events are available")
            .push("dispatcher:open".into());
        self.started.notify_one();
        self.release.notified().await;
        self.events
            .lock()
            .expect("dispatcher events are available")
            .push("dispatcher:opened".into());
        Ok(())
    }

    async fn dispatch(
        &self,
        _request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        Err(tools::ToolDispatchError::new(
            "delayed dispatcher test does not execute tools",
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        self.events
            .lock()
            .expect("dispatcher events are available")
            .push("dispatcher:close".into());
        Ok(())
    }
}

struct OrderedTraceDriverFactory(Arc<Mutex<Vec<&'static str>>>);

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
        panic!("placement must use the owned-session lifecycle, not the prepass")
    }
}

struct CallIdRecordingToolDispatcherFactory(Arc<Mutex<Vec<(String, String)>>>);

impl tools::ToolDispatcherFactory for CallIdRecordingToolDispatcherFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
        Ok(Rc::new(CallIdRecordingToolDispatcher(self.0.clone())))
    }
}

struct CallIdRecordingToolDispatcher(Arc<Mutex<Vec<(String, String)>>>);

#[async_trait(?Send)]
impl tools::ToolDispatcher for CallIdRecordingToolDispatcher {
    async fn open_trace(
        &self,
        _context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }

    async fn dispatch(
        &self,
        request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        self.0
            .lock()
            .unwrap()
            .push((request.call_id.clone(), request.command.clone()));
        Ok(tools::ToolDispatchResult::completed(
            request.call_id,
            0,
            Bytes::new(),
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }
}

struct OrderedToolDispatcherFactory(Arc<Mutex<Vec<String>>>);

impl tools::ToolDispatcherFactory for OrderedToolDispatcherFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
        Ok(Rc::new(OrderedToolDispatcher(self.0.clone())))
    }
}

struct OrderedToolDispatcher(Arc<Mutex<Vec<String>>>);

#[async_trait(?Send)]
impl tools::ToolDispatcher for OrderedToolDispatcher {
    async fn open_trace(
        &self,
        _context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        self.0.lock().unwrap().push("open".into());
        Ok(())
    }

    async fn dispatch(
        &self,
        request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        let output = if request.command == "complete" {
            Bytes::from_static(b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nanswer")
        } else {
            Bytes::new()
        };
        self.0.lock().unwrap().push(request.command);
        Ok(tools::ToolDispatchResult::completed(
            request.call_id,
            0,
            output,
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        self.0.lock().unwrap().push("close".into());
        Ok(())
    }
}

struct FailingCloseTraceDriverFactory(Arc<AtomicUsize>);

impl TraceProgramDriverFactory for FailingCloseTraceDriverFactory {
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
        Ok(Box::new(FailingCloseTraceDriver(self.0.clone())))
    }
}

struct FailingCloseTraceDriver(Arc<AtomicUsize>);

#[async_trait(?Send)]
impl TraceProgramDriver for FailingCloseTraceDriver {
    async fn close(&mut self) -> Result<(), TraceDriverError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(TraceDriverError::new("cleanup failure"))
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        panic!("placement must not run the driver prepass")
    }
}

#[async_trait(?Send)]
impl TraceProgramDriver for RecordingTraceDriver {
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn run(
        &mut self,
        _program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        Ok(TraceTerminalSupplement::new(
            context.trace.run_id.clone(),
            context.trace.trajectory_id.clone(),
            context.trace.trace_id.clone(),
            7,
            "recording",
        ))
    }
}

struct UnusedGraphEndpointRuntime;

impl GraphEndpointRuntime for UnusedGraphEndpointRuntime {
    fn materialize(&self, _input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        Err(anyhow!(
            "empty graph test must not materialize an endpoint request"
        ))
    }

    fn transport_label(&self) -> &'static str {
        "test"
    }
}

/// Records the `session_num` of every prepared endpoint request, then
/// fails materialization exactly like [`UnusedGraphEndpointRuntime`]: the
/// assertion target is the session slot the backend stamped onto the
/// request, not a completed dispatch. Under `OnFailure::Continue` the
/// failure drains as an empty node and the trace completes.
#[derive(Default)]
struct SessionNumCapturingEndpointRuntime {
    session_nums: Rc<RefCell<Vec<u64>>>,
    /// The request identity each request would carry as `x_correlation_id`.
    wire_ids: Rc<RefCell<Vec<String>>>,
}

impl GraphEndpointRuntime for SessionNumCapturingEndpointRuntime {
    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        self.session_nums.borrow_mut().push(input.session_num);
        self.wire_ids.borrow_mut().push(input.trace_id);
        Err(anyhow!(
            "session-num capture test must not dispatch an endpoint request"
        ))
    }

    fn transport_label(&self) -> &'static str {
        "test"
    }
}

#[derive(Default)]
struct PlacementLifecycleCounts {
    opened: AtomicUsize,
    close_started: AtomicUsize,
    closed: AtomicUsize,
}

struct CleanupRecordingContainerRuntime {
    removed: Arc<AtomicUsize>,
}

struct SuspendingCleanupContainerRuntime {
    remove_started: Arc<AtomicUsize>,
    fallback_removes: Arc<AtomicUsize>,
}

#[async_trait(?Send)]
impl tools::ContainerRuntime for CleanupRecordingContainerRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), tools::ToolSandboxError> {
        Ok(())
    }

    async fn create(
        &self,
        _spec: &tools::ContainerCreateSpec,
    ) -> Result<tools::ContainerId, tools::ToolSandboxError> {
        Ok(tools::ContainerId::new("cancellation-cleanup"))
    }

    async fn start(&self, _id: &tools::ContainerId) -> Result<(), tools::ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &tools::ContainerId,
        _argv: &[std::ffi::OsString],
    ) -> Result<Box<dyn tools::FramedCommandIo>, tools::ToolSandboxError> {
        Err(tools::ToolSandboxError::new(
            "cleanup test must not execute a Docker command",
        ))
    }

    async fn force_remove(
        &self,
        _id: &tools::ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), tools::ToolSandboxError> {
        self.removed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<tools::ContainerId>, tools::ToolSandboxError> {
        Ok(Vec::new())
    }
}

#[async_trait(?Send)]
impl tools::ContainerRuntime for SuspendingCleanupContainerRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), tools::ToolSandboxError> {
        Ok(())
    }

    async fn create(
        &self,
        _spec: &tools::ContainerCreateSpec,
    ) -> Result<tools::ContainerId, tools::ToolSandboxError> {
        Ok(tools::ContainerId::new("suspended-cleanup"))
    }

    async fn start(&self, _id: &tools::ContainerId) -> Result<(), tools::ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &tools::ContainerId,
        _argv: &[std::ffi::OsString],
    ) -> Result<Box<dyn tools::FramedCommandIo>, tools::ToolSandboxError> {
        Err(tools::ToolSandboxError::new(
            "cleanup test must not execute a Docker command",
        ))
    }

    async fn force_remove(
        &self,
        _id: &tools::ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), tools::ToolSandboxError> {
        self.remove_started.fetch_add(1, Ordering::SeqCst);
        std::future::pending().await
    }

    fn force_remove_on_drop(&self, _id: &tools::ContainerId) {
        self.fallback_removes.fetch_add(1, Ordering::SeqCst);
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<tools::ContainerId>, tools::ToolSandboxError> {
        Ok(Vec::new())
    }
}

struct SuspendingOpenLifecycleFactoryFactory(Arc<PlacementLifecycleCounts>);

impl agent::AgentInvocationLeaseFactoryFactory for SuspendingOpenLifecycleFactoryFactory {
    fn create(
        &self,
        _trace_id: &str,
        _root_dispatcher: Rc<dyn tools::ToolDispatcher>,
    ) -> Result<Box<dyn agent::AgentInvocationLeaseFactory>, agent::AgentLoopError> {
        Ok(Box::new(SuspendingOpenLifecycleFactory(self.0.clone())))
    }
}

struct SuspendingOpenLifecycleFactory(Arc<PlacementLifecycleCounts>);

impl agent::AgentInvocationLeaseFactory for SuspendingOpenLifecycleFactory {
    fn begin_open(
        &self,
        _request: &agent::AgentInvocationRequest,
        _parent: Option<&dyn agent::AgentInvocationLease>,
    ) -> Result<Box<dyn agent::AgentInvocationLeaseOpening>, agent::AgentLoopError> {
        self.0.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(SuspendingOpenLifecycleOpening(self.0.clone())))
    }
}

struct SuspendingOpenLifecycleOpening(Arc<PlacementLifecycleCounts>);

#[async_trait(?Send)]
impl agent::AgentInvocationLeaseOpening for SuspendingOpenLifecycleOpening {
    async fn open(
        &mut self,
    ) -> Result<Box<dyn agent::AgentInvocationLease>, agent::AgentLoopError> {
        std::future::pending().await
    }

    fn cancel_on_drop(&mut self) {
        self.0.closed.fetch_add(1, Ordering::SeqCst);
    }
}

struct SuspendingCloseLifecycleFactoryFactory {
    counts: Arc<PlacementLifecycleCounts>,
    release: Arc<tokio::sync::Notify>,
}

impl agent::AgentInvocationLeaseFactoryFactory for SuspendingCloseLifecycleFactoryFactory {
    fn create(
        &self,
        _trace_id: &str,
        _root_dispatcher: Rc<dyn tools::ToolDispatcher>,
    ) -> Result<Box<dyn agent::AgentInvocationLeaseFactory>, agent::AgentLoopError> {
        Ok(Box::new(SuspendingCloseLifecycleFactory {
            counts: self.counts.clone(),
            release: self.release.clone(),
        }))
    }
}

struct SuspendingCloseLifecycleFactory {
    counts: Arc<PlacementLifecycleCounts>,
    release: Arc<tokio::sync::Notify>,
}

impl agent::AgentInvocationLeaseFactory for SuspendingCloseLifecycleFactory {
    fn begin_open(
        &self,
        _request: &agent::AgentInvocationRequest,
        _parent: Option<&dyn agent::AgentInvocationLease>,
    ) -> Result<Box<dyn agent::AgentInvocationLeaseOpening>, agent::AgentLoopError> {
        self.counts.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(SuspendingCloseLifecycleOpening {
            counts: self.counts.clone(),
            release: self.release.clone(),
        }))
    }
}

struct SuspendingCloseLifecycleOpening {
    counts: Arc<PlacementLifecycleCounts>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait(?Send)]
impl agent::AgentInvocationLeaseOpening for SuspendingCloseLifecycleOpening {
    async fn open(
        &mut self,
    ) -> Result<Box<dyn agent::AgentInvocationLease>, agent::AgentLoopError> {
        Ok(Box::new(SuspendingCloseLifecycleLease {
            counts: self.counts.clone(),
            release: self.release.clone(),
        }))
    }

    fn cancel_on_drop(&mut self) {
        self.counts.closed.fetch_add(1, Ordering::SeqCst);
    }
}

struct SuspendingCloseLifecycleLease {
    counts: Arc<PlacementLifecycleCounts>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait(?Send)]
impl agent::AgentInvocationLease for SuspendingCloseLifecycleLease {
    fn dispatcher(&self) -> Rc<dyn tools::ToolDispatcher> {
        Rc::new(tools::test_support::InMemoryToolDispatcher::default())
    }

    fn close_on_drop(&mut self) {
        self.counts.closed.fetch_add(1, Ordering::SeqCst);
    }

    async fn close(&mut self) -> Result<(), agent::AgentLoopError> {
        self.counts.close_started.fetch_add(1, Ordering::SeqCst);
        self.release.notified().await;
        self.counts.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn prepared_bundle_mints_a_replay_identity_for_recorded_replay_programs() {
    let bundle = GraphInputBundle {
        programs: vec![empty_recorded_program("recorded-trace")],
        segments: Arc::new(LayeredSegmentStore::default()),
        metadata: GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 1,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };

    let rng_root = RngRoot::new(Some(19));
    let identity =
        replay_run_identity_for_bundle(&bundle, &rng_root, "openlab:overlay:recorded-trace");

    assert_eq!(
        identity.map(|identity| identity.label().to_owned()),
        Some("openlab:overlay:recorded-trace".to_owned())
    );
}

fn empty_recorded_program(trace_id: &str) -> GraphTraceProgram {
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

fn tool_only_plan(trace_id: &str, commands: &[&str]) -> GraphTracePlan {
    let mut graph = aiperf_core::model::graph::model::GraphRecord::default();
    Arc::make_mut(&mut graph.state).insert(
        "tool-output".into(),
        aiperf_core::model::graph::model::ChannelSpec {
            channel_type: aiperf_core::model::graph::model::ChannelType::Messages,
            reducer: aiperf_core::model::graph::model::ReducerName::AddMessages,
            unused_output: false,
        },
    );
    Arc::make_mut(&mut graph.nodes).insert(
        "tool".into(),
        ExecutableGraphNode::Tool(aiperf_core::model::graph::model::ToolNode {
            output: "tool-output".into(),
            commands: commands.iter().map(|command| (*command).into()).collect(),
            tool_call_ids: Vec::new(),
            dispositions: Vec::new(),
            execution_semantics: Default::default(),
            timeout_ns: None,
        }),
    );
    graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: aiperf_core::model::graph::model::START_NODE_ID.into(),
            target: "tool".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: "tool".into(),
            target: aiperf_core::model::graph::model::END_NODE_ID.into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    GraphTracePlan {
        graph,
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    }
}

fn empty_graph_worker(trace_driver: Arc<dyn TraceProgramDriverFactory>) -> GraphWorkerBackend {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    empty_graph_worker_with_clock(trace_driver, clock)
}

pub(super) fn empty_graph_worker_with_clock(
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    clock: Rc<dyn Clock>,
) -> GraphWorkerBackend {
    let segments: Arc<dyn SegmentStore> = Arc::new(LayeredSegmentStore::default());
    let observer = Rc::new(NativeMetricsObserver::new(
        clock.clone(),
        123,
        MetricsConfig::default(),
    ));
    GraphWorkerBackend {
        request_identity_scope: request_identity::worker_scope(0, 0, 0),
        clock: clock.clone(),
        endpoint_runtime: Rc::new(UnusedGraphEndpointRuntime),
        materializer: Rc::new(SegmentItemsMaterializer::new(segments.clone())),
        segments,
        catalog: None,
        catalog_view: RefCell::new(None),
        replay_run_identity: Some(aiperf_workloads::graph::replay::ReplayRunIdentity::mint(
            RngRoot::new(Some(1)),
            "test-run",
        )),
        observer: observer.clone(),
        request_observer: observer,
        idle_observer: None,
        pending_reports: RefCell::new(HashMap::new()),
        phase: Phase::Profiling,
        worker_id: 7,
        model: "test-model".into(),
        default_max_tokens: 1,
        // A hand-built unit worker is never the public authored route, so it
        // keeps the previous body behavior.
        bind_default_output_tokens: false,
        system_message: None,
        run_origin_ns: 123,
        raw_enabled: false,
        events: Arc::new(DiscardGraphExecutionEvents),
        node_policy: None,
        on_failure: OnFailure::Abort,
        cache_bust: None,
        ignore_trace_delays: false,
        absolute_start_offsets: false,
        recorded_schedule: RecordedSchedule::Off,
        // These hand-built workers carry no source format; the static-graph
        // supplement is never emitted for them.
        trace_format: String::new(),
        phase_replay_timers: None,
        trace_idle_gap_cap_seconds: None,
        trace_driver,
        prefill_slots: None,
        dag_think_rng_root: RngRoot::new(Some(1)),
        next_session: Cell::new(0),
        next_execution: Cell::new(0),
        cancelled: Cell::new(false),
        truncated: Cell::new(false),
        active: RefCell::new(HashMap::new()),
        playback_output: None,
        selected_outputs: None,
        selected_shards: None,
        context_overflow_substrings: Arc::from(Vec::<String>::new()),
    }
}

struct ReportAdmissionCapture {
    programs: Rc<RefCell<Vec<GraphTraceProgram>>>,
}

#[async_trait(?Send)]
impl TracePlacement for ReportAdmissionCapture {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(cancellation.is_none());
        let rejected = program.profiling.trace.id == "reject";
        self.programs.borrow_mut().push(program);
        if rejected {
            Err(TraceError::Other("fixture placement rejection".into()))
        } else {
            Ok(TraceCompletion::Exhausted)
        }
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // The admission-only fixture creates no native operation or report tail.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn controller_report_coordinate_is_not_replaced_by_worker_arrival_order() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let observed = Rc::new(RefCell::new(Vec::new()));
            let placement = ObservedRunnerGraphPlacement::new(
                Rc::new(ReportAdmissionCapture {
                    programs: observed.clone(),
                }),
                Arc::new(DiscardGraphExecutionEvents),
                false,
                Some(GraphReportSessionSequence::new(None)),
            );
            for (id, assigned) in [("preset", Some(17)), ("autonomous", None)] {
                let mut program = branch_tally_program(id);
                program.report_session_num = assigned;
                let execution = placement.execute_trace(program, None).await;
                assert!(execution.is_ok());
                let finalization = placement.finish_trace_reports(id, execution).await;
                finalization.reporting.unwrap();
                finalization.retirement.unwrap();
            }
            assert_eq!(
                observed
                    .borrow()
                    .iter()
                    .map(|program| program.report_session_num)
                    .collect::<Vec<_>>(),
                [Some(17), Some(0)]
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn graph_report_admissions_restart_per_phase_and_keep_sparse_group_residues() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let observed: Vec<_> = (0..3).map(|_| Rc::new(RefCell::new(Vec::new()))).collect();
            for (phase, counts) in [[4, 0, 1], [0, 2, 1]].into_iter().enumerate() {
                let sequences: Vec<_> = (0..3)
                    .map(|group| {
                        GraphReportSessionSequence::new(Some(
                            ModuloWorkerGroupPartition::new(group, 3).unwrap(),
                        ))
                    })
                    .collect();
                for (group, count) in counts.into_iter().enumerate() {
                    let placement = ObservedRunnerGraphPlacement::new(
                        Rc::new(ReportAdmissionCapture {
                            programs: observed[group].clone(),
                        }),
                        Arc::new(DiscardGraphExecutionEvents),
                        false,
                        Some(sequences[group].clone()),
                    );
                    for index in 0..count {
                        let rejected = phase == 1 && group == 1 && index == 0;
                        let id = if rejected {
                            "reject".to_owned()
                        } else {
                            format!("source-{index}")
                        };
                        let mut program = branch_tally_program(&id);
                        program.report_session_num = None;
                        let result = placement.execute_trace(program, None).await;
                        assert_eq!(result.is_err(), rejected);
                        let finalized = placement.finish_trace_reports(&id, result.clone()).await;
                        assert_eq!(finalized.execution, result);
                        finalized.reporting.unwrap();
                        finalized.retirement.unwrap();
                    }
                }
            }
            let ordinals: Vec<Vec<_>> = observed
                .iter()
                .map(|group| {
                    group
                        .borrow()
                        .iter()
                        .map(|program| program.report_session_num.unwrap())
                        .collect()
                })
                .collect();
            assert_eq!(ordinals, vec![vec![0, 3, 6, 9], vec![1, 4], vec![2, 2]]);
            let mut union: Vec<_> = ordinals.into_iter().flatten().collect();
            union.sort_unstable();
            assert_eq!(union, vec![0, 1, 2, 2, 3, 4, 6, 9]);
            let repeated = observed[2].borrow();
            assert_eq!(repeated[0].profiling.trace.id, "source-0");
            assert_eq!(repeated[1].profiling.trace.id, "source-0");
            assert_eq!(
                serde_json::to_value(&repeated[0].profiling).unwrap(),
                serde_json::to_value(&repeated[1].profiling).unwrap(),
            );
            assert_eq!(
                serde_json::to_value(&repeated[0].driver).unwrap(),
                serde_json::to_value(&repeated[1].driver).unwrap(),
            );
            assert_eq!(observed[1].borrow()[0].profiling.trace.id, "reject");
            assert_eq!(observed[1].borrow()[1].profiling.trace.id, "source-1");
            assert_eq!(observed[1].borrow()[1].report_session_num, Some(4));
        })
        .await;
}

struct DiscardGraphExecutionEvents;

impl GraphExecutionEventSink for DiscardGraphExecutionEvents {
    fn emit(&self, _event: GraphExecutionEvent) -> Result<(), TraceError> {
        Ok(())
    }
}

struct CompletingTracePlacement;

#[async_trait(?Send)]
impl TracePlacement for CompletingTracePlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::completed_by_node())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[derive(Default)]
struct CapturingTerminalSupplements(Mutex<Vec<TraceTerminalSupplement>>);

impl GraphExecutionEventSink for CapturingTerminalSupplements {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        if let GraphExecutionEvent::TraceSupplement { supplement } = event {
            self.0.lock().unwrap().push(supplement);
        }
        Ok(())
    }
}

/// Fails only `BranchTally` delivery, mimicking a closed phase-accounting
/// receiver; every other event passes through.
struct FailBranchTallyEvents;

impl GraphExecutionEventSink for FailBranchTallyEvents {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        match event {
            GraphExecutionEvent::BranchTally { .. } => Err(TraceError::Other(
                "graph execution event receiver closed".into(),
            )),
            _ => Ok(()),
        }
    }
}

/// One profiling plan whose graph carries a single DAG branch node
/// (`lineage_session` metadata), so `build_branch_roster` is non-empty and
/// the trace emits a `BranchTally` at the end of `execute_trace`. The node
/// is wired to START, so it dispatches — and fails against the unused
/// endpoint runtime. `on_failure` selects the trace result: `Abort` turns
/// the dispatch failure into the primary trace error; `Continue` drains it
/// as an empty node so the trace completes successfully.
///
/// The program is a genuine static graph (`driver.kind == "static_graph"`),
/// so the backend must be built with `StaticGraphTraceProgramDriverFactory`:
/// the driver-capability preflight in `execute_trace` runs before the
/// static-program branch, and the recorded-replay factory rejects the
/// `static_graph` kind there.
fn branch_tally_program(trace_id: &str) -> GraphTraceProgram {
    let mut node = empty_node();
    node.metadata
        .insert("lineage_session".into(), Value::from("child"));
    node.metadata.insert("agent_depth".into(), Value::from(1));
    node.metadata.insert("turn_index".into(), Value::from(0));
    let mut graph = aiperf_core::model::graph::model::GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert("child-turn-0".into(), ExecutableGraphNode::Llm(node));
    graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: aiperf_core::model::graph::model::START_NODE_ID.into(),
            target: "child-turn-0".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    GraphTraceProgram::static_graph(GraphTracePlan {
        graph,
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    })
}

/// One emitted branch tally: `(spawned, completed, errored, truncated,
/// delayed, joins-suppressed, parents-suspended, parents-resumed,
/// graphs-admitted, graphs-completed-to-end)`.
type BranchTallyRow = (u64, u64, u64, u64, u64, u64, u64, u64, u64, u64);

/// Captures every emitted branch-tally counter in the same order.
#[derive(Default)]
struct TallyCapture(Mutex<Vec<BranchTallyRow>>);

impl GraphExecutionEventSink for TallyCapture {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        if let GraphExecutionEvent::BranchTally {
            children_spawned,
            children_completed,
            children_errored,
            children_truncated,
            children_delayed,
            joins_suppressed,
            parents_suspended,
            parents_resumed,
            graphs_admitted,
            graphs_completed_to_end,
            ..
        } = event
        {
            self.0.lock().unwrap().push((
                children_spawned,
                children_completed,
                children_errored,
                children_truncated,
                children_delayed,
                joins_suppressed,
                parents_suspended,
                parents_resumed,
                graphs_admitted,
                graphs_completed_to_end,
            ));
        }
        Ok(())
    }
}

/// Execute a lowered corpus through the real local graph backend and retain
/// its final branch event, including request-free graph lifecycle counters.
fn execute_dag_tally(source: serde_json::Value) -> Vec<BranchTallyRow> {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(source);
    let trace_id = program.profiling.trace.id.clone();
    let events = Arc::new(TallyCapture::default());
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    let worker = Rc::new(worker);

    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let execution = worker.execute_trace(program, None).await;
        let finalized = worker
            .finish_trace_reports(&trace_id, execution.clone())
            .await;
        (execution, finalized)
    });
    assert_eq!(
        execution.expect("the orchestrator spine executes"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    events.0.lock().unwrap().clone()
}

#[test]
fn request_free_orchestrators_report_actual_graph_lifecycle_counters() {
    assert_eq!(
        execute_dag_tally(serde_json::json!([
            {"session_id":"root","orchestrator":true,"rounds":1,"spawns":["child"]},
            {"session_id":"child","turns":[
                {"messages":[{"role":"user","content":"child-0"}],"delay":1}
            ]}
        ])),
        vec![(1, 1, 0, 0, 0, 0, 1, 1, 1, 1)],
        "a gated graph blocks and resumes its join, then dispatches its terminal gate"
    );
    assert_eq!(
        execute_dag_tally(serde_json::json!([
            {"session_id":"root","orchestrator":true,"spawns":["child"]},
            {"session_id":"child","turns":[
                {"messages":[{"role":"user","content":"child-0"}]}
            ]}
        ])),
        vec![(1, 1, 0, 0, 0, 0, 0, 0, 1, 0)],
        "fire-and-forget admits a graph but has no terminal gate or parent join"
    );
}

/// Signals that one node reached admission, then admits it. Lets a test latch
/// the cutoff while a real dispatch is in flight without parking it.
struct SignalNodePolicy {
    node_id: String,
    reached: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
}

/// Parks admission for every listed node after signalling that all of them
/// were reached, so a cutoff can be latched deterministically while those
/// nodes are activated but not dispatched.
struct ParkNodesPolicy {
    node_ids: Vec<String>,
    reached: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
    parked: std::cell::Cell<usize>,
}

struct TestPermit;

impl aiperf_workloads::graph::policy::NodeDispatchPermit for TestPermit {}

#[async_trait(?Send)]
impl aiperf_workloads::graph::policy::NodeDispatchPolicy for SignalNodePolicy {
    async fn admit(
        &self,
        info: &aiperf_workloads::graph::policy::NodeDispatchInfo,
    ) -> Result<
        Box<dyn aiperf_workloads::graph::policy::NodeDispatchPermit>,
        aiperf_workloads::graph::policy::GraphPolicyError,
    > {
        if info.node_id == self.node_id
            && let Some(sender) = self.reached.borrow_mut().take()
        {
            let _ = sender.send(());
        }
        Ok(Box::new(TestPermit))
    }
}

#[async_trait(?Send)]
impl aiperf_workloads::graph::policy::NodeDispatchPolicy for ParkNodesPolicy {
    async fn admit(
        &self,
        info: &aiperf_workloads::graph::policy::NodeDispatchInfo,
    ) -> Result<
        Box<dyn aiperf_workloads::graph::policy::NodeDispatchPermit>,
        aiperf_workloads::graph::policy::GraphPolicyError,
    > {
        if self.node_ids.iter().any(|node_id| node_id == &info.node_id) {
            let parked = self.parked.get() + 1;
            self.parked.set(parked);
            if parked == self.node_ids.len()
                && let Some(sender) = self.reached.borrow_mut().take()
            {
                let _ = sender.send(());
            }
            std::future::pending::<()>().await;
        }
        Ok(Box::new(TestPermit))
    }
}

/// A production DAG JSONL root that spawns one delayed child and one immediate
/// child, and joins both at root turn 1.
///
/// ```text
/// START -> root-0
/// root-0 -> child-a-0 (authored +60 s firing delay)  [truncated]
/// root-0 -> child-b-0                                [completes]
/// child-a-0 -> END, child-b-0 -> END
/// root-0 -> root-1 (join on both child terminals)    [suppressed]
/// ```
fn delayed_child_dag() -> serde_json::Value {
    serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["child-a","child-b"],"join_at":1}]},
            {"messages":[{"role":"user","content":"root-1"}]}
        ]},
        {"session_id":"child-a","turns":[
            {"messages":[{"role":"user","content":"a-0"}],"delay":60}
        ]},
        {"session_id":"child-b","turns":[
            {"messages":[{"role":"user","content":"b-0"}]}
        ]}
    ])
}

/// The sending cutoff reaches an in-flight trace through the production
/// `ObservedRunnerGraphPlacement` decorator that `stop_issuing` calls, not the
/// worker directly. Without the forward, the trait's no-op default runs and the
/// delayed child idles out its 60 s firing delay instead of truncating.
#[test]
fn cutoff_through_observed_placement_truncates_an_inflight_trace() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(delayed_child_dag());
    let graph = program.profiling.graph.clone();
    let trace_id = program.profiling.trace.id.clone();
    let immediate_child = lowered_node_id(&graph, "child-b", 0);
    let events = Arc::new(TallyCapture::default());
    let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    worker.node_policy = Some(Rc::new(SignalNodePolicy {
        node_id: immediate_child,
        reached: RefCell::new(Some(reached_tx)),
    }));
    let worker = Rc::new(worker);
    // The production decorator the phase builds and `stop_issuing` reaches.
    let placement = Rc::new(ObservedRunnerGraphPlacement::new(
        worker,
        events.clone(),
        false,
        None,
    ));

    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let driving = placement.clone();
        let task = tokio::task::spawn_local(async move {
            let execution = driving.execute_trace(program, None).await;
            let finalized = driving
                .finish_trace_reports(&trace_id, execution.clone())
                .await;
            (execution, finalized)
        });
        // The immediate child is admitted while the delayed child is parked on
        // its 60 s firing delay: the deterministic cutoff point.
        reached_rx
            .await
            .expect("the immediate child reaches admission");
        placement.truncate_inflight().unwrap();
        task.await.unwrap()
    });

    assert_eq!(
        execution.expect("a cutoff ends the trace Ok"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(1, 1, 0, 1, 0, 1, 1, 0, 0, 0)],
        "the delayed child truncates, the immediate child completes, the parent suspends on the join, and the released join is suppressed"
    );
}

/// A DAG JSONL join is released when its child sessions are cut off mid-tree.
/// The oracle's `on_child_stopped` treats a capped child as done and releases
/// the gate; the refused join dispatch is counted. The join node is scheduled
/// by the root's same-session edge but never dispatches because its child
/// terminal inputs are never produced.
#[test]
fn cutoff_counts_a_join_released_by_truncated_children() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["child-a","child-b"],"join_at":1}]},
            {"messages":[{"role":"user","content":"root-1"}]}
        ]},
        {"session_id":"child-a","turns":[
            {"messages":[{"role":"user","content":"a-0"}]},
            {"messages":[{"role":"user","content":"a-1"}]}
        ]},
        {"session_id":"child-b","turns":[
            {"messages":[{"role":"user","content":"b-0"}]},
            {"messages":[{"role":"user","content":"b-1"}]}
        ]}
    ]));
    let graph = program.profiling.graph.clone();
    let trace_id = program.profiling.trace.id.clone();
    let parked = vec![
        lowered_node_id(&graph, "child-a", 1),
        lowered_node_id(&graph, "child-b", 1),
    ];
    let events = Arc::new(TallyCapture::default());
    let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    worker.node_policy = Some(Rc::new(ParkNodesPolicy {
        node_ids: parked,
        reached: RefCell::new(Some(reached_tx)),
        parked: std::cell::Cell::new(0),
    }));
    let worker = Rc::new(worker);
    let placement = Rc::new(ObservedRunnerGraphPlacement::new(
        worker,
        events.clone(),
        false,
        None,
    ));

    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let driving = placement.clone();
        let task = tokio::task::spawn_local(async move {
            let execution = driving.execute_trace(program, None).await;
            let finalized = driving
                .finish_trace_reports(&trace_id, execution.clone())
                .await;
            (execution, finalized)
        });
        reached_rx
            .await
            .expect("both children reach their second turn");
        placement.truncate_inflight().unwrap();
        task.await.unwrap()
    });

    assert_eq!(
        execution.expect("a cutoff ends the trace Ok"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(2, 0, 0, 2, 0, 1, 1, 0, 0, 0)],
        "both children truncate mid-tree, the parent suspends on the join, and the released join is suppressed"
    );
}

/// A parent turn that completes after the cutoff cannot recreate its branch:
/// no child or join activation is recorded from the stopped interception.
#[test]
fn cutoff_skips_children_of_a_parent_that_returns_after_the_latch() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["c1","c2","c3"],"join_at":1}]},
            {"messages":[{"role":"user","content":"root-1"}]}
        ]},
        {"session_id":"c1","turns":[{"messages":[{"role":"user","content":"c1-0"}]}]},
        {"session_id":"c2","turns":[{"messages":[{"role":"user","content":"c2-0"}]}]},
        {"session_id":"c3","turns":[{"messages":[{"role":"user","content":"c3-0"}]}]}
    ]));
    let graph = program.profiling.graph.clone();
    let trace_id = program.profiling.trace.id.clone();
    let root_turn0 = lowered_node_id(&graph, "root", 0);
    let events = Arc::new(TallyCapture::default());
    let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    worker.node_policy = Some(Rc::new(SignalNodePolicy {
        node_id: root_turn0,
        reached: RefCell::new(Some(reached_tx)),
    }));
    let worker = Rc::new(worker);
    let placement = Rc::new(ObservedRunnerGraphPlacement::new(
        worker,
        events.clone(),
        false,
        None,
    ));

    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let driving = placement.clone();
        let task = tokio::task::spawn_local(async move {
            let execution = driving.execute_trace(program, None).await;
            let finalized = driving
                .finish_trace_reports(&trace_id, execution.clone())
                .await;
            (execution, finalized)
        });
        // The root is admitted, then the cutoff latches while its request is
        // still in flight; it returns after the latch.
        reached_rx.await.expect("the root turn reaches admission");
        placement.truncate_inflight().unwrap();
        task.await.unwrap()
    });

    assert_eq!(
        execution.expect("a cutoff ends the trace Ok"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)],
        "the post-latch parent return spawns no children and releases no join"
    );
}

/// The queued-trace case: the cutoff fires before the trace's per-trace
/// backend exists, so only the worker-level latch can reach it. Without it the
/// trace runs to completion and dispatches every node.
#[test]
fn worker_truncation_latch_reaches_a_trace_admitted_after_the_cutoff() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(delayed_child_dag());
    let trace_id = program.profiling.trace.id.clone();
    let events = Arc::new(TallyCapture::default());
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    let worker = Rc::new(worker);

    // Latch before the trace is admitted: no per-trace backend exists yet.
    worker.truncate_inflight().unwrap();
    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let execution = worker.execute_trace(program, None).await;
        let finalized = worker
            .finish_trace_reports(&trace_id, execution.clone())
            .await;
        (execution, finalized)
    });

    assert_eq!(
        execution.expect("a cutoff ends the trace Ok"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)],
        "a trace latched before admission activates no branch and dispatches nothing"
    );
}

/// A previously spawned child does not make a post-cutoff parent return a
/// suspension. The root has a later join (`join_at: 2`), so turn 1 returns
/// after the cutoff while the already-activated delayed child is still pending.
/// Oracle `intercept()` returns before `_maybe_suspend_parent` in this case.
#[test]
fn post_cutoff_parent_return_does_not_suspend_a_delayed_join() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["child"],"join_at":2}]},
            {"messages":[{"role":"user","content":"root-1"}]},
            {"messages":[{"role":"user","content":"root-2"}]}
        ]},
        {"session_id":"child","turns":[
            {"messages":[{"role":"user","content":"child-0"}],"delay":60}
        ]}
    ]));
    let graph = program.profiling.graph.clone();
    let trace_id = program.profiling.trace.id.clone();
    let root_turn1 = lowered_node_id(&graph, "root", 1);
    let events = Arc::new(TallyCapture::default());
    let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    worker.node_policy = Some(Rc::new(SignalNodePolicy {
        node_id: root_turn1,
        reached: RefCell::new(Some(reached_tx)),
    }));
    let worker = Rc::new(worker);
    let placement = Rc::new(ObservedRunnerGraphPlacement::new(
        worker,
        events.clone(),
        false,
        None,
    ));

    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let driving = placement.clone();
        let task = tokio::task::spawn_local(async move {
            let execution = driving.execute_trace(program, None).await;
            let finalized = driving
                .finish_trace_reports(&trace_id, execution.clone())
                .await;
            (execution, finalized)
        });
        reached_rx.await.expect("root turn 1 reaches admission");
        placement.truncate_inflight().unwrap();
        task.await.unwrap()
    });

    assert_eq!(
        execution.expect("a cutoff ends the trace Ok"),
        TraceCompletion::Exhausted
    );
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(0, 0, 0, 1, 0, 1, 0, 0, 0, 0)],
        "the pre-spawned child truncates (its authored delay is not a recorded start \
         offset, so not children_delayed), but the post-cutoff parent never suspends"
    );
}

/// An uncut DAG run counts the parent's gate wait and its release: the root's
/// first turn drains while both children are still running (one suspension),
/// and the join then fires (one resumption). Oracle `parents_suspended` and
/// `parents_resumed` (`timing/branch_orchestrator.py` `_maybe_suspend_parent`
/// and `_release_blocked_join`).
#[test]
fn uncut_run_counts_parent_suspension_and_resumption() {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(serde_json::json!([
        {"session_id":"root","turns":[
            {"messages":[{"role":"user","content":"root-0"}],
             "spawns":[{"children":["child-a","child-b"],"join_at":1}]},
            {"messages":[{"role":"user","content":"root-1"}]}
        ]},
        {"session_id":"child-a","turns":[{"messages":[{"role":"user","content":"a-0"}]}]},
        {"session_id":"child-b","turns":[{"messages":[{"role":"user","content":"b-0"}]}]}
    ]));
    let trace_id = program.profiling.trace.id.clone();
    let events = Arc::new(TallyCapture::default());
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = dry_run_endpoint_runtime(&clock);
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    let worker = Rc::new(worker);
    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let execution = worker.execute_trace(program, None).await;
        let finalized = worker
            .finish_trace_reports(&trace_id, execution.clone())
            .await;
        (execution, finalized)
    });
    execution.expect("the uncut trace completes");
    finalized.reporting.expect("branch tally delivery succeeds");
    assert_eq!(
        events.0.lock().unwrap().clone(),
        vec![(2, 2, 0, 0, 0, 0, 1, 1, 0, 0)],
        "two children complete; the parent suspended once at the join and resumed once"
    );
}

/// A request-bearing join whose child drained before the parent arrived never
/// suspends, so it must not resume either: the delayed parent turn 1 returns
/// after the child completed and dispatches the join straight through. Oracle
/// `_maybe_suspend_parent` pops the satisfied gate and returns `False`; only
/// `_release_blocked_join` counts `parents_resumed`.
#[test]
fn already_satisfied_request_join_neither_suspends_nor_resumes() {
    assert_eq!(
        execute_dag_tally(serde_json::json!([
            {"session_id":"root","turns":[
                {"messages":[{"role":"user","content":"root-0"}],
                 "spawns":[{"children":["child"],"join_at":2}]},
                {"messages":[{"role":"user","content":"root-1"}],"delay":60},
                {"messages":[{"role":"user","content":"root-2"}]}
            ]},
            {"session_id":"child","turns":[{"messages":[{"role":"user","content":"child-0"}]}]}
        ])),
        vec![(1, 1, 0, 0, 0, 0, 0, 0, 0, 0)],
        "the child completed before the parent arrived; no suspension and no resumption"
    );
}

/// Runs a DAG JSONL program under `OnFailure::Continue` with the actual
/// transport failing only the turn whose authored `max_tokens` equals
/// `failing_max_output_tokens`, and returns its emitted branch tallies.
fn execute_dag_tally_failing_turn(
    source: serde_json::Value,
    failing_max_output_tokens: usize,
) -> Vec<BranchTallyRow> {
    let clock = Rc::new(SimClock::new());
    let (program, segments) = lowered_dag_jsonl(source);
    let trace_id = program.profiling.trace.id.clone();
    let events = Arc::new(TallyCapture::default());
    let mut worker = empty_graph_worker_with_clock(
        Arc::new(StaticGraphTraceProgramDriverFactory),
        clock.clone(),
    );
    worker.endpoint_runtime = Rc::new(FailMaxOutputTokensRuntime {
        inner: dry_run_endpoint_runtime(&clock),
        clock: clock.clone(),
        failing_max_output_tokens,
        run_origin_ns: worker.run_origin_ns,
    });
    worker.materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
    worker.segments = segments;
    worker.events = events.clone();
    worker.on_failure = OnFailure::Continue;
    let worker = Rc::new(worker);
    let (execution, finalized) = aiperf_core::clock::drive_sim_body(clock, async move {
        let execution = worker.execute_trace(program, None).await;
        let finalized = worker
            .finish_trace_reports(&trace_id, execution.clone())
            .await;
        (execution, finalized)
    });

    execution.expect("Continue drains the failed turn and finishes the trace");
    finalized.reporting.expect("branch tally delivery succeeds");
    events.0.lock().unwrap().clone()
}

/// The transport-failing turn's unique authored output-token cap.
const FAILING_TURN_TOKENS: usize = 777;

/// The oracle classifies a child only on its final turn's return
/// (`callback_handler.py`: `is_final_turn` selects `on_child_errored` or
/// `on_child_leaf_reached`). An early child-turn error followed by a
/// successful terminal turn is therefore a completed child, not an errored
/// one. With its final turn still delayed, the parent's join genuinely waits
/// and records both the suspension and the later resumption.
#[test]
fn early_child_error_with_delayed_continuation_counts_parent_suspension() {
    assert_eq!(
        execute_dag_tally_failing_turn(
            serde_json::json!([
                {"session_id":"root","turns":[
                    {"messages":[{"role":"user","content":"root-0"}],
                     "spawns":[{"children":["child"],"join_at":1}]},
                    {"messages":[{"role":"user","content":"root-1"}]}
                ]},
                {"session_id":"child","turns":[
                    {"messages":[{"role":"user","content":"child-0"}],
                     "max_tokens":FAILING_TURN_TOKENS},
                    {"messages":[{"role":"user","content":"child-1"}],"delay":60}
                ]}
            ]),
            FAILING_TURN_TOKENS,
        ),
        vec![(1, 1, 0, 0, 0, 0, 1, 1, 0, 0)],
        "the early error does not error the child; the delayed successful final turn \
         completes it, and the parent suspends and resumes once"
    );
}

/// Negative of the early-error case: when the child's terminal turn is the one
/// that fails, the child is errored and never completed, even though its
/// earlier turn succeeded. The oracle's `on_child_errored` still releases the
/// join without fail-fast, so the parent suspends and resumes once.
#[test]
fn final_child_turn_error_counts_errored_not_completed() {
    assert_eq!(
        execute_dag_tally_failing_turn(
            serde_json::json!([
                {"session_id":"root","turns":[
                    {"messages":[{"role":"user","content":"root-0"}],
                     "spawns":[{"children":["child"],"join_at":1}]},
                    {"messages":[{"role":"user","content":"root-1"}]}
                ]},
                {"session_id":"child","turns":[
                    {"messages":[{"role":"user","content":"child-0"}]},
                    {"messages":[{"role":"user","content":"child-1"}],"delay":60,
                     "max_tokens":FAILING_TURN_TOKENS}
                ]}
            ]),
            FAILING_TURN_TOKENS,
        ),
        vec![(1, 0, 1, 0, 0, 0, 1, 1, 0, 0)],
        "a failed terminal turn errors the child and is never counted completed"
    );
}

/// The sink-level `suspended_joins` contract behind `parents_resumed`: a
/// request-free gated turn resumes whether or not it suspended (oracle
/// `_take_satisfied_future` routes a satisfied spine gate through
/// `_release_blocked_join`), and dispatching it clears any pending
/// suspension so the set holds only joins still awaiting release.
#[test]
fn request_free_join_resumes_with_or_without_a_suspension() {
    let mut sink = empty_engine_graph_sink();
    sink.branch_roster.insert(
        "gate".to_owned(),
        BranchRosterEntry {
            session: "root".to_owned(),
            depth: 0,
            terminal: false,
            delayed: false,
            join: true,
            prerequisites: vec!["child".to_owned()],
        },
    );
    let gate = aiperf_core::model::graph::model::NoRequestNode {
        output: "gate".to_owned(),
        inputs: Vec::new(),
        control: aiperf_core::model::graph::model::NoRequestSpec {
            think_time: None,
            round_index: Some(1),
            is_graph_entry: false,
            is_graph_terminal: false,
        },
        metadata: Default::default(),
    };

    // Children drained before the parent arrived: no suspension, one resume.
    sink.record_no_request_dispatched("gate", &gate, Phase::Profiling, TraceSubphase::Profiling);
    assert_eq!(
        (sink.parents_suspended.get(), sink.parents_resumed.get()),
        (0, 1)
    );
    assert!(sink.suspended_joins.borrow().is_empty());

    // A genuinely blocked gate is tracked until its dispatch releases it.
    sink.record_parent_suspended("gate", Phase::Profiling, TraceSubphase::Profiling);
    assert!(sink.suspended_joins.borrow().contains("gate"));
    sink.record_no_request_dispatched("gate", &gate, Phase::Profiling, TraceSubphase::Profiling);
    assert_eq!(
        (sink.parents_suspended.get(), sink.parents_resumed.get()),
        (1, 2)
    );
    assert!(sink.suspended_joins.borrow().is_empty());

    // Warmup never touches the profiling roster counters.
    sink.record_parent_suspended("gate", Phase::Warmup, TraceSubphase::Warmup);
    assert!(sink.suspended_joins.borrow().is_empty());
    assert_eq!(sink.parents_suspended.get(), 1);
}

/// Missing branch-accounting delivery is independently fatal even when
/// execution succeeded; a closed receiver cannot silently lose branch stats.
#[tokio::test(flavor = "current_thread")]
async fn branch_tally_delivery_failure_errors_a_successful_trace() {
    let mut backend = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
    backend.events = Arc::new(FailBranchTallyEvents);
    backend.on_failure = OnFailure::Continue;

    let error = tokio::task::LocalSet::new()
        .run_until(async {
            backend
                .execute_test_trace(branch_tally_program("tally-success"), None)
                .await
        })
        .await
        .expect_err("tally delivery failure must fail the otherwise-successful trace");

    assert!(
        error
            .to_string()
            .contains("graph execution event receiver closed"),
        "expected the tally delivery failure, got: {error}"
    );
}

/// Execution and accounting delivery failures remain distinct in the
/// native finalization facts, so neither diagnostic is discarded.
#[tokio::test(flavor = "current_thread")]
async fn branch_tally_delivery_failure_does_not_mask_the_primary_trace_error() {
    let mut backend = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
    backend.events = Arc::new(FailBranchTallyEvents);

    let (execution, reporting) = tokio::task::LocalSet::new()
        .run_until(async {
            let execution = backend
                .execute_trace(branch_tally_program("tally-failure"), None)
                .await;
            let reporting = backend
                .finish_trace_reports("tally-failure", execution.clone())
                .await;
            (execution, reporting)
        })
        .await;
    let error = execution.expect_err("the original branch node dispatch failure is retained");

    // Positive pin: the primary error IS the branch-node dispatch failure
    // (both the flat fast path and the general executor format a sink
    // dispatch failure identically), so this test cannot pass vacuously
    // on an unrelated earlier failure.
    let message = error.to_string();
    assert!(
        message.contains(
            "graph node \"child-turn-0\" failed (Sink): \
             empty graph test must not materialize an endpoint request"
        ),
        "primary trace error must be the branch-node dispatch failure, got: {error}"
    );
    assert!(
        !message.contains("graph execution event receiver closed"),
        "primary trace error must not be masked by the tally delivery failure: {error}"
    );
    assert_eq!(reporting.execution, Err(error));
    reporting.retirement.unwrap();
    let reporting = reporting
        .reporting
        .expect_err("the independent tally delivery failure is retained");
    assert!(
        reporting
            .to_string()
            .contains("graph execution event receiver closed")
    );
}

#[test]
fn graph_trace_session_num_parses_the_stamped_instance_ordinal() {
    assert_eq!(graph_trace_session_num("a-trace::instance-0"), Some(0));
    assert_eq!(graph_trace_session_num("a-trace::instance-42"), Some(42));
    // The template may itself contain the marker; the last occurrence is
    // the instance suffix (`rsplit_once`).
    assert_eq!(
        graph_trace_session_num("t::instance-1::instance-2"),
        Some(2)
    );
}

#[test]
fn graph_trace_session_num_rejects_ids_outside_the_trace_source_contract() {
    // No marker, an empty ordinal, and non-numeric ordinals all carry no
    // run-global identity.
    assert_eq!(graph_trace_session_num("tally-success"), None);
    assert_eq!(graph_trace_session_num("t::instance-"), None);
    assert_eq!(graph_trace_session_num("t::instance-x"), None);
    assert_eq!(graph_trace_session_num("t::instance-12a"), None);
    // An ordinal beyond u64 falls back rather than wrapping.
    assert_eq!(
        graph_trace_session_num("t::instance-99999999999999999999999999999"),
        None
    );
}

/// Drive `program` through a backend whose endpoint runtime only captures
/// the prepared request's `session_num`, returning the captured slots in
/// dispatch order.
async fn captured_session_nums(
    backend: &GraphWorkerBackend,
    session_nums: &Rc<RefCell<Vec<u64>>>,
    program: GraphTraceProgram,
) {
    backend
        .execute_test_trace(program, None)
        .await
        .expect("the node dispatch failure drains as an empty node under Continue");
    assert!(
        !session_nums.borrow().is_empty(),
        "the branch node must reach endpoint materialization"
    );
}

fn session_num_capture_backend(session_nums: &Rc<RefCell<Vec<u64>>>) -> GraphWorkerBackend {
    let mut backend = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
    backend.endpoint_runtime = Rc::new(SessionNumCapturingEndpointRuntime {
        session_nums: session_nums.clone(),
        ..SessionNumCapturingEndpointRuntime::default()
    });
    backend.on_failure = OnFailure::Continue;
    backend
}

/// A trace id minted by a graph trace source (`{template}::instance-{global}`)
/// retains its ordinal for request routing, independently of report metadata.
/// The packed counter stays untouched for the next unsuffixed trace.
#[tokio::test(flavor = "current_thread")]
async fn execute_trace_uses_the_trace_instance_ordinal_as_session_num() {
    let session_nums = Rc::new(RefCell::new(Vec::new()));
    let backend = session_num_capture_backend(&session_nums);

    tokio::task::LocalSet::new()
        .run_until(async {
            captured_session_nums(
                &backend,
                &session_nums,
                branch_tally_program("child::instance-42"),
            )
            .await;
            captured_session_nums(
                &backend,
                &session_nums,
                branch_tally_program("child::instance-43"),
            )
            .await;
        })
        .await;

    assert_eq!(*session_nums.borrow(), vec![42, 43]);
    assert_eq!(
        backend.next_session.get(),
        0,
        "the suffixed path never consumes the packed per-worker counter"
    );
}

/// A trace continuing an earlier session sends its requests under
/// that session's identity: the `x_correlation_id` source and the routing
/// ordinal come from `request_identity`, not from the trace's own unique id.
#[tokio::test(flavor = "current_thread")]
async fn execute_trace_sends_a_continuation_under_its_request_identity() {
    let session_nums = Rc::new(RefCell::new(Vec::new()));
    let wire_ids = Rc::new(RefCell::new(Vec::new()));
    let mut backend = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
    backend.endpoint_runtime = Rc::new(SessionNumCapturingEndpointRuntime {
        session_nums: session_nums.clone(),
        wire_ids: wire_ids.clone(),
    });
    backend.on_failure = OnFailure::Continue;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut program = branch_tally_program("t::continuation::instance-43");
            program.request_identity = Some("t::primer::instance-42".to_owned());
            captured_session_nums(&backend, &session_nums, program).await;
            captured_session_nums(
                &backend,
                &session_nums,
                branch_tally_program("t::fresh::instance-44"),
            )
            .await;
        })
        .await;
    assert_eq!(
        *wire_ids.borrow(),
        vec![
            "t::primer::instance-42".to_owned(),
            "t::fresh::instance-44".to_owned()
        ]
    );
    assert_eq!(*session_nums.borrow(), vec![42, 44]);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_report_identity_does_not_change_source_request_routing() {
    let session_nums = Rc::new(RefCell::new(Vec::new()));
    let backend = session_num_capture_backend(&session_nums);
    tokio::task::LocalSet::new()
        .run_until(async {
            let mut program = branch_tally_program("child::instance-42");
            program.report_session_num = Some(5);
            captured_session_nums(&backend, &session_nums, program).await;
            let mut program = branch_tally_program("plain-source");
            program.report_session_num = Some(9);
            captured_session_nums(&backend, &session_nums, program).await;
        })
        .await;
    assert_eq!(*session_nums.borrow(), vec![42, 7_u64 << 48]);
    assert_eq!(session_url_index(session_nums.borrow()[0], 2), 0);
    assert_eq!(
        session_url_index(5, 2),
        1,
        "report identity would select a different URL"
    );
}

/// Programs whose ids carry no instance suffix — constructed outside the
/// trace-source contract, as these unit tests do — keep the packed
/// per-worker counter, incrementing per trace on the same backend.
#[tokio::test(flavor = "current_thread")]
async fn execute_trace_without_instance_suffix_keeps_the_packed_worker_counter() {
    let session_nums = Rc::new(RefCell::new(Vec::new()));
    let backend = session_num_capture_backend(&session_nums);
    let packed = |local: u64| (7_u64 << 48) + local;

    tokio::task::LocalSet::new()
        .run_until(async {
            captured_session_nums(&backend, &session_nums, branch_tally_program("plain-a")).await;
            captured_session_nums(&backend, &session_nums, branch_tally_program("plain-b")).await;
        })
        .await;

    assert_eq!(*session_nums.borrow(), vec![packed(0), packed(1)]);
}

struct PendingInventoryAdmission;

#[async_trait(?Send)]
impl NodeDispatchPolicy for PendingInventoryAdmission {
    async fn admit(
        &self,
        _info: &aiperf_workloads::graph::policy::NodeDispatchInfo,
    ) -> Result<Box<dyn aiperf_workloads::graph::policy::NodeDispatchPermit>, GraphPolicyError>
    {
        std::future::pending().await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn production_graph_future_drop_releases_active_sink_and_inventory() {
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
    tokio::task::LocalSet::new()
        .run_until(async {
            for cancel in [false, true] {
                let mut worker = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
                worker.node_policy = Some(Rc::new(PendingInventoryAdmission));
                let mut future = Box::pin(
                    worker.execute_test_trace(branch_tally_program("pending-inventory"), None),
                );
                assert!(futures::poll!(future.as_mut()).is_pending());
                let sink = worker
                    .active
                    .borrow()
                    .values()
                    .find_map(|entry| match entry {
                        ActiveGraphTrace::Graph { sink, .. } => Some(Rc::downgrade(sink)),
                        _ => None,
                    })
                    .expect("production admission registered a sink");
                assert!(
                    worker
                        .memory_footprint()
                        .components
                        .iter()
                        .any(|row| row.name == "graph.runtime.sink.nodes" && row.elements > 0)
                );
                if cancel {
                    worker.cancel_inflight().unwrap();
                }
                drop(future);
                tokio::task::yield_now().await;
                assert!(worker.active.borrow().is_empty());
                assert!(sink.upgrade().is_none());
                assert!(
                    !worker
                        .memory_footprint()
                        .components
                        .iter()
                        .any(|row| row.name == "graph.runtime.sink.nodes")
                );
            }
        })
        .await;
}

#[test]
fn manual_graph_registry_inventory_deduplicates_and_releases_sinks() {
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
    let worker = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
    let sink = Rc::new(empty_engine_graph_sink());
    let mut graph = GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert(
        "request".into(),
        aiperf_core::model::graph::model::ExecutableGraphNode::Llm(empty_node()),
    );
    let plan = aiperf_workloads::graph::recorded_trace::trie::graph_plan(graph, "inventory".into());
    sink.configure_stage(&plan, None);
    assert_eq!(sink.prepared_metadata.borrow().len(), 1);
    let local = Rc::new(LocalGraphTraceExecutionBackend::new(
        worker.clock.clone(),
        worker.materializer.clone(),
        sink.clone(),
    ));
    let weak = Rc::downgrade(&sink);
    worker.active.borrow_mut().insert(
        1,
        ActiveGraphTrace::Graph {
            backend: local.clone(),
            sink: sink.clone(),
        },
    );
    let first = worker.memory_footprint();
    assert!(
        first
            .components
            .iter()
            .any(|row| row.name == "graph.runtime.sink.prepared_metadata" && row.elements == 1)
    );
    assert!(
        first
            .components
            .iter()
            .any(|row| row.name == "graph.runtime.worker.materializer_owner")
    );
    assert!(
        first
            .untracked_owners
            .iter()
            .any(|name| name == "graph.execution.inflight_future_state")
    );
    worker.active.borrow_mut().insert(
        2,
        ActiveGraphTrace::Graph {
            backend: local.clone(),
            sink: sink.clone(),
        },
    );
    let second = worker.memory_footprint();
    assert_eq!(first.shared_objects, second.shared_objects);
    assert_eq!(
        first
            .components
            .iter()
            .find(|row| row.name == "graph.runtime.sink.prepared_metadata"),
        second
            .components
            .iter()
            .find(|row| row.name == "graph.runtime.sink.prepared_metadata")
    );
    drop(local);
    drop(sink);
    assert!(weak.upgrade().is_some());
    worker.active.borrow_mut().clear();
    assert!(weak.upgrade().is_none());
    assert!(
        !worker
            .memory_footprint()
            .components
            .iter()
            .any(|row| row.name == "graph.runtime.sink.prepared_metadata")
    );
}

pub(super) fn empty_engine_graph_sink() -> EngineGraphSink {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let segments: Arc<dyn SegmentStore> = Arc::new(LayeredSegmentStore::default());
    let (sender, _receiver) = mpsc::unbounded_channel();
    let observer = Rc::new(NativeMetricsObserver::new(
        clock.clone(),
        123,
        MetricsConfig::default(),
    ));
    EngineGraphSink {
        request_ids: request_identity::NodeRequestIdentities::new(request_identity::worker_scope(
            0, 0, 0,
        )),
        owner: RefCell::new(std::rc::Weak::new()),
        reports: report_tasks::GraphTraceReports::default(),
        idle_observer: None,
        clock: clock.clone(),
        endpoint_runtime: Rc::new(UnusedGraphEndpointRuntime),
        trace_id: "trace-record-ordinal".into(),
        request_identity: None,
        nodes: RefCell::new(HashMap::new()),
        reply_tokens: RefCell::new(HashMap::new()),
        prepared_metadata: RefCell::new(HashMap::new()),
        consumed_output_refusals: RefCell::new(HashMap::new()),
        envelope_specs: program_envelopes::EnvelopeSpecs::default(),
        prompt_variants: RefCell::new(Vec::new()),
        segments,
        observer: observer.clone(),
        request_observer: observer,
        phase: Phase::Profiling,
        worker_id: 7,
        session_num: 0,
        report_session_num: 0,
        model: "test-model".into(),
        default_max_tokens: 1,
        // A hand-built unit sink is never the public authored route, so it does
        // not bind the dataset fallback into the request body.
        bind_default_output_tokens: false,
        system_message: None,
        run_origin_ns: 123,
        raw_enabled: false,
        terminal_nodes: RefCell::new(HashSet::new()),
        branch_roster: HashMap::new(),
        branch_outcomes: RefCell::new(HashMap::new()),
        branch_activated_nodes: RefCell::new(HashSet::new()),
        branch_dispatched_nodes: RefCell::new(HashSet::new()),
        suspended_joins: RefCell::new(HashSet::new()),
        parents_suspended: Cell::new(0),
        parents_resumed: Cell::new(0),
        graphs_admitted: Cell::new(0),
        graphs_completed_to_end: Cell::new(0),
        failed_nodes: RefCell::new(HashSet::new()),
        events: Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender)),
        cache_bust_marker: None,
        cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
        cache_bust_media_uuids: false,
        arrivals: Cell::new(0),
        terminal_records: Cell::new(0),
        profiling_records: Cell::new(0),
        tool_dispatcher: RefCell::new(None),
        replay_calls: Rc::new(RefCell::new(Vec::new())),
        replay_tools: Rc::new(RefCell::new(Vec::new())),
        replay_warmup: RefCell::new(None),
        replay_warmup_ordinal: Cell::new(None),
        prefix_cache_blocks: RefCell::new(
            aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator::new(),
        ),
        playback_capture: RefCell::new(None),
        playback_capture_failure: Cell::new(None),
        selected_outputs: None,
        context_overflow_substrings: Arc::from(Vec::<String>::new()),
    }
}

struct IssueMaterializationRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
    clock: Rc<SimClock>,
    materialized: Rc<RefCell<Vec<(Uuid, i64)>>>,
    run_origin_ns: i64,
    fail_transport: bool,
}

impl GraphEndpointRuntime for IssueMaterializationRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        self.clock.advance_to(self.clock.now_ns() + 37);
        let mut dispatch = self.inner.materialize(input)?;
        self.materialized
            .borrow_mut()
            .push((dispatch.request.uuid, self.clock.now_ns()));
        if self.fail_transport {
            dispatch.transport = Rc::new(IssueFailingDispatcher {
                inner: dispatch.transport.clone(),
                clock: self.clock.clone(),
                run_origin_ns: self.run_origin_ns,
            });
        }
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

/// Fails the actual transport only for the turn carrying a unique authored
/// output-token cap, after ordinary endpoint materialization has succeeded.
struct FailMaxOutputTokensRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
    clock: Rc<SimClock>,
    failing_max_output_tokens: usize,
    run_origin_ns: i64,
}

impl GraphEndpointRuntime for FailMaxOutputTokensRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let fail_transport = input.max_output_tokens == self.failing_max_output_tokens;
        let mut dispatch = self.inner.materialize(input)?;
        if fail_transport {
            dispatch.transport = Rc::new(IssueFailingDispatcher {
                inner: dispatch.transport.clone(),
                clock: self.clock.clone(),
                run_origin_ns: self.run_origin_ns,
            });
        }
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct IssueFailingDispatcher {
    inner: Rc<dyn Dispatcher>,
    clock: Rc<SimClock>,
    run_origin_ns: i64,
}

#[async_trait(?Send)]
impl Dispatcher for IssueFailingDispatcher {
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<aiperf_core::request_execution::dispatch::DispatchResult> {
        use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
        let at_ns = self.clock.now_ns().saturating_sub(self.run_origin_ns);
        observer.on_admit(turn.request.uuid, at_ns, 0);
        // Failure is injected before the delegated transport starts: this
        // producer has neither a response nor a raw exchange to retain.
        report.prove_exchange_absent(PayloadAbsenceReason::NoExchangeProduced)?;
        report.prove_response_absent(PayloadAbsenceReason::NoResponseProduced)?;
        report.freeze_control(None)?;
        report.freeze_settlement(OperationSettlement {
            terminal: ReplayTerminalStatus::Failed,
            at_ns,
        })?;
        Err(anyhow!("injected issue witness transport failure"))
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        self.inner.inference_dimensions(request)
    }
}

#[test]
fn native_issue_observation_reaches_flat_general_stage_and_error_records() {
    use aiperf_workloads::graph::policy::NoopNodeDispatchPolicy;
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    use {aiperf_workloads::timing::RunState, aiperf_workloads::timing::StopConfig};
    for (run_origin_ns, initial_tick) in [(0, 0), (123, 456)] {
        for general in [false, true] {
            for budgeted in [false, true] {
                for (observed, fail_transport) in [(true, false), (true, true), (false, false)] {
                    let clock = Rc::new(SimClock::new());
                    clock.advance_to(initial_tick);
                    let driven = clock.clone();
                    let outcome = driven.drive(Box::pin(async move {
                    let transport_config: crate::request::transport::dry_run::DryRunTransportConfigV2 =
                        serde_json::from_value(
                            serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0}),
                        )
                        .unwrap();
                    let execution =
                        crate::request::transport::dry_run::dry_run_native_execution(&transport_config)
                            .unwrap();
                    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
                        EndpointRegistry::builtin().unwrap(),
                        Arc::new(vec![ValidatedEndpointProfileV2 {
                            profile_id: "default".into(),
                            endpoint_id: EndpointId::new("chat").unwrap(),
                            // The real endpoint materializer selects a URL
                            // even though this dry-run dispatcher never dials it.
                            config: RawEndpointConfig {
                                urls: vec!["http://127.0.0.1:1".into()],
                                ..RawEndpointConfig::default()
                            },
                            connection_reuse: ConnectionReuseStrategy::Pooled,
                            client: Default::default(),
                            session_header: None,
                        }]),
                        authored_accounting(),
                        execution,
                        None,
                        GraphCaptureSwitches {
                            raw_enabled: true,
                            ..GraphCaptureSwitches::default()
                        },
                    )
                    .unwrap();
                    let materialized = Rc::new(RefCell::new(Vec::new()));
                    let mut sink = empty_engine_graph_sink();
                    sink.clock = clock.clone();
                    sink.run_origin_ns = run_origin_ns;
                    sink.trace_id = "issue-instance".into();
                    sink.raw_enabled = true;
                    let observer = Rc::new(NativeMetricsObserver::new(
                        clock.clone(),
                        run_origin_ns,
                        MetricsConfig::default(),
                    ));
                    sink.observer = observer.clone();
                    sink.request_observer = observer;
                    sink.endpoint_runtime = Rc::new(IssueMaterializationRuntime {
                        inner: factory
                            .prepare_worker(clock.clone(), run_origin_ns, "test-model")
                            .unwrap(),
                        clock: clock.clone(),
                        materialized: materialized.clone(),
                        run_origin_ns,
                        fail_transport,
                    });
                    let mut pool = LayeredSegmentBuilder::new();
                    let handle = pool
                        .intern_raw(Bytes::from_static(
                            br#"{"role":"user","content":"issue witness"}"#,
                        ))
                        .unwrap();
                    let mut programs = ProgramBuilder::new();
                    let root = programs
                        .node(
                            None,
                            &[PromptItem::Seg(pool.view(handle).unwrap())],
                            1,
                            0,
                            &pool,
                        )
                        .unwrap();
                    let mut node = empty_node();
                    node.program = root;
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
                            id: "issue-instance".into(),
                            graph_ref: None,
                            initial_state: BTreeMap::new(),
                        },
                        arrival_offset_ns: None,
                    };
                    sink.segments = Arc::new(pool.freeze().unwrap());
                    assert!(aiperf_workloads::graph::flat::is_flat_graph(&plan.graph));
                    let (sender, mut receiver) = mpsc::unbounded_channel();
                    let events: Arc<dyn GraphExecutionEventSink> =
                        Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
                    sink.events = events.clone();
                    let budget = budgeted.then(|| GraphRequestBudget::new(2));
                    let policy: Rc<dyn NodeDispatchPolicy> = if observed {
                        Rc::new(StopConditionNodePolicy::new(
                            Arc::new(StopChecker::new(&StopConfig::default())),
                            RunState::default().into_shared(),
                            clock.clone(),
                            DagChildTruncationLedger::default(),
                            budget.clone(),
                            budgeted.then(|| {
                                Arc::new(GraphNodeIssueEventEmitter {
                                    events: events.clone(),
                                    worker_id: 7,
                                })
                                    as Arc<dyn GraphNodeIssueObserver>
                            }),
                        ))
                    } else {
                        Rc::new(NoopNodeDispatchPolicy)
                    };
                    let sink = sink.into_owned();
                    let local = LocalGraphTraceExecutionBackend::new(
                        clock.clone(),
                        Rc::new(SegmentItemsMaterializer::new(sink.segments.clone())),
                        sink.clone(),
                    )
                    .with_node_policy(policy);
                    let mut uuids = Vec::new();
                    // configure_stage plus fresh execution contexts are the
                    // actual stage handoff, not a node-id-only mock join.
                    for ordinal in 1..=2 {
                        sink.configure_stage(&plan, None);
                        let issued_at = clock.now_ns();
                        if general {
                            let result = local
                                .execute_static_trace_result(
                                    plan.clone(),
                                    Phase::Profiling,
                                    TraceSubphase::Profiling,
                                    None,
                                )
                                .await;
                            if !fail_transport {
                                result.unwrap();
                            }
                        } else {
                            let result = local
                                .execute_static_trace(
                                    plan.clone(),
                                    Phase::Profiling,
                                    TraceSubphase::Profiling,
                                    None,
                                )
                                .await;
                            if !fail_transport {
                                result.unwrap();
                            }
                        }
                        sink.reports.finish_operations().await;
                        sink.reports.finish_reports().await.unwrap();
                        let expected = observed.then_some(GraphNodeIssueAssociation {
                            worker_id: 7,
                            observation: GraphNodeIssueObservation {
                                clock_ns: issued_at,
                                ordinal,
                            },
                        });
                        let mut issues = 0;
                        let mut records = 0;
                        while let Ok(event) = receiver.try_recv() {
                            match event {
                                GraphExecutionEvent::NodeIssued {
                                    trace_id,
                                    node_id,
                                    issue,
                                } => {
                                    issues += 1;
                                    assert_eq!(trace_id.as_ref(), "issue-instance");
                                    assert_eq!(node_id, "same-node");
                                    assert_eq!(issue, expected);
                                }
                                GraphExecutionEvent::Record {
                                    trace_id,
                                    node_id,
                                    issue,
                                    record,
                                    ..
                                } => {
                                    records += 1;
                                    assert_eq!(trace_id, "issue-instance");
                                    assert_eq!(node_id.as_deref(), Some("same-node"));
                                    assert_eq!(issue, expected);
                                    assert_eq!(
                                        record.ingest.admit_ns,
                                        observed.then_some(issued_at - run_origin_ns)
                                    );
                                    assert_eq!(record.ingest.errored, fail_transport);
                                    let (materialized_uuid, at) =
                                        materialized.borrow()[ordinal as usize - 1];
                                    assert_eq!(
                                        record.uuid, materialized_uuid,
                                        "UUID stays with endpoint materialization"
                                    );
                                    assert_eq!(
                                        at,
                                        issued_at + 37,
                                        "arrival is strictly later than actual issue"
                                    );
                                    uuids.push(record.uuid);
                                }
                                _ => {}
                            }
                        }
                        assert_eq!(issues, usize::from(observed && budgeted));
                        assert_eq!(
                            records, 1,
                            "both real terminal paths retain the association"
                        );
                    }
                    assert_ne!(uuids[0], uuids[1]);
                    if let Some(budget) = budget {
                        assert_eq!(budget.issued(), if observed { 2 } else { 0 });
                    }
                }));
                    assert!(!outcome.deadlocked);
                }
            }
        }
    }
}

#[test]
fn profiling_sink_admits_trace_local_warmup_without_normalizing_profile_bytes() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut pool = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let original = Bytes::from_static(br#"{ "role" : "user", "content" : "warmup" }"#);
    let handle = pool.intern_raw(original.clone()).unwrap();
    let mut programs = ProgramBuilder::new();
    let mut node = empty_node();
    node.program = programs
        .node(
            None,
            &[PromptItem::Seg(pool.view(handle).unwrap())],
            0,
            0,
            &pool,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: programs.finish(),
        nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
        ..GraphRecord::default()
    };
    let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
    let materializer = SegmentItemsMaterializer::new(store.clone());
    let mut sink = empty_engine_graph_sink();
    sink.segments = store;
    assert_eq!(sink.phase, Phase::Profiling);
    assert!(sink.cache_bust_marker.is_none());
    sink.prepare_prompt_variant(&graph, Phase::Profiling);
    assert!(sink.prompt_variants.borrow().is_empty());
    sink.prepare_prompt_variant(&graph, Phase::Warmup);
    assert_eq!(sink.prompt_variants.borrow().len(), 1);
    for phase in [Phase::Warmup, Phase::Profiling] {
        let prompt = materializer
            .publish_snapshot(&graph, &node, Default::default())
            .unwrap();
        let raw = prompt.message_array().unwrap();
        let request = materializer.materialize_request(&node, prompt).unwrap();
        let context = GraphDispatchContext {
            phase,
            trace_subphase: if phase == Phase::Warmup {
                TraceSubphase::Warmup
            } else {
                TraceSubphase::Profiling
            },
            trace_instance: TraceInstanceId::new("trace-local-warmup"),
        };
        let published = sink.publish_request("n", request, Some(&context));
        published.prompt.validate_publication().unwrap();
        // Exact-wire contract: the admitted variant carries the authored
        // bytes verbatim in BOTH phases; no re-encoded canonical form.
        assert_eq!(published.prompt.message_array().unwrap(), raw);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn readiness_pins_full_fragment_marker_and_defers_errors_without_dispatch_fallback() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use aiperf_workloads::graph::reducers::ChanVal;
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let pool = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let program = programs
        .node(
            None,
            &[
                PromptItem::Splice(SpliceKey(0)),
                PromptItem::Splice(SpliceKey(1)),
            ],
            0,
            0,
            &pool,
        )
        .unwrap();
    let mut node = empty_node();
    node.program = program;
    let graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["a".into(), "b".into()]),
        nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
        ..GraphRecord::default()
    };
    let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());
    let materializer = SegmentItemsMaterializer::new(store.clone());
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("ready"),
    };
    let mut sink = empty_engine_graph_sink();
    sink.segments = store;
    sink.cache_bust_marker = Some("marker\n".into());
    sink.nodes.borrow_mut().insert(
        "n".into(),
        BoundGraphNode {
            node: Rc::new(node.clone()),
            known_image_count: None,
            spliced_replies: Rc::from(Vec::new()),
        },
    );
    sink.prepare_prompt_variant(&graph, context.phase);
    let inputs = BTreeMap::from([
        (
            "a".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                Value::Null,
                Bytes::from_static(br#"{"role":"user","content":["x""#),
            )])),
        ),
        (
            "b".into(),
            Rc::new(ChanVal::encoded_messages(vec![(
                Value::Null,
                Bytes::from_static(br#""y"]}"#),
            )])),
        ),
    ]);
    let prompt = materializer
        .publish_snapshot(&graph, &node, inputs)
        .unwrap();
    let reference = materialized_graph_messages_turn(
        "n",
        &prompt,
        false,
        false,
        Some("marker\n"),
        aiperf_workloads::input::graph_input::CacheBustTarget::None,
    )
    .unwrap();
    let expected = serde_json::to_vec(&reference.raw_messages.unwrap()).unwrap();
    let request = materializer.materialize_request(&node, prompt).unwrap();
    let published = sink.publish_request("n", request, Some(&context));
    published.prompt.validate_publication().unwrap();
    sink.prompt_variants.borrow_mut().clear();
    sink.cache_bust_marker = Some("replacement\n".into());
    materializer.prepare_graph(&GraphRecord::default());
    let published = sink.publish_request("n", published, Some(&context));
    assert_eq!(published.prompt.message_array().unwrap().as_ref(), expected);

    let missing = materializer
        .materialize_request(&node, GraphPrompt::empty())
        .unwrap();
    let error = sink
        .dispatch_request_with_context(
            "n",
            missing,
            &context,
            GraphDispatchOptions::default(),
            &|| {},
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("not published at readiness"));

    sink.prepare_prompt_variant(&graph, context.phase);
    let broken = materializer
        .publish_snapshot(
            &graph,
            &node,
            BTreeMap::from([(
                "a".into(),
                Rc::new(ChanVal::encoded_messages(vec![(
                    Value::Null,
                    Bytes::from_static(b"broken"),
                )])),
            )]),
        )
        .unwrap();
    let original = broken.message_array().unwrap();
    let request = materializer.materialize_request(&node, broken).unwrap();
    // Publication is infallible at the sink seam: policy can still refuse
    // this request before its original dispatch-time parse failure is raised.
    let published = sink.publish_request("n", request, Some(&context));
    assert_eq!(published.prompt.message_array().unwrap(), original);
    assert!(published.prompt.validate_publication().is_err());
    let error = sink
        .dispatch_request_with_context(
            "n",
            published,
            &context,
            GraphDispatchOptions::default(),
            &|| {},
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("normalization failed"));
}

#[test]
fn native_graph_generation_preserves_all_fields_and_rejects_invalid_metadata() {
    let sink = empty_engine_graph_sink();
    let mut node = empty_node();
    let generation = serde_json::json!({
        "min_tokens": 3, "temperature": 0.2, "top_p": 0.9, "top_k": 7,
        "seed": 42, "presence_penalty": 0.1, "frequency_penalty": 0.3,
        "repetition_penalty": 1.2
    });
    node.metadata
        .insert(GENERATION_METADATA_KEY.into(), generation.clone());
    let prepared = sink
        .prepared_metadata("all-generation", &node, &None, &None, &None)
        .unwrap();
    assert_eq!(
        serde_json::to_value(prepared.envelopes.extra_body.as_ref().unwrap()).unwrap(),
        generation
    );
    node.metadata.insert(
        GENERATION_METADATA_KEY.into(),
        serde_json::json!({"unsupported": true}),
    );
    let error = native_graph_generation_body(&node).unwrap_err();
    assert!(error.to_string().contains("unsupported field"));
    node.metadata
        .insert(GENERATION_METADATA_KEY.into(), serde_json::json!([]));
    assert!(
        native_graph_generation_body(&node)
            .unwrap_err()
            .to_string()
            .contains("must be an object")
    );
}

/// The agent record resolves `predecessor_failed` against this trace's failed
/// nodes, and a malformed record fails the dispatch instead of silently
/// dropping the request from the plan-fidelity gate and `sessions_started`.
#[test]
fn agent_record_resolves_failed_predecessors_and_refuses_malformed_metadata() {
    let sink = empty_engine_graph_sink();
    let mut node = empty_node();
    assert!(
        sink.agent_record("plain", &node).unwrap().is_none(),
        "a node without agent metadata carries no agent record"
    );

    node.metadata.insert(
        AGENT_RECORD_METADATA_KEY.into(),
        serde_json::json!({"request_class": "main", "planned_input_tokens": 64}),
    );
    node.metadata.insert(
        AGENT_DEPENDENCIES_METADATA_KEY.into(),
        serde_json::json!(["dependency"]),
    );
    let fields = sink.agent_record("agent", &node).unwrap().unwrap();
    assert_eq!(fields.request_class.as_deref(), Some("main"));
    assert_eq!(fields.planned_input_tokens, Some(64));
    assert_eq!(fields.predecessor_failed, Some(false));

    sink.failed_nodes.borrow_mut().insert("dependency".into());
    let fields = sink.agent_record("agent", &node).unwrap().unwrap();
    assert_eq!(
        fields.predecessor_failed,
        Some(true),
        "a failed planned dependency is the predecessor failure"
    );

    for malformed in [
        serde_json::json!("main"),
        serde_json::json!({"planned_input_tokens": "sixty-four"}),
    ] {
        node.metadata
            .insert(AGENT_RECORD_METADATA_KEY.into(), malformed.clone());
        let error = sink.agent_record("broken", &node).unwrap_err();
        assert!(
            format!("{error:#}").contains("\"broken\" carries malformed \"agent_record\""),
            "{malformed}: {error:#}"
        );
    }
}

/// A sink over the real dry-run endpoint runtime: 1 ms TTFT and ITL on the
/// injected SimClock, so `cancel_after_ns` settles as a genuine client
/// cancellation through the node task rather than a scripted reply.
fn dry_run_endpoint_runtime(clock: &Rc<SimClock>) -> Rc<dyn GraphEndpointRuntime> {
    let transport_config: crate::request::transport::dry_run::DryRunTransportConfigV2 =
        serde_json::from_value(serde_json::json!({"ttft_ms": 1.0, "itl_ms": 1.0})).unwrap();
    let execution =
        crate::request::transport::dry_run::dry_run_native_execution(&transport_config).unwrap();
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            // The endpoint materializer selects a URL even though the dry-run
            // dispatcher never dials it.
            config: RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }]),
        authored_accounting(),
        execution,
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    factory
        .prepare_worker(clock.clone(), 0, "test-model")
        .unwrap()
}

fn dry_run_dispatch_sink(clock: &Rc<SimClock>) -> EngineGraphSink {
    let mut sink = empty_engine_graph_sink();
    sink.clock = clock.clone();
    sink.run_origin_ns = 0;
    let observer = Rc::new(NativeMetricsObserver::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
    ));
    sink.observer = observer.clone();
    sink.request_observer = observer;
    sink.endpoint_runtime = dry_run_endpoint_runtime(clock);
    sink
}

/// A plan over `nodes` (each a `(node_id, node)` pair whose `program` is
/// overwritten with one shared user message) chained START -> first -> ... in
/// the given order, with every output channel declared in graph state.
fn agent_chain_plan(
    trace_id: &str,
    nodes: Vec<(&str, LlmNode)>,
) -> (GraphTracePlan, Arc<dyn SegmentStore>) {
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut pool = LayeredSegmentBuilder::new();
    let handle = pool
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"agent chain"}"#,
        ))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let root = programs
        .node(
            None,
            &[PromptItem::Seg(pool.view(handle).unwrap())],
            1,
            0,
            &pool,
        )
        .unwrap();
    let mut source = "START".to_owned();
    let mut edges = Vec::new();
    let mut state = BTreeMap::new();
    let mut graph_nodes = BTreeMap::new();
    for (node_id, mut node) in nodes {
        node.program = root;
        state.insert(node.output.clone(), Default::default());
        edges.push(
            serde_json::from_value(serde_json::json!({"source": source, "target": node_id}))
                .unwrap(),
        );
        source = node_id.to_owned();
        graph_nodes.insert(node_id.to_owned(), node.into());
    }
    let plan = GraphTracePlan {
        graph: GraphRecord {
            nodes: graph_nodes.into(),
            state: state.into(),
            edges,
            programs: programs.finish(),
            ..GraphRecord::default()
        },
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    };
    (plan, Arc::new(pool.freeze().unwrap()))
}

/// The planned abort deadline the `abort` node of
/// [`run_planned_abort_chain`] carries. Its 50-token dry-run response would
/// end near 50 ms, so the deadline always fires first.
const PLANNED_ABORT_MS: i64 = 10;

/// A competing per-request cancellation deadline on one node, as a stop
/// condition or a phase request-cancellation policy supplies it.
struct CompetingDeadlinePolicy {
    node_id: &'static str,
    cancel_after_ns: i64,
}

struct CompetingDeadlinePermit(Option<i64>);

impl aiperf_workloads::graph::policy::NodeDispatchPermit for CompetingDeadlinePermit {
    fn options(&self) -> GraphDispatchOptions {
        GraphDispatchOptions {
            cancel_after_ns: self.0,
            issue: None,
        }
    }
}

#[async_trait(?Send)]
impl NodeDispatchPolicy for CompetingDeadlinePolicy {
    async fn admit(
        &self,
        info: &NodeDispatchInfo,
    ) -> Result<
        Box<dyn aiperf_workloads::graph::policy::NodeDispatchPermit>,
        aiperf_workloads::graph::policy::GraphPolicyError,
    > {
        Ok(Box::new(CompetingDeadlinePermit(
            (info.node_id == self.node_id).then_some(self.cancel_after_ns),
        )))
    }
}

/// What the engine sink concluded about one run of the planned-abort chain.
#[derive(Debug, Default)]
struct PlannedAbortChainOutcome {
    /// The sink's failed-node set after the trace drained.
    failed_nodes: HashSet<String>,
    /// The `abort` node's record: `(errored, planned_abort_fired)`.
    abort_record: Option<(bool, bool)>,
    /// The successor's resolved `predecessor_failed`.
    successor_predecessor_failed: Option<Option<bool>>,
}

/// Run a planned-abort `abort` node feeding a `next` node that declares it as
/// its planned dependency, through the real general executor and engine sink
/// over the dry-run transport, with an optional competing deadline on
/// `abort`. The executor merges the two deadlines exactly as production does.
fn run_planned_abort_chain(competing_ns: Option<i64>) -> PlannedAbortChainOutcome {
    let mut abort = empty_node();
    abort.output = "abort_out".into();
    abort.max_tokens = Some(50);
    abort.metadata.insert(
        aiperf_core::model::graph::model::PLANNED_ABORT_AFTER_MS_METADATA_KEY.into(),
        serde_json::json!(PLANNED_ABORT_MS),
    );
    abort.metadata.insert(
        AGENT_RECORD_METADATA_KEY.into(),
        serde_json::json!({
            "request_class": "main",
            "compaction_expected_effect": "no_mutation_aborted",
        }),
    );
    let mut next = empty_node();
    next.output = "next_out".into();
    next.max_tokens = Some(1);
    next.metadata.insert(
        AGENT_RECORD_METADATA_KEY.into(),
        serde_json::json!({"request_class": "main"}),
    );
    next.metadata.insert(
        AGENT_DEPENDENCIES_METADATA_KEY.into(),
        serde_json::json!(["abort"]),
    );
    let (plan, segments) =
        agent_chain_plan("planned-abort", vec![("abort", abort), ("next", next)]);
    let clock = Rc::new(SimClock::new());
    let outcome = Rc::new(RefCell::new(PlannedAbortChainOutcome::default()));
    let captured = outcome.clone();
    let driven = clock.clone();
    let run = driven.drive(Box::pin(async move {
        let mut sink = dry_run_dispatch_sink(&clock);
        sink.trace_id = "planned-abort".into();
        sink.segments = segments;
        let (sender, mut receiver) = mpsc::unbounded_channel();
        sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
        let sink = sink.into_owned();
        let mut local = LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            Rc::new(SegmentItemsMaterializer::new(sink.segments.clone())),
            sink.clone(),
        );
        if let Some(cancel_after_ns) = competing_ns {
            local = local.with_node_policy(Rc::new(CompetingDeadlinePolicy {
                node_id: "abort",
                cancel_after_ns,
            }));
        }
        sink.configure_stage(&plan, None);
        local
            .execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None)
            .await
            .expect("the resilient failure policy drains the chain");
        sink.reports.finish_operations().await;
        sink.reports.finish_reports().await.unwrap();
        let mut outcome = captured.borrow_mut();
        outcome.failed_nodes = sink.failed_nodes.borrow().clone();
        while let Ok(event) = receiver.try_recv() {
            let GraphExecutionEvent::Record {
                record, node_id, ..
            } = event
            else {
                continue;
            };
            match node_id.as_deref() {
                Some("abort") => {
                    outcome.abort_record =
                        Some((record.ingest.errored, record.ingest.planned_abort_fired()));
                }
                Some("next") => {
                    outcome.successor_predecessor_failed = Some(
                        record
                            .ingest
                            .agent
                            .as_ref()
                            .and_then(|agent| agent.predecessor_failed),
                    );
                }
                other => panic!("unexpected record for node {other:?}"),
            }
        }
    }));
    assert!(!run.deadlocked);
    Rc::try_unwrap(outcome)
        .expect("the driven body released its outcome handle")
        .into_inner()
}

/// The engine sink excuses a planned abort only when the plan's own deadline
/// is the one that fired (`planned_abort_won`). Then the node is not marked
/// failed, its successor sees no failed predecessor, and its record is the
/// fired planned abort that the error counts exclude.
#[test]
fn a_planned_abort_under_its_own_deadline_does_not_fail_the_node() {
    let planned_ns = PLANNED_ABORT_MS * 1_000_000;
    // No competing deadline, and a competing deadline later than the plan's:
    // the merge keeps the planned one either way.
    for competing_ns in [None, Some(planned_ns * 3)] {
        let outcome = run_planned_abort_chain(competing_ns);
        assert!(
            outcome.failed_nodes.is_empty(),
            "{competing_ns:?}: a won planned abort is not a node failure: {outcome:?}"
        );
        let (_, planned_abort_fired) = outcome
            .abort_record
            .unwrap_or_else(|| panic!("{competing_ns:?}: the abort node has a record"));
        assert!(
            planned_abort_fired,
            "{competing_ns:?}: the record is the fired planned abort, outside the error count"
        );
        assert_eq!(
            outcome.successor_predecessor_failed,
            Some(Some(false)),
            "{competing_ns:?}: the successor must not see a failed predecessor"
        );
    }
}

/// A cancellation under an earlier competing deadline (a stop condition or a
/// phase cancellation policy) belongs to that source: the engine sink marks
/// the planned-abort node failed, so its successor sees `predecessor_failed`.
#[test]
fn an_earlier_competing_deadline_on_a_planned_abort_node_fails_the_node() {
    let competing_ns = PLANNED_ABORT_MS * 1_000_000 / 5;
    let outcome = run_planned_abort_chain(Some(competing_ns));
    assert_eq!(
        outcome.failed_nodes,
        HashSet::from(["abort".to_owned()]),
        "{outcome:?}"
    );
    assert!(
        outcome.abort_record.is_some(),
        "the abort node has a record"
    );
    assert_eq!(
        outcome.successor_predecessor_failed,
        Some(Some(true)),
        "the successor must see the competing cancellation as a failed predecessor"
    );
}

/// Bind `plan` as the sink's stage, publish its `agent` node's request at
/// readiness and dispatch it through the real profiling dispatch path.
async fn dispatch_agent_node(
    sink: &EngineGraphSink,
    plan: &GraphTracePlan,
) -> Result<GraphReply<OpenAiChatMessage>> {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    sink.configure_stage(plan, None);
    let node = plan.graph.nodes["agent"]
        .as_llm()
        .expect("agent fixture node")
        .clone();
    let request = SegmentItemsMaterializer::new(sink.segments.clone())
        .materialize_request(&node, GraphPrompt::empty())?;
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new(sink.trace_id.clone()),
    };
    // Readiness publishes the prompt presentation, as the executor does
    // before any firing delay.
    let request = sink.publish_request("agent", request, Some(&context));
    sink.dispatch_request_with_context(
        "agent",
        request,
        &context,
        GraphDispatchOptions::default(),
        &|| {},
    )
    .await
}

/// A malformed agent record fails the real dispatch, naming the node and the
/// key, before the node is counted as dispatched, arrived, or registered. A
/// well-formed record on the same sink then moves every counter, so the
/// unchanged counters are not vacuous.
#[test]
fn a_malformed_agent_record_fails_dispatch_before_any_bookkeeping() {
    let mut node = empty_node();
    node.max_tokens = Some(1);
    node.metadata.insert(
        AGENT_RECORD_METADATA_KEY.into(),
        serde_json::json!({"planned_input_tokens": "sixty-four"}),
    );
    let (malformed, segments) = agent_chain_plan("agent-record", vec![("agent", node)]);
    // The control is the same plan over the same segments with a decodable
    // record.
    let mut valid = malformed.clone();
    Arc::make_mut(&mut valid.graph.nodes)
        .get_mut("agent")
        .and_then(|node| node.as_llm_mut())
        .expect("agent fixture node")
        .metadata
        .insert(
            AGENT_RECORD_METADATA_KEY.into(),
            serde_json::json!({"request_class": "main"}),
        );
    let clock = Rc::new(SimClock::new());
    let driven = clock.clone();
    let run = driven.drive(Box::pin(async move {
        let mut sink = dry_run_dispatch_sink(&clock);
        sink.trace_id = "agent-record".into();
        // The control's record is delivered, so its event receiver stays open.
        let (sender, _events) = mpsc::unbounded_channel();
        sink.events = Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
        sink.segments = segments;
        sink.branch_roster = HashMap::from([(
            "agent".to_owned(),
            BranchRosterEntry {
                session: "session".into(),
                depth: 0,
                terminal: true,
                delayed: false,
                join: false,
                prerequisites: Vec::new(),
            },
        )]);
        sink.branch_outcomes = RefCell::new(HashMap::from([(
            "session".to_owned(),
            BranchSessionOutcome::default(),
        )]));
        let sink = sink.into_owned();
        let bookkeeping = |sink: &EngineGraphSink| {
            (
                sink.branch_outcomes.borrow()["session"].dispatched,
                sink.arrivals.get(),
                sink.reports.backlog().high_water_reports,
            )
        };

        let error = dispatch_agent_node(&sink, &malformed)
            .await
            .expect_err("a malformed agent record must fail the dispatch");
        assert!(
            format!("{error:#}")
                .contains("graph node \"agent\" carries malformed \"agent_record\""),
            "{error:#}"
        );
        assert_eq!(
            bookkeeping(&sink),
            (false, 0, 0),
            "nothing is dispatched, arrived, or registered"
        );

        dispatch_agent_node(&sink, &valid)
            .await
            .expect("the well-formed control dispatches");
        assert_eq!(
            bookkeeping(&sink),
            (true, 1, 1),
            "the control proves each counter observes a real dispatch"
        );
        sink.reports.finish_operations().await;
        sink.reports.finish_reports().await.unwrap();
    }));
    assert!(!run.deadlocked);
}

// Generation metadata remains graph-owned in every feature view.
#[test]
fn prepared_metadata_reuses_typed_specs_and_refreshes_changed_fields() {
    let sink = empty_engine_graph_sink();
    let mut node = empty_node();
    node.metadata.insert(
        aiperf_workloads::graph::native_graph_evidence::GENERATION_METADATA_KEY.into(),
        serde_json::json!({"temperature":0.2,"top_p":0.9}),
    );
    let tools = Some(Bytes::from_static(
        br#"[{"type":"function","function":{"name":"bash"}}]"#,
    ));
    let body = Some(Bytes::from_static(br#"{"temperature":0.7}"#));
    let first = sink
        .prepared_metadata("node", &node, &tools, &body, &None)
        .unwrap();
    let second = sink
        .prepared_metadata("node", &node, &tools.clone(), &body.clone(), &None)
        .unwrap();
    assert!(Rc::ptr_eq(&first, &second));
    let other_node = sink
        .prepared_metadata("other-node", &node, &tools, &body, &None)
        .unwrap();
    assert!(!Rc::ptr_eq(&first, &other_node));
    assert!(Rc::ptr_eq(&first.envelopes, &other_node.envelopes));
    assert_eq!(
        first.envelopes.raw_tools.as_ref().unwrap()[0]["function"]["name"],
        "bash"
    );
    assert_eq!(
        first.envelopes.extra_body.as_ref().unwrap()["temperature"],
        0.7
    );
    assert_eq!(first.envelopes.extra_body.as_ref().unwrap()["top_p"], 0.9);
    let mut without_generation = node.clone();
    without_generation
        .metadata
        .remove(aiperf_workloads::graph::native_graph_evidence::GENERATION_METADATA_KEY);
    let absent = sink
        .prepared_metadata(
            "without-generation",
            &without_generation,
            &tools,
            &body,
            &None,
        )
        .unwrap();
    assert!(
        absent
            .envelopes
            .extra_body
            .as_ref()
            .unwrap()
            .get("top_p")
            .is_none()
    );
    let changed_body = Some(Bytes::from_static(br#"{"temperature":0.4}"#));
    let changed = sink
        .prepared_metadata("node", &node, &tools, &changed_body, &None)
        .unwrap();
    assert!(!Rc::ptr_eq(&first, &changed));
    assert_eq!(
        changed.envelopes.extra_body.as_ref().unwrap()["temperature"],
        0.4
    );
    assert!(
        sink.prepared_metadata(
            "node",
            &node,
            &Some(Bytes::from_static(b"{}")),
            &body,
            &None
        )
        .is_err()
    );
    assert!(Rc::ptr_eq(
        &changed,
        &sink
            .prepared_metadata("node", &node, &tools, &changed_body, &None)
            .unwrap()
    ));
}

/// Runtime with named builtin-endpoint profiles for the consumed-output
/// guard tests; `"default"` is the run's default endpoint profile.
fn guard_runtime(profiles: &[(&str, &str)]) -> Rc<dyn GraphEndpointRuntime> {
    PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(
            profiles
                .iter()
                .map(|(profile_id, endpoint_id)| {
                    aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                        profile_id: (*profile_id).into(),
                        endpoint_id: EndpointId::new(endpoint_id).unwrap(),
                        config: RawEndpointConfig {
                            urls: vec!["http://127.0.0.1:1".into()],
                            ..RawEndpointConfig::default()
                        },
                        connection_reuse: ConnectionReuseStrategy::Pooled,
                        client: Default::default(),
                        session_header: None,
                    }
                })
                .collect::<Vec<_>>(),
        ),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap()
    .prepare_worker(Rc::new(SimClock::new()), 0, "m")
    .unwrap()
}

#[test]
fn unary_graph_embeddings_do_not_warn_for_speculative_streaming() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::unary_graph_embeddings_do_not_warn_for_speculative_streaming"
        ),
        &[],
    ) {
        return;
    }
    use aiperf_test_support::tracing_capture::capture_logs_at_level;

    let prepare = |endpoint_id: &str, streaming| {
        PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![
                aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                    profile_id: "default".into(),
                    endpoint_id: EndpointId::new(endpoint_id).unwrap(),
                    config: RawEndpointConfig {
                        urls: vec!["http://127.0.0.1:1".into()],
                        streaming,
                        ..RawEndpointConfig::default()
                    },
                    connection_reuse: ConnectionReuseStrategy::Pooled,
                    client: Default::default(),
                    session_header: None,
                },
            ]),
            authored_accounting(),
            Arc::new(crate::request::http_execution::HttpNativeExecution::new(
                Arc::new(crate::request::turn_execution::HttpExecutionFactory),
            )),
            None,
            GraphCaptureSwitches::default(),
        )
        .unwrap()
        .prepare_worker(Rc::new(SimClock::new()), 0, "m")
        .unwrap()
    };
    let input = |streaming| {
        GraphEndpointRequest::new(
            Uuid::nil(),
            "m".into(),
            Turn {
                texts: vec![aiperf_core::endpoints::models::Media::new(vec![
                    "question".into(),
                ])],
                ..Turn::default()
            },
            streaming,
            1,
            "trace".into(),
            Phase::Profiling,
        )
    };
    let (runtime, preparation_logs) =
        capture_logs_at_level(tracing::Level::WARN, || prepare("embeddings", false));
    assert!(
        !preparation_logs.contains("streaming"),
        "{preparation_logs}"
    );

    let (unary, unary_logs) = capture_logs_at_level(tracing::Level::WARN, || {
        runtime.materialize(input(false)).unwrap()
    });
    assert!(!unary_logs.contains("streaming"), "{unary_logs}");
    assert!(!unary.request.streaming);
    let body: serde_json::Value =
        serde_json::from_slice(&unary.request.body.as_ref().unwrap().to_wire().unwrap()).unwrap();
    assert!(body.get("input").is_some(), "{body}");

    // The speculative slot must not consume the warning latch. Selecting it
    // for an actual node warns once and still dispatches the unary fallback.
    let (_, selected_logs) = capture_logs_at_level(tracing::Level::WARN, || {
        for _ in 0..2 {
            let selected = runtime.materialize(input(true)).unwrap();
            assert!(!selected.request.streaming);
        }
    });
    assert_eq!(
        selected_logs.matches("does not support streaming").count(),
        1,
        "{selected_logs}"
    );
    assert!(selected_logs.contains("embeddings"), "{selected_logs}");

    // An authored unsupported profile still warns during its own preparation,
    // before any node selects it; only the synthetic variant stays quiet.
    let (_, authored_logs) =
        capture_logs_at_level(tracing::Level::WARN, || prepare("chat_embeddings", true));
    assert_eq!(
        authored_logs.matches("does not support streaming").count(),
        1,
        "{authored_logs}"
    );
    assert!(authored_logs.contains("chat_embeddings"), "{authored_logs}");
}

/// Two-node guard fixture: `producer` writes channel `reply`; the edge to
/// `consumer` is always present (an edge alone is a count/timing
/// dependency, never payload consumption), and `consumer`'s program
/// splices the producer's channel exactly when `splice` is set.
fn guard_chain_graph(splice: bool) -> GraphRecord {
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let producer_program = programs.node(None, &[], 0, 0, &store).unwrap();
    let consumer_items = if splice {
        vec![PromptItem::Splice(SpliceKey(0))]
    } else {
        Vec::new()
    };
    let consumer_program = programs.node(None, &consumer_items, 0, 0, &store).unwrap();
    let mut producer = empty_node();
    producer.output = "reply".into();
    producer.program = producer_program;
    producer.streaming = false;
    let mut consumer = empty_node();
    consumer.output = "consumer_out".into();
    consumer.program = consumer_program;
    consumer.streaming = false;
    GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["reply".into()]),
        nodes: BTreeMap::from([
            ("consumer".into(), consumer.into()),
            ("producer".into(), producer.into()),
        ])
        .into(),
        edges: vec![aiperf_core::model::graph::model::StaticEdge {
            source: "producer".into(),
            target: "consumer".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        }],
        ..GraphRecord::default()
    }
}

/// Dispatch one node with an unpublished prompt. The guard check runs at
/// the top of dispatch, so a refusal error proves pre-materialization
/// precedence; anything else (the existing publication failure) proves
/// the guard abstained for this node.
async fn guard_dispatch_error(
    sink: &EngineGraphSink,
    graph: &GraphRecord,
    node_id: &str,
    phase: Phase,
) -> String {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    let node = graph
        .nodes
        .get(node_id)
        .and_then(|node| node.as_llm())
        .expect("guard fixture node")
        .clone();
    let materializer = SegmentItemsMaterializer::new(sink.segments.clone());
    let request = materializer
        .materialize_request(&node, GraphPrompt::empty())
        .unwrap();
    let context = GraphDispatchContext {
        phase,
        trace_subphase: if phase == Phase::Warmup {
            TraceSubphase::Warmup
        } else {
            TraceSubphase::Profiling
        },
        trace_instance: TraceInstanceId::new(sink.trace_id.clone()),
    };
    sink.dispatch_request_with_context(
        node_id,
        request,
        &context,
        GraphDispatchOptions::default(),
        &|| {},
    )
    .await
    .expect_err("the guard refusal or the deferred publication failure must fire")
    .to_string()
}

/// A genuinely valid two-node chain as the dag lowering emits it:
/// authored static message segments, the consumer's program splicing the
/// producer's output channel, both channels declared in graph state, and
/// a START entry edge. Returns the graph and its frozen segment store.
fn guard_chain_valid_graph() -> (GraphRecord, Arc<dyn SegmentStore>) {
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let mut store = LayeredSegmentBuilder::new();
    let mut compile = |text: &str| {
        let raw = store
            .intern_raw(Bytes::from(
                serde_json::to_vec(&serde_json::json!([{"role":"user","content":text}])).unwrap(),
            ))
            .unwrap();
        aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap()
    };
    let alpha = compile("authored marker alpha");
    let beta = compile("authored marker beta");
    let mut programs = ProgramBuilder::new();
    let producer_program = programs
        .node(
            None,
            &[PromptItem::Seg(store.view(alpha[0]).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    // Exactly the lowering's chain shape: the successor context extends
    // the producer program with a splice of the producer's channel.
    let context = programs
        .node(
            Some(producer_program),
            &[PromptItem::Splice(SpliceKey(0))],
            0,
            0,
            &store,
        )
        .unwrap();
    let consumer_program = programs
        .node(
            Some(context),
            &[PromptItem::Seg(store.view(beta[0]).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let mut producer = empty_node();
    producer.output = "reply".into();
    producer.program = producer_program;
    producer.streaming = false;
    let mut consumer = empty_node();
    consumer.output = "consumer_out".into();
    consumer.program = consumer_program;
    consumer.streaming = false;
    let channel = || aiperf_core::model::graph::model::ChannelSpec {
        channel_type: aiperf_core::model::graph::model::ChannelType::Messages,
        reducer: aiperf_core::model::graph::model::ReducerName::AddMessages,
        unused_output: false,
    };
    let edge = |source: &str, target: &str| aiperf_core::model::graph::model::StaticEdge {
        source: source.into(),
        target: target.into(),
        delay_after_predecessor_us: None,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    };
    let graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["reply".into()]),
        state: BTreeMap::from([
            ("reply".into(), channel()),
            ("consumer_out".into(), channel()),
        ])
        .into(),
        nodes: BTreeMap::from([
            ("consumer".into(), consumer.into()),
            ("producer".into(), producer.into()),
        ])
        .into(),
        edges: vec![
            edge(aiperf_core::model::graph::model::START_NODE_ID, "producer"),
            edge("producer", "consumer"),
        ],
        ..GraphRecord::default()
    };
    (graph, Arc::new(store.freeze().unwrap()))
}

/// The refusal names the producer node, its consumed channel, the
/// consuming node, and the selected endpoint's canonical id.
fn assert_consumed_nontext_refusal(error: &str, producer: &str, channel: &str) {
    assert!(
        error.contains(&format!("{producer:?}"))
            && error.contains(&format!("{channel:?}"))
            && error.contains("chat_embeddings"),
        "refusal must name node, channel, and endpoint: {error}"
    );
    assert!(
        error.contains("no text or token output"),
        "refusal must state the unsupported consumption: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn consumed_nontext_output_refuses_selected_prepared_binding() {
    let runtime = guard_runtime(&[("default", "chat_embeddings")]);
    // A splicing-dialect consumer: chat_embeddings itself declares
    // splices_lowered_wires, so the witness chain shape refuses.
    let graph = guard_chain_graph(true);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.configure_stage(&graph_stage(&graph), None);
    {
        let refusals = sink.consumed_output_refusals.borrow();
        let refusal = refusals
            .get("producer")
            .expect("the consumed producer must carry a refusal verdict");
        assert_eq!(refusal.channel, "reply");
        assert_eq!(refusal.consumer, "consumer");
        assert_eq!(refusal.endpoint, "chat_embeddings");
        assert!(
            !refusals.contains_key("consumer"),
            "the consuming node's own output is not consumed"
        );
    }
    let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
    assert_consumed_nontext_refusal(&error, "producer", "reply");
    // The consumer has no verdict: its dispatch passes the guard and
    // reaches the existing deferred-publication failure.
    let error = guard_dispatch_error(&sink, &graph, "consumer", Phase::Profiling).await;
    assert!(
        error.contains("not published at readiness"),
        "consumer must not be refused by the guard: {error}"
    );

    // Isolate the raw-provenance-bit predicate, not actual history reading:
    // cohere_rankings reads named texts, not raw messages or lowered wires.
    // It declares neither current-only media, logical text nor wire splicing.
    // The non-raw rankings arm below is the paired abstention control;
    // neither arm establishes end-to-end graph ranking support.
    let raw_runtime = guard_runtime(&[
        ("default", "chat_embeddings"),
        ("rankings", "cohere_rankings"),
    ]);
    let mut raw_graph = guard_chain_graph(true);
    let consumer = Arc::make_mut(&mut raw_graph.nodes)
        .get_mut("consumer")
        .and_then(|node| node.as_llm_mut())
        .unwrap();
    consumer
        .metadata
        .insert("endpoint".into(), serde_json::json!("rankings"));
    consumer.request =
        Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = raw_runtime;
    sink.configure_stage(&graph_stage(&raw_graph), None);
    assert!(
        sink.consumed_output_refusals
            .borrow()
            .contains_key("producer"),
        "the raw-provenance bit alone satisfies the guard's structural history predicate"
    );
    let error = guard_dispatch_error(&sink, &raw_graph, "producer", Phase::Profiling).await;
    assert_consumed_nontext_refusal(&error, "producer", "reply");
}

#[tokio::test(flavor = "current_thread")]
async fn logical_text_consumer_proves_nonraw_inherited_output_consumption() {
    let runtime = guard_runtime(&[("default", "chat_embeddings"), ("text", "completions")]);
    let mut graph = guard_chain_graph(true);
    let consumer = Arc::make_mut(&mut graph.nodes)
        .get_mut("consumer")
        .and_then(|node| node.as_llm_mut())
        .unwrap();
    consumer
        .metadata
        .insert("endpoint".into(), serde_json::json!("text"));
    consumer.request = None;
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime;
    sink.configure_stage(&graph_stage(&graph), None);
    let facts = sink
        .node_endpoint_facts(graph.nodes["consumer"].as_llm().unwrap())
        .unwrap();
    assert!(facts.needs_graph_logical_text);
    assert!(!facts.splices_lowered_wires);
    assert!(facts.graph_input_consumption.is_none());
    assert!(
        sink.consumed_output_refusals
            .borrow()
            .contains_key("producer")
    );
    let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
    assert_consumed_nontext_refusal(&error, "producer", "reply");
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_nontext_and_count_only_dependencies_remain_allowed() {
    let runtime = guard_runtime(&[("default", "chat_embeddings")]);
    // Terminal producer: no node splices its output, so no verdict forms
    // and dispatch proceeds past the guard.
    let mut terminal_graph = guard_chain_graph(false);
    Arc::make_mut(&mut terminal_graph.nodes).remove("consumer");
    terminal_graph.edges.clear();
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.configure_stage(&graph_stage(&terminal_graph), None);
    assert!(sink.consumed_output_refusals.borrow().is_empty());
    let error = guard_dispatch_error(&sink, &terminal_graph, "producer", Phase::Profiling).await;
    assert!(
        error.contains("not published at readiness"),
        "a terminal non-text producer is never refused by the guard: {error}"
    );

    // Count/timing-only dependency: an edge without a prompt splice is
    // not consumption, for producer or successor.
    let graph = guard_chain_graph(false);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime;
    sink.configure_stage(&graph_stage(&graph), None);
    assert!(sink.consumed_output_refusals.borrow().is_empty());
    for node_id in ["producer", "consumer"] {
        let error = guard_dispatch_error(&sink, &graph, node_id, Phase::Profiling).await;
        assert!(
            error.contains("not published at readiness"),
            "an edge-only dependency must not trigger the guard: {error}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn consumed_output_guard_uses_selected_profile_and_phase() {
    let runtime = guard_runtime(&[
        ("default", "chat"),
        ("embeds", "chat_embeddings"),
        ("audio", "audio_transcription"),
    ]);
    // The producer-side verdict keys on the SELECTED profile's declared
    // output modalities only: the unselected default (chat, text) and a
    // produces_tokens=false endpoint with text output
    // (audio_transcription) stay allowed; the selected embedding profile
    // refuses, in both phases.
    for (selector, refused) in [
        (None, false),
        (Some("embeds"), true),
        (Some("audio"), false),
    ] {
        let mut graph = guard_chain_graph(true);
        if let Some(selector) = selector {
            Arc::make_mut(&mut graph.nodes)
                .get_mut("producer")
                .and_then(|node| node.as_llm_mut())
                .unwrap()
                .metadata
                .insert("endpoint".into(), serde_json::json!(selector));
        }
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime = runtime.clone();
        sink.configure_stage(&graph_stage(&graph), None);
        assert_eq!(
            sink.consumed_output_refusals
                .borrow()
                .contains_key("producer"),
            refused,
            "selector {selector:?} refusal mismatch"
        );
        for phase in [Phase::Profiling, Phase::Warmup] {
            let error = guard_dispatch_error(&sink, &graph, "producer", phase).await;
            if refused {
                assert_consumed_nontext_refusal(&error, "producer", "reply");
            } else {
                assert!(
                    error.contains("not published at readiness"),
                    "selector {selector:?} phase {phase:?} must pass the guard: {error}"
                );
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn consumed_output_fact_refreshes_after_stage_replacement() {
    let runtime = guard_runtime(&[("default", "chat_embeddings")]);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime;
    // Reader present, then removed, then re-added across stage installs:
    // no stale verdict in either direction.
    for (splice, refused) in [(true, true), (false, false), (true, true)] {
        let graph = guard_chain_graph(splice);
        sink.configure_stage(&graph_stage(&graph), None);
        assert_eq!(
            sink.consumed_output_refusals
                .borrow()
                .contains_key("producer"),
            refused,
            "stage replacement must refresh the verdict (splice={splice})"
        );
        let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
        if refused {
            assert_consumed_nontext_refusal(&error, "producer", "reply");
        } else {
            assert!(
                error.contains("not published at readiness"),
                "a removed reader must not leave a stale refusal: {error}"
            );
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn enrolled_consumer_negative_control() {
    let runtime = guard_runtime(&[("default", "image_edit")]);
    let mut graph = guard_chain_graph(true);
    // Raw rendering on the consumer makes renders_history TRUE, so the
    // enrollment conjunct (graph_input_consumption is Some) is the ONLY
    // fact defeating consumption — the bypass is isolated, not shadowed
    // by a non-splicing dialect or a non-raw node.
    Arc::make_mut(&mut graph.nodes)
        .get_mut("consumer")
        .and_then(|node| node.as_llm_mut())
        .unwrap()
        .request =
        Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime;
    sink.configure_stage(&graph_stage(&graph), None);
    let consumer = graph
        .nodes
        .get("consumer")
        .and_then(|node| node.as_llm())
        .unwrap();
    // Structural splice and raw rendering both hold...
    let spliced: Vec<&str> = consumer.splice_channels(&graph).unwrap().collect();
    assert_eq!(spliced, ["reply"]);
    assert!(
        consumer
            .request
            .as_ref()
            .is_some_and(|request| request.uses_recorded_raw_messages()),
        "the consumer renders the inherited array from raw messages"
    );
    // ...and the selected endpoint is in fact enrolled...
    let facts = sink
        .node_endpoint_facts(consumer)
        .expect("image_edit selection resolves");
    assert!(facts.graph_input_consumption.is_some());
    assert!(!facts.splices_lowered_wires);
    // ...so enrollment alone defeats consumption: no verdict, and the
    // producer's dispatch passes the guard to the existing deferred
    // publication failure.
    assert!(sink.consumed_output_refusals.borrow().is_empty());
    let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
    assert!(
        error.contains("not published at readiness"),
        "an enrolled current-only consumer must not trigger the guard: {error}"
    );
}

#[test]
fn broader_conditional_guard_tracks_current_scope_and_stage_replacement() {
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    // Predicate control: a declared lowered-wire reader cannot be exempted
    // by current media, even when current NIM pairing suppresses text history.
    struct LoweredReader(Rc<dyn GraphEndpointRuntime>);
    impl GraphEndpointRuntime for LoweredReader {
        fn selected_endpoint_facts(
            &self,
            input: &GraphEndpointRequest,
        ) -> Option<SelectedGraphEndpointFacts> {
            let mut facts = self.0.selected_endpoint_facts(input)?;
            if input.selector.as_deref() == Some("media") {
                facts.splices_lowered_wires = true;
            }
            Some(facts)
        }
        fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
            self.0.materialize(input)
        }
        fn transport_label(&self) -> &'static str {
            self.0.transport_label()
        }
    }
    let image =
        serde_json::json!({"role":"user","content":[broader_image("data:image/png;base64,QQ==")]});
    let cases = [
        ("images", Some(vec![image.clone()]), false, Some(true)),
        (
            "text",
            Some(vec![serde_json::json!({"role":"user","content":"current"})]),
            false,
            Some(false),
        ),
        ("unknown", None, false, None),
        ("empty", Some(vec![]), false, Some(false)),
        (
            "literal",
            Some(vec![
                serde_json::json!({"role":"user","content":"literal image_url is text"}),
            ]),
            false,
            Some(false),
        ),
        (
            "bad-image",
            Some(vec![
                serde_json::json!({"content":[broader_image("data:image/png;base64,bad!")]}),
            ]),
            false,
            None,
        ),
        ("unreadable", Some(vec![]), true, None),
        ("malformed-json", Some(vec![]), false, None),
        ("images-again", Some(vec![image]), false, Some(true)),
    ];
    for endpoint in [
        "nim_embeddings",
        "ollama_generate",
        "ollama_chat",
        "kserve_v2_vlm",
        "image_retrieval",
        "riva_asr",
    ] {
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime =
            guard_runtime(&[("default", "chat_embeddings"), ("media", endpoint)]);
        for (label, current, unreadable, projected) in &cases {
            let mut store = LayeredSegmentBuilder::new();
            let history_raw = store
                .intern_raw(Bytes::from(
                    serde_json::to_vec(&[serde_json::json!({
                        "role":"user","content":[broader_image("data:image/png;base64,SA==")]
                    })])
                    .unwrap(),
                ))
                .unwrap();
            let history =
                aiperf_core::model::graph::segment::compile_message_array(&mut store, history_raw)
                    .unwrap();
            let handles = current.as_ref().map(|messages| {
                // Known-empty published provenance is an empty handle slice,
                // not an authored raw array: the array compiler correctly
                // rejects an empty request. Keep None distinct from Some([]).
                if messages.is_empty() {
                    return Vec::new();
                }
                let raw = store
                    .intern_raw(Bytes::from(serde_json::to_vec(messages).unwrap()))
                    .unwrap();
                aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap()
            });
            let malformed = (*label == "malformed-json")
                .then(|| store.intern_message("user", b"{", []).unwrap());
            let mut programs = ProgramBuilder::new();
            let producer_program = programs.node(None, &[], 0, 0, &store).unwrap();
            let mut items: Vec<_> = history
                .iter()
                .map(|handle| PromptItem::Seg(store.view(*handle).unwrap()))
                .collect();
            items.push(PromptItem::Splice(SpliceKey(0)));
            let consumer_program = programs.node(None, &items, 0, 0, &store).unwrap();
            let mut graph = guard_chain_graph(true);
            graph.programs = programs.finish();
            Arc::make_mut(&mut graph.nodes)
                .get_mut("producer")
                .unwrap()
                .as_llm_mut()
                .unwrap()
                .program = producer_program;
            let consumer = Arc::make_mut(&mut graph.nodes)
                .get_mut("consumer")
                .unwrap()
                .as_llm_mut()
                .unwrap();
            consumer.program = consumer_program;
            consumer
                .metadata
                .insert("endpoint".into(), serde_json::json!("media"));
            consumer.current_turn_messages = if *unreadable {
                Some(vec![Handle::from_raw(u64::MAX)])
            } else if let Some(handle) = malformed {
                Some(vec![handle])
            } else {
                handles
            };
            consumer.request = Some(
                aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None),
            );
            sink.segments = Arc::new(store.freeze().unwrap());
            assert_eq!(
                sink.node_current_images(consumer),
                *projected,
                "{label} projection authority"
            );
            sink.configure_stage(&graph_stage(&graph), None);
            let expected = match endpoint {
                "nim_embeddings" => *projected != Some(true),
                "image_retrieval" | "riva_asr" => false,
                _ => true,
            };
            assert_eq!(
                sink.consumed_output_refusals
                    .borrow()
                    .contains_key("producer"),
                expected,
                "{endpoint} {label}: inherited images never establish current pairing"
            );
            if endpoint == "nim_embeddings" && *projected == Some(true) {
                let ordinary = sink.endpoint_runtime.clone();
                sink.endpoint_runtime = Rc::new(LoweredReader(ordinary.clone()));
                sink.configure_stage(&graph_stage(&graph), None);
                assert!(
                    sink.consumed_output_refusals
                        .borrow()
                        .contains_key("producer"),
                    "a lowered-wire reader remains consumed independently of current pairing"
                );
                sink.endpoint_runtime = ordinary;
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn abstain_on_unresolvable_or_unknown_consumer() {
    let runtime = guard_runtime(&[
        ("default", "chat_embeddings"),
        ("rankings", "cohere_rankings"),
    ]);
    for selector in ["missing-profile", "rankings"] {
        let mut graph = guard_chain_graph(true);
        Arc::make_mut(&mut graph.nodes)
            .get_mut("consumer")
            .and_then(|node| node.as_llm_mut())
            .unwrap()
            .metadata
            .insert("endpoint".into(), serde_json::json!(selector));
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime = runtime.clone();
        sink.configure_stage(&graph_stage(&graph), None);
        // Two distinct abstention shapes. "missing-profile" is an
        // UNRESOLVABLE consumer selection: resolve_profile fails and the
        // authoritative resolver error still fires at the consumer's own
        // dispatch. "rankings" RESOLVES to a builtin whose declarations
        // carry no enrollment, logical text or wire splicing — the same default
        // shape an unknown plugin would carry — so consumption cannot be
        // established either. In both shapes the guard abstains;
        // abstention is not proof of no consumption, so this asserts
        // only that no refusal is issued and the producer still reaches
        // its own dispatch checks.
        assert!(sink.consumed_output_refusals.borrow().is_empty());
        let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
        assert!(
            error.contains("not published at readiness"),
            "the guard must abstain for consumer selector {selector}: {error}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn abstain_on_endpoint_runtime_without_prepared_table() {
    // An injected runtime without a prepared endpoint table (the declared
    // test double's default `selected_endpoint_facts` is None) cannot
    // establish any consumption fact: no verdict forms and the producer
    // reaches its own dispatch checks. This is the fail-open shape an
    // endpoint whose declarations are entirely unknown takes through the
    // same default.
    let graph = guard_chain_graph(true);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = Rc::new(UnusedGraphEndpointRuntime);
    sink.configure_stage(&graph_stage(&graph), None);
    assert!(sink.consumed_output_refusals.borrow().is_empty());
    let error = guard_dispatch_error(&sink, &graph, "producer", Phase::Profiling).await;
    assert!(
        error.contains("not published at readiness"),
        "an endpoint runtime without prepared facts must abstain: {error}"
    );
}

#[test]
fn consumed_nontext_refusal_diagnostic_bounds_identifiers() {
    // Only the rendered field is bounded: the quoted form is fully
    // materialized before the cut. Long identifiers are cut at a UTF-8
    // char boundary with a recognizable head, control characters are
    // escaped by the Debug quoting, and short identifiers render
    // exactly as before.
    let long = "x".repeat(4096);
    let rendered = bounded_diagnostic_name(&long);
    assert!(rendered.starts_with("\"xxxx"));
    assert!(rendered.ends_with("…[truncated]"));
    assert_eq!(
        rendered.chars().count(),
        128 + "…[truncated]".chars().count()
    );

    // Multibyte characters are never split: a 200-char two-byte
    // identifier (é is two UTF-8 bytes) cut at the 128-char quoted
    // bound keeps its quoted head intact and stays valid UTF-8
    // (String invariant throughout).
    let multibyte = "é".repeat(200);
    let rendered = bounded_diagnostic_name(&multibyte);
    assert!(rendered.starts_with("\"éééé"));
    assert!(rendered.ends_with("…[truncated]"));
    assert_eq!(
        rendered.chars().count(),
        128 + "…[truncated]".chars().count()
    );

    // Control characters, quotes, and backslashes are Debug-escaped;
    // the rendered field stays single-line.
    let rendered = bounded_diagnostic_name("a\nb\"c\\d");
    assert_eq!(rendered, "\"a\\nb\\\"c\\\\d\"");
    assert!(!rendered.contains('\n'));

    // An escape sequence AT the cutoff: with a 126-char prefix the
    // two-char `\n` escape straddles the 128-char quoted bound, so the
    // head ends with the escape's backslash — a plain ASCII char, never
    // a literal control character.
    let prefix = "q".repeat(126);
    let rendered = bounded_diagnostic_name(&format!("{prefix}\n"));
    assert_eq!(rendered, format!("\"{prefix}\\…[truncated]"));
    assert!(!rendered.chars().any(|c| c.is_control()));
    // One char earlier the whole escape fits inside the cut.
    let prefix = "q".repeat(125);
    let rendered = bounded_diagnostic_name(&format!("{prefix}\n"));
    assert_eq!(rendered, format!("\"{prefix}\\n…[truncated]"));

    // Exactly at the quoted bound nothing is cut (126 + two quotes).
    let exact = "y".repeat(126);
    assert_eq!(bounded_diagnostic_name(&exact), format!("\"{exact}\""));

    // Short identifiers render exactly as before.
    assert_eq!(bounded_diagnostic_name("plain_name"), "\"plain_name\"");
}

#[tokio::test(flavor = "current_thread")]
async fn consumed_nontext_output_refuses_on_the_static_trace_install_path() {
    // The native static path never calls configure_stage: verdicts must
    // form during the trace's inline sink preparation, or the consumed
    // producer dispatches. This drives the
    // production execute_trace install sequence itself, on a validated
    // lowered-shape graph — not a by-hand configure_stage.
    tokio::task::LocalSet::new()
        .run_until(async {
            let (graph, store) = guard_chain_valid_graph();
            assert!(
                aiperf_core::model::graph::validate::validate(&graph).is_empty(),
                "the fixture must be a genuinely valid graph"
            );
            let mut worker = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
            worker.endpoint_runtime = guard_runtime(&[("default", "chat_embeddings")]);
            worker.materializer = Rc::new(SegmentItemsMaterializer::new(store.clone()));
            worker.segments = store;
            let error = worker
                .execute_test_trace(GraphTraceProgram::static_graph(graph_stage(&graph)), None)
                .await
                .expect_err("the consumed producer must refuse the trace");
            let message = error.to_string();
            assert!(
                message.contains("no text or token output"),
                "static-path refusal must reach the trace failure: {message}"
            );
            assert!(
                message.contains("\"producer\"")
                    && message.contains("\"reply\"")
                    && message.contains("chat_embeddings"),
                "the refusal names node, channel, and endpoint: {message}"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn consumed_nontext_verdicts_stay_static_only_no_warmup_leak() {
    // A non-static program (trace-local warmup present) must NOT form
    // verdicts at sink preparation: profiling-graph consumption facts
    // would otherwise be applied to a warmup dispatch. The driver open
    // succeeds and the admission gate parks execution, so the install
    // path runs exactly as in production while nothing dispatches.
    tokio::task::LocalSet::new()
        .run_until(async {
            let (graph, store) = guard_chain_valid_graph();
            let mut worker = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));
            worker.endpoint_runtime = guard_runtime(&[("default", "chat_embeddings")]);
            worker.materializer = Rc::new(SegmentItemsMaterializer::new(store.clone()));
            worker.segments = store;
            worker.node_policy = Some(Rc::new(PendingInventoryAdmission));
            let mut program = GraphTraceProgram::static_graph(graph_stage(&graph));
            program.warmup = Some(graph_stage(&graph));
            let mut future = Box::pin(worker.execute_test_trace(program, None));
            assert!(futures::poll!(future.as_mut()).is_pending());
            let sink = worker
                .active
                .borrow()
                .values()
                .find_map(|entry| match entry {
                    ActiveGraphTrace::Graph { sink, .. } => Some(sink.clone()),
                    _ => None,
                })
                .expect("production admission registered a sink");
            assert!(
                sink.consumed_output_refusals.borrow().is_empty(),
                "a non-static trace must abstain: no verdicts form at sink preparation"
            );
            drop(future);
            tokio::task::yield_now().await;
            assert!(worker.active.borrow().is_empty());
        })
        .await;
}

#[tokio::test]
async fn channel_runner_events_are_unbounded_and_fifo() {
    let (sender, mut receiver) = mpsc::unbounded_channel();
    let sink = ChannelRunnerGraphExecutionEventSink::new(sender);
    for trace_id in ["first", "second", "third"] {
        sink.emit(GraphExecutionEvent::TraceComplete {
            trace_id: trace_id.into(),
            node_count: 0,
            requires_node_records: false,
            result: Ok(TraceCompletion::Exhausted),
        })
        .expect("an unbounded sink never rejects a worker's terminal fact");
    }
    for trace_id in ["first", "second", "third"] {
        assert!(
            matches!(receiver.recv().await, Some(GraphExecutionEvent::TraceComplete { trace_id: got, .. }) if got == trace_id)
        );
    }
}

/// A trace id is the observed placement's evidence key until its reports are
/// finished, so a continuation cannot reuse its primer's trace id while the
/// primer's evidence is pending; it carries the primer's identity through
/// `GraphTraceProgram::request_identity` instead.
#[tokio::test(flavor = "current_thread")]
async fn observed_placement_rejects_a_trace_id_with_pending_evidence() {
    let (sender, _receiver) = mpsc::unbounded_channel();
    let events: Arc<dyn GraphExecutionEventSink> =
        Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
    let placement =
        ObservedRunnerGraphPlacement::new(Rc::new(CompletingTracePlacement), events, false, None);
    // Execute without finishing reports, as the pressure lane does: its
    // trace reports are only finished when the phase drains.
    let (first, second) = tokio::task::LocalSet::new()
        .run_until(async {
            let first =
                TracePlacement::execute_trace(&placement, empty_recorded_program("primer"), None)
                    .await;
            let second =
                TracePlacement::execute_trace(&placement, empty_recorded_program("primer"), None)
                    .await;
            (first, second)
        })
        .await;
    assert!(first.is_ok(), "{first:?}");
    assert!(
        matches!(&second, Err(TraceError::Other(message)) if message.contains("still has pending evidence")),
        "{second:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn observed_placement_emits_the_completion_returned_by_its_delegate() {
    let (sender, mut receiver) = mpsc::unbounded_channel();
    let events: Arc<dyn GraphExecutionEventSink> =
        Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender));
    let placement =
        ObservedRunnerGraphPlacement::new(Rc::new(CompletingTracePlacement), events, false, None);

    let completion = tokio::task::LocalSet::new()
        .run_until(placement.execute_test_trace(empty_recorded_program("completed-by-node"), None))
        .await
        .unwrap();

    assert_eq!(completion, TraceCompletion::completed_by_node());
    assert!(matches!(
        receiver.recv().await,
        Some(GraphExecutionEvent::TraceFinished {
            result: Ok(TraceCompletion::CompletedByNode { evidence: None }),
            ..
        })
    ));
    assert!(matches!(
        receiver.recv().await,
        Some(GraphExecutionEvent::TraceComplete {
            result: Ok(TraceCompletion::CompletedByNode { evidence: None }),
            ..
        })
    ));
}

#[test]
fn staged_terminal_outputs_freeze_only_selected_static_channels() {
    let channels = BTreeMap::from([
        (
            "output".into(),
            ChanVal::Val(serde_json::json!({"answer": 7})),
        ),
        (
            "undeclared".into(),
            ChanVal::Val(serde_json::json!("ignored")),
        ),
    ]);
    let base = LayeredSegmentStore::default();

    let frozen = freeze_terminal_outputs(&channels, &["output".into()], &base)
        .expect("selected static output freezes");
    assert_eq!(frozen.handles.len(), 1);
    let handle = frozen.handles["output"];
    let store = frozen.store.expect("concrete output owns a frozen catalog");
    assert!(matches!(
        store.required_node(handle).unwrap().metadata,
        ContentMetadata::Raw
    ));
    assert_eq!(
        store.bytes(store.view(handle).unwrap()).unwrap(),
        br#"{"answer":7}"#
    );
}

#[test]
fn staged_terminal_outputs_extend_the_prior_dynamic_catalog() {
    let base = LayeredSegmentStore::default();
    let first = freeze_terminal_outputs(
        &BTreeMap::from([("output".into(), ChanVal::Val(serde_json::json!(1)))]),
        &["output".into()],
        &base,
    )
    .expect("first dynamic stage freezes its selected output");
    let first_handle = first.handles["output"];
    let first_store = first.store.expect("first stage has a catalog");

    let second = freeze_terminal_outputs(
        &BTreeMap::from([("output".into(), ChanVal::Val(serde_json::json!(2)))]),
        &["output".into()],
        first_store.as_ref(),
    )
    .expect("later dynamic stage extends the catalog");
    let second_handle = second.handles["output"];
    let second_store = second.store.expect("second stage has an extended catalog");
    assert!(matches!(
        second_store.required_node(first_handle).unwrap().metadata,
        ContentMetadata::Raw
    ));
    assert!(matches!(
        second_store.required_node(second_handle).unwrap().metadata,
        ContentMetadata::Raw
    ));
    assert_eq!(
        second_store
            .bytes(second_store.view(first_handle).unwrap())
            .unwrap(),
        b"1"
    );
    assert_eq!(
        second_store
            .bytes(second_store.view(second_handle).unwrap())
            .unwrap(),
        b"2"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_non_static_trace_runs_registered_driver_before_node_dispatch() {
    let created = Arc::new(AtomicUsize::new(0));
    let ran = Arc::new(AtomicUsize::new(0));
    let factory = RecordingTraceDriverFactory {
        created: created.clone(),
        ran: ran.clone(),
    };
    let program = empty_recorded_program("trace-1");
    let backend = empty_graph_worker(Arc::new(factory));
    backend
        .execute_test_trace(program, None)
        .await
        .expect("registered driver runs before empty graph dispatch");

    assert_eq!(created.load(Ordering::SeqCst), 1);
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn staged_driver_executes_through_the_existing_graph_backend_before_completion() {
    let observations = Arc::new(Mutex::new(Vec::new()));
    let dispatches = Arc::new(Mutex::new(Vec::new()));
    let backend = empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: observations.clone(),
        dispatches: dispatches.clone(),
        blocks_open: false,
        blocks_stage: false,
        feedback_stage: false,
        executes_after_completion: false,
    }));
    let mut program = empty_recorded_program("staged-trace");
    program.driver.kind = "staged_test".into();

    tokio::task::LocalSet::new()
        .run_until(async {
            backend
                .execute_test_trace(program, None)
                .await
                .expect("bounded staged driver completes through the existing graph executor");
        })
        .await;

    assert_eq!(
        observations.lock().unwrap().as_slice(),
        ["staged-trace::stage-0"]
    );
    assert_eq!(dispatches.lock().unwrap().as_slice(), ["inspect"]);
}

#[tokio::test(flavor = "current_thread")]
async fn staged_driver_cannot_execute_another_stage_after_node_completion() {
    let dispatches = Arc::new(Mutex::new(Vec::new()));
    let backend = empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: Arc::new(Mutex::new(Vec::new())),
        dispatches: dispatches.clone(),
        blocks_open: false,
        blocks_stage: false,
        feedback_stage: false,
        executes_after_completion: true,
    }));
    let mut program = empty_recorded_program("staged-node-completion");
    program.driver.kind = "completion_then_execute_staged_test".into();

    let error = tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await })
        .await
        .expect_err("a staged driver cannot execute after node completion");

    assert!(
        error
            .to_string()
            .contains("staged graph driver emitted an execution stage after trace completion"),
        "unexpected error: {error}"
    );
    assert_eq!(dispatches.lock().unwrap().as_slice(), ["complete"]);
}

#[tokio::test(flavor = "current_thread")]
async fn staged_driver_cancellation_aborts_pending_stage_selection() {
    let backend = Rc::new(empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: Arc::new(Mutex::new(Vec::new())),
        dispatches: Arc::new(Mutex::new(Vec::new())),
        blocks_open: false,
        blocks_stage: true,
        feedback_stage: false,
        executes_after_completion: false,
    })));
    let task_backend = backend.clone();
    tokio::task::LocalSet::new()
        .run_until(async move {
            let task = tokio::task::spawn_local(async move {
                let mut program = empty_recorded_program("staged-cancel");
                program.driver.kind = "staged_test".into();
                task_backend.execute_test_trace(program, None).await
            });
            tokio::task::yield_now().await;
            backend
                .cancel_inflight()
                .expect("cancels pending stage selection");
            assert!(matches!(task.await.unwrap(), Err(TraceError::Cancelled(_))));
            assert!(
                backend.active.borrow().is_empty(),
                "cancelled staged selection must release its lifecycle abort handle"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn staged_driver_failures_do_not_retain_lifecycle_handles() {
    let backend = empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: Arc::new(Mutex::new(Vec::new())),
        dispatches: Arc::new(Mutex::new(Vec::new())),
        blocks_open: false,
        blocks_stage: false,
        feedback_stage: true,
        executes_after_completion: false,
    }));

    tokio::task::LocalSet::new()
        .run_until(async {
            for trace_id in ["staged-failure-one", "staged-failure-two"] {
                let mut program = empty_recorded_program(trace_id);
                program.driver.kind = "staged_test".into();
                assert!(backend.execute_test_trace(program, None).await.is_err());
                assert!(
                    backend.active.borrow().is_empty(),
                    "failed staged trace {trace_id:?} must release its lifecycle abort handle"
                );
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn staged_terminal_outputs_propagate_static_and_dynamic_catalogs() {
    let observations = Arc::new(Mutex::new(Vec::new()));
    let mut backend = empty_graph_worker(Arc::new(TerminalOutputStagedTraceDriverFactory {
        observations: observations.clone(),
    }));
    let supplements = Arc::new(CapturingTerminalSupplements::default());
    backend.events = supplements.clone();
    let mut program = empty_recorded_program("terminal-output-staged");
    program.driver.kind = "terminal_output_staged".into();

    tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await })
        .await
        .expect("executor completes both terminal-output stages");
    let supplement = supplements
        .0
        .lock()
        .unwrap()
        .pop()
        .expect("execute_trace emits the staged terminal supplement");
    let observations = observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    let static_handle = observations[0].output_handles["tool-output"];
    let dynamic_handle = observations[1].output_handles["tool-output"];
    assert_ne!(static_handle, dynamic_handle);
    let static_wire = serde_json::to_vec(&observations[0].channels["tool-output"])
        .expect("static completed channel serializes");
    let dynamic_wire = serde_json::to_vec(&observations[1].channels["tool-output"])
        .expect("dynamic completed channel serializes");

    assert_eq!(
        supplement.terminal_outputs,
        BTreeMap::from([("tool-output".into(), dynamic_handle)])
    );
    assert!(matches!(
        supplement.terminal_output(static_handle).unwrap().metadata,
        ContentMetadata::Raw
    ));
    assert!(matches!(
        supplement.terminal_output(dynamic_handle).unwrap().metadata,
        ContentMetadata::Raw
    ));
    assert_eq!(
        supplement.terminal_output_bytes(static_handle).unwrap(),
        static_wire
    );
    assert_eq!(
        supplement.terminal_output_bytes(dynamic_handle).unwrap(),
        dynamic_wire
    );
    assert!(backend.active.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn aborting_suspended_driver_open_releases_its_lifecycle_entry() {
    let backend = Rc::new(empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: Arc::new(Mutex::new(Vec::new())),
        dispatches: Arc::new(Mutex::new(Vec::new())),
        blocks_open: true,
        blocks_stage: false,
        feedback_stage: false,
        executes_after_completion: false,
    })));
    let task_backend = backend.clone();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let task = tokio::task::spawn_local(async move {
                let mut program = empty_recorded_program("suspended-open");
                program.driver.kind = "staged_test".into();
                task_backend.execute_test_trace(program, None).await
            });
            tokio::task::yield_now().await;
            task.abort();
            assert!(
                task.await
                    .expect_err("suspended open task was aborted")
                    .is_cancelled()
            );
            assert!(
                backend.active.borrow().is_empty(),
                "aborting a suspended driver open must drop its lifecycle handle"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelling_a_permanently_pending_driver_open_drops_its_lifecycle() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let backend = Rc::new(empty_graph_worker(Arc::new(PendingOpenDriverFactory {
        dropped: dropped.clone(),
    })));
    let task_backend = backend.clone();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let task = tokio::task::spawn_local(async move {
                let mut program = empty_recorded_program("permanently-pending-open");
                program.driver.kind = "pending_open".into();
                task_backend.execute_test_trace(program, None).await
            });
            tokio::task::yield_now().await;
            backend
                .cancel_inflight()
                .expect("cancels the registered pending driver open");
            assert!(matches!(task.await.unwrap(), Err(TraceError::Cancelled(_))));
            for _ in 0..8 {
                if dropped.load(Ordering::SeqCst) == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(
                dropped.load(Ordering::SeqCst),
                1,
                "cancellation cannot leave a permanently pending driver owned by a detached task"
            );
            assert!(
                backend.active.borrow().is_empty(),
                "a cancelled pending open has no retained lifecycle entry"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn aborting_pending_driver_open_rolls_back_delayed_dispatcher_cleanup() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let backend = Rc::new(empty_graph_worker(Arc::new(
        DelayedDispatcherOpenTraceDriverFactory {
            events: events.clone(),
            started: started.clone(),
            release: release.clone(),
        },
    )));
    let task_backend = backend.clone();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let started_wait = started.notified();
            let task = tokio::task::spawn_local(async move {
                let mut program = empty_recorded_program("delayed-dispatcher-open");
                program.driver.kind = "delayed_dispatcher_open".into();
                task_backend.execute_test_trace(program, None).await
            });
            started_wait.await;
            backend
                .cancel_inflight()
                .expect("cancels the registered delayed driver open");
            assert!(matches!(task.await.unwrap(), Err(TraceError::Cancelled(_))));
            assert!(
                backend.active.borrow().is_empty(),
                "the aborted trace releases its active lifecycle entry"
            );

            for _ in 0..8 {
                if events
                    .lock()
                    .expect("dispatcher events are available")
                    .iter()
                    .any(|event| event == "dispatcher:close")
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(
                events
                    .lock()
                    .expect("dispatcher events are available")
                    .as_slice(),
                ["dispatcher:open", "dispatcher:close"],
                "cancellation rolls back the partially opened dispatcher exactly once"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn staged_driver_feedback_rewrite_is_rejected_before_tool_dispatch() {
    let dispatches = Arc::new(Mutex::new(Vec::new()));
    let backend = empty_graph_worker(Arc::new(StagedTraceDriverFactory {
        observations: Arc::new(Mutex::new(Vec::new())),
        dispatches: dispatches.clone(),
        blocks_open: false,
        blocks_stage: false,
        feedback_stage: true,
        executes_after_completion: false,
    }));
    let mut program = empty_recorded_program("staged-feedback");
    program.driver.kind = "staged_test".into();
    let error = tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await.unwrap_err() })
        .await;
    assert_eq!(error.kind(), "other");
    assert!(dispatches.lock().unwrap().is_empty());
}

#[test]
fn warmup_terminal_does_not_shift_first_profiling_record_index() {
    let sink = empty_engine_graph_sink();
    assert_eq!(sink.reports.reserve_ordinal(false).unwrap(), 0);
    assert_eq!(sink.reports.reserve_ordinal(true).unwrap(), 0);
    assert_eq!(sink.reports.reserve_ordinal(true).unwrap(), 1);
    // Counts may complete out of order; reserved profiling indices must not
    // depend on which report happens to drain first.
    sink.did_drain_terminal_record(true);
    sink.did_drain_terminal_record(false);
    sink.did_drain_terminal_record(true);
    assert_eq!(sink.profiling_records.get(), 2);
    assert_eq!(sink.terminal_records.get(), 3);
}

struct RecordedOutcomeDispatcher {
    calls: Arc<Mutex<Vec<(String, String)>>>,
    outcomes: RefCell<VecDeque<Result<tools::ToolDispatchResult, tools::ToolDispatchError>>>,
}

#[async_trait(?Send)]
impl tools::ToolDispatcher for RecordedOutcomeDispatcher {
    async fn open_trace(
        &self,
        _context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }

    async fn dispatch(
        &self,
        request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        self.calls
            .lock()
            .expect("recorded calls are available")
            .push((request.call_id, request.command));
        self.outcomes
            .borrow_mut()
            .pop_front()
            .expect("one authored outcome per expected dispatch")
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }
}

fn profiling_dispatch_context() -> GraphDispatchContext {
    GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new("recorded-tool-observation"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn tool_node_execution_records_each_dispatch_metric() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let sink = empty_engine_graph_sink();
    *sink.tool_dispatcher.borrow_mut() = Some(Rc::new(RecordedOutcomeDispatcher {
        calls: calls.clone(),
        outcomes: RefCell::new(VecDeque::from([
            Ok(tools::ToolDispatchResult::completed(
                "call-first",
                0,
                Bytes::from_static(b"first"),
            )),
            Ok(tools::ToolDispatchResult::completed(
                "call-second",
                0,
                Bytes::from_static(b"second"),
            )),
        ])),
    }));
    let node = aiperf_core::model::graph::model::ToolNode {
        output: "observation".into(),
        commands: vec!["first".into(), "second".into()],
        tool_call_ids: vec!["call-first".into(), "call-second".into()],
        dispositions: Vec::new(),
        execution_semantics: Default::default(),
        timeout_ns: None,
    };

    let reply = sink
        .dispatch_tool_node("tool_1", &node, &profiling_dispatch_context())
        .await
        .expect("tool execution produces a graph reply");
    assert_eq!(reply.status, GraphReplyStatus::Completed);
    assert_eq!(
        calls.lock().expect("recorded calls").as_slice(),
        &[
            ("call-first".to_string(), "first".to_string()),
            ("call-second".to_string(), "second".to_string()),
        ]
    );
    assert_eq!(sink.replay_tools.borrow().len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn recorded_dispatch_infrastructure_errors_fail_closed() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let sink = empty_engine_graph_sink();
    *sink.tool_dispatcher.borrow_mut() = Some(Rc::new(RecordedOutcomeDispatcher {
        calls,
        outcomes: RefCell::new(VecDeque::from([Err(tools::ToolDispatchError::new(
            "sandbox unavailable",
        ))])),
    }));
    let node = aiperf_core::model::graph::model::ToolNode {
        output: "observation".into(),
        commands: vec!["first".into()],
        tool_call_ids: vec!["call-error".into()],
        dispositions: Vec::new(),
        execution_semantics: Default::default(),
        timeout_ns: None,
    };

    let error = sink
        .dispatch_tool_node("tool_1", &node, &profiling_dispatch_context())
        .await
        .expect_err("dispatcher infrastructure errors must fail the trace closed");

    assert!(error.to_string().contains("sandbox unavailable"));
    assert!(sink.replay_tools.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_tool_node_keeps_the_measurements_of_its_completed_commands() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let sink = empty_engine_graph_sink();
    *sink.tool_dispatcher.borrow_mut() = Some(Rc::new(RecordedOutcomeDispatcher {
        calls,
        outcomes: RefCell::new(VecDeque::from([
            Ok(tools::ToolDispatchResult::completed(
                "call-first",
                0,
                Bytes::from_static(b"first"),
            )),
            Err(tools::ToolDispatchError::new("sandbox exec failed")),
        ])),
    }));
    let node = aiperf_core::model::graph::model::ToolNode {
        output: "observation".into(),
        commands: vec!["first".into(), "second".into(), "third".into()],
        tool_call_ids: vec![
            "call-first".into(),
            "call-second".into(),
            "call-third".into(),
        ],
        dispositions: Vec::new(),
        execution_semantics: Default::default(),
        timeout_ns: None,
    };

    let error = sink
        .dispatch_tool_node("tool_1", &node, &profiling_dispatch_context())
        .await
        .expect_err("the failing command fails the node attempt-locally");

    assert!(error.to_string().contains("sandbox exec failed"));
    // The command that completed before the failure keeps its measured
    // evidence row; the failed command itself produced no measurement.
    let rows = sink.replay_tools.borrow();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].call_index, 0);
    assert_eq!(
        rows[0].disposition,
        aiperf_core::model::graph::model::ToolDisposition::Execute
    );
    assert!(!rows[0].is_synthetic_observation);
}

#[tokio::test(flavor = "current_thread")]
async fn recorded_trace_dispatches_the_source_tool_call_id() {
    let dispatched = Arc::new(Mutex::new(Vec::new()));
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            Arc::new(CallIdRecordingToolDispatcherFactory(dispatched.clone())),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let backend = empty_graph_worker(Arc::new(trace_driver));
    let mut program = empty_recorded_program("source-tool-call-id");
    program.profiling = tool_only_plan("source-tool-call-id", &["pwd"]);
    let ExecutableGraphNode::Tool(tool) = Arc::make_mut(&mut program.profiling.graph.nodes)
        .get_mut("tool")
        .expect("tool node exists")
    else {
        panic!("fixture tool node must remain a tool node");
    };
    tool.tool_call_ids = vec!["call_recorded_pwd".into()];

    tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await.unwrap() })
        .await;

    assert_eq!(
        dispatched.lock().unwrap().as_slice(),
        [("call_recorded_pwd".to_string(), "pwd".to_string())],
    );
}

#[tokio::test(flavor = "current_thread")]
async fn recorded_trace_writes_a_decodable_playback_bundle() {
    let dispatched = Arc::new(Mutex::new(Vec::new()));
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            Arc::new(CallIdRecordingToolDispatcherFactory(dispatched.clone())),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let mut backend = empty_graph_worker(Arc::new(trace_driver));
    let output = tempfile::tempdir().expect("temporary playback output directory");
    backend.playback_output = Some(output.path().to_path_buf());
    let mut program = empty_recorded_program("playback-tool-trace");
    program.profiling = tool_only_plan("playback-tool-trace", &["pwd"]);
    let ExecutableGraphNode::Tool(tool) = Arc::make_mut(&mut program.profiling.graph.nodes)
        .get_mut("tool")
        .expect("tool node exists")
    else {
        panic!("fixture tool node must remain a tool node");
    };
    tool.tool_call_ids = vec!["call_playback_pwd".into()];

    tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await.unwrap() })
        .await;

    assert_eq!(dispatched.lock().unwrap().len(), 1);

    let mut bundle_dirs: Vec<_> = std::fs::read_dir(output.path())
        .expect("read playback output directory")
        .map(|entry| entry.expect("readable directory entry").path())
        .collect();
    assert_eq!(
        bundle_dirs.len(),
        1,
        "exactly one attempt directory for one completed trace"
    );
    let bundle_dir = bundle_dirs.pop().expect("one bundle directory");
    let bundle = aiperf_results::playback::decode::read_bundle(&bundle_dir)
        .expect("decode the written bundle");

    assert_eq!(bundle.manifest.source_kind, "recorded_agent_replay");
    assert_eq!(bundle.manifest.result_state, "completed");
    assert_eq!(bundle.manifest.event_count, bundle.events.len() as u64);
    let kinds: Vec<_> = bundle
        .events
        .iter()
        .map(|event| event.detail.kind())
        .collect();
    assert_eq!(
        kinds,
        [
            aiperf_results::playback::bundle::EventKind::ExecutionStarted,
            aiperf_results::playback::bundle::EventKind::ToolTerminal,
            aiperf_results::playback::bundle::EventKind::ExecutionTerminal,
        ]
    );
    for (index, event) in bundle.events.iter().enumerate() {
        assert_eq!(event.sequence, index as u64);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn graph_worker_keeps_recorded_session_across_trace_warmup_and_profile() {
    // This catches a driver prepass that closes its session before the
    // placement can execute either graph portion.
    let order = Arc::new(Mutex::new(Vec::new()));
    let backend = empty_graph_worker(Arc::new(OrderedTraceDriverFactory(order.clone())));
    let mut program = empty_recorded_program("trace-session-order");
    program.warmup = Some(program.profiling.clone());
    backend.execute_test_trace(program, None).await.unwrap();
    assert_eq!(order.lock().unwrap().as_slice(), ["open", "close"]);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_worker_keeps_recorded_dispatcher_open_for_warmup_profile_and_tool_order() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            Arc::new(OrderedToolDispatcherFactory(order.clone())),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let backend = empty_graph_worker(Arc::new(trace_driver));
    let mut program = empty_recorded_program("trace-tool-order");
    program.warmup = Some(tool_only_plan(
        "trace-tool-order-warmup",
        &["warmup-1", "warmup-2"],
    ));
    program.profiling = tool_only_plan("trace-tool-order", &["profile-1", "profile-2"]);

    tokio::task::LocalSet::new()
        .run_until(async { backend.execute_test_trace(program, None).await.unwrap() })
        .await;

    assert_eq!(
        order.lock().unwrap().as_slice(),
        [
            "open",
            "warmup-1",
            "warmup-2",
            "profile-1",
            "profile-2",
            "close",
        ],
    );
}

/// A tool dispatcher that sleeps a per-command duration on the
/// trace-provided clock before completing, so a recorded replay trace
/// draws measurable virtual time in a chosen plan phase.
struct SleepingToolDispatcherFactory;

impl tools::ToolDispatcherFactory for SleepingToolDispatcherFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
        Ok(Rc::new(SleepingToolDispatcher {
            clock: RefCell::new(None),
        }))
    }
}

struct SleepingToolDispatcher {
    clock: RefCell<Option<Rc<dyn Clock>>>,
}

#[async_trait(?Send)]
impl tools::ToolDispatcher for SleepingToolDispatcher {
    async fn open_trace(
        &self,
        context: tools::TraceOpenContext<'_>,
    ) -> Result<(), tools::ToolDispatchError> {
        *self.clock.borrow_mut() = Some(context.clock.clone());
        Ok(())
    }

    async fn dispatch(
        &self,
        request: tools::ToolDispatchRequest,
        _context: &tools::ToolDispatchContext,
    ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
        let duration_ns = match request.command.as_str() {
            "warmup" => 10_000_000_000,
            "profile" => 5_000_000_000,
            _ => 0,
        };
        let clock = self
            .clock
            .borrow()
            .clone()
            .ok_or_else(|| tools::ToolDispatchError::new("dispatcher clock unset"))?;
        clock.sleep(duration_ns).await;
        Ok(tools::ToolDispatchResult::completed(
            request.call_id,
            0,
            Bytes::new(),
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), tools::ToolDispatchError> {
        Ok(())
    }
}

#[test]
fn recorded_replay_wall_clock_excludes_warmup_time() {
    // The agent-run measurement boundary: the clock starts only after the
    // warmup plan completes, so warmup latency never inflates
    // wall(trial). The dispatcher sleeps 10s during the warmup plan and
    // 5s during profiling; the supplement must measure the 5s window.
    let sim = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            Arc::new(SleepingToolDispatcherFactory),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let mut backend = empty_graph_worker_with_clock(Arc::new(trace_driver), clock);
    let supplements = Arc::new(CapturingTerminalSupplements::default());
    backend.events = supplements.clone();
    let mut program = empty_recorded_program("trace-warmup-boundary");
    program.warmup = Some(tool_only_plan("trace-warmup-boundary-warmup", &["warmup"]));
    program.profiling = tool_only_plan("trace-warmup-boundary", &["profile"]);

    let outcome = sim.clone().drive(Box::pin(async move {
        backend
            .execute_test_trace(program, None)
            .await
            .expect("recorded replay with a warmup plan completes");
    }));
    assert!(!outcome.deadlocked, "recorded replay trace must drain");

    let supplement = supplements
        .0
        .lock()
        .unwrap()
        .pop()
        .expect("execute_trace emits the recorded terminal supplement");
    assert_eq!(
        supplement.trace_wall_ms, 5_000.0,
        "the measured window starts after warmup and ends at profiling completion"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn graph_worker_preserves_profile_error_when_recorded_cleanup_fails() {
    // This catches cleanup masking the useful profile failure; the tool node
    // has no dispatcher, so profiling fails before the driver's close error.
    let closes = Arc::new(AtomicUsize::new(0));
    let backend = empty_graph_worker(Arc::new(FailingCloseTraceDriverFactory(closes.clone())));
    let mut program = empty_recorded_program("trace-cleanup-precedence");
    Arc::make_mut(&mut program.profiling.graph.state).insert(
        "tool-output".into(),
        aiperf_core::model::graph::model::ChannelSpec {
            channel_type: aiperf_core::model::graph::model::ChannelType::Messages,
            reducer: aiperf_core::model::graph::model::ReducerName::AddMessages,
            unused_output: false,
        },
    );
    Arc::make_mut(&mut program.profiling.graph.nodes).insert(
        "tool".into(),
        ExecutableGraphNode::Tool(aiperf_core::model::graph::model::ToolNode {
            output: "tool-output".into(),
            commands: vec!["false".into()],
            tool_call_ids: Vec::new(),
            dispositions: Vec::new(),
            execution_semantics: Default::default(),
            timeout_ns: None,
        }),
    );
    program
        .profiling
        .graph
        .edges
        .push(aiperf_core::model::graph::model::StaticEdge {
            source: aiperf_core::model::graph::model::START_NODE_ID.into(),
            target: "tool".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    let (execution, reporting) = tokio::task::LocalSet::new()
        .run_until(async {
            let execution = backend.execute_trace(program, None).await;
            let reporting = backend
                .finish_trace_reports("trace-cleanup-precedence", execution.clone())
                .await;
            (execution, reporting)
        })
        .await;
    let primary = execution.expect_err("the original tool profile failure is retained");
    assert!(
        primary.to_string().contains("has no trace dispatcher"),
        "{primary}"
    );
    assert_eq!(reporting.execution, Err(primary));
    let cleanup = reporting
        .reporting
        .expect_err("cleanup remains an independent report failure");
    assert!(cleanup.to_string().contains("cleanup failure"), "{cleanup}");
    let retirement = reporting
        .retirement
        .expect_err("failed driver close cannot acknowledge retirement");
    assert!(
        retirement.to_string().contains("cleanup failure"),
        "{retirement}"
    );
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_cancellation_aborts_registered_recorded_driver_and_fences_lease() {
    let lifecycle = Arc::new(PlacementLifecycleCounts::default());
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(SuspendingOpenLifecycleFactoryFactory(lifecycle.clone())),
            Arc::new(tools::test_support::InMemoryToolDispatcherFactory),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let backend = Rc::new(empty_graph_worker(Arc::new(trace_driver)));
    let task_backend = backend.clone();
    tokio::task::LocalSet::new()
        .run_until(async move {
            let task = tokio::task::spawn_local(async move {
                task_backend
                    .execute_test_trace(empty_recorded_program("trace-cancel-placement"), None)
                    .await
            });
            tokio::task::yield_now().await;
            assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
            backend
                .cancel_inflight()
                .expect("cancellation aborts the registered lifecycle open");
            let error = task
                .await
                .expect("placement task completes after cancellation")
                .expect_err("suspended recorded lifecycle open is cancelled");
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
            assert!(
                backend.active.borrow().is_empty(),
                "cancelling lifecycle open must unregister the active trace"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_cancellation_awaits_async_close_before_returning_cancelled() {
    let lifecycle = Arc::new(PlacementLifecycleCounts::default());
    let release = Arc::new(tokio::sync::Notify::new());
    let removed = Arc::new(AtomicUsize::new(0));
    let runtime_removed = removed.clone();
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(SuspendingCloseLifecycleFactoryFactory {
                counts: lifecycle.clone(),
                release: release.clone(),
            }),
            Arc::new(tools::DockerToolDispatcherFactory::with_runtime_factory(
                1024,
                move |_, _| {
                    Rc::new(CleanupRecordingContainerRuntime {
                        removed: runtime_removed.clone(),
                    })
                },
            )),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let backend = Rc::new(empty_graph_worker(Arc::new(trace_driver)));
    let task_backend = backend.clone();
    tokio::task::LocalSet::new()
        .run_until(async move {
            let mut program = empty_recorded_program("trace-close-cancel");
            let environment = tools::ResolvedTraceEnvironment {
                kind: tools::EnvironmentRecipe::SweBench,
                backend: tools::ToolExecutionBackend::Docker,
                image: "recorded-agent-test:latest".into(),
                platform: None,
                workspace: tools::WorkspaceSpec::image_native(
                    "/testbed",
                    vec!["bash".into(), "-c".into()],
                    5_000_000_000,
                ),
                lifecycle: tools::ContainerLifecycleBounds::default(),
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: tools::RestoredNetwork::Disabled,
            };
            program.environment = Some(environment.to_spec().unwrap());
            let task = tokio::task::spawn_local(async move {
                task_backend.execute_test_trace(program, None).await
            });
            tokio::task::yield_now().await;
            backend
                .cancel_inflight()
                .expect("cancellation marks the trace terminal");
            tokio::task::yield_now().await;
            assert_eq!(lifecycle.close_started.load(Ordering::SeqCst), 1);
            assert_eq!(
                removed.load(Ordering::SeqCst),
                1,
                "stock Docker dispatcher removes its container before teardown waits"
            );
            assert!(
                !task.is_finished(),
                "post-open cancellation must await bounded driver teardown"
            );
            release.notify_one();
            let error = task
                .await
                .expect("placement task completes after teardown")
                .expect_err("cancellation remains the terminal result");
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.close_started.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_cancellation_bounds_never_resolving_lifecycle_close_with_execution_clock() {
    let lifecycle = Arc::new(PlacementLifecycleCounts::default());
    let release = Arc::new(tokio::sync::Notify::new());
    let removed = Arc::new(AtomicUsize::new(0));
    let runtime_removed = removed.clone();
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(SuspendingCloseLifecycleFactoryFactory {
                counts: lifecycle.clone(),
                release,
            }),
            Arc::new(tools::DockerToolDispatcherFactory::with_runtime_factory(
                1024,
                move |_, _| {
                    Rc::new(CleanupRecordingContainerRuntime {
                        removed: runtime_removed.clone(),
                    })
                },
            )),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let clock = Rc::new(SimClock::new());
    let backend = Rc::new(empty_graph_worker_with_clock(
        Arc::new(trace_driver),
        clock.clone(),
    ));
    let task_backend = backend.clone();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let mut program = empty_recorded_program("trace-close-timeout");
            let environment = tools::ResolvedTraceEnvironment {
                kind: tools::EnvironmentRecipe::SweBench,
                backend: tools::ToolExecutionBackend::Docker,
                image: "recorded-agent-test:latest".into(),
                platform: None,
                workspace: tools::WorkspaceSpec::image_native(
                    "/testbed",
                    vec!["bash".into(), "-c".into()],
                    5_000_000_000,
                ),
                lifecycle: tools::ContainerLifecycleBounds::default(),
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: tools::RestoredNetwork::Disabled,
            };
            program.environment = Some(environment.to_spec().unwrap());
            let task = tokio::task::spawn_local(async move {
                let execution = task_backend.execute_trace(program, None).await;
                let reporting = task_backend
                    .finish_trace_reports("trace-close-timeout", execution.clone())
                    .await;
                (execution, reporting)
            });
            for _ in 0..8 {
                if lifecycle.close_started.load(Ordering::SeqCst) == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(lifecycle.close_started.load(Ordering::SeqCst), 1);
            backend.cancel_inflight().unwrap();
            assert_eq!(removed.load(Ordering::SeqCst), 1);

            clock.advance_to(9_999_999_999);
            tokio::task::yield_now().await;
            assert!(!task.is_finished(), "driver close expired before its bound");
            clock.advance_to(10_000_000_000);
            for _ in 0..8 {
                if task.is_finished() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                task.is_finished(),
                "Clock deadline must bound a never-resolving driver close"
            );
            let (execution, reporting) = task.await.unwrap();
            assert!(
                execution.is_ok(),
                "late cancellation cannot rewrite completed execution: {execution:?}"
            );
            assert_eq!(reporting.execution, execution);
            let error = reporting
                .reporting
                .expect_err("close timeout is an independent fatal reporting failure");
            assert!(matches!(error, TraceError::Other(_)));
            assert!(error.to_string().contains("timed out"), "{error}");
            let retirement = reporting
                .retirement
                .expect_err("close timeout leaves retirement unacknowledged");
            assert!(retirement.to_string().contains("timed out"), "{retirement}");
            assert_eq!(removed.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_cancellation_fences_never_resolving_docker_remove_before_lifecycle_close() {
    let lifecycle = Arc::new(PlacementLifecycleCounts::default());
    let release = Arc::new(tokio::sync::Notify::new());
    release.notify_one();
    let remove_started = Arc::new(AtomicUsize::new(0));
    let fallback_removes = Arc::new(AtomicUsize::new(0));
    let runtime_remove_started = remove_started.clone();
    let runtime_fallback_removes = fallback_removes.clone();
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(SuspendingCloseLifecycleFactoryFactory {
                counts: lifecycle.clone(),
                release,
            }),
            Arc::new(tools::DockerToolDispatcherFactory::with_runtime_factory(
                1024,
                move |_, _| {
                    Rc::new(SuspendingCleanupContainerRuntime {
                        remove_started: runtime_remove_started.clone(),
                        fallback_removes: runtime_fallback_removes.clone(),
                    })
                },
            )),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let clock = Rc::new(SimClock::new());
    let backend = Rc::new(empty_graph_worker_with_clock(
        Arc::new(trace_driver),
        clock.clone(),
    ));
    let task_backend = backend.clone();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let mut program = empty_recorded_program("trace-remove-timeout");
            let environment = tools::ResolvedTraceEnvironment {
                kind: tools::EnvironmentRecipe::SweBench,
                backend: tools::ToolExecutionBackend::Docker,
                image: "recorded-agent-test:latest".into(),
                platform: None,
                workspace: tools::WorkspaceSpec::image_native(
                    "/testbed",
                    vec!["bash".into(), "-c".into()],
                    5_000_000_000,
                ),
                lifecycle: tools::ContainerLifecycleBounds::default(),
                user: None,
                environment: std::collections::BTreeMap::new(),
                resources: None,
                network: tools::RestoredNetwork::Disabled,
            };
            // The cleanup fence is derived from the recipe's configured stop
            // bound, so this test reads it instead of copying a constant.
            let fence_ns = environment.lifecycle.removal_fence_ns();
            program.environment = Some(environment.to_spec().unwrap());
            let task = tokio::task::spawn_local(async move {
                let execution = task_backend.execute_trace(program, None).await;
                let reporting = task_backend
                    .finish_trace_reports("trace-remove-timeout", execution.clone())
                    .await;
                (execution, reporting)
            });
            for _ in 0..8 {
                if remove_started.load(Ordering::SeqCst) == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(remove_started.load(Ordering::SeqCst), 1);
            backend.cancel_inflight().unwrap();

            clock.advance_to(fence_ns - 1);
            tokio::task::yield_now().await;
            assert!(
                !task.is_finished(),
                "Docker cleanup must retain its command and reap budget"
            );
            assert_eq!(fallback_removes.load(Ordering::SeqCst), 0);

            clock.advance_to(fence_ns);
            for _ in 0..8 {
                if task.is_finished() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(task.is_finished(), "Docker cleanup must be Clock-bounded");
            let (execution, reporting) = task.await.unwrap();
            assert!(
                execution.is_ok(),
                "late cancellation cannot rewrite completed execution: {execution:?}"
            );
            assert_eq!(reporting.execution, execution);
            let error = reporting
                .reporting
                .expect_err("Docker cleanup timeout is independently fatal");
            assert!(matches!(error, TraceError::Other(_)));
            reporting
                .retirement
                .expect_err("Docker cleanup timeout leaves retirement unacknowledged");
            assert_eq!(remove_started.load(Ordering::SeqCst), 1);
            assert_eq!(fallback_removes.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.close_started.load(Ordering::SeqCst), 1);
            assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_pre_cancelled_trace_never_opens_or_waits_for_blocking_close() {
    // The close implementation deliberately never resolves. Before the
    // early cancellation guard this path synchronously opened the lease,
    // reached the post-open cancellation check, and waited here forever.
    let lifecycle = Arc::new(PlacementLifecycleCounts::default());
    let release = Arc::new(tokio::sync::Notify::new());
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(SuspendingCloseLifecycleFactoryFactory {
                counts: lifecycle.clone(),
                release,
            }),
            Arc::new(tools::test_support::InMemoryToolDispatcherFactory),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let backend = Rc::new(empty_graph_worker(Arc::new(trace_driver)));
    backend.cancel_inflight().unwrap();

    tokio::task::LocalSet::new()
        .run_until(async move {
            let mut execution = Box::pin(
                backend.execute_test_trace(empty_recorded_program("trace-pre-cancelled"), None),
            );
            let error = tokio::select! {
                result = &mut execution => result.expect_err("pre-cancelled trace is rejected"),
                _ = async {
                    for _ in 0..8 {
                        tokio::task::yield_now().await;
                    }
                } => panic!("pre-cancelled trace waited for lifecycle close"),
            };
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 0);
            assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 0);
            assert!(backend.active.borrow().is_empty());
        })
        .await;
}

fn audio_wav_fixture(samples: u32) -> Vec<u8> {
    // Real mono PCM: 8 kHz, signed 16-bit samples. Duration is established
    // by these actual samples, not an authored duration metadata field.
    let data_bytes = samples * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.resize(44 + data_bytes as usize, 0);
    wav
}

fn audio_message(data: &str) -> Value {
    serde_json::json!({"role": "user", "content": [
        {"type": "text", "text": "describe the audio"},
        {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
    ]})
}

fn audio_program_fixture(
    messages: &[Value],
    dynamic: bool,
) -> (GraphRecord, LlmNode, Arc<dyn SegmentStore>) {
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let mut store = LayeredSegmentBuilder::new();
    let mut items = Vec::new();
    for message in messages {
        let handle = store
            .intern_raw(Bytes::from(serde_json::to_vec(message).unwrap()))
            .unwrap();
        items.push(PromptItem::Seg(ByteView::new(&store, handle).unwrap()));
    }
    if dynamic {
        items.push(PromptItem::Splice(SpliceKey(0)));
    }
    let mut builder = ProgramBuilder::default();
    let mut node = empty_node();
    node.request =
        Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));
    let mut prefix = None;
    for item in items {
        prefix = Some(builder.node(prefix, &[item], 0, 0, &store).unwrap());
    }
    node.program = prefix.unwrap_or_default();
    let graph = GraphRecord {
        programs: builder.finish(),
        program_channels: Arc::new(vec!["messages".into()]),
        ..GraphRecord::default()
    };
    (graph, node, Arc::new(store.freeze().unwrap()))
}

#[test]
fn static_graph_audio_duration_measures_embedded_wav() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let encoded = STANDARD.encode(audio_wav_fixture(80));
    for data in [
        encoded.clone(),
        format!("wav,{encoded}"),
        format!("data:audio/wav;base64,{encoded}"),
    ] {
        let (graph, node, store) = audio_program_fixture(
            &[
                serde_json::json!({"role": "system", "content": "static prefix"}),
                audio_message(&data),
            ],
            false,
        );
        assert_eq!(
            node_measured_audio_duration(&graph, &node, store.as_ref()),
            Some(0.01)
        );
    }
}

#[test]
fn static_graph_audio_duration_preserves_unknown_and_dynamic_inputs() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let known = audio_message(&STANDARD.encode(audio_wav_fixture(80)));
    for data in [
        "https://example.invalid/audio.wav".to_owned(),
        "/missing/audio.wav".to_owned(),
        "invalid base64!".to_owned(),
        STANDARD.encode(b"#EXTM3U\nhttps://example.invalid/audio.mp3\n"),
        STANDARD.encode(audio_wav_fixture(0)),
    ] {
        let (graph, mut node, store) = audio_program_fixture(&[audio_message(&data)], false);
        // Authored metadata is not a measured source observation.
        node.metadata
            .insert("audio_duration_s".into(), serde_json::json!(99.0));
        assert_eq!(
            node_measured_audio_duration(&graph, &node, store.as_ref()),
            None
        );
    }
    let unknown_part = serde_json::json!({"role": "user", "content": [{
        "type": "video_url", "video_url": {"url": "https://example.invalid/video.mp4"}
    }]});
    for (messages, dynamic) in [
        (vec![known.clone()], true),
        (vec![known.clone(), unknown_part], false),
        (vec![known.clone(), known], false),
        (
            vec![serde_json::json!({"role": "user", "content": "text"})],
            false,
        ),
    ] {
        let (graph, node, store) = audio_program_fixture(&messages, dynamic);
        assert_eq!(
            node_measured_audio_duration(&graph, &node, store.as_ref()),
            None
        );
    }
}

#[test]
fn static_graph_audio_duration_is_bound_to_frozen_content() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let mut authored = audio_message(&STANDARD.encode(audio_wav_fixture(80)));
    let (graph, node, store) = audio_program_fixture(&[authored.clone()], false);
    authored["content"][1]["input_audio"]["data"] =
        Value::String(STANDARD.encode(audio_wav_fixture(160)));
    let (changed_graph, changed_node, changed_store) = audio_program_fixture(&[authored], false);
    assert_eq!(
        node_measured_audio_duration(&changed_graph, &changed_node, changed_store.as_ref()),
        Some(0.02)
    );
    let replayed = graph.clone();
    for _ in 0..3 {
        assert_eq!(
            node_measured_audio_duration(&replayed, &node, store.as_ref()),
            Some(0.01)
        );
    }
}

fn graph_endpoint_runtime(
    registry: EndpointRegistry,
    dialect: &str,
) -> Rc<dyn GraphEndpointRuntime> {
    graph_endpoint_runtime_with_separator(
        registry,
        dialect,
        aiperf_core::endpoints::SystemPromptListSeparator::default(),
    )
}

fn graph_endpoint_runtime_with_separator(
    registry: EndpointRegistry,
    dialect: &str,
    system_prompt_list_separator: aiperf_core::endpoints::SystemPromptListSeparator,
) -> Rc<dyn GraphEndpointRuntime> {
    PreparedRunnerGraphEndpointRuntimeFactory::new(
        registry,
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new(dialect).unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    system_prompt_list_separator,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap()
    .prepare_worker(Rc::new(SimClock::new()), 0, "m")
    .unwrap()
}

#[derive(Debug, Default)]
struct AudioCompilationCalls {
    compiled: AtomicUsize,
    fallback_formatted: AtomicUsize,
    defer: std::sync::atomic::AtomicBool,
}

#[derive(Debug)]
struct ObservedResponsesFactory(Arc<AudioCompilationCalls>);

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

fn observed_responses_runtime(calls: &Arc<AudioCompilationCalls>) -> Rc<dyn GraphEndpointRuntime> {
    let mut registry = EndpointRegistryBuilder::new();
    registry
        .register_factory(ObservedResponsesFactory(calls.clone()))
        .unwrap();
    graph_endpoint_runtime(registry.freeze(), "responses")
}

#[derive(Debug)]
struct ObservedTranscriptionFactory(Arc<AudioCompilationCalls>);

impl EndpointFactory for ObservedTranscriptionFactory {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        Endpoint::descriptor(&aiperf_core::endpoints::AudioTranscriptionEndpoint)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        Ok(Box::new(ObservedTranscription {
            inner: EndpointFactory::prepare(
                &StatelessEndpointFactory::new(
                    aiperf_core::endpoints::AudioTranscriptionEndpoint,
                    EndpointType::AudioTranscription,
                ),
                config,
            )?,
            calls: self.0.clone(),
        }))
    }
}

#[derive(Debug)]
struct ObservedTranscription {
    inner: Box<dyn PreparedEndpoint>,
    calls: Arc<AudioCompilationCalls>,
}

impl PreparedEndpoint for ObservedTranscription {
    // Same behavioral-invisibility audit as ObservedResponses: every method
    // where the inner StatelessPreparedEndpoint deviates from the trait
    // default is forwarded; compile_current_input_body additionally counts
    // cold compilations and can be made unavailable.
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.inner.descriptor()
    }
    fn config(&self) -> &EffectiveEndpointConfig {
        self.inner.config()
    }
    fn graph_input_consumption(&self) -> Option<GraphInputConsumption> {
        self.inner.graph_input_consumption()
    }
    fn compile_current_input_body(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<aiperf_core::endpoints::registry::PreparedCurrentInputBody>> {
        self.calls.compiled.fetch_add(1, Ordering::SeqCst);
        if self.calls.defer.load(Ordering::SeqCst) {
            return Err(
                aiperf_core::endpoints::models::EndpointError::InvalidRequest(
                    "optional cold compilation unavailable".into(),
                ),
            );
        }
        self.inner.compile_current_input_body(request)
    }
    fn format_payload(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<aiperf_core::segment_store::body_plan::BodyPlan> {
        self.calls.fallback_formatted.fetch_add(1, Ordering::SeqCst);
        self.inner.format_payload(request)
    }
    fn headers(&self) -> &aiperf_core::model::exchange::headers::HeaderList {
        self.inner.headers()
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
    fn extract_payload_inputs(
        &self,
        body: &Value,
    ) -> aiperf_core::endpoints::models::ExtractedPayload {
        self.inner.extract_payload_inputs(body)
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
}

fn observed_transcription_runtime(
    calls: &Arc<AudioCompilationCalls>,
) -> Rc<dyn GraphEndpointRuntime> {
    let mut registry = EndpointRegistryBuilder::new();
    registry
        .register_factory(ObservedTranscriptionFactory(calls.clone()))
        .unwrap();
    graph_endpoint_runtime(registry.freeze(), "audio_transcription")
}

fn graph_stage(graph: &GraphRecord) -> GraphTracePlan {
    GraphTracePlan {
        graph: graph.clone(),
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: "audio".into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    }
}

fn graph_dispatch_input(
    sink: &EngineGraphSink,
    graph: &GraphRecord,
    node: &LlmNode,
    phase: Phase,
    cap: Option<u32>,
) -> GraphEndpointRequest {
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    let materializer = SegmentItemsMaterializer::new(sink.segments.clone());
    let prompt = materializer.build(graph, node, BTreeMap::new()).unwrap();
    let request = sink.publish_request(
        "n",
        materializer.materialize(node, prompt).unwrap(),
        Some(&GraphDispatchContext {
            phase,
            trace_subphase: TraceSubphase::Profiling,
            trace_instance: TraceInstanceId::new(sink.trace_id.clone()),
        }),
    );
    request.prompt.validate_publication().unwrap();
    let prepared = sink
        .prepared_metadata(
            "n",
            node,
            &request.tools,
            &request.additional_body,
            &request.current_turn_messages,
        )
        .unwrap();
    // Match the real cold binding's resolved metadata, not a different
    // worker-factory default that correctly misses its model-scoped receipt.
    let model = request
        .model
        .or_else(|| metadata_string(node, "model").map(str::to_owned))
        .unwrap_or_else(|| sink.model.clone());
    let mut input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        model.clone(),
        Turn {
            model: Some(model),
            max_tokens: cap,
            ..Turn::default()
        },
        request.streaming,
        cap.map_or(sink.default_max_tokens, |cap| cap as usize),
        sink.trace_id.clone(),
        phase,
    )
    .with_program_prompt(Some(request.prompt))
    .with_current_turn_messages(request.current_turn_messages);
    input.selector = metadata_string(node, "endpoint").map(str::to_owned);
    input.raw_program = request.uses_raw_messages;
    input.metadata = Some(prepared);
    input.media_uuid_digest = sink.media_uuid_digest().map(str::to_owned);
    input
}

fn current_media_fixture(
    history: &[Value],
    current: &[Value],
    dynamic: bool,
) -> (GraphRecord, LlmNode, Arc<dyn SegmentStore>) {
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let mut store = LayeredSegmentBuilder::new();
    let mut compile = |messages: &[Value]| {
        if messages.is_empty() {
            return Vec::new();
        }
        let raw = store
            .intern_raw(Bytes::from(serde_json::to_vec(messages).unwrap()))
            .unwrap();
        aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap()
    };
    let inherited = compile(history);
    let handles = compile(current);
    let mut builder = ProgramBuilder::default();
    let mut prior: Vec<_> = inherited
        .iter()
        .map(|handle| PromptItem::Seg(store.view(*handle).unwrap()))
        .collect();
    if dynamic {
        prior.push(PromptItem::Splice(SpliceKey(0)));
    }
    let prefix = builder.node(None, &prior, 0, 0, &store).unwrap();
    let own: Vec<_> = handles
        .iter()
        .map(|handle| PromptItem::Seg(store.view(*handle).unwrap()))
        .collect();
    let mut node = empty_node();
    node.streaming = false;
    node.program = builder.node(Some(prefix), &own, 0, 0, &store).unwrap();
    node.current_turn_messages = Some(handles);
    node.request =
        Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));
    let mut graph = GraphRecord {
        programs: builder.finish(),
        program_channels: Arc::new(vec!["messages".into()]),
        ..GraphRecord::default()
    };
    Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
    (graph, node, Arc::new(store.freeze().unwrap()))
}

fn current_body_with_scalar(
    runtime: &dyn GraphEndpointRuntime,
    input: GraphEndpointRequest,
) -> (Value, Option<f64>) {
    let dispatch = runtime.materialize(input).unwrap();
    let scalar = dispatch.retained_audio_duration_s;
    let body = serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
        .unwrap();
    (body, scalar)
}

fn current_body(runtime: &dyn GraphEndpointRuntime, input: GraphEndpointRequest) -> Value {
    current_body_with_scalar(runtime, input).0
}

fn broader_media_body(
    endpoint: &str,
    history: &[Value],
    current: &[Value],
    provenance: bool,
    streaming_source: bool,
) -> Result<(Value, Option<u32>)> {
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    let (graph, node, store) = current_media_fixture(history, current, false);
    let materializer = SegmentItemsMaterializer::new(store);
    let prompt = materializer.build(&graph, &node, BTreeMap::new())?;
    let request = materializer.materialize(&node, prompt)?;
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), endpoint);
    let mut input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn {
            max_tokens: Some(4),
            ..Turn::default()
        },
        false,
        4,
        "broader".into(),
        Phase::Profiling,
    )
    .with_program_prompt(Some(request.prompt));
    input.raw_program = true;
    if provenance {
        input.current_turn_messages = request.current_turn_messages;
    }
    input.streaming_source = streaming_source;
    // Deliberately wrong whole-program/history count must never outrank
    // the projected formatter's actual typed-input/body authority.
    input.known_image_count = Some(99);
    if !streaming_source {
        runtime.prepare_current_input(&input)?;
    }
    let dispatch = runtime.materialize(input)?;
    let body = serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire()?)?;
    Ok((body, dispatch.request.image_count))
}

fn broader_image(url: &str) -> Value {
    serde_json::json!({"type":"image_url","image_url":{"url":url}})
}

#[test]
fn recorded_graph_suffixes_raw_and_typed_media_with_the_trace_digest() {
    let (graph, node, store) = current_media_fixture(
        &[],
        &[serde_json::json!({"role":"user","content":[
            {"type":"image_url","image_url":{"url":""},"uuid":"raw-media"}
        ]})],
        false,
    );
    let mut sink = empty_engine_graph_sink();
    sink.segments = store;
    sink.cache_bust_media_uuids = true;
    sink.cache_bust_marker = Some("[rid:abc123]\n\n".into());
    sink.cache_bust_target = aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix;
    sink.prepare_prompt_variant(&graph, Phase::Profiling);
    let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, None);
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "chat");
    let body = current_body(runtime.as_ref(), input);
    let uuids: Vec<_> = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|message| {
            message["content"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|part| part["uuid"].as_str())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(uuids.contains(&"raw-media-abc123"), "{uuids:?}");
    assert!(!uuids.contains(&"raw-media"), "{uuids:?}");
    assert!(body.to_string().contains("[rid:abc123]"));
}

#[test]
fn graph_formatter_suffixes_existing_typed_media_without_adding_content() {
    let mut typed =
        aiperf_core::endpoints::models::Media::new(vec!["data:image/png;base64,AA==".into()]);
    typed.uuids = vec!["raw-media".into()];
    let input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "fixture-model".into(),
        aiperf_core::endpoints::models::Turn {
            raw_messages: None,
            lowered: Some(
                std::iter::once(
                    serde_json::to_vec(&serde_json::json!({"role":"user","content":[
                        {"type":"text","text":"[rid:abc123]\n\n"},
                        {"type":"image_url","uuid":"raw-media"}
                    ]}))
                    .unwrap()
                    .into(),
                )
                .collect(),
            ),
            images: vec![typed],
            ..Default::default()
        },
        false,
        4,
        "trace-media".into(),
        Phase::Profiling,
    )
    .with_media_uuid_digest(Some("abc123".into()));
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "chat");
    let body = current_body(runtime.as_ref(), input);
    assert!(body.to_string().contains("raw-media-abc123"));
    assert_eq!(body["messages"][0]["content"].as_array().unwrap().len(), 2);
    assert!(body.to_string().contains("[rid:abc123]"));
}

#[test]
fn existing_first_policies_preserve_nonraw_known_image_count() {
    use base64::Engine;
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    let wav = base64::engine::general_purpose::STANDARD.encode(audio_wav_fixture(80));
    for (endpoint, current) in [
        (
            "audio_transcription",
            serde_json::json!({"role":"user","content":[
                {"type":"input_audio","input_audio":{"format":"wav","data":wav}}
            ]}),
        ),
        (
            "image_edit",
            serde_json::json!({"role":"user","content":[
                {"type":"text","text":"current"},broader_image("data:image/png;base64,QQ==")
            ]}),
        ),
    ] {
        let (mut graph, mut node, store) = current_media_fixture(&[], &[current], false);
        node.request = Some(aiperf_core::model::graph::model::LlmRequestSpec::new(
            None, None, None,
        ));
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        let known = node_known_image_count(&graph, &node);
        assert!(
            known.is_some(),
            "nonraw static program establishes its existing count"
        );
        if endpoint == "audio_transcription" {
            assert_eq!(known, Some(0));
        }
        let materializer = SegmentItemsMaterializer::new(store);
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let request = materializer.materialize(&node, prompt).unwrap();
        assert!(!request.uses_raw_messages);
        let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), endpoint);
        let mut input = GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "m".into(),
            Turn::default(),
            false,
            4,
            "old-first-policy".into(),
            Phase::Profiling,
        )
        .with_program_prompt(Some(request.prompt))
        .with_current_turn_messages(request.current_turn_messages);
        input.known_image_count = known;
        runtime.prepare_current_input(&input).unwrap();
        assert_eq!(
            runtime.materialize(input).unwrap().request.image_count,
            known,
            "{endpoint}: preserve known skip-parse authority when typed evidence abstains"
        );
    }
}

#[test]
fn broader_required_consumers_refuse_unavailable_and_never_borrow_history_media() {
    use base64::Engine;
    let history = [serde_json::json!({"role":"user","content":[
        broader_image("data:image/png;base64,SA=="),
        {"type":"input_audio","input_audio":{"format":"wav","data":"SA=="}}
    ]})];
    for (endpoint, missing) in [
        ("image_retrieval", "requires at least one image"),
        ("riva_asr", "requires audio data"),
    ] {
        for current in [
            vec![],
            vec![serde_json::json!({"role":"user","content":"text only"})],
        ] {
            let error = broader_media_body(endpoint, &history, &current, false, false)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("provenance is unavailable"),
                "{endpoint}: {error}"
            );
            let error = broader_media_body(endpoint, &history, &current, true, false)
                .unwrap_err()
                .to_string();
            assert!(error.contains(missing), "{endpoint}: {error}");
            let error = broader_media_body(endpoint, &history, &current, true, true)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("streaming graph sources do not support")
                    && error.contains("ordinary graph run"),
                "{endpoint}: {error}"
            );
            assert!(!error.contains("not prepared"), "{error}");
        }
    }
    let current = [serde_json::json!({"role":"user","content":[
        broader_image("data:image/png;base64,QQ=="),broader_image("data:image/png;base64,private-bad!")
    ]})];
    let error = broader_media_body("image_retrieval", &history, &current, true, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("invalid or empty base64"), "{error}");
    assert!(!error.contains("private"));
    let wav = base64::engine::general_purpose::STANDARD.encode(audio_wav_fixture(80));
    let current = [serde_json::json!({"role":"user","content":[
        {"type":"input_audio","input_audio":{"format":"wav","data":wav}},
        {"type":"input_audio","input_audio":{"format":"mp3","data":"invalid-unconsumed"}}
    ]})];
    let (body, count) = broader_media_body("riva_asr", &history, &current, true, false).unwrap();
    assert_eq!(body["audio"], wav);
    assert_eq!(count, Some(0), "ASR never imports a history image count");
}

#[test]
fn broader_logical_consumers_keep_history_text_but_only_current_images() {
    let a = "data:image/png;base64,QQ==";
    let b = "data:image/png;base64,Qg==";
    let history = [serde_json::json!({"role":"user","content":[
        {"type":"text","text":"history"}, broader_image("data:image/png;base64,SA==")
    ]})];
    let current = [serde_json::json!({"role":"user","content":[
        {"type":"text","text":"current"},broader_image(b),broader_image(a),broader_image(b),
        {"type":"text","text":"second"}
    ]})];
    for endpoint in ["ollama_generate", "ollama_chat", "kserve_v2_vlm"] {
        let (body, count) = broader_media_body(endpoint, &history, &current, true, false).unwrap();
        assert_eq!(
            count,
            if endpoint == "kserve_v2_vlm" {
                None
            } else {
                Some(3)
            },
            "whole-program count must yield to formatter/body evidence"
        );
        match endpoint {
            "ollama_generate" => {
                assert_eq!(body["prompt"], "history current second");
                assert_eq!(body["images"], serde_json::json!([b, a, b]));
            }
            "ollama_chat" => {
                assert_eq!(body["messages"][0]["content"], "history current second");
                assert_eq!(body["messages"][0]["images"], serde_json::json!([b, a, b]));
            }
            _ => {
                assert_eq!(
                    body["inputs"][0]["data"],
                    serde_json::json!(["history current second"])
                );
                assert_eq!(body["inputs"][1]["data"], serde_json::json!([b, a, b]));
            }
        }
    }
}

#[test]
fn broader_nim_pairing_and_image_only_ignore_inherited_text_and_count_history() {
    let a = "data:image/png;base64,QQ==";
    let b = "data:image/png;base64,Qg==";
    let history = [serde_json::json!({"content":"ignored history text"})];
    for texts in [vec![], vec!["alpha", "beta"]] {
        let mut parts: Vec<_> = texts
            .iter()
            .map(|text| serde_json::json!({"type":"text","text":text}))
            .collect();
        parts.extend([broader_image(b), broader_image(a)]);
        let current = [serde_json::json!({"role":"assistant","content":parts})];
        let (body, count) =
            broader_media_body("nim_embeddings", &history, &current, true, false).unwrap();
        let expected = if texts.is_empty() {
            serde_json::json!([b, a])
        } else {
            serde_json::json!([format!("alpha {b}"), format!("beta {a}")])
        };
        assert_eq!(body["input"], expected);
        assert_eq!(
            count,
            Some(2),
            "endpoint-owned typed count replaces ignored program history"
        );
    }
    for texts in [vec!["alpha"], vec!["", "beta"]] {
        let mut parts: Vec<_> = texts
            .iter()
            .map(|text| serde_json::json!({"type":"text","text":text}))
            .collect();
        parts.extend([broader_image(a), broader_image(b)]);
        let error = broader_media_body(
            "nim_embeddings",
            &history,
            &[serde_json::json!({"content":parts})],
            true,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("same length"),
            "existing local pairing refusal: {error}"
        );
    }
}

#[test]
fn broader_additive_unknown_streaming_empty_and_text_only_keep_ordinary_bytes() {
    let history = [serde_json::json!({"content":"history"})];
    for endpoint in [
        "nim_embeddings",
        "ollama_generate",
        "ollama_chat",
        "kserve_v2_vlm",
    ] {
        for current in [vec![], vec![serde_json::json!({"content":"current"})]] {
            let (ordinary, _) =
                broader_media_body(endpoint, &history, &current, false, false).unwrap();
            for (provenance, streaming) in
                [(true, false), (false, false), (true, true), (false, true)]
            {
                let (actual, _) =
                    broader_media_body(endpoint, &history, &current, provenance, streaming)
                        .unwrap();
                assert_eq!(
                    actual, ordinary,
                    "{endpoint} provenance={provenance} streaming={streaming}"
                );
            }
        }
        let current = [serde_json::json!({"content":[
            {"type":"text","text":"current"}, broader_image("data:image/png;base64,QQ==")
        ]})];
        let (ordinary, _) = broader_media_body(endpoint, &history, &current, false, false).unwrap();
        let (streaming, _) = broader_media_body(endpoint, &history, &current, true, true).unwrap();
        assert_eq!(
            streaming, ordinary,
            "{endpoint} streaming adds no conversion or refusal"
        );
    }
}

#[test]
fn logical_text_bridge_raw_and_typed_follow_captured_reply_order_without_cache() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    let (graph, node, store) = current_media_fixture(
        &[serde_json::json!({"role":"user","content":"authored"})],
        &[serde_json::json!({"role":"user","content":[{"type":"text","text":"next"}]})],
        true,
    );
    let materializer = SegmentItemsMaterializer::new(store);
    for raw in [false, true] {
        for (reply, expected) in [
            ("reply A", "authored reply A next"),
            ("reply B", "authored reply B next"),
            ("", "authored next"),
        ] {
            let replies = if reply.is_empty() {
                vec![]
            } else {
                let message = serde_json::json!({"role":"assistant","content":reply});
                vec![(
                    message.clone(),
                    Bytes::from(serde_json::to_vec(&message).unwrap()),
                )]
            };
            let prompt = materializer
                .publish_snapshot(
                    &graph,
                    &node,
                    BTreeMap::from([(
                        "messages".into(),
                        Rc::new(ChanVal::encoded_messages(replies)),
                    )]),
                )
                .unwrap();
            let mut input = GraphEndpointRequest::new(
                uuid::Uuid::new_v4(),
                "text-model".into(),
                Turn::default(),
                false,
                4,
                "text".into(),
                Phase::Profiling,
            )
            .with_program_prompt(Some(prompt.clone()));
            input.raw_program = raw;
            let turn = input.formatter_turn(None, false, true).unwrap();
            assert_eq!(
                turn.texts,
                vec![aiperf_core::endpoints::models::Media::new(vec![
                    expected.into()
                ])]
            );
            if raw {
                assert!(turn.raw_messages.is_none());
                assert_eq!(
                    turn.lowered.unwrap().as_slice(),
                    prompt.message_wires().unwrap()
                );
            } else {
                assert_eq!(
                    turn.raw_messages.unwrap(),
                    serde_json::from_slice::<Vec<Value>>(&prompt.message_array().unwrap()).unwrap()
                );
            }
        }
    }
}

#[test]
fn logical_text_bridge_preserves_existing_text_and_unenrolled_wires() {
    for raw in [false, true] {
        for needs_text in [false, true] {
            for texts in [
                vec![],
                vec![aiperf_core::endpoints::models::Media::new(vec![
                    "already typed".into(),
                ])],
            ] {
                let mut input = GraphEndpointRequest::new(
                    uuid::Uuid::new_v4(),
                    "text-model".into(),
                    Turn {
                        texts: texts.clone(),
                        ..Turn::default()
                    },
                    false,
                    4,
                    "text".into(),
                    Phase::Profiling,
                )
                .with_program_prompt(Some(hello_program_prompt()));
                input.raw_program = raw;
                let turn = input.formatter_turn(None, false, needs_text).unwrap();
                let expected = if needs_text && texts.is_empty() {
                    vec![aiperf_core::endpoints::models::Media::new(vec![
                        "hello".into(),
                    ])]
                } else {
                    texts
                };
                assert_eq!(turn.texts, expected);
                assert_eq!(turn.raw_messages.is_none(), raw);
                assert_eq!(turn.lowered.is_some(), raw);
            }
        }
    }
}

#[test]
fn logical_text_bridge_dispatch_keeps_model_phase_and_generation_cap() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    let (graph, node, store) = current_media_fixture(
        &[serde_json::json!({"role":"user","content":"first"})],
        &[serde_json::json!({"role":"user","content":"second"})],
        false,
    );
    let materializer = SegmentItemsMaterializer::new(store);
    for endpoint in ["completions", "embeddings"] {
        let runtime = guard_runtime(&[("default", "chat"), ("text", endpoint)]);
        for raw in [false, true] {
            for phase in [Phase::Warmup, Phase::Profiling] {
                for cap in [1, 9] {
                    let prompt = materializer
                        .publish_snapshot(&graph, &node, BTreeMap::new())
                        .unwrap();
                    let mut input = GraphEndpointRequest::new(
                        uuid::Uuid::new_v4(),
                        "text-model".into(),
                        Turn {
                            model: Some("text-model".into()),
                            max_tokens: Some(cap),
                            ..Turn::default()
                        },
                        false,
                        cap as usize,
                        "text".into(),
                        phase,
                    )
                    .with_program_prompt(Some(prompt));
                    input.raw_program = raw;
                    input.selector = Some("text".into());
                    let body = current_body(runtime.as_ref(), input);
                    assert_eq!(body["model"], "text-model");
                    if endpoint == "completions" {
                        assert_eq!(body["prompt"], "first second");
                        assert_eq!(body["max_tokens"], cap);
                        assert_eq!(body["stream"], false);
                    } else {
                        assert_eq!(body["input"], serde_json::json!(["first second"]));
                    }
                }
            }
        }
    }
}

#[test]
fn logical_text_bridge_absence_and_authored_empty_follow_consumer_contracts() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    for (messages, expected) in [
        (vec![], None),
        (
            vec![
                serde_json::json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}),
            ],
            None,
        ),
        (
            vec![serde_json::json!({"role":"user","content":""})],
            Some(""),
        ),
        (
            vec![serde_json::json!({"role":"user","content":[{"type":"text","text":""}]})],
            Some(""),
        ),
        (
            vec![serde_json::json!({"role":"user","content":" \t "})],
            Some(" \t "),
        ),
    ] {
        let (graph, node, store) = current_media_fixture(&[], &messages, false);
        let materializer = SegmentItemsMaterializer::new(store);
        for endpoint in ["image_generation", "video_generation", "ollama_embed"] {
            let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), endpoint);
            for raw in [false, true] {
                let prompt = materializer
                    .publish_snapshot(&graph, &node, BTreeMap::new())
                    .unwrap();
                let mut input = GraphEndpointRequest::new(
                    uuid::Uuid::new_v4(),
                    "text-model".into(),
                    Turn::default(),
                    false,
                    4,
                    "text".into(),
                    Phase::Profiling,
                )
                .with_program_prompt(Some(prompt));
                input.raw_program = raw;
                let projected = input.formatter_turn(None, false, true).unwrap();
                assert_eq!(projected.texts.len(), usize::from(expected.is_some()));
                if expected.is_none() && endpoint != "ollama_embed" {
                    let error = runtime
                        .materialize(input)
                        .err()
                        .expect("absent text refuses before dispatch")
                        .to_string();
                    assert!(
                        error.contains("requires a text prompt"),
                        "{endpoint}: {error}"
                    );
                } else {
                    let body = current_body(runtime.as_ref(), input);
                    if endpoint == "ollama_embed" {
                        let inputs: Vec<_> = expected.into_iter().collect();
                        assert_eq!(body["input"], serde_json::json!(inputs), "raw={raw}");
                    } else {
                        assert_eq!(
                            body["prompt"],
                            serde_json::json!(expected.unwrap()),
                            "{endpoint} raw={raw}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn streaming_source_keeps_membership_without_changing_ordinary_graph_finality() {
    let request = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "fixture-model".into(),
        Turn::default(),
        false,
        1,
        "continuing-session".into(),
        Phase::Profiling,
    );
    assert!(request.is_final_turn);
    assert!(!request.streaming_source);
    let request = request.with_streaming_source();
    assert!(!request.is_final_turn);
    assert!(request.streaming_source);
    assert_eq!(request.trace_id, "continuing-session");
}

#[test]
fn streaming_source_refuses_selected_current_consumers_without_conversion_or_cache_miss() {
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    for endpoint in ["audio_transcription", "image_edit", "chat", "responses"] {
        let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), endpoint);
        let (graph, node, store) = current_media_fixture(
            &[],
            &[serde_json::json!({"role":"user","content":"private-current"})],
            false,
        );
        let materializer = SegmentItemsMaterializer::new(store);
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let request = materializer.materialize(&node, prompt).unwrap();
        let input = GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "fixture-model".into(),
            Turn::default(),
            request.streaming,
            1,
            "streaming".into(),
            Phase::Profiling,
        )
        .with_program_prompt(Some(request.prompt))
        .with_current_turn_messages(request.current_turn_messages)
        .with_streaming_source();
        // No ordinary publication/preparation is performed for this source.
        let result = runtime.materialize(input);
        if matches!(endpoint, "audio_transcription" | "image_edit") {
            let error = result.err().unwrap().to_string();
            assert!(error.contains(endpoint), "{error}");
            assert!(
                error.contains("streaming graph sources do not support"),
                "{error}"
            );
            assert!(error.contains("use an ordinary graph run"), "{error}");
            assert!(!error.contains("not prepared"), "{error}");
            assert!(!error.contains("private-current"), "{error}");
        } else {
            let dispatch = result.unwrap_or_else(|error| {
                panic!("unenrolled {endpoint} must stay supported: {error}")
            });
            assert!(!dispatch.request().is_final_turn);
            let transport = Rc::downgrade(dispatch.transport());
            drop(dispatch);
            assert!(
                transport.upgrade().is_some(),
                "the prepared runtime owns its dispatcher"
            );
            drop(runtime);
            assert!(
                transport.upgrade().is_none(),
                "dropping the native runtime and dispatch retires their dispatcher owners"
            );
        }
    }
}

#[test]
fn current_audio_uses_own_first_clip_with_dynamic_history_in_both_phases() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let a = audio_wav_fixture(80);
    let mut b = a.clone();
    b[44..46].copy_from_slice(&123_i16.to_le_bytes());
    assert_eq!(a.len(), b.len());
    assert_ne!(a, b);
    let runtime =
        graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "audio_transcription");
    let (graph, node, store) = current_media_fixture(
        &[audio_message(&STANDARD.encode(&a))],
        &[
            audio_message(&STANDARD.encode(&b)),
            audio_message("unconsumed-invalid"),
        ],
        true,
    );
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    for phase in [Phase::Profiling, Phase::Warmup] {
        for cap in [Some(1), Some(9), None] {
            let input = graph_dispatch_input(&sink, &graph, &node, phase, cap);
            let (body, scalar) = current_body_with_scalar(runtime.as_ref(), input);
            assert_eq!(
                scalar,
                Some(0.01),
                "the cold receipt measures the selected current clip in each phase"
            );
            assert_eq!(body["file"]["filename"], "audio.wav");
            assert_eq!(body["file"]["content_type"], "audio/wav");
            assert_eq!(
                STANDARD
                    .decode(body["file"]["b64_data"].as_str().unwrap())
                    .unwrap(),
                b
            );
            assert_eq!(body["model"], sink.model);
        }
    }
    let mut wrong_model = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, None);
    wrong_model.model = "not-prepared".into();
    let error = runtime.materialize(wrong_model).err().unwrap().to_string();
    assert!(
        error.contains("not prepared"),
        "no dispatch-time media parse: {error}"
    );
}

#[test]
fn current_audio_receipt_compiles_once_and_survives_refires() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_transcription_runtime(&calls);
    let clip = audio_wav_fixture(80);
    let (graph, node, store) = current_media_fixture(
        &[],
        &[
            audio_message(&STANDARD.encode(&clip)),
            audio_message("unconsumed-invalid"),
        ],
        true,
    );
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    assert_eq!(
        calls.compiled.load(Ordering::SeqCst),
        2,
        "one cold compilation per phase"
    );
    for phase in [Phase::Warmup, Phase::Profiling] {
        for cap in [Some(1), Some(9), None, Some(1)] {
            let input = graph_dispatch_input(&sink, &graph, &node, phase, cap);
            let (body, scalar) = current_body_with_scalar(runtime.as_ref(), input);
            assert_eq!(
                STANDARD
                    .decode(body["file"]["b64_data"].as_str().unwrap())
                    .unwrap(),
                clip,
                "the receipt body carries the first selected clip; the invalid second \
                 content is never read"
            );
            assert_eq!(scalar, Some(0.01));
        }
    }
    assert_eq!(
        calls.compiled.load(Ordering::SeqCst),
        2,
        "no hot compile, observer, or codec on refire"
    );
    assert_eq!(
        calls.fallback_formatted.load(Ordering::SeqCst),
        0,
        "the receipt body replaces dispatch-time formatting"
    );
}

#[test]
fn current_audio_receipt_unavailable_keeps_ordinary_delivery_with_absent_metric() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    calls.defer.store(true, Ordering::SeqCst);
    let runtime = observed_transcription_runtime(&calls);
    let clip = audio_wav_fixture(80);
    let (graph, node, store) =
        current_media_fixture(&[], &[audio_message(&STANDARD.encode(&clip))], false);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    let compiled = calls.compiled.load(Ordering::SeqCst);
    assert_eq!(compiled, 2, "one unavailable outcome cached per phase");
    for phase in [Phase::Warmup, Phase::Profiling] {
        for _ in 0..2 {
            let input = graph_dispatch_input(&sink, &graph, &node, phase, None);
            let (body, scalar) = current_body_with_scalar(runtime.as_ref(), input);
            assert_eq!(
                STANDARD
                    .decode(body["file"]["b64_data"].as_str().unwrap())
                    .unwrap(),
                clip,
                "ordinary delivery is preserved"
            );
            assert_eq!(
                scalar, None,
                "observation failure means absent, never a refusal"
            );
        }
    }
    assert_eq!(
        calls.compiled.load(Ordering::SeqCst),
        compiled,
        "a cached unavailable outcome is never retried"
    );
    assert!(
        calls.fallback_formatted.load(Ordering::SeqCst) > 0,
        "ordinary formatting serves dispatch"
    );
}

#[test]
fn current_audio_receipt_absent_for_nonwav_and_zero_and_clamps_overdeclared_data() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let runtime =
        graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "audio_transcription");
    // The shared WAV decoder clamps an overdeclared data chunk to the
    // actual body (libsndfile semantics): clamped, never promised absent.
    let mut clamped = audio_wav_fixture(80);
    clamped[40..44].copy_from_slice(&16_000_000_u32.to_le_bytes());
    for (clip, expected) in [
        (b"not a WAV clip".to_vec(), None),
        (audio_wav_fixture(0), None),
        (clamped, Some(0.01)),
    ] {
        let (graph, node, store) =
            current_media_fixture(&[], &[audio_message(&STANDARD.encode(&clip))], false);
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime = runtime.clone();
        sink.segments = store;
        sink.configure_stage(&graph_stage(&graph), None);
        let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, None);
        let (body, scalar) = current_body_with_scalar(runtime.as_ref(), input);
        assert_eq!(
            STANDARD
                .decode(body["file"]["b64_data"].as_str().unwrap())
                .unwrap(),
            clip,
            "ordinary delivery of the exact retained bytes is unchanged"
        );
        assert_eq!(scalar, expected);
    }
}

#[tokio::test]
async fn current_audio_receipt_stays_bound_to_own_publication_across_same_id_stage_replacement() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    // Unequal durations prove a stage-B body can never acquire stage A's
    // scalar: each publication's receipt lives on its own carrier.
    let a = audio_wav_fixture(80);
    let b = audio_wav_fixture(160);
    let bodies = Rc::new(RefCell::new(Vec::new()));
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = Rc::new(CaptureCurrentMaterialization {
        inner: graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "audio_transcription"),
        bodies: bodies.clone(),
    });
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new(sink.trace_id.clone()),
    };
    let mut published = Vec::new();
    for bytes in [&a, &b] {
        let (graph, node, store) =
            current_media_fixture(&[], &[audio_message(&STANDARD.encode(bytes))], false);
        sink.segments = store;
        sink.configure_stage(&graph_stage(&graph), None);
        let materializer = SegmentItemsMaterializer::new(sink.segments.clone());
        let prompt = materializer
            .publish_snapshot(&graph, &node, BTreeMap::new())
            .unwrap();
        published.push(sink.publish_request(
            "n",
            materializer.materialize(&node, prompt).unwrap(),
            Some(&context),
        ));
    }
    assert!(
        !published[0]
            .current_turn_messages
            .as_ref()
            .unwrap()
            .same_source(published[1].current_turn_messages.as_ref().unwrap())
    );
    for request in published {
        let error = sink
            .dispatch_request_with_context(
                "n",
                request,
                &context,
                GraphDispatchOptions::default(),
                &|| {},
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("fixture stops"));
    }
    let bodies = bodies.borrow();
    assert_eq!(bodies.len(), 2);
    for ((body, scalar), (clip, duration)) in bodies.iter().zip([(&a, 0.01), (&b, 0.02)]) {
        assert_eq!(
            STANDARD
                .decode(body["file"]["b64_data"].as_str().unwrap())
                .unwrap(),
            *clip
        );
        assert_eq!(*scalar, Some(duration));
    }
}

#[test]
fn current_image_edit_uses_authored_text_not_history_or_phase_marker() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let message = |text: &str| {
        serde_json::json!({"role":"user","content":[
            {"type":"text","text":text}, {"type":"image_url","image_url":{"url":image}}
        ]})
    };
    let (graph, node, store) = current_media_fixture(
        &[message("inherited A")],
        &[message("exact current B")],
        true,
    );
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "image_edit");
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.segments = store;
    sink.cache_bust_marker = Some("synthetic marker must not become prompt".into());
    sink.cache_bust_target = CacheBustTarget::WarmupIsolationSystem;
    sink.configure_stage(&graph_stage(&graph), None);
    for phase in [Phase::Warmup, Phase::Profiling] {
        let (body, scalar) = current_body_with_scalar(
            runtime.as_ref(),
            graph_dispatch_input(&sink, &graph, &node, phase, None),
        );
        assert_eq!(
            scalar, None,
            "image_edit does not opt into audio observation"
        );
        assert_eq!(body["prompt"], "exact current B");
        assert_eq!(body["image"]["filename"], "image.png");
        assert_eq!(body["image"]["content_type"], "image/png");
        assert_eq!(
            STANDARD
                .decode(body["image"]["b64_data"].as_str().unwrap())
                .unwrap(),
            STANDARD.decode(image.split_once(',').unwrap().1).unwrap()
        );
    }
}

#[test]
fn current_media_refusals_stay_deferred_and_never_fall_back_to_history() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let history = audio_message(&STANDARD.encode(audio_wav_fixture(80)));
    let runtime =
        graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "audio_transcription");
    for (current, unknown, expected) in [
        (vec![history.clone()], true, "provenance is unavailable"),
        (vec![], false, "requires audio content"),
        (
            vec![serde_json::json!({"role":"user","content":"current text only"})],
            false,
            "requires audio content",
        ),
        (
            vec![audio_message("https://must-not-fetch.invalid/private.wav")],
            false,
            "invalid or empty base64",
        ),
    ] {
        let (mut graph, mut node, store) =
            current_media_fixture(std::slice::from_ref(&history), &current, false);
        if unknown {
            node.current_turn_messages = None;
            Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        }
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime = runtime.clone();
        sink.segments = store;
        // An unsupported, possibly unreachable node cannot reject admission.
        sink.configure_stage(&graph_stage(&graph), None);
        for phase in [Phase::Profiling, Phase::Warmup] {
            let input = graph_dispatch_input(&sink, &graph, &node, phase, None);
            let error = runtime.materialize(input).err().unwrap().to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("must-not-fetch"));
        }
    }
}

/// Shared captured graph materializations: each wire body and receipt scalar.
type CapturedCurrentBodies = Rc<RefCell<Vec<(Value, Option<f64>)>>>;

struct CaptureCurrentMaterialization {
    inner: Rc<dyn GraphEndpointRuntime>,
    bodies: CapturedCurrentBodies,
}

impl GraphEndpointRuntime for CaptureCurrentMaterialization {
    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }

    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }
    fn prepare_current_input(&self, input: &GraphEndpointRequest) -> Result<()> {
        self.inner.prepare_current_input(input)
    }
    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        self.bodies
            .borrow_mut()
            .push(current_body_with_scalar(self.inner.as_ref(), input));
        Err(anyhow!(
            "fixture stops after actual endpoint materialization, before HTTP"
        ))
    }
}

#[tokio::test]
async fn old_published_current_a_survives_same_id_stage_b_before_dispatch() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use {
        aiperf_workloads::graph::materialize::GraphRequestMaterializer,
        aiperf_workloads::graph::materialize::PromptMaterializer,
    };
    let a = audio_wav_fixture(80);
    let mut b = a.clone();
    b[44..46].copy_from_slice(&456_i16.to_le_bytes());
    let bodies = Rc::new(RefCell::new(Vec::new()));
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = Rc::new(CaptureCurrentMaterialization {
        inner: graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "audio_transcription"),
        bodies: bodies.clone(),
    });
    let context = GraphDispatchContext {
        phase: Phase::Profiling,
        trace_subphase: TraceSubphase::Profiling,
        trace_instance: TraceInstanceId::new(sink.trace_id.clone()),
    };
    let mut published = Vec::new();
    for bytes in [&a, &b] {
        let (graph, node, store) =
            current_media_fixture(&[], &[audio_message(&STANDARD.encode(bytes))], false);
        sink.segments = store;
        sink.configure_stage(&graph_stage(&graph), None);
        let materializer = SegmentItemsMaterializer::new(sink.segments.clone());
        let prompt = materializer
            .publish_snapshot(&graph, &node, BTreeMap::new())
            .unwrap();
        published.push(sink.publish_request(
            "n",
            materializer.materialize(&node, prompt).unwrap(),
            Some(&context),
        ));
    }
    assert!(
        !published[0]
            .current_turn_messages
            .as_ref()
            .unwrap()
            .same_source(published[1].current_turn_messages.as_ref().unwrap())
    );
    for request in published {
        // Both enter the actual sink after stage B replaced the same node id.
        let error = sink
            .dispatch_request_with_context(
                "n",
                request,
                &context,
                GraphDispatchOptions::default(),
                &|| {},
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("fixture stops"));
    }
    let bodies = bodies.borrow();
    assert_eq!(bodies.len(), 2);
    for ((body, scalar), expected) in bodies.iter().zip([a, b]) {
        assert_eq!(
            STANDARD
                .decode(body["file"]["b64_data"].as_str().unwrap())
                .unwrap(),
            expected
        );
        assert_eq!(
            *scalar,
            Some(0.01),
            "each publication's receipt measures its own retained clip"
        );
    }
}

#[test]
fn current_projection_uses_selected_profile_not_default_modality_or_id_guessing() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let profiles = [("default", "chat"), ("selected", "audio_transcription")]
        .into_iter()
        .map(|(profile_id, id)| {
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: profile_id.into(),
                endpoint_id: EndpointId::new(id).unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }
        })
        .collect();
    let runtime = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(profiles),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap()
    .prepare_worker(Rc::new(SimClock::new()), 0, "m")
    .unwrap();
    let wav = audio_wav_fixture(80);
    let (mut graph, mut node, store) =
        current_media_fixture(&[], &[audio_message(&STANDARD.encode(&wav))], false);
    node.metadata
        .insert("endpoint".into(), serde_json::json!("selected"));
    Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
    let mut sink = empty_engine_graph_sink();
    sink.segments = store;
    sink.endpoint_runtime = runtime.clone();
    sink.configure_stage(&graph_stage(&graph), None);
    for phase in [Phase::Warmup, Phase::Profiling] {
        let input = graph_dispatch_input(&sink, &graph, &node, phase, None);
        let (body, scalar) = current_body_with_scalar(runtime.as_ref(), input);
        assert_eq!(
            scalar,
            Some(0.01),
            "the selected transcription consumer measures its retained clip"
        );
        assert_eq!(
            STANDARD
                .decode(body["file"]["b64_data"].as_str().unwrap())
                .unwrap(),
            wav
        );
        let mut unselected = graph_dispatch_input(&sink, &graph, &node, phase, None);
        unselected.selector = None;
        let (body, scalar) = current_body_with_scalar(runtime.as_ref(), unselected);
        assert_eq!(scalar, None, "the chat policy gate is not broadened");
        assert_eq!(body["messages"][0], audio_message(&STANDARD.encode(&wav)));
        assert!(body.get("file").is_none());
    }
}

#[test]
fn responses_audio_reuses_certified_wires_across_caps_and_defers_hot_misses() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let retained = audio_message(&STANDARD.encode(audio_wav_fixture(80)));
    let dropped = serde_json::json!({"type":"reasoning","content":[{"type":"input_audio","input_audio":{"data":"dropped-invalid-no-decoder","format":"wav"}}]});
    let (mut graph, mut node, store) = audio_program_fixture(&[dropped, retained.clone()], false);
    node.max_tokens = Some(1);
    Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    assert_eq!(
        calls.compiled.load(Ordering::SeqCst),
        2,
        "one actual cold compilation per phase"
    );
    let prepared = sink.prepared_metadata.borrow().get("n").unwrap().clone();
    assert_eq!(
        prepared.audio_duration_s.get(),
        None,
        "Responses never probes prefilter Chat source"
    );
    let receipts = prepared.compiled_inputs.borrow().clone();
    assert_eq!(receipts.len(), 2);
    for phase in [Phase::Warmup, Phase::Profiling] {
        for cap in [1, 10, 1024, u32::MAX, 1] {
            let input = graph_dispatch_input(&sink, &graph, &node, phase, Some(cap));
            let receipt = receipts
                .iter()
                .find(|receipt| receipt.phase == phase)
                .unwrap();
            assert_eq!(
                receipt.model, input.model,
                "cold and hot actual model must agree"
            );
            assert_eq!(
                receipt.audio_duration_s,
                Some(0.01),
                "the real cold compiler established positive retained WAV evidence"
            );
            assert!(
                receipt.matches(receipt.endpoint, &input),
                "all immutable receipt keys match before dispatch"
            );
            let dispatch = runtime.materialize(input).unwrap();
            let PreparedEndpointBinding::Prepared(selected) = &dispatch.endpoint;
            assert_eq!(
                selected.key, receipt.endpoint,
                "actual selected endpoint key owns this receipt"
            );
            assert_eq!(dispatch.retained_audio_duration_s, Some(0.01));
            let body: Value =
                serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                    .unwrap();
            assert_eq!(body["max_output_tokens"], cap);
            assert_eq!(body["input"], serde_json::json!([retained.clone()]));
            assert_eq!(
                calls.compiled.load(Ordering::SeqCst),
                2,
                "no hot compiler/retention observer/decoder"
            );
            assert_eq!(
                calls.fallback_formatted.load(Ordering::SeqCst),
                0,
                "no hot postformatter JSON walk"
            );
        }
    }
    for (before, after) in receipts
        .iter()
        .zip(prepared.compiled_inputs.borrow().iter())
    {
        assert!(Rc::ptr_eq(before, after));
    }
    // Mismatched presentation, model, streaming and metadata cannot borrow
    // another request's scalar; misses use ordinary dispatch without probing.
    for mismatch in 0..5 {
        let mut input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, Some(4));
        match mismatch {
            0 => input.prompt = Some(hello_program_prompt()),
            1 => input.model = "other-model".into(),
            2 => input.streaming = !input.streaming,
            3 => input.metadata = None,
            _ => {
                input.metadata = Some(
                    sink.prepared_metadata(
                        "n",
                        &node,
                        &None,
                        &Some(Bytes::from_static(br#"{"temperature":0.5}"#)),
                        &None,
                    )
                    .unwrap(),
                )
            }
        }
        let dispatch = runtime.materialize(input).unwrap();
        assert_eq!(dispatch.retained_audio_duration_s, None);
        if mismatch == 4 {
            let body: Value =
                serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                    .unwrap();
            assert_eq!(
                body["temperature"], 0.5,
                "new metadata is dispatched, never old certified metadata"
            );
        }
        assert_eq!(calls.compiled.load(Ordering::SeqCst), 2);
    }
    assert_eq!(calls.fallback_formatted.load(Ordering::SeqCst), 5);
}

#[test]
fn responses_graph_boundary_excludes_history_but_keeps_authored_assistant() {
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let history = vec![
        serde_json::json!({"role":"user","content":"parent"}),
        serde_json::json!({"role":"assistant","content":"parent answer"}),
    ];
    let current = vec![
        serde_json::json!({"role":"user","content":"child"}),
        serde_json::json!({"role":"assistant","content":"authored answer"}),
        serde_json::json!({"role":"user","content":"followup"}),
    ];
    for dynamic in [false, true] {
        let (graph, node, store) = current_media_fixture(&history, &current, dynamic);
        sink.segments = store;
        sink.configure_stage(&graph_stage(&graph), None);
        for cached in [true, false] {
            let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, Some(4));
            if !cached {
                input
                    .metadata
                    .as_ref()
                    .unwrap()
                    .compiled_inputs
                    .borrow_mut()
                    .clear();
            }
            let dispatch = runtime.materialize(input).unwrap();
            let wire = dispatch.request.body.as_ref().unwrap().to_wire().unwrap();
            let body: Value = serde_json::from_slice(&wire).unwrap();
            assert_eq!(body["input"].as_array().unwrap().len(), 5);
            let boundary = dispatch.request.current_turn_boundary.as_ref().unwrap();
            assert_eq!(boundary.tail, 3);
            let continued = aiperf_core::transport_http_wire::responses::with_previous_response_id(
                &wire,
                "resp-parent",
                false,
                Some(boundary),
            )
            .unwrap();
            let continued: Value = serde_json::from_slice(&continued.body).unwrap();
            assert_eq!(continued["input"], serde_json::json!(current));
        }
    }
}

#[test]
fn responses_empty_current_scope_with_inherited_history_fails_closed() {
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let history = vec![
        serde_json::json!({"role":"user","content":"parent"}),
        serde_json::json!({"role":"assistant","content":"parent answer"}),
    ];
    // `current_turn_messages = Some([])` is explicitly legal. With inherited
    // history and a stored continuation id the split records a zero-length
    // current tail, so the continuation drain leaves no new input and the
    // rewrite fails closed instead of silently shipping duplicated history.
    let (graph, node, store) = current_media_fixture(&history, &[], false);
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, Some(4));
    let dispatch = runtime.materialize(input).unwrap();
    let wire = dispatch.request.body.as_ref().unwrap().to_wire().unwrap();
    let boundary = dispatch
        .request
        .current_turn_boundary
        .as_ref()
        .expect("the split still records a current-turn boundary");
    assert_eq!(boundary.tail, 0, "an empty current scope has no tail");
    let error = aiperf_core::transport_http_wire::responses::with_previous_response_id(
        &wire,
        "resp-parent",
        false,
        Some(boundary),
    )
    .expect_err("an empty current tail cannot form a continuation");
    assert!(
        error
            .to_string()
            .contains("must retain new input after the assistant item"),
        "unexpected error: {error}"
    );
}

#[test]
fn responses_audio_static_history_is_unobserved_before_any_continuation_rewrite() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let history = vec![
        audio_message(&STANDARD.encode(audio_wav_fixture(80))),
        serde_json::json!({"role":"assistant","content":"old answer"}),
        serde_json::json!({"role":"user","content":"new question"}),
    ];
    let (mut graph, mut node, store) = audio_program_fixture(&history, false);
    node.max_tokens = Some(4);
    Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
    sink.segments = store;
    sink.configure_stage(&graph_stage(&graph), None);
    for phase in [Phase::Warmup, Phase::Profiling] {
        let input = graph_dispatch_input(&sink, &graph, &node, phase, Some(4));
        assert!(
            input.prompt.as_ref().unwrap().is_static().unwrap(),
            "this is not a dynamic-splice absence control"
        );
        let dispatch = runtime.materialize(input).unwrap();
        assert_eq!(dispatch.retained_audio_duration_s, None);
        let body: Value =
            serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(body["input"], serde_json::json!(history));
    }
    assert_eq!(calls.compiled.load(Ordering::SeqCst), 2);
    assert_eq!(
        calls.fallback_formatted.load(Ordering::SeqCst),
        0,
        "history body is compiled and dispatched unchanged, only evidence is absent"
    );
}

#[test]
fn responses_audio_cap_presence_transitions_and_authored_limit_precedence() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    for cold_cap in [None, Some(4)] {
        let calls = Arc::new(AudioCompilationCalls::default());
        let runtime = observed_responses_runtime(&calls);
        let mut sink = empty_engine_graph_sink();
        sink.endpoint_runtime = runtime.clone();
        let (mut graph, mut node, store) = audio_program_fixture(
            &[audio_message(&STANDARD.encode(audio_wav_fixture(80)))],
            false,
        );
        node.max_tokens = cold_cap.map(|cap| cap as usize);
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        sink.segments = store;
        let materializer = SegmentItemsMaterializer::new(sink.segments.clone());
        let projected =
            aiperf_workloads::graph::materialize::GraphRequestMaterializer::materialize(
                &materializer,
                &node,
                GraphPrompt::empty(),
            )
            .unwrap();
        assert_eq!(
            projected.max_tokens, node.max_tokens,
            "typed cold projection retains authored cap presence"
        );
        assert_eq!(projected.max_tokens.is_some(), cold_cap.is_some());
        sink.configure_stage(&graph_stage(&graph), None);
        assert_eq!(calls.compiled.load(Ordering::SeqCst), 2);
        let prepared = sink.prepared_metadata.borrow().get("n").unwrap().clone();
        assert_eq!(prepared.compiled_inputs.borrow().len(), 2);
        assert!(
            prepared
                .compiled_inputs
                .borrow()
                .iter()
                .all(|receipt| receipt.has_output_limit == cold_cap.is_some()),
            "actual cold receipts retain the projected cap presence in both phases"
        );
        for cap in [None, Some(1), Some(1024), None] {
            let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, cap);
            assert_eq!(input.turn.max_tokens, cap);
            assert_eq!(
                prepared
                    .compiled_inputs
                    .borrow()
                    .iter()
                    .any(|receipt| receipt.matches(receipt.endpoint, &input)),
                cap.is_some() == cold_cap.is_some(),
                "presence transitions select only an actually matching cold receipt"
            );
            let dispatch = runtime.materialize(input).unwrap();
            assert_eq!(
                dispatch.retained_audio_duration_s,
                (cap.is_some() == cold_cap.is_some()).then_some(0.01)
            );
            let body: Value =
                serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                    .unwrap();
            assert_eq!(
                body.get("max_output_tokens").and_then(Value::as_u64),
                cap.map(u64::from)
            );
            assert_eq!(
                calls.compiled.load(Ordering::SeqCst),
                2,
                "presence miss does not cold-compile at dispatch"
            );
        }
        assert_eq!(calls.fallback_formatted.load(Ordering::SeqCst), 2);
        let other_cap = if cold_cap.is_some() { None } else { Some(17) };
        // Legitimate additional cold binding creates the other presence
        // variant; dispatch itself must never manufacture that binding.
        runtime
            .prepare_program(graph_dispatch_input(
                &sink,
                &graph,
                &node,
                Phase::Profiling,
                other_cap,
            ))
            .unwrap();
        assert_eq!(calls.compiled.load(Ordering::SeqCst), 3);
        for has_limit in [false, true] {
            assert_eq!(
                prepared
                    .compiled_inputs
                    .borrow()
                    .iter()
                    .filter(|receipt| receipt.phase == Phase::Profiling
                        && receipt.has_output_limit == has_limit)
                    .count(),
                1,
                "legitimate cold binding retains exactly one profiling receipt per presence"
            );
        }
        let dispatch = runtime
            .materialize(graph_dispatch_input(
                &sink,
                &graph,
                &node,
                Phase::Profiling,
                other_cap,
            ))
            .unwrap();
        assert_eq!(dispatch.retained_audio_duration_s, Some(0.01));
        assert_eq!(calls.compiled.load(Ordering::SeqCst), 3);
        assert_eq!(calls.fallback_formatted.load(Ordering::SeqCst), 2);

        // Extra-body precedence belongs to the actual endpoint formatter,
        // not the generation-slot binder or the media cache.
        let authored = sink
            .prepared_metadata(
                "n",
                &node,
                &None,
                &Some(Bytes::from_static(br#"{"max_output_tokens":77}"#)),
                &None,
            )
            .unwrap();
        let mut cold = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, Some(4));
        cold.metadata = Some(authored.clone());
        runtime.prepare_program(cold).unwrap();
        let compiled_before = calls.compiled.load(Ordering::SeqCst);
        for cap in [Some(4), Some(1024), Some(u32::MAX)] {
            let mut input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, cap);
            input.metadata = Some(authored.clone());
            let dispatch = runtime.materialize(input).unwrap();
            assert_eq!(dispatch.retained_audio_duration_s, Some(0.01));
            let body: Value =
                serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                    .unwrap();
            assert_eq!(
                body["max_output_tokens"], 77,
                "authored override remains literal, never rebound"
            );
            assert_eq!(calls.compiled.load(Ordering::SeqCst), compiled_before);
        }
    }
}

#[test]
fn responses_audio_held_published_request_keeps_its_owner_across_stage_replacement() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let a = audio_message(&STANDARD.encode(audio_wav_fixture(80)));
    let b = audio_message(&STANDARD.encode(audio_wav_fixture(160)));
    let (mut graph_a, mut node_a, store_a) = audio_program_fixture(std::slice::from_ref(&a), false);
    node_a.max_tokens = Some(4);
    Arc::make_mut(&mut graph_a.nodes).insert("n".into(), node_a.clone().into());
    sink.segments = store_a;
    sink.configure_stage(&graph_stage(&graph_a), None);
    let held = graph_dispatch_input(&sink, &graph_a, &node_a, Phase::Profiling, Some(4));
    assert!(held.prompt.as_ref().unwrap().is_published());
    let held_owner = held.metadata.clone().unwrap();
    let (mut graph_b, mut node_b, store_b) = audio_program_fixture(std::slice::from_ref(&b), false);
    node_b.max_tokens = Some(4);
    Arc::make_mut(&mut graph_b.nodes).insert("n".into(), node_b.clone().into());
    sink.segments = store_b;
    sink.configure_stage(&graph_stage(&graph_b), None);
    let fresh = graph_dispatch_input(&sink, &graph_b, &node_b, Phase::Profiling, Some(4));
    assert!(!Rc::ptr_eq(&held_owner, fresh.metadata.as_ref().unwrap()));
    for (input, expected, duration) in [(held, a, 0.01), (fresh, b, 0.02)] {
        let dispatch = runtime.materialize(input).unwrap();
        assert_eq!(dispatch.retained_audio_duration_s, Some(duration));
        let body: Value =
            serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(body["input"], serde_json::json!([expected]));
    }
    assert_eq!(calls.compiled.load(Ordering::SeqCst), 4);
    assert_eq!(calls.fallback_formatted.load(Ordering::SeqCst), 0);
}

#[test]
fn responses_audio_stage_replacement_and_optional_failure_do_not_invent_evidence() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let calls = Arc::new(AudioCompilationCalls::default());
    let runtime = observed_responses_runtime(&calls);
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let mut previous = None;
    for (samples, deferred) in [(80, false), (160, false), (80, true)] {
        calls.defer.store(deferred, Ordering::SeqCst);
        let (mut graph, mut node, store) = audio_program_fixture(
            &[audio_message(&STANDARD.encode(audio_wav_fixture(samples)))],
            false,
        );
        node.max_tokens = Some(4);
        Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
        sink.segments = store;
        sink.configure_stage(&graph_stage(&graph), None);
        let input = graph_dispatch_input(&sink, &graph, &node, Phase::Profiling, Some(4));
        let prepared = input.metadata.clone().unwrap();
        if let Some(old) = previous.replace(prepared.clone()) {
            assert!(!Rc::ptr_eq(&old, &prepared));
        }
        let dispatch = runtime.materialize(input).unwrap();
        assert_eq!(
            dispatch.retained_audio_duration_s,
            (!deferred).then_some(f64::from(samples) / 8000.0)
        );
        let body: Value =
            serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(
            body["input"].as_array().unwrap().len(),
            1,
            "optional observation failure is not refusal"
        );
    }
    assert_eq!(calls.compiled.load(Ordering::SeqCst), 6);
    assert_eq!(calls.fallback_formatted.load(Ordering::SeqCst), 1);
}

#[test]
fn prepared_graph_audio_metadata_refreshes_with_bound_stage() {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "chat");
    let mut previous = None;
    for (data, duration) in [
        (STANDARD.encode(audio_wav_fixture(80)), Some(0.01)),
        (STANDARD.encode(audio_wav_fixture(160)), Some(0.02)),
        ("https://example.invalid/audio.wav".into(), None),
    ] {
        let (mut graph, node, store) = audio_program_fixture(&[audio_message(&data)], false);
        Arc::make_mut(&mut graph.nodes).insert("n".into(), ExecutableGraphNode::Llm(node.clone()));
        sink.segments = store;
        sink.configure_stage(
            &GraphTracePlan {
                graph,
                trace: aiperf_core::model::graph::model::TraceRecord {
                    id: "audio".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            },
            None,
        );
        let prepared = sink
            .prepared_metadata("n", &node, &None, &None, &None)
            .unwrap();
        assert_eq!(prepared.audio_duration_s.get(), duration);
        if let Some(old) = previous.replace(prepared.clone()) {
            assert!(
                !Rc::ptr_eq(&old, &prepared),
                "same node id must not retain stale media facts"
            );
        }
        for _ in 0..3 {
            let reused = sink
                .prepared_metadata("n", &node, &None, &None, &None)
                .unwrap();
            assert!(Rc::ptr_eq(&prepared, &reused));
            assert_eq!(reused.audio_duration_s.get(), duration);
        }
    }
}

#[test]
fn a_text_only_prompt_program_reports_a_known_zero_image_count() {
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"text"}"#))
        .unwrap();
    let mut builder = ProgramBuilder::default();
    let mut node = empty_node();
    node.program = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, handle).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    assert_eq!(
        node_known_image_count(&graph, &node),
        Some(0),
        "a compiled text-only program without raw provenance carries no images"
    );
}

#[test]
fn an_authored_raw_message_array_falls_back_to_parsing_the_body() {
    // Compiled authored objects retain their raw-rendering provenance;
    // image accounting still defers to the endpoint until program counts land.
    let mut node = empty_node();
    node.request =
        Some(aiperf_core::model::graph::model::LlmRequestSpec::raw_messages(None, None, None));
    assert_eq!(node_known_image_count(&GraphRecord::default(), &node), None);
}

fn hello_program_prompt() -> GraphPrompt {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"hello"}"#))
        .unwrap();
    let mut builder = ProgramBuilder::default();
    let mut node = empty_node();
    node.program = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, handle).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    SegmentItemsMaterializer::new(Arc::new(
        store.freeze().expect("fixture content store freezes"),
    ))
    .build(&graph, &node, BTreeMap::new())
    .unwrap()
}

/// A one-message program whose leading wire is an authored `system` item, so a
/// dialect that hoists or merges a leading system message takes the whole-body
/// formatter instead of a reusable envelope.
fn system_leading_program_prompt() -> GraphPrompt {
    system_leading_program_prompt_with(br#"{"role":"system","content":"authored policy"}"#)
}

fn system_leading_program_prompt_with(message: &'static [u8]) -> GraphPrompt {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let mut store = LayeredSegmentBuilder::new();
    let handle = store.intern_raw(Bytes::from_static(message)).unwrap();
    let mut builder = ProgramBuilder::default();
    let mut node = empty_node();
    node.program = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, handle).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    SegmentItemsMaterializer::new(Arc::new(
        store.freeze().expect("fixture content store freezes"),
    ))
    .build(&graph, &node, BTreeMap::new())
    .unwrap()
}

#[test]
fn recorded_raw_provenance_routes_messages_through_turn_raw_messages() {
    let turn = materialized_graph_messages_turn(
        "recorded-llm",
        &hello_program_prompt(),
        false,
        false,
        None,
        CacheBustTarget::None,
    )
    .expect("recorded messages form a Turn");

    assert_eq!(
        turn.raw_messages,
        Some(vec![serde_json::json!({
            "role": "user",
            "content": "hello"
        })])
    );
    assert!(turn.lowered.is_none());
}

/// A role-bearing replay-unsafe item (reasoning) is omitted when the
/// selected dialect filters, while the retained message keeps its
/// original wire bytes; without the dialect's filter policy both wires
/// are retained verbatim. Covers the raw fallback used by the Responses
/// static-compile and dispatch paths.
#[test]
fn raw_program_replay_filter_omits_unsafe_items_and_keeps_exact_wires() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let retained = r#"{"role":"user","content":"keep 1e2"}"#;
    let unsafe_item = r#"{"role":"assistant","type":"reasoning","content":"opaque"}"#;
    let mut store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::default();
    let items: Vec<_> = [retained, unsafe_item]
        .iter()
        .map(|wire| {
            let handle = store
                .intern_raw(Bytes::from_static(wire.as_bytes()))
                .unwrap();
            PromptItem::Seg(ByteView::new(&store, handle).unwrap())
        })
        .collect();
    let mut node = empty_node();
    node.program = builder.node(None, &items, 0, 0, &store).unwrap();
    let graph = GraphRecord {
        nodes: BTreeMap::from([("n".into(), node.clone().into())]).into(),
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    let prompt = SegmentItemsMaterializer::new(Arc::new(
        store.freeze().expect("fixture content store freezes"),
    ))
    .build(&graph, &node, BTreeMap::new())
    .unwrap();
    let filtered =
        materialized_graph_messages_turn("n", &prompt, true, true, None, CacheBustTarget::None)
            .unwrap();
    let lowered = filtered.lowered.expect("filtered raw turn lowers wires");
    assert_eq!(lowered.len(), 1, "the reasoning item must be omitted");
    assert_eq!(lowered[0].as_ref(), retained.as_bytes());
    assert!(filtered.raw_messages.is_none());
    let unfiltered =
        materialized_graph_messages_turn("n", &prompt, true, false, None, CacheBustTarget::None)
            .unwrap();
    let all = unfiltered
        .lowered
        .expect("unfiltered raw turn lowers wires");
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].as_ref(), retained.as_bytes());
    assert_eq!(all[1].as_ref(), unsafe_item.as_bytes());
}

#[test]
fn ordinary_program_prompt_retains_exact_message_bytes() {
    let prompt = hello_program_prompt();
    assert_eq!(
        prompt.message_array().unwrap(),
        Bytes::from_static(br#"[{"role":"user","content":"hello"}]"#)
    );
    assert_eq!(prompt.counts().unwrap().messages, 1);
}

#[test]
fn a_splice_falls_back_because_a_seeded_channel_can_carry_media() {
    // `channel_value` seeds a messages-typed channel from a trace's authored
    // `initial_state` verbatim, so `@messages` can splice in `image_url`
    // parts. A splice of a reply would be text-only, but the prompt program
    // alone cannot tell the two apart.
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
        aiperf_core::segment_store::program::SpliceKey,
    };
    let mut builder = ProgramBuilder::default();
    let mut node = empty_node();
    node.program = builder
        .node(
            None,
            &[PromptItem::Splice(SpliceKey(0))],
            0,
            0,
            &LayeredSegmentBuilder::new(),
        )
        .unwrap();
    let graph = GraphRecord {
        programs: builder.finish(),
        program_channels: Arc::new(vec!["messages".into()]),
        ..GraphRecord::default()
    };
    assert_eq!(node_known_image_count(&graph, &node), None);
}

#[derive(Debug)]
struct PreparedOnlyChatFactory;

impl EndpointFactory for PreparedOnlyChatFactory {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        Endpoint::descriptor(&ChatEndpoint)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        EndpointFactory::prepare(
            &StatelessEndpointFactory::new(ChatEndpoint, EndpointType::Chat),
            config,
        )
    }
}

#[test]
fn prepared_graph_textless_input_remains_absent_in_raw_record() {
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("responses").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    streaming: false,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        Some(RecordTokenAccounting::endpoint(
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            false,
        )),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = factory
        .prepare_worker(clock.clone(), 0, "fixture-model")
        .unwrap();
    let dispatch = runtime
        .materialize(GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "fixture-model".into(),
            Turn {
                raw_messages: Some(vec![serde_json::json!({
                    "role": "user", "content": [{
                        "type": "input_image", "image_url": "https://example.invalid/image.png"
                    }]
                })]),
                max_tokens: Some(2),
                ..Turn::default()
            },
            false,
            2,
            "image-only".into(),
            Phase::Profiling,
        ))
        .unwrap();
    let wire: Value =
        serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
            .unwrap();
    assert_eq!(
        wire["input"][0]["content"][0]["image_url"],
        "https://example.invalid/image.png"
    );
    assert_eq!(dispatch.input_tokens, None);
    let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    let uuid = dispatch.request.uuid;
    observer.register_metadata(
        uuid,
        RequestMetricMetadata {
            client_input_tokens: Some(dispatch.input_tokens),
            ..RequestMetricMetadata::default()
        },
    );
    observer.on_arrival(uuid, 0, dispatch.request.input_length, 2);
    observer.on_admit(uuid, 0, 0);
    observer.on_output_tokens(uuid, 1, 2);
    clock.advance_to(10);
    observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
    let collection = observer.finish_with_records();
    let record = &collection.records[0].1;
    assert_eq!(record.tokens.input, None);
    assert_eq!(record.tokens.client_input, None);
    assert_eq!(record.tokens.output, Some(2));
    let raw = serde_json::to_value(record).unwrap();
    assert!(raw["tokens"]["input"].is_null());
    assert!(raw["tokens"]["client_input"].is_null());
}

#[test]
fn raw_program_non_chat_retains_structural_dialect_conversion() {
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("responses").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "m")
        .unwrap();
    let prompt = hello_program_prompt();
    let turn =
        materialized_graph_messages_turn("n", &prompt, false, false, None, CacheBustTarget::None)
            .unwrap();
    let baseline = runtime
        .materialize(GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "m".into(),
            turn,
            false,
            2,
            "trace".into(),
            Phase::Profiling,
        ))
        .unwrap();
    let mut input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn::default(),
        false,
        2,
        "trace".into(),
        Phase::Profiling,
    )
    .with_program_prompt(Some(prompt));
    input.raw_program = true;
    let converted = runtime.materialize(input).unwrap();
    assert!(!matches!(
        converted.request.body.as_ref(),
        Some(RequestBody::Views(_))
    ));
    assert_eq!(
        converted.request.body.as_ref().unwrap().to_wire().unwrap(),
        baseline.request.body.as_ref().unwrap().to_wire().unwrap()
    );
}

#[test]
fn graph_dispatch_policy_tracks_selected_prepared_binding_in_both_phases() {
    let cases = [
        ("default", "chat", Some(MessageProgramPolicy::Chat)),
        ("kserve", "kserve_chat", Some(MessageProgramPolicy::Chat)),
        (
            "responses",
            "responses",
            Some(MessageProgramPolicy::Responses),
        ),
        ("messages", "messages", Some(MessageProgramPolicy::Messages)),
        ("completion", "completions", None),
    ];
    let profiles = cases
        .iter()
        .map(|(profile, endpoint, _)| {
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: (*profile).into(),
                endpoint_id: EndpointId::new(*endpoint).unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }
        })
        .collect();
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(profiles),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "m")
        .unwrap();
    for phase in [Phase::Warmup, Phase::Profiling, Phase::Warmup] {
        for (profile, endpoint, policy) in cases {
            let mut input = GraphEndpointRequest::new(
                uuid::Uuid::new_v4(),
                "m".into(),
                Turn {
                    max_tokens: Some(4),
                    ..Turn::default()
                },
                false,
                4,
                "selected-policy".into(),
                phase,
            )
            .with_program_prompt(Some(hello_program_prompt()));
            input.selector = Some(profile.into());
            input.raw_program = true;
            let dispatch = runtime.materialize(input).unwrap();
            let PreparedEndpointBinding::Prepared(reference) = dispatch.endpoint;
            assert_eq!(reference.endpoint_id.as_str(), endpoint);
            assert_eq!(
                dispatch.message_program_policy, policy,
                "{profile}/{phase:?}"
            );
        }
    }
}

#[test]
fn prepared_kserve_chat_retains_static_wav_in_both_phases() {
    use aiperf_core::endpoints::registry::MessageProgramPolicy;
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint_id = EndpointId::new("kserve_chat").unwrap();
    let config = RawEndpointConfig {
        urls: vec!["http://127.0.0.1:1".into()],
        ..RawEndpointConfig::default()
    };
    let endpoint = registry.prepare(&endpoint_id, config.clone()).unwrap();
    assert_eq!(
        endpoint.message_program_policy(),
        Some(MessageProgramPolicy::Chat)
    );
    assert_eq!(endpoint.descriptor().id, "kserve_chat");
    assert_eq!(
        endpoint.descriptor().endpoint_path,
        Some("/openai/v1/chat/completions")
    );
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        registry,
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id,
                config,
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "m")
        .unwrap();
    let wav = audio_wav_fixture(80);
    let message = audio_message(&STANDARD.encode(&wav));
    let (graph, node, store) = audio_program_fixture(std::slice::from_ref(&message), false);
    let duration = node_measured_audio_duration(&graph, &node, store.as_ref()).unwrap();
    assert_eq!(duration, 0.01);
    let prompt = SegmentItemsMaterializer::new(store)
        .build(&graph, &node, BTreeMap::new())
        .unwrap();
    for phase in [Phase::Warmup, Phase::Profiling] {
        let mut input = GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "m".into(),
            Turn {
                max_tokens: Some(4),
                ..Turn::default()
            },
            false,
            4,
            "held-wav".into(),
            phase,
        )
        .with_program_prompt(Some(prompt.clone()));
        input.raw_program = true;
        let dispatch = runtime.materialize(input).unwrap();
        let PreparedEndpointBinding::Prepared(reference) = dispatch.endpoint;
        assert_eq!(reference.endpoint_id.as_str(), "kserve_chat");
        let payload: Value =
            serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(payload["messages"], serde_json::json!([message]));
        let retained = STANDARD
            .decode(
                payload["messages"][0]["content"][1]["input_audio"]["data"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(retained, wav);
        assert_eq!(
            aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&retained)
                .unwrap(),
            duration
        );
    }
}

#[test]
fn prepared_program_runtime_reuses_static_metadata_across_generation_caps() {
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "m")
        .unwrap();
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let mut store = LayeredSegmentBuilder::new();
    let tools = store
        .intern_raw(Bytes::from_static(
            br#"[{"type":"function","function":{"name":"bash"}}]"#,
        ))
        .unwrap();
    let body = store
        .intern_raw(Bytes::from_static(br#"{"temperature":0.7}"#))
        .unwrap();
    let mut node = empty_node();
    node.request = Some(aiperf_core::model::graph::model::LlmRequestSpec::new(
        Some(tools),
        Some("m".into()),
        Some(body),
    ));
    node.max_tokens = Some(1);
    node.streaming = false;
    sink.segments = Arc::new(store.freeze().expect("fixture content store freezes"));
    sink.nodes.borrow_mut().insert(
        "n".into(),
        BoundGraphNode {
            node: Rc::new(node),
            known_image_count: Some(0),
            spliced_replies: Rc::from(Vec::new()),
        },
    );
    let graph = GraphRecord {
        nodes: Arc::new(
            sink.nodes
                .borrow()
                .iter()
                .map(|(id, bound)| (id.clone(), bound.node.as_ref().clone().into()))
                .collect(),
        ),
        ..GraphRecord::default()
    };
    sink.prepare_static_requests(&graph);
    let prepared = sink.prepared_metadata.borrow().get("n").unwrap().clone();
    let admitted = prepared
        .envelopes
        .get_or_compile(
            program_envelopes::EnvelopeKey {
                endpoint: EndpointKey::from_index(0),
                is_warmup: false,
                carries_host_system: false,
            },
            "m",
            true,
            || panic!("admission did not prepare envelope"),
        )
        .unwrap()
        .unwrap();
    let prompt = hello_program_prompt();
    let mut cached = Some(admitted);
    let mut cached_phase = Phase::Profiling;
    for (phase, cap) in [Phase::Profiling, Phase::Warmup]
        .into_iter()
        .flat_map(|phase| [1, 10, 1024, u32::MAX].map(|cap| (phase, cap)))
    {
        if phase != cached_phase {
            cached = None;
            cached_phase = phase;
        }
        let mut request = GraphEndpointRequest::new(
            uuid::Uuid::new_v4(),
            "m".into(),
            Turn {
                model: Some("m".into()),
                max_tokens: Some(cap),
                ..Turn::default()
            },
            false,
            cap as usize,
            "trace".into(),
            phase,
        )
        .with_program_prompt(Some(prompt.clone()));
        request.metadata = Some(prepared.clone());
        let dispatch = runtime.materialize(request).unwrap();
        assert!(matches!(
            dispatch.request.body.as_ref(),
            Some(RequestBody::Views(_))
        ));
        let body: Value =
            serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        assert_eq!(body["max_completion_tokens"], cap);
        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["tools"][0]["function"]["name"], "bash");
        assert_eq!(body["messages"][0]["content"], "hello");
        let PreparedEndpointBinding::Prepared(reference) = dispatch.endpoint;
        let envelope = prepared
            .envelopes
            .get_or_compile(
                program_envelopes::EnvelopeKey {
                    endpoint: reference.key,
                    is_warmup: phase == Phase::Warmup,
                    carries_host_system: false,
                },
                "m",
                true,
                || panic!("envelope was not retained"),
            )
            .unwrap()
            .unwrap();
        if let Some(previous) = cached.as_ref() {
            assert!(Rc::ptr_eq(previous, &envelope));
        }
        cached = Some(envelope);
    }
}

/// A worker runtime and one admitted node whose request carries tools and an
/// extra body, so its envelope spec is shared across firings. The caller
/// supplies the program prompt and host system message per request.
fn host_system_envelope_runtime(
    dialect: &str,
) -> (Rc<dyn GraphEndpointRuntime>, Rc<PreparedNodeMetadata>) {
    host_system_envelope_runtime_with_separator(
        dialect,
        aiperf_core::endpoints::SystemPromptListSeparator::default(),
    )
}

fn host_system_envelope_runtime_with_separator(
    dialect: &str,
    separator: aiperf_core::endpoints::SystemPromptListSeparator,
) -> (Rc<dyn GraphEndpointRuntime>, Rc<PreparedNodeMetadata>) {
    use aiperf_core::model::graph::model::LlmRequestSpec;

    let runtime = graph_endpoint_runtime_with_separator(
        EndpointRegistry::builtin().unwrap(),
        dialect,
        separator,
    );
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    let mut store = LayeredSegmentBuilder::new();
    let tools = store
        .intern_raw(Bytes::from_static(
            br#"[{"type":"function","function":{"name":"bash"}}]"#,
        ))
        .unwrap();
    let body = store
        .intern_raw(Bytes::from_static(br#"{"temperature":0.7}"#))
        .unwrap();
    let mut node = empty_node();
    node.request = Some(LlmRequestSpec::new(
        Some(tools),
        Some("m".into()),
        Some(body),
    ));
    node.max_tokens = Some(1);
    node.streaming = false;
    sink.segments = Arc::new(store.freeze().expect("fixture content store freezes"));
    sink.nodes.borrow_mut().insert(
        "n".into(),
        BoundGraphNode {
            node: Rc::new(node),
            known_image_count: Some(0),
            spliced_replies: Rc::from(Vec::new()),
        },
    );
    let graph = GraphRecord {
        nodes: Arc::new(
            sink.nodes
                .borrow()
                .iter()
                .map(|(id, bound)| (id.clone(), bound.node.as_ref().clone().into()))
                .collect(),
        ),
        ..GraphRecord::default()
    };
    sink.prepare_static_requests(&graph);
    let prepared = sink.prepared_metadata.borrow().get("n").unwrap().clone();
    (runtime, prepared)
}

/// Materialize one request against the shared admitted node and return the
/// serialized wire body.
fn host_system_body(
    runtime: &Rc<dyn GraphEndpointRuntime>,
    prepared: &Rc<PreparedNodeMetadata>,
    prompt: GraphPrompt,
    phase: Phase,
) -> Value {
    let mut request = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn {
            model: Some("m".into()),
            max_tokens: Some(1),
            ..Turn::default()
        },
        false,
        1,
        "trace".into(),
        phase,
    )
    .with_program_prompt(Some(prompt));
    request.metadata = Some(prepared.clone());
    request.system_message = Some(Arc::from("host policy"));
    let dispatch = runtime.materialize(request).unwrap();
    serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap()).unwrap()
}

/// Materialize one request against the shared admitted node with no host
/// prompt, so only the program prompt can drive the system placement.
fn body_without_host_prompt(
    runtime: &Rc<dyn GraphEndpointRuntime>,
    prepared: &Rc<PreparedNodeMetadata>,
    prompt: GraphPrompt,
    phase: Phase,
) -> Value {
    let mut request = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn {
            model: Some("m".into()),
            max_tokens: Some(1),
            ..Turn::default()
        },
        false,
        1,
        "trace".into(),
        phase,
    )
    .with_program_prompt(Some(prompt));
    request.metadata = Some(prepared.clone());
    let dispatch = runtime.materialize(request).unwrap();
    serde_json::from_slice(&dispatch.request.body.as_ref().unwrap().to_wire().unwrap()).unwrap()
}

/// Admission compiles and caches an envelope while a non-static program's
/// prompt is still unknown, so nothing hoists. At request time the same node's
/// authored leading `system` item must still be hoisted into the Messages
/// `system` field: reusing the cached envelope would put a `system` role inside
/// `messages`, which the Messages API rejects.
#[test]
fn messages_hoists_an_authored_leading_system_on_a_cached_admission_envelope() {
    let (runtime, prepared) = host_system_envelope_runtime("messages");
    let body = body_without_host_prompt(
        &runtime,
        &prepared,
        system_leading_program_prompt(),
        Phase::Profiling,
    );
    eprintln!(
        "AIPERF_MESSAGES_HOIST {}",
        serde_json::to_string(&body).unwrap()
    );
    assert!(
        body.get("system").is_some(),
        "the authored system item belongs in the Messages system field: {body}"
    );
    let messages = body["messages"]
        .as_array()
        .expect("the Messages payload carries a messages array");
    assert!(
        !messages.iter().any(|message| message["role"] == "system"),
        "a system role inside messages is rejected by the Messages API: {body}"
    );
}

/// A Responses node whose prompt does not lead with system folds the host
/// prompt into the reusable envelope's `instructions`. A later node that shares
/// the same `(tools, system, extra-body)` spec but whose prompt *does* lead
/// with system must not reuse that envelope: it formats the whole body, which
/// merges the host prompt into the authored leading item. Sharing the envelope
/// would ship the prompt twice.
#[test]
fn responses_envelope_cache_does_not_share_a_host_system_fold() {
    assert!(
        !hello_program_prompt().leads_with_role("system").unwrap(),
        "the user-first fixture must not lead with system"
    );
    assert!(
        system_leading_program_prompt()
            .leads_with_role("system")
            .unwrap(),
        "the system-first fixture must lead with system"
    );
    let (runtime, prepared) = host_system_envelope_runtime("responses");

    // Order matters: the user-first node compiles the envelope first.
    let user_first = host_system_body(
        &runtime,
        &prepared,
        hello_program_prompt(),
        Phase::Profiling,
    );
    assert_eq!(
        user_first["instructions"], "host policy",
        "a non-leading-system Responses node carries the prompt in instructions: {user_first}"
    );

    let system_first = host_system_body(
        &runtime,
        &prepared,
        system_leading_program_prompt(),
        Phase::Profiling,
    );
    assert!(
        system_first.get("instructions").is_none(),
        "a leading-system Responses node must not reuse an envelope that already carries \
         instructions: {system_first}"
    );
    let input = system_first["input"]
        .as_array()
        .expect("the Responses payload carries an input array");
    let system_items: Vec<&Value> = input
        .iter()
        .filter(|item| item["role"] == "system")
        .collect();
    assert_eq!(
        system_items.len(),
        1,
        "the host prompt must appear exactly once: {system_first}"
    );
    assert_eq!(
        system_items[0]["content"], "host policy\n\nauthored policy",
        "the host prompt merges into the authored leading system item: {system_first}"
    );
}

/// A leading-system Responses node on a fresh runtime (no cached envelope)
/// takes the whole-body formatter, which merges the host prompt into the
/// authored leading item.
#[test]
fn responses_whole_body_merges_the_host_prompt_into_the_leading_item() {
    let (runtime, prepared) = host_system_envelope_runtime("responses");
    let body = host_system_body(
        &runtime,
        &prepared,
        system_leading_program_prompt(),
        Phase::Profiling,
    );
    assert_eq!(
        body["input"][0]["content"], "host policy\n\nauthored policy",
        "the whole-body formatter merges the host prompt: {body}"
    );
}

/// Messages keeps the verbatim prompt in its own `system` field rather than in
/// the message array.
#[test]
fn messages_envelope_carries_the_host_system_prompt_in_system() {
    let (runtime, prepared) = host_system_envelope_runtime("messages");
    let body = host_system_body(
        &runtime,
        &prepared,
        hello_program_prompt(),
        Phase::Profiling,
    );
    assert_eq!(body["system"], "host policy", "{body}");
    let messages = body["messages"]
        .as_array()
        .expect("the Messages payload carries a messages array");
    assert!(
        !messages.iter().any(|message| message["role"] == "system"),
        "the system prompt is not duplicated into the message array: {body}"
    );
}

/// Chat folds the host prompt into the authored leading system item, and the
/// separator is `SYSTEM_PROMPT_JOIN_SEP` (`\n\n`) in every phase.
#[test]
fn chat_merge_into_leading_uses_the_same_separator_in_every_phase() {
    let (runtime, prepared) = host_system_envelope_runtime("chat");
    let warmup = host_system_body(
        &runtime,
        &prepared,
        system_leading_program_prompt(),
        Phase::Warmup,
    );
    assert_eq!(
        warmup["messages"][0]["content"], "host policy\n\nauthored policy",
        "warmup merges with a blank line: {warmup}"
    );
    let profiling = host_system_body(
        &runtime,
        &prepared,
        system_leading_program_prompt(),
        Phase::Profiling,
    );
    assert_eq!(
        profiling["messages"][0]["content"], "host policy\n\nauthored policy",
        "profiling merges with a blank line: {profiling}"
    );
}

/// A list-shaped leading system message gains the host prompt as its own text
/// part: upstream appends `SYSTEM_PROMPT_JOIN_SEP`, the AgentPerf v2 (AA fork)
/// endpoint configuration inserts it unchanged.
#[test]
fn chat_list_shaped_leading_system_part_follows_the_scenario_separator() {
    use aiperf_core::endpoints::SystemPromptListSeparator;
    const LIST: &[u8] =
        br#"{"role":"system","content":[{"type":"text","text":"authored policy"}]}"#;
    for (separator, leading) in [
        (SystemPromptListSeparator::JoinSeparator, "host policy\n\n"),
        (SystemPromptListSeparator::None, "host policy"),
    ] {
        let (runtime, prepared) = host_system_envelope_runtime_with_separator("chat", separator);
        for phase in [Phase::Warmup, Phase::Profiling] {
            let body = host_system_body(
                &runtime,
                &prepared,
                system_leading_program_prompt_with(LIST),
                phase,
            );
            assert_eq!(
                body["messages"][0]["content"],
                serde_json::json!([
                    {"type": "text", "text": leading},
                    {"type": "text", "text": "authored policy"},
                ]),
                "{separator:?} {phase:?}: {body}"
            );
        }
    }
}

/// The bound-node map hands out one shared node owner per id, and a request
/// materialized through that shared binding is byte-identical to one built
/// from an independently owned copy of the same node. Sharing must not
/// change emitted request bytes, nor mutate the authored node.
#[test]
fn shared_bound_node_materializes_identical_request_bytes() {
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "chat");
    let mut store = LayeredSegmentBuilder::new();
    let tools = store
        .intern_raw(Bytes::from_static(
            br#"[{"type":"function","function":{"name":"bash"}}]"#,
        ))
        .unwrap();
    let extra_body = store
        .intern_raw(Bytes::from_static(br#"{"temperature":0.7}"#))
        .unwrap();
    let headers = store
        .intern_raw(Bytes::from_static(br#"{"x-static":"1"}"#))
        .unwrap();
    let message = store
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"hello"}"#))
        .unwrap();
    let mut builder = ProgramBuilder::default();
    let program = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, message).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let mut node = empty_node();
    node.program = program;
    node.request = Some(aiperf_core::model::graph::model::LlmRequestSpec::new(
        Some(tools),
        Some("m".into()),
        Some(extra_body),
    ));
    node.max_tokens = Some(1);
    node.streaming = false;
    node.metadata
        .insert("model".into(), Value::String("m".into()));
    node.metadata
        .insert("extra_headers_handle".into(), Value::from(headers.raw()));
    let mut graph = GraphRecord {
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    Arc::make_mut(&mut graph.nodes).insert("n".into(), node.clone().into());
    let mut sink = empty_engine_graph_sink();
    sink.endpoint_runtime = runtime.clone();
    sink.segments = Arc::new(store.freeze().expect("fixture content store freezes"));
    sink.configure_stage(&graph_stage(&graph), None);
    let first = sink.nodes.borrow().get("n").unwrap().node.clone();
    let second = sink.nodes.borrow().get("n").unwrap().node.clone();
    assert!(
        Rc::ptr_eq(&first, &second),
        "the bound map shares one node owner per id"
    );
    let body_of = |node: &LlmNode| {
        let input = graph_dispatch_input(&sink, &graph, node, Phase::Profiling, Some(8));
        runtime
            .materialize(input)
            .unwrap()
            .request
            .body
            .as_ref()
            .unwrap()
            .to_wire()
            .unwrap()
            .to_vec()
    };
    let shared = body_of(&first);
    let independent = body_of(&node);
    assert_eq!(shared, independent);
    let rendered: Value = serde_json::from_slice(&shared).unwrap();
    assert_eq!(rendered["temperature"], 0.7);
    assert_eq!(rendered["tools"][0]["function"]["name"], "bash");
    assert_eq!(rendered["messages"][0]["content"], "hello");
    assert_eq!(
        sink.nodes.borrow().get("n").unwrap().node.metadata,
        node.metadata,
        "a dispatch never mutates the shared authored node"
    );
}

#[test]
fn prepared_graph_runtime_does_not_require_endpoint_adapter() {
    let mut registry = EndpointRegistryBuilder::new();
    registry.register_factory(PreparedOnlyChatFactory).unwrap();
    let registry = registry.freeze();
    assert!(
        registry
            .legacy_endpoint(&EndpointId::new("chat").unwrap())
            .is_err()
    );

    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        registry,
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model")
        .unwrap();
    assert_eq!(runtime.transport_label(), "http");
    let dispatch = runtime
        .materialize(GraphEndpointRequest {
            uuid: Uuid::new_v4(),
            selector: None,
            model: "fixture-model".into(),
            system_message: None,
            prompt: None,
            current_turn_messages: None,
            raw_program: false,
            streaming_source: false,
            metadata: None,
            turn: Turn {
                raw_messages: Some(vec![serde_json::json!({
                    "role": "user",
                    "content": "hello"
                })]),
                max_tokens: Some(1),
                ..Turn::default()
            },
            streaming: true,
            authored_input_tokens: Some(4),
            max_output_tokens: 1,
            extra_headers: None,
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            trace_id: "trace-1".into(),
            is_final_turn: true,
            cancel_after_ns: None,
            session_num: 0,
            phase: Phase::Profiling,
            known_image_count: Some(0),
            media_uuid_digest: None,
        })
        .unwrap();
    assert_eq!(dispatch.input_tokens, Some(4));
    assert_eq!(dispatch.request.image_count, Some(0));
    let aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(reference) =
        dispatch.endpoint;
    assert_eq!(reference.endpoint_id.as_str(), "chat");
    assert_eq!(reference.key.index(), 1);
}

/// Graph node materialization never consults token accounting: a node
/// carries its authored length, and the sent body is counted only after
/// the response. Every tokenizer reachable from the runtime is a tripwire.
#[test]
fn graph_materialization_never_tokenizes_before_send() {
    let tripwire: Arc<dyn aiperf_core::model::exchange::TextTokenizer> =
        Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer);
    let mut registry = EndpointRegistryBuilder::new();
    registry.register_factory(PreparedOnlyChatFactory).unwrap();
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        registry.freeze(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:1".into()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        Some(RecordTokenAccounting::endpoint(tripwire, true)),
        Arc::new(crate::request::http_execution::HttpNativeExecution::new(
            Arc::new(crate::request::turn_execution::HttpExecutionFactory),
        )),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model")
        .unwrap();
    for authored_input_tokens in [0, 7] {
        let dispatch = runtime
            .materialize(GraphEndpointRequest {
                uuid: Uuid::new_v4(),
                selector: None,
                model: "fixture-model".into(),
                system_message: None,
                prompt: None,
                current_turn_messages: None,
                raw_program: false,
                streaming_source: false,
                metadata: None,
                turn: Turn {
                    raw_messages: Some(vec![serde_json::json!({
                        "role": "user",
                        "content": "hello there"
                    })]),
                    max_tokens: Some(1),
                    ..Turn::default()
                },
                streaming: true,
                authored_input_tokens: Some(authored_input_tokens),
                max_output_tokens: 1,
                extra_headers: None,
                parameters: Default::default(),
                trace_id: "trace-tripwire".into(),
                is_final_turn: true,
                cancel_after_ns: None,
                session_num: 0,
                phase: Phase::Profiling,
                known_image_count: None,
                media_uuid_digest: None,
            })
            .unwrap();
        assert_eq!(dispatch.input_tokens, Some(authored_input_tokens));
        assert_eq!(
            dispatch.request.input_length,
            authored_input_tokens as usize
        );
    }
}

#[cfg(feature = "grpc")]
#[test]
fn prepared_graph_runtime_builds_a_grpc_dispatcher_when_selected() {
    // A gRPC-bindable endpoint (kserve v2 infer) prepares over the gRPC arm:
    // `prepare_worker` succeeds only because a real GrpcTransportSink with
    // dense gRPC bindings was assembled — the HTTP arm never touches the
    // gRPC binding registry. The `kind()` probe confirms it downcast-free.
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("kserve_v2_infer").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["grpc://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::grpc_execution::GrpcNativeExecution::new()),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model")
        .unwrap();
    assert_eq!(runtime.transport_label(), "grpc");
}

#[cfg(feature = "grpc")]
#[test]
fn prepared_graph_grpc_runtime_materializes_endpoint_owned_operations() {
    // Each currently supported gRPC family reaches the graph dispatcher as
    // an endpoint-owned byte operation. The shared graph runtime neither
    // names provider request types nor falls back to an HTTP request body.
    for endpoint_id in [
        "kserve_v2_infer",
        "riva_tts",
        "sglang_runtime_v1_text_generate",
    ] {
        let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
            EndpointRegistry::builtin().unwrap(),
            Arc::new(vec![
                aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                    profile_id: "default".into(),
                    endpoint_id: EndpointId::new(endpoint_id).unwrap(),
                    config: RawEndpointConfig {
                        urls: vec!["grpc://127.0.0.1:1".into()],
                        streaming: true,
                        extra: (endpoint_id == "sglang_runtime_v1_text_generate").then(|| {
                            serde_json::Map::from_iter([(
                                "stream_output_mode".into(),
                                Value::String("incremental".into()),
                            )])
                        }),
                        ..RawEndpointConfig::default()
                    },
                    connection_reuse: ConnectionReuseStrategy::Pooled,
                    client: Default::default(),
                    session_header: None,
                },
            ]),
            authored_accounting(),
            Arc::new(crate::request::grpc_execution::GrpcNativeExecution::new()),
            None,
            GraphCaptureSwitches::default(),
        )
        .unwrap();
        let runtime = factory
            .prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model")
            .unwrap();
        let uuid =
            request_identity::NodeRequestIdentities::new(request_identity::worker_scope(7, 2, 0))
                .mint("trace-1", endpoint_id)
                .unwrap();
        let dispatch = runtime
            .materialize(GraphEndpointRequest {
                uuid,
                selector: None,
                model: "fixture-model".into(),
                system_message: None,
                prompt: None,
                current_turn_messages: None,
                raw_program: false,
                streaming_source: false,
                metadata: None,
                turn: Turn {
                    texts: vec![Media::new(vec!["hello".into()])],
                    max_tokens: Some(1),
                    ..Turn::default()
                },
                streaming: true,
                authored_input_tokens: Some(4),
                max_output_tokens: 1,
                extra_headers: None,
                parameters: aiperf_core::model::exchange::query::QueryParams::new(),
                trace_id: "trace-1".into(),
                is_final_turn: true,
                cancel_after_ns: None,
                session_num: 0,
                phase: Phase::Profiling,
                known_image_count: Some(0),
                media_uuid_digest: None,
            })
            .unwrap();
        assert_eq!(dispatch.request.uuid, uuid);
        let operation = dispatch
            .grpc_operation
            .expect("endpoint-owned gRPC operation");
        if endpoint_id == "sglang_runtime_v1_text_generate" || endpoint_id == "kserve_v2_infer" {
            let (application, _, _, _) = operation.into_parts();
            let uuid = uuid.to_string();
            assert!(
                application.messages().iter().any(|message| message
                    .windows(uuid.len())
                    .any(|part| part == uuid.as_bytes())),
                "{endpoint_id} must encode the minted UUID in its typed provider request"
            );
        }
    }
}

#[cfg(feature = "grpc")]
#[test]
fn prepared_graph_grpc_runtime_rejects_unsupported_operation_mode() {
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("sglang_runtime_v1_text_generate").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["grpc://127.0.0.1:1".into()],
                    streaming: true,
                    extra: Some(serde_json::Map::from_iter([(
                        "stream_output_mode".into(),
                        Value::String("incremental".into()),
                    )])),
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::grpc_execution::GrpcNativeExecution::new()),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let runtime = factory
        .prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model")
        .unwrap();
    let Err(error) = runtime.materialize(GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "fixture-model".into(),
        Turn::default(),
        false,
        1,
        "trace-1".into(),
        Phase::Profiling,
    )) else {
        panic!("streaming-only SGLang operation accepted a unary graph node")
    };
    assert!(format!("{error:#}").contains("unary gRPC mode"));
}

#[cfg(feature = "grpc")]
#[test]
fn prepared_graph_grpc_runtime_rejects_endpoints_without_a_grpc_operation() {
    // Negative control proving preparation checks endpoint-owned gRPC
    // capability: the standard `chat` endpoint has no byte-native gRPC
    // operation, so the gRPC arm must fail before graph-node materialization
    // (the HTTP arm would accept it).
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["grpc://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::grpc_execution::GrpcNativeExecution::new()),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let Err(error) = factory.prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model") else {
        panic!("gRPC graph runtime accepted an endpoint with no gRPC operation")
    };
    let rendered = format!("{error:#}").to_ascii_lowercase();
    assert!(
        rendered.contains("grpc") || rendered.contains("operation"),
        "unexpected error building gRPC graph runtime: {error:#}"
    );
}

#[cfg(feature = "grpc")]
#[test]
fn prepared_graph_grpc_runtime_rejects_kserve_v1_predict() {
    // `kserve_v1_predict` authors the HTTP/JSON `instances`/`predictions`
    // protocol, which owns no byte-native gRPC operation. A gRPC transport
    // profile must be refused during preparation instead of starting and
    // failing every request late with a protobuf decode error.
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("kserve_v1_predict").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["grpc://127.0.0.1:1".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            },
        ]),
        authored_accounting(),
        Arc::new(crate::request::grpc_execution::GrpcNativeExecution::new()),
        None,
        GraphCaptureSwitches::default(),
    )
    .unwrap();
    let Err(error) = factory.prepare_worker(Rc::new(SimClock::new()), 0, "fixture-model") else {
        panic!("gRPC graph runtime accepted kserve_v1_predict, which has no gRPC operation")
    };
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("kserve_v1_predict")
            && rendered.contains("does not own a byte-native gRPC operation"),
        "unexpected error building gRPC graph runtime: {rendered}"
    );
}

#[test]
fn prepared_graph_runtime_accepts_raw_token_endpoints_and_refuses_nodes_without_ids() {
    // A raw-token endpoint is accepted at construction: a node whose source
    // planned token IDs can feed it.
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "nvext_token_data");
    // A node that carries no token-ID handle is refused at dispatch, naming
    // both the node's source and the endpoint, instead of failing inside the
    // dialect on an empty typed field.
    let input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn {
            max_tokens: Some(4),
            ..Turn::default()
        },
        true,
        4,
        "no-ids".into(),
        Phase::Profiling,
    );
    let error = runtime
        .materialize(input)
        .err()
        .expect("a node without token IDs cannot feed a raw-token endpoint");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("carries no token IDs") && rendered.contains("nvext_token_data"),
        "unexpected refusal: {rendered}"
    );
}

#[test]
fn prepared_graph_runtime_refuses_nodes_without_ids_at_prepare_time() {
    // Admission-time preparation applies the same refusal as dispatch, so a
    // node without token IDs fails before any program is compiled or retained
    // rather than surviving until its request is sent.
    let runtime = graph_endpoint_runtime(EndpointRegistry::builtin().unwrap(), "nvext_token_data");
    let input = GraphEndpointRequest::new(
        uuid::Uuid::new_v4(),
        "m".into(),
        Turn {
            max_tokens: Some(4),
            ..Turn::default()
        },
        true,
        4,
        "no-ids".into(),
        Phase::Profiling,
    );
    let error = runtime
        .prepare_program(input)
        .expect_err("preparation cannot accept a node without token IDs for a raw-token endpoint");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("carries no token IDs")
            && rendered.contains("nvext_token_data")
            && rendered.contains("\"no-ids\""),
        "unexpected refusal: {rendered}"
    );
}

#[test]
fn dynamo_session_and_parent_headers_share_the_instance_suffix() {
    let headers = Rc::new(BTreeMap::from([
        ("x-dynamo-session-id".into(), "child".into()),
        ("x-dynamo-parent-session-id".into(), "root::stale".into()),
        ("x-dynamo-session-final".into(), "true".into()),
    ]));
    let unique = uniquify_dynamo_session_headers(Some(headers.clone()), "root::instance-27")
        .expect("authored headers survive uniquification");
    assert!(!Rc::ptr_eq(&unique, &headers), "a suffixed map is a copy");
    assert_eq!(unique["x-dynamo-session-id"], "child::root::instance-27");
    assert_eq!(
        unique["x-dynamo-parent-session-id"],
        "root::stale::root::instance-27"
    );
    assert_eq!(unique["x-dynamo-session-final"], "true");
}

/// A resumed lane must present the **same** Dynamo session id in profiling that it
/// presented in warm-up, or the engine treats it as a new session and the prefix
/// cache the warm-up handoff exists for is discarded.
///
/// The suffix is the trace's own identity, not derived from the phase executing
/// at the time, so a resume deliberately keeps the same session id.
#[test]
fn dynamo_session_identity_survives_a_warmup_to_profiling_handoff() {
    let headers = || {
        Rc::new(BTreeMap::from([
            ("x-dynamo-session-id".into(), "child".into()),
            ("x-dynamo-session-final".into(), "true".into()),
        ]))
    };
    // The trace was minted in warm-up and resumed in profiling; the id it carries
    // is the one minted in warm-up, so the suffix is identical either way.
    let resumed = uniquify_dynamo_session_headers(Some(headers()), "phase-0::root::instance-27")
        .expect("authored headers survive uniquification");
    assert_eq!(
        resumed["x-dynamo-session-id"],
        "child::phase-0::root::instance-27"
    );
    for phase_marker in ["warmup", "profiling"] {
        assert!(
            !resumed["x-dynamo-session-id"].contains(phase_marker),
            "the executing phase must not appear in a session identity that has to \
             survive a phase change; found {phase_marker:?} in {}",
            resumed["x-dynamo-session-id"]
        );
    }
    // A different trace still gets a different session id, or unrelated traces
    // would share a prefix cache.
    let other = uniquify_dynamo_session_headers(Some(headers()), "phase-0::root::instance-28")
        .expect("authored headers survive uniquification");
    assert_ne!(resumed["x-dynamo-session-id"], other["x-dynamo-session-id"]);
}

#[test]
fn phase_qualified_dynamo_headers_carry_the_minting_template_not_the_executing_phase() {
    let headers = Rc::new(BTreeMap::from([(
        "x-dynamo-session-id".into(),
        "child".into(),
    )]));
    let mut by_phase = Vec::new();
    for phase in 0..2 {
        // The suffix carries the phase that MINTED the trace (from the id) and
        // never the phase executing now — that difference is what lets a resumed
        // lane keep its session id.
        //
        // It keeps the template, because the suffix is the trace's complete
        // minting identity and the bug was the phase variant, not the template.
        // Dropping the template as well would make two traces distinguishable
        // only by ordinal, which holds today because ordinals are unique per
        // phase — a property of the allocator, not of the identity. A session id
        // that silently depends on an allocator invariant breaks when the
        // allocator changes.
        let unique = uniquify_dynamo_session_headers(
            Some(headers.clone()),
            &format!("phase-{phase}::private-template::instance-27"),
        )
        .unwrap();
        assert_eq!(
            unique["x-dynamo-session-id"],
            format!("child::phase-{phase}::private-template::instance-27")
        );
        by_phase.push(unique["x-dynamo-session-id"].clone());
    }
    // Equal template and equal ordinal in two minting phases are two traces, so
    // they must not share a session id. Compared on two real calls, not a literal.
    assert_ne!(
        by_phase[0], by_phase[1],
        "two minting phases with one template and ordinal must stay distinct"
    );
}

#[test]
fn cache_bust_marker_is_disabled_for_none_target() {
    let cache_bust = GraphCacheBust {
        benchmark_id: "run-1".into(),
        target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
        prefix_hex_digits: 12,
        media_uuids: false,
    };
    assert!(cache_bust.marker("trace::abc").is_none());
}

#[test]
fn cache_bust_marker_honors_configured_fixed_hex_width() {
    let cache_bust = GraphCacheBust {
        benchmark_id: "openlab-run-1".into(),
        target: aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix,
        prefix_hex_digits: 32,
        media_uuids: false,
    };

    let marker = cache_bust.marker("trace::inst-a").expect("marker minted");
    assert_eq!(
        marker.len(),
        "[rid:01234567890123456789012345678901]\n\n".len()
    );
}

#[test]
fn replay_supplement_requires_successful_profiling_work() {
    assert!(should_emit_replay_supplement(Phase::Profiling, true, true,));
    assert!(!should_emit_replay_supplement(Phase::Warmup, true, true));
    assert!(!should_emit_replay_supplement(
        Phase::Profiling,
        true,
        false,
    ));
}

#[test]
fn cache_bust_marker_structure_is_stable_and_instance_unique() {
    let cache_bust = GraphCacheBust {
        benchmark_id: "run-1".into(),
        target: aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix,
        prefix_hex_digits: 12,
        media_uuids: false,
    };
    let first = cache_bust.marker("trace::inst-a").expect("marker minted");
    let second = cache_bust.marker("trace::inst-b").expect("marker minted");
    // `[rid:` + 12 hex + `]` + `\n\n` -> distinct nonce per instance, but a
    // fixed 20-byte shape so the mock's char tokenizer counts it identically.
    assert!(first.starts_with("[rid:") && first.ends_with("]\n\n"));
    assert_eq!(first.len(), "[rid:0123456789ab]\n\n".len());
    assert_eq!(first.len(), second.len());
    assert_ne!(first, second, "instance nonce must vary the marker");
    // Idempotent within one instance (all nodes of a trace share it).
    assert_eq!(cache_bust.marker("trace::inst-a").unwrap(), first);
}

#[test]
fn admitted_prompt_variants_match_structural_marker_reference_bytes() {
    use aiperf_workloads::graph::materialize::PromptMaterializer;
    use {
        aiperf_core::segment_store::program::ByteView,
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };
    let marker = "[rid:0123456789ab]\n\n";
    for target in [
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::WarmupIsolationFirstTurn,
        CacheBustTarget::WarmupIsolationSystem,
    ] {
        for content in [
            serde_json::json!("hello"),
            serde_json::json!(format!("{marker}hello")),
            serde_json::json!([{"type":"text","text":"hello"}]),
            serde_json::json!([{"type":"text","text":marker.trim_end()}]),
            Value::Null,
        ] {
            let mut store = LayeredSegmentBuilder::new();
            let mut builder = ProgramBuilder::new();
            let messages = [
                serde_json::json!({"role":"system","content":content}),
                serde_json::json!({"role":"user","content":content}),
                serde_json::json!({"role":"user","content":"second"}),
            ];
            let items: Vec<_> = messages
                .iter()
                .map(|message| {
                    let handle = store
                        .intern_raw(Bytes::from(serde_json::to_string(message).unwrap()))
                        .unwrap();
                    PromptItem::Seg(ByteView::new(&store, handle).unwrap())
                })
                .collect();
            let mut node = empty_node();
            node.program = builder.node(None, &items, 0, 0, &store).unwrap();
            let graph = GraphRecord {
                nodes: BTreeMap::from([("node".into(), node.clone().into())]).into(),
                programs: builder.finish(),
                ..GraphRecord::default()
            };
            let store: Arc<dyn SegmentStore> =
                Arc::new(store.freeze().expect("fixture content store freezes"));
            let materializer = SegmentItemsMaterializer::new(store.clone());
            let mut prompt = materializer
                .build(&graph, &node, Default::default())
                .unwrap();
            let role = if target == CacheBustTarget::WarmupIsolationSystem {
                "system"
            } else {
                "user"
            };
            let variant =
                GraphPromptVariant::prepare(&graph, store.as_ref(), Some((marker, role))).unwrap();
            assert!(prompt.apply_variant(&variant).unwrap());
            // Literal raw-byte contract: the admitted variant splices the
            // marker into the effective content token of the first
            // role-matching message; every other byte survives verbatim.
            let marked_index = if target == CacheBustTarget::WarmupIsolationSystem {
                0
            } else {
                1
            };
            let expected: Vec<String> = messages
                .iter()
                .enumerate()
                .map(|(index, message)| {
                    let compact = serde_json::to_string(message).unwrap();
                    if index != marked_index {
                        return compact;
                    }
                    match &messages[index]["content"] {
                        Value::String(text) => {
                            if text.starts_with(marker) {
                                return compact;
                            }
                            let quoted = serde_json::to_string(&format!("{marker}{text}"))
                                .expect("string serialization");
                            compact.replacen(
                                &serde_json::to_string(text).expect("string serialization"),
                                &quoted,
                                1,
                            )
                        }
                        Value::Array(parts) => {
                            let part = serde_json::json!({
                                "type": "text",
                                "text": marker.trim_end(),
                            });
                            if parts.first() == Some(&part) {
                                return compact;
                            }
                            let part = serde_json::to_string(&part).expect("part serialization");
                            compact.replacen("[{", &format!("[{part},{{"), 1)
                        }
                        _ => compact,
                    }
                })
                .collect();
            let expected_array = format!("[{}]", expected.join(","));
            assert_eq!(
                prompt.message_array().unwrap().as_ref(),
                expected_array.as_bytes()
            );
            // Bridge consistency: the raw-program fallback reference now
            // carries the same exact wires via the lowered slot (no Value
            // decode, no second marker application).
            let reference = materialized_graph_messages_turn(
                "node",
                &prompt,
                true,
                false,
                Some(marker),
                target,
            )
            .unwrap();
            assert!(reference.raw_messages.is_none());
            let lowered = reference.lowered.expect("raw fallback lowers wires");
            let wires = prompt.message_wires().unwrap();
            assert_eq!(lowered.len(), wires.len());
            for (lowered, wire) in lowered.iter().zip(wires.iter()) {
                assert_eq!(lowered.as_ref(), wire.as_ref());
            }
        }
    }
}

#[test]
fn prepend_marker_targets_first_user_message_idempotently() {
    let marker = "[rid:0123456789ab]\n\n";
    let mut messages = vec![
        serde_json::json!({"role": "user", "content": "hello"}),
        serde_json::json!({"role": "assistant", "content": "hi"}),
        serde_json::json!({"role": "user", "content": "again"}),
    ];
    prepend_cache_bust_marker(&mut messages, marker, CacheBustTarget::FirstTurnPrefix);
    assert_eq!(messages[0]["content"], format!("{marker}hello"));
    assert_eq!(messages[1]["content"], "hi");
    assert_eq!(messages[2]["content"], "again");
    // Re-applying the same marker is a no-op (shared prefix, every credit).
    prepend_cache_bust_marker(&mut messages, marker, CacheBustTarget::FirstTurnPrefix);
    assert_eq!(messages[0]["content"], format!("{marker}hello"));
}

#[test]
fn prepend_marker_handles_multimodal_parts_content() {
    let marker = "[rid:0123456789ab]\n\n";
    let mut messages = vec![serde_json::json!({
        "role": "user",
        "content": [{"type": "text", "text": "hello"}],
    })];
    prepend_cache_bust_marker(&mut messages, marker, CacheBustTarget::FirstTurnPrefix);
    let parts = messages[0]["content"].as_array().unwrap();
    assert_eq!(
        parts[0],
        serde_json::json!({"type": "text", "text": "[rid:0123456789ab]"})
    );
    assert_eq!(
        parts[1],
        serde_json::json!({"type": "text", "text": "hello"})
    );
    prepend_cache_bust_marker(&mut messages, marker, CacheBustTarget::FirstTurnPrefix);
    assert_eq!(messages[0]["content"].as_array().unwrap().len(), 2);
}

#[test]
fn plain_dynamo_trace_keeps_recorded_session_headers_verbatim() {
    let headers = Rc::new(BTreeMap::from([
        ("x-dynamo-session-id".into(), "child".into()),
        ("x-dynamo-session-final".into(), "true".into()),
    ]));
    let unique = uniquify_dynamo_session_headers(Some(headers.clone()), "root")
        .expect("authored headers survive uniquification");
    assert!(
        Rc::ptr_eq(&unique, &headers),
        "an un-suffixed trace reuses the authored owner"
    );
    assert_eq!(unique.as_ref(), headers.as_ref());
}

#[test]
fn prefix_cache_metadata_accumulates_under_the_actual_subphase() {
    // Absent metadata contributes nothing (never a zero miss),
    // and each call lands under its real lifecycle scope so the
    // all-phase scope can include warmup blocks.
    let mut acc = aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator::new();
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Profiling,
        TraceSubphase::Warmup,
        Some(1),
        Some(10),
    );
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(30),
        Some(40),
    );
    // A warmup phase runs its traces' measured program under the `Profiling`
    // record partition; its blocks are still warmup blocks.
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Warmup,
        TraceSubphase::Profiling,
        Some(2),
        Some(20),
    );
    // Missing hit or total skips the turn entirely.
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Profiling,
        TraceSubphase::Profiling,
        None,
        Some(4),
    );
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Profiling,
        TraceSubphase::Profiling,
        Some(4),
        None,
    );
    accumulate_prefix_cache_blocks(
        &mut acc,
        Phase::Profiling,
        TraceSubphase::Profiling,
        None,
        None,
    );
    assert_eq!(acc.block_counts(Some("profiling")), Some((30, 40)));
    assert_eq!(acc.block_counts(Some("warmup")), Some((3, 30)));
    assert_eq!(acc.block_counts(None), Some((33, 70)));
}

#[tokio::test(flavor = "current_thread")]
async fn optional_playback_budget_failure_keeps_tool_measurements() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let sink = empty_engine_graph_sink();
    *sink.playback_capture.borrow_mut() = Some(
        playback_capture::RecordedReplayPlaybackCapture::attach_and_start(
            sink.clock.clone(),
            aiperf_results::playback::capture::CaptureBudget {
                max_events: 1,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    *sink.tool_dispatcher.borrow_mut() = Some(Rc::new(RecordedOutcomeDispatcher {
        calls: calls.clone(),
        outcomes: RefCell::new(VecDeque::from([
            Ok(tools::ToolDispatchResult::completed(
                "call-first",
                0,
                Bytes::from_static(b"first"),
            )),
            Ok(tools::ToolDispatchResult::completed(
                "call-second",
                0,
                Bytes::from_static(b"second"),
            )),
        ])),
    }));
    let node = aiperf_core::model::graph::model::ToolNode {
        output: "observation".into(),
        commands: vec!["first".into(), "second".into()],
        tool_call_ids: vec!["call-first".into(), "call-second".into()],
        dispositions: Vec::new(),
        execution_semantics: Default::default(),
        timeout_ns: None,
    };

    let reply = sink
        .dispatch_tool_node("tool_1", &node, &profiling_dispatch_context())
        .await
        .expect("tool execution produces a graph reply");
    assert_eq!(reply.status, GraphReplyStatus::Completed);
    assert_eq!(
        calls.lock().expect("recorded calls").as_slice(),
        &[
            ("call-first".to_string(), "first".to_string()),
            ("call-second".to_string(), "second".to_string()),
        ]
    );
    assert_eq!(sink.replay_tools.borrow().len(), 2);
    assert_eq!(
        sink.playback_capture_failure.get(),
        Some(PlaybackArtifactFailure::CaptureFailed)
    );
    assert!(sink.playback_capture.borrow().is_none());
}

#[test]
fn recorded_replay_playback_publication_failure_preserves_terminal_supplement() {
    // The agent-run measurement boundary: the clock starts only after the
    // warmup plan completes, so warmup latency never inflates
    // wall(trial). The dispatcher sleeps 10s during the warmup plan and
    // 5s during profiling; the supplement must measure the 5s window.
    let sim = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let trace_driver = RecordedReplayTraceProgramDriverFactory::recorded_only()
        .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
            Arc::new(tools::test_support::StaticAgentTurnCoordinatorFactory::default()),
            Arc::new(agent::InMemoryAgentResponseStoreFactory),
            Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            Arc::new(SleepingToolDispatcherFactory),
            Arc::new(tools::test_support::InMemoryAgentToolCallDecoderFactory),
            Arc::new(tools::test_support::InMemoryAgentObservationFormatterFactory),
        ));
    let mut backend = empty_graph_worker_with_clock(Arc::new(trace_driver), clock);
    let supplements = Arc::new(CapturingTerminalSupplements::default());
    backend.events = supplements.clone();
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("blocked-playback");
    std::fs::write(&output, b"original fixture file").unwrap();
    backend.playback_output = Some(output.clone());
    let mut program = empty_recorded_program("trace-warmup-boundary");
    program.warmup = Some(tool_only_plan("trace-warmup-boundary-warmup", &["warmup"]));
    program.profiling = tool_only_plan("trace-warmup-boundary", &["profile"]);

    let outcome = sim.clone().drive(Box::pin(async move {
        backend
            .execute_test_trace(program, None)
            .await
            .expect("recorded replay with a warmup plan completes");
    }));
    assert!(!outcome.deadlocked, "recorded replay trace must drain");

    assert_eq!(std::fs::read(&output).unwrap(), b"original fixture file");
    let supplement = supplements
        .0
        .lock()
        .unwrap()
        .pop()
        .expect("execute_trace emits the recorded terminal supplement");
    assert_eq!(
        supplement.trace_wall_ms, 5_000.0,
        "the measured window starts after warmup and ends at profiling completion"
    );
    assert!(supplement.completed);
    assert!(supplement.failure_cause.is_none());
    assert_eq!(supplement.tools.len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_agent_stock_execution_factories_run_recorded_replay_driver_through_placement() {
    let trace_driver: Arc<dyn TraceProgramDriverFactory> =
        Arc::new(RegisteredTraceProgramDrivers::stock());
    let trace = TraceIdentity {
        run_id: "run-stock".into(),
        trajectory_id: "trajectory-stock".into(),
        trace_id: "trace-stock".into(),
    };
    let program = empty_recorded_program(&trace.trace_id);
    let mut driver = trace_driver
        .create(WorkerIdentity { worker_id: 7 }, &trace, &program.driver)
        .expect("stock execution factories select recorded replay");
    let supplement = driver
        .run(&program, &TraceDriverContext::metadata_only(&trace))
        .await
        .expect("stock recorded replay driver runs its agent-loop composition");
    assert_eq!(supplement.driver_kind, "recorded_replay");
    assert_eq!(supplement.trace_id, trace.trace_id);

    let created = Arc::new(AtomicUsize::new(0));
    let ran = Arc::new(AtomicUsize::new(0));
    let backend = empty_graph_worker(Arc::new(ObservedStockTraceDriverFactory {
        inner: trace_driver,
        created: created.clone(),
        ran: ran.clone(),
    }));
    backend
        .execute_test_trace(program, None)
        .await
        .expect("graph worker placement runs the stock recorded replay driver");
    assert_eq!(created.load(Ordering::SeqCst), 1);
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

/// Test-only observer that delegates to the frozen native driver registry.
struct ObservedStockTraceDriverFactory {
    inner: Arc<dyn TraceProgramDriverFactory>,
    created: Arc<AtomicUsize>,
    ran: Arc<AtomicUsize>,
}

struct ObservedStockTraceDriver {
    inner: Box<dyn TraceProgramDriver>,
    ran: Arc<AtomicUsize>,
}

impl TraceProgramDriverFactory for ObservedStockTraceDriverFactory {
    fn capabilities(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        self.inner.capabilities(spec)
    }

    fn create(
        &self,
        worker: WorkerIdentity,
        trace: &TraceIdentity,
        spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        self.created.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(ObservedStockTraceDriver {
            inner: self.inner.create(worker, trace, spec)?,
            ran: self.ran.clone(),
        }))
    }
}

#[async_trait(?Send)]
impl TraceProgramDriver for ObservedStockTraceDriver {
    async fn open(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        self.inner.open(program, context).await
    }

    fn tool_dispatcher(&self) -> Option<Rc<dyn tools::ToolDispatcher>> {
        self.inner.tool_dispatcher()
    }

    fn stage_bound(&self) -> Option<std::num::NonZeroU32> {
        self.inner.stage_bound()
    }

    async fn next_stage(
        &mut self,
        context: &TraceDriverContext<'_>,
    ) -> Result<Option<TraceStageDirective>, TraceDriverError> {
        self.inner.next_stage(context).await
    }

    async fn observe_stage(&mut self, result: TraceStageResult) -> Result<(), TraceDriverError> {
        self.inner.observe_stage(result).await
    }

    async fn close(&mut self) -> Result<(), TraceDriverError> {
        self.inner.close().await
    }

    async fn run(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        self.inner.run(program, context).await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn stock_recorded_registration_uses_the_recorded_only_driver() {
    use {
        aiperf_core::model::graph::model::GraphRecord,
        aiperf_core::model::graph::model::GraphTracePlan,
        aiperf_core::model::graph::model::GraphTraceProgram,
        aiperf_core::model::graph::model::TraceRecord,
    };

    let factories = RegisteredTraceProgramDrivers::stock();
    let spec = TraceDriverSpec::recorded_replay();
    let capabilities = factories.capabilities(&spec).unwrap();
    assert!(!capabilities.has_live_turns);
    assert!(!capabilities.has_response_reuse);
    let trace = TraceIdentity {
        run_id: "stock-run".into(),
        trajectory_id: "stock-trajectory".into(),
        trace_id: "stock-trace".into(),
    };
    let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
        graph: GraphRecord::default(),
        trace: TraceRecord {
            id: trace.trace_id.clone(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    });
    program.driver = spec.clone();
    let mut driver = factories
        .create(WorkerIdentity { worker_id: 2 }, &trace, &spec)
        .unwrap();
    let result = driver
        .run(
            &program,
            &aiperf_workloads::graph::driver::TraceDriverContext::metadata_only(&trace),
        )
        .await
        .unwrap();
    assert_eq!(result.driver_kind, "recorded_replay");
    assert_eq!(result.trace_id, "stock-trace");
}

/// The data address of a shared store, so two handles to one snapshot compare
/// equal whatever vtable each fat pointer carries.
fn store_address(store: &Arc<dyn SegmentStore>) -> *const () {
    Arc::as_ptr(store).cast::<()>()
}

/// A worker re-snapshots its phase's growable catalog at trace start exactly
/// when the catalog's generation advanced, and otherwise reuses its cached
/// view without touching the catalog.
///
/// The cached view is what an idle worker holds between traces, so it pins
/// the layers of its last snapshot after the catalog removes them; the pin is
/// released only by the worker's next trace start. A trace that took the
/// earlier snapshot keeps reading its own layer after the removal.
#[test]
fn a_worker_resnapshots_the_catalog_only_when_its_generation_advances() {
    let catalog = SegmentCatalog::new();
    let base = catalog
        .with_pair(|store, _| store.intern_raw(br#"{"role":"system","content":"base"}"#))
        .unwrap()
        .unwrap();
    catalog.seal_base().unwrap();
    let mut worker = empty_graph_worker(Arc::new(StaticGraphTraceProgramDriverFactory));

    // Without a catalog the phase's one immutable store is returned.
    let (phase_store, phase_materializer) = worker.trace_segments().unwrap();
    assert_eq!(store_address(&phase_store), store_address(&worker.segments));
    assert!(Rc::ptr_eq(&phase_materializer, &worker.materializer));
    worker.catalog = Some(catalog.clone());

    // The first trace start snapshots the published base.
    let (first, first_materializer) = worker.trace_segments().unwrap();
    assert!(first.node(base).is_some());
    assert_ne!(store_address(&first), store_address(&worker.segments));

    // An unchanged generation reuses the cached view: no new snapshot and no
    // new materializer, so the materializer's memo survives across traces.
    let (again, again_materializer) = worker.trace_segments().unwrap();
    assert_eq!(store_address(&again), store_address(&first));
    assert!(Rc::ptr_eq(&again_materializer, &first_materializer));

    // A tree's layer is published: the generation advanced, so the next trace
    // start re-snapshots and sees it, while the earlier snapshot does not.
    let tree = catalog
        .with_pair(|store, _| store.intern_raw(br#"{"role":"user","content":"tree"}"#))
        .unwrap()
        .unwrap();
    let layer = catalog.publish_layer().unwrap().unwrap();
    let (published, published_materializer) = worker.trace_segments().unwrap();
    assert_ne!(store_address(&published), store_address(&first));
    assert!(!Rc::ptr_eq(&published_materializer, &first_materializer));
    assert!(published.node(tree).is_some());
    assert!(first.node(tree).is_none());

    // The trace that started on `published` keeps reading its layer after the
    // catalog removes it.
    let in_flight = Arc::clone(&published);
    let pinned = Arc::downgrade(&published);
    // A materializer reads through its own handle to the store, so the test
    // drops every one it holds: only the worker's cached view may remain.
    drop((first, again, published));
    drop((
        first_materializer,
        again_materializer,
        published_materializer,
    ));
    catalog.remove_layer(layer).unwrap();
    assert!(in_flight.node(tree).is_some());
    drop(in_flight);

    // The worker is now idle: nothing but its cached view holds the snapshot,
    // and that view still pins the removed layer.
    assert!(
        pinned.upgrade().is_some(),
        "an idle worker's cached view pins the removed layer until its next trace"
    );

    // Its next trace start re-snapshots, which releases the pin.
    let (after, _) = worker.trace_segments().unwrap();
    assert!(after.node(tree).is_none());
    assert!(after.node(base).is_some());
    assert!(
        pinned.upgrade().is_none(),
        "the re-snapshot dropped the only owner of the removed layer"
    );
}

/// A profile whose endpoint reports its own token counts must not carry a
/// client-side accounting, and a sibling profile that does not report them must
/// keep one. The decision is per profile: a run-level gate would strip the
/// named profile's client counts whenever the default profile reported server
/// counts, which is forbidden.
#[test]
fn profile_accounting_is_withheld_per_profile_not_per_run() {
    let profile = |id: &str, use_server_token_count: bool| {
        aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: id.into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            config: RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                use_server_token_count,
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }
    };
    let profiles = vec![profile("default", true), profile("client-counted", false)];
    let resolved = super::profile_accounting(&profiles, authored_accounting());

    assert!(
        resolved.get("default").is_some_and(Option::is_none),
        "a server-count profile must not install client accounting: {resolved:?}",
    );
    assert!(
        resolved.get("client-counted").is_some_and(Option::is_some),
        "a client-count profile must keep its accounting even when the default \
         profile reports server counts: {resolved:?}",
    );
}

/// With no accounting to withhold, every profile resolves to `None` rather than
/// panicking or dropping the profile from the table — `prepare_worker` errors on
/// a profile with no entry.
#[test]
fn profile_accounting_keeps_every_profile_when_nothing_is_supplied() {
    let profiles = vec![
        aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            config: RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        },
    ];
    let resolved = super::profile_accounting(&profiles, None);
    assert_eq!(
        resolved.len(),
        1,
        "every profile keeps an entry: {resolved:?}"
    );
    assert!(resolved.get("default").is_some_and(Option::is_none));
}

#[test]
fn duplicate_request_identity_keeps_tolerant_trace_report_join_red() {
    let clock = Rc::new(SimClock::new());
    let driven = clock.clone();
    driven.drive(Box::pin(async move {
        let (plan, segments) = agent_chain_plan("identity-instance", vec![("node", empty_node())]);
        let scope = request_identity::worker_scope(7, 0, 0);
        // A bad source has already assigned this logical request to another sink.
        request_identity::NodeRequestIdentities::new(scope.clone())
            .mint("identity-instance", "node")
            .unwrap();
        let mut sink = dry_run_dispatch_sink(&clock);
        sink.trace_id = plan.trace.id.clone();
        sink.segments = segments.clone();
        sink.request_ids = request_identity::NodeRequestIdentities::new(scope);
        let sink = sink.into_owned();
        sink.configure_stage(&plan, None);
        let local = LocalGraphTraceExecutionBackend::new(
            clock,
            Rc::new(SegmentItemsMaterializer::new(segments)),
            sink.clone(),
        )
        .with_node_failure(Rc::new(ResilientNodeFailurePolicy));
        // This policy normally absorbs sink errors. Native report ownership must
        // nevertheless reject identity corruption and prevent a successful seal.
        let _execution = local
            .execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None)
            .await;
        assert_eq!(sink.arrivals.get(), 0);
        assert_eq!(
            sink.reports.finish_reports().await.unwrap_err(),
            RequestReportError::InvalidLifecycle
        );
        assert_eq!(
            sink.reports.seal_reports().await.unwrap_err(),
            RequestReportError::InvalidLifecycle
        );
    }));
}

/// A producer node `id` of `conversation` turn `turn` writing `output`.
fn reply_producer(
    id: &str,
    conversation: &str,
    turn: u64,
    output: &str,
) -> (String, BoundGraphNode) {
    let mut node = empty_node();
    node.output = output.into();
    node.metadata
        .insert("conversation_id".into(), Value::from(conversation));
    node.metadata.insert("turn_index".into(), Value::from(turn));
    (
        id.into(),
        BoundGraphNode {
            node: Rc::new(node),
            known_image_count: None,
            spliced_replies: Rc::from(Vec::new()),
        },
    )
}

/// A live-reply node's input length is its static prompt plus the captured
/// token count of every reply it splices, as the linear engine's
/// `request_tokens` adds captured replies; a reply never written (failed or
/// chopped away) adds nothing, and one of unknown count leaves the length
/// unknown instead of understated.
#[test]
fn spliced_live_replies_add_their_captured_tokens_to_the_input_length() {
    let sink = empty_engine_graph_sink();
    let mut node = empty_node();
    node.metadata.insert("input_tokens".into(), Value::from(40));
    let spliced = ["reply_a".to_owned(), "reply_b".to_owned()];
    assert_eq!(sink.input_tokens(&node, &spliced), Some(40));
    let mut producer = empty_node();
    producer.output = "reply_a".into();
    sink.capture_reply_tokens(&producer, Some(7));
    assert_eq!(sink.input_tokens(&node, &spliced), Some(47));
    producer.output = "reply_b".into();
    sink.capture_reply_tokens(&producer, Some(5));
    assert_eq!(sink.input_tokens(&node, &spliced), Some(52));
    // Only the spliced replies count.
    assert_eq!(sink.input_tokens(&node, &spliced[..1]), Some(47));
    producer.output = "reply_c".into();
    sink.capture_reply_tokens(&producer, None);
    assert_eq!(
        sink.input_tokens(&node, &["reply_a".to_owned(), "reply_c".to_owned()]),
        None
    );
    // A recorded reply replaces the live one, so its live count is not
    // captured.
    producer.output = "reply_d".into();
    producer.recorded_assistant_response =
        Some(aiperf_core::model::exchange::endpoint::Handle::from_raw(0));
    sink.capture_reply_tokens(&producer, Some(9));
    assert_eq!(sink.input_tokens(&node, &["reply_d".to_owned()]), Some(40));
}

/// A `message_array_without_responses` node whose surviving producer's reply
/// was never captured refuses with the linear engine's text, naming the
/// producing turn; once captured it proceeds. A producer removed by a loop
/// frontier chop is deliberately absent rather than failed. Without the flag
/// a missing reply is tolerated, as `deltas_without_responses` omits it on the
/// linear engine.
#[test]
fn a_snapshot_node_refuses_a_missing_live_reply_like_the_linear_engine() {
    let sink = empty_engine_graph_sink();
    let (id, bound) = reply_producer("n0", "root", 0, "reply_0");
    let producer = bound.node.clone();
    let mut node = empty_node();
    let spliced = ["reply_0".to_owned()];
    assert!(sink.require_live_replies(&node, &spliced).is_ok());
    node.metadata.insert(
        aiperf_core::model::graph::input::LIVE_REPLIES_REQUIRED_METADATA.into(),
        Value::Bool(true),
    );
    assert!(
        sink.require_live_replies(&node, &spliced).is_ok(),
        "a chopped producer is not a failed or cancelled surviving producer"
    );
    sink.nodes.borrow_mut().insert(id, bound);
    assert_eq!(
        sink.require_live_replies(&node, &spliced)
            .unwrap_err()
            .to_string(),
        "conversation \"root\" is missing the live response after snapshot turn 0"
    );
    sink.capture_reply_tokens(&producer, Some(3));
    assert!(sink.require_live_replies(&node, &spliced).is_ok());
}

/// Whole-trace placement that counts its builds and then refuses, so an
/// admitted run stops at placement without dispatching anything.
struct CountingRefusingPlacement(Arc<AtomicUsize>);

impl GraphPlacementFactory for CountingRefusingPlacement {
    fn build(
        &self,
        _worker_count: usize,
        _worker_factory: Arc<dyn TracePlacementFactory>,
        _clock: Rc<dyn Clock>,
    ) -> Result<PreparedGraphPlacement, GraphPlacementError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(GraphPlacementError("counting placement reached".into()))
    }
}

struct NeverDispatchedEndpointFactory;

impl GraphEndpointRuntimeFactory for NeverDispatchedEndpointFactory {
    fn prepare_worker(
        &self,
        _clock: Rc<dyn Clock>,
        _run_origin_ns: i64,
        _model: &str,
    ) -> Result<Rc<dyn GraphEndpointRuntime>> {
        anyhow::bail!("the fixed-schedule gate tests never prepare a worker")
    }
}

/// Run `execute_prepared_graph_bundle` over a timestamped dag_jsonl corpus
/// relabelled as `format`, returning the error and the placement build count.
async fn prepared_fixed_schedule_outcome(
    format: &str,
    phases: serde_json::Value,
) -> (String, usize) {
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};

    let mut input = aiperf_workloads::graph::input::compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                {"session_id": "a", "turns": [
                    {"messages": [{"role": "user", "content": "a0"}], "timestamp": 4_000},
                    {"messages": [{"role": "user", "content": "a1"}], "timestamp": 6_000}
                ]}
            ]))),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    )
    .await
    .expect("compile the corpus");
    input.metadata.format = format.into();
    let builds = Arc::new(AtomicUsize::new(0));
    let artifact_dir = tempfile::tempdir().expect("artifact directory");
    let real_clock_anchor = RealClockAnchor::now();
    let config = PreparedGraphBundleExecutionConfig {
        phases: serde_json::from_value(phases).expect("phases decode"),
        benchmark_id: "prepared-fixed-schedule-gate".into(),
        artifact_dir: artifact_dir.path().to_path_buf(),
        input: Arc::new(input),
        clock: RealClock::from_anchor(real_clock_anchor),
        real_clock_anchor,
        run_origin_ns: real_clock_anchor.now_ns(),
        rng_root: RngRoot::new(Some(7)),
        allow_dataset_wrap: false,
        cache_bust_target: CacheBustTarget::None,
        cache_bust_media_uuids: false,
        cache_bust_prefix_hex_digits: 8,
        t_star_window: TStarWindow::default(),
        placement: Arc::new(CountingRefusingPlacement(builds.clone())),
        trace_driver: Arc::new(
            aiperf_workloads::graph::tools::driver::StaticGraphTraceProgramDriverFactory,
        ),
        endpoint_runtime_factory: Arc::new(NeverDispatchedEndpointFactory),
        worker_count: 1,
        model: "model".into(),
        default_max_tokens: 1,
        system_message: None,
        replay_run_identity: None,
        metrics: MetricsConfig::default(),
        raw_enabled: false,
        on_failure: OnFailure::Abort,
        ignore_trace_delays: false,
        system_idle_gap_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        cancellation: None,
        playback_output: None,
    };
    let error = tokio::task::LocalSet::new()
        .run_until(execute_prepared_graph_bundle(config))
        .await
        .err()
        .expect("every case stops before dispatch");
    (format!("{error:#}"), builds.load(Ordering::SeqCst))
}

/// The prepared-bundle seam (public `phases`) must not skip warmup phases in
/// its fixed-schedule format guard, or a warmup fixed schedule over a format
/// without absolute recorded starts reaches placement and replays untimed.
/// It shares the runtime gate and refuses before any placement is built;
/// the admitted controls over the same corpus reach placement exactly once.
#[tokio::test(flavor = "current_thread")]
async fn prepared_bundle_refuses_warmup_fixed_schedule_before_placement() {
    let warmup_fixed = serde_json::json!({
        "type": "fixed_schedule", "name": "warmup", "kind": "warmup",
        "exclude_from_results": true, "auto_offset": true,
    });
    let profiling_fixed = serde_json::json!({
        "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        "auto_offset": true,
    });
    let profiling = serde_json::json!({
        "type": "concurrency", "name": "profiling", "exclude_from_results": false,
        "concurrency": 1,
    });
    for format in ["agent_recording", "conditional_graph"] {
        let (error, builds) = prepared_fixed_schedule_outcome(
            format,
            serde_json::json!([warmup_fixed.clone(), profiling.clone()]),
        )
        .await;
        assert_eq!(builds, 0, "{format}: refused before placement: {error}");
        assert!(
            error.contains(&format!("{format:?} cannot honor a recorded timeline")),
            "{format}: {error}"
        );
        // Control: the same corpus and format without the fixed schedule is
        // admitted and reaches placement once.
        let (error, builds) =
            prepared_fixed_schedule_outcome(format, serde_json::json!([profiling.clone()])).await;
        assert_eq!(
            builds, 1,
            "{format}: admitted control reaches placement: {error}"
        );
        assert!(error.contains("counting placement reached"), "{error}");
    }
    let (error, builds) = prepared_fixed_schedule_outcome(
        "dag_jsonl",
        serde_json::json!([warmup_fixed, profiling_fixed.clone()]),
    )
    .await;
    assert_eq!(
        builds, 0,
        "dag_jsonl warmup refused before placement: {error}"
    );
    assert!(
        error.contains(aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL),
        "{error}"
    );
    // Control: a profiling dag_jsonl fixed schedule is admitted and reaches
    // placement (its stamping is pinned by the phase-runtime floor test).
    let (error, builds) =
        prepared_fixed_schedule_outcome("dag_jsonl", serde_json::json!([profiling_fixed])).await;
    assert_eq!(
        builds, 1,
        "profiling dag_jsonl fixed schedule reaches placement: {error}"
    );
    assert!(error.contains("counting placement reached"), "{error}");
}
