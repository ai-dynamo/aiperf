// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-issued credits retain their lane, not graph worker ownership.

use super::*;
use aiperf_workloads::graph::credit_work::ControllerGraphLane;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use {aiperf_workloads::routing::ids::CorrelationId, aiperf_workloads::routing::ids::CreditId};
use {
    aiperf_workloads::scheduling::credit_work::ControllerCredit,
    aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
    aiperf_workloads::scheduling::credit_work::CreditWorkSource,
    aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
};

struct ControllerLane {
    commands: RefCell<VecDeque<ControllerWorkCommand>>,
    reports: RefCell<Vec<WorkerCreditEvent>>,
    changed: tokio::sync::Notify,
}

#[async_trait(?Send)]
impl CreditWorkSource for ControllerLane {
    async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
        loop {
            let changed = self.changed.notified();
            let command = self.commands.borrow_mut().pop_front();
            if let Some(command) = command {
                return Ok(Some(command));
            }
            changed.await;
        }
    }

    async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
        if matches!(event, WorkerCreditEvent::Return { .. }) {
            self.commands
                .borrow_mut()
                .push_back(ControllerWorkCommand::PhaseComplete { phase: 0 });
            self.changed.notify_one();
        }
        self.reports.borrow_mut().push(event);
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunCase {
    Completed,
    TransportFailure,
    LaterSetupFailure,
}

struct ControllerRuntimeFactory {
    inner: PreparedRunnerGraphEndpointRuntimeFactory,
    case: RunCase,
    prepared: AtomicUsize,
    active: Arc<AtomicUsize>,
}

impl GraphEndpointRuntimeFactory for ControllerRuntimeFactory {
    fn prepare_worker(
        &self,
        clock: Rc<dyn Clock>,
        origin: i64,
        model: &str,
    ) -> Result<Rc<dyn GraphEndpointRuntime>> {
        let prepared = self.prepared.fetch_add(1, Ordering::SeqCst);
        if self.case == RunCase::LaterSetupFailure && prepared > 0 {
            return Err(anyhow!("injected controller graph setup failure"));
        }
        let runtime = self.inner.prepare_worker(clock, origin, model)?;
        let runtime: Rc<dyn GraphEndpointRuntime> = match self.case {
            RunCase::TransportFailure => Rc::new(FailTransportRuntime { inner: runtime }),
            _ => runtime,
        };
        self.active.fetch_add(1, Ordering::SeqCst);
        Ok(Rc::new(TrackedRuntime {
            inner: runtime,
            active: self.active.clone(),
            case: self.case,
        }))
    }
}

struct TrackedRuntime {
    inner: Rc<dyn GraphEndpointRuntime>,
    active: Arc<AtomicUsize>,
    case: RunCase,
}

impl Drop for TrackedRuntime {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

impl GraphEndpointRuntime for TrackedRuntime {
    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.inner.prepare_program(input)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let mut dispatch = self.inner.materialize(input)?;
        if self.case != RunCase::TransportFailure {
            dispatch.transport = Rc::new(ObservedInterleavedDispatcher {
                inner: dispatch.transport,
            });
        }
        Ok(dispatch)
    }

    fn transport_label(&self) -> &'static str {
        self.inner.transport_label()
    }
}

struct ObservedInterleavedDispatcher {
    inner: Rc<dyn Dispatcher>,
}

#[async_trait(?Send)]
impl Dispatcher for ObservedInterleavedDispatcher {
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<aiperf_core::request_execution::dispatch::DispatchResult> {
        // The real dry-run dispatcher owns operation, observation and first-token
        // facts. Both continuation and report retain the same changed text witness.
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

fn input() -> GraphInputBundle {
    let mut pool = LayeredSegmentBuilder::new();
    let handle = pool
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"controller selected witness"}"#,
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
    GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord {
                nodes: BTreeMap::from([("node".into(), node.into())]).into(),
                state: BTreeMap::from([("out".into(), Default::default())]).into(),
                edges: vec![
                    serde_json::from_value(serde_json::json!({"source":"START", "target":"node"}))
                        .unwrap(),
                ],
                programs: programs.finish(),
                ..GraphRecord::default()
            },
            trace: aiperf_core::model::graph::model::TraceRecord {
                id: "controller-selected".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        })],
        segments: Arc::new(pool.freeze().unwrap()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: vec![],
        },
        concurrent_windows: None,
    }
}

#[test]
fn retained_controller_lane_releases_selected_graph_workers_on_success_and_error() {
    for case in [
        RunCase::Completed,
        RunCase::TransportFailure,
        RunCase::LaterSetupFailure,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
        let coordinator = selected_coordinator(&root);
        let output_handle = coordinator.output.as_ref().unwrap().handle();
        let lane = Rc::new(ControllerLane {
            commands: RefCell::new(VecDeque::from([
                ControllerWorkCommand::GraphPrefillTarget {
                    phase: 0,
                    generation: 1,
                    limit: 1,
                },
                ControllerWorkCommand::BeginGraphPhase { phase: 0 },
                ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                    execution_phase: 0,
                    profiling: true,
                    cache_bust: None,
                    credit: CreditId(1),
                    x_correlation_id: CorrelationId::from("controller-session".to_owned()),
                    conversation_index: 0,
                    turn_index: 0,
                    is_final_turn: true,
                    dispatch_ordinal: 0,
                    phase_credit_index: 0,
                    dispatched_utc_ns: None,
                    agentic: None,
                    graph_loop: None,
                })),
            ])),
            reports: RefCell::new(Vec::new()),
            changed: tokio::sync::Notify::new(),
        });
        let control = ControllerGraphLane::new(lane.clone());
        // Both the function's lane parameter and this external clone survive
        // until after run_graph_phases returns. Neither is a worker lease.
        let retained_control = control.clone();
        let input = input();
        let clock = Rc::new(SimClock::new());
        let active = Arc::new(AtomicUsize::new(0));
        let endpoint_runtime = Arc::new(ControllerRuntimeFactory {
            inner: prepared_graph_endpoint_factory(),
            case,
            prepared: AtomicUsize::new(0),
            active: active.clone(),
        });
        let backends = crate::graph::execute::graph_backend::OnlineGraphPhaseBackendFactory {
            placement: &InlineGraphPlacementFactory,
            trace_driver: Arc::new(
                aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory,
            ),
            worker_count: 3,
            clock: clock.clone(),
            real_clock_anchor: RealClockAnchor::now(),
            run_origin_ns: 0,
            model: "test-model".into(),
            default_max_tokens: 1,
            bind_default_output_tokens: false,
            system_message: None,
            endpoint_runtime_factory: endpoint_runtime.clone(),
            segments: input.segments.clone(),
            catalog: None,
            lazy_source: None,
            replay_run_identity: None,
            metrics: MetricsConfig::default(),
            raw_enabled: false,
            on_failure: OnFailure::Abort,
            cache_bust: None,
            ignore_trace_delays: false,
            absolute_start_offsets: false,
            trace_format: input.metadata.format.clone(),
            system_idle_gap_cap_seconds: None,
            trace_idle_gap_cap_seconds: None,
            playback_output: None,
            selected_outputs: Some(coordinator.worker_input()),
            loop_plan: None,
            authored_phase_indices: Vec::new(),
        };
        let phases = (0..if case == RunCase::LaterSetupFailure { 2 } else { 1 })
            .map(|index| serde_json::from_value(serde_json::json!({
                "type":"concurrency", "name":format!("profile-{index}"), "exclude_from_results":false,
                "concurrency":1, "prefill_concurrency":1, "sessions":1,
            })).unwrap())
            .collect::<Vec<_>>();
        let result = Rc::new(RefCell::new(None));
        let result_for_body = result.clone();
        let clock_for_body = clock.clone();
        let pump = clock.drive(Box::pin(async {
            *result_for_body.borrow_mut() = Some(
                run_graph_phases(
                    &phases,
                    "benchmark",
                    dir.path(),
                    &input,
                    clock_for_body,
                    None,
                    RngRoot::new(Some(7)),
                    false,
                    false,
                    TStarWindow::default(),
                    vec![vec![]; phases.len()],
                    &backends,
                    OnFailure::Abort,
                    None,
                    None,
                    Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
                    None,
                    Some(control),
                    None,
                )
                .await,
            );
            assert_eq!(
                active.load(Ordering::SeqCst),
                0,
                "{case:?}: placements must drop before return inside the pump"
            );
        }));
        assert!(!pump.deadlocked);
        let result = result.borrow_mut().take().unwrap();
        assert_eq!(
            active.load(Ordering::SeqCst),
            0,
            "retained controller actuators must release all actual workers before census"
        );
        match (case, result) {
            (RunCase::Completed, Ok(output)) => {
                assert_eq!(output.allocation.width(), 1);
                assert_eq!(output.captured.len(), 1);
                assert_native_record_is_untouched(&output.captured[0]);
                let uuid = output.captured[0].uuid;
                assert_eq!(output.selected_outputs.len(), 1);
                for drained in output.selected_outputs {
                    assert_eq!(drained.receipt.accepted_records, 1);
                    assert_eq!(drained.receipt.processed_records, 1);
                    coordinator.absorb(drained).unwrap();
                }
                coordinator.publish().unwrap().unwrap();
                let rows = published_rows(&root);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0]["response_text"], "R1C1R2C2");
                assert_eq!(rows[0]["x_request_id"], uuid.to_string());
                let reports = lane.reports.borrow();
                assert!(reports.iter().any(|event| matches!(
                    event,
                    WorkerCreditEvent::GraphPrefillApplied {
                        phase: 0,
                        generation: 1,
                        limit: 1
                    }
                )));
                assert!(
                    reports
                        .iter()
                        .any(|event| matches!(event, WorkerCreditEvent::Return { .. }))
                );
            }
            (RunCase::TransportFailure | RunCase::LaterSetupFailure, Err(error)) => {
                let error = format!("{error:#}");
                assert!(
                    !error.contains("sender retained after placement teardown"),
                    "{error}"
                );
                assert!(
                    !error.contains("selected output finalization also failed"),
                    "{error}"
                );
                if case == RunCase::LaterSetupFailure {
                    assert!(
                        error.contains("injected controller graph setup failure"),
                        "{error}"
                    );
                    assert!(
                        lane.reports.borrow().is_empty(),
                        "eager preparation failed before controller traffic"
                    );
                } else {
                    assert!(
                        lane.reports
                            .borrow()
                            .iter()
                            .any(|event| matches!(event, WorkerCreditEvent::Return { .. })),
                        "transport failure still settles its controller credit"
                    );
                }
                assert!(!root.path().join("outputs.json").exists());
            }
            (_, Err(error)) => panic!(
                "{case:?}: unexpected controller graph error: {error:#}; prepared_workers={}; reports={:?}",
                endpoint_runtime.prepared.load(Ordering::SeqCst),
                lane.reports.borrow(),
            ),
            (_, Ok(_)) => panic!("{case:?}: unexpected controller graph success"),
        }
        if let Some(failure) = output_handle.failures().borrow().as_ref() {
            // Failed runs may discard fully drained selected capabilities. That
            // revokes publication, but must not conceal abandoned close/drain custody.
            assert_eq!(case, RunCase::TransportFailure, "{failure}");
            assert_eq!(failure.stage, "custody", "{failure}");
            assert!(
                failure.message.contains("stopped selected output dropped"),
                "{failure}"
            );
        }
        drop(retained_control);
    }
}
