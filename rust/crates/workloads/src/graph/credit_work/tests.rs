// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::VecDeque;

#[test]
fn named_credit_cancellation_reuses_only_the_live_placement_handle() {
    let ledger = super::GraphCreditLedger::default();
    let named = crate::routing::ids::CreditId(1);
    let other = crate::routing::ids::CreditId(2);
    ledger.bind("named".into(), named).unwrap();
    ledger.bind("other".into(), other).unwrap();
    let handle = ledger.cancellation("named").unwrap();
    let retained = ledger.cancellation("other").unwrap();
    ledger.cancel(&[named, crate::routing::ids::CreditId(999)]);
    assert!(handle.is_cancelled());
    assert!(ledger.cancellation("named").unwrap().is_cancelled());
    assert!(!retained.is_cancelled());
    assert_eq!(ledger.outstanding(), 2);
    assert_eq!(
        ledger.terminal("named", CreditReturnKind::Cancelled),
        Some(named)
    );
    assert_eq!(
        ledger.outstanding(),
        2,
        "terminal remains charged until submission"
    );
    let (key, _) = ledger.signals.borrow().next().unwrap();
    ledger.signals.borrow_mut().submitted(key).unwrap();
    ledger.cancel(&[named]);
    assert_eq!(
        ledger.outstanding(),
        1,
        "settled cancel cannot create a tombstone"
    );
    assert!(ledger.cancellation("named").is_none());
    assert!(!retained.is_cancelled());
}

use {crate::routing::ids::CorrelationId, crate::routing::ids::Tick};
use {
    aiperf_core::model::graph::model::GraphRecord,
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::TraceRecord,
};

use super::*;
use crate::scheduling::credit_work::ControllerCredit;

struct HeldGraphReports {
    commands: RefCell<VecDeque<ControllerWorkCommand>>,
    command_ready: tokio::sync::Notify,
    reports: RefCell<Vec<WorkerCreditEvent>>,
    hold_first_return: Cell<bool>,
    entered: tokio::sync::Notify,
    draining: tokio::sync::Notify,
    release: tokio::sync::Notify,
    failed: bool,
    first_return_calls: Cell<usize>,
}

impl HeldGraphReports {
    fn enqueue(&self, command: ControllerWorkCommand) {
        self.commands.borrow_mut().push_back(command);
        self.command_ready.notify_one();
    }
}

#[async_trait(?Send)]
impl CreditWorkSource for HeldGraphReports {
    async fn recv(&self) -> anyhow::Result<Option<ControllerWorkCommand>> {
        loop {
            let notified = self.command_ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let command = self.commands.borrow_mut().pop_front();
            if let Some(command) = command {
                return Ok(Some(command));
            }
            notified.await;
        }
    }

    async fn report(&self, event: WorkerCreditEvent) -> anyhow::Result<()> {
        if matches!(event, WorkerCreditEvent::Return { .. })
            && self.hold_first_return.replace(false)
        {
            self.first_return_calls
                .set(self.first_return_calls.get() + 1);
            self.entered.notify_one();
            self.release.notified().await;
            if self.failed {
                anyhow::bail!("fixture graph report failure");
            }
        }
        if matches!(event, WorkerCreditEvent::Dispatchable(false)) {
            self.draining.notify_one();
        }
        self.reports.borrow_mut().push(event);
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        2
    }
}

#[derive(Default)]
struct CancellableGraphPlacement {
    active: RefCell<HashMap<String, crate::graph::execution::TraceCancellation>>,
    started: tokio::sync::Notify,
    cleaned: Cell<usize>,
    stop_clock: Option<Rc<aiperf_core::clock::SimClock>>,
}

#[async_trait(?Send)]
impl TracePlacement for CancellableGraphPlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<crate::graph::execution::TraceCompletion, TraceError> {
        let cancellation = cancellation.ok_or_else(|| {
            TraceError::Other("test requires the source's exact trace authority".into())
        })?;
        let trace = program.profiling.trace.id;
        self.active
            .borrow_mut()
            .insert(trace.clone(), cancellation.clone());
        if self.active.borrow().len() == 2 {
            if let Some(clock) = &self.stop_clock {
                clock.advance_to(2);
            }
            self.started.notify_one();
        }
        cancellation.cancelled().await;
        self.active.borrow_mut().remove(&trace);
        self.cleaned.set(self.cleaned.get() + 1);
        Err(TraceError::Cancelled("named fixture cancellation".into()))
    }
    fn cancel_inflight(&self) -> Result<(), TraceError> {
        for cancellation in self.active.borrow().values() {
            cancellation.cancel();
        }
        Ok(())
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<crate::graph::execution::TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct CompletionReceipt {
    inner: Rc<dyn GraphTraceCompletionReporter>,
    completed: Rc<tokio::sync::Semaphore>,
}

#[async_trait(?Send)]
impl GraphTraceCompletionReporter for CompletionReceipt {
    async fn report_trace_complete(&self, result: &GraphTraceRunResult) {
        self.inner.report_trace_complete(result).await;
        self.completed.add_permits(1);
    }
}

#[test]
fn final_drain_keeps_control_live_at_a_full_report_window_and_cleans_up_on_report_failure() {
    for (duration_stop, failed) in [(false, false), (true, false), (false, true)] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let injected: Rc<dyn aiperf_core::clock::Clock> = clock.clone();
        aiperf_core::clock::drive_sim_body(clock.clone(), async {
            aiperf_core::clock::timeout(&injected, 10_000_000_000, async {
                let lane = Rc::new(HeldGraphReports {
                    commands: RefCell::new(VecDeque::from([credit(0, 0), credit(1, 1)])),
                    command_ready: tokio::sync::Notify::new(),
                    reports: RefCell::new(Vec::new()),
                    hold_first_return: Cell::new(true),
                    entered: tokio::sync::Notify::new(),
                    draining: tokio::sync::Notify::new(),
                    release: tokio::sync::Notify::new(),
                    failed,
                    first_return_calls: Cell::new(0),
                });
                let control = ControllerGraphLane::new(lane.clone());
                let source = control
                    .trace_source(
                        vec![template("a")],
                        PermutationDraw::sequential(),
                        0,
                        None,
                        true,
                    )
                    .unwrap();
                let terminal_receipts = Rc::new(tokio::sync::Semaphore::new(0));
                let backend = Rc::new(CancellableGraphPlacement {
                    stop_clock: duration_stop.then(|| clock.clone()),
                    ..Default::default()
                });
                let slots = Rc::new(crate::adaptive::SlotPool::new(2));
                let mut workload = crate::graph::workload::GraphWorkload::new(
                    clock.clone(),
                    source.clone(),
                    backend.clone(),
                )
                .with_admission(Rc::new(
                    crate::graph::workload::SlotPoolTraceAdmission::new(slots.clone()),
                ))
                .with_completion_reporter(Rc::new(CompletionReceipt {
                    inner: control.completion_reporter(),
                    completed: terminal_receipts.clone(),
                }));
                if duration_stop {
                    workload = workload.with_stop_policy(Rc::new(
                        crate::graph::workload::DurationGraphStop::new(1).unwrap(),
                    ));
                }
                let workload = Rc::new(workload);
                let task = tokio::task::spawn_local({
                    let workload = workload.clone();
                    async move { workload.execute().await }
                });
                backend.started.notified().await;
                assert_eq!(backend.active.borrow().len(), 2);
                if duration_stop {
                    lane.draining.notified().await;
                    assert!(source.finished.get());
                    assert!(
                        !source.boundary.get(),
                        "local duration stop must enter final drain before the remote boundary"
                    );
                }
                lane.enqueue(ControllerWorkCommand::FlushGraphWindow { phase: 0 });
                lane.enqueue(ControllerWorkCommand::PhaseComplete { phase: 0 });
                lane.enqueue(ControllerWorkCommand::Cancel {
                    credits: vec![CreditId(1)],
                });
                lane.entered.notified().await;
                assert_eq!(backend.cleaned.get(), 1);
                assert_eq!(
                    backend.active.borrow().len(),
                    1,
                    "named cancellation over-cancelled another trace"
                );
                lane.enqueue(ControllerWorkCommand::Ping { at: Tick(77) });
                control.reports.borrow_mut().adaptive = Some(
                    crate::scheduling::credit_work::signals::AdaptiveReportCursor::new(
                        0,
                        crate::adaptive::window::WindowStats {
                            successful_requests: Vec::new(),
                            errors: 3,
                            cancelled: 2,
                            elapsed_sec: 1.0,
                            start_ns: 0,
                            end_ns: 1_000_000_000,
                        },
                    ),
                );
                if !failed {
                    lane.enqueue(ControllerWorkCommand::Cancel {
                        credits: vec![CreditId(2)],
                    });
                    terminal_receipts.acquire_many(2).await.unwrap().forget();
                    assert_eq!(backend.cleaned.get(), 2);
                    assert!(control.ledger.traces.borrow().is_empty());
                    let first = slots
                        .try_acquire()
                        .expect("completed trace released admission before network");
                    let second = slots
                        .try_acquire()
                        .expect("other completed trace released admission before network");
                    assert_eq!(
                        control.ledger.outstanding(),
                        2,
                        "compact terminal obligations must remain charged"
                    );
                    assert_eq!(
                        lane.first_return_calls.get(),
                        1,
                        "pending report was replaced"
                    );
                    drop((first, second));
                }
                lane.release.notify_one();
                let outcome = task.await.unwrap();
                assert_eq!(clock.now_ns(), if duration_stop { 2 } else { 0 });
                assert_eq!(backend.cleaned.get(), 2);
                assert!(backend.active.borrow().is_empty());
                assert!(slots.try_acquire().is_some());
                if failed {
                    assert!(
                        outcome
                            .unwrap_err()
                            .0
                            .contains("fixture graph report failure")
                    );
                    assert_ne!(
                        control.ledger.outstanding(),
                        0,
                        "failed report cannot certify settlement"
                    );
                    assert!(
                        !lane.reports.borrow().iter().any(|event| matches!(
                            event,
                            WorkerCreditEvent::GraphWindowFlushed { .. }
                        )),
                        "failed reports cannot certify the final fence"
                    );
                } else {
                    let outcome = outcome.unwrap();
                    assert_eq!(outcome.admitted, 2);
                    assert_eq!(outcome.traces.len(), 2);
                    assert_eq!(outcome.cancelled, 2);
                    assert_eq!(outcome.completed, 0);
                    assert_eq!(outcome.failed, 0);
                    assert_eq!(control.ledger.outstanding(), 0);
                    assert!(
                        lane.reports
                            .borrow()
                            .contains(&WorkerCreditEvent::Pong { ping_at: Tick(77) })
                    );
                    assert_eq!(
                        lane.reports
                            .borrow()
                            .iter()
                            .filter(|event| matches!(
                                event,
                                WorkerCreditEvent::Return {
                                    kind: CreditReturnKind::Cancelled,
                                    ..
                                }
                            ))
                            .count(),
                        2
                    );
                    let reports = lane.reports.borrow();
                    let fence = reports
                        .iter()
                        .position(|event| {
                            matches!(event, WorkerCreditEvent::GraphWindowFlushed { phase: 0 })
                        })
                        .unwrap();
                    assert!(reports.iter().enumerate().all(|(index, event)| !matches!(
                        event,
                        WorkerCreditEvent::Return { .. } | WorkerCreditEvent::AdaptiveWindow { .. }
                    ) || index < fence));
                    assert_eq!(
                        reports
                            .iter()
                            .filter_map(|event| match event {
                                WorkerCreditEvent::AdaptiveWindow { stats, .. } =>
                                    Some(stats.errors),
                                _ => None,
                            })
                            .sum::<usize>(),
                        3
                    );
                }
            })
            .await
            .unwrap();
        });
    }
}

/// Scripted lane: hands out queued commands and records every report.
struct ScriptedLane {
    commands: RefCell<VecDeque<ControllerWorkCommand>>,
    reported: RefCell<Vec<WorkerCreditEvent>>,
    phase_entries: RefCell<Vec<u32>>,
    refuse_phase: Cell<bool>,
}

impl ScriptedLane {
    fn new(commands: Vec<ControllerWorkCommand>) -> Rc<Self> {
        Rc::new(Self {
            commands: RefCell::new(commands.into()),
            reported: RefCell::new(Vec::new()),
            phase_entries: RefCell::new(Vec::new()),
            refuse_phase: Cell::new(false),
        })
    }
}

#[async_trait(?Send)]
impl CreditWorkSource for ScriptedLane {
    fn enter_phase(&self, phase: u32) -> anyhow::Result<()> {
        if self.refuse_phase.get() {
            anyhow::bail!("phase admission refused");
        }
        self.phase_entries.borrow_mut().push(phase);
        Ok(())
    }

    async fn recv(&self) -> anyhow::Result<Option<ControllerWorkCommand>> {
        Ok(self.commands.borrow_mut().pop_front())
    }

    async fn report(&self, event: WorkerCreditEvent) -> anyhow::Result<()> {
        self.reported.borrow_mut().push(event);
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        4
    }
}

fn template(id: &str) -> GraphTraceProgram {
    GraphTraceProgram::static_graph(GraphTracePlan {
        graph: GraphRecord::default(),
        trace: TraceRecord {
            id: id.to_owned(),
            graph_ref: None,
            initial_state: std::collections::BTreeMap::new(),
        },
        arrival_offset_ns: None,
    })
}

fn credit(dispatch_ordinal: u64, conversation_index: u64) -> ControllerWorkCommand {
    ControllerWorkCommand::Credit(Box::new(ControllerCredit {
        execution_phase: 0,
        profiling: true,
        cache_bust: None,
        credit: CreditId(dispatch_ordinal + 1),
        x_correlation_id: CorrelationId::from(format!("session-{dispatch_ordinal}")),
        conversation_index,
        turn_index: 0,
        is_final_turn: true,
        dispatch_ordinal,
        phase_credit_index: dispatch_ordinal,
        dispatched_utc_ns: None,
        agentic: None,
        graph_loop: None,
    }))
}

#[test]
fn wrong_execution_phase_or_role_is_rejected_before_graph_enrollment() {
    for profiling in [false, true] {
        for wrong_phase in [false, true] {
            let ControllerWorkCommand::Credit(mut record) = credit(1, u64::MAX) else {
                panic!("unexpected test case")
            };
            record.execution_phase = if wrong_phase { 8 } else { 7 };
            record.profiling = if wrong_phase { profiling } else { !profiling };
            let lane = ScriptedLane::new(vec![ControllerWorkCommand::Credit(record)]);
            let graph_lane = ControllerGraphLane::new(lane);
            let source = graph_lane
                .trace_source(
                    vec![template("a")],
                    PermutationDraw::sequential(),
                    7,
                    None,
                    profiling,
                )
                .unwrap();
            let error =
                block_on(source.next_trace()).expect_err("invalid phase attribution refused");
            assert!(
                error.to_string().contains("execution phase/role"),
                "{error}"
            );
            assert_eq!(graph_lane.ledger().outstanding(), 0);
        }
    }
}

#[test]
fn matching_warmup_credit_is_accepted_and_enrolled() {
    let ControllerWorkCommand::Credit(mut record) = credit(1, 0) else {
        panic!("unexpected test case")
    };
    record.execution_phase = 7;
    record.profiling = false;
    let graph_lane =
        ControllerGraphLane::new(ScriptedLane::new(vec![ControllerWorkCommand::Credit(
            record,
        )]));
    let source = graph_lane
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            7,
            None,
            false,
        )
        .unwrap();
    let admitted = block_on(source.next_trace()).unwrap().unwrap();
    assert_eq!(admitted.profiling.trace.id, "phase-7::a::instance-1");
    assert_eq!(admitted.report_session_num, Some(1));
    assert_eq!(graph_lane.ledger().outstanding(), 1);
}

#[test]
fn resumed_source_rejects_wrong_role_without_consuming_frontier() {
    for profiling in [false, true] {
        let ControllerWorkCommand::Credit(mut record) = credit(1, 0) else {
            panic!("unexpected test case")
        };
        record.execution_phase = 7;
        record.profiling = !profiling;
        let graph_lane =
            ControllerGraphLane::new(ScriptedLane::new(vec![ControllerWorkCommand::Credit(
                record,
            )]));
        let frontier = Rc::new(crate::graph::workload::VecGraphTraceSource::new([
            template("warmup-frontier"),
        ]));
        let source = graph_lane.resumed_source(frontier.clone(), 7, profiling);
        let error = block_on(source.next_trace()).expect_err("wrong resumed role refused");
        assert!(
            error.to_string().contains("execution phase/role"),
            "{error}"
        );
        assert_eq!(graph_lane.ledger().outstanding(), 0);
        let retained = block_on(frontier.next_trace()).unwrap().unwrap();
        assert_eq!(retained.profiling.trace.id, "warmup-frontier");
    }
}

#[test]
fn loop_source_rejects_wrong_role_before_loop_rebuild() {
    use std::sync::Arc;

    use crate::agentx::scenario::LoopRules;
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use crate::graph::input::compile_dag_jsonl_input;
    use crate::graph::loop_plan::GraphLoopPlan;
    use crate::scheduling::credit_work::graph_loop::{GraphLoopInstance, GraphLoopInstanceKind};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let programs = block_on(compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "loop-role-control",
                "turns": [
                    {"messages": [{"role": "user", "content": "first"}], "timestamp": 0, "max_tokens": 1},
                    {"messages": [{"role": "user", "content": "last"}], "timestamp": 1000, "max_tokens": 1}
                ]
            }]))),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    ))
    .unwrap()
    .programs;
    let rules = LoopRules::new(0.0, 0.0, vec![1.0], 1.0).unwrap();
    let plan = Arc::new(GraphLoopPlan::build(&programs, &rules, 1, false).unwrap());
    let ControllerWorkCommand::Credit(mut record) = credit(1, 0) else {
        panic!("unexpected test case")
    };
    record.execution_phase = 7;
    record.profiling = false;
    record.graph_loop = Some(GraphLoopInstance {
        lane: 0,
        kind: GraphLoopInstanceKind::Replay {
            advances: 0,
            continues_primer: None,
        },
        loop_digest: plan.digest().unwrap(),
    });
    let mut matching_record = record.clone();
    matching_record.profiling = true;
    let graph_lane = ControllerGraphLane::new(ScriptedLane::new(vec![
        ControllerWorkCommand::Credit(record),
        ControllerWorkCommand::Credit(matching_record),
    ]));
    let graph_loop =
        Rc::new(graph_loop::ControllerGraphLoop::new(plan, 7, false, graph_lane.clone()).unwrap());
    let source = graph_lane.loop_source(graph_loop, 7, true);
    let error = block_on(source.next_trace()).expect_err("wrong loop role refused");
    assert!(
        error.to_string().contains("execution phase/role"),
        "{error}"
    );
    assert_eq!(graph_lane.ledger().outstanding(), 0);
    let admitted = block_on(source.next_trace()).unwrap().unwrap();
    assert_eq!(
        admitted.profiling.trace.id,
        "phase-7::loop-role-control::instance-1"
    );
    assert_eq!(graph_lane.ledger().outstanding(), 1);
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a current-thread runtime")
        .block_on(future)
}

struct TargetPlacement {
    limit: Cell<usize>,
    updates: Cell<usize>,
}
#[async_trait(?Send)]
impl TracePlacement for TargetPlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<crate::graph::execution::TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Err(TraceError::Other("unused test placement".into()))
    }
    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        self.limit.set(limit);
        self.updates.set(self.updates.get() + 1);
        Ok(())
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<crate::graph::execution::TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[test]
fn graph_phase_enters_only_when_executing_and_only_once() {
    let lane = ScriptedLane::new(vec![credit(0, 0), credit(1, 1)]);
    let control = ControllerGraphLane::new(lane.clone());
    let source = control
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .unwrap();
    let _later = control
        .trace_source(
            vec![template("later")],
            PermutationDraw::sequential(),
            1,
            None,
            true,
        )
        .unwrap();
    assert!(lane.phase_entries.borrow().is_empty());
    assert!(block_on(source.next_trace()).unwrap().is_some());
    assert!(block_on(source.next_trace()).unwrap().is_some());
    assert_eq!(*lane.phase_entries.borrow(), vec![0]);
}

#[test]
fn graph_phase_admission_failure_precedes_readiness_and_command_consumption() {
    let lane = ScriptedLane::new(vec![credit(0, 0)]);
    lane.refuse_phase.set(true);
    let control = ControllerGraphLane::new(lane.clone());
    let source = control
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .unwrap();
    let Err(error) = block_on(source.next_trace()) else {
        panic!("phase refusal");
    };
    assert!(error.to_string().contains("phase admission refused"));
    assert!(lane.phase_entries.borrow().is_empty());
    assert!(lane.reported.borrow().is_empty());
    assert_eq!(lane.commands.borrow().len(), 1);
}

#[test]
fn graph_node_targets_ack_applied_revision_without_stale_rollback() {
    let lane = ScriptedLane::new(vec![
        ControllerWorkCommand::GraphPrefillTarget {
            phase: 0,
            generation: 2,
            limit: 2,
        },
        ControllerWorkCommand::GraphPrefillTarget {
            phase: 0,
            generation: 1,
            limit: 1,
        },
        credit(0, 0),
    ]);
    let control = ControllerGraphLane::new(lane.clone());
    let placement = Rc::new(TargetPlacement {
        limit: Cell::new(4),
        updates: Cell::new(0),
    });
    control.bind_node_target(0, placement.clone(), Some(4));
    let source = control
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .unwrap();
    assert!(block_on(source.next_trace()).unwrap().is_some());
    block_on(control.drain_reports()).unwrap();
    assert_eq!(placement.limit.get(), 2);
    assert_eq!(placement.updates.get(), 1);
    assert_eq!(
        lane.reported
            .borrow()
            .iter()
            .filter(|event| matches!(
                event,
                WorkerCreditEvent::GraphPrefillApplied {
                    phase: 0,
                    generation: 2,
                    limit: 2
                }
            ))
            .count(),
        2
    );
}

#[test]
fn retained_lane_clones_do_not_own_placements_or_ack_expired_targets() {
    let lane = ScriptedLane::new(vec![]);
    let control = ControllerGraphLane::new(lane.clone());
    let retained = control.clone();
    let first: Rc<dyn TracePlacement> = Rc::new(TargetPlacement {
        limit: Cell::new(4),
        updates: Cell::new(0),
    });
    let first_lifetime = Rc::downgrade(&first);
    let second = Rc::new(TargetPlacement {
        limit: Cell::new(4),
        updates: Cell::new(0),
    });
    control.bind_node_target(0, first.clone(), Some(4));
    control.bind_node_target(1, second.clone(), Some(4));
    control.apply_node_target(0, 2, 2).unwrap();
    drop(first);
    assert!(
        first_lifetime.upgrade().is_none(),
        "node actuators cannot extend execution lifetime"
    );
    let error = retained.apply_node_target(0, 2, 2).unwrap_err();
    assert!(
        error.to_string().contains("no longer active"),
        "even a cached revision must not acknowledge a dead placement"
    );
    retained.apply_node_target(1, 3, 1).unwrap();
    assert_eq!(
        second.limit.get(),
        1,
        "another live phase and lane clone retain their actuator semantics"
    );
    block_on(retained.drain_reports()).unwrap();
    assert_eq!(
        lane.reported
            .borrow()
            .iter()
            .filter(|event| matches!(
                event,
                WorkerCreditEvent::GraphPrefillApplied { phase: 0, .. }
            ))
            .count(),
        1,
        "the expired target did not fabricate an acknowledgment"
    );
}

#[test]
fn owned_execution_returns_credit_without_waiting_for_node_reports() {
    use crate::graph::events::GraphExecutionEvent;
    use crate::graph::execution::TraceCompletion;

    for execution in [
        Ok(TraceCompletion::Exhausted),
        Err(TraceError::ProviderFailure),
        Err(TraceError::Cancelled("original cancellation".into())),
    ] {
        let lane = ScriptedLane::new(vec![]);
        let control = ControllerGraphLane::new(lane.clone());
        control.ledger.bind("trace".into(), CreditId(1)).unwrap();
        // There is deliberately no Record or TraceComplete yet. Native
        // report ownership remains live, but the sole controller slot is free.
        control.observe_execution(&GraphExecutionEvent::TraceFinished {
            trace_id: "trace".into(),
            node_count: 2,
            requires_node_records: true,
            result: execution.clone(),
        });
        block_on(control.finish_execution_returns()).unwrap();
        assert_eq!(control.ledger.outstanding(), 0);
        control.ledger.bind("next".into(), CreditId(2)).unwrap();
        // A workload waiter can deliver the same original terminal later.
        block_on(
            control
                .completion_reporter()
                .report_trace_complete(&GraphTraceRunResult {
                    trace_id: "trace".into(),
                    result: execution.clone(),
                }),
        );
        control.observe_execution(&GraphExecutionEvent::TraceComplete {
            trace_id: "trace".into(),
            node_count: 2,
            requires_node_records: true,
            result: execution.clone(),
        });
        block_on(control.finish_execution_returns()).unwrap();
        let reports = lane.reported.borrow();
        let returns = reports
            .iter()
            .filter(|event| matches!(event, WorkerCreditEvent::Return { .. }))
            .collect::<Vec<_>>();
        assert_eq!(
            returns.len(),
            1,
            "late reporting must not return credit twice"
        );
        assert!(
            matches!(returns[0], WorkerCreditEvent::Return { kind, .. } if *kind == graph_credit_return_kind(&execution))
        );
        assert_eq!(
            control.ledger.outstanding(),
            1,
            "the successor remains independently owned"
        );
    }
}

#[test]
fn graph_adaptive_bursts_split_exact_samples_and_count_failures_once() {
    let lane = ScriptedLane::new(vec![]);
    let count = crate::scheduling::credit_work::ADAPTIVE_WINDOW_REPORT_CHUNK + 7;
    let sample = crate::adaptive::window::RequestSample {
        request_latency_ns: 1000,
        ttft_ns: Some(1),
        inter_token_latency_ns: Some(500.0),
        output_sequence_length: Some(2),
    };
    let control = ControllerGraphLane::new(lane.clone());
    control.reports.borrow_mut().adaptive = Some(
        crate::scheduling::credit_work::signals::AdaptiveReportCursor::new(
            0,
            crate::adaptive::window::WindowStats {
                successful_requests: vec![sample; count],
                errors: 4,
                cancelled: 2,
                elapsed_sec: 1.0,
                start_ns: 0,
                end_ns: 1_000_000_000,
            },
        ),
    );
    block_on(control.drain_reports()).unwrap();
    let reports = lane.reported.borrow();
    let windows: Vec<_> = reports
        .iter()
        .filter_map(|event| match event {
            WorkerCreditEvent::AdaptiveWindow { stats, .. } => Some(stats),
            _ => None,
        })
        .collect();
    assert_eq!(windows.len(), 2);
    assert!(windows.iter().all(|window| window.successful_requests.len()
        <= crate::scheduling::credit_work::ADAPTIVE_WINDOW_REPORT_CHUNK));
    assert_eq!(
        windows
            .iter()
            .map(|window| window.successful_requests.len())
            .sum::<usize>(),
        count
    );
    assert_eq!(windows.iter().map(|window| window.errors).sum::<usize>(), 4);
    assert_eq!(
        windows.iter().map(|window| window.cancelled).sum::<usize>(),
        2
    );
}

#[test]
fn graph_adaptive_window_is_flushed_at_its_own_phase_boundary() {
    let lane = ScriptedLane::new(vec![
        ControllerWorkCommand::AdaptiveSustain { phase: 0 },
        ControllerWorkCommand::PhaseComplete { phase: 0 },
    ]);
    let graph_lane = ControllerGraphLane::new(lane.clone());
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    graph_lane
        .adaptive_sampler(0, clock, 1_000_000_000)
        .unwrap();
    let source = graph_lane
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            assert!(source.next_trace().await.unwrap().is_none());
            source.finish().await.unwrap();
        });
    assert!(
        lane.reported
            .borrow()
            .iter()
            .any(|event| matches!(event, WorkerCreditEvent::AdaptiveWindow { phase: 0, .. }))
    );
    assert!(graph_lane.adaptive.borrow().is_empty());
}

#[test]
fn a_credit_names_its_template_by_phase_credit_index_not_conversation_index() {
    // Every `conversation_index` here is a deliberate lie (always 0). A
    // source that read it would return template "a" three times.
    let lane = ScriptedLane::new(vec![
        credit(0, 0),
        credit(1, 0),
        credit(2, 0),
        ControllerWorkCommand::PhaseComplete { phase: 0 },
    ]);
    let source = ControllerGraphLane::new(lane.clone())
        .trace_source(
            vec![template("a"), template("b"), template("c")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .expect("a source over three templates");
    let drawn = block_on(async {
        let mut drawn = Vec::new();
        while let Some(plan) = source.next_trace().await.expect("a drawn trace") {
            drawn.push(plan.profiling.trace.id);
        }
        drawn
    });
    assert_eq!(
        drawn,
        vec![
            "phase-0::a::instance-0".to_owned(),
            "phase-0::b::instance-1".to_owned(),
            "phase-0::c::instance-2".to_owned()
        ]
    );
}

#[test]
fn controller_logical_identity_ignores_prior_transport_dispatches() {
    let mut reference = None;
    for prior_dispatches in [1, 2, 43] {
        let mut commands = (0..3)
            .map(|ordinal| {
                let mut command = credit(prior_dispatches + ordinal, 999);
                if let ControllerWorkCommand::Credit(credit) = &mut command {
                    credit.execution_phase = 1;
                    credit.phase_credit_index = ordinal;
                }
                command
            })
            .collect::<Vec<_>>();
        commands.push(ControllerWorkCommand::PhaseComplete { phase: 1 });
        let source = ControllerGraphLane::new(ScriptedLane::new(commands))
            .trace_source(
                vec![template("a"), template("b"), template("c")],
                PermutationDraw::shuffle(17),
                1,
                None,
                true,
            )
            .unwrap();
        let identities = block_on(async {
            let mut identities = Vec::new();
            while let Some(program) = source.next_trace().await.unwrap() {
                let id = aiperf_workloads::graph::request_identity::NodeRequestIdentities::new(
                    aiperf_workloads::graph::request_identity::worker_scope(17, 1, 0),
                )
                .mint(&program.profiling.trace.id, "node")
                .unwrap();
                identities.push((program.profiling.trace.id, program.report_session_num, id));
            }
            identities
        });
        assert_eq!(identities.len(), 3);
        assert_eq!(
            identities
                .iter()
                .map(|(_, report, _)| *report)
                .collect::<Vec<_>>(),
            [Some(0), Some(1), Some(2)]
        );
        if let Some(reference) = &reference {
            assert_eq!(reference, &identities);
        } else {
            reference = Some(identities);
        }
    }
}

#[test]
fn a_shuffled_run_draws_the_shuffled_order_the_autonomous_partition_would() {
    let templates = vec![template("a"), template("b"), template("c"), template("d")];
    let draw = PermutationDraw::shuffle(7);
    let expected: Vec<String> = (0..4)
        .map(|ordinal| {
            let index = PermutationDraw::shuffle(7).index(ordinal, templates.len());
            format!(
                "phase-0::{}::instance-{ordinal}",
                ["a", "b", "c", "d"][index]
            )
        })
        .collect();
    // The shuffle must actually reorder something, or this test would pass
    // against the sequential mapping it exists to distinguish.
    let sequential: Vec<String> = (0..4)
        .map(|ordinal| {
            format!(
                "phase-0::{}::instance-{ordinal}",
                ["a", "b", "c", "d"][ordinal as usize]
            )
        })
        .collect();
    assert_ne!(expected, sequential, "the shuffle draw reorders templates");

    let mut commands: Vec<_> = (0..4).map(|ordinal| credit(ordinal, ordinal)).collect();
    commands.push(ControllerWorkCommand::PhaseComplete { phase: 0 });
    let source = ControllerGraphLane::new(ScriptedLane::new(commands))
        .trace_source(templates, draw, 0, None, true)
        .expect("a source over four templates");
    let drawn = block_on(async {
        let mut drawn = Vec::new();
        while let Some(plan) = source.next_trace().await.expect("a drawn trace") {
            drawn.push(plan.profiling.trace.id);
        }
        drawn
    });
    assert_eq!(drawn, expected);
}

#[test]
fn a_full_pass_rotates_within_its_authored_epoch() {
    for start in [3, 4] {
        let mut commands: Vec<_> = (0..4).map(|ordinal| credit(ordinal, 999)).collect();
        commands.push(ControllerWorkCommand::PhaseComplete { phase: 0 });
        let source = ControllerGraphLane::new(ScriptedLane::new(commands))
            .trace_source(
                vec![template("a"), template("b"), template("c"), template("d")],
                PermutationDraw::shuffle(7),
                0,
                Some(start),
                true,
            )
            .expect("a full-pass source");
        let drawn = block_on(async {
            let mut drawn = Vec::new();
            while let Some(plan) = source.next_trace().await.expect("a drawn trace") {
                drawn.push(plan.profiling.trace.id);
            }
            drawn
        });
        let epoch_start = start - start % 4;
        let expected: Vec<String> = (0..4)
            .map(|phase_credit_index| {
                let ordinal = epoch_start + (start % 4 + phase_credit_index) % 4;
                let index = PermutationDraw::shuffle(7).index(ordinal, 4);
                format!(
                    "phase-0::{}::instance-{phase_credit_index}",
                    ["a", "b", "c", "d"][index]
                )
            })
            .collect();
        assert_eq!(drawn, expected, "global full-pass start {start}");
        let roots: std::collections::BTreeSet<_> = drawn
            .iter()
            .map(|id| {
                id.trim_start_matches("phase-0::")
                    .split("::instance-")
                    .next()
                    .unwrap()
            })
            .collect();
        assert_eq!(roots.len(), 4, "full pass must cover every root once");
    }
}

#[test]
fn the_first_phase_announces_the_lane_and_every_phase_joins_and_leaves() {
    let lane = ScriptedLane::new(vec![ControllerWorkCommand::PhaseComplete { phase: 0 }]);
    let graph_lane = ControllerGraphLane::new(lane.clone());
    let first = graph_lane
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .expect("phase 0 source");
    assert!(
        block_on(first.next_trace())
            .expect("phase 0 drains")
            .is_none()
    );
    block_on(first.finish()).unwrap();
    assert_eq!(
        lane.reported.borrow().as_slice(),
        &[
            WorkerCreditEvent::Connected { worker_slots: 4 },
            WorkerCreditEvent::Dispatchable(true),
            WorkerCreditEvent::GraphPhaseReady { phase: 0 },
            WorkerCreditEvent::Dispatchable(false),
        ]
    );

    lane.commands
        .borrow_mut()
        .push_back(ControllerWorkCommand::PhaseComplete { phase: 1 });
    lane.reported.borrow_mut().clear();
    let second = graph_lane
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            1,
            None,
            true,
        )
        .expect("phase 1 source");
    assert!(
        block_on(second.next_trace())
            .expect("phase 1 drains")
            .is_none()
    );
    block_on(second.finish()).unwrap();
    // No second `Connected`: it names the lane coming up, which happened once.
    assert_eq!(
        lane.reported.borrow().as_slice(),
        &[
            WorkerCreditEvent::Dispatchable(true),
            WorkerCreditEvent::GraphPhaseReady { phase: 1 },
            WorkerCreditEvent::Dispatchable(false),
        ]
    );
}

#[test]
fn an_older_phase_boundary_is_skipped_and_a_newer_one_fails_the_run() {
    let ControllerWorkCommand::Credit(mut current_credit) = credit(9, 9) else {
        panic!("unexpected test case")
    };
    current_credit.execution_phase = 1;
    let lane = ScriptedLane::new(vec![
        ControllerWorkCommand::PhaseComplete { phase: 0 },
        ControllerWorkCommand::Credit(current_credit),
        ControllerWorkCommand::PhaseComplete { phase: 1 },
    ]);
    let source = ControllerGraphLane::new(lane)
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            1,
            None,
            true,
        )
        .expect("phase 1 source");
    let drawn = block_on(source.next_trace()).expect("the stale boundary is skipped");
    assert_eq!(
        drawn.map(|plan| plan.profiling.trace.id),
        Some("phase-1::a::instance-9".to_owned())
    );

    let lane = ScriptedLane::new(vec![ControllerWorkCommand::PhaseComplete { phase: 2 }]);
    let source = ControllerGraphLane::new(lane)
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            1,
            None,
            true,
        )
        .expect("phase 1 source");
    let error = block_on(source.next_trace()).expect_err("a boundary ahead of this phase");
    assert!(
        error.0.contains("ahead of this phase"),
        "unexpected error: {error}"
    );
}

#[test]
fn a_ping_is_answered_without_producing_a_trace() {
    let lane = ScriptedLane::new(vec![
        ControllerWorkCommand::Ping { at: Tick(11) },
        ControllerWorkCommand::Shutdown,
    ]);
    let source = ControllerGraphLane::new(lane.clone())
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .expect("a source");
    assert!(block_on(source.next_trace()).expect("drains").is_none());
    block_on(source.finish()).unwrap();
    assert!(
        lane.reported
            .borrow()
            .contains(&WorkerCreditEvent::Pong { ping_at: Tick(11) })
    );
}

#[test]
fn a_closed_lane_ends_the_phase_instead_of_parking_forever() {
    let lane = ScriptedLane::new(Vec::new());
    let source = ControllerGraphLane::new(lane)
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .expect("a source");
    assert!(block_on(source.next_trace()).expect("drains").is_none());
}

#[test]
fn each_drained_trace_settles_exactly_the_credit_that_placed_it() {
    let lane = ScriptedLane::new(vec![
        credit(0, 0),
        credit(1, 1),
        ControllerWorkCommand::PhaseComplete { phase: 0 },
    ]);
    let graph_lane = ControllerGraphLane::new(lane.clone());
    let source = graph_lane
        .trace_source(
            vec![template("a"), template("b")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .expect("a source");
    let reporter = graph_lane.completion_reporter();
    block_on(async {
        let first = source
            .next_trace()
            .await
            .expect("a trace")
            .expect("present");
        let second = source
            .next_trace()
            .await
            .expect("a trace")
            .expect("present");
        assert_eq!(graph_lane.ledger().outstanding(), 2);
        reporter
            .report_trace_complete(&GraphTraceRunResult {
                trace_id: second.profiling.trace.id.clone(),
                result: Err(TraceError::Other("boom".into())),
            })
            .await;
        reporter
            .report_trace_complete(&GraphTraceRunResult {
                trace_id: first.profiling.trace.id.clone(),
                result: Ok(crate::graph::execution::TraceCompletion::Exhausted),
            })
            .await;
        source.finish().await.unwrap();
    });
    assert_eq!(graph_lane.ledger().outstanding(), 0);
    let returns: Vec<_> = lane
        .reported
        .borrow()
        .iter()
        .filter_map(|event| match event {
            WorkerCreditEvent::Return { credit, kind, .. } => Some((credit.0, *kind)),
            _ => None,
        })
        .collect();
    assert_eq!(
        returns,
        vec![(2, CreditReturnKind::Failed), (1, CreditReturnKind::Normal)]
    );
}

/// A graph lane executes whole authored traces only. An agentic
/// replay node handed to it is refused before any trace is bound — never
/// executed as a whole trace under the node's identity.
#[test]
fn graph_lane_refuses_an_agentic_replay_node_credit() {
    let ControllerWorkCommand::Credit(mut node) = credit(0, 0) else {
        panic!("unexpected test case")
    };
    node.agentic = Some(Box::new(
        crate::scheduling::credit_work::agentic::AgenticTurnIdentity {
            request_uuid: uuid::Uuid::nil(),
            template_id: "trace-a::agent-1".into(),
            session_id: "session".into(),
            request_correlation_id: "request".into(),
            turn_index: 0,
            num_turns: 1,
            max_output_tokens: 1,
            input_length: 1,
            session_values: Vec::new(),
            agent_depth: 1,
            is_spawn: true,
            parent_correlation_id: Some("parent".into()),
            root_correlation_id: Some("root".into()),
            cache_bust_marker: None,
            cache_bust_target: None,
            phase_index: 0,
            body_digest: [0; 32],
            outside_slice: false,
            slice_lane: None,
            output_token_limit_override: None,
        },
    ));
    let lane = ScriptedLane::new(vec![ControllerWorkCommand::Credit(node)]);
    let control = ControllerGraphLane::new(lane.clone());
    let source = control
        .trace_source(
            vec![template("a")],
            PermutationDraw::sequential(),
            0,
            None,
            true,
        )
        .unwrap();
    let Err(error) = block_on(source.next_trace()) else {
        panic!("an agentic node must not become a whole-trace plan");
    };
    assert!(
        error.to_string().contains("whole-trace credits only"),
        "{error}"
    );
}
