// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual single-root admission returns independently of native HTTP reports.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::workload::{
    GraphTraceCompletionReporter, GraphTraceRunResult, GraphWorkload, SlotPoolTraceAdmission,
    VecGraphTraceSource,
};
use anyhow::Result;
use tokio::sync::mpsc;
use {
    aiperf_engine::graph::execution::GraphCaptureSwitches,
    aiperf_engine::graph::execution::GraphEndpointRuntimeFactory,
    aiperf_engine::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::events::GraphExecutionEventSink,
    aiperf_workloads::graph::events::GraphNodeFinished,
};
use {
    aiperf_engine::graph::execution::integration_support::GraphWorkerProbe,
    aiperf_engine::graph::execution::integration_support::channel_event_sink_for_probe,
    aiperf_workloads::graph::events::GraphReportSessionSequence,
};

use crate::graph_integration::graph_report_fixtures::{
    HeldGraphReportCounts, ReleaseGraphReportCounts, spawn_mock, two_node_program, worker_parts,
};

#[derive(Default)]
struct RootState {
    nodes: Vec<GraphNodeFinished>,
    rows: Vec<CapturedRecord>,
    executions: Vec<String>,
    reports: Vec<String>,
}

#[derive(Default)]
struct RootEvents(Mutex<RootState>);

impl GraphExecutionEventSink for RootEvents {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        let mut state = self.0.lock().unwrap();
        match event {
            GraphExecutionEvent::NodeFinished { finished, .. } => state.nodes.push(finished),
            GraphExecutionEvent::Record { record, .. } => state.rows.push(*record),
            GraphExecutionEvent::TraceFinished {
                trace_id, result, ..
            } => {
                assert!(result.is_ok());
                state.executions.push(trace_id);
            }
            GraphExecutionEvent::TraceComplete {
                trace_id, result, ..
            } => {
                assert!(result.is_ok());
                state.reports.push(trace_id);
            }
            GraphExecutionEvent::ReportFailure { error, .. } => {
                panic!("unexpected native reporting failure: {error}")
            }
            _ => {}
        }
        Ok(())
    }
}

fn assert_joined_rows(state: &RootState) {
    assert_eq!(state.rows.len(), 4);
    assert_eq!(state.nodes.len(), 4);
    let original = state
        .nodes
        .iter()
        .map(|node| (node.uuid, node.settlement.at_ns))
        .collect::<HashMap<_, _>>();
    assert_eq!(original.len(), 4, "distinct original operation identities");
    let rows = state
        .rows
        .iter()
        .map(|row| row.uuid)
        .collect::<HashSet<_>>();
    assert_eq!(
        rows.len(),
        4,
        "no duplicated row may replace a missing original"
    );
    assert_eq!(rows, original.keys().copied().collect::<HashSet<_>>());
    for row in &state.rows {
        assert_eq!(Some(&row.ingest.end_ns), original.get(&row.uuid));
        assert_eq!(row.output.response_text.as_deref(), Some("ab"));
        assert_eq!(row.ingest.tokens.output_sequence_length(), Some(2));
    }
}

struct RootReturns {
    executions: Rc<RefCell<Vec<String>>>,
    second: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
}

#[async_trait::async_trait(?Send)]
impl GraphTraceCompletionReporter for RootReturns {
    async fn report_trace_complete(&self, result: &GraphTraceRunResult) {
        assert!(result.result.is_ok());
        self.executions.borrow_mut().push(result.trace_id.clone());
        if result.trace_id == "second-root"
            && let Some(second) = self.second.borrow_mut().take()
        {
            second.send(()).unwrap();
        }
    }
}

async fn prepare_worker(
    clock: Rc<dyn Clock>,
    events: Arc<dyn GraphExecutionEventSink>,
) -> (
    GraphWorkerProbe,
    GraphTraceProgram,
    ReleaseGraphReportCounts,
    tokio::sync::oneshot::Receiver<()>,
) {
    let origin = clock.now_ns();
    let url = spawn_mock().await;
    let (entered, counting) = tokio::sync::oneshot::channel();
    let counts = Arc::new(HeldGraphReportCounts {
        released: Mutex::new(false),
        changed: std::sync::Condvar::new(),
        entered: Mutex::new(Some(entered)),
    });
    let release = ReleaseGraphReportCounts(counts.clone());
    let factory = PreparedRunnerGraphEndpointRuntimeFactory::new(
        EndpointRegistry::builtin().unwrap(),
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            config: RawEndpointConfig {
                urls: vec![url],
                streaming: true,
                use_server_token_count: false,
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }]),
        Some(RecordTokenAccounting::new(
            counts,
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
    let (template, segments) = two_node_program("first-root", false);
    let endpoint_runtime = factory.prepare_worker(clock.clone(), origin, "m").unwrap();
    let worker = GraphWorkerProbe::new(worker_parts(
        clock,
        endpoint_runtime,
        segments,
        origin,
        events,
    ));
    (worker, template, release, counting)
}

#[test]
fn actual_http_root_concurrency_one_admits_next_trace_before_held_reports() {
    let clock = RealClock::new();
    let driven = clock.clone();
    let outcome = driven.drive(Box::pin(async move {
        let clock: Rc<dyn Clock> = clock;
        let events = Arc::new(RootEvents::default());
        let (worker, first, release, counting) =
            prepare_worker(clock.clone(), events.clone()).await;
        let mut second = first.clone();
        second.profiling.trace.id = "second-root".into();
        let placement = worker.observed_placement(
            events.clone(),
            true,
            Some(GraphReportSessionSequence::new(None)),
        );
        let slots = Rc::new(SlotPool::new(1));
        let executions = Rc::new(RefCell::new(Vec::new()));
        let source = Rc::new(VecGraphTraceSource::new([first, second]));
        let (second, returned) = tokio::sync::oneshot::channel();
        let workload = Rc::new(
            GraphWorkload::new(clock.clone(), source, placement)
                .with_admission(Rc::new(SlotPoolTraceAdmission::new(slots.clone())))
                .with_completion_reporter(Rc::new(RootReturns {
                    executions: executions.clone(),
                    second: RefCell::new(Some(second)),
                })),
        );
        let running = tokio::task::spawn_local({
            let workload = workload.clone();
            async move { workload.execute().await }
        });
        timeout(&clock, 10_000_000_000, counting)
            .await
            .unwrap()
            .unwrap();
        timeout(&clock, 10_000_000_000, returned)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(*executions.borrow(), ["first-root", "second-root"]);
        let permit = slots
            .try_acquire()
            .expect("both genuine executions returned the sole root permit before reports");
        drop(permit);
        {
            let state = events.0.lock().unwrap();
            assert_eq!(state.executions, ["first-root", "second-root"]);
            assert_eq!(state.nodes.len(), 4);
            assert!(state.rows.is_empty());
            assert!(state.reports.is_empty());
        }
        assert!(
            !running.is_finished(),
            "exhausted source still owes actual native reports"
        );
        assert_eq!(worker.pending_trace_count(), 2);
        drop(release);
        let report = timeout(&clock, 10_000_000_000, running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                report.admitted,
                report.completed,
                report.failed,
                report.cancelled
            ),
            (2, 2, 0, 0)
        );
        assert_eq!(
            executions.borrow().len(),
            2,
            "report tails cannot return root execution twice"
        );
        let state = events.0.lock().unwrap();
        assert_eq!(state.reports.len(), 2);
        assert_joined_rows(&state);
        assert!(worker.pending_trace_count() == 0);
    }));
    assert!(!outcome.deadlocked);
}

mod controller {
    use super::*;
    use aiperf_workloads::graph::credit_work::ControllerGraphLane;
    use aiperf_workloads::graph::tstar::PermutationDraw;
    use aiperf_workloads::routing::events::CreditReturnKind;
    use aiperf_workloads::routing::ids::{CorrelationId, CreditId};
    use aiperf_workloads::scheduling::credit_work::{
        ControllerCredit, ControllerWorkCommand, CreditWorkSource, WorkerCreditEvent,
    };
    use std::collections::VecDeque;

    struct OneCreditLane {
        commands: RefCell<VecDeque<ControllerWorkCommand>>,
        changed: tokio::sync::Notify,
        outstanding: Cell<Option<CreditId>>,
        returns: RefCell<Vec<(CreditId, CreditReturnKind)>>,
        second: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
    }

    fn credit(ordinal: u64) -> ControllerWorkCommand {
        ControllerWorkCommand::Credit(Box::new(ControllerCredit {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(ordinal + 1),
            x_correlation_id: CorrelationId::from(format!("session-{ordinal}")),
            conversation_index: ordinal,
            turn_index: 0,
            is_final_turn: true,
            dispatch_ordinal: ordinal,
            phase_credit_index: ordinal,
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        }))
    }

    #[async_trait::async_trait(?Send)]
    impl CreditWorkSource for OneCreditLane {
        async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
            loop {
                let changed = self.changed.notified();
                tokio::pin!(changed);
                changed.as_mut().enable();
                let command = self.commands.borrow_mut().pop_front();
                if let Some(command) = command {
                    if let ControllerWorkCommand::Credit(credit) = &command {
                        assert!(
                            self.outstanding.replace(Some(credit.credit)).is_none(),
                            "the controller grants only one execution credit"
                        );
                    }
                    return Ok(Some(command));
                }
                changed.await;
            }
        }

        async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
            if let WorkerCreditEvent::Return { credit, kind, .. } = event {
                assert_eq!(
                    self.outstanding.replace(None),
                    Some(credit),
                    "one genuine return for the currently held credit"
                );
                assert_eq!(kind, CreditReturnKind::Normal);
                self.returns.borrow_mut().push((credit, kind));
                if credit == CreditId(1) {
                    self.commands.borrow_mut().push_back(self::credit(1));
                } else {
                    assert_eq!(credit, CreditId(2));
                    self.commands
                        .borrow_mut()
                        .push_back(ControllerWorkCommand::PhaseComplete { phase: 0 });
                    self.second.borrow_mut().take().unwrap().send(()).unwrap();
                }
                self.changed.notify_one();
            }
            Ok(())
        }

        fn worker_slots(&self) -> u32 {
            1
        }
    }

    #[test]
    fn actual_http_controller_credit_one_recycles_before_held_native_reports() {
        let clock = RealClock::new();
        let driven = clock.clone();
        let outcome = driven.drive(Box::pin(async move {
            let clock: Rc<dyn Clock> = clock;
            let (second, returned) = tokio::sync::oneshot::channel();
            let lane = Rc::new(OneCreditLane {
                commands: RefCell::new(VecDeque::from([credit(0)])),
                changed: tokio::sync::Notify::new(),
                outstanding: Cell::new(None),
                returns: RefCell::new(Vec::new()),
                second: RefCell::new(Some(second)),
            });
            let control = ControllerGraphLane::new(lane.clone());
            let events = Arc::new(RootEvents::default());
            let (sender, mut receiver) = mpsc::unbounded_channel();
            let (settled, executions_drained) = tokio::sync::oneshot::channel();
            let emitted: Arc<dyn GraphExecutionEventSink> = channel_event_sink_for_probe(sender);
            let (worker, template, release, counting) =
                prepare_worker(clock.clone(), emitted.clone()).await;
            let draining = tokio::task::spawn_local({
                let control = control.clone();
                let events = events.clone();
                async move {
                    let mut settled = Some(settled);
                    while let Some(event) = receiver.recv().await {
                        control.observe_execution(&event);
                        events.emit(event).unwrap();
                        let state = events.0.lock().unwrap();
                        if state.executions.len() == 2
                            && let Some(settled) = settled.take()
                        {
                            settled.send(()).unwrap();
                        }
                        if state.reports.len() == 2 {
                            break;
                        }
                    }
                }
            });
            let placement = worker.observed_placement(
                emitted,
                true,
                Some(GraphReportSessionSequence::new(None)),
            );
            let source = control
                .trace_source(vec![template], PermutationDraw::sequential(), 0, None, true)
                .unwrap();
            let workload = GraphWorkload::new(clock.clone(), source, placement)
                .with_completion_reporter(control.completion_reporter());
            let running = tokio::task::spawn_local(async move { workload.execute().await });
            timeout(&clock, 10_000_000_000, counting)
                .await
                .unwrap()
                .unwrap();
            timeout(&clock, 10_000_000_000, returned)
                .await
                .unwrap()
                .unwrap();
            timeout(&clock, 10_000_000_000, executions_drained)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                lane.returns.borrow().as_slice(),
                [
                    (CreditId(1), CreditReturnKind::Normal),
                    (CreditId(2), CreditReturnKind::Normal)
                ]
            );
            assert_eq!(lane.outstanding.get(), None);
            assert_eq!(control.ledger().outstanding(), 0);
            {
                let state = events.0.lock().unwrap();
                assert_eq!(state.executions.len(), 2);
                assert_eq!(state.nodes.len(), 4);
                assert!(state.rows.is_empty());
                assert!(state.reports.is_empty());
            }
            assert_eq!(worker.pending_trace_count(), 2);
            assert!(!running.is_finished());
            drop(release);
            let report = timeout(&clock, 10_000_000_000, running)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(
                (report.admitted, report.completed, report.failed),
                (2, 2, 0)
            );
            timeout(&clock, 10_000_000_000, draining)
                .await
                .unwrap()
                .unwrap();
            assert_joined_rows(&events.0.lock().unwrap());
            assert_eq!(
                lane.returns.borrow().len(),
                2,
                "late Record/TraceComplete and reporter fallback never return a credit twice"
            );
            assert_eq!(control.ledger().outstanding(), 0);
            assert!(worker.pending_trace_count() == 0);
        }));
        assert!(!outcome.deadlocked);
    }
}
