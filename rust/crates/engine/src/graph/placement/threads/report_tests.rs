// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original placement-task custody beyond execution delivery and waiter abort.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, TraceRecord};
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::graph::errors::ToolEnvironmentStage;
use aiperf_workloads::graph::placement::LocalTracePlacement;
use aiperf_workloads::graph::workload::{
    GraphTraceCompletionReporter, GraphTraceRunResult, GraphWorkload, SlotPoolTraceAdmission,
    VecGraphTraceSource,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
enum ExecutionCase {
    Completed,
    Cancelled,
    ToolFailure,
}

impl ExecutionCase {
    fn result(self) -> Result<TraceCompletion, TraceError> {
        match self {
            Self::Completed => Ok(TraceCompletion::Exhausted),
            Self::Cancelled => Err(TraceError::Cancelled("original cancellation".into())),
            Self::ToolFailure => Err(TraceError::ToolEnvironment {
                stage: ToolEnvironmentStage::Exec,
                message: "original tool failure".into(),
            }),
        }
    }
}

struct State {
    case: ExecutionCase,
    report_failure: bool,
    report_started: AtomicUsize,
    first_finished: AtomicUsize,
    release: tokio::sync::Semaphore,
}

struct Factory(Arc<State>);
struct Backend(Arc<State>);

impl TracePlacementFactory for Factory {
    fn create_backend(
        &self,
        _worker_id: usize,
        _clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        Ok(Rc::new(Backend(self.0.clone())))
    }
}

#[async_trait(?Send)]
impl TracePlacement for Backend {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        self.0.case.result()
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        self.0.report_started.fetch_add(1, Ordering::SeqCst);
        if trace_id == "first" {
            self.0.release.acquire().await.unwrap().forget();
            self.0.first_finished.fetch_add(1, Ordering::SeqCst);
            if self.0.report_failure {
                return aiperf_workloads::graph::execution::TraceFinalization {
                    execution,
                    reporting: Err(TraceError::Other("required report evidence failed".into())),
                    retirement: Ok(()),
                };
            }
        }
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }

    fn set_prefill_limit(&self, _limit: usize) -> Result<(), TraceError> {
        Ok(())
    }
}

fn plan(id: &str) -> GraphTraceProgram {
    GraphTraceProgram::static_graph(GraphTracePlan {
        graph: GraphRecord::default(),
        trace: TraceRecord {
            id: id.into(),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    })
}

fn state(case: ExecutionCase, report_failure: bool) -> Arc<State> {
    Arc::new(State {
        case,
        report_failure,
        report_started: AtomicUsize::new(0),
        first_finished: AtomicUsize::new(0),
        release: tokio::sync::Semaphore::new(0),
    })
}

fn local(body: impl std::future::Future<Output = ()>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    LocalSet::new().block_on(&runtime, body);
}

#[test]
fn original_local_and_thread_tasks_finish_after_successful_send_and_aborted_report_waiter() {
    for threaded in [false, true] {
        for case in [
            ExecutionCase::Completed,
            ExecutionCase::Cancelled,
            ExecutionCase::ToolFailure,
        ] {
            for report_failure in [false, true] {
                local(async {
                    let state = state(case, report_failure);
                    let factory = Arc::new(Factory(state.clone()));
                    let placement: Rc<dyn TracePlacement> = if threaded {
                        Rc::new(ThreadPerCoreTracePlacement::new(1, factory).unwrap())
                    } else {
                        Rc::new(
                            LocalTracePlacement::new(factory, Rc::new(SimClock::new())).unwrap(),
                        )
                    };
                    let (delivered, execution) = oneshot::channel();
                    let caller = tokio::task::spawn_local({
                        let placement = placement.clone();
                        async move {
                            let original = placement.execute_trace(plan("first"), None).await;
                            delivered.send(original.clone()).unwrap();
                            placement.finish_trace_reports("first", original).await
                        }
                    });
                    assert_eq!(execution.await.unwrap(), case.result());
                    // For the threaded placement this ordered synchronous control
                    // also proves the worker accepted the parked finish waiter
                    // without blocking its control plane on the report gate.
                    placement.set_prefill_limit(1).unwrap();
                    caller.abort();
                    assert!(caller.await.unwrap_err().is_cancelled());
                    assert_eq!(state.first_finished.load(Ordering::SeqCst), 0);
                    state.release.add_permits(1);
                    let result = placement
                        .finish_trace_reports(
                            "first",
                            Err(TraceError::Cancelled("abandoned waiter fallback".into())),
                        )
                        .await;
                    assert_eq!(
                        result.execution,
                        case.result(),
                        "cached original classification wins the recovery caller's fallback"
                    );
                    result.retirement.unwrap();
                    if report_failure {
                        assert!(
                            result
                                .reporting
                                .unwrap_err()
                                .to_string()
                                .contains("required report evidence failed")
                        );
                    } else {
                        result.reporting.unwrap();
                    }
                    assert_eq!(state.report_started.load(Ordering::SeqCst), 1);
                    assert_eq!(state.first_finished.load(Ordering::SeqCst), 1);
                    drop(placement);
                });
            }
        }
    }
}

struct ReturnedProbe {
    returns: Rc<RefCell<Vec<GraphTraceRunResult>>>,
    second: RefCell<Option<oneshot::Sender<()>>>,
}

#[async_trait(?Send)]
impl GraphTraceCompletionReporter for ReturnedProbe {
    async fn report_trace_complete(&self, result: &GraphTraceRunResult) {
        self.returns.borrow_mut().push(result.clone());
        if result.trace_id == "second"
            && let Some(second) = self.second.borrow_mut().take()
        {
            second.send(()).unwrap();
        }
    }
}

#[test]
fn root_concurrency_one_admits_successor_before_first_ordinary_report_finishes() {
    let clock = Rc::new(SimClock::new());
    let state = state(ExecutionCase::Completed, false);
    let factory = Arc::new(Factory(state.clone()));
    let placement = Rc::new(LocalTracePlacement::new(factory, clock.clone()).unwrap());
    let slots = Rc::new(SlotPool::new(1));
    let returns = Rc::new(RefCell::new(Vec::new()));
    let (second, second_returned) = oneshot::channel();
    let workload = GraphWorkload::new(
        clock.clone(),
        Rc::new(VecGraphTraceSource::new([plan("first"), plan("second")])),
        placement,
    )
    .with_admission(Rc::new(SlotPoolTraceAdmission::new(slots.clone())))
    .with_completion_reporter(Rc::new(ReturnedProbe {
        returns: returns.clone(),
        second: RefCell::new(Some(second)),
    }));
    let body = async move {
        let release = async {
            second_returned.await.unwrap();
            assert_eq!(
                returns.borrow().len(),
                2,
                "both execution returns occurred before the first reporting receipt"
            );
            assert_eq!(state.first_finished.load(Ordering::SeqCst), 0);
            let permit = slots
                .try_acquire()
                .expect("execution returned the only root slot");
            drop(permit);
            state.release.add_permits(1);
        };
        let (result, ()) = tokio::join!(workload.execute(), release);
        let result = result.unwrap();
        assert_eq!(result.completed, 2);
        assert_eq!(state.first_finished.load(Ordering::SeqCst), 1);
    };
    let outcome = aiperf_core::clock::driver::drive_sim(clock, move |_| body);
    assert!(
        !outcome.deadlocked,
        "root/report custody must finish inside the production virtual pump"
    );
}
