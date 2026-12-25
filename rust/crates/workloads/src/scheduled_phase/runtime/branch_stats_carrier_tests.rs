// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-final branch snapshots are drained values, not later ledger aliases.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::timing::{NoopPhaseObserver, StopConfig};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::report::report_output::BranchStats;
use async_trait::async_trait;
use {crate::timing::ClockPhaseRunner, crate::timing::NoopPhaseExecution};

use super::*;

struct NoDispatch;

#[async_trait(?Send)]
impl TurnDispatcher for NoDispatch {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("branch carrier tests must not dispatch a request")
    }
}

struct NoBranchWorkload;

#[async_trait(?Send)]
impl Workload for NoBranchWorkload {
    fn name(&self) -> &'static str {
        "no_branches"
    }

    async fn execute(&self, _: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        Ok(())
    }
}

struct SnapshotWorkload {
    state: Rc<Cell<Option<BranchStats>>>,
    reads: Rc<RefCell<Vec<i64>>>,
    clock: Rc<dyn Clock>,
}

#[async_trait(?Send)]
impl Workload for SnapshotWorkload {
    fn name(&self) -> &'static str {
        "branch_snapshot"
    }

    async fn execute(&self, _: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        Ok(())
    }

    fn branch_stats_snapshot(&self) -> Option<BranchStats> {
        self.reads.borrow_mut().push(self.clock.now_ns());
        self.state.get()
    }
}

struct CaptureContextFactory(RefCell<Option<PhaseContext>>);

impl PhaseExecutionFactory for CaptureContextFactory {
    fn create(&self, _: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        *self.0.borrow_mut() = Some(context);
        Rc::new(NoopPhaseExecution)
    }
}

fn context(clock: Rc<dyn Clock>) -> PhaseContext {
    let factory = Rc::new(CaptureContextFactory(RefCell::new(None)));
    let _runner = ClockPhaseRunner::new(
        PhaseConfig::new("carrier", PhaseKind::Profiling, StopConfig::default()),
        clock,
        Rc::new(NoopPhaseObserver),
        factory.clone(),
    )
    .unwrap();
    factory.0.borrow().clone().unwrap()
}

fn execution(
    clock: Rc<dyn Clock>,
    workload: Rc<dyn Workload>,
    defer_report: bool,
    sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>,
) -> ScheduledPhaseExecution {
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(NoDispatch);
    let measured = super::test_support::measured_runtime(
        clock.clone(),
        0,
        dispatcher.clone(),
        StopConfig::default(),
        false,
        aiperf_core::model::metrics::MetricsConfig::default(),
        crate::timing::Phase::Profiling,
    );
    ScheduledPhaseExecution {
        phase_id: "carrier".into(),
        clock: clock.clone(),
        workload,
        runtime: measured.runtime,
        native_metrics: measured.native_metrics,
        tracker: Rc::new(PhaseDispatchTracker::new(context(clock))),
        wait_for_natural_drain: false,
        credit_returns: CreditReturnDemux::new(dispatcher),
        controller: Rc::new(NoopScheduledPhaseController),
        resources: Rc::new(NoopScheduledPhaseResources),
        sidecars,
        reports: Rc::new(RefCell::new(Vec::new())),
        defer_report,
        finalized: Cell::new(false),
    }
}

struct MutatingFinishSidecar {
    clock: Rc<dyn Clock>,
    state: Rc<Cell<Option<BranchStats>>>,
    reads: Rc<RefCell<Vec<i64>>>,
    replacement: BranchStats,
}

impl ScheduledPhaseSidecar for MutatingFinishSidecar {
    fn start(&self) -> LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> LocalPhaseFuture<anyhow::Result<()>> {
        // This runs after the snapshot must already have been frozen. Yielding
        // then mutating the source detects a late/aliased sidecar-time read.
        assert_eq!(&*self.reads.borrow(), &[5_000_000]);
        let clock = self.clock.clone();
        let state = self.state.clone();
        let replacement = self.replacement;
        Box::pin(async move {
            clock.sleep(2_000_000).await;
            state.set(Some(replacement));
            Ok(())
        })
    }
}

fn assert_frozen_after_drain(defer_report: bool) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let initial = BranchStats {
        children_spawned: 1,
        ..Default::default()
    };
    let drained = BranchStats {
        children_spawned: 2,
        children_completed: 1,
        children_errored: 1,
        parents_suspended: 1,
        parents_resumed: 1,
        ..Default::default()
    };
    let poisoned = BranchStats {
        children_spawned: 999,
        ..Default::default()
    };
    let state = Rc::new(Cell::new(Some(initial)));
    let reads = Rc::new(RefCell::new(Vec::new()));
    let workload = Rc::new(SnapshotWorkload {
        state: state.clone(),
        reads: reads.clone(),
        clock: runtime_clock.clone(),
    });
    let output = Rc::new(RefCell::new(None));
    let captured = output.clone();
    let later_state = state.clone();
    let seen_reads = reads.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let sidecar = Rc::new(MutatingFinishSidecar {
            clock: runtime_clock.clone(),
            state: later_state.clone(),
            reads: seen_reads.clone(),
            replacement: poisoned,
        });
        let execution = execution(runtime_clock.clone(), workload, defer_report, vec![sidecar]);
        let clock_for_drain = runtime_clock.clone();
        let state_for_drain = later_state.clone();
        execution
            .runtime
            .scheduler()
            .execute_async(Box::pin(async move {
                clock_for_drain.sleep(5_000_000).await;
                state_for_drain.set(Some(drained));
            }));
        assert_eq!(execution.runtime.scheduler().task_count(), 1);
        let finalization = execution.finalize(true);
        assert!(
            seen_reads.borrow().is_empty(),
            "constructing finalize cannot sample before drain"
        );
        finalization.await.unwrap();
        assert_eq!(runtime_clock.now_ns(), 7_000_000);
        assert_eq!(&*seen_reads.borrow(), &[5_000_000]);
        assert_eq!(later_state.get(), Some(poisoned));
        assert_eq!(execution.runtime.scheduler().task_count(), 0);
        execution.finalize(true).await.unwrap();
        assert_eq!(
            execution.reports.borrow().len(),
            1,
            "finalize is idempotent"
        );
        assert_eq!(seen_reads.borrow().len(), 1);
        let (_, pending) = execution.reports.borrow_mut().pop().unwrap();
        if defer_report {
            assert!(matches!(
                &pending,
                PendingScheduledPhaseReport::Deferred { .. }
            ));
        } else {
            assert!(matches!(
                &pending,
                PendingScheduledPhaseReport::Finalized(_)
            ));
        }
        *captured.borrow_mut() = Some(pending);
    });
    assert!(!outcome.deadlocked);
    // Reduction really occurs outside the LocalSet, after another source change.
    state.set(Some(BranchStats {
        children_spawned: 1234,
        ..Default::default()
    }));
    let report = output.borrow_mut().take().unwrap().finish();
    assert_eq!(report.branch_stats, Some(drained));
    assert_eq!(
        reads.borrow().len(),
        1,
        "deferred reduction cannot re-read the workload"
    );
    let serialized = serde_json::to_value(&report).unwrap();
    assert_eq!(
        serialized["branch_stats"],
        serde_json::to_value(drained).unwrap()
    );
    assert_eq!(drained.graphs_admitted, 0);
    assert_eq!(drained.graphs_completed_to_end, 0);
}

#[test]
fn finalized_branch_carrier_freezes_after_drain_before_sidecar_yield() {
    assert_frozen_after_drain(false);
}

#[test]
fn deferred_branch_carrier_preserves_frozen_value_outside_local_set() {
    assert_frozen_after_drain(true);
}

#[test]
fn default_nonbranch_workload_keeps_carrier_absent_in_both_report_paths() {
    assert_eq!(NoBranchWorkload.branch_stats_snapshot(), None);
    for defer_report in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let execution = execution(
                runtime_clock,
                Rc::new(NoBranchWorkload),
                defer_report,
                Vec::new(),
            );
            execution.finalize(true).await.unwrap();
            let (_, pending) = execution.reports.borrow_mut().pop().unwrap();
            let report = pending.finish();
            assert_eq!(report.branch_stats, None);
            assert!(
                serde_json::to_value(&report)
                    .unwrap()
                    .get("branch_stats")
                    .is_none()
            );
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn supported_zero_branch_snapshot_is_not_coerced_to_absence() {
    for defer_report in [false, true] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let workload = Rc::new(SnapshotWorkload {
                state: Rc::new(Cell::new(Some(BranchStats::default()))),
                reads: Rc::new(RefCell::new(Vec::new())),
                clock: runtime_clock.clone(),
            });
            let execution = execution(runtime_clock, workload, defer_report, Vec::new());
            execution.finalize(true).await.unwrap();
            let (_, pending) = execution.reports.borrow_mut().pop().unwrap();
            let report = pending.finish();
            assert_eq!(report.branch_stats, Some(BranchStats::default()));
            assert_eq!(
                serde_json::to_value(&report).unwrap()["branch_stats"],
                serde_json::to_value(BranchStats::default()).unwrap()
            );
        });
        assert!(!outcome.deadlocked);
    }
}
