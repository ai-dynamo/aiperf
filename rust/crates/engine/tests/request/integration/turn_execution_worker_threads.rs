// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Operating-system worker progress proofs.

use crate::request_integration::session_capture;

#[path = "../support/worker_fault.rs"]
mod worker_fault;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::request_execution::dispatch::CreditReportKind;
use std::{rc::Rc, sync::Arc};
use uuid::Uuid;
use worker_fault::*;
use {
    aiperf_engine::capture::execute::capture::probes::CreditPhaseProbe,
    aiperf_engine::request::turn_execution::integration_support::ThreadPerCoreProbe,
};

async fn worker_credit_task_stats(executor: &FaultExecutor, worker: usize) -> (usize, usize) {
    executor.probe.credit_task_stats(worker).await.unwrap()
}

async fn wait_for_credit_task_completion(executor: &FaultExecutor, worker: usize) {
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            // `abandoned` reflects the lease's atomic state, set by the
            // panicking task's guard on unwind; `total` only drops once
            // `run_worker`'s event loop reaps the finished task from its
            // own `credit_tasks` bookkeeping on a later poll. Waiting on
            // `abandoned != 0` alone can return while that reap is still
            // pending, leaking a stale entry a caller's later
            // `worker_credit_task_stats` assertion then observes.
            let (total, _abandoned) = worker_credit_task_stats(executor, worker).await;
            if total == 0 {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn panicked_credit_task_does_not_abort_sibling_credit() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());
    let panic_uuid = Uuid::new_v4();
    let complete_uuid = Uuid::new_v4();
    state.insert(panic_uuid, CreditFaultAction::PanicTask);
    state.insert(complete_uuid, CreditFaultAction::Complete);
    let mut panic_turn = streaming_turn();
    panic_turn.runtime_session_id = "same-worker".to_string();
    panic_turn.request.uuid = panic_uuid;
    let mut complete_turn = streaming_turn();
    complete_turn.runtime_session_id = "same-worker".to_string();
    complete_turn.request.uuid = complete_uuid;

    executor.send_credit(routed(panic_turn)).unwrap();
    executor.send_credit(routed(complete_turn)).unwrap();
    let mut saw_panic = false;
    let mut saw_complete = false;
    for _ in 0..2 {
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            executor.next_credit_report(),
        )
        .await
        .unwrap()
        .unwrap();
        match report.kind {
            CreditReportKind::CreditReturn(outcome) if report.uuid == panic_uuid => {
                assert!(outcome.result.is_err());
                saw_panic = true;
            }
            CreditReportKind::CreditReturn(outcome) if report.uuid == complete_uuid => {
                assert!(outcome.result.is_ok());
                saw_complete = true;
            }
            _ => panic!("unexpected credit report"),
        }
    }
    assert!(saw_panic && saw_complete);
    for inflight in executor.probe.inflight_counts() {
        assert_eq!(inflight, 0);
    }
    assert!(
        executor.backend.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn least_loaded_keeps_a_multiturn_session_on_one_worker_end_to_end() {
    // The sticky-parity requirement, observed through the
    // EXECUTOR's actual send_credit/next_credit_report round trip rather
    // than only inside `centralized_router`'s own unit tests (which
    // already cover the adapter in isolation).
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());

    let mut first_turn = streaming_turn();
    first_turn.runtime_session_id = "sticky-session".to_string();
    first_turn.request.x_correlation_id = Some("sticky-session".to_string());
    first_turn.request.is_final_turn = false;
    let first_uuid = first_turn.request.uuid;
    state.insert(first_uuid, CreditFaultAction::Complete);
    executor.send_credit(routed(first_turn)).unwrap();
    let first_report = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        executor.next_credit_report(),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(first_report.uuid, first_uuid);
    let sticky_worker = first_report.worker;

    // Fill the OTHER worker so, absent the sticky fast path, plain
    // least-loaded selection would clearly prefer it instead.
    let other_worker = 1 - sticky_worker;
    for _ in 0..5 {
        let mut filler = streaming_turn();
        filler.runtime_session_id = format!("filler-{}", Uuid::new_v4());
        filler.request.uuid = Uuid::new_v4();
        state.insert(filler.request.uuid, CreditFaultAction::Block);
        executor.send_credit(routed(filler)).unwrap();
    }
    // Let the router observe those dispatches before the continuation.
    tokio::task::yield_now().await;
    let _ = other_worker; // documents intent; the real proof is `second_report.worker` below.

    let mut second_turn = streaming_turn();
    second_turn.runtime_session_id = "sticky-session".to_string();
    second_turn.request.x_correlation_id = Some("sticky-session".to_string());
    second_turn.request.is_final_turn = true;
    let second_uuid = second_turn.request.uuid;
    state.insert(second_uuid, CreditFaultAction::Complete);
    executor.send_credit(routed(second_turn)).unwrap();
    let second_report = loop {
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            executor.next_credit_report(),
        )
        .await
        .unwrap()
        .unwrap();
        if report.uuid == second_uuid {
            break report;
        }
    };
    assert_eq!(
        second_report.worker, sticky_worker,
        "continuation of the same session must stay on the sticky worker"
    );

    executor.cancel_credits();
    finish_fault_executor(&executor).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn first_token_is_reported_before_cancelled_terminal() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());

    let mut turn = streaming_turn();
    let uuid = Uuid::new_v4();
    turn.request.uuid = uuid;
    let started = state.insert(uuid, CreditFaultAction::FirstTokenThenBlock);
    executor.send_credit(routed(turn)).unwrap();
    started.recv().unwrap();
    executor.cancel_credits();

    let first = executor.next_credit_report().await.unwrap();
    assert_eq!(first.uuid, uuid);
    assert!(matches!(first.kind, CreditReportKind::FirstToken(17)));
    let cancelled = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            let report = executor.next_credit_report().await.unwrap();
            if report.uuid == uuid {
                break report;
            }
        }
    })
    .await
    .unwrap();
    assert!(matches!(cancelled.kind,
        CreditReportKind::CreditReturn(outcome) if outcome.settlement.terminal == ReplayTerminalStatus::Canceled));
    assert_eq!(executor.probe.inflight_counts()[0], 0);
    assert!(
        executor.backend.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn first_token_panic_releases_worker_task_bookkeeping() {
    let state = Arc::new(CreditFaultState::default());
    let executor = fault_executor(state.clone());
    let session = "rescued-panic-worker";
    // Least-loaded sticky routing binds this session's `runtime_session_id`
    // to whichever worker its first credit lands on; the test does not
    // predict that index (no more fixed hash to pin), so it waits on
    // every worker instead of computing the sticky owner.

    for _ in 0..8 {
        let mut turn = streaming_turn();
        let uuid = Uuid::new_v4();
        turn.request.uuid = uuid;
        turn.runtime_session_id = session.to_string();
        let started = state.insert(uuid, CreditFaultAction::FirstTokenThenPanic);
        executor.send_credit(routed(turn)).unwrap();
        started.recv().unwrap();
        let first_token = executor.next_credit_report().await.unwrap();
        assert_eq!(first_token.uuid, uuid);
        assert!(matches!(first_token.kind, CreditReportKind::FirstToken(17)));
        // The operation panic is caught by the retained owner. Drain the
        // full return lane before waiting for that owner to finish publishing.
        let terminal = loop {
            let report = executor.next_credit_report().await.unwrap();
            if report.uuid == uuid {
                break report;
            }
        };
        assert!(matches!(
            terminal.kind,
            CreditReportKind::CreditReturn(outcome) if outcome.result.is_err()
        ));
        for candidate in 0..2 {
            wait_for_credit_task_completion(&executor, candidate).await;
        }
    }

    for candidate in 0..2 {
        assert_eq!(worker_credit_task_stats(&executor, candidate).await, (0, 0));
    }
    for inflight in executor.probe.inflight_counts() {
        assert_eq!(inflight, 0);
    }
    assert!(
        executor.backend.drain_records(1).is_err(),
        "unsealed extraction is refused"
    );
    finish_fault_executor(&executor).await.unwrap();
}

/// A phase's grace escalation on the production credit path
/// (`ScheduledRuntime` -> `ConfiguredDispatcher` -> this executor's worker
/// threads) abandons only that phase's credits. An overlapping phase's
/// in-flight credit keeps running, a credit it routes afterwards completes,
/// and the executor's placement-wide latch stays unfired until run-wide
/// teardown cancels the transport.
#[tokio::test(flavor = "current_thread")]
async fn phase_grace_cancellation_spares_an_overlapping_phase_on_worker_threads() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let state = Arc::new(CreditFaultState::default());
            let anchor = RealClockAnchor::now();
            let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
            let worker_probe = ThreadPerCoreProbe::new(CreditFaultSinkBuilder { state: state.clone() }, 2, clock.clone(), anchor, None).unwrap();
            let executor = worker_probe.executor();
            let capture = session_capture::capture(clock.clone());
            let phases = CreditPhaseProbe::new(executor.clone(), capture.clone(), "m".into()).unwrap();
            let profiling_phase = || {
                let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    0,
                    phases.dispatcher(),
                    aiperf_workloads::timing::StopConfig::default(),
                    true,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                );
                runtime.add_record_processor(Rc::new(aiperf_engine::capture::execute::capture::CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: aiperf_core::model::metrics::Phase::Profiling,
                    identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                        phase_index: 0,
                        authored_phase_index: Some(0),
                        phase_name: "profiling".into(),
                        phase_kind: aiperf_workloads::timing::phase::PhaseKind::Profiling,
                        profiling_index: Some(0),
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                }));
                runtime.enable_credit_dispatch_for_probe().unwrap();
                phases.attach_phase(runtime.clone());
                runtime
            };
            let predecessor = profiling_phase();
            let successor = profiling_phase();
            let issue = |runtime: &Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
                         action: CreditFaultAction| {
                let turn = scheduled_turn();
                let started = state.insert(turn.uuid, action);
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                assert!(runtime.issue_turn(
                    turn,
                    0,
                    None,
                    Box::new(move |_, outcome| Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })),
                ));
                (started, settled_rx)
            };
            let settled = |receiver: tokio::sync::oneshot::Receiver<ReplayTerminalStatus>| async move {
                tokio::time::timeout(std::time::Duration::from_secs(5), receiver)
                    .await
                    .expect("credit settled")
                    .unwrap()
            };

            let (abandoned_started, abandoned) = issue(&predecessor, CreditFaultAction::Block);
            let (spared_started, mut spared) = issue(&successor, CreditFaultAction::Block);
            abandoned_started.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            spared_started.recv_timeout(std::time::Duration::from_secs(5)).unwrap();

            CreditPhaseProbe::cancel_phase(&predecessor);
            assert_eq!(settled(abandoned).await, ReplayTerminalStatus::Canceled);
            assert!(!worker_probe.is_placement_cancelled());

            // The overlapping phase keeps routing on the same workers.
            let (_, fresh) = issue(&successor, CreditFaultAction::Complete);
            assert_eq!(settled(fresh).await, ReplayTerminalStatus::Completed);
            assert!(matches!(
                spared.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            ));

            // Run-wide teardown is what cancels the shared transport.
            phases.cancel_placement();
            assert!(worker_probe.is_placement_cancelled());
            assert_eq!(settled(spared).await, ReplayTerminalStatus::Canceled);
            phases.detach_phase(&predecessor);
            phases.detach_phase(&successor);
            phases.seal_reports().await.unwrap();
            executor.shutdown().await.unwrap();
        })
        .await;
}
