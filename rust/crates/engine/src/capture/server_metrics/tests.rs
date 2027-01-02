// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::sim_driver::drive;
use super::*;
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::metrics::PrometheusMetricType;
use aiperf_results::server_metrics::{
    ADDITIONAL_ERRORS_TYPE, MAX_DISTINCT_COLLECTION_ERRORS, ServerMetricsError,
};
use aiperf_workloads::timing::PhaseOrchestrator;

static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

fn artifact_path() -> PathBuf {
    std::env::temp_dir().join(format!(
        "aiperf-server-metrics-artifact-{}-{}.jsonl",
        std::process::id(),
        NEXT_PATH.fetch_add(1, Ordering::Relaxed)
    ))
}

/// A concrete authored phase identity for sidecar construction.
fn phase_identity(
    name: &str,
    phase_index: usize,
    profiling_index: Option<usize>,
    kind: aiperf_workloads::timing::PhaseKind,
) -> PhaseIdentity {
    PhaseIdentity {
        phase_index,
        authored_phase_index: Some(phase_index),
        phase_name: name.to_string(),
        phase_kind: kind,
        profiling_index,
    }
}

fn warmup_identity() -> PhaseIdentity {
    phase_identity(
        "warmup",
        0,
        None,
        aiperf_workloads::timing::PhaseKind::Warmup,
    )
}

fn profiling_identity() -> PhaseIdentity {
    phase_identity(
        "profiling",
        1,
        Some(0),
        aiperf_workloads::timing::PhaseKind::Profiling,
    )
}

#[derive(Debug, Default)]
struct WarmupGateHooks {
    signals: std::sync::Mutex<Vec<String>>,
    release: Notify,
    send_release: Notify,
    budget_release: Notify,
    budget_entered: Notify,
    block_send: std::sync::atomic::AtomicBool,
    block_budget: std::sync::atomic::AtomicBool,
    release_immediately: std::sync::atomic::AtomicBool,
    budget_started: std::sync::atomic::AtomicBool,
    fail_send: std::sync::atomic::AtomicBool,
    drop_send: std::sync::atomic::AtomicBool,
    fail_end: std::sync::atomic::AtomicBool,
    drop_end: std::sync::atomic::AtomicBool,
    fail_abort: std::sync::atomic::AtomicBool,
    aborted: std::sync::atomic::AtomicBool,
    shared_budget_ns: AtomicU64,
}

#[async_trait(?Send)]
impl crate::kernel::distributed_hooks::DistributedExecutionHooks for WarmupGateHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &Path,
        _artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
        _additional_relatives: &[PathBuf],
    ) -> Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> Result<Option<Box<dyn crate::kernel::distributed_hooks::DistributedRecordsShipper>>> {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> Result<
        Option<
            std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
        >,
    > {
        Ok(None)
    }

    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }

    async fn controller_warmup_budget(&self, _phase_name: &str) -> Result<i64> {
        self.budget_started
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.budget_entered.notify_one();
        if self.block_budget.load(std::sync::atomic::Ordering::Relaxed) {
            self.budget_release.notified().await;
        }
        let configured = self.shared_budget_ns.load(Ordering::Relaxed);
        Ok(if configured == 0 {
            97_000_000_000
        } else {
            configured as i64
        })
    }

    async fn await_controller_phase_advance(&self, phase: &str) -> Result<()> {
        assert!(
            phase == crate::kernel::distributed_hooks::server_metrics_warmup_gate("warmup")
                || phase
                    == crate::kernel::distributed_hooks::server_metrics_warmup_start_gate("warmup",)
        );
        if self.aborted.load(std::sync::atomic::Ordering::Relaxed) {
            anyhow::bail!("warmup gate aborted");
        }
        if self
            .release_immediately
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(());
        }
        self.release.notified().await;
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        phase: &str,
        signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> Result<()> {
        if self.block_send.load(std::sync::atomic::Ordering::Relaxed) {
            self.send_release.notified().await;
        }
        let is_end = signal == crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::WarmupEnd;
        if (self.drop_send.load(std::sync::atomic::Ordering::Relaxed) && !is_end)
            || (self.drop_end.load(std::sync::atomic::Ordering::Relaxed) && is_end)
        {
            anyhow::bail!("send dropped before commit");
        }
        assert!(matches!(
            signal,
            crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::ReadyWithBudget { .. }
                | crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::WarmupEnd
                | crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Complete
                | crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Abort
        ));
        if signal == crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Abort {
            if self.fail_abort.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("abort receipt failed");
            }
            self.aborted
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.signals.lock().unwrap().push(phase.to_owned());
        if (self.fail_send.load(std::sync::atomic::Ordering::Relaxed) && !is_end)
            || (self.fail_end.load(std::sync::atomic::Ordering::Relaxed) && is_end)
        {
            anyhow::bail!("receipt failed after controller commit");
        }
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>> {
        Ok(None)
    }
}

#[test]
fn distributed_warmup_finish_waits_for_the_all_group_release() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_finish_waits_for_the_all_group_release"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock.clone(), INTERVAL_NS, Vec::new()), 0, 0);
    let first = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let second = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let first_finish = first.finish();
            tokio::pin!(first_finish);
            assert!(futures::poll!(first_finish.as_mut()).is_pending());
            assert_eq!(hooks.signals.lock().unwrap().len(), 2);

            let second_finish = second.finish();
            tokio::pin!(second_finish);
            assert!(futures::poll!(second_finish.as_mut()).is_pending());
            assert_eq!(hooks.signals.lock().unwrap().len(), 4);
            assert!(futures::poll!(first_finish.as_mut()).is_pending());
            clock.advance_to(200_000_000_000);
            assert!(futures::poll!(first_finish.as_mut()).is_pending());
            assert!(futures::poll!(second_finish.as_mut()).is_pending());

            hooks.release.notify_waiters();
            first_finish.await.unwrap();
            second_finish.await.unwrap();
        });
}

#[test]
fn distributed_warmup_start_release_does_not_release_completion() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_start_release_does_not_release_completion"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let first = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let second = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let first_start = first.start();
            tokio::pin!(first_start);
            assert!(futures::poll!(first_start.as_mut()).is_pending());
            let second_start = second.start();
            tokio::pin!(second_start);
            assert!(futures::poll!(second_start.as_mut()).is_pending());
            hooks.release.notify_waiters();
            first_start.await.unwrap();
            second_start.await.unwrap();

            let first_finish = first.finish();
            tokio::pin!(first_finish);
            assert!(futures::poll!(first_finish.as_mut()).is_pending());
            let second_finish = second.finish();
            tokio::pin!(second_finish);
            assert!(futures::poll!(second_finish.as_mut()).is_pending());
            hooks.release.notify_waiters();
            first_finish.await.unwrap();
            second_finish.await.unwrap();
        });
    let start_gate = crate::kernel::distributed_hooks::server_metrics_warmup_start_gate("warmup");
    let completion_gate = crate::kernel::distributed_hooks::server_metrics_warmup_gate("warmup");
    assert_eq!(
        hooks.signals.lock().unwrap().as_slice(),
        &[
            start_gate.clone(),
            start_gate,
            completion_gate.clone(),
            completion_gate.clone(),
            completion_gate.clone(),
            completion_gate
        ]
    );
}

#[test]
fn distributed_warmup_waits_after_a_slow_active_local_barrier() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_waits_after_a_slow_active_local_barrier"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        scripted_run(clock.clone(), vec![(3_500_000_000, 6.0)]),
        2_000_000_000,
        0,
    );
    let local = run.sidecar(warmup_identity(), false);
    let first = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let second = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let body_clock = clock.clone();
    drive(clock, async move {
        local.start().await.unwrap();
        local.on_phase_start(0);
        body_clock.advance_to(100_000_000);
        local.on_phase_end(100_000_000);
        local.finish().await.unwrap();
        assert!(run.state.has_active_sources());

        let first_finish = first.finish();
        tokio::pin!(first_finish);
        assert!(futures::poll!(first_finish.as_mut()).is_pending());
        let second_finish = second.finish();
        tokio::pin!(second_finish);
        assert!(futures::poll!(second_finish.as_mut()).is_pending());
        body_clock.advance_to(200_000_000_000);
        assert!(futures::poll!(first_finish.as_mut()).is_pending());
        assert!(futures::poll!(second_finish.as_mut()).is_pending());

        hooks.release.notify_waiters();
        first_finish.await.unwrap();
        second_finish.await.unwrap();
    });
}

#[test]
fn distributed_warmup_cancellation_skips_the_all_group_wait() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_cancellation_skips_the_all_group_wait"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let finish = sidecar.finish();
            tokio::pin!(finish);
            assert!(futures::poll!(finish.as_mut()).is_pending());
            assert_eq!(hooks.signals.lock().unwrap().len(), 2);
            cancellation.cancel();
            finish.await.unwrap();
        });
}

#[test]
fn distributed_warmup_abort_signals_start_and_completion_without_a_success_vote() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_abort_signals_start_and_completion_without_a_success_vote"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(sidecar.abort())
        .expect("abort notifications send");
    assert_eq!(
        hooks.signals.lock().unwrap().as_slice(),
        &[
            crate::kernel::distributed_hooks::server_metrics_warmup_start_gate("warmup"),
            crate::kernel::distributed_hooks::server_metrics_warmup_gate("warmup"),
        ]
    );
}

#[test]
fn distributed_warmup_cancellation_interrupts_a_blocked_vote_send() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_cancellation_interrupts_a_blocked_vote_send"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .block_send
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let finish = sidecar.finish();
            tokio::pin!(finish);
            assert!(futures::poll!(finish.as_mut()).is_pending());
            assert!(hooks.signals.lock().unwrap().is_empty());
            cancellation.cancel();
            finish.await.unwrap();
        });
    assert!(hooks.signals.lock().unwrap().is_empty());
}

#[test]
fn distributed_warmup_delayed_send_reconciles_the_same_vote() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_delayed_send_reconciles_the_same_vote"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .block_send
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        run_over(clock.clone(), INTERVAL_NS, Vec::new()),
        0,
        1_000_000,
    );
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let body_clock = clock.clone();
    drive(clock, async move {
        let finish = sidecar.finish();
        tokio::pin!(finish);
        assert!(futures::poll!(finish.as_mut()).is_pending());
        body_clock.advance_to(1_000_000_000);
        assert!(futures::poll!(finish.as_mut()).is_pending());
        assert!(hooks.signals.lock().unwrap().is_empty());

        hooks.send_release.notify_one();
        tokio::task::yield_now().await;
        hooks.send_release.notify_one();
        assert!(futures::poll!(finish.as_mut()).is_pending());
        assert_eq!(hooks.signals.lock().unwrap().len(), 2);
        assert!(futures::poll!(finish.as_mut()).is_pending());
        hooks.release.notify_waiters();
        finish.await.unwrap();
    });
}

#[test]
fn distributed_warmup_commit_then_send_error_uses_the_gate_outcome() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_commit_then_send_error_uses_the_gate_outcome"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .fail_send
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let error = sidecar.finish().await.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("receipt failed after controller commit")
            );
            assert_eq!(hooks.signals.lock().unwrap().len(), 3);
        });
}

#[test]
fn distributed_warmup_abort_failure_still_reconciles_the_original_vote() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_abort_failure_still_reconciles_the_original_vote"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .fail_send
        .store(true, std::sync::atomic::Ordering::Relaxed);
    hooks
        .fail_abort
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let finish = sidecar.finish();
            tokio::pin!(finish);
            assert!(futures::poll!(finish.as_mut()).is_pending());
            assert_eq!(hooks.signals.lock().unwrap().len(), 2);
            hooks.release.notify_waiters();
            finish.await.unwrap();
        });
}

#[test]
fn distributed_warmup_uncommitted_send_and_abort_failure_is_bounded() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_uncommitted_send_and_abort_failure_is_bounded"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .drop_send
        .store(true, std::sync::atomic::Ordering::Relaxed);
    hooks
        .fail_abort
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        run_over(clock.clone(), INTERVAL_NS, Vec::new()),
        0,
        1_000_000,
    );
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let error = drive(clock, sidecar.finish()).expect_err("uncommitted sends must fail");
    assert!(error.to_string().contains("send dropped before commit"));
    assert_eq!(hooks.signals.lock().unwrap().len(), 1);
}

#[test]
fn distributed_warmup_precommit_end_failure_aborts_and_reconciles() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_precommit_end_failure_aborts_and_reconciles"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .drop_end
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let error = sidecar.finish().await.unwrap_err();
            assert!(error.to_string().contains("send dropped before commit"));
        });
    assert!(hooks.aborted.load(Ordering::Relaxed));
    assert_eq!(
        hooks.signals.lock().unwrap().as_slice(),
        &[crate::kernel::distributed_hooks::server_metrics_warmup_gate("warmup")]
    );
}

#[test]
fn distributed_warmup_postcommit_end_and_abort_failure_is_bounded() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_postcommit_end_and_abort_failure_is_bounded"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .fail_end
        .store(true, std::sync::atomic::Ordering::Relaxed);
    hooks
        .fail_abort
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        run_over(clock.clone(), INTERVAL_NS, Vec::new()),
        0,
        1_000_000,
    );
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    let error = drive(clock, sidecar.finish()).expect_err("END delivery must fail closed");
    assert!(
        error
            .to_string()
            .contains("receipt failed after controller commit")
    );
    assert_eq!(hooks.signals.lock().unwrap().len(), 1);
}

fn record(timestamp_ns: i64, is_duplicate: bool) -> ServerMetricsRecord {
    ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns,
        endpoint_latency_ns: Some(10),
        request_sent_ns: Some(timestamp_ns - 10),
        first_byte_ns: Some(timestamp_ns),
        is_duplicate,
        benchmark_phase: Some(Phase::Profiling),
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics: BTreeMap::from([(
            "queue".to_string(),
            crate::capture::server_metrics::MetricFamily {
                metric_type: PrometheusMetricType::Gauge,
                description: "Queued requests".to_string(),
                samples: vec![MetricSample::Scalar {
                    labels: BTreeMap::new(),
                    value: 3.0,
                }],
            },
        )]),
    }
}

#[test]
fn unchanged_scrapes_never_reenter_the_slim_artifact_as_duplicate_rows() {
    let path = artifact_path();
    let records = vec![record(10, false), record(20, true), record(30, true)];

    write_history_jsonl(&path, records.into_iter().map(Ok), true).unwrap();

    let contents = std::fs::read_to_string(&path).unwrap();
    let rows = contents.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 1);
    let row: Value = serde_json::from_str(rows[0]).unwrap();
    assert_eq!(row["timestamp_ns"], 10);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn two_worker_groups_partition_deduplicated_endpoints_exactly_once() {
    let urls = vec![
        "http://a/metrics".to_string(),
        "http://a/metrics".to_string(),
        "http://b/metrics".to_string(),
        "http://c/metrics".to_string(),
    ];
    let first = owned_server_metric_urls(&urls, ModuloWorkerGroupPartition::new(0, 2).unwrap());
    let second = owned_server_metric_urls(&urls, ModuloWorkerGroupPartition::new(1, 2).unwrap());

    assert_eq!(first, vec!["http://a/metrics", "http://c/metrics"]);
    assert_eq!(second, vec!["http://b/metrics"]);
    let mut union = first.into_iter().chain(second).collect::<Vec<_>>();
    union.sort();
    assert_eq!(
        union,
        vec![
            "http://a/metrics".to_string(),
            "http://b/metrics".to_string(),
            "http://c/metrics".to_string()
        ]
    );
}

fn tls_spec(tls_urls: &[&str], ca_bundle_path: Option<&str>) -> ServerMetricsSpec {
    serde_json::from_value(serde_json::json!({
        "collection_interval_ns": 1_000_000_000_i64,
        "reachability_timeout_ns": 1_000_000_000_i64,
        "urls": ["http://endpoint/metrics"],
        "formats": ["jsonl"],
        "tls": ca_bundle_path.map(|path| serde_json::json!({
            "ssl_ca_bundle_path": path,
        })),
        "tls_urls": tls_urls,
    }))
    .expect("server metrics spec")
}

#[test]
fn tls_urls_must_be_a_subset_of_urls() {
    let mut spec = tls_spec(&["http://endpoint/metrics"], None);
    spec.tls_urls = vec!["http://other/metrics".to_owned()];
    let error = ServerMetricsRun::new(
        &spec,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        None,
        None,
    )
    .err()
    .expect("tls_urls outside urls must be rejected")
    .to_string();
    assert!(
        error.contains("tls_urls must be a subset of urls"),
        "{error}"
    );
}

#[test]
fn endpoint_tls_material_resolves_fail_closed_only_for_tls_urls() {
    // With no endpoint-derived tls_urls the unused TLS material is not resolved.
    let idle = tls_spec(&[], Some("/nonexistent/ca.pem"));
    ServerMetricsRun::new(
        &idle,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        None,
        None,
    )
    .expect("unused TLS material is not resolved");

    // With an endpoint-derived tls_url the material resolves on this
    // host, fail-closed, naming the field and path but never contents.
    let live = tls_spec(&["http://endpoint/metrics"], Some("/nonexistent/ca.pem"));
    let error = ServerMetricsRun::new(
        &live,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        None,
        None,
    )
    .err()
    .expect("missing TLS material must fail closed")
    .to_string();
    assert!(error.contains("server metrics"), "{error}");
    assert!(error.contains("ssl_ca_bundle_path"), "{error}");
    assert!(error.contains("/nonexistent/ca.pem"), "{error}");
}

/// A source whose cumulative prefill count is a step function of the
/// (virtual) clock, modelling a server that publishes histogram
/// observations at scripted instants — including one *after* the warmup
/// phase's requests completed (the timeline).
struct ScriptedSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    url: String,
    /// `(from_ns, cumulative count)` steps evaluated in order.
    steps: Vec<(i64, f64)>,
    /// One continuous scrape's `(start_ns, latency_ns)` when a delayed
    /// in-flight observation is under test.
    continuous_delay: Option<(i64, i64)>,
}

impl ScriptedSource {
    fn count_at(&self, now_ns: i64) -> f64 {
        // The latest step at or before `now_ns` (steps are time-ordered).
        self.steps
            .iter()
            .rev()
            .find(|(at, _)| now_ns >= *at)
            .map(|(_, count)| *count)
            .unwrap_or(0.0)
    }
}

#[async_trait(?Send)]
impl ServerMetricsSource for ScriptedSource {
    fn endpoint_url(&self) -> String {
        self.url.clone()
    }

    async fn scrape(
        &self,
        _mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let started_ns = self.clock.now_ns();
        if let Some((at_ns, latency_ns)) = self.continuous_delay
            && matches!(_mode, ServerMetricsScrapeMode::Continuous)
            && started_ns == at_ns
        {
            self.clock.clone().sleep(latency_ns).await;
        }
        let now_ns = self.clock.now_ns();
        let count = self.count_at(now_ns);
        Ok(ServerMetricsScrapeOutcome::Record(ServerMetricsRecord {
            endpoint_url: self.url.clone(),
            timestamp_ns: now_ns,
            endpoint_latency_ns: Some(1),
            request_sent_ns: Some(started_ns),
            first_byte_ns: Some(now_ns),
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::from([(
                "vllm:request_prefill_time_seconds".to_string(),
                MetricFamily {
                    metric_type: PrometheusMetricType::Histogram,
                    description: "scripted prefill histogram".to_string(),
                    samples: vec![MetricSample::Histogram {
                        labels: BTreeMap::new(),
                        value: aiperf_core::model::metrics::HistogramValue {
                            buckets: BTreeMap::from([("+Inf".to_string(), count)]),
                            sum: Some(count * 0.02),
                            count: Some(count),
                        },
                    }],
                },
            )]),
        }))
    }
}

fn run_over(
    clock: Rc<aiperf_core::clock::SimClock>,
    collection_interval_ns: i64,
    sources: Vec<Rc<dyn ServerMetricsSource>>,
) -> ServerMetricsRun {
    run_over_with_budget(
        clock,
        collection_interval_ns,
        sources,
        aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
    )
}

fn run_over_with_budget(
    clock: Rc<aiperf_core::clock::SimClock>,
    collection_interval_ns: i64,
    sources: Vec<Rc<dyn ServerMetricsSource>>,
    max_series: usize,
) -> ServerMetricsRun {
    ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock,
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            collection_interval_ns,
            0,
            0,
            sources.len(),
            sources.iter().map(|source| source.endpoint_url()).collect(),
            sources,
            max_series,
            None,
        )),
    }
}

fn run_over_with_barrier(
    mut run: ServerMetricsRun,
    flush_period_ns: i64,
    warmup_boundary_timeout_ns: i64,
) -> ServerMetricsRun {
    let state = Rc::get_mut(&mut run.state).expect("fresh server metrics state");
    state.collection_flush_period_ns = flush_period_ns;
    state.warmup_boundary_timeout_ns = warmup_boundary_timeout_ns;
    run
}

fn scripted_run(
    clock: Rc<aiperf_core::clock::SimClock>,
    steps: Vec<(i64, f64)>,
) -> ServerMetricsRun {
    let source: Rc<dyn ServerMetricsSource> = Rc::new(ScriptedSource {
        clock: clock.clone(),
        url: "http://scripted/metrics".to_string(),
        steps,
        continuous_delay: None,
    });
    run_over(clock, 60_000_000_000, vec![source])
}

fn prefill_count(summary: &ServerMetricsSummary) -> u64 {
    match &summary.sidecar_metrics()["vllm:request_prefill_time_seconds"].series[0].stats {
        aiperf_core::model::metrics::SidecarStats::Histogram { count, .. } => *count,
        other => panic!("expected histogram stats, got {other:?}"),
    }
}

/// A delayed warmup publication settles before the warmup END/final scrapes;
/// later observations belong to profiling. Both boundaries use the same
/// absolute flush deadline, preserving the barrier-inclusive window decision.
#[test]
fn phase_transitions_flush_delayed_observations_before_boundary_scrapes() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let timeline = vec![
        (1_500_000_000, 1.0),
        (3_500_000_000, 5.0),
        (4_000_000_000, 6.0),
    ];
    let run = run_over_with_barrier(scripted_run(clock.clone(), timeline), 2_000_000_000, 0);
    let warmup = run.sidecar(warmup_identity(), false);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(1_000_000_000);
        warmup.on_phase_end(1_000_000_000);
        warmup.finish().await.expect("warmup finish");
        assert_eq!(body_clock.now_ns(), 3_000_000_000, "warmup flush");

        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(3_000_000_000);
        body_clock.advance_to(4_500_000_000);
        profiling.on_phase_end(4_500_000_000);
        profiling.finish().await.expect("profiling finish");
        assert_eq!(body_clock.now_ns(), 6_500_000_000, "profiling flush");
    });
    assert_eq!(prefill_count(&run.summarize(Phase::Warmup, None)), 1);
    assert_eq!(prefill_count(&run.summarize(Phase::Profiling, None)), 5);
}

#[test]
fn detached_profiling_finish_preserves_its_successors_telemetry_identity() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(scripted_run(clock.clone(), Vec::new()), 0, 0);
    let first = run.sidecar(profiling_identity(), false);
    let second_identity = phase_identity(
        "profiling-second",
        2,
        Some(1),
        aiperf_workloads::timing::PhaseKind::Profiling,
    );
    let second = run.sidecar(second_identity, true);
    drive(clock, async move {
        first.start().await.expect("first profiling start");
        first.on_phase_start(0);
        second.start().await.expect("overlapping profiling start");
        second.on_phase_start(1);
        first.on_phase_end(1);
        first.finish().await.expect("detached predecessor finish");
        assert_eq!(
            run.state
                .active_phase
                .borrow()
                .as_ref()
                .and_then(|phase| phase.identity.as_ref())
                .map(|identity| identity.phase_name.as_str()),
            Some("profiling-second")
        );
        second.on_phase_end(2);
        second.finish().await.expect("successor finish");
        assert!(run.state.active_phase.borrow().is_none());
    });
}

/// A source that always reports two distinct series, so a one-series budget is
/// exceeded on its very first scrape.
struct TwoSeriesSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    url: String,
}

#[async_trait(?Send)]
impl ServerMetricsSource for TwoSeriesSource {
    fn endpoint_url(&self) -> String {
        self.url.clone()
    }

    async fn scrape(
        &self,
        _mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let now_ns = self.clock.now_ns();
        let family = |value: f64| MetricFamily {
            metric_type: PrometheusMetricType::Gauge,
            description: String::new(),
            samples: vec![MetricSample::Scalar {
                labels: BTreeMap::new(),
                value,
            }],
        };
        Ok(ServerMetricsScrapeOutcome::Record(ServerMetricsRecord {
            endpoint_url: self.url.clone(),
            timestamp_ns: now_ns,
            endpoint_latency_ns: Some(1),
            request_sent_ns: Some(now_ns),
            first_byte_ns: Some(now_ns),
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::from([
                ("gauge_a".to_string(), family(1.0)),
                ("gauge_b".to_string(), family(2.0)),
            ]),
        }))
    }
}

/// The oracle stops collection when its series budget is exhausted while
/// inference results still export. The native run must do the same: retain no
/// series past the budget, stop the cadence, and let the phase complete.
#[test]
fn series_budget_stops_collection_and_the_phase_still_completes() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://two/metrics".to_string(),
    });
    let run = run_over_with_budget(clock.clone(), 1_000_000_000, vec![source], 1);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        body_clock.advance_to(3_000_000_000);
        profiling.on_phase_end(3_000_000_000);
        profiling.finish().await.expect("profiling finish");
    });

    assert!(
        run.state
            .accumulator
            .borrow()
            .records()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
            .is_empty(),
        "the over-budget scrape must not be retained"
    );
    assert!(
        run.state.history_failure.borrow().is_some(),
        "the budget failure must be recorded"
    );
    assert!(
        run.collection_stopped(),
        "the coordinator must see the budget trip as a run-level failure"
    );
    assert!(
        run.summarize(Phase::Profiling, None)
            .sidecar_metrics()
            .is_empty(),
        "no series may be exported from a rejected history"
    );
}

/// A source whose activation scrape reports one series and whose boundary
/// scrapes report two, so a one-series budget trips on the start boundary.
struct BoundaryGrowthSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    url: String,
}

#[async_trait(?Send)]
impl ServerMetricsSource for BoundaryGrowthSource {
    fn endpoint_url(&self) -> String {
        self.url.clone()
    }

    async fn scrape(
        &self,
        mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let now_ns = self.clock.now_ns();
        let family = |value: f64| MetricFamily {
            metric_type: PrometheusMetricType::Gauge,
            description: String::new(),
            samples: vec![MetricSample::Scalar {
                labels: BTreeMap::new(),
                value,
            }],
        };
        let mut metrics = BTreeMap::from([("gauge_a".to_string(), family(1.0))]);
        if !matches!(mode, ServerMetricsScrapeMode::Activation) {
            metrics.insert("gauge_b".to_string(), family(2.0));
        }
        Ok(ServerMetricsScrapeOutcome::Record(ServerMetricsRecord {
            endpoint_url: self.url.clone(),
            timestamp_ns: now_ns,
            endpoint_latency_ns: Some(1),
            request_sent_ns: Some(now_ns),
            first_byte_ns: Some(now_ns),
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics,
        }))
    }
}

/// A boundary scrape that trips the budget must not reach the phase summary
/// through the boundary path, which bypasses the retained history.
#[test]
fn a_boundary_scrape_that_trips_the_budget_is_not_exported() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(BoundaryGrowthSource {
        clock: clock.clone(),
        url: "http://growth/metrics".to_string(),
    });
    let run = run_over_with_budget(clock.clone(), 1_000_000_000, vec![source], 1);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        body_clock.advance_to(2_000_000_000);
        profiling.on_phase_end(2_000_000_000);
        profiling.finish().await.expect("profiling finish");
    });

    let summary = run.summarize(Phase::Profiling, None);
    assert!(
        summary.sidecar_metrics().contains_key("gauge_a"),
        "the retained activation series must still export"
    );
    assert!(
        !summary.sidecar_metrics().contains_key("gauge_b"),
        "the rejected boundary scrape must not be exported"
    );
    assert!(run.state.history_failure.borrow().is_some());
}

#[cfg(feature = "server-metrics-storage")]
struct StorageGrowthSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    calls: Cell<usize>,
}

#[cfg(feature = "server-metrics-storage")]
#[async_trait(?Send)]
impl ServerMetricsSource for StorageGrowthSource {
    fn endpoint_url(&self) -> String {
        "http://storage/metrics".to_owned()
    }

    async fn scrape(
        &self,
        _mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let now_ns = self.clock.now_ns();
        let call = self.calls.get();
        self.calls.set(call + 1);
        Ok(ServerMetricsScrapeOutcome::Record(ServerMetricsRecord {
            endpoint_url: self.endpoint_url(),
            timestamp_ns: now_ns,
            endpoint_latency_ns: Some(1),
            request_sent_ns: Some(now_ns),
            first_byte_ns: Some(now_ns),
            is_duplicate: call > 0,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::from([(
                "gauge".to_owned(),
                MetricFamily {
                    metric_type: PrometheusMetricType::Gauge,
                    description: if call == 0 {
                        String::new()
                    } else {
                        "x".repeat(2 * 1_048_576)
                    },
                    samples: Vec::new(),
                },
            )]),
        }))
    }
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn storage_budget_preserves_retained_history_and_stops_all_later_scrapes() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = Rc::new(StorageGrowthSource {
        clock: clock.clone(),
        calls: Cell::new(0),
    });
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            1,
            vec![source.endpoint_url()],
            vec![source.clone()],
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    let storage_dir = directory.path().to_path_buf();
    let public_path = artifact_path();
    let public_stream_path = public_path.clone();
    drive(clock, async {
        run.activate_storage(&storage_dir).unwrap();
        run.activate_public_jsonl_stream(&public_stream_path);
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
        run.finish_jsonl_stream().await;
    });
    assert_eq!(
        std::fs::read_to_string(&public_path)
            .unwrap()
            .lines()
            .count(),
        2,
        "the rejected duplicate exposition remains in the diagnostic stream"
    );
    std::fs::remove_file(&public_path).unwrap();

    assert!(
        run.phase_export(Phase::Profiling, None).is_ok(),
        "metadata reads must not fail the phase at the byte cap"
    );
    assert_eq!(source.calls.get(), 2, "activation and START only");
    assert_eq!(
        run.state
            .accumulator
            .borrow()
            .records()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        run.state.history_failure.borrow().as_ref(),
        Some(
            aiperf_results::server_metrics::ServerMetricsHistoryError::ByteLimitExceeded {
                max_bytes: 1_048_576
            }
        )
    ));
    assert!(run.collection_stopped());
    assert!(!run.state.cadence.is_running());
    let private_directories = directory
        .path()
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    assert_eq!(private_directories.len(), 1);
    assert!(
        private_directories[0].starts_with(".aiperf-server-metrics-"),
        "the private store lives in a hidden child of the writable artifact root"
    );
    drop(profiling);
    drop(run);
    assert!(
        directory.path().read_dir().unwrap().next().is_none(),
        "the private SQLite child is removed with the ingestion driver"
    );
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn failed_storage_open_still_completes_the_phase() {
    let directory = tempfile::tempdir().unwrap();
    let missing = directory.path().join("missing").join("public");
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://storage/metrics".to_owned(),
    });
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            1,
            vec![source.endpoint_url()],
            vec![source],
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((16 * 1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    drive(clock, async {
        run.activate_storage(&missing).unwrap();
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        profiling.on_phase_end(1_000_000_000);
        profiling
            .finish()
            .await
            .expect("a failed history open must not abort the phase");
    });
    assert!(run.collection_stopped());
    assert!(run.phase_export(Phase::Profiling, None).is_ok());
}

#[test]
fn storage_activation_falls_back_only_when_the_build_lacks_storage() {
    assert_eq!(storage_activation(Ok(())), StorageActivation::Opened);
    let unavailable = ServerMetricsHistoryError::StorageUnavailable {
        max_bytes: 1_048_576,
    };
    assert_eq!(
        storage_activation(Err(&unavailable)),
        StorageActivation::MemoryFallback
    );
    let io = ServerMetricsHistoryError::StorageIo {
        max_bytes: 1_048_576,
        detail: "disk full".to_owned(),
    };
    assert_eq!(storage_activation(Err(&io)), StorageActivation::Stop);
}

/// A build without `server-metrics-storage` cannot honor any storage request.
/// Capture must keep collecting into its in-memory history and label that
/// degradation, rather than stopping collection on an open that can never
/// succeed. The library-level storage history still fails closed.
#[test]
fn unavailable_storage_keeps_collecting_into_the_memory_history() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock,
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            0,
            Vec::new(),
            Vec::new(),
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((1_048_576, 4096)),
        )),
    };
    let mut accumulator = ServerMetricsAccumulator::new();
    let storage = ServerMetricsAccumulator::with_storage(
        aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
        directory.path(),
        1_048_576,
        4096,
    );
    let unavailable = ServerMetricsHistoryError::StorageUnavailable {
        max_bytes: 1_048_576,
    };
    run.state
        .apply_storage_activation(&mut accumulator, storage, Err(unavailable));

    assert!(!run.collection_stopped());
    assert!(!accumulator.has_storage_history());
    accumulator
        .ingest_record(record(0, false))
        .expect("the memory history accepts the scrape");
    assert_eq!(accumulator.records().unwrap().count(), 1);
    let errors = run.error_summary();
    assert!(
        errors
            .iter()
            .any(|error| error.error_type == STORAGE_UNAVAILABLE_ERROR_TYPE),
        "the degradation is labelled in the run's collection-error summary"
    );
    assert!(
        errors
            .iter()
            .all(|error| error.error_type != "server_metrics_collection_stopped"),
        "a memory fallback is not a collection stop"
    );
}

/// The lean engine profile (no `server-metrics-storage`) must keep collecting
/// after `activate_storage` cannot open SQLite. This drives the real activation
/// path, not a synthetic error: the memory history is retained, the run is not
/// marked collection-stopped, and scrapes are still retained and exported.
#[cfg(not(feature = "server-metrics-storage"))]
#[test]
fn lean_capture_retains_the_memory_history_after_storage_activation() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://lean/metrics".to_owned(),
    });
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            1,
            vec![source.endpoint_url()],
            vec![source],
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    drive(clock, async {
        run.activate_storage(directory.path())
            .expect("an unavailable storage request must not abort activation");
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
    });

    assert!(
        !run.collection_stopped(),
        "a lean build keeps collecting instead of stopping"
    );
    let accumulator = run.state.accumulator.borrow();
    assert!(!accumulator.has_storage_history());
    assert!(
        accumulator.records().unwrap().count() > 0,
        "the activation and boundary scrapes are retained in the memory history"
    );
    drop(accumulator);
    let errors = run.error_summary();
    assert!(
        errors
            .iter()
            .any(|error| error.error_type == STORAGE_UNAVAILABLE_ERROR_TYPE),
        "the memory fallback is labelled"
    );
    assert!(
        errors
            .iter()
            .all(|error| error.error_type != "server_metrics_collection_stopped"),
        "the fallback is not a collection stop"
    );
    assert!(run.phase_export(Phase::Profiling, None).is_ok());
}

#[test]
fn private_history_writer_failure_stops_before_the_next_source() {
    let directory = tempfile::tempdir().unwrap();
    let blocker = directory.path().join("not-a-directory");
    std::fs::write(&blocker, b"file").unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let first = TimedSource::new(&clock, "http://first/metrics", |_, _| Some(LATENCY_NS));
    let second = TimedSource::new(&clock, "http://second/metrics", |_, _| Some(LATENCY_NS));
    let run = timed_run(&clock, &[first.clone(), second.clone()]);
    let profiling = run.sidecar(profiling_identity(), true);
    let history_path = blocker.join("history.msgpackl");
    drive(clock, async {
        run.activate_jsonl_stream(&history_path);
        profiling
            .start()
            .await
            .expect("writer failure degrades, not aborts");
    });

    assert!(run.collection_stopped());
    assert_eq!(first.starts(ServerMetricsScrapeMode::Activation).len(), 1);
    assert!(
        second
            .starts(ServerMetricsScrapeMode::Activation)
            .is_empty(),
        "a terminal writer failure prevents the next activation GET"
    );
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn overlapping_sqlite_sources_and_boundaries_do_not_borrow_panic() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let sources = (0..80)
        .map(|index| {
            Rc::new(TwoSeriesSource {
                clock: clock.clone(),
                url: format!("http://source-{index}/metrics"),
            }) as Rc<dyn ServerMetricsSource>
        })
        .collect::<Vec<_>>();
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            sources.len(),
            sources.iter().map(|source| source.endpoint_url()).collect(),
            sources,
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            // Leave room for concurrent cadence rows in addition to the
            // activation, START, END and final boundary rows.
            Some((64 * 1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    drive(clock, async {
        run.activate_storage(directory.path()).unwrap();
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
    });
    assert!(
        !run.state.cadence.is_running(),
        "profiling finish stops every source cadence"
    );
    let records = run
        .state
        .accumulator
        .borrow()
        .records()
        .unwrap()
        .take(400)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(
        records.len() >= 320,
        "activation, START, END and final rows all reach SQLite; cadence may add more before stop"
    );
    assert!(
        !run.collection_stopped(),
        "boundary ingestion must not stop collection: {:?}",
        run.error_summary()
    );
    let summary = run.summarize(Phase::Profiling, None);
    assert!(summary.storage_failure().is_none());
    assert_eq!(summary.sidecar_metrics()["gauge_a"].series.len(), 80);
    assert_eq!(summary.sidecar_metrics()["gauge_b"].series.len(), 80);
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn anchored_queue_history_is_timestamped_once() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let anchor =
        aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    clock.advance_to(42);
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://anchored/metrics".to_owned(),
    });
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock(Some(anchor)),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            1,
            vec![source.endpoint_url()],
            vec![source],
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((16 * 1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    drive(clock, async {
        run.activate_storage(directory.path()).unwrap();
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(42);
        profiling.on_phase_end(42);
        profiling.finish().await.expect("profiling finish");
    });
    let records = run
        .state
        .accumulator
        .borrow()
        .records()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(!records.is_empty());
    assert_eq!(records[0].timestamp_ns, anchor.utc_ns_at(42).unwrap());
    assert_eq!(
        records[0].request_sent_ns,
        Some(anchor.utc_ns_at(42).unwrap())
    );
    assert_eq!(
        records[0].first_byte_ns,
        Some(anchor.utc_ns_at(42).unwrap())
    );
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn storage_read_failure_preserves_every_inference_facing_consumer() {
    let directory = tempfile::tempdir().unwrap();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://storage/metrics".to_owned(),
    });
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            1,
            vec![source.endpoint_url()],
            vec![source.clone()],
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((1_048_576, 4096)),
        )),
    };
    let profiling = run.sidecar(profiling_identity(), true);
    let storage_dir = directory.path().to_path_buf();
    drive(clock, async {
        run.activate_storage(&storage_dir).unwrap();
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
    });
    assert!(
        !run.collection_stopped(),
        "the read-failure fixture must not trip the storage budget first"
    );
    run.state
        .accumulator
        .borrow()
        .corrupt_storage_payload_for_test();

    let output = artifact_path();
    let preserved = b"{\"preserved\":true}\n";
    std::fs::write(&output, preserved).unwrap();
    run.write_slim_jsonl(&output).unwrap();
    assert_eq!(
        std::fs::read(&output).unwrap(),
        preserved,
        "the unconditional read fails without deleting intact collection-time rows"
    );
    #[cfg(feature = "distributed")]
    assert!(run.wire_state(true).is_ok());
    assert!(run.collection_stopped());
    assert!(
        run.error_summary()
            .iter()
            .any(|error| error.error_type == "server_metrics_collection_stopped")
    );
    assert!(
        run.summarize(Phase::Profiling, None)
            .storage_failure()
            .is_some()
    );
    assert!(
        run.report_metadata(&run.summarize(Phase::Profiling, None), None)
            .is_ok()
    );
    run.write_parquet_wire_jsonl(&output).unwrap();
    assert_eq!(
        std::fs::read(&output).unwrap(),
        preserved,
        "the Parquet-wire read failure also preserves the existing destination"
    );
}

/// The collection-time JSONL stream keeps the scrape that trips the budget, so
/// a process that dies before finalization retains that diagnostic record. (The
/// canonical final artifact is rewritten from retained records and omits it;
/// that one-scrape divergence is deliberate.)
#[test]
fn the_live_jsonl_stream_keeps_the_scrape_that_trips_the_budget() {
    let path = artifact_path();
    let private_path = artifact_path();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://two/metrics".to_string(),
    });
    let run = run_over_with_budget(clock.clone(), 1_000_000_000, vec![source], 1);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    let stream_path = path.clone();
    let private_stream_path = private_path.clone();
    drive(clock, async move {
        // The stream spawns a local task, so activation belongs inside the
        // LocalSet the driver runs.
        run.activate_public_jsonl_stream(&stream_path);
        run.activate_jsonl_stream(&private_stream_path);
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        body_clock.advance_to(1_000_000_000);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
        assert!(
            run.state
                .accumulator
                .borrow()
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .is_empty(),
            "retention rejected the over-budget scrape"
        );
        run.finish_jsonl_stream().await;
    });

    let contents = std::fs::read_to_string(&path).expect("live stream file");
    let rows = contents.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 1, "the tripping scrape is streamed");
    let row: Value = serde_json::from_str(rows[0]).expect("row");
    assert_eq!(row["endpoint_url"], "http://two/metrics");
    assert_eq!(
        std::fs::read_to_string(&private_path)
            .unwrap()
            .lines()
            .count(),
        0,
        "the rejected scrape never enters retained private history"
    );
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(private_path).unwrap();
}

/// The slim JSONL row carries the concrete authored phase coordinates the
/// oracle's `SlimRecord` carries, not only the binary warmup/profiling role.
#[test]
fn slim_jsonl_rows_carry_the_concrete_phase_identity() {
    let path = artifact_path();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(TwoSeriesSource {
        clock: clock.clone(),
        url: "http://two/metrics".to_string(),
    });
    let run = run_over_with_budget(clock.clone(), 1_000_000_000, vec![source], 1_000);
    // A non-default identity, so a row that merely repeats the binary role
    // cannot satisfy the assertions.
    let storm = phase_identity(
        "storm",
        2,
        Some(1),
        aiperf_workloads::timing::PhaseKind::Profiling,
    );
    let profiling = run.sidecar(storm, true);
    let body_clock = clock.clone();
    let stream_path = path.clone();
    drive(clock, async move {
        run.activate_public_jsonl_stream(&stream_path);
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(0);
        body_clock.advance_to(1_000_000_000);
        profiling.on_phase_end(1_000_000_000);
        profiling.finish().await.expect("profiling finish");
        run.finish_jsonl_stream().await;
    });

    let contents = std::fs::read_to_string(&path).expect("live stream file");
    let row: Value = serde_json::from_str(contents.lines().next().expect("one row")).expect("row");
    assert_eq!(row["benchmark_phase"], "profiling");
    assert_eq!(row["phase_kind"], "profiling");
    assert_eq!(row["phase_index"], 2);
    assert_eq!(row["profiling_index"], 1);
    assert_eq!(row["phase_name"], "storm");
    std::fs::remove_file(path).unwrap();
}

/// A label-less sample is `{"value": N}`, as the documented shape and the
/// oracle's `exclude_none` dump both say; it never carries `"labels": null`.
#[test]
fn label_less_samples_omit_the_labels_key() {
    let scalar = MetricSample::Scalar {
        labels: BTreeMap::new(),
        value: 12.0,
    };
    let value = sample_value(&scalar);
    assert!(
        value.get("labels").is_none(),
        "a label-less scalar sample omits `labels`: {value}"
    );
    assert_eq!(value["value"], 12.0);

    let histogram = MetricSample::Histogram {
        labels: BTreeMap::new(),
        value: aiperf_core::model::metrics::HistogramValue {
            buckets: BTreeMap::from([("+Inf".to_string(), 3.0)]),
            sum: Some(1.5),
            count: Some(3.0),
        },
    };
    let value = sample_value(&histogram);
    assert!(
        value.get("labels").is_none(),
        "a label-less histogram sample omits `labels`: {value}"
    );

    let labelled = MetricSample::Scalar {
        labels: BTreeMap::from([("model".to_string(), "m".to_string())]),
        value: 1.0,
    };
    assert_eq!(sample_value(&labelled)["labels"]["model"], "m");
}

/// Records every scrape's mode and start instant; each scrape takes
/// `latency_ns` of Clock time, like a real endpoint round trip.
struct RecordingSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    latency_ns: i64,
    scrapes: RefCell<Vec<(ServerMetricsScrapeMode, i64)>>,
}

#[async_trait(?Send)]
impl ServerMetricsSource for RecordingSource {
    fn endpoint_url(&self) -> String {
        "http://recorded/metrics".to_string()
    }

    async fn scrape(
        &self,
        mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        self.scrapes.borrow_mut().push((mode, self.clock.now_ns()));
        self.clock.clone().sleep(self.latency_ns).await;
        Ok(ServerMetricsScrapeOutcome::Empty)
    }
}

const INTERVAL_NS: i64 = 333_000_000;
const LATENCY_NS: i64 = 4_000_000;

fn recorded_run() -> (
    Rc<aiperf_core::clock::SimClock>,
    Rc<RecordingSource>,
    ServerMetricsRun,
) {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = Rc::new(RecordingSource {
        clock: clock.clone(),
        latency_ns: LATENCY_NS,
        scrapes: RefCell::new(Vec::new()),
    });
    let run = run_over(
        clock.clone(),
        INTERVAL_NS,
        vec![source.clone() as Rc<dyn ServerMetricsSource>],
    );
    (clock, source, run)
}

fn scrape_times(source: &RecordingSource, wanted: ServerMetricsScrapeMode) -> Vec<i64> {
    source
        .scrapes
        .borrow()
        .iter()
        .filter(|(mode, _)| *mode == wanted)
        .map(|(_, at_ns)| *at_ns)
        .collect()
}

/// The scrape schedule for one final profiling phase: activation
/// (the oracle's configure-time baseline), START boundary, an immediate
/// cadence scrape and one per interval measured from each scrape's start,
/// the END boundary with the cadence still running, then — with zero flush in
/// this fixture — the post-finish final scrape runs before cadence stops.
#[test]
fn final_profiling_phase_follows_the_barrier_scrape_schedule() {
    use ServerMetricsScrapeMode::{Activation, Boundary, Continuous};

    let (clock, source, run) = recorded_run();
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(2_900_000_000).await;
        profiling.on_phase_end(body_clock.now_ns());
        profiling.finish().await.expect("profiling finish");
    });

    // Activation 0-4ms, START boundary 4-8ms; the cadence starts at 8ms
    // and scrapes at 8ms + k*333ms until the phase ends at 2.908s.
    assert_eq!(scrape_times(&source, Activation), vec![0]);
    let cadence: Vec<i64> = (0..=8).map(|k| 8_000_000 + k * INTERVAL_NS).collect();
    assert_eq!(scrape_times(&source, Continuous), cadence);
    assert_eq!(
        scrape_times(&source, Boundary),
        vec![4_000_000, 2_908_000_000, 2_912_000_000]
    );
    assert_eq!(source.scrapes.borrow().len(), 1 + 9 + 3);
}

/// Warmup suspends and drains the periodic tasks before its final scrape;
/// profiling START installs the new phase before restarting the cadence.
#[test]
fn one_cadence_spans_warmup_and_profiling() {
    use ServerMetricsScrapeMode::{Activation, Boundary, Continuous};

    let (clock, source, run) = recorded_run();
    let warmup = run.sidecar(warmup_identity(), false);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(1_000_000_000).await;
        warmup.on_phase_end(body_clock.now_ns());
        warmup.finish().await.expect("warmup finish");
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(1_000_000_000).await;
        profiling.on_phase_end(body_clock.now_ns());
        profiling.finish().await.expect("profiling finish");
    });

    assert_eq!(scrape_times(&source, Activation), vec![0]);
    // Zero flush keeps the original instants: warmup START 4ms, END 1.008s,
    // final 1.012s; profiling START 1.016s, END 2.020s, final 2.024s.
    assert_eq!(
        scrape_times(&source, Boundary),
        vec![
            4_000_000,
            1_008_000_000,
            1_012_000_000,
            1_016_000_000,
            2_020_000_000,
            2_024_000_000
        ]
    );
    let cadence: Vec<i64> = (0..=3)
        .map(|k| 8_000_000 + k * INTERVAL_NS)
        .chain((0..=3).map(|k| 1_020_000_000 + k * INTERVAL_NS))
        .collect();
    assert_eq!(scrape_times(&source, Continuous), cadence);
}

#[test]
fn cancelled_run_takes_no_final_scrape() {
    use ServerMetricsScrapeMode::Boundary;

    let (clock, source, run) = recorded_run();
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(100_000_000).await;
        profiling.on_phase_end(body_clock.now_ns());
        cancellation.cancel();
        profiling.finish().await.expect("profiling finish");
    });
    // START and END boundaries only.
    assert_eq!(
        scrape_times(&source, Boundary),
        vec![4_000_000, 108_000_000]
    );
}

#[test]
fn inactive_collection_skips_the_warmup_barrier() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        run_over(clock.clone(), INTERVAL_NS, Vec::new()),
        30_000_000_000,
        0,
    );
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(100_000_000);
        warmup.on_phase_end(100_000_000);
        warmup.finish().await.expect("inactive finish");
        assert_eq!(body_clock.now_ns(), 100_000_000);
    });
}

#[test]
fn cancellation_skips_an_in_progress_warmup_flush() {
    use ServerMetricsScrapeMode::Boundary;

    let (clock, source, mut run) = recorded_run();
    Rc::get_mut(&mut run.state)
        .expect("fresh server metrics state")
        .collection_flush_period_ns = 30_000_000_000;
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(100_000_000);
        warmup.on_phase_end(100_000_000);
        let cancel_clock = body_clock.clone();
        tokio::task::spawn_local(async move {
            cancel_clock.sleep(400_000_000).await;
            cancellation.cancel();
        });
        warmup.finish().await.expect("cancelled finish");
        // Cancellation at 500ms skips the flush but still completes the
        // required END scrape, whose source latency is 4ms.
        assert_eq!(body_clock.now_ns(), 504_000_000);
    });
    assert_eq!(
        scrape_times(&source, Boundary),
        vec![4_000_000, 500_000_000]
    );
}

#[test]
fn cancellation_during_warmup_end_does_not_restart_any_endpoint_scrape() {
    use ServerMetricsScrapeMode::Boundary;

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let first = TimedSource::new(&clock, "http://first/metrics", |_, _| Some(LATENCY_NS));
    let second = TimedSource::new(&clock, "http://second/metrics", |_, _| Some(LATENCY_NS));
    let mut run = timed_run(&clock, &[first.clone(), second.clone()]);
    Rc::get_mut(&mut run.state)
        .expect("fresh server metrics state")
        .warmup_boundary_timeout_ns = 30_000_000_000;
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(100_000_000);
        warmup.on_phase_end(100_000_000);
        let cancel_clock = body_clock.clone();
        tokio::task::spawn_local(async move {
            cancel_clock.sleep(2_000_000).await;
            cancellation.cancel();
        });
        warmup.finish().await.expect("cancelled finish");
        // The first END is in flight at 102ms. Both endpoints finish that one
        // serial scrape; neither is restarted after cancellation wins.
        assert_eq!(body_clock.now_ns(), 108_000_000);
    });
    assert_eq!(first.starts(Boundary), vec![8_000_000, 100_000_000]);
    assert_eq!(second.starts(Boundary), vec![12_000_000, 104_000_000]);
}

#[test]
fn warmup_boundary_timeout_fails_closed_and_stops_periodic_stragglers() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = TimedSource::new(&clock, "http://stalled/metrics", |mode, _| {
        (mode != ServerMetricsScrapeMode::Continuous).then_some(LATENCY_NS)
    });
    let run = run_over_with_barrier(
        timed_run(&clock, std::slice::from_ref(&source)),
        0,
        1_000_000_000,
    );
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(100_000_000);
        warmup.on_phase_end(100_000_000);
        let error = warmup.finish().await.expect_err("barrier must time out");
        assert!(
            error.to_string().contains("warmup boundary timed out"),
            "{error:#}"
        );
        assert_eq!(body_clock.now_ns(), 1_104_000_000);
        assert!(!run.state.cadence.is_running());
    });
    assert_eq!(
        source.starts(ServerMetricsScrapeMode::Boundary),
        vec![4_000_000, 100_000_000]
    );
}

struct BarrierExecutionFactory {
    warmup: Rc<dyn ScheduledPhaseSidecar>,
    profiling: Rc<dyn ScheduledPhaseSidecar>,
    clock: Rc<aiperf_core::clock::SimClock>,
    profiling_executions: Rc<std::cell::Cell<usize>>,
}

impl aiperf_workloads::timing::PhaseExecutionFactory for BarrierExecutionFactory {
    fn create(
        &self,
        config: &aiperf_workloads::timing::PhaseConfig,
        _context: aiperf_workloads::timing::PhaseContext,
    ) -> Rc<dyn aiperf_workloads::timing::PhaseExecution> {
        Rc::new(BarrierExecution {
            sidecar: if config.kind == aiperf_workloads::timing::PhaseKind::Warmup {
                self.warmup.clone()
            } else {
                self.profiling.clone()
            },
            clock: self.clock.clone(),
            kind: config.kind,
            profiling_executions: self.profiling_executions.clone(),
        })
    }
}

struct BarrierExecution {
    sidecar: Rc<dyn ScheduledPhaseSidecar>,
    clock: Rc<aiperf_core::clock::SimClock>,
    kind: aiperf_workloads::timing::PhaseKind,
    profiling_executions: Rc<std::cell::Cell<usize>>,
}

impl aiperf_workloads::timing::PhaseExecution for BarrierExecution {
    fn setup(
        &self,
    ) -> aiperf_workloads::timing::LocalPhaseFuture<
        anyhow::Result<(), aiperf_workloads::timing::PhaseExecutionError>,
    > {
        let sidecar = self.sidecar.clone();
        let clock = self.clock.clone();
        Box::pin(async move {
            sidecar.start().await.map_err(|error| {
                aiperf_workloads::timing::PhaseExecutionError::new(format!(
                    "starting barrier: {error:#}"
                ))
            })?;
            sidecar.on_phase_start(clock.now_ns());
            Ok(())
        })
    }

    fn execute(
        &self,
    ) -> aiperf_workloads::timing::LocalPhaseFuture<
        anyhow::Result<(), aiperf_workloads::timing::PhaseExecutionError>,
    > {
        if self.kind == aiperf_workloads::timing::PhaseKind::Profiling {
            self.profiling_executions
                .set(self.profiling_executions.get() + 1);
        }
        Box::pin(async { Ok(()) })
    }

    fn finalize(
        &self,
        _phase_succeeded: bool,
    ) -> aiperf_workloads::timing::LocalPhaseFuture<
        anyhow::Result<(), aiperf_workloads::timing::PhaseExecutionError>,
    > {
        let sidecar = self.sidecar.clone();
        let clock = self.clock.clone();
        Box::pin(async move {
            sidecar.on_phase_end(clock.now_ns());
            sidecar.finish().await.map_err(|error| {
                aiperf_workloads::timing::PhaseExecutionError::new(format!(
                    "finishing barrier: {error:#}"
                ))
            })
        })
    }
}

#[test]
fn warmup_barrier_timeout_aborts_before_any_profiling_execution() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = TimedSource::new(&clock, "http://stalled/metrics", |mode, _| {
        (mode != ServerMetricsScrapeMode::Continuous).then_some(LATENCY_NS)
    });
    let run = run_over_with_barrier(
        timed_run(&clock, std::slice::from_ref(&source)),
        0,
        1_000_000_000,
    );
    let profiling_executions = Rc::new(std::cell::Cell::new(0));
    let factory = Rc::new(BarrierExecutionFactory {
        warmup: run.sidecar(warmup_identity(), false),
        profiling: run.sidecar(profiling_identity(), true),
        clock: clock.clone(),
        profiling_executions: profiling_executions.clone(),
    });
    let observer: Rc<dyn aiperf_workloads::timing::PhaseObserver> =
        Rc::new(aiperf_workloads::timing::NoopPhaseObserver);
    let runner_factory = Rc::new(aiperf_workloads::timing::ClockPhaseRunnerFactory::new(
        clock.clone(),
        observer.clone(),
        factory,
    ));
    let orchestrator = aiperf_workloads::timing::ClockPhaseOrchestrator::new(
        vec![
            aiperf_workloads::timing::PhaseConfig::new(
                "warmup",
                aiperf_workloads::timing::PhaseKind::Warmup,
                aiperf_workloads::timing::StopConfig::default(),
            )
            .with_seamless(true),
            aiperf_workloads::timing::PhaseConfig::new(
                "profiling",
                aiperf_workloads::timing::PhaseKind::Profiling,
                aiperf_workloads::timing::StopConfig::default(),
            ),
        ],
        runner_factory,
        observer,
    )
    .unwrap();

    let error = drive(clock, orchestrator.run_all()).expect_err("warmup barrier must fail");
    assert!(
        error.to_string().contains("warmup boundary timed out"),
        "{error:#}"
    );
    assert_eq!(profiling_executions.get(), 0);
}

#[test]
fn derived_warmup_barrier_budget_counts_reachable_collectors() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let first = TimedSource::new(&clock, "http://first/metrics", |_, _| Some(LATENCY_NS));
    let second = TimedSource::new(&clock, "http://second/metrics", |_, _| Some(LATENCY_NS));
    let run = run_over_with_barrier(timed_run(&clock, &[first, second]), 2_000_000_000, 0);
    let sidecar = ServerMetricsPhaseSidecar::new(
        run.state.clone(),
        Phase::Warmup,
        Some(Rc::new(warmup_identity())),
        false,
    );
    drive(clock, async move {
        sidecar.start().await.expect("warmup start");
        assert_eq!(sidecar.state.warmup_barrier_budget_ns(), 127_000_000_000);
        sidecar.finish().await.expect("warmup finish");
    });
}

#[test]
fn unresolved_send_timeout_uses_the_shared_collector_ceiling() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    const URLS: [&str; 10] = [
        "http://source-0/metrics",
        "http://source-1/metrics",
        "http://source-2/metrics",
        "http://source-3/metrics",
        "http://source-4/metrics",
        "http://source-5/metrics",
        "http://source-6/metrics",
        "http://source-7/metrics",
        "http://source-8/metrics",
        "http://source-9/metrics",
    ];
    let sources: Vec<Rc<TimedSource>> = (0..10)
        .map(|index| TimedSource::new(&clock, URLS[index], |_, _| Some(LATENCY_NS)))
        .collect();
    let run = run_over_with_barrier(timed_run(&clock, &sources), 2_000_000_000, 0);
    let sidecar = ServerMetricsPhaseSidecar::new(
        run.state.clone(),
        Phase::Warmup,
        Some(Rc::new(warmup_identity())),
        false,
    );
    drive(clock, async move {
        sidecar.start().await.expect("activate every collector");
        run.state.active.borrow_mut().truncate(1);
        assert_eq!(sidecar.state.warmup_barrier_budget_ns(), 97_000_000_000);
        assert_eq!(sidecar.state.warmup_barrier_ceiling_ns(), 367_000_000_000);
    });
}

#[test]
fn distributed_warmup_uses_the_controller_budget_across_discovery_skew() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_uses_the_controller_budget_across_discovery_skew"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .shared_budget_ns
        .store(367_000_000_000, Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        scripted_run(clock, vec![(1_000_000, 1.0)]),
        2_000_000_000,
        0,
    );
    let sidecar = DistributedWarmupBoundarySidecar {
        state: run.state.clone(),
        phase_name: "warmup".to_owned(),
        shared_budget_ns: Rc::new(Cell::new(None)),
    };
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let start = sidecar.start();
            tokio::pin!(start);
            assert!(futures::poll!(start.as_mut()).is_pending());
            hooks.release.notify_waiters();
            start.await.unwrap();
        });
    assert_eq!(sidecar.state.warmup_barrier_ceiling_ns(), 97_000_000_000);
    assert_eq!(sidecar.shared_budget_ns.get(), Some(367_000_000_000));
}

#[test]
fn distributed_warmup_cancellation_interrupts_a_pending_start_budget_read() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_cancellation_interrupts_a_pending_start_budget_read"
        ),
        &[],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(WarmupGateHooks::default());
    hooks
        .block_budget
        .store(true, std::sync::atomic::Ordering::Relaxed);
    hooks
        .release_immediately
        .store(true, std::sync::atomic::Ordering::Relaxed);
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(run_over(clock, INTERVAL_NS, Vec::new()), 0, 0);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let sidecar = run.distributed_warmup_boundary_sidecar("warmup".to_owned());
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let start = sidecar.start();
            tokio::pin!(start);
            assert!(futures::poll!(start.as_mut()).is_pending());
            hooks.budget_entered.notified().await;
            assert!(hooks.budget_started.load(Ordering::Relaxed));
            cancellation.cancel();
            start.await.unwrap();
        });
}

#[test]
fn explicit_warmup_barrier_budget_overrides_the_derived_value() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = TimedSource::new(&clock, "http://first/metrics", |_, _| Some(LATENCY_NS));
    let run = run_over_with_barrier(
        timed_run(&clock, std::slice::from_ref(&source)),
        2_000_000_000,
        9_000_000_000,
    );
    let sidecar = ServerMetricsPhaseSidecar::new(
        run.state.clone(),
        Phase::Warmup,
        Some(Rc::new(warmup_identity())),
        false,
    );
    assert_eq!(sidecar.state.warmup_barrier_budget_ns(), 9_000_000_000);
}

#[test]
fn cancellation_before_profiling_uses_credit_warmup_end_not_delayed_scrape_end() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_over_with_barrier(
        scripted_run(clock.clone(), vec![(0, 5.0)]),
        2_000_000_000,
        0,
    );
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.unwrap();
        warmup.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(1_000_000_000).await;
        let credit_end_ns = body_clock.now_ns();
        warmup.on_phase_end(credit_end_ns);
        warmup.finish().await.unwrap();
        let warmup_summary = run.summarize(Phase::Warmup, None);
        assert!(warmup_summary.boundary().unwrap().end_ns > credit_end_ns);
        body_clock.clone().sleep(500_000_000).await;
        cancellation.cancel();
        run.finish_jsonl_stream().await;
        assert!(
            run.state
                .accumulator
                .borrow()
                .summarize_phase(Phase::Profiling, None)
                .boundary()
                .is_none()
        );
        let profiling = run.summarize(Phase::Profiling, None);
        let metadata = run
            .report_metadata(&profiling, Some(&warmup_summary))
            .unwrap();
        let window = metadata.profiling.unwrap();
        assert_eq!(window.start_ns, credit_end_ns);
        assert_eq!(window.end_ns, body_clock.now_ns());
        assert!(
            metadata
                .endpoint_info
                .contains_key("http://scripted/metrics")
        );
        assert!(!profiling.sidecar_metrics().is_empty());
        assert!(run.phase_export(Phase::Profiling, None).unwrap().is_none());
    });
}

#[test]
fn cancellation_during_warmup_without_any_boundary_does_not_export_warmup_as_profiling() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = scripted_run(clock.clone(), vec![(0, 5.0)]);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    run.observe_cancellation(cancellation.clone());
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.unwrap();
        warmup.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(500_000_000).await;
        cancellation.cancel();
        run.finish_jsonl_stream().await;
        assert!(
            run.state
                .accumulator
                .borrow()
                .summarize_phase(Phase::Warmup, None)
                .boundary()
                .is_none()
        );
        let profiling = run.summarize(Phase::Profiling, None);
        let metadata = run.report_metadata(&profiling, None).unwrap();
        let window = metadata.profiling.unwrap();
        assert_eq!(
            (window.start_ns, window.end_ns),
            (body_clock.now_ns(), body_clock.now_ns())
        );
        assert!(metadata.endpoint_info.is_empty());
        assert!(profiling.sidecar_metrics().is_empty());
    });
}

/// A run that ends before its final phase finishes (cancelled mid
/// warmup) still stops the cadence at shutdown.
#[test]
fn run_shutdown_stops_a_cadence_no_final_phase_stopped() {
    let (clock, source, run) = recorded_run();
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        body_clock.clone().sleep(500_000_000).await;
        assert!(run.state.cadence.is_running());
        run.finish_jsonl_stream().await;
        assert!(!run.state.cadence.is_running());
    });
    assert!(!source.scrapes.borrow().is_empty());
}

/// A scrape's Clock latency from its mode and start instant; `None`
/// stalls the scrape forever, like an endpoint that never finishes its
/// body.
type LatencyScript = Box<dyn Fn(ServerMetricsScrapeMode, i64) -> Option<i64>>;

/// Records every scrape's mode and start instant and answers with a
/// record stamped at that start, so tests can read each scrape's phase
/// tag back from the accumulator.
struct TimedSource {
    clock: Rc<aiperf_core::clock::SimClock>,
    url: &'static str,
    latency: LatencyScript,
    starts: RefCell<Vec<(ServerMetricsScrapeMode, i64)>>,
}

impl TimedSource {
    fn new(
        clock: &Rc<aiperf_core::clock::SimClock>,
        url: &'static str,
        latency: impl Fn(ServerMetricsScrapeMode, i64) -> Option<i64> + 'static,
    ) -> Rc<Self> {
        Rc::new(Self {
            clock: clock.clone(),
            url,
            latency: Box::new(latency),
            starts: RefCell::new(Vec::new()),
        })
    }

    fn starts(&self, wanted: ServerMetricsScrapeMode) -> Vec<i64> {
        self.starts
            .borrow()
            .iter()
            .filter(|(mode, _)| *mode == wanted)
            .map(|(_, at_ns)| *at_ns)
            .collect()
    }
}

#[async_trait(?Send)]
impl ServerMetricsSource for TimedSource {
    fn endpoint_url(&self) -> String {
        self.url.to_string()
    }

    async fn scrape(
        &self,
        mode: ServerMetricsScrapeMode,
    ) -> std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError> {
        let started_ns = self.clock.now_ns();
        self.starts.borrow_mut().push((mode, started_ns));
        match (self.latency)(mode, started_ns) {
            Some(latency_ns) => self.clock.clone().sleep(latency_ns).await,
            None => std::future::pending::<()>().await,
        }
        Ok(ServerMetricsScrapeOutcome::Record(ServerMetricsRecord {
            endpoint_url: self.url.to_string(),
            timestamp_ns: started_ns,
            endpoint_latency_ns: Some(1),
            request_sent_ns: Some(started_ns),
            first_byte_ns: Some(started_ns),
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::new(),
        }))
    }
}

fn timed_run(
    clock: &Rc<aiperf_core::clock::SimClock>,
    sources: &[Rc<TimedSource>],
) -> ServerMetricsRun {
    run_over(
        clock.clone(),
        INTERVAL_NS,
        sources
            .iter()
            .map(|source| source.clone() as Rc<dyn ServerMetricsSource>)
            .collect(),
    )
}

/// `(timestamp, phase)` of every retained record from `url`.
fn recorded_phases(run: &ServerMetricsRun, url: &str) -> Vec<(i64, Option<Phase>)> {
    run.state
        .accumulator
        .borrow()
        .records()
        .unwrap()
        .filter_map(|record| {
            let record = record.unwrap();
            (record.endpoint_url == url).then_some((record.timestamp_ns, record.benchmark_phase))
        })
        .collect()
}

/// Every source keeps fixed tick spacing and skips its own tick while busy.
/// A slow source never overlaps its periodic scrapes or delays another source;
/// direct boundary scrapes still bypass the single-flight guard.
#[test]
fn each_source_keeps_its_own_period_when_a_scrape_outlasts_the_interval() {
    use ServerMetricsScrapeMode::Continuous;

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let fast = TimedSource::new(&clock, "http://fast/metrics", |_, _| Some(LATENCY_NS));
    let slow = TimedSource::new(&clock, "http://slow/metrics", |mode, _| {
        Some(if mode == Continuous {
            1_000_000_000
        } else {
            LATENCY_NS
        })
    });
    let run = timed_run(&clock, &[fast.clone(), slow.clone()]);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(2_900_000_000).await;
        profiling.on_phase_end(body_clock.now_ns());
        profiling.finish().await.expect("profiling finish");
        // END boundary 2.916-2.924s and final 2.924-2.928s run before the
        // ordinary cadence stop joins the third slow scrape through 3.680s.
        assert_eq!(body_clock.now_ns(), 3_680_000_000);
    });

    // Activation 0-8ms and START 8-16ms (per-source boundary scrapes run
    // in turn, as the oracle's); both cadences start at 16ms and tick every
    // interval until the stop at 2.924s.
    let cadence: Vec<i64> = (0..=8).map(|k| 16_000_000 + k * INTERVAL_NS).collect();
    assert_eq!(fast.starts(Continuous), cadence);
    assert_eq!(
        slow.starts(Continuous),
        vec![16_000_000, 1_348_000_000, 2_680_000_000]
    );
    assert!(
        slow.starts(ServerMetricsScrapeMode::Boundary)
            .contains(&2_920_000_000),
        "the END boundary overlaps the unfinished periodic scrape"
    );
    let completed = |url| {
        recorded_phases(&run, url)
            .iter()
            .filter(|(at_ns, _)| cadence.contains(at_ns))
            .count()
    };
    assert_eq!(completed("http://fast/metrics"), 9);
    // Ordinary stop joins the third slow scrape instead of discarding its row.
    assert_eq!(completed("http://slow/metrics"), 3);
}

/// An endpoint that stops answering after the START
/// boundary cannot hold the final barrier past the oracle's bounds — the
/// END boundary and the final scrape each give up after the 30 s
/// `SCRAPE_TIMEOUT` — and stopping joins only the currently bounded cadence scrape.
#[test]
fn a_stalled_endpoint_bounds_the_final_barrier_at_the_scrape_timeout() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    // Activation 0-4ms and START 4-8ms answer; everything later stalls.
    let source = TimedSource::new(&clock, "http://stalled/metrics", |_, started_ns| {
        (started_ns < 8_000_000).then_some(LATENCY_NS)
    });
    let run = timed_run(&clock, std::slice::from_ref(&source));
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(1_000_000_000).await;
        profiling.on_phase_end(body_clock.now_ns());
        profiling.finish().await.expect("profiling finish");
        assert_eq!(
            body_clock.now_ns(),
            90_614_000_000,
            "END and final scrapes each time out, then stop joins the current bounded cadence scrape"
        );
        assert!(!run.state.cadence.is_running());
        run.finish_jsonl_stream().await;
    });
    assert_eq!(
        source.starts(ServerMetricsScrapeMode::Boundary),
        vec![4_000_000, 1_008_000_000, 1_008_000_000 + SCRAPE_TIMEOUT_NS]
    );
}

/// Run shutdown joins a delayed cadence scrape before closing ingestion, so
/// its accepted row reaches history instead of being rejected by the shutdown flag.
#[test]
fn run_shutdown_joins_a_delayed_cadence_scrape_and_retains_it() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source = TimedSource::new(&clock, "http://delayed/metrics", |_, started_ns| {
        Some(if started_ns < 8_000_000 {
            LATENCY_NS
        } else {
            50_000_000
        })
    });
    let run = timed_run(&clock, std::slice::from_ref(&source));
    let warmup = run.sidecar(warmup_identity(), false);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        body_clock.clone().sleep(10_000_000).await;
        assert!(run.state.cadence.is_running());
        run.finish_jsonl_stream().await;
        assert_eq!(body_clock.now_ns(), 58_000_000, "shutdown joins the scrape");
        assert!(!run.state.cadence.is_running());
        assert!(run.state.history_failure.borrow().is_none());
        assert!(
            run.state
                .accumulator
                .borrow()
                .records()
                .unwrap()
                .map(|record| record.unwrap())
                .any(|record| record.timestamp_ns == 8_000_000)
        );
    });
    assert_eq!(
        source.starts(ServerMetricsScrapeMode::Continuous),
        vec![8_000_000]
    );
}

/// A periodic scrape launched during warmup remains warmup-tagged while it
/// drains. Its observation and the final warmup scrape cannot double count the
/// same cumulative value, and no profiling START can overtake the barrier.
#[test]
fn delayed_in_flight_warmup_scrape_drains_before_final_and_profiling() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let source: Rc<dyn ServerMetricsSource> = Rc::new(ScriptedSource {
        clock: clock.clone(),
        url: "http://delayed/metrics".to_string(),
        steps: vec![(3_500_000_000, 6.0)],
        continuous_delay: Some((2_500_000_000, 1_500_000_000)),
    });
    let run = run_over_with_barrier(
        run_over(clock.clone(), 500_000_000, vec![source]),
        2_000_000_000,
        0,
    );
    let warmup = run.sidecar(warmup_identity(), false);
    let profiling = run.sidecar(profiling_identity(), true);
    let body_clock = clock.clone();
    drive(clock, async move {
        warmup.start().await.expect("warmup start");
        warmup.on_phase_start(0);
        body_clock.advance_to(1_000_000_000);
        warmup.on_phase_end(1_000_000_000);
        warmup.finish().await.expect("warmup finish");
        assert_eq!(body_clock.now_ns(), 4_000_000_000, "drained scrape");

        profiling.start().await.expect("profiling start");
        profiling.on_phase_start(4_000_000_000);
        profiling.on_phase_end(4_000_000_000);
        profiling.finish().await.expect("profiling finish");
        assert_eq!(body_clock.now_ns(), 6_000_000_000, "profiling flush");
    });
    let delayed = run
        .state
        .accumulator
        .borrow()
        .records()
        .unwrap()
        .map(|record| record.unwrap())
        .find(|record| record.request_sent_ns == Some(2_500_000_000))
        .expect("delayed periodic scrape retained")
        .clone();
    assert_eq!(delayed.benchmark_phase, Some(Phase::Warmup));
    let warmup_count = prefill_count(&run.summarize(Phase::Warmup, None));
    let profiling_count = prefill_count(&run.summarize(Phase::Profiling, None));
    assert_eq!(warmup_count, 6);
    assert_eq!(profiling_count, 0);
    assert_eq!(warmup_count + profiling_count, 6, "no double count");
}

/// One scripted fetch response; Copy so a cadence scrape after activation
/// can repeat the last one (the manager spawns its cadence loop as soon
/// as a source activates).
#[derive(Clone, Copy)]
struct FixtureMetricsResponse {
    status: u16,
    content_type: &'static str,
    body: &'static str,
    transport_error: Option<&'static str>,
}

struct FixtureMetricsFetcher {
    responses: RefCell<std::collections::VecDeque<FixtureMetricsResponse>>,
    last: RefCell<Option<FixtureMetricsResponse>>,
}

impl FixtureMetricsFetcher {
    fn new(responses: Vec<FixtureMetricsResponse>) -> Rc<Self> {
        Rc::new(Self {
            responses: RefCell::new(responses.into_iter().collect()),
            last: RefCell::new(None),
        })
    }
}

#[async_trait(?Send)]
impl MetricsFetcher for FixtureMetricsFetcher {
    async fn fetch(&self, _url: &str) -> RequestRecord {
        let response = {
            let next = self.responses.borrow_mut().pop_front();
            let response = next.or(*self.last.borrow()).expect("scripted response");
            *self.last.borrow_mut() = Some(response);
            response
        };
        let mut record = RequestRecord::started(0);
        if let Some(error) = response.transport_error {
            record.error = Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
                error,
            ));
            return record;
        }
        record.status = Some(response.status);
        record.recv_start_ns = Some(1);
        record.end_ns = Some(2);
        record.response_headers.insert(
            "content-type".to_string(),
            response.content_type.to_string(),
        );
        record
            .responses
            .push(aiperf_core::model::exchange::measure::Response::Text(
                aiperf_core::model::exchange::measure::TextResponse {
                    perf_ns: 1,
                    text: response.body.to_string(),
                    body: Default::default(),
                    content_type: Some(response.content_type.to_string()),
                },
            ));
        record
    }
}

fn run_with_sources(
    clock: Rc<aiperf_core::clock::SimClock>,
    sources: Vec<Rc<dyn ServerMetricsSource>>,
) -> ServerMetricsRun {
    run_over(clock, 60_000_000_000, sources)
}

fn run_with_source(
    clock: Rc<aiperf_core::clock::SimClock>,
    source: Rc<dyn ServerMetricsSource>,
) -> ServerMetricsRun {
    run_with_sources(clock, vec![source])
}

fn fixture_source(
    clock: Rc<aiperf_core::clock::SimClock>,
    responses: Vec<FixtureMetricsResponse>,
    url: &str,
) -> Rc<dyn ServerMetricsSource> {
    let clock_dyn: Rc<dyn Clock> = clock;
    Rc::new(PrometheusHttpSource::new(
        clock_dyn,
        FixtureMetricsFetcher::new(responses),
        url,
    ))
}

// A thread-local subscriber does not isolate tracing's process-wide
// callsite interest cache. Other activation tests exercise the same
// callsites without a subscriber, so log assertions run in fresh processes.
fn run_log_test_isolated(test_name: &str) -> bool {
    const CHILD_TEST: &str = "AIPERF_SERVER_METRICS_LOG_TEST";
    // libtest names are crate-relative; `module_path!()` also names the crate.
    let module = module_path!().split_once("::").unwrap().1;
    let full_name = format!("{module}::{test_name}");
    if std::env::var(CHILD_TEST).as_deref() == Ok(full_name.as_str()) {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &full_name, "--nocapture", "--test-threads=1"])
        .env(CHILD_TEST, &full_name)
        .output()
        .expect("spawn isolated server metrics log test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "isolated {full_name} must run and pass: {}\n{stdout}\n{stderr}",
        output.status
    );
    true
}

/// WARN-channel capture, same pattern as
/// the `aiperf-results` server-metrics integration suite.
#[derive(Clone, Default)]
struct LogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl Write for LogCapture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl LogCapture {
    fn install_at_debug(&self) -> tracing::subscriber::DefaultGuard {
        tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::DEBUG)
                .with_writer({
                    let capture = self.clone();
                    move || capture.clone()
                })
                .finish(),
        )
    }

    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

#[test]
fn activation_drops_a_non_200_source_and_keeps_a_200_source() {
    // The oracle's reachability probe answers only status == 200:
    // a 204 endpoint never activates
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_with_source(
        clock.clone(),
        fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 204,
                content_type: "text/plain",
                body: "",
                transport_error: None,
            }],
            "http://host/metrics",
        ),
    );
    let sidecar = run.sidecar(profiling_identity(), false);
    drive(clock.clone(), async move {
        sidecar.start().await.expect("activation start");
    });
    assert!(
        run.state.active.borrow().is_empty(),
        "a 204 endpoint must not activate"
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_with_source(
        clock.clone(),
        fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 200,
                content_type: "text/plain",
                body: "# TYPE up gauge\nup 1\n",
                transport_error: None,
            }],
            "http://host/metrics",
        ),
    );
    let sidecar = run.sidecar(profiling_identity(), false);
    drive(clock.clone(), async move {
        sidecar.start().await.expect("activation start");
    });
    assert_eq!(
        run.state.active.borrow().len(),
        1,
        "a 200 endpoint activates"
    );
}

#[test]
fn activation_logs_unreachable_at_debug_and_baseline_failure_at_warn() {
    if run_log_test_isolated("activation_logs_unreachable_at_debug_and_baseline_failure_at_warn") {
        return;
    }
    // Oracle log levels: an unreachable
    // endpoint probes at DEBUG; a reachable endpoint whose baseline
    // capture fails WARNs.
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = LogCapture::default();
    {
        let _guard = capture.install_at_debug();
        let run = run_with_source(
            clock.clone(),
            fixture_source(
                clock.clone(),
                vec![FixtureMetricsResponse {
                    status: 0,
                    content_type: "text/plain",
                    body: "",
                    transport_error: Some("connect refused"),
                }],
                "http://host/metrics",
            ),
        );
        let sidecar = run.sidecar(profiling_identity(), false);
        drive(clock.clone(), async move {
            sidecar.start().await.expect("activation start");
        });
        assert!(run.state.active.borrow().is_empty());
    }
    let output = capture.text();
    let unreachable: Vec<&str> = output
        .lines()
        .filter(|line| line.contains("server metrics skipped unreachable source"))
        .collect();
    assert_eq!(unreachable.len(), 1, "one unreachable log line: {output}");
    assert!(
        unreachable[0].contains("DEBUG"),
        "probe failures are DEBUG: {output}"
    );
    assert!(
        !output
            .lines()
            .any(|line| line.contains("WARN") && line.contains("server metrics")),
        "an unreachable endpoint must not WARN: {output}"
    );
    assert!(
        !output.contains("Capturing baseline metrics"),
        "no reachable endpoint, no baseline notice (oracle returns first): {output}"
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = LogCapture::default();
    {
        let _guard = capture.install_at_debug();
        let run = run_with_source(
            clock.clone(),
            fixture_source(
                clock.clone(),
                // 200 with a non-Prometheus content type: reachable, but
                // the baseline capture fails (the /prometheus/metrics
                // fallback repeats it).
                vec![FixtureMetricsResponse {
                    status: 200,
                    content_type: "application/json",
                    body: "{}",
                    transport_error: None,
                }],
                "http://host/metrics",
            ),
        );
        let sidecar = run.sidecar(profiling_identity(), false);
        drive(clock.clone(), async move {
            sidecar.start().await.expect("activation start");
        });
        assert!(run.state.active.borrow().is_empty());
    }
    let output = capture.text();
    let baseline: Vec<&str> = output
        .lines()
        .filter(|line| {
            line.contains("server metrics failed to capture baseline from reachable source")
        })
        .collect();
    assert_eq!(baseline.len(), 1, "one baseline-failure log line: {output}");
    assert!(
        baseline[0].contains("WARN"),
        "baseline failures WARN: {output}"
    );
    assert!(
        !output.contains("server metrics skipped unreachable source"),
        "a reachable-but-incompatible endpoint is not 'unreachable': {output}"
    );
    let notice = output
        .find("Capturing baseline metrics")
        .expect("a reachable endpoint announces the baseline capture");
    assert!(
        notice < output.find(baseline[0]).unwrap(),
        "the baseline notice precedes the baseline-failure warning: {output}"
    );
}

#[test]
fn malformed_endpoint_url_leaks_no_credentials_into_activation_logs() {
    if run_log_test_isolated("malformed_endpoint_url_leaks_no_credentials_into_activation_logs") {
        return;
    }
    // The url crate rejects the out-of-range port, and the
    // transport's bad-url error text reaches this log line — the exact
    // path the oracle redacts because aiohttp's InvalidUrlClientError
    // echoes the raw URL. Both the source field and the error text must
    // stay credential-free.
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = LogCapture::default();
    {
        let _guard = capture.install_at_debug();
        let clock_dyn: Rc<dyn Clock> = clock.clone();
        let transport = Rc::new(HttpTransport::new(clock.clone(), ClientConfig::default()));
        let source: Rc<dyn ServerMetricsSource> = Rc::new(PrometheusHttpSource::new(
            clock_dyn,
            Rc::new(HttpMetricsFetcher::new(transport)),
            "http://user:secret@host:99999/metrics?api_key=k",
        ));
        let run = run_with_source(clock.clone(), source);
        let sidecar = run.sidecar(profiling_identity(), false);
        drive(clock.clone(), async move {
            sidecar.start().await.expect("activation start");
        });
        assert!(run.state.active.borrow().is_empty());
    }
    let output = capture.text();
    assert!(
        output.contains("server metrics skipped unreachable source"),
        "the probe failure must be logged: {output}"
    );
    assert!(
        output.contains("<redacted>@host:99999"),
        "userinfo must be redacted: {output}"
    );
    assert!(
        !output.contains("secret"),
        "the password must never reach the log: {output}"
    );
    assert!(
        !output.contains("api_key=k"),
        "the query secret must never reach the log: {output}"
    );
}

#[test]
fn activation_logs_the_oracles_reachability_summary() {
    if run_log_test_isolated("activation_logs_the_oracles_reachability_summary") {
        return;
    }
    // Oracle controller-summary parity: after the per-endpoint DEBUG detail,
    // one INFO names reachable/configured counts and one WARN lists the
    // unreachable (already display-redacted) endpoints. With nothing
    // reachable, one INFO reports disablement.
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = LogCapture::default();
    {
        let _guard = capture.install_at_debug();
        let healthy = fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 200,
                content_type: "text/plain",
                body: "# TYPE up gauge\nup 1\n",
                transport_error: None,
            }],
            "http://host-a/metrics",
        );
        let mistyped = fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 0,
                content_type: "text/plain",
                body: "",
                transport_error: Some("connect refused"),
            }],
            "http://host-b/metrics",
        );
        let run = run_with_sources(clock.clone(), vec![healthy, mistyped]);
        let sidecar = run.sidecar(profiling_identity(), false);
        drive(clock.clone(), async move {
            sidecar.start().await.expect("activation start");
        });
    }
    let output = capture.text();
    assert!(
        output.contains("Server metrics enabled - 1/2 endpoint(s) reachable."),
        "the INFO summary must run at default verbosity: {output}"
    );
    let warn_line = output
        .lines()
        .find(|line| line.contains("WARN") && line.contains("Unreachable endpoints:"))
        .expect("the WARN summary must list the unreachable endpoint");
    assert!(warn_line.contains("http://host-b/metrics"), "{warn_line}");
    assert!(
        !warn_line.contains("host-a"),
        "the reachable endpoint is not listed as unreachable: {warn_line}"
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = LogCapture::default();
    {
        let _guard = capture.install_at_debug();
        let mistyped = fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 0,
                content_type: "text/plain",
                body: "",
                transport_error: Some("connect refused"),
            }],
            "http://host-b/metrics",
        );
        let run = run_with_source(clock.clone(), mistyped);
        let sidecar = run.sidecar(profiling_identity(), false);
        drive(clock.clone(), async move {
            sidecar.start().await.expect("activation start");
        });
    }
    let output = capture.text();
    assert!(
        output.contains("Server metrics disabled - no Prometheus endpoints reachable"),
        "the disabled summary must run: {output}"
    );
    assert!(
        !output.contains("Unreachable endpoints"),
        "nothing reachable means no unreachable list (oracle shape): {output}"
    );
}

#[test]
fn real_transport_classifies_non_2xx_through_the_status_gate() {
    // The real transport attaches an Http-coded record error to every
    // non-2xx response (client/http_client.rs); the source's status gate,
    // not that echo, classifies the outcome.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn serve_once(listener: tokio::net::TcpListener, response: &'static [u8]) {
        let mut stream = listener.accept().await.unwrap().0;
        let mut bytes = Vec::new();
        let mut chunk = [0; 1024];
        loop {
            let size = stream.read(&mut chunk).await.expect("read request");
            assert!(size > 0, "request headers ended prematurely");
            bytes.extend_from_slice(&chunk[..size]);
            if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        stream.write_all(response).await.unwrap();
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let source_at = |address: std::net::SocketAddr| {
            let transport = Rc::new(HttpTransport::new(clock.clone(), ClientConfig::default()));
            PrometheusHttpSource::new(
                clock.clone(),
                Rc::new(HttpMetricsFetcher::new(transport)),
                format!("http://{address}/metrics"),
            )
        };

        // 404 with a body: the record echo (Http 404, body text) must not
        // arrive as a bare Transport error; the status gate classifies it.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(serve_once(
            listener,
            b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found",
        ));
        let error = source_at(address)
            .scrape(ServerMetricsScrapeMode::Continuous)
            .await
            .expect_err("404 fails the status gate");
        assert_eq!(error, ServerMetricsError::HttpStatus(404));
        server.await.unwrap();

        // A terminal 302 without Location: the echo carries the status, so
        // a post-activation scrape treats it as a valid empty answer
        // (raise_for_status parity).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(serve_once(
            listener,
            b"HTTP/1.1 302 Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ));
        let outcome = source_at(address)
            .scrape(ServerMetricsScrapeMode::Continuous)
            .await
            .expect("a terminal 3xx passes the post-activation status gate");
        assert_eq!(outcome, ServerMetricsScrapeOutcome::Empty);
        server.await.unwrap();
    });
}

#[test]
fn real_transport_redirect_refusals_stay_transport_errors() {
    // A followable status that still carries a Location header is a
    // transport refusal or an exhausted chain, never a server answer:
    // aiohttp raises there (TooManyRedirects, NonHttpUrlRedirectClient-
    // Error) rather than returning it.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn read_request(stream: &mut tokio::net::TcpStream) -> String {
        let mut bytes = Vec::new();
        let mut chunk = [0; 1024];
        loop {
            let size = stream.read(&mut chunk).await.expect("read request");
            assert!(size > 0, "request headers ended prematurely");
            bytes.extend_from_slice(&chunk[..size]);
            if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        String::from_utf8(bytes).expect("ascii request")
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let source_at = |address: std::net::SocketAddr| {
            let transport = Rc::new(HttpTransport::new(clock.clone(), ClientConfig::default()));
            PrometheusHttpSource::new(
                clock.clone(),
                Rc::new(HttpMetricsFetcher::new(transport)),
                format!("http://{address}/metrics"),
            )
        };

        // Redirect loop: the same-origin self-loop is followed nine times
        // and refused at the tenth 3xx, so the server sees exactly ten
        // requests and the scrape is a Transport error with the reason.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = read_request(&mut stream).await;
                assert!(request.starts_with("GET /metrics"), "{request}");
                stream
                    .write_all(b"HTTP/1.1 302 Found\r\nLocation: /metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
        });
        let error = source_at(address)
            .scrape(ServerMetricsScrapeMode::Continuous)
            .await
            .expect_err("a redirect loop is a transport refusal, not an answer");
        match &error {
            ServerMetricsError::Transport(message) => {
                assert!(message.contains("redirect limit exceeded"), "{message}")
            }
            other => panic!("expected Transport, got {other:?}"),
        }
        server.await.unwrap();

        // A non-http(s) Location is refused, with the refusal reason.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _ = read_request(&mut stream).await;
            stream
                .write_all(b"HTTP/1.1 302 Found\r\nLocation: ftp://elsewhere/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
        });
        let error = source_at(address)
            .scrape(ServerMetricsScrapeMode::Continuous)
            .await
            .expect_err("a non-http redirect target is refused");
        match &error {
            ServerMetricsError::Transport(message) => {
                assert!(message.contains("metrics redirect target refused"), "{message}")
            }
            other => panic!("expected Transport, got {other:?}"),
        }
        server.await.unwrap();

        // A loop with a body must not classify as Incompatible either:
        // the oracle raises and the collector keeps running (the cadence
        // path removes sources only on Incompatible).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let _ = read_request(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 302 Found\r\nLocation: /metrics\r\nContent-Type: text/html\r\nContent-Length: 13\r\nConnection: close\r\n\r\n<html></html>")
                    .await
                    .unwrap();
            }
        });
        let error = source_at(address)
            .scrape(ServerMetricsScrapeMode::Continuous)
            .await
            .expect_err("a loop with a body is a transport refusal");
        assert!(
            matches!(&error, ServerMetricsError::Transport(_)),
            "expected Transport, got {error:?}"
        );
        server.await.unwrap();

        // The fallback leg at activation: the primary answers 200 with
        // non-Prometheus content, and the /prometheus/metrics fallback
        // loops. The source must not activate on the dead fallback URL;
        // the refusal reason surfaces through the Incompatible wrap.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = read_request(&mut stream).await;
            assert!(request.starts_with("GET /metrics "), "{request}");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = read_request(&mut stream).await;
                assert!(request.starts_with("GET /prometheus/metrics"), "{request}");
                stream
                    .write_all(b"HTTP/1.1 302 Found\r\nLocation: /prometheus/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
        });
        let error = source_at(address)
            .scrape(ServerMetricsScrapeMode::Activation)
            .await
            .expect_err("a looping fallback must not activate the source");
        match &error {
            ServerMetricsError::Incompatible(message) => {
                assert!(message.contains("redirect limit exceeded"), "{message}")
            }
            other => panic!("expected the fallback's Incompatible wrap, got {other:?}"),
        }
        server.await.unwrap();
    });
}

/// The oracle's `_ErrorState`: one row per distinct `(code, type, message)`
/// with a count, in first-seen order.
#[test]
fn collection_error_summary_counts_repeats_and_keeps_first_seen_order() {
    let mut state = CollectionErrorState::default();
    let status = ServerMetricsError::HttpStatus(500);
    state.record(collection_error("http://a/metrics", &status));
    state.record(scrape_timeout_error("http://a/metrics", SCRAPE_TIMEOUT_NS));
    state.record(collection_error("http://a/metrics", &status));

    let summary = state.summary();
    assert_eq!(summary.len(), 2, "repeats collapse into one counted row");
    assert_eq!(summary[0].code, Some(500));
    assert_eq!(summary[0].error_type, "ServerMetricsHttpStatusError");
    assert_eq!(summary[0].count, 2);
    assert_eq!(summary[1].error_type, SCRAPE_TIMEOUT_ERROR_TYPE);
    assert_eq!(summary[1].count, 1);
    assert!(
        summary[0].message.contains("http://a/metrics"),
        "the credential-free endpoint names the failing source: {}",
        summary[0].message
    );
}

/// A pathological endpoint that fails differently on every scrape must not
/// grow the artifact without bound; the overflow folds into one row, the
/// oracle's `AdditionalServerMetricsErrors`.
#[test]
fn collection_error_summary_caps_distinct_shapes() {
    let mut state = CollectionErrorState::default();
    for index in 0..(MAX_DISTINCT_COLLECTION_ERRORS + 5) {
        state.record(collection_error(
            "http://a/metrics",
            &ServerMetricsError::Transport(format!("failure {index}")),
        ));
    }
    let summary = state.summary();
    assert_eq!(summary.len(), MAX_DISTINCT_COLLECTION_ERRORS + 1);
    let overflow = summary.last().expect("overflow row");
    assert_eq!(overflow.error_type, ADDITIONAL_ERRORS_TYPE);
    assert_eq!(overflow.count, 5);
}

/// An unreachable probe is configuration hygiene, not a collection failure:
/// the oracle's `is_url_reachable()` returns `False` without raising, so only
/// a reachable endpoint's baseline failure reaches `error_summary`.
#[test]
fn activation_records_baseline_failures_but_not_unreachable_probes() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_with_source(
        clock.clone(),
        fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 0,
                content_type: "text/plain",
                body: "",
                transport_error: Some("connect refused"),
            }],
            "http://host/metrics",
        ),
    );
    let sidecar = run.sidecar(profiling_identity(), false);
    drive(clock.clone(), async move {
        sidecar.start().await.expect("activation start");
    });
    assert!(
        run.error_summary().is_empty(),
        "an unreachable probe is not a recorded collection failure"
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = run_with_source(
        clock.clone(),
        fixture_source(
            clock.clone(),
            vec![FixtureMetricsResponse {
                status: 200,
                content_type: "application/json",
                body: "{}",
                transport_error: None,
            }],
            "http://host/metrics",
        ),
    );
    let sidecar = run.sidecar(profiling_identity(), false);
    drive(clock.clone(), async move {
        sidecar.start().await.expect("activation start");
    });
    let summary = run.error_summary();
    assert_eq!(
        summary.len(),
        1,
        "a reachable non-Prometheus endpoint is recorded"
    );
    assert_eq!(summary[0].error_type, "ServerMetricsIncompatibleEndpoint");
    assert_eq!(summary[0].count, 1);
}

/// The oracle's `_safe_repr` bound: one hostile response echoing its own body
/// into a transport error must not bloat the artifact past a fixed message
/// length, and the cut is marked rather than silent.
#[test]
fn collection_error_messages_are_bounded() {
    let long = "x".repeat(MAX_ERROR_MESSAGE_CHARS + 100);
    let error = collection_error("http://a/metrics", &ServerMetricsError::Transport(long));
    assert_eq!(
        error.message.chars().count(),
        MAX_ERROR_MESSAGE_CHARS + 1,
        "bounded to the oracle's limit plus the ellipsis"
    );
    assert!(error.message.ends_with('…'));
}

/// The `json!`/`Value` projection the typed slim row must stay byte-identical
/// to; the byte-identity oracle for the tests below.
fn value_projection_reference(record: &ServerMetricsRecord) -> Value {
    let metrics = record
        .metrics
        .iter()
        .filter(|(name, _)| !name.ends_with("_info"))
        .map(|(name, family)| {
            (
                name.clone(),
                Value::Array(family.samples.iter().map(sample_value).collect()),
            )
        })
        .collect::<Map<_, _>>();
    json!({
        "endpoint_url": record.endpoint_url,
        "timestamp_ns": record.timestamp_ns,
        "endpoint_latency_ns": record.endpoint_latency_ns,
        "metrics": metrics,
        "request_sent_ns": record.request_sent_ns,
        "first_byte_ns": record.first_byte_ns,
        "benchmark_phase": record.benchmark_phase,
        "phase_index": record.phase_index,
        "profiling_index": record.profiling_index,
        "phase_name": record.phase_name,
        "phase_kind": record.phase_kind,
    })
}

/// The typed slim row must be byte-identical to the `json!`/`Value` projection
/// it replaced: same key order, same `null` for absent options, same float
/// formatting, same sorted metric-name order, same `_info` filtering.
#[test]
fn slim_row_bytes_match_the_value_projection() {
    let labels = BTreeMap::from([
        ("model".to_string(), "a".to_string()),
        ("route".to_string(), "/v1".to_string()),
    ]);
    let record = ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns: 1_700_000_000_000_000_000,
        endpoint_latency_ns: None,
        request_sent_ns: Some(1_700_000_000_000_000_100),
        first_byte_ns: None,
        is_duplicate: false,
        benchmark_phase: Some(Phase::Profiling),
        phase_index: Some(2),
        profiling_index: Some(1),
        phase_name: Some("storm".to_string()),
        phase_kind: Some(Phase::Profiling),
        metrics: BTreeMap::from([
            (
                "histogram_seconds".to_string(),
                crate::capture::server_metrics::MetricFamily {
                    metric_type: PrometheusMetricType::Histogram,
                    description: "Histogram".to_string(),
                    samples: vec![
                        MetricSample::Histogram {
                            labels: labels.clone(),
                            value: aiperf_core::model::metrics::HistogramValue {
                                buckets: BTreeMap::from([
                                    ("+Inf".to_string(), 2.5),
                                    ("1".to_string(), 1.0),
                                ]),
                                sum: Some(1.25),
                                count: Some(2.0),
                            },
                        },
                        MetricSample::Histogram {
                            labels: BTreeMap::new(),
                            value: aiperf_core::model::metrics::HistogramValue {
                                buckets: BTreeMap::new(),
                                sum: None,
                                count: None,
                            },
                        },
                    ],
                },
            ),
            (
                "queue_info".to_string(),
                crate::capture::server_metrics::MetricFamily {
                    metric_type: PrometheusMetricType::Gauge,
                    description: "Info".to_string(),
                    samples: vec![MetricSample::Scalar {
                        labels: labels.clone(),
                        value: 1.0,
                    }],
                },
            ),
            (
                "queue".to_string(),
                crate::capture::server_metrics::MetricFamily {
                    metric_type: PrometheusMetricType::Gauge,
                    description: "Queued".to_string(),
                    samples: vec![
                        MetricSample::Scalar {
                            labels: BTreeMap::new(),
                            value: 3.0,
                        },
                        MetricSample::Scalar {
                            labels,
                            value: 0.1 + 0.2,
                        },
                    ],
                },
            ),
        ]),
    };

    let typed = serde_json::to_vec(&SlimRecordRow::new(&record)).unwrap();
    let value = serde_json::to_vec(&value_projection_reference(&record)).unwrap();
    assert_eq!(
        String::from_utf8(typed).unwrap(),
        String::from_utf8(value).unwrap()
    );
}

/// A scrape with no measured HTTP round trip must keep its latency absent. The
/// oracle's slim row types the field as a required integer, which cannot
/// represent a missing measurement and fails validation on one; native must
/// stay robust without fabricating a zero-nanosecond latency, which would read
/// as a real (impossibly fast) measurement and skew any latency statistic
/// computed from the artifact.
#[test]
fn slim_row_keeps_a_missing_endpoint_latency_absent_instead_of_zero() {
    let record = ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns: 1_700_000_000_000_000_000,
        endpoint_latency_ns: None,
        request_sent_ns: None,
        first_byte_ns: None,
        is_duplicate: false,
        benchmark_phase: Some(Phase::Profiling),
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics: BTreeMap::new(),
    };

    let row = serde_json::to_value(SlimRecordRow::new(&record)).unwrap();
    assert!(
        row.get("endpoint_latency_ns").is_none_or(Value::is_null),
        "a scrape without a measured latency must not report one: {row}"
    );
}

/// Float formatting must match the `Value` projection at the edges. A typed
/// `f64` field and a `Value::Number` both reach serde_json's ryu formatter, but
/// a regression would silently change the artifact bytes, so pin the extremes:
/// very large, very small, negative zero, exponent-notation values, and the
/// non-finite values the `Value` path projects as `null`.
#[test]
fn slim_row_float_extremes_match_the_value_projection() {
    let values = [
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        5.0e-324,
        1.0e300,
        1.0e-300,
        -0.0,
        0.0,
        1.0e-7,
        1.0e21,
        123_456_789_012_345_678.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let record = ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns: 0,
        endpoint_latency_ns: None,
        request_sent_ns: None,
        first_byte_ns: None,
        is_duplicate: false,
        benchmark_phase: None,
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics: BTreeMap::from([(
            "extremes".to_string(),
            crate::capture::server_metrics::MetricFamily {
                metric_type: PrometheusMetricType::Gauge,
                description: "Extremes".to_string(),
                samples: values
                    .iter()
                    .map(|value| MetricSample::Scalar {
                        labels: BTreeMap::new(),
                        value: *value,
                    })
                    .collect(),
            },
        )]),
    };

    let typed = serde_json::to_vec(&SlimRecordRow::new(&record)).unwrap();
    let value = serde_json::to_vec(&value_projection_reference(&record)).unwrap();
    assert_eq!(typed, value);
}

#[test]
fn slim_row_absent_endpoint_latency_serializes_null_not_zero() {
    let record = ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns: 0,
        endpoint_latency_ns: None,
        request_sent_ns: None,
        first_byte_ns: None,
        is_duplicate: false,
        benchmark_phase: None,
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics: BTreeMap::new(),
    };
    let row = serde_json::to_value(SlimRecordRow::new(&record)).unwrap();
    assert!(row["endpoint_latency_ns"].is_null(), "{row}");

    let mut observed = record;
    observed.endpoint_latency_ns = Some(0);
    let row = serde_json::to_value(SlimRecordRow::new(&observed)).unwrap();
    assert_eq!(row["endpoint_latency_ns"], 0, "{row}");
}

#[cfg(not(feature = "kubernetes"))]
#[test]
fn featureless_build_refuses_discovery_it_cannot_perform() {
    for (mode, in_cluster) in [
        (ServerMetricsDiscoveryMode::Kubernetes, false),
        (ServerMetricsDiscoveryMode::Kubernetes, true),
        (ServerMetricsDiscoveryMode::Auto, true),
    ] {
        let error = discovery_unavailable(mode, in_cluster)
            .expect_err("pod discovery must not be silently skipped")
            .to_string();
        assert!(
            error.contains("`kubernetes` feature"),
            "{mode:?}/{in_cluster}: {error}"
        );
    }
}

#[cfg(not(feature = "kubernetes"))]
#[test]
fn featureless_build_proceeds_where_discovery_finds_nothing_anyway() {
    // `disabled` never discovers and `auto` outside a cluster discovers
    // nothing in a `kubernetes` build either, so neither loses a target.
    for (mode, in_cluster) in [
        (ServerMetricsDiscoveryMode::Disabled, false),
        (ServerMetricsDiscoveryMode::Disabled, true),
        (ServerMetricsDiscoveryMode::Auto, false),
    ] {
        discovery_unavailable(mode, in_cluster)
            .unwrap_or_else(|error| panic!("{mode:?}/{in_cluster}: {error}"));
    }
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn dropped_ingest_waiter_does_not_lose_accepted_sqlite_row_or_stream() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("history.jsonl");
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            0,
            Vec::new(),
            Vec::new(),
            aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
            Some((16 * 1_048_576, 4096)),
        )),
    };
    let entered = std::sync::Arc::new(Notify::new());
    let release = std::sync::Arc::new(Notify::new());
    *run.state.ingest_test_gate.borrow_mut() = Some((entered.clone(), release.clone()));
    drive(clock, async {
        run.activate_storage(directory.path()).unwrap();
        run.activate_jsonl_stream(&path);
        let state = run.state.clone();
        let waiter =
            tokio::task::spawn_local(async move { state.ingest_record(record(20, false)).await });
        entered.notified().await;
        waiter.abort();
        let _ = waiter.await;
        release.notify_one();
        run.finish_jsonl_stream().await;
        assert!(run.state.history_failure.borrow().is_none());
        assert_eq!(
            run.state
                .accumulator
                .borrow()
                .records()
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .len(),
            1
        );
    });
    assert_eq!(
        std::fs::read_to_string(path).unwrap().lines().count(),
        1,
        "the accepted row reaches the private stream after its waiter is gone"
    );
}

#[cfg(feature = "server-metrics-storage")]
#[test]
fn pending_and_memory_ingestion_stream_accepted_rows() {
    for storage_budget in [None, Some((16 * 1_048_576, 4096))] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("history.jsonl");
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let run = ServerMetricsRun {
            state: Rc::new(ServerMetricsState::new(
                clock.clone(),
                WallClock::default(),
                ServerMetricsTimeouts::default(),
                1_000_000_000,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
                storage_budget,
            )),
        };
        if let Some((max_bytes, flush_bytes)) = storage_budget {
            *run.state.accumulator.borrow_mut() = ServerMetricsAccumulator::with_storage(
                aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
                directory.path(),
                max_bytes,
                flush_bytes,
            );
            assert!(run.state.accumulator.borrow().has_pending_history());
        } else {
            assert!(!run.state.accumulator.borrow().has_pending_history());
        }
        drive(clock, async {
            run.activate_jsonl_stream(&path);
            assert!(run.state.ingest_record(record(20, false)).await);
            run.finish_jsonl_stream().await;
            assert!(run.state.history_failure.borrow().is_none());
            assert_eq!(run.state.accumulator.borrow().records().unwrap().count(), 1);
            #[cfg(feature = "distributed")]
            {
                let wire = run.wire_state(true).unwrap();
                let (rows, bytes, failure) = wire.history_receipt();
                assert_eq!(rows, Some(1));
                assert!(bytes.is_some());
                assert!(failure.is_none());
            }
        });
        assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 1);
    }
}

#[test]
fn queued_records_after_the_tripping_scrape_stay_out_of_both_streams() {
    let directory = tempfile::tempdir().unwrap();
    let public_path = directory.path().join("public.jsonl");
    let private_path = directory.path().join("private.jsonl");
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let run = ServerMetricsRun {
        state: Rc::new(ServerMetricsState::new(
            clock.clone(),
            WallClock::default(),
            ServerMetricsTimeouts::default(),
            1_000_000_000,
            0,
            0,
            0,
            Vec::new(),
            Vec::new(),
            0,
            None,
        )),
    };
    let entered = std::sync::Arc::new(Notify::new());
    let release = std::sync::Arc::new(Notify::new());
    *run.state.ingest_test_gate.borrow_mut() = Some((entered.clone(), release.clone()));
    drive(clock, async {
        run.activate_public_jsonl_stream(&public_path);
        run.activate_jsonl_stream(&private_path);
        run.state.ensure_ingest_driver();
        let sender = run.state.ingest_tx.borrow().as_ref().unwrap().clone();
        let (first_reply, first_response) = tokio::sync::oneshot::channel();
        let (second_reply, second_response) = tokio::sync::oneshot::channel();
        sender
            .send(IngestCommand::Record(record(10, false), first_reply))
            .await
            .unwrap();
        sender
            .send(IngestCommand::Record(record(20, false), second_reply))
            .await
            .unwrap();
        entered.notified().await;
        release.notify_one();
        assert!(first_response.await.unwrap().is_err());
        assert!(!second_response.await.unwrap().unwrap());
        drop(sender);
        run.finish_jsonl_stream().await;
        assert!(
            run.state
                .accumulator
                .borrow()
                .records()
                .unwrap()
                .next()
                .is_none()
        );
    });
    assert_eq!(
        std::fs::read_to_string(public_path)
            .unwrap()
            .lines()
            .count(),
        1
    );
    assert_eq!(
        std::fs::read_to_string(private_path)
            .unwrap()
            .lines()
            .count(),
        0
    );
}

#[test]
fn server_metrics_timeout_settings_validate_bounds_and_preserve_wire_default() {
    let defaults = ServerMetricsTimeouts::read(123, |_| Ok(None)).unwrap();
    assert_eq!(defaults.scrape_ns, SCRAPE_TIMEOUT_NS);
    assert_eq!(defaults.reachability_ns, 123);
    for (name, invalid) in [
        (SCRAPE_TIMEOUT_ENV, "0.09"),
        (SCRAPE_TIMEOUT_ENV, "600.1"),
        (SCRAPE_TIMEOUT_ENV, "NaN"),
        (SCRAPE_TIMEOUT_ENV, "inf"),
        (SCRAPE_TIMEOUT_ENV, "bad"),
        (REACHABILITY_TIMEOUT_ENV, "0"),
        (REACHABILITY_TIMEOUT_ENV, "301"),
        (REACHABILITY_TIMEOUT_ENV, "1.5"),
    ] {
        let error =
            ServerMetricsTimeouts::read(123, |key| Ok((key == name).then(|| invalid.to_owned())))
                .err()
                .expect("invalid timeout must fail");
        assert!(error.to_string().contains(name));
    }
    let timeouts = ServerMetricsTimeouts::read(123, |key| {
        Ok(Some(
            if key == SCRAPE_TIMEOUT_ENV {
                "0.125"
            } else {
                "2"
            }
            .to_owned(),
        ))
    })
    .unwrap();
    assert_eq!(timeouts.scrape_ns, 125_000_000);
    assert_eq!(timeouts.reachability_ns, 2_000_000_000);
    assert_eq!(
        timeouts.budget(ServerMetricsScrapeMode::Activation),
        125_000_000
    );
}

#[test]
fn no_collector_distributed_barrier_rejects_invalid_scrape_timeout() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::no_collector_distributed_barrier_rejects_invalid_scrape_timeout"
        ),
        &[("AIPERF_SERVER_METRICS_SCRAPE_TIMEOUT", Some("NaN"))],
    ) {
        return;
    }
    assert!(
        distributed_warmup_boundary_sidecar_without_collectors(
            "warmup".into(),
            &tls_spec(&[], None),
            Rc::new(aiperf_core::clock::SimClock::new()),
            None,
        )
        .is_err()
    );
}
