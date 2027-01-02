// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stopped return-child interception through the actual phase runner and artifacts.

use super::*;
use {
    aiperf_workloads::agentx::loader::JoinPrerequisite,
    aiperf_workloads::agentx::loader::SpawnBranch,
};

#[path = "credit_settlement_abort_fixture.rs"]
mod credit_settlement_abort_fixture;
use credit_settlement_abort_fixture::AbortPoint;

fn assert_request_capped_return_child(credit_dispatch: bool) {
    run_return_child_capture(credit_dispatch, None);
}

fn run_return_child_capture(credit_dispatch: bool, abort: Option<AbortPoint>) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let result = drive_sim(clock, move |_| async move {
        let metrics = MetricsConfig::default();
        let capture = Rc::new(RunCapture::from_policy(
            runtime_clock.clone(),
            0,
            metrics.clone(),
            RunCapturePolicy {
                is_raw_enabled: true,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: false,
                drops_agentic_overflow_records: true,
            },
            Rc::new(DirectIssuanceAuthority::new()),
            HashMap::from([("profiling".to_owned(), 3)]),
        ));
        let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 1.0,
            "itl_ms": 0.0,
            "ttft_jitter_cv": 0.0,
            "itl_jitter_cv": 0.0,
            "clock": "sim"
        }))
        .unwrap();
        let backend = FakeRequestExecutorFactory::new(params.params())
            .build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: runtime_clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: vec!["http://dry-run.invalid".into()],
                model: "test-model".into(),
                transport: crate::request::turn_execution::ExecutionTransportPolicy {
                    raw_capture: true,
                    ..Default::default()
                },
                prepared_endpoints: None,
                credit_materializer: None,
                virtual_worker_width: None,
                worker_labels: None,
                token_accounting: None,
                content_server_base: None,
            })
            .unwrap();
        let dispatcher = Rc::new(ConfiguredDispatcher::new(
            backend.clone(),
            "test-model".into(),
            capture.clone(),
        ));
        dispatcher.reports.configure().unwrap();
        let reports = dispatcher.reports.clone();
        let mut rows = conversations();
        rows[0].turns.truncate(3);
        rows[0].turns[1].spawn_branch.push(SpawnBranch {
            branch_id: "return-fork".into(),
            source_order: 0,
            child_session_ids: vec!["child".into()],
            background: false,
            mode_fork: true,
            start_timestamp_ms: Some(11.0),
            overlaps_parent_issue: false,
        });
        rows[0].turns[2].join_prerequisite.push(JoinPrerequisite {
            branch_id: "return-fork".into(),
            child_session_ids: vec!["child".into()],
        });
        let mut child = rows[0].clone();
        child.session_id = "child".into();
        child.parent_conversation_id = Some("root".into());
        child.turns = rows[0].turns[..2].to_vec();
        for (index, turn) in child.turns.iter_mut().enumerate() {
            turn.timestamp_ms = Some(11.0 + index as f64);
            turn.delay_ms = (index > 0).then_some(0.0);
            turn.source_trace_id = "return-child-source".into();
            turn.source_outer_idx = index as i64;
            turn.spawn_branch.clear();
            turn.join_prerequisite.clear();
        }
        rows.push(child);
        let mut plan = phase_plan(
            &rows,
            new_warmup_handoff_carrier(),
            capture.clone(),
            false,
            credit_dispatch,
        )
        .with_enforce_stop(true);
        let during_child = abort == Some(AbortPoint::ChildAdmission);
        plan.config.stop.total_expected_requests = Some(if during_child { 2 } else { 1 });
        let abort_dispatcher = Rc::new(credit_settlement_abort_fixture::AbortSettlement {
            point: abort.unwrap_or(AbortPoint::BeforeSettlement),
            inner: dispatcher.clone(),
            runtime: Default::default(),
            aborted: Default::default(),
            abort_ready: Default::default(),
            issued: Default::default(),
        });
        let dispatcher: Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher> =
            if abort.is_some() {
                plan.workload = Rc::new(credit_settlement_abort_fixture::BindAbortRuntime {
                    inner: plan.workload.clone(),
                    dispatcher: abort_dispatcher.clone(),
                });
                abort_dispatcher.clone()
            } else {
                dispatcher
            };
        let workload = plan.workload.clone();
        let mut execution = Box::pin(run_scheduled_phases(
            vec![plan],
            runtime_clock.clone(),
            dispatcher,
            Rc::new(aiperf_workloads::timing::phase::NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        ));
        if abort.is_some() {
            tokio::select! {
                result = &mut execution => panic!("phase finished before injected abort: success={}", result.is_ok()),
                _ = abort_dispatcher.abort_ready.notified() => {}
            }
            let runtime = abort_dispatcher.runtime.borrow().upgrade().unwrap();
            // Abandon the phase future too: a callback-less phase is not an
            // ordinary successful drain and must not be awaited as one.
            drop(execution);
            workload.on_phase_complete();
            use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
            runtime.scheduler().wait_idle().await;
            assert!(abort_dispatcher.aborted.get());
            assert_eq!(runtime.scheduler().task_count(), 0);
            assert_eq!(runtime.session_retire_errors(), 0);
            assert_eq!(runtime.admission_state().open_owner_sessions, 0);
            let branches = workload.branch_stats_snapshot().unwrap();
            assert_eq!(branches.parents_suspended, 0);
            assert_eq!(branches.parents_resumed, 0);
            if !during_child {
                assert_eq!(branches.children_truncated, 0);
            } else {
                assert_eq!(branches.children_spawned, 1);
            }
            reports.seal_reports().await.unwrap();
            let drained = backend.drain_records(runtime_clock.now_ns()).unwrap();
            assert!(
                !drained.is_empty(),
                "the actual backend completed the parent"
            );
            if !during_child {
                assert_eq!(drained.len(), 1);
            }
            backend.shutdown().await.unwrap();
            assert_eq!(
                abort_dispatcher.issued.borrow().len(),
                if during_child { 2 } else { 1 }
            );
            let records = capture
                .finish(&abort_dispatcher.issued.borrow(), drained)
                .unwrap();
            assert!(
                records.is_empty(),
                "aborted settlement retained raw/metric records"
            );
            return;
        }
        let report = execution.await.unwrap();
        let profiling = &report.reports[0].report;
        assert_eq!(profiling.turns.len(), 1);
        assert_eq!(profiling.turns[0].conversation_id.as_deref(), Some("root"));
        assert_eq!(profiling.turns[0].turn_index, 1);
        let branches = profiling.branch_stats.as_ref().unwrap();
        assert_eq!(branches.children_spawned, 0);
        assert_eq!(
            branches.children_truncated, 0,
            "a stopped late parent never activates the return-fork child"
        );
        assert_eq!(branches.parents_suspended, 0);
        assert_eq!(branches.parents_resumed, 0);
        assert_eq!(branches.joins_suppressed, 0);
        assert_eq!(profiling.session_retire_errors, 0);
        assert_eq!(report.phases[0].in_flight_requests, 0);
        assert!(!report.phases[0].forced_completion);
        let issued = profiling
            .turns
            .iter()
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect::<HashMap<_, _>>();
        reports.seal_reports().await.unwrap();
        let drained = backend.drain_records(runtime_clock.now_ns()).unwrap();
        assert_eq!(drained.len(), 1);
        backend.shutdown().await.unwrap();
        let records = capture.finish(&issued, drained).unwrap();
        assert_eq!(records.len(), 1);
        assert!(!records[0].ingest.errored);
        assert!(!records[0].ingest.canceled);
        let mut raw = Vec::new();
        let mut metric = Vec::new();
        write_raw_record_jsonl_row(
            &mut raw,
            &records[0],
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        write_record_jsonl_row(
            &mut metric,
            &records[0],
            &metrics,
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        for rows in [json_rows(&raw), json_rows(&metric)] {
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["metadata"]["turn_index"], json!(1));
            assert_eq!(rows[0]["metadata"]["source_outer_idx"], json!(91));
            assert_eq!(rows[0]["metadata"]["agent_depth"], json!(0));
            assert_eq!(rows[0]["metadata"]["was_cancelled"], json!(false));
            assert_eq!(rows[0]["metadata"]["phase_kind"], json!("profiling"));
        }
    });
    assert!(!result.deadlocked);
}

#[test]
fn request_capped_return_child_with_awaited_executor() {
    assert_request_capped_return_child(false);
}

#[test]
fn request_capped_return_child_with_credit_executor() {
    assert_request_capped_return_child(true);
}

#[test]
fn credit_settlement_aborted_before_first_poll_excludes_raw_and_metric_records() {
    run_return_child_capture(true, Some(AbortPoint::BeforeSettlement));
}

#[test]
fn credit_settlement_aborted_during_child_batch_excludes_raw_and_metric_records() {
    run_return_child_capture(true, Some(AbortPoint::ChildAdmission));
}
