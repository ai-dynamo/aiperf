// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live cancellation score-identity pin; fake containers, real HTTP client.
//! The endpoint accepts each full request and never returns response headers.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::AsyncReadExt;

fn score_identity(run_dir: &Path) -> (Vec<u8>, String, Vec<String>, String) {
    let data = crate::runs::reporting::reader::read_run_dir(run_dir).expect("derive");
    let classifications = journal_events(run_dir)
        .into_iter()
        .filter_map(|event| match event {
            EvalJournalEvent::TrialFinished {
                key,
                classification,
                ..
            } => Some(format!("{key:?} {classification:?}")),
            _ => None,
        })
        .collect();
    (
        std::fs::read(run_dir.join("results.jsonl")).expect("results"),
        format!("{:?} {:?}", data.profiles, data.journal_complete),
        classifications,
        format!(
            "{:?} {:?}",
            data.plan.comparability, data.plan.comparability_key
        ),
    )
}

#[tokio::test(flavor = "current_thread")]
async fn raw_reconciliation_wall_cancel_is_score_invisible_after_wire_dispatch() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}/v1", listener.local_addr().expect("address"));
    let received = Arc::new(AtomicUsize::new(0));
    let seen = received.clone();
    let server = tokio::spawn(async move {
        let mut connections = tokio::task::JoinSet::new();
        loop {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let seen = seen.clone();
            connections.spawn(async move {
                let mut bytes = Vec::new();
                let header_end = loop {
                    let mut buffer = [0; 4096];
                    let size = socket.read(&mut buffer).await.expect("read headers");
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&buffer[..size]);
                    if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = std::str::from_utf8(&bytes[..header_end]).expect("headers");
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().expect("length"))
                    })
                    .expect("content length");
                while bytes.len() < header_end + length {
                    let mut buffer = [0; 4096];
                    let size = socket.read(&mut buffer).await.expect("read body");
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&buffer[..size]);
                }
                seen.fetch_add(1, Ordering::SeqCst);
                // Keep the connection alive without a response until cancellation.
                std::future::pending::<()>().await;
                drop(socket);
            });
        }
    });
    let mut baseline = None;
    for (capture, fault) in [
        (None, 0),
        (Some(false), 0),
        (Some(true), 0),
        (Some(true), 1),
        (Some(true), 2),
    ] {
        let mut config = config(
            &["cancel"],
            &["a"],
            serde_json::json!({"seed": 5, "concurrency": {"trials": 1}}),
        );
        config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url.clone()];
        config.agent.limits.wall_time_seconds = Some(3.0);
        config.capture = capture
            .map(|raw| crate::suite_integration::run_config::CaptureConfig { raw: Some(raw) });
        let fixture = Fixture::new(config);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let key = TrialKey {
            repetition: order[0].clone(),
            trial_index: 0,
        };
        let mut hooks = EvalRunHooks::default();
        if fault == 1 {
            hooks.fail_raw_write = Some(key.clone());
        }
        if fault == 2 {
            hooks.fail_raw_directory_sync = Some(key.clone());
        }
        let mut svc = services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions(&[]),
            hooks,
            policy(),
        );
        svc.driver = DriverSelection::Endpoint;
        let run_dir = fixture.run_dir("run");
        let before = received.load(Ordering::SeqCst);
        let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
            .await
            .expect("suite");
        assert!(outcome.complete);
        assert_eq!(
            received.load(Ordering::SeqCst),
            before + 1,
            "wall stop follows server receipt"
        );
        let dir = run_dir.join(key.directory().as_str());
        let document = super::trial_worker::read_trial_document(&dir).expect("trial");
        assert_eq!(
            document.agent.as_ref().unwrap().stop,
            AgentStopReason::Limit {
                limit: aiperf_core::model::agent::limits::AgentLimitKind::WallTime
            }
        );
        assert_eq!(document.agent.as_ref().unwrap().counters.model_calls, 1);
        assert!(
            dir.join("verify-0/verification.json").is_file(),
            "a session wall limit must still verify"
        );
        assert!(
            journal_events(&run_dir).iter().any(|event| matches!(event,
                EvalJournalEvent::TrialFinished { key: finished, .. } if finished == &key
            )),
            "a session wall limit must retain its scheduler terminal"
        );
        if capture != Some(false) {
            let label = document.client_capture.expect("capture");
            assert_eq!(
                label.raw.status,
                crate::capture::raw_capture::RawArtifactStatus::Partial
            );
            let reconciliation = label.reconciliation.expect("reconciliation");
            assert_eq!(reconciliation.request_only_rows, u64::from(fault != 1));
            assert_eq!(reconciliation.completed_calls, 0);
            if fault != 1 {
                assert_eq!(
                    reconciliation.status,
                    crate::capture::raw_capture::reconciliation::ReconciliationStatus::Matched
                );
                assert_eq!(label.raw.rows, 1);
                assert_eq!(label.raw.rows_skipped, 0);
                let raw = std::fs::read_to_string(dir.join("raw.jsonl")).expect("raw");
                let raw: Value = serde_json::from_str(raw.trim()).expect("row");
                let record = std::fs::read_to_string(dir.join("records.jsonl")).expect("record");
                let record: Value = serde_json::from_str(record.trim()).expect("row");
                assert!(raw["metadata"]["x_request_id"].is_string());
                assert_eq!(
                    raw["metadata"]["x_request_id"],
                    record["metadata"]["x_request_id"]
                );
                assert!(raw["payload"].is_object());
                assert_eq!(
                    raw["error"],
                    serde_json::json!({
                        "code": 499,
                        "type": "RequestCancellationError",
                        "message": "request cancelled before a completed transport exchange was retained"
                    })
                );
                assert!(raw.get("status").is_none());
                assert_eq!(raw["responses"], serde_json::json!([]));
                // Shared raw metadata describes metric settlement, not a
                // retained response or the richer raw cancellation evidence.
                assert_eq!(raw["metadata"]["was_cancelled"], false);
                assert!(
                    raw["metadata"]
                        .get("cancellation_time_monotonic_ns")
                        .is_none()
                );
                assert_eq!(record["metadata"]["was_cancelled"], false);
                assert!(record["metadata"]["cancellation_time_monotonic_ns"].is_null());
                let end = raw["metadata"]["request_end_monotonic_ns"]
                    .as_i64()
                    .unwrap();
                assert_eq!(
                    end,
                    record["metadata"]["request_end_monotonic_ns"]
                        .as_i64()
                        .unwrap()
                );
                assert!(end >= raw["start_perf_ns"].as_i64().unwrap());
                assert_eq!(
                    record["error"],
                    serde_json::json!({
                        "code": 499,
                        "type": "RequestCancellationError",
                        "message": "request was cancelled by benchmark policy"
                    })
                );
            } else {
                assert_eq!(
                    reconciliation.status,
                    crate::capture::raw_capture::reconciliation::ReconciliationStatus::Mismatched
                );
                assert!(!dir.join("raw.jsonl").exists());
            }
        } else {
            assert!(document.client_capture.is_none());
        }
        let identity = score_identity(&run_dir);
        if let Some(baseline) = &baseline {
            assert_eq!(
                &identity, baseline,
                "results bytes, derived rows, journal classifications and comparability: {capture:?}/{fault}"
            );
        } else {
            baseline = Some(identity);
        }
    }
    server.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn operator_cancel_racing_submitted_seal_preserves_outcome_without_freeze() {
    use crate::execution::contracts::execution::DockerRuntime;
    use crate::execution::task_runtime::EvalTaskFactory;
    use crate::model::wire::policy::PhaseNetwork;
    use crate::model::wire::policy::TrialNetworks;
    use crate::model::wire::trial::record::VerifyRecord;
    use crate::runs::trial::{AgentStage, TrialPlan, TrialServices, run_agent_stage};
    use crate::suite_integration::fixture_clock::FixtureClock;
    use aiperf_core::clock::Clock;
    use aiperf_core::model::agent::cancel::CancelSource;
    use aiperf_core::model::agent::limits::AgentCounters;
    use aiperf_core::model::agent::limits::AgentTimeLedger;
    use aiperf_core::model::agent::spec::TrajectoryMode;
    use aiperf_core::model::agent::trajectory::AgentOutcome;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::StoppedEvent;
    use aiperf_core::model::agent::trajectory::TrajectoryEvent;
    use aiperf_core::model::agent::trajectory::TrajectoryRecord;
    use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
    use aiperf_workloads::agent::api::cancel::CancelLatch;
    use aiperf_workloads::agent::api::environment::{EnvLabel, EnvironmentReaper};
    use std::rc::Rc;
    use std::time::Duration;

    local(async {
        let task = task("submit-race");
        let state = FakeContainerState::new(FakeScript::default());
        let runtime: Rc<dyn DockerRuntime> = Rc::new(state.runtime());
        let clock: Rc<dyn Clock> = FixtureClock::new();
        let factory = EvalTaskFactory::new(state.task_mechanism("race", clock.clone()));
        let reaper = EnvironmentReaper::new(clock.clone(), 4, 60_000_000_000);
        let label = EnvLabel::new("submit-race").unwrap();
        let services = TrialServices {
            verifier_terminal: None,
            native_task_prompt: false,
            provider_environment_override: None,
            persistence_secrets: None,
            compose_image_payloads: None,
            image_runtime: Some(runtime),
            factory: &factory,
            execution: None,
            custody_directory: None,
            budgets: None,
            reaper: &reaper,
            clock: &clock,
            allowance_clock: &clock,
            label: &label,
            docker_ops: None,
            verifiers: None,
        };
        let plan = TrialPlan {
            verify: crate::model::wire::policy::VerifyMode::Fresh,
            agent_budget: Some(Duration::from_secs(600)),
            networks: TrialNetworks {
                agent: PhaseNetwork::NoNetwork,
                verifier: PhaseNetwork::NoNetwork,
            },
        };
        let dir = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &dir.path().canonicalize().unwrap(),
                TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .unwrap();
        let stop = AgentStopReason::Submitted;
        let counters = AgentCounters {
            model_calls: 3,
            ..Default::default()
        };
        sink.submit(TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: clock.now_ns(),
            event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop,
                ledger: AgentTimeLedger::default(),
                counters,
            })),
        })
        .await
        .unwrap();
        let trajectory = sink.close().await.unwrap();
        let sealed = std::fs::read(dir.path().join("trajectory.jsonl")).unwrap();
        let expected = AgentOutcome {
            stop,
            ledger: AgentTimeLedger::default(),
            counters,
            trajectory: Some(trajectory),
            submit_call: None,
            child_fault: None,
        };
        let cancellation = CancelLatch::new();
        #[cfg(unix)]
        let custody =
            Some(aiperf_core::fsio::artifact_file::open_directory_no_follow(dir.path()).unwrap());
        #[cfg(not(unix))]
        let custody: Option<std::fs::File> = None;
        let stage = run_agent_stage(
            &task,
            plan,
            &services,
            custody.as_ref(),
            Some(&cancellation),
            None,
            &mut (),
            async |_, _, _, _, _terminal, _runtime, _state| {
                crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                    cancellation.fire(CancelSource::Operator);
                    expected.clone()
                }))
            },
            // This cancelled fixture owns no provider archive or listener prefix.
            async |_, _| Ok(()),
            crate::runs::trial::StepVerificationSelection::Enabled,
        )
        .await;
        let AgentStage::Terminal(record) = stage else {
            panic!("operator cancellation froze a patch");
        };
        assert_eq!(record.agent.as_ref(), Some(&expected));
        assert!(matches!(record.verification, VerifyRecord::NotRun {}));
        assert!(record.patch.is_none());
        assert_eq!(
            std::fs::read(dir.path().join("trajectory.jsonl")).unwrap(),
            sealed
        );
        assert!(
            !state
                .log()
                .iter()
                .any(|entry| entry.starts_with("freeze:") || entry.starts_with("verify:"))
        );
        reaper.drain().await;
        assert_eq!(state.live_containers(), 0);
    })
    .await;
}
