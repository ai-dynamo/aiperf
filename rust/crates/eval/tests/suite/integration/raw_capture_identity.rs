// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Healthy and faulted score identity: fake containers, real native client,
//! real records and trajectory.

use super::*;

use super::native_endpoint::score_endpoint;
#[tokio::test(flavor = "current_thread")]
async fn raw_reconciliation_publication_faults_are_score_invisible() {
    async fn one(
        capture: Option<bool>,
        fault: Option<(&'static str, bool)>,
        url: &str,
    ) -> (Vec<u8>, String, Vec<String>, Vec<String>, String) {
        let mut config = config(
            &["alpha", "beta"],
            &["a"],
            serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
        );
        config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url.to_owned()];
        config.capture = capture
            .map(|raw| crate::suite_integration::run_config::CaptureConfig { raw: Some(raw) });
        config.validate().expect("validates");
        // Seven full pipelines, each publishing only KiB-scale journal pages,
        // trial records and raw-capture rows; the fsync latency of the system
        // tempdir, not any work, is what this sweep pays for.
        let fixture = Fixture::new_scratch(config);
        let sessions = sessions(&[]);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let key_of = |task: &str| TrialKey {
            repetition: order
                .iter()
                .find(|trial| trial.task_id == task)
                .unwrap()
                .clone(),
            trial_index: 0,
        };
        let mut hooks = EvalRunHooks::default();
        if let Some((task, is_sync)) = fault {
            if is_sync {
                hooks.fail_raw_directory_sync = Some(key_of(task));
            } else {
                hooks.fail_raw_write = Some(key_of(task));
            }
        }
        let run_dir = fixture.run_dir("run");
        let mut svc = services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            hooks,
            policy(),
        );
        svc.driver = DriverSelection::Endpoint;
        let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
            .await
            .expect("suite runs");
        assert!(outcome.complete);
        let results = std::fs::read(run_dir.join("results.jsonl")).unwrap();
        let data =
            crate::runs::reporting::reader::read_run_dir(&run_dir).expect("derive path reads");
        let classifications: Vec<String> = journal_events(&run_dir)
            .iter()
            .filter_map(|event| match event {
                EvalJournalEvent::TrialFinished {
                    key,
                    classification,
                    ..
                } => Some(format!("{key:?} {classification:?}")),
                _ => None,
            })
            .collect();
        let labels: Vec<String> = ["alpha", "beta"]
            .iter()
            .map(|task| {
                let dir = run_dir.join(key_of(task).directory().as_str());
                let label = super::trial_worker::read_trial_document(&dir)
                    .unwrap()
                    .client_capture;
                if capture != Some(false) {
                    let label = label.as_ref().expect("capture");
                    let is_faulted = fault.is_some_and(|(failed_task, _)| failed_task == *task);
                    assert_eq!(
                        label.raw.status,
                        if is_faulted {
                            crate::capture::raw_capture::RawArtifactStatus::Partial
                        } else {
                            crate::capture::raw_capture::RawArtifactStatus::Complete
                        }
                    );
                    let is_write_failed =
                        fault.is_some_and(|(failed_task, sync)| failed_task == *task && !sync);
                    if !is_write_failed {
                        let path = dir.join("raw.jsonl");
                        let rows = std::fs::read_to_string(&path)
                            .unwrap()
                            .lines()
                            .map(|line| serde_json::from_str::<Value>(line).unwrap())
                            .collect::<Vec<_>>();
                        assert!(
                            !rows.is_empty(),
                            "default and explicit-on retain actual client exchanges"
                        );
                        assert!(rows.iter().all(|row| row["payload"].is_object()
                            && row["metadata"]["x_request_id"].is_string()));
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            assert_eq!(
                                std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
                                0o600
                            );
                        }
                    }
                    assert_eq!(
                        label.reconciliation.as_ref().unwrap().status,
                        if is_write_failed {
                            crate::capture::raw_capture::reconciliation::ReconciliationStatus::Mismatched
                        } else {
                            crate::capture::raw_capture::reconciliation::ReconciliationStatus::Matched
                        }
                    );
                } else {
                    assert!(label.is_none());
                }
                format!("{task}: {label:?}")
            })
            .collect();
        let comparability = format!(
            "{:?} {:?}",
            data.plan.comparability, data.plan.comparability_key
        );
        (
            results,
            format!("{:?} {:?}", data.profiles, data.journal_complete),
            classifications,
            labels,
            comparability,
        )
    }
    let (url, server) = score_endpoint(None).await;
    let baseline = one(None, None, &url).await;
    let rows: Vec<Value> = baseline
        .0
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows.iter().find(|row| row["task_id"] == "alpha").unwrap()["reward"],
        1.0
    );
    assert_eq!(
        rows.iter().find(|row| row["task_id"] == "beta").unwrap()["reward"],
        0.0
    );
    for (capture, fault) in [
        (Some(false), None),
        (Some(true), None),
        (Some(true), Some(("alpha", false))),
        (Some(true), Some(("alpha", true))),
        (Some(true), Some(("beta", false))),
        (Some(true), Some(("beta", true))),
    ] {
        let variant = one(capture, fault, &url).await;
        assert_eq!(
            variant.0, baseline.0,
            "results.jsonl bytes {capture:?} {fault:?}"
        );
        assert_eq!(
            variant.1, baseline.1,
            "derived report rows {capture:?} {fault:?}"
        );
        assert_eq!(
            variant.2, baseline.2,
            "journaled classifications {capture:?} {fault:?}"
        );
        assert_eq!(variant.4, baseline.4, "comparability {capture:?} {fault:?}");
    }
    server.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn agent_stage_seal_binds_each_attempts_trajectory_before_its_terminal() {
    let (url, server) = score_endpoint(None).await;
    let mut config = config(
        &["alpha", "beta"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    );
    config.endpoint_profiles.get_mut("a").unwrap().urls = vec![url];
    config.validate().expect("validates");
    let fixture = Fixture::new(config);
    let sessions = sessions(&[]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key_of = |task: &str| TrialKey {
        repetition: order
            .iter()
            .find(|trial| trial.task_id == task)
            .unwrap()
            .clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let mut svc = services(
        &FakeContainerState::new(FakeScript::default()),
        &sessions,
        EvalRunHooks::default(),
        policy(),
    );
    svc.driver = DriverSelection::Endpoint;
    let outcome = local(run_eval_run(&run_dir, plan, tasks, svc))
        .await
        .expect("suite runs");
    assert!(outcome.complete);
    let events = journal_events(&run_dir);
    for task in ["alpha", "beta"] {
        let key = key_of(task);
        let position_of = |predicate: &dyn Fn(&EvalJournalEvent) -> bool| {
            events
                .iter()
                .position(predicate)
                .unwrap_or_else(|| panic!("{task}: event missing"))
        };
        let started = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialStarted { key: started, .. } if started == &key),
        );
        let document =
            super::trial_worker::read_trial_document(&run_dir.join(key.directory().as_str()))
                .unwrap();
        let digest = document
            .agent
            .and_then(|agent| agent.trajectory)
            .expect("sealed trajectory")
            .sha256;
        let sealed = position_of(
            &|event| matches!(event, EvalJournalEvent::AgentStageSealed { key: sealed, trajectory_sha256 } if sealed == &key && *trajectory_sha256 == digest),
        );
        let finished = position_of(
            &|event| matches!(event, EvalJournalEvent::TrialFinished { key: finished, .. } if finished == &key),
        );
        assert!(
            started < sealed && sealed < finished,
            "{task}: seal lands between start and terminal ({started} < {sealed} < {finished})"
        );
    }
    server.abort();
}
