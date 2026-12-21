// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual worker admission-window expiration and verifier-only retry proof.

use super::scheduler::suite_services::{local, policy, sessions};
use super::scheduler::*;
use aiperf_eval::runs::trial::fake::{FakeFault, FakeOperation};
use std::time::Duration;

#[tokio::test(flavor = "current_thread")]
async fn throttled_fresh_verifier_preserves_grade_eligibility_and_retries_only_verify() {
    for exhaust_open in [false, true] {
        let mut configured = v2_config();
        configured.run.as_mut().unwrap().budgets = Some(
            serde_json::from_value(serde_json::json!({
                // Give setup a generous allowance so the verifier fault can
                // fire. The parked throttle below, not incidental setup work,
                // drives exhaustion of the exhausted arm's 1 s budget.
                "policy":"ready_v2", "admission_wait_seconds": if exhaust_open { 1.0 } else { 60.0 }
            }))
            .unwrap(),
        );
        configured.validate().unwrap();
        let fixture = Fixture::new(configured);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let state = FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "a".into(),
                op: FakeOperation::VerifierAdmissionThrottle,
                times: 1,
            }],
            ..Default::default()
        });
        let run_dir = fixture.run_dir("throttled-verifier");
        // The exhausted arm parks the verifier's throttled create inside its
        // admission window and releases it only after the admission budget
        // has certainly expired. A create still in flight at the open
        // deadline is cancelled and classified ambiguous (Uncertain), never
        // a throttle verdict the runtime did not receive; exact scripted
        // cleanup then reports the bounded transport cause. The transient
        // arm retries the same open within its 60 s budget after one bounded
        // backoff.
        let outcome = if exhaust_open {
            let gate = state.park_next_verifier_throttle();
            let run = run_eval_run(
                &run_dir,
                plan,
                tasks,
                services(
                    &state,
                    &sessions(&[("a", GOLD)]),
                    EvalRunHooks::default(),
                    policy(),
                ),
            );
            let driver = async move {
                let release = gate.wait_parked().await;
                tokio::time::sleep(Duration::from_millis(1_250)).await;
                release.release();
            };
            let (outcome, ()) = tokio::time::timeout(
                Duration::from_secs(120),
                local(async move { tokio::join!(run, driver) }),
            )
            .await
            .expect("the parked-throttle suite drive completes");
            outcome.unwrap()
        } else {
            local(run_eval_run(
                &run_dir,
                plan,
                tasks,
                services(
                    &state,
                    &sessions(&[("a", GOLD)]),
                    EvalRunHooks::default(),
                    policy(),
                ),
            ))
            .await
            .unwrap()
        };
        assert!(outcome.complete);
        assert_eq!(outcome.counts.passed, 1);
        assert_eq!(outcome.counts.excluded, 0);
        assert_eq!(outcome.counts.infrastructure_failed, 0);
        let rows = results(&run_dir);
        assert_eq!(rows[0]["classification"]["kind"], "scored");
        assert_eq!(rows[0]["reward"], 1.0);
        let events = journal_events(&run_dir);
        let retries: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                EvalJournalEvent::TrialRetry { verify_only, .. } => Some(*verify_only),
                _ => None,
            })
            .collect();
        assert_eq!(retries, if exhaust_open { vec![true] } else { vec![] });
        let starts: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                EvalJournalEvent::TrialStarted { key, verify_only } => {
                    Some((key.trial_index, *verify_only))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            starts,
            if exhaust_open {
                vec![(0, false), (0, true)]
            } else {
                vec![(0, false)]
            }
        );
        let log = state.log();
        for operation in ["agent:a", "freeze:a", "verify:a"] {
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.as_str() == operation)
                    .count(),
                1,
                "{log:?}"
            );
        }
        assert_eq!(state.live_containers(), 0);
        let trial = run_dir.join("trials/p/a/rep-0/trial-0");
        let patch = std::fs::read(trial.join("patch.diff")).unwrap();
        assert!(!patch.is_empty(), "frozen patch retained across throttle");
        let first: serde_json::Value = serde_json::from_slice(
            &std::fs::read(trial.join("verify-0/verification.json")).unwrap(),
        )
        .unwrap();
        assert!(first["verification"]["admission"].is_null());
        assert_eq!(first["teardown_errors"], serde_json::json!([]));
        if exhaust_open {
            assert_eq!(first["classification"]["kind"], "infrastructure_failed");
            assert_eq!(first["classification"]["cause"], "container_lost");
            assert_eq!(
                first["verification"]["reason"],
                "task helper transport failed or lacks status"
            );
            assert!(first["reward"].is_null());
            let rerun: serde_json::Value = serde_json::from_slice(
                &std::fs::read(trial.join("verify-1/verification.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(rerun["classification"]["kind"], "scored");
            assert_eq!(rerun["reward"], 1.0);
        } else {
            assert_eq!(first["classification"]["kind"], "scored");
            assert_eq!(first["reward"], 1.0);
        }
    }
}
