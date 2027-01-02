// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual worker-thread failure, live-admission and recovery composition proofs.

use super::scheduler::suite_services::{local, policy, sessions};
use super::scheduler::*;
use aiperf_eval::runs::scheduler::plan::repetition_order;
use aiperf_eval::runs::trial::fake::{FakeFault, FakeOperation};
use aiperf_workloads::agent::admission::AdmissionPolicy;

/// A panicking trial is contained at the worker boundary: it is an
/// infrastructure failure the trial retries, its worker keeps serving, and
/// the suite closes instead of waiting forever for the lost `Finished`.
#[tokio::test(flavor = "current_thread")]
async fn a_panicking_attempt_is_an_infrastructure_failure_not_a_hang() {
    let fixture = Fixture::new(config(
        &["alpha", "boom", "gamma", "delta"],
        &["a"],
        serde_json::json!({ "retry": { "max_trials": 2 }, "concurrency": { "trials": 2 } }),
    ));
    let state = FakeContainerState::new(FakeScript::default());
    let sessions = sessions(&[
        ("alpha", GOLD),
        ("boom", "panic"),
        ("gamma", GOLD),
        ("delta", GOLD),
    ]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(120),
        local(run_eval_run(
            &run_dir,
            fixture.plan(&tasks),
            tasks,
            services(&state, &sessions, EvalRunHooks::default(), policy()),
        )),
    )
    .await
    .expect("a worker panic must not hang the suite")
    .expect("a worker panic is not a suite failure");
    assert!(!outcome.complete);
    assert_eq!(outcome.counts.passed, 3);
    assert_eq!(outcome.counts.infrastructure_failed, 1);
    let rows = results(&run_dir);
    let boom = rows.iter().find(|row| row["task_id"] == "boom").unwrap();
    assert_eq!(
        boom["classification"],
        serde_json::json!({ "kind": "infrastructure_failed", "cause": "trajectory_storage", "trials": 2 })
    );
    let boom_starts = journal_events(&run_dir)
        .iter()
        .filter(|event| {
            matches!(event, EvalJournalEvent::TrialStarted { key, .. } if key.repetition.task_id == "boom")
        })
        .count();
    assert_eq!(boom_starts, 2, "the panicked trial is retried");
    assert!(matches!(
        journal_events(&run_dir).last(),
        Some(EvalJournalEvent::Closed { complete: false })
    ));
}

/// A breaker trip pauses admission while live trials finish, and
/// a passing probe resumes it.
#[tokio::test(flavor = "current_thread")]
async fn a_breaker_trip_pauses_admission_while_live_trials_finish() {
    // Find a seed that orders: slow, f1, f2, then g1, g2.
    let names = ["f1", "f2", "g1", "g2", "slow"];
    let owned: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    let seed = (0..100_000_u64)
        .find(|seed| {
            let order: Vec<String> = repetition_order(
                &owned
                    .iter()
                    .enumerate()
                    .map(|(ordinal, name)| (ordinal as u32, name.clone()))
                    .collect::<Vec<_>>(),
                &["a".to_owned()],
                1,
                *seed,
            )
            .unwrap()
            .into_iter()
            .map(|trial| trial.task_id)
            .collect();
            order[0] == "slow"
                && order[1..3].iter().all(|name| name.starts_with('f'))
                && order[3..].iter().all(|name| name.starts_with('g'))
        })
        .expect("a seed orders the scenario");
    let fixture = Fixture::new(config(
        &names,
        &["a"],
        serde_json::json!({ "seed": seed, "retry": { "max_trials": 1 }, "concurrency": { "trials": 2 } }),
    ));
    let state = FakeContainerState::new(FakeScript {
        faults: vec![
            FakeFault {
                task: "f1".to_owned(),
                op: FakeOperation::Create,
                times: 10,
            },
            FakeFault {
                task: "f2".to_owned(),
                op: FakeOperation::Create,
                times: 10,
            },
        ],
        blocked_tasks: vec!["slow".to_owned()],
        healthy: false,
        ..FakeScript::default()
    });
    let sessions = sessions(&[
        ("slow", GOLD),
        ("f1", GOLD),
        ("f2", GOLD),
        ("g1", GOLD),
        ("g2", GOLD),
    ]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let breaker = AdmissionPolicy {
        failure_threshold: 2,
        window_ns: 60_000_000_000,
        probe_interval_ns: 20_000_000,
    };
    let local_set = tokio::task::LocalSet::new();
    let run = local_set.spawn_local({
        let run_dir = run_dir.clone();
        let services = services(&state, &sessions, EvalRunHooks::default(), breaker);
        let plan = fixture.plan(&tasks);
        async move { run_eval_run(&run_dir, plan, tasks, services).await }
    });
    let started = |task: &str| {
        read_journal(&run_dir.join("journal.jsonl"))
            .map(|records| {
                records.iter().any(|record| {
                    matches!(&record.event, EvalJournalEvent::TrialStarted { key, .. } if key.repetition.task_id == task)
                })
            })
            .unwrap_or(false)
    };
    let finished = |task: &str| {
        read_journal(&run_dir.join("journal.jsonl"))
            .map(|records| {
                records.iter().any(|record| {
                    matches!(&record.event, EvalJournalEvent::TrialFinished { key, .. } if key.repetition.task_id == task)
                })
            })
            .unwrap_or(false)
    };
    local_set
        .run_until(async {
            // Two failures trip the breaker while `slow` is live.
            wait_until(|| finished("f1") && finished("f2")).await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(
                !started("g1") && !started("g2"),
                "a paused breaker admits nothing new"
            );
            // The live trial finishes while admission stays paused.
            state.release_blocked();
            wait_until(|| finished("slow")).await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(
                !started("g1") && !started("g2"),
                "failed probes keep admission paused"
            );
            // A passing probe resumes admission.
            state.set_healthy(true);
        })
        .await;
    let outcome = local_set
        .run_until(run)
        .await
        .expect("joined")
        .expect("suite runs");
    assert!(started("g1") && started("g2"));
    assert_eq!(outcome.counts.infrastructure_failed, 2);
    assert_eq!(outcome.counts.passed, 3);
}

/// Behind a liveness probe that passes while every provision fails (a healthy
/// `docker version`), the suite
/// records each task's honest failure in admission order and completes. The
/// one-canary-per-round composition and the doubling probe-interval pacing
/// are proven with the injected clock in aiperf-agent's admission tests and
/// the scheduler's canary_tests; this parallel-tier test pins the schedule
/// by scenario and witnesses the order and the outcome (real-clock elapsed
/// bounds belong to the serial timing tier).
#[tokio::test(flavor = "current_thread")]
async fn a_false_probe_recovery_records_each_failure_and_completes() {
    // f1 trips the breaker; g1..g4 keep failing behind the healthy probe.
    // Concurrency 1 and threshold 1 pin a fully serialized schedule, so the
    // journal order asserted below is exact.
    let names = ["f1", "g1", "g2", "g3", "g4"];
    let owned: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    let seed = (0..100_000_u64)
        .find(|seed| {
            repetition_order(
                &owned
                    .iter()
                    .enumerate()
                    .map(|(ordinal, name)| (ordinal as u32, name.clone()))
                    .collect::<Vec<_>>(),
                &["a".to_owned()],
                1,
                *seed,
            )
            .unwrap()
            .into_iter()
            .map(|trial| trial.task_id)
            .eq(names.iter().map(|name| (*name).to_owned()))
        })
        .expect("a seed orders the scenario");
    let fixture = Fixture::new(config(
        &names,
        &["a"],
        serde_json::json!({ "seed": seed, "retry": { "max_trials": 1 }, "concurrency": { "trials": 1 } }),
    ));
    // Every task's provision fails; the probe passes throughout — the false
    // operational recovery.
    let state = FakeContainerState::new(FakeScript {
        faults: names
            .iter()
            .map(|task| FakeFault {
                task: (*task).to_owned(),
                op: FakeOperation::Create,
                times: 10,
            })
            .collect(),
        healthy: true,
        ..FakeScript::default()
    });
    let sessions = sessions(&[
        ("f1", GOLD),
        ("g1", GOLD),
        ("g2", GOLD),
        ("g3", GOLD),
        ("g4", GOLD),
    ]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let breaker = AdmissionPolicy {
        failure_threshold: 1,
        window_ns: 60_000_000_000,
        probe_interval_ns: 20_000_000,
    };
    let services = services(&state, &sessions, EvalRunHooks::default(), breaker);
    let plan = fixture.plan(&tasks);
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(120),
        local(run_eval_run(&run_dir, plan, tasks, services)),
    )
    .await
    .expect("a stranded canary must not hang the suite")
    .expect("suite runs");
    assert_eq!(outcome.counts.infrastructure_failed, 5);
    assert_eq!(outcome.counts.passed, 0);
    // Every task's failure is recorded in admission order and the run
    // completes without stranding the queue.
    let records = read_journal(&run_dir.join("journal.jsonl")).expect("journal");
    let seq_of = |task: &str, started: bool| -> u64 {
        records
            .iter()
            .find_map(|record| match &record.event {
                EvalJournalEvent::TrialStarted { key, .. }
                    if started && key.repetition.task_id == task =>
                {
                    Some(record.seq)
                }
                EvalJournalEvent::TrialFinished { key, .. }
                    if !started && key.repetition.task_id == task =>
                {
                    Some(record.seq)
                }
                _ => None,
            })
            .expect("event")
    };
    for (before, after) in [("g1", "g2"), ("g2", "g3"), ("g3", "g4")] {
        assert!(
            seq_of(before, false) < seq_of(after, true),
            "{after} was admitted before {before} finished"
        );
    }
}

/// Claim: a task-specific build failure is recorded as its own
/// infrastructure failure and does not convict unrelated tasks — after it,
/// healthy tasks still run and score, and the suite completes. The canary
/// composition behind that schedule (the failure re-pausing admission, one
/// canary per probe round, recovery on a proven environment open) is proven
/// with the injected clock in aiperf-agent's admission tests and the
/// scheduler's canary_tests; this parallel-tier test pins the schedule by
/// scenario and witnesses the order and the outcome.
#[tokio::test(flavor = "current_thread")]
async fn a_task_specific_build_failure_does_not_convict_unrelated_tasks() {
    // slow holds one worker in its (blocked) agent phase while f1's
    // task-specific build failure trips the breaker (threshold 1), so no
    // g-task can be admitted before the trip; g1 then fails (task-specific),
    // and the healthy g2 and g3 recover and score. The exact admission order
    // is pinned so the order asserts below name consecutive admissions.
    let names = ["slow", "f1", "g1", "g2", "g3"];
    let owned: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    let seed = (0..100_000_u64)
        .find(|seed| {
            repetition_order(
                &owned
                    .iter()
                    .enumerate()
                    .map(|(ordinal, name)| (ordinal as u32, name.clone()))
                    .collect::<Vec<_>>(),
                &["a".to_owned()],
                1,
                *seed,
            )
            .unwrap()
            .into_iter()
            .map(|trial| trial.task_id)
            .eq(names.iter().map(|name| (*name).to_owned()))
        })
        .expect("a seed orders the scenario");
    let fixture = Fixture::new(config(
        &names,
        &["a"],
        serde_json::json!({ "seed": seed, "retry": { "max_trials": 1 }, "concurrency": { "trials": 2 } }),
    ));
    let state = FakeContainerState::new(FakeScript {
        faults: ["f1", "g1"]
            .iter()
            .map(|task| FakeFault {
                task: (*task).to_owned(),
                op: FakeOperation::Create,
                times: 10,
            })
            .collect(),
        blocked_tasks: vec!["slow".to_owned()],
        healthy: true,
        ..FakeScript::default()
    });
    let sessions = sessions(&[
        ("slow", GOLD),
        ("f1", GOLD),
        ("g1", GOLD),
        ("g2", GOLD),
        ("g3", GOLD),
    ]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let breaker = AdmissionPolicy {
        failure_threshold: 1,
        window_ns: 60_000_000_000,
        probe_interval_ns: 20_000_000,
    };
    let local_set = tokio::task::LocalSet::new();
    let run = local_set.spawn_local({
        let run_dir = run_dir.clone();
        let services = services(&state, &sessions, EvalRunHooks::default(), breaker);
        let plan = fixture.plan(&tasks);
        async move { run_eval_run(&run_dir, plan, tasks, services).await }
    });
    let journaled = |task: &str| -> bool {
        read_journal(&run_dir.join("journal.jsonl"))
            .map(|records| {
                records.iter().any(|record| {
                    matches!(&record.event, EvalJournalEvent::TrialStarted { key, .. } if key.repetition.task_id == task)
                })
            })
            .unwrap_or(false)
    };
    local_set
        .run_until(async {
            // g1 is admitted only after the trip's first probe round and
            // fails (task-specific). Once the recovering admission g2 is
            // journaled, release the blocked slow task so the suite can
            // finish. Holding the release past slow's one-second observation
            // window makes its `bash` call return `Running` every time, so the
            // scripted agent must poll it to completion: a submit with the
            // command still live would stop it and score slow 0.
            wait_until(|| journaled("g2")).await;
            tokio::time::sleep(std::time::Duration::from_millis(1_500)).await;
            state.release_blocked();
        })
        .await;
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(120),
        local_set.run_until(run),
    )
    .await
    .expect("a stranded canary must not hang the suite")
    .expect("joined")
    .expect("suite runs");
    assert_eq!(outcome.counts.infrastructure_failed, 2);
    assert_eq!(outcome.counts.passed, 3);
    // Witnesses (journal order; the schedule is pinned by the scenario):
    // f1's failure tripped the breaker before any g-task could be admitted
    // (slow holds the other worker through the trip), g1 failed next, and the
    // unrelated healthy g2 and g3 then scored — the task-specific failure
    // convicted neither them nor the run. (Canary composition and the doubled
    // probe interval between verification rounds are proven with the injected
    // clock in aiperf-agent's admission tests and the scheduler's
    // canary_tests; real-clock elapsed bounds belong to the serial timing
    // tier, not this parallel harness.)
    let seq_of = |task: &str, started: bool| -> u64 {
        read_journal(&run_dir.join("journal.jsonl"))
            .expect("journal")
            .iter()
            .find_map(|record| match &record.event {
                EvalJournalEvent::TrialStarted { key, .. }
                    if started && key.repetition.task_id == task =>
                {
                    Some(record.seq)
                }
                EvalJournalEvent::TrialFinished { key, .. }
                    if !started && key.repetition.task_id == task =>
                {
                    Some(record.seq)
                }
                _ => None,
            })
            .expect("event")
    };
    assert!(
        seq_of("f1", false) < seq_of("g1", true),
        "g1 was admitted as a canary only after the trip"
    );
    assert!(
        seq_of("g1", false) < seq_of("g2", true),
        "the failed canary re-paused admission before the healthy canary ran"
    );
}

async fn wait_until(mut condition: impl FnMut() -> bool) {
    for _ in 0..500 {
        if condition() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("condition not reached within 10 s");
}
