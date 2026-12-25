// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real worker-pool and durable-journal admission proofs with scripted worker outcomes.

use crate::model::report::classification::{ExclusionReason, TrialClassification};
use crate::model::report::vocabulary::Authority;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::journal::JOURNAL_SCHEMA;
use crate::model::wire::retry::RetryCause;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_eval::runs::journal::EvalJournal;
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::journal::read_journal;
use aiperf_eval::runs::scheduler::EvalRunError;
use aiperf_eval::runs::scheduler::capacity::{ResourceLimits, TrialResources};
use aiperf_eval::runs::scheduler::driver::EvalRunHooks;
use aiperf_eval::runs::scheduler::driver::integration_support::{
    DriveObservation as DriveOutcome, ObservedJournalProbe as ObservedJournal,
    SingleStepDriveInputs, drive_for_probe,
};
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use aiperf_eval::runs::scheduler::worker::{
    EvalRunWorker, EvalRunWorkerFactory, TrialMode, TrialReport, TrialWork, WorkerEvents,
    WorkerPool,
};
use aiperf_workloads::agent::admission::{AdmissionBreaker, AdmissionPolicy};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex},
    time::Duration,
};

struct DirectOutcome {
    classification: TrialClassification,
    stop: Option<AgentStopReason>,
    /// Hold the agent stage (and the profile's model permit) until
    /// the shared gate fires.
    gated: bool,
    /// The report's retained-artifact verdict (the worker's claim
    /// that replayable inputs were persisted).
    retained_artifacts: bool,
    /// Keep this worker busy until another trial's durable terminal.
    finish_after: Option<RepetitionKey>,
    /// The report's cleanup-pending verdict (exact resource cleanup
    /// failed; the execution keeps its capacity reservation).
    cleanup_pending: bool,
}

struct DirectFactory {
    outcomes: Arc<Mutex<BTreeMap<String, VecDeque<DirectOutcome>>>>,
    gate: Arc<tokio::sync::Notify>,
    finished: Arc<BTreeMap<RepetitionKey, tokio::sync::Notify>>,
    journal: PathBuf,
}

struct DirectWorker {
    outcomes: Arc<Mutex<BTreeMap<String, VecDeque<DirectOutcome>>>>,
    gate: Arc<tokio::sync::Notify>,
    finished: Arc<BTreeMap<RepetitionKey, tokio::sync::Notify>>,
    journal: PathBuf,
}

impl EvalRunWorkerFactory for DirectFactory {
    fn build(&self, _: usize) -> Result<Box<dyn EvalRunWorker>, String> {
        Ok(Box::new(DirectWorker {
            outcomes: self.outcomes.clone(),
            gate: self.gate.clone(),
            finished: self.finished.clone(),
            journal: self.journal.clone(),
        }))
    }
}

#[async_trait::async_trait(?Send)]
impl EvalRunWorker for DirectWorker {
    async fn execute(&self, work: &TrialWork, events: &WorkerEvents) -> Option<TrialReport> {
        // Durability before dispatch: the trial's admission record
        // is in the synced journal by the time its worker runs
        // (dispatch follows the admission batch's one sync).
        loop {
            let visible = read_journal(&self.journal).ok().is_some_and(|records| {
                records.iter().any(|record| {
                    matches!(
                        &record.event,
                        EvalJournalEvent::TrialStarted { key, .. } if *key == work.key
                    )
                })
            });
            if visible {
                break;
            }
            tokio::task::yield_now().await;
        }
        let outcome = self
            .outcomes
            .lock()
            .unwrap()
            .get_mut(&work.key.repetition.task_id)
            .and_then(|outcomes| outcomes.pop_front())
            .expect("a scripted outcome per admitted trial");
        if outcome.gated {
            tokio::select! {
                biased;
                _ = events.cancelled_for_probe() => return None,
                () = self.gate.notified() => {}
            }
        }
        if let Some(trial) = outcome.finish_after {
            tokio::select! {
                biased;
                _ = events.cancelled_for_probe() => return None,
                () = self.finished[&trial].notified() => {}
            }
        }
        events.agent_stage_ended(&work.key, None).await;
        Some(TrialReport {
            key: work.key.clone(),
            classification: outcome.classification,
            reward: None,
            record: work.key.directory(),
            trajectory_sha256: None,
            has_frozen_patch: false,
            retained_artifacts: outcome.retained_artifacts,
            stop: outcome.stop,
            model_calls: 0,
            session_retire_errors: 0,
            cleanup_pending: outcome.cleanup_pending,
        })
    }

    async fn shutdown(&self) {}
}

/// Observes the durable journal: a notified record is always already
/// fsynced (later records of the same batch may sit behind it).
struct DriveObserver {
    journal: PathBuf,
    release_on_finish: Option<(TrialKey, Arc<tokio::sync::Notify>)>,
    finished: Arc<BTreeMap<RepetitionKey, tokio::sync::Notify>>,
}

impl EvalRunProgress for DriveObserver {
    fn replay(
        &self,
        _: &[RepetitionKey],
        _: usize,
        _: &[Vec<EvalJournalRecord>],
        _: &[EvalJournalRecord],
    ) {
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        let durable = read_journal(&self.journal).expect("complete journal");
        assert_eq!(
            durable.get(seq as usize).map(|record| &record.event),
            Some(&event),
            "notification precedes durability"
        );
        if let Some((key, gate)) = &self.release_on_finish
            && matches!(&event, EvalJournalEvent::TrialFinished { key: finished, .. } if finished == key)
        {
            gate.notify_one();
        }
        if let EvalJournalEvent::TrialFinished { key, .. } = &event {
            // One dependent worker per trial; notify_one retains the
            // permit if its waiter has not reached the fence yet.
            self.finished[&key.repetition].notify_one();
        }
    }
}

fn repetition(profile: &str, task: &str) -> RepetitionKey {
    RepetitionKey {
        endpoint_profile_id: profile.to_owned(),
        task_id: task.to_owned(),
        repetition_index: 0,
    }
}

fn full(trial: &RepetitionKey) -> TrialWork {
    TrialWork {
        key: TrialKey {
            repetition: trial.clone(),
            trial_index: 0,
        },
        mode: TrialMode::Full,
    }
}

fn scored(gated: bool) -> DirectOutcome {
    DirectOutcome {
        classification: TrialClassification::Scored {
            passed: true,
            authority: Authority::AiperfVerified,
        },
        stop: Some(AgentStopReason::Submitted),
        gated,
        retained_artifacts: false,
        finish_after: None,
        cleanup_pending: false,
    }
}

fn event_keys(records: &[EvalJournalRecord]) -> Vec<String> {
    records
        .iter()
        .map(|record| match &record.event {
            EvalJournalEvent::Opened { .. } => "opened".to_owned(),
            EvalJournalEvent::TrialStarted { key, .. } => {
                format!("start:{}#{}", key.repetition.task_id, key.trial_index)
            }
            EvalJournalEvent::TrialFinished { key, .. } => {
                format!("finish:{}#{}", key.repetition.task_id, key.trial_index)
            }
            EvalJournalEvent::AgentStageSealed { key, .. } => {
                format!("seal:{}#{}", key.repetition.task_id, key.trial_index)
            }
            EvalJournalEvent::StepAgentRecorded { step, .. } => {
                format!(
                    "step-agent:{}#{}:{}",
                    step.attempt.repetition.task_id, step.attempt.trial_index, step.ordinal
                )
            }
            EvalJournalEvent::StepSealed { seal } => {
                format!(
                    "step-seal:{}#{}:{}",
                    seal.step.attempt.repetition.task_id,
                    seal.step.attempt.trial_index,
                    seal.step.ordinal
                )
            }
            EvalJournalEvent::StepClosed { closure } => {
                format!(
                    "step-close:{}#{}:{}",
                    closure.step.attempt.repetition.task_id,
                    closure.step.attempt.trial_index,
                    closure.step.ordinal
                )
            }
            EvalJournalEvent::TrialRetry { key, .. } => {
                format!("retry:{}#{}", key.repetition.task_id, key.trial_index)
            }
            EvalJournalEvent::ProfileAborted {
                endpoint_profile_id,
                ..
            } => format!("abort:{endpoint_profile_id}"),
            EvalJournalEvent::Closed { .. } => "closed".to_owned(),
        })
        .collect()
}

/// Runs a scripted queue through the real scheduler, pool and
/// journal; returns the durable records and the journal's fsync
/// count. `release_on_finish` opens the gate (releasing every gated
/// agent stage) when that trial's terminal lands. These scripted
/// queues always drain with every reservation released.
#[allow(clippy::too_many_arguments)]
async fn run(
    workers: usize,
    order: Vec<RepetitionKey>,
    queue: Vec<TrialWork>,
    limits: ResourceLimits,
    resources: BTreeMap<String, TrialResources>,
    permits: BTreeMap<String, usize>,
    outcomes: BTreeMap<String, VecDeque<DirectOutcome>>,
    release_on_finish: Option<TrialKey>,
    max_attempts: u32,
) -> (Vec<EvalJournalRecord>, u64) {
    let (records, syncs, outcome) = run_generation(
        workers,
        order,
        queue,
        limits,
        resources,
        permits,
        outcomes,
        release_on_finish,
        max_attempts,
        &[],
        0,
    )
    .await;
    assert!(
        matches!(outcome, Ok(DriveOutcome::Finished)),
        "these scripted queues always drain fully released: {outcome:?}"
    );
    (records, syncs)
}

/// [`run`] as one journal `generation` of a multi-generation run:
/// the replay first absorbs `history` (the earlier generations), as a
/// regrade's pass does. Returns the drive's terminal disposition
/// unexamined so custody-drain cases can assert it.
#[allow(clippy::too_many_arguments)]
async fn run_generation(
    workers: usize,
    order: Vec<RepetitionKey>,
    queue: Vec<TrialWork>,
    limits: ResourceLimits,
    resources: BTreeMap<String, TrialResources>,
    permits: BTreeMap<String, usize>,
    outcomes: BTreeMap<String, VecDeque<DirectOutcome>>,
    release_on_finish: Option<TrialKey>,
    max_attempts: u32,
    history: &[Vec<EvalJournalRecord>],
    generation: u32,
) -> (
    Vec<EvalJournalRecord>,
    u64,
    Result<DriveOutcome, EvalRunError>,
) {
    let run_dir = tempfile::tempdir().expect("tempdir");
    let gate = Arc::new(tokio::sync::Notify::new());
    let finished: Arc<BTreeMap<_, _>> = Arc::new(
        order
            .iter()
            .cloned()
            .map(|trial| (trial, tokio::sync::Notify::new()))
            .collect(),
    );
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let journal_name = if generation == 0 {
        "journal.jsonl".to_owned()
    } else {
        format!("journal.{generation}.jsonl")
    };
    let journal = EvalJournal::create(
        &run_dir.path().join(journal_name),
        clock.clone(),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "p".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "test".to_owned(),
        },
    )
    .expect("journal");
    let journal_path = journal.path().to_owned();
    let observer = Arc::new(DriveObserver {
        journal: journal_path.clone(),
        release_on_finish: release_on_finish.map(|key| (key, gate.clone())),
        finished: finished.clone(),
    });
    let mut journal = ObservedJournal::new(journal, Some(observer));
    let breaker = AdmissionBreaker::new(
        clock,
        AdmissionPolicy {
            failure_threshold: 1000,
            ..AdmissionPolicy::default()
        },
        Vec::new(),
    )
    .expect("policy");
    let hooks = EvalRunHooks::default();
    let admission = SingleStepDriveInputs {
        run_dir: run_dir.path(),
        order: &order,
        max_attempts,
        limits,
        resources: &resources,
        profile_permits: permits,
        breaker: &breaker,
        hooks: &hooks,
    };
    let current = read_journal(journal.path()).expect("fresh journal");
    let factory = Arc::new(DirectFactory {
        outcomes: Arc::new(Mutex::new(outcomes)),
        gate,
        finished,
        journal: journal_path,
    });
    let mut pool = WorkerPool::spawn(workers, factory).expect("pool");
    let driven = tokio::time::timeout(
        Duration::from_secs(60),
        drive_for_probe(
            admission,
            history,
            &current,
            &mut journal,
            &mut pool,
            queue.into(),
        ),
    )
    .await
    .expect("drive terminated");
    pool.shutdown();
    let syncs = journal.sync_count();
    (
        read_journal(journal.path()).expect("journal"),
        syncs,
        driven,
    )
}

fn resources(entries: &[(&str, u64)]) -> BTreeMap<String, TrialResources> {
    entries
        .iter()
        .map(|(task, cpu_millis)| {
            (
                (*task).to_owned(),
                TrialResources {
                    cpu_millis: *cpu_millis,
                    memory_bytes: 1,
                },
            )
        })
        .collect()
}

fn outcome_map(entries: Vec<(&str, DirectOutcome)>) -> BTreeMap<String, VecDeque<DirectOutcome>> {
    entries
        .into_iter()
        .map(|(task, outcome)| (task.to_owned(), VecDeque::from([outcome])))
        .collect()
}

/// A permit-exhausted profile at the queue front must not
/// head-of-line block another profile's admissible trial: profile
/// `a`'s second trial rotates behind profile `b`'s trial until the
/// held permit returns.
#[tokio::test(flavor = "current_thread")]
async fn permit_exhaustion_rotates_to_another_profiles_work() {
    let a1 = repetition("a", "a1");
    let a2 = repetition("a", "a2");
    let b1 = repetition("b", "b1");
    let order = vec![a1.clone(), a2.clone(), b1.clone()];
    let queue = vec![full(&a1), full(&a2), full(&b1)];
    let outcomes = outcome_map(vec![
        ("a1", scored(true)),
        ("a2", scored(false)),
        ("b1", scored(false)),
    ]);
    let (records, syncs) = run(
        2,
        order,
        queue,
        ResourceLimits::new(2, 8_000, 1 << 40).expect("limits"),
        resources(&[("a1", 1), ("a2", 1), ("b1", 1)]),
        BTreeMap::from([("a".to_owned(), 1), ("b".to_owned(), 1)]),
        outcomes,
        Some(TrialKey {
            repetition: b1.clone(),
            trial_index: 0,
        }),
        1,
    )
    .await;
    let keys = event_keys(&records);
    let at = |wanted: &str| {
        keys.iter()
            .position(|key| key == wanted)
            .unwrap_or_else(|| panic!("{wanted} in {keys:?}"))
    };
    assert_eq!(keys.len(), 7, "{keys:?}");
    // `a2` waited for `a`'s permit (held by the gated `a1`) while
    // `b1` was admitted past it and finished first.
    assert!(at("start:b1#0") < at("finish:b1#0"));
    assert!(at("finish:b1#0") < at("start:a2#0"), "{keys:?}");
    // One sync covers the two-admission batch (7 records, 6 syncs).
    assert_eq!(syncs, 6, "one fsync per admission batch");
}

/// A drained queue whose last executions report cleanup pending is not
/// a failure: the loop returns the charged custody set for the caller's
/// run-scope reconciliation, with the scored terminal journaled first.
#[tokio::test(flavor = "current_thread")]
async fn a_drained_queue_with_cleanup_pending_returns_the_custody_set() {
    let a = repetition("p", "a");
    let order = vec![a.clone()];
    let queue = vec![full(&a)];
    let pending_scored = DirectOutcome {
        cleanup_pending: true,
        ..scored(false)
    };
    let (records, _, outcome) = run_generation(
        1,
        order,
        queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("a", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcome_map(vec![("a", pending_scored)]),
        None,
        1,
        &[],
        0,
    )
    .await;
    let key = TrialKey {
        repetition: a.clone(),
        trial_index: 0,
    };
    let Ok(DriveOutcome::CleanupPending(pending)) = outcome else {
        panic!("a drained queue with cleanup pending returns custody: {outcome:?}");
    };
    assert_eq!(pending, BTreeSet::from([key]));
    assert_eq!(
        event_keys(&records),
        vec!["opened", "start:a#0", "finish:a#0"],
        "the scored terminal is journaled before custody is reported"
    );
}

/// Work still queued behind a cleanup-pending reservation fails the
/// pass: no terminal is invented and no capacity is oversubscribed.
#[tokio::test(flavor = "current_thread")]
async fn queued_work_behind_cleanup_pending_still_fails_the_pass() {
    let a = repetition("p", "a");
    let b = repetition("p", "b");
    let order = vec![a.clone(), b.clone()];
    let queue = vec![full(&a), full(&b)];
    let pending_scored = DirectOutcome {
        cleanup_pending: true,
        ..scored(false)
    };
    let (records, _, outcome) = run_generation(
        1,
        order,
        queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("a", 1), ("b", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcome_map(vec![("a", pending_scored), ("b", scored(false))]),
        None,
        1,
        &[],
        0,
    )
    .await;
    let error = outcome.expect_err("the stranded queue fails the pass");
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(
        event_keys(&records),
        vec!["opened", "start:a#0", "finish:a#0"],
        "a's scored terminal stands; b is never admitted"
    );
}

/// A front trial whose reservation does not fit must not
/// head-of-line block a smaller trial behind it, even with no
/// cleanup pending.
#[tokio::test(flavor = "current_thread")]
async fn capacity_shortfall_rotates_to_a_smaller_admissible_trial() {
    let hold = repetition("p", "hold");
    let big = repetition("p", "big");
    let small = repetition("p", "small");
    let order = vec![hold.clone(), big.clone(), small.clone()];
    let queue = vec![full(&hold), full(&big), full(&small)];
    let outcomes = outcome_map(vec![
        ("hold", scored(true)),
        ("big", scored(false)),
        ("small", scored(false)),
    ]);
    let (records, _) = run(
        3,
        order,
        queue,
        ResourceLimits::new(3, 1_000, 1 << 40).expect("limits"),
        resources(&[("hold", 500), ("big", 600), ("small", 400)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcomes,
        Some(TrialKey {
            repetition: small.clone(),
            trial_index: 0,
        }),
        1,
    )
    .await;
    let keys = event_keys(&records);
    let at = |wanted: &str| {
        keys.iter()
            .position(|key| key == wanted)
            .unwrap_or_else(|| panic!("{wanted} in {keys:?}"))
    };
    assert_eq!(keys.len(), 7, "{keys:?}");
    // `big` (600 of 1000 free 500) rotated behind `small` (400), and
    // was admitted only after `hold` released its envelope.
    assert!(at("start:small#0") < at("finish:small#0"));
    assert!(at("finish:small#0") < at("finish:hold#0"), "{keys:?}");
    assert!(at("finish:hold#0") < at("start:big#0"), "{keys:?}");
}

/// A profile that already served re-arms its abort after a uniform
/// streak of auth-class terminals: the streak, not the earlier
/// success, decides; the remaining trial is never admitted.
#[tokio::test(flavor = "current_thread")]
async fn auth_streak_rearms_abort_for_a_profile_that_served() {
    let trials: Vec<RepetitionKey> = (1..=5).map(|n| repetition("p", &format!("t{n}"))).collect();
    let queue: Vec<TrialWork> = trials.iter().map(full).collect();
    let auth = |gated: bool| DirectOutcome {
        classification: TrialClassification::Excluded {
            reason: ExclusionReason::InvalidMeasurement,
        },
        stop: Some(AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth,
        }),
        gated,
        retained_artifacts: false,
        finish_after: None,
        cleanup_pending: false,
    };
    let outcomes = outcome_map(vec![
        ("t1", scored(false)),
        ("t2", auth(false)),
        ("t3", auth(false)),
        ("t4", auth(false)),
        ("t5", scored(false)),
    ]);
    let (records, _) = run(
        1,
        trials.clone(),
        queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("t1", 1), ("t2", 1), ("t3", 1), ("t4", 1), ("t5", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcomes,
        None,
        1,
    )
    .await;
    let keys = event_keys(&records);
    assert_eq!(
        keys,
        vec![
            "opened",
            "start:t1#0",
            "finish:t1#0",
            "start:t2#0",
            "finish:t2#0",
            "start:t3#0",
            "finish:t3#0",
            "start:t4#0",
            "finish:t4#0",
            "abort:p",
        ],
        "the abort lands after the third consecutive auth failure"
    );
    // The journal validator accepts the streak-rearmed abort.
    let mut state = aiperf_eval::runs::scheduler::progress::ProgressState::new(&trials);
    state
        .apply(&EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation: 0,
            plan_digest: "p".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "test".to_owned(),
        })
        .unwrap();
    for record in &records[1..] {
        state.apply(&record.event).unwrap();
    }
    let snapshot = state.snapshot();
    assert_eq!(snapshot.counts.scored, 1);
    assert_eq!(snapshot.counts.excluded, 3);
    assert_eq!(snapshot.counts.not_run, 1, "t5 was never admitted");
}

/// A terminal report whose retained-artifact verdict is true (the
/// worker persisted replayable inputs before its publication
/// failure) earns a verify-only retry; the agent never reruns.
#[tokio::test(flavor = "current_thread")]
async fn a_publication_failure_with_retained_inputs_retries_verify_only() {
    let alpha = repetition("p", "alpha");
    let order = vec![alpha.clone()];
    let queue = vec![full(&alpha)];
    let retained_failure = DirectOutcome {
        classification: TrialClassification::InfrastructureFailed {
            cause: InfrastructureCause::TrajectoryStorage,
            trials: 1,
        },
        stop: Some(AgentStopReason::Submitted),
        gated: false,
        retained_artifacts: true,
        finish_after: None,
        cleanup_pending: false,
    };
    let outcomes = BTreeMap::from([(
        "alpha".to_owned(),
        VecDeque::from([retained_failure, scored(false)]),
    )]);
    let (records, _) = run(
        1,
        order,
        queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("alpha", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcomes,
        None,
        2,
    )
    .await;
    let failed_key = TrialKey {
        repetition: alpha.clone(),
        trial_index: 0,
    };
    assert!(
        records.iter().any(|record| matches!(
            &record.event,
            EvalJournalEvent::TrialRetry {
                key,
                verify_only: true,
                cause: RetryCause::Infrastructure {
                    cause: InfrastructureCause::TrajectoryStorage
                },
            } if *key == failed_key
        )),
        "the retained-inputs failure journaled a verify-only retry: {records:?}"
    );
    let starts: Vec<(u32, bool)> = records
        .iter()
        .filter_map(|record| match &record.event {
            EvalJournalEvent::TrialStarted { key, verify_only } => {
                Some((key.trial_index, *verify_only))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        starts,
        [(0, false), (0, true)],
        "the same trial key reran verify-only: {records:?}"
    );
}

/// A journaled retry at the queue front keeps its front priority when
/// it is momentarily blocked: fresh work may pass it, but the retry is
/// held aside and returns to the front — never rotated to the back —
/// so it admits ahead of the fresh work still queued when its
/// blocker clears.
#[tokio::test(flavor = "current_thread")]
async fn a_blocked_retry_keeps_front_priority_over_rotated_fresh_work() {
    // Profile `p` has one model permit. `gate` parks holding it while
    // `loss` — a verify-only execution, which needs no permit — loses
    // its container twice in a row: the first loss earns the one
    // re-verification, the second consecutive one is systematic and
    // earns a whole rerun. That retry needs `p`'s parked permit, so it
    // waits blocked at the queue front while the fresh `f1`/`f2` pass
    // it. `f1`'s terminal releases the gate, and `f2` holds its worker
    // until `gate`'s durable terminal. This leaves `f3` queued when
    // `gate`'s permit returns, so retry priority — not the relative
    // speed of the worker threads — determines the next admission
    // (the blocked-retry contract in drive's admission pass).
    let gate = repetition("p", "gate");
    let loss = repetition("p", "loss");
    let f1 = repetition("q", "f1");
    let f2 = repetition("q", "f2");
    let f3 = repetition("q", "f3");
    let order = vec![
        gate.clone(),
        loss.clone(),
        f1.clone(),
        f2.clone(),
        f3.clone(),
    ];
    let queue = vec![
        full(&gate),
        TrialWork {
            key: TrialKey {
                repetition: loss.clone(),
                trial_index: 0,
            },
            mode: TrialMode::VerifyOnly {
                verify_generation: 1,
            },
        },
        full(&f1),
        full(&f2),
        full(&f3),
    ];
    let container_loss = || DirectOutcome {
        classification: TrialClassification::InfrastructureFailed {
            cause: InfrastructureCause::ContainerLost,
            trials: 1,
        },
        stop: Some(AgentStopReason::Submitted),
        gated: false,
        retained_artifacts: true,
        finish_after: None,
        cleanup_pending: false,
    };
    let outcomes = BTreeMap::from([
        ("gate".to_owned(), VecDeque::from([scored(true)])),
        (
            "loss".to_owned(),
            VecDeque::from([container_loss(), container_loss(), scored(false)]),
        ),
        ("f1".to_owned(), VecDeque::from([scored(false)])),
        (
            "f2".to_owned(),
            VecDeque::from([DirectOutcome {
                finish_after: Some(gate.clone()),
                ..scored(false)
            }]),
        ),
        ("f3".to_owned(), VecDeque::from([scored(false)])),
    ]);
    let (records, _) = run(
        2,
        order,
        queue,
        ResourceLimits::new(2, 100_000, 1 << 40).expect("limits"),
        resources(&[("gate", 1), ("loss", 1), ("f1", 1), ("f2", 1), ("f3", 1)]),
        BTreeMap::from([("p".to_owned(), 1), ("q".to_owned(), usize::MAX)]),
        outcomes,
        Some(TrialKey {
            repetition: f1.clone(),
            trial_index: 0,
        }),
        3,
    )
    .await;
    let keys = event_keys(&records);
    let at = |wanted: &str| {
        keys.iter()
            .position(|key| key == wanted)
            .unwrap_or_else(|| panic!("{wanted} in {keys:?}"))
    };
    let retries: Vec<bool> = records
        .iter()
        .filter_map(|record| match &record.event {
            EvalJournalEvent::TrialRetry {
                key, verify_only, ..
            } if *key
                == TrialKey {
                    repetition: loss.clone(),
                    trial_index: 0,
                } =>
            {
                Some(*verify_only)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        retries,
        [true, false],
        "one re-verification, then the systematic loss escalates to a whole rerun: {keys:?}"
    );
    assert_eq!(
        keys.iter().filter(|key| *key == "start:loss#0").count(),
        2,
        "the verify-only execution reran once: {keys:?}"
    );
    // The blocked whole rerun let the fresh work pass (`f1` and `f2`
    // admitted after the retry was journaled), then admitted ahead of
    // `f3`, the fresh trial still queued when the permit returned.
    assert!(at("start:f1#0") < at("start:f2#0"), "{keys:?}");
    assert!(at("start:f2#0") < at("finish:gate#0"), "{keys:?}");
    assert!(at("finish:gate#0") < at("start:loss#1"), "{keys:?}");
    assert!(at("start:loss#1") < at("start:f3#0"), "{keys:?}");
}

/// A regrade absorbs the earlier generation's profile abort: its
/// verify-only reruns carry the original auth stop, and the absorbed
/// abort keeps their terminals from journaling a second
/// `ProfileAborted` — the two generations stay valid for progress
/// validation, which refuses a repeat abort.
#[tokio::test(flavor = "current_thread")]
async fn regrade_after_abort_never_journals_a_second_profile_abort() {
    let trials: Vec<RepetitionKey> = (1..=4).map(|n| repetition("p", &format!("t{n}"))).collect();
    let queue: Vec<TrialWork> = trials.iter().map(full).collect();
    let auth = || DirectOutcome {
        classification: TrialClassification::Excluded {
            reason: ExclusionReason::InvalidMeasurement,
        },
        stop: Some(AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth,
        }),
        gated: false,
        retained_artifacts: false,
        finish_after: None,
        cleanup_pending: false,
    };
    // Generation 0: `t1` scores (the profile served), then a uniform
    // auth-class streak aborts the profile.
    let (generation0, _) = run(
        1,
        trials.clone(),
        queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("t1", 1), ("t2", 1), ("t3", 1), ("t4", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcome_map(vec![
            ("t1", scored(false)),
            ("t2", auth()),
            ("t3", auth()),
            ("t4", auth()),
        ]),
        None,
        1,
    )
    .await;
    assert_eq!(
        event_keys(&generation0).last().map(String::as_str),
        Some("abort:p"),
        "generation 0 ends with the streak-rearmed abort"
    );
    // Generation 1 (the regrade): the auth-failed trials rerun
    // Verify only; each terminal carries the original auth stop.
    let regrade_queue: Vec<TrialWork> = trials[1..]
        .iter()
        .map(|trial| TrialWork {
            key: TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            },
            mode: TrialMode::VerifyOnly {
                verify_generation: 1,
            },
        })
        .collect();
    let (generation1, _, regraded) = run_generation(
        1,
        trials.clone(),
        regrade_queue,
        ResourceLimits::new(1, 1_000, 1 << 40).expect("limits"),
        resources(&[("t1", 1), ("t2", 1), ("t3", 1), ("t4", 1)]),
        BTreeMap::from([("p".to_owned(), usize::MAX)]),
        outcome_map(vec![("t2", auth()), ("t3", auth()), ("t4", auth())]),
        None,
        1,
        std::slice::from_ref(&generation0),
        1,
    )
    .await;
    assert!(
        matches!(regraded, Ok(DriveOutcome::Finished)),
        "the regrade drains fully released: {regraded:?}"
    );
    assert!(
        generation1
            .iter()
            .all(|record| !matches!(record.event, EvalJournalEvent::ProfileAborted { .. })),
        "the regrade journaled a second abort: {}",
        event_keys(&generation1).join(", ")
    );
    // The whole journal passes progress validation: the absorbed
    // abort is the only one across both generations.
    let mut state = aiperf_eval::runs::scheduler::progress::ProgressState::new(&trials);
    for record in &generation0 {
        state.apply(&record.event).unwrap();
    }
    state
        .apply(&EvalJournalEvent::Closed { complete: false })
        .unwrap();
    for record in &generation1 {
        state.apply(&record.event).unwrap();
    }
    let snapshot = state.snapshot();
    assert_eq!(snapshot.counts.scored, 1);
    assert_eq!(snapshot.counts.excluded, 3);
}
