// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Suite-local shared runtime wiring and backend-sensitive identity.

use super::*;
use crate::execution::task::image::{PreparedRegistryImage, TaskImage};
use crate::execution::task_runtime::{TaskMechanism, TaskMechanismSource};
use crate::model::wire::image::ImagePlatform;
use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
use crate::model::wire::image::RegistryImageIdentity;
use crate::model::wire::task::runtime::{TaskRole, TrialExecutionContext, TrialKeyExecution};
use sha2::{Digest as _, Sha256};
use std::{collections::VecDeque, rc::Rc, sync::Mutex, time::Duration};

struct FakeSource {
    state: Arc<FakeContainerState>,
    workers: Mutex<Vec<String>>,
    roots: Mutex<Vec<PathBuf>>,
    quarantine: Mutex<Vec<TrialExecutionContext>>,
    fail_initialization: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for FakeSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FakeSource")
    }
}

impl TaskMechanismSource for FakeSource {
    fn quarantined_executions(&self) -> Vec<TrialExecutionContext> {
        self.quarantine.lock().unwrap().clone()
    }

    fn initialize_run<'a>(
        &'a self,
        run_directory: &'a std::fs::File,
        run_root: &'a Path,
        _clock: &'a Rc<dyn aiperf_core::clock::Clock>,
    ) -> crate::execution::task_runtime::LocalBoxFuture<
        'a,
        Result<(), crate::model::wire::task::runtime::TaskRuntimeError>,
    > {
        Box::pin(async move {
            #[cfg(not(unix))]
            let _ = run_directory;
            #[cfg(unix)]
            assert!(
                aiperf_core::fsio::artifact_file::open_regular_file_at(run_directory, "plan.json")
                    .is_ok()
            );
            self.roots.lock().unwrap().push(run_root.to_path_buf());
            if self
                .fail_initialization
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                return Err(crate::model::wire::task::runtime::TaskRuntimeError::Identity);
            }
            Ok(())
        })
    }

    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, crate::model::wire::task::runtime::TaskRuntimeError> {
        assert!(
            !self.roots.lock().unwrap().is_empty(),
            "provider build preceded run initialization"
        );
        self.workers.lock().unwrap().push(worker_id.to_owned());
        Ok(self.state.task_mechanism(worker_id, clock.clone()))
    }
}

fn fake_source(state: Arc<FakeContainerState>) -> Arc<FakeSource> {
    Arc::new(FakeSource {
        state,
        workers: Mutex::new(Vec::new()),
        roots: Mutex::new(Vec::new()),
        quarantine: Mutex::new(Vec::new()),
        fail_initialization: std::sync::atomic::AtomicBool::new(false),
    })
}

/// Reports explicit fake-backend quarantine over actual observed execution facts.
/// This does not establish provider cleanup or construct a live runtime from data.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) fn reported_quarantine_source(
    state: Arc<FakeContainerState>,
    executions: Vec<TrialExecutionContext>,
) -> Arc<dyn TaskMechanismSource> {
    let source = fake_source(state);
    *source.quarantine.lock().unwrap() = executions;
    source
}

fn registry_image() -> PreparedRegistryImage {
    let config_json =
        r#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/testbed","User":"0"}}"#
            .to_owned();
    let config_digest = format!("sha256:{:x}", Sha256::digest(config_json.as_bytes()));
    let manifest_json = serde_json::json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType":"application/vnd.oci.image.config.v1+json", "digest":config_digest, "size":config_json.len()},
        "layers": []
    }).to_string();
    PreparedRegistryImage {
        identity: RegistryImageIdentity {
            schema: REGISTRY_IMAGE_SCHEMA.to_owned(),
            repository: "registry.example.test/eval/task".to_owned(),
            manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest_json.as_bytes())),
            config_digest,
            platform: ImagePlatform {
                os: "linux".to_owned(),
                architecture: "amd64".to_owned(),
                variant: None,
            },
        },
        entry_sha256: "e".repeat(64),
        uv_is_proven: true,
        manifest_json,
        config_json,
    }
}

fn kubernetes_config(mut config: EvalRunConfig) -> EvalRunConfig {
    let image = registry_image();
    let mut wire = serde_json::to_value(&config).unwrap();
    wire["sandbox"]["backend"] = serde_json::json!("kubernetes");
    wire["sandbox"]["verifier_egress"] = serde_json::json!("authored");
    wire["sandbox"]["kubernetes"] = serde_json::json!({
        "context":"test-context", "namespace":"eval-scheduler-test",
        "helper":{"image":image.identity,"binary_sha256":"f".repeat(64)},
        "prepared_images":"prepared-images.json"
    });
    config = serde_json::from_value(wire).unwrap();
    config.validate().unwrap();
    config
}

#[test]
fn v2_comparison_binds_backend_helper_and_resolved_task_budgets() {
    let mut configured = v2_config();
    configured.sandbox.as_mut().unwrap().verifier_egress = VerifierEgress::Authored;
    let fixture = Fixture::new(configured);
    let mut tasks = fixture.tasks();
    let task = tasks.get_mut("a").unwrap();
    task.image = TaskImage::Registry(registry_image());
    task.manifest.agent_network = PhaseNetwork::Public;
    task.manifest.verifier_network = PhaseNetwork::Public;
    let docker = fixture.plan(&tasks);
    let runtime = &docker.environment.as_ref().unwrap()["a"]
        .runtime
        .as_ref()
        .unwrap();
    assert_eq!(
        runtime.backend,
        crate::model::wire::task::runtime::TaskBackendClass::Docker
    );
    assert_eq!(
        runtime.helper_protocol_version,
        crate::model::wire::task::protocol::VERSION
    );
    assert_eq!(runtime.budgets.agent_provision_seconds, Some(600.0));
    assert_eq!(
        docker.schema,
        crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID
    );
    assert!(docker.is_scheduled_plan());
    let mut kube_config = kubernetes_config(fixture.config.clone());
    let kube = plan_document(kube_config.clone(), &[&tasks["a"]]).unwrap();
    assert_ne!(docker.comparability_key, kube.comparability_key);
    assert_ne!(docker.validated_timing_key(), kube.validated_timing_key());
    assert_eq!(
        kube.environment.as_ref().unwrap()["a"]
            .runtime
            .as_ref()
            .unwrap()
            .backend,
        crate::model::wire::task::runtime::TaskBackendClass::Kubernetes
    );
    tasks
        .get_mut("a")
        .unwrap()
        .advisory_environment
        .startup_timeout = Some(Duration::from_secs(900));
    let changed = plan_document(kube_config.clone(), &[&tasks["a"]]).unwrap();
    assert_ne!(kube.comparability_key, changed.comparability_key);
    kube_config.run.as_mut().unwrap().budgets = Some(
        serde_json::from_value(serde_json::json!({
            "policy":"ready_v2", "agent_provision_seconds":1200.0
        }))
        .unwrap(),
    );
    let overridden = plan_document(kube_config, &[&tasks["a"]]).unwrap();
    assert_ne!(changed.comparability_key, overridden.comparability_key);
    let mut changed_helper = docker.environment.clone().unwrap();
    changed_helper
        .get_mut("a")
        .unwrap()
        .runtime
        .as_mut()
        .unwrap()
        .helper_protocol_version += 1;
    let base = super::super::plan::comparability_key(
        &fixture.config,
        &docker.lock_sha256,
        &docker.selection_sha256,
        &docker.agent_definition_digest,
        docker.image_ledger_sha256.as_deref(),
        &docker.aiperf,
    )
    .unwrap();
    let helper_key =
        super::super::plan::bind_runtime_key(&fixture.config, base, Some(&changed_helper)).unwrap();
    assert_ne!(docker.comparability_key, helper_key);
    let old = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let old_plan = old.plan(&old.tasks());
    assert!(
        old_plan.environment.as_ref().unwrap()["a"]
            .runtime
            .is_none()
    );
    assert!(
        serde_json::to_value(&old_plan).unwrap()["environment"]["a"]
            .get("runtime")
            .is_none()
    );
    let old_key = super::super::plan::comparability_key_under(
        b"aiperf:eval-comparability-key-v6\0",
        &old_plan.config,
        &old_plan.lock_sha256,
        &old_plan.selection_sha256,
        &old_plan.agent_definition_digest,
        old_plan.image_ledger_sha256.as_deref(),
        &old_plan.aiperf,
    )
    .unwrap();
    assert_eq!(old_plan.comparability_key, old_key);
}

#[test]
fn kubernetes_checks_every_selected_tasks_effective_network_before_execution() {
    for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
        for (agent, verifier) in [
            (PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
            (PhaseNetwork::Public, PhaseNetwork::NoNetwork),
            (PhaseNetwork::NoNetwork, PhaseNetwork::Public),
        ] {
            let mut configured = config(&["a", "b"], &["p"], serde_json::json!({}));
            configured.schema = crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID.into();
            configured = kubernetes_config(configured);
            configured.sandbox.as_mut().unwrap().verify = verify;
            let fixture = Fixture::new(configured);
            let mut tasks = fixture.tasks();
            for task in tasks.values_mut() {
                task.image = TaskImage::Registry(registry_image());
                task.manifest.agent_network = PhaseNetwork::Public;
                task.manifest.verifier_network = PhaseNetwork::Public;
            }
            // A valid public member appears first; the complete selection must
            // still refuse before it can acquire a worker or make model calls.
            assert!(plan_document(fixture.config.clone(), &[&tasks["a"]]).is_ok());
            let bad = tasks.get_mut("b").unwrap();
            bad.manifest.agent_network = agent;
            bad.manifest.verifier_network = verifier;
            let error =
                plan_document(fixture.config.clone(), &[&tasks["a"], &tasks["b"]]).unwrap_err();
            assert!(matches!(error, EvalRunError::Plan(_)));
            assert!(!fixture.run_dir("run").exists());
        }
        for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
            let mut configured = kubernetes_config(v2_config());
            configured.sandbox.as_mut().unwrap().verify = verify;
            configured.sandbox.as_mut().unwrap().verifier_egress = egress;
            let fixture = Fixture::new(configured);
            let mut tasks = fixture.tasks();
            let task = tasks.get_mut("a").unwrap();
            task.image = TaskImage::Registry(registry_image());
            task.manifest.agent_network = PhaseNetwork::Public;
            task.manifest.verifier_network = PhaseNetwork::Public;
            assert!(plan_document(fixture.config.clone(), &[&tasks["a"]]).is_err());
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn refused_cleanup_holds_its_capacity_without_blocking_unrelated_safe_work() {
    for pending in [1, 2] {
        let fixture = Fixture::new(config(
            &["a", "b", "c", "d", "e"],
            &["p"],
            serde_json::json!({
                "concurrency": {"trials": 2, "verifiers": 2, "docker_ops": 2}
            }),
        ));
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = super::super::trial_keys(&plan).unwrap();
        let uncertain = order
            .iter()
            .take(pending)
            .map(|trial| trial.task_id.clone())
            .collect::<Vec<_>>();
        let state = FakeContainerState::new(FakeScript {
            faults: uncertain
                .iter()
                .map(|task| FakeFault {
                    task: task.clone(),
                    op: FakeOperation::DeleteRefused,
                    times: 1,
                })
                .collect(),
            ..Default::default()
        });
        let sessions = sessions(&[
            ("a", GOLD),
            ("b", GOLD),
            ("c", GOLD),
            ("d", GOLD),
            ("e", GOLD),
        ]);
        let run_dir = fixture.run_dir("cleanup-pending");
        let error = local(run_eval_run(
            &run_dir,
            plan,
            tasks,
            services(&state, &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .unwrap_err();
        assert!(
            matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup"))
        );
        assert_eq!(state.live_containers(), pending);
        let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
        assert!(
            !records
                .iter()
                .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
        );
        for name in &uncertain {
            assert!(!records.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { key, .. } if &key.repetition.task_id == name)));
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| *entry == &format!("create:{name}:none"))
                    .count(),
                1
            );
            assert!(
                !state
                    .log()
                    .iter()
                    .any(|entry| entry == &format!("verify:{name}"))
            );
        }
        let finished = records
            .iter()
            .filter(|row| matches!(row.event, EvalJournalEvent::TrialFinished { .. }))
            .count();
        assert_eq!(
            finished,
            if pending == 1 { 4 } else { 0 },
            "only remaining safe capacity may be reused"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn an_authoritative_grade_is_retained_when_later_cleanup_is_pending() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let run_dir = fixture.run_dir("graded-cleanup-pending");
    let error = local(run_eval_run(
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
    .unwrap_err();
    assert!(matches!(error, EvalRunError::Worker(_)));
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(records.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { classification: TrialClassification::Scored { .. }, reward: Some(reward), .. } if *reward == 1.0)));
    assert!(
        !records
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
    );
    assert_eq!(state.live_containers(), 1);
}

/// A scripted run-label sweep: records every call's label and returns the
/// next scripted outcome, so the suite's custody gate is exercised exactly.
/// The fake provider has no label-indexed resources; the scripted `Ok` stands
/// for the provider's authoritative "every labelled resource is gone"
/// confirmation, which is the only verdict the suite consumes.
fn scripted_sweeper(
    outcomes: Vec<Result<usize, &'static str>>,
) -> (super::super::Sweeper, Arc<Mutex<Vec<String>>>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = calls.clone();
    let scripted = Mutex::new(VecDeque::from(outcomes));
    let sweeper: super::super::Sweeper = Box::new(move |label| {
        recorded.lock().unwrap().push(label.as_str().to_owned());
        let outcome = scripted
            .lock()
            .unwrap()
            .pop_front()
            .expect("a scripted sweep outcome per call")
            .map_err(str::to_owned);
        Box::pin(async move { outcome })
    });
    (sweeper, calls)
}

/// The full-corpus shape: a scored trial whose environment
/// close exceeded its bound keeps its grade and its charged reservation; when
/// the queue has drained, the closing run-label sweep's confirmation closes
/// the run instead of failing it before finalization.
#[tokio::test(flavor = "current_thread")]
async fn scored_cleanup_pending_closes_after_a_confirmed_closing_sweep() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let (sweeper, calls) = scripted_sweeper(vec![Ok(1)]);
    let mut first = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    first.sweeper = Some(sweeper);
    let run_dir = fixture.run_dir("graded-cleanup-swept");
    let outcome = local(run_eval_run(&run_dir, plan, tasks, first))
        .await
        .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(outcome.counts.passed, 1);
    // The sweep ran exactly once — at close, over this run's label.
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert!(calls[0].starts_with("eval-"), "{calls:?}");
    }
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(records.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { classification: TrialClassification::Scored { .. }, reward: Some(reward), .. } if *reward == 1.0)));
    assert!(
        records
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { complete: true }))
    );
    // The exact cleanup evidence is preserved, not laundered by the sweep.
    let document: serde_json::Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json"))
            .unwrap(),
    )
    .unwrap();
    assert!(!document["teardown_errors"].as_array().unwrap().is_empty());
    assert_eq!(results(&run_dir)[0]["reward"], 1.0);
    // Idempotent resume: the closed run re-derives the identical outcome and
    // never sweeps again.
    let (sweeper, calls) = scripted_sweeper(vec![]);
    let mut again = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    again.sweeper = Some(sweeper);
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        again,
    ))
    .await
    .unwrap();
    assert_eq!(outcome.results_sha256, resumed.results_sha256);
    assert!(
        calls.lock().unwrap().is_empty(),
        "a closed run never sweeps"
    );
}

/// Custody is never cleared by a weak sweep: a failed closing sweep keeps the
/// run unclosed, and a resumed pass whose own sweeps fail still cannot close
/// over the journal's teardown evidence. Only a completed sweep releases the
/// custody and lets the run close; the scored trial is never rerun.
#[tokio::test(flavor = "current_thread")]
async fn cleanup_pending_outlives_failed_sweeps_until_a_successful_sweep() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let plan = fixture.plan(&fixture.tasks());
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let journal_has_closed = |run_dir: &Path| {
        crate::runs::journal::read_journal(&run_dir.join("journal.jsonl"))
            .unwrap()
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
    };
    let run_dir = fixture.run_dir("cleanup-pending-gated");
    // First pass: the closing sweep fails — the run fails honestly, unclosed.
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable")]);
    let mut first = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    first.sweeper = Some(sweeper);
    let error = local(run_eval_run(&run_dir, plan, fixture.tasks(), first))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(calls.lock().unwrap().len(), 1);
    assert!(!journal_has_closed(&run_dir));
    assert!(!run_dir.join("results.jsonl").exists());
    // Resume with a failing start-sweep and closing sweep: the journal's own
    // custody evidence keeps the pass from closing, and the scored trial is
    // never rerun.
    let (sweeper, calls) =
        scripted_sweeper(vec![Err("daemon unreachable"), Err("still unreachable")]);
    let mut second = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    second.sweeper = Some(sweeper);
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        second,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(!journal_has_closed(&run_dir));
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "agent:a")
            .count(),
        1,
        "a cleanup-only terminal trial is never rerun"
    );
    // Resume with a working sweep: the start-sweep confirms release and the
    // pass closes; a further resume is a no-op.
    let (sweeper, calls) = scripted_sweeper(vec![Ok(1), Ok(0)]);
    let mut third = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    third.sweeper = Some(sweeper);
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        third,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(journal_has_closed(&run_dir));
    assert_eq!(results(&run_dir)[0]["reward"], 1.0);
    let (sweeper, calls) = scripted_sweeper(vec![]);
    let mut fourth = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    fourth.sweeper = Some(sweeper);
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        fourth,
    ))
    .await
    .unwrap();
    assert_eq!(outcome.results_sha256, resumed.results_sha256);
    assert!(calls.lock().unwrap().is_empty());
}

/// A lost or corrupt verification record cannot erase the cleanup
/// obligation: the journaled record path is not the trial-directory
/// placeholder, so the resume's reconstruction fails closed and the pass
/// still cannot close until a sweep actually completes.
#[tokio::test(flavor = "current_thread")]
async fn a_missing_verification_record_cannot_erase_the_cleanup_obligation() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let plan = fixture.plan(&fixture.tasks());
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let run_dir = fixture.run_dir("cleanup-pending-corrupt-record");
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable")]);
    let mut first = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    first.sweeper = Some(sweeper);
    let error = local(run_eval_run(&run_dir, plan, fixture.tasks(), first))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(calls.lock().unwrap().len(), 1);
    // The journaled record's teardown evidence is destroyed after the fact.
    let record = run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json");
    std::fs::write(&record, b"not json").unwrap();
    // The corrupt record keeps the execution custody-pending: with both
    // sweeps failing, the resumed pass still cannot close.
    let (sweeper, calls) =
        scripted_sweeper(vec![Err("daemon unreachable"), Err("still unreachable")]);
    let mut second = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    second.sweeper = Some(sweeper);
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        second,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(
        !records
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
    );
    // A completed sweep is the only release: the next resume closes.
    let (sweeper, calls) = scripted_sweeper(vec![Ok(1), Ok(0)]);
    let mut third = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    third.sweeper = Some(sweeper);
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        third,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

/// A cleanup-pending execution with no journaled terminal is never closed as
/// if finished, even when the sweep confirms custody: the run fails honestly
/// and the resumed pass re-trials the repetition (its lineage continues at the
/// next trial index).
#[tokio::test(flavor = "current_thread")]
async fn unscored_cleanup_pending_is_never_closed_as_finished() {
    let fixture = Fixture::new(v2_config());
    let plan = fixture.plan(&fixture.tasks());
    let state = FakeContainerState::new(FakeScript {
        faults: vec![
            FakeFault {
                task: "a".into(),
                op: FakeOperation::AmbiguousCreate,
                times: 1,
            },
            FakeFault {
                task: "a".into(),
                op: FakeOperation::DeleteRefused,
                times: 1,
            },
        ],
        ..Default::default()
    });
    let (sweeper, calls) = scripted_sweeper(vec![Ok(1)]);
    let mut first = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    first.sweeper = Some(sweeper);
    let run_dir = fixture.run_dir("unscored-cleanup-pending");
    let error = local(run_eval_run(&run_dir, plan, fixture.tasks(), first))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("lack a settled terminal")),
        "{error}"
    );
    assert_eq!(calls.lock().unwrap().len(), 1, "the closing sweep ran");
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(!records.iter().any(|row| matches!(
        row.event,
        EvalJournalEvent::TrialFinished { .. } | EvalJournalEvent::Closed { .. }
    )));
    // The resumed pass re-trials the trial whole (its terminal was never
    // journaled and the failed open left no frozen patch to re-verify): the
    // first pass's trial died at provision, so exactly one agent run ever
    // happens — the re-trial's.
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Ok(0)]);
    let mut second = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    second.sweeper = Some(sweeper);
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        second,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "agent:a")
            .count(),
        1,
        "the failed open never reached the agent; the whole-rerun trial did"
    );
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(records.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialStarted { key, .. } if key.trial_index == 1)));
    assert!(
        records
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { complete: true }))
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

/// The control at regrade: a verify-only rerun REUSES the trial key, so
/// an earlier generation's terminal is never proof the current execution settled. Here
/// the regrade's verify-only execution fails unscored with cleanup pending
/// and the closing sweep succeeds: the pass must still refuse to close (the
/// trial is active in this generation and the journal validator would reject
/// Closed), and the continued regrade must finish the re-verification.
#[tokio::test(flavor = "current_thread")]
async fn regrade_verify_only_cleanup_pending_never_closes_on_the_stale_terminal() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let sessions = sessions(&[("a", GOLD)]);
    // Generation 0: a clean scored run that closes.
    let gen0_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0)]);
    let mut gen0_services = services(&gen0_state, &sessions, EvalRunHooks::default(), policy());
    gen0_services.sweeper = Some(sweeper);
    let run_dir = fixture.run_dir("regrade-stale-terminal");
    let first = local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        gen0_services,
    ))
    .await
    .expect("generation 0 closes");
    assert!(first.complete);
    assert_eq!(calls.lock().unwrap().len(), 1, "the closing sweep");
    // Regrade pass 1: the verify-only rerun's task open is ambiguous and its
    // environment delete is refused — unscored, cleanup pending, no new
    // terminal. A completed closing sweep confirms custody but cannot settle
    // the execution, so the generation must stay open.
    let pass1_state = FakeContainerState::new(FakeScript {
        faults: vec![
            FakeFault {
                task: "a".into(),
                op: FakeOperation::AmbiguousCreate,
                times: 1,
            },
            FakeFault {
                task: "a".into(),
                op: FakeOperation::DeleteRefused,
                times: 1,
            },
        ],
        ..Default::default()
    });
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Ok(0)]);
    let mut pass1 = services(&pass1_state, &sessions, EvalRunHooks::default(), policy());
    pass1.sweeper = Some(sweeper);
    let error = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        pass1,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("lack a settled terminal")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(
        !pass1_state
            .log()
            .iter()
            .any(|entry| entry.starts_with("verify:")),
        "the ambiguous open never reached verification"
    );
    let generation = crate::runs::journal::read_journal(&run_dir.join("journal.1.jsonl")).unwrap();
    assert!(matches!(
        generation.first().map(|record| &record.event),
        Some(EvalJournalEvent::Opened { generation: 1, .. })
    ));
    assert!(generation.iter().any(|row| matches!(
        &row.event,
        EvalJournalEvent::TrialStarted { key, verify_only: true } if key.trial_index == 0
    )));
    assert!(!generation.iter().any(|row| matches!(
        row.event,
        EvalJournalEvent::TrialFinished { .. } | EvalJournalEvent::Closed { .. }
    )));
    // The continued regrade re-runs the verify-only execution (same trial
    // key, next verify generation) and closes the generation.
    let pass2_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Ok(0)]);
    let mut pass2 = services(&pass2_state, &sessions, EvalRunHooks::default(), policy());
    pass2.sweeper = Some(sweeper);
    let outcome = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        pass2,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.generation, 1);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(
        pass2_state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "verify:a")
            .count(),
        1,
        "the continued regrade re-verified the frozen patch"
    );
    let generation = crate::runs::journal::read_journal(&run_dir.join("journal.1.jsonl")).unwrap();
    assert!(matches!(
        generation.last().map(|record| &record.event),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

/// The quarantine-skip control: a trial whose marked terminal joins the
/// custody quarantine is skipped by regrade work; a failed start-sweep
/// followed by a successful closing sweep must NOT close the generation over
/// the silently dropped re-verification. The next pass (working start-sweep)
/// re-verifies and closes.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_start_sweep_quarantines_a_marked_trial_out_of_its_regrade() {
    // Fresh verification: the frozen patch is replayable, so a regrade OWES
    // the trial a verify-only re-execution — the obligation the quarantine
    // must not silently drop.
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let sessions = sessions(&[("a", GOLD)]);
    // Generation 0: an authentic clean scored run (a refused delete under
    // Fresh would fence the verifier before scoring and could never produce
    // the scored terminal this test needs). The unknown-custody evidence is
    // then scoped to exactly one generation-0 fact: the finished execution's
    // verification record is gone, so the journal can no longer prove its
    // teardown clean.
    let gen0_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0)]);
    let mut gen0_services = services(&gen0_state, &sessions, EvalRunHooks::default(), policy());
    gen0_services.sweeper = Some(sweeper);
    let run_dir = fixture.run_dir("regrade-quarantined-marked");
    let first = local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        gen0_services,
    ))
    .await
    .expect("generation 0 closes");
    assert!(first.complete);
    assert_eq!(
        first.counts.scored, 1,
        "the generation-0 seed must be scored"
    );
    assert_eq!(calls.lock().unwrap().len(), 1, "the closing sweep");
    std::fs::remove_file(run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json"))
        .unwrap();
    // Regrade pass 1: the start-sweep fails, so the marked trial stays
    // quarantined and is never re-verified; the closing sweep's success
    // confirms custody but the generation must not close over the dropped
    // obligation.
    let pass1_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable"), Ok(0)]);
    let mut pass1 = services(&pass1_state, &sessions, EvalRunHooks::default(), policy());
    pass1.sweeper = Some(sweeper);
    let error = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        pass1,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("lack a settled terminal")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(
        !pass1_state
            .log()
            .iter()
            .any(|entry| entry.starts_with("verify:")),
        "the quarantined trial was never re-verified"
    );
    let generation = crate::runs::journal::read_journal(&run_dir.join("journal.1.jsonl")).unwrap();
    assert!(matches!(
        generation.first().map(|record| &record.event),
        Some(EvalJournalEvent::Opened { generation: 1, .. })
    ));
    assert!(!generation.iter().any(|row| matches!(
        row.event,
        EvalJournalEvent::TrialStarted { .. }
            | EvalJournalEvent::TrialFinished { .. }
            | EvalJournalEvent::Closed { .. }
    )));
    // Regrade pass 2: a working start-sweep releases the reconstructed
    // custody, the trial is re-verified, and the generation closes.
    let pass2_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Ok(0)]);
    let mut pass2 = services(&pass2_state, &sessions, EvalRunHooks::default(), policy());
    pass2.sweeper = Some(sweeper);
    let outcome = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        pass2,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(
        pass2_state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "verify:a")
            .count(),
        1
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

/// The paired control: an in-place final whose retained-input document is
/// unavailable owes no regrade execution (the documented skip). A failed
/// start-sweep followed by a successful closing sweep closes the empty
/// generation with custody confirmed and the recorded grade preserved.
#[tokio::test(flavor = "current_thread")]
async fn a_marked_terminal_with_no_regrade_obligation_closes_after_a_confirmed_sweep() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let sessions = sessions(&[("a", GOLD)]);
    // Generation 0: scored with a refused environment delete — marked
    // terminal, custody confirmed by the closing sweep, run closes.
    let gen0_state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let (sweeper, calls) = scripted_sweeper(vec![Ok(1)]);
    let mut gen0_services = services(&gen0_state, &sessions, EvalRunHooks::default(), policy());
    gen0_services.sweeper = Some(sweeper);
    let run_dir = fixture.run_dir("regrade-marked-no-obligation");
    let first = local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        gen0_services,
    ))
    .await
    .expect("generation 0 closes");
    assert!(first.complete);
    assert_eq!(calls.lock().unwrap().len(), 1, "the closing sweep");
    let results_before = first.results_sha256.clone();
    // The retained-inputs evidence is then removed: with the trial document
    // gone, neither replayable inputs nor an artifact seal can be established
    // from it; the frozen-patch fallback also requires Fresh. The regrade
    // therefore owes the trial NOTHING — the
    // documented skip. The marked teardown evidence still stands in the
    // journal's record.
    std::fs::remove_file(run_dir.join("trials/p/a/rep-0/trial-0/trial.json")).unwrap();
    // The regrade's start-sweep fails and its closing sweep succeeds: custody
    // is confirmed, and the trial owes no re-verification, so the generation
    // closes without running anything.
    let regrade_state = FakeContainerState::new(FakeScript::default());
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable"), Ok(0)]);
    let mut regrade_services =
        services(&regrade_state, &sessions, EvalRunHooks::default(), policy());
    regrade_services.sweeper = Some(sweeper);
    let outcome = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        regrade_services,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(outcome.results_sha256, results_before, "the grade stands");
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(
        !regrade_state
            .log()
            .iter()
            .any(|entry| entry.starts_with("verify:") || entry.starts_with("agent:")),
        "the final without retained inputs owes the regrade no execution"
    );
    let generation = crate::runs::journal::read_journal(&run_dir.join("journal.1.jsonl")).unwrap();
    assert!(matches!(
        generation.last().map(|record| &record.event),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    assert!(!generation.iter().any(|row| matches!(
        row.event,
        EvalJournalEvent::TrialStarted { .. } | EvalJournalEvent::TrialFinished { .. }
    )));
}

/// The terminal-before-retry control: a crash lands between the journaled
/// retryable terminal and its journaled retry decision; the trial's
/// verification record is then lost. A resume whose start-sweep fails keeps
/// the execution quarantined — its `initial_work` retry decision never runs
/// — and a successful closing sweep must NOT close over the owed retry with
/// budget remaining. The next resume (working sweep) decides and runs the
/// journaled retry and closes.
#[tokio::test(flavor = "current_thread")]
async fn an_undecided_retry_behind_unconfirmed_custody_never_closes() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let sessions = sessions(&[("a", GOLD)]);
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::Verifier,
            times: 1,
        }],
        ..Default::default()
    });
    let run_dir = fixture.run_dir("undecided-retry-custody");
    // Crash right after the trial's journaled terminal (Opened 0, Started
    // 1, Finished 2): the retry decision was never journaled.
    let hooks = EvalRunHooks {
        crash_after_record: Some(2),
        ..EvalRunHooks::default()
    };
    let crashed = local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        services(&state, &sessions, hooks, policy()),
    ))
    .await;
    assert!(
        matches!(crashed, Err(EvalRunError::InjectedCrash)),
        "{crashed:?}"
    );
    let journal = run_dir.join("journal.jsonl");
    let events = || crate::runs::journal::read_journal(&journal).unwrap();
    assert!(events().iter().any(|row| matches!(
        &row.event,
        EvalJournalEvent::TrialFinished {
            classification: TrialClassification::InfrastructureFailed { .. },
            ..
        }
    )));
    assert!(
        !events()
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::TrialRetry { .. })),
        "the crash landed before the retry decision"
    );
    // The finished execution's verification record is lost: its custody can
    // no longer be proven clean from the journal's own evidence.
    std::fs::remove_file(run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json"))
        .unwrap();
    // Resume 1: the start-sweep fails, so the marked execution stays
    // quarantined and its retry decision is never evaluated; the closing
    // sweep's success confirms custody, but the owed retry (budget remains)
    // keeps the run open.
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable"), Ok(0)]);
    let mut first = services(&state, &sessions, EvalRunHooks::default(), policy());
    first.sweeper = Some(sweeper);
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        first,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("lack a settled terminal")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(
        !events().iter().any(|row| matches!(
            row.event,
            EvalJournalEvent::TrialRetry { .. } | EvalJournalEvent::Closed { .. }
        )),
        "the quarantined trial's retry decision is deferred, not dropped"
    );
    // Resume 2: a completed start-sweep releases the reconstructed custody;
    // the retry decision runs (verify-only, the agent never reruns) and the
    // run closes.
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Ok(0)]);
    let mut second = services(&state, &sessions, EvalRunHooks::default(), policy());
    second.sweeper = Some(sweeper);
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        second,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert!(events().iter().any(|row| matches!(
        &row.event,
        EvalJournalEvent::TrialRetry {
            verify_only: true,
            ..
        }
    )));
    assert!(
        events()
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { complete: true }))
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "agent:a")
            .count(),
        1,
        "only the crashed pass ran the agent; the retry is verify-only"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

/// A crashed trial whose trial later settled must not hold the run open
/// once custody is confirmed: the crash leaves trial 0 an unmatched start,
/// the next resume re-runs the trial whole (no frozen patch to re-verify),
/// and THAT trial scores with a refused delete. A later resume whose
/// start-sweep fails quarantines both the marked terminal and the old
/// unmatched start; a successful closing sweep confirms custody and the run
/// must close — the trial's settlement comes from its latest finish, not
/// from the superseded start.
#[tokio::test(flavor = "current_thread")]
async fn a_superseded_unmatched_start_closes_once_custody_is_confirmed() {
    // InPlace verification: the grade lands before the environment close, so
    // the refused delete marks a genuinely SCORED terminal. Under the config
    // default (Fresh) the agent-environment close precedes verification and
    // the fresh-verify fence would leave the re-trial unscored.
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(configured);
    let sessions = sessions(&[("a", GOLD)]);
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".into(),
            op: FakeOperation::DeleteRefused,
            times: 1,
        }],
        ..Default::default()
    });
    let run_dir = fixture.run_dir("superseded-unmatched-start");
    let journal = run_dir.join("journal.jsonl");
    let events = || crate::runs::journal::read_journal(&journal).unwrap();
    // Crash after the trial's Started (seq 1), before dispatch: the trial
    // has an unmatched start and no replayable inputs.
    let hooks = EvalRunHooks {
        crash_after_record: Some(1),
        ..EvalRunHooks::default()
    };
    let crashed = local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        services(&state, &sessions, hooks, policy()),
    ))
    .await;
    assert!(
        matches!(crashed, Err(EvalRunError::InjectedCrash)),
        "{crashed:?}"
    );
    // Resume 1: the start-sweep confirms release, so the trial re-runs whole;
    // the re-trial scores and its delete is refused — a marked terminal.
    // The closing sweep fails, so the run stays unclosed.
    let (sweeper, calls) = scripted_sweeper(vec![Ok(0), Err("daemon unreachable")]);
    let mut first = services(&state, &sessions, EvalRunHooks::default(), policy());
    first.sweeper = Some(sweeper);
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        first,
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup")),
        "{error}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
    assert!(events().iter().any(|row| matches!(
        &row.event,
        EvalJournalEvent::TrialFinished {
            classification: TrialClassification::Scored { .. },
            ..
        }
    )));
    assert!(
        !events()
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
    );
    // Resume 2: the failed start-sweep keeps the marked terminal AND the old
    // unmatched start quarantined (the trial dispatches nothing); the
    // successful closing sweep confirms custody, and the run closes on the
    // trial's settled latest finish.
    let (sweeper, calls) = scripted_sweeper(vec![Err("daemon unreachable"), Ok(1)]);
    let mut second = services(&state, &sessions, EvalRunHooks::default(), policy());
    second.sweeper = Some(sweeper);
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        second,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 1);
    assert!(
        events()
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { complete: true }))
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|entry| entry.as_str() == "agent:a")
            .count(),
        1,
        "only the resumed re-trial ran the agent"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        2,
        "start-sweep and closing sweep"
    );
}

#[test]
fn runtime_disclosure_refuses_unknown_helper_and_invalid_budget_shapes() {
    let fixture = Fixture::new(v2_config());
    let plan = fixture.plan(&fixture.tasks());
    let valid = plan.environment.unwrap().remove("a").unwrap();
    assert!(valid.is_valid());
    for bad in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::MAX),
        Some(1e-15),
    ] {
        let mut disclosure = valid.clone();
        disclosure
            .runtime
            .as_mut()
            .unwrap()
            .budgets
            .agent_provision_seconds = bad;
        assert!(!disclosure.is_valid(), "invalid ready_v2 bound: {bad:?}");
    }
    let mut disclosure = valid.clone();
    disclosure.runtime.as_mut().unwrap().helper_protocol_version = 0;
    assert!(!disclosure.is_valid());
    let mut disclosure = valid.clone();
    disclosure.runtime.as_mut().unwrap().budgets.sources[0] =
        crate::model::wire::budget::BudgetSource::CurrentPolicy;
    assert!(!disclosure.is_valid());
    let mut disclosure = valid;
    disclosure.runtime.as_mut().unwrap().budgets.policy =
        crate::model::wire::budget::BudgetPolicy::CurrentV1;
    assert!(!disclosure.is_valid());
    let kube = kubernetes_config(fixture.config.clone());
    assert!(
        plan_document(kube, &[&fixture.tasks()["a"]]).is_err(),
        "Kubernetes must not inherit Docker-local builds"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn proven_clean_admission_failures_exclude_without_model_time_or_retry() {
    for (operation, expected) in [
        (FakeOperation::AdmissionCapacity, "admission_exhausted"),
        (FakeOperation::AdmissionRefused, "admission_refused"),
    ] {
        let mut configured = v2_config();
        configured.run.as_mut().unwrap().budgets = Some(serde_json::from_value(serde_json::json!({
            "policy":"ready_v2", "admission_wait_seconds":if operation == FakeOperation::AdmissionCapacity { 0.005 } else { 60.0 }
        })).unwrap());
        configured.validate().unwrap();
        let fixture = Fixture::new(configured);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let state = FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "a".into(),
                op: operation,
                times: u32::MAX,
            }],
            ..Default::default()
        });
        let run_dir = fixture.run_dir("clean-admission");
        let outcome = local(run_eval_run(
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
        .unwrap();
        assert_eq!(outcome.counts.excluded, 1);
        assert_eq!(outcome.counts.infrastructure_failed, 0);
        assert!(outcome.complete);
        let rows = results(&run_dir);
        assert_eq!(rows[0]["classification"]["reason"], expected);
        assert!(rows[0]["reward"].is_null());
        let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
        assert_eq!(
            records
                .iter()
                .filter(|row| matches!(row.event, EvalJournalEvent::TrialStarted { .. }))
                .count(),
            1
        );
        assert!(
            !records
                .iter()
                .any(|row| matches!(row.event, EvalJournalEvent::TrialRetry { .. }))
        );
        assert!(!state.log().iter().any(|entry| entry.starts_with("agent:")
            || entry.starts_with("freeze:")
            || entry.starts_with("verify:")));
        assert_eq!(state.live_containers(), 0);
        let document: serde_json::Value = serde_json::from_slice(
            &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            document["verification"]["admission"],
            if operation == FakeOperation::AdmissionCapacity {
                "exhausted"
            } else {
                "refused"
            }
        );
        assert_eq!(document["teardown_errors"], serde_json::json!([]));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn refused_open_cleanup_cannot_be_published_as_an_admission_exclusion() {
    let fixture = Fixture::new(v2_config());
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let state = FakeContainerState::new(FakeScript {
        faults: vec![
            FakeFault {
                task: "a".into(),
                op: FakeOperation::AmbiguousCreate,
                times: 1,
            },
            FakeFault {
                task: "a".into(),
                op: FakeOperation::DeleteRefused,
                times: 1,
            },
        ],
        ..Default::default()
    });
    let run_dir = fixture.run_dir("uncertain-open");
    let error = local(run_eval_run(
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
    .unwrap_err();
    assert!(
        matches!(&error, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup"))
    );
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert!(!records.iter().any(|row| matches!(
        row.event,
        EvalJournalEvent::TrialFinished { .. }
            | EvalJournalEvent::TrialRetry { .. }
            | EvalJournalEvent::Closed { .. }
    )));
    assert_eq!(state.live_containers(), 1);
    assert!(!state.log().iter().any(|entry| entry.starts_with("agent:")));
    let document: serde_json::Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-0/verify-0/verification.json"))
            .unwrap(),
    )
    .unwrap();
    assert!(document["verification"]["admission"].is_null());
    assert!(!document["teardown_errors"].as_array().unwrap().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn recovered_execution_custody_quarantines_only_its_journaled_trial() {
    recovered_custody_with_capacity(
        HostCapacity {
            cpu_millis: 2000,
            memory_bytes: 8 << 30,
            max_trial_slots: None,
        },
        4,
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recovered_execution_custody_retains_cpu_and_memory_capacity() {
    for host in [
        HostCapacity {
            cpu_millis: 1000,
            memory_bytes: 8 << 30,
            max_trial_slots: None,
        },
        HostCapacity {
            cpu_millis: 2000,
            memory_bytes: 4 << 30,
            max_trial_slots: None,
        },
    ] {
        recovered_custody_with_capacity(host, 0).await;
    }
}

/// Accepted product boundary: native eval playback capture is a host-only
/// scheduler opt-in (`EvalRunServices::capture_playback`) that no production
/// constructor selects and no CLI flag reaches (`aiperf eval --playback-output`
/// is rejected). The only public bundle producer is recorded graph replay
/// (`dataset.graph.playback_output`), so playback must not be advertised as an
/// eval product feature until a constructor or canonical config selects it.
#[test]
fn production_task_services_do_not_select_native_eval_playback() {
    let mut configured = config(
        &["a"],
        &["p"],
        serde_json::json!({"concurrency":{"trials":1}}),
    );
    configured.schema = crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID.into();
    let fixture = Fixture::new(configured);
    let source = fake_source(FakeContainerState::new(FakeScript::default()));
    let services = super::super::services::task_services(&fixture.config, source);
    assert!(
        !services.capture_playback,
        "no production constructor selects native playback capture"
    );
    assert!(services.node_records.is_none());
}

async fn recovered_custody_with_capacity(
    host: HostCapacity,
    expected_unaffected_admissions: usize,
) {
    let mut configured = config(
        &["a", "b", "c"],
        &["p"],
        serde_json::json!({
            "concurrency":{"trials":2,"verifiers":2,"docker_ops":2}
        }),
    );
    configured.schema = crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID.into();
    let fixture = Fixture::new(configured);
    let state = FakeContainerState::new(FakeScript::default());
    let image = registry_image();
    state.seed_resident_image(&image.identity.image_reference(), 0);
    let source = fake_source(state.clone());
    let make_tasks = || {
        let mut tasks = fixture.tasks();
        for task in tasks.values_mut() {
            task.image = TaskImage::Registry(image.clone());
        }
        tasks
    };
    let sessions = sessions(&[("a", GOLD), ("b", GOLD), ("c", GOLD)]);
    let make_services = || {
        let mut services = super::super::services::task_services(&fixture.config, source.clone());
        // One retained execution reserves 1000 millicores and 4 GiB. The
        // regression must not depend on the runner having spare host capacity.
        services.host = host;
        services.probes.clear();
        services.driver = DriverSelection::Injected(sessions.clone());
        services
    };
    let tasks = make_tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = super::super::trial_keys(&plan).unwrap();
    let run_dir = fixture.run_dir("recover-execution");
    let mut interrupted = make_services();
    interrupted.hooks.crash_after_record = Some(1);
    assert!(matches!(
        local(run_eval_run(&run_dir, plan, tasks, interrupted)).await,
        Err(EvalRunError::InjectedCrash)
    ));
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    let key = records
        .iter()
        .find_map(|row| match &row.event {
            EvalJournalEvent::TrialStarted { key, .. } => Some(key.clone()),
            _ => None,
        })
        .unwrap();
    let execution = key.execution_identity(0);
    let replay = super::super::replay_of(&records);
    let provider = ProviderSelection::Task(source.clone());
    for bad in [
        TrialExecutionContext {
            task: "unplanned".into(),
            ..execution.clone()
        },
        TrialExecutionContext {
            trial: execution.trial + 1,
            ..execution.clone()
        },
        TrialExecutionContext {
            repetition_index: u32::MAX,
            ..execution.clone()
        },
        TrialExecutionContext {
            generation: 1,
            ..execution.clone()
        },
    ] {
        *source.quarantine.lock().unwrap() = vec![bad];
        assert!(
            super::super::quarantined_execution_keys(
                &provider,
                &order,
                &replay,
                &[],
                &records,
                None,
                &BTreeMap::new()
            )
            .is_err()
        );
    }
    *source.quarantine.lock().unwrap() = vec![execution.clone()];
    let pending = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&pending, EvalRunError::Worker(reason) if reason.contains("pending exact resource cleanup"))
    );
    let admissions = state.execution_identities();
    assert_eq!(
        admissions.len(),
        expected_unaffected_admissions,
        "only unrelated trials fitting the remaining capacity may run agent and verifier"
    );
    assert!(
        admissions
            .iter()
            .all(|(identity, _)| !identity.same_repetition(&execution))
    );
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert_eq!(records.iter().filter(|row| matches!(&row.event, EvalJournalEvent::TrialStarted { key: started, .. } if started.repetition == key.repetition)).count(), 1);
    assert!(!records.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialRetry { key: retry, .. } if retry.repetition == key.repetition)));
    assert!(
        !records
            .iter()
            .any(|row| matches!(row.event, EvalJournalEvent::Closed { .. }))
    );
    // The fake initializer now establishes that this never-dispatched old task
    // has no remaining custody. Only then may resume replace its execution.
    source.quarantine.lock().unwrap().clear();
    let recovered = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap();
    assert_eq!(recovered.counts.scored, 3);
    let later = state.execution_identities();
    assert_eq!(
        later.len(),
        6,
        "exact cleanup lets every trial finish agent and verifier once"
    );
    assert!(
        later
            .iter()
            .any(|(identity, _)| identity.same_repetition(&execution)
                && identity.trial == execution.trial + 1)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn task_source_runs_and_regrades_through_shared_attempts_without_docker() {
    let fixture = Fixture::new(v2_config());
    let state = FakeContainerState::new(FakeScript::default());
    let image = registry_image();
    state.seed_resident_image(&image.identity.image_reference(), 0);
    let source = fake_source(state.clone());
    let make_tasks = || {
        let mut tasks = fixture.tasks();
        tasks.get_mut("a").unwrap().image = TaskImage::Registry(image.clone());
        tasks
    };
    let sessions = sessions(&[("a", GOLD)]);
    let make_services = || {
        let mut svc = super::super::services::task_services(&fixture.config, source.clone());
        assert!(svc.sweeper.is_none());
        assert_eq!(svc.probes.len(), 1, "endpoint only; no Docker probe");
        svc.probes.clear();
        svc.driver = DriverSelection::Injected(sessions.clone());
        svc
    };
    let tasks = make_tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("shared-task");
    let first = local(run_eval_run(&run_dir, plan, tasks, make_services()))
        .await
        .unwrap();
    assert_eq!(first.counts.scored, 1);
    let execution = TrialExecutionContext {
        profile: "p".into(),
        task: "a".into(),
        repetition_index: 0,
        trial: 0,
        generation: 0,
    };
    assert_eq!(
        state.execution_identities(),
        [
            (execution.clone(), TaskRole::Agent),
            (execution.clone(), TaskRole::Verifier)
        ]
    );
    assert_eq!(results(&run_dir)[0]["reward"], 1.0);
    let runtime = results(&run_dir)[0]["environment"]["runtime"].clone();
    assert_eq!(runtime["budgets"]["policy"], "ready_v2");
    assert_eq!(
        runtime["helper_protocol_version"],
        crate::model::wire::task::protocol::VERSION
    );
    let stored = read_plan(&run_dir).unwrap();
    assert!(stored.environment.as_ref().unwrap()["a"].runtime.is_some());
    assert_eq!(source.roots.lock().unwrap().len(), 1);
    source.quarantine.lock().unwrap().push(execution.clone());
    let pending = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(&pending, EvalRunError::Worker(reason) if reason.contains("pending exact cleanup"))
    );
    assert_eq!(
        state.execution_identities().len(),
        2,
        "closed resume must not duplicate a score"
    );
    source.quarantine.lock().unwrap().clear();
    source
        .fail_initialization
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap_err();
    assert!(
        matches!(error, EvalRunError::Worker(_)),
        "closed resume skipped custody recovery"
    );
    source
        .fail_initialization
        .store(false, std::sync::atomic::Ordering::Relaxed);
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap();
    assert_eq!(first.results_sha256, resumed.results_sha256);
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        make_tasks(),
        make_services(),
    ))
    .await
    .unwrap();
    assert_eq!(regraded.generation, 1);
    assert_eq!(source.roots.lock().unwrap().len(), 5);
    let mut regraded_execution = execution;
    regraded_execution.generation = 1;
    assert_eq!(
        state.execution_identities().last(),
        Some(&(regraded_execution, TaskRole::Verifier))
    );
    assert!(
        source
            .roots
            .lock()
            .unwrap()
            .iter()
            .all(|root| root == &run_dir)
    );
    assert_eq!(first.results_sha256, regraded.results_sha256);
    assert_eq!(results(&run_dir)[0]["environment"]["runtime"], runtime);
    assert!(
        source
            .workers
            .lock()
            .unwrap()
            .iter()
            .all(|worker| worker.starts_with('w'))
    );
    assert!(!source.workers.lock().unwrap().is_empty());
    assert!(
        !state
            .log()
            .iter()
            .any(|entry| entry.starts_with("build:") || entry.starts_with("inspect-image:"))
    );
    assert_eq!(state.live_containers(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn suite_attempt_decoder_preserves_duplicate_field_refusal() {
    let fixture = Fixture::new(v2_config());
    let state = FakeContainerState::new(FakeScript::default());
    let image = registry_image();
    state.seed_resident_image(&image.identity.image_reference(), 0);
    let source = fake_source(state.clone());
    let make_tasks = || {
        let mut tasks = fixture.tasks();
        tasks.get_mut("a").unwrap().image = TaskImage::Registry(image.clone());
        tasks
    };
    let sessions = sessions(&[("a", GOLD)]);
    let make_services = || {
        let mut svc = super::super::services::task_services(&fixture.config, source.clone());
        assert!(svc.sweeper.is_none());
        assert_eq!(svc.probes.len(), 1, "endpoint only; no Docker probe");
        svc.probes.clear();
        svc.driver = DriverSelection::Injected(sessions.clone());
        svc
    };
    let tasks = make_tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("shared-task");
    let first = local(run_eval_run(&run_dir, plan, tasks, make_services()))
        .await
        .unwrap();
    assert_eq!(first.counts.scored, 1);
    let records = crate::runs::journal::read_journal(&run_dir.join("journal.jsonl")).unwrap();
    let key = records
        .iter()
        .find_map(|record| match &record.event {
            crate::model::wire::journal::EvalJournalEvent::TrialStarted { key, .. } => {
                Some(key.clone())
            }
            _ => None,
        })
        .unwrap();
    let path = run_dir.join(key.directory().as_str()).join("trial.json");
    let baseline = std::fs::read_to_string(&path).unwrap();
    for duplicate in [
        baseline.replacen(
            "\"schema\":",
            &format!(
                "\"schema\":{},\"schema\":",
                serde_json::to_string(crate::model::core::TRIAL_SCHEMA).unwrap()
            ),
            1,
        ),
        // The injected value must itself be a valid `RepetitionKeyWire`, so the
        // decoder reaches the duplicate-field check rather than failing on the
        // type of the injected value. A literal integer here would be a type
        // error, which is a different refusal.
        baseline.replacen(
            "\"repetition\":",
            "\"repetition\":{\"endpoint_profile_id\":\"p\",\"task_id\":\"t\",\"repetition_index\":0},\"repetition\":",
            1,
        ),
    ] {
        assert_ne!(duplicate, baseline);
        for has_terminal in [false, true] {
            let bytes = if has_terminal {
                format!(
                    "{},\"external_terminal\":null}}",
                    duplicate.trim().strip_suffix('}').unwrap()
                )
                .into_bytes()
            } else {
                duplicate.as_bytes().to_vec()
            };
            std::fs::write(&path, &bytes).unwrap();
            let error = super::super::trial_worker::read_trial_document(path.parent().unwrap())
                .unwrap_err();
            match error {
                super::super::trial_worker::TrialWorkerError::UnsupportedTerminal(_) => {
                    assert!(has_terminal)
                }
                super::super::trial_worker::TrialWorkerError::Other(reason) => {
                    assert!(!has_terminal);
                    assert!(reason.contains("duplicate field"), "{reason}");
                }
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_suite_refuses_before_source_initialization_or_journal_mutation() {
    for interrupted in [false, true] {
        let fixture = Fixture::new(v2_config());
        let state = FakeContainerState::new(FakeScript::default());
        let image = registry_image();
        state.seed_resident_image(&image.identity.image_reference(), 0);
        let source = fake_source(state.clone());
        let make_tasks = || {
            let mut tasks = fixture.tasks();
            tasks.get_mut("a").unwrap().image = TaskImage::Registry(image.clone());
            tasks
        };
        let sessions = sessions(&[("a", GOLD)]);
        let make_services = |source: Arc<FakeSource>| {
            let mut svc = super::super::services::task_services(&fixture.config, source.clone());
            assert!(svc.sweeper.is_none());
            assert_eq!(svc.probes.len(), 1, "endpoint only; no Docker probe");
            svc.probes.clear();
            svc.driver = DriverSelection::Injected(sessions.clone());
            svc
        };
        let tasks = make_tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let planned_key = TrialKey {
            repetition: order[0].clone(),
            trial_index: 0,
        };
        let run_dir = fixture.run_dir("shared-task");
        let mut initial_services = make_services(source.clone());
        if interrupted {
            initial_services.hooks.crash_before_finished = Some(planned_key);
        }
        let first = local(run_eval_run(&run_dir, plan, tasks, initial_services)).await;
        match first {
            Ok(outcome) if !interrupted => assert_eq!(outcome.counts.scored, 1),
            Err(EvalRunError::InjectedCrash) if interrupted => {}
            result => panic!("unexpected initial suite result: {result:?}"),
        }
        let journal_path = run_dir.join("journal.jsonl");
        let journal_bytes = std::fs::read(&journal_path).unwrap();
        assert!(journal_bytes.ends_with(b"\n"));
        let result_bytes = std::fs::read(run_dir.join("results.jsonl")).ok();
        let records = crate::runs::journal::read_journal(&journal_path).unwrap();
        let key = records
            .iter()
            .find_map(|record| match &record.event {
                crate::model::wire::journal::EvalJournalEvent::TrialStarted { key, .. } => {
                    Some(key.clone())
                }
                _ => None,
            })
            .unwrap();
        let trial_dir = run_dir.join(key.directory().as_str());
        let trial_path = trial_dir.join("trial.json");
        let original: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&trial_path).unwrap()).unwrap();
        let roots = source.roots.lock().unwrap().clone();
        let workers = source.workers.lock().unwrap().clone();
        let executions = state.execution_identities();
        let sweeps = Rc::new(std::cell::Cell::new(0usize));
        for torn_tail in [false, true] {
            for terminal in [
                serde_json::Value::Null,
                serde_json::json!({"private-canary":"malformed"}),
            ] {
                let mut document = original.clone();
                document["external_terminal"] = terminal;
                std::fs::write(&trial_path, serde_json::to_vec(&document).unwrap()).unwrap();
                let mut expected_journal = journal_bytes.clone();
                if torn_tail {
                    expected_journal.extend_from_slice(b"{\"partial\"");
                }
                std::fs::write(&journal_path, &expected_journal).unwrap();
                for regrade in [false, true] {
                    let continuation_source = fake_source(state.clone());
                    let mut services = make_services(continuation_source.clone());
                    let sweeps = sweeps.clone();
                    let sweeper: super::super::Sweeper = Box::new(move |_| {
                        sweeps.set(sweeps.get() + 1);
                        Box::pin(async { Ok(0) })
                    });
                    services.sweeper = Some(sweeper);
                    let error = if regrade {
                        local(regrade_eval_run(
                            &RunDirLock::acquire(&run_dir).unwrap(),
                            make_tasks(),
                            services,
                        ))
                        .await
                        .unwrap_err()
                    } else {
                        local(resume_eval_run(
                            &RunDirLock::acquire(&run_dir).unwrap(),
                            make_tasks(),
                            services,
                        ))
                        .await
                        .unwrap_err()
                    };
                    assert!(
                        matches!(error, EvalRunError::UnsupportedTerminal(_)),
                        "{error}"
                    );
                    assert!(!error.to_string().contains("private-canary"));
                    assert!(continuation_source.roots.lock().unwrap().is_empty());
                    assert!(continuation_source.workers.lock().unwrap().is_empty());
                    assert_eq!(*source.roots.lock().unwrap(), roots);
                    assert_eq!(*source.workers.lock().unwrap(), workers);
                    assert_eq!(state.execution_identities(), executions);
                    assert_eq!(std::fs::read(&journal_path).unwrap(), expected_journal);
                    assert_eq!(
                        std::fs::read(run_dir.join("results.jsonl")).ok(),
                        result_bytes
                    );
                    assert!(!run_dir.join("journal.1.jsonl").exists());
                    assert!(!trial_dir.join("verify-1").exists());
                }
            }
        }
        if interrupted {
            std::fs::write(&trial_path, serde_json::to_vec(&original).unwrap()).unwrap();
            let mut torn = journal_bytes.clone();
            torn.extend_from_slice(b"{\"partial\"");
            std::fs::write(&journal_path, &torn).unwrap();
            let ordinary_source = fake_source(state.clone());
            let before = state.execution_identities().len();
            let resumed = local(resume_eval_run(
                &RunDirLock::acquire(&run_dir).unwrap(),
                make_tasks(),
                make_services(ordinary_source.clone()),
            ))
            .await
            .unwrap();
            assert!(resumed.complete);
            assert_eq!(resumed.counts.scored, 1);
            assert_eq!(ordinary_source.roots.lock().unwrap().len(), 1);
            assert!(!ordinary_source.workers.lock().unwrap().is_empty());
            assert!(crate::runs::journal::read_journal(&journal_path).is_ok());
            let resumed_executions = state.execution_identities();
            assert_eq!(resumed_executions[before..].len(), 1);
            assert!(
                resumed_executions[before..]
                    .iter()
                    .all(|(_, role)| *role == TaskRole::Verifier)
            );
        }
        assert_eq!(sweeps.get(), 0);
        assert_eq!(state.live_containers(), 0);
    }
}

/// One executed sweep as a source's sweeper saw it: the label it was asked to
/// sweep and the policy the source was opened with.
type SweepRecord = (String, crate::execution::task_runtime::OrphanSweepBounds);

/// A source that keeps independently sweepable label-scoped resources: it
/// records the policy each sweeper was opened with and every sweep that
/// actually executes, over the same fake mechanism the other source tests use.
#[derive(Debug)]
struct SweepingSource {
    inner: Arc<FakeSource>,
    requested: Mutex<Vec<crate::execution::task_runtime::OrphanSweepBounds>>,
    swept: Arc<Mutex<Vec<SweepRecord>>>,
}

impl SweepingSource {
    fn new(state: Arc<FakeContainerState>) -> Arc<Self> {
        Arc::new(Self {
            inner: fake_source(state),
            requested: Mutex::new(Vec::new()),
            swept: Arc::new(Mutex::new(Vec::new())),
        })
    }
}

struct RecordingSweeper {
    bounds: crate::execution::task_runtime::OrphanSweepBounds,
    swept: Arc<Mutex<Vec<SweepRecord>>>,
}

impl crate::execution::task_runtime::OrphanSweeper for RecordingSweeper {
    fn bounds(&self) -> crate::execution::task_runtime::OrphanSweepBounds {
        self.bounds
    }

    fn sweep<'a>(
        &'a self,
        label: &'a aiperf_workloads::agent::api::environment::EnvLabel,
    ) -> crate::execution::task_runtime::LocalBoxFuture<
        'a,
        Result<u64, crate::model::wire::task::runtime::TaskRuntimeError>,
    > {
        self.swept
            .lock()
            .unwrap()
            .push((label.as_str().to_owned(), self.bounds));
        Box::pin(async { Ok(0) })
    }
}

impl TaskMechanismSource for SweepingSource {
    fn quarantined_executions(&self) -> Vec<TrialExecutionContext> {
        self.inner.quarantined_executions()
    }

    fn initialize_run<'a>(
        &'a self,
        run_directory: &'a std::fs::File,
        run_root: &'a Path,
        clock: &'a Rc<dyn aiperf_core::clock::Clock>,
    ) -> crate::execution::task_runtime::LocalBoxFuture<
        'a,
        Result<(), crate::model::wire::task::runtime::TaskRuntimeError>,
    > {
        self.inner.initialize_run(run_directory, run_root, clock)
    }

    fn open_orphan_sweeper(
        &self,
        _clock: &Rc<dyn aiperf_core::clock::Clock>,
        bounds: crate::execution::task_runtime::OrphanSweepBounds,
    ) -> Option<Rc<dyn crate::execution::task_runtime::OrphanSweeper>> {
        self.requested.lock().unwrap().push(bounds);
        Some(Rc::new(RecordingSweeper {
            bounds,
            swept: self.swept.clone(),
        }))
    }

    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, crate::model::wire::task::runtime::TaskRuntimeError> {
        self.inner.build(worker_id, clock)
    }
}

/// The injected-source -> sweeper -> executed chain on resume.
///
/// The scripted-sweeper tests above overwrite `services.sweeper` by hand, so
/// they never exercise `source_sweeper`'s composition. Here the sweeper is
/// whatever `task_services` / `docker_services` compose from a source that
/// returns `Some` from `open_orphan_sweeper`: the resumed pass must run the
/// start-sweep and the closing sweep through it, over the run label, under
/// the coordinator bounds the source was asked for.
#[tokio::test(flavor = "current_thread")]
async fn a_source_sweeper_composed_by_the_services_runs_both_resume_sweeps() {
    type Compose = fn(
        &crate::runs::scheduler::run_config::EvalRunConfig,
        Arc<dyn TaskMechanismSource>,
    ) -> EvalRunServices;
    let compositions: [(&str, Compose, usize); 2] = [
        ("task_services", super::super::services::task_services, 1),
        // The Docker composition adds its daemon liveness probe to the
        // endpoint probe; building it contacts nothing.
        (
            "docker_services",
            super::super::services::docker_services,
            2,
        ),
    ];
    for (name, compose, expected_probes) in compositions {
        let fixture = Fixture::new(v2_config());
        let state = FakeContainerState::new(FakeScript::default());
        let image = registry_image();
        state.seed_resident_image(&image.identity.image_reference(), 0);
        let source = SweepingSource::new(state.clone());
        let make_tasks = || {
            let mut tasks = fixture.tasks();
            tasks.get_mut("a").unwrap().image = TaskImage::Registry(image.clone());
            tasks
        };
        let sessions = sessions(&[("a", GOLD)]);
        let make_services = || {
            let mut svc = compose(&fixture.config, source.clone());
            assert!(
                svc.sweeper.is_some(),
                "{name}: a source that returns a sweeper composes the run-level sweep"
            );
            assert_eq!(svc.probes.len(), expected_probes, "{name}");
            svc.probes.clear();
            svc.driver = DriverSelection::Injected(sessions.clone());
            svc.clock = crate::runs::scheduler::fixture_clock::FixtureClock::new();
            svc
        };
        let tasks = make_tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let planned_key = TrialKey {
            repetition: order[0].clone(),
            trial_index: 0,
        };
        let run_dir = fixture.run_dir("composed-sweeper");
        let mut interrupted = make_services();
        interrupted.hooks.crash_before_finished = Some(planned_key);
        let crashed = local(run_eval_run(&run_dir, plan, tasks, interrupted)).await;
        assert!(
            matches!(crashed, Err(EvalRunError::InjectedCrash)),
            "{name}: {crashed:?}"
        );

        let before = source.swept.lock().unwrap().len();
        let resumed = local(resume_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            make_tasks(),
            make_services(),
        ))
        .await
        .unwrap();
        assert!(resumed.complete, "{name}");
        assert_eq!(resumed.counts.scored, 1, "{name}");

        let swept = source.swept.lock().unwrap()[before..].to_vec();
        assert_eq!(
            swept.len(),
            2,
            "{name}: the resumed pass runs its start-sweep and its closing sweep: {swept:?}"
        );
        assert!(swept[0].0.starts_with("eval-"), "{name}: {swept:?}");
        assert_eq!(swept[0].0, swept[1].0, "{name}: one run label");
        for (_, bounds) in &swept {
            assert_eq!(bounds.listing, Duration::from_secs(120), "{name}");
            assert_eq!(bounds.removal, Duration::from_secs(60), "{name}");
        }
        // One sweeper was opened per composition, each with the coordinator policy.
        assert_eq!(
            *source.requested.lock().unwrap(),
            [
                crate::execution::task_runtime::OrphanSweepBounds::COORDINATOR,
                crate::execution::task_runtime::OrphanSweepBounds::COORDINATOR
            ],
            "{name}"
        );
    }
}

/// A source whose mechanism journals per-(generation, role) custody below the
/// trial root, like the host Docker CLI. Everything else is the fake source.
#[cfg(unix)]
#[derive(Debug)]
struct CustodySource {
    inner: Arc<FakeSource>,
    binds: bool,
}

#[cfg(unix)]
impl TaskMechanismSource for CustodySource {
    fn binds_trial_custody_directory(&self) -> bool {
        self.binds
    }

    fn quarantined_executions(&self) -> Vec<TrialExecutionContext> {
        self.inner.quarantined_executions()
    }

    fn initialize_run<'a>(
        &'a self,
        run_directory: &'a std::fs::File,
        run_root: &'a Path,
        clock: &'a Rc<dyn aiperf_core::clock::Clock>,
    ) -> crate::execution::task_runtime::LocalBoxFuture<
        'a,
        Result<(), crate::model::wire::task::runtime::TaskRuntimeError>,
    > {
        self.inner.initialize_run(run_directory, run_root, clock)
    }

    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, crate::model::wire::task::runtime::TaskRuntimeError> {
        self.inner.build(worker_id, clock)
    }
}

/// The suite binds the trial root for custody only when the source says it
/// journals custody there: with `binds_trial_custody_directory() == true` the
/// fresh verifier (which has no held custody directory of its own) journals
/// below the trial root at generation 0; with `false` the source keeps its own
/// authority and nothing is bound. The agent open binds the held trial
/// directory regardless of the source, so it cannot discriminate and is not
/// asserted.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn a_source_that_binds_trial_custody_has_its_verifier_journaled_below_the_trial_root() {
    for binds in [false, true] {
        let fixture = Fixture::new(v2_config());
        let state = FakeContainerState::new(FakeScript::default());
        let image = registry_image();
        state.seed_resident_image(&image.identity.image_reference(), 0);
        let source = Arc::new(CustodySource {
            inner: fake_source(state.clone()),
            binds,
        });
        let make_tasks = || {
            let mut tasks = fixture.tasks();
            tasks.get_mut("a").unwrap().image = TaskImage::Registry(image.clone());
            tasks
        };
        let sessions = sessions(&[("a", GOLD)]);
        let make_services = || {
            let mut svc = super::super::services::task_services(&fixture.config, source.clone());
            svc.probes.clear();
            svc.driver = DriverSelection::Injected(sessions.clone());
            svc.clock = crate::runs::scheduler::fixture_clock::FixtureClock::new();
            svc
        };
        let tasks = make_tasks();
        let plan = fixture.plan(&tasks);
        let (order, _) = trial_keys(&plan).unwrap();
        let key = TrialKey {
            repetition: order[0].clone(),
            trial_index: 0,
        };
        let run_dir = fixture.run_dir("custody-binding");
        let trial_dir = run_dir.join(key.directory().as_str());
        let first = local(run_eval_run(&run_dir, plan, tasks, make_services()))
            .await
            .unwrap();
        assert_eq!(first.counts.scored, 1, "binds={binds}");
        assert_eq!(
            trial_dir.join("custody/gen-0/verifier").is_dir(),
            binds,
            "binds={binds}: the full trial's verifier journal"
        );
    }
}
