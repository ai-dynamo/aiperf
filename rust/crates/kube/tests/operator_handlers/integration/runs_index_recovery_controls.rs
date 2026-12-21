// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controls for runs-index recovery triggers.
//!
//! The index is a cache over durable result files. Terminal resume hooks must
//! invoke its per-epoch ingest primitives without replaying lifecycle effects,
//! inventing outcomes or accepting a superseded incarnation or epoch.
//!
//! Each control drives the real engine through the production registration
//! (`registration::register_all`) the way an operator restart does: the
//! terminal object is first seen in the initial listing (a resume cause), then
//! receives an ordinary watch event. It then inspects only the runs index, so
//! it is independent of which handler performs the recovery.

use std::rc::Rc;

use aiperf_core::kubernetes_contracts::vocabulary::{cr, finalizers};
use aiperf_kube::operator::engine::client::{KubeLeaseStore, KubeResourceApi};
use aiperf_kube::operator::engine::essence;
use aiperf_kube::operator::engine::events::EventSink;
use aiperf_kube::operator::engine::namespace_claim::NamespaceClaim;
use aiperf_kube::operator::engine::reconcile::{
    self, ReconcileSettings, ResourceMemory, process_resource_event,
};
use aiperf_kube::operator::engine::registry::{HandlerRegistry, ResourceSelector};
use aiperf_kube::operator::engine::runtime::Shutdown;
use aiperf_kube::operator::engine::timers::TimerHost;
use aiperf_kube::operator::engine::watch::{RawEvent, WatchEventType};
use aiperf_kube::operator::handlers::{HandlerContext, registration};
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

const NAMESPACE: &str = "bench";
const READY_MARKER: &str = ".aiperf_results_ready.json";
const SUMMARY: &str = "profile_export_aiperf.json";

/// Store `body`, then run a resume cycle and a following watch event.
async fn restart_over(
    fake: &FakeKube,
    ctx: &HandlerContext,
    selector: &ResourceSelector,
    plural: &str,
    name: &str,
    mut body: Value,
) {
    let claims = Rc::new(NamespaceClaim::new(
        String::new(),
        30,
        Rc::new(KubeLeaseStore::new(ctx.client().clone())),
        ctx.clock().clone(),
    ));
    claims.refresh_all().await;
    let mut registry = HandlerRegistry::new();
    registration::register_all(&mut registry, ctx, &claims);
    let settings = ReconcileSettings::default();

    // A diff-base that already matches the object makes its first sighting a
    // resume rather than a create (which would need the native validator).
    let extra_fields = registry.extra_fields(selector);
    let mut base = essence::build_essence(&body, &extra_fields, &settings.ignored_fields);
    essence::clear_progress_state(&mut base);
    let encoded = essence::encode_essence(&base);
    body["metadata"]["annotations"] = json!({});
    for key in essence::make_storage_keys(essence::LAST_HANDLED_KEY, &body) {
        body["metadata"]["annotations"][key] = Value::String(encoded.clone());
    }
    fake.insert(
        cr::GROUP,
        cr::VERSION,
        plural,
        NAMESPACE,
        name,
        body.clone(),
    );

    let api: Rc<dyn reconcile::ResourceApi> =
        Rc::new(KubeResourceApi::new(fake.client(), selector));
    let mut memory = ResourceMemory::new(Value::Null, true, ctx.clock().now_ns());
    let mut event = RawEvent {
        event_type: None,
        body,
    };
    for _ in 0..2 {
        process_resource_event(
            &registry,
            &settings,
            selector,
            true,
            &api,
            &EventSink::detached(),
            ctx.clock(),
            &mut memory,
            event,
            &TimerHost {
                status_subresource: true,
            },
            &Shutdown::default(),
        )
        .await
        .expect("a handler failure is not a framework error");
        harness::settle().await;
        event = RawEvent {
            event_type: Some(WatchEventType::Modified),
            body: fake
                .get(&(
                    cr::GROUP.to_owned(),
                    cr::VERSION.to_owned(),
                    plural.to_owned(),
                    NAMESPACE.to_owned(),
                    name.to_owned(),
                ))
                .expect("the object is stored"),
        };
    }
}

fn write_failed_run(root: &std::path::Path, job: &str, epoch: &str) {
    let run = root.join(NAMESPACE).join(job).join(epoch);
    std::fs::create_dir_all(&run).expect("create run directory");
    std::fs::write(
        run.join(READY_MARKER),
        json!({
            "ready": true,
            "terminal_phase": "Failed",
            "terminal_error": "synthetic failure",
        })
        .to_string(),
    )
    .expect("write ready marker");
    std::fs::write(
        run.join(SUMMARY),
        json!({"start_time": "2026-01-01T00:00:00"}).to_string(),
    )
    .expect("write summary");
    std::fs::write(root.join(NAMESPACE).join(job).join("latest.txt"), epoch)
        .expect("write latest pointer");
}

fn terminal_job(name: &str, epoch: i64, labels: Value) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": name,
            "namespace": NAMESPACE,
            "uid": format!("{name}-uid"),
            "generation": 1,
            "resourceVersion": "1",
            "finalizers": [finalizers::CR],
            "labels": labels,
        },
        "spec": {"benchmark": {}},
        "status": {"phase": "Failed", "runEpoch": epoch, "error": "synthetic failure"},
    })
}

/// A terminal job (and a terminal sweep child) whose index row was lost, with
/// its results still on disk, must be recovered when the operator restarts.
/// The recovered row keeps the marker's terminal verdict, not a fabricated
/// `Succeeded`.
#[tokio::test(flavor = "current_thread")]
async fn a_terminal_job_missing_from_the_index_is_lazily_backfilled_on_resume() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().expect("results root");
        let ctx = harness::context(fake.client(), root.path());
        write_failed_run(root.path(), "lost", "1777472100");
        write_failed_run(root.path(), "lost-child", "1777472101");
        assert!(
            ctx.index()
                .get_run(NAMESPACE, "lost", "1777472100")
                .expect("index read")
                .is_none(),
            "the fixture must start with the row missing"
        );
        let jobs = ResourceSelector::aiperf_jobs();
        restart_over(
            &fake,
            &ctx,
            &jobs,
            cr::JOB_PLURAL,
            "lost",
            terminal_job("lost", 1777472100, json!({})),
        )
        .await;
        restart_over(
            &fake,
            &ctx,
            &jobs,
            cr::JOB_PLURAL,
            "lost-child",
            terminal_job(
                "lost-child",
                1777472101,
                json!({
                    "aiperf.nvidia.com/sweep": "sw",
                    "aiperf.nvidia.com/variation-index": "0",
                }),
            ),
        )
        .await;
        for (job, epoch) in [("lost", "1777472100"), ("lost-child", "1777472101")] {
            let row = ctx
                .index()
                .get_run(NAMESPACE, job, epoch)
                .expect("index read")
                .unwrap_or_else(|| {
                    panic!(
                        "{job}: a terminal run with results on disk was not re-ingested after \
                         a restart, so a lost index stays empty"
                    )
                });
            assert_eq!(
                row.phase, "Failed",
                "{job}: the marker verdict must be kept"
            );
        }
    })
    .await;
}

/// The same for a terminal sweep whose harvested epoch directory still holds its
/// `aggregate.json`: the per-variation rows must be rebuilt from disk.
#[tokio::test(flavor = "current_thread")]
async fn a_terminal_sweep_missing_from_the_index_is_re_ingested_on_resume() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().expect("results root");
        let ctx = harness::context(fake.client(), root.path());
        let epoch_dir = root.path().join(NAMESPACE).join("sweeps/sw/1777472110");
        std::fs::create_dir_all(&epoch_dir).expect("create sweep epoch directory");
        std::fs::write(
            epoch_dir.join("aggregate.json"),
            json!({"per_combination_metrics": [
                {"variation_idx": 0, "variation_values": {"concurrency": 1}},
            ]})
            .to_string(),
        )
        .expect("write aggregate");
        let body = json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {
                "name": "sw",
                "namespace": NAMESPACE,
                "uid": "sw-uid",
                "generation": 1,
                "resourceVersion": "1",
                "finalizers": [finalizers::CR],
            },
            "spec": {"sweep": {"axes": []}, "benchmark": {}},
            "status": {"phase": "Succeeded", "runEpoch": 1777472110},
        });
        restart_over(
            &fake,
            &ctx,
            &ResourceSelector::aiperf_sweeps(),
            cr::SWEEP_PLURAL,
            "sw",
            body,
        )
        .await;
        let rows = ctx
            .index()
            .list_sweep_variations(NAMESPACE, "sw", "1777472110")
            .expect("index read");
        assert!(
            !rows.is_empty(),
            "a terminal sweep with its aggregate on disk was not re-ingested after a restart"
        );
    })
    .await;
}

const RECOVERY_EPOCH: &str = "1777472100";

fn recovery_body(is_sweep: bool) -> Value {
    let mut body = terminal_job("lost", 1777472100, json!({}));
    if is_sweep {
        body["kind"] = json!("AIPerfSweep");
        body["status"]["phase"] = json!("Succeeded");
    }
    body
}

fn write_recovery_files(root: &std::path::Path, is_sweep: bool) {
    write_failed_run(root, "lost", RECOVERY_EPOCH);
    if is_sweep {
        let dir = root
            .join(NAMESPACE)
            .join("sweeps/lost")
            .join(RECOVERY_EPOCH);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("aggregate.json"),
            json!({"per_combination_metrics": [
                {"variation_idx": 0}, {"variation_idx": 1},
            ]})
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("children.json"),
            json!({
                "sweep_run_epoch": RECOVERY_EPOCH,
                "children": [{
                    "variation_index": 0, "namespace": NAMESPACE, "name": "lost",
                    "variation_label": "failed-child", "variation_values": "{}",
                    "trial_index": null, "child_run_epoch": RECOVERY_EPOCH,
                }],
            })
            .to_string(),
        )
        .unwrap();
    }
}

async fn recover(
    ctx: &HandlerContext,
    body: Value,
    is_sweep: bool,
) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
    use aiperf_kube::operator::engine::handler::{HandlerKind, Reason};
    let (args, patch) = harness::args(
        HandlerKind::Cause(Reason::Resume),
        body,
        None,
        None,
        &EventSink::detached(),
        ctx.clock(),
        None,
    );
    let outcome = if is_sweep {
        aiperf_kube::operator::handlers::sweep::recover_terminal_results(ctx, args).await
    } else {
        aiperf_kube::operator::handlers::lifecycle::recover_terminal_results(ctx, args).await
    };
    assert!(
        patch.borrow().is_empty(),
        "cache recovery never patches the CR"
    );
    outcome
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_resume_recovery_refreshes_evidence_without_lifecycle_effects() {
    harness::run_local(async {
        for is_sweep in [false, true] {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let ctx = harness::context(fake.client(), root.path());
            write_recovery_files(root.path(), is_sweep);
            let body = recovery_body(is_sweep);
            let plural = if is_sweep {
                cr::SWEEP_PLURAL
            } else {
                cr::JOB_PLURAL
            };
            fake.insert(
                cr::GROUP,
                cr::VERSION,
                plural,
                NAMESPACE,
                "lost",
                body.clone(),
            );
            let marker = root
                .path()
                .join(NAMESPACE)
                .join("lost")
                .join(RECOVERY_EPOCH)
                .join(READY_MARKER);
            let original_marker = std::fs::read(&marker).unwrap();
            // Replay, then recover over an existing row: neither is a lifecycle
            // transition, and an unattested variation must never inherit success
            // from its parent sweep.
            for _ in 0..2 {
                recover(&ctx, body.clone(), is_sweep).await.unwrap();
                if is_sweep {
                    let rows = ctx
                        .index()
                        .list_sweep_variations(NAMESPACE, "lost", RECOVERY_EPOCH)
                        .unwrap();
                    assert_eq!(rows.len(), 2);
                    assert_eq!(rows[0].phase.as_deref(), Some("Failed"));
                    assert_eq!(rows[1].phase, None);
                } else {
                    let row = ctx
                        .index()
                        .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
                        .unwrap()
                        .unwrap();
                    assert_eq!(row.phase, "Failed");
                    assert_eq!(row.error.as_deref(), Some("synthetic failure"));
                }
                assert_eq!(std::fs::read(&marker).unwrap(), original_marker);
            }
            // A late cancellation marker must still refresh an existing row.
            let cancelled =
                json!({"ready": true, "was_cancelled": true, "terminal_phase": "Cancelled"})
                    .to_string();
            std::fs::write(&marker, &cancelled).unwrap();
            recover(&ctx, body, is_sweep).await.unwrap();
            if is_sweep {
                let rows = ctx
                    .index()
                    .list_sweep_variations(NAMESPACE, "lost", RECOVERY_EPOCH)
                    .unwrap();
                assert_eq!(rows[0].phase.as_deref(), Some("Cancelled"));
                assert_eq!(rows[1].phase, None);
            } else {
                let row = ctx
                    .index()
                    .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
                    .unwrap()
                    .unwrap();
                assert_eq!(row.phase, "Cancelled");
                assert!(row.error.is_none());
            }
            assert_eq!(std::fs::read_to_string(&marker).unwrap(), cancelled);
            assert!(
                fake.requests()
                    .iter()
                    .all(|request| request.method == "GET")
            );
            assert!(!ctx.cancellation().is_requested("bench/lost@lost-uid"));
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_resume_recovery_refuses_stale_active_deleting_and_unsafe_identities() {
    harness::run_local(async {
        for is_sweep in [false, true] {
            for case in [
                "uid",
                "epoch",
                "active",
                "deleting",
                "missing-live",
                "missing-uid",
                "missing-epoch",
                "unsafe-epoch",
                "unsafe-name",
                "job-id",
            ] {
                if is_sweep && case == "job-id" {
                    continue;
                }
                let fake = FakeKube::start().await;
                let root = tempfile::tempdir().unwrap();
                let ctx = harness::context(fake.client(), root.path());
                write_recovery_files(root.path(), is_sweep);
                let mut observed = recovery_body(is_sweep);
                let mut live = observed.clone();
                match case {
                    "uid" => live["metadata"]["uid"] = json!("replacement"),
                    "epoch" => live["status"]["runEpoch"] = json!(1777472101_i64),
                    "active" => live["status"]["phase"] = json!("Running"),
                    "deleting" => {
                        live["metadata"]["deletionTimestamp"] = json!("2026-01-01T00:00:00Z")
                    }
                    "missing-live" => {}
                    "missing-uid" => observed["metadata"]["uid"] = Value::Null,
                    "missing-epoch" => observed["status"]["runEpoch"] = Value::Null,
                    "unsafe-epoch" => observed["status"]["runEpoch"] = json!("../1777472100"),
                    "unsafe-name" => observed["metadata"]["name"] = json!("../lost"),
                    "job-id" => observed["status"]["jobId"] = json!("another-job"),
                    _ => unreachable!(),
                }
                let plural = if is_sweep {
                    cr::SWEEP_PLURAL
                } else {
                    cr::JOB_PLURAL
                };
                if case != "missing-live" {
                    fake.insert(cr::GROUP, cr::VERSION, plural, NAMESPACE, "lost", live);
                }
                recover(&ctx, observed, is_sweep).await.unwrap();
                assert!(
                    ctx.index()
                        .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
                        .unwrap()
                        .is_none(),
                    "{case}"
                );
                assert!(
                    ctx.index()
                        .list_sweep_variations(NAMESPACE, "lost", RECOVERY_EPOCH)
                        .unwrap()
                        .is_empty(),
                    "{case}"
                );
                assert!(
                    fake.requests()
                        .iter()
                        .all(|request| request.method == "GET")
                );
            }
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_resume_recovery_never_synthesizes_missing_artifacts_and_retries_identity_reads() {
    harness::run_local(async {
        for is_sweep in [false, true] {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let ctx = harness::context(fake.client(), root.path());
            let body = recovery_body(is_sweep);
            let plural = if is_sweep { cr::SWEEP_PLURAL } else { cr::JOB_PLURAL };
            fake.insert(cr::GROUP, cr::VERSION, plural, NAMESPACE, "lost", body.clone());
            recover(&ctx, body.clone(), is_sweep).await.unwrap();
            assert!(ctx.index().get_run(NAMESPACE, "lost", RECOVERY_EPOCH).unwrap().is_none());
            assert!(ctx.index().list_sweep_variations(NAMESPACE, "lost", RECOVERY_EPOCH).unwrap().is_empty());
            fake.reply(Some("GET"), Some(&format!("/apis/{}/{}/namespaces/{NAMESPACE}/{plural}/lost", cr::GROUP, cr::VERSION)), 500,
                json!({"apiVersion": "v1", "kind": "Status", "code": 500, "reason": "InternalError"}));
            let error = recover(&ctx, body, is_sweep).await.unwrap_err();
            assert!(matches!(error, aiperf_kube::operator::engine::error::HandlerError::Temporary { .. }));
        }
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_initial_update_recovers_marker_cause_before_phase_mirroring() {
    check_terminal_initial_update(RecoveryInterruption::None).await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_initial_update_recovers_marker_cause_after_identity_read_retry() {
    check_terminal_initial_update(RecoveryInterruption::IdentityRead).await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_initial_update_recovers_marker_cause_after_late_artifacts() {
    check_terminal_initial_update(RecoveryInterruption::LateArtifacts).await;
}

enum RecoveryInterruption {
    None,
    IdentityRead,
    LateArtifacts,
}

/// Drive the real initial-UPDATE scheduler, including the phase-only stub
/// created when a fresh phase mirror overtakes a delayed/missed recovery.
async fn check_terminal_initial_update(interruption: RecoveryInterruption) {
    use aiperf_core::clock::SimClock;
    use aiperf_kube::operator::engine::clock::EngineClock;
    use std::sync::Arc;

    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().unwrap();
        let original = harness::context(fake.client(), root.path());
        let sim = Rc::new(SimClock::new());
        let ctx = HandlerContext::new(
            original.client().clone(),
            EngineClock::simulated(sim.clone(), 1_777_472_100_000_000_000).unwrap(),
            Arc::new(original.config().clone()),
            Arc::new(original.manifest().clone()),
            root.path().to_path_buf(),
            original.index_handle(),
            original.cancellation_handle(),
            None,
        );
        if !matches!(interruption, RecoveryInterruption::LateArtifacts) {
            write_failed_run(root.path(), "lost", RECOVERY_EPOCH);
        }
        let selector = ResourceSelector::aiperf_jobs();
        let claims = Rc::new(NamespaceClaim::new(
            String::new(),
            30,
            Rc::new(KubeLeaseStore::new(ctx.client().clone())),
            ctx.clock().clone(),
        ));
        claims.refresh_all().await;
        let mut registry = HandlerRegistry::new();
        registration::register_all(&mut registry, &ctx, &claims);
        let settings = ReconcileSettings::default();
        let mut body = recovery_body(false);
        let mut previous = body.clone();
        previous["status"]["phase"] = json!("Running");
        let mut base = essence::build_essence(
            &previous,
            &registry.extra_fields(&selector),
            &settings.ignored_fields,
        );
        essence::clear_progress_state(&mut base);
        let encoded = essence::encode_essence(&base);
        body["metadata"]["annotations"] = json!({});
        for key in essence::make_storage_keys(essence::LAST_HANDLED_KEY, &body) {
            body["metadata"]["annotations"][key] = json!(encoded);
        }
        fake.insert(
            cr::GROUP,
            cr::VERSION,
            cr::JOB_PLURAL,
            NAMESPACE,
            "lost",
            body.clone(),
        );
        let api: Rc<dyn reconcile::ResourceApi> =
            Rc::new(KubeResourceApi::new(fake.client(), &selector));
        let mut memory = ResourceMemory::new(Value::Null, true, ctx.clock().now_ns());
        let mut event = RawEvent {
            event_type: None,
            body,
        };
        let job_path = format!(
            "/apis/{}/{}/namespaces/{NAMESPACE}/{}/lost",
            cr::GROUP,
            cr::VERSION,
            cr::JOB_PLURAL
        );
        if matches!(interruption, RecoveryInterruption::IdentityRead) {
            fake.reply(
                Some("GET"),
                Some(&job_path),
                500,
                json!({"apiVersion":"v1", "kind":"Status", "code":500, "reason":"InternalError"}),
            );
        }
        let mut saw_cause_less_stub = false;
        for _ in 0..16 {
            claims.refresh_all().await;
            process_resource_event(
                &registry,
                &settings,
                &selector,
                true,
                &api,
                &EventSink::detached(),
                ctx.clock(),
                &mut memory,
                event,
                &TimerHost {
                    status_subresource: true,
                },
                &Shutdown::default(),
            )
            .await
            .unwrap();
            if let Some(row) = ctx
                .index()
                .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
                .unwrap()
            {
                saw_cause_less_stub |= row.error.is_none() && row.file_count == 0;
            }
            if memory.fully_handled_once {
                break;
            }
            // Retry eligibility advances without sleeping; fresh zero-retry
            // handlers still overtake the failed recovery in the real scheduler.
            sim.advance_to(sim.now_ns() + 60_000_000_000);
            event = RawEvent {
                event_type: Some(WatchEventType::Modified),
                body: fake
                    .get(&(
                        cr::GROUP.to_owned(),
                        cr::VERSION.to_owned(),
                        cr::JOB_PLURAL.to_owned(),
                        NAMESPACE.to_owned(),
                        "lost".to_owned(),
                    ))
                    .unwrap(),
            };
        }
        assert!(
            memory.fully_handled_once,
            "all initial-update handlers completed"
        );
        if !matches!(interruption, RecoveryInterruption::None) {
            assert!(
                saw_cause_less_stub,
                "the interruption must let the phase mirror create a stub"
            );
        }
        if matches!(interruption, RecoveryInterruption::IdentityRead) {
            assert!(
                fake.trace()
                    .iter()
                    .any(|(method, path, code)| method == "GET"
                        && path == &job_path
                        && *code == 500)
            );
        }
        if matches!(interruption, RecoveryInterruption::LateArtifacts) {
            write_failed_run(root.path(), "lost", RECOVERY_EPOCH);
            let body = fake
                .get(&(
                    cr::GROUP.to_owned(),
                    cr::VERSION.to_owned(),
                    cr::JOB_PLURAL.to_owned(),
                    NAMESPACE.to_owned(),
                    "lost".to_owned(),
                ))
                .unwrap();
            restart_over(&fake, &ctx, &selector, cr::JOB_PLURAL, "lost", body).await;
        }
        let row = ctx
            .index()
            .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
            .unwrap()
            .unwrap();
        assert_eq!(row.phase, "Failed");
        assert_eq!(row.error.as_deref(), Some("synthetic failure"));
        assert!(
            row.file_count > 0,
            "the recovered row is not a phase-only stub"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_resume_recovers_marker_cause_over_a_pre_existing_operator_stub() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().unwrap();
        let ctx = harness::context(fake.client(), root.path());
        write_failed_run(root.path(), "lost", RECOVERY_EPOCH);
        ctx.index()
            .upsert_run_phase(NAMESPACE, "lost", RECOVERY_EPOCH, "Failed")
            .unwrap();
        assert!(
            ctx.index()
                .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
                .unwrap()
                .unwrap()
                .error
                .is_none()
        );
        restart_over(
            &fake,
            &ctx,
            &ResourceSelector::aiperf_jobs(),
            cr::JOB_PLURAL,
            "lost",
            recovery_body(false),
        )
        .await;
        let row = ctx
            .index()
            .get_run(NAMESPACE, "lost", RECOVERY_EPOCH)
            .unwrap()
            .unwrap();
        assert_eq!(row.phase, "Failed");
        assert_eq!(row.error.as_deref(), Some("synthetic failure"));
        assert!(row.file_count > 0);
    })
    .await;
}
