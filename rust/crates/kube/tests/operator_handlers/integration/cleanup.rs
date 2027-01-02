// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cleanup handler's on-disk and on-index contracts, exercised against a
//! real filesystem and a real runs index (a port of the oracle's
//! cleanup-handler test).

use std::time::{Duration, SystemTime};

use aiperf_kube::operator::engine::handler::HandlerKind;
use aiperf_kube::operator::handlers::cleanup;
use filetime::FileTime;
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

const DAY: f64 = 86_400.0;

fn job_body(namespace: Option<&str>, name: &str) -> Value {
    let mut metadata = json!({"name": name, "uid": "uid-1", "resourceVersion": "1"});
    if let Some(namespace) = namespace {
        metadata["namespace"] = json!(namespace);
    }
    json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob", "metadata": metadata})
}

fn status(phase: &str, job_id: &str, results_path: &str, ttl: Option<i64>) -> Value {
    let mut status = json!({"phase": phase, "jobId": job_id, "resultsPath": results_path});
    if let Some(ttl) = ttl {
        status["resultsTtlDays"] = json!(ttl);
    }
    status
}

async fn run_cleanup(
    ctx: &aiperf_kube::operator::handlers::HandlerContext,
    events: &harness::Events,
    body: Value,
    status: Value,
) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
    let mut full = body;
    full["status"] = status;
    let (args, _patch) = harness::args(
        HandlerKind::Timer,
        full,
        None,
        None,
        &events.sink,
        ctx.clock(),
        None,
    );
    cleanup::cleanup_old_results(ctx, args).await
}

/// Age a directory's mtime by `days`.
fn age_dir(path: &std::path::Path, days: f64) {
    let mtime = SystemTime::now()
        .checked_sub(Duration::from_secs_f64(days * DAY))
        .expect("in range");
    filetime::set_file_mtime(path, FileTime::from_system_time(mtime)).expect("set mtime");
}

#[tokio::test(flavor = "current_thread")]
async fn refuses_paths_outside_the_results_root() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("aiperf-results");
        std::fs::create_dir_all(&root).expect("root");
        // A sibling outside the root; only the guard can save it.
        let outside = tmp.path().join("not-aiperf").join("stuff");
        std::fs::create_dir_all(&outside).expect("outside");
        std::fs::write(outside.join("important.txt"), "do not delete me").expect("seed");
        age_dir(&outside, 99.0);

        let ctx = harness::context(fake.client(), &root);
        let events = harness::Events::start(ctx.clock());
        run_cleanup(
            &ctx,
            &events,
            job_body(None, "test-job"),
            status("Completed", "job-evil", &outside.to_string_lossy(), Some(1)),
        )
        .await
        .expect("the guard refuses cleanly");

        assert!(outside.exists(), "the guard refused the outside path");
        assert_eq!(
            std::fs::read_to_string(outside.join("important.txt")).expect("read"),
            "do not delete me"
        );
        harness::settle().await;
        assert!(events.posted().is_empty(), "no cleanup event fires");
    })
    .await;
}

// The escape this proves needs a symlink, which only the Unix targets provide.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn a_symlinked_job_directory_cannot_escape_the_root() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("results");
        // `<root>/ns/job` is a symlink to an outside directory; the status
        // path names an epoch-shaped child of it. A lexical containment check
        // accepts it; the resolved guard must not.
        let outside = tmp.path().join("outside");
        let victim = outside.join("1710000000");
        std::fs::create_dir_all(&victim).expect("victim");
        std::fs::write(victim.join("data.json"), "do not delete me").expect("seed");
        age_dir(&victim, 99.0);
        let link_dir = root.join("ns");
        std::fs::create_dir_all(&link_dir).expect("ns dir");
        std::os::unix::fs::symlink(&outside, link_dir.join("job")).expect("symlink");

        let ctx = harness::context(fake.client(), &root);
        let events = harness::Events::start(ctx.clock());
        let claimed = link_dir.join("job").join("1710000000");
        run_cleanup(
            &ctx,
            &events,
            job_body(Some("ns"), "job"),
            status("Completed", "job", &claimed.to_string_lossy(), Some(1)),
        )
        .await
        .expect("the guard refuses cleanly");

        assert!(
            victim.join("data.json").exists(),
            "the escape target survives"
        );
        harness::settle().await;
        assert!(events.posted().is_empty());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn legacy_results_without_a_namespace_still_clean() {
    harness::run_local(async {
        // The legacy path needs no namespace — the
        // Python test for it (`test_cleans_up_failed_phase`) uses an empty
        // body. A terminal job's legitimate pre-epoch results must not leak.
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let legacy = tmp.path().join("job-failed");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        age_dir(&legacy, 40.0);

        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        run_cleanup(
            &ctx,
            &events,
            job_body(None, "test-job"),
            status("Failed", "job-failed", &legacy.to_string_lossy(), Some(30)),
        )
        .await
        .expect("legacy cleanup runs without a namespace");
        assert!(!legacy.exists(), "the expired legacy dir is reaped");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn failed_phase_legacy_dirs_are_cleaned() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        // The legacy layout is the job directory itself; the scope fence
        // requires the canonical `<base>/<ns>/<job_id>` shape.
        let legacy = tmp.path().join("ns").join("test-job");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        age_dir(&legacy, 40.0);

        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        run_cleanup(
            &ctx,
            &events,
            job_body(Some("ns"), "test-job"),
            status("Failed", "test-job", &legacy.to_string_lossy(), Some(30)),
        )
        .await
        .expect("cleanup runs");

        assert!(!legacy.exists(), "the expired legacy dir is reaped");
        harness::settle().await;
        let posted = events.posted();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["reason"], json!("ResultsCleaned"));
        assert_eq!(
            posted[0]["message"],
            json!("Cleaned up results for test-job (age: 40 days)")
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn default_ttl_applies_when_the_status_field_is_absent() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let legacy = tmp.path().join("ns").join("test-job");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        // Just past the operator default (30 days).
        age_dir(&legacy, 31.0);

        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        run_cleanup(
            &ctx,
            &events,
            job_body(Some("ns"), "test-job"),
            status("Completed", "test-job", &legacy.to_string_lossy(), None),
        )
        .await
        .expect("cleanup runs");

        assert!(!legacy.exists(), "the default TTL reaps it");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn non_terminal_phases_and_nonpositive_ttl_never_clean() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        for (label, phase, ttl) in [
            ("running", "Running", Some(1)),
            ("zero-ttl", "Completed", Some(0)),
            ("negative-ttl", "Completed", Some(-1)),
        ] {
            let legacy = tmp.path().join("ns").join(label);
            std::fs::create_dir_all(&legacy).expect("legacy dir");
            age_dir(&legacy, 99.0);
            run_cleanup(
                &ctx,
                &events,
                job_body(Some("ns"), "test-job"),
                status(phase, label, &legacy.to_string_lossy(), ttl),
            )
            .await
            .expect("cleanup no-ops");
            assert!(legacy.exists(), "{label}: nothing is reaped");
        }
        harness::settle().await;
        assert!(events.posted().is_empty());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn differently_cased_terminal_phases_still_clean() {
    harness::run_local(async {
        // The oracle's phase gate is case-insensitive
        // (`CaseInsensitiveStrEnum.__eq__` normalizes both sides, and the
        // enum's subclass priority applies it even to a plain status string):
        // an out-of-band status writer's `"completed"` runs TTL cleanup
        // exactly like `"Completed"`).
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        for phase in ["completed", "FAILED", "cAnCeLlEd"] {
            let legacy = tmp.path().join("ns").join(phase);
            std::fs::create_dir_all(&legacy).expect("legacy dir");
            age_dir(&legacy, 40.0);
            run_cleanup(
                &ctx,
                &events,
                job_body(Some("ns"), "test-job"),
                status(phase, phase, &legacy.to_string_lossy(), Some(30)),
            )
            .await
            .expect("cleanup runs");
            assert!(
                !legacy.exists(),
                "{phase}: the expired legacy dir is reaped"
            );
        }
        harness::settle().await;
        assert_eq!(events.posted().len(), 3, "each reaper posts one event");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_float_status_ttl_proceeds_like_the_oracle() {
    harness::run_local(async {
        // The status schema is free-form, and Python's `ttl_days <= 0`
        // comparison accepts a float: 7.0 must reap an
        // 8-day-old legacy dir, not hard-error into an endless retry.
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let legacy = tmp.path().join("ns").join("test-job");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        age_dir(&legacy, 8.0);

        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        run_cleanup(
            &ctx,
            &events,
            job_body(Some("ns"), "test-job"),
            json!({"phase": "Completed", "jobId": "test-job",
                   "resultsPath": legacy.to_string_lossy(), "resultsTtlDays": 7.0}),
        )
        .await
        .expect("a float TTL proceeds");
        assert!(!legacy.exists(), "the float TTL reaps the expired dir");

        // A non-numeric value crashes the Python comparison the same way:
        // an unexpected handler failure, never a silent default.
        let legacy = tmp.path().join("ns").join("string-ttl");
        std::fs::create_dir_all(&legacy).expect("legacy dir");
        age_dir(&legacy, 99.0);
        let error = run_cleanup(
            &ctx,
            &events,
            job_body(Some("ns"), "test-job"),
            json!({"phase": "Completed", "jobId": "string-ttl",
                   "resultsPath": legacy.to_string_lossy(), "resultsTtlDays": "7"}),
        )
        .await
        .expect_err("a non-numeric TTL is an unexpected failure");
        assert!(
            error
                .to_string()
                .contains("status.resultsTtlDays is not a number"),
            "{error}"
        );
        assert!(legacy.exists(), "nothing is reaped");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn expired_and_missing_results_demote_availability_without_rewriting_completion() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let ctx = harness::context(fake.client(), tmp.path());
        for (name, exists, ttl, reason) in [
            ("expired", true, 30, "ResultsCleaned"),
            ("missing", false, 30, "ResultsMissing"),
            ("missing-no-expiry", false, 0, "ResultsMissing"),
        ] {
            let events = harness::Events::start(ctx.clock());
            let path =
                aiperf_results::results_layout::run_dir(tmp.path(), "ns", name, "1710000000");
            if exists {
                std::fs::create_dir_all(&path).expect("dir");
                age_dir(&path, 40.0);
            }
            let mut body = job_body(Some("ns"), name);
            body["status"] = status("Completed", name, &path.to_string_lossy(), Some(ttl));
            body["status"]["conditions"] = json!([
                {"type":"ResultsAvailable", "status":"True", "reason":"ResultsStored"},
                {"type":"Complete", "status":"True", "reason":"ResultsStored"},
                {"type":"ControllerObserved", "status":"True", "reason":"Foreign"}
            ]);
            let mut live = body.clone();
            // An intervening writer adds a condition and changes a foreign
            // condition after the timer snapshot was taken.
            live["metadata"]["resourceVersion"] = json!("2");
            live["status"]["conditions"][2]["reason"] = json!("UpdatedByController");
            live["status"]["conditions"]
                .as_array_mut()
                .expect("conditions")
                .push(json!({"type":"NewForeign", "status":"True"}));
            fake.insert(
                "aiperf.nvidia.com",
                "v1alpha1",
                "aiperfjobs",
                "ns",
                name,
                live,
            );
            let (args, patch) = harness::args(
                HandlerKind::Timer,
                body.clone(),
                None,
                None,
                &events.sink,
                ctx.clock(),
                None,
            );
            cleanup::cleanup_old_results(&ctx, args)
                .await
                .expect("cleanup");
            assert!(!path.exists());
            assert!(
                patch.borrow().is_empty(),
                "publication is committed under live UID/RV guards"
            );
            let key = (
                "aiperf.nvidia.com".into(),
                "v1alpha1".into(),
                "aiperfjobs".into(),
                "ns".into(),
                name.into(),
            );
            let overlay = fake.get(&key).expect("live job");
            assert_eq!(
                overlay["status"]["phase"], "Completed",
                "do not change benchmark outcome"
            );
            let conditions = overlay["status"]["conditions"]
                .as_array()
                .expect("conditions");
            let available = conditions
                .iter()
                .find(|c| c["type"] == "ResultsAvailable")
                .expect("availability");
            assert_eq!(available["status"], "False");
            assert_eq!(available["reason"], reason);
            for kind in ["Complete", "ControllerObserved"] {
                assert_eq!(
                    conditions
                        .iter()
                        .find(|c| c["type"] == kind)
                        .expect("preserved")["status"],
                    "True"
                );
            }
            assert_eq!(
                conditions
                    .iter()
                    .find(|c| c["type"] == "ControllerObserved")
                    .expect("foreign")["reason"],
                "UpdatedByController"
            );
            assert!(conditions.iter().any(|c| c["type"] == "NewForeign"));
            let write = fake
                .requests()
                .into_iter()
                .rev()
                .find(|request| request.method == "PATCH")
                .expect("status write");
            assert_eq!(write.resource_version_precondition(), Some(&json!("2")));
            assert!(
                write
                    .body
                    .as_array()
                    .expect("JSON patch")
                    .iter()
                    .any(|op| op["path"] == "/metadata/uid" && op["value"] == "uid-1")
            );
            harness::settle().await;
            assert_eq!(events.posted().len(), 1, "one explanatory event");
            assert_eq!(events.posted()[0]["reason"], reason);
            body["status"]["conditions"] = overlay["status"]["conditions"].clone();
            let (args, patch) = harness::args(
                HandlerKind::Timer,
                body,
                None,
                None,
                &events.sink,
                ctx.clock(),
                None,
            );
            cleanup::cleanup_old_results(&ctx, args)
                .await
                .expect("repeat");
            assert!(patch.borrow().is_empty(), "no repeated demotion");
            harness::settle().await;
            assert_eq!(events.posted().len(), 1, "no repeated loss event");
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn results_loss_publication_rejects_replacement_and_retries_intervening_status_write() {
    harness::run_local(async {
        for replaced in [true, false] {
            let fake = FakeKube::start().await;
            let tmp = tempfile::tempdir().expect("tempdir");
            let ctx = harness::context(fake.client(), tmp.path());
            let events = harness::Events::start(ctx.clock());
            let mut body = job_body(Some("ns"), "job");
            body["status"] = status(
                "Completed",
                "job",
                &tmp.path().join("missing").to_string_lossy(),
                Some(0),
            );
            body["status"]["conditions"] =
                json!([{"type":"ResultsAvailable", "status":"True", "reason":"ResultsStored"}]);
            let mut live = body.clone();
            if replaced {
                live["metadata"]["uid"] = json!("replacement");
            }
            fake.insert(
                "aiperf.nvidia.com",
                "v1alpha1",
                "aiperfjobs",
                "ns",
                "job",
                live.clone(),
            );
            if !replaced {
                // Change the object after the identity GET response was
                // formed, before the conditional status PATCH can commit.
                let handle = fake.handle();
                fake.observe(move |request| {
                    if request.method == "GET" && request.path.ends_with("/aiperfjobs/job") {
                        let mut changed = live.clone();
                        changed["metadata"]["resourceVersion"] = json!("2");
                        changed["status"]["conditions"]
                            .as_array_mut()
                            .expect("conditions")
                            .push(json!({"type":"Intervening", "status":"True"}));
                        handle.insert(
                            "aiperf.nvidia.com",
                            "v1alpha1",
                            "aiperfjobs",
                            "ns",
                            "job",
                            changed,
                        );
                    }
                });
            }
            let (args, patch) = harness::args(
                HandlerKind::Timer,
                body,
                None,
                None,
                &events.sink,
                ctx.clock(),
                None,
            );
            cleanup::cleanup_old_results(&ctx, args)
                .await
                .expect("conflicts retry within the invocation; replaced identities are abandoned");
            assert!(patch.borrow().is_empty());
            let key = (
                "aiperf.nvidia.com".into(),
                "v1alpha1".into(),
                "aiperfjobs".into(),
                "ns".into(),
                "job".into(),
            );
            let stored = fake.get(&key).expect("stored");
            assert_eq!(
                stored["status"]["conditions"][0]["status"],
                if replaced { "True" } else { "False" },
                "replacement stays untouched, conflicting write is rebased"
            );
            if !replaced {
                assert!(
                    stored["status"]["conditions"]
                        .as_array()
                        .expect("conditions")
                        .iter()
                        .any(|c| c["type"] == "Intervening")
                );
            }
            harness::settle().await;
            assert_eq!(
                events.posted().len(),
                usize::from(!replaced),
                "only committed observations emit an event"
            );
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn retention_deletion_reason_survives_conflicts_and_exhaustion_is_bounded() {
    harness::run_local(async {
        for (code, conflicts) in [(409, 1), (422, 1), (422, 3)] {
            let fake = FakeKube::start().await;
            let tmp = tempfile::tempdir().expect("tempdir");
            let ctx = harness::context(fake.client(), tmp.path());
            let events = harness::Events::start(ctx.clock());
            let path = aiperf_results::results_layout::run_dir(tmp.path(), "ns", "job", "1710000000");
            std::fs::create_dir_all(&path).expect("epoch");
            age_dir(&path, 40.0);
            let mut body = job_body(Some("ns"), "job");
            body["status"] = status("Completed", "job", &path.to_string_lossy(), Some(30));
            body["status"]["conditions"] = json!([{"type":"ResultsAvailable", "status":"True", "reason":"ResultsStored"}]);
            fake.insert("aiperf.nvidia.com", "v1alpha1", "aiperfjobs", "ns", "job", body.clone());
            for _ in 0..conflicts {
                fake.reply(Some("PATCH"), Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/ns/aiperfjobs/job/status"), code, json!({"kind":"Status", "apiVersion":"v1", "status":"Failure", "reason":"Conflict", "message":"scripted conflict", "code":code}));
            }
            let (args, _) = harness::args(HandlerKind::Timer, body, None, None, &events.sink, ctx.clock(), None);
            cleanup::cleanup_old_results(&ctx, args).await.expect("bounded publication");
            assert!(!path.exists(), "retention definitely removed this epoch");
            let key = ("aiperf.nvidia.com".into(), "v1alpha1".into(), "aiperfjobs".into(), "ns".into(), "job".into());
            let stored = fake.get(&key).expect("stored");
            let condition = &stored["status"]["conditions"][0];
            if conflicts == 1 {
                assert_eq!(condition["status"], "False");
                assert_eq!(condition["reason"], "ResultsCleaned", "retry keeps confirmed retention provenance");
            } else {
                assert_eq!(condition["status"], "True", "do not claim a rejected update applied");
            }
            assert_eq!(fake.requests().iter().filter(|request| request.method == "PATCH").count(), if conflicts == 1 { 2 } else { 3 });
            harness::settle().await;
            let posted = events.posted();
            assert!(posted.iter().any(|event| event["reason"] == "ResultsCleaned"));
            assert!(!posted.iter().any(|event| event["reason"] == "ResultsMissing"));
            if conflicts == 3 {
                let failure = posted.iter().find(|event| event["reason"] == "ResultsAvailabilityUpdateFailed").expect("honest exhaustion event");
                assert_eq!(failure["type"], "Warning");
                assert!(failure["message"].as_str().expect("message").contains("retention deleted"));
            }
        }
    }).await;
}

/// Seed one epoch dir and its index row.
fn seed_epoch(
    ctx: &aiperf_kube::operator::handlers::HandlerContext,
    base: &std::path::Path,
    namespace: &str,
    job_id: &str,
    epoch: &str,
    age_days: f64,
) {
    let dir = aiperf_results::results_layout::run_dir(base, namespace, job_id, epoch);
    std::fs::create_dir_all(&dir).expect("epoch dir");
    age_dir(&dir, age_days);
    ctx.index()
        .upsert_run_created(namespace, job_id, epoch, &json!({}))
        .expect("index row");
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_job_reaps_expired_epochs_and_repoints_latest() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, job_id) = ("bench", "cancelled-job");
        let (expired_old, retained_older, retained_newer, expired_latest) =
            ("1710000000", "1720000000", "1730000000", "1740000000");

        let ctx = harness::context(fake.client(), base);
        for (epoch, age) in [
            (expired_old, 60.0),
            (retained_older, 1.0),
            (retained_newer, 2.0),
            (expired_latest, 40.0),
        ] {
            seed_epoch(&ctx, base, namespace, job_id, epoch, age);
        }
        aiperf_results::results_layout::write_latest(base, namespace, job_id, expired_latest)
            .expect("pointer");
        ctx.index()
            .set_latest(namespace, job_id, expired_latest)
            .expect("index latest");

        let events = harness::Events::start(ctx.clock());
        let results_path =
            aiperf_results::results_layout::run_dir(base, namespace, job_id, expired_latest);
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Cancelled",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("cleanup runs");

        assert!(
            !aiperf_results::results_layout::run_dir(base, namespace, job_id, expired_old).exists(),
            "the oldest expired epoch is reaped"
        );
        assert!(
            !aiperf_results::results_layout::run_dir(base, namespace, job_id, expired_latest)
                .exists(),
            "the expired latest is reaped"
        );
        assert!(
            aiperf_results::results_layout::run_dir(base, namespace, job_id, retained_older)
                .is_dir()
                && aiperf_results::results_layout::run_dir(base, namespace, job_id, retained_newer)
                    .is_dir(),
            "younger epochs survive"
        );
        assert_eq!(
            aiperf_results::results_layout::resolve_latest(base, namespace, job_id)
                .expect("resolve"),
            Some(retained_newer.to_owned()),
            "the pointer moves to the newest survivor"
        );
        let rows = ctx
            .index()
            .list_runs_for_job(namespace, job_id)
            .expect("rows");
        let surviving: Vec<(String, bool)> = rows
            .into_iter()
            .map(|row| (row.epoch, row.is_latest))
            .collect();
        assert_eq!(
            surviving,
            [
                (retained_newer.to_owned(), true),
                (retained_older.to_owned(), false),
            ],
            "deleted rows are dropped and the index latest follows the disk"
        );
        harness::settle().await;
        let posted = events.posted();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["reason"], json!("ResultsCleaned"));
        // The event reports the oldest reaped age (60 days).
        assert_eq!(
            posted[0]["message"],
            json!("Cleaned up results for cancelled-job (age: 60 days)")
        );
        // The CR still points to the now-missing published epoch. Its other
        // epochs must continue expiring on later passes, not leak forever.
        for epoch in [retained_older, retained_newer] {
            age_dir(
                &aiperf_results::results_layout::run_dir(base, namespace, job_id, epoch),
                40.0,
            );
        }
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Cancelled",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("second pass");
        assert!(
            aiperf_results::results_layout::list_run_epochs(base, namespace, job_id)
                .expect("epochs")
                .is_empty()
        );
        assert!(
            ctx.index()
                .list_runs_for_job(namespace, job_id)
                .expect("rows")
                .is_empty()
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_noop_pass_preserves_a_valid_latest() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, job_id) = ("bench", "recent-job");
        let (older, latest) = ("1720000000", "1730000000");

        let ctx = harness::context(fake.client(), base);
        seed_epoch(&ctx, base, namespace, job_id, older, 1.0);
        seed_epoch(&ctx, base, namespace, job_id, latest, 2.0);
        aiperf_results::results_layout::write_latest(base, namespace, job_id, latest)
            .expect("pointer");
        ctx.index()
            .set_latest(namespace, job_id, latest)
            .expect("index latest");

        let events = harness::Events::start(ctx.clock());
        let results_path = aiperf_results::results_layout::run_dir(base, namespace, job_id, latest);
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Completed",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("cleanup runs");

        assert_eq!(
            aiperf_results::results_layout::resolve_latest(base, namespace, job_id)
                .expect("resolve"),
            Some(latest.to_owned()),
            "a no-op pass cannot move a valid pointer"
        );
        let rows = ctx
            .index()
            .list_runs_for_job(namespace, job_id)
            .expect("rows");
        let states: Vec<(String, bool)> = rows
            .into_iter()
            .map(|row| (row.epoch, row.is_latest))
            .collect();
        assert_eq!(
            states,
            [(latest.to_owned(), true), (older.to_owned(), false),]
        );
        harness::settle().await;
        assert!(events.posted().is_empty(), "nothing deleted, no event");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn deleting_the_stale_index_latest_promotes_the_disk_latest() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, job_id) = ("bench", "split-latest-job");
        let (disk_latest, stale_index_latest) = ("1730000000", "1720000000");

        let ctx = harness::context(fake.client(), base);
        seed_epoch(&ctx, base, namespace, job_id, disk_latest, 2.0);
        seed_epoch(&ctx, base, namespace, job_id, stale_index_latest, 40.0);
        aiperf_results::results_layout::write_latest(base, namespace, job_id, disk_latest)
            .expect("pointer");
        // The index disagrees: its latest is the stale (expired) epoch.
        ctx.index()
            .set_latest(namespace, job_id, stale_index_latest)
            .expect("index latest");

        let events = harness::Events::start(ctx.clock());
        let results_path =
            aiperf_results::results_layout::run_dir(base, namespace, job_id, disk_latest);
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Completed",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("cleanup runs");

        assert!(
            !aiperf_results::results_layout::run_dir(base, namespace, job_id, stale_index_latest)
                .exists()
        );
        let rows = ctx
            .index()
            .list_runs_for_job(namespace, job_id)
            .expect("rows");
        let states: Vec<(String, bool)> = rows
            .into_iter()
            .map(|row| (row.epoch, row.is_latest))
            .collect();
        assert_eq!(
            states,
            [(disk_latest.to_owned(), true)],
            "the index latest promotes the surviving disk latest"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_last_expired_epoch_removes_the_pointer_and_clears_index_latest() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, job_id) = ("bench", "expired-job");
        let (epoch, index_only_epoch) = ("1710000000", "1740000000");

        let ctx = harness::context(fake.client(), base);
        seed_epoch(&ctx, base, namespace, job_id, epoch, 40.0);
        aiperf_results::results_layout::write_latest(base, namespace, job_id, epoch)
            .expect("pointer");
        // A second row exists only in the index.
        ctx.index()
            .upsert_run_created(namespace, job_id, index_only_epoch, &json!({}))
            .expect("index-only row");
        ctx.index()
            .set_latest(namespace, job_id, index_only_epoch)
            .expect("index latest");

        let events = harness::Events::start(ctx.clock());
        let results_path = aiperf_results::results_layout::run_dir(base, namespace, job_id, epoch);
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Completed",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("cleanup runs");

        assert!(!results_path.exists());
        assert_eq!(
            aiperf_results::results_layout::resolve_latest(base, namespace, job_id)
                .expect("resolve"),
            None,
            "no surviving epoch removes the pointer"
        );
        assert!(
            !aiperf_results::results_layout::job_dir(base, namespace, job_id)
                .join(aiperf_results::results_layout::LATEST_POINTER)
                .exists()
        );
        let rows = ctx
            .index()
            .list_runs_for_job(namespace, job_id)
            .expect("rows");
        let states: Vec<(String, bool)> = rows
            .into_iter()
            .map(|row| (row.epoch, row.is_latest))
            .collect();
        assert_eq!(
            states,
            [(index_only_epoch.to_owned(), false)],
            "the index-only row survives but loses latest"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_pointer_reconcile_failure_still_removes_the_deleted_index_rows() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, job_id) = ("bench", "pointer-error-job");
        let epoch = "1710000000";

        let ctx = harness::context(fake.client(), base);
        seed_epoch(&ctx, base, namespace, job_id, epoch, 40.0);
        // A directory where the pointer file should be: removing it fails, so
        // reconcile_latest errors after the epoch is already gone.
        let pointer = aiperf_results::results_layout::job_dir(base, namespace, job_id)
            .join(aiperf_results::results_layout::LATEST_POINTER);
        std::fs::create_dir_all(&pointer).expect("pointer dir");
        ctx.index()
            .set_latest(namespace, job_id, epoch)
            .expect("index latest");

        let events = harness::Events::start(ctx.clock());
        let results_path = aiperf_results::results_layout::run_dir(base, namespace, job_id, epoch);
        run_cleanup(
            &ctx,
            &events,
            job_body(Some(namespace), job_id),
            status(
                "Completed",
                job_id,
                &results_path.to_string_lossy(),
                Some(30),
            ),
        )
        .await
        .expect("cleanup survives the pointer failure");

        assert!(!results_path.exists(), "the epoch is still reaped");
        assert!(
            ctx.index()
                .get_run(namespace, job_id, epoch)
                .expect("get_run")
                .is_none(),
            "the deleted epoch's index row is dropped even when the pointer repair fails"
        );
    })
    .await;
}

/// Seed a durable sweep archive epoch with an `aggregate.json` snapshot.
fn seed_sweep_epoch(
    base: &std::path::Path,
    namespace: &str,
    sweep: &str,
    epoch: &str,
    age_days: f64,
    ttl: Option<i64>,
) -> std::path::PathBuf {
    let dir = aiperf_results::results_layout::sweep_epoch_dir(base, namespace, sweep, epoch);
    std::fs::create_dir_all(&dir).expect("epoch dir");
    let snapshot = match ttl {
        Some(ttl) => json!({"phase": "Succeeded", "specSnapshot": {"resultsTtlDays": ttl}}),
        None => json!({"phase": "Succeeded", "specSnapshot": {}}),
    };
    std::fs::write(
        dir.join("aggregate.json"),
        serde_json::to_vec(&snapshot).expect("json"),
    )
    .expect("aggregate");
    age_dir(&dir, age_days);
    dir
}

#[tokio::test(flavor = "current_thread")]
async fn sweep_reaper_reaps_expired_epochs_and_repairs_latest() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let namespace = "benchmarks";

        let ctx = harness::context(fake.client(), base);
        let retained = seed_sweep_epoch(
            base,
            namespace,
            "latency-sweep",
            "1730000000",
            1.0,
            Some(30),
        );
        let expired = seed_sweep_epoch(
            base,
            namespace,
            "latency-sweep",
            "1740000000",
            40.0,
            Some(30),
        );
        // No snapshot TTL: the operator default (30) governs, and this is older.
        let defaulted = seed_sweep_epoch(
            base,
            namespace,
            "default-retention-sweep",
            "1720000000",
            40.0,
            None,
        );
        aiperf_results::results_layout::write_sweep_latest(
            base,
            namespace,
            "latency-sweep",
            "1740000000",
        )
        .expect("pointer");
        aiperf_results::results_layout::write_sweep_latest(
            base,
            namespace,
            "default-retention-sweep",
            "1720000000",
        )
        .expect("pointer");
        // The index accepts the same zstd-encoded summary payload as a real
        // archive commit, not raw JSON bytes.
        let metrics_blob = zstd::stream::encode_all(b"{}".as_slice(), 3).expect("summary blob");
        // Index rows for the two expired archives.
        ctx.index()
            .upsert_sweep_variation(
                namespace,
                "latency-sweep",
                "1740000000",
                0,
                &json!({}),
                "aggregate",
                None,
                &json!({}),
                None,
                &metrics_blob,
            )
            .expect("variation row");
        ctx.index()
            .upsert_sweep_variation(
                namespace,
                "default-retention-sweep",
                "1720000000",
                0,
                &json!({}),
                "aggregate",
                None,
                &json!({}),
                None,
                &metrics_blob,
            )
            .expect("variation row");

        cleanup::reconcile_sweep_results(&ctx)
            .await
            .expect("reaper runs");

        assert!(retained.is_dir(), "a young archive survives");
        assert!(!expired.exists(), "the expired archive is reaped");
        assert!(!defaulted.exists(), "the default-TTL archive is reaped");
        assert_eq!(
            aiperf_results::results_layout::resolve_sweep_latest(base, namespace, "latency-sweep")
                .expect("resolve"),
            Some("1730000000".to_owned()),
            "the sweep pointer moves to the newest survivor"
        );
        assert_eq!(
            aiperf_results::results_layout::resolve_sweep_latest(
                base,
                namespace,
                "default-retention-sweep"
            )
            .expect("resolve"),
            None,
            "no surviving archive removes the sweep pointer"
        );
        let remaining: Vec<String> = ctx
            .index()
            .list_sweep_variations(namespace, "latency-sweep", "1740000000")
            .expect("variations")
            .iter()
            .map(|row| row.sweep_epoch.clone())
            .collect();
        assert!(remaining.is_empty(), "the reaped epoch's rows are dropped");
        assert!(
            ctx.index()
                .list_sweep_variations(namespace, "default-retention-sweep", "1720000000")
                .expect("default-TTL variations")
                .is_empty(),
            "the default-TTL epoch's rows are also dropped"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn sweep_reaper_repairs_a_stale_latest_when_nothing_expires() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let namespace = "benchmarks";

        let ctx = harness::context(fake.client(), base);
        seed_sweep_epoch(
            base,
            namespace,
            "latency-sweep",
            "1730000000",
            1.0,
            Some(30),
        );
        // A crash between the deletion and the pointer update stranded this.
        aiperf_results::results_layout::write_sweep_latest(
            base,
            namespace,
            "latency-sweep",
            "1740000000",
        )
        .expect("stale pointer");

        cleanup::reconcile_sweep_results(&ctx)
            .await
            .expect("reaper runs");

        assert_eq!(
            aiperf_results::results_layout::resolve_sweep_latest(base, namespace, "latency-sweep")
                .expect("resolve"),
            Some("1730000000".to_owned()),
            "a stale pointer is repaired even when nothing expires"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn sweep_reaper_keeps_ttl_zero_archives_forever() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let ctx = harness::context(fake.client(), tmp.path());
        let kept = seed_sweep_epoch(
            tmp.path(),
            "benchmarks",
            "forever",
            "1710000000",
            4000.0,
            Some(0),
        );

        cleanup::reconcile_sweep_results(&ctx)
            .await
            .expect("reaper runs");

        assert!(kept.is_dir(), "ttl 0 means never clean");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_delete_index_cleanup_drops_disk_and_index_epochs() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, name) = ("bench", "gone-job");

        let ctx = harness::context(fake.client(), base);
        // One epoch on disk AND in the index, one only in the index, one only
        // on disk: the union is dropped from the index.
        seed_epoch(&ctx, base, namespace, name, "1710000000", 1.0);
        ctx.index()
            .upsert_run_created(namespace, name, "1720000000", &json!({}))
            .expect("index-only row");
        let disk_only =
            aiperf_results::results_layout::run_dir(base, namespace, name, "1730000000");
        std::fs::create_dir_all(&disk_only).expect("disk-only epoch");

        cleanup::on_aiperfjob_delete_index_cleanup(
            &ctx,
            namespace,
            name,
            Some(&json!({"jobId": name})),
        )
        .await;

        let rows = ctx
            .index()
            .list_runs_for_job(namespace, name)
            .expect("rows");
        assert!(rows.is_empty(), "every matching row is dropped");
        assert!(
            disk_only.is_dir(),
            "on_delete never touches the results on disk"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_delete_index_cleanup_survives_an_unreadable_job_dir() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path();
        let (namespace, name) = ("bench", "collision-job");

        let ctx = harness::context(fake.client(), base);
        // A regular file where the job dir should be: the epoch listing fails,
        // and the index rows are still dropped.
        let collision = aiperf_results::results_layout::job_dir(base, namespace, name);
        std::fs::create_dir_all(collision.parent().expect("parent")).expect("ns dir");
        std::fs::write(&collision, b"not a directory").expect("collision file");
        ctx.index()
            .upsert_run_created(namespace, name, "1710000000", &json!({}))
            .expect("index row");

        cleanup::on_aiperfjob_delete_index_cleanup(&ctx, namespace, name, Some(&json!({}))).await;

        let rows = ctx
            .index()
            .list_runs_for_job(namespace, name)
            .expect("rows");
        assert!(rows.is_empty(), "the index rows are still dropped");
    })
    .await;
}
