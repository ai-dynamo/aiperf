// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pod-restart watch against the fake apiserver: the UID-fenced
//! Pod → Job → JobSet → AIPerfJob chain, the dedup contract and its caps, and
//! the event target/message shape.

use aiperf_kube::operator::engine::{error::HandlerError, handler::HandlerKind};
use aiperf_kube::operator::handlers::pod_restarts;
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

const NS: &str = "bench-prod";
const POD: &str = "llama3-controller-0";
const JOBSET: &str = "aiperf-llama3-8b-throughput";
const PARENT: &str = "llama3-8b-throughput";
const PARENT_UID: &str = "job-aiperf-bench-7f2a";
/// The dedup map key the parent identity produces: `ns/job-id@uid`.
const REAL_KEY: &str = "bench-prod/aiperf-bench-7f2a@job-aiperf-bench-7f2a";

fn container_status(
    name: &str,
    restart_count: i64,
    waiting: Option<&str>,
    terminated: Option<&str>,
) -> Value {
    let mut status = json!({"name": name, "restartCount": restart_count});
    if let Some(terminated) = terminated {
        status["lastState"] = json!({"terminated": {"reason": terminated}});
    }
    if let Some(waiting) = waiting {
        status["state"] = json!({"waiting": {"reason": waiting}});
    }
    status
}

fn pod_body(labels: Value, statuses: Vec<Value>) -> Value {
    json!({
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": POD, "namespace": NS, "uid": "pod-7f2a", "labels": labels,
                     "ownerReferences": [{
                         "apiVersion": "batch/v1", "kind": "Job",
                         "name": format!("{JOBSET}-controller-0"), "uid": "batch-job-7f2a",
                         "controller": true,
                     }]},
        "status": {"containerStatuses": statuses},
    })
}

fn labeled_pod(statuses: Vec<Value>) -> Value {
    pod_body(json!({"jobset.sigs.k8s.io/jobset-name": JOBSET}), statuses)
}

/// Seed the full owned chain: batch Job → JobSet → AIPerfJob.
fn seed_chain(fake: &FakeKube) {
    fake.insert(
        "batch",
        "v1",
        "jobs",
        NS,
        &format!("{JOBSET}-controller-0"),
        json!({
            "apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": format!("{JOBSET}-controller-0"), "uid": "batch-job-7f2a",
                         "ownerReferences": [{
                             "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                             "name": JOBSET, "uid": "jobset-7f2a", "controller": true,
                         }]},
        }),
    );
    fake.insert(
        "jobset.x-k8s.io",
        "v1alpha2",
        "jobsets",
        NS,
        JOBSET,
        json!({
            "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
            "metadata": {"name": JOBSET, "uid": "jobset-7f2a",
                         "ownerReferences": [{
                             "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                             "name": PARENT, "uid": PARENT_UID, "controller": true,
                         }]},
        }),
    );
    fake.insert(
        "aiperf.nvidia.com",
        "v1alpha1",
        "aiperfjobs",
        NS,
        PARENT,
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": PARENT, "uid": PARENT_UID},
            "status": {"jobId": "aiperf-bench-7f2a"},
        }),
    )
}

struct Rig {
    ctx: aiperf_kube::operator::handlers::HandlerContext,
    events: harness::Events,
    _tmp: tempfile::TempDir,
}

async fn make_rig(fake: &FakeKube) -> Rig {
    let tmp = tempfile::tempdir().expect("tmp");
    let ctx = harness::context(fake.client(), tmp.path());
    let events = harness::Events::start(ctx.clock());
    pod_restarts::clear_pod_restart_warnings();
    Rig {
        ctx,
        events,
        _tmp: tmp,
    }
}

async fn fire(rig: &Rig, pod: Value) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
    let (args, _patch) = harness::args(
        HandlerKind::Event,
        pod,
        None,
        None,
        &rig.events.sink,
        rig.ctx.clock(),
        Some("MODIFIED"),
    );
    pod_restarts::handle_pod_restart(&rig.ctx, &args).await
}

#[tokio::test(flavor = "current_thread")]
async fn the_full_chain_emits_one_warning_against_the_parent() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;

        fire(
            &rig,
            labeled_pod(vec![container_status(
                "controller",
                5,
                Some("CrashLoopBackOff"),
                Some("OOMKilled"),
            )]),
        )
        .await
        .expect("the event fires");

        harness::settle().await;
        let posted = rig.events.posted();
        assert_eq!(posted.len(), 1, "one event per (pod, count)");
        assert_eq!(posted[0]["type"], json!("Warning"));
        assert_eq!(posted[0]["reason"], json!("PodRestarts"));
        assert_eq!(
            posted[0]["message"],
            json!("Pod llama3-controller-0 has restarted 5 times: CrashLoopBackOff"),
            "waiting beats terminated in the reason"
        );
        // The event targets the parent AIPerfJob, never the Pod.
        assert_eq!(posted[0]["involvedObject"]["kind"], json!("AIPerfJob"));
        assert_eq!(posted[0]["involvedObject"]["name"], json!(PARENT));
        assert_eq!(posted[0]["involvedObject"]["uid"], json!(PARENT_UID));

        // The chain really was walked: Job, JobSet, AIPerfJob.
        let gets: Vec<String> = fake
            .requests()
            .iter()
            .filter(|request| request.method == "GET")
            .map(|request| request.path.clone())
            .collect();
        assert_eq!(
            gets,
            [
                format!("/apis/batch/v1/namespaces/{NS}/jobs/{JOBSET}-controller-0"),
                format!("/apis/jobset.x-k8s.io/v1alpha2/namespaces/{NS}/jobsets/{JOBSET}"),
                format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NS}/aiperfjobs/{PARENT}"),
            ],
            "Pod -> Job -> JobSet -> AIPerfJob, in order"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_label_gate_and_threshold_gate_skip_the_lookup() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;

        // Missing labels map, missing label, empty label.
        let mut unlabeled = labeled_pod(vec![container_status("c", 9, None, None)]);
        unlabeled["metadata"]
            .as_object_mut()
            .expect("meta")
            .remove("labels");
        for (label, pod) in [
            ("no labels map", unlabeled),
            (
                "no jobset label",
                pod_body(
                    json!({"app": "x"}),
                    vec![container_status("c", 9, None, None)],
                ),
            ),
            (
                "empty jobset label",
                pod_body(
                    json!({"jobset.sigs.k8s.io/jobset-name": ""}),
                    vec![container_status("c", 9, None, None)],
                ),
            ),
            (
                "unprefixed jobset",
                pod_body(
                    json!({"jobset.sigs.k8s.io/jobset-name": "kubeflow-x"}),
                    vec![container_status("c", 9, None, None)],
                ),
            ),
            (
                "below threshold",
                labeled_pod(vec![container_status("c", 2, None, None)]),
            ),
            ("no statuses", labeled_pod(vec![])),
        ] {
            fire(&rig, pod).await.expect("skipped");
            pod_restarts::clear_pod_restart_warnings();
            assert!(
                fake.requests().is_empty(),
                "{label}: no apiserver call is made"
            );
        }
        harness::settle().await;
        assert!(rig.events.posted().is_empty());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_replacement_at_any_hop_silently_skips() {
    harness::run_local(async {
        // The stored JobSet is a replacement: its uid differs from the one the
        // batch Job's ownerReference proves.
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;
        fake.insert(
            "jobset.x-k8s.io",
            "v1alpha2",
            "jobsets",
            NS,
            JOBSET,
            json!({
                "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                "metadata": {"name": JOBSET, "uid": "replacement-jobset",
                             "ownerReferences": [{
                                 "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                                 "name": PARENT, "uid": PARENT_UID, "controller": true,
                             }]},
            }),
        );
        fire(
            &rig,
            labeled_pod(vec![container_status("c", 5, None, None)]),
        )
        .await
        .expect("replaced JobSet skips");
        harness::settle().await;
        assert!(rig.events.posted().is_empty());

        // A same-name parent replacement: the uid no longer matches.
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            NS,
            PARENT,
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                "metadata": {"name": PARENT, "uid": "replacement-parent"},
                "status": {"jobId": "aiperf-bench-7f2a"},
            }),
        );
        fire(
            &rig,
            labeled_pod(vec![container_status("c", 5, None, None)]),
        )
        .await
        .expect("replaced parent skips");
        harness::settle().await;
        assert!(rig.events.posted().is_empty());

        // A sweep-owned shape: the chain's parent hop 404s and the event is
        // silently skipped.
        let fake = FakeKube::start().await;
        fake.insert(
            "batch",
            "v1",
            "jobs",
            NS,
            &format!("{JOBSET}-controller-0"),
            json!({
                "apiVersion": "batch/v1", "kind": "Job",
                "metadata": {"name": format!("{JOBSET}-controller-0"), "uid": "batch-job-7f2a",
                             "ownerReferences": [{
                                 "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                                 "name": JOBSET, "uid": "jobset-7f2a", "controller": true,
                             }]},
            }),
        );
        fake.insert(
            "jobset.x-k8s.io",
            "v1alpha2",
            "jobsets",
            NS,
            JOBSET,
            json!({
                "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                "metadata": {"name": JOBSET, "uid": "jobset-7f2a",
                             "ownerReferences": [{
                                 "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                                 "name": PARENT, "uid": PARENT_UID, "controller": true,
                             }]},
            }),
        );
        let rig = make_rig(&fake).await;
        fire(
            &rig,
            labeled_pod(vec![container_status("c", 5, None, None)]),
        )
        .await
        .expect("a 404 parent skips");
        harness::settle().await;
        assert!(rig.events.posted().is_empty());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_transient_lookup_failure_is_a_bounded_retry() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        fake.reply(
            Some("GET"),
            Some(&format!(
                "/apis/batch/v1/namespaces/{NS}/jobs/{JOBSET}-controller-0"
            )),
            503,
            json!({"kind": "Status", "reason": "ServiceUnavailable"}),
        );
        let rig = make_rig(&fake).await;
        let outcome = fire(
            &rig,
            labeled_pod(vec![container_status("c", 5, None, None)]),
        )
        .await;
        let Err(HandlerError::Temporary { delay, message }) = outcome else {
            panic!("a transient owner read retries: {outcome:?}");
        };
        assert_eq!(delay, Some(std::time::Duration::from_secs(5)));
        assert!(
            message.contains("Pod owner lookup for bench-prod/aiperf-llama3-8b-throughput failed"),
            "{message}"
        );
        assert!(message.contains("503"), "{message}");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dedup_covers_repeats_new_counts_and_container_sharing() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;

        // The same count 25 times emits once.
        for _ in 0..25 {
            fire(
                &rig,
                labeled_pod(vec![container_status(
                    "controller",
                    5,
                    Some("CrashLoopBackOff"),
                    None,
                )]),
            )
            .await
            .expect("fire");
        }
        // Increasing counts each emit once; a repeat of an old count does not
        // re-emit (the oscillation case).
        for count in [3, 3, 4, 5, 4] {
            fire(
                &rig,
                labeled_pod(vec![container_status(
                    "controller",
                    count,
                    None,
                    Some("OOMKilled"),
                )]),
            )
            .await
            .expect("fire");
        }
        // Two containers at the SAME count share the (pod, count) key.
        fire(
            &rig,
            labeled_pod(vec![
                container_status("c1", 6, None, None),
                container_status("c2", 6, None, None),
            ]),
        )
        .await
        .expect("fire");
        // Two containers at different counts emit separately.
        fire(
            &rig,
            labeled_pod(vec![
                container_status("c1", 7, None, None),
                container_status("c2", 8, None, None),
            ]),
        )
        .await
        .expect("fire");

        harness::settle().await;
        let counts: Vec<String> = rig
            .events
            .posted()
            .iter()
            .map(|event| event["message"].as_str().expect("message").to_owned())
            .collect();
        let expected: Vec<String> = [5, 3, 4, 6, 7, 8]
            .into_iter()
            .map(|count| format!("Pod {POD} has restarted {count} times: "))
            .collect();
        assert_eq!(counts.len(), expected.len());
        for (actual, prefix) in counts.iter().zip(expected.iter()) {
            assert!(actual.starts_with(prefix), "{actual} starts with {prefix}");
        }
        // The dedup map holds exactly the claimed pairs under the parent key.
        pod_restarts::with_warned_restarts(|warned| {
            let pairs = warned.get(REAL_KEY).expect("the job's dedup set");
            assert_eq!(pairs.len(), 6, "one entry per (pod, count): {pairs:?}");
        });
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_per_job_cap_clears_and_reseeds() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;

        pod_restarts::with_warned_restarts(|warned| {
            warned.insert(
                REAL_KEY.to_owned(),
                (0..5001).map(|i| (format!("pod-{i}"), i)).collect(),
            );
        });
        fire(
            &rig,
            labeled_pod(vec![container_status("controller", 7, None, None)]),
        )
        .await
        .expect("fire");

        pod_restarts::with_warned_restarts(|warned| {
            let pairs = warned.get(REAL_KEY).expect("reseeded");
            assert_eq!(
                pairs.len(),
                1,
                "the oversized set was cleared, then re-seeded with this pair"
            );
            assert!(pairs.contains(&(POD.to_owned(), 7)));
        });
        harness::settle().await;
        // Clearing costs at most a one-time duplicate warning, never silence.
        assert_eq!(rig.events.posted().len(), 1);
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_outer_cap_trims_oldest_first_and_keeps_the_live_job() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;

        pod_restarts::with_warned_restarts(|warned| {
            for i in 0..2001 {
                warned.insert(
                    format!("stale-ns/stale-job-{i}"),
                    [("pod".to_owned(), 1)].into_iter().collect(),
                );
            }
        });
        fire(
            &rig,
            labeled_pod(vec![container_status("controller", 7, None, None)]),
        )
        .await
        .expect("fire");

        pod_restarts::with_warned_restarts(|warned| {
            assert_eq!(warned.len(), 2000, "2001 stale + 1 live, trimmed to cap");
            assert!(warned.contains_key(REAL_KEY), "the live job survives");
            assert!(!warned.contains_key("stale-ns/stale-job-0"));
            assert!(!warned.contains_key("stale-ns/stale-job-1"));
            assert!(warned.contains_key("stale-ns/stale-job-2"));
        });
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn handle_pod_event_runs_the_restart_warning_before_recovery() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        seed_chain(&fake);
        let rig = make_rig(&fake).await;
        let before = fake.requests().len();

        let (args, _patch) = harness::args(
            HandlerKind::Event,
            labeled_pod(vec![container_status("controller", 5, None, None)]),
            None,
            None,
            &rig.events.sink,
            rig.ctx.clock(),
            Some("MODIFIED"),
        );
        pod_restarts::handle_pod_event(&rig.ctx, args)
            .await
            .expect("both halves run");

        // The restart half fired (the event posts) and the recovery half ran
        // after it. The recovery half's observable is the ownership chain it
        // walks to reach the parent AIPerfJob.
        harness::settle().await;
        assert_eq!(rig.events.posted().len(), 1);
        let after_recovery = fake.requests().len();
        assert!(
            after_recovery > before,
            "the recovery half resolved the Pod -> Job -> JobSet -> AIPerfJob chain"
        );

        // A DELETED event runs neither half.
        let (args, _patch) = harness::args(
            HandlerKind::Event,
            labeled_pod(vec![container_status("controller", 9, None, None)]),
            None,
            None,
            &rig.events.sink,
            rig.ctx.clock(),
            Some("DELETED"),
        );
        pod_restarts::handle_pod_event(&rig.ctx, args)
            .await
            .expect("deleted events skip");
        harness::settle().await;
        assert_eq!(rig.events.posted().len(), 1, "no second event");
        assert_eq!(
            fake.requests().len(),
            after_recovery,
            "no second recovery walk"
        );

        // A restart-half failure skips the recovery half entirely.
        let fake2 = FakeKube::start().await;
        seed_chain(&fake2);
        fake2.reply(
            Some("GET"),
            Some(&format!(
                "/apis/batch/v1/namespaces/{NS}/jobs/{JOBSET}-controller-0"
            )),
            503,
            json!({"kind": "Status", "reason": "ServiceUnavailable"}),
        );
        let rig2 = make_rig(&fake2).await;
        let (args, _patch) = harness::args(
            HandlerKind::Event,
            labeled_pod(vec![container_status("controller", 5, None, None)]),
            None,
            None,
            &rig2.events.sink,
            rig2.ctx.clock(),
            Some("MODIFIED"),
        );
        let outcome = pod_restarts::handle_pod_event(&rig2.ctx, args).await;
        assert!(matches!(outcome, Err(HandlerError::Temporary { .. })));
        // The failing Job read is the last request: recovery never ran.
        assert_eq!(
            fake2
                .requests()
                .iter()
                .filter(|request| request.path.contains("aiperfjobs"))
                .count(),
            0,
            "recovery never walked to the parent"
        );
    })
    .await;
}
