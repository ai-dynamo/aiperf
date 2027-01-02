// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The JobSet terminal watch against the fake apiserver: the False→True edge,
//! trusted-ownership routing, and the golden fenced sweep terminalization
//! patch.

use aiperf_kube::operator::engine::{error::HandlerError, handler::HandlerKind};
use aiperf_kube::operator::handlers::jobset_terminal;
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

const JOBSET_API: &str = "jobset.x-k8s.io/v1alpha2";
const AIPERF_API: &str = "aiperf.nvidia.com/v1alpha1";

fn failed_condition(message: &str) -> Value {
    json!({"type": "Failed", "status": "True", "reason": "ReplicatedJobFailed",
           "message": message})
}

fn trusted_sweep_jobset() -> Value {
    json!({
        "apiVersion": JOBSET_API, "kind": "JobSet",
        "metadata": {
            "name": "aiperf-sweep", "namespace": "ns", "uid": "jobset-uid",
            "ownerReferences": [{
                "apiVersion": AIPERF_API, "kind": "AIPerfSweep",
                "name": "sweep", "uid": "uid-sweep", "controller": true,
            }],
        },
    })
}

fn trusted_job_jobset() -> Value {
    json!({
        "apiVersion": JOBSET_API, "kind": "JobSet",
        "metadata": {
            "name": "aiperf-ajob", "namespace": "ns", "uid": "jobset-uid",
            "labels": {"app": "aiperf", "aiperf.nvidia.com/job-id": "ajob"},
            "ownerReferences": [{
                "apiVersion": AIPERF_API, "kind": "AIPerfJob",
                "name": "ajob", "uid": "uid-ajob", "controller": true,
            }],
        },
    })
}

fn sweep_body(phase: Option<&str>, uid: &str) -> Value {
    let mut body = json!({
        "apiVersion": AIPERF_API, "kind": "AIPerfSweep",
        "metadata": {"name": "sweep", "uid": uid, "resourceVersion": "42"},
    });
    if let Some(phase) = phase {
        body["status"] = json!({"phase": phase, "completedRuns": 1});
    }
    body
}

fn job_body() -> Value {
    json!({
        "apiVersion": AIPERF_API, "kind": "AIPerfJob",
        "metadata": {"name": "ajob", "namespace": "ns", "uid": "uid-ajob"},
        "status": {"phase": "Running", "jobId": "ajob", "jobSetName": "aiperf-ajob"},
    })
}

async fn conditions_call(
    ctx: &aiperf_kube::operator::handlers::HandlerContext,
    events: &harness::Events,
    jobset: Value,
    old: Option<Value>,
    new: Option<Value>,
) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
    let (args, _patch) = harness::args(
        HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
        jobset,
        old,
        new,
        &events.sink,
        ctx.clock(),
        None,
    );
    jobset_terminal::handle_jobset_conditions(ctx, args).await
}

fn patches(fake: &FakeKube) -> Vec<crate::operator_handlers_integration::fake_kube::Request> {
    fake.requests()
        .into_iter()
        .filter(|request| request.method == "PATCH")
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn the_failed_edge_terminalizes_the_exact_sweep_parent() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(Some("Running"), "uid-sweep"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition(
                "controller exceeded its backoff limit; api_key=planted-secret"
            )])),
        )
        .await
        .expect("terminalization runs");

        let patches = patches(&fake);
        assert_eq!(patches.len(), 1, "exactly one status patch");
        let patch = &patches[0];
        assert_eq!(
            patch.path.split('?').next().expect("path"),
            "/apis/aiperf.nvidia.com/v1alpha1/namespaces/ns/aiperfsweeps/sweep/status"
        );
        assert!(
            patch.path.contains("fieldManager=aiperf-operator-jobset-terminal"),
            "the field manager is the wire contract: {}",
            patch.path
        );
        let ops = patch.body.as_array().expect("a JSON-patch op list");
        assert_eq!(
            json!(ops[..3].to_vec()),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "uid-sweep"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
                {"op": "test", "path": "/status/phase", "value": "Running"},
            ])
        );
        let adds: std::collections::BTreeMap<&str, &Value> = ops[3..]
            .iter()
            .map(|op| (op["path"].as_str().expect("path"), &op["value"]))
            .collect();
        assert_eq!(adds["/status/phase"], &json!("Failed"));
        assert_eq!(adds["/status/resultsAvailable"], &json!(false));
        assert_eq!(adds["/status/completionTime"], adds["/status/completedAt"]);
        let aggregation = &adds["/status/aggregation"];
        assert_eq!(aggregation["phase"], json!("Failed"));
        assert_eq!(&aggregation["completedAt"], adds["/status/completionTime"]);
        let error = aggregation["error"].as_str().expect("error");
        assert!(error.starts_with("Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: controller exceeded its backoff limit"));
        assert!(!error.contains("planted-secret"), "redacted: {error}");
        assert!(error.contains("<redacted>"));

        // The fake applied the patch for real: the stored sweep is terminal.
        let stored = fake
            .get(&(
                "aiperf.nvidia.com".into(),
                "v1alpha1".into(),
                "aiperfsweeps".into(),
                "ns".into(),
                "sweep".into(),
            ))
            .expect("stored");
        assert_eq!(stored["status"]["phase"], json!("Failed"));
        assert_eq!(stored["status"]["resultsAvailable"], json!(false));
    })
    .await;
}

/// The failure message redaction is the oracle's `redact_url(redact_string)`,
/// not the diagnostic span union: a comma-valued credential must not
/// leak its tail into the patched
/// `status.aggregation.error`. The `api_key=...` row above is redacted
/// identically by both redactors, so it cannot catch a wrong-redactor
/// regression; `secret=abc,def` can.
#[tokio::test(flavor = "current_thread")]
async fn the_patched_error_consumes_a_comma_valued_credential() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(Some("Running"), "uid-sweep"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("worker reported secret=abc,def")])),
        )
        .await
        .expect("terminalization runs");

        let patches = patches(&fake);
        assert_eq!(patches.len(), 1, "exactly one status patch");
        let ops = patches[0].body.as_array().expect("a JSON-patch op list");
        let error = ops
            .iter()
            .find(|op| op["path"] == json!("/status/aggregation"))
            .and_then(|op| op["value"]["error"].as_str())
            .expect("the aggregation error");
        assert_eq!(
            error,
            "Sweep controller JobSet aiperf-sweep failed: ReplicatedJobFailed: worker reported secret=<redacted>"
        );
        assert!(!error.contains(",def"), "no comma tail survives: {error}");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_edge_requires_a_transition_and_well_formed_conditions() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        // Old already failed: a later status edit repeats nothing.
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([{"type": "Failed", "status": "True"}])),
            Some(json!([{"type": "Failed", "status": "True"}])),
        )
        .await
        .expect("no edge");
        // Junk entries are no terminal condition.
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([null, "junk", 7])),
        )
        .await
        .expect("no edge");
        // No watch body at all: still no edge.
        conditions_call(&ctx, &events, trusted_sweep_jobset(), None, None)
            .await
            .expect("no edge");

        assert!(
            fake.requests().is_empty(),
            "no apiserver call without a Failed edge"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_parent_phases_are_never_overwritten() {
    harness::run_local(async {
        for phase in ["Succeeded", "Failed", "Cancelled", "PartiallyFailed"] {
            let fake = FakeKube::start().await;
            fake.insert(
                "aiperf.nvidia.com",
                "v1alpha1",
                "aiperfsweeps",
                "ns",
                "sweep",
                sweep_body(Some(phase), "uid-sweep"),
            );
            let tmp = tempfile::tempdir().expect("tmp");
            let ctx = harness::context(fake.client(), tmp.path());
            let events = harness::Events::start(ctx.clock());
            conditions_call(
                &ctx,
                &events,
                trusted_sweep_jobset(),
                Some(json!([])),
                Some(json!([failed_condition("late failure")])),
            )
            .await
            .expect("terminal parent is left alone");
            assert!(
                patches(&fake).is_empty(),
                "{phase}: no terminalization patch"
            );
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_recreated_same_name_sweep_is_rejected_by_the_uid_fence() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        // The JobSet's owner uid belongs to a deleted incarnation.
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(Some("Running"), "replacement-uid"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("stale controller failed")])),
        )
        .await
        .expect("a stale controller failure is dropped");
        assert!(
            patches(&fake).is_empty(),
            "the replacement is never patched"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_parent_without_initial_status_takes_the_whole_status_add() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        // A very early controller crash races the create handler's status.
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(None, "uid-sweep"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition(
                "controller failed before startup"
            )])),
        )
        .await
        .expect("terminalization runs");

        let patches = patches(&fake);
        assert_eq!(patches.len(), 1);
        let ops = patches[0].body.as_array().expect("ops");
        assert_eq!(
            json!(ops[..2].to_vec()),
            json!([
                {"op": "test", "path": "/metadata/uid", "value": "uid-sweep"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
            ]),
            "no phase test op without a live status"
        );
        assert_eq!(ops[2]["op"], json!("add"));
        assert_eq!(ops[2]["path"], json!("/status"));
        assert_eq!(ops[2]["value"]["phase"], json!("Failed"));
        assert_eq!(ops[2]["value"]["aggregation"]["phase"], json!("Failed"));
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_missing_resource_version_is_a_bounded_retry() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let mut parent = sweep_body(Some("Running"), "uid-sweep");
        parent["metadata"]
            .as_object_mut()
            .expect("metadata")
            .remove("resourceVersion");

        let outcome = jobset_terminal::patch_sweep_controller_failure(
            &ctx,
            "ns",
            "sweep",
            "uid-sweep",
            &parent,
            "controller failed",
        )
        .await;
        let Err(HandlerError::Temporary { delay, message }) = outcome else {
            panic!("a missing resourceVersion is a temporary failure: {outcome:?}");
        };
        assert_eq!(delay, Some(std::time::Duration::from_secs(5)));
        assert!(message.contains("has no resourceVersion"), "{message}");
        assert!(fake.requests().is_empty(), "no patch was attempted");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn patch_conflicts_retry_and_a_deleted_parent_completes_silently() {
    harness::run_local(async {
        // 422 on the status patch: the retry is bounded at the event delay.
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(Some("Running"), "uid-sweep"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        fake.reply(
            Some("PATCH"),
            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/ns/aiperfsweeps/sweep/status"),
            422,
            json!({"kind": "Status", "reason": "Invalid"}),
        );
        let outcome = conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("controller failed")])),
        )
        .await;
        let Err(HandlerError::Temporary { delay, message }) = outcome else {
            panic!("a 422 patch retries: {outcome:?}");
        };
        assert_eq!(delay, Some(std::time::Duration::from_secs(5)));
        assert!(
            message.contains("Failed to terminalize AIPerfSweep ns/sweep"),
            "{message}"
        );

        // The parent disappears between the lookup and the patch: complete.
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfsweeps",
            "ns",
            "sweep",
            sweep_body(Some("Running"), "uid-sweep"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        fake.reply(
            Some("PATCH"),
            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/ns/aiperfsweeps/sweep/status"),
            404,
            json!({"kind": "Status", "reason": "NotFound"}),
        );
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("controller failed")])),
        )
        .await
        .expect("a 404 patch completes silently");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_sweep_lookup_404_skips_and_a_503_retries() {
    harness::run_local(async {
        // No parent stored: 404 reads as "gone", not "retry".
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("controller failed")])),
        )
        .await
        .expect("a missing parent is skipped");
        assert!(patches(&fake).is_empty());

        // A transient apiserver failure is never evidence of absence.
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        fake.reply(
            Some("GET"),
            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/ns/aiperfsweeps/sweep"),
            503,
            json!({"kind": "Status", "reason": "ServiceUnavailable"}),
        );
        let outcome = conditions_call(
            &ctx,
            &events,
            trusted_sweep_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("controller failed")])),
        )
        .await;
        let Err(HandlerError::Temporary { delay, message }) = outcome else {
            panic!("a transient lookup failure retries: {outcome:?}");
        };
        assert_eq!(delay, Some(std::time::Duration::from_secs(5)));
        assert!(
            message.contains("Failed to read AIPerfSweep ns/sweep"),
            "{message}"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_jobset_failure_reaches_the_monitor_and_patches_the_parent() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            "ns",
            "ajob",
            job_body(),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let new = vec![failed_condition(
            "controller exited before artifacts were harvested",
        )];

        conditions_call(
            &ctx,
            &events,
            trusted_job_jobset(),
            Some(json!([])),
            Some(Value::Array(new.clone())),
        )
        .await
        .expect("the failure is handled");

        // The monitor owns the write; this asserts the dispatch reached it.
        // The watch body carried no conditions, so the edge's `new` list was
        // injected into the event body before the monitor saw it.
        let patches = patches(&fake);
        assert_eq!(patches.len(), 1, "{patches:#?}");
        assert!(
            patches[0].path.contains("aiperfjobs/ajob"),
            "the parent is patched: {}",
            patches[0].path
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_monitor_sees_the_bodys_own_failed_conditions() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            "ns",
            "ajob",
            job_body(),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        let mut jobset = trusted_job_jobset();
        jobset["status"] = json!({"conditions": [failed_condition("from the body")],
                                  "replicatedJobsStatus": [{"name": "controller", "failed": 1}]});
        conditions_call(
            &ctx,
            &events,
            jobset,
            Some(json!([])),
            Some(json!([failed_condition("from the watch")])),
        )
        .await
        .expect("the failure is handled");

        // A body that already carries the Failed condition is handed to the
        // monitor unmodified, so the message it acts on is the body's own.
        let patches = patches(&fake);
        assert_eq!(patches.len(), 1, "{patches:#?}");
        let rendered = patches[0].body.to_string();
        assert!(
            rendered.contains("from the body"),
            "the body's own condition drives the patch: {rendered}"
        );
        assert!(
            !rendered.contains("from the watch"),
            "the watch's replacement condition is not used: {rendered}"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn untrusted_or_missing_parents_are_never_patched() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            "ns",
            "ajob",
            job_body(),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        // Label spoof: the app label without the owner tuple.
        let mut spoofed = trusted_job_jobset();
        spoofed["metadata"]["ownerReferences"] = json!([]);
        conditions_call(
            &ctx,
            &events,
            spoofed,
            Some(json!([])),
            Some(json!([failed_condition("boom")])),
        )
        .await
        .expect("no dispatch");

        // The parent is gone.
        let fake2 = FakeKube::start().await;
        let tmp2 = tempfile::tempdir().expect("tmp");
        let ctx2 = harness::context(fake2.client(), tmp2.path());
        let events2 = harness::Events::start(ctx2.clock());
        conditions_call(
            &ctx2,
            &events2,
            trusted_job_jobset(),
            Some(json!([])),
            Some(json!([failed_condition("boom")])),
        )
        .await
        .expect("no dispatch for a deleted parent");

        assert!(patches(&fake).is_empty(), "nothing was patched");

        // An unprefixed JobSet name never reaches the apiserver.
        let fake3 = FakeKube::start().await;
        let tmp3 = tempfile::tempdir().expect("tmp");
        let ctx3 = harness::context(fake3.client(), tmp3.path());
        let events3 = harness::Events::start(ctx3.clock());
        let mut unprefixed = trusted_job_jobset();
        unprefixed["metadata"]["name"] = json!("kubeflow-ajob");
        conditions_call(
            &ctx3,
            &events3,
            unprefixed,
            Some(json!([])),
            Some(json!([failed_condition("boom")])),
        )
        .await
        .expect("ok");
        assert!(
            fake3.requests().is_empty(),
            "an unprefixed JobSet name is skipped before any lookup"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn progress_reaches_the_monitor_only_for_a_trusted_aiperfjob_parent() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            "ns",
            "ajob",
            job_body(),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        async fn progress(
            ctx: &aiperf_kube::operator::handlers::HandlerContext,
            events: &harness::Events,
            jobset: Value,
        ) -> aiperf_kube::operator::engine::handler::HandlerOutcome {
            let (args, _patch) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                jobset,
                None,
                None,
                &events.sink,
                ctx.clock(),
                None,
            );
            jobset_terminal::handle_jobset_progress(ctx, args).await
        }

        // A sweep-owned JobSet is never looked up as an AIPerfJob parent.
        progress(&ctx, &events, trusted_sweep_jobset())
            .await
            .expect("no dispatch");
        assert!(patches(&fake).is_empty());
        assert!(
            fake.requests().is_empty(),
            "the sweep controller kind short-circuits before any lookup"
        );

        progress(&ctx, &events, trusted_job_jobset())
            .await
            .expect("the progress event is handled");
        // The monitor owns the write and only writes once a worker projection
        // is available; what this asserts is that the dispatch reached it, so
        // the observable is the ownership chain it walks to find the parent.
        assert!(
            fake.requests()
                .iter()
                .any(|request| request.path.contains("aiperfjobs/ajob")),
            "the parent was resolved: {:#?}",
            fake.requests()
                .iter()
                .map(|request| request.path.clone())
                .collect::<Vec<_>>()
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn progress_patches_group_readiness_and_only_known_process_capacity() {
    harness::run_local(async {
        for (total_workers, groups) in [(500, 10), (2000, 10), (25, 3)] {
            for ready_groups in [0, groups / 2, groups] {
                let fake = FakeKube::start().await;
                let mut body = job_body();
                body["spec"] = json!({"benchmark": {"runtime": {
                    "workers": total_workers, "workerGroups": groups,
                }}});
                // A stale packing-factor estimate must be removed when the
                // exact ready capacity is not observable from group counts.
                body["status"]["workers"] = json!({"ready": 100, "total": total_workers});
                fake.insert(
                    "aiperf.nvidia.com",
                    "v1alpha1",
                    "aiperfjobs",
                    "ns",
                    "ajob",
                    body,
                );
                let tmp = tempfile::tempdir().expect("tmp");
                let ctx = harness::context(fake.client(), tmp.path());
                let events = harness::Events::start(ctx.clock());
                let mut jobset = trusted_job_jobset();
                jobset["spec"] = json!({"replicatedJobs": [
                    {"name": "controller", "replicas": 1},
                    {"name": "workers", "replicas": groups},
                ]});
                jobset["status"] = json!({"replicatedJobsStatus": [
                    {"name": "controller", "ready": 1, "active": 1},
                    {"name": "workers", "ready": ready_groups, "active": groups},
                ]});
                let (args, _patch) = harness::args(
                    HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                    jobset,
                    None,
                    None,
                    &events.sink,
                    ctx.clock(),
                    None,
                );
                jobset_terminal::handle_jobset_progress(&ctx, args)
                    .await
                    .expect("progress handled");
                let stored = fake
                    .get(&(
                        "aiperf.nvidia.com".into(),
                        "v1alpha1".into(),
                        "aiperfjobs".into(),
                        "ns".into(),
                        "ajob".into(),
                    ))
                    .expect("parent");
                let condition = stored["status"]["conditions"]
                    .as_array()
                    .expect("conditions")
                    .iter()
                    .find(|condition| condition["type"] == "WorkersReady")
                    .expect("readiness");
                assert_eq!(
                    condition["status"],
                    json!(if ready_groups == groups {
                        "True"
                    } else {
                        "False"
                    })
                );
                assert_eq!(
                    condition["message"],
                    json!(format!("{ready_groups} of {groups} worker pod(s) ready"))
                );
                if total_workers % groups != 0 && ready_groups > 0 && ready_groups < groups {
                    assert!(
                        stored["status"]["workers"].get("ready").is_none(),
                        "unknown capacity is absent, not zero or a stale estimate"
                    );
                } else {
                    let ready_capacity = if ready_groups == groups {
                        total_workers
                    } else {
                        ready_groups * (total_workers / groups)
                    };
                    assert_eq!(stored["status"]["workers"]["ready"], json!(ready_capacity));
                }
                assert_eq!(stored["status"]["workers"]["total"], json!(total_workers));
                assert_eq!(patches(&fake).len(), 1, "one fenced status patch");
            }
        }
    })
    .await;
}
