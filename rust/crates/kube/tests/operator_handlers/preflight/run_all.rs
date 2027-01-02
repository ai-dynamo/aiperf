// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full `run_preflight` report-contract suites: the tier orchestration over
//! the real client and the exact strings the create handler builds from the
//! report.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_kube::operator::handlers::preflight::run_preflight;
use serde_json::json;

use crate::fixture::Fixture;
use crate::mock_apiserver::{Mock, Response, list_response};

/// A mock answering every call the all-default fixture's 20 checks make.
fn happy_mock() -> Mock {
    Mock::new(vec![
        (
            "GET",
            "/version",
            Response::Json(json!({
                "major": "1",
                "minor": "28",
                "gitVersion": "v1.28.3",
                "gitCommit": "x",
                "gitTreeDirty": false,
                "buildDate": "2026-01-01T00:00:00Z",
                "goVersion": "go1.24",
                "compiler": "gc",
                "platform": "linux/amd64",
            })),
        ),
        (
            "GET",
            "/apis/jobset.x-k8s.io/v1alpha2/jobsets",
            Response::Json(list_response(vec![])),
        ),
        (
            "POST",
            "/apis/authorization.k8s.io/v1/selfsubjectaccessreviews",
            Response::Json(json!({
                "apiVersion": "authorization.k8s.io/v1",
                "kind": "SelfSubjectAccessReview",
                "status": {"allowed": true},
            })),
        ),
        (
            "GET",
            "/apis/apps/v1/namespaces/jobset-system/deployments",
            Response::Json(list_response(vec![json!({
                "metadata": {"name": "jobset-controller", "namespace": "jobset-system"},
                "status": {"readyReplicas": 1},
            })])),
        ),
        ("GET", "/api/v1/nodes", {
            Response::Json(list_response(vec![json!({
                "metadata": {"name": "n"},
                "spec": {},
                "status": {
                    "conditions": [{"type": "Ready", "status": "True"}],
                    "allocatable": {"cpu": "16", "memory": "64Gi"},
                },
            })]))
        }),
        ("GET", "/api/v1/pods", Response::Json(list_response(vec![]))),
        (
            "GET",
            "/api/v1/namespaces/test-ns/resourcequotas",
            Response::Json(list_response(vec![])),
        ),
        (
            "GET",
            "/apis/networking.k8s.io/v1/namespaces/test-ns/networkpolicies",
            Response::Json(list_response(vec![])),
        ),
        (
            "GET",
            "/apis/kueue.x-k8s.io/v1beta1/namespaces/test-ns/localqueues/gpu-q",
            Response::Json(json!({
                "apiVersion": "kueue.x-k8s.io/v1beta1",
                "kind": "LocalQueue",
                "metadata": {"name": "gpu-q", "namespace": "test-ns"},
            })),
        ),
        (
            "GET",
            "/apis/apps/v1/namespaces/kube-system/deployments",
            Response::Json(list_response(vec![json!({
                "metadata": {"name": "coredns", "namespace": "kube-system"},
                "status": {"readyReplicas": 2},
            })])),
        ),
        (
            "GET",
            "/api/v1/namespaces/test-ns",
            Response::Json(json!({"metadata": {"name": "test-ns"}})),
        ),
    ])
}

/// The happy path: all twenty checks report, the blocking tiers run first
/// in order, and the report feeds the create handler's condition strings.
#[tokio::test(flavor = "current_thread")]
async fn run_preflight_all_pass_report_contract() {
    let mut fixture = Fixture::default();
    fixture.scheduling.queue_name = Some("gpu-q".to_owned());
    let jobset = fixture.jobset.clone();
    let mock = happy_mock().with_responder(Arc::new(move |_method, path, _query, _body| {
        (path == "/apis/jobset.x-k8s.io/v1alpha2/namespaces/test-ns/jobsets")
            .then(|| Response::Json(jobset.clone()))
    }));
    let client = mock.client();

    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let report = run_preflight(
        &client,
        clock,
        1_700_000_000_000_000_000,
        None,
        fixture.request(),
        Duration::from_secs(30),
    )
    .await
    .expect("preflight reports in-band");

    assert!(report.passed());
    assert_eq!(report.checks.len(), 20);
    // The blocking tiers land first, in execution order.
    let names: Vec<&str> = report.checks.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names[..3],
        ["Kubernetes Version", "JobSet CRD", "RBAC Permissions"]
    );
    // Every dispatched check is timed; none failed.
    assert!(report.checks.iter().all(|c| c.duration_ms.is_some()));
    assert_eq!(
        report
            .checks
            .iter()
            .find(|check| check.name == "Remote Datasets")
            .unwrap()
            .status,
        aiperf_kube::operator::handlers::preflight::CheckStatus::Skip
    );
    assert_eq!(report.failures().count(), 0);
    assert_eq!(report.warnings().count(), 0);

    // The PreflightPassed condition message.
    assert_eq!(
        format!("All {} K8s pre-flight checks passed", report.checks.len()),
        "All 20 K8s pre-flight checks passed"
    );
    // The preflight_passed event message.
    assert_eq!(
        format!("All {} pre-flight checks passed", report.checks.len()),
        "All 20 pre-flight checks passed"
    );
}

/// A blocking-tier failure short-circuits the run, and the failure partition
/// feeds the `"; ".join(f"{name}: {message}")` condition text.
#[tokio::test(flavor = "current_thread")]
async fn run_preflight_blocking_failure_contract() {
    let fixture = Fixture::default();
    let mock = Mock::new(vec![
        (
            "GET",
            "/version",
            Response::Json(json!({
                "major": "1",
                "minor": "28",
                "gitVersion": "v1.28.3",
                "gitCommit": "x",
                "gitTreeDirty": false,
                "buildDate": "2026-01-01T00:00:00Z",
                "goVersion": "go1.24",
                "compiler": "gc",
                "platform": "linux/amd64",
            })),
        ),
        (
            "GET",
            "/apis/jobset.x-k8s.io/v1alpha2/jobsets",
            Response::status(
                404,
                "NotFound",
                "the server could not find the requested resource",
            ),
        ),
    ]);
    let client = mock.client();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let report = run_preflight(
        &client,
        clock,
        1_700_000_000_000_000_000,
        None,
        fixture.request(),
        Duration::from_secs(30),
    )
    .await
    .expect("preflight reports in-band");

    assert!(!report.passed());
    assert_eq!(report.checks.len(), 2);
    let error = report
        .failures()
        .map(|check| format!("{}: {}", check.name, check.message))
        .collect::<Vec<_>>()
        .join("; ");
    assert_eq!(
        error,
        "JobSet CRD: JobSet CRD not found. Install JobSet: kubectl apply --server-side -f https://github.com/kubernetes-sigs/jobset/releases/latest/download/manifests.yaml"
    );
}

/// A transient apiserver error inside the dry-run check lands as a WARN via
/// the dispatcher, so the report still passes; the warnings partition feeds
/// the `PreflightHasWarnings` condition and the `preflight_warning` events.
#[tokio::test(flavor = "current_thread")]
async fn run_preflight_transient_dry_run_warns() {
    let mut fixture = Fixture::default();
    fixture.scheduling.queue_name = Some("gpu-q".to_owned());
    let mock = happy_mock().with_responder(Arc::new(move |_method, path, _query, _body| {
        (path == "/apis/jobset.x-k8s.io/v1alpha2/namespaces/test-ns/jobsets")
            .then(|| Response::status(503, "ServiceUnavailable", "boom"))
    }));
    let client = mock.client();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let report = run_preflight(
        &client,
        clock,
        1_700_000_000_000_000_000,
        None,
        fixture.request(),
        Duration::from_secs(30),
    )
    .await
    .expect("preflight reports in-band");

    assert!(report.passed());
    assert_eq!(report.checks.len(), 20);
    let warnings: Vec<_> = report.warnings().collect();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].name, "Dry Run");
    assert!(
        warnings[0]
            .message
            .starts_with("Check failed with error: ApiError: boom: ServiceUnavailable"),
        "{}",
        warnings[0].message
    );
    // The warnings summary and per-warning event strings the handler builds.
    let summary = warnings
        .iter()
        .map(|check| format!("{}: {}", check.name, check.message))
        .collect::<Vec<_>>()
        .join("; ");
    let condition = format!(
        "{} check(s) produced warnings: {:.512}",
        warnings.len(),
        summary
    );
    assert!(condition.starts_with("1 check(s) produced warnings: Dry Run: Check failed"));
    let event = format!(
        "Pre-flight warning [{}]: {}",
        warnings[0].name, warnings[0].message
    );
    assert!(event.starts_with("Pre-flight warning [Dry Run]: Check failed"));
}
