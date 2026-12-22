// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-check behavior against the scripted in-process apiserver.
//!
//! These port the adversarial cases of the Python operator's preflight
//! tests to the real `kube::Client` request/response path: the
//! exact names, statuses, messages, and hints are the user-visible contract.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::clock::RealClock;
use aiperf_kube::operator::handlers::preflight::{CheckStatus, is_transient};
use aiperf_kube::operator::objects::jobset::ResourceMode;
use serde_json::{Value, json};

use crate::fixture::Fixture;
use crate::mock_apiserver::{Mock, Responder, Response, list_response};

/// The canned `/version` payload.
fn version_info(major: &str, minor: &str, git_version: &str) -> Value {
    json!({
        "major": major,
        "minor": minor,
        "gitVersion": git_version,
        "gitCommit": "x",
        "gitTreeDirty": false,
        "buildDate": "2026-01-01T00:00:00Z",
        "goVersion": "go1.24",
        "compiler": "gc",
        "platform": "linux/amd64",
    })
}

/// A one-node list with the given allocatable and no taints, Ready.
fn node_list(cpu: &str, memory: &str) -> Value {
    list_response(vec![json!({
        "metadata": {"name": "n"},
        "spec": {},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"cpu": cpu, "memory": memory},
        },
    })])
}

/// A `SelfSubjectAccessReview` answer with the given verdict.
fn ssar(allowed: bool) -> Value {
    json!({
        "apiVersion": "authorization.k8s.io/v1",
        "kind": "SelfSubjectAccessReview",
        "status": {"allowed": allowed},
    })
}

/// The JobSet CRD coordinates used by the dynamic calls.
const JOBSET_LIST: &str = "/apis/jobset.x-k8s.io/v1alpha2/jobsets";
/// The namespaced JobSet create path.
const JOBSET_CREATE: &str = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/test-ns/jobsets";
/// The SelfSubjectAccessReview create path.
const SSAR_CREATE: &str = "/apis/authorization.k8s.io/v1/selfsubjectaccessreviews";

/// Version parse and the exact pass/fail messages.
#[tokio::test(flavor = "current_thread")]
async fn kubernetes_version_verdicts() {
    for (body, status, message) in [
        (
            version_info("1", "28", "v1.28.3"),
            CheckStatus::Pass,
            "Kubernetes v1.28.3 (>= 1.24 required)".to_owned(),
        ),
        // A `+`-suffixed minor parses as its digits.
        (
            version_info("1", "24+", "v1.24.17-gke.1"),
            CheckStatus::Pass,
            "Kubernetes v1.24.17-gke.1 (>= 1.24 required)".to_owned(),
        ),
        (
            version_info("1", "23", "v1.23.9"),
            CheckStatus::Fail,
            "Kubernetes v1.23.9 is below minimum 1.24. Upgrade your cluster to 1.24+.".to_owned(),
        ),
    ] {
        let mock = Mock::new(vec![("GET", "/version", Response::Json(body))]);
        let fixture = Fixture::default();
        let result = fixture
            .checker(&mock.client())
            .check_kubernetes_version()
            .await
            .unwrap();
        assert_eq!(result.name, "Kubernetes Version");
        assert_eq!(result.status, status);
        assert_eq!(result.message, message);
    }
}

/// Server metrics uses native sidecar failure isolation, which requires 1.29.
#[tokio::test(flavor = "current_thread")]
async fn kubernetes_version_requires_129_for_server_metrics() {
    for (minor, git_version, status, message) in [
        (
            "28",
            "v1.28.3",
            CheckStatus::Fail,
            "Kubernetes v1.28.3 is below minimum 1.29. Upgrade your cluster to 1.29+ or set serverMetrics.enabled=false to run without native server-metrics sidecars.",
        ),
        (
            "29+",
            "v1.29.0-gke.1",
            CheckStatus::Pass,
            "Kubernetes v1.29.0-gke.1 (>= 1.29 required)",
        ),
    ] {
        let mock = Mock::new(vec![(
            "GET",
            "/version",
            Response::Json(version_info("1", minor, git_version)),
        )]);
        let fixture = Fixture {
            server_metrics_enabled: true,
            ..Default::default()
        };
        let result = fixture
            .checker(&mock.client())
            .check_kubernetes_version()
            .await
            .unwrap();
        assert_eq!(result.status, status);
        assert_eq!(result.message, message);
    }
}

/// CRD presence, the 404 hint, and the HTTP-status
/// failure text.
#[tokio::test(flavor = "current_thread")]
async fn jobset_crd_verdicts() {
    let mock = Mock::new(vec![(
        "GET",
        JOBSET_LIST,
        Response::Json(list_response(vec![])),
    )]);
    let fixture = Fixture::default();
    let checker = fixture.checker(&mock.client());
    let result = checker.check_jobset_crd().await.unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "JobSet CRD (jobset.x-k8s.io/v1alpha2) installed"
    );
    {
        let recorded = mock.recorded.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].query.get("limit"), Some(&"1".to_owned()));
    }

    let mock = Mock::new(vec![(
        "GET",
        JOBSET_LIST,
        Response::status(
            404,
            "NotFound",
            "the server could not find the requested resource",
        ),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_jobset_crd().await.unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "JobSet CRD not found. Install JobSet: kubectl apply --server-side -f https://github.com/kubernetes-sigs/jobset/releases/latest/download/manifests.yaml"
    );

    let mock = Mock::new(vec![(
        "GET",
        JOBSET_LIST,
        Response::status(500, "InternalError", "boom"),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_jobset_crd().await.unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(result.message, "Error checking JobSet CRD: HTTP 500");
}

/// The RBAC probe: request shape,
/// denial message, and the status-less-review transient path.
#[tokio::test(flavor = "current_thread")]
async fn rbac_permissions_verdicts() {
    // All allowed: one PASS naming the full permission count, and the
    // request body carries the group only when non-empty.
    let mock = Mock::new(vec![("POST", SSAR_CREATE, Response::Json(ssar(true)))]);
    let fixture = Fixture::default();
    let checker = fixture.checker(&mock.client());
    let result = checker.check_rbac_permissions().await.unwrap();
    assert_eq!(result.name, "RBAC Permissions");
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "All 15 required permissions granted");
    {
        let recorded = mock.recorded.lock().unwrap();
        assert_eq!(recorded.len(), 15);
        let first = recorded[0].body.as_ref().unwrap();
        let attributes = &first["spec"]["resourceAttributes"];
        assert_eq!(attributes["verb"], "create");
        assert_eq!(attributes["resource"], "configmaps");
        assert_eq!(attributes["namespace"], "test-ns");
        // `group=group or None` — the field is absent for core resources.
        assert!(attributes.get("group").is_none() || attributes["group"].is_null());
        let jobsets = recorded
            .iter()
            .find(|r| {
                r.body.as_ref().unwrap()["spec"]["resourceAttributes"]["resource"] == "jobsets"
            })
            .unwrap();
        assert_eq!(
            jobsets.body.as_ref().unwrap()["spec"]["resourceAttributes"]["group"],
            "jobset.x-k8s.io"
        );
    }

    // One denial: FAIL listing it in permission order.
    let deny = Arc::new(
        |_method: &str, _path: &str, _query: &BTreeMap<String, String>, body: Option<&Value>| {
            let attributes = &body.unwrap()["spec"]["resourceAttributes"];
            let allowed =
                !(attributes["verb"] == "delete" && attributes["resource"] == "configmaps");
            Some(Response::Json(ssar(allowed)))
        },
    );
    let mock = Mock::new(vec![]).with_responder(deny);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_rbac_permissions().await.unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Missing 1 RBAC permission(s): delete configmaps. Grant permissions in namespace 'test-ns'."
    );

    // A status-less review is the synthetic 500: every permission lands in
    // the transient list with the embedded ApiException spelling.
    let mock = Mock::new(vec![(
        "POST",
        SSAR_CREATE,
        Response::Json(json!({
            "apiVersion": "authorization.k8s.io/v1",
            "kind": "SelfSubjectAccessReview",
        })),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_rbac_permissions().await.unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Could not verify 15 permission(s) due to transient apiserver errors: ")
    );
    assert!(
        result.message.contains(
            "create configmaps (check failed: (500)\nReason: SelfSubjectAccessReview for create configmaps returned no status block; treating as transient apiserver error.\n)"
        ),
        "{}",
        result.message
    );
    assert_eq!(result.message.matches("(check failed:").count(), 15);
}

/// The service-account check.
#[tokio::test(flavor = "current_thread")]
async fn service_account_verdicts() {
    // Unset: SKIP without any apiserver call.
    let mock = Mock::new(vec![]);
    let fixture = Fixture::default();
    let checker = fixture.checker(&mock.client());
    let result = checker.check_service_account().await.unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(result.message, "No custom service account specified");
    assert!(mock.recorded.lock().unwrap().is_empty());

    let fixture = Fixture {
        service_account_name: Some("sa".to_owned()),
        ..Fixture::default()
    };

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/namespaces/test-ns/serviceaccounts/sa",
        Response::Json(json!({"metadata": {"name": "sa", "namespace": "test-ns"}})),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_service_account().await.unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "Service account 'sa' exists");

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/namespaces/test-ns/serviceaccounts/sa",
        Response::status(404, "NotFound", "serviceaccounts \"sa\" not found"),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_service_account().await.unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Service account 'sa' not found in namespace 'test-ns'. Pod creation will fail."
    );
    assert_eq!(
        result.hints,
        ["kubectl create serviceaccount sa -n test-ns"]
    );

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/namespaces/test-ns/serviceaccounts/sa",
        Response::status(403, "Forbidden", "forbidden here"),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_service_account().await.unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Could not verify service account: ApiError: forbidden here: Forbidden (ErrorResponse { status: \"Failure\", message: \"forbidden here\", reason: \"Forbidden\", code: 403 })"
    );
}

/// The API-server dry-run check,
/// including the transient-classification table.
#[tokio::test(flavor = "current_thread")]
async fn dry_run_verdicts() {
    // An accepted POST yields PASS, and the request carries dryRun=All.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![(
        "POST",
        JOBSET_CREATE,
        Response::Json(fixture.jobset.clone()),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_dry_run().await.unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Server dry-run accepted the JobSet manifest"
    );
    {
        let recorded = mock.recorded.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].query.get("dryRun"), Some(&"All".to_owned()));
        assert_eq!(recorded[0].path, JOBSET_CREATE);
        assert_eq!(recorded[0].body.as_ref().unwrap()["kind"], json!("JobSet"));
    }

    // A 4xx manifest rejection yields FAIL with the Status body's message.
    let mock = Mock::new(vec![(
        "POST",
        JOBSET_CREATE,
        Response::status(400, "Invalid", "admission webhook denied the request"),
    )]);
    let checker = fixture.checker(&mock.client());
    let result = checker.check_dry_run().await.unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Server dry-run rejected JobSet: admission webhook denied the request. Fix: check OPA/Gatekeeper policies or admission webhooks."
    );

    // `TestDryRunTransientClassification`: 5xx/429 propagate for the
    // dispatcher's transient classification; 422/403 stay in-band as FAIL.
    for (code, expected_transient) in [(503, true), (429, true)] {
        let mock = Mock::new(vec![(
            "POST",
            JOBSET_CREATE,
            Response::status(code, "Reason", "boom"),
        )]);
        let checker = fixture.checker(&mock.client());
        let error = checker.check_dry_run().await.unwrap_err();
        assert_eq!(is_transient(&error), expected_transient, "status {code}");
    }
    for code in [422, 403] {
        let mock = Mock::new(vec![(
            "POST",
            JOBSET_CREATE,
            Response::status(code, "Reason", "boom"),
        )]);
        let checker = fixture.checker(&mock.client());
        let result = checker.check_dry_run().await.unwrap();
        assert_eq!(result.status, CheckStatus::Fail, "status {code}");
        assert_eq!(
            result.message,
            "Server dry-run rejected JobSet: boom. Fix: check OPA/Gatekeeper policies or admission webhooks."
        );
    }
}

/// The JobSet controller check.
#[tokio::test(flavor = "current_thread")]
async fn jobset_controller_verdicts() {
    let deployment = |name: &str, ready: i32| {
        json!({
            "metadata": {"name": name, "namespace": "jobset-system"},
            "status": {"readyReplicas": ready},
        })
    };
    let path = "/apis/apps/v1/namespaces/jobset-system/deployments";
    let fixture = Fixture::default();

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![deployment("jobset-controller", 1)])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_jobset_controller()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "JobSet controller is running");

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![deployment("jobset-controller", 0)])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_jobset_controller()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "JobSet controller found but not ready");
    assert_eq!(result.hints, ["Check: kubectl get pods -n jobset-system"]);

    let mock = Mock::new(vec![("GET", path, Response::Json(list_response(vec![])))]);
    let result = fixture
        .checker(&mock.client())
        .check_jobset_controller()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "JobSet controller not found in jobset-system namespace"
    );

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_jobset_controller()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(
        result.message,
        "Cannot check jobset-system namespace (permission denied)"
    );
}

/// The DNS check, including the label selector.
#[tokio::test(flavor = "current_thread")]
async fn dns_verdicts() {
    let path = "/apis/apps/v1/namespaces/kube-system/deployments";
    let fixture = Fixture::default();

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![json!({
            "metadata": {"name": "coredns", "namespace": "kube-system"},
            "status": {"readyReplicas": 2},
        })])),
    )]);
    let result = fixture.checker(&mock.client()).check_dns().await.unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "CoreDNS is running");
    {
        let recorded = mock.recorded.lock().unwrap();
        assert_eq!(
            recorded[0].query.get("labelSelector"),
            Some(&"k8s-app=kube-dns".to_owned())
        );
    }

    let mock = Mock::new(vec![("GET", path, Response::Json(list_response(vec![])))]);
    let result = fixture.checker(&mock.client()).check_dns().await.unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "CoreDNS not found in kube-system");

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture.checker(&mock.client()).check_dns().await.unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(
        result.message,
        "Cannot check kube-system namespace (permission denied)"
    );
}

/// The network-policy check.
#[tokio::test(flavor = "current_thread")]
async fn network_policies_verdicts() {
    let path = "/apis/networking.k8s.io/v1/namespaces/test-ns/networkpolicies";
    let fixture = Fixture::default();

    let mock = Mock::new(vec![("GET", path, Response::Json(list_response(vec![])))]);
    let result = fixture
        .checker(&mock.client())
        .check_network_policies()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "No network policies found (unrestricted)");

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![
            json!({"metadata": {"name": "deny-all"}}),
            json!({"metadata": {"name": "web-only"}}),
        ])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_network_policies()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Found 2 network policy(ies): deny-all, web-only. Ensure pod-to-pod communication is allowed."
    );

    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_network_policies()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(
        result.message,
        "Cannot check network policies (permission denied)"
    );
}

/// The Kueue queue check: explicit queue, installed
/// detection, and the namespace default-queue annotation.
#[tokio::test(flavor = "current_thread")]
async fn kueue_queue_verdicts() {
    let queue_path = "/apis/kueue.x-k8s.io/v1beta1/namespaces/test-ns/localqueues/gpu-q";
    let list_path = "/apis/kueue.x-k8s.io/v1beta1/namespaces/test-ns/localqueues";
    let namespace_path = "/api/v1/namespaces/test-ns";

    let mut fixture = Fixture::default();
    fixture.scheduling.queue_name = Some("gpu-q".to_owned());

    // Queue exists.
    let mock = Mock::new(vec![(
        "GET",
        queue_path,
        Response::Json(json!({
            "apiVersion": "kueue.x-k8s.io/v1beta1",
            "kind": "LocalQueue",
            "metadata": {"name": "gpu-q", "namespace": "test-ns"},
        })),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "Kueue LocalQueue 'gpu-q' exists");

    // Queue missing and Kueue not installed: fail closed naming Kueue.
    let mock = Mock::new(vec![
        (
            "GET",
            queue_path,
            Response::status(404, "NotFound", "not found"),
        ),
        (
            "GET",
            list_path,
            Response::status(404, "NotFound", "not found"),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Kueue is not installed, but LocalQueue 'gpu-q' was explicitly requested. Install Kueue or remove scheduling.queueName from spec."
    );

    // Queue missing but Kueue installed: fail naming the queue.
    let mock = Mock::new(vec![
        (
            "GET",
            queue_path,
            Response::status(404, "NotFound", "not found"),
        ),
        ("GET", list_path, Response::Json(list_response(vec![]))),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Kueue LocalQueue 'gpu-q' not found. Create it or remove scheduling.queueName from spec."
    );

    // Non-404 apiserver error on the queue read: WARN with the status code.
    let mock = Mock::new(vec![(
        "GET",
        queue_path,
        Response::status(500, "InternalError", "boom"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "Could not verify Kueue queue: HTTP 500");

    // No authored queue, Kueue not installed: SKIP.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![(
        "GET",
        list_path,
        Response::status(404, "NotFound", "not found"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(result.message, "Kueue not installed (queue check skipped)");

    // No authored queue, Kueue installed, no default annotation: WARN.
    let mock = Mock::new(vec![
        ("GET", list_path, Response::Json(list_response(vec![]))),
        (
            "GET",
            namespace_path,
            Response::Json(json!({"metadata": {"name": "test-ns"}})),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Kueue is installed but no queue configured. Job will bypass gang-scheduling and quota management."
    );
    assert_eq!(
        result.hints,
        [
            "Set scheduling.queueName in the CR spec, or",
            "Annotate the namespace: kubectl annotate namespace test-ns kueue.x-k8s.io/default-queue-name=<queue-name>",
        ]
    );

    // No authored queue, Kueue installed, default annotation present: PASS.
    let mock = Mock::new(vec![
        ("GET", list_path, Response::Json(list_response(vec![]))),
        (
            "GET",
            namespace_path,
            Response::Json(json!({
                "metadata": {
                    "name": "test-ns",
                    "annotations": {"kueue.x-k8s.io/default-queue-name": "default"},
                }
            })),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_kueue_queue()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "No explicit queue specified but namespace has kueue.x-k8s.io/default-queue-name annotation"
    );
}

/// The Pod Security Admission check.
#[tokio::test(flavor = "current_thread")]
async fn pod_security_admission_verdicts() {
    let namespace_path = "/api/v1/namespaces/test-ns";
    let namespace_with = |labels: Value| json!({"metadata": {"name": "test-ns", "labels": labels}});
    let fixture = Fixture::default();

    let mock = Mock::new(vec![(
        "GET",
        namespace_path,
        Response::Json(json!({"metadata": {"name": "test-ns"}})),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_pod_security_admission()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "No PSA enforcement label on namespace");

    let mock = Mock::new(vec![(
        "GET",
        namespace_path,
        Response::Json(namespace_with(
            json!({"pod-security.kubernetes.io/enforce": "baseline"}),
        )),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_pod_security_admission()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "PSA enforce level 'baseline' is compatible");

    let mock = Mock::new(vec![(
        "GET",
        namespace_path,
        Response::Json(namespace_with(
            json!({"pod-security.kubernetes.io/enforce": "restricted"}),
        )),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_pod_security_admission()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "PSA enforce level 'restricted' is set; the AIPerf pod template has not been verified against all restricted constraints (runAsNonRoot, allowPrivilegeEscalation, seccompProfile, host paths)."
    );
    assert_eq!(
        result.hints,
        [
            "Confirm the controller/worker pod templates set runAsNonRoot=true, allowPrivilegeEscalation=false, seccompProfile.type=RuntimeDefault, and drop ALL capabilities, or relax the namespace PSA level."
        ]
    );

    let mock = Mock::new(vec![(
        "GET",
        namespace_path,
        Response::Json(namespace_with(
            json!({"pod-security.kubernetes.io/enforce": "weird"}),
        )),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_pod_security_admission()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "Unknown PSA enforce level 'weird'");

    let mock = Mock::new(vec![(
        "GET",
        namespace_path,
        Response::status(404, "NotFound", "namespaces \"test-ns\" not found"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_pod_security_admission()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "Namespace 'test-ns' not found");
}

/// Aggregate capacity, with the free/allocatable
/// label switch and the tainted-node exclusion.
#[tokio::test(flavor = "current_thread")]
async fn node_resources_verdicts() {
    let fixture = Fixture::default();

    // One 16/64Gi node, no running pods: PASS with the free label.
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("16", "64Gi")),
        ),
        ("GET", "/api/v1/pods", Response::Json(list_response(vec![]))),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Cluster has sufficient resources (1 schedulable nodes, 16.0 CPU, 64.0Gi free mem)"
    );
    {
        let recorded = mock.recorded.lock().unwrap();
        assert_eq!(
            recorded[1].query.get("fieldSelector"),
            Some(&"status.phase=Running".to_owned())
        );
    }

    // A busy node leaves less than the requirement: WARN with both figures.
    let busy = json!({
        "metadata": {"name": "busy", "namespace": "other"},
        "spec": {
            "nodeName": "n",
            "containers": [{
                "name": "app",
                "resources": {"requests": {"cpu": "15900m", "memory": "63Gi"}},
            }],
        },
    });
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("16", "64Gi")),
        ),
        (
            "GET",
            "/api/v1/pods",
            Response::Json(list_response(vec![busy])),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Cluster may not have enough resources. Need 3.5 CPU, 6.4Gi mem but only 99m CPU, 1.0Gi mem free across 1 schedulable node(s)."
    );
    assert_eq!(
        result.hints,
        ["Reduce worker count or add cluster capacity"]
    );

    // Pod list unavailable: fall back to allocatable and say so.
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("16", "64Gi")),
        ),
        (
            "GET",
            "/api/v1/pods",
            Response::status(403, "Forbidden", "nope"),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Cluster has sufficient resources (1 schedulable nodes, 16.0 CPU, 64.0Gi allocatable mem) (could not list running pods; showing total allocatable, not free)"
    );

    // Every Ready node tainted beyond the tolerations: WARN with the count.
    let tainted = list_response(vec![json!({
        "metadata": {"name": "n"},
        "spec": {"taints": [{"key": "dedicated", "value": "gpu", "effect": "NoSchedule"}]},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"cpu": "16", "memory": "64Gi"},
        },
    })]);
    let mock = Mock::new(vec![
        ("GET", "/api/v1/nodes", Response::Json(tainted)),
        ("GET", "/api/v1/pods", Response::Json(list_response(vec![]))),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "No Ready, schedulable nodes available (1 tainted node(s) excluded)"
    );
    assert_eq!(
        result.hints,
        [
            "Add tolerations or untaint nodes",
            "Check node Ready condition"
        ]
    );

    // No nodes at all.
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::Json(list_response(vec![])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "No nodes found in cluster");

    // Node list denied: WARN embedding the apiserver error.
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Could not check node resources: ApiError: nope: Forbidden"),
        "{}",
        result.message
    );

    // `resourceMode: none` skips without any apiserver call.
    let fixture = Fixture {
        resource_mode: ResourceMode::None,
        ..Fixture::default()
    };
    let mock = Mock::new(vec![]);
    let checker = fixture.checker(&mock.client());
    for result in [
        checker.check_node_resources().await.unwrap(),
        checker.check_per_node_schedulability().await.unwrap(),
        checker.check_resource_quotas().await.unwrap(),
        checker.check_memory_estimation().await.unwrap(),
    ] {
        assert_eq!(result.status, CheckStatus::Skip);
        assert_eq!(
            result.message,
            "Skipped because spec.resourceMode=none omits controller/worker CPU and memory requests/limits."
        );
    }
    assert!(mock.recorded.lock().unwrap().is_empty());
}

/// One node list entry with an explicit Ready condition.
fn node_entry(cpu: &str, memory: &str, ready: bool) -> Value {
    json!({
        "metadata": {"name": "n"},
        "spec": {},
        "status": {
            "conditions": [{"type": "Ready", "status": if ready { "True" } else { "False" }}],
            "allocatable": {"cpu": cpu, "memory": memory},
        },
    })
}

/// A responder serving the scripted node-list responses in order; the pods
/// route stays static. Polling past the script's end panics in the mock.
fn queued_nodes(
    queue: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<Response>>>,
) -> Responder {
    Arc::new(move |_method, path, _query, _body| {
        (path == "/api/v1/nodes").then(|| {
            queue
                .lock()
                .unwrap()
                .pop_front()
                .expect("strict-mode test scripted fewer node reads than the poll consumed")
        })
    })
}

/// Count of recorded GETs against one path.
fn recorded_gets(mock: &Mock, path: &str) -> usize {
    mock.recorded
        .lock()
        .unwrap()
        .iter()
        .filter(|request| request.method == "GET" && request.path == path)
        .count()
}

/// Strict mode, end to end through the real client: with
/// the window set to zero the shortfall is provable from the first sample,
/// so the check FAILs without polling. The multi-sample window mechanics
/// (endpoint-sampling regression, window-edge recovery, exact read counts and
/// virtual times) are covered by the `strict_window` unit suite in
/// `resources.rs`; the scripted apiserver's tower buffer needs a really-driven
/// Tokio runtime, so the sleeping variants below use a `RealClock` with a
/// sub-second window inside `#[tokio::test]` instead of `drive_sim_body`.
#[tokio::test(flavor = "current_thread")]
async fn strict_provable_shortfall_fails_without_polling_at_zero_window() {
    let fixture = Fixture {
        strict_resources: true,
        strict_confirm_seconds: 0.0,
        ..Fixture::default()
    };
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("1", "1Gi")),
        ),
        ("GET", "/api/v1/pods", Response::Json(list_response(vec![]))),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();

    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Cluster cannot fit this benchmark (no sample across a 0s observation window could fit it). Need 3.5 CPU, 6.4Gi mem but only 1.0 CPU, 1.0Gi mem allocatable across 1 schedulable node(s). Failing fast because AIPERF_PREFLIGHT_STRICT_RESOURCES=true."
    );
    assert_eq!(
        result.hints,
        [
            "Reduce worker count or add cluster capacity",
            "Unset AIPERF_PREFLIGHT_STRICT_RESOURCES to only warn"
        ]
    );
    // One initial read plus the single (window-edge) confirmation sample.
    assert_eq!(recorded_gets(&mock, "/api/v1/nodes"), 2);
}

/// The CI CPU floor oscillates (kubelet re-asserts real capacity between
/// reconciler passes): a preflight that samples the reverted window must
/// poll and succeed once the floor is restored, not permanently fail the
/// job on a stale snapshot. Real clock: the poll sleeps 60ms between the
/// low samples.
#[tokio::test(flavor = "current_thread")]
async fn strict_low_snapshot_then_floor_restored_does_not_fail() {
    let fixture = Fixture {
        strict_resources: true,
        strict_confirm_seconds: 0.06,
        ..Fixture::default()
    };
    let queue = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from([
        // Initial read and first window sample: reverted floor. Second
        // window sample: floor restored.
        Response::Json(list_response(vec![node_entry("1", "1Gi", true)])),
        Response::Json(list_response(vec![node_entry("1", "1Gi", true)])),
        Response::Json(list_response(vec![node_entry("32", "32Gi", true)])),
    ])));
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/pods",
        Response::Json(list_response(vec![])),
    )])
    .with_responder(queued_nodes(queue));
    let checker = fixture.checker_with_dyn_clock(&mock.client(), RealClock::new());

    let result = checker.check_node_resources().await.unwrap();

    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Cluster has sufficient resources (1 schedulable nodes, 32.0 CPU, 32.0Gi free mem)"
    );
    assert_eq!(
        recorded_gets(&mock, "/api/v1/nodes"),
        3,
        "strict mode must poll the window, not just sample its endpoints"
    );
}

/// If the node list cannot be read during the window, the shortfall is not
/// provable — fall back to the WARN path with the original totals.
#[tokio::test(flavor = "current_thread")]
async fn strict_window_read_error_falls_back_to_warn() {
    let fixture = Fixture {
        strict_resources: true,
        strict_confirm_seconds: 0.05,
        ..Fixture::default()
    };
    let queue = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from([
        Response::Json(list_response(vec![node_entry("1", "1Gi", true)])),
        Response::status(503, "ServiceUnavailable", "boom"),
    ])));
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/pods",
        Response::Json(list_response(vec![])),
    )])
    .with_responder(queued_nodes(queue));
    let checker = fixture.checker_with_dyn_clock(&mock.client(), RealClock::new());

    let result = checker.check_node_resources().await.unwrap();

    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Cluster may not have enough resources."),
        "{}",
        result.message
    );
    assert_eq!(recorded_gets(&mock, "/api/v1/nodes"), 2);
}

/// A node NotReady at the snapshot but Ready at re-check (taints and
/// readiness are transient) must not permanently fail the job.
#[tokio::test(flavor = "current_thread")]
async fn strict_recovering_node_does_not_fail() {
    let fixture = Fixture {
        strict_resources: true,
        ..Fixture::default()
    };
    let queue = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from([
        Response::Json(list_response(vec![node_entry("32", "64Gi", false)])),
        Response::Json(list_response(vec![node_entry("32", "64Gi", true)])),
    ])));
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/pods",
        Response::Json(list_response(vec![])),
    )])
    .with_responder(queued_nodes(queue));
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();

    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(recorded_gets(&mock, "/api/v1/nodes"), 2);
}

/// Without the opt-in the same provable shortfall only WARNs, and the
/// confirmation re-check is not paid for.
#[tokio::test(flavor = "current_thread")]
async fn strict_disabled_provable_shortfall_warns_without_polling() {
    let fixture = Fixture::default(); // strict_resources defaults to false
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("1", "1Gi")),
        ),
        ("GET", "/api/v1/pods", Response::Json(list_response(vec![]))),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();

    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Cluster may not have enough resources."),
        "{}",
        result.message
    );
    assert_eq!(recorded_gets(&mock, "/api/v1/nodes"), 1);
}

/// Allocatable fits the job but running pods booked the node: waiting can
/// help, so even strict mode must WARN rather than FAIL.
#[tokio::test(flavor = "current_thread")]
async fn strict_transient_free_shortfall_still_warns() {
    let fixture = Fixture {
        strict_resources: true,
        ..Fixture::default()
    };
    let busy = json!({
        "metadata": {"name": "busy", "namespace": "other"},
        "spec": {
            "nodeName": "n",
            "containers": [{
                "name": "app",
                "resources": {"requests": {"cpu": "14", "memory": "1Gi"}},
            }],
        },
    });
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("16", "64Gi")),
        ),
        (
            "GET",
            "/api/v1/pods",
            Response::Json(list_response(vec![busy])),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_node_resources()
        .await
        .unwrap();

    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Cluster may not have enough resources."),
        "{}",
        result.message
    );
    assert_eq!(recorded_gets(&mock, "/api/v1/nodes"), 1);
}

/// The nodeSelector check.
#[tokio::test(flavor = "current_thread")]
async fn node_selector_match_verdicts() {
    let mut fixture = Fixture::default();
    fixture
        .pod_template
        .node_selector
        .insert("gpu".to_owned(), "true".to_owned());
    let labeled = list_response(vec![json!({
        "metadata": {"name": "n", "labels": {"gpu": "true"}},
        "spec": {},
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "allocatable": {"cpu": "16", "memory": "64Gi"},
        },
    })]);

    let mock = Mock::new(vec![("GET", "/api/v1/nodes", Response::Json(labeled))]);
    let result = fixture
        .checker(&mock.client())
        .check_node_selector_match()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "1 node(s) match nodeSelector");

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::Json(node_list("16", "64Gi")),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_node_selector_match()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "No node matches nodeSelector {gpu=true}. Label nodes with: kubectl label node <name> gpu=true"
    );

    // No selector: SKIP without any apiserver call.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_node_selector_match()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(result.message, "No nodeSelector specified");
    assert!(mock.recorded.lock().unwrap().is_empty());
}

/// The four-case per-node table plus the structural/free split.
#[tokio::test(flavor = "current_thread")]
async fn per_node_schedulability_verdicts() {
    let fixture = Fixture::default();

    // A node too small to ever hold one pod: structural FAIL.
    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::Json(node_list("100m", "32Mi")),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_per_node_schedulability()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "No single node can fit the largest pod (3.4 CPU, 6.0Gi mem). Add larger nodes or reduce pod resource requirements."
    );

    // Room at the structural level, none once booked pods are counted.
    let busy = json!({
        "metadata": {"name": "busy", "namespace": "other"},
        "spec": {
            "nodeName": "n",
            "containers": [{
                "name": "app",
                "resources": {"requests": {"cpu": "15900m", "memory": "63Gi"}},
            }],
        },
    });
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/nodes",
            Response::Json(node_list("16", "64Gi")),
        ),
        (
            "GET",
            "/api/v1/pods",
            Response::Json(list_response(vec![busy])),
        ),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_per_node_schedulability()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "No node currently has enough free capacity for the largest pod (3.4 CPU, 6.0Gi mem) once already-scheduled pods are accounted for."
    );
    assert_eq!(
        result.hints,
        [
            "Pods will stay Pending until running workloads release capacity",
            "Reduce worker count, free capacity, or add nodes",
        ]
    );

    // Room with an accurate pod list, and with the pod list unavailable.
    for pods in [
        Response::Json(list_response(vec![])),
        Response::status(403, "Forbidden", "nope"),
    ] {
        let mock = Mock::new(vec![
            (
                "GET",
                "/api/v1/nodes",
                Response::Json(node_list("16", "64Gi")),
            ),
            ("GET", "/api/v1/pods", pods),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_per_node_schedulability()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
        assert_eq!(result.message, "At least one node can fit the largest pod");
    }
}

/// The ResourceQuota check.
#[tokio::test(flavor = "current_thread")]
async fn resource_quotas_verdicts() {
    let path = "/api/v1/namespaces/test-ns/resourcequotas";
    let fixture = Fixture::default();

    let mock = Mock::new(vec![("GET", path, Response::Json(list_response(vec![])))]);
    let result = fixture
        .checker(&mock.client())
        .check_resource_quotas()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "No resource quotas configured");

    // num_pods(1) + 1 controller vs a hard cap of 1 pod.
    let quota = json!({
        "metadata": {"name": "q"},
        "spec": {"hard": {"pods": "1"}},
        "status": {"used": {}},
    });
    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![quota])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_resource_quotas()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Benchmark would exceed pods quota: 2 total vs 1 limit. Request a quota increase or reduce worker count."
    );

    let quota = json!({
        "metadata": {"name": "q"},
        "spec": {"hard": {"pods": "10"}},
        "status": {"used": {"pods": "1"}},
    });
    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::Json(list_response(vec![quota])),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_resource_quotas()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Within resource quota limits (1 quota(s) checked)"
    );

    // Only apiserver Status failures degrade inline; transport propagates.
    let mock = Mock::new(vec![(
        "GET",
        path,
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_resource_quotas()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(result.message, "Could not check resource quotas");
}

/// The native memory-estimate check.
#[tokio::test(flavor = "current_thread")]
async fn memory_estimation_verdicts() {
    // Default fixture: peaks 256/3072 MiB under 512Mi/6Gi limits.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_memory_estimation()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Native Config-v2 memory estimate is within rendered JobSet container limits"
    );

    // Worker container without a limit: the estimate is reported with the
    // materializer's own warnings first.
    let mut fixture = Fixture {
        memory_warnings: vec!["native says hi".to_owned()],
        ..Fixture::default()
    };
    fixture.jobset["spec"]["replicatedJobs"][1]["template"]["spec"]["template"]["spec"]["containers"]
        [0]["resources"] = json!({});
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_memory_estimation()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "OOM risk detected: native says hi; Native estimate: worker pod peak is 3072 MiB, but its rendered container has no memory limit."
    );

    // Within 15% of the limit: OOM-risk warning.
    let mut fixture = Fixture::default();
    fixture.jobset["spec"]["replicatedJobs"][1]["template"]["spec"]["template"]["spec"]["containers"]
        [0]["resources"] = json!({"limits": {"memory": "3328Mi"}});
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_memory_estimation()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "OOM risk detected: Native estimate: worker pod peak (3072 MiB) is within 15% of its rendered memory limit (3328 MiB). Risk of OOM kill."
    );

    // Within 15% of a REQUEST with no limit set — the shape `burstable`, the
    // default `resourceMode`, actually renders. The warning must name the
    // request and must not claim a limit or an OOM kill: `burstable` emits
    // requests only *so that* a container can burst past its reservation
    // without being OOM-killed (`operator-objects/src/environment.rs:60-63`).
    let mut fixture = Fixture::default();
    fixture.jobset["spec"]["replicatedJobs"][1]["template"]["spec"]["template"]["spec"]["containers"]
        [0]["resources"] = json!({"requests": {"memory": "3328Mi"}});
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_memory_estimation()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "OOM risk detected: Native estimate: worker pod peak (3072 MiB) is within 15% of its rendered memory request (3328 MiB); no memory limit is set, so the container may exceed its reservation."
    );
}

/// The tolerations check.
#[tokio::test(flavor = "current_thread")]
async fn tolerations_verdicts() {
    // None specified: SKIP without any apiserver call.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_tolerations()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(result.message, "No tolerations specified");
    assert!(mock.recorded.lock().unwrap().is_empty());

    let mut fixture = Fixture::default();
    fixture.pod_template.tolerations = vec![json!({"key": "gpu", "operator": "Exists"})];
    let tainted = |key: &str| {
        list_response(vec![json!({
            "metadata": {"name": "n"},
            "spec": {"taints": [{"key": key, "effect": "NoSchedule"}]},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "16", "memory": "64Gi"},
            },
        })])
    };

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::Json(tainted("gpu")),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_tolerations()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Tainted nodes exist matching configured tolerations"
    );

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::Json(tainted("other")),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_tolerations()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "No nodes have taints matching the specified tolerations. Tolerations may be unnecessary."
    );

    let mock = Mock::new(vec![(
        "GET",
        "/api/v1/nodes",
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_tolerations()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert!(
        result
            .message
            .starts_with("Could not check tolerations: ApiError: nope: Forbidden"),
        "{}",
        result.message
    );
}

/// The secrets check: reference collection, missing
/// objects, permission denial, missing keys, and the transient re-raise.
#[tokio::test(flavor = "current_thread")]
async fn secrets_verdicts() {
    // Nothing referenced: SKIP without any apiserver call.
    let fixture = Fixture::default();
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Skip);
    assert_eq!(result.message, "No secrets referenced");
    assert!(mock.recorded.lock().unwrap().is_empty());

    let secret_path = "/api/v1/namespaces/test-ns/secrets/db";
    let with_env_secret = |optional: bool| {
        let mut fixture = Fixture::default();
        fixture.pod_template.env = vec![json!({
            "name": "PASSWORD",
            "valueFrom": {"secretKeyRef": {"name": "db", "key": "password", "optional": optional}},
        })];
        fixture
    };

    // Required key absent from the secret's data.
    let fixture = with_env_secret(false);
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::Json(json!({"metadata": {"name": "db"}, "data": {}})),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(result.message, "Secret key(s) not found: db/password");

    // The key materializes.
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::Json(json!({"metadata": {"name": "db"}, "data": {"password": "cGFzcw=="}})),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "All 1 secret(s) verified");

    // Required secret missing entirely.
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::status(404, "NotFound", "secrets \"db\" not found"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Secret(s) not found: db. Create with: kubectl create secret -n test-ns"
    );

    // Permission denied is a warning, not a failure.
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::status(403, "Forbidden", "nope"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Cannot verify secret(s): db (permission denied)"
    );

    // An optional-only reference does not fail on a 404.
    let fixture = with_env_secret(true);
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::status(404, "NotFound", "secrets \"db\" not found"),
    )]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(result.message, "All 1 secret(s) verified");

    // A 5xx on the read re-raises for the dispatcher's transient
    // classification (`_classify_secret_read_error`).
    let fixture = with_env_secret(false);
    let mock = Mock::new(vec![(
        "GET",
        secret_path,
        Response::status(503, "ServiceUnavailable", "boom"),
    )]);
    let error = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap_err();
    assert!(is_transient(&error));

    // Insertion order across reference kinds: imagePullSecrets before
    // volumes before env.
    let mut fixture = Fixture::default();
    fixture.pod_template.image_pull_secrets = vec![json!({"name": "pull"})];
    fixture.pod_template.volumes = vec![json!({"name": "cfg", "secret": {"secretName": "vol"}})];
    fixture.pod_template.env = vec![json!({
        "name": "A",
        "valueFrom": {"secretKeyRef": {"name": "env", "key": "k"}},
    })];
    let missing = Response::status(404, "NotFound", "not found");
    let mock = Mock::new(vec![
        (
            "GET",
            "/api/v1/namespaces/test-ns/secrets/pull",
            missing.clone(),
        ),
        (
            "GET",
            "/api/v1/namespaces/test-ns/secrets/vol",
            missing.clone(),
        ),
        ("GET", "/api/v1/namespaces/test-ns/secrets/env", missing),
    ]);
    let result = fixture
        .checker(&mock.client())
        .check_secrets()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(
        result.message,
        "Secret(s) not found: pull, vol, env. Create with: kubectl create secret -n test-ns"
    );
}

/// Image-reference cases beyond the inline
/// composition test.
#[tokio::test(flavor = "current_thread")]
async fn image_reference_verdicts() {
    let fixture = Fixture {
        image: String::new(),
        ..Fixture::default()
    };
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_image_reference()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Fail);
    assert_eq!(result.message, "No container image specified");

    // A private registry with a pull secret is valid.
    let mut fixture = Fixture {
        image: "registry.example.com/team/img:1.0".to_owned(),
        ..Fixture::default()
    };
    fixture.pod_template.image_pull_secrets = vec![json!({"name": "regcred"})];
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_image_reference()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Pass);
    assert_eq!(
        result.message,
        "Image 'registry.example.com/team/img:1.0' reference is valid"
    );

    // A public-registry image with an implicit latest tag warns once.
    let fixture = Fixture {
        image: "python".to_owned(),
        ..Fixture::default()
    };
    let mock = Mock::new(vec![]);
    let result = fixture
        .checker(&mock.client())
        .check_image_reference()
        .await
        .unwrap();
    assert_eq!(result.status, CheckStatus::Warn);
    assert_eq!(
        result.message,
        "Image 'python': Image uses implicit 'latest' tag which may cause inconsistent deployments"
    );
}

/// Restart/re-admission ResourceQuota accounting through exact owner UIDs.
mod quota_restart {
    use aiperf_kube::operator::objects::environment::ManifestEnvironment;
    use aiperf_kube::operator::objects::jobset::AIPerfJobSetSpec;

    use super::*;

    const QUOTAS: &str = "/api/v1/namespaces/test-ns/resourcequotas";
    const JOBSET: &str =
        "/apis/jobset.x-k8s.io/v1alpha2/namespaces/test-ns/jobsets/aiperf-test-job";
    const JOBS: &str = "/apis/batch/v1/namespaces/test-ns/jobs";
    const PODS: &str = "/api/v1/namespaces/test-ns/pods";

    fn owner(api_version: &str, kind: &str, name: &str, uid: &str) -> Value {
        json!({
            "apiVersion": api_version,
            "kind": kind,
            "name": name,
            "uid": uid,
            "controller": true,
        })
    }

    fn typed_list(api_version: &str, kind: &str, items: Vec<Value>) -> Value {
        json!({
            "apiVersion": api_version,
            "kind": kind,
            "metadata": {"resourceVersion": "1"},
            "items": items,
        })
    }

    fn quota_list(items: Vec<Value>) -> Value {
        typed_list("v1", "ResourceQuotaList", items)
    }

    fn job_list(items: Vec<Value>) -> Value {
        typed_list("batch/v1", "JobList", items)
    }

    fn pod_list(items: Vec<Value>) -> Value {
        typed_list("v1", "PodList", items)
    }

    fn rendered_fixture(
        resource_mode: ResourceMode,
        workers: i64,
        corpus_lowering: bool,
    ) -> Fixture {
        let mut spec = AIPerfJobSetSpec::for_job(
            "test-job",
            "test-ns",
            "parent-uid",
            "nvcr.io/nvidia/aiperf:latest",
            ManifestEnvironment::default(),
        );
        spec.resource_mode = resource_mode;
        spec.worker_replicas = workers;
        if corpus_lowering {
            spec.size_controller_for_corpus_lowering();
        }
        let mut jobset = spec.to_k8s_manifest().unwrap();
        jobset["metadata"]["ownerReferences"] = json!([owner(
            "aiperf.nvidia.com/v1alpha1",
            "AIPerfJob",
            "test-job",
            "parent-uid"
        )]);
        Fixture {
            jobset,
            resource_mode,
            num_pods: workers,
            ..Fixture::default()
        }
    }

    fn fixture(resource_mode: ResourceMode) -> Fixture {
        rendered_fixture(resource_mode, 1, false)
    }

    fn live_jobset(fixture: &Fixture) -> Value {
        let mut jobset = fixture.jobset.clone();
        jobset["metadata"]["uid"] = json!("jobset-uid");
        jobset
    }

    fn job(role: &str, index: i64) -> Value {
        let name = format!("{role}-{index}");
        json!({
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": name,
                "uid": format!("{name}-uid"),
                "labels": {
                    "jobset.sigs.k8s.io/replicatedjob-name": role,
                    "jobset.sigs.k8s.io/job-index": index.to_string(),
                },
                "ownerReferences": [
                    owner("jobset.x-k8s.io/v1alpha2", "JobSet", "aiperf-test-job", "jobset-uid")
                ],
            },
        })
    }

    fn owned_jobs(jobset: &Value) -> Vec<Value> {
        jobset["spec"]["replicatedJobs"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|role| {
                let name = role["name"].as_str().unwrap();
                (0..role["replicas"].as_i64().unwrap_or(1)).map(move |index| job(name, index))
            })
            .collect()
    }

    fn custom_pod(
        role: &str,
        index: i64,
        phase: &str,
        cpu: &str,
        memory: &str,
        limits: bool,
    ) -> Value {
        let name = format!("{role}-{index}");
        let resources = if limits {
            json!({
                "requests": {"cpu": cpu, "memory": memory},
                "limits": {"cpu": cpu, "memory": memory},
            })
        } else {
            json!({"requests": {"cpu": cpu, "memory": memory}})
        };
        json!({
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": format!("{name}-pod"),
                "uid": format!("{name}-pod-uid"),
                "ownerReferences": [
                    owner("batch/v1", "Job", &name, &format!("{name}-uid"))
                ],
            },
            "spec": {"containers": [{"name": "role", "resources": resources}]},
            "status": {"phase": phase},
        })
    }

    fn role_pod(role: &str, index: i64, phase: &str, limits: bool) -> Value {
        let (cpu, memory) = if role == "controller" {
            ("100m", "384Mi")
        } else {
            ("3350m", "6Gi")
        };
        custom_pod(role, index, phase, cpu, memory, limits)
    }

    fn quota(hard: Value, used: Value) -> Value {
        json!({
            "metadata": {"name": "q"},
            "spec": {"hard": hard},
            "status": {"used": used},
        })
    }

    fn full_quota(workers: i64, limits: bool) -> Value {
        let cpu = format!("{}m", 100 + 3350 * workers);
        let memory = format!("{}Mi", 384 + 6144 * workers);
        let pods = (workers + 1).to_string();
        let hard = json!({
            "requests.cpu": cpu,
            "requests.memory": memory,
            "limits.cpu": cpu,
            "limits.memory": memory,
            "pods": pods,
        });
        let mut used = hard.clone();
        if !limits {
            for key in ["limits.cpu", "limits.memory"] {
                used.as_object_mut().unwrap().remove(key);
            }
        }
        quota(hard, used)
    }

    fn restart_mock(fixture: &Fixture, quota: Value, pods: Vec<Value>) -> Mock {
        let live = live_jobset(fixture);
        Mock::new(vec![
            ("GET", QUOTAS, Response::Json(quota_list(vec![quota]))),
            ("GET", JOBSET, Response::Json(live.clone())),
            ("GET", JOBS, Response::Json(job_list(owned_jobs(&live)))),
            ("GET", PODS, Response::Json(pod_list(pods))),
        ])
    }

    /// Every incumbent Pod is already represented in `used`: Pending and
    /// Running both deduct once, in Guaranteed and Burstable modes.
    #[tokio::test(flavor = "current_thread")]
    async fn restart_does_not_double_charge_existing_pods() {
        for resource_mode in [ResourceMode::Guaranteed, ResourceMode::Burstable] {
            let limits = resource_mode == ResourceMode::Guaranteed;
            let fixture = fixture(resource_mode);
            let mock = restart_mock(
                &fixture,
                full_quota(1, limits),
                vec![
                    role_pod("controller", 0, "Pending", limits),
                    role_pod("workers", 0, "Running", limits),
                ],
            );
            let result = fixture
                .checker(&mock.client())
                .check_resource_quotas()
                .await
                .unwrap();
            assert_eq!(result.status, CheckStatus::Pass, "{resource_mode:?}");
            assert_eq!(
                result.message,
                "Within resource quota limits (1 quota(s) checked)"
            );
        }
    }

    /// LimitRange-defaulted incumbent limits remain represented in `used`, so
    /// a Burstable restart passes without manufacturing new limit demand.
    #[tokio::test(flavor = "current_thread")]
    async fn burstable_restart_accepts_defaulted_incumbent_limits() {
        let fixture = fixture(ResourceMode::Burstable);
        let mock = restart_mock(
            &fixture,
            full_quota(1, true),
            vec![
                role_pod("controller", 0, "Pending", true),
                role_pod("workers", 0, "Running", true),
            ],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
    }

    /// Multiplication and repeated addition meet exactly at a 26-worker quota.
    #[tokio::test(flavor = "current_thread")]
    async fn many_worker_exact_fill_has_no_rounding_residue() {
        let fixture = rendered_fixture(ResourceMode::Guaranteed, 26, false);
        let mut pods = vec![role_pod("controller", 0, "Running", true)];
        pods.extend((0..26).map(|index| role_pod("workers", index, "Running", true)));
        let mock = restart_mock(&fixture, full_quota(26, true), pods);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
    }

    /// A partially introduced run deducts only its incumbent controller. The
    /// uncreated worker and another namespace consumer still exceed the quota.
    #[tokio::test(flavor = "current_thread")]
    async fn restart_preserves_residual_shortage() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let quota = quota(
            json!({"requests.cpu": "3450m"}),
            json!({"requests.cpu": "350m"}),
        );
        let mock = restart_mock(
            &fixture,
            quota,
            vec![role_pod("controller", 0, "Pending", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed CPU requests quota: 3.7 needed vs 3450m limit. Request a quota increase or reduce worker count."
        );
    }

    /// The rendered corpus-lowering controller cannot erase the missing worker.
    #[tokio::test(flavor = "current_thread")]
    async fn enlarged_controller_preserves_uncreated_worker_demand() {
        let fixture = rendered_fixture(ResourceMode::Guaranteed, 1, true);
        let quota = quota(
            json!({"requests.cpu": "3500m"}),
            json!({"requests.cpu": "3450m"}),
        );
        let mock = restart_mock(
            &fixture,
            quota,
            vec![custom_pod(
                "controller",
                0,
                "Running",
                "3450m",
                "6528Mi",
                true,
            )],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("6.8 needed vs 3500m limit"));
    }

    /// Admission-injected excess in one incumbent remains charged and cannot
    /// subsidize another replica's planned demand.
    #[tokio::test(flavor = "current_thread")]
    async fn excess_incumbent_resources_stay_charged() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let quota = quota(
            json!({"requests.cpu": "4000m"}),
            json!({"requests.cpu": "1100m"}),
        );
        let mock = restart_mock(
            &fixture,
            quota,
            vec![custom_pod(
                "controller",
                0,
                "Running",
                "1100m",
                "384Mi",
                true,
            )],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("4.5 needed vs 4000m limit"));
    }

    /// A Pod introduced after the quota snapshot cannot be deducted from an
    /// older `used` count to manufacture a pass.
    #[tokio::test(flavor = "current_thread")]
    async fn quota_snapshot_must_cover_incumbent_deduction() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = restart_mock(
            &fixture,
            quota(json!({"pods": "1"}), json!({"pods": "0"})),
            vec![role_pod("controller", 0, "Pending", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: ResourceQuota pods snapshot does not cover verified incumbent charges"
        );
    }

    /// Equal aggregate charges do not hide an A→B Pod replacement inside the
    /// inventory bracket because immutable UIDs are compared too.
    #[tokio::test(flavor = "current_thread")]
    async fn equal_total_pod_replacement_warns() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let jobs = owned_jobs(&live);
        let pod_reads = Arc::new(AtomicUsize::new(0));
        let responder_reads = pod_reads.clone();
        let responder = Arc::new(
            move |_method: &str,
                  path: &str,
                  _query: &BTreeMap<String, String>,
                  _body: Option<&Value>| {
                (path == PODS).then(|| {
                    let index = responder_reads.fetch_add(1, Ordering::SeqCst);
                    let mut pod = role_pod("controller", 0, "Running", true);
                    if index > 0 {
                        pod["metadata"]["uid"] = json!("replacement-pod-uid");
                    }
                    Response::Json(pod_list(vec![pod]))
                })
            },
        );
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "2"}),
                    json!({"pods": "1"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
        ])
        .with_responder(responder);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: workload inventory changed while the ResourceQuota snapshot was read"
        );
        assert_eq!(pod_reads.load(Ordering::SeqCst), 2);
    }

    /// Occupied slots represent their full planned demand even when admission
    /// lowered actual requests; only actual incumbent usage remains in `used`.
    #[tokio::test(flavor = "current_thread")]
    async fn lowered_incumbent_requests_do_not_create_new_demand() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"requests.cpu": "3400m"}),
                json!({"requests.cpu": "3400m"}),
            ),
            vec![
                custom_pod("controller", 0, "Running", "50m", "384Mi", true),
                role_pod("workers", 0, "Running", true),
            ],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
    }

    /// Lowering a hard quota below current usage warns when all planned Pods
    /// already exist; it does not fail a run that needs no new capacity.
    #[tokio::test(flavor = "current_thread")]
    async fn zero_new_demand_overcommit_warns() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut overcommitted = full_quota(1, true);
        overcommitted["status"]["used"]["pods"] = json!("3");
        let mock = restart_mock(
            &fixture,
            overcommitted,
            vec![
                role_pod("controller", 0, "Running", true),
                role_pod("workers", 0, "Running", true),
            ],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: ResourceQuota pods usage exceeds its hard limit but no new demand remains"
        );
    }

    /// Unrelated usage can numerically cover a deduction, so the ownership and
    /// resource inventory is repeated around the quota read. A changed
    /// inventory is unknown, never a false pass.
    #[tokio::test(flavor = "current_thread")]
    async fn inventory_change_during_quota_read_warns() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let jobs = owned_jobs(&live);
        let pod_reads = Arc::new(AtomicUsize::new(0));
        let responder_reads = pod_reads.clone();
        let responder = Arc::new(
            move |_method: &str,
                  path: &str,
                  _query: &BTreeMap<String, String>,
                  _body: Option<&Value>| {
                (path == PODS).then(|| {
                    let index = responder_reads.fetch_add(1, Ordering::SeqCst);
                    let pods = if index == 0 {
                        Vec::new()
                    } else {
                        vec![role_pod("controller", 0, "Pending", true)]
                    };
                    Response::Json(pod_list(pods))
                })
            },
        );
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "2"}),
                    json!({"pods": "1"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
        ])
        .with_responder(responder);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: workload inventory changed while the ResourceQuota snapshot was read"
        );
        assert_eq!(pod_reads.load(Ordering::SeqCst), 2);
    }

    /// A scoped quota is unevaluable but cannot hide a later unscoped failure.
    #[tokio::test(flavor = "current_thread")]
    async fn scoped_quota_does_not_hide_residual_failure() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let scoped = json!({
            "metadata": {"name": "scoped"},
            "spec": {"scopes": ["FutureScope"], "hard": {"pods": "0"}},
            "status": {"used": {"pods": "0"}},
        });
        let shortage = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![scoped, shortage])),
            ),
            ("GET", JOBSET, Response::Json(live.clone())),
            ("GET", JOBS, Response::Json(job_list(owned_jobs(&live)))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![role_pod("controller", 0, "Pending", true)])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 1 total vs 0 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Matching QoS/deadline scopes still enforce genuine residual demand.
    #[tokio::test(flavor = "current_thread")]
    async fn matching_scopes_preserve_residual_failure() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut scoped = quota(json!({"requests.cpu": "0"}), json!({"requests.cpu": "0"}));
        scoped["spec"]["scopes"] = json!(["NotBestEffort", "NotTerminating"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU requests quota"));
    }

    /// A nonmatching scope is ignored rather than downgrading the whole check.
    #[tokio::test(flavor = "current_thread")]
    async fn nonmatching_scope_is_ignored() {
        let fixture = fixture(ResourceMode::Burstable);
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["BestEffort"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", false)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
    }

    /// An unknown scope remains an explicit uncertainty with its exact text.
    #[tokio::test(flavor = "current_thread")]
    async fn undetermined_scope_warns() {
        let fixture = fixture(ResourceMode::Burstable);
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["FutureScope"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", false)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: ResourceQuota scope matching is unevaluable for this workload"
        );
    }

    /// PriorityClass selectors use the rendered class and enforce a match.
    #[tokio::test(flavor = "current_thread")]
    async fn priority_class_selector_matches_rendered_pods() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["priorityClassName"] = json!("benchmark");
        }
        let mut scoped = quota(json!({"requests.cpu": "0"}), json!({"requests.cpu": "0"}));
        scoped["spec"]["scopeSelector"] = json!({
            "matchExpressions": [{
                "scopeName": "PriorityClass",
                "operator": "In",
                "values": ["benchmark"],
            }],
        });
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU requests quota"));
    }

    /// Restart scope uses the verified live JobSet's class, not a newly
    /// rendered replacement's class.
    #[tokio::test(flavor = "current_thread")]
    async fn live_scope_snapshot_precedes_rendered_replacement() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["priorityClassName"] = json!("new");
        }
        let mut live = live_jobset(&fixture);
        for role in live["spec"]["replicatedJobs"].as_array_mut().unwrap() {
            role["template"]["spec"]["template"]["spec"]["priorityClassName"] = json!("old");
        }
        let mut scoped = quota(json!({"requests.cpu": "0"}), json!({"requests.cpu": "0"}));
        scoped["spec"]["scopeSelector"] = json!({
            "matchExpressions": [{
                "scopeName": "PriorityClass",
                "operator": "In",
                "values": ["old"],
            }],
        });
        let mock = Mock::new(vec![
            ("GET", QUOTAS, Response::Json(quota_list(vec![scoped]))),
            ("GET", JOBSET, Response::Json(live.clone())),
            ("GET", JOBS, Response::Json(job_list(owned_jobs(&live)))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![role_pod("controller", 0, "Running", true)])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU requests quota"));
    }

    /// Absent authored priority can be supplied by global admission defaults,
    /// so it is unknown rather than a proven nonmatch.
    #[tokio::test(flavor = "current_thread")]
    async fn defaultable_priority_scope_warns() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopeSelector"] = json!({
            "matchExpressions": [{
                "scopeName": "PriorityClass",
                "operator": "In",
                "values": ["global-default"],
            }],
        });
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
    }

    /// Mixed defaultable/explicit priorities are unknown in either role order.
    #[tokio::test(flavor = "current_thread")]
    async fn mixed_priority_orders_warn() {
        for (controller, workers) in [(None, Some("benchmark")), (Some("benchmark"), None)] {
            let mut fixture = fixture(ResourceMode::Guaranteed);
            for role in fixture.jobset["spec"]["replicatedJobs"]
                .as_array_mut()
                .unwrap()
            {
                let priority = if role["name"] == "controller" {
                    controller
                } else {
                    workers
                };
                if let Some(priority) = priority {
                    role["template"]["spec"]["template"]["spec"]["priorityClassName"] =
                        json!(priority);
                }
            }
            let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
            scoped["spec"]["scopeSelector"] = json!({
                "matchExpressions": [{
                    "scopeName": "PriorityClass",
                    "operator": "In",
                    "values": ["benchmark"],
                }],
            });
            let mock = restart_mock(
                &fixture,
                scoped,
                vec![role_pod("controller", 0, "Running", true)],
            );
            let result = fixture
                .checker(&mock.client())
                .check_resource_quotas()
                .await
                .unwrap();
            assert_eq!(result.status, CheckStatus::Warn);
        }
    }

    /// A priority conflict does not suppress an independently known QoS
    /// failure; uncertainty remains attached to the affected fact only.
    #[tokio::test(flavor = "current_thread")]
    async fn priority_conflict_does_not_hide_qos_failure() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["priorityClassName"] =
                json!(role["name"].as_str().unwrap());
        }
        let mut scoped = quota(json!({"requests.cpu": "0"}), json!({"requests.cpu": "0"}));
        scoped["spec"]["scopes"] = json!(["NotBestEffort"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU requests quota"));
    }

    /// Unscoped quotas never inspect deadline/priority facts and cannot be
    /// downgraded by conflicting role metadata.
    #[tokio::test(flavor = "current_thread")]
    async fn unscoped_quota_bypasses_scope_fact_errors() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["priorityClassName"] =
                json!(role["name"].as_str().unwrap());
        }
        let mock = restart_mock(
            &fixture,
            full_quota(1, true),
            vec![
                role_pod("controller", 0, "Running", true),
                role_pod("workers", 0, "Running", true),
            ],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
    }

    /// PodSpec activeDeadlineSeconds determines Terminating scope directly.
    #[tokio::test(flavor = "current_thread")]
    async fn pod_deadline_scope_is_enforced() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["activeDeadlineSeconds"] =
                json!(if role["name"] == "controller" {
                    60
                } else {
                    120
                });
            role["template"]["spec"]["activeDeadlineSeconds"] =
                json!(if role["name"] == "controller" {
                    120
                } else {
                    60
                });
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["Terminating"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 1 total vs 0 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Job-level deadline alone cannot prove Pod Terminating scope.
    #[tokio::test(flavor = "current_thread")]
    async fn job_only_deadline_scope_is_unknown() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["activeDeadlineSeconds"] = json!(60);
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["Terminating"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
    }

    /// Mixed role QoS is unknown, never an aggregate NotBestEffort guess.
    #[tokio::test(flavor = "current_thread")]
    async fn mixed_role_qos_warns() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            if role["name"] == "controller" {
                for container in role["template"]["spec"]["template"]["spec"]["containers"]
                    .as_array_mut()
                    .unwrap()
                {
                    container["resources"] = json!({});
                }
            }
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["BestEffort"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
    }

    /// Absent or zero-valued resources do not prove BestEffort: LimitRange can
    /// fill absent values, and other mutating admission can change declared values.
    #[tokio::test(flavor = "current_thread")]
    async fn zero_declared_resource_scope_warns() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            for container in role["template"]["spec"]["template"]["spec"]["containers"]
                .as_array_mut()
                .unwrap()
            {
                container["resources"] = json!({
                    "requests": {"cpu": "0", "memory": "0"},
                    "limits": {"cpu": "0", "memory": "0"},
                });
            }
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["BestEffort"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
    }

    /// Init-container resources participate in per-role QoS scope matching.
    #[tokio::test(flavor = "current_thread")]
    async fn init_resources_determine_qos_scope() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            for container in role["template"]["spec"]["template"]["spec"]["containers"]
                .as_array_mut()
                .unwrap()
            {
                container["resources"] = json!({});
            }
            role["template"]["spec"]["template"]["spec"]["initContainers"] = json!([{
                "name": "resource-init",
                "resources": {"requests": {"cpu": "1m"}},
            }]);
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["NotBestEffort"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 1 total vs 0 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Numeric init resources participate in scope matching instead of making
    /// all facts unknown and skipping a matching quota.
    #[tokio::test(flavor = "current_thread")]
    async fn numeric_init_resources_match_scoped_quota() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            for container in role["template"]["spec"]["template"]["spec"]["containers"]
                .as_array_mut()
                .unwrap()
            {
                container["resources"] = json!({
                    "requests": {"cpu": "0", "memory": "0"},
                    "limits": {"cpu": "0", "memory": "0"},
                });
            }
            role["template"]["spec"]["template"]["spec"]["initContainers"] = json!([{
                "name": "numeric-init",
                "resources": {"requests": {"cpu": 1, "memory": 1024}},
            }]);
            role["template"]["spec"]["template"]["spec"]
                .as_object_mut()
                .unwrap()
                .remove("activeDeadlineSeconds");
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["NotBestEffort", "NotTerminating"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail, "{}", result.message);
        assert!(result.message.contains("pods quota: 1 total vs 0 limit"));
    }

    /// An uncertain memory read does not hide a genuine Pod-count shortage in
    /// the same quota; all dimensions are evaluated before choosing a verdict.
    #[tokio::test(flavor = "current_thread")]
    async fn uncertain_memory_does_not_hide_pod_shortage() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"requests.memory": "8Gi", "pods": "0"}),
                json!({"requests.memory": "abc", "pods": "0"}),
            ),
            vec![role_pod("controller", 0, "Pending", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 1 total vs 0 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Pod-count arithmetic overflow is uncertainty, not permission to discard
    /// a CPU limits violation already proved by the same quota.
    #[tokio::test(flavor = "current_thread")]
    async fn pod_addition_overflow_does_not_hide_cpu_failure() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let maximum = i64::MAX.to_string();
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"limits.cpu": "0", "pods": maximum}),
                json!({"limits.cpu": "0", "pods": maximum}),
            ),
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU limits quota"));
    }

    /// Retryable terminal Pods cannot erase their anticipated replacements.
    #[tokio::test(flavor = "current_thread")]
    async fn terminal_pods_do_not_reduce_new_demand() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        for job in &mut jobs {
            job["status"] = json!({"failed": 1});
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(json!({"pods": "1"}), json!({}))])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![
                    role_pod("controller", 0, "Failed", true),
                    role_pod("workers", 0, "Failed", true),
                ])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 2 total vs 1 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Failure to read the owner/resource chain is unknown, not a duplicate
    /// charge failure and not an unproven pass.
    #[tokio::test(flavor = "current_thread")]
    async fn unreadable_incumbent_charges_warn() {
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![full_quota(1, true)])),
            ),
            ("GET", JOBSET, Response::status(403, "Forbidden", "nope")),
        ]);
        let result = fixture(ResourceMode::Guaranteed)
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Could not check resource quotas: existing workload JobSet read returned HTTP 403"
        );
    }

    /// A production-owned JobSet with no quotas preserves the original early
    /// PASS without any ownership, Job, Pod, or environment-inventory reads.
    #[tokio::test(flavor = "current_thread")]
    async fn no_quotas_skips_all_workload_inventory_reads() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = Mock::new(vec![(
            "GET",
            QUOTAS,
            Response::Json(quota_list(Vec::new())),
        )]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
        assert_eq!(result.message, "No resource quotas configured");
        assert_eq!(mock.recorded.lock().unwrap().len(), 1);
    }

    /// Burstable's undeclared limits retain the request-sized lower bound
    /// needed by limits-quota admission/LimitRange defaulting.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_burstable_limits_use_request_lower_bound() {
        let fixture = fixture(ResourceMode::Burstable);
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"limits.cpu": "1"}),
                    json!({}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("CPU limits quota"));
    }

    /// The production 404 branch charges every fresh Pod: one below the exact
    /// fit is a real shortage, not a vacuous zero-demand pass.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_one_pod_deficit_fails() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut deficit = full_quota(1, true);
        deficit["status"]["used"] = json!({});
        deficit["spec"]["hard"]["pods"] = json!("1");
        let mock = Mock::new(vec![
            ("GET", QUOTAS, Response::Json(quota_list(vec![deficit]))),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed pods quota: 2 total vs 1 limit. Request a quota increase or reduce worker count."
        );
    }

    /// A fresh 404 retains the full rendered charge and needs no Job/Pod read.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_charges_the_full_rendered_workload_once() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut fitting_quota = full_quota(1, true);
        fitting_quota["status"]["used"] = json!({});
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![fitting_quota])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);
        assert_eq!(mock.recorded.lock().unwrap().len(), 4);
    }

    /// A same-name foreign incarnation never authorizes a deduction.
    #[tokio::test(flavor = "current_thread")]
    async fn foreign_jobset_uid_retains_full_demand() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut foreign = live_jobset(&fixture);
        foreign["metadata"]["ownerReferences"] = json!([owner(
            "aiperf.nvidia.com/v1alpha1",
            "AIPerfJob",
            "test-job",
            "replacement-uid"
        )]);
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![full_quota(1, true)])),
            ),
            ("GET", JOBSET, Response::Json(foreign)),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(mock.recorded.lock().unwrap().len(), 4);
    }

    /// Planned demand uses max(sum(app), max(init)) plus overhead rather than
    /// summing only regular containers. The exact old-formula total must fail.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_charges_init_maxima_and_pod_overhead() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            let is_controller = role["name"] == "controller";
            role["template"]["spec"]["template"]["spec"]["initContainers"] = json!([{
                "name": "resource-init",
                "resources": {
                    "requests": {"cpu": if is_controller { "500m" } else { "4000m" }},
                    "limits": {"cpu": if is_controller { "600m" } else { "4100m" }}
                }
            }]);
            role["template"]["spec"]["template"]["spec"]["overhead"] =
                json!({"cpu": "50m", "memory": "1Mi"});
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"requests.cpu": "3550m"}),
                    json!({"requests.cpu": "0"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(
            result
                .message
                .contains("CPU requests quota: 4.6 needed vs 3550m limit"),
            "{}",
            result.message
        );
    }

    /// Kubernetes accepts JSON numeric quantities. They are normalized before
    /// k8s-openapi's string-only decoder and produce a real capacity verdict.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_numeric_quantities_are_evaluated() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["initContainers"] = json!([{
                "name": "numeric-init",
                "resources": {
                    "requests": {"cpu": 4, "memory": 1024},
                    "limits": {"cpu": 4, "memory": 1024}
                }
            }]);
            role["template"]["spec"]["template"]["spec"]["overhead"] =
                json!({"cpu": 0.25, "memory": 1024});
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"requests.cpu": "4500m"}),
                    json!({"requests.cpu": "500m"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail, "{}", result.message);
        assert!(
            result
                .message
                .contains("CPU requests quota: 9.0 needed vs 4500m limit"),
            "{}",
            result.message
        );
    }

    /// Limits-only regular/init containers default requests from those limits.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_defaults_requests_from_regular_and_init_limits() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            for container in role["template"]["spec"]["template"]["spec"]["containers"]
                .as_array_mut()
                .unwrap()
            {
                container["resources"]
                    .as_object_mut()
                    .unwrap()
                    .remove("requests");
            }
            role["template"]["spec"]["template"]["spec"]["initContainers"] = json!([{
                "name": "limits-only-init",
                "resources": {"limits": {"cpu": "2"}}
            }]);
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"requests.cpu": "3550m"}),
                    json!({"requests.cpu": "0"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(
            result
                .message
                .contains("CPU requests quota: 5.3 needed vs 3550m limit"),
            "{}",
            result.message
        );
    }

    /// The object-count alias executes the same non-vacuous fresh-create path.
    #[tokio::test(flavor = "current_thread")]
    async fn fresh_create_enforces_count_pods_alias() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"count/pods": "1"}),
                    json!({"count/pods": "0"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert_eq!(
            result.message,
            "Benchmark would exceed count/pods quota: 2 total vs 1 limit. Request a quota increase or reduce worker count."
        );
    }

    /// Lifecycle Pods and stored object counts are independent dimensions.
    #[tokio::test(flavor = "current_thread")]
    async fn simultaneous_pod_and_count_pod_limits_are_both_enforced() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "10", "count/pods": "1"}),
                    json!({"pods": "0", "count/pods": "0"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(
            result
                .message
                .contains("count/pods quota: 2 total vs 1 limit")
        );
    }

    /// Object-count quantities accept exact integral scientific notation.
    #[tokio::test(flavor = "current_thread")]
    async fn scientific_count_pod_quantity_is_enforced() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"count/pods": "1e3"}),
                    json!({"count/pods": "999"}),
                )])),
            ),
            ("GET", JOBSET, Response::status(404, "NotFound", "missing")),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(
            result
                .message
                .contains("count/pods quota: 1001 total vs 1000 limit")
        );
    }

    /// Terminal objects still count for count/pods but not for compute pods.
    #[tokio::test(flavor = "current_thread")]
    async fn completed_job_restart_does_not_double_count_stored_pods() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        for job in &mut jobs {
            let condition = if job["metadata"]["name"] == "controller-0" {
                "Complete"
            } else {
                "Failed"
            };
            job["status"] = json!({
                "failed": 1,
                "conditions": [{"type": condition, "status": "True"}],
            });
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "0", "count/pods": "2"}),
                    json!({"pods": "0", "count/pods": "2"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![
                    role_pod("controller", 0, "Succeeded", true),
                    role_pod("workers", 0, "Failed", true),
                ])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// A failed Pod below backoffLimit still has an anticipated replacement,
    /// which adds one stored object beyond the terminal incumbent.
    #[tokio::test(flavor = "current_thread")]
    async fn retryable_failed_pod_charges_replacement_object_count() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        jobs[0]["spec"]["backoffLimit"] = json!(6);
        // Upstream fails only when failed > backoffLimit: equality permits retry.
        jobs[0]["status"] = json!({"failed": 6});
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"count/pods": "2"}),
                    json!({"count/pods": "2"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![
                    role_pod("controller", 0, "Failed", true),
                    role_pod("workers", 0, "Running", true),
                ])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail, "{}", result.message);
        assert!(
            result
                .message
                .contains("count/pods quota: 3 total vs 2 limit")
        );
    }

    /// A succeeded index is complete even before the Job records a terminal
    /// condition, so an earlier retryable failure cannot force a replacement.
    #[tokio::test(flavor = "current_thread")]
    async fn succeeded_slot_suppresses_earlier_retry_replacement() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        jobs[0]["status"] = json!({"failed": 1});
        let mut previous_failure = role_pod("controller", 0, "Failed", true);
        previous_failure["metadata"]["name"] = json!("controller-0-previous");
        previous_failure["metadata"]["uid"] = json!("controller-0-previous-uid");
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "1", "count/pods": "3"}),
                    json!({"pods": "1", "count/pods": "3"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![
                    previous_failure,
                    role_pod("controller", 0, "Succeeded", true),
                    role_pod("workers", 0, "Running", true),
                ])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// Upstream stops retrying only after failed exceeds backoffLimit.
    #[tokio::test(flavor = "current_thread")]
    async fn failed_pod_beyond_backoff_limit_creates_no_replacement() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        jobs[0]["spec"]["backoffLimit"] = json!(6);
        jobs[0]["status"] = json!({"failed": 7});
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "1", "count/pods": "2"}),
                    json!({"pods": "1", "count/pods": "2"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            (
                "GET",
                PODS,
                Response::Json(pod_list(vec![
                    role_pod("controller", 0, "Failed", true),
                    role_pod("workers", 0, "Running", true),
                ])),
            ),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// Terminal Jobs suppress anticipated creates even after all Pods are gone.
    #[tokio::test(flavor = "current_thread")]
    async fn terminal_jobs_without_stored_pods_create_no_demand() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let live = live_jobset(&fixture);
        let mut jobs = owned_jobs(&live);
        for job in &mut jobs {
            job["status"] = json!({
                "conditions": [{"type": "Failed", "status": "True"}],
            });
        }
        let mock = Mock::new(vec![
            (
                "GET",
                QUOTAS,
                Response::Json(quota_list(vec![quota(
                    json!({"pods": "0", "count/pods": "0"}),
                    json!({"pods": "0", "count/pods": "0"}),
                )])),
            ),
            ("GET", JOBSET, Response::Json(live)),
            ("GET", JOBS, Response::Json(job_list(jobs))),
            ("GET", PODS, Response::Json(pod_list(Vec::new()))),
        ]);
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// Scope matching includes zero even though apiserver validation rejects a
    /// zero Pod deadline. This is a synthetic classifier boundary, not a create fixture.
    #[tokio::test(flavor = "current_thread")]
    async fn zero_pod_deadline_matches_terminating_scope() {
        let mut fixture = fixture(ResourceMode::Guaranteed);
        for role in fixture.jobset["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
        {
            role["template"]["spec"]["template"]["spec"]["activeDeadlineSeconds"] = json!(0);
        }
        let mut scoped = quota(json!({"pods": "0"}), json!({"pods": "0"}));
        scoped["spec"]["scopes"] = json!(["Terminating"]);
        let mock = restart_mock(
            &fixture,
            scoped,
            vec![role_pod("controller", 0, "Running", true)],
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail);
        assert!(result.message.contains("pods quota: 1 total vs 0 limit"));
    }

    /// Expiry changes compute but not stored counts. Pre-sync compute timing
    /// is uncertain, while a genuine stored-object shortage still fails.
    #[tokio::test(flavor = "current_thread")]
    async fn deletion_grace_expiry_does_not_double_charge_pre_sync_usage() {
        use aiperf_core::clock::{SimClock, UtcMonotonicAnchor};

        const NOW: i64 = 1_700_000_000_000_000_000;
        let clock = std::rc::Rc::new(SimClock::new());
        let anchor = UtcMonotonicAnchor::new(NOW, clock.now_ns(), 0).unwrap();
        let deleted = chrono::DateTime::from_timestamp_nanos(NOW - 15_000_000_000).to_rfc3339();
        let mut pods = vec![
            role_pod("controller", 0, "Running", true),
            role_pod("workers", 0, "Running", true),
        ];
        for pod in &mut pods {
            pod["metadata"]["deletionTimestamp"] = json!(&deleted);
            pod["metadata"]["deletionGracePeriodSeconds"] = json!(30);
        }

        let before = restart_mock(
            &fixture(ResourceMode::Guaranteed),
            quota(
                json!({"pods": "2", "count/pods": "2"}),
                json!({"pods": "2", "count/pods": "2"}),
            ),
            pods.clone(),
        );
        let result = fixture(ResourceMode::Guaranteed)
            .checker_with_dyn_clock(&before.client(), clock.clone())
            .with_utc_anchor(Some(anchor))
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);

        clock.advance_to(clock.now_ns() + 30_000_000_000);
        let pre_sync = restart_mock(
            &fixture(ResourceMode::Guaranteed),
            quota(
                json!({"pods": "2", "count/pods": "4"}),
                json!({"pods": "2", "count/pods": "2"}),
            ),
            pods.clone(),
        );
        let result = fixture(ResourceMode::Guaranteed)
            .checker_with_dyn_clock(&pre_sync.client(), clock.clone())
            .with_utc_anchor(Some(anchor))
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Warn, "{}", result.message);

        let post_sync = restart_mock(
            &fixture(ResourceMode::Guaranteed),
            quota(
                json!({"pods": "2", "count/pods": "2"}),
                json!({"pods": "0", "count/pods": "2"}),
            ),
            pods,
        );
        let result = fixture(ResourceMode::Guaranteed)
            .checker_with_dyn_clock(&post_sync.client(), clock)
            .with_utc_anchor(Some(anchor))
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Fail, "{}", result.message);
        assert!(
            result
                .message
                .contains("count/pods quota: 4 total vs 2 limit")
        );
    }

    /// A live compute-charged replacement already represents the slot, so its
    /// older grace-expired Pod does not leave replacement timing uncertain.
    #[tokio::test(flavor = "current_thread")]
    async fn live_replacement_suppresses_grace_uncertainty() {
        use aiperf_core::clock::{SimClock, UtcMonotonicAnchor};

        const NOW: i64 = 1_700_000_000_000_000_000;
        let clock = std::rc::Rc::new(SimClock::new());
        let anchor = UtcMonotonicAnchor::new(NOW, clock.now_ns(), 0).unwrap();
        let deleted = chrono::DateTime::from_timestamp_nanos(NOW - 45_000_000_000).to_rfc3339();
        let mut previous = role_pod("controller", 0, "Running", true);
        previous["metadata"]["name"] = json!("controller-0-previous");
        previous["metadata"]["uid"] = json!("controller-0-previous-uid");
        previous["metadata"]["deletionTimestamp"] = json!(deleted);
        previous["metadata"]["deletionGracePeriodSeconds"] = json!(30);
        let mock = restart_mock(
            &fixture(ResourceMode::Guaranteed),
            quota(
                json!({"pods": "2", "count/pods": "3"}),
                json!({"pods": "2", "count/pods": "3"}),
            ),
            vec![
                previous,
                role_pod("controller", 0, "Running", true),
                role_pod("workers", 0, "Running", true),
            ],
        );
        let result = fixture(ResourceMode::Guaranteed)
            .checker_with_dyn_clock(&mock.client(), clock)
            .with_utc_anchor(Some(anchor))
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// Without metadata grace, Kubernetes retains the compute charge and no
    /// UTC anchor is needed for an expiry evaluation.
    #[tokio::test(flavor = "current_thread")]
    async fn deletion_without_metadata_grace_retains_compute_charge() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mut pods = vec![
            role_pod("controller", 0, "Running", true),
            role_pod("workers", 0, "Running", true),
        ];
        for pod in &mut pods {
            pod["metadata"]["deletionTimestamp"] = json!("2026-11-15T00:00:00Z");
        }
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"pods": "2", "count/pods": "2"}),
                json!({"pods": "2", "count/pods": "2"}),
            ),
            pods,
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// Exact-fit Pod admission followed by restart preflight does not charge
    /// the workload twice. The admission responder uses exact nanounit totals.
    #[tokio::test(flavor = "current_thread")]
    async fn exact_fit_admission_then_restart_passes() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let used = Arc::new(std::sync::Mutex::new(0_i128));
        let admitted = used.clone();
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"requests.cpu": "3450m"}),
                json!({"requests.cpu": "3450m"}),
            ),
            vec![
                role_pod("controller", 0, "Running", true),
                role_pod("workers", 0, "Running", true),
            ],
        )
        .with_responder(Arc::new(move |method, path, _query, body| {
            if method != "POST" || path != PODS {
                return None;
            }
            let requested = body
                .and_then(|body| body.pointer("/spec/containers/0/resources/requests/cpu"))
                .and_then(Value::as_str)
                .and_then(aiperf_core::kubernetes_contracts::quantity::cpu)?
                .to_nanounits()?;
            let hard = aiperf_core::kubernetes_contracts::quantity::cpu("3450m")?.to_nanounits()?;
            let mut used = admitted.lock().unwrap();
            *used = used.checked_add(requested)?;
            if *used > hard {
                return Some(Response::status(403, "Forbidden", "exceeded quota: q"));
            }
            Some(Response::Json(body.cloned().unwrap()))
        }));
        let api =
            kube::Api::<k8s_openapi::api::core::v1::Pod>::namespaced(mock.client(), "test-ns");
        for role in ["controller", "workers"] {
            let pod = serde_json::from_value(role_pod(role, 0, "Running", true)).unwrap();
            api.create(&kube::api::PostParams::default(), &pod)
                .await
                .expect("exact-fit Pod admission");
        }
        assert_eq!(
            *used.lock().unwrap(),
            aiperf_core::kubernetes_contracts::quantity::cpu("3450m")
                .unwrap()
                .to_nanounits()
                .unwrap()
        );
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass, "{}", result.message);
    }

    /// LIMITATION CONTROL, not capacity proof: a stable inventory can contain
    /// the controller while `used` contains only the worker plus 100m of
    /// foreign usage. The 100m foreign charge exactly masks the missing 100m
    /// controller. Recreating it would make real usage 3550m against a 3450m
    /// hard limit, but no per-object identity exists in ResourceQuota status to
    /// distinguish this snapshot from a fully introduced workload. Apiserver
    /// admission is therefore authoritative; this local PASS is not enforcement.
    #[tokio::test(flavor = "current_thread")]
    async fn foreign_usage_can_mask_a_stale_incumbent_snapshot() {
        let fixture = fixture(ResourceMode::Guaranteed);
        let mock = restart_mock(
            &fixture,
            quota(
                json!({"requests.cpu": "3450m"}),
                json!({"requests.cpu": "3450m"}),
            ),
            vec![
                role_pod("controller", 0, "Running", true),
                role_pod("workers", 0, "Running", true),
            ],
        )
        .with_responder(Arc::new(|method, path, _query, body| {
            if method != "POST" || path != PODS {
                return None;
            }
            let requested = body
                .and_then(|body| body.pointer("/spec/containers/0/resources/requests/cpu"))
                .and_then(Value::as_str)
                .and_then(aiperf_core::kubernetes_contracts::quantity::cpu)?;
            let current = aiperf_core::kubernetes_contracts::quantity::cpu("3450m")?;
            let needed = current.checked_add(requested)?;
            let hard = aiperf_core::kubernetes_contracts::quantity::cpu("3450m")?;
            needed.checked_gt(hard)?.then(|| {
                Response::status(
                    403,
                    "Forbidden",
                    "exceeded quota: q, total requests.cpu=3550m, limited: requests.cpu=3450m",
                )
            })
        }));
        let result = fixture
            .checker(&mock.client())
            .check_resource_quotas()
            .await
            .unwrap();
        assert_eq!(result.status, CheckStatus::Pass);

        // The observational PASS cannot authorize recreation. Drive the real
        // kube create path through an admission control that computes 3550m.
        let api =
            kube::Api::<k8s_openapi::api::core::v1::Pod>::namespaced(mock.client(), "test-ns");
        let recreated = serde_json::from_value(role_pod("controller", 0, "Running", true)).unwrap();
        let error = api
            .create(&kube::api::PostParams::default(), &recreated)
            .await
            .expect_err("3550m must be rejected by the 3450m quota");
        match error {
            kube::Error::Api(response) => {
                assert_eq!(response.code, 403);
                assert!(response.message.contains("3550m"));
                assert!(response.message.contains("3450m"));
            }
            other => panic!("unexpected recreation error: {other}"),
        }
    }
}
