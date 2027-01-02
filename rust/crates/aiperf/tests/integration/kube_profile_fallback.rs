// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Witnesses for dry-run-cluster behavior against
//! the pinned oracle (ai-dynamo/aiperf @ 62510dc2b):
//!
//! * An unset-mode real `kube profile` must probe the
//!   AIPerfJob CRD and fall back to direct mode when it is absent.
//! * A direct-mode real submit must not require the AIPerf
//!   CRDs direct mode exists to avoid — preflight only probes what the direct
//!   path needs (JobSet CRD, RBAC, namespace, capacity).
//! * Bare flags without `--image` — the operator CR omits
//!   `spec.image` so the CRD `default:` applies (oracle); the direct
//!   preview pins `nvcr.io/nvidia/aiperf:<version>` (oracle).
//! * H1: the direct-submit path performs no client-side endpoint check;
//!   endpoint-liveness checks belong to the standalone `kube preflight`
//!   command.
//!
//! The stub apiserver models a CRD-less but otherwise healthy cluster: every
//! AIPerf CR surface 404s while JobSet, RBAC, admission and core-v1 surfaces
//! answer with healthy canned payloads. Post-H1 the direct path never probes
//! the endpoint, so no live endpoint stub is needed.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

/// Assert the direct-preview outcome the built version calls for: a release
/// build pins its published default image, and a development or prerelease
/// build refuses and asks for an explicit image instead of pinning a tag that
/// does not exist. `make test-kube-release-image` builds the release arm.
pub(crate) fn assert_default_image_outcome(output: &Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    match aiperf::kube::default_image(aiperf_core::version::VERSION) {
        Ok(expected_image) => {
            assert_eq!(
                output.status.code(),
                Some(0),
                "stdout: {stdout}\nstderr: {stderr}"
            );
            assert!(
                stdout.contains(&expected_image),
                "direct preview must pin the default image {expected_image:?}:\n{stdout}"
            );
        }
        Err(_) => {
            assert_ne!(
                output.status.code(),
                Some(0),
                "stdout: {stdout}\nstderr: {stderr}"
            );
            assert!(
                stderr.contains("--image") && stderr.contains("spec.image"),
                "development build must ask for an explicit image:\n{stderr}"
            );
            assert!(
                !stdout.contains("nvcr.io/nvidia/aiperf:"),
                "development build must not pin a default image:\n{stdout}"
            );
        }
    }
}

fn namespace_json() -> String {
    r#"{"apiVersion":"v1","kind":"Namespace","metadata":{"name":"bench"}}"#.to_owned()
}

fn node_list_json() -> String {
    r#"{"apiVersion":"v1","kind":"NodeList","metadata":{"resourceVersion":"1"},"items":[
      {"apiVersion":"v1","kind":"Node","metadata":{"name":"node-a"},
       "spec":{"unschedulable":false},
       "status":{"allocatable":{"cpu":"64","memory":"512Gi","pods":"200"}}}
    ]}"#
    .to_owned()
}

fn deployment_list_json() -> String {
    r#"{"apiVersion":"apps/v1","kind":"DeploymentList","metadata":{"resourceVersion":"1"},"items":[
      {"apiVersion":"apps/v1","kind":"Deployment",
       "metadata":{"name":"jobset-controller","namespace":"kube-system","generation":3,
         "labels":{"app.kubernetes.io/name":"jobset","app.kubernetes.io/component":"controller",
                   "app.kubernetes.io/managed-by":"Helm","app.kubernetes.io/instance":"jobset"}},
       "spec":{"selector":{"matchLabels":{"app.kubernetes.io/name":"jobset","app.kubernetes.io/component":"controller"}},
               "replicas":1},
       "status":{"availableReplicas":1,"observedGeneration":3}}
    ]}"#
    .to_owned()
}

const EMPTY_CORE_LIST: &str =
    r#"{"apiVersion":"v1","kind":"List","metadata":{"resourceVersion":"1"},"items":[]}"#;

const SERVICE_ACCOUNT_LIST: &str = r#"{"apiVersion":"v1","kind":"ServiceAccountList","metadata":{"resourceVersion":"1"},"items":[
  {"apiVersion":"v1","kind":"ServiceAccount","metadata":{"name":"default","namespace":"bench"}}
]}"#;

const JOBSET_LIST: &str = r#"{"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSetList","metadata":{"resourceVersion":"1"},"items":[]}"#;

const JOBSET_CRD: &str = r#"{"apiVersion":"apiextensions.k8s.io/v1","kind":"CustomResourceDefinition",
  "metadata":{"name":"jobsets.jobset.x-k8s.io"},
  "status":{"conditions":[{"type":"Established","status":"True"}]}}"#;

const AIPERF_JOB_CRD: &str = r#"{"apiVersion":"apiextensions.k8s.io/v1","kind":"CustomResourceDefinition",
  "metadata":{"name":"aiperfjobs.aiperf.nvidia.com"},
  "status":{"conditions":[{"type":"Established","status":"True"}]}}"#;

const NOT_FOUND: &str = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"NotFound","message":"resource not found","code":404}"#;

const ACCESS_ALLOWED: &str = r#"{"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","status":{"allowed":true}}"#;

/// Serves the canned cluster, one request per connection. `crd_present`
/// controls whether the AIPerfJob/AIPerfSweep CRD reads and CR surfaces
/// answer 200 (operator cluster) or 404 (CRD-less cluster). Mutating verbs
/// are logged as `METHOD path` (admission reviews excluded) so the witness
/// can assert exactly which resources the run created.
fn stub_apiserver(crd_present: bool) -> (String, Arc<Mutex<Vec<String>>>) {
    stub_with_direct_conflict(crd_present, None)
}

fn stub_with_direct_conflict(
    crd_present: bool,
    conflict: Option<(&'static str, bool)>,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let addr = listener.local_addr().expect("stub apiserver address");
    let mutations = Arc::new(Mutex::new(Vec::new()));
    let worker_mutations = Arc::clone(&mutations);
    std::thread::spawn(move || {
        let mut existing: Option<serde_json::Value> = None;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut request = Vec::new();
            let mut buf = [0_u8; 8192];
            let mut content_length = 0_usize;
            loop {
                let read = stream.read(&mut buf).unwrap_or(0);
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..read]);
                if let Some(header_end) = find_subsequence(&request, b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    content_length = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if request.len() >= header_end + 4 + content_length {
                        break;
                    }
                }
                if request.len() > 1 << 20 {
                    break;
                }
            }
            let request_text = String::from_utf8_lossy(&request);
            let (method, rest) = request_text.split_once(' ').unwrap_or(("", ""));
            let path = rest
                .split(' ')
                .next()
                .unwrap_or("")
                .split('?')
                .next()
                .unwrap_or("");
            let body_start = find_subsequence(&request, b"\r\n\r\n")
                .map(|index| index + 4)
                .unwrap_or(request.len());
            let body = &request[body_start..request.len().min(body_start + content_length)];

            let (status, response_body): (&str, String) = match method {
                "GET"
                    if existing.as_ref().is_some_and(|object| {
                        path.ends_with(object["metadata"]["name"].as_str().expect("name"))
                    }) =>
                {
                    (
                        "200 OK",
                        existing.as_ref().expect("existing object").to_string(),
                    )
                }
                "GET" if path == "/version" => (
                    "200 OK",
                    r#"{"major":"1","minor":"29","gitVersion":"v1.29.0"}"#.to_owned(),
                ),
                "GET"
                    if path
                        .ends_with("/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com") =>
                {
                    if crd_present {
                        ("200 OK", AIPERF_JOB_CRD.to_owned())
                    } else {
                        ("404 Not Found", NOT_FOUND.to_owned())
                    }
                }
                "GET"
                    if path
                        .ends_with("/customresourcedefinitions/aiperfsweeps.aiperf.nvidia.com") =>
                {
                    ("404 Not Found", NOT_FOUND.to_owned())
                }
                "GET" if path.ends_with("/customresourcedefinitions/jobsets.jobset.x-k8s.io") => {
                    ("200 OK", JOBSET_CRD.to_owned())
                }
                "GET" if path.contains("/aiperfjobs") || path.contains("/aiperfsweeps") => {
                    ("404 Not Found", NOT_FOUND.to_owned())
                }
                "GET" if path.contains("/jobsets") => ("200 OK", JOBSET_LIST.to_owned()),
                "GET" if path.contains("/namespaces/kube-system/deployments") => {
                    ("200 OK", deployment_list_json())
                }
                "GET" if path.ends_with("/api/v1/nodes") || path.starts_with("/api/v1/nodes") => {
                    ("200 OK", node_list_json())
                }
                "GET" if path.contains("/namespaces/bench/serviceaccounts") => {
                    ("200 OK", SERVICE_ACCOUNT_LIST.to_owned())
                }
                "GET"
                    if path.contains("/namespaces/bench/secrets")
                        || path.contains("/namespaces/bench/resourcequotas")
                        || path.contains("/namespaces/bench/limitranges") =>
                {
                    ("200 OK", EMPTY_CORE_LIST.to_owned())
                }
                "GET" if path.ends_with("/api/v1/namespaces/bench") => ("200 OK", namespace_json()),
                "GET" => ("404 Not Found", NOT_FOUND.to_owned()),
                "POST" if path.contains("selfsubjectaccessreviews") => {
                    ("200 OK", ACCESS_ALLOWED.to_owned())
                }
                "POST" | "PATCH" | "DELETE" => {
                    worker_mutations
                        .lock()
                        .expect("mutation log lock")
                        .push(format!("{method} {path}"));
                    if let Some((resource, foreign_owner)) = conflict
                        && method == "POST"
                        && path.ends_with(resource)
                    {
                        let mut object: serde_json::Value =
                            serde_json::from_slice(body).expect("posted object");
                        if foreign_owner {
                            object["metadata"]["ownerReferences"] = serde_json::json!([{
                                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                                "kind": "AIPerfJob", "name": "other", "uid": "other-uid",
                                "controller": true
                            }]);
                        }
                        existing = Some(object);
                        let response_body = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"AlreadyExists","code":409}"#;
                        write!(stream, "HTTP/1.1 409 Conflict\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", response_body.len(), response_body).expect("conflict response");
                        continue;
                    }
                    let echoed = if method == "POST" && !body.is_empty() {
                        let mut object: serde_json::Value =
                            serde_json::from_slice(body).expect("created object");
                        object["metadata"]["uid"] = serde_json::json!(format!(
                            "uid-{}",
                            object["metadata"]["name"].as_str().expect("name")
                        ));
                        object["metadata"]["resourceVersion"] = serde_json::json!("1");
                        serde_json::to_string(&object).expect("created response")
                    } else {
                        r#"{"kind":"Status","apiVersion":"v1","status":"Success"}"#.to_owned()
                    };
                    ("200 OK", echoed)
                }
                _ => ("404 Not Found", NOT_FOUND.to_owned()),
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            if stream.write_all(response.as_bytes()).is_err() {
                break;
            }
        }
    });
    (format!("http://{addr}"), mutations)
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Spawns the native binary against the stub with a hermetic environment:
/// no host kubeconfig, no in-cluster injection, no ambient proxies, and the
/// last-benchmark record redirected into a tempdir.
fn kube_profile(server: &str, args: &[String]) -> Output {
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let state = dir.path().join("last_kube_benchmark.json");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut argv = vec!["kube".to_owned(), "profile".to_owned()];
    argv.extend(args.iter().cloned());
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(&argv)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBERNETES_SERVICE_HOST")
        .env_remove("KUBERNETES_SERVICE_PORT")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig)
        .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &state)
        .env("NO_PROXY", "*")
        .stdin(std::process::Stdio::null());
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        command.env_remove(proxy);
    }
    command.output().expect("run native aiperf binary")
}

#[test]
fn profile_uses_invocation_config_and_context_instead_of_ambient_cluster() {
    let (selected, selected_mutations) = stub_apiserver(true);
    let (ambient, ambient_mutations) = stub_apiserver(false);
    let dir = tempfile::tempdir().expect("selected config directory");
    let path = dir.path().join("selected.yaml");
    std::fs::write(&path, format!(
        "apiVersion: v1\nkind: Config\ncurrent-context: wrong\nclusters:\n- name: wrong\n  cluster: {{server: '{ambient}'}}\n- name: selected\n  cluster: {{server: '{selected}'}}\ncontexts:\n- name: wrong\n  context: {{cluster: wrong, user: test, namespace: wrong}}\n- name: selected\n  context: {{cluster: selected, user: test, namespace: bench}}\nusers:\n- name: test\n  user: {{}}\n"
    )).expect("write selected config");
    let mut arguments = profile_args(
        "http://endpoint.invalid:8000",
        &[
            "--operator",
            "--kubeconfig",
            path.to_str().expect("path"),
            "--kube-context",
            "selected",
        ],
    );
    let namespace = arguments
        .iter()
        .position(|argument| argument == "-n")
        .expect("namespace flag");
    arguments.drain(namespace..namespace + 2);
    let output = kube_profile(&ambient, &arguments);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        selected_mutations
            .lock()
            .expect("selected log")
            .iter()
            .any(|call| call.contains("/namespaces/bench/aiperfjobs"))
    );
    assert!(ambient_mutations.lock().expect("ambient log").is_empty());
}

#[test]
fn explicit_missing_context_never_falls_back_to_ambient_cluster() {
    let (ambient, mutations) = stub_apiserver(true);
    let output = kube_profile(
        &ambient,
        &profile_args(
            "http://endpoint.invalid:8000",
            &["--kube-context", "missing"],
        ),
    );
    assert!(!output.status.success());
    assert!(mutations.lock().expect("mutation log").is_empty());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("selected Kubernetes configuration/context")
    );
}

fn profile_args(endpoint_url: &str, extra: &[&str]) -> Vec<String> {
    let mut args = vec![
        "--model".to_owned(),
        "test/model".to_owned(),
        "--url".to_owned(),
        endpoint_url.to_owned(),
        "--image".to_owned(),
        "aiperf:1.2.3".to_owned(),
        "-n".to_owned(),
        "bench".to_owned(),
    ];
    args.extend(extra.iter().map(|arg| (*arg).to_owned()));
    args
}

/// Asserts the four direct-mode documents (Role, RoleBinding, ConfigMap,
/// JobSet) were created and no AIPerf custom resource was touched.
fn assert_direct_submission(observed: &[String]) {
    for resource in ["/roles", "/rolebindings", "/configmaps", "/jobsets"] {
        assert!(
            observed
                .iter()
                .any(|call| call.starts_with("POST") && call.contains(resource)),
            "missing direct-mode create for {resource}: {observed:?}"
        );
    }
    assert!(
        !observed
            .iter()
            .any(|call| call.contains("/aiperfjobs") || call.contains("/aiperfsweeps")),
        "direct mode must never create an AIPerf custom resource: {observed:?}"
    );
}

/// With no mode flag and a real run, the oracle probes the
/// AIPerfJob CRD and deploys directly when it is absent (observed:
/// "AIPerfJob CRD not found, deploying directly (no operator)", exit 0 with
/// Role/RoleBinding/ConfigMap/JobSet created). Native submitted the CR
/// unconditionally and died on the 404.
#[test]
fn unset_mode_real_run_falls_back_to_direct_when_the_crd_is_absent() {
    let (server, mutations) = stub_apiserver(false);
    let output = kube_profile(
        &server,
        &profile_args("http://n5-direct.bench.svc:8000", &[]),
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPerfJob CRD not found, deploying directly (no operator)"),
        "the fallback must announce itself like the oracle (profile_deploy.py:110-112):\n{stderr}"
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert_direct_submission(&observed);
}

/// An explicit direct-mode real submit must succeed on a
/// CRD-less cluster. Native preflight `?`-propagated the AIPerf list 404s and
/// required aiperfjobs+aiperfsweeps+jobsets CRDs — the very CRDs direct mode
/// exists to avoid — so the real path could never succeed there.
#[test]
fn direct_mode_real_run_succeeds_on_a_crd_less_cluster() {
    let (server, mutations) = stub_apiserver(false);
    let output = kube_profile(
        &server,
        &profile_args("http://n5-direct.bench.svc:8000", &["--no-operator"]),
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert_direct_submission(&observed);
}

#[test]
fn direct_conflicts_name_cleanup_without_inventing_an_owner_conflict() {
    for resource in ["/roles", "/configmaps", "/secrets"] {
        for foreign_owner in [false, true] {
            let (server, mutations) =
                stub_with_direct_conflict(false, Some((resource, foreign_owner)));
            let output = kube_profile(
                &server,
                &profile_args(
                    "http://endpoint.invalid:8000",
                    &["--no-operator", "--name", "stale-run"],
                ),
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{resource}: {stderr}");
            for remedy in [
                "Delete the prior direct-mode resources",
                "key-bearing bootstrap Secrets",
                "unique --name",
            ] {
                assert!(stderr.contains(remedy), "{resource}: {stderr}");
            }
            assert_eq!(
                stderr.contains("with a different controller owner"),
                foreign_owner,
                "{resource}: {stderr}"
            );
            let observed = mutations.lock().expect("mutation log lock");
            assert!(observed.iter().any(|call| call.ends_with(resource)));
            assert!(
                !observed.iter().any(|call| call.starts_with("PATCH")),
                "must not adopt or replace stale resources: {observed:?}"
            );
        }
    }
}

/// Control: with the CRD present, an unset-mode real run selects the
/// operator path and creates the AIPerfJob CR.
#[test]
fn unset_mode_real_run_uses_the_operator_when_the_crd_is_present() {
    let (server, mutations) = stub_apiserver(true);
    let output = kube_profile(&server, &profile_args("http://endpoint.invalid:8000", &[]));
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPerfJob CRD detected, using operator mode"),
        "the probe must announce operator mode like the oracle (profile_deploy.py:106):\n{stderr}"
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert!(
        observed
            .iter()
            .any(|call| call.starts_with("POST") && call.contains("/aiperfjobs")),
        "operator mode must create the AIPerfJob CR: {observed:?}"
    );
    assert!(
        !observed.iter().any(|call| call.contains("/jobsets")),
        "operator mode must not create direct-mode resources: {observed:?}"
    );
}

/// The direct-submit preflight must not gate on
/// endpoint liveness — the oracle's direct mode performs no client-side
/// endpoint check at all (`del skip_endpoint_check`) and deploys an
/// unreachable endpoint exit 0. Endpoint checks stay on the
/// standalone `kube preflight` command.
#[test]
fn direct_mode_real_run_succeeds_with_an_unreachable_endpoint() {
    let (server, mutations) = stub_apiserver(false);
    let output = kube_profile(
        &server,
        &profile_args("http://dead.example.invalid:8000", &["--no-operator"]),
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert_direct_submission(&observed);
}

/// Operator preview: with bare flags and no `--image`, the
/// oracle prints the CR with no `spec.image` key so the CRD `default:`
/// applies. Native errored "kube profile requires an image".
#[test]
fn operator_preview_without_an_image_omits_spec_image() {
    let (server, _mutations) = stub_apiserver(false);
    let output = kube_profile(
        &server,
        &[
            "--model".to_owned(),
            "test/model".to_owned(),
            "--url".to_owned(),
            "http://endpoint.invalid:8000".to_owned(),
            "--manifest-dry-run".to_owned(),
            "-n".to_owned(),
            "bench".to_owned(),
        ],
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("preview output is UTF-8");
    let document: serde_json::Value =
        serde_json::from_str(&stdout).expect("operator preview is a single JSON document");
    assert_eq!(
        document.get("kind").and_then(serde_json::Value::as_str),
        Some("AIPerfJob")
    );
    assert!(
        document.pointer("/spec/image").is_none(),
        "spec.image must be omitted so the CRD default applies (oracle P11):\n{stdout}"
    );
    assert_eq!(
        document
            .pointer("/spec/benchmark/endpoint/urls/0")
            .and_then(serde_json::Value::as_str),
        Some("http://endpoint.invalid:8000")
    );
}

/// Direct preview: with bare flags and no `--image`, a
/// release build pins `nvcr.io/nvidia/aiperf:<version>` in the JobSet (oracle
/// behavior, via `pin_default_direct_image`); a development build has no published
/// image and asks for one.
#[test]
fn direct_preview_without_an_image_pins_the_default_image() {
    let (server, _mutations) = stub_apiserver(false);
    let output = kube_profile(
        &server,
        &[
            "--model".to_owned(),
            "test/model".to_owned(),
            "--url".to_owned(),
            "http://endpoint.invalid:8000".to_owned(),
            "--no-operator".to_owned(),
            "--manifest-dry-run".to_owned(),
            "-n".to_owned(),
            "bench".to_owned(),
        ],
    );
    assert_default_image_outcome(&output);
}

/// A direct REAL submit runs NO
/// cluster preflight — the pinned oracle's direct mode has none, and the
/// native submit-time `image_pull_projection` failed closed for EVERY
/// registry-qualified image (its `registry_secret_ok` reads an always-empty
/// top-level `imagePullSecrets` set), including the default
/// `nvcr.io/nvidia/aiperf`. The submit must succeed on the healthy stub
/// exactly like the registry-less case above — never fail with a
/// preflight/image-pull error. Static `validate_direct_documents` and the
/// explicit `kube preflight` leaf are unaffected.
#[test]
fn direct_mode_real_run_with_a_registry_qualified_image_runs_no_submit_preflight() {
    let (server, mutations) = stub_apiserver(false);
    let mut args = profile_args("http://n5-direct.bench.svc:8000", &["--no-operator"]);
    // Swap the fixture's registry-less image for the production default
    // (registry-qualified — the exact shape the projection failed closed on).
    let image_index = args
        .iter()
        .position(|arg| arg == "--image")
        .expect("--image arg")
        + 1;
    args[image_index] = "nvcr.io/nvidia/aiperf:0.13.0".to_owned();
    let output = kube_profile(&server, &args);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("preflight") && !stderr.contains("image_pull_projection"),
        "the direct submit must run no cluster preflight, got: {stderr}"
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "the default nvcr.io image must submit like the oracle (no direct-mode preflight):\nstdout: {}\nstderr: {stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert_direct_submission(&observed);
}

/// The live direct-submit echo must
/// never print the freshly minted bootstrap key material or the endpoint
/// api_key embedded in the ConfigMap's run_config.json. Every direct submit
/// reaches this echo, so a leak here is on the default path.
#[test]
fn direct_submit_echo_redacts_secret_data_and_the_endpoint_api_key() {
    let (server, mutations) = stub_apiserver(false);
    let directory = tempfile::tempdir().expect("create config directory");
    let config = directory.path().join("keyed.yaml");
    std::fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    url: \"http://endpoint.invalid:8000\"\n    api_key: sk-g4probe-SECRET-123\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write keyed config");
    let output = kube_profile(
        &server,
        &[
            "--config".to_owned(),
            config.to_string_lossy().into_owned(),
            "--no-operator".to_owned(),
            "--image".to_owned(),
            "aiperf:test".to_owned(),
            "-n".to_owned(),
            "bench".to_owned(),
        ],
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "the direct submit must succeed on the healthy stub:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("submit echo is UTF-8");
    assert!(
        !stdout.contains("sk-g4probe-SECRET-123"),
        "R3: the endpoint api_key must never print in the submit echo"
    );
    assert!(
        !stdout.contains("QUlQUkZTRU"),
        "B1: the minted bundle bytes must never print in the submit echo"
    );
    let responses: serde_json::Value = serde_json::from_str(stdout.trim())
        .expect("the submit echo stays a JSON array of the API responses");
    let documents = responses.as_array().expect("response array");
    assert_eq!(
        documents.len(),
        5,
        "Role/RoleBinding/ConfigMap/Secret/JobSet: {stdout}"
    );
    for document in documents {
        if document["kind"] == "Secret" {
            let data = document["data"].as_object().expect("Secret data object");
            for (key, value) in data {
                assert_eq!(
                    value.as_str(),
                    Some("<redacted>"),
                    "B1: the echoed Secret data.{key} must redact"
                );
            }
        }
    }
    // The redaction is display-only: the apiserver really received the
    // Secret creates.
    let observed = mutations.lock().expect("mutation log lock").clone();
    assert!(
        observed
            .iter()
            .any(|call| call.starts_with("POST") && call.contains("/secrets")),
        "the bootstrap Secret really submits: {observed:?}"
    );
}
