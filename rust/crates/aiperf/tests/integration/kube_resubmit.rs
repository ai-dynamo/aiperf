// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operator same-name resubmission against a stateful fake apiserver.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::sleep;

struct Stub {
    mutations: Arc<Mutex<Vec<String>>>,
    requests: Arc<Mutex<Vec<(String, String, serde_json::Value)>>>,
    persisted: Arc<Mutex<Option<serde_json::Value>>>,
    real_request_body: Arc<Mutex<Option<Vec<u8>>>>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl std::ops::Deref for Stub {
    type Target = Mutex<Vec<String>>;
    fn deref(&self) -> &Self::Target {
        &self.mutations
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !std::thread::panicking() {
                result.expect("stub worker");
            }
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

/// Keeps the prior job until its identity-fenced DELETE and records mutations.
fn stub_apiserver(phase: Option<&str>, conflict: bool) -> (String, Stub) {
    stub_with_object(
        phase.map(|phase| prior_job(serde_json::json!(phase))),
        conflict,
        "immediate",
    )
}

fn prior_job(phase: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob", "metadata":{"name":"resubmit-test", "namespace":"bench", "uid":"prior-uid", "resourceVersion":"17"}, "status":{"phase":phase}})
}

fn stub_with_object(
    prior: Option<serde_json::Value>,
    conflict: bool,
    deletion: &'static str,
) -> (String, Stub) {
    stub_carrier(prior, conflict, deletion, "none")
}

fn stub_carrier(
    prior: Option<serde_json::Value>,
    conflict: bool,
    deletion: &'static str,
    scenario: &'static str,
) -> (String, Stub) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let addr = listener.local_addr().expect("stub apiserver address");
    let mutations = Arc::new(Mutex::new(Vec::new()));
    let worker_mutations = Arc::clone(&mutations);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let worker_requests = Arc::clone(&requests);
    let persisted = Arc::new(Mutex::new(prior.clone()));
    let worker_persisted = Arc::clone(&persisted);
    let real_request_body = Arc::new(Mutex::new(None));
    let worker_real_request_body = Arc::clone(&real_request_body);
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let worker = std::thread::spawn(move || {
        let mut prior = prior;
        let mut deleting = false;
        let mut delayed_reads = 0;
        let mut probes = 0;
        while !worker_stop.load(Ordering::Relaxed) {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("accept: {error}"),
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                .expect("read timeout");
            stream
                .set_write_timeout(Some(std::time::Duration::from_secs(2)))
                .expect("write timeout");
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
            let target = rest.split(' ').next().unwrap_or("");
            let path = target.split('?').next().unwrap_or(target);
            let body_start = find_subsequence(&request, b"\r\n\r\n")
                .map(|index| index + 4)
                .unwrap_or(request.len());
            let body = &request[body_start..request.len().min(body_start + content_length)];
            let input: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
            worker_requests.lock().unwrap().push((
                method.to_owned(),
                target.to_owned(),
                input.clone(),
            ));
            if scenario == "advisory-forbidden"
                && method == "GET"
                && path.ends_with("/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com")
            {
                write_fixture_response(
                    &mut stream,
                    403,
                    r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"Forbidden","message":"advisory readiness unavailable","code":403}"#,
                );
                continue;
            }
            let is_job_post = method == "POST" && path.ends_with("/aiperfjobs");
            let is_dry = target
                .split('?')
                .nth(1)
                .is_some_and(|query| query.split('&').any(|pair| pair == "dryRun=All"));
            if is_job_post && !is_dry {
                *worker_real_request_body.lock().unwrap() = Some(body.to_vec());
            }
            let strict = target.split('?').nth(1).is_some_and(|query| {
                query
                    .split('&')
                    .any(|pair| pair == "fieldValidation=Strict")
            });
            if scenario != "none"
                && method == "GET"
                && path.ends_with("/aiperfjobs/resubmit-test")
                && matches!(scenario, "malformed-get" | "reject-get")
            {
                let (status, text) = if scenario == "malformed-get" {
                    (
                        200,
                        "not-json response-json-canary sha256:response-digest-canary".to_owned(),
                    )
                } else {
                    (403, carrier_status(403))
                };
                write_fixture_response(&mut stream, status, &text);
                continue;
            }
            if scenario != "none" && is_job_post && is_dry {
                assert!(strict, "carrier probe must request Strict");
                probes += 1;
                worker_mutations
                    .lock()
                    .unwrap()
                    .push(format!("POST {path}"));
                let (status, text) = if matches!(scenario, "dry-reject" | "old-schema") {
                    (422, carrier_status(422))
                } else if scenario == "dry-malformed" {
                    (
                        200,
                        "not-json response-json-canary sha256:response-digest-canary".to_owned(),
                    )
                } else if scenario == "probe-collision" && probes < 3 {
                    (409, carrier_status(409))
                } else {
                    let mut echo = input.clone();
                    if echo["metadata"]["name"].is_null() {
                        echo["metadata"]["name"] = serde_json::json!(format!("probe-{probes}"));
                    }
                    if scenario == "dry-prune" {
                        echo["spec"]
                            .as_object_mut()
                            .unwrap()
                            .remove("inlineRecords");
                    }
                    if scenario == "dry-rewrite" {
                        echo["spec"]["inlineRecords"]["entries"][0]["digest"] =
                            serde_json::json!("sha256:changed");
                    }
                    (200, echo.to_string())
                };
                write_fixture_response(&mut stream, status, &text);
                continue; // Dry-run never changes prior/persisted state.
            }
            if scenario != "none"
                && is_job_post
                && !is_dry
                && matches!(
                    scenario,
                    "final-reject"
                        | "final-conflict"
                        | "final-bad-request"
                        | "final-forbidden"
                        | "final-timeout"
                        | "final-server-error"
                )
            {
                assert!(strict);
                worker_mutations
                    .lock()
                    .unwrap()
                    .push(format!("POST {path}"));
                let code = match scenario {
                    "final-conflict" => 409,
                    "final-bad-request" => 400,
                    "final-forbidden" => 403,
                    "final-timeout" => 408,
                    "final-server-error" => 500,
                    _ => 422,
                };
                write_fixture_response(&mut stream, code, &carrier_status(code));
                continue;
            }
            if scenario != "none"
                && method == "DELETE"
                && path.contains("/aiperfjobs/")
                && matches!(scenario, "delete-reject" | "rollback-conflict")
            {
                worker_mutations
                    .lock()
                    .unwrap()
                    .push(format!("DELETE {path}"));
                let code = if scenario == "rollback-conflict" {
                    409
                } else {
                    403
                };
                write_fixture_response(&mut stream, code, &carrier_status(code));
                continue;
            }

            let (status, response_body): (&str, String) = match method {
                "GET" if path == "/version" => (
                    "200 OK",
                    r#"{"major":"1","minor":"29","gitVersion":"v1.29.0"}"#.to_owned(),
                ),
                "GET"
                    if path
                        .ends_with("/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com") =>
                {
                    if scenario == "no-crd" {
                        ("404 Not Found", NOT_FOUND.to_owned())
                    } else {
                        ("200 OK", AIPERF_JOB_CRD.to_owned())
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
                    if deleting && deletion == "delayed" {
                        delayed_reads += 1;
                        if delayed_reads > 2 {
                            prior = None;
                        }
                    }
                    if let Some(prior) = &prior {
                        ("200 OK", prior.to_string())
                    } else {
                        ("404 Not Found", NOT_FOUND.to_owned())
                    }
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
                    if method == "DELETE" && path.contains("/aiperfjobs/") {
                        let value: serde_json::Value =
                            serde_json::from_slice(body).expect("delete body");
                        let identity = prior.as_ref().expect("delete has an existing identity");
                        assert_eq!(value["preconditions"]["uid"], identity["metadata"]["uid"]);
                        assert_eq!(
                            value["preconditions"]["resourceVersion"],
                            identity["metadata"]["resourceVersion"]
                        );
                        if deletion == "conflict" {
                            let response_body = r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"Conflict","message":"changed","code":409}"#;
                            write!(stream, "HTTP/1.1 409 Conflict\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", response_body.len(), response_body).expect("response");
                            continue;
                        }
                        deleting = true;
                        if deletion == "replaced" {
                            prior.as_mut().expect("prior")["metadata"]["uid"] =
                                serde_json::json!("new-uid");
                        } else if !matches!(deletion, "delayed" | "stuck") {
                            prior = None;
                        }
                    }
                    let mut echoed = if method == "POST" && !body.is_empty() {
                        String::from_utf8_lossy(body).into_owned()
                    } else {
                        r#"{"kind":"Status","apiVersion":"v1","status":"Success"}"#.to_owned()
                    };
                    if scenario == "no-crd" && method == "POST" && !body.is_empty() {
                        let mut created: serde_json::Value =
                            serde_json::from_slice(body).expect("direct resource create");
                        created["metadata"]["uid"] = serde_json::json!("direct-jobset-uid");
                        created["metadata"]["resourceVersion"] = serde_json::json!("1");
                        echoed = created.to_string();
                    }
                    if method == "POST"
                        && (path.ends_with("/aiperfjobs") || path.ends_with("/aiperfsweeps"))
                        && (prior.is_some() || conflict)
                    {
                        ("409 Conflict", r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"AlreadyExists","message":"raw conflict witness","code":409}"#.to_owned())
                    } else {
                        if method == "POST" && path.ends_with("/aiperfjobs") {
                            let mut created: serde_json::Value =
                                serde_json::from_slice(body).expect("created job");
                            created["metadata"]["uid"] = serde_json::json!("prior-uid");
                            created["metadata"]["resourceVersion"] = serde_json::json!("17");
                            created["status"] = serde_json::json!({"phase":"Completed"});
                            if scenario != "none" {
                                if scenario != "old-schema" {
                                    assert!(strict, "real carrier create requires Strict");
                                }
                                created["metadata"]["uid"] = serde_json::json!("created-uid");
                                created["metadata"]["resourceVersion"] = serde_json::json!("23");
                                created["metadata"]["generation"] = serde_json::json!(1);
                                created["metadata"]["creationTimestamp"] =
                                    serde_json::json!("2026-10-22T00:00:00Z");
                                // Explicit simulated-admission offline probe opt-out;
                                // the request and admitted fixture remain separately captured.
                                created["spec"]["skipEndpointCheck"] = serde_json::json!(true);
                                if matches!(scenario, "final-prune" | "rollback-conflict")
                                    || (scenario == "old-schema" && !strict)
                                {
                                    created["spec"]
                                        .as_object_mut()
                                        .unwrap()
                                        .remove("inlineRecords");
                                }
                                if scenario == "final-rewrite" {
                                    created["spec"]["inlineRecords"]["entries"][0]["digest"] =
                                        serde_json::json!("sha256:changed");
                                }
                                let mut acknowledgment = created.clone();
                                if scenario == "final-no-uid" {
                                    acknowledgment["metadata"]
                                        .as_object_mut()
                                        .unwrap()
                                        .remove("uid");
                                }
                                if scenario == "final-wrong-name" {
                                    acknowledgment["metadata"]["name"] =
                                        serde_json::json!("foreign-name");
                                }
                                echoed = if scenario == "final-malformed" {
                                    "not-json response-json-canary sha256:response-digest-canary"
                                        .to_owned()
                                } else if scenario == "final-oversize" {
                                    format!(
                                        "{}response-json-canary sha256:response-digest-canary",
                                        "x".repeat(4 * 1024 * 1024 + 1)
                                    )
                                } else {
                                    acknowledgment.to_string()
                                };
                            }
                            prior = Some(created);
                        }
                        if method == "DELETE" && scenario == "delete-malformed" {
                            echoed = "not-json response-json-canary sha256:response-digest-canary"
                                .to_owned();
                        }
                        ("200 OK", echoed)
                    }
                }
                _ => ("404 Not Found", NOT_FOUND.to_owned()),
            };
            *worker_persisted.lock().unwrap() = prior.clone();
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
    (
        format!("http://{addr}"),
        Stub {
            mutations,
            requests,
            persisted,
            real_request_body,
            stop,
            worker: Some(worker),
        },
    )
}

fn carrier_status(code: u16) -> String {
    serde_json::json!({"kind":"Status", "apiVersion":"v1", "status":"Failure", "reason":"Invalid", "code":code,
        "message":"response-json-canary sha256:response-digest-canary", "details":{"causes":[{"message":"response-json-canary sha256:response-digest-canary"}]}}).to_string()
}

fn write_fixture_response(stream: &mut std::net::TcpStream, code: u16, body: &str) {
    write!(stream, "HTTP/1.1 {code} Test\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).unwrap();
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
    kube_command(server, "profile", args)
}

#[cfg(unix)]
fn private_fixture_dir() -> tempfile::TempDir {
    use std::os::unix::fs::PermissionsExt as _;

    let home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let safe_root = home.ancestors().find(|path| {
        path.is_dir()
            && path.metadata().is_ok_and(|metadata| {
                let mode = metadata.permissions().mode();
                mode & 0o022 == 0 || mode & 0o1000 != 0
            })
    });
    safe_root
        .map_or_else(tempfile::tempdir, tempfile::tempdir_in)
        .expect("create private kubeconfig directory")
}

#[cfg(not(unix))]
fn private_fixture_dir() -> tempfile::TempDir {
    tempfile::tempdir().expect("create private kubeconfig directory")
}

fn kube_command(server: &str, leaf: &str, args: &[String]) -> Output {
    // Remote-cache safety rejects every attacker-replaceable ancestor, not just
    // the fixture leaf, so use the nearest ancestor with a safe mode.
    let dir = private_fixture_dir();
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
    let mut argv = vec!["kube".to_owned(), leaf.to_owned()];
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
        .env(
            "AIPERF_DATASET_REMOTE_CACHE_DIR",
            dir.path().join("remote-cache"),
        )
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

fn inline_profile_args(path: &str, explicit: bool) -> Vec<String> {
    let mut args = vec![
        "--config".to_owned(),
        path.to_owned(),
        "--name".to_owned(),
        "resubmit-test".to_owned(),
        "--image".to_owned(),
        "aiperf:test".to_owned(),
        "-n".to_owned(),
        "bench".to_owned(),
        "--detach".to_owned(),
    ];
    if explicit {
        args.push("--operator".to_owned());
    }
    args
}

fn inline_source() -> String {
    super::kube_benchmark_encoding::domain_inline_config(
        super::kube_benchmark_encoding::DOMAIN_RECORD_PAIRS[2],
    )
    .replacen(
        "\"id\":\"root\",",
        &format!(
            "\"id\":\"root\",\"note\":{},",
            serde_json::to_string("café quote\" slash\\ newline\n").unwrap()
        ),
        1,
    )
}

fn run_inline_source(server: &str, source: &str, explicit: bool) -> Output {
    run_inline_source_with_options(server, source, explicit, &[])
}

fn run_inline_source_with_options(
    server: &str,
    source: &str,
    explicit: bool,
    extra: &[&str],
) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inline.yaml");
    std::fs::write(&path, source).unwrap();
    let mut args = inline_profile_args(path.to_str().unwrap(), explicit);
    args.extend(extra.iter().map(|value| (*value).to_owned()));
    kube_profile(server, &args)
}

fn assert_carrier_response_privacy(output: &Output) {
    for bytes in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(bytes);
        assert!(!text.contains("response-json-canary"));
        assert!(!text.contains("response-digest-canary"));
    }
}

fn job_posts(stub: &Stub) -> Vec<(String, String, serde_json::Value)> {
    stub.requests
        .lock()
        .unwrap()
        .iter()
        .filter(|(method, target, _)| method == "POST" && target.contains("/aiperfjobs"))
        .cloned()
        .collect()
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn encoded_remote_pin_is_redacted_in_the_actual_submission_body() {
    use sha2::Digest as _;

    const ORIGIN_BODY: &str = "{\"timestamp\":1,\"input\":\"hello\"}\n";

    let requests = Arc::new(Mutex::new(Vec::new()));
    let origin_requests = Arc::clone(&requests);
    let stop = Arc::new(AtomicBool::new(false));
    let origin_stop = Arc::clone(&stop);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind dataset origin");
    listener
        .set_nonblocking(true)
        .expect("nonblocking dataset origin");
    let address = listener.local_addr().expect("dataset origin address");
    let origin = std::thread::spawn(move || {
        while !origin_stop.load(Ordering::Relaxed) {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => panic!("dataset origin accept failed: {error}"),
            };
            stream
                .set_nonblocking(false)
                .expect("blocking dataset connection");
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .expect("dataset connection read timeout");
            let mut request_bytes = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                match stream.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(count) => {
                        request_bytes.extend_from_slice(&buffer[..count]);
                        if request_bytes.ends_with(b"\r\n\r\n") {
                            break;
                        }
                        assert!(
                            request_bytes.len() <= 16 * 1024,
                            "dataset origin request headers exceeded 16 KiB"
                        );
                    }
                    Err(_) => break,
                }
            }
            if request_bytes.is_empty() {
                continue;
            }
            let request = String::from_utf8_lossy(&request_bytes).into_owned();
            origin_requests.lock().unwrap().push(request.clone());
            let (status, body) = if request.contains(".aiperf.json") {
                (
                    "200 OK",
                    "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"block_size\":128}",
                )
            } else if request.contains("X-Amz-Signature=unauthorized-canary") {
                ("401 Unauthorized", "signature unauthorized\n")
            } else if request.contains("X-Amz-Signature=forbidden-canary") {
                ("403 Forbidden", "signature forbidden\n")
            } else if request.contains("X-Amz-Signature=submission-canary") {
                ("200 OK", ORIGIN_BODY)
            } else {
                ("403 Forbidden", "signature required\n")
            };
            let wire_body = if request.starts_with("HEAD ") {
                ""
            } else {
                body
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{wire_body}",
                body.len(),
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });

    let directory = tempfile::tempdir().expect("submission config directory");
    let config = directory.path().join("remote.yaml");
    let url = format!("http://{address}/data.jsonl?X-Amz-Signature=submission-canary");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{url}', format: mooncake_trace, sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        ),
    )
    .expect("write remote submission config");
    let mut args = inline_profile_args(config.to_str().expect("UTF-8 config path"), true);
    args.extend(
        [
            "--concurrency",
            "2",
            "--env-from-secrets",
            "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
        ]
        .into_iter()
        .map(str::to_owned),
    );

    let (server, stub) = stub_with_object(None, false, "immediate");
    let output = kube_profile(&server, &args);
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for bytes in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(bytes);
        assert!(
            !text.contains("submission-canary"),
            "submission diagnostics leaked the private signature: {text}"
        );
    }

    let body = stub
        .real_request_body
        .lock()
        .unwrap()
        .clone()
        .expect("actual AIPerfJob submission body");
    let body_text = String::from_utf8_lossy(&body);
    assert!(
        !body_text.contains("submission-canary"),
        "private pin reached the apiserver: {body_text}"
    );
    let submitted: serde_json::Value = serde_json::from_slice(&body).expect("submission JSON");
    let path = submitted["spec"]["benchmark"]["dataset"]["path"]
        .as_str()
        .expect("submitted pinned dataset path");
    let digest = format!("{:x}", sha2::Sha256::digest(ORIGIN_BODY.as_bytes()));
    assert_eq!(
        path,
        format!("http://{address}/data.jsonl?X-Amz-Signature=<redacted>#sha256={digest}"),
        "submission must carry the complete origin payload digest without its signature"
    );
    assert_eq!(submitted["spec"]["benchmark"]["dataset"]["block_size"], 128);

    let dataset_env: Vec<_> = submitted["spec"]["podTemplate"]["env"]
        .as_array()
        .expect("submitted pod environment")
        .iter()
        .filter(|entry| entry["name"] == "AIPERF_INJECTED_DATASET_URLS")
        .collect();
    assert_eq!(dataset_env.len(), 1, "{dataset_env:?}");
    assert_eq!(
        dataset_env[0],
        &serde_json::json!({
            "name": "AIPERF_INJECTED_DATASET_URLS",
            "valueFrom": {"secretKeyRef": {"name": "dataset-urls", "key": "urls"}}
        }),
        "the dataset URL must use exactly the required non-optional Secret selector"
    );

    let mut job = submitted.clone();
    job["metadata"]["uid"] = serde_json::json!("encoded-submission-uid");
    job["metadata"]["generation"] = serde_json::json!(1);
    job["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-13T00:00:00Z");
    job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
    let materialized = materialize_job(&job);
    for bytes in [&materialized.stdout, &materialized.stderr] {
        let text = String::from_utf8_lossy(bytes);
        assert!(
            !text.contains("submission-canary"),
            "materialization diagnostics leaked the private signature: {text}"
        );
    }
    assert!(materialized.status.success(), "{materialized:?}");
    let materialized: serde_json::Value =
        serde_json::from_slice(&materialized.stdout).expect("materialized job JSON");
    let projection = aiperf_core::protocol::controller::decode_controller_projection(
        materialized["runConfig"]
            .as_str()
            .expect("controller run config")
            .as_bytes(),
    )
    .expect("decode controller projection");
    assert!(!projection.secret_slots().is_empty());
    let restore = |secret: &str| {
        let mut private =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default();
        for slot in projection.secret_slots() {
            assert!(slot.path().ends_with("/path"), "unexpected slot: {slot:?}");
            private
                .insert(slot, secret.to_owned())
                .expect("insert private dataset URL");
        }
        projection.restore(&private)
    };
    let dataset_path = |run: &aiperf_core::config::model::BenchmarkRun| {
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &run.cfg.datasets.as_ref().expect("restored datasets")[0]
        else {
            panic!("file dataset")
        };
        file.path
            .as_deref()
            .expect("restored dataset path")
            .to_owned()
    };

    let malformed_before = requests.lock().unwrap().len();
    let malformed = restore("not-a-url-malformed-secret-canary")
        .expect_err("malformed Secret data must fail before any origin request");
    assert_eq!(
        requests.lock().unwrap().len(),
        malformed_before,
        "malformed Secret restoration issued an origin request"
    );
    assert!(
        !format!("{malformed:?}").contains("malformed-secret-canary"),
        "malformed Secret data leaked through the restoration error: {malformed:?}"
    );

    let restored = restore(&url).expect("restore original signed dataset URL");
    let restored_path = dataset_path(&restored);
    assert_eq!(restored_path, format!("{url}#sha256={digest}"));
    let (status, response) = origin_get(address, &restored_path);
    assert_eq!(status, 200, "authenticated origin response: {response}");
    assert!(
        response.ends_with(ORIGIN_BODY),
        "authenticated origin must return the pinned payload: {response}"
    );

    for (signature, expected_status) in [("unauthorized-canary", 401), ("forbidden-canary", 403)] {
        let denied_url = url.replace("submission-canary", signature);
        let denied = restore(&denied_url).expect("restore negative-control signed URL");
        let denied_path = dataset_path(&denied);
        assert_eq!(denied_path, format!("{denied_url}#sha256={digest}"));
        let (status, response) = origin_get(address, &denied_path);
        assert_eq!(
            status, expected_status,
            "negative-control response: {response}"
        );
    }

    stop.store(true, Ordering::Relaxed);
    origin.join().expect("dataset origin thread");
    let requests = requests.lock().unwrap();
    // One host resolution: schedule planning's access is reused by the pin
    // pass. The fourth request is the positive-control restored fetch.
    let expected_requests = [
        "HEAD /data.jsonl?X-Amz-Signature=submission-canary HTTP/1.1",
        "GET /data.jsonl.aiperf.json HTTP/1.1",
        "GET /data.jsonl?X-Amz-Signature=submission-canary HTTP/1.1",
        "GET /data.jsonl?X-Amz-Signature=submission-canary HTTP/1.1",
        "GET /data.jsonl?X-Amz-Signature=unauthorized-canary HTTP/1.1",
        "GET /data.jsonl?X-Amz-Signature=forbidden-canary HTTP/1.1",
    ];
    assert_eq!(requests.len(), expected_requests.len(), "{requests:?}");
    for (request, expected_prefix) in requests.iter().zip(expected_requests) {
        assert!(
            request.starts_with(expected_prefix),
            "unexpected origin request sequence: {requests:?}"
        );
        assert!(
            !request.contains("malformed-secret-canary"),
            "a malformed Secret value reached the origin: {requests:?}"
        );
    }
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
fn materialize_job(request: &serde_json::Value) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    let mut child = command
        .arg("--kube-materialize-job")
        .env_remove("AIPERF_MATERIALIZER_MAX_DATA_BYTES")
        .env_remove("AIPERF_ENDPOINT_CHECK_TIMEOUT")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRIES")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn native job materializer");
    child
        .stdin
        .take()
        .expect("materializer stdin")
        .write_all(request.to_string().as_bytes())
        .expect("write materializer request");
    child.wait_with_output().expect("wait for job materializer")
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
fn origin_get(address: std::net::SocketAddr, reference: &str) -> (u16, String) {
    let parsed = url::Url::parse(reference).expect("parse restored signed URL");
    assert_eq!(parsed.host_str(), Some("127.0.0.1"));
    let target = parsed.query().map_or_else(
        || parsed.path().to_owned(),
        |query| format!("{}?{query}", parsed.path()),
    );
    let mut stream = std::net::TcpStream::connect(address).expect("connect to dataset origin");
    write!(
        stream,
        "GET {target} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
    )
    .expect("write restored origin request");
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("read restored origin response");
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse::<u16>().ok())
        .expect("origin HTTP status");
    (status, response)
}

#[test]
fn carrier_absent_name_requires_strict_dry_run_and_exact_echo() {
    for encoded in [false, true] {
        let (server, stub) = stub_carrier(None, false, "immediate", "exact");
        let output = run_inline_source_with_options(
            &server,
            &inline_source(),
            true,
            if encoded {
                &["--concurrency", "1"]
            } else {
                &[]
            },
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let posts = job_posts(&stub);
        assert_eq!(posts.len(), 2);
        assert!(posts[0].1.ends_with("?dryRun=All&fieldValidation=Strict"));
        assert!(posts[1].1.ends_with("?fieldValidation=Strict"));
        assert_eq!(posts[0].2["metadata"]["name"], "resubmit-test");
        if let Some(root) = std::env::var_os("AIPERF_TEST_SUBMITTED_CR_DIR") {
            let root =
                std::path::PathBuf::from(root).join(if encoded { "encoded" } else { "authored" });
            std::fs::create_dir_all(&root).unwrap();
            let mut raw = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(root.join("requested.json"))
                .unwrap();
            raw.write_all(stub.real_request_body.lock().unwrap().as_ref().unwrap())
                .unwrap();
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(root.join("admitted.json"))
                .unwrap();
            serde_json::to_writer(file, stub.persisted.lock().unwrap().as_ref().unwrap()).unwrap();
        }
        assert_eq!(
            posts[0].2["spec"]["inlineRecords"],
            posts[1].2["spec"]["inlineRecords"]
        );
        assert_eq!(
            stub.persisted.lock().unwrap().as_ref().unwrap()["metadata"]["uid"],
            "created-uid"
        );
        assert_only_baseline_advisory_crd_read(&stub);
        assert!(
            stub.lock()
                .unwrap()
                .iter()
                .all(|call| !call.starts_with("DELETE"))
        );
    }
}

fn assert_only_baseline_advisory_crd_read(stub: &Stub) {
    let requests = stub.requests.lock().unwrap();
    let reads: Vec<_> = requests
        .iter()
        .filter(|(_, target, _)| target.contains("customresourcedefinitions"))
        .collect();
    assert_eq!(
        reads.len(),
        1,
        "explicit mode retains only the existing advisory read, not added routing/capability discovery"
    );
    assert_eq!(reads[0].0, "GET");
    assert_eq!(
        reads[0].1.split('?').next().unwrap(),
        "/apis/apiextensions.k8s.io/v1/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com"
    );
}

#[test]
fn carrier_explicit_operator_advisory_crd_forbidden_is_nonblocking() {
    for encoded in [false, true] {
        let (server, stub) = stub_carrier(None, false, "immediate", "advisory-forbidden");
        let output = run_inline_source_with_options(
            &server,
            &inline_source(),
            true,
            if encoded {
                &["--concurrency", "1"]
            } else {
                &[]
            },
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("AIPerfJob CRD could not be verified")
        );
        assert_only_baseline_advisory_crd_read(&stub);
        let posts = job_posts(&stub);
        assert_eq!(posts.len(), 2);
        assert!(posts[0].1.ends_with("?dryRun=All&fieldValidation=Strict"));
        assert!(posts[1].1.ends_with("?fieldValidation=Strict"));
        assert_eq!(posts[0].2["metadata"]["name"], "resubmit-test");
        assert_eq!(posts[1].2["metadata"]["name"], "resubmit-test");
        assert_eq!(
            posts[0].2["spec"]["inlineRecords"],
            posts[1].2["spec"]["inlineRecords"]
        );
        let persisted = stub.persisted.lock().unwrap();
        let created = persisted.as_ref().unwrap();
        assert_eq!(created["metadata"]["uid"], "created-uid");
        assert_eq!(
            created["spec"]["inlineRecords"],
            posts[1].2["spec"]["inlineRecords"]
        );
        assert!(
            stub.lock()
                .unwrap()
                .iter()
                .all(|call| !call.starts_with("DELETE"))
        );
    }
}

#[test]
fn carrier_terminal_probe_precedes_fenced_replacement() {
    for scenario in ["exact", "probe-collision"] {
        let (server, stub) = stub_carrier(
            Some(prior_job(serde_json::json!("Completed"))),
            false,
            "immediate",
            scenario,
        );
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let requests = stub.requests.lock().unwrap();
        let effects: Vec<_> = requests
            .iter()
            .filter(|(method, target, _)| method != "GET" && target.contains("/aiperfjobs"))
            .collect();
        let probes = if scenario == "probe-collision" { 3 } else { 1 };
        assert_eq!(effects.len(), probes + 2);
        for probe in &effects[..probes] {
            assert!(probe.1.contains("dryRun=All&fieldValidation=Strict"));
            assert!(probe.2["metadata"]["name"].is_null());
            assert_eq!(probe.2["metadata"]["generateName"], "aiperf-inline-probe-");
        }
        assert_eq!(effects[probes].0, "DELETE");
        assert_eq!(effects[probes].2["preconditions"]["uid"], "prior-uid");
        assert_eq!(effects[probes].2["preconditions"]["resourceVersion"], "17");
        assert_eq!(effects[probes + 1].2["metadata"]["name"], "resubmit-test");
        assert!(effects[probes + 1].1.ends_with("?fieldValidation=Strict"));
    }
}

#[test]
fn carrier_probe_failure_preserves_terminal_job_and_redacts_errors() {
    for scenario in [
        "dry-reject",
        "old-schema",
        "dry-prune",
        "dry-rewrite",
        "dry-malformed",
        "malformed-get",
        "reject-get",
    ] {
        let (server, stub) = stub_carrier(
            Some(prior_job(serde_json::json!("Completed"))),
            false,
            "immediate",
            scenario,
        );
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success(), "{scenario}");
        assert_carrier_response_privacy(&output);
        assert!(output.stdout.is_empty());
        assert_eq!(
            stub.persisted.lock().unwrap().as_ref().unwrap()["metadata"]["uid"],
            "prior-uid"
        );
        assert!(
            !stub
                .lock()
                .unwrap()
                .iter()
                .any(|call| call.starts_with("DELETE"))
        );
        assert!(
            job_posts(&stub)
                .iter()
                .all(|(_, target, _)| target.contains("dryRun=All"))
        );
    }
}

#[test]
fn carrier_exact_name_create_is_authoritative_and_never_adopts() {
    for scenario in [
        "final-reject",
        "final-conflict",
        "delete-reject",
        "delete-malformed",
    ] {
        let (server, stub) = stub_carrier(
            Some(prior_job(serde_json::json!("Completed"))),
            false,
            "immediate",
            scenario,
        );
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success(), "{scenario}");
        assert_carrier_response_privacy(&output);
        assert!(output.stdout.is_empty());
        let posts = job_posts(&stub);
        assert_eq!(
            posts.len(),
            if scenario.starts_with("delete-") {
                1
            } else {
                2
            }
        );
        assert!(posts[0].1.contains("dryRun=All&fieldValidation=Strict"));
        if posts.len() == 2 {
            assert!(posts[1].1.ends_with("?fieldValidation=Strict"));
        }
    }
}

#[test]
fn carrier_create_echo_mismatch_rolls_back_with_uid_and_resource_version() {
    for scenario in ["final-prune", "final-rewrite", "rollback-conflict"] {
        let (server, stub) = stub_carrier(None, false, "immediate", scenario);
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success(), "{scenario}");
        assert_carrier_response_privacy(&output);
        let requests = stub.requests.lock().unwrap();
        let deletes: Vec<_> = requests
            .iter()
            .filter(|(method, _, _)| method == "DELETE")
            .collect();
        assert_eq!(deletes.len(), 1);
        assert_eq!(deletes[0].2["preconditions"]["uid"], "created-uid");
        assert_eq!(deletes[0].2["preconditions"]["resourceVersion"], "23");
        drop(requests);
        assert_eq!(job_posts(&stub).len(), 2, "no fallback create");
        assert_eq!(
            stub.persisted.lock().unwrap().is_some(),
            scenario == "rollback-conflict"
        );
    }
}

#[test]
fn carrier_indeterminate_create_never_name_only_cleans_up() {
    for scenario in [
        "final-no-uid",
        "final-wrong-name",
        "final-malformed",
        "final-oversize",
    ] {
        let (server, stub) = stub_carrier(None, false, "immediate", scenario);
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success(), "{scenario}");
        assert_carrier_response_privacy(&output);
        assert!(String::from_utf8_lossy(&output.stderr).contains("indeterminate"));
        assert!(stub.persisted.lock().unwrap().is_some());
        assert!(
            !stub
                .lock()
                .unwrap()
                .iter()
                .any(|call| call.starts_with("DELETE"))
        );
        assert_eq!(job_posts(&stub).len(), 2);
    }
}

#[test]
fn carrier_nonterminal_and_ambiguous_names_never_probe_or_delete() {
    for phase in [
        "Pending",
        "Queued",
        "Initializing",
        "Running",
        "phase-private-canary",
    ] {
        let (server, stub) = stub_carrier(
            Some(prior_job(serde_json::json!(phase))),
            false,
            "immediate",
            "exact",
        );
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success());
        assert!(stub.lock().unwrap().is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(if phase == "phase-private-canary" {
            "unknown/unsupported"
        } else {
            phase
        }));
        assert!(!stderr.contains("phase-private-canary"));
    }
}

#[test]
fn carrier_create_rejection_distinguishes_definitive_and_ambiguous_effects() {
    for replaced in [false, true] {
        for scenario in [
            "final-bad-request",
            "final-forbidden",
            "final-conflict",
            "final-reject",
            "final-timeout",
            "final-server-error",
        ] {
            let (server, stub) = stub_carrier(
                replaced.then(|| prior_job(serde_json::json!("Completed"))),
                false,
                "immediate",
                scenario,
            );
            let output = run_inline_source(&server, &inline_source(), true);
            assert!(!output.status.success());
            assert_carrier_response_privacy(&output);
            let stderr = String::from_utf8_lossy(&output.stderr);
            if scenario == "final-conflict" {
                assert!(
                    stderr.contains(
                        "the name is already in use or its prior resource is still deleting"
                    ),
                    "{stderr}"
                );
                assert!(
                    stderr.contains(
                        "Pass --name to choose a different name, or delete the existing CR first."
                    ),
                    "{stderr}"
                );
                assert!(
                    stderr.contains("No existing resource was adopted."),
                    "{stderr}"
                );
                assert!(stderr.contains("HTTP 409"), "{stderr}");
            }
            let ambiguous = matches!(scenario, "final-timeout" | "final-server-error");
            assert_eq!(stderr.contains("indeterminate"), ambiguous, "{stderr}");
            assert_eq!(
                stderr.contains("no resource was created by this request"),
                !ambiguous,
                "{stderr}"
            );
            assert_eq!(
                stderr.contains("prior UID-fenced terminal job was removed"),
                replaced,
                "{stderr}"
            );
            assert!(output.stdout.is_empty());
            assert_eq!(job_posts(&stub).len(), 2);
            assert_eq!(
                stub.lock()
                    .unwrap()
                    .iter()
                    .filter(|call| call.starts_with("DELETE"))
                    .count(),
                usize::from(replaced),
                "no failure-time cleanup or retry"
            );
        }
    }
}

#[test]
fn carrier_terminal_prior_identity_is_exact_and_nonempty_before_probe() {
    for (field, value) in [
        ("name", "foreign"),
        ("namespace", "foreign"),
        ("uid", ""),
        ("resourceVersion", ""),
    ] {
        let mut prior = prior_job(serde_json::json!("Completed"));
        prior["metadata"][field] = serde_json::json!(value);
        let (server, stub) = stub_carrier(Some(prior), false, "immediate", "exact");
        let output = run_inline_source(&server, &inline_source(), true);
        assert!(!output.status.success(), "{field}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("trustworthy exact identity"));
        assert!(stub.lock().unwrap().is_empty());
        assert!(job_posts(&stub).is_empty());
    }
}

#[test]
fn noncarrier_submit_keeps_default_validation() {
    let (server, stub) = stub_apiserver(None, false);
    let output = kube_profile(
        &server,
        &profile_args(
            "http://stub.bench.svc:8000",
            &["--operator", "--name", "resubmit-test", "--detach"],
        ),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let posts = job_posts(&stub);
    assert_eq!(posts.len(), 1);
    assert!(!posts[0].1.contains("fieldValidation"));
    assert!(!posts[0].1.contains("dryRun"));
    assert!(posts[0].2["spec"]["inlineRecords"].is_null());
}

#[test]
fn old_schema_default_prunes_but_strict_dry_run_refuses() {
    let (server, stub) = stub_carrier(None, false, "immediate", "old-schema");
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("inline.yaml");
    std::fs::write(&path, inline_source()).unwrap();
    let mut args = inline_profile_args(path.to_str().unwrap(), true);
    args.push("--manifest-dry-run".to_owned());
    let preview = kube_profile(&server, &args);
    assert!(
        preview.status.success(),
        "{}",
        String::from_utf8_lossy(&preview.stderr)
    );
    let body = String::from_utf8(preview.stdout).unwrap();
    assert!(body.contains("inlineRecords"));
    let mut stream = std::net::TcpStream::connect(server.strip_prefix("http://").unwrap()).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();
    write!(stream, "POST /apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    assert!(!response.contains("inlineRecords"));
    assert!(!response.contains("18446744073709551616"));
    assert!(
        stub.persisted.lock().unwrap().as_ref().unwrap()["spec"]
            .get("inlineRecords")
            .is_none()
    );
    let (strict_server, strict_stub) = stub_carrier(None, false, "immediate", "old-schema");
    let output = run_inline_source(&strict_server, &inline_source(), true);
    assert!(!output.status.success());
    assert!(strict_stub.persisted.lock().unwrap().is_none());
    assert_eq!(job_posts(&strict_stub).len(), 1);
    assert_carrier_response_privacy(&output);
}

#[test]
fn carrier_long_name_near_limit_refuses_before_terminal_probe_or_delete() {
    const LIMIT: usize = 1_048_576;
    let name = "n".repeat(40);
    for explicit in [false, true] {
        let mut prior = prior_job(serde_json::json!("Completed"));
        prior["metadata"]["name"] = serde_json::json!(name);
        let (server, stub) = stub_carrier(Some(prior), false, "immediate", "exact");
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inline.yaml");
        std::fs::write(&path, inline_source()).unwrap();
        let mut args = inline_profile_args(path.to_str().unwrap(), explicit);
        *args
            .iter_mut()
            .find(|value| value.as_str() == "resubmit-test")
            .unwrap() = name.clone();
        args.push("--manifest-dry-run".to_owned());
        let preview = kube_profile(&server, &args);
        assert!(
            preview.status.success(),
            "{}",
            String::from_utf8_lossy(&preview.stderr)
        );
        let mut document: serde_json::Value = serde_json::from_slice(&preview.stdout).unwrap();
        document["spec"]["podTemplate"] = serde_json::json!({"annotations":{"padding":""}});
        let length = serde_json::to_vec(&document).unwrap().len();
        document["spec"]["podTemplate"]["annotations"]["padding"] =
            serde_json::json!("x".repeat(LIMIT - length));
        assert_eq!(serde_json::to_vec(&document).unwrap().len(), LIMIT);
        std::fs::write(&path, document.to_string()).unwrap();
        args.retain(|arg| arg != "--manifest-dry-run");
        let output = kube_profile(&server, &args);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("carriage budget"));
        assert!(
            stub.requests.lock().unwrap().is_empty(),
            "known oversized real wire must not reach shorter generated-name probe or terminal deletion"
        );
        assert_eq!(
            stub.persisted.lock().unwrap().as_ref().unwrap()["metadata"]["uid"],
            "prior-uid"
        );
    }
}

#[test]
fn carrier_public_cli_local_admission_precedes_mode_discovery_and_client_contact() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };
    let base: serde_json::Value =
        serde_yaml::from_str(&super::kube_benchmark_encoding::domain_inline_config(
            super::kube_benchmark_encoding::DOMAIN_RECORD_PAIRS[0],
        ))
        .unwrap();
    let mut malformed = serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob", "metadata":{"name":"resubmit-test"}, "spec":base.clone()});
    malformed["spec"]["benchmark"]["dataset"]
        .as_object_mut()
        .unwrap()
        .remove("records");
    malformed["spec"]["inlineRecords"] = serde_json::to_value(
        InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            "[]",
        )
        .unwrap(),
    )
    .unwrap();
    malformed["spec"]["inlineRecords"]["entries"][0]["phase"] =
        serde_json::json!("phase-private-canary");
    let mut oversized = serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob", "metadata":{"name":"resubmit-test"}, "spec":base.clone()});
    oversized["spec"]["podTemplate"] =
        serde_json::json!({"annotations":{"padding":"x".repeat(1_048_576)}});
    let mut private = base;
    private["benchmark"]["dataset"]["records"][0]["api_key"] =
        serde_json::json!("record-private-canary");
    for (document, boundary) in [
        (malformed, "inline records contract"),
        (oversized, "carriage budget"),
        (private, "record"),
    ] {
        for explicit in [false, true] {
            let source = document.to_string();
            let (server, stub) = stub_apiserver(None, false);
            let output = run_inline_source(&server, &source, explicit);
            assert!(!output.status.success());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(boundary), "{stderr}");
            assert!(!stderr.contains("phase-private-canary"));
            assert!(!stderr.contains("record-private-canary"));
            assert!(output.stdout.is_empty());
            assert!(
                stub.requests.lock().unwrap().is_empty(),
                "invalid source reached cluster before local refusal"
            );
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("invalid.yaml");
            std::fs::write(&path, source).unwrap();
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .arg("kube")
            .arg("profile")
            .args(inline_profile_args(path.to_str().unwrap(), explicit))
            .env_clear()
            .env("KUBECONFIG", dir.path().join("unusable-kubeconfig"))
            .env("NO_PROXY", "*")
            .output()
            .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success());
            assert!(
                stderr.contains(boundary),
                "local boundary was masked: {stderr}"
            );
            assert!(!stderr.contains("phase-private-canary"));
            assert!(!stderr.contains("record-private-canary"));
        }
    }
}

#[cfg(feature = "distributed")]
#[test]
fn automatic_direct_inline_carrier_keeps_wide_seed_and_literal_credentials() {
    for (explicit_direct, reference_overlay) in [(false, false), (false, true), (true, true)] {
        let (server, stub) = stub_carrier(None, false, "immediate", "no-crd");
        // Preserve the lossless wide hash IDs in the inline records rather than
        // round-tripping this authoring through serde_yaml::Value's i64 domain.
        let source = inline_source()
            .replacen("randomSeed: 42", "randomSeed: 18446744073709551615", 1)
            .replacen(
                "endpoint: {url:",
                "endpoint: {apiKey: direct-literal-credential-canary, url:",
                1,
            );
        let mut extra = Vec::new();
        if reference_overlay {
            extra.extend(["--model", "literal-${AIPERF_TEST_UNSET_MODEL}"]);
        }
        if explicit_direct {
            extra.push("--no-operator");
        }
        let output = run_inline_source_with_options(&server, &source, false, &extra);
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "{diagnostics}");
        assert!(!diagnostics.contains("direct-literal-credential-canary"));
        assert!(!diagnostics.contains("signed 64-bit integer domain"));
        assert!(!diagnostics.contains("Secret-backed pod env vars"));
        assert!(!diagnostics.contains("AIPERF_TEST_UNSET_MODEL"));
        let requests = stub.requests.lock().unwrap();
        let jobset = requests
            .iter()
            .find(|(method, target, body)| {
                method == "POST" && target.contains("/jobsets") && body["kind"] == "JobSet"
            })
            .expect("automatic CRD absence must submit a direct JobSet");
        assert_eq!(jobset.2["kind"], "JobSet");
        let config_map = requests
            .iter()
            .find(|(_, _, body)| {
                body["kind"] == "ConfigMap" && body["data"]["run_config.json"].is_string()
            })
            .expect("direct controller ConfigMap with run_config.json");
        let projection = aiperf_core::protocol::controller::decode_controller_projection(
            config_map.2["data"]["run_config.json"]
                .as_str()
                .expect("run_config.json text")
                .as_bytes(),
        )
        .expect("typed direct controller projection");
        assert_eq!(projection.inspection_run().random_seed, Some(u64::MAX));
        if reference_overlay {
            let models = projection
                .inspection_run()
                .cfg
                .models
                .as_ref()
                .expect("literal CLI model projection");
            assert_eq!(models.items[0].name, "literal-${AIPERF_TEST_UNSET_MODEL}");
        }
        assert!(
            requests
                .iter()
                .all(|(_, _, body)| body["kind"] != "AIPerfJob")
        );
    }
}

#[test]
fn terminal_jobs_are_replaced_and_absent_jobs_are_created() {
    for phase in [
        None,
        Some("Completed"),
        Some("Failed"),
        Some("Cancelled"),
        Some("cOmPlEtEd"),
    ] {
        let (server, mutations) = stub_apiserver(phase, false);
        let output = kube_profile(
            &server,
            &profile_args(
                "http://stub.bench.svc:8000",
                &["--operator", "--name", "resubmit-test"],
            ),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{phase:?}: {stderr}");
        let calls = mutations.lock().expect("calls");
        let deletes = calls
            .iter()
            .filter(|call| call.starts_with("DELETE"))
            .count();
        assert_eq!(deletes, usize::from(phase.is_some()), "{calls:?}");
        assert!(
            calls
                .iter()
                .any(|call| call
                    == "POST /apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs"),
            "{calls:?}"
        );
        if phase.is_some() {
            assert!(stderr.contains("Replacing terminal AIPerfJob resubmit-test"));
        }
        let response: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("submission JSON");
        assert_eq!(response["metadata"]["name"], "resubmit-test");
    }
}

#[test]
fn nonterminal_or_unknown_jobs_are_never_mutated() {
    for phase in [
        "Running",
        "Pending",
        "Queued",
        "Initializing",
        "Succeeded",
        "",
        "future",
    ] {
        let (server, mutations) = stub_apiserver(Some(phase), false);
        let output = kube_profile(
            &server,
            &profile_args(
                "http://stub.bench.svc:8000",
                &["--operator", "--name", "resubmit-test"],
            ),
        );
        assert!(!output.status.success(), "{phase}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Delete it first: kubectl delete aiperfjob resubmit-test -n bench"),
            "{stderr}"
        );
        assert!(mutations.lock().expect("calls").is_empty());
    }
}

#[test]
fn concurrent_create_conflict_has_a_named_remedy() {
    let (server, mutations) = stub_apiserver(None, true);
    let output = kube_profile(
        &server,
        &profile_args(
            "http://stub.bench.svc:8000",
            &["--operator", "--name", "resubmit-test"],
        ),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("Cannot create AIPerfJob bench/resubmit-test"),
        "{stderr}"
    );
    assert!(!stderr.contains("raw conflict witness"), "{stderr}");
    assert!(
        !mutations
            .lock()
            .expect("calls")
            .iter()
            .any(|call| call.starts_with("DELETE"))
    );
}

#[test]
fn absent_phase_and_identity_fail_closed() {
    let mut cases = Vec::new();
    for phase in [
        serde_json::Value::Null,
        serde_json::json!(17),
        serde_json::json!({}),
    ] {
        cases.push((prior_job(phase), "present without a reported phase"));
    }
    let mut missing = prior_job(serde_json::json!("Completed"));
    missing.as_object_mut().expect("object").remove("status");
    cases.push((missing, "present without a reported phase"));
    for key in ["uid", "resourceVersion"] {
        let mut missing = prior_job(serde_json::json!("Completed"));
        missing["metadata"]
            .as_object_mut()
            .expect("metadata")
            .remove(key);
        cases.push((missing, "refusing replacement"));
    }
    for (prior, diagnostic) in cases {
        let (server, calls) = stub_with_object(Some(prior), false, "immediate");
        let output = kube_profile(
            &server,
            &profile_args(
                "http://stub.bench.svc:8000",
                &["--operator", "--name", "resubmit-test"],
            ),
        );
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(diagnostic),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(calls.lock().expect("calls").is_empty());
    }
}

#[test]
fn deletion_races_do_not_delete_or_adopt_a_new_job() {
    for deletion in ["conflict", "replaced", "delayed", "stuck"] {
        let (server, calls) = stub_with_object(
            Some(prior_job(serde_json::json!("Completed"))),
            false,
            deletion,
        );
        let output = kube_profile(
            &server,
            &profile_args(
                "http://stub.bench.svc:8000",
                &["--operator", "--name", "resubmit-test"],
            ),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.success(),
            deletion == "delayed",
            "{deletion}: {stderr}"
        );
        let calls = calls.lock().expect("calls");
        assert_eq!(
            calls
                .iter()
                .filter(|call| call.starts_with("DELETE"))
                .count(),
            1
        );
        assert_eq!(
            calls.iter().filter(|call| call.starts_with("POST")).count(),
            usize::from(deletion == "delayed")
        );
        if deletion == "conflict" {
            assert!(
                stderr.contains("resource changed or deletion was denied"),
                "{stderr}"
            );
        }
        if deletion == "stuck" {
            assert!(
                stderr.contains("still deleting; inspect finalizers before retrying"),
                "{stderr}"
            );
        }
        if deletion == "replaced" {
            assert!(
                stderr.contains("was concurrently replaced; refusing resubmit"),
                "{stderr}"
            );
        }
    }
}

#[test]
fn default_mode_replaces_terminal_job_after_crd_discovery() {
    let (server, calls) = stub_apiserver(Some("Completed"), false);
    let output = kube_profile(
        &server,
        &profile_args("http://stub.bench.svc:8000", &["--name", "resubmit-test"]),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("AIPerfJob CRD detected, using operator mode"));
    assert!(stderr.contains("Replacing terminal AIPerfJob resubmit-test"));
    assert_eq!(
        calls
            .lock()
            .expect("calls")
            .iter()
            .filter(|call| call.starts_with("DELETE"))
            .count(),
        1
    );
}

#[test]
fn terminal_sweep_name_conflict_never_triggers_deletion() {
    let (server, calls) = stub_apiserver(Some("Completed"), true);
    let dir = tempfile::tempdir().expect("sweep fixture");
    let config = dir.path().join("sweep.yaml");
    std::fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
"#,
    )
    .expect("sweep config");
    let args = vec![
        "--config".to_owned(),
        config.to_string_lossy().into_owned(),
        "--name".to_owned(),
        "resubmit-test".to_owned(),
        "-n".to_owned(),
        "bench".to_owned(),
    ];
    let output = kube_command(&server, "sweep", &args);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("Cannot create AIPerfSweep bench/resubmit-test"),
        "{stderr}"
    );
    assert!(!stderr.contains("raw conflict witness"), "{stderr}");
    let calls = calls.lock().expect("calls");
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert!(
        calls[0].starts_with("POST ") && calls[0].ends_with("/aiperfsweeps"),
        "{calls:?}"
    );
}

#[test]
fn different_unnamed_runs_do_not_replace_the_fixed_default() {
    let (server, calls) = stub_apiserver(None, false);
    let first = kube_profile(
        &server,
        &profile_args("http://stub.bench.svc:8000", &["--operator"]),
    );
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    calls.lock().expect("calls").clear();
    let mut second_args = profile_args("http://stub.bench.svc:8000", &["--operator"]);
    second_args[1] = "different/model".to_owned();
    let second = kube_profile(&server, &second_args);
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        !second.status.success(),
        "second unnamed model must refuse: {stderr}"
    );
    assert!(stderr.contains("Pass --name"), "{stderr}");
    assert!(
        calls.lock().expect("calls").is_empty(),
        "unnamed collision must never mutate"
    );
}

#[test]
fn authored_cr_name_is_explicit_for_terminal_replacement() {
    let (server, calls) = stub_apiserver(None, false);
    let preview = kube_profile(
        &server,
        &profile_args(
            "http://stub.bench.svc:8000",
            &[
                "--operator",
                "--name",
                "resubmit-test",
                "--manifest-dry-run",
            ],
        ),
    );
    assert!(
        preview.status.success(),
        "{}",
        String::from_utf8_lossy(&preview.stderr)
    );
    let dir = tempfile::tempdir().expect("authored CR fixture");
    let config = dir.path().join("job.json");
    let mut authored: serde_json::Value =
        serde_json::from_slice(&preview.stdout).expect("preview CR");
    authored["spec"]["schemaVersion"] = serde_json::json!("2.0");
    authored["spec"]["benchmark"]["dataset"] = serde_json::json!({"prompts":{"isl":8,"osl":4}});
    authored["spec"]["benchmark"]["phases"] =
        serde_json::json!({"type":"concurrency","requests":1,"concurrency":1});
    std::fs::write(&config, serde_json::to_vec(&authored).expect("encode CR")).expect("write CR");
    let args = vec![
        "--operator".to_owned(),
        "--config".to_owned(),
        config.to_string_lossy().into_owned(),
        "-n".to_owned(),
        "bench".to_owned(),
    ];
    let first = kube_profile(&server, &args);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    calls.lock().expect("calls").clear();
    let second = kube_profile(&server, &args);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(
        calls
            .lock()
            .expect("calls")
            .iter()
            .filter(|call| call.starts_with("DELETE"))
            .count(),
        1
    );
}

#[test]
fn hostile_phase_is_bounded_and_safe_in_refusal() {
    let phase = format!("\x1b[31mRunning\n{}", "x".repeat(4096));
    let (server, calls) = stub_apiserver(Some(&phase), false);
    let output = kube_profile(
        &server,
        &profile_args(
            "http://stub.bench.svc:8000",
            &["--operator", "--name", "resubmit-test"],
        ),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(!stderr.contains('\x1b'), "{stderr}");
    assert!(
        !stderr.contains(&"x".repeat(65)),
        "phase diagnostic must be bounded"
    );
    assert!(calls.lock().expect("calls").is_empty());
}
