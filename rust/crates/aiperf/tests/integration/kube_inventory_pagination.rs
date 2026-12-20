// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public native inventory and log consumers over real, ordered HTTP pages.

use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    fs::File,
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, Command, Output, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use wait_timeout::ChildExt as _;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_OUTPUT_BYTES: u64 = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(3);
const CHILD_TIMEOUT: Duration = Duration::from_secs(30);
const JOB_TOKEN: &str = "jobs+/= &?first";
const JOBSET_TOKEN: &str = "jobsets+/=&? next";
const EMPTY_PAGE_TOKEN: &str = "after-empty/%+ =second";
const SWEEP_TOKEN: &str = "sweeps+/=& next";
const POD_TOKEN: &str = "pods+/=&? next";
const RAW_LOG: &[u8] = b"raw\x00\xff first\r\n\xe2\x82\xac\nlast-without-newline";

type Query = BTreeMap<String, String>;

#[derive(Debug, PartialEq)]
struct WireRequest {
    path: String,
    query: Query,
}

struct Step {
    request: WireRequest,
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
}

fn query(pairs: &[(&str, &str)]) -> Query {
    pairs
        .iter()
        .map(|(key, value)| ((*key).into(), (*value).into()))
        .collect()
}

impl Step {
    fn json(path: &str, query: Query, body: Value) -> Self {
        Self {
            request: WireRequest {
                path: path.into(),
                query,
            },
            status: 200,
            content_type: "application/json",
            body: serde_json::to_vec(&body).unwrap(),
        }
    }
}

/// This fixture accepts only GETs without a body. Header acquisition has both a
/// byte bound and an absolute deadline, not merely a timeout reset by each read.
fn read_request(stream: &mut TcpStream) -> Result<WireRequest, String> {
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut bytes = Vec::new();
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or("request header deadline")?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|error| error.to_string())?;
        let mut buffer = [0; 1024];
        let count = stream
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if count == 0 {
            return Err("request closed before headers".into());
        }
        bytes.extend_from_slice(&buffer[..count]);
        if bytes.len() > MAX_HEADER_BYTES {
            return Err("oversized fixture request".into());
        }
        if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            if bytes.len() != end + 4 {
                return Err("unexpected GET body".into());
            }
            let headers = std::str::from_utf8(&bytes[..end]).map_err(|error| error.to_string())?;
            let mut lines = headers.split("\r\n");
            let words = lines
                .next()
                .ok_or("missing request line")?
                .split_whitespace()
                .collect::<Vec<_>>();
            if words.len() != 3 || words[0] != "GET" || words[2] != "HTTP/1.1" {
                return Err("unexpected request method or protocol".into());
            }
            for line in lines {
                let (name, value) = line.split_once(':').ok_or("malformed header")?;
                if name.eq_ignore_ascii_case("transfer-encoding")
                    || (name.eq_ignore_ascii_case("content-length") && value.trim() != "0")
                {
                    return Err("GET unexpectedly carries a body".into());
                }
            }
            let url = url::Url::parse(&format!("http://fixture{}", words[1]))
                .map_err(|error| error.to_string())?;
            let pairs = url
                .query_pairs()
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect::<Vec<_>>();
            let query: Query = pairs.iter().cloned().collect();
            if query.len() != pairs.len() {
                return Err("duplicate query key".into());
            }
            return Ok(WireRequest {
                path: url.path().to_owned(),
                query,
            });
        }
    }
}

/// Joined listener custody: shutdown wakes a blocked accept, and socket IO is
/// deadline-bounded. No serving thread or accepted stream outlives this fixture.
struct ApiFixture {
    address: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<Vec<WireRequest>, String>>>,
}

impl ApiFixture {
    fn new(steps: Vec<Step>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let worker = std::thread::spawn(move || {
            let mut steps: VecDeque<_> = steps.into();
            let mut observed = Vec::new();
            while !stopping.load(Ordering::Acquire) {
                let (mut stream, _) = listener.accept().map_err(|error| error.to_string())?;
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                let request = read_request(&mut stream)?;
                let step = steps
                    .pop_front()
                    .ok_or_else(|| format!("unexpected extra API call: {request:?}"))?;
                if request != step.request {
                    return Err(format!("expected {:?}, got {request:?}", step.request));
                }
                observed.push(request);
                stream
                    .set_write_timeout(Some(IO_TIMEOUT))
                    .map_err(|error| error.to_string())?;
                let header = format!(
                    "HTTP/1.1 {} Fixture\r\ncontent-type: {}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    step.status,
                    step.content_type,
                    step.body.len()
                );
                stream
                    .write_all(header.as_bytes())
                    .and_then(|()| stream.write_all(&step.body))
                    .map_err(|error| error.to_string())?;
            }
            if !steps.is_empty() {
                return Err(format!(
                    "{} expected API requests were never made",
                    steps.len()
                ));
            }
            Ok(observed)
        });
        Self {
            address,
            stop,
            worker: Some(worker),
        }
    }

    fn shutdown(&mut self) -> Result<Vec<WireRequest>, String> {
        self.stop.store(true, Ordering::Release);
        // A wake connection is recognized by the stop flag before any read.
        let _ = TcpStream::connect_timeout(&self.address, IO_TIMEOUT);
        self.worker
            .take()
            .ok_or("fixture already joined")?
            .join()
            .map_err(|_| "fixture server panicked".to_owned())?
    }

    fn finish(mut self) -> Vec<WireRequest> {
        self.shutdown()
            .unwrap_or_else(|error| panic!("fake API: {error}"))
    }
}

impl Drop for ApiFixture {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.shutdown();
        }
    }
}

/// Kill and reap even when a watchdog/read assertion unwinds the test.
struct GuardedChild(Option<Child>);
impl Drop for GuardedChild {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn bounded_output(file: &mut File) -> Vec<u8> {
    use std::io::{Seek as _, SeekFrom};
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut bytes = Vec::new();
    file.take(MAX_OUTPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(
        bytes.len() as u64 <= MAX_OUTPUT_BYTES,
        "fixture output exceeded its read budget"
    );
    bytes
}

fn run_native(steps: Vec<Step>, arguments: &[&str]) -> (Output, Vec<WireRequest>) {
    let fixture = ApiFixture::new(steps);
    let home = tempfile::tempdir().unwrap();
    let config = home.path().join("kubeconfig");
    std::fs::write(&config,format!("apiVersion: v1\nkind: Config\nclusters:\n- name: fixture\n  cluster:\n    server: http://{}\ncontexts:\n- name: fixture\n  context:\n    cluster: fixture\n    user: fixture\n    namespace: bench\ncurrent-context: fixture\nusers:\n- name: fixture\n  user: {{}}\n",fixture.address)).unwrap();
    let mut stdout = tempfile::tempfile().unwrap();
    let mut stderr = tempfile::tempfile().unwrap();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    crate::common::scrub_ambient_aiperf_env(&mut command);
    command
        .args(arguments)
        .args([
            "--kubeconfig",
            config.to_str().unwrap(),
            "--kube-context",
            "fixture",
        ])
        .current_dir(home.path())
        .env("KUBECONFIG", &config)
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .stdin(Stdio::null())
        .stdout(stdout.try_clone().unwrap())
        .stderr(stderr.try_clone().unwrap());
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy();
        if key.starts_with("KUBERNETES_SERVICE_")
            || key.starts_with("KUBE_RS_")
            || matches!(
                key.to_ascii_lowercase().as_str(),
                "http_proxy" | "https_proxy" | "all_proxy" | "no_proxy"
            )
        {
            command.env_remove(name);
        }
    }
    let mut child = GuardedChild(Some(command.spawn().unwrap()));
    let status = child
        .0
        .as_mut()
        .unwrap()
        .wait_timeout(CHILD_TIMEOUT)
        .unwrap();
    let Some(status) = status else {
        // Reap before reading outputs and before releasing the listener.
        drop(child);
        let diagnostic = bounded_output(&mut stderr);
        panic!(
            "native pagination witness exceeded watchdog: {}",
            String::from_utf8_lossy(&diagnostic)
        );
    };
    // wait_timeout has observed/reaped the exit. Leave no live child on success.
    let _ = child.0.take();
    let output = Output {
        status,
        stdout: bounded_output(&mut stdout),
        stderr: bounded_output(&mut stderr),
    };
    let observed = fixture.finish();
    (output, observed)
}

fn collection(kind: &str, items: Vec<Value>, continuation: Option<&str>) -> Value {
    let mut body = json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":format!("{kind}List"),"metadata":{"resourceVersion":"42"},"items":items});
    if kind == "Pod" {
        body["apiVersion"] = json!("v1");
    }
    if kind == "JobSet" {
        body["apiVersion"] = json!("jobset.x-k8s.io/v1alpha2");
    }
    if let Some(token) = continuation {
        body["metadata"]["continue"] = json!(token);
    }
    body
}

fn workload(kind: &str, name: &str) -> Value {
    json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":kind,
        "metadata":{"name":name,"namespace":"bench","uid":format!("{name}-uid"),"resourceVersion":"42"},
        "spec":{"benchmark":{"model":"fixture-model"}},"status":{"phase":"Running"}})
}

fn direct_jobset(name: &str, terminal_condition: Option<&str>) -> Value {
    let conditions = terminal_condition
        .map(|kind| vec![json!({"type": kind, "status": "True"})])
        .unwrap_or_default();
    json!({
        "apiVersion": "jobset.x-k8s.io/v1alpha2",
        "kind": "JobSet",
        "metadata": {
            "name": name,
            "namespace": "bench",
            "uid": format!("{name}-uid"),
            "resourceVersion": "42",
            "labels": {"aiperf.nvidia.com/job-id": name}
        },
        "spec": {"replicatedJobs": []},
        "status": {"conditions": conditions}
    })
}

fn direct_pod(job_id: &str) -> Value {
    json!({
        "metadata": {
            "name": format!("{job_id}-worker"),
            "namespace": "bench",
            "ownerReferences": [{
                "apiVersion": "jobset.x-k8s.io/v1alpha2",
                "kind": "JobSet",
                "name": job_id,
                "uid": format!("{job_id}-uid"),
                "controller": true
            }]
        },
        "spec": {"containers": [{"name": "worker", "image": "fixture"}]},
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}]
        }
    })
}

#[test]
fn native_list_collects_all_pages_in_api_order_as_one_full_json_array() {
    // Both public snapshot LIST owners: explicit namespace and all namespaces.
    for scoped in [true, false] {
        let custom = if scoped {
            "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench"
        } else {
            "/apis/aiperf.nvidia.com/v1alpha1"
        };
        let direct = if scoped {
            "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets"
        } else {
            "/apis/jobset.x-k8s.io/v1alpha2/jobsets"
        };
        let jobs = format!("{custom}/aiperfjobs");
        let sweeps = format!("{custom}/aiperfsweeps");
        let first = workload("AIPerfJob", "z-first");
        let last = workload("AIPerfJob", "a-last");
        let sweep_first = workload("AIPerfSweep", "z-sweep");
        let sweep_last = workload("AIPerfSweep", "a-sweep");
        let steps = vec![
            Step::json(
                &jobs,
                query(&[("limit", "1000")]),
                collection("AIPerfJob", vec![first.clone()], Some(JOB_TOKEN)),
            ),
            Step::json(
                &jobs,
                query(&[("limit", "1000"), ("continue", JOB_TOKEN)]),
                collection("AIPerfJob", vec![], Some(EMPTY_PAGE_TOKEN)),
            ),
            Step::json(
                &jobs,
                query(&[("limit", "1000"), ("continue", EMPTY_PAGE_TOKEN)]),
                collection("AIPerfJob", vec![last.clone()], None),
            ),
            Step::json(
                &sweeps,
                query(&[("limit", "1000")]),
                collection("AIPerfSweep", vec![sweep_first.clone()], Some(SWEEP_TOKEN)),
            ),
            Step::json(
                &sweeps,
                query(&[("limit", "1000"), ("continue", SWEEP_TOKEN)]),
                collection("AIPerfSweep", vec![sweep_last.clone()], Some("")),
            ),
            Step::json(
                direct,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", "aiperf.nvidia.com/job-id"),
                ]),
                collection("JobSet", vec![], None),
            ),
        ];
        let args = if scoped {
            vec!["kube", "list", "--json", "-n", "bench"]
        } else {
            vec!["kube", "list", "--json", "--all-namespaces"]
        };
        let (output, observed) = run_native(steps, &args);
        assert!(
            output.status.success(),
            "scoped={scoped}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected = json!([first, last, sweep_first, sweep_last]);
        let actual: Value =
            serde_json::from_slice(&output.stdout).expect("one complete JSON document on stdout");
        assert_eq!(actual, expected);
        assert!(output.stdout.ends_with(b"]\n"));
        assert_eq!(
            output.stdout.iter().filter(|byte| **byte == b'\n').count(),
            1
        );
        assert_eq!(observed.len(), 6);
    }
}

#[test]
fn native_list_collects_direct_jobset_and_owned_pod_pages() {
    let jobs = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs";
    let sweeps = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps";
    let direct = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets";
    let pods = "/api/v1/namespaces/bench/pods";
    let jobset = direct_jobset("direct-run", None);
    let pod = direct_pod("direct-run");
    let steps = vec![
        Step::json(
            jobs,
            query(&[("limit", "1000")]),
            collection("AIPerfJob", vec![], None),
        ),
        Step::json(
            sweeps,
            query(&[("limit", "1000")]),
            collection("AIPerfSweep", vec![], None),
        ),
        Step::json(
            direct,
            query(&[
                ("limit", "1000"),
                ("labelSelector", "aiperf.nvidia.com/job-id"),
            ]),
            collection("JobSet", vec![], Some(JOBSET_TOKEN)),
        ),
        Step::json(
            direct,
            query(&[
                ("limit", "1000"),
                ("labelSelector", "aiperf.nvidia.com/job-id"),
                ("continue", JOBSET_TOKEN),
            ]),
            collection("JobSet", vec![jobset.clone()], None),
        ),
        Step::json(
            pods,
            query(&[
                ("limit", "1000"),
                ("labelSelector", "aiperf.nvidia.com/job-id=direct-run"),
            ]),
            collection("Pod", vec![], Some(POD_TOKEN)),
        ),
        Step::json(
            pods,
            query(&[
                ("limit", "1000"),
                ("labelSelector", "aiperf.nvidia.com/job-id=direct-run"),
                ("continue", POD_TOKEN),
            ]),
            collection("Pod", vec![pod], None),
        ),
    ];
    let (output, observed) = run_native(steps, &["kube", "list", "--json", "-n", "bench"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut expected = jobset;
    expected["status"]["phase"] = json!("Running");
    expected["deploymentMode"] = json!("direct");
    expected["jobId"] = json!("direct-run");
    expected["status"]["podInventoryVerified"] = json!(true);
    expected["status"]["podInventoryError"] = json!(null);
    expected["status"]["pods"] = json!(1);
    expected["status"]["readyPods"] = json!(1);
    let expected = json!([expected]);
    let actual: Value =
        serde_json::from_slice(&output.stdout).expect("one complete direct JSON document");
    assert_eq!(actual, expected);
    assert!(output.stdout.ends_with(b"]\n"));
    assert_eq!(
        output.stdout.iter().filter(|byte| **byte == b'\n').count(),
        1
    );
    assert_eq!(observed.len(), 6);
}

#[test]
fn native_list_direct_pod_page_failure_discards_partial_inventory() {
    let jobs = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs";
    let sweeps = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps";
    let direct = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets";
    let pods = "/api/v1/namespaces/bench/pods";
    let jobset = direct_jobset("direct-degraded", None);
    let selector = "aiperf.nvidia.com/job-id=direct-degraded";
    let mut failure = Step::json(
        pods,
        query(&[
            ("limit", "1000"),
            ("labelSelector", selector),
            ("continue", POD_TOKEN),
        ]),
        json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":410,"reason":"Expired","message":"direct Pod continuation expired"}),
    );
    failure.status = 410;
    let (output, observed) = run_native(
        vec![
            Step::json(
                jobs,
                query(&[("limit", "1000")]),
                collection("AIPerfJob", vec![], None),
            ),
            Step::json(
                sweeps,
                query(&[("limit", "1000")]),
                collection("AIPerfSweep", vec![], None),
            ),
            Step::json(
                direct,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", "aiperf.nvidia.com/job-id"),
                ]),
                collection("JobSet", vec![jobset.clone()], None),
            ),
            Step::json(
                pods,
                query(&[("limit", "1000"), ("labelSelector", selector)]),
                collection("Pod", vec![direct_pod("direct-degraded")], Some(POD_TOKEN)),
            ),
            failure,
        ],
        &["kube", "list", "--json", "-n", "bench"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut expected = jobset;
    expected["status"]["phase"] = json!("Unknown");
    expected["deploymentMode"] = json!("direct");
    expected["jobId"] = json!("direct-degraded");
    expected["status"]["podInventoryVerified"] = json!(false);
    expected["status"]["podInventoryError"] =
        json!("Pod inventory or ownership could not be verified");
    expected["status"]["pods"] = json!(null);
    expected["status"]["readyPods"] = json!(null);
    let actual: Value = serde_json::from_slice(&output.stdout).expect("direct degraded JSON");
    assert_eq!(actual, json!([expected]));
    assert!(output.stdout.ends_with(b"]\n"));
    assert_eq!(
        output.stdout.iter().filter(|byte| **byte == b'\n').count(),
        1
    );
    assert_eq!(observed.len(), 5);
}

#[test]
fn native_cleanup_selects_a_later_page_direct_jobset_without_mutating() {
    let jobs = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs";
    let sweeps = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps";
    let direct = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets";
    let pods = "/api/v1/namespaces/bench/pods";
    let selector = "aiperf.nvidia.com/job-id=direct-done";
    let (output, observed) = run_native(
        vec![
            Step::json(
                jobs,
                query(&[("limit", "1000")]),
                collection("AIPerfJob", vec![], None),
            ),
            Step::json(
                sweeps,
                query(&[("limit", "1000")]),
                collection("AIPerfSweep", vec![], None),
            ),
            Step::json(
                direct,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", "aiperf.nvidia.com/job-id"),
                ]),
                collection("JobSet", vec![], Some(JOBSET_TOKEN)),
            ),
            Step::json(
                direct,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", "aiperf.nvidia.com/job-id"),
                    ("continue", JOBSET_TOKEN),
                ]),
                collection(
                    "JobSet",
                    vec![direct_jobset("direct-done", Some("Completed"))],
                    None,
                ),
            ),
            Step::json(
                pods,
                query(&[("limit", "1000"), ("labelSelector", selector)]),
                collection("Pod", vec![], None),
            ),
        ],
        &["kube", "cleanup", "--manifest-dry-run", "-n", "bench"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"Would delete JobSet direct-done\n");
    assert_eq!(observed.len(), 5, "the GET-only fixture saw no mutation");
}

#[test]
fn native_cleanup_aborts_before_mutation_when_a_direct_page_fails() {
    let jobs = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs";
    let sweeps = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps";
    let direct = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets";
    let mut failure = Step::json(
        direct,
        query(&[
            ("limit", "1000"),
            ("labelSelector", "aiperf.nvidia.com/job-id"),
            ("continue", JOBSET_TOKEN),
        ]),
        json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":410,"reason":"Expired","message":"direct JobSet continuation expired"}),
    );
    failure.status = 410;
    let (output, observed) = run_native(
        vec![
            Step::json(
                jobs,
                query(&[("limit", "1000")]),
                collection("AIPerfJob", vec![], None),
            ),
            Step::json(
                sweeps,
                query(&[("limit", "1000")]),
                collection("AIPerfSweep", vec![], None),
            ),
            Step::json(
                direct,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", "aiperf.nvidia.com/job-id"),
                ]),
                collection(
                    "JobSet",
                    vec![direct_jobset("direct-done", Some("Completed"))],
                    Some(JOBSET_TOKEN),
                ),
            ),
            failure,
        ],
        &["kube", "cleanup", "--force", "-n", "bench"],
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("discover direct JobSets"), "{error}");
    assert!(
        error.contains("direct JobSet continuation expired"),
        "{error}"
    );
    assert_eq!(
        observed.len(),
        4,
        "failure precedes target resolution and the GET-only fixture saw no mutation"
    );
}

#[test]
fn native_list_later_page_api_failure_emits_no_successful_partial_json() {
    for code in [403, 404, 410, 500] {
        let jobs = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs";
        let mut failure = Step::json(
            jobs,
            query(&[("limit", "1000"), ("continue", JOB_TOKEN)]),
            json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"reason":"FixtureFailure","message":"later-page fixture refusal"}),
        );
        failure.status = code;
        let (output, observed) = run_native(
            vec![
                Step::json(
                    jobs,
                    query(&[("limit", "1000")]),
                    collection(
                        "AIPerfJob",
                        vec![workload("AIPerfJob", "first-page-only")],
                        Some(JOB_TOKEN),
                    ),
                ),
                failure,
            ],
            &["kube", "list", "--json", "-n", "bench"],
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "page status {code}: {output:?}"
        );
        assert!(
            output.stdout.is_empty(),
            "page status {code} leaked partial output: {:?}",
            output.stdout
        );
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains("list AIPerfJob"),
            "page status {code}: {error}"
        );
        assert!(
            error.contains("later-page fixture refusal"),
            "page status {code}: {error}"
        );
        assert_eq!(
            observed.len(),
            2,
            "no next collection or restart after a failed page"
        );
    }
}

#[test]
fn native_logs_pages_pod_selection_preserves_selector_and_raw_log_bytes() {
    let pods = "/api/v1/namespaces/bench/pods";
    let selector = "aiperf.nvidia.com/job-id=bench-run";
    let pod = |name: &str| json!({"metadata":{"name":name,"namespace":"bench"},"spec":{"containers":[{"name":"worker","image":"fixture"},{"name":"sidecar","image":"fixture"}]}});
    let mut log = Step::json(
        "/api/v1/namespaces/bench/pods/a-selected/log",
        query(&[
            ("container", "worker"),
            ("tailLines", "3"),
            ("previous", "true"),
            ("timestamps", "true"),
        ]),
        Value::Null,
    );
    log.content_type = "text/plain";
    log.body = RAW_LOG.to_vec();
    let (output, observed) = run_native(
        vec![
            Step::json(
                pods,
                query(&[("limit", "1000"), ("labelSelector", selector)]),
                collection("Pod", vec![pod("z-first")], Some(POD_TOKEN)),
            ),
            Step::json(
                pods,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", selector),
                    ("continue", POD_TOKEN),
                ]),
                collection("Pod", vec![], Some(EMPTY_PAGE_TOKEN)),
            ),
            Step::json(
                pods,
                query(&[
                    ("limit", "1000"),
                    ("labelSelector", selector),
                    ("continue", EMPTY_PAGE_TOKEN),
                ]),
                collection("Pod", vec![pod("a-selected")], Some("")),
            ),
            log,
        ],
        &[
            "kube",
            "logs",
            "bench-run",
            "-n",
            "bench",
            "--pod",
            "a-selected",
            "--container",
            "worker",
            "--tail",
            "3",
            "--previous",
            "--timestamps",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.stdout, RAW_LOG,
        "snapshot output must not decode, prefix, or add a newline"
    );
    assert_eq!(
        observed.len(),
        4,
        "all pod pages precede the only selected log stream"
    );
    assert_eq!(
        observed[3].path,
        "/api/v1/namespaces/bench/pods/a-selected/log"
    );
}
