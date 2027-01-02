// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native direct submission, inventory and UID-fenced resource custody.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

fn bounded_watch(cluster: &Cluster) -> Output {
    bounded_watch_args(cluster, &["kube", "list", "--watch", "-n", "bench"])
}

fn bounded_watch_args(cluster: &Cluster, args: &[&str]) -> Output {
    let mut child = cluster
        .command(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("filtered watch did not stop at its event budget");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    child.wait_with_output().unwrap()
}

#[test]
fn explicit_selection_ignores_debug_url_override_while_ambient_selection_honors_it() {
    for selection in ["ambient", "path", "context"] {
        let cluster = Cluster::new();
        let path = cluster.directory.path().join("config");
        let mut arguments = vec![
            "kube",
            "profile",
            "--no-operator",
            "--name",
            "run",
            "--model",
            "m",
            "--url",
            "http://endpoint.invalid:8000",
            "--image",
            "aiperf:test",
            "-n",
            "bench",
        ];
        match selection {
            "path" => arguments.extend(["--kubeconfig", path.to_str().unwrap()]),
            "context" => arguments.extend(["--kube-context", "fake"]),
            _ => {}
        }
        let output = cluster
            .command(&arguments)
            .env_remove("KUBE_RS_DEBUG_IMPERSONATE_USER")
            .env_remove("KUBE_RS_DEBUG_IMPERSONATE_GROUP")
            .env("KUBE_RS_DEBUG_OVERRIDE_URL", "http://127.0.0.1:1")
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            selection != "ambient",
            "{selection}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            cluster.state.lock().unwrap().objects.len(),
            if selection == "ambient" { 0 } else { 5 }
        );
    }
}

#[test]
fn invalid_namespaces_never_reach_the_kubernetes_api() {
    let cluster = Cluster::new();
    for namespace in ["bench/../../secrets", "bench?query", "Upper", "bench.foo"] {
        for leaf in ["list", "attach", "shutdown"] {
            let mut arguments = vec!["kube", leaf];
            if leaf != "list" {
                arguments.extend(["--job-id", "run"]);
            }
            arguments.extend(["--namespace", namespace]);
            let output = cluster.run(&arguments);
            assert!(!output.status.success(), "{leaf} {namespace}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("namespace"),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                cluster.state.lock().unwrap().requests,
                0,
                "{leaf} {namespace}"
            );
        }
    }
    let path = cluster.directory.path().join("config");
    let initial = std::fs::read_to_string(&path).unwrap();
    std::fs::write(
        &path,
        initial.replace("namespace: bench", "namespace: Upper"),
    )
    .unwrap();
    for leaf in ["list", "attach", "shutdown"] {
        let mut arguments = vec!["kube", leaf];
        if leaf != "list" {
            arguments.extend(["--job-id", "run"]);
        }
        let output = cluster.run(&arguments);
        assert!(!output.status.success(), "{leaf}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("namespace"),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(cluster.state.lock().unwrap().requests, 0, "{leaf}");
    }
}

#[test]
fn watch_without_any_supported_crds_fails_without_reconnecting() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().absent_watch = true;
    let output = bounded_watch(&cluster);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("no supported AIPerf or JobSet CRDs installed")
    );
    // The baseline LISTs run before any watch: the job and sweep collections
    // 404 and are never watched, while the JobSet LIST succeeds, so exactly one
    // watch (the JobSet one) is attempted. It 404s, every collection is then
    // absent, and the command fails instead of reconnecting for more.
    assert_eq!(cluster.state.lock().unwrap().watch_requests, 1);
}

#[test]
fn direct_delete_allows_default_pod_grace_and_gc_before_support_cleanup() {
    let cluster = Cluster::new();
    cluster.submit();
    cluster.state.lock().unwrap().jobset_delete_delay = std::time::Duration::from_secs(31);
    let mut child = cluster
        .command(&[
            "kube", "delete", "run", "--kind", "direct", "-n", "bench", "--force",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(45);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("delayed direct deletion exceeded fixture deadline");
        }
        {
            let state = cluster.state.lock().unwrap();
            if state.pending_delete.is_some() {
                assert_eq!(state.deletions.len(), 1, "support deleted before JobSet GC");
                assert_eq!(state.objects.len(), 5, "support retained during grace");
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.deletions.len(), 5);
    assert!(state.objects.is_empty());
}

#[test]
fn watch_forbidden_is_not_treated_as_an_absent_crd() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().forbidden_watch = true;
    let output = bounded_watch(&cluster);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("Forbidden"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn filtered_operator_owned_watch_records_still_consume_the_transfer_budget() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().filtered_watch = true;
    let output = bounded_watch(&cluster);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("direct watch transfer limit exceeded"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .all(|line| line.starts_with('#')),
        "operator-owned JobSets must not be emitted as direct resources: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(cluster.state.lock().unwrap().watch_requests, 1);
}

fn inline_carrier_diagnostic_job() -> Value {
    let copied = serde_json::to_string(&json!({"spec": {"inlineRecords": {
        "json": "annotation-records-canary", "digest": "sha256:annotation-digest-canary",
    }}}))
    .unwrap();
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
        "metadata": {"name": "privacy-job", "namespace": "bench", "uid": "privacy-uid", "resourceVersion": "1",
            "annotations": {"kubectl.kubernetes.io/last-applied-configuration": copied, "ordinary": "ordinary-user-text"}},
        "spec": {"inlineRecords": {"version": 1, "entries": [{
            "owner": "/dataset/records", "phase": "effective",
            "json": "[\"live-records-canary\"]", "digest": "sha256:live-digest-canary",
        }]}},
    })
}

fn assert_diagnostic_carriers_are_private(output: &Output, job: &Value) {
    for bytes in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(bytes);
        for canary in [
            "live-records-canary",
            "sha256:live-digest-canary",
            "annotation-records-canary",
            "sha256:annotation-digest-canary",
        ] {
            assert!(!text.contains(canary), "raw diagnostic leaked {canary}");
        }
    }
    assert_eq!(job["spec"]["inlineRecords"], "omitted-non-replayable");
    assert_eq!(
        job["metadata"]["annotations"]["kubectl.kubernetes.io/last-applied-configuration"],
        "omitted-non-replayable"
    );
    assert_eq!(
        job["metadata"]["annotations"]["ordinary"],
        "ordinary-user-text"
    );
}

#[test]
fn list_json_tombstones_live_and_last_applied_carrier_copies() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().diagnostic_job = Some(inline_carrier_diagnostic_job());
    let output = cluster.run(&["kube", "list", "-n", "bench", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let jobs: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(jobs.as_array().unwrap().len(), 1);
    assert_diagnostic_carriers_are_private(&output, &jobs[0]);
}

/// `status` is operator-emitted, and `status.summary` is built from
/// `SUMMARY_TAGS` (`aiperf_kube::operator::handlers::completion`), whose
/// metric names all contain `token` and are documented as printer columns
/// (`crd-aiperfjob.yaml`). A key-name substring test tombstoned the
/// headline metrics of the primary scripting surface; they must survive while
/// a credential-shaped key in the same document still redacts.
fn status_metric_diagnostic_job() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
        "metadata": {"name": "metric-job", "namespace": "bench", "uid": "metric-uid", "resourceVersion": "1"},
        "spec": {"benchmark": {"api_key": "spec-credential-canary"}},
        "status": {
            "summary": {
                "output_token_throughput": {"avg": 10.5},
                "total_token_throughput": {"avg": 20.5},
                "time_to_first_token": {"p50": 1.0},
                "inter_token_latency": {"p50": 2.0},
                "output_token_count": {"avg": 128.0},
                "reasoning_token_count": {"avg": 0.0},
                "usage_prompt_tokens": {"avg": 8.0},
            },
            "liveSummary": {"output_token_throughput": {"avg": 9.0}},
            "results": {"metrics": {"total_output_tokens": 128.0}},
            "api_key": "status-credential-canary",
        },
    })
}

#[test]
fn list_json_preserves_status_metric_names_and_still_redacts_credentials() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().diagnostic_job = Some(status_metric_diagnostic_job());
    let output = cluster.run(&["kube", "list", "-n", "bench", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let jobs: Value = serde_json::from_slice(&output.stdout).unwrap();
    let job = &jobs[0];
    assert_eq!(
        job["status"]["summary"]["output_token_throughput"]["avg"],
        10.5
    );
    assert_eq!(job["status"]["summary"]["time_to_first_token"]["p50"], 1.0);
    assert_eq!(job["status"]["summary"]["inter_token_latency"]["p50"], 2.0);
    assert_eq!(job["status"]["summary"]["usage_prompt_tokens"]["avg"], 8.0);
    assert_eq!(
        job["status"]["liveSummary"]["output_token_throughput"]["avg"],
        9.0
    );
    assert_eq!(
        job["status"]["results"]["metrics"]["total_output_tokens"],
        128.0
    );
    assert_eq!(job["status"]["api_key"], "<redacted>");
    assert_eq!(job["spec"]["benchmark"]["api_key"], "<redacted>");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(!text.contains("status-credential-canary"), "{text}");
    assert!(!text.contains("spec-credential-canary"), "{text}");
}

#[test]
fn empty_inventory_is_announced_instead_of_printing_nothing() {
    // Oracle parity (`kube/list_.py` at a56e9873): an empty inventory prints
    // `No AIPerf jobs found[ with phase '<phase>']`. Both an empty inventory
    // and a broken one exit 0, so a silent stdout made `aiperf kube list`
    // indistinguishable from a command that did nothing at all.
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().empty_lists = true;

    let output = cluster.run(&["kube", "list", "-n", "bench"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "No AIPerf jobs found\n",
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // The status filter is named in the message, so a user who asked
    // `--running` can tell the filter ran and matched nothing.
    let output = cluster.run(&["kube", "list", "-n", "bench", "--running"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "No AIPerf jobs found with phase 'Running'\n"
    );

    // `--json` stays machine-readable: it emits the empty array, not prose.
    let output = cluster.run(&["kube", "list", "-n", "bench", "--json"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&output.stdout), "[]\n");
}

#[test]
fn cancelled_phase_is_listed_unfiltered_and_hidden_by_every_status_filter() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().diagnostic_job = Some(json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "cancelled-run",
            "namespace": "bench",
            "uid": "cancelled-uid",
            "resourceVersion": "1"
        },
        "status": {"phase": "Cancelled"}
    }));

    let output = cluster.run(&["kube", "list", "-n", "bench", "--json"]);
    assert_eq!(output.status.code(), Some(0));
    let inventory: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inventory.as_array().unwrap().len(), 1);
    assert_eq!(inventory[0]["status"]["phase"], "Cancelled");

    for (flag, phase) in [
        ("--running", "Running"),
        ("--completed", "Completed"),
        ("--failed", "Failed"),
    ] {
        let output = cluster.run(&["kube", "list", "-n", "bench", flag]);
        assert_eq!(output.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            format!("No AIPerf jobs found with phase '{phase}'\n"),
            "{flag} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn cancelled_watch_events_stay_outside_failed_with_positive_controls_for_every_arm() {
    for filtered in [false, true] {
        let cluster = Cluster::new();
        {
            let mut state = cluster.state.lock().unwrap();
            state.phase_watch_events = true;
            state.empty_lists = true;
        }
        let mut args = vec!["kube", "list", "--watch", "-n", "bench", "--json"];
        if filtered {
            args.push("--failed");
        }
        let output = bounded_watch_args(&cluster, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "the second fixture window ends with a decode error, stderr: {stderr}"
        );
        assert!(
            stderr.contains("decode AIPerfJob watch event"),
            "expected fixture decode error, stderr: {stderr}"
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        eprintln!("watch phase fixture filtered={filtered} stdout:\n{stdout}");
        let records: Vec<Value> = stdout
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let (events, barriers): (Vec<&Value>, Vec<&Value>) = records
            .iter()
            .partition(|record| record.get("object").is_some());
        assert_eq!(barriers.len(), 2, "baseline barriers: {stdout}");
        assert_eq!(barriers[0]["type"], "INITIAL", "raw output: {stdout}");
        assert_eq!(barriers[1]["type"], "SYNCED", "raw output: {stdout}");

        if filtered {
            assert_eq!(events.len(), 3, "filtered raw output: {stdout}");
            for kind in ["JobSet", "AIPerfJob", "AIPerfSweep"] {
                let event = events
                    .iter()
                    .find(|event| event["kind"] == kind)
                    .unwrap_or_else(|| panic!("missing filtered {kind} control: {stdout}"));
                assert_eq!(event["object"]["status"]["phase"], "Failed");
                assert!(
                    event["object"]["metadata"]["name"]
                        .as_str()
                        .unwrap()
                        .starts_with("failed-")
                );
            }
            assert!(!stdout.contains("cancelled-"));
            continue;
        }

        assert_eq!(events.len(), 6, "unfiltered raw output: {stdout}");
        for (kind, name, cancelled_phase) in [
            ("JobSet", "cancelled-jobset", "Pending"),
            ("AIPerfJob", "cancelled-job", "Cancelled"),
            ("AIPerfSweep", "cancelled-sweep", "Cancelled"),
        ] {
            let cancelled = events
                .iter()
                .find(|event| event["object"]["metadata"]["name"] == name)
                .unwrap_or_else(|| panic!("missing unfiltered {kind} event: {stdout}"));
            assert_eq!(cancelled["kind"], kind);
            assert_eq!(cancelled["object"]["status"]["phase"], cancelled_phase);
            let failed_name = name.replace("cancelled-", "failed-");
            let failed = events
                .iter()
                .find(|event| event["object"]["metadata"]["name"] == failed_name)
                .unwrap_or_else(|| panic!("missing unfiltered {kind} control: {stdout}"));
            assert_eq!(failed["kind"], kind);
            assert_eq!(failed["object"]["status"]["phase"], "Failed");
        }
    }
}

#[test]
fn watch_json_tombstones_live_and_last_applied_carrier_copies() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().diagnostic_job = Some(inline_carrier_diagnostic_job());
    let output = bounded_watch_args(
        &cluster,
        &["kube", "list", "--watch", "-n", "bench", "--json"],
    );
    assert!(
        !output.status.success(),
        "the bounded fixture ends with a decode error"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("decode AIPerfJob watch event"));
    // The baseline is framed by INITIAL/SYNCED barrier records, so stdout is a
    // stream of JSON lines; the diagnostic job is the one ADDED object.
    let events: Vec<Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode watch JSON line"))
        .collect();
    assert_eq!(events.first().expect("INITIAL")["type"], "INITIAL");
    let event = events
        .iter()
        .find(|event| event["type"] == "ADDED")
        .expect("the diagnostic job must be seeded as ADDED");
    assert_diagnostic_carriers_are_private(&output, &event["object"]);
}

#[derive(Default)]
struct State {
    objects: BTreeMap<String, Value>,
    deletions: Vec<(String, Value)>,
    replace_on_delete: bool,
    malformed_jobset_ack: Option<&'static str>,
    mismatched_ack_kind: Option<&'static str>,
    reject_jobset: bool,
    next_uid: usize,
    pod_continuation: bool,
    filtered_watch: bool,
    phase_watch_events: bool,
    phase_watch_rounds: BTreeMap<String, usize>,
    forbidden_watch: bool,
    absent_watch: bool,
    /// Serve an explicit, well-formed *empty* AIPerfJob/AIPerfSweep list
    /// instead of the 404 an absent CRD produces. Opt-in so no existing
    /// scenario changes behaviour.
    empty_lists: bool,
    diagnostic_job: Option<Value>,
    jobset_delete_delay: std::time::Duration,
    pending_delete: Option<(String, std::time::Instant)>,
    watch_requests: usize,
    requests: usize,
}

pub(crate) struct Cluster {
    directory: tempfile::TempDir,
    state: Arc<Mutex<State>>,
}

impl Cluster {
    pub(crate) fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(State::default()));
        let serving = state.clone();
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut stream) = connection else { break };
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let mut request = Vec::new();
                let mut buffer = [0; 8192];
                let (header_end, length) = loop {
                    let count = stream.read(&mut buffer).unwrap_or(0);
                    if count == 0 {
                        break (request.len(), 0);
                    }
                    request.extend_from_slice(&buffer[..count]);
                    assert!(request.len() <= 4 * 1024 * 1024);
                    if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&request[..end]);
                        let length = headers
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|length| length.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if request.len() >= end + 4 + length {
                            break (end + 4, length);
                        }
                    }
                };
                let headers = String::from_utf8_lossy(&request[..header_end]);
                let mut words = headers.split_whitespace();
                let method = words.next().unwrap_or("");
                let target = words.next().unwrap_or("");
                let path = target.split('?').next().unwrap();
                let body: Value = serde_json::from_slice(&request[header_end..header_end + length])
                    .unwrap_or(Value::Null);
                let mut state = serving.lock().unwrap();
                state.requests += 1;
                if state
                    .pending_delete
                    .as_ref()
                    .is_some_and(|(_, deadline)| std::time::Instant::now() >= *deadline)
                {
                    let (key, _) = state.pending_delete.take().unwrap();
                    state.objects.remove(&key);
                }
                if method == "GET" && target.contains("watch=true") && state.phase_watch_events {
                    state.watch_requests += 1;
                    let round = {
                        let round = state.phase_watch_rounds.entry(path.to_owned()).or_insert(0);
                        *round += 1;
                        *round
                    };
                    let mut bytes = Vec::new();
                    if round == 1 {
                        let objects = if path.ends_with("/jobsets") {
                            vec![
                                json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","metadata":{"name":"cancelled-jobset","namespace":"bench","uid":"cancelled-jobset-uid","resourceVersion":"1","labels":{"aiperf.nvidia.com/job-id":"run"}},"status":{"phase":"Cancelled"}}),
                                json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","metadata":{"name":"failed-jobset","namespace":"bench","uid":"failed-jobset-uid","resourceVersion":"2","labels":{"aiperf.nvidia.com/job-id":"run"}},"status":{"conditions":[{"type":"Failed","status":"True"}]}}),
                            ]
                        } else {
                            let (kind, stem) = if path.ends_with("/aiperfjobs") {
                                ("AIPerfJob", "job")
                            } else {
                                ("AIPerfSweep", "sweep")
                            };
                            vec![
                                json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":kind,"metadata":{"name":format!("cancelled-{stem}"),"namespace":"bench","uid":format!("cancelled-{stem}-uid"),"resourceVersion":"1"},"status":{"phase":"Cancelled"}}),
                                json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":kind,"metadata":{"name":format!("failed-{stem}"),"namespace":"bench","uid":format!("failed-{stem}-uid"),"resourceVersion":"2"},"status":{"phase":"Failed"}}),
                            ]
                        };
                        for object in objects {
                            serde_json::to_writer(
                                &mut bytes,
                                &json!({"type":"ADDED","object":object}),
                            )
                            .unwrap();
                            bytes.push(b'\n');
                        }
                    } else if path.ends_with("/aiperfjobs") {
                        // The first complete window is drained on every arm before
                        // this second-window error terminates the bounded fixture.
                        bytes.extend_from_slice(b"not-json\n");
                    }
                    write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", bytes.len()).unwrap();
                    let _ = stream.write_all(&bytes);
                    continue;
                }
                if method == "GET"
                    && target.contains("watch=true")
                    && let Some(job) = state.diagnostic_job.clone()
                {
                    state.watch_requests += 1;
                    let bytes = if path.ends_with("/aiperfjobs") {
                        let mut bytes =
                            serde_json::to_vec(&json!({"type": "ADDED", "object": job})).unwrap();
                        // A deterministic decode error ends this bounded fake
                        // watch only after its real output event was consumed.
                        bytes.extend_from_slice(b"\nnot-json\n");
                        bytes
                    } else {
                        Vec::new()
                    };
                    write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", bytes.len()).unwrap();
                    let _ = stream.write_all(&bytes);
                    continue;
                }
                if method == "GET" && target.contains("watch=true") && state.absent_watch {
                    state.watch_requests += 1;
                    let bytes = serde_json::to_vec(&json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":404,"reason":"NotFound"})).unwrap();
                    write!(stream, "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", bytes.len()).unwrap();
                    let _ = stream.write_all(&bytes);
                    continue;
                }
                if method == "GET" && target.contains("watch=true") && state.forbidden_watch {
                    let (code, bytes) = if path.ends_with("/aiperfjobs") {
                        (403, serde_json::to_vec(&json!({"kind":"Status","apiVersion":"v1","status":"Failure","message":"watch forbidden","code":403,"reason":"Forbidden"})).unwrap())
                    } else {
                        (200, Vec::new())
                    };
                    write!(stream, "HTTP/1.1 {code} Test\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", bytes.len()).unwrap();
                    let _ = stream.write_all(&bytes);
                    continue;
                }
                if method == "GET"
                    && path.ends_with("/jobsets")
                    && target.contains("watch=true")
                    && state.filtered_watch
                {
                    state.watch_requests += 1;
                    let mut bytes = Vec::new();
                    for version in 1..=1025 {
                        let event = json!({"type":"MODIFIED","object":{"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","metadata":{"name":"operator-owned","namespace":"bench","uid":"jobset-uid","resourceVersion":version.to_string(),"labels":{"aiperf.nvidia.com/job-id":"run"},"ownerReferences":[{"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","name":"run","uid":"operator-uid","controller":true}]}}});
                        serde_json::to_writer(&mut bytes, &event).unwrap();
                        bytes.push(b'\n');
                    }
                    write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", bytes.len()).unwrap();
                    let _ = stream.write_all(&bytes);
                    continue;
                }
                let (status, response) = match method {
                    "POST" if path.contains("selfsubjectaccessreviews") => (
                        200,
                        json!({"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","status":{"allowed":true}}),
                    ),
                    "POST" => {
                        let name = body["metadata"]["name"].as_str().unwrap();
                        let key = format!("{path}/{name}");
                        if state.objects.contains_key(&key) {
                            (
                                409,
                                json!({"kind":"Status","apiVersion":"v1","code":409,"reason":"AlreadyExists"}),
                            )
                        } else if path.ends_with("/jobsets")
                            && (state.reject_jobset
                                || state
                                    .mismatched_ack_kind
                                    .is_some_and(|kind| kind != "JobSet"))
                        {
                            // A later definitive rejection must never roll back the
                            // unrelated identity returned by an earlier malformed ACK.
                            (
                                422,
                                json!({"kind":"Status","apiVersion":"v1","code":422,"reason":"Invalid"}),
                            )
                        } else {
                            let mut object = body;
                            object["metadata"]["uid"] = json!(format!("uid-{}", state.next_uid));
                            state.next_uid += 1;
                            object["metadata"]["resourceVersion"] = json!("1");
                            state.objects.insert(key, object.clone());
                            if path.ends_with("/jobsets")
                                && let Some(field) = state.malformed_jobset_ack
                            {
                                object["metadata"][field] = Value::Null;
                            }
                            if state.mismatched_ack_kind == object["kind"].as_str() {
                                object["metadata"]["name"] = json!("unrelated");
                                object["metadata"]["uid"] = json!("unrelated-uid");
                                object["metadata"]["resourceVersion"] = json!("19");
                            }
                            (201, object)
                        }
                    }
                    "GET"
                        if state.empty_lists
                            && (path.ends_with("/aiperfjobs")
                                || path.ends_with("/aiperfsweeps")) =>
                    {
                        let (api_version, kind) = if path.ends_with("/aiperfjobs") {
                            ("aiperf.nvidia.com/v1alpha1", "AIPerfJobList")
                        } else {
                            ("aiperf.nvidia.com/v1alpha1", "AIPerfSweepList")
                        };
                        (
                            200,
                            json!({"apiVersion": api_version, "kind": kind, "metadata": {"resourceVersion": "1"}, "items": []}),
                        )
                    }
                    "GET" if path.ends_with("/aiperfjobs") && state.diagnostic_job.is_some() => (
                        200,
                        json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJobList","metadata":{"resourceVersion":"1"},"items":[state.diagnostic_job.as_ref().unwrap()]}),
                    ),
                    "GET" if state.objects.contains_key(path) => (200, state.objects[path].clone()),
                    "GET" if path.ends_with("/jobsets") => {
                        let prefix = format!("{path}/");
                        let items: Vec<_> = state
                            .objects
                            .iter()
                            .filter(|(key, _)| key.starts_with(&prefix))
                            .map(|(_, object)| object.clone())
                            .collect();
                        (
                            200,
                            json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSetList","metadata":{"resourceVersion":"1"},"items":items}),
                        )
                    }
                    "GET" if path.ends_with("/pods") => {
                        let prefix = format!("{path}/");
                        let items: Vec<_> = state
                            .objects
                            .iter()
                            .filter(|(key, _)| key.starts_with(&prefix))
                            .map(|(_, object)| object.clone())
                            .collect();
                        (
                            200,
                            json!({"apiVersion":"v1","kind":"PodList","metadata":{"resourceVersion":"1","continue":if state.pod_continuation {"next"} else {""}},"items":items}),
                        )
                    }
                    "DELETE" => {
                        state.deletions.push((path.to_owned(), body.clone()));
                        if state.replace_on_delete {
                            state.objects.get_mut(path).unwrap()["metadata"]["uid"] =
                                json!("replacement-uid");
                            state.replace_on_delete = false;
                        }
                        if let Some(existing) = state.objects.get(path) {
                            if body["preconditions"]["uid"] != existing["metadata"]["uid"]
                                || body["preconditions"]["resourceVersion"]
                                    != existing["metadata"]["resourceVersion"]
                            {
                                (
                                    409,
                                    json!({"kind":"Status","apiVersion":"v1","code":409,"reason":"Conflict"}),
                                )
                            } else {
                                if path.contains("/jobsets/")
                                    && !state.jobset_delete_delay.is_zero()
                                {
                                    state.pending_delete = Some((
                                        path.to_owned(),
                                        std::time::Instant::now() + state.jobset_delete_delay,
                                    ));
                                } else {
                                    state.objects.remove(path);
                                }
                                (
                                    200,
                                    json!({"kind":"Status","apiVersion":"v1","status":"Success"}),
                                )
                            }
                        } else {
                            (
                                404,
                                json!({"kind":"Status","apiVersion":"v1","status":"Failure","message":"resource not found","code":404,"reason":"NotFound"}),
                            )
                        }
                    }
                    _ => (
                        404,
                        json!({"kind":"Status","apiVersion":"v1","status":"Failure","message":"resource not found","code":404,"reason":"NotFound"}),
                    ),
                };
                let response = serde_json::to_vec(&response).unwrap();
                let reason = match status {
                    200 => "OK",
                    201 => "Created",
                    409 => "Conflict",
                    _ => "Not Found",
                };
                write!(stream, "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", response.len()).unwrap();
                let _ = stream.write_all(&response);
            }
        });
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("config"), format!("apiVersion: v1\nkind: Config\ncurrent-context: fake\nclusters:\n- name: fake\n  cluster: {{server: 'http://{address}'}}\ncontexts:\n- name: fake\n  context: {{cluster: fake, user: fake, namespace: bench}}\nusers:\n- name: fake\n  user: {{}}\n")).unwrap();
        Self { directory, state }
    }

    fn run(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }

    pub(crate) fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("AIPERF_") {
                command.env_remove(key);
            }
        }
        command
            .args(arguments)
            .env("KUBECONFIG", self.directory.path().join("config"))
            .env(
                "AIPERF_LAST_KUBE_BENCHMARK_PATH",
                self.directory.path().join("last.json"),
            )
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT")
            .env("NO_PROXY", "*")
            .stdin(std::process::Stdio::null());
        command
    }

    /// Exact objects accepted by the fake apiserver, before any display-side
    /// redaction. Integration consumers use this to verify private material
    /// custody without weakening the public manifest-preview redaction policy.
    #[cfg(all(feature = "remote-datasets", feature = "distributed"))]
    pub(crate) fn submitted_documents(&self) -> Vec<Value> {
        self.state
            .lock()
            .unwrap()
            .objects
            .values()
            .cloned()
            .collect()
    }

    /// Seed one pre-existing object that the CLI reads before submitting.
    #[cfg(all(feature = "remote-datasets", feature = "distributed"))]
    pub(crate) fn seed_object(&self, path: &str, object: Value) {
        self.state
            .lock()
            .unwrap()
            .objects
            .insert(path.to_owned(), object);
    }

    fn submit_output(&self) -> Output {
        self.run(&[
            "kube",
            "profile",
            "--no-operator",
            "--name",
            "run",
            "--model",
            "m",
            "--url",
            "http://endpoint.invalid:8000",
            "--image",
            "aiperf:test",
            "-n",
            "bench",
        ])
    }

    fn submit(&self) {
        let output = self.submit_output();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn unanchored_direct_target_is_skipped_without_blocking_verified_cleanup() {
    let cluster = Cluster::new();
    cluster.submit();
    let orphan_path = "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-orphan";
    {
        let mut state = cluster.state.lock().unwrap();
        let mut orphan =
            state.objects["/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-run"]
                .clone();
        orphan["metadata"]["name"] = json!("aiperf-orphan");
        orphan["metadata"]["uid"] = json!("orphan-uid");
        orphan["metadata"]["labels"]["aiperf.nvidia.com/job-id"] = json!("orphan");
        orphan["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("ownerReferences");
        state.objects.insert(orphan_path.to_owned(), orphan);
    }
    let output = cluster.run(&[
        "kube", "delete", "orphan", "--kind", "direct", "-n", "bench", "--force",
    ]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("No verified direct ownership anchor")
    );
    assert!(cluster.state.lock().unwrap().deletions.is_empty());
    let output = cluster.run(&["kube", "cleanup", "--all", "--force", "-n", "bench"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("Skipping direct JobSet"));
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.deletions.len(), 5);
    assert_eq!(state.objects.len(), 1);
    assert!(state.objects.contains_key(orphan_path));
}

#[test]
fn ordinary_operator_delete_does_not_require_a_direct_anchor() {
    let cluster = Cluster::new();
    {
        let mut state = cluster.state.lock().unwrap();
        state.objects.insert("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs/operator".to_owned(), json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"operator","namespace":"bench","uid":"cr-uid","resourceVersion":"1"}}));
        state.objects.insert("/api/v1/namespaces/bench/configmaps/aiperf-operator-config".to_owned(), json!({"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"aiperf-operator-config","namespace":"bench","uid":"config-uid","resourceVersion":"1"}}));
    }
    let output = cluster.run(&["kube", "delete", "operator", "-n", "bench", "--force"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.deletions.len(), 1);
    assert!(state.deletions[0].0.ends_with("/aiperfjobs/operator"));
    assert_eq!(state.objects.len(), 1);
}

#[test]
fn indeterminate_jobset_create_retains_all_support_material() {
    for field in ["uid", "resourceVersion"] {
        let cluster = Cluster::new();
        cluster.state.lock().unwrap().malformed_jobset_ack = Some(field);
        let output = cluster.submit_output();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("indeterminate creation"));
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.objects.len(), 5);
        assert!(state.deletions.is_empty());
        assert!(!cluster.directory.path().join("last.json").exists());
    }
}

#[test]
fn wrong_name_acknowledgement_never_grants_rollback_authority() {
    for (kind, collection, api_version, retained) in [
        ("ConfigMap", "/api/v1/namespaces/bench/configmaps", "v1", 2),
        ("Secret", "/api/v1/namespaces/bench/secrets", "v1", 5),
        (
            "JobSet",
            "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets",
            "jobset.x-k8s.io/v1alpha2",
            6,
        ),
    ] {
        let cluster = Cluster::new();
        let unrelated_path = format!("{collection}/unrelated");
        let unrelated = json!({"apiVersion":api_version,"kind":kind,"metadata":{
            "name":"unrelated","namespace":"bench","uid":"unrelated-uid","resourceVersion":"19"
        }});
        {
            let mut state = cluster.state.lock().unwrap();
            state.mismatched_ack_kind = Some(kind);
            state
                .objects
                .insert(unrelated_path.clone(), unrelated.clone());
        }
        let output = cluster.submit_output();
        assert!(!output.status.success(), "{kind}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("indeterminate creation"),
            "{kind}: {stderr}"
        );
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.objects[&unrelated_path], unrelated);
        assert_eq!(state.objects.len(), retained, "{kind}");
        assert!(state.deletions.is_empty(), "{kind}: {:?}", state.deletions);
        assert!(!cluster.directory.path().join("last.json").exists());
    }
}

#[test]
fn rejected_jobset_create_rolls_back_the_acknowledged_support_set() {
    let cluster = Cluster::new();
    cluster.state.lock().unwrap().reject_jobset = true;
    let output = cluster.submit_output();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("create direct JobSet"));
    {
        let state = cluster.state.lock().unwrap();
        assert!(state.objects.is_empty());
        assert_eq!(state.deletions.len(), 4);
        assert!(
            state.deletions[0]
                .0
                .ends_with("/secrets/aiperf-run-bootstrap")
        );
        assert!(
            state.deletions[3]
                .0
                .ends_with("/configmaps/aiperf-run-config")
        );
        for (_, request) in &state.deletions {
            assert!(
                request["preconditions"]["uid"]
                    .as_str()
                    .is_some_and(|uid| !uid.is_empty())
            );
            assert_eq!(request["preconditions"]["resourceVersion"], "1");
        }
        assert!(!cluster.directory.path().join("last.json").exists());
    }
    cluster.state.lock().unwrap().reject_jobset = false;
    cluster.submit();
    assert_eq!(cluster.state.lock().unwrap().objects.len(), 5);
}

#[test]
fn preexisting_terminating_anchor_or_secret_is_never_adopted_or_deleted() {
    for (kind, path, rollback_count) in [
        (
            "ConfigMap",
            "/api/v1/namespaces/bench/configmaps/aiperf-run-config",
            0,
        ),
        (
            "Secret",
            "/api/v1/namespaces/bench/secrets/aiperf-run-bootstrap",
            3,
        ),
    ] {
        let cluster = Cluster::new();
        let existing = json!({"apiVersion":"v1","kind":kind,"metadata":{
            "name":path.rsplit('/').next().unwrap(),"namespace":"bench",
            "uid":"prior-uid","resourceVersion":"19","deletionTimestamp":"2026-11-14T00:00:00Z"
        }});
        cluster
            .state
            .lock()
            .unwrap()
            .objects
            .insert(path.to_owned(), existing.clone());
        let output = cluster.submit_output();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("refuses to adopt"));
        let state = cluster.state.lock().unwrap();
        assert_eq!(state.objects.len(), 1);
        assert!(state.objects[path] == existing);
        assert_eq!(state.deletions.len(), rollback_count);
        assert!(
            state
                .deletions
                .iter()
                .all(|(deleted, request)| deleted != path
                    && request["preconditions"]["uid"].is_string()
                    && request["preconditions"]["resourceVersion"] == "1")
        );
        assert!(!cluster.directory.path().join("last.json").exists());
    }
}

#[test]
fn direct_delete_then_resubmit_mints_a_fresh_ownership_chain() {
    let cluster = Cluster::new();
    cluster.submit();
    let previous = cluster.state.lock().unwrap().objects.clone();
    // An existing run is never adopted and does not change its resources.
    let duplicate = cluster.submit_output();
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already exists"));
    assert!(
        cluster.state.lock().unwrap().objects == previous,
        "duplicate submission must not mutate the credential-bearing resource set"
    );

    let output = cluster.run(&[
        "kube", "delete", "run", "--kind", "direct", "-n", "bench", "--force",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(cluster.state.lock().unwrap().objects.is_empty());
    assert!(!cluster.directory.path().join("last.json").exists());
    cluster.submit();
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.objects.len(), 5);
    assert_eq!(state.deletions.len(), 5);
    let anchor = &state.objects["/api/v1/namespaces/bench/configmaps/aiperf-run-config"];
    for (path, object) in &state.objects {
        assert_ne!(object["metadata"]["uid"], previous[path]["metadata"]["uid"]);
        if path.contains("/configmaps/") {
            continue;
        }
        assert_eq!(
            object["metadata"]["ownerReferences"][0]["uid"],
            anchor["metadata"]["uid"]
        );
        assert_eq!(
            object["metadata"]["annotations"]["aiperf.nvidia.com/direct-anchor-uid"],
            anchor["metadata"]["uid"]
        );
    }
    for (path, request) in &state.deletions {
        assert_eq!(
            request["preconditions"]["uid"],
            previous[path]["metadata"]["uid"]
        );
        assert_eq!(
            request["preconditions"]["resourceVersion"],
            previous[path]["metadata"]["resourceVersion"]
        );
    }
    assert!(cluster.directory.path().join("last.json").exists());
}

#[test]
fn same_label_pods_must_prove_the_current_jobset_incarnation() {
    let cluster = Cluster::new();
    cluster.submit();
    {
        let mut state = cluster.state.lock().unwrap();
        let uid = state.objects["/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-run"]["metadata"]["uid"].clone();
        state.objects.insert("/apis/batch/v1/namespaces/bench/jobs/current-job".to_owned(), json!({"apiVersion":"batch/v1","kind":"Job","metadata":{"name":"current-job","uid":"current-job-uid","ownerReferences":[{"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","name":"aiperf-run","uid":uid,"controller":true}]}}));
        for (name, kind, owner_uid) in [
            ("stale", "JobSet", "old-jobset-uid"),
            ("current", "Job", "current-job-uid"),
        ] {
            state.objects.insert(format!("/api/v1/namespaces/bench/pods/{name}"), json!({"apiVersion":"v1","kind":"Pod","metadata":{"name":name,"uid":name,"labels":{"aiperf.nvidia.com/job-id":"run"},"ownerReferences":[{"apiVersion":if kind == "Job" {"batch/v1"} else {"jobset.x-k8s.io/v1alpha2"},"kind":kind,"name":if kind == "Job" {"current-job"} else {"aiperf-run"},"uid":owner_uid,"controller":true}]},"status":{"phase":"Running","conditions":[{"type":"Ready","status":"True"}]}}));
        }
    }
    let output = cluster.run(&["kube", "list", "-n", "bench", "--job-id", "run", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let inventory: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inventory[0]["status"]["phase"], "Running");
    assert_eq!(inventory[0]["status"]["pods"], 1);
    assert_eq!(inventory[0]["status"]["readyPods"], 1);
    cluster.state.lock().unwrap().pod_continuation = true;
    let output = cluster.run(&["kube", "list", "-n", "bench", "--json"]);
    let inventory: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inventory[0]["status"]["podInventoryVerified"], false);
    assert_eq!(inventory[0]["status"]["phase"], "Unknown");
    assert!(inventory[0]["status"]["pods"].is_null());
}

#[test]
fn direct_inventory_and_saved_target_delete_cover_the_complete_owned_set() {
    let cluster = Cluster::new();
    cluster.submit();
    let output = cluster.run(&["kube", "list", "-n", "bench", "--job-id", "run", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let inventory: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inventory.as_array().unwrap().len(), 1);
    assert_eq!(inventory[0]["kind"], "JobSet");
    assert_eq!(inventory[0]["deploymentMode"], "direct");
    assert_eq!(inventory[0]["status"]["phase"], "Pending");
    assert_eq!(inventory[0]["status"]["podInventoryVerified"], true);
    {
        let mut state = cluster.state.lock().unwrap();
        assert_eq!(state.objects.len(), 5);
        state.objects.insert("/api/v1/namespaces/bench/secrets/user-pull".to_owned(), json!({"apiVersion":"v1","kind":"Secret","metadata":{"name":"user-pull","namespace":"bench","uid":"external","resourceVersion":"1"}}));
    }
    let output = cluster.run(&["kube", "delete", "--force"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.objects.len(), 1);
    assert!(
        state
            .objects
            .keys()
            .next()
            .unwrap()
            .ends_with("/secrets/user-pull")
    );
    assert_eq!(state.deletions.len(), 5);
    assert!(state.deletions[0].0.ends_with("/jobsets/aiperf-run"));
    assert!(
        state
            .deletions
            .last()
            .unwrap()
            .0
            .ends_with("/configmaps/aiperf-run-config")
    );
    for (_, request) in &state.deletions {
        assert!(request["preconditions"]["uid"].is_string());
        assert_eq!(request["preconditions"]["resourceVersion"], "1");
    }
    assert!(!cluster.directory.path().join("last.json").exists());
}

#[test]
fn replacement_between_observation_and_delete_retains_support_resources() {
    let cluster = Cluster::new();
    cluster.submit();
    cluster.state.lock().unwrap().replace_on_delete = true;
    let output = cluster.run(&[
        "kube", "delete", "run", "-n", "bench", "--kind", "direct", "--force",
    ]);
    assert!(!output.status.success());
    let state = cluster.state.lock().unwrap();
    assert_eq!(state.objects.len(), 5);
    assert_eq!(state.deletions.len(), 1);
    assert!(state.deletions[0].0.ends_with("/jobsets/aiperf-run"));
    assert!(cluster.directory.path().join("last.json").exists());
}

#[test]
fn foreign_auxiliary_ownership_prevents_every_delete() {
    let cluster = Cluster::new();
    cluster.submit();
    {
        let mut state = cluster.state.lock().unwrap();
        let secret = state
            .objects
            .get_mut("/api/v1/namespaces/bench/secrets/aiperf-run-bootstrap")
            .unwrap();
        secret["metadata"]["ownerReferences"][0]["uid"] = json!("foreign-anchor");
    }
    let output = cluster.run(&[
        "kube", "delete", "run", "-n", "bench", "--kind", "direct", "--force",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("ownership does not match"));
    assert!(cluster.state.lock().unwrap().deletions.is_empty());
}
