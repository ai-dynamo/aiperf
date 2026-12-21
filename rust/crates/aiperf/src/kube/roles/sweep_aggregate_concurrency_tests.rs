// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Aggregate CAS and immutable-bundle recovery through a stateful fake API.

use super::*;
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

struct State {
    parent: Value,
    child: Value,
    config: Value,
    requests: Vec<(String, Value)>,
    terminal_attempts: usize,
    child_reads: usize,
    advanced: bool,
    /// Results root the controller seals into, read when a journal write lands.
    results_root: Option<PathBuf>,
    /// Whether the ready marker existed when the adaptive journal write was accepted.
    sealed_when_journal_accepted: Option<bool>,
}
struct Server {
    address: SocketAddr,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
fn advance(parent: &mut Value) {
    let version = parent["metadata"]["resourceVersion"]
        .as_str()
        .unwrap()
        .parse::<u64>()
        .unwrap()
        + 1;
    parent["metadata"]["resourceVersion"] = json!(version.to_string());
}
fn newer_metrics(parent: &mut Value) {
    parent["status"]["runs"][0]["metrics"] = json!({"request_throughput":{"avg":30.0}});
    advance(parent);
}
fn failure(code: u16, message: &str) -> Value {
    let reason = match code {
        404 => "NotFound",
        409 => "Conflict",
        422 => "Invalid",
        _ => "InternalError",
    };
    json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"reason":reason,"message":message})
}

// Absolute IO watchdog without timing assertions or an authored sleep. Both
// the watchdog and serving threads are joined, including unwind paths.
struct IoWatchdog {
    stop: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}
impl IoWatchdog {
    fn new(stream: &TcpStream) -> Self {
        let socket = stream.try_clone().unwrap();
        let (stop, stopped) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            if stopped.recv_timeout(Duration::from_secs(5)).is_err() {
                let _ = socket.shutdown(std::net::Shutdown::Both);
            }
        });
        Self {
            stop: Some(stop),
            worker: Some(worker),
        }
    }
}
impl Drop for IoWatchdog {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Server {
    fn new(state: State, case: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(state));
        let serving = Arc::clone(&state);
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let worker = std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                let _watchdog = IoWatchdog::new(&stream);
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut bytes = Vec::new();
                let end = loop {
                    let mut chunk = [0; 4096];
                    let count = stream.read(&mut chunk).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&chunk[..count]);
                    assert!(bytes.len() <= 16 * 1024, "bounded headers");
                    if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&bytes[..end]).into_owned();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                assert!(length <= 1024 * 1024, "bounded patch body");
                while bytes.len() < end + length {
                    let mut chunk = [0; 4096];
                    let count = stream.read(&mut chunk).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&chunk[..count]);
                }
                let request = headers.lines().next().unwrap().to_owned();
                let mut words = request.split_whitespace();
                let method = words.next().unwrap();
                let path = words.next().unwrap().split('?').next().unwrap();
                let patch = if length == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes[end..end + length]).unwrap()
                };
                let mut state = serving.lock().unwrap();
                state.requests.push((request.clone(), patch.clone()));
                assert!(state.requests.len() < 80, "no unbounded retry");
                let parent_path =
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfsweeps/sweep";
                let mut code = 200;
                let body = if case.starts_with("reconcile_config_")
                    && method == "GET"
                    && path.starts_with("/api/v1/results/")
                {
                    if path.ends_with("/profile_export_aiperf.json") {
                        json!({"output_token_throughput":{"avg":12.5}})
                    } else {
                        json!({"namespace":"bench", "job_id":state.child["metadata"]["name"],
                            "epoch":"42", "ready":true,
                            "files":[{"name":"profile_export_aiperf.json", "size_bytes":json!({"output_token_throughput":{"avg":12.5}}).to_string().len()}]})
                    }
                } else if method == "GET" && path == parent_path {
                    if case == "unrelated" && state.terminal_attempts == 1 && !state.advanced {
                        state.parent["status"]["unrelatedWriter"] = json!("preserved");
                        advance(&mut state.parent);
                        state.advanced = true;
                    }
                    state.parent.clone()
                } else if method == "GET" && path.contains("/aiperfjobs/") {
                    state.child_reads += 1;
                    if case == "pending_race" && !state.advanced {
                        newer_metrics(&mut state.parent);
                        state.advanced = true;
                    }
                    let mut child = state.child.clone();
                    if case == "adaptive_produce_replaced" {
                        child["metadata"]["uid"] = json!("replacement-before-seal");
                    }
                    match case {
                        "adaptive_produce_epoch" => child["status"]["runEpoch"] = json!("43"),
                        "adaptive_produce_epoch_lost" => child["status"]["runEpoch"] = Value::Null,
                        "adaptive_produce_phase" => child["status"]["phase"] = json!("Failed"),
                        "adaptive_produce_missing" => {
                            code = 404;
                            child = failure(404, "observed child disappeared");
                        }
                        _ => {}
                    }
                    if case == "adaptive_produce_digest"
                        || (case == "adaptive_produce_settle_digest" && state.child_reads > 1)
                    {
                        let raw = format!(
                            "{} ",
                            state.config["data"]["run_config.json"].as_str().unwrap()
                        );
                        let digest = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
                        let key = aiperf_core::kubernetes_contracts::vocabulary::private_annotations::RUN_DIGEST;
                        state.config["data"]["run_config.json"] = json!(raw);
                        state.config["metadata"]["annotations"][key] = json!(digest);
                        child["metadata"]["annotations"][key] = json!(digest);
                        let replacement = aiperf_kube::operator::handlers::private_sweep_child::private_sweep_child_binding(&child).unwrap().unwrap();
                        assert!(aiperf_kube::operator::handlers::private_sweep_child::verified_private_run_config(&state.config, &replacement).is_ok());
                    }
                    if state.child_reads > 1 {
                        match case {
                            "adaptive_produce_settle_missing" => {
                                code = 404;
                                child = failure(404, "observed child disappeared");
                            }
                            "adaptive_produce_settle_uid" => {
                                child["metadata"]["uid"] = json!("replacement-during-settle")
                            }
                            "adaptive_produce_settle_phase" => {
                                child["status"]["phase"] = json!("Failed")
                            }
                            "adaptive_produce_settle_epoch" => {
                                child["status"]["runEpoch"] = json!("42")
                            }
                            _ => {}
                        }
                    }
                    if case == "static_settle_delay" {
                        child["status"]["summary"] = json!({"request_count":{"avg":1.0}});
                    }
                    if state.child_reads > 1 {
                        match case {
                            "missing_summary" => {
                                child["status"]["summary"] = json!({});
                            }
                            "same_parent_replacement" => {
                                child["metadata"]["uid"] = json!("replacement");
                            }
                            "replaced_child" => {
                                child["metadata"]["labels"]["aiperf.nvidia.com/sweep-uid"] =
                                    json!("other-parent");
                                child["metadata"]["uid"] = json!("replacement");
                            }
                            "during_produce" | "after_get" | "shrink" => {
                                child["status"]["summary"] = json!({"request_count":{"avg":1.0},"request_throughput":{"avg":35.0}});
                            }
                            "recovery_race" if state.child_reads > 2 => {
                                child["status"]["summary"] = json!({"request_count":{"avg":1.0},"request_throughput":{"avg":35.0}});
                            }
                            _ => {}
                        }
                    }
                    child
                } else if case == "reconcile_config_valid"
                    && method == "GET"
                    && path.contains("/secrets/")
                {
                    code = 500;
                    failure(500, "scripted post-summary staging stop")
                } else if method == "GET" && path.contains("/configmaps/") {
                    if matches!(case, "during_produce" | "new_row" | "error_publication")
                        && !state.advanced
                    {
                        if case == "new_row" {
                            let mut row = state.parent["status"]["runs"][0].clone();
                            row["childName"] = json!("new-retained-child");
                            row["index"] = json!(99);
                            state.parent["status"]["runs"]
                                .as_array_mut()
                                .unwrap()
                                .push(row);
                            advance(&mut state.parent);
                        } else {
                            newer_metrics(&mut state.parent);
                        }
                        state.advanced = true;
                    }
                    if case == "error_publication" {
                        code = 404;
                        failure(404, "config unavailable")
                    } else {
                        state.config.clone()
                    }
                } else if method == "PATCH" && path == format!("{parent_path}/status") {
                    if let Some(operations) = patch.as_array() {
                        let terminal = operations.iter().any(|op| {
                            op["path"] == "/status/aggregation"
                                && op["value"]["phase"] == "Complete"
                        });
                        if terminal {
                            state.terminal_attempts += 1;
                        }
                        if case == "before_seal" && !state.advanced {
                            newer_metrics(&mut state.parent);
                            state.advanced = true;
                        }
                        if terminal
                            && ((case == "after_get" && state.terminal_attempts == 1)
                                || (case == "recovery_race" && state.terminal_attempts == 2))
                        {
                            newer_metrics(&mut state.parent);
                        }
                        let test_failed = operations.iter().any(|op| {
                            op["op"] == "test"
                                && state.parent.pointer(op["path"].as_str().unwrap())
                                    != Some(&op["value"])
                        });
                        if test_failed {
                            code = 422;
                            failure(422, "JSON Patch test failed")
                        } else if terminal
                            && state.terminal_attempts == 1
                            && case == "adaptive_final_409"
                        {
                            // A concurrent stale status writer won after sealing.
                            // Keep immutable identities, but erase its last observation.
                            state.parent["status"]["adaptiveTrials"][0]["phase"] =
                                json!("Initializing");
                            state.parent["status"]["adaptiveTrials"][0]["converged"] = json!(false);
                            for key in ["objectives", "convergenceValue"] {
                                state.parent["status"]["adaptiveTrials"][0]
                                    .as_object_mut()
                                    .unwrap()
                                    .remove(key);
                            }
                            state.parent["status"]["adaptivePlanner"]["historyDigest"] =
                                json!(adaptive_planner_history_digest(&[]).unwrap());
                            advance(&mut state.parent);
                            code = 409;
                            failure(409, "scripted adaptive final publication conflict")
                        } else if terminal
                            && state.terminal_attempts == 1
                            && matches!(
                                case,
                                "final_500"
                                    | "missing_summary"
                                    | "replaced_child"
                                    | "same_parent_replacement"
                                    | "missing_sealed_uid"
                                    | "cancel_ack"
                                    | "withheld_cancelled"
                                    | "withheld_cancelled_counter_recovery"
                                    | "withheld_completed"
                                    | "shrink"
                                    | "unrelated"
                                    | "recovery_race"
                            )
                        {
                            code = 500;
                            failure(500, "scripted publication outage")
                        } else {
                            if case == "adaptive_final_409"
                                && operations.iter().any(|op| {
                                    op["path"] == "/status/aggregation"
                                        && op["value"]["phase"] == "Running"
                                })
                                && operations
                                    .iter()
                                    .any(|op| op["path"] == "/status/adaptiveTrials")
                            {
                                let root = state
                                    .results_root
                                    .clone()
                                    .expect("adaptive case records its results root");
                                state.sealed_when_journal_accepted = Some(
                                    read_json(
                                        &root,
                                        Path::new(
                                            aiperf_results::results_layout::READY_MARKER_NAME,
                                        ),
                                    )
                                    .unwrap()
                                    .is_some(),
                                );
                            }
                            // Apply atomically only AFTER every UID/RV test passes.
                            let mut candidate = state.parent.clone();
                            for operation in operations {
                                if operation["op"] == "add" {
                                    let key = operation["path"]
                                        .as_str()
                                        .unwrap()
                                        .strip_prefix("/status/")
                                        .unwrap()
                                        .replace("~1", "/")
                                        .replace("~0", "~");
                                    candidate["status"][key] = operation["value"].clone();
                                } else {
                                    assert_eq!(operation["op"], "test");
                                }
                            }
                            advance(&mut candidate);
                            state.parent = candidate.clone();
                            candidate
                        }
                    } else {
                        assert!(
                            matches!(
                                case,
                                "pending" | "pending_race" | "withheld_pending" | "cancel_ack"
                            ),
                            "only fallback uses merge patch"
                        );
                        if patch["metadata"]["uid"] != state.parent["metadata"]["uid"]
                            || patch["metadata"]["resourceVersion"]
                                != state.parent["metadata"]["resourceVersion"]
                        {
                            code = 409;
                            failure(409, "merge patch snapshot conflict")
                        } else {
                            for (key, value) in patch["status"].as_object().unwrap() {
                                if value.is_null() {
                                    state.parent["status"].as_object_mut().unwrap().remove(key);
                                } else {
                                    state.parent["status"][key] = value.clone();
                                }
                            }
                            advance(&mut state.parent);
                            if case == "cancel_ack" {
                                state.child["status"]["phase"] = json!("Cancelled");
                                state.child["status"]["completionTime"] =
                                    json!("2026-01-01T00:00:02Z");
                            }
                            state.parent.clone()
                        }
                    }
                } else {
                    code = 404;
                    // An unexpected get_opt must fail, not masquerade as absence.
                    let mut unexpected = failure(404, "unexpected fixture path");
                    unexpected["reason"] = json!("Invalid");
                    unexpected
                };
                drop(state);
                let body = serde_json::to_vec(&body).unwrap();
                stream
                    .set_write_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                write!(stream,"HTTP/1.1 {code} Fixture\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",body.len()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        Self {
            address,
            state,
            stop,
            worker: Some(worker),
        }
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.address, Duration::from_secs(5));
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }
}

// Drive the actual adaptive reconcile, not just its private-payload helper.
// The parent owns the API fixture; the isolated child consumes that exact trial
// identity rather than rematerializing a potentially different run.
fn run_reconcile_config_case(case: &'static str, test_path: &str) {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let binding = SweepControllerBinding {
        name: "sweep".into(),
        namespace: "bench".into(),
        uid: "parent-uid".into(),
        generation: 1,
        epoch: "1778027130".into(),
    };
    if let Ok(path) = std::env::var("AIPERF_A4_RECONCILE_FIXTURE") {
        let resource: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let sweep = AIPerfSweep::decode_yaml(&serde_yaml::to_string(&resource).unwrap()).unwrap();
        let error = reconcile_operator_adaptive_sweep(resource, sweep, "bench", 1, &binding)
            .expect_err("fixture stops reconciliation before publication");
        let message = format!("{error:#}");
        match case {
            "reconcile_config_valid" => assert!(
                message.contains("scripted post-summary staging stop"),
                "{message}"
            ),
            "reconcile_config_trial_digest" => assert!(
                message.contains("mismatched canonical run digest"),
                "{message}"
            ),
            _ => assert!(
                message.contains("private sweep child run ConfigMap"),
                "{message}"
            ),
        }
        return;
    }
    let document = json!({
        "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep",
        "metadata":{"name":"sweep", "namespace":"bench", "uid":"parent-uid", "generation":1, "resourceVersion":"7"},
        "spec":{"image":"aiperf:test", "skipEndpointCheck":true, "schemaVersion":"2.0", "cancel":true,
            "benchmark":{"model":"m", "endpoint":{"url":"http://localhost:8000"},
                "dataset":{"prompts":{"isl":8,"osl":4}},
                "phases":{"type":"concurrency","concurrency":1,"requests":1}},
            "sweep":{"type":"adaptive_search", "maxIterations":2, "nInitialPoints":1, "randomSeed":42,
                "searchSpace":[{"path":"phases.profiling.concurrency","lo":1,"hi":2,"kind":"int"}],
                "objectives":[{"metric":"output_token_throughput","stat":"avg","direction":"maximize"}]}}
    });
    let sweep = AIPerfSweep::decode_yaml(&serde_yaml::to_string(&document).unwrap()).unwrap();
    let parameters = BTreeMap::from([("phases.profiling.concurrency".into(), json!(1))]);
    let (_, documents, _) = materialize_operator_adaptive_trial(
        &sweep,
        &binding.epoch,
        binding.child_generation(),
        0,
        0,
        AdaptiveTrialProposal {
            parameters: &parameters,
            is_first_sla_probe: true,
        },
        None,
    )
    .unwrap();
    let mut child = documents
        .iter()
        .find(|value| value["kind"] == "AIPerfJob")
        .unwrap()
        .clone();
    let mut config = documents
        .iter()
        .find(|value| value["kind"] == "ConfigMap")
        .unwrap()
        .clone();
    child["metadata"]["uid"] = json!("child-uid");
    child["status"] = json!({"phase":"Completed", "runEpoch":"42"});
    let digest =
        aiperf_kube::operator::handlers::private_sweep_child::private_sweep_child_binding(&child)
            .unwrap()
            .unwrap()
            .run_digest;
    let trials = vec![AdaptiveSweepRun {
        trial_id: "suggestion-0".into(),
        index: 0,
        run_index: 0,
        parameters,
        phase: "Running".into(),
        objectives: None,
        constraint_violations: None,
        convergence_value: None,
        converged: false,
        next_eligible_at: None,
        content_identity: digest,
    }];
    let plan = resolve_adaptive_sweep_plan(&sweep).unwrap();
    let planner = AdaptivePlannerStatus {
        init: plan.descriptor.init,
        helper_identity: "fixture-helper".into(),
        helper_dependencies: BTreeMap::new(),
        history_digest: adaptive_planner_history_digest(
            &adaptive_planner_outcomes(&trials, 1).unwrap(),
        )
        .unwrap(),
    };
    let mut resource = document;
    resource["status"] =
        json!({"phase":"Running", "adaptiveTrials":trials, "adaptivePlanner":planner});
    if case != "reconcile_config_valid" {
        let raw = format!("{}\n", config["data"]["run_config.json"].as_str().unwrap());
        let replacement = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
        config["data"]["run_config.json"] = json!(raw);
        if matches!(
            case,
            "reconcile_config_rehashed" | "reconcile_config_trial_digest"
        ) {
            config["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] =
                json!(replacement);
        }
        if case == "reconcile_config_trial_digest" {
            child["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] =
                json!(replacement);
        }
    }
    let server = Server::new(
        State {
            parent: resource.clone(),
            child,
            config,
            requests: Vec::new(),
            terminal_attempts: 0,
            child_reads: 0,
            advanced: false,
            results_root: None,
            sealed_when_journal_accepted: None,
        },
        case,
    );
    let root = tempfile::tempdir().unwrap();
    let kubeconfig = root.path().join("config");
    let fixture = root.path().join("fixture.json");
    std::fs::write(&fixture, serde_json::to_vec(&resource).unwrap()).unwrap();
    std::fs::write(&kubeconfig, format!("apiVersion: v1\nkind: Config\nclusters:\n- name: fake\n  cluster: {{server: 'http://{}'}}\ncontexts:\n- name: fake\n  context: {{cluster: fake, user: fake, namespace: bench}}\ncurrent-context: fake\nusers:\n- name: fake\n  user: {{}}\n", server.address)).unwrap();
    let base = format!("http://{}", server.address);
    assert!(crate::isolation::ran_in_child(
        test_path,
        &[
            ("KUBECONFIG", kubeconfig.to_str()),
            ("AIPERF_RESULTS_DIR", root.path().to_str()),
            ("AIPERF_A4_RECONCILE_FIXTURE", fixture.to_str()),
            ("AIPERF_OPERATOR_BASE_URL", Some(base.as_str())),
            ("HTTP_PROXY", None),
            ("HTTPS_PROXY", None),
            ("ALL_PROXY", None),
            ("NO_PROXY", None),
            ("http_proxy", None),
            ("https_proxy", None),
            ("all_proxy", None),
            ("no_proxy", None),
            ("KUBE_RS_DEBUG_OVERRIDE_URL", None),
            ("KUBERNETES_SERVICE_HOST", None),
            ("KUBERNETES_SERVICE_PORT", None),
        ]
    ));
    let state = server.state.lock().unwrap();
    assert!(
        state
            .requests
            .iter()
            .any(|(request, _)| request.contains("/aiperfjobs/"))
    );
    let retained: Vec<_> = state
        .requests
        .iter()
        .filter(|(request, _)| request.contains("/api/v1/results/"))
        .collect();
    if case == "reconcile_config_valid" {
        assert_eq!(
            retained.len(),
            2,
            "the verified child reaches listing and summary download: {:?}",
            state.requests
        );
        assert!(retained[1].0.contains("/profile_export_aiperf.json"));
    } else {
        assert!(retained.is_empty(), "refusal must precede retained results");
        assert!(
            state
                .requests
                .iter()
                .all(|(request, _)| request.starts_with("GET "))
        );
    }
    assert_eq!(
        state
            .requests
            .iter()
            .filter(|(request, _)| request.contains("/configmaps/"))
            .count(),
        usize::from(case != "reconcile_config_trial_digest")
    );
    assert_eq!(state.parent["status"]["phase"], "Running");
    assert!(
        !root
            .path()
            .join(aiperf_results::results_layout::READY_MARKER_NAME)
            .exists()
    );
}

#[test]
fn adaptive_reconcile_private_config_bytes() {
    run_reconcile_config_case(
        "reconcile_config_bytes",
        concat!(module_path!(), "::adaptive_reconcile_private_config_bytes"),
    );
}
#[test]
fn adaptive_reconcile_private_config_rehashed() {
    run_reconcile_config_case(
        "reconcile_config_rehashed",
        concat!(
            module_path!(),
            "::adaptive_reconcile_private_config_rehashed"
        ),
    );
}
#[test]
fn adaptive_reconcile_private_config_trial_digest() {
    run_reconcile_config_case(
        "reconcile_config_trial_digest",
        concat!(
            module_path!(),
            "::adaptive_reconcile_private_config_trial_digest"
        ),
    );
}
#[test]
fn adaptive_reconcile_private_config_valid() {
    run_reconcile_config_case(
        "reconcile_config_valid",
        concat!(module_path!(), "::adaptive_reconcile_private_config_valid"),
    );
}

pub(super) fn run_case(case: &'static str, test_path: &str) {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let binding = SweepControllerBinding {
        name: "sweep".into(),
        namespace: "bench".into(),
        uid: "parent-uid".into(),
        generation: 1,
        epoch: "1778027130".into(),
    };
    let mut sweep=AIPerfSweep::decode_yaml("apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfSweep\nmetadata: {name: sweep, namespace: bench, uid: parent-uid, generation: 1}\nspec:\n  image: aiperf:test\n  skipEndpointCheck: true\n  schemaVersion: '2.0'\n  benchmark:\n    model: m\n    endpoint: {url: http://localhost:8000}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n  sweep:\n    type: grid\n    parameters: {phases.profiling.concurrency: [1]}\n").unwrap();
    // Adaptive cases bind recovery to the trial content identity, so they need
    // a child materialized by the adaptive producer rather than the grid one.
    let (child_name, documents) = if case.starts_with("adaptive_") {
        sweep.spec.sweep = json!({
            "type":"adaptive_search", "maxIterations":2, "nInitialPoints":1, "randomSeed":42,
            "searchSpace":[{"path":"phases.profiling.concurrency","lo":1,"hi":2,"kind":"int"}],
            "objectives":[{"metric":"output_token_throughput","stat":"avg","direction":"maximize"}]
        });
        let parameters = BTreeMap::from([("phases.profiling.concurrency".into(), json!(1))]);
        let (name, documents, _) = materialize_operator_adaptive_trial(
            &sweep,
            &binding.epoch,
            binding.child_generation(),
            0,
            0,
            AdaptiveTrialProposal {
                parameters: &parameters,
                is_first_sla_probe: true,
            },
            None,
        )
        .unwrap();
        (name, documents)
    } else {
        let (name, documents, _) =
            materialize_operator_sweep(sweep.clone(), &binding.epoch, binding.child_generation())
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
        (name, documents)
    };
    let mut child = documents
        .iter()
        .find(|value| value["kind"] == "AIPerfJob")
        .unwrap()
        .clone();
    child["metadata"]["namespace"] = json!("bench");
    child["metadata"]["uid"] = json!("child-uid");
    child["status"] = json!({"phase":"Completed","startTime":"2026-01-01T00:00:01Z","completionTime":"2026-01-01T00:00:02Z","summary":{"request_count":{"avg":1.0},"request_throughput":{"avg":10.0},"output_token_throughput":{"avg":9.0}}});
    let view = static_child_view(&child_name, &documents, Some(&child), "Completed".into());
    let mut status = static_sweep_status(1, &[view], None, &FailurePolicy::default(), false);
    if case.starts_with("withheld_") {
        status["notScheduledChildren"] = json!([child_name]);
        status["runStates"] = json!({"pending":0,"running":0,"completed":0,"failed":0,"cancelled":0,"notScheduled":1});
        status["completedRuns"] = json!(0);
        status["runs"] = json!([]);
    }
    if case.starts_with("withheld_cancelled") {
        child["status"]["phase"] = json!("Cancelled");
    }
    if matches!(case, "pending" | "pending_race" | "withheld_pending") {
        status["completionTime"] = json!("2026-01-01T00:00:00Z");
    }
    child["status"]["summary"] = json!({"request_count":{"avg":1.0},"request_throughput":{"avg":20.0},"output_token_throughput":{"avg":12.5}});
    if matches!(case, "pending" | "pending_race" | "withheld_pending") {
        child["status"]["phase"] = json!("Running");
    }
    if case == "cancel_ack" {
        child["status"]["phase"] = json!("Running");
        child["status"]
            .as_object_mut()
            .unwrap()
            .remove("completionTime");
        child["status"]["summary"] = json!({});
        status = static_sweep_status(
            1,
            &[static_child_view(
                &child_name,
                &documents,
                Some(&child),
                "Cancelled".into(),
            )],
            None,
            &FailurePolicy::default(),
            true,
        );
    }
    let mut config = documents
        .iter()
        .find(|value| value["kind"] == "ConfigMap")
        .unwrap()
        .clone();
    if case.starts_with("private_config_") {
        // Metadata cases leave exact bytes/digest intact; payload cases keep
        // the child binding intact. Every refusal must precede producer output.
        child["status"]["phase"] = json!("Failed");
        match case {
            "private_config_mutable" => config["immutable"] = json!(false),
            "private_config_generation" => {
                config["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-generation"] =
                    json!("99");
            }
            "private_config_bytes" | "private_config_rehashed_bytes" => {
                let raw = format!("{}\n", config["data"]["run_config.json"].as_str().unwrap());
                if case == "private_config_rehashed_bytes" {
                    config["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] =
                        json!(format!("sha256:{:x}", Sha256::digest(raw.as_bytes())));
                }
                config["data"]["run_config.json"] = json!(raw);
            }
            _ => panic!("unexpected private ConfigMap case {case}"),
        }
    }
    let mut resource = serde_json::to_value(&sweep).unwrap();
    resource["metadata"]["resourceVersion"] = json!("7");
    // Inflate the spec past the inline budget through a schema-valid open map:
    // recovery decodes the live AIPerfSweep strictly, as reconciliation does.
    resource["spec"]["variables"] = json!({"aggregatePadding": "x".repeat(12_000)});
    resource["status"] = status.clone();
    resource["status"]["phase"] = json!("Running");
    resource["status"]["completedRuns"] = json!(0);
    // The operator publishes the withheld dimension on every status write,
    // including the zero spelling, so a Running parent whose aggregation
    // status write is later blocked still carries `notScheduled`: recovery's
    // reconciliation requires the live field to prove the sealed count.
    resource["status"]["runStates"] =
        json!({"pending":0,"running":0,"completed":0,"failed":0,"cancelled":0,"notScheduled":0});
    if case.starts_with("withheld_") {
        resource["status"]["runStates"]["notScheduled"] = json!(1);
    }
    if case.starts_with("withheld_cancelled") || case == "cancel_ack" {
        resource["spec"]["cancel"] = json!(true);
    }
    if case == "withheld_cancelled_counter_recovery" {
        resource["status"]["runStates"]["notScheduled"] = json!(0);
        resource["status"]["notScheduledChildren"] = json!([]);
    }
    if case.starts_with("adaptive_") {
        let plan = resolve_adaptive_sweep_plan(&sweep).unwrap();
        let digest =
            aiperf_kube::operator::handlers::private_sweep_child::private_sweep_child_binding(
                &child,
            )
            .unwrap()
            .unwrap()
            .run_digest;
        let trials = vec![AdaptiveSweepRun {
            trial_id: "suggestion-0".into(),
            index: 0,
            run_index: 0,
            parameters: BTreeMap::from([("phases.profiling.concurrency".into(), json!(1))]),
            phase: "Completed".into(),
            objectives: Some(BTreeMap::from([("output_token_throughput".into(), 12.5)])),
            constraint_violations: Some(BTreeMap::new()),
            convergence_value: Some(9.0),
            converged: true,
            next_eligible_at: None,
            content_identity: digest,
        }];
        let planner = AdaptivePlannerStatus {
            init: plan.descriptor.init,
            helper_identity: "fixture-helper".into(),
            helper_dependencies: BTreeMap::new(),
            history_digest: adaptive_planner_history_digest(
                &adaptive_planner_outcomes(&trials, 1).unwrap(),
            )
            .unwrap(),
        };
        status["adaptiveTrials"] = serde_json::to_value(&trials).unwrap();
        status["adaptivePlanner"] = serde_json::to_value(planner).unwrap();
        resource["status"]["adaptiveTrials"] = status["adaptiveTrials"].clone();
        resource["status"]["adaptivePlanner"] = status["adaptivePlanner"].clone();
    }
    if case == "adaptive_produce_new_child" {
        resource["spec"]["cancel"] = json!(true);
        status["adaptiveTrials"][0]["phase"] = json!("PendingSubmit");
        status["adaptiveTrials"][0]["converged"] = json!(false);
        status["adaptiveTrials"][0]
            .as_object_mut()
            .unwrap()
            .remove("objectives");
        status["adaptivePlanner"]["historyDigest"] =
            json!(adaptive_planner_history_digest(&[]).unwrap());
        resource["status"]["adaptiveTrials"] = status["adaptiveTrials"].clone();
        resource["status"]["adaptivePlanner"] = status["adaptivePlanner"].clone();
    }
    if matches!(
        case,
        "adaptive_produce_epoch" | "adaptive_produce_epoch_lost"
    ) {
        child["status"]["runEpoch"] = json!("42");
    }
    if case.starts_with("adaptive_produce_settle_") || case == "static_settle_delay" {
        child["status"]["summary"] = json!({});
        child["status"]["runEpoch"] = Value::Null;
    }
    let observations = if case == "adaptive_produce_new_child" {
        BTreeMap::new()
    } else {
        BTreeMap::from([(child_name.clone(), child.clone())])
    };
    if case.starts_with("adaptive_") {
        validate_private_sweep_child(
            &child,
            &child_name,
            &binding.name,
            &binding.uid,
            binding.child_generation(),
            &binding.epoch,
            status["adaptiveTrials"][0]["contentIdentity"].as_str(),
        )
        .unwrap();
    }
    let fixture = json!({"resource":resource.clone(), "status":status.clone(),
        "childName":child_name.clone(), "observations":observations, "child":child.clone()});
    let server = Server::new(
        State {
            parent: resource.clone(),
            child,
            config,
            requests: Vec::new(),
            terminal_attempts: 0,
            child_reads: 0,
            advanced: false,
            results_root: None,
            sealed_when_journal_accepted: None,
        },
        case,
    );
    let config_root = tempfile::tempdir().unwrap();
    std::fs::write(
        config_root.path().join("fixture.json"),
        serde_json::to_vec(&fixture).unwrap(),
    )
    .unwrap();
    let path = config_root.path().join("config");
    std::fs::write(&path,format!("apiVersion: v1\nkind: Config\nclusters:\n- name: fake\n  cluster: {{server: 'http://{}'}}\ncontexts:\n- name: fake\n  context: {{cluster: fake, user: fake, namespace: bench}}\ncurrent-context: fake\nusers:\n- name: fake\n  user: {{}}\n",server.address)).unwrap();
    let root = tempfile::tempdir().unwrap();
    server.state.lock().unwrap().results_root = Some(root.path().to_owned());
    if crate::isolation::ran_in_child(
        test_path,
        &[
            ("KUBECONFIG", path.to_str()),
            ("AIPERF_RESULTS_DIR", root.path().to_str()),
            (SUMMARY_RACE_REFRESH_ATTEMPTS_ENV, Some("2")),
            (SUMMARY_RACE_REFRESH_SECONDS_ENV, Some("2")),
            (
                "AIPERF_K8S_JOBSET_SWEEP_AGGREGATE_INLINE_MAX_BYTES",
                Some("10000"),
            ),
            ("HTTP_PROXY", None),
            ("HTTPS_PROXY", None),
            ("ALL_PROXY", None),
            ("NO_PROXY", None),
            ("http_proxy", None),
            ("https_proxy", None),
            ("all_proxy", None),
            ("no_proxy", None),
            ("KUBE_RS_DEBUG_OVERRIDE_URL", None),
            ("KUBERNETES_SERVICE_HOST", None),
            ("KUBERNETES_SERVICE_PORT", None),
        ],
    ) {
        let state = server.state.lock().unwrap();
        if case.starts_with("adaptive_produce_") || case == "static_settle_delay" {
            assert_eq!(state.terminal_attempts, 0);
            assert!(
                !state
                    .requests
                    .iter()
                    .any(|(request, _)| request.contains("/configmaps/"))
            );
            if case.starts_with("adaptive_produce_") {
                assert_eq!(state.parent["status"]["phase"], "Aggregating");
                assert_eq!(state.parent["status"]["aggregation"]["phase"], "Running");
                assert_eq!(
                    state
                        .requests
                        .iter()
                        .filter(|(_, patch)| patch.as_array().is_some_and(|ops| ops
                            .iter()
                            .any(|op| op["path"] == "/status/aggregation"
                                && op["value"]["phase"] == "Complete")))
                        .count(),
                    0
                );
            }
            assert!(
                !root
                    .path()
                    .join(aiperf_results::results_layout::READY_MARKER_NAME)
                    .exists()
            );
            return;
        }
        if case.starts_with("private_config_") {
            assert!(state.requests.iter().any(
                |(request, _)| request.starts_with("GET ") && request.contains("/configmaps/")
            ));
            assert!(
                state
                    .requests
                    .iter()
                    .all(|(request, _)| request.starts_with("GET "))
            );
            assert!(
                !root
                    .path()
                    .join(aiperf_results::results_layout::READY_MARKER_NAME)
                    .exists()
            );
            assert_eq!(state.parent["status"]["phase"], "Running");
            return;
        }
        assert_ne!(
            state.parent["status"]["aggregation"]["phase"], "Failed",
            "a race is never a terminal aggregation failure"
        );
        if matches!(
            case,
            "missing_summary"
                | "replaced_child"
                | "same_parent_replacement"
                | "missing_sealed_uid"
                | "new_row"
                | "error_publication"
                | "pending_race"
        ) {
            assert_eq!(state.parent["status"]["phase"], "Aggregating");
        } else if matches!(case, "pending" | "withheld_pending") {
            assert_eq!(state.parent["status"]["phase"], "Running");
            let patch = state
                .requests
                .iter()
                .find(|(request, body)| request.starts_with("PATCH ") && body.is_object())
                .unwrap();
            assert_eq!(patch.1["status"]["phase"], "Running");
            assert!(patch.1["status"].get("completionTime").is_none());
        } else if case == "cancel_ack" {
            assert_eq!(state.parent["status"]["phase"], "Cancelled");
            assert_eq!(
                state.parent["status"]["runs"][0]["completedAt"],
                Value::Null
            );
            assert_eq!(
                state.child["status"]["completionTime"],
                "2026-01-01T00:00:02Z"
            );
            assert_eq!(state.parent["status"]["runStates"]["cancelled"], 1);
        } else if case.starts_with("withheld_cancelled") {
            assert_eq!(state.parent["status"]["phase"], "Cancelled");
            assert_eq!(state.parent["status"]["runStates"]["notScheduled"], 1);
            assert_eq!(state.parent["status"]["runStates"]["cancelled"], 0);
            assert_eq!(state.parent["status"]["completedRuns"], 0);
            assert_eq!(state.parent["status"]["runs"], json!([]));
            if case == "withheld_cancelled_counter_recovery" {
                let membership = state
                    .requests
                    .iter()
                    .position(|(_, patch)| {
                        patch.as_array().is_some_and(|ops| {
                            ops.iter().any(|op| {
                                op["path"] == "/status/notScheduledChildren"
                                    && op["value"].as_array().is_some_and(|names| names.len() == 1)
                            })
                        })
                    })
                    .unwrap();
                let terminal = state
                    .requests
                    .iter()
                    .position(|(_, patch)| {
                        patch.as_array().is_some_and(|ops| {
                            ops.iter().any(|op| {
                                op["path"] == "/status/aggregation"
                                    && op["value"]["phase"] == "Complete"
                            })
                        })
                    })
                    .unwrap();
                assert!(
                    membership < terminal,
                    "withholding identity must be durable before final publication"
                );
                assert_eq!(
                    state.parent["status"]["notScheduledChildren"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
            }
        } else {
            assert_eq!(state.parent["status"]["phase"], "Succeeded");
            if case == "withheld_completed" {
                assert_eq!(state.parent["status"]["runStates"]["notScheduled"], 0);
                assert_eq!(state.parent["status"]["runStates"]["completed"], 1);
            }
            let expected = if matches!(
                case,
                "shrink" | "during_produce" | "after_get" | "recovery_race"
            ) {
                35.0
            } else {
                20.0
            };
            assert_eq!(
                state.parent["status"]["runs"][0]["metrics"]["request_throughput"]["avg"],
                expected
            );
            if expected == 35.0 {
                assert!(
                    state.parent["status"]["runs"][0]["metrics"]
                        .get("output_token_throughput")
                        .is_none()
                );
            }
            assert_eq!(state.parent["status"]["completedRuns"], 1);
            assert_eq!(state.parent["status"]["currentChildRef"], Value::Null);
            if case == "unrelated" {
                assert_eq!(state.parent["status"]["unrelatedWriter"], "preserved");
            }
        }
        if case == "adaptive_final_409" {
            // The computed journal must be durable in the aggregation-phase write,
            // before the bundle is sealed and the terminal status is attempted.
            let op = |ops: &[Value], path: &str| {
                ops.iter()
                    .find(|op| op["path"] == path)
                    .map(|op| op["value"].clone())
            };
            let persisted = state
                .requests
                .iter()
                .position(|(_, patch)| {
                    patch.as_array().is_some_and(|ops| {
                        op(ops, "/status/aggregation")
                            .is_some_and(|value| value["phase"] == "Running")
                            && op(ops, "/status/adaptiveTrials").as_ref()
                                == status.get("adaptiveTrials")
                            && op(ops, "/status/adaptivePlanner").as_ref()
                                == status.get("adaptivePlanner")
                    })
                })
                .expect("the aggregation-phase write persists the computed adaptive journal");
            let terminal = state
                .requests
                .iter()
                .position(|(_, patch)| {
                    patch.as_array().is_some_and(|ops| {
                        op(ops, "/status/aggregation")
                            .is_some_and(|value| value["phase"] == "Complete")
                    })
                })
                .unwrap();
            assert!(
                persisted < terminal,
                "the adaptive journal must be durable before final publication"
            );
            assert_eq!(
                state.sealed_when_journal_accepted,
                Some(false),
                "the adaptive journal must be durable before the bundle is sealed"
            );
        }
        assert!(!state.requests.iter().any(|(_, patch)| {
            patch.as_array().is_some_and(|ops| {
                ops.iter().any(|op| {
                    op["path"] == "/status/aggregation" && op["value"]["phase"] == "Failed"
                })
            })
        }));
        return;
    }
    // The inherited kubeconfig addresses the parent's server. Its materialized
    // fixture, not a second materialization in this process, owns the digest.
    let inherited_config = PathBuf::from(std::env::var_os("KUBECONFIG").unwrap());
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(inherited_config.with_file_name("fixture.json")).unwrap(),
    )
    .unwrap();
    let mut resource = fixture["resource"].clone();
    let mut status = fixture["status"].clone();
    let child_name = fixture["childName"].as_str().unwrap().to_owned();
    let expected_adaptive = (
        status.get("adaptiveTrials").cloned(),
        status.get("adaptivePlanner").cloned(),
    );
    if case.starts_with("adaptive_") {
        validate_private_sweep_child(
            &fixture["child"],
            &child_name,
            &binding.name,
            &binding.uid,
            binding.child_generation(),
            &binding.epoch,
            status["adaptiveTrials"][0]["contentIdentity"].as_str(),
        )
        .unwrap();
    }
    let mut observed_children: BTreeMap<String, Value> =
        serde_json::from_value(fixture["observations"].clone()).unwrap();
    if case == "adaptive_produce_empty_uid" {
        observed_children.get_mut(&child_name).unwrap()["metadata"]["uid"] = json!("");
    }
    let observed = (case.starts_with("adaptive_") && case != "adaptive_produce_no_observations")
        .then_some(&observed_children);
    match case {
        "adaptive_produce_missing_journal" => {
            status.as_object_mut().unwrap().remove("adaptiveTrials");
        }
        "adaptive_produce_invalid_journal" => status["adaptiveTrials"] = json!("invalid"),
        "adaptive_produce_duplicate_journal" => {
            let duplicate = status["adaptiveTrials"][0].clone();
            status["adaptiveTrials"]
                .as_array_mut()
                .unwrap()
                .push(duplicate);
        }
        "adaptive_produce_unplanned_child" => status["adaptiveTrials"] = json!([]),
        _ => {}
    }
    let waits = std::cell::RefCell::new(Vec::new());
    let mut settle_wait = |duration| waits.borrow_mut().push(duration);
    if case == "static_settle_delay" {
        let mut child = fixture["child"].clone();
        settle_child_summary(
            &mut child,
            &binding,
            &child_name,
            None,
            None,
            false,
            &mut settle_wait,
        )
        .unwrap();
        assert_eq!(*waits.borrow(), vec![Duration::from_secs(2)]);
        assert!(
            child["status"]["summary"]
                .as_object()
                .is_some_and(|summary| !summary.is_empty())
        );
        return;
    }
    if case.starts_with("private_config_") {
        let error = produce(
            &resource,
            &binding,
            status,
            std::slice::from_ref(&child_name),
            observed,
            &mut settle_wait,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("private sweep child run ConfigMap"),
            "{error:#}"
        );
        assert!(
            read_json(
                &results_dir("/results"),
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
            )
            .unwrap()
            .is_none()
        );
        return;
    }
    if matches!(case, "pending" | "withheld_pending") {
        complete(
            &resource,
            &binding,
            status,
            std::slice::from_ref(&child_name),
            observed,
            &mut settle_wait,
        )
        .unwrap();
        assert!(
            read_json(
                &results_dir("/results"),
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
            )
            .unwrap()
            .is_none()
        );
        return;
    }
    if case == "cancel_ack" {
        complete(
            &resource,
            &binding,
            status.clone(),
            std::slice::from_ref(&child_name),
            observed,
            &mut settle_wait,
        )
        .unwrap();
        resource =
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap();
        assert_eq!(resource["status"]["phase"], "Running");
        assert_eq!(resource["status"]["runs"][0]["completedAt"], Value::Null);
        status = resource["status"].clone();
    }
    let error = complete(
        &resource,
        &binding,
        status,
        std::slice::from_ref(&child_name),
        observed,
        &mut settle_wait,
    )
    .unwrap_err();
    if case.starts_with("adaptive_produce_") {
        if matches!(
            case,
            "adaptive_produce_new_child"
                | "adaptive_produce_phase"
                | "adaptive_produce_settle_phase"
                | "adaptive_produce_settle_epoch"
        ) {
            assert!(
                error.is::<aiperf_kube::client::StatusWriteConflict>(),
                "{error:#}"
            );
        } else {
            assert!(error.is::<AggregateRecoveryConflict>(), "{error:#}");
            let expected = match case {
                "adaptive_produce_replaced" | "adaptive_produce_settle_uid" => {
                    "adaptive child was replaced"
                }
                "adaptive_produce_epoch" | "adaptive_produce_epoch_lost" => {
                    "adaptive child result epoch changed"
                }
                "adaptive_produce_missing" => {
                    "observed adaptive child disappeared before bundle publication"
                }
                "adaptive_produce_empty_uid" => "adaptive observation lacks child UID",
                "adaptive_produce_no_observations" => {
                    "adaptive producer lacks observed child identities"
                }
                "adaptive_produce_missing_journal" => "adaptive producer lacks its trial journal",
                "adaptive_produce_invalid_journal" => "adaptive producer trial journal is invalid",
                "adaptive_produce_duplicate_journal" => {
                    "adaptive producer trial identity is duplicated"
                }
                "adaptive_produce_unplanned_child" => {
                    "adaptive producer child is absent from its trial journal"
                }
                "adaptive_produce_digest" | "adaptive_produce_settle_digest" => {
                    "mismatched canonical run digest"
                }
                "adaptive_produce_settle_missing" => "disappeared during summary settle",
                _ => panic!("unexpected adaptive producer case {case}"),
            };
            assert!(format!("{error:#}").contains(expected), "{case}: {error:#}");
        }
        let expected_waits = if case.starts_with("adaptive_produce_settle_") {
            vec![Duration::from_secs(2)]
        } else {
            vec![]
        };
        assert_eq!(*waits.borrow(), expected_waits);
        assert!(
            read_json(
                &results_dir("/results"),
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
            )
            .unwrap()
            .is_none()
        );
        return;
    }
    assert!(
        error.is::<aiperf_kube::client::StatusWriteConflict>()
            || format!("{error:#}").contains("publish fenced sweep aggregate status"),
        "{error:#}"
    );
    let results = results_dir("/results");
    if matches!(case, "error_publication" | "pending_race") {
        assert!(
            read_json(
                &results,
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
            )
            .unwrap()
            .is_none()
        );
        return;
    }
    if case == "before_seal" {
        assert!(
            read_json(
                &results,
                Path::new(aiperf_results::results_layout::READY_MARKER_NAME)
            )
            .unwrap()
            .is_none()
        );
        let snapshot =
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap();
        assert_eq!(snapshot["status"]["phase"], "Running");
        assert_eq!(
            snapshot["status"]["runs"][0]["metrics"]["request_throughput"]["avg"],
            30.0
        );
        let name = child_name;
        let child = aiperf_kube::client::get("AIPerfJob", &name, &binding.namespace).unwrap();
        let status = static_sweep_status(
            1,
            &[static_child_view(
                &name,
                &[],
                Some(&child),
                "Completed".into(),
            )],
            snapshot.pointer("/status/runs"),
            &FailurePolicy::default(),
            false,
        );
        complete(&snapshot, &binding, status, &[name], None, |_| {}).unwrap();
        return;
    }
    let aggregate = relative(&binding).join("aggregate.json");
    let sealed_paths = [
        aggregate.clone(),
        relative(&binding).join("children.json"),
        relative(&binding).join("sweep_aggregate/manifest.json"),
        PathBuf::from(aiperf_results::results_layout::READY_MARKER_NAME),
    ];
    let immutable = sealed_paths
        .iter()
        .map(|path| {
            (
                path.clone(),
                crate::sweep::publish::read_kube_sweep_artifact(&results, path)
                    .unwrap()
                    .unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let before = immutable[&aggregate].clone();
    let sealed: Value = serde_json::from_slice(&before).unwrap();
    if case.starts_with("withheld_cancelled") {
        assert_eq!(sealed["runs"], json!([]));
        assert_eq!(sealed["runStates"]["notScheduled"], 1);
        assert_eq!(sealed["runStates"]["cancelled"], 0);
    } else if case == "cancel_ack" {
        assert_eq!(sealed["runs"][0]["completedAt"], Value::Null);
        assert_eq!(sealed["runStates"]["cancelled"], 1);
    } else {
        assert_eq!(
            sealed["runs"][0]["metrics"]["request_throughput"]["avg"],
            20.0
        );
    }
    let snapshot =
        aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap();
    let raw_before = snapshot["status"].clone();
    if case == "adaptive_final_409" {
        assert!(error.is::<aiperf_kube::client::StatusWriteConflict>());
        assert_eq!(
            snapshot["status"]["adaptiveTrials"][0]["phase"],
            "Initializing"
        );
        assert_eq!(sealed.get("adaptiveTrials"), expected_adaptive.0.as_ref());
        assert_eq!(sealed.get("adaptivePlanner"), expected_adaptive.1.as_ref());
        // Each negative must fail for its own reason, against a positive control
        // that observes the real child and passes under the same inputs.
        let records = load_bundle(&results, &binding).unwrap()["children"]["children"]
            .as_array()
            .unwrap()
            .clone();
        let observe =
            |name: &str| aiperf_kube::client::get_opt("AIPerfJob", name, &binding.namespace);
        let reason = |error: anyhow::Error| -> &'static str {
            error
                .downcast_ref::<AggregateRecoveryConflict>()
                .map(|conflict| conflict.0)
                .unwrap_or_else(|| panic!("expected an aggregate recovery conflict: {error:#}"))
        };
        let control = load_bundle(&results, &binding).unwrap();
        assert_eq!(
            adaptive_recovery_identities(&snapshot, &control["parent"], &records).unwrap(),
            BTreeMap::from([(
                child_name.clone(),
                expected_adaptive.0.as_ref().unwrap()[0]["contentIdentity"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )]),
            "the unmutated journal anchors the real child to its trial identity"
        );
        recovered_status(&snapshot, &binding, control, observe)
            .expect("the unmutated journal recovers with the real child observed");
        // The sealed incarnation of the real child with another run digest is an
        // observed conflict, never an absent child replaced by retained evidence.
        let foreign_digest = format!("sha256:{}", "0".repeat(64));
        let observe_foreign_digest = |name: &str| {
            observe(name).map(|child| {
                child.map(|mut child| {
                    child["metadata"]["annotations"][PRIVATE_RUN_DIGEST] =
                        json!(foreign_digest.clone());
                    child
                })
            })
        };
        assert_eq!(
            reason(
                recovered_status(
                    &snapshot,
                    &binding,
                    load_bundle(&results, &binding).unwrap(),
                    observe_foreign_digest
                )
                .unwrap_err()
            ),
            "current adaptive child run digest differs from its sealed trial identity"
        );
        // A terminal sealed phase was observed from the same child and must agree
        // with its outcome; a non-terminal one may predate the child settling.
        for (phase, expected) in [
            (
                "Cancelled",
                Some("sealed adaptive trial phase disagrees with its child outcome"),
            ),
            (
                "Failed",
                Some("sealed adaptive trial phase disagrees with its child outcome"),
            ),
            ("Initializing", None),
        ] {
            let mut bundle = load_bundle(&results, &binding).unwrap();
            let mut trials: Vec<AdaptiveSweepRun> =
                serde_json::from_value(bundle["parent"]["adaptiveTrials"].clone()).unwrap();
            trials[0].phase = phase.to_owned();
            bundle["parent"]["adaptiveTrials"] = serde_json::to_value(&trials).unwrap();
            // Re-seal the planner digest so only the phase/outcome agreement differs.
            bundle["parent"]["adaptivePlanner"]["historyDigest"] = json!(
                adaptive_planner_history_digest(&adaptive_planner_outcomes(&trials, 1).unwrap())
                    .unwrap()
            );
            let result = adaptive_recovery_identities(&snapshot, &bundle["parent"], &records);
            match expected {
                Some(expected) => assert_eq!(reason(result.unwrap_err()), expected, "{phase}"),
                None => assert_eq!(result.unwrap().len(), 1, "{phase}"),
            }
        }
        for (key, value) in [
            ("trialId", json!("foreign-trial")),
            ("index", json!(99)),
            ("runIndex", json!(99)),
            ("parameters", json!({"phases.profiling.concurrency":99})),
            ("contentIdentity", json!("sha256:foreign")),
        ] {
            let mut changed = snapshot.clone();
            changed["status"]["adaptiveTrials"][0][key] = value;
            let bundle = load_bundle(&results, &binding).unwrap();
            let expected = "live adaptive trial identities differ from the sealed journal";
            assert_eq!(
                reason(
                    adaptive_recovery_identities(&changed, &bundle["parent"], &records)
                        .unwrap_err()
                ),
                expected,
                "{key}"
            );
            assert_eq!(
                reason(recovered_status(&changed, &binding, bundle, observe).unwrap_err()),
                expected,
                "{key}"
            );
        }
        for (mutation, expected) in [
            ("duplicate", "adaptive trial identity is duplicated"),
            (
                "missing",
                "the ready adaptive bundle predates sealed trial journals, so its trials cannot be verified; \
                 keep the retained results bundle, then delete and resubmit the AIPerfSweep to publish a verified outcome",
            ),
            (
                "digest",
                "sealed adaptive planner digest disagrees with its trials",
            ),
            (
                "helper",
                "adaptive planner authority differs from the sealed journal",
            ),
            (
                "dependencies",
                "adaptive planner authority differs from the sealed journal",
            ),
            (
                "init",
                "adaptive planner authority differs from the sealed journal",
            ),
            ("invalid_planner", "adaptive planner snapshot is invalid"),
        ] {
            let mut bundle = load_bundle(&results, &binding).unwrap();
            match mutation {
                "duplicate" => {
                    let row = bundle["parent"]["adaptiveTrials"][0].clone();
                    bundle["parent"]["adaptiveTrials"]
                        .as_array_mut()
                        .unwrap()
                        .push(row);
                }
                "missing" => {
                    bundle["parent"]
                        .as_object_mut()
                        .unwrap()
                        .remove("adaptiveTrials");
                }
                "digest" => {
                    bundle["parent"]["adaptivePlanner"]["historyDigest"] = json!("different")
                }
                "helper" => {
                    bundle["parent"]["adaptivePlanner"]["helperIdentity"] = json!("different")
                }
                "dependencies" => {
                    bundle["parent"]["adaptivePlanner"]["helperDependencies"] =
                        json!({"foreign":"1"})
                }
                "init" => bundle["parent"]["adaptivePlanner"]["init"]["seed"] = json!(4242),
                "invalid_planner" => {
                    bundle["parent"]["adaptivePlanner"]["init"]["seed"] = json!("different")
                }
                _ => panic!("unhandled adaptive journal mutation fixture: {mutation}"),
            }
            assert_eq!(
                reason(
                    adaptive_recovery_identities(&snapshot, &bundle["parent"], &records)
                        .unwrap_err()
                ),
                expected,
                "{mutation}"
            );
            assert_eq!(
                reason(recovered_status(&snapshot, &binding, bundle, observe).unwrap_err()),
                expected,
                "{mutation}"
            );
        }
        for (kind, keep_planner) in [
            ("adaptive_search", false),
            ("adaptive_search", true),
            ("grid", true),
        ] {
            let mut changed = snapshot.clone();
            let mut bundle = load_bundle(&results, &binding).unwrap();
            changed["spec"]["sweep"]["type"] = json!(kind);
            bundle["parent"]["specSnapshot"] = spec_snapshot(&changed).unwrap();
            changed["status"]
                .as_object_mut()
                .unwrap()
                .remove("adaptiveTrials");
            bundle["parent"]
                .as_object_mut()
                .unwrap()
                .remove("adaptiveTrials");
            if !keep_planner {
                changed["status"]
                    .as_object_mut()
                    .unwrap()
                    .remove("adaptivePlanner");
                bundle["parent"]
                    .as_object_mut()
                    .unwrap()
                    .remove("adaptivePlanner");
            }
            assert!(
                recovered_status(&changed, &binding, bundle, |_| Ok(None))
                    .unwrap_err()
                    .is::<AggregateRecoveryConflict>(),
                "{kind}, planner={keep_planner}"
            );
        }
        let mut static_with_journal = snapshot.clone();
        static_with_journal["spec"]["sweep"]["type"] = json!("grid");
        let bundle = load_bundle(&results, &binding).unwrap();
        assert!(
            adaptive_recovery_identities(&static_with_journal, &bundle["parent"], &records)
                .unwrap_err()
                .is::<AggregateRecoveryConflict>()
        );
        let mut prestart = snapshot.clone();
        prestart["spec"]["cancel"] = json!(true);
        prestart["status"]["adaptiveTrials"] = json!([]);
        prestart["status"]
            .as_object_mut()
            .unwrap()
            .remove("adaptivePlanner");
        assert!(
            adaptive_recovery_identities(&prestart, &json!({"adaptiveTrials":[]}), &[])
                .unwrap()
                .is_empty()
        );
        let mut templated = snapshot.clone();
        templated["spec"]["multiRun"] = json!({"numRuns":"{{ replicas }}"});
        templated["spec"]["variables"] = json!({"replicas":2});
        let mut bundle = load_bundle(&results, &binding).unwrap();
        let mut trials: Vec<AdaptiveSweepRun> =
            serde_json::from_value(bundle["parent"]["adaptiveTrials"].clone()).unwrap();
        trials[0].converged = false;
        let mut second = trials[0].clone();
        second.run_index = 1;
        second.content_identity = "sha256:second-trial".into();
        trials.push(second);
        bundle["parent"]["adaptiveTrials"] = serde_json::to_value(&trials).unwrap();
        bundle["parent"]["adaptivePlanner"]["historyDigest"] = json!(
            adaptive_planner_history_digest(&adaptive_planner_outcomes(&trials, 2).unwrap())
                .unwrap()
        );
        templated["status"]["adaptiveTrials"] = bundle["parent"]["adaptiveTrials"].clone();
        templated["status"]["adaptiveTrials"]
            .as_array_mut()
            .unwrap()
            .reverse();
        let mut records = bundle["children"]["children"].as_array().unwrap().clone();
        records[0]["name"] = json!("sweep-v00-t0");
        records[0]["trial_index"] = json!(0);
        let mut second = records[0].clone();
        second["name"] = json!("sweep-v00-t1");
        second["trial_index"] = json!(1);
        records.push(second);
        let anchored =
            adaptive_recovery_identities(&templated, &bundle["parent"], &records).unwrap();
        assert_eq!(
            anchored.len(),
            2,
            "rendered run count and reordered immutable identities"
        );
        for cancel in [false, true] {
            templated["spec"]["cancel"] = json!(cancel);
            for (field, value) in [
                ("name", json!("foreign-child")),
                ("trial_index", json!("0")),
                ("trial_index", json!(true)),
                ("trial_index", Value::Null),
                ("trial_index", json!(0.5)),
            ] {
                let mut changed = records.clone();
                changed[0][field] = value;
                assert!(
                    adaptive_recovery_identities(&templated, &bundle["parent"], &changed)
                        .unwrap_err()
                        .is::<AggregateRecoveryConflict>(),
                    "{field}, cancel={cancel}"
                );
            }
        }
        templated["spec"]["cancel"] = json!(true);
        assert_eq!(
            adaptive_recovery_identities(&templated, &bundle["parent"], &records[..1])
                .unwrap()
                .len(),
            1,
            "cancel may retain a trial with no submitted outcome"
        );
        let mut unknown = records[0].clone();
        unknown["name"] = json!("unknown-child");
        unknown["trial_index"] = json!(99);
        records.push(unknown);
        assert_eq!(
            reason(
                adaptive_recovery_identities(&templated, &bundle["parent"], &records).unwrap_err()
            ),
            "sealed outcomes contain an unknown adaptive trial",
            "cancel cannot lend digest authority to an unknown outcome"
        );
        assert_eq!(
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap()["status"],
            raw_before
        );
    }
    if case == "missing_sealed_uid" {
        let mut bundle = load_bundle(&results, &binding).unwrap();
        bundle["children"]["children"][0]
            .as_object_mut()
            .unwrap()
            .remove("child_uid");
        let error = recovered_status(&snapshot, &binding, bundle, |name| {
            aiperf_kube::client::get_opt("AIPerfJob", name, &binding.namespace)
        })
        .unwrap_err();
        assert!(error.is::<AggregateRecoveryConflict>(), "{error:#}");
        assert_eq!(
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap()["status"],
            raw_before
        );
        return;
    }
    let resumed = resume(&snapshot, &binding);
    if matches!(
        case,
        "missing_summary" | "replaced_child" | "same_parent_replacement" | "new_row"
    ) {
        assert!(resumed.unwrap_err().is::<AggregateRecoveryConflict>());
        assert_eq!(
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap()["status"],
            raw_before
        );
    } else if case == "recovery_race" {
        assert!(
            resumed
                .unwrap_err()
                .is::<aiperf_kube::client::StatusWriteConflict>()
        );
        let snapshot =
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap();
        assert_eq!(
            snapshot["status"]["runs"][0]["metrics"]["request_throughput"]["avg"],
            30.0
        );
        assert!(resume(&snapshot, &binding).unwrap());
    } else {
        assert!(resumed.unwrap());
    }
    if case == "adaptive_final_409" {
        let restored =
            aiperf_kube::client::get("AIPerfSweep", &binding.name, &binding.namespace).unwrap();
        assert_eq!(
            restored["status"].get("adaptiveTrials"),
            expected_adaptive.0.as_ref()
        );
        assert_eq!(
            restored["status"].get("adaptivePlanner"),
            expected_adaptive.1.as_ref()
        );
        assert_eq!(restored["status"]["phase"], "Succeeded");
        assert_eq!(restored["status"]["aggregation"]["phase"], "Complete");
        assert!(
            restored
                .pointer("/status/aggregate/parent/adaptiveTrials")
                .is_none()
        );
        assert!(
            restored
                .pointer("/status/aggregate/parent/adaptivePlanner")
                .is_none()
        );
    }
    for (path, bytes) in immutable {
        assert_eq!(
            crate::sweep::publish::read_kube_sweep_artifact(&results, &path)
                .unwrap()
                .unwrap(),
            bytes,
            "recovery never rewrites immutable {}",
            path.display()
        );
    }
}

macro_rules! aggregate_case {
    ($name:ident,$case:literal) => {
        #[test]
        fn $name() {
            run_case($case, concat!(module_path!(), "::", stringify!($name)));
        }
    };
}
aggregate_case!(sweep_aggregate_json_test_race_before_seal, "before_seal");
aggregate_case!(
    sweep_aggregate_concurrent_rows_during_produce,
    "during_produce"
);
aggregate_case!(sweep_aggregate_json_test_race_after_final_get, "after_get");
aggregate_case!(
    sweep_aggregate_recovery_missing_summary_is_actionable,
    "missing_summary"
);
aggregate_case!(
    sweep_aggregate_recovery_replaced_child_is_actionable,
    "replaced_child"
);
aggregate_case!(
    sweep_aggregate_recovery_fresh_summary_replaces_not_unions,
    "shrink"
);
aggregate_case!(
    sweep_aggregate_recovery_unrelated_version_churn_succeeds,
    "unrelated"
);
aggregate_case!(
    sweep_aggregate_recovery_conflict_after_get_recomputes,
    "recovery_race"
);
aggregate_case!(
    sweep_aggregate_recovery_new_row_is_not_overwritten,
    "new_row"
);
aggregate_case!(
    sweep_aggregate_error_publication_uses_owned_version,
    "error_publication"
);

aggregate_case!(
    sweep_aggregate_adaptive_final_conflict_restores_the_sealed_journal,
    "adaptive_final_409"
);

aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_replaced_child,
    "adaptive_produce_replaced"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_changed_digest,
    "adaptive_produce_digest"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_defers_new_child_on_cancel,
    "adaptive_produce_new_child"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_changed_epoch,
    "adaptive_produce_epoch"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_settle_disappearance,
    "adaptive_produce_settle_missing"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_settle_uid,
    "adaptive_produce_settle_uid"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_settle_digest,
    "adaptive_produce_settle_digest"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_defers_settle_phase,
    "adaptive_produce_settle_phase"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_defers_settle_epoch,
    "adaptive_produce_settle_epoch"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_first_disappearance,
    "adaptive_produce_missing"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_lost_epoch,
    "adaptive_produce_epoch_lost"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_defers_first_phase_change,
    "adaptive_produce_phase"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_empty_observed_uid,
    "adaptive_produce_empty_uid"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_missing_observations,
    "adaptive_produce_no_observations"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_missing_journal,
    "adaptive_produce_missing_journal"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_invalid_journal,
    "adaptive_produce_invalid_journal"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_duplicate_journal,
    "adaptive_produce_duplicate_journal"
);
aggregate_case!(
    sweep_aggregate_adaptive_produce_refuses_unplanned_child,
    "adaptive_produce_unplanned_child"
);
aggregate_case!(
    sweep_aggregate_static_settle_preserves_first_delay,
    "static_settle_delay"
);

#[test]
fn sweep_aggregate_adaptive_policy_preserves_error_cause() {
    let error = adaptive_run_policy(&json!({})).unwrap_err();
    assert!(error.is::<AggregateRecoveryConflict>());
    assert!(error.chain().count() > 1, "{error:#}");
    assert!(format!("{error:#}").contains("adaptive run policy cannot be resolved"));
}

fn historical_snapshot() -> (SweepControllerBinding, Value, Value) {
    let binding = SweepControllerBinding {
        name: "sweep".into(),
        namespace: "bench".into(),
        uid: "parent-uid".into(),
        generation: 1,
        epoch: "1778027130".into(),
    };
    let rows=(0..2).map(|index|json!({"childName":format!("sweep-{index:04}"),"index":index,"label":format!("v{index}"),"values":"{}","phase":"Completed","startedAt":null,"completedAt":null,"metrics":{"request_throughput":{"avg":20.0}}})).collect::<Vec<_>>();
    let records=(0..2).map(|index|json!({"name":format!("sweep-{index:04}"),"status":"Succeeded","variation_index":index,"trial_index":null})).collect::<Vec<_>>();
    let counters = json!({"pending":0,"running":0,"completed":2,"failed":0,"cancelled":0});
    let resource = json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfSweep","metadata":{"name":"sweep","namespace":"bench","uid":"parent-uid","generation":1,"resourceVersion":"99"},"spec":{"sweep":{"type":"grid","parameters":{"concurrency":[1,2]}}},"status":{"phase":"Aggregating","runs":rows,"completedRuns":2,"failedRuns":0,"runStates":counters}});
    let bundle = json!({"parent":{"phase":"Succeeded","completedRuns":2,"failedRuns":0,"runStates":resource["status"]["runStates"],"runs":resource["status"]["runs"],"specSnapshot":spec_snapshot(&resource).unwrap()},"children":{"sweep_run_epoch":binding.epoch,"children":records}});
    (binding, resource, bundle)
}

#[test]
fn sweep_aggregate_historical_recovery_proves_equal_empty_and_reordered_rows() {
    for mode in ["equal", "empty", "reordered", "native_counter"] {
        let (binding, mut resource, bundle) = historical_snapshot();
        if mode == "empty" {
            resource["status"]["runs"][0]["metrics"] = json!({});
        }
        if mode == "reordered" {
            resource["status"]["runs"].as_array_mut().unwrap().reverse();
        }
        if mode == "native_counter" {
            resource["status"]["runStates"]["notScheduled"] = json!(0);
        }
        let live_order = resource["status"]["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(without_metrics)
            .collect::<Vec<_>>();
        let status = recovered_status(&resource, &binding, bundle, |_| Ok(None)).unwrap();
        if mode == "native_counter" {
            assert_eq!(status["runStates"]["notScheduled"], 0);
        }
        assert_eq!(
            status["runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(without_metrics)
                .collect::<Vec<_>>(),
            live_order
        );
        assert_eq!(
            status["runs"][0]["metrics"]["request_throughput"]["avg"],
            20.0
        );
    }
}

#[test]
fn sweep_aggregate_fresh_identity_ignores_only_retained_acknowledgement_times() {
    let row = json!({"childName":"child","index":0,"label":"v0","values":"{}","phase":"Cancelled","startedAt":null,"completedAt":null,"metrics":{}});
    let mut acknowledged = row.clone();
    acknowledged["startedAt"] = json!("2026-01-01T00:00:01Z");
    acknowledged["completedAt"] = json!("2026-01-01T00:00:02Z");
    assert_eq!(
        row_execution_identity(&row),
        row_execution_identity(&acknowledged)
    );
    assert_ne!(without_metrics(&row), without_metrics(&acknowledged));
    for field in ["childName", "index", "label", "values", "phase"] {
        let mut changed = acknowledged.clone();
        changed[field] = json!("different");
        assert_ne!(
            row_execution_identity(&row),
            row_execution_identity(&changed),
            "{field}"
        );
    }
}

#[test]
fn sweep_aggregate_recovery_does_not_adopt_unevidenced_withholding_counts() {
    for empty in [false, true] {
        for (sealed_count, live_count) in [(0_u64, Some(1_u64)), (1, Some(0)), (0, None)] {
            let (binding, mut resource, mut bundle) = historical_snapshot();
            if empty {
                resource["spec"]["cancel"] = json!(true);
                resource["status"]["completedRuns"] = json!(0);
                resource["status"]["runs"] = json!([]);
                resource["status"]["runStates"]["completed"] = json!(0);
                bundle["parent"]["phase"] = json!("Cancelled");
                bundle["parent"]["completedRuns"] = json!(0);
                bundle["parent"]["runs"] = json!([]);
                bundle["parent"]["runStates"]["completed"] = json!(0);
                bundle["parent"]["specSnapshot"] = spec_snapshot(&resource).unwrap();
                bundle["children"]["children"] = json!([]);
            }
            bundle["parent"]["runStates"]["notScheduled"] = json!(sealed_count);
            if let Some(count) = live_count {
                resource["status"]["runStates"]["notScheduled"] = json!(count);
            }
            let before = resource.clone();
            let sealed = bundle.clone();
            let error =
                recovered_status(&resource, &binding, bundle.clone(), |_| Ok(None)).unwrap_err();
            assert!(error.is::<AggregateRecoveryConflict>(), "{error:#}");
            assert_eq!(resource, before);
            assert_eq!(bundle, sealed);
        }
    }
    let (binding, mut resource, bundle) = historical_snapshot();
    resource["status"]["runStates"]["notScheduled"] = json!(1);
    let status = recovered_status(&resource, &binding, bundle, |_| Ok(None)).unwrap();
    assert_eq!(
        status["runStates"]["notScheduled"], 1,
        "absent sealed field preserves live bookkeeping"
    );
}

#[test]
fn sweep_aggregate_historical_ambiguity_preserves_live_and_bundle_without_terminal_output() {
    for mode in [
        "metrics",
        "nonmetric",
        "missing",
        "added",
        "duplicate",
        "counts",
        "spec",
        "phase",
    ] {
        let (binding, mut resource, bundle) = historical_snapshot();
        match mode {
            "metrics" => {
                resource["status"]["runs"][0]["metrics"] =
                    json!({"request_throughput":{"avg":30.0}})
            }
            "nonmetric" => resource["status"]["runs"][0]["values"] = json!("changed"),
            "missing" => {
                resource["status"]["runs"].as_array_mut().unwrap().pop();
            }
            "added" => {
                let mut row = resource["status"]["runs"][0].clone();
                row["childName"] = json!("extra");
                resource["status"]["runs"].as_array_mut().unwrap().push(row);
            }
            "duplicate" => {
                let row = resource["status"]["runs"][0].clone();
                resource["status"]["runs"].as_array_mut().unwrap().push(row);
            }
            "counts" => resource["status"]["completedRuns"] = json!(0),
            "spec" => resource["spec"]["cancel"] = json!(true),
            "phase" => resource["status"]["phase"] = json!("Failed"),
            _ => panic!("unexpected test case"),
        }
        let before = resource.clone();
        let sealed = bundle.clone();
        let error =
            recovered_status(&resource, &binding, bundle.clone(), |_| Ok(None)).unwrap_err();
        assert!(error.is::<AggregateRecoveryConflict>(), "{mode}: {error:#}");
        assert!(error.to_string().contains("requires inspection"));
        assert_eq!(resource, before);
        assert_eq!(bundle, sealed);
    }
}

#[test]
fn sweep_aggregate_recovery_keeps_existing_row_budget_and_truncation_signal() {
    let (binding, mut resource, mut bundle) = historical_snapshot();
    resource["status"]["runs"][0]["metrics"] = json!({});
    bundle["parent"]["runs"][0]["metrics"] = json!({"request_throughput":{"avg":20.0,"oversized":"x".repeat(sweep_rollup::STATUS_RUNS_MAX_BYTES)}});
    let status = recovered_status(&resource, &binding, bundle, |_| Ok(None)).unwrap();
    assert_eq!(status["runs"][0]["metrics"], json!({}));
    assert_eq!(status["runsTruncated"], true);
}

#[test]
fn sweep_aggregate_recovery_rejects_wrong_manifest_or_children_epoch() {
    for field in [
        "sweep_uid",
        "sweep_epoch",
        "sweep",
        "sweep_namespace",
        "children_epoch",
    ] {
        let (binding, _, bundle) = historical_snapshot();
        let mut manifest = json!({"sweep_uid":binding.uid,"sweep_epoch":binding.epoch,"sweep":binding.name,"sweep_namespace":binding.namespace});
        let mut children = bundle["children"].clone();
        if field == "children_epoch" {
            children["sweep_run_epoch"] = json!("other");
        } else {
            manifest[field] = json!("other");
        }
        let files = BTreeMap::from([
            (
                relative(&binding).join("aggregate.json"),
                serde_json::to_vec(&bundle["parent"]).unwrap(),
            ),
            (
                relative(&binding).join("children.json"),
                serde_json::to_vec(&children).unwrap(),
            ),
            (
                relative(&binding).join("sweep_aggregate/manifest.json"),
                serde_json::to_vec(&manifest).unwrap(),
            ),
        ]);
        let root = tempfile::tempdir().unwrap();
        crate::sweep::publish::publish_kube_sweep_bundle(root.path(), &files).unwrap();
        assert!(
            load_bundle(root.path(), &binding)
                .unwrap_err()
                .is::<AggregateRecoveryConflict>(),
            "{field}"
        );
    }
}

aggregate_case!(
    sweep_aggregate_pending_merge_fallback_conflict_is_not_failed,
    "pending_race"
);
aggregate_case!(
    sweep_aggregate_withheld_cancellation_has_disjoint_completion_and_recovery_counts,
    "withheld_cancelled"
);
aggregate_case!(
    sweep_aggregate_withheld_child_completing_before_cancel_counts_normally,
    "withheld_completed"
);
aggregate_case!(
    sweep_aggregate_withheld_child_waits_for_terminal_acknowledgement,
    "withheld_pending"
);
aggregate_case!(
    sweep_aggregate_same_parent_replacement_cannot_lend_recovery_metrics,
    "same_parent_replacement"
);
aggregate_case!(
    sweep_aggregate_missing_archived_uid_cannot_prove_fresh_metrics,
    "missing_sealed_uid"
);
aggregate_case!(
    sweep_aggregate_cancelled_withholding_counter_requires_current_acknowledgement,
    "withheld_cancelled_counter_recovery"
);
aggregate_case!(
    sweep_aggregate_cancellation_acknowledgement_timestamp_preserves_retained_rows,
    "cancel_ack"
);
