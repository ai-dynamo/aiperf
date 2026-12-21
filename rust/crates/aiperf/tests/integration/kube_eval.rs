// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Installed executable witnesses against bounded loopback Kubernetes/results APIs.

use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};

use crate::kube::deployment::contracts::allocation::{AllocationSlot, SLOT_SCHEMA};
use crate::kube::deployment::contracts::deployment::AIPerfEval;
use crate::kube::deployment::contracts::receipt::*;
use aiperf_eval::model::report::generation::*;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Fixture {
    resource: Value,
    slot: AllocationSlot,
    maps: BTreeMap<String, Value>,
    public: BTreeMap<String, Vec<u8>>,
    observations: VecDeque<Value>,
    conflict: bool,
}

impl Fixture {
    fn new(origin: &str) -> Self {
        let mut resource: Value = serde_json::from_slice(include_bytes!(
            "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
        ))
        .unwrap();
        let slot: AllocationSlot = serde_json::from_value(json!({
            "schema": SLOT_SCHEMA, "name": "fixture-slot",
            "controlNamespace": {"name":"fixture-control", "uid":"fixture-control-uid"},
            "workloadNamespace": {"name":"fixture-workload", "uid":"fixture-workload-uid"},
            "pvc": resource["spec"]["storage"]["pvc"],
            "controllerServiceAccount":"fixture-controller",
            "leaseName":"fixture-lease", "progressName":"fixture-progress",
            "controllerImage": resource["spec"]["runtime"]["helper"]["image"],
            "helper": resource["spec"]["runtime"]["helper"],
            "dindImage": resource["spec"]["runtime"]["dindImage"],
            "taskCapacity": resource["spec"]["execution"]["taskCapacity"],
            "credentials":resource["spec"]["credentials"],
            "results":{"url":origin,"audience":"fixture-results"}
        }))
        .unwrap();
        assert!(slot.dind_image.is_some());
        assert_eq!(
            serde_json::to_value(&slot.dind_image).unwrap(),
            resource["spec"]["runtime"]["dindImage"]
        );
        resource["spec"]["runtime"]["slot"]["sha256"] = slot.digest().unwrap().into();
        resource["metadata"]["uid"] = "eval-original-uid".into();
        resource["metadata"]["resourceVersion"] = "17".into();
        resource["metadata"]["generation"] = 7.into();
        resource["status"] = json!({"phase":"Running", "writerEpoch":1, "resultsSealed":false,"resourcesReleased":false});
        Self {
            resource,
            slot,
            maps: BTreeMap::new(),
            public: BTreeMap::new(),
            observations: VecDeque::new(),
            conflict: false,
        }
    }

    fn released_without_result(&mut self, requested_cancel: bool, phase: &str) {
        self.resource["spec"]["cancel"] = requested_cancel.into();
        let resource = AIPerfEval::decode(&serde_json::to_vec(&self.resource).unwrap()).unwrap();
        let writer = WriterIdentity {
            epoch: 1,
            pod_uid: "writer-original-uid".into(),
        };
        let receipt = ReleaseReceipt {
            schema: RELEASE_RECEIPT_SCHEMA.into(),
            binding: ReceiptBinding {
                eval_uid: "eval-original-uid".into(),
                spec_sha256: resource.spec.semantic_digest().unwrap(),
                slot_sha256: self.slot.digest().unwrap(),
                sealing_writer: writer.clone(),
                publishing_writer: writer,
            },
            custody_sha256: "1".repeat(64),
            release_manifest_sha256: "2".repeat(64),
            released_resources: 0,
            pending_creates: 0,
            unresolved_resources: 0,
        };
        receipt.validate().unwrap();
        self.maps.insert(
            "release".into(),
            config_map("release", "release-original-uid", &receipt),
        );
        self.resource["status"] = json!({
            "phase":phase, "writerEpoch":1, "resultsSealed":false, "resourcesReleased":true,
            "releaseReceipt":{"name":"release","namespace":"fixture-control","uid":"release-original-uid"},
        });
    }

    fn sealed(&mut self, released: bool) {
        self.seal(released, ResultDisposition::Cancelled);
    }

    fn seal(&mut self, released: bool, disposition: ResultDisposition) {
        let completed = disposition == ResultDisposition::Completed;
        let accepted = if completed { 3 } else { 1 };
        let journals = vec![JournalPrefix {
            generation: 0,
            content: PublicBlob {
                bytes: 100,
                sha256: "a".repeat(64),
            },
        }];
        let members = [
            (
                PublicMember::ReportJson,
                format!("{{\"accepted\":{accepted}}}").into_bytes(),
            ),
            (
                PublicMember::ReportMarkdown,
                format!("# Accepted: {accepted}\n").into_bytes(),
            ),
        ];
        let generation = ReportGeneration {
            schema: GENERATION_SCHEMA.into(),
            generation: 41,
            projection: ProjectionIdentity {
                projector: PROJECTOR.into(),
                rendering_version: "1.0.0".into(),
                auxiliary_sha256: "b".repeat(64),
                plan_sha256: "c".repeat(64),
                journal_prefixes: journals.clone(),
                members: members
                    .iter()
                    .map(|(member, bytes)| {
                        (
                            *member,
                            PublicBlob {
                                bytes: bytes.len() as u64,
                                sha256: hash(bytes),
                            },
                        )
                    })
                    .collect(),
            },
        };
        generation.validate().unwrap();
        let manifest = serde_json::to_vec(&generation).unwrap();
        let resource = AIPerfEval::decode(&serde_json::to_vec(&self.resource).unwrap()).unwrap();
        let binding = ReceiptBinding {
            eval_uid: "eval-original-uid".into(),
            spec_sha256: resource.spec.semantic_digest().unwrap(),
            slot_sha256: self.slot.digest().unwrap(),
            sealing_writer: WriterIdentity {
                epoch: 1,
                pod_uid: "writer-original-uid".into(),
            },
            publishing_writer: WriterIdentity {
                epoch: 1,
                pod_uid: "writer-original-uid".into(),
            },
        };
        let receipt = ResultReceipt {
            schema: RESULT_RECEIPT_SCHEMA.into(),
            binding: binding.clone(),
            seal_sha256: "d".repeat(64),
            report: ReportPointer {
                schema: POINTER_SCHEMA.into(),
                generation: 41,
                manifest_sha256: hash(&manifest),
            },
            journal_prefixes: journals,
            custody_sha256: "e".repeat(64),
            coverage: EvalCoverage {
                requested: 3,
                inflight: 0,
                terminal: accepted,
                scored: accepted,
                excluded: 0,
                no_terminal: 3 - accepted,
            },
            disposition,
            cleanup_unresolved: if completed { 0 } else { 2 },
            cleanup_manifest_sha256: "f".repeat(64),
        };
        receipt.validate().unwrap();
        self.maps.insert(
            "result".into(),
            config_map("result", "result-original-uid", &receipt),
        );
        self.resource["status"] = json!({"phase":if completed {"Completed"} else {"Cancelled"},
            "writerEpoch":binding.publishing_writer.epoch,"resultsSealed":true,"resourcesReleased":released,
            "resultReceipt":{"name":"result","namespace":"fixture-control","uid":"result-original-uid"},"publicResults":"pending"});
        if released {
            let release = ReleaseReceipt {
                schema: RELEASE_RECEIPT_SCHEMA.into(),
                binding,
                custody_sha256: "1".repeat(64),
                release_manifest_sha256: "2".repeat(64),
                released_resources: 2,
                pending_creates: 0,
                unresolved_resources: 0,
            };
            self.maps.insert(
                "release".into(),
                config_map("release", "release-original-uid", &release),
            );
            self.resource["status"]["releaseReceipt"] = json!({"name":"release","namespace":"fixture-control","uid":"release-original-uid"});
        }
        let base = "/api/v1/evals/fixture-submission/fixture-eval/eval-original-uid/generations/41";
        self.public.insert(
            format!("{base}/manifest/{}", receipt.report.manifest_sha256),
            manifest,
        );
        for (member, bytes) in members {
            self.public
                .insert(format!("{base}/members/{}", member.filename()), bytes);
        }
    }
}

fn config_map(name: &str, uid: &str, body: &impl serde::Serialize) -> Value {
    json!({"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":name,"namespace":"fixture-control","uid":uid,"resourceVersion":"9"},
        "immutable":true,"data":{"receipt.json":serde_json::to_string(body).unwrap()}})
}

type Calls = Arc<Mutex<Vec<(String, Value)>>>;
struct Server {
    address: std::net::SocketAddr,
    fixture: Arc<Mutex<Fixture>>,
    calls: Calls,
    thread: Option<std::thread::JoinHandle<()>>,
    directory: tempfile::TempDir,
}

impl Server {
    fn new(configure: impl FnOnce(&mut Fixture)) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut fixture = Fixture::new(&format!("http://{address}"));
        configure(&mut fixture);
        let fixture = Arc::new(Mutex::new(fixture));
        let thread_fixture = Arc::clone(&fixture);
        let calls: Calls = Arc::new(Mutex::new(Vec::new()));
        let thread_calls = Arc::clone(&calls);
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                    .unwrap();
                let mut bytes = Vec::new();
                let end = loop {
                    let mut block = [0; 4096];
                    let count = stream.read(&mut block).unwrap();
                    if count == 0 {
                        break 0;
                    }
                    bytes.extend_from_slice(&block[..count]);
                    if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                if end == 0 {
                    continue;
                }
                let headers = String::from_utf8_lossy(&bytes[..end]).to_string();
                if headers.starts_with("STOP") {
                    break;
                }
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                while bytes.len() < end + length {
                    let mut block = [0; 4096];
                    let count = stream.read(&mut block).unwrap();
                    assert_ne!(count, 0);
                    bytes.extend_from_slice(&block[..count]);
                }
                let first = headers.lines().next().unwrap().to_owned();
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap();
                let path = parts.next().unwrap().split('?').next().unwrap();
                let body = if length == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes[end..end + length]).unwrap()
                };
                thread_calls
                    .lock()
                    .unwrap()
                    .push((first.clone(), body.clone()));
                let mut fixture = thread_fixture.lock().unwrap();
                let (status, body) = respond(&mut fixture, method, path, body);
                write!(stream,"HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",body.len()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("config"),format!("apiVersion: v1\nkind: Config\nclusters:\n- name: selected\n  cluster:\n    server: http://{address}\ncontexts:\n- name: selected\n  context:\n    cluster: selected\n    user: selected\n    namespace: wrong-default\n- name: ambient\n  context:\n    cluster: absent\n    user: absent\ncurrent-context: ambient\nusers:\n- name: selected\n  user: {{}}\n")).unwrap();
        Self {
            address,
            fixture,
            calls,
            thread: Some(thread),
            directory,
        }
    }

    fn run(&self, verb: &str, args: &[&str]) -> Output {
        self.command(verb, args).output().unwrap()
    }

    fn command(&self, verb: &str, args: &[&str]) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args([
                "kube",
                "eval",
                verb,
                "--kube-context",
                "selected",
                "--namespace",
                "fixture-submission",
                "--kubeconfig",
            ])
            .arg(self.directory.path().join("config"))
            .args(args)
            .env("PATH", self.directory.path().join("empty-path"))
            .env("HOME", self.directory.path())
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env(
                "KUBECONFIG",
                self.directory.path().join("unreadable-ambient-config"),
            )
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT")
            .stdin(Stdio::null());
        command
    }
}

#[test]
fn loopback_bypasses_ambient_proxy_but_preserves_selected_authored_proxy() {
    for explicit in [false, true] {
        let server = Server::new(|_| {});
        let proxy = Server::new(|fixture| {
            // The proxy must not impersonate the selected cluster's object.
            fixture.resource["metadata"]["uid"] = "proxy-object-uid".into();
        });
        let proxy_url = format!("http://{}", proxy.address);
        if explicit {
            let path = server.directory.path().join("config");
            let config = std::fs::read_to_string(&path).unwrap();
            std::fs::write(
                path,
                config.replace(
                    &format!("server: http://{}", server.address),
                    &format!(
                        "server: http://{}\n    proxy-url: {proxy_url}",
                        server.address
                    ),
                ),
            )
            .unwrap();
        }
        let output = server
            .command("status", &["fixture-eval", "--uid", "eval-original-uid"])
            .env("HTTPS_PROXY", &proxy_url)
            .env("https_proxy", &proxy_url)
            .env("HTTP_PROXY", &proxy_url)
            .env("http_proxy", &proxy_url)
            .env("NO_PROXY", "")
            .env("no_proxy", "")
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            !explicit,
            "explicit={explicit}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(proxy.calls.lock().unwrap().is_empty(), !explicit);
        assert_eq!(server.calls.lock().unwrap().is_empty(), explicit);
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream.write_all(b"STOP / HTTP/1.1\r\n\r\n").unwrap();
        self.thread.take().unwrap().join().unwrap();
    }
}

fn respond(
    fixture: &mut Fixture,
    method: &str,
    path: &str,
    body: Value,
) -> (&'static str, Vec<u8>) {
    let proxy_path = path
        .split_once("/proxy/")
        .map(|(_, path)| format!("/{path}"));
    if let Some(bytes) = fixture.public.get(proxy_path.as_deref().unwrap_or(path)) {
        return ("200 OK", bytes.clone());
    }
    let value = if path.ends_with("/aiperfevals") && method == "POST" {
        fixture.resource = body;
        fixture.resource["metadata"]["uid"] = "eval-original-uid".into();
        fixture.resource["metadata"]["resourceVersion"] = "18".into();
        fixture.resource["metadata"]["generation"] = 1.into();
        fixture.resource.clone()
    } else if path.ends_with("/aiperfevals/fixture-eval") {
        if method == "PATCH" {
            if fixture.conflict {
                return (
                    "409 Conflict",
                    json!({"kind":"Status","apiVersion":"v1","code":409,"message":"conflict"})
                        .to_string()
                        .into_bytes(),
                );
            }
            assert_eq!(body["metadata"]["uid"], "eval-original-uid");
            assert_eq!(body["metadata"]["resourceVersion"], "17");
            fixture.resource["spec"] = body["spec"].clone();
            fixture.resource["metadata"]["resourceVersion"] = "18".into();
        } else if method == "GET"
            && let Some(observation) = fixture.observations.pop_front()
        {
            fixture.resource = observation;
        }
        fixture.resource.clone()
    } else if path.ends_with("/configmaps/fixture-slot") {
        json!({"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"fixture-slot","namespace":"fixture-control","uid":"fixture-slot-uid"},"immutable":true,"data":{"slot.json":serde_json::to_string(&fixture.slot).unwrap()}})
    } else if path.ends_with("/namespaces/fixture-control") {
        json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fixture-control","uid":"fixture-control-uid"}})
    } else if path.ends_with("/namespaces/fixture-workload") {
        json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fixture-workload","uid":"fixture-workload-uid"}})
    } else if path.ends_with("/persistentvolumeclaims/fixture-state") {
        json!({"apiVersion":"v1","kind":"PersistentVolumeClaim","metadata":{"name":"fixture-state","uid":"fixture-pvc-uid"},"status":{"phase":"Bound"}})
    } else if let Some(value) = path
        .rsplit('/')
        .next()
        .and_then(|name| fixture.maps.get(name))
    {
        value.clone()
    } else {
        return (
            "404 Not Found",
            json!({"kind":"Status","apiVersion":"v1","code":404})
                .to_string()
                .into_bytes(),
        );
    };
    ("200 OK", serde_json::to_vec(&value).unwrap())
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn public_eval_help_and_missing_explicit_coordinates_are_native() {
    let directory = tempfile::tempdir().unwrap();
    for leaf in ["submit", "status", "observe", "cancel", "results"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["kube", "eval", leaf, "--help"])
        .env("PATH", directory.path())
        .output()
        .unwrap();
        assert!(
            output.status.success(),
            "{leaf}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("--kube-context"));
    }
    let server = Server::new(|_| {});
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "eval", "cancel", "fixture-eval"])
    .env("PATH", directory.path())
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(server.calls.lock().unwrap().is_empty());
}

#[test]
fn submit_is_create_only_and_dry_run_is_offline() {
    let server = Server::new(|_| {});
    let mut resource = server.fixture.lock().unwrap().resource.clone();
    resource.as_object_mut().unwrap().remove("status");
    for key in ["uid", "resourceVersion", "generation"] {
        resource["metadata"].as_object_mut().unwrap().remove(key);
    }
    let file = server.directory.path().join("eval.json");
    std::fs::write(&file, serde_json::to_vec(&resource).unwrap()).unwrap();
    let output = success(server.run("submit", &["--file", file.to_str().unwrap(), "--dry-run"]));
    assert_eq!(output, resource);
    assert!(server.calls.lock().unwrap().is_empty());
    assert_eq!(
        success(server.run("submit", &["--file", file.to_str().unwrap()]))["uid"],
        "eval-original-uid"
    );
    let calls = server.calls.lock().unwrap();
    let creates = calls
        .iter()
        .filter(|(request, _)| request.starts_with("POST"))
        .collect::<Vec<_>>();
    assert_eq!(creates.len(), 1);
    assert_eq!(creates[0].1, resource);
    assert!(
        calls
            .iter()
            .all(|(request, _)| !request.starts_with("PATCH") && !request.starts_with("DELETE"))
    );
}

#[test]
fn single_controller_submission_observation_download_and_release_journey() {
    let server = Server::new(|_| {});
    let mut resource = server.fixture.lock().unwrap().resource.clone();
    resource.as_object_mut().unwrap().remove("status");
    for key in ["uid", "resourceVersion", "generation"] {
        resource["metadata"].as_object_mut().unwrap().remove(key);
    }
    let file = server.directory.path().join("eval.json");
    std::fs::write(&file, serde_json::to_vec(&resource).unwrap()).unwrap();
    let submitted = success(server.run("submit", &["--file", file.to_str().unwrap()]));
    assert_eq!(submitted["submitted"], true);
    let uid = submitted["uid"].as_str().unwrap();
    let pending = success(server.run("status", &["fixture-eval", "--uid", uid]));
    assert_eq!(pending["phase"], "Pending");
    assert_eq!(pending["resultsSealed"], false);
    assert_eq!(pending["resourcesReleased"], false);
    {
        // Script operator observations, not an engine or live-cluster execution.
        let mut fixture = server.fixture.lock().unwrap();
        fixture.resource["status"] = json!({"phase":"Running","writerEpoch":1,
            "resultsSealed":false,"resourcesReleased":false});
        let running = fixture.resource.clone();
        fixture.seal(false, ResultDisposition::Completed);
        fixture.resource["metadata"]["resourceVersion"] = "19".into();
        let sealed = fixture.resource.clone();
        fixture.observations = VecDeque::from([running, sealed]);
    }
    let output = server.run("observe", &["fixture-eval", "--uid", uid, "--timeout", "5"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observations: Vec<Value> = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0]["phase"], "Running");
    assert_eq!(observations[0]["resultsSealed"], false);
    assert_eq!(observations[1]["phase"], "Completed");
    assert_eq!(observations[1]["resultsSealed"], true);
    assert_eq!(observations[1]["resourcesReleased"], false);
    assert_eq!(observations[1]["coverage"]["terminal"], 3);
    for observation in &observations {
        assert_eq!(observation["uid"], submitted["uid"]);
        assert_eq!(observation["specSha256"], submitted["specSha256"]);
    }
    let output = server.directory.path().join("journey-download");
    let downloaded = success(server.run(
        "results",
        &[
            "fixture-eval",
            "--uid",
            uid,
            "--output",
            output.to_str().unwrap(),
        ],
    ));
    assert_eq!(downloaded["verified"], true);
    assert_eq!(downloaded["uid"], submitted["uid"]);
    assert_eq!(
        std::fs::read(output.join("report.json")).unwrap(),
        b"{\"accepted\":3}"
    );
    assert_eq!(
        std::fs::read(output.join("report.md")).unwrap(),
        b"# Accepted: 3\n"
    );
    let receipt: ResultReceipt =
        serde_json::from_slice(&std::fs::read(output.join("result-receipt.json")).unwrap())
            .unwrap();
    receipt.validate().unwrap();
    assert_eq!(
        receipt.binding.sealing_writer,
        receipt.binding.publishing_writer
    );
    assert_eq!(receipt.binding.publishing_writer.epoch, 1);
    assert_eq!(receipt.disposition, ResultDisposition::Completed);
    assert_eq!(
        receipt.report.manifest_sha256,
        downloaded["manifestSha256"].as_str().unwrap()
    );
    {
        let mut fixture = server.fixture.lock().unwrap();
        fixture.seal(true, ResultDisposition::Completed);
        fixture.resource["metadata"]["resourceVersion"] = "20".into();
    }
    let released = success(server.run("status", &["fixture-eval", "--uid", uid]));
    assert_eq!(released["resourcesReleased"], true);
    assert_eq!(released["resultReceipt"], observations[1]["resultReceipt"]);
    assert_eq!(
        released["releaseReceipt"]["binding"],
        released["resultReceipt"]["binding"]
    );
    let calls = server.calls.lock().unwrap();
    for ((request, _), expected) in calls.iter().zip([
        "GET /api/v1/namespaces/fixture-control/configmaps/fixture-slot",
        "GET /api/v1/namespaces/fixture-control",
        "GET /api/v1/namespaces/fixture-workload",
        "GET /api/v1/namespaces/fixture-control/persistentvolumeclaims/fixture-state",
        "POST /apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals",
    ]) {
        assert!(request.starts_with(expected), "{request}");
    }
    assert_eq!(
        calls
            .iter()
            .filter(|(request, _)| request.starts_with("POST"))
            .count(),
        1
    );
    assert!(
        calls
            .iter()
            .all(|(request, _)| request.starts_with("GET") || request.starts_with("POST"))
    );
    assert!(
        !calls
            .iter()
            .any(|(request, _)| request.contains("/pods") || request.contains("current"))
    );
}

#[test]
fn observation_timeout_does_not_cancel_or_infer_seal_or_release() {
    let server = Server::new(|_| {});
    let original = server.fixture.lock().unwrap().resource.clone();
    let output = server.run("observe", &["fixture-eval", "--timeout", "1"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("eval observation deadline expired"));
    let observations: Vec<Value> = serde_json::Deserializer::from_slice(&output.stdout)
        .into_iter::<Value>()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(!observations.is_empty());
    for observation in observations {
        assert_eq!(observation["phase"], "Running");
        assert_eq!(observation["cancelRequested"], false);
        assert_eq!(observation["resultsSealed"], false);
        assert_eq!(observation["resourcesReleased"], false);
    }
    assert_eq!(server.fixture.lock().unwrap().resource, original);
    assert!(
        server
            .calls
            .lock()
            .unwrap()
            .iter()
            .all(|(request, _)| request.starts_with("GET"))
    );
}

#[test]
fn cancel_is_sticky_uid_version_cas_and_never_resource_deletion() {
    let server = Server::new(|_| {});
    let output = success(server.run("cancel", &["fixture-eval", "--uid", "eval-original-uid"]));
    assert_eq!(output["cancelRequested"], true);
    let calls = server.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls[1].0.starts_with("PATCH"));
    assert_eq!(
        calls[1].1["metadata"],
        json!({"uid":"eval-original-uid","resourceVersion":"17"})
    );
    assert_eq!(calls[1].1["spec"]["cancel"], true);
    drop(calls);
    success(server.run("cancel", &["fixture-eval"]));
    assert_eq!(
        server
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(request, _)| request.starts_with("PATCH"))
            .count(),
        1
    );
}

#[test]
fn cancel_conflict_is_not_blindly_retried_and_uid_replacement_refuses() {
    let server = Server::new(|fixture| fixture.conflict = true);
    assert!(!server.run("cancel", &["fixture-eval"]).status.success());
    assert_eq!(server.calls.lock().unwrap().len(), 2);
    server.calls.lock().unwrap().clear();
    assert!(
        !server
            .run("cancel", &["fixture-eval", "--uid", "replaced-uid"])
            .status
            .success()
    );
    assert_eq!(server.calls.lock().unwrap().len(), 1);
}

#[test]
fn detached_recovery_is_not_exposed_and_foreground_resume_is_preserved() {
    let server = Server::new(|_| {});
    for verb in ["resume", "recover"] {
        let output = server.run(verb, &["fixture-eval"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"));
    }
    assert!(server.calls.lock().unwrap().is_empty());
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    for args in [&["kube", "--help"][..], &["kube", "eval", "--help"][..]] {
        let output = Command::new(binary).args(args).output().unwrap();
        assert!(output.status.success());
        assert!(!String::from_utf8_lossy(&output.stdout).contains("resume"));
    }
    let output = Command::new(binary)
        .args(["eval", "resume", "--help"])
        .env("PATH", server.directory.path().join("empty-path"))
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("aiperf eval resume"));
}

#[test]
fn result_seal_and_release_are_independent_and_receipts_survive_controller_exit() {
    let server = Server::new(|fixture| fixture.sealed(false));
    let output = success(server.run("status", &["fixture-eval"]));
    assert_eq!(output["resultsSealed"], true);
    assert_eq!(output["resourcesReleased"], false);
    assert_eq!(output["coverage"]["noTerminal"], 2);
    assert_eq!(output["cleanupUnresolvedAtSeal"], 2);
    assert!(
        server
            .calls
            .lock()
            .unwrap()
            .iter()
            .all(|(request, _)| !request.contains("/pods"))
    );
    let released = Server::new(|fixture| fixture.sealed(true));
    assert_eq!(
        success(released.run("status", &["fixture-eval"]))["resourcesReleased"],
        true
    );
}

#[test]
fn native_release_only_status_and_observe_preserve_absent_result_and_outcome() {
    for (cancel, phase) in [(false, "Initializing"), (true, "Draining")] {
        let server = Server::new(|fixture| fixture.released_without_result(cancel, phase));
        for (command, args) in [
            ("status", vec!["fixture-eval"]),
            ("observe", vec!["fixture-eval", "--timeout", "1"]),
        ] {
            let output = success(server.run(command, &args));
            assert_eq!(output["phase"], phase);
            assert_eq!(output["cancelRequested"], cancel);
            assert_eq!(output["resultsSealed"], false);
            assert_eq!(output["operatorResultsSealed"], false);
            assert_eq!(output["resourcesReleased"], true);
            assert_eq!(output["operatorResourcesReleased"], true);
            assert_eq!(
                output["releaseReceipt"]["binding"]["publishingWriter"]["epoch"],
                1
            );
            for absent in [
                "resultReceipt",
                "report",
                "coverage",
                "cleanupUnresolvedAtSeal",
                "noExecutionReceipt",
                "publicResults",
            ] {
                assert!(output[absent].is_null(), "fabricated {absent}: {output}");
            }
        }
        let output_dir = server.directory.path().join("not-a-result");
        let failed = server.run(
            "results",
            &["fixture-eval", "--output", output_dir.to_str().unwrap()],
        );
        assert!(!failed.status.success());
        assert!(!output_dir.exists());
        let calls = server.calls.lock().unwrap();
        assert_eq!(
            calls.len(),
            5,
            "observe must finish without polling or result downloads"
        );
        assert!(calls.iter().all(|(request, _)| request.starts_with("GET ")));
        assert!(!calls.iter().any(|(request, _)| request.contains("/pods")
            || request.contains("/generations/")
            || request.contains("/configmaps/result")));
        let fixture = server.fixture.lock().unwrap();
        assert_eq!(fixture.maps.len(), 1);
        assert!(fixture.public.is_empty());
        assert!(
            fixture
                .resource
                .pointer("/status/noExecutionReceipt")
                .is_none()
        );
        assert!(fixture.resource.pointer("/status/resultReceipt").is_none());
    }
}

#[test]
fn native_release_only_observation_requires_acknowledgement_and_exact_immutable_object() {
    for fault in ["unacknowledged", "mutable", "replacement"] {
        let server = Server::new(|fixture| {
            fixture.released_without_result(true, "Draining");
            match fault {
                "unacknowledged" => fixture.resource["status"]["resourcesReleased"] = false.into(),
                "mutable" => fixture.maps.get_mut("release").unwrap()["immutable"] = false.into(),
                "replacement" => {
                    fixture.maps.get_mut("release").unwrap()["metadata"]["uid"] =
                        "replacement-uid".into()
                }
                _ => unreachable!(),
            }
        });
        assert!(
            !server.run("status", &["fixture-eval"]).status.success(),
            "{fault}"
        );
        assert!(
            !server
                .run("observe", &["fixture-eval", "--timeout", "1"])
                .status
                .success(),
            "{fault}"
        );
    }
}

#[test]
fn observe_emits_truthful_terminal_receipt_without_waiting_for_cleanup() {
    let server = Server::new(|fixture| fixture.sealed(false));
    let output = success(server.run("observe", &["fixture-eval", "--timeout", "1"]));
    assert_eq!(output["resultsSealed"], true);
    assert_eq!(output["resourcesReleased"], false);
    assert_eq!(server.calls.lock().unwrap().len(), 2);
}

#[test]
fn observe_stops_for_intervention_without_inventing_release() {
    for admission_blocked in [true, false] {
        let server = Server::new(|fixture| {
            fixture.resource["spec"]["cancel"] = json!(!admission_blocked);
            fixture.resource["status"] = if admission_blocked {
                json!({"phase": "AdmissionBlocked"})
            } else {
                json!({"phase": "Draining", "conditions": [{
                    "type": "CleanupUncertain", "status": "True",
                    "reason": "WriterTerminatedUnsealed",
                    "observedGeneration": fixture.resource["metadata"]["generation"],
                }]})
            };
        });
        let output = success(server.run("observe", &["fixture-eval", "--timeout", "1"]));
        assert_eq!(output["interventionRequired"], true);
        assert_eq!(output["resultsSealed"], false);
        assert_eq!(output["resourcesReleased"], false);
        assert!(output["report"].is_null());
        assert!(output["coverage"].is_null());
        assert_eq!(server.calls.lock().unwrap().len(), 1);
    }
}

#[test]
fn observe_ignores_stale_false_unknown_or_missing_intervention_conditions() {
    for condition in [
        json!({"type":"CleanupUncertain","status":"False","observedGeneration":1}),
        json!({"type":"CleanupUncertain","status":"Unknown","observedGeneration":1}),
        json!({"type":"CleanupUncertain","status":true,"observedGeneration":1}),
        json!({"type":"CleanupUncertain","status":"True","observedGeneration":0}),
        json!({"type":"CleanupUncertain","status":"True"}),
        json!({"type":"Unknown","status":"True","observedGeneration":1}),
    ] {
        let server = Server::new(|fixture| {
            fixture.resource["metadata"]["generation"] = json!(1);
            fixture.resource["spec"]["cancel"] = json!(true);
            fixture.resource["status"] = json!({"phase":"Draining", "conditions":[condition]});
        });
        let output = server.run("observe", &["fixture-eval", "--timeout", "1"]);
        assert!(!output.status.success());
        for line in String::from_utf8(output.stdout).unwrap().lines() {
            let snapshot: Value = serde_json::from_str(line).unwrap();
            assert_eq!(snapshot["interventionRequired"], false);
            assert_eq!(snapshot["resourcesReleased"], false);
        }
    }
}

#[test]
fn results_service_proxy_uses_the_explicit_service_and_port_and_rejects_an_orphaned_port() {
    let server = Server::new(|fixture| fixture.sealed(false));
    let output = server.directory.path().join("proxy-download");
    assert_eq!(
        success(server.run(
            "results",
            &[
                "fixture-eval",
                "--output",
                output.to_str().unwrap(),
                "--results-service",
                "reports",
                "--results-service-namespace",
                "reports-ns",
                "--results-service-port",
                "9090"
            ]
        ))["verified"],
        true
    );
    let calls = server.calls.lock().unwrap();
    assert_eq!(
        calls
            .iter()
            .filter(|(request, _)| request
                .contains("/namespaces/reports-ns/services/reports:9090/proxy/api/v1/evals/"))
            .count(),
        3
    );
    assert!(!calls.iter().any(|(request, _)| request.contains("current")));
    drop(calls);
    // The port alone is meaningless: the installed binary must refuse it rather than
    // silently ignoring the flag and reading through the slot origin. Assert the
    // decided usage-error code rather than a message substring — `--results-service-port`
    // itself contains `--results-service`, so a substring check cannot distinguish the
    // missing-service diagnostic from the flag merely being echoed back.
    let orphan = server.run(
        "results",
        &[
            "fixture-eval",
            "--output",
            server
                .directory
                .path()
                .join("orphan-port")
                .to_str()
                .unwrap(),
            "--results-service-port",
            "9090",
        ],
    );
    let stderr = String::from_utf8_lossy(&orphan.stderr);
    assert_eq!(orphan.status.code(), Some(2), "{stderr}");
}

#[test]
fn mutable_or_replaced_receipt_never_establishes_sealed_results() {
    for replacement in [false, true] {
        let server = Server::new(|fixture| {
            fixture.sealed(false);
            let map = fixture.maps.get_mut("result").unwrap();
            if replacement {
                map["metadata"]["uid"] = "replacement-uid".into();
            } else {
                map["immutable"] = false.into();
            }
        });
        assert!(!server.run("status", &["fixture-eval"]).status.success());
    }
}

#[test]
fn prestart_no_execution_receipt_releases_without_fabricated_report_or_slot_read() {
    let server = Server::new(|fixture| {
        let resource = AIPerfEval::decode(&serde_json::to_vec(&fixture.resource).unwrap()).unwrap();
        fixture.resource["status"] = json!({"phase":"Cancelled","resourcesReleased":true,"resultsSealed":false,
            "noExecutionReceipt":NoExecutionReceipt{schema:NO_EXECUTION_SCHEMA.into(),eval_uid:"eval-original-uid".into(),
                spec_sha256:Some(resource.spec.semantic_digest().unwrap()),submitted_spec_sha256:None,input_manifest_sha256:resource.spec.input.input_manifest_sha256,
                writer_epoch:0,cause:AdmissionCause::Cancelled,cleanup_manifest_sha256:"a".repeat(64),no_execution:true,unresolved_resources:0}});
    });
    let output = success(server.run("status", &["fixture-eval"]));
    assert_eq!(output["resultsSealed"], false);
    assert_eq!(output["resourcesReleased"], true);
    assert!(output["report"].is_null());
    assert_eq!(server.calls.lock().unwrap().len(), 1);
}

#[test]
fn submitted_identity_no_execution_is_observable_without_admitting_the_slot() {
    for (command, slot_free) in [
        ("status", false),
        ("observe", false),
        ("status", true),
        ("observe", true),
    ] {
        let server = Server::new(|fixture| {
            if !slot_free {
                fixture.resource["spec"]["storage"]["pvc"]["uid"] = "unadmitted-pvc-uid".into();
            }
            fixture.resource["spec"]["cancel"] = true.into();
            let resource =
                AIPerfEval::decode(&serde_json::to_vec(&fixture.resource).unwrap()).unwrap();
            assert_eq!(
                resource.spec.validate_slot(&fixture.slot).is_ok(),
                slot_free
            );
            let request = json!({
                "resource": {
                    "apiVersion": fixture.resource["apiVersion"],
                    "kind": fixture.resource["kind"],
                    "metadata": {
                        "name": fixture.resource["metadata"]["name"],
                        "namespace": fixture.resource["metadata"]["namespace"],
                        "uid": fixture.resource["metadata"]["uid"],
                        "generation": fixture.resource["metadata"]["generation"],
                        "creationTimestamp": "2026-10-20T00:00:00Z",
                    },
                    "spec": fixture.resource["spec"],
                },
                "slot": if slot_free { Value::Null } else { json!(&fixture.slot) },
                "writerEpoch": 0, "role": "controller", "admissionOnly": true,
            });
            let produced: Value = serde_json::from_slice(
                &crate::kube::deployment::validation::admission_digest_bytes(
                    &serde_json::to_vec(&request).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            let admission = &produced["admission"];
            assert_eq!(admission["semanticallyValid"], false);
            assert!(admission.get("specSha256").is_none());
            assert_eq!(
                admission["submittedSpecSha256"],
                crate::kube::deployment::contracts::contract_digest(&fixture.resource["spec"])
                    .unwrap()
            );
            let submitted = admission["submittedSpecSha256"]
                .as_str()
                .unwrap()
                .to_owned();
            fixture.resource["status"] = json!({
                "phase":"Cancelled", "resourcesReleased":true, "resultsSealed":false,
                "noExecutionReceipt": NoExecutionReceipt {
                    schema: NO_EXECUTION_SCHEMA.into(), eval_uid: "eval-original-uid".into(),
                    spec_sha256: None,
                    submitted_spec_sha256: Some(submitted),
                    input_manifest_sha256: resource.spec.input.input_manifest_sha256.clone(),
                    writer_epoch: 0, cause: AdmissionCause::Cancelled,
                    cleanup_manifest_sha256: "a".repeat(64), no_execution: true, unresolved_resources: 0,
                }
            });
        });
        let output = success(server.run(command, &["fixture-eval"]));
        assert_eq!(output["resourcesReleased"], true);
        assert_eq!(output["resultsSealed"], false);
        assert!(output["report"].is_null());
        assert!(output["coverage"].is_null());
        assert!(output["noExecutionReceipt"]["specSha256"].is_null());
        assert!(output["noExecutionReceipt"]["submittedSpecSha256"].is_string());
        assert_eq!(server.calls.lock().unwrap().len(), 1);
    }
}

#[test]
fn submitted_identity_no_execution_rejects_mismatches_and_missing_release() {
    for defect in ["digest", "uid", "input", "dual-identity", "release"] {
        let server = Server::new(|fixture| {
            let resource =
                AIPerfEval::decode(&serde_json::to_vec(&fixture.resource).unwrap()).unwrap();
            fixture.resource["status"] = json!({
                "phase":"Cancelled", "resourcesReleased":true,
                "noExecutionReceipt": NoExecutionReceipt {
                    schema: NO_EXECUTION_SCHEMA.into(), eval_uid: "eval-original-uid".into(),
                    spec_sha256: None,
                    submitted_spec_sha256: Some(crate::kube::deployment::contracts::contract_digest(&fixture.resource["spec"]).unwrap()),
                    input_manifest_sha256: resource.spec.input.input_manifest_sha256.clone(),
                    writer_epoch: 0, cause: AdmissionCause::Cancelled,
                    cleanup_manifest_sha256: "a".repeat(64), no_execution: true, unresolved_resources: 0,
                }
            });
            match defect {
                "digest" => {
                    fixture.resource["status"]["noExecutionReceipt"]["submittedSpecSha256"] =
                        "f".repeat(64).into()
                }
                "uid" => {
                    fixture.resource["status"]["noExecutionReceipt"]["evalUid"] = "other-uid".into()
                }
                "input" => {
                    fixture.resource["status"]["noExecutionReceipt"]["inputManifestSha256"] =
                        "f".repeat(64).into()
                }
                "dual-identity" => {
                    fixture.resource["status"]["noExecutionReceipt"]["specSha256"] =
                        resource.spec.semantic_digest().unwrap().into()
                }
                "release" => fixture.resource["status"]["resourcesReleased"] = false.into(),
                _ => unreachable!(),
            }
        });
        for command in ["status", "observe"] {
            assert!(
                !server.run(command, &["fixture-eval"]).status.success(),
                "{defect}"
            );
        }
    }
}

#[test]
fn results_verify_exact_receipt_manifest_and_every_member_without_current_pointer() {
    let server = Server::new(|fixture| fixture.sealed(false));
    let output = server.directory.path().join("download");
    let result = success(server.run(
        "results",
        &["fixture-eval", "--output", output.to_str().unwrap()],
    ));
    assert_eq!(result["verified"], true);
    assert_eq!(result["generation"], 41);
    assert_eq!(
        std::fs::read(output.join("report.json")).unwrap(),
        b"{\"accepted\":1}"
    );
    assert!(output.join("result-receipt.json").is_file());
    let calls = server.calls.lock().unwrap();
    assert!(!calls.iter().any(|(request, _)| request.contains("current")
        || request.contains("/persistentvolumeclaims/")
        || request.contains("/namespaces/fixture-workload?")
        || request.contains("/namespaces/fixture-control?")));
    assert!(
        calls
            .iter()
            .any(|(request, _)| request.contains("/generations/41/manifest/"))
    );
}

#[test]
fn input_publication_dry_run_captures_whole_lock_before_selection_without_registry_effects() {
    use aiperf_eval::execution::task::harbor::BoundHarborTask;
    use aiperf_eval::model::wire::import::{HarborDatasetLockV1, HarborDatasetSourceLimits};
    use aiperf_eval::source::import::{
        NativeSourceAcquirer, acquire_dataset_lock, resolve_metadata_lock,
    };
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source");
    std::fs::create_dir(&source).unwrap();
    for name in ["alpha", "beta"] {
        let task = source.join(name);
        std::fs::create_dir_all(task.join("environment")).unwrap();
        std::fs::create_dir(task.join("tests")).unwrap();
        std::fs::write(task.join("task.toml"), "schema_version = \"1.0\"\n").unwrap();
        std::fs::write(
            task.join("instruction.md"),
            "Synthetic CLI publication input.\n",
        )
        .unwrap();
        std::fs::write(task.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(task.join("tests/test.sh"), "exit 0\n").unwrap();
    }
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(&source)
            .args([
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    git(&["init", "--quiet"]);
    git(&["add", "alpha", "beta"]);
    git(&["commit", "--quiet", "-m", "synthetic publication fixture"]);
    let commit = String::from_utf8(git(&["rev-parse", "HEAD"]))
        .unwrap()
        .trim()
        .to_owned();
    let url = "https://example.invalid/fixture/source.git";
    let members = ["alpha", "beta"]
        .map(|name| json!({"name":name,"git_url":url,"git_commit_id":commit,"path":name}));
    let registry = serde_json::to_vec(
        &json!([{"name":"fixture", "version":"1.0", "description":"synthetic", "tasks":members}]),
    )
    .unwrap();
    let metadata = resolve_metadata_lock(
        &registry,
        "https://example.invalid/registry.git",
        &"c".repeat(40),
        "fixture",
        "1.0",
    )
    .unwrap();
    let repositories =
        std::collections::HashMap::from([(url.to_owned(), source.to_str().unwrap().to_owned())]);
    let (lock, imported) = acquire_dataset_lock(
        metadata,
        &repositories,
        &NativeSourceAcquirer,
        HarborDatasetSourceLimits {
            bytes: 1 << 20,
            entries: 1000,
        },
    )
    .unwrap();
    let selection = lock.select(&["alpha".into()], None).unwrap();
    let task = BoundHarborTask::bind(&imported[0], &lock, &selection, 0).unwrap();
    let image_config =
        json!({"os":"linux","architecture":"amd64","config":{"WorkingDir":"/testbed"}}).to_string();
    let config_digest = format!("sha256:{}", hash(image_config.as_bytes()));
    let image_manifest = json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
        "config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":image_config.len()},"layers":[]}).to_string();
    let images = json!({"schema":"aiperf.eval.prepared-registry-images/1","entries":[{
        "task":task.manifest.name,"source_digest":task.manifest.source_digest,"normalized_package_digest":task.manifest.normalized_package_digest,
        "image":{"schema":"aiperf.eval.registry-image/1","repository":"registry.example/fixture/task",
            "manifest_digest":format!("sha256:{}",hash(image_manifest.as_bytes())),"config_digest":config_digest,"platform":{"os":"linux","architecture":"amd64"}},
        "manifest_json":image_manifest,"config_json":image_config}]});
    let resource: Value = serde_json::from_slice(include_bytes!(
        "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    let config = json!({"schema":"aiperf.eval/2",
        "dataset":{"kind":"harbor","lock":"harbor-lock.json","repositories":{url:source},"max_source_bytes":1048576,"max_source_entries":1000,"tasks":["alpha"]},
        "endpoint_profiles":{"model":{"type":"chat","urls":["http://model.eval.svc:8000/v1"],"model":"m","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":8,"wall_time_seconds":600.0},"sampling":{"temperature":0.0,"max_output_tokens":64}},
        "sandbox":{"backend":"kubernetes","kubernetes":{"context":"fixture-cluster","namespace":"fixture-workload","helper":resource["spec"]["runtime"]["helper"],"prepared_images":"prepared-images.json"}},"run":{}});
    let config_path = directory.path().join("config.yaml");
    let lock_path = directory.path().join("harbor-lock.json");
    let images_path = directory.path().join("prepared-images.json");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let mut lock_bytes = lock.to_json_bytes().unwrap();
    // Valid JSON whitespace exceeds a 16 MiB consumer ceiling without changing identity.
    lock_bytes.resize((16 << 20) + 1, b' ');
    assert_eq!(
        HarborDatasetLockV1::from_json_bytes(&lock_bytes).unwrap(),
        lock
    );
    std::fs::write(&lock_path, &lock_bytes).unwrap();
    std::fs::write(&images_path, serde_json::to_vec(&images).unwrap()).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "eval", "inputs", "publish", "--config"])
    .arg(&config_path)
    .arg("--lock")
    .arg(&lock_path)
    .arg("--prepared-images")
    .arg(&images_path)
    .args([
        "--repository",
        "registry.example/private/input",
        "--registry-credentials",
    ])
    .arg(directory.path().join("absent-credentials"))
    .arg("--dry-run")
    .env_remove("AIPERF_PYTHON")
    .env_remove("PYTHONPATH")
    .output()
    .unwrap();
    let output = success(output);
    assert_eq!(output["lockSha256"], lock.digest_sha256());
    assert_eq!(output["sourceCount"], 2);
    assert_eq!(output["selectedTaskCount"], 1);
    assert!(
        output["input"]["manifestDigest"]
            .as_str()
            .unwrap()
            .starts_with("sha256:")
    );
    assert_ne!(
        output["input"]["inputManifestSha256"],
        output["input"]["manifestDigest"]
    );
    assert_eq!(
        output["input"]["repository"],
        "registry.example/private/input"
    );
}

#[cfg(not(unix))]
#[test]
fn v2_input_publication_refuses_before_credentials_or_registry_effects() {
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_eval::model::wire::dataset::{
        AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease,
        DatasetReleaseMember, DatasetTaskSource,
    };

    let directory = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let authority = listener.local_addr().unwrap();
    let source_digest = ArtifactDigest::from_bytes(b"fixture source");
    let normalized_digest = ArtifactDigest::from_bytes(b"fixture normalized package");
    let release = DatasetRelease::new(
        "fixture".into(),
        "1".into(),
        DatasetProvenance::Hub {
            service: format!("https://{authority}"),
        },
        vec![DatasetReleaseMember {
            ordinal: 0,
            name: "fixture-task".into(),
            root_filter_name: None,
            source: DatasetTaskSource::Git {
                url: format!("https://{authority}/tasks.git"),
                commit: "a".repeat(40),
                path: "fixture-task".into(),
            },
        }],
        vec![],
        vec![],
    )
    .unwrap();
    let selection = release.select_ordinals(&[0], None).unwrap();
    let lock = DatasetLockV2::new(
        release,
        selection,
        vec![AcquiredDatasetMember {
            ordinal: 0,
            name: "fixture-task".into(),
            harbor_sha256: hash(b"fixture Harbor content"),
            source_digest: source_digest.clone(),
            normalized_package_digest: normalized_digest.clone(),
        }],
    )
    .unwrap();
    let image_config = json!({"os":"linux","architecture":"amd64"}).to_string();
    let config_digest = format!("sha256:{}", hash(image_config.as_bytes()));
    let manifest = json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
        "config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":image_config.len()},"layers":[]}).to_string();
    let images = json!({"schema":"aiperf.eval.prepared-registry-images/1","entries":[{
        "task":"fixture-task","source_digest":source_digest,"normalized_package_digest":normalized_digest,
        "image":{"schema":"aiperf.eval.registry-image/1","repository":format!("{authority}/fixture/task"),
            "manifest_digest":format!("sha256:{}",hash(manifest.as_bytes())),"config_digest":config_digest,
            "platform":{"os":"linux","architecture":"amd64"}},"manifest_json":manifest,"config_json":image_config}]});
    let resource: Value = serde_json::from_slice(include_bytes!(
        "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    let config = json!({"schema":"aiperf.eval/2",
        "dataset":{"kind":"harbor","lock":"dataset.lock.json","tasks":["fixture-task"],"selected_ordinals":[0],"fetch":false,"max_source_bytes":1048576,"max_source_entries":1000},
        "endpoint_profiles":{"model":{"type":"chat","urls":["http://127.0.0.1:8000/v1"],"model":"m","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","sampling":{"temperature":0.0,"max_output_tokens":64}},
        "sandbox":{"backend":"kubernetes","kubernetes":{"context":"fixture-cluster","namespace":"fixture-workload","helper":resource["spec"]["runtime"]["helper"],"prepared_images":"images.json"}},"run":{}});
    let config_path = directory.path().join("config.yaml");
    let lock_path = directory.path().join("dataset.lock.json");
    let images_path = directory.path().join("images.json");
    let credentials_path = directory.path().join("absent-credentials");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    std::fs::write(&lock_path, lock.to_json_bytes().unwrap()).unwrap();
    std::fs::write(&images_path, serde_json::to_vec(&images).unwrap()).unwrap();

    for dry_run in [false, true] {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["kube", "eval", "inputs", "publish", "--config"])
            .arg(&config_path)
            .arg("--lock")
            .arg(&lock_path)
            .arg("--prepared-images")
            .arg(&images_path)
            .arg("--repository")
            .arg(format!("{authority}/private/input"))
            .arg("--registry-credentials")
            .arg(&credentials_path);
        if dry_run {
            command.arg("--dry-run");
        }
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{output:?}");
        assert!(
            stderr.contains(
                "V2 eval input publication requires Unix (Linux or macOS) no-follow source custody"
            ),
            "{stderr}"
        );
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(!stderr.contains("Publishing immutable eval inputs:"));
        assert!(!credentials_path.exists());
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

#[cfg(unix)]
#[test]
fn v2_input_publication_dry_run_captures_sparse_git_package_and_dataset_files() {
    use aiperf_eval::execution::task::harbor::BoundHarborTask;
    use aiperf_eval::model::wire::dataset::{
        AcquiredDatasetMember, DatasetFile, DatasetLockV2, DatasetMetric, DatasetProvenance,
        DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::source::import::{
        HarborImporter, HarborSource, NativeSourceAcquirer, SourceAcquirer,
    };
    use std::{collections::BTreeMap, os::unix::fs::PermissionsExt};
    let directory = tempfile::Builder::new()
        .tempdir_in(std::fs::canonicalize(std::env::temp_dir()).unwrap())
        .unwrap();
    let repository = directory.path().join("git");
    let package = directory.path().join("package");
    for task in [repository.join("task"), package.clone()] {
        for child in ["environment", "tests"] {
            std::fs::create_dir_all(task.join(child)).unwrap();
        }
        for (path, bytes) in [
            ("task.toml", "schema_version = '1.0'\n"),
            ("instruction.md", "Synthetic V2 CLI input.\n"),
            ("environment/Dockerfile", "FROM scratch\n"),
            ("tests/test.sh", "exit 0\n"),
        ] {
            std::fs::write(task.join(path), bytes).unwrap();
        }
    }
    std::fs::write(
        package.join("instruction.md"),
        "Synthetic package V2 CLI input.\n",
    )
    .unwrap();
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(&repository)
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    git(&["init", "--quiet"]);
    git(&["add", "task"]);
    git(&["commit", "--quiet", "-m", "V2 input fixture"]);
    let commit = git(&["rev-parse", "HEAD"]);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let authority = listener.local_addr().unwrap();
    let url = format!("https://{authority}/tasks.git");
    let git_source = NativeSourceAcquirer
        .acquire_artifact(
            &HarborSource::pinned_git(repository.to_string_lossy(), &commit, "task/task.toml")
                .unwrap(),
        )
        .unwrap();
    let package_source = NativeSourceAcquirer
        .acquire_artifact(&HarborSource::local(package.to_string_lossy()).unwrap())
        .unwrap();
    let content_hash = package_source.published_harbor_sha256().unwrap();
    let metric_bytes = b"# immutable metric fixture\n";
    let file = DatasetFile {
        path: "metrics/metric.py".into(),
        storage_path: "fixture/metric.py".into(),
        content_hash: hash(metric_bytes),
    };
    let members = (0..8)
        .map(|ordinal| DatasetReleaseMember {
            ordinal,
            name: if [1, 7].contains(&ordinal) {
                "shared".into()
            } else {
                format!("unacquired-{ordinal}")
            },
            root_filter_name: None,
            source: if ordinal == 7 {
                DatasetTaskSource::Package {
                    name: "fixture/shared".into(),
                    content_hash: content_hash.clone(),
                }
            } else {
                DatasetTaskSource::Git {
                    url: url.clone(),
                    commit: commit.clone(),
                    path: "task".into(),
                }
            },
        })
        .collect();
    let release = DatasetRelease::new(
        "fixture".into(),
        "1".into(),
        DatasetProvenance::Package {
            service: format!("http://{authority}"),
            content_hash: "a".repeat(64),
            revision: None,
        },
        members,
        vec![file.clone()],
        vec![DatasetMetric {
            name: "mean".into(),
            kwargs: BTreeMap::new(),
        }],
    )
    .unwrap();
    let snapshots = BTreeMap::from([(1, git_source), (7, package_source)]);
    let imported = snapshots
        .iter()
        .map(|(ordinal, source)| {
            let member = &release.members()[*ordinal as usize];

            (
                *ordinal,
                HarborImporter::import_named_acquired(source.clone(), &member.name).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let receipts = snapshots
        .iter()
        .map(|(ordinal, source)| AcquiredDatasetMember {
            ordinal: *ordinal,
            name: "shared".into(),
            source_digest: source.source_digest(),
            harbor_sha256: if *ordinal == 7 {
                source.published_harbor_sha256().unwrap()
            } else {
                source.harbor_sha256().unwrap()
            },
            normalized_package_digest: imported[ordinal].report.normalized_digest.clone(),
        })
        .collect();
    let selection = release.select_ordinals(&[1, 7], None).unwrap();
    let lock = DatasetLockV2::new(release, selection, receipts).unwrap();
    let mut entries = Vec::new();
    for ordinal in [1, 7] {
        let task = BoundHarborTask::bind_v2(&imported[&ordinal], &lock, ordinal).unwrap();
        let image_config =
            json!({"os":"linux","architecture":"amd64","config":{"WorkingDir":"/testbed"}})
                .to_string();
        let config_digest = format!("sha256:{}", hash(image_config.as_bytes()));
        let manifest = json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
            "config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":image_config.len()},"layers":[]}).to_string();
        let mut entry = json!({"task":task.manifest.name,"source_digest":task.manifest.source_digest,"normalized_package_digest":task.manifest.normalized_package_digest,
            "image":{"schema":"aiperf.eval.registry-image/1","repository":format!("registry.example/fixture/task-{ordinal}"),"manifest_digest":format!("sha256:{}",hash(manifest.as_bytes())),"config_digest":config_digest,"platform":{"os":"linux","architecture":"amd64"}},
            "manifest_json":manifest,"config_json":image_config});
        if let Some(verifier) = &task.verifier {
            entry["verifier"] = json!({"source_digest":verifier.source_digest,"workdir":verifier.workdir.as_deref().unwrap_or("/testbed"),"uv_is_proven":false,
                "image":entry["image"],"manifest_json":entry["manifest_json"],"config_json":entry["config_json"]});
        }
        entries.push(entry);
    }
    let cache = directory.path().join("cache");
    let cache_root = cache.join("eval");
    std::fs::create_dir_all(&cache_root).unwrap();
    for path in [&cache, &cache_root] {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut hub_config = aiperf_eval::source::hub::config::HubConfig::anonymous().unwrap();
    hub_config.packages = aiperf_eval::source::hub::config::Service::new(
        &format!("http://{authority}"),
        hub_config.packages.publishable_key.clone(),
    )
    .unwrap();
    let hub = aiperf_eval::source::hub::HubClient::new(hub_config).unwrap();
    let package_key = format!(
        "hub-package-{}.tar.gz",
        hash(format!("{}\0fixture/shared\0{content_hash}", hub.package_service()).as_bytes())
    );
    let gzip = flate2::GzBuilder::new().mtime(0).write(
        std::fs::File::create(cache_root.join(package_key)).unwrap(),
        flate2::Compression::default(),
    );
    let mut archive = tar::Builder::new(gzip);
    for path in [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "tests/test.sh",
    ] {
        archive
            .append_path_with_name(package.join(path), path)
            .unwrap();
    }
    archive.into_inner().unwrap().finish().unwrap();
    std::fs::remove_dir_all(&package).unwrap();
    let file_key = format!(
        "hub-file-{}",
        hash(
            format!(
                "{}\0{}\0{}",
                hub.package_service(),
                file.storage_path,
                file.content_hash
            )
            .as_bytes()
        )
    );
    std::fs::write(cache_root.join(file_key), metric_bytes).unwrap();
    let resource: Value = serde_json::from_slice(include_bytes!(
        "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    let config = json!({"schema":"aiperf.eval/2",
        "dataset":{"kind":"harbor","lock":"dataset.lock.json","repositories":{url:repository},"fetch":false,"tasks":["shared","shared"],"selected_ordinals":[1,7],"max_source_bytes":1048576,"max_source_entries":1000},
        "endpoint_profiles":{"model":{"type":"chat","urls":["http://model.eval.svc:8000/v1"],"model":"m","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","sampling":{"temperature":0.0,"max_output_tokens":64}},
        "sandbox":{"backend":"kubernetes","kubernetes":{"context":"fixture-cluster","namespace":"fixture-workload","helper":resource["spec"]["runtime"]["helper"],"prepared_images":"images.json"}},"run":{}});
    let config_path = directory.path().join("config.yaml");
    let lock_path = directory.path().join("dataset.lock.json");
    let images_path = directory.path().join("images.json");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    std::fs::write(&lock_path, lock.to_json_bytes().unwrap()).unwrap();
    std::fs::write(
        &images_path,
        serde_json::to_vec(
            &json!({"schema":"aiperf.eval.prepared-registry-images/1","entries":entries}),
        )
        .unwrap(),
    )
    .unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "eval", "inputs", "publish", "--config"])
    .arg(config_path)
    .arg("--lock")
    .arg(lock_path)
    .arg("--prepared-images")
    .arg(images_path)
    .arg("--repository")
    .arg(format!("{authority}/private/input"))
    .arg("--registry-credentials")
    .arg(directory.path().join("absent-credentials"))
    .arg("--dry-run")
    .env("AIPERF_CACHE_DIR", &cache)
    .output()
    .unwrap();
    let output = success(output);
    assert_eq!(output["lockSha256"], lock.digest_sha256());
    assert_eq!(output["sourceCount"], 2);
    assert_eq!(output["selectedTaskCount"], 2);
    assert_eq!(output["datasetFileCount"], 1);
    assert!(output["scope"].as_str().unwrap().contains("V2"));
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn corrupted_or_pending_public_egress_preserves_seal_and_touches_no_output() {
    for corrupt in [false, true] {
        let server = Server::new(|fixture| {
            fixture.sealed(false);
            let key = fixture
                .public
                .keys()
                .find(|key| key.ends_with("/members/report.md"))
                .unwrap()
                .clone();
            if corrupt {
                fixture.public.insert(key, b"corrupted".to_vec());
            } else {
                fixture.public.remove(&key);
            }
        });
        let output = server.directory.path().join("download");
        assert!(
            !server
                .run(
                    "results",
                    &["fixture-eval", "--output", output.to_str().unwrap()]
                )
                .status
                .success()
        );
        assert!(!output.exists());
        assert_eq!(
            success(server.run("status", &["fixture-eval"]))["resultsSealed"],
            true
        );
    }
}
