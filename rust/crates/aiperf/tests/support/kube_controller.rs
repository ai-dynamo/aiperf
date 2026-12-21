// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fake Kubernetes API with genuine channel-multiplexed WebSocket port forwarding.

use bytes::Bytes;
use futures::{SinkExt, StreamExt};
use http_body_util::{BodyExt as _, Full, StreamBody};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::tungstenite::{Message, protocol::Role};

type Body = http_body_util::combinators::UnsyncBoxBody<Bytes, Infallible>;
const RAW_ARTIFACT: &[u8] = b"native raw controller proof\n";

pub struct State {
    pub requests: Vec<String>,
    pub observations: usize,
    pub pending_observations: usize,
    pub terminal: &'static str,
    pub job_id: String,
    pub missing: bool,
    pub startup_terminal: Option<&'static str>,
    pub forwards: usize,
    pub downloads: Vec<String>,
    pub controller_uid: String,
    pub replace_on_file: bool,
    pub replace_on_shutdown: bool,
    pub shutdown_http_status: Option<u16>,
    /// The body served with `shutdown_http_status`. `None` serves `{}`.
    pub shutdown_http_body: Option<String>,
    pub shutdown_requests: Vec<String>,
    pub chunked_results: bool,
    pub block_result_body: bool,
    pub blocked_bodies: usize,
    pub result_listings: usize,
    pub pending_result_listings: usize,
    pub mutations: Vec<String>,
    pub operator_observations: usize,
    pub pending_operator_observations: usize,
    pub replace_operator: bool,
    pub operator_without_epoch: bool,
    pub include_nested_logs: bool,
    pub operator_terminal: Option<&'static str>,
    pub disappear_after_progress: bool,
    pub operator_transient_reads: usize,
    pub operator_read_error: Option<u16>,
    pub operator_epoch: Value,
    pub multiple_operators: bool,
    pub(crate) objects: BTreeMap<String, Value>,
    /// Explicit structured API failures for command diagnostic sink controls.
    pub(crate) api_errors: BTreeMap<String, Value>,
    /// Non-JSON gateway bodies that must pass through the actual SDK decoder.
    pub(crate) raw_api_errors: BTreeMap<String, (u16, Vec<u8>)>,
    /// A test-seeded direct-mode controller listing (`/api/results/list`),
    /// used when the run's summary/console names are not the
    /// defaults. `None` serves the default fixture listing.
    pub pod_result_listing: Option<Value>,
    /// The results-sidecar port the controller Pod declares. The fake serves
    /// result routes on this port only, so a dialer that asks for a different
    /// port observes the dead-port failure an override would cause.
    pub results_port: u16,
}

pub struct Cluster {
    pub directory: tempfile::TempDir,
    pub state: Arc<Mutex<State>>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Drop for Cluster {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }
}

impl Cluster {
    pub fn new(terminal: &'static str) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(State {
            requests: Vec::new(),
            observations: 0,
            pending_observations: 2,
            terminal,
            job_id: "run".to_owned(),
            missing: false,
            startup_terminal: None,
            forwards: 0,
            downloads: Vec::new(),
            controller_uid: "current-uid".to_owned(),
            replace_on_file: false,
            replace_on_shutdown: false,
            shutdown_http_status: None,
            shutdown_http_body: None,
            shutdown_requests: Vec::new(),
            chunked_results: false,
            block_result_body: false,
            blocked_bodies: 0,
            result_listings: 0,
            pending_result_listings: 0,
            mutations: Vec::new(),
            operator_observations: 0,
            pending_operator_observations: 0,
            replace_operator: false,
            operator_without_epoch: false,
            include_nested_logs: false,
            operator_terminal: None,
            disappear_after_progress: false,
            operator_transient_reads: 0,
            operator_read_error: None,
            operator_epoch: json!(1792572000_i64),
            multiple_operators: false,
            objects: BTreeMap::new(),
            api_errors: BTreeMap::new(),
            raw_api_errors: BTreeMap::new(),
            pod_result_listing: None,
            results_port: 9091,
        }));
        let serving = state.clone();
        let (stop, mut stopped) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                loop {
                    tokio::select! {
                        _ = &mut stopped => break,
                        connection = listener.accept() => {
                            let Ok((stream, _)) = connection else { break };
                            let state = serving.clone();
                            tokio::spawn(async move {
                                let service = service_fn(move |request| api_response(request, state.clone()));
                                let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(stream), service).with_upgrades().await;
                            });
                        }
                    }
                }
            });
        });
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("kubeconfig"), format!("apiVersion: v1\nkind: Config\ncurrent-context: fake\nclusters:\n- name: fake\n  cluster: {{server: 'http://{address}'}}\ncontexts:\n- name: fake\n  context: {{cluster: fake, user: fake, namespace: bench}}\nusers:\n- name: fake\n  user: {{}}\n")).unwrap();
        Self {
            directory,
            state,
            stop: Some(stop),
        }
    }

    pub fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        crate::common::scrub_ambient_aiperf_env(&mut command);
        command
            .args(arguments)
            .current_dir(self.directory.path())
            .env("KUBECONFIG", self.directory.path().join("kubeconfig"))
            .env(
                "AIPERF_LAST_KUBE_BENCHMARK_PATH",
                self.directory.path().join("last.json"),
            )
            .env("AIPERF_K8S_CONTROLLER_POD_READY_TIMEOUT_SECONDS", "5")
            .env(
                "AIPERF_K8S_CONTROLLER_POD_READY_POLL_INTERVAL_SECONDS",
                "0.01",
            )
            .env(
                "AIPERF_K8S_CONTROLLER_POD_READY_STATUS_LOG_INTERVAL_SECONDS",
                "0.1",
            )
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT")
            .env("NO_PROXY", "*")
            .stdin(std::process::Stdio::null());
        command
    }

    pub fn run(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }
    pub fn artifact_bytes(&self) -> &'static [u8] {
        RAW_ARTIFACT
    }
}

fn response(status: StatusCode, bytes: impl Into<Bytes>) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(bytes.into()).boxed_unsync())
        .unwrap()
}

fn artifact_response(state: Arc<Mutex<State>>) -> Response<Body> {
    if !state.lock().unwrap().block_result_body {
        return response(StatusCode::OK, RAW_ARTIFACT);
    }
    let frames = futures::stream::iter([Ok::<_, Infallible>(hyper::body::Frame::data(
        Bytes::from_static(&RAW_ARTIFACT[..1]),
    ))])
    .chain(futures::stream::once(async move {
        state.lock().unwrap().blocked_bodies += 1;
        std::future::pending::<Result<hyper::body::Frame<Bytes>, Infallible>>().await
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header("content-length", RAW_ARTIFACT.len())
        .body(StreamBody::new(frames).boxed_unsync())
        .unwrap()
}

fn json_response(value: Value) -> Response<Body> {
    response(StatusCode::OK, serde_json::to_vec(&value).unwrap())
}

fn websocket_response(
    request: &mut Request<hyper::body::Incoming>,
    protocol: bool,
) -> (Response<Body>, hyper::upgrade::OnUpgrade) {
    let key = request
        .headers()
        .get("sec-websocket-key")
        .unwrap()
        .as_bytes();
    let accept = tokio_tungstenite::tungstenite::handshake::derive_accept_key(key);
    let mut response = Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header("connection", "Upgrade")
        .header("upgrade", "websocket")
        .header("sec-websocket-accept", accept);
    if protocol {
        response = response.header(
            "sec-websocket-protocol",
            request.headers().get("sec-websocket-protocol").unwrap(),
        );
    }
    (
        response
            .body(Full::new(Bytes::new()).boxed_unsync())
            .unwrap(),
        hyper::upgrade::on(request),
    )
}

/// Whether a port-forward request asks for `port`.
///
/// The `ports` query parameter is a comma-separated list, so an exact
/// comparison is required: a substring test would treat a request for 9091 as
/// a request for 91.
fn portforward_requests(query: &str, port: u16) -> bool {
    query.split('&').any(|pair| {
        pair.split_once('=')
            .filter(|(key, _)| *key == "ports")
            .is_some_and(|(_, value)| {
                value
                    .split(',')
                    .any(|requested| requested.parse::<u16>() == Ok(port))
            })
    })
}

async fn api_response(
    mut request: Request<hyper::body::Incoming>,
    state: Arc<Mutex<State>>,
) -> Result<Response<Body>, Infallible> {
    let path = request.uri().path().to_owned();
    let (api_error, raw_api_error) = {
        let mut state = state.lock().unwrap();
        state.requests.push(path.clone());
        (
            state.api_errors.get(&path).cloned(),
            state.raw_api_errors.get(&path).cloned(),
        )
    };
    if let Some(error) = api_error {
        let code = u16::try_from(error["code"].as_u64().unwrap()).unwrap();
        return Ok(response(
            StatusCode::from_u16(code).unwrap(),
            serde_json::to_vec(&error).unwrap(),
        ));
    }
    if let Some((code, body)) = raw_api_error {
        return Ok(Response::builder()
            .status(StatusCode::from_u16(code).unwrap())
            .header("content-type", "text/plain; charset=utf-8")
            .body(Full::new(Bytes::from(body)).boxed_unsync())
            .unwrap());
    }
    if path.ends_with("/portforward") {
        let results_port = state.lock().unwrap().results_port;
        let port = if portforward_requests(request.uri().query().unwrap_or(""), results_port) {
            results_port
        } else {
            9090_u16
        };
        state.lock().unwrap().forwards += 1;
        let (response, upgrade) = websocket_response(&mut request, true);
        tokio::spawn(async move {
            if let Ok(upgraded) = upgrade.await {
                forward(upgraded, port, state).await;
            }
        });
        return Ok(response);
    }
    if path.contains("selfsubjectaccessreviews") {
        return Ok(json_response(
            json!({"apiVersion":"authorization.k8s.io/v1","kind":"SelfSubjectAccessReview","status":{"allowed":true}}),
        ));
    }
    if request.method() == hyper::Method::GET && path.ends_with("/aiperfjobs/run") {
        let mut state = state.lock().unwrap();
        let Some(mut object) = state.objects.get(&path).cloned() else {
            return Ok(response(StatusCode::NOT_FOUND, serde_json::to_vec(&json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":404,"reason":"NotFound","message":"not found"})).unwrap()));
        };
        state.operator_observations += 1;
        let error = if state.operator_transient_reads > 0 {
            state.operator_transient_reads -= 1;
            Some(503)
        } else {
            state.operator_read_error
        };
        if let Some(code) = error {
            return Ok(response(StatusCode::from_u16(code).unwrap(), serde_json::to_vec(&json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":code,"reason":if code == 403 {"Forbidden"} else {"ServiceUnavailable"},"message":"operator read failed"})).unwrap()));
        }
        if state.replace_operator {
            object["metadata"]["uid"] = json!("replacement");
        }
        let phase = if state.operator_observations <= state.pending_operator_observations {
            "Running"
        } else {
            match state.operator_terminal.unwrap_or(state.terminal) {
                "failed" => "Failed",
                "cancelled" => "Cancelled",
                _ => "Completed",
            }
        };
        object["status"] = json!({"phase":phase,"jobId":"run","runEpoch":if state.operator_without_epoch {Value::Null} else {json!(state.operator_epoch)}});
        return Ok(json_response(object));
    }
    if path.ends_with("/services") {
        let state = state.lock().unwrap();
        let mut items = vec![
            json!({"metadata":{"name":"operator","namespace":"operator","labels":{"app.kubernetes.io/name":"aiperf-operator"}},"spec":{"ports":[{"name":"results","port":8081}]}}),
        ];
        if state.multiple_operators {
            items.push(json!({"metadata":{"name":"other","namespace":"other","labels":{"app.kubernetes.io/name":"aiperf-operator"}},"spec":{"ports":[{"name":"results","port":8081}]}}));
        }
        if let Some(namespace) = path
            .strip_prefix("/api/v1/namespaces/")
            .and_then(|path| path.strip_suffix("/services"))
        {
            items.retain(|service| service["metadata"]["namespace"] == namespace);
        }
        return Ok(json_response(
            json!({"apiVersion":"v1","kind":"ServiceList","metadata":{},"items":items}),
        ));
    }
    if path.ends_with("/proxy/api/v1/results/bench/run/runs") {
        let state = state.lock().unwrap();
        return Ok(json_response(state.objects.get(&path).cloned().unwrap_or_else(|| {
            let epoch = state.operator_epoch.to_string().trim_matches('"').to_owned();
            json!({"latest_epoch":epoch, "runs":[{"epoch":epoch, "mtime_epoch":1792572000_i64}]})
        })));
    }
    if path.contains("/proxy/api/v1/results/bench/run/runs/") {
        let response_state = state.clone();
        let mut state = state.lock().unwrap();
        if path.ends_with(&format!("/runs/{}", state.operator_epoch)) {
            state.result_listings += 1;
            // A test may seed the whole listing, e.g. a prefixed run whose
            // summary/console names differ from the default names.
            if let Some(listing) = state.objects.get(&path) {
                return Ok(json_response(listing.clone()));
            }
            let mut files = vec![
                json!({"name":"profile_export_console.txt","storedName":"profile_export_console.txt","sizeBytes":RAW_ARTIFACT.len(),"compressed":false}),
            ];
            if state.include_nested_logs {
                files.push(json!({"name":"logs/aiperf.log","storedName":"logs/aiperf.log","sizeBytes":RAW_ARTIFACT.len(),"compressed":false}));
            }
            return Ok(json_response(
                json!({"ready":state.result_listings > state.pending_result_listings,"files":files}),
            ));
        }
        if path.contains(&format!("/runs/{}/", state.operator_epoch)) {
            state.downloads.push(path);
            drop(state);
            return Ok(artifact_response(response_state));
        }
        return Ok(response(StatusCode::NOT_FOUND, "wrong epoch"));
    }
    if request.method() != hyper::Method::GET {
        state
            .lock()
            .unwrap()
            .mutations
            .push(format!("{} {path}", request.method()));
    }
    if request.method() == hyper::Method::POST {
        use http_body_util::BodyExt;
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let mut object: Value = serde_json::from_slice(&bytes).unwrap();
        let name = object["metadata"]["name"].as_str().unwrap().to_owned();
        object["metadata"]["uid"] = json!(format!("uid-{name}"));
        object["metadata"]["resourceVersion"] = json!("1");
        state
            .lock()
            .unwrap()
            .objects
            .insert(format!("{path}/{name}"), object.clone());
        return Ok(json_response(object));
    }
    if path.ends_with("/pods") && !path.contains("/namespaces/bench/") {
        return Ok(json_response(
            json!({"apiVersion":"v1","kind":"PodList","metadata":{},"items":[{"metadata":{"name":"operator","namespace":"operator","uid":"operator-uid"},"status":{"phase":"Running","conditions":[{"type":"Ready","status":"True"}]}}]}),
        ));
    }
    if path.ends_with("/pods/current") {
        let state = state.lock().unwrap();
        return Ok(json_response(
            json!({"apiVersion":"v1","kind":"Pod","metadata":{"name":"current","namespace":"bench","uid":state.controller_uid},"status":{"phase":"Running"}}),
        ));
    }
    if path.ends_with("/pods") {
        let mut state = state.lock().unwrap();
        state.observations += 1;
        let phase =
            state
                .startup_terminal
                .unwrap_or(if state.observations <= state.pending_observations {
                    "Pending"
                } else {
                    "Running"
                });
        let job_labels = json!({"app": "aiperf", "aiperf.nvidia.com/job-id": state.job_id.as_str(), "jobset.sigs.k8s.io/replicatedjob-name": "controller"});
        let items = if state.missing {
            Vec::new()
        } else {
            vec![
                json!({"metadata":{"name":"old","namespace":"bench","uid":"old-uid","creationTimestamp":"2026-10-20T00:00:00Z","labels":job_labels.clone()},"status":{"phase":"Running"}}),
                json!({"metadata":{"name":"current","namespace":"bench","uid":state.controller_uid,"creationTimestamp":"2026-10-21T00:00:00Z","labels":job_labels.clone()},"spec":{"containers":[{"name":"results-sidecar","ports":[{"name":"results","containerPort":state.results_port}]}]},"status":{"phase":phase,"conditions":[{"type":"Ready","status":"False"}]}}),
                json!({"metadata":{"name":"deleting","namespace":"bench","uid":"deleting-uid","creationTimestamp":"2026-10-22T00:00:00Z","deletionTimestamp":"2026-10-22T00:00:00Z","labels":job_labels},"status":{"phase":"Running"}}),
            ]
        };
        let items: Vec<Value> = items
            .into_iter()
            .filter(|pod| selector_matches(request.uri().query(), &pod["metadata"]["labels"]))
            .collect();
        return Ok(json_response(
            json!({"apiVersion":"v1","kind":"PodList","metadata":{"resourceVersion":"1"},"items":items}),
        ));
    }
    if let Some(object) = state.lock().unwrap().objects.get(&path).cloned() {
        return Ok(json_response(object));
    }
    Ok(response(StatusCode::NOT_FOUND, serde_json::to_vec(&json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":404,"reason":"NotFound","message":"not found"})).unwrap()))
}

/// Whether the fake direct-mode controller serves this result-file path: the
/// default console name always, plus every name in a test-seeded listing.
fn serves_pod_result_file(state: &State, path: &str) -> bool {
    if path == "/api/results/files/profile_export_console.txt" {
        return true;
    }
    let Some(name) = path.strip_prefix("/api/results/files/") else {
        return false;
    };
    state
        .pod_result_listing
        .as_ref()
        .and_then(|listing| listing["files"].as_array())
        .is_some_and(|files| {
            files
                .iter()
                .any(|entry| entry["name"].as_str() == Some(name))
        })
}

/// Honest equality/existence matching for a list call's `labelSelector`
/// (form-encoded; this fixture's selectors only need %2F/%3D/%2C decoded).
fn selector_matches(query: Option<&str>, labels: &Value) -> bool {
    let Some(selector) = query
        .unwrap_or("")
        .split('&')
        .find_map(|pair| pair.strip_prefix("labelSelector="))
    else {
        return true;
    };
    selector
        .replace("%2F", "/")
        .replace("%3D", "=")
        .replace("%2C", ",")
        .split(',')
        .filter(|term| !term.is_empty())
        .all(|term| match term.split_once('=') {
            Some((key, value)) => labels.get(key).and_then(Value::as_str) == Some(value),
            None => labels.get(term).is_some(),
        })
}

async fn forward(upgraded: hyper::upgrade::Upgraded, port: u16, state: Arc<Mutex<State>>) {
    let mut socket = tokio_tungstenite::WebSocketStream::from_raw_socket(
        TokioIo::new(upgraded),
        Role::Server,
        None,
    )
    .await;
    let mut initial = vec![0];
    initial.extend_from_slice(&port.to_le_bytes());
    if socket.send(Message::Binary(initial.into())).await.is_err() {
        return;
    }
    let mut initial = vec![1];
    initial.extend_from_slice(&port.to_le_bytes());
    if socket.send(Message::Binary(initial.into())).await.is_err() {
        return;
    }
    let (server, tunnel) = tokio::io::duplex(1024 * 1024);
    tokio::spawn(async move {
        let service = service_fn(move |mut request: Request<hyper::body::Incoming>| {
            let state = state.clone();
            async move {
                if request.uri().path() == "/ws" {
                    let (response, upgrade) = websocket_response(&mut request, false);
                    tokio::spawn(async move {
                        if let Ok(upgraded) = upgrade.await {
                            let mut socket = tokio_tungstenite::WebSocketStream::from_raw_socket(
                                TokioIo::new(upgraded),
                                Role::Server,
                                None,
                            )
                            .await;
                            let _ = socket.next().await;
                            let terminal = state.lock().unwrap().terminal;
                            let frame =
                                json!({"message_type":"system_state","state":terminal}).to_string();
                            let _ = socket.send(Message::Text(frame.into())).await;
                            {
                                let mut state = state.lock().unwrap();
                                if state.disappear_after_progress {
                                    state.missing = true;
                                }
                            }
                            let _ = socket.close(None).await;
                        }
                    });
                    return Ok::<_, Infallible>(response);
                }
                let path = request.uri().path().to_owned();
                // Result routes answer only on the port the controller Pod
                // declares, so a dialer that asks for any other port sees the
                // dead-port failure a port override would produce.
                let is_result_route =
                    path == "/api/results/list" || path.starts_with("/api/results/files/");
                if is_result_route && port != state.lock().unwrap().results_port {
                    return Ok::<_, Infallible>(response(
                        StatusCode::NOT_FOUND,
                        b"no results sidecar on this port".to_vec(),
                    ));
                }
                let serves_file = serves_pod_result_file(&state.lock().unwrap(), &path);
                let mut response = if path == "/api/results/list" {
                    let mut state = state.lock().unwrap();
                    state.result_listings += 1;
                    match state.pod_result_listing.clone() {
                        // A test-seeded listing, e.g. a prefixed run whose
                        // summary/console names differ from the defaults.
                        Some(listing) => json_response(listing),
                        None => json_response(
                            json!({"ready":state.result_listings > state.pending_result_listings,"files":[{"name":"profile_export_console.txt","size":RAW_ARTIFACT.len()}]}),
                        ),
                    }
                } else if serves_file {
                    let response_state = state.clone();
                    let mut state = state.lock().unwrap();
                    state.downloads.push(path);
                    if state.replace_on_file {
                        state.controller_uid = "replacement-uid".to_owned();
                    }
                    drop(state);
                    artifact_response(response_state)
                } else if path == "/api/shutdown" {
                    let mut state = state.lock().unwrap();
                    let uid = request
                        .headers()
                        .get("x-aiperf-controller-pod-uid")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or("")
                        .to_owned();
                    state.shutdown_requests.push(uid.clone());
                    if state.replace_on_shutdown {
                        state.controller_uid = "replacement-uid".to_owned();
                    }
                    if let Some(status) = state.shutdown_http_status {
                        let body = state
                            .shutdown_http_body
                            .clone()
                            .unwrap_or_else(|| "{}".to_owned());
                        response(StatusCode::from_u16(status).unwrap(), body)
                    } else if uid == state.controller_uid {
                        response(StatusCode::ACCEPTED, "{}")
                    } else {
                        response(
                            StatusCode::CONFLICT,
                            r#"{"error":"controller Pod incarnation does not match"}"#,
                        )
                    }
                } else {
                    response(StatusCode::NOT_FOUND, "{}")
                };
                if state.lock().unwrap().chunked_results {
                    response.headers_mut().insert(
                        hyper::header::TRANSFER_ENCODING,
                        hyper::header::HeaderValue::from_static("chunked"),
                    );
                }
                Ok::<_, Infallible>(response)
            }
        });
        let _ = hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(server), service)
            .with_upgrades()
            .await;
    });
    let (mut read, mut write) = tokio::io::split(tunnel);
    let mut buffer = vec![0; 16 * 1024];
    loop {
        tokio::select! {
            incoming = socket.next() => match incoming {
                Some(Ok(Message::Binary(bytes))) if bytes.first() == Some(&0) => { if write.write_all(&bytes[1..]).await.is_err() { break } }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            },
            count = read.read(&mut buffer) => {
                let Ok(count) = count else { break };
                if count == 0 { let _ = socket.close(None).await; break }
                let mut bytes = Vec::with_capacity(count + 1); bytes.push(0); bytes.extend_from_slice(&buffer[..count]);
                if socket.send(Message::Binary(bytes.into())).await.is_err() { break }
            }
        }
    }
}
