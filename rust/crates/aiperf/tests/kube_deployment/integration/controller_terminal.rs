// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real prepared-suite terminal composition; only Kubernetes responses are synthetic.

use super::controller_fixture::{fixture, fixture_with_endpoint};
use aiperf::kube::deployment::contracts::deployment::EvalBootstrap;
use aiperf::kube::deployment::engine::{EngineError, PreparedControllerEvalRun};
use aiperf_eval::kubernetes::KubernetesRunCustody;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::{
    convert::Infallible,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::Duration,
};

use aiperf::kube::deployment::contracts::receipt::{ResultDisposition, WriterIdentity};
use aiperf_eval::runs::scheduler::{RunDirLock, live::EvalRunLive};
use bytes::Bytes;
use http::{Request, Response};
use http_body_util::{BodyExt, Full};
use k8s_openapi::api::core::v1::Pod;
use kube::{Client, client::Body};
use serde_json::{Value, json};
use tokio::{io::AsyncReadExt, sync::oneshot};
use tower::service_fn;

struct WorkerLifetime;
impl EvalRunLive for WorkerLifetime {}

struct ApiState {
    root: PathBuf,
    lifetime: Weak<WorkerLifetime>,
    cancel: Option<oneshot::Sender<()>>,
    cleanup_entered: mpsc::Sender<()>,
    cleanup_release: Option<oneshot::Receiver<()>>,
    snapshot_entered: mpsc::Sender<()>,
    snapshot_release: Option<oneshot::Receiver<()>>,
    pod: Option<Pod>,
    requests: Vec<(String, String, Value)>,
    order: Vec<&'static str>,
    is_cancelled_case: bool,
}

struct ApiFixture {
    client: Client,
    endpoint: String,
    state: Arc<Mutex<ApiState>>,
    model_requests: Arc<AtomicUsize>,
    cancel: Option<oneshot::Receiver<()>>,
    observer: Option<JoinHandle<()>>,
    shutdown: Option<oneshot::Sender<()>>,
    server: Option<JoinHandle<()>>,
}

fn assert_unsealed(root: &Path) {
    assert!(!root.join("detached/result-seal.json").exists());
    assert!(!root.join("detached/release-seal.json").exists());
}

impl ApiFixture {
    fn new(root: PathBuf, lifetime: &Arc<WorkerLifetime>, is_cancelled_case: bool) -> Self {
        let (cancel_tx, cancel_rx) = oneshot::channel();
        let (cleanup_tx, cleanup_rx) = mpsc::channel();
        let (cleanup_release_tx, cleanup_release_rx) = oneshot::channel();
        let (snapshot_tx, snapshot_rx) = mpsc::channel();
        let (snapshot_release_tx, snapshot_release_rx) = oneshot::channel();
        let state = Arc::new(Mutex::new(ApiState {
            root: root.clone(),
            lifetime: Arc::downgrade(lifetime),
            cancel: Some(cancel_tx),
            cleanup_entered: cleanup_tx,
            cleanup_release: Some(cleanup_release_rx),
            snapshot_entered: snapshot_tx,
            snapshot_release: Some(snapshot_release_rx),
            pod: None,
            requests: Vec::new(),
            order: Vec::new(),
            is_cancelled_case,
        }));
        let observed = state.clone();
        // The suite synchronously joins its workers on drop. This independent
        // observer releases cleanup while that join blocks the caller's runtime.
        let observer = std::thread::spawn(move || {
            if is_cancelled_case {
                cleanup_rx.recv_timeout(Duration::from_secs(15)).unwrap();
                {
                    let state = observed.lock().unwrap();
                    assert_unsealed(&state.root);
                    assert!(matches!(
                        RunDirLock::acquire(&state.root),
                        Err(aiperf_eval::runs::scheduler::EvalRunError::Busy(_))
                    ));
                    assert!(
                        state.lifetime.strong_count() > 1,
                        "worker context retired before its cleanup gate"
                    );
                    assert!(!state.order.contains(&"snapshot"));
                }
                cleanup_release_tx.send(()).unwrap();
            }
            snapshot_rx.recv_timeout(Duration::from_secs(15)).unwrap();
            {
                let state = observed.lock().unwrap();
                assert_unsealed(&state.root);
                assert_eq!(
                    state.lifetime.strong_count(),
                    1,
                    "snapshot preceded destruction of the real suite/worker contexts"
                );
                // This API response is still pending: the controller must not
                // acquire its sealing lock before awaiting custody validation.
                drop(RunDirLock::acquire(&state.root).unwrap());
            }
            snapshot_release_tx.send(()).unwrap();
        });
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let served = state.clone();
        let model_requests = Arc::new(AtomicUsize::new(0));
        let model_seen = model_requests.clone();
        // Client::new's background service and the endpoint listener must keep
        // running even while the controller thread is synchronously joining.
        let server = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
                let model = tokio::spawn(async move {
                    loop {
                        let (mut socket, _) = listener.accept().await.unwrap();
                        let seen = model_seen.clone();
                        tokio::spawn(async move {
                            let mut buffer = [0; 4096];
                            // Admission probes open and close TCP without HTTP.
                            if socket.read(&mut buffer).await.unwrap() != 0 {
                                seen.fetch_add(1, Ordering::SeqCst);
                            }
                        });
                    }
                });
                let service = service_fn(move |request: Request<Body>| {
                    let state = served.clone();
                    async move { serve_api(request, state).await }
                });
                ready_tx
                    .send((Client::new(service, "unused-default"), endpoint))
                    .unwrap();
                let _ = shutdown_rx.await;
                model.abort();
                let _ = model.await;
            });
        });
        let (client, endpoint) = ready_rx.recv_timeout(Duration::from_secs(15)).unwrap();
        Self {
            client,
            endpoint,
            state,
            model_requests,
            cancel: Some(cancel_rx),
            observer: Some(observer),
            shutdown: Some(shutdown_tx),
            server: Some(server),
        }
    }

    fn finish(&mut self) {
        self.observer.take().unwrap().join().unwrap();
        assert_eq!(self.model_requests.load(Ordering::SeqCst), 0);
    }
}

impl Drop for ApiFixture {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(server) = self.server.take() {
            server.join().unwrap();
        }
    }
}

fn response(code: u16, value: Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(code)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(serde_json::to_vec(&value).unwrap())))
        .unwrap()
}

fn status(code: u16) -> Value {
    json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":if code == 404 { "NotFound" } else { "Invalid" },"code":code,"message":"synthetic API outcome"})
}

async fn serve_api(
    request: Request<Body>,
    state: Arc<Mutex<ApiState>>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let method = request.method().to_string();
    let path = request.uri().path().to_owned();
    if path == "/api/v1/namespaces/fixture-workload" {
        assert_eq!(method, "GET");
        let gate = {
            let mut state = state.lock().unwrap();
            if let Ok(lock) = RunDirLock::acquire(&state.root) {
                drop(lock);
                assert_eq!(state.lifetime.strong_count(), 1);
                assert_unsealed(&state.root);
                state.order.push("snapshot");
                state.snapshot_entered.send(()).unwrap();
                Some(
                    state
                        .snapshot_release
                        .take()
                        .expect("exactly one terminal snapshot"),
                )
            } else {
                None
            }
        };
        if let Some(gate) = gate {
            gate.await.unwrap();
        }
        return Ok(response(
            200,
            json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":"fixture-workload","uid":"fixture-workload-uid"}}),
        ));
    }
    assert!(
        path.starts_with("/api/v1/namespaces/fixture-workload/pods"),
        "unexpected API route {method} {path}"
    );
    let bytes = request.into_body().collect().await.unwrap().to_bytes();
    let body: Value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    let cleanup_gate = {
        let mut state = state.lock().unwrap();
        state
            .requests
            .push((method.clone(), path.clone(), body.clone()));
        if method == "DELETE" {
            assert_eq!(body["preconditions"]["uid"], "exact-task-uid");
            assert!(body.get("gracePeriodSeconds").is_none());
            state.order.push("cleanup_blocked");
            state.cleanup_entered.send(()).unwrap();
            Some(
                state
                    .cleanup_release
                    .take()
                    .expect("one foreground deletion"),
            )
        } else {
            None
        }
    };
    if let Some(gate) = cleanup_gate {
        gate.await.unwrap();
        state.lock().unwrap().order.push("cleanup_released");
    }
    let mut state = state.lock().unwrap();
    let (code, reply) = match method.as_str() {
        "POST" if !state.is_cancelled_case => (422, status(422)),
        "POST" => {
            let mut pod: Pod = serde_json::from_value(body).unwrap();
            pod.metadata.uid = Some("exact-task-uid".into());
            pod.metadata.resource_version = Some("1".into());
            // Not scheduled and never container-bound: no helper/model may run.
            state.pod = Some(pod.clone());
            (201, serde_json::to_value(pod).unwrap())
        }
        "GET" => {
            if state.pod.is_some()
                && let Some(cancel) = state.cancel.take()
            {
                // The preceding POST response has already pinned ownership in
                // the actual worker before its readiness inspection arrives.
                cancel.send(()).unwrap();
            }
            if state.pod.is_none() && state.order.last() == Some(&"finalizer_removed") {
                state.order.push("absence_observed");
            }
            state.pod.as_ref().map_or_else(
                || (404, status(404)),
                |pod| (200, serde_json::to_value(pod).unwrap()),
            )
        }
        "DELETE" => {
            state.pod.as_mut().unwrap().metadata.deletion_timestamp =
                Some(serde_json::from_value(json!("2026-10-19T00:00:00Z")).unwrap());
            (
                200,
                json!({"apiVersion":"v1","kind":"Status","status":"Success"}),
            )
        }
        "PATCH" => {
            assert_eq!(body["metadata"]["uid"], "exact-task-uid");
            assert_eq!(body["metadata"]["resourceVersion"], "1");
            let pod = state.pod.as_mut().unwrap();
            pod.metadata.finalizers =
                Some(serde_json::from_value(body["metadata"]["finalizers"].clone()).unwrap());
            assert!(pod.metadata.finalizers.as_ref().unwrap().is_empty());
            let reply = serde_json::to_value(&*pod).unwrap();
            state.pod = None;
            state.order.push("finalizer_removed");
            (200, reply)
        }
        _ => panic!("unexpected API method {method}"),
    };
    Ok(response(code, reply))
}

async fn publish_and_validate_terminal(
    bootstrap: &EvalBootstrap,
    writer: &WriterIdentity,
    sealed: &aiperf::kube::deployment::terminal::SealedControllerRun,
    delivery_failed: bool,
) {
    let published = Arc::new(Mutex::new(Vec::<Value>::new()));
    let observed = published.clone();
    let namespace = bootstrap.slot.control_namespace.name.clone();
    let service = service_fn(move |request: Request<Body>| {
        let observed = observed.clone();
        let namespace = namespace.clone();
        async move {
            assert_eq!(request.method(), "POST");
            assert_eq!(
                request.uri().path(),
                format!("/api/v1/namespaces/{namespace}/configmaps")
            );
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let mut map: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(map["immutable"], true);
            let receipt: Value =
                serde_json::from_str(map["data"]["receipt.json"].as_str().unwrap()).unwrap();
            let suffix = if receipt["schema"] == "aiperf.eval.result-receipt/1" {
                "result"
            } else {
                "release"
            };
            map["metadata"]["uid"] = json!(format!("published-{suffix}-uid"));
            observed.lock().unwrap().push(map.clone());
            Ok::<_, Infallible>(response(201, map))
        }
    });
    let publisher = aiperf::kube::deployment::receipts::ReceiptPublisher::new(
        Client::new(service, "unused-default"),
        bootstrap.clone(),
        writer.clone(),
    )
    .unwrap();
    let (entered, pending) = oneshot::channel();
    let (finish, delivery) = oneshot::channel();
    let clock: Rc<dyn aiperf_core::clock::Clock> = aiperf_core::clock::RealClock::new();
    let mut publishing = Box::pin(publisher.terminal_for_probe(
        sealed.result.as_ref().unwrap(),
        sealed.release.as_ref(),
        &clock,
        async {
            entered.send(()).unwrap();
            delivery.await.unwrap();
            if delivery_failed { Err(()) } else { Ok(()) }
        },
    ));
    tokio::select! {
        _ = pending => {},
        _ = &mut publishing => panic!("publication must wait for public delivery"),
    }
    {
        let maps = published.lock().unwrap();
        assert_eq!(maps.len(), 1, "release must not revoke a pending uploader");
        assert_eq!(maps[0]["metadata"]["uid"], "published-result-uid");
    }
    finish.send(()).unwrap();
    assert_eq!(publishing.await.unwrap().is_err(), delivery_failed);
    let resource = json!({
        "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfEval",
        "metadata":{
            "name":bootstrap.eval.name, "namespace":bootstrap.submission_namespace,
            "uid":bootstrap.eval.uid, "generation":1, "creationTimestamp":"2026-10-19T00:00:00Z",
        },
        "spec":bootstrap.spec,
    });
    let maps = published.lock().unwrap();
    assert_eq!(maps.len(), 2);
    for (kind, map) in [("result", &maps[0]), ("release", &maps[1])] {
        assert_eq!(map["metadata"]["uid"], format!("published-{kind}-uid"));
        let request = json!({
            "resource":resource, "slotSha256":bootstrap.spec.runtime.slot.sha256,
            "specSha256":bootstrap.spec_sha256, "writer":writer, "expectedKind":kind,
            "receiptObject":{
                "name":map["metadata"]["name"],"namespace":bootstrap.slot.control_namespace.name,"uid":map["metadata"]["uid"],
            },
            "receiptJson":map["data"]["receipt.json"],
        });
        let input = serde_json::to_vec(&request).unwrap();
        let output = aiperf::kube::deployment::validation::validate_receipt_bytes(&input).unwrap();
        let response: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(
            response["sourceSha256"],
            format!("{:x}", Sha256::digest(&input))
        );
        assert_eq!(response["validated"]["kind"], kind);
        let produced: Value =
            serde_json::from_str(map["data"]["receipt.json"].as_str().unwrap()).unwrap();
        assert_eq!(response["validated"]["receipt"], produced);
    }
}

async fn prepared_suite_terminal(is_cancelled_case: bool) {
    let root = tempfile::tempdir().unwrap();
    let run = root.path().join("run");
    let lifetime = Arc::new(WorkerLifetime);
    let mut api = ApiFixture::new(run.clone(), &lifetime, is_cancelled_case);
    let (bootstrap, inputs) = fixture_with_endpoint(&api.endpoint);
    let prepared = PreparedControllerEvalRun::prepare(
        bootstrap.clone(),
        inputs,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let custody = Arc::new(
        KubernetesRunCustody::for_fresh_client(
            api.client.clone(),
            "fixture-cluster",
            bootstrap.slot.workload_namespace.name.clone(),
            bootstrap.slot.workload_namespace.uid.clone(),
        )
        .unwrap(),
    );
    let admission =
        Arc::new(aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&run).unwrap());
    let mut services = prepared.services(custody.clone()).unwrap();
    services.admission = Some(admission.clone());
    let clock: Rc<dyn aiperf_core::clock::Clock> = aiperf_core::clock::RealClock::new();
    let pause_writer = aiperf::kube::deployment::pause::PauseWriter::new().unwrap();
    let pauses = Arc::new(pause_writer.reader().unwrap());
    services.budget_pauses = Some(pauses.clone());
    services.endpoint_secrets = Some(Arc::new(
        aiperf::kube::deployment::credentials::ControllerModelSecrets::load(&[], root.path())
            .unwrap(),
    ));
    services.live = Some(lifetime.clone());
    let writer = WriterIdentity {
        epoch: bootstrap.writer_epoch,
        pod_uid: "fixture-controller-uid".into(),
    };
    let cancellation = api.cancel.take().unwrap();
    let sealed = tokio::task::LocalSet::new()
        .run_until(
            aiperf::kube::deployment::terminal::ControllerRun {
                root: &run,
                bootstrap: &bootstrap,
                writer: writer.clone(),
                custody,
                admission,
                clock,
                pauses,
            }
            .drive(prepared.run(&run, services), async move {
                if is_cancelled_case {
                    cancellation.await.unwrap();
                } else {
                    std::future::pending::<()>().await;
                }
            }),
        )
        .await
        .unwrap();
    api.finish();
    assert_eq!(sealed.exit_code, 0);
    publish_and_validate_terminal(&bootstrap, &writer, &sealed, is_cancelled_case).await;
    let result = sealed.result.unwrap().receipt(&writer).unwrap();
    let release = sealed.release.unwrap().receipt(&writer).unwrap();
    assert_eq!(
        result.disposition,
        if is_cancelled_case {
            ResultDisposition::Cancelled
        } else {
            ResultDisposition::Completed
        }
    );
    assert_eq!(result.coverage.requested, 1);
    assert_eq!(result.coverage.scored, 0);
    assert_eq!(result.coverage.excluded, u64::from(!is_cancelled_case));
    assert_eq!(result.coverage.no_terminal, u64::from(is_cancelled_case));
    assert_eq!(result.cleanup_unresolved, 0);
    assert_eq!(release.pending_creates, 0);
    assert_eq!(release.unresolved_resources, 0);
    assert_eq!(release.released_resources, 1);
    let journal: Vec<Value> = std::fs::read_to_string(run.join("journal.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        journal
            .iter()
            .filter(|row| row["event"]["kind"] == "trial_started")
            .count(),
        1
    );
    assert_eq!(
        journal
            .iter()
            .filter(|row| row["event"]["kind"] == "trial_finished")
            .count(),
        usize::from(!is_cancelled_case)
    );
    assert_eq!(
        journal
            .iter()
            .filter(|row| row["event"]["kind"] == "closed")
            .count(),
        usize::from(!is_cancelled_case)
    );
    let custody_bytes = std::fs::read(run.join("task-custody.jsonl")).unwrap();
    let result_bytes = std::fs::read(run.join("detached/result-seal.json")).unwrap();
    let raw_result: Value = serde_json::from_slice(&result_bytes).unwrap();
    assert_eq!(
        raw_result["custody"]["journal"]["sha256"],
        format!("{:x}", Sha256::digest(&custody_bytes))
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&result_bytes)),
        result.seal_sha256
    );
    let release_bytes = std::fs::read(run.join("detached/release-seal.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&release_bytes)),
        release.release_manifest_sha256
    );
    let manifest = std::fs::read(run.join(format!(
        "public/generations/{}.json",
        result.report.generation
    )))
    .unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&manifest)),
        result.report.manifest_sha256
    );
    let state = api.state.lock().unwrap();
    assert!(state.pod.is_none());
    assert_eq!(
        state
            .requests
            .iter()
            .filter(|(method, _, _)| method == "POST")
            .count(),
        1
    );
    if is_cancelled_case {
        assert_eq!(
            state.order,
            [
                "cleanup_blocked",
                "cleanup_released",
                "finalizer_removed",
                "absence_observed",
                "snapshot"
            ]
        );
        assert!(
            String::from_utf8(custody_bytes)
                .unwrap()
                .contains("Released")
        );
    } else {
        assert_eq!(state.order, ["snapshot"]);
        let results = std::fs::read_to_string(run.join("results.jsonl")).unwrap();
        let row: Value = serde_json::from_str(results.trim()).unwrap();
        assert_eq!(row["classification"]["reason"], "admission_refused");
        assert!(
            String::from_utf8(custody_bytes)
                .unwrap()
                .contains("Rejected")
        );
    }
}

struct PreparationLifetime(Arc<std::sync::atomic::AtomicBool>);
impl Drop for PreparationLifetime {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_acquisition_drops_complete_future_before_real_release_only_publication() {
    for mode in [
        "before-first-poll",
        "simultaneously-ready",
        "pending-acquisition",
    ] {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let (bootstrap, inputs) = fixture();
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let lifetime = PreparationLifetime(dropped.clone());
        let observed = dropped.clone();
        let namespace = bootstrap.slot.workload_namespace.clone();
        let requests = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let recorded = requests.clone();
        let observed_root = root.clone();
        let client = Client::new(
            service_fn(move |request: Request<Body>| {
                let observed = observed.clone();
                let namespace = namespace.clone();
                let recorded = recorded.clone();
                let root = observed_root.clone();
                async move {
                    assert!(
                        observed.load(Ordering::SeqCst),
                        "custody preceded preparation drop"
                    );
                    let method = request.method().to_string();
                    let path = request.uri().path().to_owned();
                    if method == "GET" {
                        assert_eq!(path, format!("/api/v1/namespaces/{}", namespace.name));
                        assert_unsealed(&root);
                        recorded.lock().unwrap().push((method, Value::Null));
                        return Ok::<_, Infallible>(response(
                            200,
                            json!({
                                "apiVersion":"v1", "kind":"Namespace",
                                "metadata":{"name":namespace.name,"uid":namespace.uid},
                            }),
                        ));
                    }
                    assert_eq!(method, "POST");
                    assert!(path.ends_with("/configmaps"));
                    assert!(!root.join("detached/result-seal.json").exists());
                    assert!(root.join("detached/release-seal.json").exists());
                    let bytes = request.into_body().collect().await.unwrap().to_bytes();
                    let mut map: Value = serde_json::from_slice(&bytes).unwrap();
                    let receipt: Value =
                        serde_json::from_str(map["data"]["receipt.json"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(receipt["schema"], "aiperf.eval.release-receipt/1");
                    assert!(receipt.get("report").is_none());
                    assert!(receipt.get("coverage").is_none());
                    map["metadata"]["uid"] = json!("release-object-uid");
                    recorded.lock().unwrap().push((method, map.clone()));
                    Ok(response(201, map))
                }
            }),
            "unused-default",
        );
        let custody = Arc::new(
            KubernetesRunCustody::for_fresh_client(
                client.clone(),
                "fixture-cluster",
                bootstrap.slot.workload_namespace.name.clone(),
                bootstrap.slot.workload_namespace.uid.clone(),
            )
            .unwrap(),
        );
        let admission = Arc::new(
            aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap(),
        );
        let pauses = aiperf::kube::deployment::pause::PauseWriter::new().unwrap();
        let pauses = Arc::new(pauses.reader().unwrap());
        let clock: Rc<dyn aiperf_core::clock::Clock> = aiperf_core::clock::RealClock::new();
        let writer = WriterIdentity {
            epoch: bootstrap.writer_epoch,
            pod_uid: "fixture-controller-uid".into(),
        };
        let polls = Arc::new(AtomicUsize::new(0));
        let polled = polls.clone();
        let (started, pending) = oneshot::channel();
        let suite = async move {
            let _lifetime = lifetime;
            let _inputs = inputs;
            polled.fetch_add(1, Ordering::SeqCst);
            let _ = started.send(());
            if mode == "simultaneously-ready" {
                return Err(EngineError::Preparation);
            }
            std::future::pending::<Result<aiperf_eval::runs::scheduler::EvalRunOutcome, EngineError>>()
                .await
        };
        let sealed = aiperf::kube::deployment::terminal::ControllerRun {
            root: &root,
            bootstrap: &bootstrap,
            writer: writer.clone(),
            custody,
            admission,
            clock: clock.clone(),
            pauses,
        }
        .drive(suite, async move {
            if mode == "pending-acquisition" {
                pending.await.unwrap();
            }
        })
        .await
        .unwrap();
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(
            polls.load(Ordering::SeqCst),
            usize::from(mode == "pending-acquisition")
        );
        assert_eq!(sealed.exit_code, 0);
        assert!(sealed.result.is_none());
        let release = sealed.release.unwrap();
        let publisher = aiperf::kube::deployment::receipts::ReceiptPublisher::new(
            client,
            bootstrap.clone(),
            writer.clone(),
        )
        .unwrap();
        aiperf_core::clock::timeout(&clock, 10_000_000_000, publisher.release(&release))
            .await
            .unwrap()
            .unwrap();
        for absent in [
            "plan.json",
            "journal.jsonl",
            "results.jsonl",
            "report.json",
            "public",
            "detached/result-seal.json",
        ] {
            assert!(!root.join(absent).exists(), "fabricated {absent}");
        }
        let requests = requests.lock().unwrap();
        let publications: Vec<_> = requests
            .iter()
            .filter(|(method, _)| method == "POST")
            .collect();
        assert_eq!(publications.len(), 1);
        let map = &publications[0].1;
        let resource = json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfEval",
            "metadata":{"name":bootstrap.eval.name,"namespace":bootstrap.submission_namespace,"uid":bootstrap.eval.uid,"generation":1,"creationTimestamp":"2026-10-19T00:00:00Z"},
            "spec":bootstrap.spec,
        });
        let input = serde_json::to_vec(&json!({
            "resource":resource,"slotSha256":bootstrap.spec.runtime.slot.sha256,
            "specSha256":bootstrap.spec_sha256,"writer":writer,"expectedKind":"release",
            "receiptObject":{"name":map["metadata"]["name"],"namespace":bootstrap.slot.control_namespace.name,"uid":map["metadata"]["uid"]},
            "receiptJson":map["data"]["receipt.json"],
        })).unwrap();
        let output = aiperf::kube::deployment::validation::validate_receipt_bytes(&input).unwrap();
        let output: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(output["validated"]["kind"], "release");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_during_source_initialization_retains_the_original_binding() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("run");
    let (bootstrap, inputs) = fixture();
    let prepared =
        PreparedControllerEvalRun::prepare(bootstrap.clone(), inputs, Default::default()).unwrap();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let lifetime = PreparationLifetime(dropped.clone());
    let observed = dropped.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let reads = calls.clone();
    let before = Arc::new(Mutex::new(Vec::new()));
    let prefix = before.clone();
    let observed_root = root.clone();
    let (cancel, cancelled) = oneshot::channel();
    let cancel = Arc::new(Mutex::new(Some(cancel)));
    let namespace = bootstrap.slot.workload_namespace.clone();
    let client = Client::new(
        service_fn(move |request: Request<Body>| {
            let observed = observed.clone();
            let calls = calls.clone();
            let before = before.clone();
            let root = observed_root.clone();
            let cancel = cancel.clone();
            let namespace = namespace.clone();
            async move {
                assert_eq!(request.method(), "GET");
                assert_eq!(
                    request.uri().path(),
                    format!("/api/v1/namespaces/{}", namespace.name)
                );
                let count = calls.fetch_add(1, Ordering::SeqCst) + 1;
                if count <= 2 {
                    assert!(!observed.load(Ordering::SeqCst));
                    if count == 2 {
                        *before.lock().unwrap() =
                            std::fs::read(root.join("task-custody.jsonl")).unwrap();
                        assert!(!root.join("journal.jsonl").exists());
                        cancel.lock().unwrap().take().unwrap().send(()).unwrap();
                        return std::future::pending::<Result<Response<Full<Bytes>>, Infallible>>()
                            .await;
                    }
                } else {
                    assert!(observed.load(Ordering::SeqCst));
                    assert_unsealed(&root);
                    drop(RunDirLock::acquire(&root).unwrap());
                }
                Ok(response(
                    200,
                    json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":namespace.name,"uid":namespace.uid}}),
                ))
            }
        }),
        "unused-default",
    );
    let custody = Arc::new(
        KubernetesRunCustody::for_fresh_client(
            client,
            "fixture-cluster",
            bootstrap.slot.workload_namespace.name.clone(),
            bootstrap.slot.workload_namespace.uid.clone(),
        )
        .unwrap(),
    );
    let admission =
        Arc::new(aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap());
    let mut services = prepared.services(custody.clone()).unwrap();
    services.admission = Some(admission.clone());
    let pauses = aiperf::kube::deployment::pause::PauseWriter::new().unwrap();
    let pauses = Arc::new(pauses.reader().unwrap());
    services.budget_pauses = Some(pauses.clone());
    services.endpoint_secrets = Some(Arc::new(
        aiperf::kube::deployment::credentials::ControllerModelSecrets::load(&[], parent.path())
            .unwrap(),
    ));
    let suite = async {
        let _lifetime = lifetime;
        prepared.run(&root, services).await
    };
    let writer = WriterIdentity {
        epoch: bootstrap.writer_epoch,
        pod_uid: "fixture-controller-uid".into(),
    };
    let sealed = aiperf::kube::deployment::terminal::ControllerRun {
        root: &root,
        bootstrap: &bootstrap,
        writer,
        custody,
        admission,
        clock: aiperf_core::clock::RealClock::new(),
        pauses,
    }
    .drive(suite, async {
        cancelled.await.unwrap();
    })
    .await
    .unwrap();
    assert!(dropped.load(Ordering::SeqCst));
    assert!(sealed.result.is_none());
    assert!(sealed.release.is_some());
    assert!(reads.load(Ordering::SeqCst) >= 4);
    assert!(!prefix.lock().unwrap().is_empty());
    assert!(
        std::fs::read(root.join("task-custody.jsonl"))
            .unwrap()
            .starts_with(&prefix.lock().unwrap())
    );
    assert!(!root.join("journal.jsonl").exists());
    assert!(!root.join("public").exists());
}

#[tokio::test(flavor = "current_thread")]
async fn uncertain_preparation_or_lost_admission_never_downgrades_to_release_only() {
    for mode in [
        "preexisting-root",
        "namespace-replaced",
        "namespace-unavailable",
        "opening-collision",
        "admitted-journal-lost",
    ] {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        if mode == "preexisting-root" {
            std::fs::create_dir(&root).unwrap();
        }
        let (bootstrap, inputs) = fixture();
        let prepared =
            PreparedControllerEvalRun::prepare(bootstrap.clone(), inputs, Default::default())
                .unwrap();
        let namespace = bootstrap.slot.workload_namespace.clone();
        let reads = Arc::new(AtomicUsize::new(0));
        let calls = reads.clone();
        let observed_root = root.clone();
        let client = Client::new(
            service_fn(move |request: Request<Body>| {
                let namespace = namespace.clone();
                let calls = calls.clone();
                let root = observed_root.clone();
                async move {
                    assert_eq!(request.method(), "GET");
                    assert_eq!(
                        request.uri().path(),
                        format!("/api/v1/namespaces/{}", namespace.name)
                    );
                    let count = calls.fetch_add(1, Ordering::SeqCst) + 1;
                    if mode == "namespace-unavailable" {
                        return Ok::<_, Infallible>(response(503, status(503)));
                    }
                    if mode == "opening-collision" && count == 2 {
                        std::fs::write(root.join("journal.jsonl"), b"partial").unwrap();
                    }
                    let uid = if mode == "namespace-replaced" {
                        "replacement-namespace".to_owned()
                    } else {
                        namespace.uid
                    };
                    Ok(response(
                        200,
                        json!({"apiVersion":"v1","kind":"Namespace","metadata":{"name":namespace.name,"uid":uid}}),
                    ))
                }
            }),
            "unused-default",
        );
        let custody = Arc::new(
            KubernetesRunCustody::for_fresh_client(
                client,
                "fixture-cluster",
                bootstrap.slot.workload_namespace.name.clone(),
                bootstrap.slot.workload_namespace.uid.clone(),
            )
            .unwrap(),
        );
        let admission = Arc::new(
            aiperf_eval::runs::scheduler::admission::EvalRunAdmission::new(&root).unwrap(),
        );
        let mut services = prepared.services(custody.clone()).unwrap();
        services.admission = Some(admission.clone());
        let pauses = aiperf::kube::deployment::pause::PauseWriter::new().unwrap();
        let pauses = Arc::new(pauses.reader().unwrap());
        services.budget_pauses = Some(pauses.clone());
        services.endpoint_secrets = Some(Arc::new(
            aiperf::kube::deployment::credentials::ControllerModelSecrets::load(&[], parent.path())
                .unwrap(),
        ));
        if mode == "admitted-journal-lost" {
            services.hooks.crash_after_record = Some(0);
        }
        let suite = async {
            let result = prepared.run(&root, services).await;
            if mode == "admitted-journal-lost" {
                assert_eq!(
                    admission.state().unwrap(),
                    aiperf_eval::runs::scheduler::admission::EvalRunAdmissionState::Admitted
                );
                std::fs::remove_file(root.join("journal.jsonl")).unwrap();
            }
            result
        };
        let outcome = aiperf::kube::deployment::terminal::ControllerRun {
            root: &root,
            bootstrap: &bootstrap,
            writer: WriterIdentity {
                epoch: bootstrap.writer_epoch,
                pod_uid: "fixture-controller-uid".into(),
            },
            custody,
            admission: admission.clone(),
            clock: aiperf_core::clock::RealClock::new(),
            pauses,
        }
        .drive(suite, async {
            if matches!(mode, "opening-collision" | "admitted-journal-lost") {
                std::future::pending::<()>().await;
            }
        })
        .await;
        assert!(matches!(outcome, Err(EngineError::Terminal)), "{mode}");
        assert_unsealed(&root);
        assert!(!root.join("public").exists());
        if mode == "preexisting-root" {
            assert_eq!(reads.load(Ordering::SeqCst), 0);
        }
        if mode == "opening-collision" {
            assert_eq!(
                std::fs::read(root.join("journal.jsonl")).unwrap(),
                b"partial"
            );
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn completed_prepared_suite_seals_real_admission_exclusion_after_join() {
    prepared_suite_terminal(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_prepared_suite_joins_cleanup_before_unlocked_snapshot_and_seals() {
    prepared_suite_terminal(true).await;
}
