// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The lifecycle handlers against the fake apiserver: the cancel flow's flag
//! semantics, the completion hand-off's controller shutdown, and the
//! phase-transition indexer.

use std::{cell::RefCell, pin::Pin, rc::Rc};

use aiperf_kube::operator::engine::cancellation::CancellationRegistry;
use aiperf_kube::operator::engine::{
    error::HandlerError,
    events::PostingSettings,
    fetch_client::{
        FetchError, ResultsFetchClient, ResultsFetchClients, ResultsList, install_fetch_clients,
        uninstall_fetch_clients,
    },
    handler::HandlerKind,
};
use aiperf_kube::operator::handlers::{HandlerContext, lifecycle};
use serde_json::{Value, json};

use crate::operator_handlers_integration::{fake_kube::FakeKube, harness};

/// Real process-signal transition: a provider polls Ctrl-C and succeeds, then
/// startup parks on a rejected namespace claim. The watchdog is an independent
/// OS thread, so a missing signal consumer cannot hang this isolated test.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn operator_sigint_after_provider_success_cancels_startup_retries() {
    use std::os::unix::ffi::OsStrExt as _;
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::operator_sigint_after_provider_success_cancels_startup_retries"
        ),
        &[
            ("KUBERNETES_SERVICE_HOST", None),
            ("KUBERNETES_SERVICE_PORT", None),
            ("AIPERF_OPERATOR_ID", Some("team-a")),
            ("AIPERF_METRICS_PORT", Some("0")),
            ("AIPERF_ADMISSION_WEBHOOK_ENABLED", Some("false")),
            ("HTTP_PROXY", None),
            ("http_proxy", None),
            ("HTTPS_PROXY", None),
            ("https_proxy", None),
            ("ALL_PROXY", None),
            ("all_proxy", None),
        ],
    ) {
        return;
    }
    let (finished, waiting) = channel();
    let watchdog = std::thread::spawn(move || {
        if matches!(
            waiting.recv_timeout(Duration::from_secs(30)),
            Err(RecvTimeoutError::Timeout)
        ) {
            eprintln!("operator SIGINT transition exceeded the independent test watchdog");
            std::process::exit(124);
        }
    });
    let root = tempfile::tempdir().expect("operator fixture");
    let marker = root.path().join("provider-started");
    let release = root.path().join("provider-release");
    let fifo = std::ffi::CString::new(release.as_os_str().as_bytes()).expect("FIFO path");
    // SAFETY: this isolated test owns the new path under its private tempdir.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let fake = FakeKube::start().await;
    let lease_path = "/apis/coordination.k8s.io/v1/namespaces/team-a/leases";
    fake.reply_persistent(
        Some("POST"),
        Some(lease_path),
        403,
        json!({"apiVersion":"v1", "kind":"Status", "status":"Failure", "reason":"Forbidden", "code":403}),
    );
    let kubeconfig = root.path().join("config.json");
    let config = json!({
        "apiVersion":"v1", "kind":"Config", "current-context":"fixture",
        "clusters":[{"name":"fixture", "cluster":{"server":fake.url()}}],
        "contexts":[{"name":"fixture", "context":{"cluster":"fixture", "user":"fixture", "namespace":"team-a"}}],
        "users":[{"name":"fixture", "user":{"exec":{
            "apiVersion":"client.authentication.k8s.io/v1", "interactiveMode":"Never",
            "command":"/bin/sh", "args":["-c",
                ": > \"$1\"; read -r release < \"$2\"; printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"fixture-token\"}}'",
                "aiperf-signal-provider", marker, release],
        }}}],
    });
    std::fs::write(
        &kubeconfig,
        serde_json::to_vec(&config).expect("kubeconfig"),
    )
    .expect("write kubeconfig");
    let results = root.path().join("results");
    // SAFETY: this is the single-test isolated child, before client/provider
    // construction; the watchdog thread only waits on its private channel.
    unsafe {
        std::env::set_var("KUBECONFIG", &kubeconfig);
        std::env::set_var("AIPERF_RESULTS_DIR", &results);
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let argv = vec![
                "aiperf".to_owned(),
                "--kube-operator".to_owned(),
                "--namespace=team-a".to_owned(),
            ];
            let run = tokio::task::spawn_local(async move {
                aiperf_kube::operator::handlers::run::run_operator(&argv).await
            });
            while !marker.exists() {
                assert!(
                    !run.is_finished(),
                    "provider must reach the controlled execution boundary"
                );
                tokio::task::yield_now().await;
            }
            // The shell cannot complete until this release, so the provider's
            // transfer select has yielded and polled its own Ctrl-C future.
            tokio::fs::write(&release, b"continue\n")
                .await
                .expect("release provider");
            while !aiperf_kube::runs_index::catalog_is_complete(&results) {
                assert!(
                    !run.is_finished(),
                    "a retryable startup claim stays in process"
                );
                tokio::task::yield_now().await;
            }
            assert!(fake.trace().iter().any(|(method, path, code)| {
                method == "POST" && path.split('?').next() == Some(lease_path) && *code == 403
            }));
            // SAFETY: signal only this isolated test process, never the test parent.
            assert_eq!(
                unsafe { libc::kill(std::process::id() as libc::pid_t, libc::SIGINT) },
                0
            );
            assert_eq!(
                run.await.expect("operator task").expect("signal cleanup"),
                0
            );
            assert_eq!(
                fake.requests()
                    .iter()
                    .filter(|request| {
                        request.method == "POST"
                            && request.path.split('?').next() == Some(lease_path)
                    })
                    .count(),
                1,
                "SIGINT must cancel the pending retry rather than waiting for another claim attempt"
            );
        })
        .await;
    finished.send(()).expect("stop watchdog");
    watchdog.join().expect("watchdog thread");
}

const NS: &str = "bench-prod";
const JOB: &str = "j1";
const JOBSET: &str = "aiperf-j1";
const UID: &str = "b0c9d2f4-7a18-4e63-9c05-1d8f3a6b2e47";
const CREATION_TS: &str = "2024-04-25T17:02:03Z";

fn job_body() -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
        "metadata": {
            "name": JOB, "namespace": NS, "uid": UID,
            "creationTimestamp": CREATION_TS, "generation": 7, "resourceVersion": "11",
        },
        "spec": {
            "cancel": true,
            "benchmark": {
                "models": {"items": [{"name": "meta-llama/Llama-3-8B"}]},
                "endpoint": {"urls": ["http://vllm.prod.svc:8000"]},
            },
        },
        "status": {
            "phase": "Running", "jobId": JOB, "jobSetName": JOBSET,
            "workers": {"ready": 4, "total": 4},
            "startTime": "2024-04-25T17:02:03Z",
        },
    })
}

// A bad explicit resolver tier fails deterministically even when the test host
// has a real aiperf installed. Environment changes stay in an isolated child.
fn resolution_test_in_child(test: &str) -> bool {
    let root = tempfile::tempdir().expect("resolver fixture");
    let missing = root.path().join("missing-aiperf");
    aiperf_test_support::isolation::ran_in_child(
        test,
        &[("AIPERF_EXEC_BIN", Some(missing.to_str().unwrap()))],
    )
}

#[allow(clippy::arc_with_non_send_sync)] // HandlerContext is LocalSet-bound.
fn resolving_context(fake: &FakeKube, root: &std::path::Path) -> HandlerContext {
    let base = harness::context(fake.client(), root);
    HandlerContext::new(
        base.client().clone(),
        base.clock().clone(),
        std::sync::Arc::new(base.config().clone()),
        std::sync::Arc::new(base.manifest().clone()),
        root.to_owned(),
        base.index_handle(),
        base.cancellation_handle(),
        None,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn job_binary_resolution_failure_is_permanent_and_terminal() {
    if resolution_test_in_child(concat!(
        module_path!(),
        "::",
        stringify!(job_binary_resolution_failure_is_permanent_and_terminal)
    )) {
        return;
    }
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().unwrap();
        let ctx = resolving_context(&fake, root.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = job_body();
        body["spec"]["cancel"] = json!(false);
        let (args, patch) = harness::args(
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Create),
            body,
            None,
            None,
            &events.sink,
            ctx.clock(),
            None,
        );
        let result = aiperf_kube::operator::handlers::create::on_create(&ctx, args).await;
        assert!(
            matches!(result, Err(HandlerError::Permanent { .. })),
            "{result:?}"
        );
        let status = patch.borrow().overlay["status"].clone();
        assert_eq!(status["phase"], "Failed");
        assert!(
            status["error"]
                .as_str()
                .unwrap()
                .contains("native aiperf execution binary")
        );
        assert!(status["completionTime"].as_str().is_some());
        harness::settle().await;
        let failed: Vec<_> = events
            .posted()
            .into_iter()
            .filter(|event| event["reason"] == "Failed")
            .collect();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0]["type"], "Warning");
        assert!(fake.requests().is_empty());
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn sweep_binary_resolution_failure_uses_default_backoff() {
    if resolution_test_in_child(concat!(
        module_path!(),
        "::",
        stringify!(sweep_binary_resolution_failure_uses_default_backoff)
    )) {
        return;
    }
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let root = tempfile::tempdir().unwrap();
        let ctx = resolving_context(&fake, root.path());
        let events = harness::Events::start(ctx.clock());
        let mut body = job_body();
        body["kind"] = json!("AIPerfSweep");
        body["spec"] =
            json!({"image": "registry.example/aiperf:latest", "benchmark": {}, "sweep": {}});
        let (args, patch) = harness::args(
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Create),
            body,
            None,
            None,
            &events.sink,
            ctx.clock(),
            None,
        );
        let result = aiperf_kube::operator::handlers::sweep::on_create(&ctx, args).await;
        assert!(
            matches!(result, Err(HandlerError::Unexpected { .. })),
            "{result:?}"
        );
        let now = ctx.clock().now_utc_ns();
        let outcome = aiperf_kube::operator::engine::progress::outcome_of(
            result,
            &aiperf_kube::operator::engine::progress::HandlerState::from_scratch(now, None),
            None,
            None,
            aiperf_kube::operator::engine::error::DEFAULT_HANDLER_BACKOFF,
            aiperf_kube::operator::engine::registry::ErrorsMode::Temporary,
            now,
        );
        assert_eq!(outcome.delay, Some(std::time::Duration::from_secs(60)));
        assert!(!outcome.final_);
        assert!(patch.borrow().is_empty());
        harness::settle().await;
        assert!(events.posted().is_empty());
        assert!(fake.requests().is_empty());
    })
    .await;
}

fn owned_jobset(uid: &str) -> Value {
    json!({
        "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
        "metadata": {"name": JOBSET, "uid": "jobset-uid-1",
                     "ownerReferences": [{
                         "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                         "name": JOB, "uid": uid, "controller": true,
                     }]},
    })
}

fn seed(fake: &FakeKube, body: &Value) {
    use sha2::{Digest as _, Sha256};

    let uid = body["metadata"]["uid"].as_str().expect("fixture uid");
    let generation = body["metadata"]["generation"]
        .as_i64()
        .expect("fixture generation");
    let run = json!({
        "kind": "aiperf.controller-projection",
        "version": 1,
        "projection": {
            "run": {"cfg": {"artifacts": {"export_stem": null}}},
            "slots": [],
        },
    })
    .to_string();
    let digest = format!("sha256:{:x}", Sha256::digest(run.as_bytes()));
    let cm = aiperf_kube::operator::objects::config_map::run_config_config_map(
        JOB,
        NS,
        uid,
        generation,
        &digest,
        &digest,
        &run,
        &aiperf_kube::operator::handlers::create::aiperfjob_owner_reference(JOB, uid),
    )
    .expect("run ConfigMap");
    fake.insert(
        "",
        "v1",
        "configmaps",
        NS,
        &aiperf_kube::operator::objects::names::config_map_name(JOB),
        cm,
    );
    fake.insert(
        "aiperf.nvidia.com",
        "v1alpha1",
        "aiperfjobs",
        NS,
        JOB,
        body.clone(),
    );
    fake.insert(
        "jobset.x-k8s.io",
        "v1alpha2",
        "jobsets",
        NS,
        JOBSET,
        owned_jobset(uid),
    );
}

fn epoch_of(body: &Value) -> String {
    aiperf_results::results_layout::epoch_key_from_body(body).expect("epoch")
}

fn key() -> String {
    CancellationRegistry::job_key(NS, JOB, Some(UID))
}

async fn call(
    ctx: &HandlerContext,
    events: &harness::Events,
    body: Value,
    kind: HandlerKind,
    handler: impl AsyncFn(
        &HandlerContext,
        aiperf_kube::operator::engine::handler::HandlerArgs,
    ) -> aiperf_kube::operator::engine::handler::HandlerOutcome,
) -> (
    aiperf_kube::operator::engine::handler::HandlerOutcome,
    Rc<RefCell<aiperf_kube::operator::engine::patch::Patch>>,
) {
    let (args, patch) = harness::args(kind, body, None, None, &events.sink, ctx.clock(), None);
    (handler(ctx, args).await, patch)
}

/// A scripted fetch client recording its shutdown calls.
struct ScriptedClient {
    metrics: Option<Value>,
    files: Vec<(String, Vec<u8>)>,
    shutdowns: Rc<RefCell<Vec<String>>>,
    shutdown_result: Result<bool, String>,
}

impl ResultsFetchClient for ScriptedClient {
    fn get_metrics<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Value>, FetchError>> + 'a>> {
        let metrics = self.metrics.clone();
        Box::pin(async move { Ok(metrics) })
    }

    fn get_results_list<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ResultsList, FetchError>> + 'a>> {
        Box::pin(async move { Ok(None) })
    }

    fn download_all_results<'a>(
        &'a self,
        _host: &'a str,
        dest_dir: &'a std::path::Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, FetchError>> + 'a>> {
        let files = self.files.clone();
        Box::pin(async move {
            std::fs::create_dir_all(dest_dir).expect("mkdir");
            let mut names = Vec::new();
            for (name, bytes) in files {
                std::fs::write(dest_dir.join(&name), &bytes).expect("write");
                names.push(name);
            }
            Ok(names)
        })
    }

    fn get_progress<'a>(
        &'a self,
        _host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Value, FetchError>> + 'a>> {
        Box::pin(async move { Ok(json!({"phases": {}})) })
    }

    fn send_shutdown<'a>(
        &'a self,
        host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, FetchError>> + 'a>> {
        let recorded = Rc::clone(&self.shutdowns);
        let result = self.shutdown_result.clone();
        Box::pin(async move {
            recorded.borrow_mut().push(host.to_owned());
            result.map_err(FetchError::from)
        })
    }
}

/// A scripted cache recording its closes.
struct ScriptedCache {
    client: Rc<ScriptedClient>,
    closes: Rc<RefCell<Vec<String>>>,
}

impl ScriptedCache {
    fn install(client: ScriptedClient) -> Rc<RefCell<Vec<String>>> {
        let closes = Rc::new(RefCell::new(Vec::new()));
        install_fetch_clients(Rc::new(Self {
            client: Rc::new(client),
            closes: Rc::clone(&closes),
        }));
        closes
    }
}

impl ResultsFetchClients for ScriptedCache {
    fn acquire<'a>(
        &'a self,
        _key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Rc<dyn ResultsFetchClient>> + 'a>> {
        let client: Rc<dyn ResultsFetchClient> = self.client.clone();
        Box::pin(async move { client })
    }

    fn release<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async {})
    }

    fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
        let client: Rc<dyn ResultsFetchClient> = self.client.clone();
        client
    }

    fn close<'a>(&'a self, key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        let closes = Rc::clone(&self.closes);
        Box::pin(async move {
            closes.borrow_mut().push(key.to_owned());
        })
    }
}

/// Read back the handler's live fenced status writes without replaying an
/// engine overlay that the watch-driven failure path does not use.
#[tokio::test(flavor = "current_thread")]
async fn failed_shutdown_conditions_persist_over_the_apiserver_wire() {
    harness::run_local(async {
        for delivered in [true, false] {
            let fake = FakeKube::start().await;
            let root = tempfile::tempdir().unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let clock = aiperf_kube::operator::engine::clock::EngineClock::simulated(sim.clone(), 1_714_064_523_000_000_000).unwrap();
            let config = aiperf_kube::operator::config::OperatorConfig::from_map(&std::collections::BTreeMap::from([
                ("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned()),
            ])).unwrap();
            #[allow(clippy::arc_with_non_send_sync)]
            let ctx = HandlerContext::new(fake.client(), clock,
                std::sync::Arc::new(config),
                std::sync::Arc::new(aiperf_kube::operator::objects::environment::ManifestEnvironment::default()),
                root.path().to_owned(),
                std::sync::Arc::new(aiperf_kube::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).unwrap()),
                Rc::new(CancellationRegistry::new(200)), None);
            let mut body = job_body();
            body["spec"]["cancel"] = json!(false);
            body["status"]["controllerFailure"] = json!("executor failed");
            let prior_error = "Controller terminated: reason=OOMKilled exit_code=137; preflight=Passed";
            if !delivered {
                // A JobSet observer won the Failed phase before the field watch.
                body["status"]["phase"] = json!("Failed");
                body["status"]["error"] = json!(prior_error);
                // A negative reason without a completed claim is not done.
                body["status"]["conditions"] = json!([{"type":"ResultsAvailable","status":"False","reason":"ResultsUnrecoverable"}]);
            }
            seed(&fake, &body);
            let shutdowns = Rc::new(RefCell::new(Vec::new()));
            ScriptedCache::install(ScriptedClient { metrics: None, files: Vec::new(),
                shutdowns: shutdowns.clone(), shutdown_result: Ok(delivered) });
            let (args, patch) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Resume), body,
                None, None, &aiperf_kube::operator::engine::events::EventSink::detached(), ctx.clock(), None);
            let handler = aiperf_kube::operator::handlers::monitor::handle_controller_failure_event(&ctx, args);
            tokio::pin!(handler);
            if delivered {
                let delivery_seen = async {
                    while shutdowns.borrow().is_empty() { tokio::task::yield_now().await; }
                };
                tokio::select! {
                    result = &mut handler => panic!("accepted delivery must enter virtual grace: {result:?}"),
                    () = delivery_seen => {},
                }
                sim.advance_to(5_000_000_000);
            }
            handler.await.unwrap();
            assert_eq!(shutdowns.borrow().len(), 1);
            assert_eq!(ctx.clock().now_ns(), if delivered { 5_000_000_000 } else { 0 },
                "unacknowledged delivery must not wait for exit grace");
            let resource = kube::api::ApiResource::from_gvk_with_plural(
                &kube::core::GroupVersionKind::gvk("aiperf.nvidia.com", "v1alpha1", "AIPerfJob"), "aiperfjobs");
            let api: kube::Api<kube::api::DynamicObject> = kube::Api::namespaced_with(fake.client(), NS, &resource);
            assert!(patch.borrow().is_empty(), "watch-driven failure commits live, not through the engine overlay");
            let requests = fake.requests();
            let status_path = format!("/apis/aiperf.nvidia.com/v1alpha1/namespaces/{NS}/aiperfjobs/{JOB}/status");
            let status_writes = requests.iter().filter(|request|
                request.method == "PATCH" && request.path.split('?').next() == Some(status_path.as_str())
            ).collect::<Vec<_>>();
            assert!(!status_writes.is_empty(), "the handler must persist status over the wire");
            for request in &status_writes {
                let operations = request.body.as_array().expect("live status writes use JSON Patch, not a null status merge");
                assert!(operations.contains(&json!({"op":"test", "path":"/metadata/uid", "value":UID})));
                for path in ["/metadata/resourceVersion", "/status/phase"] {
                    assert!(operations.iter().any(|operation| operation["op"] == "test" && operation["path"] == path),
                        "live status write must fence {path}: {operations:?}");
                }
            }
            if delivered {
                assert!(status_writes.iter().any(|request| request.body.as_array().unwrap().iter().any(|operation|
                    operation["op"] == "add" && operation["path"] == "/status/phase" && operation["value"] == "Failed"
                )), "the handler must write Failed before harvesting");
            }
            let stored = serde_json::to_value(api.get(JOB).await.unwrap()).unwrap();
            assert_eq!(stored["status"]["phase"], "Failed");
            let condition = stored["status"]["conditions"].as_array().unwrap().iter()
                .find(|entry| entry["type"] == "WorkersStopped").unwrap();
            assert_eq!(condition["status"], "Unknown");
            assert_eq!(condition["reason"], if delivered { "ShutdownDeliveredExitUnconfirmed" } else { "ShutdownUnacknowledged" });
            let message = condition["message"].as_str().unwrap();
            assert!(message.contains("controller") && message.contains("exit unconfirmed"));
            if !delivered { assert_eq!(stored["status"]["error"], prior_error); }
            let results = stored["status"]["conditions"].as_array().unwrap().iter()
                .find(|entry| entry["type"] == "ResultsAvailable").unwrap();
            assert_eq!(results["status"], "False");
            assert_eq!(results["reason"], "ResultsUnrecoverable");
            assert!(stored["metadata"]["annotations"].get("aiperf.nvidia.com/completion-claimed").is_some());
            let error_before = stored["status"]["error"].clone();
            let time_before = stored["status"]["completionTime"].clone();
            let now_before = ctx.clock().now_ns();
            let patches_before = fake.requests().iter().filter(|request| request.method == "PATCH").count();
            let (resume_args, resume_patch) = harness::args(
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Resume), stored,
                None, None, &aiperf_kube::operator::engine::events::EventSink::detached(), ctx.clock(), None);
            let resume = aiperf_kube::operator::handlers::monitor::handle_controller_failure_event(&ctx, resume_args);
            tokio::pin!(resume);
            tokio::select! {
                result = &mut resume => result.unwrap(),
                () = async { while shutdowns.borrow().len() == 1 { tokio::task::yield_now().await; } } =>
                    panic!("historical unrecoverable failure must not repeat shutdown on resume"),
            };
            assert_eq!(shutdowns.borrow().len(), 1);
            assert_eq!(ctx.clock().now_ns(), now_before);
            assert!(resume_patch.borrow().is_empty(), "negative-result resume must not re-salvage or rewrite status");
            assert_eq!(fake.requests().iter().filter(|request| request.method == "PATCH").count(), patches_before);
            let resumed = serde_json::to_value(api.get(JOB).await.unwrap()).unwrap();
            assert_eq!(resumed["status"]["error"], error_before);
            assert_eq!(resumed["status"]["completionTime"], time_before);
            assert!(!fake.requests().iter().any(|request| request.method == "DELETE"));
            uninstall_fetch_clients();
        }
    }).await;
}

fn success_client() -> ScriptedClient {
    ScriptedClient {
        metrics: Some(json!({
            "metrics": {"request_count": {"avg": 8192.0, "unit": "requests"},
                        "error_request_count": {"avg": 0.0, "unit": "requests"}},
            "input_config": {},
            "start_time": "2024-04-25T17:02:03Z", "end_time": "2024-04-25T17:12:03Z",
        })),
        files: vec![(
            "profile_export_aiperf.json".to_owned(),
            serde_json::to_vec(&json!({
                "metrics": {"request_count": {"avg": 8192.0}},
                "input_config": {},
                "start_time": "2024-04-25T17:02:03Z", "end_time": "2024-04-25T17:12:03Z",
            }))
            .expect("json"),
        )],
        shutdowns: Rc::new(RefCell::new(Vec::new())),
        shutdown_result: Ok(true),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_commits_cancellation_end_to_end() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());

        let (outcome, patch) = call(
            &ctx,
            &events,
            body.clone(),
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_cancel,
        )
        .await;
        outcome.expect("the cancel commits");

        // The JobSet was deleted with the UID precondition.
        assert!(
            fake.requests()
                .iter()
                .any(|request| request.method == "DELETE"
                    && request.path.starts_with(
                        "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-j1"
                    )),
            "the JobSet delete ran: {:?}",
            fake.requests()
        );
        // The staged patch terminalizes the phase and acknowledges the spec.
        let overlay = patch.borrow().overlay.clone();
        assert_eq!(overlay["status"]["phase"], json!("Cancelled"));
        assert_eq!(overlay["status"]["currentPhase"], Value::Null);
        assert_eq!(overlay["status"]["subPhase"], Value::Null);
        assert_eq!(overlay["status"]["observedGeneration"], json!(7));
        assert!(
            overlay["status"]["completionTime"].is_string(),
            "completionTime is stamped"
        );
        assert!(
            overlay["status"].get("error").is_none(),
            "on_cancel does not touch status.error (only the repair path clears it)"
        );
        // The cancel intent is durable in the job directory for this run.
        let epoch = epoch_of(&body);
        let run_path = aiperf_results::results_layout::run_dir(tmp.path(), NS, JOB, &epoch);
        assert!(
            aiperf_results::results_layout::has_cancel_intent(&run_path).expect("intent read"),
            "the cancel intent is committed at {}/.aiperf_cancelled_{}.json",
            aiperf_results::results_layout::job_dir(tmp.path(), NS, JOB).display(),
            epoch
        );
        // The flag stays armed and the cached client was closed.
        assert!(ctx.cancellation().is_requested(&key()));
        assert_eq!(closes.borrow().as_slice(), &[key()]);
        // The event is a Warning, matching the oracle's event posting.
        harness::settle().await;
        let posted = events.posted();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["type"], json!("Warning"));
        assert_eq!(posted[0]["reason"], json!("Cancelled"));
        assert_eq!(posted[0]["message"], json!("Benchmark j1 was cancelled"));
        uninstall_fetch_clients();
    })
    .await;
}

async fn assert_cancel_and_index_without_results_io(
    ctx: &HandlerContext,
    fake: &FakeKube,
    body: Value,
) {
    let events = harness::Events::start(ctx.clock());
    let closes = ScriptedCache::install(success_client());
    let job_id = body["status"]["jobId"].as_str().unwrap();
    let epoch = epoch_of(&body);
    let update = HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update);

    // Exercise the intent-read refusal too, not just the Cancelled write path.
    let mut completed = body.clone();
    completed["status"]["phase"] = json!("Completed");
    completed["status"]["runEpoch"] = json!(epoch);
    seed(fake, &completed);
    let (outcome, patch) = call(
        ctx,
        &events,
        completed,
        update,
        lifecycle::record_phase_transition,
    )
    .await;
    outcome.expect("the phase callback is best effort");
    assert!(
        patch.borrow().is_empty(),
        "no cancellation repair without proof"
    );
    let completed_row = ctx.index().get_run(NS, job_id, &epoch).unwrap();
    if job_id == JOB {
        assert_eq!(completed_row.unwrap().phase, "Completed");
    } else {
        assert!(
            completed_row.is_none(),
            "a mismatched status.jobId must not name another index row"
        );
    }

    let (outcome, patch) = call(ctx, &events, body.clone(), update, lifecycle::on_cancel).await;
    outcome.expect("results-tree refusal does not gate cancellation");
    assert!(
        fake.get(&(
            "jobset.x-k8s.io".into(),
            "v1alpha2".into(),
            "jobsets".into(),
            NS.into(),
            JOBSET.into(),
        ))
        .is_none(),
        "the workload was deleted"
    );
    let ops = {
        let patch = patch.borrow();
        assert_eq!(patch.overlay["status"]["phase"], "Cancelled");
        assert_eq!(patch.fence_uid.as_deref(), Some(UID));
        aiperf_kube::operator::engine::patch::Patch::fenced_merge_ops(&body, &patch.overlay, UID)
    };
    assert_eq!(
        ops[0],
        json!({"op": "test", "path": "/metadata/uid", "value": UID})
    );
    let resource = kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("aiperf.nvidia.com", "v1alpha1", "AIPerfJob"),
        "aiperfjobs",
    );
    let api: kube::Api<kube::api::DynamicObject> =
        kube::Api::namespaced_with(fake.client(), NS, &resource);
    let wire_patch: json_patch::Patch = serde_json::from_value(json!(ops)).unwrap();
    let cancelled = api
        .patch_status(
            JOB,
            &kube::api::PatchParams::default(),
            &kube::api::Patch::<Value>::Json(wire_patch),
        )
        .await
        .expect("the UID-fenced status patch lands");
    let cancelled = serde_json::to_value(cancelled).unwrap();
    assert_eq!(cancelled["status"]["phase"], "Cancelled");
    assert!(cancelled["status"]["completionTime"].is_string());
    assert_eq!(cancelled["status"]["observedGeneration"], 7);
    let (outcome, _) = call(
        ctx,
        &events,
        cancelled,
        update,
        lifecycle::record_phase_transition,
    )
    .await;
    outcome.expect("the cancelled phase is indexed despite results-tree refusal");
    let cancelled_row = ctx.index().get_run(NS, job_id, &epoch).unwrap();
    if job_id == JOB {
        assert_eq!(cancelled_row.unwrap().phase, "Cancelled");
    } else {
        assert!(
            cancelled_row.is_none(),
            "invalid index identity never suppresses CR cancellation"
        );
    }
    let key = CancellationRegistry::job_key(NS, job_id, Some(UID));
    assert!(ctx.cancellation().is_requested(&key));
    assert_eq!(closes.borrow().as_slice(), &[key]);
    uninstall_fetch_clients();
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_survives_mismatched_job_id_without_indexing_another_job() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let mut body = job_body();
        body["status"]["jobId"] = json!("other-job");
        seed(&fake, &body);
        let tmp = tempfile::tempdir().unwrap();
        let ctx = harness::context(fake.client(), tmp.path());
        assert_cancel_and_index_without_results_io(&ctx, &fake, body).await;
        assert!(
            !tmp.path().join(NS).exists(),
            "neither job's results tree was touched"
        );
    })
    .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn on_cancel_and_phase_index_survive_symlinked_results_ancestor() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        let tmp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join(NS)).unwrap();
        std::os::unix::fs::symlink(outside.path(), tmp.path().join(NS).join(JOB)).unwrap();
        let ctx = harness::context(fake.client(), tmp.path());
        assert_cancel_and_index_without_results_io(&ctx, &fake, body).await;
        assert_eq!(
            std::fs::read_dir(outside.path()).unwrap().count(),
            0,
            "the no-follow fence still refuses all marker I/O"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_abandoned_delete_revokes_the_flag_and_stages_nothing() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            NS,
            JOB,
            body.clone(),
        );
        // A foreign same-name JobSet: the owner uid belongs to a replacement.
        fake.insert(
            "jobset.x-k8s.io",
            "v1alpha2",
            "jobsets",
            NS,
            JOBSET,
            owned_jobset("someone-else"),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());

        let (outcome, patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_cancel,
        )
        .await;
        outcome.expect("the abandoned cancel records success");

        assert!(patch.borrow().is_empty(), "nothing is staged");
        assert!(
            !ctx.cancellation().is_requested(&key()),
            "the flag is revoked so the CR is not stranded"
        );
        assert_eq!(
            closes.borrow().as_slice(),
            &[key()],
            "abandon closes the client"
        );
        harness::settle().await;
        assert!(events.posted().is_empty(), "no Cancelled event");
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_transient_delete_failure_retries_with_the_flag_armed() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        fake.reply(
            Some("DELETE"),
            Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-j1"),
            500,
            json!({"kind": "Status", "reason": "InternalError"}),
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());

        let (outcome, patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_cancel,
        )
        .await;
        let Err(HandlerError::Temporary { delay, .. }) = outcome else {
            panic!("a transient delete failure retries: {outcome:?}");
        };
        assert_eq!(delay, Some(std::time::Duration::from_secs(15)));
        assert!(
            patch.borrow().is_empty(),
            "nothing staged before the delete"
        );
        assert!(
            ctx.cancellation().is_requested(&key()),
            "the flag stays armed for the retry"
        );
        assert_eq!(closes.borrow().as_slice(), &[key()]);
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_gates_on_a_falsy_cancel_and_a_terminal_phase() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        for (label, cancel, phase) in [
            ("cancel false", json!(false), json!("Running")),
            ("already completed", json!(true), json!("Completed")),
            ("already failed", json!(true), json!("Failed")),
            // `Phase` is a CaseInsensitiveStrEnum: a lowercase status is
            // terminal too.
            (
                "already cancelled (lowercase)",
                json!(true),
                json!("cancelled"),
            ),
        ] {
            let mut body = job_body();
            body["spec"]["cancel"] = cancel;
            body["status"]["phase"] = phase;
            seed(&fake, &body);
            let (outcome, patch) = call(
                &ctx,
                &events,
                body,
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                lifecycle::on_cancel,
            )
            .await;
            outcome.expect("no-op path");
            let overlay = patch.borrow().overlay.clone();
            assert_eq!(
                overlay["status"].get("phase"),
                None,
                "{label}: never terminalized"
            );
            assert_eq!(
                overlay["status"]["observedGeneration"],
                json!(7),
                "{label}: the generation is still acknowledged"
            );
        }
        // Nothing called the apiserver but the identity re-reads.
        assert!(
            fake.requests()
                .iter()
                .all(|request| request.method == "GET"),
            "no deletes: {:?}",
            fake.requests()
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_marker_failure_does_not_gate_status() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        // An unreadable intent still fails closed for disk I/O, but must not
        // prevent terminal status after the workload has been deleted.
        let epoch = epoch_of(&body);
        let job_dir = aiperf_results::results_layout::job_dir(tmp.path(), NS, JOB);
        std::fs::create_dir_all(&job_dir).expect("job dir");
        std::fs::write(
            job_dir.join(format!(".aiperf_cancelled_{epoch}.json")),
            b"corrupt",
        )
        .expect("bad intent");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        let closes = ScriptedCache::install(success_client());
        let (outcome, patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_cancel,
        )
        .await;
        outcome.expect("disk failure does not gate cancellation");
        assert_eq!(patch.borrow().overlay["status"]["phase"], "Cancelled");
        assert_eq!(
            std::fs::read(job_dir.join(format!(".aiperf_cancelled_{epoch}.json"))).unwrap(),
            b"corrupt"
        );
        assert!(ctx.cancellation().is_requested(&key()));
        assert_eq!(closes.borrow().as_slice(), &[key()]);
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_cancel_honors_a_string_run_epoch() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let mut body = job_body();
        // `str(run_epoch)` accepts a string verbatim.
        body["status"]["runEpoch"] = json!("1714069323");
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());

        let (outcome, _patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_cancel,
        )
        .await;
        outcome.expect("the cancel commits");

        let run_path = aiperf_results::results_layout::run_dir(tmp.path(), NS, JOB, "1714069323");
        assert!(
            aiperf_results::results_layout::has_cancel_intent(&run_path).expect("intent read"),
            "the intent lands in the string epoch's run directory"
        );
        assert_eq!(closes.borrow().as_slice(), &[key()]);
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_benchmark_complete_gates_before_any_claim() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());

        // Terminal phase: return before the claim.
        let mut body = job_body();
        body["status"]["phase"] = json!("Completed");
        call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_benchmark_complete,
        )
        .await
        .0
        .expect("terminal skip");

        // An EMPTY jobSetName is falsy in Python (`if not jobset_name`) and
        // short-circuits too — before any identity work or claim attempt.
        let mut body = job_body();
        body["status"]["jobSetName"] = json!("");
        call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_benchmark_complete,
        )
        .await
        .0
        .expect("empty jobSetName skips");

        // A requested cancellation skips the claim entirely.
        ctx.cancellation().request(&key());
        let body = job_body();
        call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_benchmark_complete,
        )
        .await
        .0
        .expect("cancellation skips the claim");

        assert!(
            !fake
                .requests()
                .iter()
                .any(|request| request.method == "PATCH"),
            "no completion claim was attempted: {:?}",
            fake.requests()
        );
        assert!(closes.borrow().is_empty());
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_benchmark_complete_completes_and_shuts_down_the_controller() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let client = success_client();
        let shutdowns = Rc::clone(&client.shutdowns);
        let closes = ScriptedCache::install(client);

        let (outcome, patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::on_benchmark_complete,
        )
        .await;
        outcome.expect("the completion commits");

        // Completion landed and the spec was acknowledged.
        let overlay = patch.borrow().overlay.clone();
        assert_eq!(overlay["status"]["phase"], json!("Completed"));
        assert_eq!(overlay["status"]["observedGeneration"], json!(7));
        // The controller got exactly one shutdown on its own DNS name, and
        // the cached client was closed afterwards.
        assert_eq!(
            shutdowns.borrow().as_slice(),
            &["aiperf-j1-controller-0-0.aiperf-j1.bench-prod.svc.cluster.local".to_owned()]
        );
        assert_eq!(closes.borrow().as_slice(), &[key()]);
        // The JobSet is gone and the Completed event fired.
        assert!(
            fake.requests()
                .iter()
                .any(|request| request.method == "DELETE"),
            "the successful completion deletes the JobSet"
        );
        harness::settle().await;
        assert!(
            events
                .posted()
                .iter()
                .any(|event| event["reason"] == json!("Completed")),
            "the Completed event posted: {:?}",
            events.posted()
        );
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_shutdown_posts_the_warning_event_and_never_fails() {
    harness::run_local(async {
        // Distinct uids per case: a won claim latches this thread's registry,
        // and the second case must win its own claim to reach the shutdown.
        for (label, shutdown_result, uid) in [
            ("request rejected", Ok(false), UID),
            (
                "timeout",
                Err("request timed out".to_owned()),
                "uid-timeout",
            ),
        ] {
            let fake = FakeKube::start().await;
            let mut body = job_body();
            body["metadata"]["uid"] = json!(uid);
            seed(&fake, &body);
            let tmp = tempfile::tempdir().expect("tmp");
            let ctx = harness::context(fake.client(), tmp.path());
            let events = harness::Events::start(ctx.clock());
            let mut client = success_client();
            client.shutdown_result = shutdown_result;
            let closes = ScriptedCache::install(client);

            let (outcome, _patch) = call(
                &ctx,
                &events,
                body,
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                lifecycle::on_benchmark_complete,
            )
            .await;
            outcome.expect("a shutdown failure never fails the completion");

            harness::settle().await;
            let posted = events.posted();
            let shutdown_event = posted
                .iter()
                .find(|event| event["reason"] == json!("ShutdownSignalFailed"))
                .unwrap_or_else(|| panic!("{label}: the warning event posted: {posted:?}"));
            assert_eq!(shutdown_event["type"], json!("Warning"), "{label}");
            assert!(
                shutdown_event["message"]
                    .as_str()
                    .expect("message")
                    .starts_with(
                        "Failed to send shutdown to controller at aiperf-j1-controller-0-0."
                    ),
                "{label}: {}",
                shutdown_event["message"]
            );
            assert_eq!(
                closes.borrow().as_slice(),
                &[CancellationRegistry::job_key(NS, JOB, Some(uid))],
                "{label}"
            );
            uninstall_fetch_clients();
        }
    })
    .await;
}

/// `ShutdownSignalFailed` posts through kopf's raw `event` entrypoint,
/// whose gate is `settings.posting.enabled` ONLY — the posting level is
/// never consulted.
#[tokio::test(flavor = "current_thread")]
async fn shutdown_signal_failed_follows_the_raw_kopf_event_gate() {
    harness::run_local(async {
        // Distinct uids per case: a won claim latches this thread's registry,
        // and each case must win its own claim to reach the shutdown.
        for (label, settings, expect_posted, uid) in [
            (
                "posting.enabled=false suppresses kopf.event",
                PostingSettings {
                    enabled: false,
                    ..PostingSettings::default()
                },
                false,
                "uid-gate-disabled",
            ),
            (
                "posting.level=ERROR still posts via kopf.event",
                PostingSettings {
                    post_normal: false,
                    post_warning: false,
                    ..PostingSettings::default()
                },
                true,
                "uid-gate-level",
            ),
        ] {
            let fake = FakeKube::start().await;
            let mut body = job_body();
            body["metadata"]["uid"] = json!(uid);
            seed(&fake, &body);
            let tmp = tempfile::tempdir().expect("tmp");
            let ctx = harness::context(fake.client(), tmp.path());
            let events = harness::Events::start_with_settings(ctx.clock(), settings);
            let mut client = success_client();
            client.shutdown_result = Err("request timed out".to_owned());
            ScriptedCache::install(client);

            let (outcome, _patch) = call(
                &ctx,
                &events,
                body,
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                lifecycle::on_benchmark_complete,
            )
            .await;
            outcome.expect("a shutdown failure never fails the completion");

            harness::settle().await;
            let posted = events.posted();
            assert_eq!(
                posted
                    .iter()
                    .any(|event| event["reason"] == json!("ShutdownSignalFailed")),
                expect_posted,
                "{label}: {posted:?}"
            );
            uninstall_fetch_clients();
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn record_phase_transition_indexes_a_nonterminal_phase_with_an_epoch() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let mut body = job_body();
        // A string epoch is present, so a Running transition IS mirrored
        // (only `run_epoch is None and not terminal`
        // returns early).
        body["status"]["phase"] = json!("Running");
        body["status"]["runEpoch"] = json!("1714069323");
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        let (outcome, _patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::record_phase_transition,
        )
        .await;
        outcome.expect("the mirror runs");

        let row = ctx
            .index()
            .get_run(NS, JOB, "1714069323")
            .expect("row read")
            .expect("the string-epoch transition is indexed");
        assert_eq!(row.phase, "Running");
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn record_phase_transition_repairs_a_cancelled_race() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        let mut live = body.clone();
        live["metadata"]["resourceVersion"] = json!("49");
        live["status"]["runEpoch"] = json!(epoch_of(&body));
        let foreign =
            json!({"type":"ForeignCondition","status":"True","opaque":{"preserve":[1,2]}});
        live["status"]["conditions"] = json!([foreign.clone()]);
        seed(&fake, &live);
        let tmp = tempfile::tempdir().expect("tmp");
        let epoch = epoch_of(&body);
        // The durable cancel intent for this run is on disk.
        let job_dir = aiperf_results::results_layout::job_dir(tmp.path(), NS, JOB);
        std::fs::create_dir_all(&job_dir).expect("job dir");
        std::fs::write(
            job_dir.join(format!(".aiperf_cancelled_{epoch}.json")),
            br#"{"cancelled":true}"#,
        )
        .expect("intent");

        let mut completed = body.clone();
        completed["status"]["phase"] = json!("Completed");
        completed["status"]["runEpoch"] = json!(epoch.parse::<i64>().expect("epoch int"));
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());

        let (outcome, patch) = call(
            &ctx,
            &events,
            completed,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::record_phase_transition,
        )
        .await;
        outcome.expect("the repair commits");

        assert_eq!(patch.borrow().fence_uid.as_deref(), Some(UID));
        let overlay = patch.borrow().overlay.clone();
        assert!(overlay.pointer("/metadata/resourceVersion").is_none());
        assert_eq!(overlay["status"]["phase"], json!("Cancelled"));
        assert_eq!(overlay["status"]["error"], Value::Null, "the error clears");
        let conditions = overlay["status"]["conditions"]
            .as_array()
            .expect("conditions");
        assert!(
            conditions.contains(&foreign),
            "live foreign condition survives the repair: {conditions:?}"
        );
        let ops =
            aiperf_kube::operator::engine::patch::Patch::fenced_merge_ops(&live, &overlay, UID);
        assert_eq!(ops[1]["value"], "49");
        let ops: json_patch::Patch = serde_json::from_value(json!(ops)).unwrap();
        let mut replacement = live.clone();
        replacement["metadata"]["uid"] = json!("replacement");
        let before = replacement.clone();
        assert!(json_patch::patch(&mut replacement, &ops).is_err());
        assert_eq!(replacement, before);
        assert!(
            conditions
                .iter()
                .any(|c| c["type"] == json!("Complete") && c["status"] == json!("False")),
            "Complete=False/JobCancelled: {conditions:?}"
        );
        assert!(
            ctx.index()
                .list_runs_for_job(NS, JOB)
                .expect("rows")
                .is_empty(),
            "the repair returns before the index mirror"
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn acknowledge_timeout_update_stamps_the_generation() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let (outcome, patch) = call(
            &ctx,
            &events,
            job_body(),
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::acknowledge_timeout_update,
        )
        .await;
        outcome.expect("ack");
        assert_eq!(
            patch.borrow().overlay["status"]["observedGeneration"],
            json!(7)
        );
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_delete_arms_cancellation_closes_the_client_and_drops_the_index() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let body = job_body();
        seed(&fake, &body);
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());
        // Even the explicit owned JobSet deletion must leave harvested bytes
        // alone; only the results retention policy owns that storage.
        let archive =
            aiperf_results::results_layout::run_dir(tmp.path(), NS, JOB, &epoch_of(&body));
        std::fs::create_dir_all(&archive).expect("archive");
        std::fs::write(archive.join("metrics.json"), b"{\"requests\":42}").expect("artifact");
        // An index row for this job must not outlive the CR.
        ctx.index()
            .upsert_run_created(NS, JOB, &epoch_of(&body), &json!({}))
            .expect("index row");

        let (outcome, patch) = call(
            &ctx,
            &events,
            body.clone(),
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Delete),
            lifecycle::on_delete,
        )
        .await;
        outcome.expect("the delete succeeds");
        assert_eq!(
            std::fs::read(archive.join("metrics.json")).expect("harvested results survive"),
            b"{\"requests\":42}"
        );

        // Cancellation is armed FIRST, so an in-flight monitor or completion
        // short-circuits before the cached client disappears.
        assert!(ctx.cancellation().is_requested(&key()));
        assert_eq!(
            closes.borrow().as_slice(),
            &[key()],
            "the cached progress client is closed for the job key"
        );
        // The owned JobSet is deleted best-effort with the UID precondition.
        let deletes: Vec<_> = fake
            .requests()
            .into_iter()
            .filter(|request| request.method == "DELETE")
            .collect();
        assert_eq!(deletes.len(), 1, "exactly one owned JobSet delete");
        assert!(
            deletes[0].path.starts_with(
                "/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-j1"
            ),
            "the owned JobSet is deleted: {}",
            deletes[0].path
        );
        assert_eq!(
            deletes[0].body.pointer("/preconditions/uid"),
            Some(&json!("jobset-uid-1")),
            "the delete is fenced on the JobSet UID"
        );
        // The index rows are dropped; nothing is staged.
        assert!(
            ctx.index()
                .list_runs_for_job(NS, JOB)
                .expect("rows")
                .is_empty(),
            "the deleted CR's index rows are dropped"
        );
        assert!(patch.borrow().is_empty(), "on_delete publishes no status");
        harness::settle().await;
        assert!(events.posted().is_empty(), "on_delete posts no event");
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn on_delete_skips_the_jobset_delete_without_a_name_or_uid() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let tmp = tempfile::tempdir().expect("tmp");
        let ctx = harness::context(fake.client(), tmp.path());
        let events = harness::Events::start(ctx.clock());
        let closes = ScriptedCache::install(success_client());
        let delete = HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Delete);

        // An empty jobSetName is falsy in Python (`if jobset_name:`): the
        // collection GET is never reached.
        let mut empty_name = job_body();
        empty_name["status"]["jobSetName"] = json!("");
        seed(&fake, &empty_name);
        call(&ctx, &events, empty_name, delete, lifecycle::on_delete)
            .await
            .0
            .expect("the delete still succeeds");

        // Without metadata.uid no child fence is possible.
        let seeded = job_body();
        seed(&fake, &seeded);
        let mut no_uid = seeded.clone();
        no_uid["metadata"].as_object_mut().unwrap().remove("uid");
        call(&ctx, &events, no_uid, delete, lifecycle::on_delete)
            .await
            .0
            .expect("the delete still succeeds");

        assert!(
            !fake
                .requests()
                .iter()
                .any(|request| request.method == "DELETE"),
            "no JobSet delete is attempted on either guard"
        );
        // Cancellation and the client close still run on both paths.
        let uid_key = key();
        let unfenced_key = CancellationRegistry::job_key(NS, JOB, None);
        assert!(ctx.cancellation().is_requested(&uid_key));
        assert!(ctx.cancellation().is_requested(&unfenced_key));
        assert_eq!(closes.borrow().as_slice(), &[uid_key, unfenced_key]);
        uninstall_fetch_clients();
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn phase_index_rejects_replaced_uid_stale_epoch_and_missing_epoch() {
    harness::run_local(async {
        for case in ["replaced", "stale", "missing", "empty", "forged-job"] {
            let fake = FakeKube::start().await;
            let mut callback = job_body();
            callback["status"]["phase"] = json!("Failed");
            callback["status"]["runEpoch"] = json!("1714064523");
            let mut live = callback.clone();
            match case {
                "replaced" => live["metadata"]["uid"] = json!("replacement"),
                "stale" => live["status"]["runEpoch"] = json!("1714064524"),
                "missing" => {
                    live["status"].as_object_mut().unwrap().remove("runEpoch");
                }
                "empty" => live["status"]["runEpoch"] = json!(""),
                "forged-job" => callback["status"]["jobId"] = json!("another-job"),
                _ => unreachable!(),
            }
            seed(&fake, &live);
            let root = tempfile::tempdir().unwrap();
            let ctx = harness::context(fake.client(), root.path());
            let events = harness::Events::start(ctx.clock());
            let (outcome, patch) = call(
                &ctx,
                &events,
                callback,
                HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
                lifecycle::record_phase_transition,
            )
            .await;
            outcome.unwrap();
            assert!(patch.borrow().is_empty(), "{case}");
            assert!(
                ctx.index()
                    .get_run(NS, JOB, "1714064523")
                    .unwrap()
                    .is_none(),
                "{case}"
            );
            assert!(
                ctx.index()
                    .get_run(NS, "another-job", "1714064523")
                    .unwrap()
                    .is_none(),
                "{case}"
            );
        }
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_phase_without_published_epoch_uses_the_live_birth_anchor() {
    harness::run_local(async {
        let fake = FakeKube::start().await;
        let mut body = job_body();
        body["status"]["phase"] = json!("Cancelled");
        let epoch = epoch_of(&body);
        seed(&fake, &body);
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(aiperf_results::results_layout::run_dir(
            root.path(),
            NS,
            JOB,
            &epoch,
        ))
        .unwrap();
        let ctx = harness::context(fake.client(), root.path());
        let events = harness::Events::start(ctx.clock());
        let (outcome, patch) = call(
            &ctx,
            &events,
            body,
            HandlerKind::Cause(aiperf_kube::operator::engine::handler::Reason::Update),
            lifecycle::record_phase_transition,
        )
        .await;
        outcome.unwrap();
        assert!(patch.borrow().is_empty());
        let row = ctx.index().get_run(NS, JOB, &epoch).unwrap().unwrap();
        assert_eq!(row.phase, "Cancelled");
        assert!(row.error.is_none());
    })
    .await;
}
