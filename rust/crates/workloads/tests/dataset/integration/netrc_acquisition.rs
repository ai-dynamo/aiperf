// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ambient `.netrc` credential policy at the production acquisition seams.
//!
//! A hosted acquisition policy must never attach the ambient `.netrc` Basic-auth
//! credential, while the native policy keeps it. Each lane below is driven
//! through its real wiring — the public-dataset builder, the built-in graph
//! adapter resolver, and the remote `--input-file` resolver — against a local
//! origin that records the request headers. Deleting the production override
//! therefore fails here instead of passing a tautological assertion.
//!
//! Every test mutates process-global environment and downloads over a socket,
//! so each runs in a fresh child process through
//! [`aiperf_test_support::isolation::ran_in_child`].

use aiperf_core::endpoints::TokenContextPolicy;
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
use aiperf_workloads::dataset::loader::AcquisitionPolicy;
use aiperf_workloads::hosted::api::HostEnvironment;
use aiperf_workloads::hosted::preparation::acquisition_policy;
use aiperf_workloads::input::dataset_builders::{build_public_dataset, builtin_dataset_formats};
use aiperf_workloads::input::dataset_input::PublicDatasetSpec;
use aiperf_workloads::input::graph_input::{
    BuiltinRunnerGraphInputAdapterResolver, GraphInputAdapterResolver, GraphInputContext,
};
use serde_json::{Value, json, value::RawValue};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

/// The RFC 7617 Basic credential for the `user`/`pass` `.netrc` entry below.
const BASIC_AUTHORIZATION: &str = "Basic dXNlcjpwYXNz";

/// The DAG corpus served on the graph public lane.
const DAG_FIXTURE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/small.dag.jsonl"
));

/// Run `test` in a fresh process with every acquisition-relevant variable
/// cleared, so an inherited value cannot select a different credential or
/// route. Returns `true` in the parent after the child passed.
fn isolated(test: &str) -> bool {
    aiperf_test_support::isolation::ran_in_child(
        test,
        &[
            ("NETRC", None),
            ("AIPERF_HTTP_TRUST_ENV", None),
            ("AIPERF_DATASET_CACHE_DIR", None),
            ("AIPERF_DATASET_ACCEPT_ENCODING", None),
            ("AIPERF_DATASET_REMOTE_CONNECT_TIMEOUT", None),
            ("AIPERF_DATASET_REMOTE_READ_TIMEOUT", None),
            ("AIPERF_DATASET_REMOTE_OFFLINE", None),
            ("AIPERF_DATASET_HF_ROUTE", None),
            ("AIPERF_CACHE_DIR", None),
            ("HF_ENDPOINT", None),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_HUB_OFFLINE", None),
            ("HF_HOME", None),
        ],
    )
}

/// A runtime for one isolated test body. The tests are synchronous so the
/// process-wide environment lock is held by the test frame, never across an
/// await inside the runtime, and the environment is set before this runtime
/// exists and restored only after it is dropped: no blocking-pool thread (DNS,
/// file I/O) can read the environment while it changes.
fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
}

/// One request the local origin received.
#[derive(Debug)]
struct OriginRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
}

impl OriginRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// The response the local origin sends for one request.
struct OriginReply {
    status: u16,
    body: Vec<u8>,
}

impl OriginReply {
    fn ok(body: impl Into<Vec<u8>>) -> Self {
        Self {
            status: 200,
            body: body.into(),
        }
    }

    /// Only the remote `--input-file` lane probes a missing sidecar manifest.
    #[cfg(feature = "remote-datasets")]
    fn not_found() -> Self {
        Self {
            status: 404,
            body: Vec::new(),
        }
    }
}

/// A loopback HTTP origin that records every request head it serves.
struct Origin {
    address: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<OriginRequest>>>,
    shutdown: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl Origin {
    async fn start(
        respond: impl Fn(&OriginRequest) -> OriginReply + Send + Sync + 'static,
    ) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the loopback origin");
        let address = listener.local_addr().expect("origin address");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(Notify::new());
        let served = Arc::clone(&requests);
        let stop = Arc::clone(&shutdown);
        let task = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = stop.notified() => break,
                    accepted = listener.accept() => accepted,
                };
                let Ok((mut socket, _)) = accepted else {
                    break;
                };
                let Ok(request) = read_request_head(&mut socket).await else {
                    continue;
                };
                let reply = respond(&request);
                let status_text = match reply.status {
                    200 => "OK",
                    404 => "Not Found",
                    _ => "Error",
                };
                let mut response = format!(
                    "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    reply.status,
                    status_text,
                    reply.body.len()
                )
                .into_bytes();
                // A HEAD answer advertises the representation length but
                // carries no body.
                if request.method != "HEAD" {
                    response.extend_from_slice(&reply.body);
                }
                served.lock().unwrap().push(request);
                let _ = socket.write_all(&response).await;
                let _ = socket.shutdown().await;
            }
        });
        Self {
            address,
            requests,
            shutdown,
            task,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }

    async fn finish(self) -> Vec<OriginRequest> {
        self.shutdown.notify_one();
        let _ = self.task.await;
        Arc::try_unwrap(self.requests)
            .expect("the origin task released its request log")
            .into_inner()
            .expect("the origin request log is not poisoned")
    }
}

/// Read one request head, bounded so a malformed peer cannot grow the buffer.
async fn read_request_head(socket: &mut tokio::net::TcpStream) -> std::io::Result<OriginRequest> {
    const MAX_HEAD_BYTES: usize = 64 * 1024;
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    loop {
        let read = socket.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.windows(4).any(|window| window == b"\r\n\r\n") || buffer.len() >= MAX_HEAD_BYTES {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buffer);
    let mut lines = text.split("\r\n");
    let mut request_line = lines.next().unwrap_or_default().split_whitespace();
    let method = request_line.next().unwrap_or_default().to_owned();
    let path = request_line.next().unwrap_or_default().to_owned();
    let headers = lines
        .take_while(|line| !line.is_empty())
        .filter_map(|line| {
            line.split_once(':')
                .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        })
        .collect();
    Ok(OriginRequest {
        method,
        path,
        headers,
    })
}

/// The environment every lane under test reads: a matching `.netrc` entry, the
/// operator's `AIPERF_HTTP_TRUST_ENV` opt-in, and a private download cache.
struct CredentialEnvironment {
    _directory: tempfile::TempDir,
    _netrc: EnvVarRestore,
    _trust: EnvVarRestore,
    _cache: EnvVarRestore,
    _hf_route: EnvVarRestore,
}

fn credential_environment() -> CredentialEnvironment {
    let directory = tempfile::tempdir().expect("credential temp dir");
    let netrc = directory.path().join("netrc");
    std::fs::write(&netrc, "machine 127.0.0.1 login user password pass\n")
        .expect("write the .netrc fixture");
    let netrc_restore = EnvVarRestore::set("NETRC", &netrc);
    let trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
    let cache = EnvVarRestore::set(
        "AIPERF_DATASET_CACHE_DIR",
        directory.path().join("dataset-cache"),
    );
    // The public builder parses this before the loader runs; an inherited
    // invalid value would fail for a reason unrelated to the credential.
    let hf_route = EnvVarRestore::unset("AIPERF_DATASET_HF_ROUTE");
    CredentialEnvironment {
        _directory: directory,
        _netrc: netrc_restore,
        _trust: trust,
        _cache: cache,
        _hf_route: hf_route,
    }
}

/// The hosted policy the production hosted seam derives: online acquisition
/// that never attaches the ambient `.netrc` credential.
fn hosted_policy() -> AcquisitionPolicy {
    online_host_policy(None)
}

/// An online hosted policy with an optional host-selected cache root.
///
/// `HostEnvironment` is `#[non_exhaustive]`, so an external suite builds it
/// from [`Default`] and sets the public fields it needs.
fn online_host_policy(cache_dir: Option<std::path::PathBuf>) -> AcquisitionPolicy {
    let mut environment = HostEnvironment::default();
    environment.offline = false;
    environment.cache_dir = cache_dir;
    acquisition_policy(&environment)
}

fn raw(value: Value) -> Box<RawValue> {
    serde_json::value::to_raw_value(&value).expect("raw graph input")
}

fn assert_no_authorization(requests: &[OriginRequest], lane: &str) {
    assert!(
        !requests.is_empty(),
        "{lane}: the lane must reach the origin"
    );
    for request in requests {
        assert!(
            request.header("authorization").is_none(),
            "{lane}: hosted acquisition sent an ambient credential on {} {}: {:?}",
            request.method,
            request.path,
            request.headers
        );
    }
}

fn assert_basic_authorization(requests: &[OriginRequest], lane: &str) {
    assert!(
        !requests.is_empty(),
        "{lane}: the lane must reach the origin"
    );
    assert!(
        requests
            .iter()
            .any(|request| request.header("authorization") == Some(BASIC_AUTHORIZATION)),
        "{lane}: native acquisition must send the ambient credential: {:?}",
        requests
            .iter()
            .map(|request| (&request.method, &request.path, &request.headers))
            .collect::<Vec<_>>()
    );
}

/// A whole-document ShareGPT corpus the public builder composes.
fn sharegpt_origin() -> impl Fn(&OriginRequest) -> OriginReply + Send + Sync + 'static {
    let body =
        br#"{"conversations":[{"from":"human","value":"hi"},{"from":"gpt","value":"hello"}]}"#
            .to_vec();
    move |_| OriginReply::ok(body.clone())
}

/// Build one public ShareGPT dataset from `url` under `acquisition`.
async fn build_sharegpt_dataset(url: &str, acquisition: &AcquisitionPolicy) -> anyhow::Result<()> {
    let registry = builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "mock-model"}]
    }))?;
    let spec: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "netrc-probe",
        "format": "sharegpt",
        "source": {"type": "url", "url": url}
    }))?;
    let tokenizer = TiktokenTokenizer::builtin();
    build_public_dataset(
        &registry,
        &spec,
        &models,
        RngRoot::new(Some(17)),
        &tokenizer,
        false,
        false,
        TokenContextPolicy::None,
        false,
        None,
        None,
        None,
        acquisition,
    )
    .await?;
    Ok(())
}

/// Load one public graph input through the built-in adapter resolver.
async fn load_graph_public(
    format: &str,
    url: String,
    acquisition: AcquisitionPolicy,
) -> anyhow::Result<()> {
    let input = raw(json!({
        "type": "public",
        "name": format!("netrc-{format}"),
        "format": format,
        "sampling": "sequential",
        "source": {"type": "url", "url": url}
    }));
    let resolver = BuiltinRunnerGraphInputAdapterResolver::with_acquisition(acquisition);
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    resolver.load(&input, &context).await?;
    Ok(())
}

/// The recorded WEKA corpus served on the graph public lane.
fn weka_trace_body() -> Vec<u8> {
    let trace = json!({
        "id": "netrc-trace", "models": ["m"],
        "block_size": 16, "hash_id_scope": "global",
        "requests": [
            {"t": 0, "type": "n", "model": "m", "in": 64,
             "out": 16, "hash_ids": [1, 2, 3, 4]},
            {"t": 1, "type": "n", "model": "m", "in": 96,
             "out": 16, "hash_ids": [1, 2, 3, 4, 5, 6]}
        ]
    });
    format!("{trace}\n").into_bytes()
}

// ---------- scheduled public dataset ----------

#[test]
fn hosted_public_dataset_never_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::hosted_public_dataset_never_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let origin = Origin::start(sharegpt_origin()).await;
        let hosted = hosted_policy();
        assert!(
            !hosted.permits_ambient_netrc(),
            "the hosted policy under test is online and forbids ambient credentials"
        );
        build_sharegpt_dataset(&origin.url("/sharegpt.json"), &hosted)
            .await
            .expect("the hosted public dataset lane builds");
        let requests = origin.finish().await;
        assert_no_authorization(&requests, "hosted public dataset");
    });
}

#[test]
fn native_public_dataset_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::native_public_dataset_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let origin = Origin::start(sharegpt_origin()).await;
        let native = AcquisitionPolicy::default();
        assert!(native.permits_ambient_netrc());
        build_sharegpt_dataset(&origin.url("/sharegpt.json"), &native)
            .await
            .expect("the native public dataset lane builds");
        let requests = origin.finish().await;
        assert_basic_authorization(&requests, "native public dataset");
    });
}

// ---------- graph public dataset ----------

#[test]
fn hosted_dag_jsonl_graph_public_dataset_never_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::hosted_dag_jsonl_graph_public_dataset_never_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let body = DAG_FIXTURE.to_vec();
        let origin = Origin::start(move |_| OriginReply::ok(body.clone())).await;
        load_graph_public("dag_jsonl", origin.url("/small.dag.jsonl"), hosted_policy())
            .await
            .expect("the hosted dag_jsonl graph public lane builds");
        let requests = origin.finish().await;
        assert_no_authorization(&requests, "hosted dag_jsonl graph public dataset");
    });
}

#[test]
fn native_dag_jsonl_graph_public_dataset_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::native_dag_jsonl_graph_public_dataset_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let body = DAG_FIXTURE.to_vec();
        let origin = Origin::start(move |_| OriginReply::ok(body.clone())).await;
        load_graph_public(
            "dag_jsonl",
            origin.url("/small.dag.jsonl"),
            AcquisitionPolicy::default(),
        )
        .await
        .expect("the native dag_jsonl graph public lane builds");
        let requests = origin.finish().await;
        assert_basic_authorization(&requests, "native dag_jsonl graph public dataset");
    });
}

#[test]
fn hosted_weka_trace_graph_public_dataset_never_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::hosted_weka_trace_graph_public_dataset_never_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let body = weka_trace_body();
        let origin = Origin::start(move |_| OriginReply::ok(body.clone())).await;
        load_graph_public("weka_trace", origin.url("/trace.jsonl"), hosted_policy())
            .await
            .expect("the hosted weka_trace graph public lane builds");
        let requests = origin.finish().await;
        assert_no_authorization(&requests, "hosted weka_trace graph public dataset");
    });
}

#[test]
fn native_weka_trace_graph_public_dataset_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::native_weka_trace_graph_public_dataset_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let body = weka_trace_body();
        let origin = Origin::start(move |_| OriginReply::ok(body.clone())).await;
        load_graph_public(
            "weka_trace",
            origin.url("/trace.jsonl"),
            AcquisitionPolicy::default(),
        )
        .await
        .expect("the native weka_trace graph public lane builds");
        let requests = origin.finish().await;
        assert_basic_authorization(&requests, "native weka_trace graph public dataset");
    });
}

// ---------- remote `--input-file` ----------

/// The remote lane's origin: a data body, a missing sidecar manifest, and a
/// HEAD answer that advertises the representation length.
#[cfg(feature = "remote-datasets")]
fn remote_origin() -> impl Fn(&OriginRequest) -> OriginReply + Send + Sync + 'static {
    let body = b"{\"conversations\":[{\"from\":\"human\",\"value\":\"hi\"},{\"from\":\"gpt\",\"value\":\"hello\"}]}\n"
        .to_vec();
    move |request| {
        if request.path.ends_with(".aiperf.json") {
            OriginReply::not_found()
        } else {
            OriginReply::ok(body.clone())
        }
    }
}

/// Materialize one remote `--input-file` reference under `acquisition`
/// through the production seam a file dataset takes:
/// `materialize_remote_file_value` builds `RemotePathContext::new` from the
/// policy and runs `materialize_remote_path`, so the credential decision under
/// test is the one the policy actually derives, not a hand-built constraint.
#[cfg(feature = "remote-datasets")]
async fn materialize_remote_input(
    url: &str,
    acquisition: &AcquisitionPolicy,
) -> anyhow::Result<()> {
    let raw = raw(json!({"type": "file", "path": url, "format": "sharegpt"}));
    let (document, provenance) =
        aiperf_workloads::input::dataset_input::materialize_remote_file_value(
            &raw,
            acquisition,
            None,
        )
        .await?;
    // The reference was materialized, not passed through untouched.
    anyhow::ensure!(
        provenance.is_some(),
        "the remote reference left no provenance"
    );
    let local = document
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("the materialized document names no path"))?;
    anyhow::ensure!(
        local != url && std::path::Path::new(local).is_file(),
        "the remote reference was not materialized to a local file: {local}"
    );
    Ok(())
}

#[cfg(feature = "remote-datasets")]
#[test]
fn hosted_remote_input_file_never_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::hosted_remote_input_file_never_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let origin = Origin::start(remote_origin()).await;
        let cache = tempfile::tempdir().expect("remote cache root");
        let hosted = online_host_policy(Some(cache.path().to_path_buf()));
        assert!(!hosted.permits_ambient_netrc());
        materialize_remote_input(&origin.url("/trace.jsonl"), &hosted)
            .await
            .expect("the hosted remote --input-file lane materializes");
        let requests = origin.finish().await;
        assert_no_authorization(&requests, "hosted remote --input-file");
    });
}

#[cfg(feature = "remote-datasets")]
#[test]
fn native_remote_input_file_sends_the_ambient_netrc_credential() {
    if isolated(concat!(
        module_path!(),
        "::native_remote_input_file_sends_the_ambient_netrc_credential"
    )) {
        return;
    }
    let _lock = env_lock();
    let _environment = credential_environment();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(async {
        let origin = Origin::start(remote_origin()).await;
        let cache = tempfile::tempdir().expect("remote cache root");
        // The native policy with a private cache root, so the download cannot be
        // served from (or land in) the ambient cache.
        let native = AcquisitionPolicy::Network {
            hf_endpoint: AcquisitionPolicy::default().hf_endpoint().to_owned(),
            remote_cache_dir: Some(cache.path().to_path_buf()),
            ambient_netrc: true,
        };
        assert!(native.permits_ambient_netrc());
        materialize_remote_input(&origin.url("/trace.jsonl"), &native)
            .await
            .expect("the native remote --input-file lane materializes");
        let requests = origin.finish().await;
        assert_basic_authorization(&requests, "native remote --input-file");
    });
}
