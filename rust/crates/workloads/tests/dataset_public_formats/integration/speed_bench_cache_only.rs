// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-only acquisition never lets a SPEED-Bench resolution reach the network.
//!
//! A pinned SPEED-Bench load whose resolved prompt cache is absent resolves
//! the prompts itself: it reads the pinned placeholder rows, probes the gated
//! source, and fetches every external source the rows name. Under
//! [`AcquisitionPolicy::CacheOnly`] each of those steps must honour the
//! caller's policy, so a cached pinned repository with no resolved cache fails
//! closed instead of fetching.
//!
//! Every network-capable call is observable: the injected fetcher forwards
//! each request (including the hard-coded `huggingface.co` preflight probe and
//! the allow-listed external source hosts) to a loopback origin that counts
//! accepted TCP connections and records every requested URL; `HF_ENDPOINT`
//! points a Hub client at the same origin as a backstop. The negative proof is
//! an origin count of **exactly 0** with no fetcher request at all; the native
//! control runs the same staged repository under the network policy and must
//! request the gated-source probe and the external source through the origin,
//! so each zero is the guard and not an unreachable origin or a step that never
//! needed the network. The cached positive proves the guard leaves a pre-staged
//! resolved cache servable with no network and no credential.
//!
//! Every test mutates process-global environment (`HF_ENDPOINT`, `HF_HOME`,
//! the dataset cache root), so each runs in a fresh child process through
//! [`aiperf_test_support::isolation::ran_in_child`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aiperf_core::config::model::speed_bench::{SPEED_BENCH_DATASET, SPEED_BENCH_REVISION};
use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
use aiperf_workloads::dataset::DatasetFetcher;
use aiperf_workloads::dataset::error::Result as DatasetResult;
use aiperf_workloads::dataset::fetch::HttpDatasetFetcher;
use aiperf_workloads::dataset::huggingface::revision_cache_key;
use aiperf_workloads::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig, RawRow};
use aiperf_workloads::input::dataset_builders::builtin_dataset_formats;
use bytes::Bytes;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

/// The published placeholder prefix (`speed_bench::TURNS_PLACEHOLDER`).
const TURNS_PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";

/// An allow-listed MT-Bench-101 source: resolving its row fetches this URL.
const MTBENCH_URL: &str = "https://raw.githubusercontent.com/mtbench101/mt-bench-101/main/data/subjective/mtbench101.jsonl";

/// A credential the probe and resolution would forward; never a real token.
const TOKEN: &str = "hf_speed_bench_cache_only_canary";

/// Run `test` in a fresh process with every acquisition-relevant variable
/// cleared. Returns `true` in the parent after the child passed.
fn isolated(test: &str) -> bool {
    aiperf_test_support::isolation::ran_in_child(
        test,
        &[
            ("NETRC", None),
            ("AIPERF_HTTP_TRUST_ENV", None),
            ("AIPERF_DATASET_CACHE_DIR", None),
            ("AIPERF_DATASET_ACCEPT_ENCODING", None),
            ("AIPERF_DATASET_HF_ROUTE", None),
            ("AIPERF_SPEEDBENCH_TIMING", None),
            ("AIPERF_CACHE_DIR", None),
            ("HF_ENDPOINT", None),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_HUB_OFFLINE", None),
            ("HF_HOME", None),
        ],
    )
}

/// A multi-threaded runtime for one isolated test body. Tests are synchronous
/// so the process-wide environment lock is never held across an await.
fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("test runtime")
}

/// Request paths the origin answers with `200 OK`: a path containing the
/// fragment gets the body. Every other path is `404 Not Found`.
type Routes = Arc<Mutex<Vec<(String, Vec<u8>)>>>;

/// A loopback HTTP origin that counts every TCP connection it accepts, before
/// reading a byte, and answers from its [`Routes`].
struct Origin {
    address: std::net::SocketAddr,
    accepted: Arc<AtomicUsize>,
    routes: Routes,
    shutdown: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

/// The `200` body for `head`'s request path, if a route matches it.
fn routed_body(routes: &Routes, head: &[u8]) -> Option<Vec<u8>> {
    let request_line = head.split(|byte| *byte == b'\n').next()?;
    let path = std::str::from_utf8(request_line).ok()?.split(' ').nth(1)?;
    routes
        .lock()
        .unwrap()
        .iter()
        .find(|(fragment, _)| path.contains(fragment.as_str()))
        .map(|(_, body)| body.clone())
}

impl Origin {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the loopback origin");
        let address = listener.local_addr().expect("origin address");
        let accepted = Arc::new(AtomicUsize::new(0));
        let routes: Routes = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(Notify::new());
        let counter = Arc::clone(&accepted);
        let served = Arc::clone(&routes);
        let stop = Arc::clone(&shutdown);
        let task = tokio::spawn(async move {
            loop {
                let connection = tokio::select! {
                    _ = stop.notified() => break,
                    connection = listener.accept() => connection,
                };
                let Ok((mut socket, _)) = connection else {
                    break;
                };
                counter.fetch_add(1, Ordering::SeqCst);
                let mut head = Vec::new();
                let mut chunk = [0_u8; 1024];
                while !head.windows(4).any(|window| window == b"\r\n\r\n") && head.len() < 64 * 1024
                {
                    match socket.read(&mut chunk).await {
                        Ok(0) | Err(_) => break,
                        Ok(read) => head.extend_from_slice(&chunk[..read]),
                    }
                }
                let response = match routed_body(&served, &head) {
                    Some(body) => {
                        let mut response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        if !head.starts_with(b"HEAD ") {
                            response.extend_from_slice(&body);
                        }
                        response
                    }
                    None => {
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_vec()
                    }
                };
                let _ = socket.write_all(&response).await;
                let _ = socket.shutdown().await;
            }
        });
        Self {
            address,
            accepted,
            routes,
            shutdown,
            task,
        }
    }

    fn base(&self) -> String {
        format!("http://{}", self.address)
    }

    /// Answer every request whose path contains `fragment` with `body`.
    fn serve(&self, fragment: &str, body: Vec<u8>) {
        self.routes
            .lock()
            .unwrap()
            .push((fragment.to_owned(), body));
    }

    async fn finish(self) -> usize {
        self.shutdown.notify_one();
        let _ = self.task.await;
        self.accepted.load(Ordering::SeqCst)
    }
}

/// The production fetcher behind a redirect: every transport request goes to
/// the counting origin instead of its real host, and every requested URL is
/// recorded. The verified cache is the inner fetcher's own, so a cache-only
/// read of seeded revision metadata needs no transport.
///
/// `allows_hf_hub_streaming` keeps its `false` default, so pinned artifacts
/// download through this fetcher rather than the `hf-hub` client. A cache-only
/// load never reaches either route: it reads the hub cache before any route
/// is selected. The network control needs the recorded fetcher route.
struct OriginFetcher {
    inner: HttpDatasetFetcher,
    origin: String,
    requested: Mutex<Vec<String>>,
}

impl OriginFetcher {
    fn new(cache: &Path, origin: String) -> Arc<Self> {
        Arc::new(Self {
            inner: HttpDatasetFetcher::new(cache),
            origin,
            requested: Mutex::new(Vec::new()),
        })
    }

    fn redirect(&self, url: &str) -> String {
        self.requested.lock().unwrap().push(url.to_owned());
        format!("{}/{}", self.origin, url.replace("://", "/"))
    }

    fn requested(&self) -> Vec<String> {
        self.requested.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl DatasetFetcher for OriginFetcher {
    async fn fetch(
        &self,
        url: &str,
        cache_key: &str,
        bearer_token: Option<&str>,
    ) -> DatasetResult<Bytes> {
        let target = self.redirect(url);
        self.inner.fetch(&target, cache_key, bearer_token).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> DatasetResult<Bytes> {
        let target = self.redirect(url);
        self.inner
            .fetch_uncached(&target, bearer_token, max_response_body_bytes)
            .await
    }

    fn cached_entry(&self, cache_key: &str, limit: u64) -> Option<Bytes> {
        self.inner.cached_entry(cache_key, limit)
    }
}

/// One placeholder row as the published parquet carries it.
fn placeholder_row(question_id: &str, category: &str, source: &str, src_id: &str) -> Value {
    json!({
        "question_id": question_id,
        "category": category,
        "turns": [format!("{TURNS_PLACEHOLDER}\n\nplaceholder for {question_id}")],
        "source": source,
        "src_id": src_id,
    })
}

/// Plant the pinned SPEED-Bench `qualitative` test split in the hub cache with
/// its immutable revision metadata in the fetcher's verified cache under the
/// caller's captured Hub authority: the "pinned repository cached" half of the
/// reported condition. Returns the shard body and the revision metadata, which
/// the origin also serves so a network-policy load gets past the placeholder rows.
fn warm_pinned_repository(
    endpoint: &str,
    hub: &Path,
    fetcher: &HttpDatasetFetcher,
    rows: &[Value],
) -> (Vec<u8>, Vec<u8>) {
    let mut body = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut body, row).unwrap();
        body.push(b'\n');
    }
    let repo = hub.join(format!(
        "datasets--{}",
        SPEED_BENCH_DATASET.replace('/', "--")
    ));
    let shard = repo
        .join("snapshots")
        .join(SPEED_BENCH_REVISION)
        .join("qualitative/test.jsonl");
    std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
    std::fs::write(&shard, &body).unwrap();
    let metadata = json!({"sha": SPEED_BENCH_REVISION, "siblings": [
        {"rfilename": "qualitative/test.jsonl", "size": body.len()}
    ]})
    .to_string()
    .into_bytes();
    fetcher
        .seed_cache_entry(
            &revision_cache_key(endpoint, SPEED_BENCH_DATASET, SPEED_BENCH_REVISION).unwrap(),
            &metadata,
        )
        .unwrap();
    (body, metadata)
}

/// A pinned SPEED-Bench `qualitative` load under `acquisition`.
fn speed_bench_load(
    fetcher: Arc<OriginFetcher>,
    acquisition: AcquisitionPolicy,
    bearer_token: Option<&str>,
) -> LoadConfig {
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: SPEED_BENCH_DATASET.to_owned(),
        config: "qualitative".to_owned(),
        split: "test".to_owned(),
        max_rows: None,
        revision: Some(SPEED_BENCH_REVISION.to_owned()),
    });
    config.fetcher = fetcher;
    config.bearer_token = bearer_token.map(str::to_owned);
    config.acquisition = acquisition;
    config
}

/// Load through the registered `speed_bench` format, the production loader.
async fn load_speed_bench(config: &LoadConfig) -> anyhow::Result<Vec<RawRow>> {
    let registry = builtin_dataset_formats();
    let registration = registry.get("speed_bench")?;
    Ok(registration.loader.load(config).await?)
}

/// The resolved-cache root the loader derives from `AIPERF_DATASET_CACHE_DIR`.
fn resolved_cache_root(dataset_cache: &Path) -> PathBuf {
    dataset_cache.join("speed-bench").join("v1.1")
}

/// Files under the resolved-cache root: a refused resolution publishes no
/// cache and strands no partial.
fn resolved_cache_files(dataset_cache: &Path) -> Vec<PathBuf> {
    match std::fs::read_dir(resolved_cache_root(dataset_cache)) {
        Ok(entries) => entries.map(|entry| entry.unwrap().path()).collect(),
        Err(_) => Vec::new(),
    }
}

/// One isolated scenario: a fresh cache tree, the counting origin, the
/// redirecting fetcher, and `HF_ENDPOINT` and `HF_HOME` scoped to it.
struct Scenario {
    root: tempfile::TempDir,
    _cache: EnvVarRestore,
    _endpoint: EnvVarRestore,
    _hf_home: EnvVarRestore,
    runtime: tokio::runtime::Runtime,
    origin: Origin,
    fetcher: Arc<OriginFetcher>,
}

impl Scenario {
    fn new() -> Self {
        let root = tempfile::tempdir().expect("cache root");
        let cache = EnvVarRestore::set("AIPERF_DATASET_CACHE_DIR", root.path().join("dataset"));
        let runtime = runtime();
        let origin = runtime.block_on(Origin::start());
        // A Hub client request would land on the counting origin too, and a
        // Hub client cache stays inside the scenario rather than the host's.
        let endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.base());
        let hf_home = EnvVarRestore::set("HF_HOME", root.path().join("hf-home"));
        let fetcher = OriginFetcher::new(&root.path().join("http"), origin.base());
        Self {
            root,
            _cache: cache,
            _endpoint: endpoint,
            _hf_home: hf_home,
            runtime,
            origin,
            fetcher,
        }
    }

    fn hub(&self) -> PathBuf {
        self.root.path().join("hub")
    }

    fn dataset_cache(&self) -> PathBuf {
        self.root.path().join("dataset")
    }

    fn cache_only(&self) -> AcquisitionPolicy {
        AcquisitionPolicy::CacheOnly {
            hf_endpoint: AcquisitionPolicy::default().hf_endpoint().to_owned(),
            hf_hub_cache: Some(self.hub()),
            remote_cache_dir: Some(self.root.path().join("remote")),
        }
    }

    fn warm(&self, rows: &[Value]) {
        let policy = self.cache_only();
        let (shard, metadata) =
            warm_pinned_repository(policy.hf_endpoint(), &self.hub(), &self.fetcher.inner, rows);
        self.origin.serve("qualitative/test.jsonl", shard);
        self.origin
            .serve(&format!("api/datasets/{SPEED_BENCH_DATASET}"), metadata);
    }

    fn load(
        &self,
        acquisition: AcquisitionPolicy,
        bearer_token: Option<&str>,
    ) -> anyhow::Result<Vec<RawRow>> {
        let config = speed_bench_load(Arc::clone(&self.fetcher), acquisition, bearer_token);
        self.runtime.block_on(load_speed_bench(&config))
    }

    /// Stop the origin and return how many connections it accepted.
    fn finish(self) -> (usize, Vec<String>, Vec<PathBuf>) {
        let files = resolved_cache_files(&self.dataset_cache());
        let requested = self.fetcher.requested();
        let accepted = self.runtime.block_on(self.origin.finish());
        (accepted, requested, files)
    }
}

/// A cached pinned repository with no resolved prompt cache: a row needing an external URL source is refused under cache-only
/// after the placeholder rows were served from the verified hub cache, and the
/// origin accepts no connection — not for the placeholder parquet, the gated
/// preflight probe, or the external source. The external body already sits in
/// the fetcher's own response cache, so a guard placed after that lookup
/// would serve it: an unpinned URL body is not a verified cache.
#[test]
fn cache_only_unresolved_speed_bench_never_reaches_the_origin() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_unresolved_speed_bench_never_reaches_the_origin"
    )) {
        return;
    }
    let _lock = env_lock();
    let scenario = Scenario::new();
    scenario.warm(&[placeholder_row("q-url", "qa", MTBENCH_URL, "mt_0")]);
    scenario
        .fetcher
        .inner
        .seed_cache_entry(
            MTBENCH_URL,
            br#"{"id": 0, "history": [{"user": "cached", "bot": "body"}]}"#,
        )
        .unwrap();
    let error = scenario
        .load(scenario.cache_only(), Some(TOKEN))
        .expect_err("an unresolved cache-only SPEED-Bench load is refused");
    let message = format!("{error:#}");
    let (accepted, requested, files) = scenario.finish();
    assert_eq!(
        (accepted, requested.as_slice()),
        (0, &[] as &[String]),
        "cache-only SPEED-Bench resolution reached the network: {message}"
    );
    assert!(
        message.contains("cache-only acquisition policy") && message.contains(MTBENCH_URL),
        "expected the cache-only external-source refusal, got: {message}"
    );
    assert!(
        !message.contains(TOKEN),
        "the refusal must not echo the credential: {message}"
    );
    assert!(files.is_empty(), "a refused resolution wrote {files:?}");
}

/// A row that needs the gated source, with a token: the preflight probe is a
/// network request, so cache-only skips it, and the gated source itself must
/// come from the verified hub cache. Its absence is a cache miss, reported as
/// one — never as "this account has not been granted access", which only an
/// origin could establish.
#[test]
fn cache_only_gated_source_is_a_cache_miss_not_an_access_verdict() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_gated_source_is_a_cache_miss_not_an_access_verdict"
    )) {
        return;
    }
    let _lock = env_lock();
    let scenario = Scenario::new();
    scenario.warm(&[placeholder_row("q-hle", "stem", "cais/hle", "hle-0")]);
    let error = scenario
        .load(scenario.cache_only(), Some(TOKEN))
        .expect_err("an uncached gated source is refused under cache-only");
    let message = format!("{error:#}");
    let (accepted, requested, files) = scenario.finish();
    assert_eq!(
        (accepted, requested.as_slice()),
        (0, &[] as &[String]),
        "cache-only SPEED-Bench resolution reached the network: {message}"
    );
    assert!(
        message.contains("offline mode") && message.contains("cais/hle"),
        "expected the gated source's cache miss, got: {message}"
    );
    assert!(
        !message.contains("has not been granted access"),
        "a cache miss must not be reported as an access verdict: {message}"
    );
    assert!(files.is_empty(), "a refused resolution wrote {files:?}");
}

/// Fail-closed credential semantics are unchanged by cache-only: a request
/// that touches the gated source with no credential is refused with the
/// no-credentials guidance, before any acquisition and with no connection.
#[test]
fn cache_only_gated_source_without_a_token_still_refuses_for_credentials() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_gated_source_without_a_token_still_refuses_for_credentials"
    )) {
        return;
    }
    let _lock = env_lock();
    let scenario = Scenario::new();
    scenario.warm(&[placeholder_row("q-hle", "stem", "cais/hle", "hle-0")]);
    let error = scenario
        .load(scenario.cache_only(), None)
        .expect_err("a gated request without credentials is refused");
    let message = format!("{error:#}");
    let (accepted, requested, files) = scenario.finish();
    assert_eq!(
        (accepted, requested.as_slice()),
        (0, &[] as &[String]),
        "cache-only SPEED-Bench resolution reached the network: {message}"
    );
    assert!(
        message.contains("no HuggingFace credentials were found"),
        "expected the no-credentials refusal, got: {message}"
    );
    assert!(files.is_empty(), "a refused resolution wrote {files:?}");
}

/// Native control: the same staged repository under the network policy loads
/// the placeholder rows, probes the gated source with the token, and fetches
/// the external URL source, each through the recorded fetcher and the counting
/// origin. Every cache-only zero above therefore covers steps that do reach
/// the network without the guard.
#[test]
fn network_policy_resolution_reaches_the_origin() {
    if isolated(concat!(
        module_path!(),
        "::network_policy_resolution_reaches_the_origin"
    )) {
        return;
    }
    let _lock = env_lock();
    let scenario = Scenario::new();
    scenario.warm(&[
        placeholder_row("q-url", "qa", MTBENCH_URL, "mt_0"),
        placeholder_row("q-hle", "stem", "cais/hle", "hle-0"),
    ]);
    // The origin serves the staged repository but 404s the probe and the
    // external source, so the native resolution fails at that source; what
    // matters is that every step tried the network.
    let error = scenario
        .load(AcquisitionPolicy::default(), Some(TOKEN))
        .expect_err("the native resolution fails at the 404 external source");
    let message = format!("{error:#}");
    let (accepted, requested, files) = scenario.finish();
    assert!(
        accepted >= 2,
        "the probe and the external source must reach the origin \
         (accepted {accepted}, requested {requested:?}): {message}"
    );
    for expected in ["https://huggingface.co/api/datasets/cais/hle", MTBENCH_URL] {
        assert!(
            requested.iter().any(|url| url == expected),
            "the native resolution must request {expected} (requested {requested:?}): {message}"
        );
    }
    assert!(
        message.contains(MTBENCH_URL) && !message.contains("cache-only"),
        "expected the external source's network failure, got: {message}"
    );
    assert!(files.is_empty(), "a failed resolution wrote {files:?}");
}

/// Cached positive: a pre-staged resolved cache that validates against the
/// pinned manifest is served under cache-only with no credential and no
/// staged hub repository, and the origin accepts no connection.
#[test]
fn cache_only_serves_a_pre_staged_resolved_cache() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_serves_a_pre_staged_resolved_cache"
    )) {
        return;
    }
    let _lock = env_lock();
    let scenario = Scenario::new();
    let expected =
        write_resolved_qualitative_cache(&resolved_cache_root(&scenario.dataset_cache()));
    let rows = scenario
        .load(scenario.cache_only(), None)
        .expect("a validated resolved cache loads under cache-only");
    assert_eq!(rows.len(), expected);
    let (accepted, requested, _) = scenario.finish();
    assert_eq!(
        (accepted, requested.as_slice()),
        (0, &[] as &[String]),
        "serving a resolved cache reached the network"
    );
}

/// Write a resolved `qualitative` cache carrying the pinned skeleton's
/// `question_id|category|turn_count` triples in pinned order. The manifest pins
/// exactly those triples, not the prompt text, so this is the corpus it
/// describes.
fn write_resolved_qualitative_cache(root: &Path) -> usize {
    let skeleton = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("benches/input/fixtures/speed_bench/qualitative.skeleton"),
    )
    .expect("read the pinned qualitative skeleton");
    let mut body = Vec::new();
    let mut count = 0;
    for line in skeleton
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        let mut fields = line.split('|');
        let (Some(question_id), Some(category), Some(turns)) =
            (fields.next(), fields.next(), fields.next())
        else {
            panic!("malformed skeleton line {line:?}");
        };
        let turns: usize = turns.parse().expect("skeleton turn count");
        let messages: Vec<Value> = (0..turns)
            .map(|turn| json!({"role": "user", "content": format!("{question_id} turn {turn}")}))
            .collect();
        serde_json::to_writer(
            &mut body,
            &json!({"question_id": question_id, "category": category, "messages": messages}),
        )
        .unwrap();
        body.push(b'\n');
        count += 1;
    }
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("qualitative.jsonl"), body).unwrap();
    count
}
