// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the real hf-hub cache download and Local reader, not a body
//! fetcher imitation. Arrival/release handshakes make overlap and detachment
//! observable; timeouts are failure watchdogs, never quiet-time evidence.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use aiperf_workloads::dataset::DatasetFetcher;
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::huggingface::{load_public_rows, load_public_rows_windowed};
use aiperf_workloads::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig, RawRow};
use async_trait::async_trait;
use bytes::Bytes;

use crate::dataset_huggingface_integration::hf_cache::with_hf_env;

const DATASET: &str = "acme/streaming-shards";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const WINDOW: usize = 4;
const WATCHDOG: Duration = Duration::from_secs(30);
const DIRECT: &[(&str, Option<&str>)] = &[
    ("HTTP_PROXY", None),
    ("http_proxy", None),
    ("HTTPS_PROXY", None),
    ("https_proxy", None),
    ("ALL_PROXY", None),
    ("all_proxy", None),
    ("NO_PROXY", Some("127.0.0.1,localhost")),
    ("no_proxy", Some("127.0.0.1,localhost")),
];
/// [`WINDOW`] as the read-window selector value.
const WINDOW_SETTING: &str = "4";

/// [`DIRECT`] plus a read window of [`WINDOW`] shards, smaller than the
/// six-shard splits below, so the window boundary is observable.
fn windowed() -> Vec<(&'static str, Option<&'static str>)> {
    assert_eq!(WINDOW_SETTING.parse::<usize>().unwrap(), WINDOW);
    let mut env = DIRECT.to_vec();
    env.push((
        "AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY",
        Some(WINDOW_SETTING),
    ));
    env
}

struct StreamingHub {
    endpoint: String,
    metadata: Bytes,
    released: Arc<(Mutex<Vec<bool>>, Condvar)>,
    completed: Arc<Mutex<Vec<usize>>>,
    arrivals: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<usize>>>,
    finishes: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<usize>>>,
    shutdown: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl StreamingHub {
    fn new(count: usize, malformed_first: bool) -> Self {
        let bodies: Vec<Vec<u8>> = (0..count)
            .map(|index| {
                if index == 0 && malformed_first {
                    b"not-json\n".to_vec()
                } else {
                    format!("{{\"shard\":{index},\"row\":0}}\n").into_bytes()
                }
            })
            .collect();
        Self::with_bodies(bodies)
    }

    fn with_bodies(bodies: Vec<Vec<u8>>) -> Self {
        let count = bodies.len();
        let siblings: Vec<_> = bodies
            .iter()
            .enumerate()
            .map(|(index, body)| {
                serde_json::json!({"rfilename": path(index, count), "size": body.len()})
            })
            .collect();
        let metadata =
            Bytes::from(serde_json::json!({"sha": COMMIT, "siblings": siblings}).to_string());
        let released = Arc::new((Mutex::new(vec![false; count]), Condvar::new()));
        let completed = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (started, arrivals) = tokio::sync::mpsc::unbounded_channel();
        let (finished, finishes) = tokio::sync::mpsc::unbounded_channel();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker_release = Arc::clone(&released);
        let worker_completed = Arc::clone(&completed);
        let worker_shutdown = Arc::clone(&shutdown);
        let bodies = Arc::new(bodies);
        let join = std::thread::spawn(move || {
            let mut workers = Vec::new();
            for stream in listener.incoming() {
                if worker_shutdown.load(Ordering::Acquire) {
                    break;
                }
                let stream = stream.unwrap();
                let released = Arc::clone(&worker_release);
                let completed = Arc::clone(&worker_completed);
                let started = started.clone();
                let finished = finished.clone();
                let bodies = Arc::clone(&bodies);
                workers.push(std::thread::spawn(move || {
                    stream.set_read_timeout(Some(WATCHDOG)).unwrap();
                    stream.set_write_timeout(Some(WATCHDOG)).unwrap();
                    let mut reader = std::io::BufReader::new(stream);
                    let mut first = String::new();
                    reader.read_line(&mut first).unwrap();
                    let mut metadata_probe = false;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap() == 0 || line.trim().is_empty() {
                            break;
                        }
                        metadata_probe |= line.to_ascii_lowercase().trim() == "range: bytes=0-0";
                    }
                    let index = (0..count)
                        .find(|index| first.contains(&path(*index, count)))
                        .expect("only resolved shard requests reach hf-hub");
                    let body = &bodies[index];
                    let mut stream = reader.into_inner();
                    if metadata_probe {
                        write!(
                            stream,
                            "HTTP/1.1 206 Partial Content\r\netag: \"shard-{index}\"\r\nx-repo-commit: {COMMIT}\r\nContent-Range: bytes 0-0/{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .unwrap();
                    } else {
                        let _ = started.send(index);
                        let (lock, wake) = &*released;
                        let (guard, timeout) = wake
                            .wait_timeout_while(lock.lock().unwrap(), WATCHDOG, |values| {
                                !values[index]
                            })
                            .unwrap();
                        assert!(!timeout.timed_out(), "test must release shard {index}");
                        drop(guard);
                        write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .unwrap();
                        stream.write_all(body).unwrap();
                        stream.flush().unwrap();
                        completed.lock().unwrap().push(index);
                        let _ = finished.send(index);
                    }
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        Self {
            endpoint: format!("http://{address}"),
            metadata,
            released,
            completed,
            arrivals: Mutex::new(Some(arrivals)),
            finishes: Mutex::new(Some(finishes)),
            shutdown,
            join: Some(join),
        }
    }

    fn release(&self, index: usize) {
        self.released.0.lock().unwrap()[index] = true;
        self.released.1.notify_all();
    }

    fn release_all(&self) {
        self.released.0.lock().unwrap().fill(true);
        self.released.1.notify_all();
    }
}

impl Drop for StreamingHub {
    fn drop(&mut self) {
        self.release_all();
        self.shutdown.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.endpoint.strip_prefix("http://").unwrap());
        if let Some(join) = self.join.take() {
            join.join().unwrap();
        }
    }
}

// Declared after the runtime so a failed assertion releases HTTP handlers
// before runtime teardown joins the in-flight blocking downloads.
struct ReleaseOnDrop<'a>(&'a StreamingHub);

impl Drop for ReleaseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.release_all();
    }
}

#[async_trait]
impl DatasetFetcher for StreamingHub {
    async fn fetch(&self, url: &str, _key: &str, _token: Option<&str>) -> Result<Bytes> {
        assert!(
            url.contains("/api/datasets/"),
            "must use Local, not Body: {url}"
        );
        Ok(self.metadata.clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", token).await
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        true
    }
}

fn path(index: usize, count: usize) -> String {
    format!("data/train-{index:05}-of-{count:05}.jsonl")
}

fn config(hub: Arc<StreamingHub>) -> LoadConfig {
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: DATASET.to_owned(),
        config: "default".to_owned(),
        split: "train".to_owned(),
        max_rows: None,
        revision: Some(COMMIT.to_owned()),
    });
    // The stub Hub is the load's injected authority; ambient `HF_ENDPOINT`
    // never selects it.
    config.acquisition = AcquisitionPolicy::Network {
        hf_endpoint: hub.endpoint.clone(),
        remote_cache_dir: None,
        ambient_netrc: true,
    };
    config.fetcher = hub;
    config.bearer_token = None;
    config
}

async fn window_arrivals(arrivals: &mut tokio::sync::mpsc::UnboundedReceiver<usize>) {
    let mut started = Vec::new();
    for _ in 0..WINDOW {
        started.push(
            tokio::time::timeout(WATCHDOG, arrivals.recv())
                .await
                .unwrap()
                .unwrap(),
        );
    }
    started.sort();
    assert_eq!(started, vec![0, 1, 2, 3], "one bounded window must overlap");
}

#[test]
fn streaming_prefetch_reads_local_files_in_resolved_order() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::streaming_prefetch_reads_local_files_in_resolved_order"
        ),
        &windowed(),
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let hub = Arc::new(StreamingHub::new(6, false));
    with_hf_env(
        &[
            ("HF_HOME", home.path().to_str().unwrap()),
            ("AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY", "4"),
        ],
        || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            let _release = ReleaseOnDrop(&hub);
            runtime.block_on(async {
                let mut arrivals = hub.arrivals.lock().unwrap().take().unwrap();
                let mut finishes = hub.finishes.lock().unwrap().take().unwrap();
                let config = config(Arc::clone(&hub));
                let load = tokio::spawn(async move { load_public_rows(&config).await });
                window_arrivals(&mut arrivals).await;
                assert!(
                    arrivals.try_recv().is_err(),
                    "must not fetch beyond the window"
                );
                // Later shards finish before shard 0 is allowed to respond.
                for index in (1..WINDOW).rev() {
                    hub.release(index);
                }
                for _ in 1..WINDOW {
                    let index = tokio::time::timeout(WATCHDOG, finishes.recv())
                        .await
                        .unwrap()
                        .unwrap();
                    assert_ne!(index, 0, "later shard must finish before shard 0");
                }
                hub.release_all();
                let rows = tokio::time::timeout(WATCHDOG, load)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                let order: Vec<_> = rows
                    .iter()
                    .map(|row| row.value["shard"].as_u64().unwrap())
                    .collect();
                assert_eq!(order, vec![0, 1, 2, 3, 4, 5]);
            });
            drop(runtime);
        },
    );
}

#[test]
fn streaming_capped_read_stops_before_malformed_trailing_row() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::streaming_capped_read_stops_before_malformed_trailing_row"
        ),
        DIRECT,
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let hub = Arc::new(StreamingHub::with_bodies(vec![
        b"{\"shard\":0,\"row\":0}\n{\"shard\":0,\"row\":1}\nnot-json\n".to_vec(),
        b"{\"shard\":1,\"row\":0}\n".to_vec(),
    ]));
    hub.release_all();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut config = config(Arc::clone(&hub));
        if let DatasetSource::HuggingFace { max_rows, .. } = &mut config.source {
            *max_rows = Some(2);
        }
        let rows = runtime.block_on(load_public_rows(&config)).unwrap();
        let mut finishes = hub.finishes.lock().unwrap().take().unwrap();
        assert_eq!(
            runtime.block_on(async {
                tokio::time::timeout(WATCHDOG, finishes.recv())
                    .await
                    .unwrap()
            }),
            Some(0)
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].value["row"], 1);
        assert_eq!(*hub.completed.lock().unwrap(), vec![0]);
        // Negative control: the same cached shard fails when the bound is
        // removed, so a decode-everything-then-truncate cannot pass above.
        if let DatasetSource::HuggingFace { max_rows, .. } = &mut config.source {
            *max_rows = None;
        }
        let error = runtime.block_on(load_public_rows(&config)).unwrap_err();
        assert!(error.to_string().contains("invalid JSONL line"), "{error}");
        drop(runtime);
    });
}

#[test]
fn streaming_read_failure_leaves_only_the_started_blocking_window() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::streaming_read_failure_leaves_only_the_started_blocking_window"
        ),
        &windowed(),
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let hub = Arc::new(StreamingHub::new(6, true));
    with_hf_env(
        &[
            ("HF_HOME", home.path().to_str().unwrap()),
            ("AIPERF_DATASET_HF_SHARD_READ_CONCURRENCY", "4"),
        ],
        || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            let _release = ReleaseOnDrop(&hub);
            runtime.block_on(async {
                let mut arrivals = hub.arrivals.lock().unwrap().take().unwrap();
                let mut finishes = hub.finishes.lock().unwrap().take().unwrap();
                let config = config(Arc::clone(&hub));
                let load = tokio::spawn(async move { load_public_rows(&config).await });
                window_arrivals(&mut arrivals).await;
                hub.release(0);
                assert_eq!(
                    tokio::time::timeout(WATCHDOG, finishes.recv())
                        .await
                        .unwrap(),
                    Some(0)
                );
                let error = tokio::time::timeout(WATCHDOG, load)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap_err();
                assert!(error.to_string().contains("JSON"), "{error}");
                assert_eq!(*hub.completed.lock().unwrap(), vec![0]);
                assert!(
                    arrivals.try_recv().is_err(),
                    "a failed read must not refill"
                );
                // The load already returned while these three blocking GETs
                // were still parked. Releasing them proves bounded detachment,
                // not cancellation of hf-hub's underlying blocking work.
                hub.release_all();
            });
            // Runtime destruction joins started blocking tasks before HF_HOME
            // is cleared, including downloads detached by the queue's abort.
            drop(runtime);
            let snapshot = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
                &home.path().join("hub"),
                &hub.endpoint,
            )
            .join("datasets--acme--streaming-shards/snapshots")
            .join(COMMIT);
            for index in 0..WINDOW {
                assert!(snapshot.join(path(index, 6)).is_file());
            }
            for index in WINDOW..6 {
                assert!(!snapshot.join(path(index, 6)).exists());
            }
            assert_eq!(hub.completed.lock().unwrap().len(), WINDOW);
        },
    );
}

/// [`StreamingHub`] behind a Dataset Viewer that is down, so an unpinned load
/// takes the repository-artifact fallback at main and reads every shard
/// through `hf-hub`'s Local reader.
struct ViewerDown(Arc<StreamingHub>);

#[async_trait]
impl DatasetFetcher for ViewerDown {
    async fn fetch(&self, url: &str, key: &str, token: Option<&str>) -> Result<Bytes> {
        if url.contains("/rows?") {
            return Err(DatasetError::Validation(
                "fixture Viewer unavailable".into(),
            ));
        }
        self.0.fetch(url, key, token).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", token).await
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        true
    }
}

/// One unpinned, Viewer-down load of `bodies` capped at `cap` rows, through
/// the windowed cursor's fallback or the whole-load fallback.
///
/// Returns the load's result, the logs it emitted, and the shards the hub
/// served in full. Each call owns its hub and `HF_HOME`, because every
/// fixture shares one commit and shard paths, so a shared cache would serve a
/// previous fixture's bodies.
fn viewer_fallback_load(
    bodies: Vec<Vec<u8>>,
    cap: usize,
    windowed: bool,
) -> (Result<Vec<RawRow>>, String, Vec<usize>) {
    let home = tempfile::tempdir().unwrap();
    let hub = Arc::new(StreamingHub::with_bodies(bodies));
    hub.release_all();
    let (result, logs) = with_hf_env(
        &[
            ("HF_HOME", home.path().to_str().unwrap()),
            ("HF_ENDPOINT", &hub.endpoint),
        ],
        || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: DATASET.to_owned(),
                config: "default".to_owned(),
                split: "train".to_owned(),
                max_rows: Some(cap),
                revision: None,
            });
            config.fetcher = Arc::new(ViewerDown(Arc::clone(&hub)));
            config.bearer_token = None;
            let captured = aiperf_test_support::tracing_capture::capture_logs(|| {
                runtime.block_on(async {
                    if windowed {
                        let cursor = Mutex::new(None);
                        load_public_rows_windowed(&cursor, &config, 100).await
                    } else {
                        load_public_rows(&config).await
                    }
                })
            });
            drop(runtime);
            captured
        },
    );
    let completed = hub.completed.lock().unwrap().clone();
    (result, logs, completed)
}

/// The child-process environment for the Viewer-fallback tests: direct
/// loopback traffic and the default (Viewer) acquisition route.
fn viewer_fallback_env() -> Vec<(&'static str, Option<&'static str>)> {
    let mut env = DIRECT.to_vec();
    env.push(("AIPERF_DATASET_HF_ROUTE", None));
    env
}

/// The Viewer fallback's probe row past the cap is diagnostic only: a
/// malformed row `cap + 1` must not fail a valid `cap`-row prefix.
///
/// The Local JSONL reader parses rows lazily, so the requested two rows decode
/// and only the probe row reaches `not-json`. Both fallback routes must return
/// the two requested rows, warn that the probe failed (naming the decode
/// error), and claim neither truncation nor exhaustion. The second shard is
/// never downloaded: the probe already failed inside the first.
#[test]
fn viewer_fallback_keeps_the_capped_prefix_when_the_probe_row_is_malformed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::viewer_fallback_keeps_the_capped_prefix_when_the_probe_row_is_malformed"
        ),
        &viewer_fallback_env(),
    ) {
        return;
    }
    for windowed in [true, false] {
        let (result, logs, completed) = viewer_fallback_load(
            vec![
                b"{\"shard\":0,\"row\":0}\n{\"shard\":0,\"row\":1}\nnot-json\n".to_vec(),
                b"{\"shard\":1,\"row\":0}\n".to_vec(),
            ],
            2,
            windowed,
        );
        let rows = result.unwrap_or_else(|error| {
            panic!("windowed {windowed}: a malformed probe row must not fail the prefix: {error}")
        });
        assert_eq!(rows.len(), 2, "windowed {windowed}");
        assert_eq!(rows[0].value["row"], 0, "windowed {windowed}");
        assert_eq!(rows[1].value["row"], 1, "windowed {windowed}");
        assert!(
            logs.contains("reading one row past the bound failed"),
            "windowed {windowed}: the failed probe must be disclosed: {logs:?}"
        );
        assert!(
            logs.contains("invalid JSONL line"),
            "windowed {windowed}: the disclosure must name the decode failure: {logs:?}"
        );
        assert!(
            !logs.contains("and stopped before the end of the split")
                && !logs.contains("exhausted it"),
            "windowed {windowed}: an unknown outcome must claim neither truncation nor \
             exhaustion: {logs:?}"
        );
        assert_eq!(completed, vec![0], "windowed {windowed}");
    }
}

/// A shard read solely for the probe row may fail to decode without costing
/// the requested rows, which all live in the first shard.
#[test]
fn viewer_fallback_keeps_the_capped_prefix_when_the_probe_only_shard_is_malformed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::viewer_fallback_keeps_the_capped_prefix_when_the_probe_only_shard_is_malformed"
        ),
        &viewer_fallback_env(),
    ) {
        return;
    }
    for windowed in [true, false] {
        let (result, logs, completed) = viewer_fallback_load(
            vec![
                b"{\"shard\":0,\"row\":0}\n{\"shard\":0,\"row\":1}\n".to_vec(),
                b"not-json\n".to_vec(),
            ],
            2,
            windowed,
        );
        let rows = result.unwrap_or_else(|error| {
            panic!("windowed {windowed}: a malformed probe-only shard must not fail the prefix: {error}")
        });
        assert_eq!(rows.len(), 2, "windowed {windowed}");
        assert_eq!(rows[1].value["row"], 1, "windowed {windowed}");
        assert!(
            logs.contains("reading one row past the bound failed"),
            "windowed {windowed}: the failed probe must be disclosed: {logs:?}"
        );
        assert!(
            !logs.contains("and stopped before the end of the split")
                && !logs.contains("exhausted it"),
            "windowed {windowed}: an unknown outcome must claim neither truncation nor \
             exhaustion: {logs:?}"
        );
        assert_eq!(completed, vec![0, 1], "windowed {windowed}");
    }
}

/// Control for the two tests above: a malformed row inside the requested
/// prefix still fails the fallback on both routes.
#[test]
fn viewer_fallback_fails_on_a_malformed_requested_row() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::viewer_fallback_fails_on_a_malformed_requested_row"
        ),
        &viewer_fallback_env(),
    ) {
        return;
    }
    for windowed in [true, false] {
        let (result, _logs, _completed) = viewer_fallback_load(
            vec![
                b"{\"shard\":0,\"row\":0}\nnot-json\n{\"shard\":0,\"row\":2}\n".to_vec(),
                b"{\"shard\":1,\"row\":0}\n".to_vec(),
            ],
            2,
            windowed,
        );
        let error = result.expect_err("a malformed requested row must fail the load");
        assert!(
            error.to_string().contains("invalid JSONL line"),
            "windowed {windowed}: {error}"
        );
    }
}
