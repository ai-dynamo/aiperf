// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared harness for the cache-only acquisition suites: a counting loopback
//! origin, child-process isolation, a current-thread runtime, the fetcher's
//! response-cache census and a planted pinned Hugging Face revision.
//!
//! The negative proofs rest on [`CountingOrigin`] accepting **zero** TCP
//! connections; each suite then drives a native load against the same origin,
//! so the zero is the guard and not an unreachable origin.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_workloads::dataset::fetch::HttpDatasetFetcher;
use aiperf_workloads::dataset::huggingface::revision_cache_key;
use aiperf_workloads::dataset::loader::AcquisitionPolicy;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

/// The pinned commit every planted revision resolves to.
pub(super) const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// Run `test` in a fresh process with every acquisition-relevant variable
/// cleared. Returns `true` in the parent after the child passed.
pub(super) fn isolated(test: &str) -> bool {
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
            ("AIPERF_SPEC_BENCH_URL_TYPED", None),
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

/// A current-thread runtime for one isolated test body. Tests are synchronous
/// so the process-wide environment lock is never held across an await, and
/// every environment mutation happens before this runtime exists and is
/// restored only after it is dropped: no blocking-pool thread (DNS, file I/O)
/// can read the environment while it changes.
pub(super) fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
}

/// Bind the origin's loopback socket before any runtime exists, so a test can
/// publish its address through the environment while the process is still
/// single-threaded.
pub(super) fn bind_origin() -> std::net::TcpListener {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind the loopback origin");
    listener
        .set_nonblocking(true)
        .expect("a non-blocking origin socket");
    listener
}

/// A loopback HTTP origin that counts every TCP connection it accepts, before
/// reading a byte, and answers each request on any path with one fixed body.
pub(super) struct CountingOrigin {
    address: std::net::SocketAddr,
    accepted: Arc<AtomicUsize>,
    shutdown: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl CountingOrigin {
    /// Serve `body` from `listener` (from [`bind_origin`]) on the current
    /// runtime.
    pub(super) async fn start(listener: std::net::TcpListener, body: Vec<u8>) -> Self {
        let address = listener.local_addr().expect("origin address");
        let listener =
            tokio::net::TcpListener::from_std(listener).expect("adopt the loopback origin");
        let accepted = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::new(Notify::new());
        let counter = Arc::clone(&accepted);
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
                let mut response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .into_bytes();
                if !head.starts_with(b"HEAD ") {
                    response.extend_from_slice(&body);
                }
                let _ = socket.write_all(&response).await;
                let _ = socket.shutdown().await;
            }
        });
        Self {
            address,
            accepted,
            shutdown,
            task,
        }
    }

    /// The origin's loopback socket address.
    pub(super) fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// A plain `http://` URL for `path` on this origin.
    pub(super) fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }

    /// Connections accepted so far.
    pub(super) fn accepted(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }

    /// Stop serving and return the final accepted-connection count.
    pub(super) async fn finish(self) -> usize {
        self.shutdown.notify_one();
        let _ = self.task.await;
        self.accepted.load(Ordering::SeqCst)
    }
}

/// A cache-only policy with real, empty cache roots under `root`: a refusal
/// must come from the guard under test, not from a missing hub cache.
pub(super) fn cache_only(root: &Path) -> AcquisitionPolicy {
    AcquisitionPolicy::CacheOnly {
        hf_endpoint: AcquisitionPolicy::default().hf_endpoint().to_owned(),
        hf_hub_cache: Some(root.join("hub")),
        remote_cache_dir: Some(root.join("remote")),
    }
}

/// Regular files under a fetcher's response-cache root.
pub(super) fn cached_files(root: &Path) -> usize {
    fn walk(path: &Path, count: &mut usize) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, count);
            } else if path.is_file() {
                *count += 1;
            }
        }
    }
    let mut count = 0;
    walk(root, &mut count);
    count
}

/// Plant a cached pinned revision of `repo` (`org/name`) whose one JSONL shard
/// is `body`: snapshot file, commit ref and the immutable revision metadata the
/// fetcher's cache serves under the caller's captured Hub authority. The shard
/// is a plain file, so its identity is proven by the metadata's size, not a blob
/// digest.
pub(super) fn warm_revision(
    endpoint: &str,
    hub: &Path,
    fetcher: &HttpDatasetFetcher,
    repo: &str,
    body: &[u8],
) {
    let root = hub.join(format!("datasets--{}", repo.replace('/', "--")));
    let shard = root.join("snapshots").join(COMMIT).join("data/train.jsonl");
    std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
    std::fs::write(&shard, body).unwrap();
    std::fs::create_dir_all(root.join("refs")).unwrap();
    std::fs::write(root.join("refs/main"), COMMIT).unwrap();
    fetcher
        .seed_cache_entry(
            &revision_cache_key(endpoint, repo, COMMIT).unwrap(),
            json!({"sha": COMMIT, "siblings": [
                {"rfilename": "data/train.jsonl", "size": body.len()}
            ]})
            .to_string()
            .as_bytes(),
        )
        .unwrap();
}
