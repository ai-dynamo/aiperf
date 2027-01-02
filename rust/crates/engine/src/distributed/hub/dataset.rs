// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `/dataset` hub plugin: folds the velo dataset fan-out data plane
//! ([`DatasetServer`]) onto the shared hub velo instance, so worker groups subscribe to the
//! controller's dataset broadcast over the one hub anchor instead of a plane bound
//! directly on the control-plane velo.
//!
//! The plugin reuses the fan-out machinery verbatim — its
//! [`register_velo_handlers`](HubPlugin::register_velo_handlers) installs exactly the
//! `aiperf.dataset.subscribe` / `aiperf.dataset.chunk` handlers via
//! [`DatasetServer::bind`], serving the same [`DatasetPublisher`] the bootstrap fills
//! and finalizes; only the mount point moves onto the hub. The bound [`DatasetServer`]
//! is retained inside the plugin (it only holds a clone of the hub velo instance the
//! handlers are registered on, so the fan-out plane survives the plugin's drop at
//! [`Hub::serve`](super::Hub::serve) — the handlers and their per-worker-group pump tasks live
//! on the hub velo the [`HubServer`](super::HubServer) holds).
//!
//! The HTTP surface is a **dual-surface diagnostic**: `GET {prefix}/status` reports the
//! plane's fixed facts (handler names) plus the publisher's live `chunk_count`, so the
//! same publisher state the velo subscribe handler replays is observable over HTTP from
//! the same plugin.

use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::State;
use axum::routing::get;
use serde_json::json;
use velo::Velo;

use super::plugin::{HubAbiRequirement, HubError, HubPlugin};
use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::dataset_session::DatasetPublisher;
use crate::distributed::transport::dataset_velo::{
    DatasetServer, HANDLER_DATASET_CHUNK, HANDLER_DATASET_SUBSCRIBE, WirePayload,
};

/// The default HTTP mount point / diagnostic identity for the dataset fan-out plugin.
pub const DATASET_PREFIX: &str = "/dataset";

/// The `/dataset` hub plugin. Registers the dataset fan-out velo handlers on the shared
/// hub velo instance, serving the bootstrap's [`DatasetPublisher`].
pub struct DatasetHubPlugin {
    prefix: String,
    publisher: Option<DatasetPublisher<WirePayload>>,
    guard: Arc<AdmittedSessionGuard>,
    /// The pull plane's explicit per-member staged-shard descriptors, when the
    /// run opted into rendezvous-pull; `None` keeps the push fanout.
    pull_descriptors: Option<crate::distributed::transport::dataset_velo::DatasetDescriptorMap>,
    /// The bound server, retained so its (redundant) velo clone lives with the plugin.
    /// The handlers themselves ride the hub velo and outlive this.
    server: Mutex<Option<DatasetServer>>,
    /// The whole prepared corpus this hub serves. Empty means "not announced": a
    /// worker must wait or fail rather than lower the dataset itself.
    ///
    /// The controller supplies the archive at construction; otherwise the slot
    /// is filled lazily from the runtime's published path (`published_prepared`).
    prepared: Arc<Mutex<Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>>>,
}

impl DatasetHubPlugin {
    /// Build the plugin over the controller's dataset [`DatasetPublisher`] (the same
    /// instance the bootstrap `add`s chunks to and `finalize`s), admitting callers from
    /// the controller's committed-roster guard. Uses the default [`DATASET_PREFIX`].
    pub(crate) fn new(
        publisher: DatasetPublisher<WirePayload>,
        guard: Arc<AdmittedSessionGuard>,
        pull_descriptors: Option<crate::distributed::transport::dataset_velo::DatasetDescriptorMap>,
    ) -> Self {
        Self {
            prefix: DATASET_PREFIX.to_owned(),
            publisher: Some(publisher),
            guard,
            pull_descriptors,
            server: Mutex::new(None),
            prepared: Arc::new(Mutex::new(None)),
        }
    }

    /// Mount the corpus HTTP surface without enabling dataset fan-out.
    pub(crate) fn corpus_only(
        guard: Arc<AdmittedSessionGuard>,
        archive: crate::distributed::prepared_corpus::PreparedCorpusArchive,
    ) -> Self {
        Self {
            prefix: DATASET_PREFIX.to_owned(),
            publisher: None,
            guard,
            pull_descriptors: None,
            server: Mutex::new(None),
            prepared: Arc::new(Mutex::new(Some(Arc::new(archive)))),
        }
    }

    /// Publish the whole prepared corpus on this plugin.
    ///
    /// Off by default: a run only serves a corpus when it has prepared one, and a
    /// worker that finds no announcement must not silently fall back to lowering
    /// the dataset itself.
    pub(crate) fn with_prepared_corpus(
        self,
        archive: crate::distributed::prepared_corpus::PreparedCorpusArchive,
    ) -> Self {
        publish_prepared_corpus(&self.prepared, archive);
        self
    }
}

// Environment variable naming the archive the runtime publishes.
//
// The runtime writes the prepared corpus here during dataset preparation, which
// happens after this hub is already serving - hence a lazily read file rather
// than a value captured at mount time.
use aiperf_core::config::model::runtime::PREPARED_CORPUS_PATH_ENV;

/// The prepared corpus this run can serve, from the in-memory slot or, when the
/// runtime published one to disk, from that archive.
///
/// A path publication is a single artifact. Cache its first nonempty
/// archive in the shared slot so announcement and body cannot observe different
/// files, and each worker does not reread and hash the complete corpus.
///
/// The first read opens, reads and hashes the whole compressed corpus, so it runs
/// on the blocking pool behind a single-flight gate: concurrent requests wait on
/// an async mutex (yielding their executor thread) and then find the cached
/// archive, rather than each parking a Tokio worker on the file or on a std lock.
async fn published_prepared(
    status: &DatasetStatus,
) -> Result<
    Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>,
    PreparedPublicationError,
> {
    if let Some(archive) = current_prepared(&status.prepared) {
        return Ok(Some(archive));
    }
    let path = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV);
    published_prepared_at(status, path.as_deref().map(std::path::Path::new)).await
}

/// [`published_prepared`] with the publication path supplied by the caller.
async fn published_prepared_at(
    status: &DatasetStatus,
    path: Option<&std::path::Path>,
) -> Result<
    Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>,
    PreparedPublicationError,
> {
    let Some(path) = path else {
        return Ok(current_prepared(&status.prepared));
    };
    let path = path.to_path_buf();
    let _single_flight = status.load_gate.lock().await;
    if let Some(archive) = current_prepared(&status.prepared) {
        return Ok(Some(archive));
    }
    let slot = Arc::clone(&status.prepared);
    tokio::task::spawn_blocking(move || published_prepared_from_path(&slot, Some(&path)))
        .await
        .map_err(|_| PreparedPublicationError::Read)?
}

/// Content-free errors: filesystem paths and underlying diagnostics must not
/// leak through the unauthenticated HTTP surface.
#[derive(Debug, thiserror::Error)]
enum PreparedPublicationError {
    #[error("cannot open prepared corpus publication")]
    Open,
    #[error("cannot inspect prepared corpus publication")]
    Metadata,
    #[error("cannot read prepared corpus publication")]
    Read,
}

impl axum::response::IntoResponse for PreparedPublicationError {
    fn into_response(self) -> axum::response::Response {
        axum::response::IntoResponse::into_response((
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            self.to_string(),
        ))
    }
}

fn published_prepared_from_path(
    slot: &Mutex<Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>>,
    path: Option<&std::path::Path>,
) -> Result<
    Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>,
    PreparedPublicationError,
> {
    // Blocking: call only off the async executor. The slot lock is never held
    // across the read or hash, so a cached-slot reader never waits on file I/O.
    if let Some(archive) = current_prepared(slot) {
        return Ok(Some(archive));
    }
    let Some(path) = path else {
        return Ok(None);
    };
    let file = match aiperf_core::fsio::artifact_file::open_no_follow(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(PreparedPublicationError::Open),
    };
    let byte_len = file
        .metadata()
        .map_err(|_| PreparedPublicationError::Metadata)?
        .len();
    let bytes = aiperf_core::fsio::artifact_file::read_open_file_bounded(file, byte_len)
        .map_err(|_| PreparedPublicationError::Read)?;
    if bytes.is_empty() {
        return Ok(None);
    }
    // The publisher has already finalized zstd. Hash those exact wire bytes;
    // never recompress per request or retain the decoded snapshot.
    let archive =
        Arc::new(crate::distributed::prepared_corpus::PreparedCorpusArchive::publish(bytes));
    // First publication wins, including over an explicit slot publication that
    // raced this read, so announcement and body never observe different files.
    let mut cached = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    Ok(Some(Arc::clone(cached.get_or_insert(archive))))
}

/// The immutable + live facts the diagnostic HTTP surface reports.
///
/// Never cloned: it is always held behind an `Arc`, and a per-clone copy would
/// give each one its own single-flight gate.
struct DatasetStatus {
    prefix: String,
    publisher: Option<DatasetPublisher<WirePayload>>,
    prepared: Arc<Mutex<Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>>>,
    /// Single-flight gate for the path-publication read; see `published_prepared`.
    load_gate: tokio::sync::Mutex<()>,
}

/// Publish an archive into a slot, tolerating a poisoned lock.
///
/// The slot holds an immutable artifact; a panic elsewhere must not make the
/// corpus permanently un-publishable, so a poisoned lock is recovered rather than
/// propagated.
fn publish_prepared_corpus(
    slot: &Mutex<Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>>,
    archive: crate::distributed::prepared_corpus::PreparedCorpusArchive,
) {
    let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(Arc::new(archive));
}

/// The currently published archive, if any.
fn current_prepared(
    slot: &Mutex<Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>>>,
) -> Option<Arc<crate::distributed::prepared_corpus::PreparedCorpusArchive>> {
    slot.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// `GET {prefix}/prepared` — the announcement a worker must obtain before it may
/// restore the corpus: content digest, byte length
///
/// Returns 404 when this run publishes no prepared corpus, so a worker cannot
/// mistake "not announced" for "announced and empty".
async fn http_prepared_manifest(
    State(status): State<Arc<DatasetStatus>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let prepared = match published_prepared(&status).await {
        Ok(Some(prepared)) => prepared,
        Ok(None) => {
            return (
                axum::http::StatusCode::NOT_FOUND,
                "this run publishes no prepared corpus",
            )
                .into_response();
        }
        Err(error) => return error.into_response(),
    };
    let identity = prepared.identity();
    Json(json!({
        "digest": identity.digest(),
        "byte_len": identity.byte_len(),
        "archive_route": "archive",
    }))
    .into_response()
}

/// `GET {prefix}/prepared/archive` — the prepared corpus bytes.
///
/// The body is served with its exact `Content-Length` so a worker can refuse a
/// truncated transfer before hashing it. Bounded by construction: the artifact
/// is immutable and already sized by the announcement.
async fn http_prepared_archive(
    State(status): State<Arc<DatasetStatus>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let prepared = match published_prepared(&status).await {
        Ok(Some(prepared)) => prepared,
        Ok(None) => {
            return (
                axum::http::StatusCode::NOT_FOUND,
                "this run publishes no prepared corpus",
            )
                .into_response();
        }
        Err(error) => return error.into_response(),
    };
    let bytes = axum::body::Bytes::from_owner(prepared.as_ref().clone());
    (
        [(axum::http::header::CONTENT_TYPE, "application/zstd")],
        bytes,
    )
        .into_response()
}

/// `GET {prefix}/status` — the dual-surface diagnostic: the fan-out handler names plus
/// the publisher's live chunk count (the same state the velo subscribe handler replays).
async fn http_status(State(status): State<Arc<DatasetStatus>>) -> Json<serde_json::Value> {
    Json(json!({
        "plugin": status.prefix,
        "chunk_count": status.publisher.as_ref().map_or(0, DatasetPublisher::chunk_count),
        "subscribe_handler": HANDLER_DATASET_SUBSCRIBE,
        "chunk_handler": HANDLER_DATASET_CHUNK,
    }))
}

impl HubPlugin for DatasetHubPlugin {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn required_abi(&self) -> HubAbiRequirement {
        HubAbiRequirement::current()
    }

    fn router(&self) -> axum::Router {
        let status = Arc::new(DatasetStatus {
            prefix: self.prefix.clone(),
            publisher: self.publisher.clone(),
            prepared: self.prepared.clone(),
            load_gate: tokio::sync::Mutex::new(()),
        });
        axum::Router::new()
            .route("/status", get(http_status))
            .route("/prepared", get(http_prepared_manifest))
            .route("/prepared/archive", get(http_prepared_archive))
            .with_state(status)
    }

    fn register_velo_handlers(&self, velo: &Arc<Velo>) -> Result<(), HubError> {
        let Some(publisher) = self.publisher.clone() else {
            return Ok(());
        };
        // Claim the slot before installing any handler: a poisoned slot then
        // refuses registration while the shared velo carries none of this
        // plugin's handlers.
        let mut slot = self.server.lock().map_err(|_| HubError::PoisonedState {
            prefix: self.prefix.clone(),
            state: "dataset server slot",
        })?;
        let server = DatasetServer::bind(
            velo.clone(),
            publisher,
            self.guard.clone(),
            self.pull_descriptors.clone(),
        )
        .map_err(|error| HubError::VeloHandler {
            prefix: self.prefix.clone(),
            message: error.to_string(),
        })?;
        *slot = Some(server);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::dataset_session::DatasetRequest;
    use crate::distributed::hub::Hub;
    use crate::distributed::join::MemberId;
    use crate::distributed::transport::connect::{BindSpec, build_velo};
    use crate::distributed::transport::dataset_velo::DatasetClient;
    use aiperf_core::protocol::controller::join::TrustMode;

    /// The plugin mounts on a hub, registers the fan-out velo handlers, and a real worker group
    /// subscribes over the hub anchor and builds its owned index — proving the dataset
    /// plane rides the one hub instance.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn plugin_mounts_and_serves_fanout_over_the_hub() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let velo = build_velo(BindSpec::TcpListener(listener))
            .await
            .expect("hub velo");
        let controller_peer = velo.messenger().peer_info();
        let hub_velo = velo.clone();

        let publisher = DatasetPublisher::<WirePayload>::new();
        let chunk = |ids: std::ops::Range<u64>| {
            ids.map(|request_id| DatasetRequest {
                request_id,
                payload: format!("req-{request_id}").into_bytes(),
            })
            .collect::<Vec<_>>()
        };
        publisher.add(chunk(0..6));
        publisher.add(chunk(6..12));
        publisher.finalize();

        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard");
        let plugin = DatasetHubPlugin::new(publisher.clone(), controller_guard.clone(), None);
        let mut hub = Hub::new(velo);
        hub.register(Box::new(plugin))
            .expect("register dataset plugin");
        assert_eq!(hub.prefixes().collect::<Vec<_>>(), vec!["/dataset"]);

        // Serve so the diagnostic HTTP surface is reachable too.
        let server = hub
            .serve(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .expect("serve hub");

        // A real worker group subscribes over the hub's velo anchor and builds its owned index.
        let worker_group_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        // The admitted-session guard reads the peer through the messenger's
        // registry, so the fixture registers the worker on the hub's velo the
        // way the join handshake would.
        hub_velo
            .register_peer(worker_group_velo.messenger().peer_info())
            .expect("register worker on the hub messenger");
        controller_guard
            .prepare(
                MemberId::WorkerGroup(0),
                [7; 16],
                worker_group_velo.messenger().peer_info(),
                None,
            )
            .expect("prepare worker session")
            .commit();
        let guard = AdmittedSessionGuard::worker(TrustMode::Token, 0).expect("worker guard");
        guard
            .prepare(
                MemberId::WorkerGroup(0),
                [7; 16],
                controller_peer.clone(),
                None,
            )
            .expect("prepare controller session")
            .commit();
        let index = DatasetClient::build_owned_index(
            worker_group_velo,
            &controller_peer,
            0,
            &guard,
            |id| id % 3 == 0,
            None,
        )
        .await
        .expect("build index");
        let expected: Vec<u64> = (0..12).filter(|id| id % 3 == 0).collect();
        assert_eq!(
            index.owned_ids(),
            expected,
            "worker group 0 of 3 owned set over hub"
        );

        // The dual-surface diagnostic reports the same publisher chunk count. Raw hyper
        // GET (direct `TcpStream::connect`, so ambient proxy settings are never consulted).
        let body = http_get_json(server.http_addr(), "/dataset/status").await;
        assert_eq!(body["chunk_count"], 2, "diagnostic reports the two chunks");
        assert_eq!(body["subscribe_handler"], HANDLER_DATASET_SUBSCRIBE);

        server.shutdown().await;
    }

    /// GET `path` over a raw hyper client (no ambient proxy) and decode the JSON body.
    async fn http_get_json(addr: std::net::SocketAddr, path: &str) -> serde_json::Value {
        use http_body_util::{BodyExt, Empty};
        use hyper_util::rt::TokioIo;

        let stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let request = hyper::Request::builder()
            .method("GET")
            .uri(path)
            .header(hyper::header::HOST, "localhost")
            .body(Empty::<bytes::Bytes>::new())
            .expect("build request");
        let response = sender.send_request(request).await.expect("send request");
        assert!(
            response.status().is_success(),
            "http status {}",
            response.status()
        );
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        serde_json::from_slice(&bytes).expect("decode json")
    }
}

#[cfg(test)]
mod prepared_slot_tests {
    use super::*;
    use crate::distributed::prepared_corpus::PreparedCorpusArchive;

    fn slot() -> Arc<Mutex<Option<Arc<PreparedCorpusArchive>>>> {
        Arc::new(Mutex::new(None))
    }

    #[test]
    fn an_unpublished_slot_reads_as_absent() {
        assert!(current_prepared(&slot()).is_none());
    }

    #[test]
    fn publishing_after_mount_is_visible_through_the_same_slot() {
        let slot = slot();
        // A worker reading before publication sees "not announced", never an
        // empty corpus.
        assert!(current_prepared(&slot).is_none());

        publish_prepared_corpus(&slot, PreparedCorpusArchive::publish(vec![5u8; 256]));

        let published = current_prepared(&slot).expect("published archive is visible");
        assert_eq!(published.bytes().len(), 256);
        assert_eq!(published.identity().verify(published.bytes()), Ok(()));
    }

    #[test]
    fn path_publication_waits_for_a_nonempty_file_then_caches_it() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("corpus.zst");
        let slot = slot();
        assert!(published_prepared_from_path(&slot, None).unwrap().is_none());
        assert!(
            published_prepared_from_path(&slot, Some(&path))
                .unwrap()
                .is_none()
        );
        std::fs::write(&path, []).unwrap();
        assert!(
            published_prepared_from_path(&slot, Some(&path))
                .unwrap()
                .is_none()
        );

        let bytes = b"immutable compressed wire bytes";
        std::fs::write(&path, bytes).unwrap();
        let archive = published_prepared_from_path(&slot, Some(&path))
            .unwrap()
            .unwrap();
        assert_eq!(archive.bytes(), bytes);
        assert_eq!(archive.identity().verify(bytes), Ok(()));
        std::fs::write(&path, b"replacement must not change the announcement").unwrap();
        let cached = published_prepared_from_path(&slot, Some(&path))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&archive, &cached));
        std::fs::remove_file(&path).unwrap();
        assert!(Arc::ptr_eq(
            &archive,
            &published_prepared_from_path(&slot, Some(&path))
                .unwrap()
                .unwrap(),
        ));
    }

    #[tokio::test]
    async fn path_publication_errors_are_server_errors_without_path_disclosure() {
        use axum::response::IntoResponse;
        use http_body_util::BodyExt;

        let directory = tempfile::tempdir().unwrap();
        let slot = slot();
        let error = published_prepared_from_path(&slot, Some(directory.path())).unwrap_err();
        assert!(matches!(error, PreparedPublicationError::Open));
        assert!(current_prepared(&slot).is_none());
        for error in [
            error,
            PreparedPublicationError::Metadata,
            PreparedPublicationError::Read,
        ] {
            let response = error.into_response();
            assert_eq!(
                response.status(),
                axum::http::StatusCode::INTERNAL_SERVER_ERROR
            );
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let text = std::str::from_utf8(&body).unwrap();
            assert!(text.contains("prepared corpus publication"));
            assert!(!text.contains(directory.path().to_str().unwrap()));
        }
        // A failed read does not poison the publication slot or cache absence.
        let path = directory.path().join("recovered.zst");
        std::fs::write(&path, b"recovered").unwrap();
        assert!(
            published_prepared_from_path(&slot, Some(&path))
                .unwrap()
                .is_some()
        );
    }

    #[cfg(unix)]
    #[test]
    fn path_publication_refuses_symlinks_without_caching_them() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.zst");
        let link = directory.path().join("link.zst");
        std::fs::write(&target, b"not followed").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let slot = slot();
        assert!(matches!(
            published_prepared_from_path(&slot, Some(&link)),
            Err(PreparedPublicationError::Open),
        ));
        assert!(current_prepared(&slot).is_none());
    }

    #[tokio::test]
    async fn manifest_and_archive_serve_the_same_cached_path_publication() {
        use http_body_util::BodyExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("corpus.zst");
        let bytes = b"one publication for every worker";
        std::fs::write(&path, bytes).unwrap();
        let prepared = slot();
        let archive = published_prepared_from_path(&prepared, Some(&path))
            .unwrap()
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        let status = Arc::new(DatasetStatus {
            prefix: DATASET_PREFIX.to_owned(),
            publisher: None,
            prepared,
            load_gate: tokio::sync::Mutex::new(()),
        });
        let manifest = http_prepared_manifest(State(Arc::clone(&status))).await;
        assert_eq!(manifest.status(), axum::http::StatusCode::OK);
        let body = manifest.into_body().collect().await.unwrap().to_bytes();
        let manifest: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(manifest["digest"], archive.identity().digest());
        assert_eq!(manifest["byte_len"], bytes.len());
        let response = http_prepared_archive(State(status)).await;
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CONTENT_TYPE],
            "application/zstd"
        );
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .as_ref(),
            bytes
        );
    }

    fn status_over(prepared: Arc<Mutex<Option<Arc<PreparedCorpusArchive>>>>) -> DatasetStatus {
        DatasetStatus {
            prefix: DATASET_PREFIX.to_owned(),
            publisher: None,
            prepared,
            load_gate: tokio::sync::Mutex::new(()),
        }
    }

    #[tokio::test]
    async fn an_absent_or_empty_publication_is_not_published_not_an_error() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing.zst");
        let empty = directory.path().join("empty.zst");
        std::fs::write(&empty, []).unwrap();
        let status = status_over(slot());
        assert!(
            published_prepared_at(&status, None)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            published_prepared_at(&status, Some(&missing))
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            published_prepared_at(&status, Some(&empty))
                .await
                .unwrap()
                .is_none()
        );
        assert!(current_prepared(&status.prepared).is_none());
    }

    #[tokio::test]
    async fn concurrent_first_requests_share_one_cached_publication() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("corpus.zst");
        std::fs::write(&path, b"one read for every concurrent worker").unwrap();
        let status = Arc::new(status_over(slot()));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let status = Arc::clone(&status);
            let path = path.clone();
            tasks.push(tokio::spawn(async move {
                published_prepared_at(&status, Some(&path))
                    .await
                    .unwrap()
                    .unwrap()
            }));
        }
        let first = tasks.remove(0).await.unwrap();
        for task in tasks {
            assert!(Arc::ptr_eq(&first, &task.await.unwrap()));
        }
    }

    #[test]
    fn a_poisoned_slot_still_publishes_and_reads() {
        let slot = slot();
        let poisoner = Arc::clone(&slot);
        let _ = std::thread::spawn(move || {
            let _guard = poisoner.lock().unwrap();
            panic!("poison the slot");
        })
        .join();

        publish_prepared_corpus(&slot, PreparedCorpusArchive::publish(vec![1u8; 32]));
        assert_eq!(
            current_prepared(&slot)
                .expect("recovered")
                .identity()
                .byte_len(),
            32
        );
    }
}
