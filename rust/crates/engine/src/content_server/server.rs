// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-owned HTTP server and full-response lifecycle instrumentation.
//!
//! Routes, startup, directory validation, traversal confinement, captured
//! fields, and interval definitions are implemented here.
//!
//! Served files are confined by descriptor custody, not by path checks: the
//! server holds a no-follow descriptor for the content root for its whole
//! lifetime and resolves every request one component at a time relative to
//! the descriptor it already holds, never letting the kernel follow a link.
//! A symlink met on the walk is read relative to its held parent, resolved
//! lexically, and followed only when the result stays inside the root, by
//! re-walking it from the root with the same no-follow opens. A path swapped
//! for a link between requests, or during one, therefore cannot redirect the
//! open outside the root. On Windows, symlinks and junctions are resolved the
//! same way; any other reparse point is refused.
//!
//! Directory descriptors on the walk are traverse-only (`O_PATH` on Linux,
//! `O_SEARCH` on Apple targets), so a root or subdirectory without list access
//! stays servable. A failed open is classified as [`HeldContentError`]: link,
//! special-file, name and permission refusals answer 403, an unreachable entry
//! answers 404, and an operational I/O failure answers 500 and is logged.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::File;
use std::io;
use std::net::{Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use aiperf_core::fsio::artifact_file::{
    open_directory_at_for_children, open_directory_no_follow_for_children, open_regular_file_at,
};
use aiperf_core::model::exchange::redact::{
    REDACTED_VALUE, is_sensitive_header_name, redact_query_string,
};
use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, Method, Request, Response, StatusCode, Version, header};
use axum::middleware::{self, Next};
use axum::routing::get;
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use httpdate::HttpDate;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::service::TowerToHyperService;
use percent_encoding::percent_decode_str;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::io::ReaderStream;
use tower_service::Service;

use crate::content_server::model::{
    ContentRecordSender, ContentRequestRecord, ContentServerStatus, RequestTrackerSnapshot,
};
use crate::content_server::tracker::{
    ContentServerClock, RequestTracker, SystemContentServerClock,
};
use crate::content_server::{ContentServerError, Result};

/// Listener, serving-root, and bounded tracking policy for one run.
#[derive(Clone, Debug)]
pub struct ContentServerConfig {
    /// Host/interface to bind and advertise.
    pub host: String,
    /// TCP port. `0` is accepted by the library for isolated tests; the runner
    /// adapter accepts only `1..=65535`.
    pub port: u16,
    /// Existing directory to serve, or `None` for a run-scoped temporary root.
    pub content_dir: Option<PathBuf>,
    /// Maximum number of recent request records to retain.
    pub max_tracked_records: usize,
    /// Optional streaming sink; when set, every completed record is forwarded
    /// to the media-fetch aggregator in addition to bounded retention.
    pub record_sink: Option<ContentRecordSender>,
}

/// Control interface for a running content server.
#[async_trait]
pub trait ContentServerRuntime: fmt::Debug + Send {
    /// Current listener status.
    fn status(&self) -> ContentServerStatus;
    /// Actual bound socket address (useful when port `0` was requested).
    fn local_addr(&self) -> SocketAddr;
    /// Clone an internally consistent request-tracker snapshot.
    fn request_snapshot(&self) -> RequestTrackerSnapshot;
    /// Stop accepting requests, drain active connections within the lifecycle
    /// bound, and abort any connections that remain.
    async fn shutdown(&mut self) -> Result<()>;
}

/// Injectable construction seam for one run-owned content server.
#[async_trait]
pub trait ContentServerFactory: fmt::Debug + Send + Sync {
    /// Bind the listener and return only after the socket is ready.
    async fn start(&self, config: ContentServerConfig) -> Result<Box<dyn ContentServerRuntime>>;
}

/// Axum/tower-http server factory with an injectable two-clock source.
#[derive(Clone)]
pub struct NativeContentServerFactory {
    clock: Arc<dyn ContentServerClock>,
}

impl fmt::Debug for NativeContentServerFactory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeContentServerFactory")
            .field("clock", &self.clock)
            .finish()
    }
}

impl Default for NativeContentServerFactory {
    fn default() -> Self {
        Self {
            clock: Arc::new(SystemContentServerClock::default()),
        }
    }
}

impl NativeContentServerFactory {
    /// Bind request tracking to an alternate wall/monotonic clock.
    pub fn new(clock: Arc<dyn ContentServerClock>) -> Self {
        Self { clock }
    }
}

/// Read-buffer capacity for a streamed file body; recorded `body_chunk_count`
/// values are chunk counts at this size.
const SERVE_CHUNK_BYTES: usize = 64 * 1024;

/// Graceful connection drain must not hold run finalization hostage to a peer
/// that keeps a media response open without consuming it.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Bound on reaping connection tasks after the graceful drain expires. The
/// serving task aborts its connection `JoinSet` and awaits it; that wait is
/// expected to be immediate because an aborted task finishes at its next poll,
/// but it is bounded so a task stuck in a non-cancellable section cannot hold
/// shutdown open. Exceeding it falls back to aborting the serving task itself.
const SHUTDOWN_ABORT_REAP_TIMEOUT: Duration = Duration::from_secs(1);

/// Most symlinks one request may follow, matching Linux's `MAXSYMLINKS`.
const MAX_SYMLINK_HOPS: usize = 40;

/// Linux's `PATH_MAX`: the longest path, and the longest link target, the
/// kernel accepts. A name and its separator take at least two bytes, so one
/// such path names at most `PATH_MAX / 2` components.
const PATH_MAX_BYTES: usize = 4096;

/// Most components one link target the kernel can store names: a target is at
/// most `PATH_MAX - 1` bytes and a name with its separator takes two.
const MAX_LINK_TARGET_COMPONENTS: usize = PATH_MAX_BYTES / 2;

/// Most components a request of `request_components` names may hold pending
/// after following links: the original request plus one maximal link target
/// per allowed hop.
///
/// Derived, not chosen. Following one link replaces one pending name with its
/// target, so after `k` hops through targets the kernel can store the walk
/// holds at most `request_components + k * (MAX_LINK_TARGET_COMPONENTS - 1)`
/// names, which is always under this bound. The bound therefore refuses no
/// request whose links the kernel could store, at any tree depth: the request
/// itself is not limited to `PATH_MAX` (the walk opens one component at a
/// time, so a tree deeper than `PATH_MAX` is served), and it is counted in
/// full rather than assumed to fit in one `PATH_MAX` path. It is a guard on
/// per-request state for targets no kernel-stored link carries (for example
/// an oversized Windows reparse target), not a tree-depth limit. Because
/// `http` refuses a URI over 65534 bytes, a request names at most 32767
/// components, so one request holds at most 32767 + 40 × 2048 = 114687
/// pending names. A planted link that names itself first (`l -> l/x/x/...`)
/// re-prepends its target on every hop and is stopped by the hop limit
/// within that bound.
fn resolved_component_limit(request_components: usize) -> usize {
    request_components.saturating_add(MAX_SYMLINK_HOPS * MAX_LINK_TARGET_COMPONENTS)
}

#[derive(Clone)]
struct ServerState {
    tracker: Arc<RequestTracker>,
    clock: Arc<dyn ContentServerClock>,
    /// No-follow, traverse-only descriptor for the content root, held for the
    /// server's lifetime; every request resolves relative to it.
    root: Arc<File>,
    /// Absolute spellings of `root`: the canonical path first, then the
    /// authored one when it differs (for example through a symlinked
    /// ancestor). Used only to recognize absolute symlink targets that point
    /// inside the root; never opened per request.
    root_spellings: Vec<PathBuf>,
}

struct NativeContentServerRuntime {
    status: ContentServerStatus,
    local_addr: SocketAddr,
    tracker: Arc<RequestTracker>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    /// Hard-abort signal for the serving task's connection `JoinSet`. Sent only
    /// after the graceful drain bound expires, so connection tasks are aborted
    /// *and awaited* before the serving root is released.
    abort_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<std::io::Result<()>>>,
    _temporary_directory: Option<TempDir>,
}

impl fmt::Debug for NativeContentServerRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeContentServerRuntime")
            .field("status", &self.status)
            .field("local_addr", &self.local_addr)
            .finish_non_exhaustive()
    }
}

impl NativeContentServerRuntime {
    async fn shutdown_with_timeouts(
        &mut self,
        drain_timeout: Duration,
        reap_timeout: Duration,
    ) -> Result<()> {
        if let Some(shutdown) = self.shutdown_tx.take() {
            let _ = shutdown.send(());
        }
        // The serving handle stays in `self.task` through every wait. Cancelling
        // this future therefore lets `Drop` abort the task rather than detaching
        // a live server; only an observed terminal join releases the handle.
        let drain = match self.task.as_mut() {
            Some(task) => Some(tokio::time::timeout(drain_timeout, task).await),
            None => None,
        };
        let serving_result = match drain {
            None => {
                self.task = None;
                Ok(())
            }
            Some(Ok(Ok(serving))) => {
                self.task = None;
                serving.map_err(|source| {
                    ContentServerError::io("serving content-server connections", source)
                })
            }
            Some(Ok(Err(error))) => {
                self.task = None;
                Err(ContentServerError::Task(error.to_string()))
            }
            Some(Err(_)) => {
                // Graceful drain expired. Ask `serve_http` to abort and reap
                // its connection `JoinSet`, then give it a short bounded
                // window to do so. Dropping the `JoinSet` without waiting
                // would let connection tasks outlive `shutdown` while still
                // holding open handles under the temporary root, which
                // makes its removal fail on Windows.
                if let Some(abort) = self.abort_tx.take() {
                    let _ = abort.send(());
                }
                let reap = match self.task.as_mut() {
                    Some(task) => Some(tokio::time::timeout(reap_timeout, task).await),
                    None => None,
                };
                match reap {
                    Some(Ok(Ok(Ok(())))) => {
                        self.task = None;
                    }
                    Some(Ok(Ok(Err(error)))) => {
                        tracing::debug!(
                            %error,
                            "content-server serving task failed while reaping aborted connections"
                        );
                        self.task = None;
                    }
                    Some(Ok(Err(error))) => {
                        tracing::debug!(
                            %error,
                            "content-server serving task failed to join after abort"
                        );
                        self.task = None;
                    }
                    Some(Err(_)) => {
                        // Reaping itself did not finish. Abort the serving task
                        // and bound that terminal join too. If even an aborted
                        // task cannot finish (for example, it is stuck in
                        // blocking code), retain its handle in `self`: dropping
                        // this shutdown future must never silently detach work
                        // that the owner still believes is being reaped.
                        if let Some(task) = self.task.as_mut() {
                            task.abort();
                            if tokio::time::timeout(reap_timeout, task).await.is_ok() {
                                self.task = None;
                            } else {
                                tracing::warn!(
                                    "content-server serving task did not join after abort; retaining its aborted handle"
                                );
                            }
                        }
                    }
                    None => {}
                }
                Err(ContentServerError::ShutdownTimeout {
                    timeout: drain_timeout,
                })
            }
        };
        self.status.enabled = false;
        let cleanup_result = match self._temporary_directory.take() {
            Some(temporary_directory) => temporary_directory.close().map_err(|source| {
                ContentServerError::io("removing temporary content-server directory", source)
            }),
            None => Ok(()),
        };
        // Never discard a cleanup failure: on the timeout path above it is the
        // only signal that the serving root leaked.
        if let Err(error) = &cleanup_result {
            tracing::warn!(
                error = %error,
                "content-server temporary root cleanup failed during shutdown"
            );
        }
        serving_result.and(cleanup_result)
    }
}

#[async_trait]
impl ContentServerRuntime for NativeContentServerRuntime {
    fn status(&self) -> ContentServerStatus {
        self.status.clone()
    }

    fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    fn request_snapshot(&self) -> RequestTrackerSnapshot {
        self.tracker.snapshot()
    }

    async fn shutdown(&mut self) -> Result<()> {
        self.shutdown_with_timeouts(SHUTDOWN_DRAIN_TIMEOUT, SHUTDOWN_ABORT_REAP_TIMEOUT)
            .await
    }
}

impl Drop for NativeContentServerRuntime {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown_tx.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// Serve connections in owned tasks so the top-level task can abort and *reap*
/// every live HTTP/1 connection. `axum::serve` detaches these tasks, which can
/// retain the router's media-record sender after the top-level task is aborted.
///
/// HTTP/2 streams are not in this `JoinSet`: hyper runs each stream in its own
/// task on its executor. Dropping the connection future tears the h2 connection
/// down, which signals every stream to end; it does not abort them
/// individually. They hold no path to a hang, but the bounded drain below
/// covers only the connection tasks it owns.
async fn serve_http(
    mut listener: TcpListener,
    app: Router,
    mut shutdown_rx: oneshot::Receiver<()>,
    mut abort_rx: oneshot::Receiver<()>,
) -> io::Result<()> {
    let mut make_service = app.into_make_service_with_connect_info::<SocketAddr>();
    let mut connections = JoinSet::new();
    let (connection_shutdown, _) = watch::channel(());
    loop {
        tokio::select! {
            _ = &mut shutdown_rx => break,
            joined = connections.join_next(), if !connections.is_empty() => {
                if let Some(Err(error)) = joined {
                    tracing::debug!(%error, "content-server connection task failed to join");
                }
            }
            (stream, address) = axum::serve::Listener::accept(&mut listener) => {
                let app = make_service
                    .call(address)
                    .await
                    .unwrap_or_else(|error| match error {});
                let mut connection_shutdown = connection_shutdown.subscribe();
                connections.spawn(async move {
                    let io = TokioIo::new(stream);
                    let mut builder = hyper_util::server::conn::auto::Builder::new(
                        TokioExecutor::new(),
                    );
                    builder.http2().enable_connect_protocol();
                    let connection = builder
                        .serve_connection_with_upgrades(io, TowerToHyperService::new(app));
                    tokio::pin!(connection);
                    let result = tokio::select! {
                        result = &mut connection => result,
                        _ = connection_shutdown.changed() => {
                            connection.as_mut().graceful_shutdown();
                            connection.await
                        }
                    };
                    if let Err(error) = result {
                        tracing::debug!(%address, %error, "content-server connection closed with an error");
                    }
                });
            }
        }
    }
    drop(listener);
    connection_shutdown.send_modify(|_| {});
    while !connections.is_empty() {
        tokio::select! {
            _ = &mut abort_rx => {
                // `JoinSet::shutdown` aborts every remaining task *and* waits
                // for it, so the serving root is safe to release afterwards.
                connections.shutdown().await;
                return Ok(());
            }
            joined = connections.join_next() => {
                if let Some(Err(error)) = joined {
                    tracing::debug!(%error, "content-server connection task failed to join");
                }
            }
        }
    }
    Ok(())
}

#[async_trait]
impl ContentServerFactory for NativeContentServerFactory {
    async fn start(&self, config: ContentServerConfig) -> Result<Box<dyn ContentServerRuntime>> {
        if config.host.trim().is_empty() || config.host.trim() != config.host {
            return Err(ContentServerError::invalid(
                "content-server host must be non-empty and contain no surrounding whitespace",
            ));
        }
        let authored_root = config
            .content_dir
            .as_deref()
            .and_then(|path| std::path::absolute(path).ok());
        let (content_dir, temporary_directory) = prepare_content_directory(config.content_dir)?;
        let authored_root = authored_root.or_else(|| {
            temporary_directory
                .as_ref()
                .map(|temporary| temporary.path().to_path_buf())
        });
        let root_spellings = std::iter::once(content_dir.clone())
            .chain(authored_root.filter(|authored| *authored != content_dir))
            .collect();
        let root = open_directory_no_follow_for_children(&content_dir).map_err(|error| {
            let kind = error
                .downcast_ref::<io::Error>()
                .map_or(io::ErrorKind::Other, io::Error::kind);
            ContentServerError::io(
                format!("opening content directory {}", content_dir.display()),
                io::Error::new(kind, format!("{error:#}")),
            )
        })?;
        let listener = TcpListener::bind((config.host.as_str(), config.port))
            .await
            .map_err(|source| {
                ContentServerError::io(
                    format!("binding content server to {}:{}", config.host, config.port),
                    source,
                )
            })?;
        let local_addr = listener.local_addr().map_err(|source| {
            ContentServerError::io("reading content-server listener address", source)
        })?;
        let base_url = format!(
            "http://{}:{}",
            advertised_host(&config.host),
            local_addr.port()
        );
        let tracker = Arc::new(RequestTracker::new_with_sink(
            config.max_tracked_records,
            config.record_sink,
        ));
        let state = Arc::new(ServerState {
            tracker: tracker.clone(),
            clock: self.clock.clone(),
            root: Arc::new(root),
            root_spellings,
        });
        let app = Router::new()
            .route("/healthz", get(|| async { "ok" }))
            .fallback(serve_content)
            .layer(middleware::from_fn_with_state(state.clone(), track_request))
            .with_state(state);
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (abort_tx, abort_rx) = oneshot::channel();
        let task = tokio::spawn(serve_http(listener, app, shutdown_rx, abort_rx));

        Ok(Box::new(NativeContentServerRuntime {
            status: ContentServerStatus {
                enabled: true,
                base_url,
                content_dir,
                reason: None,
            },
            local_addr,
            tracker,
            shutdown_tx: Some(shutdown_tx),
            abort_tx: Some(abort_tx),
            task: Some(task),
            _temporary_directory: temporary_directory,
        }))
    }
}

fn prepare_content_directory(authored: Option<PathBuf>) -> Result<(PathBuf, Option<TempDir>)> {
    match authored {
        Some(path) => {
            let canonical = path.canonicalize().map_err(|source| {
                ContentServerError::io(
                    format!("resolving content directory {}", path.display()),
                    source,
                )
            })?;
            if !canonical.is_dir() {
                return Err(ContentServerError::invalid(format!(
                    "content directory is not a directory: {}",
                    canonical.display()
                )));
            }
            Ok((canonical, None))
        }
        None => {
            let temporary = tempfile::Builder::new()
                .prefix("aiperf_content_")
                .tempdir()
                .map_err(|source| {
                    ContentServerError::io("creating temporary content-server directory", source)
                })?;
            let canonical = temporary.path().canonicalize().map_err(|source| {
                ContentServerError::io("resolving temporary content-server directory", source)
            })?;
            Ok((canonical, Some(temporary)))
        }
    }
}

fn advertised_host(host: &str) -> String {
    if host.parse::<Ipv6Addr>().is_ok() {
        format!("[{host}]")
    } else {
        host.to_owned()
    }
}

async fn track_request(
    State(state): State<Arc<ServerState>>,
    request: Request<Body>,
    next: Next,
) -> Response<Body> {
    let arrival_wall_ns = state.clock.wall_time_ns();
    let arrival_mono_ns = state.clock.monotonic_ns();
    let method = request.method().to_string();
    let raw_path = request.uri().path().to_owned();
    let path = percent_decode_str(&raw_path)
        .decode_utf8_lossy()
        .into_owned();
    // The query is untrusted listener input that reaches the record artifact,
    // its `Debug`, and the media-metrics log. Redact credential-bearing
    // parameter values at ingest; names and non-sensitive pairs keep their
    // bytes so the `rid`/`mi`/`td` correlation tags still parse.
    let query_string = redact_query_string(request.uri().query().unwrap_or_default());
    let http_version = http_version(request.version());
    let client = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|info| info.0);
    let request_headers = headers_to_map(request.headers());

    let response = next.run(request).await;
    let response_ready_ns = state.clock.monotonic_ns();
    let status_code = response.status().as_u16();
    let response_headers = headers_to_map(response.headers());
    let content_type = response_headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "application/octet-stream".into());
    let (parts, body) = response.into_parts();
    let pending = PendingRecord {
        tracker: state.tracker.clone(),
        clock: state.clock.clone(),
        arrival_wall_ns,
        arrival_mono_ns,
        response_ready_ns,
        method,
        path,
        query_string,
        http_version,
        client_host: client
            .map(|address| address.ip().to_string())
            .unwrap_or_default(),
        client_port: client.map(|address| address.port()).unwrap_or_default(),
        request_headers,
        status_code,
        content_type,
        response_headers,
        body_bytes: 0,
        body_chunk_count: 0,
        expected_body_bytes: None,
        first_body_ns: None,
        last_body_ns: None,
        finished: false,
    };
    Response::from_parts(parts, Body::new(TrackedBody::new(body, pending)))
}

/// The request path beneath `/content`, or `None` for a path outside it.
fn content_relative_path(uri_path: &str) -> Option<&str> {
    if uri_path == "/content" || uri_path == "/content/" {
        Some("")
    } else {
        uri_path.strip_prefix("/content/")
    }
}

/// Serves one confined file: GET and HEAD, `Content-Type` by extension,
/// `Accept-Ranges`/single byte ranges, `Last-Modified` and the
/// `If-Modified-Since`/`If-Unmodified-Since` preconditions.
///
/// Another method answers 405 before the path is decoded or the filesystem
/// is touched, so the answer cannot depend on whether the target exists. A
/// `..`, root or drive-prefix component answers 403 before any filesystem
/// access, and on Windows a name the confined-open primitive refuses answers
/// 404 before any open (a link target's names get the same screen in
/// [`next_walk`]). Every other refusal comes from the confined walk and
/// is mapped by [`HeldContentError::status`]. The content type follows the
/// requested name, not a link target's.
async fn serve_content(
    State(state): State<Arc<ServerState>>,
    request: Request<Body>,
) -> Response<Body> {
    let Some(authored) = content_relative_path(request.uri().path()) else {
        return empty_response(StatusCode::NOT_FOUND);
    };
    let method = request.method();
    if method != Method::GET && method != Method::HEAD {
        return method_not_allowed_response();
    }
    let Ok(decoded) = percent_decode_str(authored).decode_utf8() else {
        return refusal(StatusCode::NOT_FOUND);
    };
    let mut names = Vec::new();
    for component in Path::new(decoded.as_ref()).components() {
        match component {
            std::path::Component::Normal(name) => names.push(name.to_os_string()),
            std::path::Component::CurDir => {}
            std::path::Component::Prefix(_)
            | std::path::Component::RootDir
            | std::path::Component::ParentDir => return refusal(StatusCode::FORBIDDEN),
        }
    }
    let Some(leaf) = names.last().cloned() else {
        // The root itself is a directory.
        return refusal(StatusCode::NOT_FOUND);
    };
    // The Windows primitive refuses these names with the same `InvalidInput`
    // it uses for a reparse point, so they are told apart here, after every
    // component has passed the traversal check above.
    if names.iter().any(|name| primitive_refuses_name(name)) {
        return refusal(StatusCode::NOT_FOUND);
    }
    #[cfg(all(test, unix))]
    pause_after_content_validation(
        &names
            .iter()
            .fold(state.root_spellings[0].clone(), |path, name| {
                path.join(name)
            }),
    )
    .await;
    let lookup_state = state.clone();
    let opened = tokio::task::spawn_blocking(move || {
        open_confined(&lookup_state.root, &lookup_state.root_spellings, names)
    })
    .await;
    let file = match opened {
        Ok(Ok(file)) => file,
        Ok(Err(error)) => return held_error_response(error),
        Err(error) => {
            tracing::error!(error = %error, "content file open task failed");
            return refusal(StatusCode::INTERNAL_SERVER_ERROR);
        }
    };
    file_response(file, &leaf, method == Method::HEAD, request.headers()).await
}

/// Why the confined walk produced no servable regular file.
#[derive(Debug)]
enum HeldContentError {
    /// No reachable regular file: a missing entry, a directory, a
    /// non-directory intermediate component, or a name the primitive rejects.
    NotFound,
    /// A link, special-file, name or permission refusal, including a symlink
    /// that leaves the root, loops, or exceeds [`MAX_SYMLINK_HOPS`] or
    /// [`resolved_component_limit`].
    Forbidden,
    /// An operational I/O failure that proves nothing about the path.
    Io(io::Error),
}

impl HeldContentError {
    fn status(&self) -> StatusCode {
        match self {
            Self::NotFound => StatusCode::NOT_FOUND,
            Self::Forbidden => StatusCode::FORBIDDEN,
            Self::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// The refusal for a failed confined open; an operational failure is logged.
///
/// The log carries only the OS error, which names no path: the request path is
/// untrusted input and the root is recorded once in the server status.
fn held_error_response(error: HeldContentError) -> Response<Body> {
    if let HeldContentError::Io(source) = &error {
        tracing::error!(error = %source, "opening confined content file failed");
    }
    refusal(error.status())
}

/// Opens the non-empty component list `request` beneath the held root.
///
/// Each step opens a single native component relative to the descriptor the
/// previous step returned, with no-follow semantics, so the kernel never
/// follows a link and a concurrent swap of an already-walked path cannot
/// redirect the walk. Intermediate directories are opened traverse-only, so
/// they need search but not list permission. When a component is a symlink
/// (or, on Windows, a junction), its target is read relative to the held
/// parent ([`read_link_at`]) and resolved lexically against the directory
/// holding it ([`resolve_in_root`]); a result inside the root replaces the
/// walked prefix and the walk restarts from the root descriptor. Every hop is
/// therefore itself a descriptor-relative no-follow walk. The
/// [`MAX_SYMLINK_HOPS`]-plus-first link and a resolution leaving more than
/// [`resolved_component_limit`] names to walk are refused.
///
/// Loops need no history: every pass of the outer loop either returns or
/// follows exactly one link, and each inner pass pops one finite component, so
/// a cycle of any shape is refused at the hop limit with at most
/// [`resolved_component_limit`] names held.
///
/// [`read_link_at`]: aiperf_core::fsio::artifact_file::read_link_at
fn open_confined(
    root: &File,
    root_spellings: &[PathBuf],
    request: Vec<OsString>,
) -> std::result::Result<File, HeldContentError> {
    let limit = resolved_component_limit(request.len());
    let mut remaining = VecDeque::from(request);
    let mut hops = 0_usize;
    loop {
        let mut held: Option<File> = None;
        // Lexical location of `held` beneath the root: only real directories
        // opened on this pass, never a link name.
        let mut position: Vec<OsString> = Vec::new();
        let target = loop {
            let Some(name) = remaining.pop_front() else {
                // A link resolved to the root itself, which is a directory.
                return Err(HeldContentError::NotFound);
            };
            let parent = held.as_ref().unwrap_or(root);
            let is_leaf = remaining.is_empty();
            let opened = if is_leaf {
                open_regular_file_at(parent, &name)
            } else {
                open_directory_at_for_children(parent, &name)
            };
            match opened {
                Ok(file) if is_leaf => return Ok(file),
                Ok(directory) => {
                    held = Some(directory);
                    position.push(name);
                }
                Err(error) => match symlink_target(parent, &name) {
                    Some(target) => break target,
                    None => {
                        return Err(open_failure(
                            parent,
                            &name,
                            is_leaf,
                            error.downcast::<io::Error>().ok(),
                        ));
                    }
                },
            }
        };
        hops += 1;
        if hops > MAX_SYMLINK_HOPS {
            return Err(HeldContentError::Forbidden);
        }
        remaining = next_walk(
            root_spellings,
            &position,
            Path::new(&target),
            remaining,
            limit,
        )?;
    }
}

/// The component list the walk restarts with after following one link: the
/// link's `target` resolved beneath the root, then the unwalked `remaining`
/// request. More than `limit` names is refused (403).
///
/// The resolved names get the request's own name screen: a name the confined
/// open primitive refuses answers 404 whether it was requested or reached
/// through a link, rather than the reparse-point 403 its open would map to.
/// The unwalked `remaining` names were screened with the request.
fn next_walk(
    root_spellings: &[PathBuf],
    position: &[OsString],
    target: &Path,
    remaining: VecDeque<OsString>,
    limit: usize,
) -> std::result::Result<VecDeque<OsString>, HeldContentError> {
    let mut resolved = resolve_in_root(root_spellings, position, target)?;
    if resolved.len().saturating_add(remaining.len()) > limit {
        return Err(HeldContentError::Forbidden);
    }
    if resolved.iter().any(|name| primitive_refuses_name(name)) {
        return Err(HeldContentError::NotFound);
    }
    resolved.extend(remaining);
    Ok(VecDeque::from(resolved))
}

/// The target of `name` under `parent` when it is a symlink (on Windows, a
/// symlink or junction).
///
/// Read descriptor-relative, so the link examined is the entry the failed
/// no-follow open saw beneath the held parent. Any other Windows reparse
/// point (for example a cloud-files placeholder) has no target and stays
/// refused by the open itself.
#[cfg(any(unix, windows))]
fn symlink_target(parent: &File, name: &OsStr) -> Option<OsString> {
    aiperf_core::fsio::artifact_file::read_link_at(parent, name).ok()
}

/// The target of `name` under `parent` when it is a symlink.
#[cfg(not(any(unix, windows)))]
fn symlink_target(_parent: &File, _name: &OsStr) -> Option<OsString> {
    None
}

/// Resolves a symlink `target` found in the directory at `position` to a
/// component list beneath the root, or refuses it.
///
/// Resolution is lexical: `..` drops the previous resolved component and may
/// not climb above the root, and an absolute target must lie under the
/// canonical or authored root path. The result is only a request for the next
/// walk, which opens every component again with no-follow semantics.
fn resolve_in_root(
    root_spellings: &[PathBuf],
    position: &[OsString],
    target: &Path,
) -> std::result::Result<Vec<OsString>, HeldContentError> {
    let (mut resolved, relative) = if target.is_absolute() {
        let relative = root_spellings
            .iter()
            .find_map(|root| target.strip_prefix(root).ok())
            .ok_or(HeldContentError::Forbidden)?;
        (Vec::new(), relative)
    } else {
        (position.to_vec(), target)
    };
    for component in relative.components() {
        match component {
            std::path::Component::Normal(name) => resolved.push(name.to_os_string()),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                resolved.pop().ok_or(HeldContentError::Forbidden)?;
            }
            std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                return Err(HeldContentError::Forbidden);
            }
        }
    }
    Ok(resolved)
}

/// Classifies a component that failed to open and is not a readable symlink.
///
/// A directory leaf is "not found"; the probe uses the same no-follow,
/// traverse-only directory open, relative to the held parent. A
/// non-I/O failure is the shared primitive refusing an unsafe single
/// component name (for example an embedded NUL), answered like a missing file.
fn open_failure(
    parent: &File,
    name: &OsStr,
    is_leaf: bool,
    error: Option<io::Error>,
) -> HeldContentError {
    if is_leaf && open_directory_at_for_children(parent, name).is_ok() {
        return HeldContentError::NotFound;
    }
    error.map_or(HeldContentError::NotFound, held_open_error)
}

/// Whether the platform's confined-open primitive refuses `name` with the
/// error it also uses for a link it will not follow, so the name must be
/// screened before the open to answer 404. Only the Windows primitive has
/// such names; the Unix primitive's name refusals are classified after the
/// open.
fn primitive_refuses_name(name: &OsStr) -> bool {
    #[cfg(windows)]
    {
        name.to_str().is_none_or(windows_refuses_name)
    }
    #[cfg(not(windows))]
    {
        let _ = name;
        false
    }
}

/// Whether the Windows confined-open primitive refuses `name` as a single
/// component, mirroring `aiperf_core::fsio::windows_nt`'s component check:
/// empty, `.`/`..`, a separator, the alternate-data-stream `:`, an embedded
/// NUL, or a UTF-16 length its `UNICODE_STRING` cannot carry.
#[cfg(any(windows, test))]
fn windows_refuses_name(name: &str) -> bool {
    name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['\0', '\\', '/', ':'])
        || name.encode_utf16().count().saturating_mul(2) > usize::from(u16::MAX)
}

/// Classifies one confined-open OS error.
///
/// A link loop is matched by raw OS code because `ErrorKind::FilesystemLoop`
/// is still unstable. A name the operating system refuses by its shape (too
/// long or malformed) is a 403 refusal: it names nothing that could exist, so
/// refusing it confirms nothing. Windows names the primitive itself refuses
/// never get here; [`serve_content`] answers them 404 before opening.
fn held_open_error(error: io::Error) -> HeldContentError {
    let raw = error.raw_os_error();
    #[cfg(unix)]
    {
        // `ELOOP` is an `O_NOFOLLOW` refusal of a link that vanished before
        // its target could be read; `EINVAL` refuses the name itself.
        if matches!(raw, Some(libc::ELOOP | libc::EINVAL)) {
            return HeldContentError::Forbidden;
        }
        // `ENXIO` is the open itself refusing a special file before the
        // regular-file guard can: a Unix socket, or a device with no driver.
        // XNU can instead return `EOPNOTSUPP` for a Unix socket. Both are the
        // same type refusal as a FIFO the guard rejects.
        if matches!(raw, Some(libc::ENXIO | libc::EOPNOTSUPP)) {
            return HeldContentError::Forbidden;
        }
    }
    #[cfg(windows)]
    {
        // Sharing (32) and lock (33) violations are operational failures, not
        // proof of a link, wrong type, or authorization refusal.
        if matches!(raw, Some(32 | 33)) {
            return HeldContentError::Io(error);
        }
        // `ERROR_DIRECTORY` (267) is the NT "not a directory" answer.
        if raw == Some(267) {
            return HeldContentError::NotFound;
        }
        // `ensure_kind` refuses a reparse point that is not a readable
        // symlink or junction (or a wrong-type handle) with a synthetic
        // `InvalidInput`; `ERROR_CANT_RESOLVE_FILENAME` (1921) is a link loop.
        if (error.kind() == io::ErrorKind::InvalidInput && raw.is_none()) || raw == Some(1921) {
            return HeldContentError::Forbidden;
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = raw;
    match error.kind() {
        // A non-directory component names no reachable entry.
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => HeldContentError::NotFound,
        // `InvalidData` is the regular-file guard refusing a special file;
        // `InvalidFilename` is `ENAMETOOLONG` on Unix and a malformed or
        // overlong name on Windows.
        io::ErrorKind::PermissionDenied
        | io::ErrorKind::InvalidData
        | io::ErrorKind::InvalidFilename => HeldContentError::Forbidden,
        _ => HeldContentError::Io(error),
    }
}

/// Builds the response for one opened regular file.
///
/// The body is limited to the length sampled from the open descriptor, so a
/// response never carries more bytes than its `Content-Length`; a file that
/// shrinks mid-transfer ends short and is recorded as an incomplete transfer.
/// There is no size cap: served files are operator-selected local media.
async fn file_response(
    file: File,
    name: &OsStr,
    is_head: bool,
    headers: &HeaderMap,
) -> Response<Body> {
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            tracing::error!(error = %error, "reading confined content file metadata failed");
            return refusal(StatusCode::INTERNAL_SERVER_ERROR);
        }
    };
    let size = metadata.len();
    let last_modified = metadata.modified().ok().map(HttpDate::from);
    if let Some(status) = precondition_status(headers, last_modified) {
        return empty_response(status);
    }
    let mime = mime_guess::from_path(Path::new(name))
        .first_raw()
        .unwrap_or("application/octet-stream");
    let mut builder = Response::builder()
        .header(header::CONTENT_TYPE, mime)
        .header(header::ACCEPT_RANGES, "bytes");
    if let Some(last_modified) = last_modified {
        builder = builder.header(header::LAST_MODIFIED, last_modified.to_string());
    }
    let ranges = headers
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            // The parser resolves `bytes=0-` against a zero-length
            // representation to a satisfiable-looking `0-0` span, which would
            // answer 206 with `Content-Range: bytes 0-0/0`. No byte range of an
            // empty representation is satisfiable, so refuse without parsing.
            if size == 0 {
                return Err(());
            }
            http_range_header::parse_range_header(value)
                .and_then(|parsed| parsed.validate(size))
                .map_err(drop)
        });
    let unsatisfiable = |builder: axum::http::response::Builder, body: Body| {
        builder
            .header(header::CONTENT_RANGE, format!("bytes */{size}"))
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .body(body)
    };
    let (builder, start, length) = match ranges {
        None => (builder.status(StatusCode::OK), 0, size),
        Some(Ok(ranges)) => match ranges.as_slice() {
            [range] => (
                builder.status(StatusCode::PARTIAL_CONTENT).header(
                    header::CONTENT_RANGE,
                    format!("bytes {}-{}/{size}", range.start(), range.end()),
                ),
                *range.start(),
                range.end() - range.start() + 1,
            ),
            [] => {
                return build_or_internal_error(unsatisfiable(
                    builder,
                    Body::from("No range found after parsing range header"),
                ));
            }
            _ => {
                return build_or_internal_error(unsatisfiable(
                    builder,
                    Body::from("Cannot serve multipart range requests"),
                ));
            }
        },
        Some(Err(_)) => return build_or_internal_error(unsatisfiable(builder, Body::empty())),
    };
    let builder = builder.header(header::CONTENT_LENGTH, length);
    if is_head {
        return build_or_internal_error(builder.body(Body::empty()));
    }
    let mut file = tokio::fs::File::from_std(file);
    if start > 0
        && let Err(error) = file.seek(io::SeekFrom::Start(start)).await
    {
        tracing::error!(error = %error, "seeking confined content file failed");
        return refusal(StatusCode::INTERNAL_SERVER_ERROR);
    }
    let stream = ReaderStream::with_capacity(file.take(length), SERVE_CHUNK_BYTES);
    build_or_internal_error(builder.body(Body::from_stream(stream)))
}

/// Evaluates `If-Unmodified-Since` (412) then `If-Modified-Since` (304);
/// unparseable dates are ignored.
fn precondition_status(headers: &HeaderMap, last_modified: Option<HttpDate>) -> Option<StatusCode> {
    let date = |name: header::HeaderName| {
        headers
            .get(name)
            .and_then(|value| std::str::from_utf8(value.as_bytes()).ok())
            .and_then(|value| httpdate::parse_http_date(value).ok())
            .map(HttpDate::from)
    };
    if let Some(since) = date(header::IF_UNMODIFIED_SINCE)
        && !last_modified.is_some_and(|modified| since >= modified)
    {
        return Some(StatusCode::PRECONDITION_FAILED);
    }
    if let Some(since) = date(header::IF_MODIFIED_SINCE)
        && last_modified.is_some_and(|modified| since >= modified)
    {
        return Some(StatusCode::NOT_MODIFIED);
    }
    None
}

fn build_or_internal_error(
    built: std::result::Result<Response<Body>, axum::http::Error>,
) -> Response<Body> {
    built.unwrap_or_else(|_| refusal(StatusCode::INTERNAL_SERVER_ERROR))
}

/// Test-only pause points between a request's lexical validation and its
/// confined walk, keyed by the root-joined request path, so a test can swap the
/// filesystem while the request is in flight.
#[cfg(all(test, unix))]
static CONTENT_VALIDATED_BARRIERS: std::sync::OnceLock<
    std::sync::Mutex<BTreeMap<PathBuf, Arc<tokio::sync::Barrier>>>,
> = std::sync::OnceLock::new();

#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
fn install_content_validation_barrier(target: PathBuf) -> Arc<tokio::sync::Barrier> {
    let barriers =
        CONTENT_VALIDATED_BARRIERS.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()));
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    barriers
        .lock()
        .expect("content validation barrier registry is not poisoned")
        .insert(target, barrier.clone());
    barrier
}

#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
fn remove_content_validation_barrier(target: &Path) {
    if let Some(barriers) = CONTENT_VALIDATED_BARRIERS.get() {
        barriers
            .lock()
            .expect("content validation barrier registry is not poisoned")
            .remove(target);
    }
}

/// Waits twice on an installed barrier: once to signal the test that the
/// request is validated, once for the test to finish its swap.
#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
async fn pause_after_content_validation(target: &Path) {
    let Some(barriers) = CONTENT_VALIDATED_BARRIERS.get() else {
        return;
    };
    let barrier = barriers
        .lock()
        .expect("content validation barrier registry is not poisoned")
        .get(target)
        .cloned();
    if let Some(barrier) = barrier {
        barrier.wait().await;
        barrier.wait().await;
    }
}

fn empty_response(status: StatusCode) -> Response<Body> {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = status;
    response
}

fn method_not_allowed_response() -> Response<Body> {
    let mut response = empty_response(StatusCode::METHOD_NOT_ALLOWED);
    response
        .headers_mut()
        .insert(header::ALLOW, header::HeaderValue::from_static("GET,HEAD"));
    response
}

/// A plain-text refusal carrying the status's canonical reason as its body.
fn refusal(status: StatusCode) -> Response<Body> {
    plain_response(status, status.canonical_reason().unwrap_or("Error"))
}

fn plain_response(status: StatusCode, body: &'static str) -> Response<Body> {
    // Built with typed header inserts rather than the fallible builder, so a
    // static response has no error path.
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    response
}

fn http_version(version: Version) -> String {
    match version {
        Version::HTTP_09 => "0.9".into(),
        Version::HTTP_10 => "1.0".into(),
        Version::HTTP_11 => "1.1".into(),
        Version::HTTP_2 => "2".into(),
        Version::HTTP_3 => "3".into(),
        other => format!("{other:?}"),
    }
}

fn headers_to_map(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers
        .keys()
        .map(|name| {
            let values = if is_sensitive_header_name(name.as_str()) {
                REDACTED_VALUE.to_owned()
            } else {
                headers
                    .get_all(name)
                    .iter()
                    .map(|value| latin1(value.as_bytes()))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            (name.as_str().to_ascii_lowercase(), values)
        })
        .collect()
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| char::from(*byte)).collect()
}

struct PendingRecord {
    tracker: Arc<RequestTracker>,
    clock: Arc<dyn ContentServerClock>,
    arrival_wall_ns: u64,
    arrival_mono_ns: u64,
    response_ready_ns: u64,
    method: String,
    path: String,
    query_string: String,
    http_version: String,
    client_host: String,
    client_port: u16,
    request_headers: BTreeMap<String, String>,
    status_code: u16,
    content_type: String,
    response_headers: BTreeMap<String, String>,
    body_bytes: u64,
    body_chunk_count: u64,
    /// Body length the response promised, when the body wrapper could determine
    /// it. Retained on the record so a truncated transfer is identifiable
    /// without re-deriving it from headers.
    expected_body_bytes: Option<u64>,
    first_body_ns: Option<u64>,
    last_body_ns: Option<u64>,
    finished: bool,
}

impl PendingRecord {
    fn observe_body(&mut self, len: usize) {
        if len == 0 {
            return;
        }
        let now = self.clock.monotonic_ns();
        self.first_body_ns.get_or_insert(now);
        self.last_body_ns = Some(now);
        self.body_bytes = self
            .body_bytes
            .saturating_add(u64::try_from(len).unwrap_or(u64::MAX));
        self.body_chunk_count = self.body_chunk_count.saturating_add(1);
    }

    fn finish(&mut self, error: Option<String>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let completed_ns = self.clock.monotonic_ns();
        let first_body_ns = self.first_body_ns.unwrap_or(0);
        let transfer_duration_ns = match (self.first_body_ns, self.last_body_ns) {
            (Some(first), Some(last)) => last.saturating_sub(first),
            _ => 0,
        };
        self.tracker.record(ContentRequestRecord {
            timestamp_ns: self.arrival_wall_ns,
            method: std::mem::take(&mut self.method),
            path: std::mem::take(&mut self.path),
            query_string: std::mem::take(&mut self.query_string),
            http_version: std::mem::take(&mut self.http_version),
            client_host: std::mem::take(&mut self.client_host),
            client_port: self.client_port,
            request_headers: std::mem::take(&mut self.request_headers),
            status_code: self.status_code,
            content_type: std::mem::take(&mut self.content_type),
            response_headers: std::mem::take(&mut self.response_headers),
            body_bytes: self.body_bytes,
            body_chunk_count: self.body_chunk_count,
            expected_body_bytes: self.expected_body_bytes,
            latency_ns: completed_ns.saturating_sub(self.arrival_mono_ns),
            time_to_first_byte_ns: self.response_ready_ns.saturating_sub(self.arrival_mono_ns),
            time_to_first_body_byte_ns: first_body_ns.saturating_sub(self.arrival_mono_ns),
            transfer_duration_ns,
            error,
        });
    }
}

struct TrackedBody {
    inner: Pin<Box<Body>>,
    pending: PendingRecord,
    expected_body_bytes: Option<u64>,
}

impl TrackedBody {
    fn new(inner: Body, pending: PendingRecord) -> Self {
        // HEAD's Content-Length describes the corresponding GET representation,
        // not a body this response promised to transfer. Persisting it beside
        // zero observed body bytes would mislabel every HEAD row as truncated.
        let expected_body_bytes = (pending.method != Method::HEAD.as_str())
            .then(|| {
                pending
                    .response_headers
                    .get("content-length")
                    .and_then(|value| value.parse().ok())
                    .or_else(|| inner.size_hint().exact())
            })
            .flatten();
        let mut pending = pending;
        pending.expected_body_bytes = expected_body_bytes;
        if pending.method == Method::HEAD.as_str() || inner.is_end_stream() {
            // Axum can replace a HEAD response's body after this wrapper is
            // constructed. HEAD is terminal now, with no body to measure, so
            // never let that replacement turn the row into an aborted transfer.
            pending.finish(None);
        }
        Self {
            inner: Box::pin(inner),
            pending,
            expected_body_bytes,
        }
    }
}

impl HttpBody for TrackedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        context: &mut TaskContext<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_frame(context) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.pending.observe_body(data.len());
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.pending.finish(Some(error.to_string()));
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                let error = this.expected_body_bytes.and_then(|expected| {
                    (this.pending.body_bytes < expected).then(|| {
                        format!(
                            "incomplete transfer: response body ended after {} of {expected} bytes",
                            this.pending.body_bytes
                        )
                    })
                });
                this.pending.finish(error);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for TrackedBody {
    fn drop(&mut self) {
        if !self.pending.finished {
            let complete = self.inner.is_end_stream()
                || self
                    .expected_body_bytes
                    .is_some_and(|expected| expected == self.pending.body_bytes);
            let error = (!complete).then(|| "response body dropped before completion".into());
            self.pending.finish(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::atomic::{AtomicU64, Ordering};

    use aiperf_core::config::model::content_server::ContentServerConfig as AuthoredContentServerConfig;
    use axum::http::HeaderValue;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    fn runtime_with_serving_task(task: JoinHandle<io::Result<()>>) -> NativeContentServerRuntime {
        let (shutdown_tx, _shutdown_rx) = oneshot::channel();
        let (abort_tx, _abort_rx) = oneshot::channel();
        NativeContentServerRuntime {
            status: ContentServerStatus {
                enabled: true,
                base_url: String::new(),
                content_dir: PathBuf::new(),
                reason: None,
            },
            local_addr: "127.0.0.1:0".parse().unwrap(),
            tracker: Arc::new(RequestTracker::new(1)),
            shutdown_tx: Some(shutdown_tx),
            abort_tx: Some(abort_tx),
            task: Some(task),
            _temporary_directory: None,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_bounds_a_non_joining_serving_task_and_retains_its_handle() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let task = tokio::spawn(async move {
            // Deliberately block an async worker outside Tokio's cancellation
            // control. The second worker remains free to drive shutdown.
            release_rx.recv().unwrap();
            // Let Tokio observe the abort requested during the blocking poll.
            tokio::task::yield_now().await;
            Ok(())
        });
        let abort_handle = task.abort_handle();
        let mut runtime = runtime_with_serving_task(task);

        let error = runtime
            .shutdown_with_timeouts(Duration::from_millis(10), Duration::from_millis(10))
            .await
            .expect_err("a non-joining task reports the graceful-drain timeout");
        assert!(matches!(error, ContentServerError::ShutdownTimeout { .. }));
        assert!(
            runtime.task.is_some(),
            "a terminal-join timeout must not detach the serving task"
        );
        assert!(
            !abort_handle.is_finished(),
            "the control task is still inside its genuinely blocking section"
        );

        release_tx.send(()).unwrap();
        let join_error = runtime
            .task
            .take()
            .unwrap()
            .await
            .expect_err("the retained serving task was aborted");
        assert!(join_error.is_cancelled());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelling_mid_reap_retains_the_serving_task_for_abort_and_join() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let task = tokio::spawn(async move {
            release_rx.recv().unwrap();
            // Let Tokio observe the abort requested during the blocking poll.
            tokio::task::yield_now().await;
            Ok(())
        });
        let mut runtime = runtime_with_serving_task(task);
        let mut shutdown =
            Box::pin(runtime.shutdown_with_timeouts(Duration::ZERO, Duration::from_secs(60)));

        // A zero drain gets shutdown into its first reap wait. Yield once after
        // that poll, then cancel the future before either reap can complete.
        tokio::select! {
            result = &mut shutdown => panic!("shutdown unexpectedly completed: {result:?}"),
            () = tokio::task::yield_now() => {}
        }
        drop(shutdown);
        let task = runtime
            .task
            .take()
            .expect("cancellation must leave the serving handle with its runtime owner");
        assert!(!task.is_finished());
        task.abort();
        release_tx.send(()).unwrap();
        let join_error = task
            .await
            .expect_err("the retained serving task can be aborted and joined after cancellation");
        assert!(join_error.is_cancelled());
    }

    #[derive(Debug)]
    struct ManualClock {
        wall_ns: u64,
        monotonic_ns: AtomicU64,
    }

    impl ContentServerClock for ManualClock {
        fn wall_time_ns(&self) -> u64 {
            self.wall_ns
        }

        fn monotonic_ns(&self) -> u64 {
            self.monotonic_ns.load(Ordering::Relaxed)
        }
    }

    fn pending_record(tracker: Arc<RequestTracker>, clock: Arc<ManualClock>) -> PendingRecord {
        PendingRecord {
            tracker,
            arrival_wall_ns: clock.wall_time_ns(),
            clock,
            arrival_mono_ns: 100,
            response_ready_ns: 120,
            method: "GET".into(),
            path: "/content/test.bin".into(),
            query_string: String::new(),
            http_version: "1.1".into(),
            client_host: "127.0.0.1".into(),
            client_port: 1234,
            request_headers: BTreeMap::new(),
            status_code: 200,
            content_type: "application/octet-stream".into(),
            response_headers: BTreeMap::new(),
            body_bytes: 0,
            body_chunk_count: 0,
            expected_body_bytes: None,
            first_body_ns: None,
            last_body_ns: None,
            finished: false,
        }
    }

    #[test]
    fn pending_record_uses_wall_time_only_for_identity_and_monotonic_intervals() {
        let tracker = Arc::new(RequestTracker::new(10));
        let clock = Arc::new(ManualClock {
            wall_ns: 1_000,
            monotonic_ns: AtomicU64::new(150),
        });
        let mut pending = pending_record(tracker.clone(), clock.clone());

        pending.observe_body(3);
        clock.monotonic_ns.store(170, Ordering::Relaxed);
        pending.observe_body(2);
        clock.monotonic_ns.store(200, Ordering::Relaxed);
        pending.finish(None);
        pending.finish(Some("ignored duplicate finish".into()));

        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.total_requests, 1);
        let record = &snapshot.records[0];
        assert_eq!(record.timestamp_ns, 1_000);
        assert_eq!(record.body_bytes, 5);
        assert_eq!(record.body_chunk_count, 2);
        assert_eq!(record.time_to_first_byte_ns, 20);
        assert_eq!(record.time_to_first_body_byte_ns, 50);
        assert_eq!(record.transfer_duration_ns, 20);
        assert_eq!(record.latency_ns, 100);
        assert_eq!(record.error, None);
    }

    #[test]
    fn dropping_an_unconsumed_response_body_records_a_terminal_error() {
        let tracker = Arc::new(RequestTracker::new(10));
        let clock = Arc::new(ManualClock {
            wall_ns: 1_000,
            monotonic_ns: AtomicU64::new(200),
        });
        let tracked = TrackedBody::new(
            Body::from("not-consumed"),
            pending_record(tracker.clone(), clock),
        );

        drop(tracked);

        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.total_requests, 1);
        assert_eq!(snapshot.records[0].body_bytes, 0);
        assert_eq!(
            snapshot.records[0].error.as_deref(),
            Some("response body dropped before completion")
        );
    }

    #[test]
    fn duplicate_headers_are_lowercased_and_joined_with_http_separator() {
        let mut headers = HeaderMap::new();
        headers.append("X-Duplicate", HeaderValue::from_static("a=1"));
        headers.append("x-duplicate", HeaderValue::from_static("b=2"));
        headers.insert("X-Custom", HeaderValue::from_bytes(&[0x80]).unwrap());

        let captured = headers_to_map(&headers);

        assert_eq!(captured["x-duplicate"], "a=1, b=2");
        assert_eq!(captured["x-custom"], "\u{80}");
    }

    #[test]
    fn sensitive_headers_are_redacted_before_record_construction() {
        let tracker = Arc::new(RequestTracker::new(1));
        let clock = Arc::new(ManualClock {
            wall_ns: 1_000,
            monotonic_ns: AtomicU64::new(150),
        });
        let mut pending = pending_record(tracker.clone(), clock);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer request-secret"),
        );
        headers.insert("X-Api-Key", HeaderValue::from_static("api-key-secret"));
        headers.insert("X-Trace", HeaderValue::from_static("trace-id"));
        pending.request_headers = headers_to_map(&headers);
        pending.finish(None);

        let snapshot = tracker.snapshot();
        let record = &snapshot.records[0];
        assert_eq!(record.request_headers["authorization"], REDACTED_VALUE);
        assert_eq!(record.request_headers["x-api-key"], REDACTED_VALUE);
        assert_eq!(record.request_headers["x-trace"], "trace-id");
        let debug = format!("{record:?}");
        let serialized = serde_json::to_string(record).unwrap();
        for secret in ["request-secret", "api-key-secret"] {
            assert!(!debug.contains(secret), "Debug leaked {secret}: {debug}");
            assert!(
                !serialized.contains(secret),
                "JSON leaked {secret}: {serialized}"
            );
        }
    }

    /// The content server is a listener: its query string is untrusted request
    /// input that reaches the record artifact, the record's `Debug`, and the
    /// media-metrics log. Credential-bearing parameter values must be redacted
    /// at ingest, while the `rid`/`mi`/`td` correlation tags survive so the
    /// media join still resolves. This drives the real HTTP handler
    /// (`track_request`).
    #[tokio::test]
    async fn credential_bearing_query_is_redacted_before_record_construction() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("images")).unwrap();
        std::fs::write(directory.path().join("images/test.png"), b"0123456789").unwrap();
        let mut server = start_confined(directory.path()).await;

        let response = request(
            server.local_addr(),
            "/content/images/test.png?rid=req-1&mi=0&td=1000&api_key=query-secret",
        )
        .await;
        assert!(response.starts_with(b"HTTP/1.1 200 OK"));

        let snapshot = server.request_snapshot();
        let record = snapshot
            .records
            .iter()
            .find(|record| record.path == "/content/images/test.png")
            .expect("the served request is tracked");
        assert_eq!(
            record.query_string,
            "rid=req-1&mi=0&td=1000&api_key=<redacted>"
        );
        // The correlation tags survive redaction, so the media join still
        // resolves this transfer.
        let tag = aiperf_core::transport_sdk::media_tag::parse_media_tag(&record.query_string)
            .expect("media tag still parses after redaction");
        assert_eq!(tag.rid, "req-1");
        assert_eq!(tag.mi, 0);
        assert_eq!(tag.dispatch_wall_ns, 1000);
        // The credential never reaches the artifact, its Debug, or JSON.
        let debug = format!("{record:?}");
        let serialized = serde_json::to_string(record).unwrap();
        for leaked in [&debug, &serialized] {
            assert!(!leaked.contains("query-secret"), "leaked: {leaked}");
        }

        server.shutdown().await.unwrap();
    }

    /// The served-file outcome table: outcome id to the HTTP status the
    /// content server answers for it. Every status the tests assert is read
    /// from this table.
    const SERVED_FILE_OUTCOMES: [(&str, u16); 20] = [
        ("method-not-allowed", 405),
        ("parent-component", 403),
        ("undecodable-path", 404),
        ("missing-entry", 404),
        ("directory", 404),
        ("non-directory-component", 404),
        ("rejected-name", 404),
        ("windows-refused-name", 404),
        ("overlong-name", 403),
        ("link-escape", 403),
        ("link-loop", 403),
        ("reparse-point", 403),
        ("special-file", 403),
        ("permission-denied", 403),
        ("io-failure", 500),
        ("empty-range", 416),
        ("multipart-range", 416),
        ("unsatisfiable-range", 416),
        ("precondition-failed", 412),
        ("not-modified", 304),
    ];

    /// Outcome id to HTTP status, from the served-file outcome table.
    fn served_file_outcomes() -> BTreeMap<&'static str, u16> {
        SERVED_FILE_OUTCOMES.into_iter().collect()
    }

    fn expected_status(id: &str) -> StatusCode {
        let status = *served_file_outcomes()
            .get(id)
            .unwrap_or_else(|| panic!("the served-file outcome table has no `{id}` row"));
        StatusCode::from_u16(status).expect("served-file outcome status is a valid HTTP status")
    }

    /// Asserts a raw response carries the table's status for outcome `id`.
    fn assert_outcome(id: &str, response: &[u8]) {
        let status = expected_status(id);
        assert!(
            response.starts_with(format!("HTTP/1.1 {} ", status.as_u16()).as_bytes()),
            "outcome `{id}` must answer {status}, got {}",
            String::from_utf8_lossy(&response[..response.len().min(120)])
        );
    }

    /// Every row of the served-file outcome table; each is asserted by the test
    /// named beside it.
    const PINNED_OUTCOMES: [&str; 20] = [
        // unsupported_methods_are_rejected_before_the_content_open
        "method-not-allowed",
        // serves_health_nested_files_ranges_and_tracks_terminal_bytes
        "parent-component",
        "undecodable-path",
        "missing-entry",
        "directory",
        "non-directory-component",
        "rejected-name",
        // canonicalize_link_and_name_refusals_are_forbidden,
        // content_server_answers_403_for_an_overlong_name
        "overlong-name",
        // content_server_refuses_symlink_escape and the swap tests
        "link-escape",
        // canonicalize_link_and_name_refusals_are_forbidden,
        // content_server_bounds_symlink_hops,
        // content_server_bounds_self_prepending_links_and_cycles,
        // content_server_serves_forty_maximal_links_over_a_tree_deeper_than_path_max
        "link-loop",
        // held_open_errors_distinguish_refusals_from_operational_io_failures (Windows arm)
        "reparse-point",
        // content_server_answers_404_for_names_windows_refuses,
        // content_server_follows_in_root_windows_links (Windows only)
        "windows-refused-name",
        // content_server_does_not_serve_special_files
        "special-file",
        // serves_through_traverse_only_directories_without_list_access
        "permission-denied",
        // operational_open_failures_answer_500_and_are_logged
        "io-failure",
        // empty_file_range_is_unsatisfiable_for_a_zero_length_representation
        "empty-range",
        // conditional_and_multipart_range_requests_keep_their_response_semantics
        "multipart-range",
        "unsatisfiable-range",
        "precondition-failed",
        "not-modified",
    ];

    #[test]
    fn served_file_outcome_rows_are_each_pinned() {
        let outcomes = served_file_outcomes();
        let documented = outcomes.keys().copied().collect::<Vec<_>>();
        let mut pinned = PINNED_OUTCOMES.to_vec();
        pinned.sort_unstable();
        assert_eq!(
            documented, pinned,
            "served-file outcome rows and pinned test outcomes diverged"
        );
        for (id, status) in outcomes {
            assert!(
                StatusCode::from_u16(status).is_ok_and(|status| status.is_redirection()
                    || status.is_client_error()
                    || status.is_server_error()),
                "`{id}` documents non-refusal status {status}"
            );
        }
    }

    async fn method_request(
        address: SocketAddr,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
    ) -> Vec<u8> {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let extra_headers = headers
            .iter()
            .map(|(name, value)| format!("{name}: {value}\r\n"))
            .collect::<String>();
        stream
            .write_all(
                format!(
                    "{method} {target} HTTP/1.1\r\nHost: localhost\r\nUser-Agent: content-test\r\n{extra_headers}Connection: close\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        response
    }

    async fn request_with_headers(
        address: SocketAddr,
        target: &str,
        headers: &[(&str, &str)],
    ) -> Vec<u8> {
        method_request(address, "GET", target, headers).await
    }

    async fn request(address: SocketAddr, target: &str) -> Vec<u8> {
        request_with_headers(address, target, &[]).await
    }

    async fn head_request(address: SocketAddr, target: &str) -> Vec<u8> {
        method_request(address, "HEAD", target, &[]).await
    }

    /// Case-insensitive lookup of a header value in a raw HTTP/1.1 response.
    fn http_header(response: &[u8], name: &str) -> Option<String> {
        let header_end = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")?;
        std::str::from_utf8(&response[..header_end])
            .ok()?
            .lines()
            .skip(1)
            .find_map(|line| {
                let (header_name, value) = line.split_once(':')?;
                header_name
                    .eq_ignore_ascii_case(name)
                    .then(|| value.trim().to_owned())
            })
    }

    #[tokio::test]
    async fn serves_health_nested_files_ranges_and_tracks_terminal_bytes() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("images")).unwrap();
        std::fs::create_dir(directory.path().join("video")).unwrap();
        std::fs::write(directory.path().join("images/test.png"), b"0123456789").unwrap();
        std::fs::write(directory.path().join("video/test.webm"), b"webm").unwrap();
        std::fs::write(directory.path().join("opaque.unknown"), b"opaque").unwrap();
        let factory = NativeContentServerFactory::default();
        let mut server = factory
            .start(ContentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                content_dir: Some(directory.path().to_owned()),
                max_tracked_records: 20,
                record_sink: None,
            })
            .await
            .unwrap();

        let health = request(server.local_addr(), "/healthz").await;
        assert!(health.starts_with(b"HTTP/1.1 200 OK"));
        assert!(health.ends_with(b"ok"));
        let image = request(server.local_addr(), "/content/images/test.png?raw=1").await;
        assert!(image.starts_with(b"HTTP/1.1 200 OK"));
        assert!(
            image
                .windows(b"content-type: image/png".len())
                .any(|window| { window.eq_ignore_ascii_case(b"content-type: image/png") })
        );
        assert!(image.ends_with(b"0123456789"));
        let video = request(server.local_addr(), "/content/video/test.webm").await;
        assert!(video.starts_with(b"HTTP/1.1 200 OK"));
        assert!(
            video
                .windows(b"content-type: video/webm".len())
                .any(|window| window.eq_ignore_ascii_case(b"content-type: video/webm"))
        );
        let opaque = request(server.local_addr(), "/content/opaque.unknown").await;
        assert!(opaque.starts_with(b"HTTP/1.1 200 OK"));
        assert!(
            opaque
                .windows(b"content-type: application/octet-stream".len())
                .any(|window| {
                    window.eq_ignore_ascii_case(b"content-type: application/octet-stream")
                })
        );
        let range = request_with_headers(
            server.local_addr(),
            "/content/images/test.png",
            &[("Range", "bytes=2-5")],
        )
        .await;
        assert!(range.starts_with(b"HTTP/1.1 206 Partial Content"));
        assert!(range.ends_with(b"2345"));
        let head = head_request(server.local_addr(), "/content/images/test.png").await;
        assert!(head.starts_with(b"HTTP/1.1 200 OK"));
        assert!(head.ends_with(b"\r\n\r\n"));
        let directory_response = request(server.local_addr(), "/content/images").await;
        assert!(directory_response.starts_with(b"HTTP/1.1 404 Not Found"));
        assert!(directory_response.ends_with(b"Not Found"));
        assert_outcome("directory", &directory_response);
        let not_directory = request(server.local_addr(), "/content/images/test.png/child").await;
        assert_outcome("non-directory-component", &not_directory);
        let nul_path = request(server.local_addr(), "/content/%00").await;
        assert_outcome("rejected-name", &nul_path);
        let undecodable = request(server.local_addr(), "/content/%ff.png").await;
        assert_outcome("undecodable-path", &undecodable);
        let traversal = request(server.local_addr(), "/content/%2e%2e/Cargo.toml").await;
        assert_outcome("parent-component", &traversal);
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = tempfile::tempdir().unwrap();
            let secret = outside.path().join("secret.txt");
            std::fs::write(&secret, b"must-not-leak").unwrap();
            symlink(&secret, directory.path().join("images/escape.txt")).unwrap();
            let escaped = request(server.local_addr(), "/content/images/escape.txt").await;
            assert_outcome("link-escape", &escaped);
            assert!(!escaped.ends_with(b"must-not-leak"));
        }
        let missing = request(server.local_addr(), "/content/missing.txt").await;
        assert_outcome("missing-entry", &missing);

        let snapshot = server.request_snapshot();
        assert_eq!(snapshot.total_requests, if cfg!(unix) { 13 } else { 12 });
        assert_eq!(
            snapshot.total_bytes_served,
            snapshot
                .records
                .iter()
                .map(|record| record.body_bytes)
                .sum::<u64>()
        );
        let image_record = snapshot
            .records
            .iter()
            .find(|record| record.path == "/content/images/test.png")
            .unwrap();
        assert_eq!(image_record.query_string, "raw=1");
        assert_eq!(image_record.status_code, 200);
        assert_eq!(image_record.content_type, "image/png");
        assert_eq!(image_record.body_bytes, 10);
        assert!(image_record.body_chunk_count >= 1);
        assert_eq!(image_record.error, None);
        assert_eq!(image_record.request_headers["user-agent"], "content-test");
        assert!(image_record.time_to_first_byte_ns <= image_record.latency_ns);
        assert!(image_record.time_to_first_body_byte_ns <= image_record.latency_ns);
        let head_record = snapshot
            .records
            .iter()
            .find(|record| record.method == "HEAD" && record.path == "/content/images/test.png")
            .unwrap();
        assert_eq!(head_record.body_bytes, 0);
        assert_eq!(head_record.body_chunk_count, 0);
        assert_eq!(
            head_record.expected_body_bytes, None,
            "HEAD describes the GET representation but promises no response body"
        );
        assert_eq!(head_record.error, None);
        let traversal_record = snapshot
            .records
            .iter()
            .find(|record| record.path == "/content/../Cargo.toml")
            .expect("tracked paths use the percent-decoded representation");
        assert_eq!(traversal_record.status_code, 403);

        server.shutdown().await.unwrap();
        assert!(!server.status().enabled);
    }

    #[tokio::test]
    async fn tagged_head_404_completes_at_construction_without_expected_body_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let mut server = start_confined(directory.path()).await;

        let response = head_request(
            server.local_addr(),
            "/content/missing.png?rid=head-404&mi=0&td=1000",
        )
        .await;
        assert!(response.starts_with(b"HTTP/1.1 404 Not Found"));

        let record = server
            .request_snapshot()
            .records
            .into_iter()
            .find(|record| record.method == "HEAD")
            .expect("the HEAD record is terminal at construction");
        assert_eq!(record.status_code, 404);
        assert_eq!(record.body_bytes, 0);
        assert_eq!(record.expected_body_bytes, None);
        assert_eq!(record.error, None);

        let mut aggregator = crate::content_server::media_metrics::MediaFetchAggregator::new(true);
        let media_record = aggregator.ingest(&record).expect("tagged HEAD row");
        assert!(media_record.completed);
        assert_eq!(media_record.expected_body_bytes, None);
        let summary = aggregator.finish();
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 1);
        assert_eq!(summary.incomplete_fetches, 0);

        server.shutdown().await.unwrap();
    }

    async fn start_confined(root: &Path) -> Box<dyn ContentServerRuntime> {
        NativeContentServerFactory::default()
            .start(ContentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                content_dir: Some(root.to_owned()),
                max_tracked_records: 32,
                record_sink: None,
            })
            .await
            .unwrap()
    }

    /// Splits a raw `Connection: close` response into its head and body.
    fn split_response(response: &[u8]) -> (&[u8], &[u8]) {
        let boundary = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("response has a header terminator");
        (&response[..boundary], &response[boundary + 4..])
    }

    fn has_header(head: &[u8], line: &str) -> bool {
        head.windows(line.len())
            .any(|window| window.eq_ignore_ascii_case(line.as_bytes()))
    }

    #[tokio::test]
    async fn normal_files_are_served_byte_identically() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("images/nested")).unwrap();
        // Larger than one read chunk and covering every byte value.
        let payload = (0..(SERVE_CHUNK_BYTES * 2 + 123))
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        std::fs::write(directory.path().join("images/nested/blob.bin"), &payload).unwrap();
        let mut server = start_confined(directory.path()).await;

        let full = request(server.local_addr(), "/content/images/nested/blob.bin").await;
        let (head, body) = split_response(&full);
        assert!(head.starts_with(b"HTTP/1.1 200 OK"));
        assert!(has_header(
            head,
            &format!("content-length: {}", payload.len())
        ));
        assert!(has_header(head, "accept-ranges: bytes"));
        assert!(has_header(head, "last-modified: "));
        assert_eq!(body, payload.as_slice());

        let ranged = request_with_headers(
            server.local_addr(),
            "/content/images/nested/blob.bin",
            &[("Range", "bytes=70000-70099")],
        )
        .await;
        let (head, body) = split_response(&ranged);
        assert!(head.starts_with(b"HTTP/1.1 206 Partial Content"));
        assert!(has_header(
            head,
            &format!("content-range: bytes 70000-70099/{}", payload.len())
        ));
        assert_eq!(body, &payload[70_000..70_100]);

        let unsatisfiable = request_with_headers(
            server.local_addr(),
            "/content/images/nested/blob.bin",
            &[("Range", "bytes=999999-")],
        )
        .await;
        assert!(unsatisfiable.starts_with(b"HTTP/1.1 416 Range Not Satisfiable"));

        let snapshot = server.request_snapshot();
        let record = snapshot
            .records
            .iter()
            .find(|record| record.status_code == 200)
            .unwrap();
        assert_eq!(record.body_bytes, payload.len() as u64);
        assert_eq!(record.error, None);
        server.shutdown().await.unwrap();
    }

    /// A local non-loopback IPv4 interface address, or `None` when the host
    /// has no routed interface. Connecting a UDP socket only selects the source
    /// address for the route; no packet is sent to the TEST-NET-1 peer.
    fn non_loopback_interface() -> Option<IpAddr> {
        let probe = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
        probe.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
        let address = probe.local_addr().ok()?.ip();
        (!address.is_loopback() && !address.is_unspecified()).then_some(address)
    }

    /// Starts a server the way the engine sidecar does
    /// (`aiperf_engine::runtime::execute::sidecars`): the authored host is
    /// passed through unchanged. The port is `0` rather than the authored
    /// default because a fixed port may already be taken on the test host.
    async fn start_from_authored(
        authored: &AuthoredContentServerConfig,
        root: &Path,
    ) -> Box<dyn ContentServerRuntime> {
        NativeContentServerFactory::default()
            .start(ContentServerConfig {
                host: authored.host.clone(),
                port: 0,
                content_dir: Some(root.to_owned()),
                max_tracked_records: authored.max_tracked_records,
                record_sink: None,
            })
            .await
            .unwrap()
    }

    /// An enabled content server with no
    /// authored host binds `127.0.0.1`, and an authored host binds exactly the
    /// interface it names.
    ///
    /// The default comes from the wire model's `Default`, not a literal here,
    /// and the bind is read back from the live listener. Where the host has a
    /// routed non-loopback interface the test also proves the default listener
    /// refuses connections on it, and that a listener bound to that interface
    /// is reached there and not on loopback. Without such an interface those
    /// reachability probes are skipped; the bind-address assertions still run.
    /// The Config v2 decoder's materialized default (`127.0.0.1` on the wire)
    /// and `--content-server-host` reaching the wire are pinned in the CLI
    /// crate (`content_server_section_round_trips_and_omission_stays_absent`,
    /// `content_server_cli_flags_configure_the_sidecar`).
    #[tokio::test]
    async fn content_server_binds_loopback_by_default() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("probe.txt"), b"probe-body").unwrap();
        let interface = non_loopback_interface();

        let default = AuthoredContentServerConfig::default();
        assert!(default.enabled, "the content server is enabled by default");
        let mut server = start_from_authored(&default, directory.path()).await;
        let bound = server.local_addr();
        assert_eq!(bound.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(
            server.status().base_url,
            format!("http://127.0.0.1:{}", bound.port())
        );
        assert!(
            request(bound, "/content/probe.txt")
                .await
                .ends_with(b"probe-body")
        );
        if let Some(interface) = interface {
            assert!(
                tokio::net::TcpStream::connect((interface, bound.port()))
                    .await
                    .is_err(),
                "the default listener must not accept on {interface}"
            );
        }
        server.shutdown().await.unwrap();

        // The wildcard address is the explicit opt-in for non-loopback binding.
        let wildcard = AuthoredContentServerConfig {
            host: "0.0.0.0".into(),
            ..AuthoredContentServerConfig::default()
        };
        let mut server = start_from_authored(&wildcard, directory.path()).await;
        let bound = server.local_addr();
        assert_eq!(bound.ip(), IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        assert_eq!(
            server.status().base_url,
            format!("http://0.0.0.0:{}", bound.port())
        );
        let via_loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), bound.port());
        assert!(
            request(via_loopback, "/content/probe.txt")
                .await
                .ends_with(b"probe-body")
        );
        server.shutdown().await.unwrap();

        let Some(interface) = interface else {
            return;
        };
        let routed = AuthoredContentServerConfig {
            host: interface.to_string(),
            ..AuthoredContentServerConfig::default()
        };
        let mut server = start_from_authored(&routed, directory.path()).await;
        let bound = server.local_addr();
        assert_eq!(bound.ip(), interface);
        assert_eq!(
            server.status().base_url,
            format!("http://{interface}:{}", bound.port())
        );
        assert!(
            request(bound, "/content/probe.txt")
                .await
                .ends_with(b"probe-body")
        );
        assert!(
            tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, bound.port()))
                .await
                .is_err(),
            "a listener bound to {interface} must not also accept on loopback"
        );
        server.shutdown().await.unwrap();
    }

    /// The next data chunk of a response body, or `None` at its end.
    async fn next_body_chunk(body: &mut Body) -> Option<Bytes> {
        loop {
            let frame = std::future::poll_fn(|context| Pin::new(&mut *body).poll_frame(context))
                .await?
                .expect("a served file body does not fail");
            if let Ok(data) = frame.into_data() {
                return Some(data);
            }
        }
    }

    fn header_text(response: &Response<Body>, name: header::HeaderName) -> String {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .expect("the response carries the header")
            .to_owned()
    }

    /// Spec "Bounded read": the body is limited to the length sampled from the
    /// open descriptor (or to the requested range), so a file that grows
    /// mid-transfer is never served past its `Content-Length`.
    ///
    /// The guarantee lives in [`file_response`] (`file.take(length)`), so the
    /// test drives that function and polls its body directly. Over a socket,
    /// hyper's own `Content-Length` framing would also stop an overrun, which
    /// would let the test pass with the bound removed.
    #[tokio::test]
    async fn content_server_bounded_read() {
        use std::io::Write as _;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("growing.bin");
        let original = (0..(SERVE_CHUNK_BYTES * 3 + 17))
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        let grow = || {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(&[0xA5; SERVE_CHUNK_BYTES * 2])
                .unwrap();
        };

        // Full response: the file grows after the first chunk is read.
        std::fs::write(&path, &original).unwrap();
        let response = file_response(
            File::open(&path).unwrap(),
            OsStr::new("growing.bin"),
            false,
            &HeaderMap::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            header_text(&response, header::CONTENT_LENGTH),
            original.len().to_string()
        );
        let mut body = response.into_body();
        let mut served = next_body_chunk(&mut body).await.unwrap().to_vec();
        assert!(served.len() < original.len(), "the transfer is in progress");
        grow();
        while let Some(chunk) = next_body_chunk(&mut body).await {
            served.extend_from_slice(&chunk);
        }
        assert_eq!(served.len(), original.len());
        assert_eq!(served, original);
        drop(body);

        // A range ending past the sampled size is clamped to it, and growth
        // during the transfer does not extend it.
        std::fs::write(&path, &original).unwrap();
        let start = SERVE_CHUNK_BYTES + 5;
        let mut headers = HeaderMap::new();
        headers.insert(
            header::RANGE,
            HeaderValue::from_str(&format!("bytes={start}-{}", original.len() * 4)).unwrap(),
        );
        let response = file_response(
            File::open(&path).unwrap(),
            OsStr::new("growing.bin"),
            false,
            &headers,
        )
        .await;
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            header_text(&response, header::CONTENT_RANGE),
            format!("bytes {start}-{}/{}", original.len() - 1, original.len())
        );
        assert_eq!(
            header_text(&response, header::CONTENT_LENGTH),
            (original.len() - start).to_string()
        );
        let mut body = response.into_body();
        let mut served = next_body_chunk(&mut body).await.unwrap().to_vec();
        grow();
        while let Some(chunk) = next_body_chunk(&mut body).await {
            served.extend_from_slice(&chunk);
        }
        assert_eq!(served, &original[start..]);
    }

    /// A short file read is a failed transfer, not a successful response whose
    /// byte count happens to be smaller than its advertised `Content-Length`.
    /// Drive the real `ReaderStream` through `TrackedBody` and truncate the file
    /// only after its first chunk so the stream, rather than a synthetic body,
    /// supplies the unexpected end of input.
    #[tokio::test]
    async fn tracked_body_records_a_shrinking_file_as_an_incomplete_transfer() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("shrinking.bin");
        let original = (0..(SERVE_CHUNK_BYTES * 3 + 17))
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        std::fs::write(&path, &original).unwrap();
        let response = file_response(
            File::open(&path).unwrap(),
            OsStr::new("shrinking.bin"),
            false,
            &HeaderMap::new(),
        )
        .await;
        let tracker = Arc::new(RequestTracker::new(10));
        let clock = Arc::new(ManualClock {
            wall_ns: 1_000,
            monotonic_ns: AtomicU64::new(200),
        });
        let mut pending = pending_record(tracker.clone(), clock);
        pending.response_headers.insert(
            "content-length".into(),
            header_text(&response, header::CONTENT_LENGTH),
        );
        let mut tracked = TrackedBody::new(response.into_body(), pending);

        let first = std::future::poll_fn(|context| Pin::new(&mut tracked).poll_frame(context))
            .await
            .expect("the file body yields a first chunk")
            .expect("reading the file body succeeds")
            .into_data()
            .expect("the file body carries data");
        let first_len = first.len();
        assert_eq!(first_len, SERVE_CHUNK_BYTES);
        let mut served = first.to_vec();
        std::fs::write(&path, &original[..first_len]).unwrap();
        while let Some(frame) =
            std::future::poll_fn(|context| Pin::new(&mut tracked).poll_frame(context)).await
        {
            let data = frame
                .expect("the truncated file read itself succeeds")
                .into_data()
                .expect("the file body carries data");
            served.extend_from_slice(&data);
        }

        assert_eq!(served, original[..first_len]);
        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.total_requests, 1);
        assert_eq!(snapshot.records[0].body_bytes, first_len as u64);
        assert_eq!(
            snapshot.records[0].error,
            Some(format!(
                "incomplete transfer: response body ended after {first_len} of {} bytes",
                original.len()
            ))
        );
    }

    #[tokio::test]
    async fn content_server_refuses_parent_traversal() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("root");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::write(parent.path().join("secret.txt"), b"must-not-leak").unwrap();
        let mut server = start_confined(&root).await;

        for target in [
            "/content/../secret.txt",
            "/content/images/../../secret.txt",
            "/content/%2e%2e/secret.txt",
            "/content/images/%2E%2E/%2e%2e/secret.txt",
            "/content/images%2f..%2f..%2fsecret.txt",
        ] {
            let response = request(server.local_addr(), target).await;
            assert!(
                response.starts_with(b"HTTP/1.1 403 Forbidden"),
                "{target}: {}",
                String::from_utf8_lossy(&response)
            );
            assert!(!response.ends_with(b"must-not-leak"), "{target}");
        }
        server.shutdown().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_refuses_symlink_escape() {
        use std::os::unix::fs::symlink;

        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("root");
        let outside = parent.path().join("outside");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), b"must-not-leak").unwrap();
        std::fs::write(root.join("images/inside.png"), b"inside").unwrap();
        // Absolute targets outside the root, file and directory.
        symlink(outside.join("secret.txt"), root.join("images/escape.txt")).unwrap();
        symlink(&outside, root.join("linked")).unwrap();
        // Relative targets whose `..` climbs out of the root.
        symlink("../outside/secret.txt", root.join("up.txt")).unwrap();
        symlink("../../outside/secret.txt", root.join("images/deep.txt")).unwrap();
        // An absolute target under the root path that climbs back out.
        symlink(
            root.canonicalize().unwrap().join("../outside/secret.txt"),
            root.join("climb.txt"),
        )
        .unwrap();
        // Loops: mutual, self, and a directory that re-enters itself.
        symlink("pong.png", root.join("ping.png")).unwrap();
        symlink("ping.png", root.join("pong.png")).unwrap();
        symlink("self.png", root.join("self.png")).unwrap();
        symlink("./spin", root.join("spin")).unwrap();
        let mut server = start_confined(&root).await;

        for target in [
            "/content/images/escape.txt",
            "/content/linked/secret.txt",
            "/content/up.txt",
            "/content/images/deep.txt",
            "/content/climb.txt",
            "/content/ping.png",
            "/content/self.png",
            "/content/spin/images/inside.png",
        ] {
            let response = request(server.local_addr(), target).await;
            assert!(
                response.starts_with(b"HTTP/1.1 403 Forbidden"),
                "{target}: {}",
                String::from_utf8_lossy(&response)
            );
            assert!(!response.ends_with(b"must-not-leak"), "{target}");
        }
        let inside = request(server.local_addr(), "/content/images/inside.png").await;
        assert!(inside.starts_with(b"HTTP/1.1 200 OK"));
        assert!(inside.ends_with(b"inside"));
        server.shutdown().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_follows_in_root_symlinks_byte_identically() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(root.join("nested/deeper")).unwrap();
        let payload = (0..(SERVE_CHUNK_BYTES + 77))
            .map(|index| (index % 253) as u8)
            .collect::<Vec<_>>();
        std::fs::write(root.join("images/inside.png"), &payload).unwrap();
        // File links: relative, absolute under the canonical root, and one
        // whose `..` stays inside the root.
        symlink("images/inside.png", root.join("alias.png")).unwrap();
        symlink(
            root.canonicalize().unwrap().join("images/inside.png"),
            root.join("absolute.png"),
        )
        .unwrap();
        symlink("../../images/inside.png", root.join("nested/deeper/up.png")).unwrap();
        // Directory links, including one to the root itself, and a chain
        // through a directory link to a file link.
        symlink("images", root.join("gallery")).unwrap();
        symlink(".", root.join("here")).unwrap();
        symlink("../alias.png", root.join("images/chained.png")).unwrap();
        let mut server = start_confined(root).await;

        for target in [
            "/content/alias.png",
            "/content/absolute.png",
            "/content/nested/deeper/up.png",
            "/content/gallery/inside.png",
            "/content/here/images/inside.png",
            "/content/gallery/chained.png",
        ] {
            let response = request(server.local_addr(), target).await;
            let (head, body) = split_response(&response);
            assert!(
                head.starts_with(b"HTTP/1.1 200 OK"),
                "{target}: {}",
                String::from_utf8_lossy(head)
            );
            assert!(has_header(head, "content-type: image/png"), "{target}");
            assert_eq!(body, payload.as_slice(), "{target}");
        }
        let ranged = request_with_headers(
            server.local_addr(),
            "/content/gallery/inside.png",
            &[("Range", "bytes=10-19")],
        )
        .await;
        assert!(ranged.starts_with(b"HTTP/1.1 206 Partial Content"));
        assert_eq!(split_response(&ranged).1, &payload[10..20]);
        // A link to a directory is still a directory: not found.
        let directory_link = request(server.local_addr(), "/content/gallery").await;
        assert!(directory_link.starts_with(b"HTTP/1.1 404 Not Found"));
        server.shutdown().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_bounds_symlink_hops() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        std::fs::write(root.join("end.bin"), b"reached").unwrap();
        // `within0` follows exactly MAX_SYMLINK_HOPS links; `beyond0` one more.
        for (prefix, hops) in [
            ("within", MAX_SYMLINK_HOPS),
            ("beyond", MAX_SYMLINK_HOPS + 1),
        ] {
            for index in 0..hops {
                let next = if index + 1 == hops {
                    "end.bin".to_owned()
                } else {
                    format!("{prefix}{}", index + 1)
                };
                symlink(next, root.join(format!("{prefix}{index}"))).unwrap();
            }
        }
        let mut server = start_confined(root).await;

        let within = request(server.local_addr(), "/content/within0").await;
        assert!(within.starts_with(b"HTTP/1.1 200 OK"));
        assert!(within.ends_with(b"reached"));
        let beyond = request(server.local_addr(), "/content/beyond0").await;
        assert_outcome("link-loop", &beyond);
        server.shutdown().await.unwrap();
    }

    /// A check-then-serve design would re-resolve the path after its
    /// containment check. Replacing a served directory component with a
    /// symlink to an outside tree must be refused on the next request, because
    /// every request walks descriptor-relative from the held root and follows
    /// a link only after resolving it inside the root.
    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_refuses_component_swapped_for_symlink() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("media")).unwrap();
        std::fs::write(directory.path().join("media/clip.webm"), b"original").unwrap();
        std::fs::write(outside.path().join("clip.webm"), b"must-not-leak").unwrap();
        let mut server = start_confined(directory.path()).await;

        let before = request(server.local_addr(), "/content/media/clip.webm").await;
        assert!(before.starts_with(b"HTTP/1.1 200 OK"));
        assert!(before.ends_with(b"original"));

        std::fs::rename(
            directory.path().join("media"),
            directory.path().join("media-moved"),
        )
        .unwrap();
        symlink(outside.path(), directory.path().join("media")).unwrap();
        let swapped = request(server.local_addr(), "/content/media/clip.webm").await;
        assert!(
            swapped.starts_with(b"HTTP/1.1 403 Forbidden"),
            "{}",
            String::from_utf8_lossy(&swapped)
        );
        assert!(!swapped.ends_with(b"must-not-leak"));

        // The leaf itself swapped for a symlink is refused the same way.
        std::fs::remove_file(directory.path().join("media")).unwrap();
        std::fs::rename(
            directory.path().join("media-moved"),
            directory.path().join("media"),
        )
        .unwrap();
        std::fs::remove_file(directory.path().join("media/clip.webm")).unwrap();
        symlink(
            outside.path().join("clip.webm"),
            directory.path().join("media/clip.webm"),
        )
        .unwrap();
        let leaf_swapped = request(server.local_addr(), "/content/media/clip.webm").await;
        assert!(leaf_swapped.starts_with(b"HTTP/1.1 403 Forbidden"));
        assert!(!leaf_swapped.ends_with(b"must-not-leak"));
        server.shutdown().await.unwrap();
    }

    /// A link atomically re-pointed between an in-root and an outside
    /// directory while requests are in flight: whichever target a request's
    /// `read_link_at` observes, the walk either serves the in-root file or
    /// refuses, because the followed hop is re-walked from the held root and
    /// never reopens the link name by path. No interleaving may leak, and the
    /// run must observe both outcomes, so a server that refused every link (or
    /// a flipper that never raced) cannot pass.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn content_server_never_leaks_through_a_symlink_swapped_mid_request() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicBool, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        std::fs::create_dir(root.join("inside")).unwrap();
        std::fs::write(root.join("inside/clip.webm"), b"inside").unwrap();
        std::fs::write(outside.path().join("clip.webm"), b"must-not-leak").unwrap();
        symlink("inside", root.join("media")).unwrap();
        let mut server = start_confined(&root).await;

        let stop = Arc::new(AtomicBool::new(false));
        let flipper = {
            let stop = stop.clone();
            let root = root.clone();
            let outside = outside.path().to_path_buf();
            std::thread::spawn(move || {
                let staged = root.join(".media-staged");
                let mut flips = 0_u64;
                while !stop.load(Ordering::Relaxed) {
                    let target = if flips.is_multiple_of(2) {
                        outside.clone()
                    } else {
                        PathBuf::from("inside")
                    };
                    let _ = std::fs::remove_file(&staged);
                    symlink(&target, &staged).unwrap();
                    // `rename` replaces the link atomically: a reader sees
                    // either the old or the new target, never a gap.
                    std::fs::rename(&staged, root.join("media")).unwrap();
                    flips += 1;
                }
                flips
            })
        };

        // At least 400 requests, continuing (bounded) until both outcomes
        // have been seen, so a slow-starting flipper cannot fail the run.
        let (mut served, mut refused) = (0_u32, 0_u32);
        for attempt in 0..20_000_u32 {
            if attempt >= 400 && served > 0 && refused > 0 {
                break;
            }
            let response = request(server.local_addr(), "/content/media/clip.webm").await;
            assert!(
                !response.ends_with(b"must-not-leak"),
                "{}",
                String::from_utf8_lossy(&response)
            );
            if response.starts_with(b"HTTP/1.1 200 OK") {
                assert!(response.ends_with(b"inside"));
                served += 1;
            } else {
                assert!(
                    response.starts_with(b"HTTP/1.1 403 Forbidden"),
                    "{}",
                    String::from_utf8_lossy(&response)
                );
                refused += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        let flips = flipper.join().unwrap();
        assert!(flips > 0);
        assert!(served + refused >= 400);
        // `served` came through the followed in-root link `media -> inside`
        // (the only route to the file); `refused` saw the outside target.
        assert!(
            served > 0 && refused > 0,
            "served {served}, refused {refused}, flips {flips}"
        );
        server.shutdown().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_does_not_serve_special_files() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = std::ffi::CString::new(
            directory
                .path()
                .join("pipe.bin")
                .into_os_string()
                .into_encoded_bytes(),
        )
        .unwrap();
        // SAFETY: a valid NUL-terminated path; `mkfifo` only reads it.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        // Opening a socket fails with `ENXIO` (or `EOPNOTSUPP` on XNU) before
        // the regular-file guard runs; it is the same refusal, not an
        // operational failure.
        let _socket =
            std::os::unix::net::UnixListener::bind(directory.path().join("sock.bin")).unwrap();
        let mut server = start_confined(directory.path()).await;

        // The no-follow open is non-blocking, so a FIFO cannot hang the request.
        for target in ["/content/pipe.bin", "/content/sock.bin"] {
            let response = request(server.local_addr(), target).await;
            assert_outcome("special-file", &response);
        }
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn non_read_methods_and_preconditions_match_the_file_contract() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("a.png"), b"png").unwrap();
        let mut server = start_confined(directory.path()).await;

        let mut stream = tokio::net::TcpStream::connect(server.local_addr())
            .await
            .unwrap();
        stream
            .write_all(
                b"POST /content/a.png HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut post = Vec::new();
        stream.read_to_end(&mut post).await.unwrap();
        assert!(post.starts_with(b"HTTP/1.1 405 Method Not Allowed"));
        assert!(has_header(split_response(&post).0, "allow: GET,HEAD"));

        let future = "Fri, 31 Dec 9999 23:59:59 GMT";
        let past = "Thu, 01 Jan 1970 00:00:00 GMT";
        let not_modified = request_with_headers(
            server.local_addr(),
            "/content/a.png",
            &[("If-Modified-Since", future)],
        )
        .await;
        assert!(not_modified.starts_with(b"HTTP/1.1 304 Not Modified"));
        let failed = request_with_headers(
            server.local_addr(),
            "/content/a.png",
            &[("If-Unmodified-Since", past)],
        )
        .await;
        assert!(failed.starts_with(b"HTTP/1.1 412 Precondition Failed"));
        let modified = request_with_headers(
            server.local_addr(),
            "/content/a.png",
            &[("If-Modified-Since", past)],
        )
        .await;
        assert!(modified.starts_with(b"HTTP/1.1 200 OK"));
        assert!(modified.ends_with(b"png"));
        server.shutdown().await.unwrap();
    }

    #[test]
    fn held_open_errors_distinguish_refusals_from_operational_io_failures() {
        let status = |error: io::Error| held_open_error(error).status();
        assert_eq!(
            status(io::ErrorKind::NotFound.into()),
            expected_status("missing-entry")
        );
        assert_eq!(
            status(io::ErrorKind::PermissionDenied.into()),
            expected_status("permission-denied")
        );
        assert_eq!(
            status(io::ErrorKind::InvalidData.into()),
            expected_status("special-file")
        );
        match held_open_error(io::Error::other("disk failure")) {
            HeldContentError::Io(error) => assert_eq!(error.to_string(), "disk failure"),
            other => panic!("operational I/O failure must retain its error, got {other:?}"),
        }
        assert_eq!(
            HeldContentError::Io(io::Error::other("disk failure")).status(),
            expected_status("io-failure")
        );
        #[cfg(unix)]
        {
            assert_eq!(
                status(io::Error::from_raw_os_error(libc::ELOOP)),
                expected_status("link-loop")
            );
            assert_eq!(
                status(io::Error::from_raw_os_error(libc::ENAMETOOLONG)),
                expected_status("overlong-name")
            );
            for raw in [libc::ENXIO, libc::EOPNOTSUPP] {
                assert_eq!(
                    status(io::Error::from_raw_os_error(raw)),
                    expected_status("special-file"),
                    "raw OS error {raw} must be a special-file refusal"
                );
            }
            // A non-directory component names no reachable entry rather than
            // a confinement refusal.
            assert_eq!(
                status(io::Error::from_raw_os_error(libc::ENOTDIR)),
                expected_status("non-directory-component")
            );
            match held_open_error(io::Error::from_raw_os_error(libc::EMFILE)) {
                HeldContentError::Io(error) => assert_eq!(error.raw_os_error(), Some(libc::EMFILE)),
                other => panic!("EMFILE must not become a path refusal, got {other:?}"),
            }
        }
        #[cfg(windows)]
        {
            assert_eq!(
                status(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "reparse point or wrong type",
                )),
                expected_status("reparse-point")
            );
            // `ERROR_DIRECTORY` is the NT "not a directory" answer.
            assert_eq!(
                status(io::Error::from_raw_os_error(267)),
                expected_status("non-directory-component")
            );
            assert_eq!(
                status(io::Error::from_raw_os_error(206)),
                expected_status("overlong-name")
            );
            match held_open_error(io::Error::from_raw_os_error(87)) {
                HeldContentError::Io(error) => assert_eq!(error.raw_os_error(), Some(87)),
                other => panic!("ERROR_INVALID_PARAMETER must stay operational, got {other:?}"),
            }
            for raw in [32, 33] {
                match held_open_error(io::Error::from_raw_os_error(raw)) {
                    HeldContentError::Io(error) => assert_eq!(error.raw_os_error(), Some(raw)),
                    other => {
                        panic!("sharing/lock violation {raw} must stay operational, got {other:?}")
                    }
                }
            }
        }
    }

    #[test]
    fn operational_open_failures_answer_500_and_are_logged() {
        let (response, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            held_error_response(HeldContentError::Io(io::Error::other("disk failure")))
        });
        assert_eq!(response.status(), expected_status("io-failure"));
        assert!(
            logs.contains("opening confined content file failed"),
            "{logs}"
        );
        assert!(logs.contains("disk failure"), "{logs}");

        let (refused, quiet) = aiperf_test_support::tracing_capture::capture_logs(|| {
            held_error_response(HeldContentError::Forbidden)
        });
        assert_eq!(refused.status(), expected_status("link-escape"));
        assert!(
            quiet.is_empty(),
            "a refusal is not an operational failure: {quiet}"
        );
    }

    #[tokio::test]
    async fn empty_file_range_is_unsatisfiable_for_a_zero_length_representation() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("empty.bin"), b"").unwrap();
        let mut server = start_confined(directory.path()).await;

        for range in ["bytes=0-", "bytes=0-0", "bytes=-1"] {
            let ranged = request_with_headers(
                server.local_addr(),
                "/content/empty.bin",
                &[("Range", range)],
            )
            .await;
            assert_outcome("empty-range", &ranged);
            assert_eq!(
                http_header(&ranged, "content-range").as_deref(),
                Some("bytes */0"),
                "{range}"
            );
        }
        let plain = request(server.local_addr(), "/content/empty.bin").await;
        assert!(plain.starts_with(b"HTTP/1.1 200 OK"));
        assert_eq!(http_header(&plain, "content-length").as_deref(), Some("0"));
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn unsupported_methods_are_rejected_before_the_content_open() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("present.png"), b"present").unwrap();
        std::fs::create_dir(directory.path().join("images")).unwrap();
        let mut server = start_confined(directory.path()).await;
        let address = server.local_addr();

        // Existing, missing, directory, undecodable and traversal-shaped
        // targets all answer 405: the method is refused before decoding and
        // before the walk, so the answer cannot depend on the target.
        for target in [
            "/content/present.png",
            "/content/missing.png",
            "/content/images",
            "/content/%ff",
            "/content/../escape.png",
        ] {
            let response = method_request(address, "POST", target, &[]).await;
            assert_outcome("method-not-allowed", &response);
            assert_eq!(
                http_header(&response, "allow").as_deref(),
                Some("GET,HEAD"),
                "{target} must advertise the servable methods"
            );
        }

        let snapshot = server.request_snapshot();
        assert_eq!(snapshot.total_requests, 5);
        assert!(
            snapshot
                .records
                .iter()
                .all(|record| record.status_code == 405)
        );
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn conditional_and_multipart_range_requests_keep_their_response_semantics() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("conditional.bin"), b"0123456789").unwrap();
        let mut server = start_confined(directory.path()).await;
        let address = server.local_addr();
        let target = "/content/conditional.bin";

        let ok = request(address, target).await;
        assert!(ok.starts_with(b"HTTP/1.1 200 OK"));
        let last_modified =
            http_header(&ok, "last-modified").expect("Last-Modified is present on a 200 response");

        let not_modified =
            request_with_headers(address, target, &[("If-Modified-Since", &last_modified)]).await;
        assert_outcome("not-modified", &not_modified);
        assert!(not_modified.ends_with(b"\r\n\r\n"), "304 carries no body");

        let precondition = request_with_headers(
            address,
            target,
            &[("If-Unmodified-Since", "Thu, 01 Jan 1970 00:00:00 GMT")],
        )
        .await;
        assert_outcome("precondition-failed", &precondition);

        let unchanged =
            request_with_headers(address, target, &[("If-Unmodified-Since", &last_modified)]).await;
        assert!(unchanged.starts_with(b"HTTP/1.1 200 OK"));
        assert!(unchanged.ends_with(b"0123456789"));

        let multipart = request_with_headers(address, target, &[("Range", "bytes=0-1,3-4")]).await;
        assert_outcome("multipart-range", &multipart);
        assert_eq!(
            http_header(&multipart, "content-range").as_deref(),
            Some("bytes */10")
        );

        let unsatisfiable = request_with_headers(address, target, &[("Range", "bytes=10-")]).await;
        assert_outcome("unsatisfiable-range", &unsatisfiable);
        assert_eq!(
            http_header(&unsatisfiable, "content-range").as_deref(),
            Some("bytes */10")
        );

        server.shutdown().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn canonicalize_link_and_name_refusals_are_forbidden() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("target.bin"), b"present").unwrap();
        symlink("loop-b", directory.path().join("loop-a")).unwrap();
        symlink("loop-a", directory.path().join("loop-b")).unwrap();
        let mut server = start_confined(directory.path()).await;

        let looped = request(server.local_addr(), "/content/loop-a").await;
        assert_outcome("link-loop", &looped);
        let overlong = format!("/content/{}", "a".repeat(300));
        let overlong = request(server.local_addr(), &overlong).await;
        assert_outcome("overlong-name", &overlong);
        server.shutdown().await.unwrap();
    }

    /// A root and subdirectory with search but neither list nor read access
    /// stay servable because the walk holds traverse-only descriptors; a file
    /// the server cannot read is a permission refusal.
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[tokio::test]
    async fn serves_through_traverse_only_directories_without_list_access() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::serves_through_traverse_only_directories_without_list_access"
            ),
            &[],
        ) {
            return;
        }
        use std::os::unix::fs::PermissionsExt;

        let fixture = tempfile::tempdir().unwrap();
        let content = fixture.path().join("content");
        let nested = content.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let media = nested.join("media.png");
        std::fs::write(&media, b"traverse-only").unwrap();
        std::fs::set_permissions(&media, std::fs::Permissions::from_mode(0o644)).unwrap();
        let locked = nested.join("locked.png");
        std::fs::write(&locked, b"must-not-leak").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // SAFETY: geteuid is a process attribute read without side effects.
        let is_root = unsafe { libc::geteuid() } == 0;
        if is_root {
            for path in [fixture.path(), content.as_path(), nested.as_path()] {
                std::os::unix::fs::chown(path, Some(65534), Some(65534)).unwrap();
            }
        }
        std::fs::set_permissions(fixture.path(), std::fs::Permissions::from_mode(0o711)).unwrap();
        // Write and search only: neither directory can be listed or read.
        std::fs::set_permissions(&content, std::fs::Permissions::from_mode(0o333)).unwrap();
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o333)).unwrap();
        if is_root {
            // SAFETY: this isolated child owns the process-wide identity change;
            // the group is dropped before the user and cannot be regained.
            assert_eq!(unsafe { libc::setgid(65534) }, 0, "setgid");
            assert_eq!(unsafe { libc::setuid(65534) }, 0, "setuid");
        }
        assert_eq!(
            std::fs::read_dir(&content).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            std::fs::read_dir(&nested).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        let mut server = start_confined(&content).await;
        let response = request(server.local_addr(), "/content/nested/media.png").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        assert!(response.ends_with(b"traverse-only"));
        let refused = request(server.local_addr(), "/content/nested/locked.png").await;
        assert_outcome("permission-denied", &refused);
        assert!(!refused.ends_with(b"must-not-leak"));
        server.shutdown().await.unwrap();
        std::fs::set_permissions(&content, std::fs::Permissions::from_mode(0o711)).unwrap();
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o711)).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serves_an_in_root_symlink_from_the_held_target() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("actual.png"), b"in-root").unwrap();
        symlink(
            directory.path().join("actual.png"),
            directory.path().join("alias.png"),
        )
        .unwrap();
        let mut server = start_confined(directory.path()).await;

        let response = request(server.local_addr(), "/content/alias.png").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        assert!(response.ends_with(b"in-root"));
        server.shutdown().await.unwrap();
    }

    /// The authored root reached through a symlinked ancestor, as a macOS
    /// temporary directory is (`/var` -> `/private/var`): an absolute in-root
    /// link spelled through the authored path is served, while a sibling of
    /// the root spelled the same way is still refused.
    #[cfg(unix)]
    #[tokio::test]
    async fn serves_an_absolute_in_root_symlink_spelled_through_the_authored_root() {
        use std::os::unix::fs::symlink;

        let parent = tempfile::tempdir().unwrap();
        let real = parent.path().join("real");
        std::fs::create_dir_all(real.join("content")).unwrap();
        std::fs::write(real.join("content/actual.png"), b"in-root").unwrap();
        std::fs::write(real.join("secret.txt"), b"must-not-leak").unwrap();
        symlink(&real, parent.path().join("alias")).unwrap();
        let authored = parent.path().join("alias/content");
        symlink(authored.join("actual.png"), real.join("content/alias.png")).unwrap();
        symlink(
            authored.join("../secret.txt"),
            real.join("content/escape.txt"),
        )
        .unwrap();
        let mut server = start_confined(&authored).await;

        let response = request(server.local_addr(), "/content/alias.png").await;
        assert!(
            response.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&response)
        );
        assert!(response.ends_with(b"in-root"));
        let escaped = request(server.local_addr(), "/content/escape.txt").await;
        assert_outcome("link-escape", &escaped);
        assert!(!escaped.ends_with(b"must-not-leak"));
        server.shutdown().await.unwrap();
    }

    /// Waits for a content-validation barrier, failing instead of hanging when
    /// the request answers without reaching validation. No wall-clock deadline
    /// is needed: the only way to miss the barrier is to finish the request.
    #[cfg(unix)]
    async fn wait_for_content_validation(
        barrier: &tokio::sync::Barrier,
        client: &mut JoinHandle<Vec<u8>>,
    ) {
        tokio::select! {
            _ = barrier.wait() => {}
            response = client => panic!(
                "the request answered without reaching validation: {}",
                String::from_utf8_lossy(&response.unwrap())
            ),
        }
    }

    /// A file accepted by lexical validation and swapped for an escaping
    /// symlink before the walk is refused, not reopened by path.
    #[cfg(unix)]
    #[tokio::test]
    async fn swapping_an_accepted_file_for_an_escaping_symlink_is_refused() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let target = root.join("current.png");
        std::fs::write(&target, b"accepted").unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, b"must-not-leak-after-swap").unwrap();
        let barrier = install_content_validation_barrier(target.clone());
        let mut server = start_confined(&root).await;

        let address = server.local_addr();
        let mut client =
            tokio::spawn(async move { request(address, "/content/current.png").await });
        wait_for_content_validation(&barrier, &mut client).await;
        std::fs::rename(&target, root.join("accepted.png")).unwrap();
        symlink(&secret, &target).unwrap();
        wait_for_content_validation(&barrier, &mut client).await;
        let response = client.await.unwrap();
        remove_content_validation_barrier(&target);

        assert_outcome("link-escape", &response);
        assert!(
            !response
                .windows(b"must-not-leak-after-swap".len())
                .any(|window| window == b"must-not-leak-after-swap")
        );
        server.shutdown().await.unwrap();
    }

    /// An intermediate directory swapped for an escaping symlink after
    /// validation is refused by the walk's no-follow open of that component.
    #[cfg(unix)]
    #[tokio::test]
    async fn swapping_an_intermediate_directory_for_a_symlink_is_refused() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let nested = root.join("nested");
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(nested.join("media.png"), b"accepted").unwrap();
        let target = nested.join("media.png");
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(
            outside.path().join("media.png"),
            b"must-not-leak-after-directory-swap",
        )
        .unwrap();
        let barrier = install_content_validation_barrier(target.clone());
        let mut server = start_confined(&root).await;

        let address = server.local_addr();
        let mut client =
            tokio::spawn(async move { request(address, "/content/nested/media.png").await });
        wait_for_content_validation(&barrier, &mut client).await;
        std::fs::rename(&nested, root.join("nested-original")).unwrap();
        symlink(outside.path(), &nested).unwrap();
        wait_for_content_validation(&barrier, &mut client).await;
        let response = client.await.unwrap();
        remove_content_validation_barrier(&target);

        assert_outcome("link-escape", &response);
        assert!(
            !response
                .windows(b"must-not-leak-after-directory-swap".len())
                .any(|window| window == b"must-not-leak-after-directory-swap")
        );
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn missing_directory_fails_before_binding_and_temp_directory_is_owned() {
        let parent = tempfile::tempdir().unwrap();
        let missing = parent.path().join("missing");
        let factory = NativeContentServerFactory::default();
        let error = factory
            .start(ContentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                content_dir: Some(missing),
                max_tracked_records: 10,
                record_sink: None,
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("resolving content directory"));

        let mut server = factory
            .start(ContentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                content_dir: None,
                max_tracked_records: 10,
                record_sink: None,
            })
            .await
            .unwrap();
        let content_dir = server.status().content_dir;
        assert!(content_dir.is_dir());
        server.shutdown().await.unwrap();
        assert!(!content_dir.exists());
    }

    #[test]
    fn next_walk_caps_resolved_components_at_the_bound() {
        let root = [PathBuf::from("/srv/content")];
        let root = root.as_slice();
        let names = |count: usize| {
            (0..count)
                .map(|_| OsString::from("a"))
                .collect::<VecDeque<_>>()
        };
        // The bound counts the original request in full, plus one maximal
        // kernel-stored target per hop.
        assert_eq!(
            resolved_component_limit(3),
            3 + MAX_SYMLINK_HOPS * MAX_LINK_TARGET_COMPONENTS
        );
        let limit = 1_000;
        // A one-component target plus the remainder, exactly at the limit.
        let at_cap = next_walk(root, &[], Path::new("t"), names(limit - 1), limit).unwrap();
        assert_eq!(at_cap.len(), limit);
        assert_eq!(at_cap.front().unwrap(), "t");
        assert!(matches!(
            next_walk(root, &[], Path::new("t"), names(limit), limit),
            Err(HeldContentError::Forbidden)
        ));
        // The directory holding the link counts too.
        assert!(matches!(
            next_walk(
                root,
                &[OsString::from("d")],
                Path::new("t"),
                names(limit - 1),
                limit,
            ),
            Err(HeldContentError::Forbidden)
        ));
        // A target no kernel-stored link carries (more names than
        // `PATH_MAX / 2` on every hop) exhausts the bound before the hop limit.
        let request = 1;
        let limit = resolved_component_limit(request);
        let oversized = vec!["d"; 3 * MAX_LINK_TARGET_COMPONENTS].join("/");
        let mut walk = names(request);
        let mut refused_at = None;
        for hop in 1..=MAX_SYMLINK_HOPS {
            walk.pop_front();
            match next_walk(root, &[], Path::new(&oversized), walk.clone(), limit) {
                Ok(next) => walk = next,
                Err(HeldContentError::Forbidden) => {
                    refused_at = Some(hop);
                    break;
                }
                Err(other) => panic!("unexpected refusal {other:?}"),
            }
        }
        assert!(refused_at.is_some_and(|hop| hop < MAX_SYMLINK_HOPS));
        // The longest request `http` accepts (a 65534-byte URI, so at most
        // 32767 components), followed through a maximal link target on every
        // allowed hop, still fits: the request is counted in full.
        let request = 32_767;
        let limit = resolved_component_limit(request);
        let maximal_target = vec!["d"; MAX_LINK_TARGET_COMPONENTS].join("/");
        assert!(maximal_target.len() < PATH_MAX_BYTES);
        let mut walk = names(request);
        for _ in 0..MAX_SYMLINK_HOPS {
            walk.pop_front();
            walk = next_walk(root, &[], Path::new(&maximal_target), walk, limit).unwrap();
        }
        assert_eq!(
            walk.len(),
            request + MAX_SYMLINK_HOPS * (MAX_LINK_TARGET_COMPONENTS - 1)
        );
        // The reviewed blow-up: a ~4 KiB target that names its own link first
        // re-prepends itself on every hop. Every hop the walk may take stays
        // under the bound, and `open_confined` refuses the next one, so one
        // request holds at most one pending walk of bounded size.
        let target = std::iter::once("big")
            .chain(std::iter::repeat_n("x", 2045))
            .collect::<Vec<_>>()
            .join("/");
        assert!(target.len() < PATH_MAX_BYTES);
        let limit = resolved_component_limit(1);
        let mut walk = VecDeque::from([OsString::from("big")]);
        for _ in 0..MAX_SYMLINK_HOPS {
            // Every hop finds the link `big` first; the rest is unwalked.
            walk.pop_front();
            walk = next_walk(root, &[], Path::new(&target), walk, limit).unwrap();
            assert!(walk.len() <= limit);
        }
        assert_eq!(walk.len(), 2045 * MAX_SYMLINK_HOPS + 1);
    }

    #[test]
    fn maximal_link_walk_beyond_the_old_fixed_bound_is_accepted() {
        const REQUEST_DEPTH: usize = 2_200;
        let roots = [PathBuf::from("/srv/content")];
        let mut walk = std::iter::once(OsString::from("L01"))
            .chain(std::iter::repeat_n(OsString::from("d"), REQUEST_DEPTH))
            .chain(std::iter::once(OsString::from("leaf.bin")))
            .collect::<VecDeque<_>>();
        let limit = resolved_component_limit(walk.len());
        for hop in 1..=MAX_SYMLINK_HOPS {
            walk.pop_front();
            let target = if hop < MAX_SYMLINK_HOPS {
                format!("L{:02}{}", hop + 1, "/d".repeat(2_046))
            } else {
                format!("d{}", "/d".repeat(MAX_LINK_TARGET_COMPONENTS - 1))
            };
            assert_eq!(target.len(), PATH_MAX_BYTES - 1);
            walk = next_walk(&roots, &[], Path::new(&target), walk, limit).unwrap();
        }
        assert_eq!(walk.len(), 84_043);
        assert!(walk.len() > (MAX_SYMLINK_HOPS + 1) * (PATH_MAX_BYTES / 2));
        assert!(walk.len() <= limit);
        assert_eq!(walk.back().unwrap(), "leaf.bin");
        assert!(walk.iter().take(walk.len() - 1).all(|name| name == "d"));
    }

    /// Finds the largest storable target below the kernel path bound. Only a
    /// target-length refusal narrows the search; other fixture errors fail it.
    #[cfg(target_os = "linux")]
    fn symlink_target_capacity(
        mut store: impl FnMut(usize) -> io::Result<()>,
    ) -> io::Result<usize> {
        let mut accepted = 0;
        let mut refused = PATH_MAX_BYTES;
        while refused - accepted > 1 {
            let candidate = accepted + (refused - accepted) / 2;
            match store(candidate) {
                Ok(()) => accepted = candidate,
                Err(error) if error.raw_os_error() == Some(libc::ENAMETOOLONG) => {
                    refused = candidate;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(accepted)
    }

    #[cfg(target_os = "linux")]
    fn stored_symlink_target_capacity(root: &Path) -> usize {
        let probe = root.join("symlink-capacity-probe");
        let capacity = symlink_target_capacity(|length| {
            let target = "d/".repeat(length.div_ceil(2));
            let target = &target[..length];
            std::os::unix::fs::symlink(target, &probe)?;
            let stored = std::fs::read_link(&probe);
            std::fs::remove_file(&probe)?;
            assert_eq!(stored?, Path::new(target));
            Ok(())
        })
        .expect("probe symlink target capacity in the owned fixture root");
        assert!(capacity >= 5, "filesystem cannot store the link fixture");
        capacity
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn symlink_capacity_probe_preserves_limits_and_unexpected_errors() {
        for capacity in [0, 1, 255, 1_022, 1_023, 4_094, 4_095] {
            let mut attempts = 0;
            let observed = symlink_target_capacity(|length| {
                attempts += 1;
                if length <= capacity {
                    Ok(())
                } else {
                    Err(io::Error::from_raw_os_error(libc::ENAMETOOLONG))
                }
            })
            .unwrap();
            assert_eq!(observed, capacity);
            assert!(attempts <= 12);
        }
        let error = symlink_target_capacity(|_| Err(io::Error::from_raw_os_error(libc::EACCES)))
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EACCES));
    }

    #[test]
    fn windows_name_refusals_mirror_the_primitive() {
        for name in ["", ".", "..", "a\0b", "a:b", "a/b", "a\\b"] {
            assert!(windows_refuses_name(name), "{name:?}");
        }
        assert!(windows_refuses_name(
            &"a".repeat(usize::from(u16::MAX) / 2 + 1)
        ));
        for name in ["clip.webm", "...", "a b", "\u{e9}t\u{e9}.png"] {
            assert!(!windows_refuses_name(name), "{name:?}");
        }
        assert!(!windows_refuses_name(
            &"a".repeat(usize::from(u16::MAX) / 2)
        ));
    }

    /// A self-prepending link answers 403 at the hop limit with one bounded
    /// walk. Linux uses the largest fixture target its filesystem can store,
    /// up to the original 4093 bytes; XFS has a smaller capacity than ext4.
    /// Other Unix targets retain the cycle and deep-tree coverage.
    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_bounds_self_prepending_links_and_cycles() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        std::fs::create_dir(root.join("real")).unwrap();
        std::fs::write(root.join("real/end.bin"), b"reached").unwrap();
        #[cfg(target_os = "linux")]
        {
            let capacity = stored_symlink_target_capacity(root);
            let repeats = ((capacity - 3) / 2).min(2_045);
            let big = std::iter::once("big")
                .chain(std::iter::repeat_n("x", repeats))
                .collect::<Vec<_>>()
                .join("/");
            symlink(&big, root.join("big")).unwrap();
            eprintln!(
                "content-server self-prepending fixture: capacity={capacity} \
                 odd_capacity={} used_bytes={}",
                capacity - usize::from(capacity.is_multiple_of(2)),
                big.len()
            );
        }
        symlink("self.bin", root.join("self.bin")).unwrap();
        symlink("pong.bin", root.join("ping.bin")).unwrap();
        symlink("ping.bin", root.join("pong.bin")).unwrap();
        symlink("loop/real", root.join("loop")).unwrap();
        let deep = vec!["d"; 200].join("/");
        std::fs::create_dir_all(root.join("real").join(&deep)).unwrap();
        std::fs::write(root.join("real").join(&deep).join("leaf.bin"), b"deep").unwrap();
        symlink(format!("real/{deep}"), root.join("deep")).unwrap();
        let mut server = start_confined(root).await;

        #[cfg(target_os = "linux")]
        for target in ["/content/big", "/content/big/x/end.bin"] {
            let response = request(server.local_addr(), target).await;
            assert_outcome("link-loop", &response);
        }
        for target in [
            "/content/self.bin",
            "/content/ping.bin",
            "/content/loop/end.bin",
        ] {
            let response = request(server.local_addr(), target).await;
            assert!(
                response.starts_with(b"HTTP/1.1 403 Forbidden"),
                "{target}: {}",
                String::from_utf8_lossy(&response)
            );
        }
        let through_link = request(server.local_addr(), "/content/deep/leaf.bin").await;
        assert!(
            through_link.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&through_link)
        );
        assert!(through_link.ends_with(b"deep"));
        let direct = request(
            server.local_addr(),
            &format!("/content/real/{deep}/leaf.bin"),
        )
        .await;
        assert!(direct.ends_with(b"deep"));
        server.shutdown().await.unwrap();
    }

    /// Removes a `d/d/.../d/leaf.bin` chain under the held root bottom-up
    /// through descriptors: a recursive removal holds one descriptor per
    /// level, and a path-mediating security module refuses its long paths.
    #[cfg(target_os = "linux")]
    struct DeepChain(PathBuf);

    #[cfg(target_os = "linux")]
    impl Drop for DeepChain {
        fn drop(&mut self) {
            use std::os::fd::{AsRawFd, FromRawFd};

            let Ok(mut held) = File::open(&self.0) else {
                return;
            };
            let mut depth = 0_usize;
            while let Ok(child) = open_directory_at_for_children(&held, "d") {
                held = child;
                depth += 1;
            }
            // SAFETY: a held directory descriptor and NUL-terminated names;
            // a successful `openat` returns one uniquely owned descriptor.
            unsafe {
                libc::unlinkat(held.as_raw_fd(), c"leaf.bin".as_ptr(), 0);
                for _ in 0..depth {
                    let parent = libc::openat(
                        held.as_raw_fd(),
                        c"..".as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    );
                    if parent < 0 {
                        return;
                    }
                    held = File::from_raw_fd(parent);
                    libc::unlinkat(held.as_raw_fd(), c"d".as_ptr(), libc::AT_REMOVEDIR);
                }
            }
        }
    }

    /// A request deeper than `PATH_MAX` follows all 40 links, each carrying
    /// the largest odd target this filesystem stores (4095 bytes on ext4,
    /// 1023 on XFS). The full-capacity fixture walks 84,043 components, beyond
    /// an 83,968 cap; the pure maximal-link test covers that case
    /// independently of filesystem capacity. Smaller-capacity fixtures still
    /// serve the complete 40-link deep request and refuse self-prepending links.
    ///
    /// The full-capacity tree is about 168 KB deep as a path. Linux allows that, but
    /// a path-mediating security module (for example a container's AppArmor
    /// profile) refuses any operation whose full path exceeds its buffer with
    /// `ENAMETOOLONG`, which the server cannot work around. That environment
    /// fails the test unless the operator explicitly sets
    /// `AIPERF_TEST_SKIP_CONTENT_SERVER_DEEP_TREE_ON_ENAMETOOLONG=1`; no other
    /// value enables the escape. The maximal symlink fixtures are Linux-only
    /// because XNU cannot store targets of this length.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn content_server_serves_forty_maximal_links_over_a_tree_deeper_than_path_max() {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::symlink;

        const REQUEST_DEPTH: usize = 2_200;
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let capacity = stored_symlink_target_capacity(root);
        // A one-byte name and separator use two bytes; `Lxx` replaces a `d`
        // at the front of intermediate targets and therefore costs one name.
        let link_components = capacity.div_ceil(2);
        let target_bytes = 2 * link_components - 1;
        let intermediate_names = link_components - 2;
        let tree_depth =
            (MAX_SYMLINK_HOPS - 1) * intermediate_names + link_components + REQUEST_DEPTH;
        eprintln!(
            "content-server maximal-link fixture: capacity={capacity} \
             odd_capacity={target_bytes} used_bytes={target_bytes} \
             target_components={link_components} full_path_max={}",
            target_bytes == PATH_MAX_BYTES - 1
        );
        let _chain = DeepChain(root.to_path_buf());

        // Build `d/d/.../d/leaf.bin` top-down through held descriptors, since
        // the full path is far longer than `PATH_MAX`.
        let mut held = File::open(root).unwrap();
        for depth in 0..tree_depth {
            // SAFETY: a held directory descriptor and a NUL-terminated name.
            if unsafe { libc::mkdirat(held.as_raw_fd(), c"d".as_ptr(), 0o700) } != 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::ENAMETOOLONG) {
                    const OPT_OUT: &str =
                        "AIPERF_TEST_SKIP_CONTENT_SERVER_DEEP_TREE_ON_ENAMETOOLONG";
                    if std::env::var_os(OPT_OUT).as_deref() == Some(OsStr::new("1")) {
                        eprintln!(
                            "skipped by explicit {OPT_OUT}=1: path mediation refuses a \
                             {depth}-deep tree ({error})"
                        );
                        return;
                    }
                    panic!(
                        "mkdirat at depth {depth}: {error}; a known AppArmor profile may \
                         explicitly skip this environment-only limitation with {OPT_OUT}=1"
                    );
                }
                panic!("mkdirat at depth {depth}: {error}");
            }
            held = open_directory_at_for_children(&held, "d").unwrap();
        }
        let mut leaf =
            aiperf_core::fsio::artifact_file::create_new_file_at(&held, "leaf.bin").unwrap();
        std::io::Write::write_all(&mut leaf, b"deepest").unwrap();
        drop((leaf, held));
        for hop in 1..MAX_SYMLINK_HOPS {
            let target = format!("L{:02}{}", hop + 1, "/d".repeat(intermediate_names));
            assert_eq!(target.len(), target_bytes);
            symlink(&target, root.join(format!("L{hop:02}"))).unwrap();
        }
        let last = format!("d{}", "/d".repeat(link_components - 1));
        assert_eq!(last.len(), target_bytes);
        symlink(&last, root.join(format!("L{MAX_SYMLINK_HOPS:02}"))).unwrap();
        let big = std::iter::once("big")
            .chain(std::iter::repeat_n("x", ((capacity - 3) / 2).min(2_045)))
            .collect::<Vec<_>>()
            .join("/");
        symlink(&big, root.join("big")).unwrap();
        let mut server = start_confined(root).await;

        let request_path = format!("L01/{}leaf.bin", "d/".repeat(REQUEST_DEPTH));
        assert!(request_path.len() > PATH_MAX_BYTES);
        format!("/content/{request_path}")
            .parse::<http::Uri>()
            .unwrap();
        let walked = tree_depth + 1;
        if target_bytes == PATH_MAX_BYTES - 1 {
            assert_eq!(walked, 84_043);
            assert!(walked > (MAX_SYMLINK_HOPS + 1) * (PATH_MAX_BYTES / 2));
        }
        assert!(walked <= resolved_component_limit(REQUEST_DEPTH + 2));
        let served = request(server.local_addr(), &format!("/content/{request_path}")).await;
        assert!(
            served.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&served[..served.len().min(200)])
        );
        assert_eq!(split_response(&served).1, b"deepest");

        for target in [
            "/content/big".to_owned(),
            format!("/content/big/{}end.bin", "x/".repeat(REQUEST_DEPTH)),
        ] {
            let response = request(server.local_addr(), &target).await;
            assert_outcome("link-loop", &response);
        }
        server.shutdown().await.unwrap();
        eprintln!(
            "content-server deep-tree proof: served {walked} components through \
             {MAX_SYMLINK_HOPS} maximal links over a tree deeper than PATH_MAX"
        );
    }

    /// A name longer than the filesystem allows fails with `ENAMETOOLONG`, a
    /// refusal of the name's shape rather than a server error, at any
    /// position in the request.
    #[cfg(unix)]
    #[tokio::test]
    async fn content_server_answers_403_for_an_overlong_name() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("images")).unwrap();
        let mut server = start_confined(directory.path()).await;

        let long = "n".repeat(300);
        for target in [
            format!("/content/{long}"),
            format!("/content/{long}/clip.webm"),
            format!("/content/images/{long}.png"),
        ] {
            let response = request(server.local_addr(), &target).await;
            assert_outcome("overlong-name", &response);
        }
        server.shutdown().await.unwrap();
    }

    /// Windows names the confined-open primitive refuses answer 404 before
    /// any open, rather than the reparse-point 403 the primitive's error
    /// would otherwise map to.
    #[cfg(windows)]
    #[tokio::test]
    async fn content_server_answers_404_for_names_windows_refuses() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("images")).unwrap();
        let mut server = start_confined(directory.path()).await;
        for target in ["/content/images/a%3Ab.png", "/content/images/a%00b.png"] {
            let response = request(server.local_addr(), target).await;
            assert_outcome("windows-refused-name", &response);
        }
        server.shutdown().await.unwrap();
    }

    /// In-root Windows symlinks and junctions are resolved and re-walked from
    /// the held root; one that escapes answers 403. Creating a symlink needs
    /// `SeCreateSymbolicLinkPrivilege` (or developer mode), so the symlink half
    /// reports itself skipped without it; the junction half needs none.
    #[cfg(windows)]
    #[tokio::test]
    async fn content_server_follows_in_root_windows_links() {
        use std::os::windows::fs::{symlink_dir, symlink_file};

        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().canonicalize().unwrap().join("root");
        let outside = parent.path().canonicalize().unwrap().join("outside");
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("images/inside.png"), b"inside").unwrap();
        std::fs::write(outside.join("secret.txt"), b"must-not-leak").unwrap();
        // `mklink /J` takes a Win32 path; strip the verbatim prefix that
        // `canonicalize` adds, keeping its long, canonically cased spelling.
        let plain = |path: &Path| {
            let text = path.to_str().unwrap();
            text.strip_prefix(r"\\?\").unwrap_or(text).to_owned()
        };
        for (link, target) in [("gallery", root.join("images")), ("away", outside.clone())] {
            let status = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(root.join(link))
                .arg(plain(&target))
                .status()
                .unwrap();
            assert!(status.success(), "mklink /J {link}");
        }
        let mut server = start_confined(&root).await;
        let served = request(server.local_addr(), "/content/gallery/inside.png").await;
        assert!(
            served.starts_with(b"HTTP/1.1 200 OK"),
            "{}",
            String::from_utf8_lossy(&served)
        );
        assert!(served.ends_with(b"inside"));
        let escaped = request(server.local_addr(), "/content/away/secret.txt").await;
        assert!(escaped.starts_with(b"HTTP/1.1 403 Forbidden"));
        assert!(!escaped.ends_with(b"must-not-leak"));

        match symlink_file(r"images\inside.png", root.join("alias.png")) {
            Err(error) if error.raw_os_error() == Some(1314) => {
                eprintln!("skipped: symlink creation needs SeCreateSymbolicLinkPrivilege");
            }
            created => {
                created.unwrap();
                symlink_dir("images", root.join("linked")).unwrap();
                symlink_file(r"..\outside\secret.txt", root.join("up.txt")).unwrap();
                symlink_file(outside.join("secret.txt"), root.join("escape.txt")).unwrap();
                for target in ["/content/alias.png", "/content/linked/inside.png"] {
                    let response = request(server.local_addr(), target).await;
                    assert!(
                        response.starts_with(b"HTTP/1.1 200 OK"),
                        "{target}: {}",
                        String::from_utf8_lossy(&response)
                    );
                    assert!(response.ends_with(b"inside"), "{target}");
                }
                for target in ["/content/up.txt", "/content/escape.txt"] {
                    let response = request(server.local_addr(), target).await;
                    assert!(
                        response.starts_with(b"HTTP/1.1 403 Forbidden"),
                        "{target}: {}",
                        String::from_utf8_lossy(&response)
                    );
                    assert!(!response.ends_with(b"must-not-leak"), "{target}");
                }
                // A link target naming what a request may not name gets the
                // request's screen and status, not the primitive's 403.
                symlink_file(r"images\a:b.png", root.join("stream.png")).unwrap();
                for target in ["/content/stream.png", "/content/images/a%3Ab.png"] {
                    let response = request(server.local_addr(), target).await;
                    assert_outcome("windows-refused-name", &response);
                }
            }
        }
        server.shutdown().await.unwrap();
    }
}
