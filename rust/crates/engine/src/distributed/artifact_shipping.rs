// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded-memory cross-host artifact shipping over HTTP and streaming zstd.
//!
//! - **Send** ([`FileCompressor`]): read the file in [`CHUNK_SIZE`]-byte chunks
//!   through a `zstd::stream::read::Encoder` and yield each compressed chunk. The
//!   client streams those chunks into the request body over a bounded channel
//!   so backpressure caps in-flight bytes.
//! - **Receive** (`decode_channel_to_file`): stream the request body frames
//!   into a `zstd::stream::raw::Decoder` writing to a `.part` file, then atomic
//!   `rename` to the final path (crash-safe: a partial upload never leaves a
//!   truncated final file). Bounded [`CHUNK_SIZE`] chunks throughout.
//!
//! Metrics summaries use velo; this HTTP plane carries per-record artifacts,
//! `inputs.json`, the controller's dataset sources (`GET /dataset/{name}` and
//! `GET /dataset-manifest`), and the controller's resolved tokenizer bundles
//! (`GET /tokenizer-manifest` and `GET /tokenizer-file`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use super::artifact_custody::{ArtifactCustody, ArtifactGeneration, ArtifactWrite};

use aiperf_core::protocol::controller::{ARTIFACT_TLS_SERVER_NAME, ArtifactTlsIdentity};
use anyhow::{Context, Result, bail, ensure};
use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Extension, Path as AxumPath, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures::StreamExt;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use rand::TryRngCore;
use rustls::pki_types::{CertificateDer, ServerName};
use tokio::sync::{Semaphore, mpsc, oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::{TlsAcceptor, TlsConnector};

use crate::distributed::transport::ArtifactChannelServerConfig;

/// The read/compress/write chunk size. Both the compressor's read buffer and the decoder's
/// per-frame write are bounded by this, so peak per-transfer memory is O(chunk),
/// independent of the artifact file size.
pub const CHUNK_SIZE: usize = 65536;

/// The `Content-Encoding` value a worker group sets when it streams a zstd-compressed
/// artifact body; the controller streaming-decompresses only when it matches.
pub const ZSTD_CONTENT_ENCODING: &str = "zstd";

/// Per-file ceiling for one shipped tokenizer artifact, enforced on the bytes
/// actually read by the controller and on the bytes actually decoded by the
/// worker group — not on a size sampled once at registration, because a source
/// can be replaced or grow between enumeration and serving. The artifact
/// predicate already excludes weights, so this only guards against a
/// pathological file; Python's bundle route enforces the same kind of cap
/// (`BUNDLE_MAX_BYTES`) as an allowlist-slip guard. Dataset transfers carry no
/// such ceiling.
pub(crate) const MAX_TOKENIZER_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;

const DATASET_SERVE_EVENT_LEVEL: tracing::Level = tracing::Level::DEBUG;
const TLS_HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const TLS_HANDSHAKE_MAX_CONCURRENT: usize = 32;
const SERVER_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);
const SERVER_FORCE_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// `AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT` — the artifact-upload barrier
/// deadline, in seconds.
///
/// @env type: u64 seconds
/// @env default: const
/// @env description: Deadline in seconds for the controller's artifact-upload barrier (every launched worker group must finish shipping its artifacts) and, on the worker side, the cumulative DNS-recovery allowance that excludes healthy transfer time and each Velo artifact OPEN/CLOSE reply wait. When the worker's exact artifact set has an upload barrier, this value is also added to its independent 30-second OTLP report-release wait because the controller consumes uploaded private history before committing. No-upload waits and the 30-second post-release final-delivery budget are unchanged. Read fresh at each use; unset, unparseable, and non-Unicode values all fall back to the default, and `0` is accepted as a zero-length deadline. The controller barrier, worker DNS allowance, individual Velo reply deadlines, and OTLP release allowances are independent deadlines, not one shared budget.
const ARTIFACT_UPLOAD_TIMEOUT_ENV: &str = "AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT";
const DEFAULT_ARTIFACT_UPLOAD_TIMEOUT_SECONDS: u64 = 300;

/// Duration policy shared by the controller upload barrier and worker DNS retries.
/// The controller has its own barrier deadline; workers spend a cumulative DNS
/// recovery allowance that excludes healthy transfer time, not a shared deadline.
pub(crate) fn artifact_upload_timeout() -> std::time::Duration {
    let secs = aiperf_core::env::read_raw(ARTIFACT_UPLOAD_TIMEOUT_ENV)
        .ok()
        .flatten()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(DEFAULT_ARTIFACT_UPLOAD_TIMEOUT_SECONDS);
    std::time::Duration::from_secs(secs)
}

/// Listen backlog large enough to hold every worker group's initial artifact
/// upload connection without the kernel dropping SYNs before this process
/// gets around to `accept()`ing each one. `TcpListener::bind` delegates to
/// mio's hardcoded default backlog of 128, which a large distributed run's
/// worker-group count can exceed.
const ARTIFACT_LISTEN_BACKLOG: u32 = 1024;

async fn bind_artifact_listener(bind: SocketAddr) -> Result<std::net::TcpListener> {
    // Unspecified addresses follow the hub family policy; concrete IPs stay exact.
    let listener = crate::distributed::transport::connect::bind_wildcard_listener_with_backlog(
        bind,
        ARTIFACT_LISTEN_BACKLOG as i32,
    )
    .with_context(|| format!("binding artifact upload server to {bind}"))?;
    listener
        .set_nonblocking(true)
        .context("setting artifact upload listener nonblocking")?;
    Ok(listener)
}

/// One worker-group-local bearer capability for the per-run artifact channel.
///
/// It deliberately does not implement serialization, display, or string
/// conversion. The controller receives only [`Self::digest_bytes`].
pub(crate) struct ArtifactBearer([u8; 32]);

impl ArtifactBearer {
    pub(crate) fn generate() -> Result<Self> {
        let mut bytes = [0_u8; 32];
        rand::rngs::OsRng
            .try_fill_bytes(&mut bytes)
            .map_err(|_| anyhow::anyhow!("OS RNG could not mint artifact capability"))?;
        Ok(Self(bytes))
    }

    pub(crate) fn digest_bytes(&self) -> [u8; 32] {
        *blake3::hash(&self.hex_bytes()).as_bytes()
    }

    fn hex_bytes(&self) -> [u8; 64] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut hex = [0_u8; 64];
        for (index, byte) in self.0.iter().copied().enumerate() {
            hex[index * 2] = HEX[(byte >> 4) as usize];
            hex[index * 2 + 1] = HEX[(byte & 0x0F) as usize];
        }
        hex
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn from_test_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl std::fmt::Debug for ArtifactBearer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ArtifactBearer([REDACTED])")
    }
}

mod dns;
use dns::{ArtifactResolver, DnsRecoveryBudget, artifact_resolver};

/// A pinned-TLS, bearer-authenticated client for one controller artifact channel.
#[derive(Clone)]
pub(crate) struct ArtifactChannelClient {
    authority: String,
    authorization: axum::http::HeaderValue,
    tls: Arc<rustls::ClientConfig>,
    record_receiver_expected: bool,
    resolver: ArtifactResolver,
    dns_recovery_budget: Option<DnsRecoveryBudget>,
}

impl ArtifactChannelClient {
    pub(crate) fn new(
        authority: String,
        server_config: ArtifactChannelServerConfig,
        bearer: ArtifactBearer,
    ) -> Result<Self> {
        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(CertificateDer::from(
                server_config.server_certificate_der().to_vec(),
            ))
            .context("installing pinned artifact TLS certificate")?;
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let tls = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|_| anyhow::anyhow!("aws-lc cannot provide artifact TLS protocols"))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        let mut raw = b"Bearer ".to_vec();
        raw.extend_from_slice(&bearer.hex_bytes());
        let authorization = axum::http::HeaderValue::from_bytes(&raw)
            .context("constructing artifact authorization header")?;
        Ok(Self {
            authority,
            authorization,
            tls: Arc::new(tls),
            record_receiver_expected: server_config.record_receiver_expected(),
            resolver: artifact_resolver(),
            dns_recovery_budget: None,
        })
    }

    pub(crate) fn record_receiver_expected(&self) -> bool {
        self.record_receiver_expected
    }

    fn request<B>(&self, method: &str, path: &str, body: B) -> Result<hyper::Request<B>> {
        hyper::Request::builder()
            .method(method)
            .uri(path)
            .header(hyper::header::HOST, &self.authority)
            .header(hyper::header::AUTHORIZATION, &self.authorization)
            .body(body)
            .context("building authenticated artifact request")
    }

    async fn connect_and_send<B>(
        &self,
        request: hyper::Request<B>,
        label: &str,
    ) -> Result<hyper::Response<hyper::body::Incoming>>
    where
        B: hyper::body::Body + Send + 'static,
        B::Data: Send,
        B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        // Keep the request body unpolled while DNS is unavailable. Retrying a
        // complete upload after handing bytes to HTTP would replay ambiguous work.
        let authority = self
            .authority
            .parse::<hyper::http::uri::Authority>()
            .map_err(|_| anyhow::anyhow!("invalid artifact server authority"))?;
        ensure!(
            authority.port_u16().is_some()
                && !authority.host().is_empty()
                && !authority.as_str().contains('@'),
            "invalid artifact server authority"
        );
        let addresses = dns::resolve(
            &self.authority,
            &self.resolver,
            self.dns_recovery_budget.as_ref(),
        )
        .await?;
        let stream = tokio::net::TcpStream::connect(addresses.as_slice())
            .await
            .with_context(|| format!("connecting to {label} server"))?;
        let server_name = ServerName::try_from(ARTIFACT_TLS_SERVER_NAME.to_owned())
            .map_err(|_| anyhow::anyhow!("invalid fixed artifact TLS server name"))?;
        let stream = TlsConnector::from(self.tls.clone())
            .connect(server_name, stream)
            .await
            .with_context(|| format!("artifact TLS handshake for {label}"))?;
        let io = hyper_util::rt::TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .with_context(|| format!("{label} HTTP handshake"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        sender
            .send_request(request)
            .await
            .with_context(|| format!("sending {label} request"))
    }
}

#[derive(Clone)]
pub(crate) struct ArtifactChannelRegistrar {
    authorization_state: Arc<parking_lot::RwLock<ArtifactAuthorizationState>>,
    server_config: ArtifactChannelServerConfig,
    custody: Arc<ArtifactCustody>,
    done: watch::Sender<HashSet<u32>>,
}

pub(crate) struct ArtifactRegistrationPlan {
    registrar: ArtifactChannelRegistrar,
    worker_group_id: usize,
    digest: [u8; 32],
    is_active: bool,
    generation: Arc<ArtifactGeneration>,
}

impl ArtifactRegistrationPlan {
    #[cfg(test)]
    pub(crate) fn generation(&self) -> Arc<ArtifactGeneration> {
        self.generation.clone()
    }

    pub(crate) fn server_config(&self) -> ArtifactChannelServerConfig {
        self.registrar.server_config()
    }

    pub(crate) fn commit(mut self) {
        {
            let mut authorization = self.registrar.authorization_state.write();
            authorization.slots[self.worker_group_id] =
                ArtifactAuthorizationSlot::Authorized(self.digest, self.generation.clone());
            authorization.committed_digests.insert(self.digest);
        }
        self.is_active = false;
    }
}

impl Drop for ArtifactRegistrationPlan {
    fn drop(&mut self) {
        if self.is_active {
            self.registrar.authorization_state.write().slots[self.worker_group_id] =
                ArtifactAuthorizationSlot::Vacant;
        }
    }
}

#[derive(Clone)]
enum ArtifactAuthorizationSlot {
    Vacant,
    Preparing([u8; 32]),
    Authorized([u8; 32], Arc<ArtifactGeneration>),
}

struct ArtifactAuthorizationState {
    slots: Box<[ArtifactAuthorizationSlot]>,
    // Exact admission retries reuse their receipt; a new admission must never
    // revive a capability held by any earlier committed incarnation.
    committed_digests: HashSet<[u8; 32]>,
}

impl ArtifactChannelRegistrar {
    /// Borrow the already-authorized generation; the registry owns the outer seal lock.
    pub(crate) fn generation(&self, worker_group_id: u32) -> Option<Arc<ArtifactGeneration>> {
        match self
            .authorization_state
            .read()
            .slots
            .get(worker_group_id as usize)
        {
            Some(ArtifactAuthorizationSlot::Authorized(_, generation)) => Some(generation.clone()),
            _ => None,
        }
    }

    pub(crate) fn prepare(
        &self,
        worker_group_id: u32,
        digest: [u8; 32],
    ) -> Result<ArtifactRegistrationPlan> {
        let worker_group_id = worker_group_id as usize;
        let mut authorization = self.authorization_state.write();
        ensure!(
            worker_group_id < authorization.slots.len(),
            "artifact registration worker group is out of range"
        );
        ensure!(
            !authorization.committed_digests.contains(&digest),
            "artifact replacement requires a fresh capability"
        );
        ensure!(
            authorization
                .slots
                .iter()
                .enumerate()
                .all(|(other_id, slot)| other_id == worker_group_id
                    || !matches!(
                        slot,
                        ArtifactAuthorizationSlot::Preparing(existing)
                            | ArtifactAuthorizationSlot::Authorized(existing, _)
                            if *existing == digest
                    )),
            "artifact capability is already bound to another worker group"
        );
        ensure!(
            matches!(
                authorization.slots[worker_group_id],
                ArtifactAuthorizationSlot::Vacant
            ),
            "worker group already has an artifact registration"
        );
        authorization.slots[worker_group_id] = ArtifactAuthorizationSlot::Preparing(digest);
        Ok(ArtifactRegistrationPlan {
            registrar: self.clone(),
            worker_group_id,
            digest,
            is_active: true,
            generation: self.custody.candidate(worker_group_id as u32, digest),
        })
    }

    /// Replace this worker group's authorized bearer with its re-admitted
    /// successor incarnation's. The membership ledger has already replaced the
    /// member's committed reply with the successor's preparation, so the prior
    /// incarnation's bearer is revoked here at once — an in-flight upload from
    /// the process being replaced stops authenticating — and the new bearer
    /// publishes only at commit, exactly like [`Self::prepare`]. Refused unless
    /// the group currently holds an authorized registration, so a claimant that
    /// was never admitted cannot manufacture one.
    pub(crate) fn replace(
        &self,
        worker_group_id: u32,
        digest: [u8; 32],
    ) -> Result<ArtifactRegistrationPlan> {
        let worker_group_id = worker_group_id as usize;
        let mut authorization = self.authorization_state.write();
        ensure!(
            worker_group_id < authorization.slots.len(),
            "artifact registration worker group is out of range"
        );
        ensure!(
            matches!(
                authorization.slots[worker_group_id],
                ArtifactAuthorizationSlot::Authorized(_, _)
            ),
            "worker group has no committed artifact registration to replace"
        );
        if let ArtifactAuthorizationSlot::Authorized(_, generation) =
            &authorization.slots[worker_group_id]
        {
            generation
                .revoke()
                .context("accepted terminal artifact generation cannot be replaced")?;
        }
        self.done.send_modify(|done| {
            done.remove(&(worker_group_id as u32));
        });
        authorization.slots[worker_group_id] = ArtifactAuthorizationSlot::Vacant;
        ensure!(
            !authorization.committed_digests.contains(&digest),
            "artifact replacement requires a fresh capability"
        );
        ensure!(
            authorization
                .slots
                .iter()
                .enumerate()
                .all(|(other_id, slot)| other_id == worker_group_id
                    || !matches!(
                        slot,
                        ArtifactAuthorizationSlot::Preparing(existing)
                            | ArtifactAuthorizationSlot::Authorized(existing, _)
                            if *existing == digest
                    )),
            "artifact capability is already bound to another worker group"
        );
        authorization.slots[worker_group_id] = ArtifactAuthorizationSlot::Preparing(digest);
        Ok(ArtifactRegistrationPlan {
            registrar: self.clone(),
            worker_group_id,
            digest,
            is_active: true,
            generation: self.custody.candidate(worker_group_id as u32, digest),
        })
    }

    pub(crate) fn server_config(&self) -> ArtifactChannelServerConfig {
        self.server_config.clone()
    }
}

#[derive(Clone)]
struct AuthenticatedWorkerGroupId(u32, Arc<ArtifactGeneration>);

struct TlsListener {
    completed: mpsc::Receiver<(
        tokio_rustls::server::TlsStream<tokio::net::TcpStream>,
        SocketAddr,
    )>,
    local_addr: SocketAddr,
}

struct ArtifactUploadLifecycle {
    runtime: tokio::runtime::Handle,
    /// A lifecycle moved into the origin-runtime reaper must never schedule a
    /// second reaper if that runtime has already stopped accepting work.
    can_spawn_reaper: bool,
    application_shutdown_tx: Option<oneshot::Sender<()>>,
    application_force_tx: Option<oneshot::Sender<()>>,
    admission_shutdown_tx: Option<oneshot::Sender<()>>,
    application_task: Option<JoinHandle<()>>,
    admission_task: Option<JoinHandle<()>>,
    application_error: Option<String>,
    admission_error: Option<String>,
    blocking_tasks: Option<ArtifactBlockingTasks>,
    #[cfg(feature = "test-util")]
    task_monitor: TestTaskMonitor,
}

#[derive(Clone)]
struct ArtifactBlockingTaskSender {
    requests: mpsc::Sender<ArtifactBlockingTask>,
}

enum ArtifactBlockingTask {
    Upload {
        rx: mpsc::Receiver<UploadChunk>,
        dest: PathBuf,
        custody: ArtifactWrite,
        zstd: bool,
        completed: oneshot::Sender<std::result::Result<(), String>>,
        #[cfg(feature = "test-util")]
        task_monitor: TestTaskMonitor,
    },
    Dataset {
        source: DatasetSource,
        /// Log route class of the requesting route (`"dataset"` or
        /// `"tokenizer"`), so a compressor failure names the plane it served.
        route_class: &'static str,
        /// Ceiling on the source bytes the compressor may read. `None` for a
        /// dataset source; `Some` for a tokenizer artifact.
        max_bytes: Option<u64>,
        chunks: mpsc::Sender<std::result::Result<Bytes, io::Error>>,
        #[cfg(feature = "test-util")]
        task_monitor: TestTaskMonitor,
    },
}

struct ArtifactBlockingTasks {
    sender: ArtifactBlockingTaskSender,
    shutdown: watch::Sender<()>,
    task: Option<JoinHandle<()>>,
}

/// A blocking operation whose handle remains owned if its caller is cancelled.
///
/// Tokio cannot abort a running `spawn_blocking` closure. Dropping its handle
/// would detach that closure, so cancellation moves the handle to the runtime
/// that created it and keeps joining there.
struct OwnedBlockingIoTask {
    runtime: tokio::runtime::Handle,
    task: Option<JoinHandle<io::Result<()>>>,
    route_class: &'static str,
    operation: &'static str,
}

impl OwnedBlockingIoTask {
    fn new(
        task: JoinHandle<io::Result<()>>,
        route_class: &'static str,
        operation: &'static str,
    ) -> Self {
        Self {
            runtime: tokio::runtime::Handle::current(),
            task: Some(task),
            route_class,
            operation,
        }
    }

    async fn join(&mut self) -> Result<()> {
        let result = match self.task.as_mut() {
            Some(task) => task.await,
            None => return Ok(()),
        };
        self.task = None;
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(error).context(self.operation),
            Err(error) => Err(anyhow::anyhow!("{} task panicked: {error}", self.operation)),
        }
    }
}

impl Drop for OwnedBlockingIoTask {
    fn drop(&mut self) {
        let Some(task) = self.task.take() else {
            return;
        };
        let runtime = self.runtime.clone();
        let route_class = self.route_class;
        let operation = self.operation;
        runtime.spawn(async move {
            match task.await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => tracing::debug!(
                    target: "aiperf_distributed_artifact",
                    error = %error,
                    route_class,
                    outcome = "reaper_task_failed",
                    operation,
                    "reaped artifact blocking task failed"
                ),
                Err(error) => tracing::error!(
                    target: "aiperf_distributed_artifact",
                    error = %error,
                    route_class,
                    outcome = "reaper_task_panicked",
                    operation,
                    "reaped artifact blocking task panicked"
                ),
            }
        });
    }
}

impl ArtifactBlockingTaskSender {
    async fn start_upload(
        &self,
        rx: mpsc::Receiver<UploadChunk>,
        dest: PathBuf,
        custody: ArtifactWrite,
        zstd: bool,
        #[cfg(feature = "test-util")] task_monitor: TestTaskMonitor,
    ) -> Result<oneshot::Receiver<std::result::Result<(), String>>> {
        let (completed, receiver) = oneshot::channel();
        self.requests
            .send(ArtifactBlockingTask::Upload {
                rx,
                dest,
                custody,
                zstd,
                completed,
                #[cfg(feature = "test-util")]
                task_monitor,
            })
            .await
            .map_err(|_| anyhow::anyhow!("artifact blocking task supervisor stopped"))?;
        Ok(receiver)
    }

    async fn start_dataset(
        &self,
        source: DatasetSource,
        route_class: &'static str,
        max_bytes: Option<u64>,
        chunks: mpsc::Sender<std::result::Result<Bytes, io::Error>>,
        #[cfg(feature = "test-util")] task_monitor: TestTaskMonitor,
    ) -> Result<()> {
        self.requests
            .send(ArtifactBlockingTask::Dataset {
                source,
                route_class,
                max_bytes,
                chunks,
                #[cfg(feature = "test-util")]
                task_monitor,
            })
            .await
            .map_err(|_| anyhow::anyhow!("artifact blocking task supervisor stopped"))
    }
}

impl ArtifactBlockingTasks {
    fn start(#[cfg(feature = "test-util")] task_monitor: TestTaskMonitor) -> Self {
        let (requests_tx, mut requests_rx) = mpsc::channel(32);
        let (shutdown, mut shutdown_rx) = watch::channel(());
        #[cfg(feature = "test-util")]
        let supervisor = task_monitor.enter(TestTaskKind::BlockingSupervisor);
        let task = tokio::spawn(async move {
            #[cfg(feature = "test-util")]
            let _supervisor = supervisor;
            let mut tasks = JoinSet::new();
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => break,
                    joined = tasks.join_next(), if !tasks.is_empty() => {
                        if let Some(Err(error)) = joined {
                            tracing::error!(target: "aiperf_distributed_artifact", error = %error, route_class = "artifact", outcome = "blocking_task_panicked", "artifact blocking task panicked");
                        }
                    }
                    request = requests_rx.recv() => match request {
                        Some(ArtifactBlockingTask::Upload { rx, dest, custody, zstd, completed, #[cfg(feature = "test-util")] task_monitor }) => {
                            #[cfg(feature = "test-util")]
                            let writer = task_monitor.enter(TestTaskKind::UploadWriter);
                            tasks.spawn(async move {
                                let result = tokio::task::spawn_blocking(move || {
                                    #[cfg(feature = "test-util")] let _writer = writer;
                                    decode_channel_to_file_with_custody(rx, &dest, zstd, None, Some(&custody))
                                }).await;
                                let result = match result {
                                    Ok(Ok(())) => Ok(()),
                                    Ok(Err(error)) => Err(error.to_string()),
                                    Err(error) => Err(format!("artifact upload writer task panicked: {error}")),
                                };
                                if let Err(error) = &result {
                                    tracing::debug!(target: "aiperf_distributed_artifact", error = %error, route_class = "artifact", outcome = "writer_failed", "artifact upload writer stopped");
                                }
                                let _ = completed.send(result);
                            });
                        }
                        Some(ArtifactBlockingTask::Dataset { source, route_class, max_bytes, chunks, #[cfg(feature = "test-util")] task_monitor }) => {
                            #[cfg(feature = "test-util")]
                            let compressor = task_monitor.enter(TestTaskKind::DatasetCompressor);
                            tasks.spawn(async move {
                                let result = tokio::task::spawn_blocking(move || {
                                    #[cfg(feature = "test-util")] let _compressor = compressor;
                                    let DatasetSource::Path(path) = source;
                                    let mut served: u64 = 0;
                                    let result = FileCompressor::open(&path).and_then(|mut compressor| {
                                        while let Some(chunk) = compressor.next_chunk()? {
                                            served = served.saturating_add(chunk.len() as u64);
                                            if let Some(max) = max_bytes
                                                && served > max
                                            {
                                                return Err(io::Error::new(
                                                    io::ErrorKind::InvalidData,
                                                    format!("shipped source exceeded its {max}-byte ceiling"),
                                                ));
                                            }
                                            if chunks.blocking_send(Ok(Bytes::from(chunk))).is_err() { break; }
                                        }
                                        Ok(())
                                    });
                                    if let Err(error) = &result { let _ = chunks.blocking_send(Err(io::Error::new(error.kind(), error.to_string()))); }
                                    result
                                }).await;
                                match result {
                                    Ok(Ok(())) => {}
                                    Ok(Err(error)) => tracing::debug!(
                                        target: "aiperf_distributed_artifact",
                                        error = %error,
                                        route_class,
                                        outcome = "compressor_failed",
                                        "shipped source compressor stopped"
                                    ),
                                    Err(error) => tracing::error!(
                                        target: "aiperf_distributed_artifact",
                                        error = %error,
                                        route_class,
                                        outcome = "compressor_panicked",
                                        "shipped source compressor task panicked"
                                    ),
                                }
                            });
                        }
                        None => break,
                    },
                }
            }
            while let Some(result) = tasks.join_next().await {
                if let Err(error) = result {
                    tracing::error!(target: "aiperf_distributed_artifact", error = %error, route_class = "artifact", outcome = "blocking_task_panicked", "artifact blocking task panicked");
                }
            }
        });
        Self {
            sender: ArtifactBlockingTaskSender {
                requests: requests_tx,
            },
            shutdown,
            task: Some(task),
        }
    }

    fn signal_shutdown(&self) {
        self.shutdown.send_modify(|_| {});
    }

    async fn join(&mut self) -> Result<()> {
        self.signal_shutdown();
        let result = match self.task.as_mut() {
            Some(task) => Some(task.await),
            None => None,
        };
        self.task = None;
        if let Some(result) = result {
            result.context("joining artifact blocking task supervisor")?;
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Clone)]
struct TestTaskMonitor {
    state: Arc<parking_lot::Mutex<TestTaskMonitorState>>,
}

#[cfg(any(test, feature = "test-util"))]
struct TestTaskMonitorState {
    live_tasks: usize,
    upload_writers: usize,
    live_updates: watch::Sender<usize>,
    upload_writer_updates: watch::Sender<usize>,
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum TestTaskKind {
    TlsSupervisor,
    TlsHandshake,
    ApplicationSupervisor,
    Connection,
    BlockingSupervisor,
    UploadWriter,
    DatasetCompressor,
    Reaper,
}

#[cfg(any(test, feature = "test-util"))]
struct TestTaskGuard {
    monitor: TestTaskMonitor,
    kind: TestTaskKind,
}

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "test-util fixture: a failure here aborts the calling test"
)]
impl TestTaskMonitor {
    fn new() -> Self {
        Self {
            state: Arc::new(parking_lot::Mutex::new(TestTaskMonitorState {
                live_tasks: 0,
                upload_writers: 0,
                live_updates: watch::Sender::new(0),
                upload_writer_updates: watch::Sender::new(0),
            })),
        }
    }

    fn enter(&self, kind: TestTaskKind) -> TestTaskGuard {
        let mut state = self.state.lock();
        state.live_tasks += 1;
        state.live_updates.send_replace(state.live_tasks);
        if kind == TestTaskKind::UploadWriter {
            state.upload_writers += 1;
            state
                .upload_writer_updates
                .send_replace(state.upload_writers);
        }
        TestTaskGuard {
            monitor: self.clone(),
            kind,
        }
    }

    async fn wait_for_at_least(&self, expected: usize) {
        let mut updates = self.state.lock().live_updates.subscribe();
        loop {
            if *updates.borrow_and_update() >= expected {
                return;
            }
            updates.changed().await.unwrap();
        }
    }

    async fn wait_for_idle(&self) {
        let mut updates = self.state.lock().live_updates.subscribe();
        loop {
            if *updates.borrow_and_update() == 0 {
                return;
            }
            updates.changed().await.unwrap();
        }
    }

    async fn wait_for_upload_writer(&self) {
        let mut updates = self.state.lock().upload_writer_updates.subscribe();
        loop {
            if *updates.borrow_and_update() > 0 {
                return;
            }
            updates.changed().await.unwrap();
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture: a failure here aborts the calling test"
)]
impl Drop for TestTaskGuard {
    fn drop(&mut self) {
        let mut state = self.monitor.state.lock();
        state.live_tasks = state
            .live_tasks
            .checked_sub(1)
            .expect("test task monitor guard must be balanced");
        state.live_updates.send_replace(state.live_tasks);
        if self.kind == TestTaskKind::UploadWriter {
            state.upload_writers = state
                .upload_writers
                .checked_sub(1)
                .expect("test upload writer monitor guard must be balanced");
            state
                .upload_writer_updates
                .send_replace(state.upload_writers);
        }
    }
}

impl TlsListener {
    fn admit(
        listener: tokio::net::TcpListener,
        acceptor: TlsAcceptor,
        local_addr: SocketAddr,
        #[cfg(feature = "test-util")] task_monitor: TestTaskMonitor,
    ) -> (Self, oneshot::Sender<()>, JoinHandle<()>) {
        let (completed_tx, completed) = mpsc::channel(TLS_HANDSHAKE_MAX_CONCURRENT);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
        #[cfg(feature = "test-util")]
        let supervisor = task_monitor.enter(TestTaskKind::TlsSupervisor);
        let task = tokio::spawn(async move {
            #[cfg(feature = "test-util")]
            let _supervisor = supervisor;
            let permits = Arc::new(Semaphore::new(TLS_HANDSHAKE_MAX_CONCURRENT));
            let mut handshakes = JoinSet::new();
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    joined = handshakes.join_next(), if !handshakes.is_empty() => {
                        if let Some(Err(error)) = joined {
                            tracing::debug!(
                                target: "aiperf_distributed_artifact",
                                error = %error,
                                route_class = "tls",
                                outcome = "task_failed",
                                "artifact TLS handshake task failed"
                            );
                        }
                    }
                    accepted = listener.accept() => match accepted {
                        Ok((stream, address)) => {
                            let Ok(permit) = permits.clone().try_acquire_owned() else {
                                tracing::debug!(
                                    target: "aiperf_distributed_artifact",
                                    route_class = "tls",
                                    outcome = "admission_full",
                                    "artifact TLS connection rejected"
                                );
                                continue;
                            };
                            let acceptor = acceptor.clone();
                            let completed_tx = completed_tx.clone();
                            #[cfg(feature = "test-util")]
                            let task_monitor = task_monitor.clone();
                            #[cfg(feature = "test-util")]
                            let handshake = task_monitor.enter(TestTaskKind::TlsHandshake);
                            handshakes.spawn(async move {
                                #[cfg(feature = "test-util")]
                                let _handshake = handshake;
                                let _permit = permit;
                                match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await {
                                    Ok(Ok(stream)) => {
                                        if completed_tx.send((stream, address)).await.is_err() {
                                            tracing::debug!(
                                                target: "aiperf_distributed_artifact",
                                                route_class = "tls",
                                                outcome = "server_stopped",
                                                "artifact TLS handshake completed after server shutdown"
                                            );
                                        }
                                    }
                                    Ok(Err(_)) => tracing::debug!(
                                        target: "aiperf_distributed_artifact",
                                        route_class = "tls",
                                        outcome = "rejected",
                                        "artifact TLS connection rejected"
                                    ),
                                    Err(_) => tracing::debug!(
                                        target: "aiperf_distributed_artifact",
                                        route_class = "tls",
                                        outcome = "timeout",
                                        "artifact TLS handshake timed out"
                                    ),
                                }
                            });
                        }
                        Err(error) => tracing::debug!(
                            target: "aiperf_distributed_artifact",
                            error = %error,
                            route_class = "accept",
                            "artifact listener accept failed"
                        ),
                    },
                }
            }
            handshakes.abort_all();
            while handshakes.join_next().await.is_some() {}
        });
        (
            Self {
                completed,
                local_addr,
            },
            shutdown_tx,
            task,
        )
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = tokio_rustls::server::TlsStream<tokio::net::TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.completed.recv().await {
            Some(connection) => connection,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}

async fn serve_artifact_uploads(
    mut listener: TlsListener,
    app: Router,
    mut shutdown_rx: oneshot::Receiver<()>,
    mut force_rx: oneshot::Receiver<()>,
    #[cfg(feature = "test-util")] task_monitor: TestTaskMonitor,
    #[cfg(feature = "test-util")] supervisor: TestTaskGuard,
) {
    #[cfg(feature = "test-util")]
    let _supervisor = supervisor;
    let app = app.into_service::<hyper::body::Incoming>();
    let mut connections = JoinSet::new();
    let (connection_shutdown, _) = watch::channel(());
    let mut needs_force = false;
    loop {
        tokio::select! {
            _ = &mut shutdown_rx => {
                break;
            }
            _ = &mut force_rx => {
                needs_force = true;
                break;
            }
            joined = connections.join_next(), if !connections.is_empty() => {
                if let Some(Err(error)) = joined {
                    tracing::debug!(
                        target: "aiperf_distributed_artifact",
                        error = %error,
                        route_class = "http",
                        outcome = "task_failed",
                        "artifact HTTP connection task failed"
                    );
                }
            }
            (stream, address) = axum::serve::Listener::accept(&mut listener) => {
                let app = app.clone();
                let mut connection_shutdown = connection_shutdown.subscribe();
                #[cfg(feature = "test-util")]
                let task_monitor = task_monitor.clone();
                #[cfg(feature = "test-util")]
                let connection = task_monitor.enter(TestTaskKind::Connection);
                connections.spawn(async move {
                    #[cfg(feature = "test-util")]
                    let _connection = connection;
                    let io = TokioIo::new(stream);
                    let connection = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, TowerToHyperService::new(app))
                        .with_upgrades();
                    tokio::pin!(connection);
                    let result = tokio::select! {
                        result = &mut connection => result,
                        _ = connection_shutdown.changed() => {
                            connection.as_mut().graceful_shutdown();
                            connection.await
                        }
                    };
                    if let Err(error) = result {
                        tracing::debug!(
                            target: "aiperf_distributed_artifact",
                            error = %error,
                            %address,
                            route_class = "http",
                            outcome = "connection_closed",
                            "artifact HTTP connection closed"
                        );
                    }
                });
            }
        }
    }
    connection_shutdown.send_modify(|_| {});
    if needs_force {
        connections.abort_all();
    }
    while !connections.is_empty() {
        if needs_force {
            let _ = connections.join_next().await;
            continue;
        }
        tokio::select! {
            joined = connections.join_next() => {
                if let Some(Err(error)) = joined {
                    tracing::debug!(
                        target: "aiperf_distributed_artifact",
                        error = %error,
                        route_class = "http",
                        outcome = "task_failed",
                        "artifact HTTP connection task failed"
                    );
                }
            }
            _ = &mut force_rx => {
                needs_force = true;
                connections.abort_all();
            }
        }
    }
}

impl ArtifactUploadLifecycle {
    fn signal_shutdown(&mut self) {
        if let Some(tx) = self.application_shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.admission_shutdown_tx.take() {
            let _ = tx.send(());
        }
    }

    fn force_shutdown(&mut self) {
        if let Some(tx) = self.application_force_tx.take() {
            let _ = tx.send(());
        }
    }

    async fn join(&mut self) -> Result<()> {
        if self.application_error.is_none()
            && let Some(task) = self.application_task.as_mut()
        {
            let result = task.await;
            self.application_task = None;
            if let Err(error) = result {
                self.application_error = Some(error.to_string());
            }
        }
        if self.admission_error.is_none()
            && let Some(task) = self.admission_task.as_mut()
        {
            let result = task.await;
            self.admission_task = None;
            if let Err(error) = result {
                self.admission_error = Some(error.to_string());
            }
        }
        if let Some(blocking_tasks) = self.blocking_tasks.as_mut() {
            blocking_tasks.join().await?;
        }
        self.blocking_tasks = None;
        if let Some(error) = self.application_error.take() {
            bail!("joining artifact upload server: {error}");
        }
        if let Some(error) = self.admission_error.take() {
            bail!("joining artifact TLS admission: {error}");
        }
        Ok(())
    }

    async fn shutdown(mut self) -> Result<()> {
        let started = std::time::Instant::now();
        tracing::debug!(
            pid = std::process::id(),
            stage = "shutdown begin",
            "artifact teardown checkpoint"
        );
        self.signal_shutdown();
        if let Ok(result) = tokio::time::timeout(SERVER_SHUTDOWN_TIMEOUT, self.join()).await {
            tracing::debug!(
                pid = std::process::id(),
                elapsed_ms = started.elapsed().as_millis(),
                stage = "graceful shutdown complete",
                "artifact teardown checkpoint"
            );
            return result;
        }
        self.force_shutdown();
        let result = tokio::time::timeout(SERVER_FORCE_SHUTDOWN_TIMEOUT, self.join())
            .await
            .map_err(|_| anyhow::anyhow!("timed out reaping forced artifact upload tasks"))?;
        tracing::debug!(
            pid = std::process::id(),
            elapsed_ms = started.elapsed().as_millis(),
            stage = "forced shutdown complete",
            "artifact teardown checkpoint"
        );
        result
    }
}

impl Drop for ArtifactUploadLifecycle {
    fn drop(&mut self) {
        if self.application_task.is_none()
            && self.admission_task.is_none()
            && self.blocking_tasks.is_none()
        {
            return;
        }
        self.signal_shutdown();
        self.force_shutdown();
        if !self.can_spawn_reaper {
            tracing::error!(
                target: "aiperf_distributed_artifact",
                route_class = "artifact",
                outcome = "origin_runtime_closed",
                has_blocking_tasks = self.blocking_tasks.is_some(),
                "artifact lifecycle could not be reaped because its origin runtime stopped"
            );
            return;
        }
        #[cfg(feature = "test-util")]
        let reaper = self.task_monitor.enter(TestTaskKind::Reaper);
        let lifecycle = Self {
            runtime: self.runtime.clone(),
            can_spawn_reaper: false,
            application_shutdown_tx: self.application_shutdown_tx.take(),
            application_force_tx: self.application_force_tx.take(),
            admission_shutdown_tx: self.admission_shutdown_tx.take(),
            application_task: self.application_task.take(),
            admission_task: self.admission_task.take(),
            application_error: self.application_error.take(),
            admission_error: self.admission_error.take(),
            blocking_tasks: self.blocking_tasks.take(),
            #[cfg(feature = "test-util")]
            task_monitor: self.task_monitor.clone(),
        };
        lifecycle.runtime.clone().spawn(async move {
            #[cfg(feature = "test-util")]
            let _reaper = reaper;
            if let Err(error) = lifecycle.shutdown().await {
                tracing::error!(target: "aiperf_distributed_artifact", error = %error, route_class = "artifact", outcome = "reaper_failed", "artifact upload lifecycle reaper failed");
            }
        });
    }
}

/// The wire manifest a cross-host worker group fetches (`GET /dataset-manifest`) to learn
/// the exact file set that makes up a directory or segmented-prefix graph trace,
/// before streaming each one over the same HTTP+zstd plane a single file uses.
///
/// The controller derives this from the graph loader's OWN enumeration
/// (`aiperf_workloads::graph::recorded_trace::enumerate_recorded_trace_files`), so the shipped set
/// is byte-for-byte the set a 1-worker-group run reads. The worker group reconstructs the files
/// under a worker-group-local directory preserving their relative names, then
/// rewrites `datasets/0.path` per [`kind`](Self::kind):
/// - `"file"` / `"prefix"`: `path` = `<dest>/<base_name>` (a single file, or the
///   re-globbable segmented-prefix stem);
/// - `"dir"`: `path` = `<dest>` (the reconstructed directory the loader scans).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DatasetManifest {
    /// Layout kind: `"file"`, `"dir"`, or `"prefix"`.
    pub kind: String,
    /// The original trace path's file name — the stem the worker group rewrites
    /// `datasets/0.path` around for the `file`/`prefix` kinds.
    pub base_name: String,
    /// The relative file names to fetch, in loader order. Graph shards remain
    /// flat; rooted replay packs may contain validated nested paths, served by
    /// `GET /dataset/{name}` and re-fetched by the worker group in this order.
    pub files: Vec<String>,
}

/// A controller-owned source served to a cross-host worker group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DatasetSource {
    /// A regular dataset source that remains on the controller filesystem.
    Path(PathBuf),
}

/// The tokenizer bundles a cross-host controller serves to its worker groups.
///
/// Keyed by authored tokenizer name; each value is the ordered list of
/// tokenizer artifact file names the controller's resolved snapshot directory
/// holds (the same `is_downloadable_tokenizer_file` set a Hub download lands).
/// A worker group fetches this manifest from `GET /tokenizer-manifest`, then
/// each named file from `GET /tokenizer-file`, and reconstructs the directory
/// locally — so a worker host with no Hugging Face egress still tokenizes with
/// the exact bytes the controller resolved.
///
/// This is the cross-host analogue of the same-host `AIPERF_RESOLVED_TOKENIZERS`
/// directory map: paths are meaningless on another host, so the files travel.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerBundleManifest {
    /// Authored tokenizer name to its artifact file names, in stable order.
    pub bundles: BTreeMap<String, Vec<String>>,
}

/// One controller-registered tokenizer bundle: artifact file name to the
/// controller-local absolute path the server streams it from.
pub type TokenizerBundleFiles = BTreeMap<String, PathBuf>;

/// The exact file set the controller serves for one resolved tokenizer
/// directory, keyed by flat artifact file name.
///
/// The set is the documented tokenizer artifact predicate
/// ([`aiperf_core::tokenizers::is_downloadable_tokenizer_file`]) plus required
/// `config.json` and best-effort `generation_config.json` sidecars, so a worker
/// group that lands this bundle holds the same files a local Hub download would
/// have produced. An advertised or present model config cannot be dropped.
///
/// A hub-cache snapshot does **not** hold regular files: `hf-hub` writes
/// `snapshots/<commit>/<file>` as a symlink into the sibling `blobs/`
/// directory (`symlink_or_rename`, unix), and the offline resolver returns that
/// same snapshot path. A regular-file-only rule would therefore register
/// nothing for the default `main` revision. A symlink's canonical target must
/// stay inside the model cache — either this model's own `blobs/` or, for the
/// cache's deduplicated layout, the shared store beside it — which is the
/// never-serve-outside property the no-follow rule exists for, expressed
/// against the layouts the cache actually uses.
/// A pinned-revision resolution writes real files into a commit-keyed
/// directory, which the regular-file branch serves directly.
///
/// An empty set is an error: a resolved directory with no shippable artifact
/// cannot tokenize a worker group. The caller degrades that to a labelled
/// skip rather than failing the run. Each selected file is capped at 64 MiB,
/// the same allowlist-slip guard Python's bundle route applies.
pub(crate) fn tokenizer_bundle_files(directory: &Path) -> Result<TokenizerBundleFiles> {
    const TOKENIZER_SIDECARS: [&str; 2] = ["config.json", "generation_config.json"];
    let entries = std::fs::read_dir(directory).with_context(|| {
        format!(
            "reading the controller-resolved tokenizer directory {}",
            directory.display()
        )
    })?;
    let blob_roots = tokenizer_blob_roots(directory);
    let mut files = TokenizerBundleFiles::new();
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "reading an entry of the controller-resolved tokenizer directory {}",
                directory.display()
            )
        })?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !aiperf_core::tokenizers::is_downloadable_tokenizer_file(name)
            && !TOKENIZER_SIDECARS.contains(&name)
        {
            continue;
        }
        // `DirEntry::file_type` does not follow symlinks, so the hub cache's
        // `snapshots/<commit>/<file>` links are resolved explicitly here.
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) if name == "config.json" => {
                return Err(error).with_context(|| {
                    format!(
                        "reading required tokenizer model config {} for worker shipping",
                        entry.path().display()
                    )
                });
            }
            Err(_) => continue,
        };
        let source = if file_type.is_file() {
            entry.path()
        } else if file_type.is_symlink() {
            match servable_blob_target(&entry.path(), &blob_roots) {
                Some(target) => target,
                None => {
                    if name == "config.json" {
                        bail!(
                            "required tokenizer model config {} has no safe servable blob target",
                            entry.path().display()
                        );
                    }
                    tracing::warn!(
                        tokenizer_directory = %directory.display(),
                        file = %name,
                        "skipping a tokenizer artifact symlink whose target is unavailable, is not \
                         a regular file, or resolves outside the allowed blob stores; worker \
                         preparation may fail if this artifact is required"
                    );
                    continue;
                }
            }
        } else {
            if name == "config.json" {
                bail!(
                    "required tokenizer model config {} is not a regular file or safe cache symlink",
                    entry.path().display()
                );
            }
            continue;
        };
        // Store the canonical path for every entry, so serving can re-check
        // that the registered source still resolves to itself: a replacement
        // between enumeration and serving that points elsewhere is refused
        // rather than streamed.
        let source = std::fs::canonicalize(&source)
            .with_context(|| format!("canonicalizing tokenizer artifact {}", source.display()))?;
        let size = std::fs::metadata(&source)
            .with_context(|| format!("measuring tokenizer artifact {}", source.display()))?
            .len();
        ensure!(
            size <= MAX_TOKENIZER_ARTIFACT_BYTES,
            "tokenizer artifact {name:?} in {} is {size} bytes, above the \
             {MAX_TOKENIZER_ARTIFACT_BYTES}-byte bundle ceiling",
            directory.display()
        );
        files.insert(name.to_owned(), source);
    }
    ensure!(
        !files.is_empty(),
        "the controller-resolved tokenizer directory {} holds no shippable tokenizer artifact",
        directory.display()
    );
    Ok(files)
}

/// The blob directories a hub-cache snapshot symlink may resolve into.
///
/// `hf-hub` writes `snapshots/<commit>/<file>` as a symlink into the model's
/// `blobs/` directory. The cache stores those blobs in one of two layouts:
///
/// * **flat** — `blobs/<etag>` is the artifact itself, so the snapshot link's
///   canonical target stays inside this model's own `blobs/`;
/// * **deduplicated** — `blobs/<etag>` is *itself* a symlink into the hub
///   cache's shared `blobs/<xx>/<sha256>` store, which sits beside the
///   `models--<org>--<name>` directory rather than inside it. The snapshot
///   link's canonical target therefore lands one level above the model.
///
/// Both layouts keep the file inside the model cache, which is the boundary the
/// no-follow rule exists to protect, so both roots are accepted. The target must
/// still be a regular file underneath one of them; anything that resolves
/// outside the cache is refused exactly as before.
///
/// Both sides are canonicalized so a symlinked cache root (`/tmp` on macOS)
/// cannot cause a false containment rejection. The shared store is located
/// beside the *canonical* model directory rather than the lexical one: a cache
/// root reached through an overlay or symlink chain may materialize only the
/// `models--*` entries, leaving the lexical hub without a `blobs/` entry even
/// though the snapshot links' canonical targets live inside the real one — and
/// containment is checked in the canonical namespace. The `models--*` gate is
/// applied to the lexical and the canonical model directory alike, so a
/// `models--*` symlink onto a differently named directory cannot inherit a
/// shared store the target's own layout never declared.
fn tokenizer_blob_roots(snapshot: &Path) -> Vec<PathBuf> {
    let Some(model) = snapshot.parent().and_then(Path::parent) else {
        return Vec::new();
    };
    let mut roots = Vec::new();
    if let Some(blobs) = canonical_directory(model.join("blobs")) {
        roots.push(blobs);
    }
    // Only a real hub cache layout has the shared store beside the model
    // directory; a resolved directory that is not a `models--*` entry has none,
    // so the flat rule alone applies to it.
    // The `models--*` gate holds in both namespaces: the lexical check keeps the
    // documented non-hub early-out, and the canonical check closes the rename
    // gap — a `models--*` symlink onto a differently named directory must not
    // inherit a shared store the target's own layout never declared.
    let names_a_hub_model = |path: &Path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("models--"))
    };
    if names_a_hub_model(model)
        && let Some(canonical_model) = canonical_directory(model.to_path_buf())
        && names_a_hub_model(&canonical_model)
        && let Some(blobs) = canonical_model
            .parent()
            .and_then(|hub| canonical_directory(hub.join("blobs")))
    {
        roots.push(blobs);
    }
    roots
}

/// A candidate blob root, canonicalized and accepted only when it is a real
/// directory. Failures are "no such root" rather than errors: a directory that
/// is not a hub-cache layout simply contributes no root.
fn canonical_directory(path: PathBuf) -> Option<PathBuf> {
    std::fs::canonicalize(path)
        .ok()
        .filter(|path| path.is_dir())
}

/// The canonical target of one snapshot symlink, when it is a regular file
/// inside one of the cache's blob roots.
fn servable_blob_target(link: &Path, blob_roots: &[PathBuf]) -> Option<PathBuf> {
    let target = std::fs::canonicalize(link).ok()?;
    (target.is_file() && blob_roots.iter().any(|root| target.starts_with(root))).then_some(target)
}

/// A bounded streaming compressor over one artifact file: each
/// [`next_chunk`](Self::next_chunk) yields at most [`CHUNK_SIZE`] bytes of the
/// zstd frame, reading the source incrementally so the whole file is never
/// resident.
pub struct FileCompressor {
    encoder: zstd::stream::read::Encoder<'static, io::BufReader<std::fs::File>>,
}

impl FileCompressor {
    /// Open `path` using the shared level-3 streaming zstd encoder.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let encoder = aiperf_workloads::precache::zstd_encoder(file)?;
        Ok(Self { encoder })
    }

    /// The next compressed chunk (at most [`CHUNK_SIZE`] bytes), or `None` at the
    /// end of the frame. A short read mid-stream is normal — callers loop until
    /// `None`.
    ///
    /// Reads straight into the owned buffer that is returned: every caller
    /// consumes the `Vec` by move (`Bytes::from` on the HTTP ship path,
    /// `blocking_send` on the velo path), so a reusable scratch buffer would only
    /// add a redundant up-to-[`CHUNK_SIZE`] memcpy per chunk over a potentially
    /// multi-GB records artifact.
    pub fn next_chunk(&mut self) -> io::Result<Option<Vec<u8>>> {
        let mut chunk = vec![0_u8; CHUNK_SIZE];
        let n = self.encoder.read(&mut chunk)?;
        if n == 0 {
            return Ok(None);
        }
        chunk.truncate(n);
        Ok(Some(chunk))
    }
}

/// The `.part` staging path for a final artifact path: the final path with a
/// `.part` suffix APPENDED (not a replaced extension, so `x.jsonl` → `x.jsonl.part`
/// keeps its real extension). The receiver decompresses into this, then atomically
/// renames it onto the final path.
fn part_path_for(final_path: &Path) -> PathBuf {
    let mut raw = final_path.as_os_str().to_owned();
    raw.push(".part");
    PathBuf::from(raw)
}

/// A bounded streaming decompressor writing to a `.part` file, atomically renamed
/// onto the final path by `finish`. A failed transfer leaves a
/// `.part` file, never a truncated final artifact.
pub struct DecompressToFile {
    decoder: zstd::stream::raw::Decoder<'static>,
    writer: io::BufWriter<std::fs::File>,
    output: Vec<u8>,
    finished_frame: bool,
    part_path: PathBuf,
    final_path: PathBuf,
    /// Decoded-output ceiling for this transfer, when the caller sets one.
    max_bytes: Option<u64>,
    /// Decoded bytes written so far.
    written: u64,
}

/// Create the `.part` staging file for `final_path` (and any missing parent
/// dirs), returning the open file and its `.part` path. Shared by every
/// `.part`-file sink so the crash-safe staging convention lives in one place.
pub(crate) fn create_part_file(final_path: &Path) -> io::Result<(std::fs::File, PathBuf)> {
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part_path = part_path_for(final_path);
    let file = std::fs::File::create(&part_path)?;
    Ok((file, part_path))
}

/// fsync the finished `.part` file and atomically rename it onto the final path,
/// so a crashed transfer leaves a `.part`, never a truncated final artifact.
pub(crate) fn commit_part_file(
    file: std::fs::File,
    part_path: &Path,
    final_path: &Path,
) -> io::Result<()> {
    file.sync_all()?;
    std::fs::rename(part_path, final_path)?;
    Ok(())
}

impl DecompressToFile {
    /// Create the `.part` staging file and a raw zstd decoder. The raw decoder
    /// exposes whether it consumed a complete frame, which the writer adapter
    /// deliberately hides when it is merely flushed.
    pub fn create(final_path: &Path) -> io::Result<Self> {
        let (file, part_path) = create_part_file(final_path)?;
        Ok(Self {
            decoder: zstd::stream::raw::Decoder::new()?,
            writer: io::BufWriter::new(file),
            output: vec![0; CHUNK_SIZE],
            finished_frame: false,
            part_path,
            final_path: final_path.to_path_buf(),
            max_bytes: None,
            written: 0,
        })
    }

    /// Refuse a decoded output larger than `max_bytes`.
    ///
    /// The ceiling is enforced on the bytes actually decoded, not on a size
    /// sampled before the transfer: a source that grows between registration
    /// and serving is still bounded.
    fn set_max_bytes(&mut self, max_bytes: Option<u64>) {
        self.max_bytes = max_bytes;
    }

    /// Account for `written` decoded bytes, failing once the ceiling is passed.
    fn account(&mut self, written: usize) -> io::Result<()> {
        self.written = self.written.saturating_add(written as u64);
        match self.max_bytes {
            Some(max) if self.written > max => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("decoded transfer exceeded its {max}-byte ceiling"),
            )),
            _ => Ok(()),
        }
    }

    /// Feed one compressed chunk; its decompressed bytes stream straight to the
    /// `.part` file (nothing buffered whole).
    pub fn write_chunk(&mut self, compressed: &[u8]) -> io::Result<()> {
        use zstd::stream::raw::{InBuffer, Operation, OutBuffer};

        let mut input = InBuffer::around(compressed);
        while input.pos() < compressed.len() {
            if self.finished_frame {
                self.decoder.reinit()?;
                self.finished_frame = false;
            }

            let input_before = input.pos();
            let mut output = OutBuffer::around(&mut self.output);
            let hint = self.decoder.run(&mut input, &mut output)?;
            let written = output.pos();
            self.account(written)?;
            self.writer.write_all(&self.output[..written])?;
            self.finished_frame = hint == 0;

            if written == 0 && input.pos() == input_before {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "zstd decoder made no progress",
                ));
            }
        }

        Ok(())
    }

    /// Validate the terminal zstd frame, then fsync and atomically commit the
    /// `.part` file. A truncated stream therefore remains only at `.part`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn finish(self) -> io::Result<()> {
        self.finish_with(commit_part_file)
    }

    pub(crate) fn finish_with(
        mut self,
        commit: impl FnOnce(std::fs::File, &Path, &Path) -> io::Result<()>,
    ) -> io::Result<()> {
        use zstd::stream::raw::{Operation, OutBuffer};

        loop {
            let mut output = OutBuffer::around(&mut self.output);
            let hint = self.decoder.finish(&mut output, self.finished_frame)?;
            let written = output.pos();
            self.account(written)?;
            self.writer.write_all(&self.output[..written])?;
            if hint == 0 {
                break;
            }
        }
        self.writer.flush()?;
        let file = self
            .writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        commit(file, &self.part_path, &self.final_path)
    }
}

/// A plain (non-zstd) streaming sink to a `.part` file, for a client that did not
/// set `Content-Encoding: zstd`. Symmetric to [`DecompressToFile`] so the upload
/// handler picks one by the header without buffering either way.
struct PlainToFile {
    writer: io::BufWriter<std::fs::File>,
    part_path: PathBuf,
    final_path: PathBuf,
    /// Decoded-output ceiling for this transfer, when the caller sets one.
    max_bytes: Option<u64>,
    /// Bytes written so far.
    written: u64,
}

impl PlainToFile {
    fn create(final_path: &Path) -> io::Result<Self> {
        let (file, part_path) = create_part_file(final_path)?;
        Ok(Self {
            writer: io::BufWriter::new(file),
            part_path,
            final_path: final_path.to_path_buf(),
            max_bytes: None,
            written: 0,
        })
    }

    fn set_max_bytes(&mut self, max_bytes: Option<u64>) {
        self.max_bytes = max_bytes;
    }

    fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.written = self.written.saturating_add(bytes.len() as u64);
        if let Some(max) = self.max_bytes
            && self.written > max
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("transfer exceeded its {max}-byte ceiling"),
            ));
        }
        self.writer.write_all(bytes)
    }

    fn finish(mut self, custody: Option<&ArtifactWrite>) -> io::Result<()> {
        self.writer.flush()?;
        let file = self
            .writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        guarded_artifact_commit(custody, || {
            commit_part_file(file, &self.part_path, &self.final_path)
        })
    }
}

/// One frame of an in-flight upload: a body chunk, or the sender's explicit
/// end-of-body marker (a dropped channel instead means a cancelled transfer).
enum UploadChunk {
    Data(Bytes),
    Complete,
}

/// Drain `rx` (compressed-or-plain chunks the async handler forwards from the
/// request body) into `dest`, streaming-decompressing when `zstd` is set, then
/// atomic-rename. Runs on a blocking task so the file/zstd work never stalls the
/// async runtime. Bounded memory: one [`CHUNK_SIZE`] chunk at a time.
fn decode_channel_to_file(
    rx: mpsc::Receiver<UploadChunk>,
    dest: &Path,
    zstd: bool,
    max_bytes: Option<u64>,
) -> io::Result<()> {
    decode_channel_to_file_with_custody(rx, dest, zstd, max_bytes, None)
}

fn guarded_artifact_commit(
    custody: Option<&ArtifactWrite>,
    commit: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    match custody {
        Some(custody) => custody.commit(commit),
        None => commit(),
    }
}

fn decode_channel_to_file_with_custody(
    mut rx: mpsc::Receiver<UploadChunk>,
    dest: &Path,
    zstd: bool,
    max_bytes: Option<u64>,
    custody: Option<&ArtifactWrite>,
) -> io::Result<()> {
    if zstd {
        let mut sink = DecompressToFile::create(dest)?;
        sink.set_max_bytes(max_bytes);
        while let Some(chunk) = rx.blocking_recv() {
            if let Some(custody) = custody {
                custody.current()?;
            }
            match chunk {
                UploadChunk::Data(chunk) => sink.write_chunk(&chunk)?,
                UploadChunk::Complete => {
                    return sink.finish_with(|file, part, dest| {
                        guarded_artifact_commit(custody, || commit_part_file(file, part, dest))
                    });
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "artifact upload cancelled",
        ))
    } else {
        let mut sink = PlainToFile::create(dest)?;
        sink.set_max_bytes(max_bytes);
        while let Some(chunk) = rx.blocking_recv() {
            if let Some(custody) = custody {
                custody.current()?;
            }
            match chunk {
                UploadChunk::Data(chunk) => sink.write_chunk(&chunk)?,
                UploadChunk::Complete => return sink.finish(custody),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "artifact upload cancelled",
        ))
    }
}

/// Validate a client-supplied relative artifact path against a worker-group-scoped
/// allowlist, rejecting anything that is not exactly one of the run's known
/// artifact relative paths. Fails closed on:
/// - an absolute path (`/etc/passwd`),
/// - any non-`Normal` component (`..`, `.`, a Windows prefix, a root),
/// - a path not present in `allowed` verbatim.
///
/// The allowlist is the exact set of relative artifact paths the controller
/// derived from `cfg.artifacts` ([`shippable_relatives`]: records/raw/CSV/parquet/
/// outputs, `inputs.json`, and the graph replay artifacts),
/// so a worker group can only ever land bytes at a known per-record artifact location
/// inside its own `worker-group-{id}` dir — never traverse out of it.
pub(crate) fn validate_artifact_relpath(rel: &str, allowed: &HashSet<String>) -> Result<PathBuf> {
    ensure!(!rel.is_empty(), "empty artifact relative path");
    let path = Path::new(rel);
    ensure!(
        !path.is_absolute(),
        "artifact path {rel:?} must be relative"
    );
    for component in path.components() {
        ensure!(
            matches!(component, Component::Normal(_)),
            "artifact path {rel:?} has a non-normal component (traversal rejected)"
        );
    }
    ensure!(
        allowed.contains(rel),
        "artifact path {rel:?} is not an allowed per-record artifact for this run"
    );
    Ok(path.to_path_buf())
}

/// Shared state for the controller's artifact upload server: where worker group files land
/// (`temp_root/worker-group-{id}/{rel}`), the per-run allowlist of relative artifact paths,
/// and the set of worker groups that have signaled upload completion.
struct UploadState {
    allowed: HashSet<String>,
    blocking_tasks: ArtifactBlockingTaskSender,
    #[cfg(feature = "test-util")]
    task_monitor: TestTaskMonitor,
    /// The non-synthetic dataset SOURCE files the controller may serve to worker groups
    /// over `GET /dataset/{name}`, keyed by the file name a worker group
    /// requests. A cross-host worker group cannot read the controller-local dataset path,
    /// so the controller streams the source over the same HTTP + zstd plane the
    /// per-record artifact uploads use; the worker group then recompiles it locally. Empty
    /// for a synthetic run (each worker group regenerates the dataset from the shared seed)
    /// and for a same-host run (worker groups read the controller-local path directly).
    datasets: HashMap<String, DatasetSource>,
    /// The multi-file dataset manifest served at `GET /dataset-manifest`.
    /// `None` for a synthetic / same-host /
    /// no-dataset run (the route then `404`s); `Some` even for a single file, so a
    /// worker group always learns the layout kind and file set from one place.
    manifest: Option<DatasetManifest>,
    /// The tokenizer bundles the controller may serve to worker groups over
    /// `GET /tokenizer-file`, keyed by authored tokenizer name. A cross-host
    /// worker group cannot reach the Hub on an air-gapped or gated network, so
    /// the controller streams the files it already resolved; empty for a
    /// same-host run (the `AIPERF_RESOLVED_TOKENIZERS` env var carries the
    /// directories) and for a run with no Hub tokenizer.
    tokenizers: HashMap<String, TokenizerBundleFiles>,
    /// The set of worker groups that have signaled `/done`, published through a
    /// [`watch`] channel. `watch` is version-tracked, so a `send` that lands
    /// between the barrier's set-size check and its `changed().await` bumps the
    /// version and wakes the waiter anyway — unlike a bare [`tokio::sync::Notify`]
    /// (whose `notify_waiters()` stores no permit), which could drop that wakeup
    /// and hang the barrier until the upload timeout. See
    /// [`ArtifactUploadServer::wait_for_worker_groups`].
    done: watch::Sender<HashSet<u32>>,
}

/// The controller-side HTTP server worker groups POST their zstd-compressed artifact files
/// to. Bind, per-worker-group dir landing, streaming decode, and a worker-group-completion barrier
/// (`/worker_group/{id}/done`) the controller awaits before concatenation.
pub struct ArtifactUploadServer {
    local_addr: SocketAddr,
    state: Arc<UploadState>,
    registrar: ArtifactChannelRegistrar,
    lifecycle: Option<ArtifactUploadLifecycle>,
    #[cfg(feature = "test-util")]
    task_monitor: TestTaskMonitor,
}

impl ArtifactUploadServer {
    /// Bind the upload server on `bind` and start serving. `temp_root` is the
    /// controller's distributed scratch root (files land at `temp_root/worker-group-{id}/…`);
    /// `allowed` is the exact set of relative artifact paths the run may ship.
    /// Bind `0.0.0.0:PORT` (k8s) or `127.0.0.1:0` (in-process test).
    pub async fn start(
        identity: ArtifactTlsIdentity,
        bind: SocketAddr,
        temp_root: PathBuf,
        allowed: HashSet<String>,
        worker_group_count: u32,
    ) -> Result<Self> {
        Self::start_with_datasets(
            identity,
            bind,
            temp_root,
            allowed,
            HashMap::new(),
            worker_group_count,
        )
        .await
    }

    /// Like [`start`](Self::start), plus a map of dataset SOURCE files the server
    /// may stream to worker groups over `GET /dataset/{name}` (cross-host
    /// non-synthetic datasets). `datasets` maps the requested file name to the
    /// controller-local absolute source path; a name absent from the map is served
    /// `404`, so a worker group can only ever fetch a source file the run explicitly
    /// registered. An empty map disables dataset serving (the same route still
    /// exists but always returns `404`).
    pub async fn start_with_datasets(
        identity: ArtifactTlsIdentity,
        bind: SocketAddr,
        temp_root: PathBuf,
        allowed: HashSet<String>,
        datasets: HashMap<String, DatasetSource>,
        worker_group_count: u32,
    ) -> Result<Self> {
        Self::start_with_dataset_plan(
            identity,
            bind,
            temp_root,
            allowed,
            datasets,
            None,
            HashMap::new(),
            worker_group_count,
        )
        .await
    }
    /// Like [`start_with_datasets`](Self::start_with_datasets), plus the multi-file
    /// [`DatasetManifest`] served at `GET /dataset-manifest`. A directory or
    /// segmented-prefix graph trace registers every shard in `datasets` (keyed by
    /// its flat relative name) AND a `manifest` describing the layout kind and file
    /// set, so a worker group can fetch the manifest, then each shard, and reconstruct the
    /// tree. `None` makes the manifest route return `404`.
    ///
    /// `tokenizers` registers the resolved tokenizer bundles served at
    /// `GET /tokenizer-manifest` and `GET /tokenizer-file`; an empty map makes
    /// both routes `404`, which is what a same-host or tokenizer-free run
    /// registers. This is the constructor the controller's plain-bind topology
    /// uses, so the plan must be threaded here too — not only through
    /// [`start_with_dataset_plan_on_listener`](Self::start_with_dataset_plan_on_listener).
    // One parameter per independent serve input (TLS identity, bind, landing
    // root, upload allowlist, dataset sources, dataset manifest, tokenizer
    // bundles, worker-group count); grouping them into a struct would only move
    // the same list to the call site.
    #[allow(clippy::too_many_arguments)]
    pub async fn start_with_dataset_plan(
        identity: ArtifactTlsIdentity,
        bind: SocketAddr,
        temp_root: PathBuf,
        allowed: HashSet<String>,
        datasets: HashMap<String, DatasetSource>,
        manifest: Option<DatasetManifest>,
        tokenizers: HashMap<String, TokenizerBundleFiles>,
        worker_group_count: u32,
    ) -> Result<Self> {
        let listener = bind_artifact_listener(bind).await?;
        Self::start_with_dataset_plan_on_listener(
            identity,
            listener,
            temp_root,
            allowed,
            datasets,
            manifest,
            tokenizers,
            worker_group_count,
        )
        .await
    }

    /// Start from a caller-reserved listener, preserving its public address.
    ///
    /// `tokenizers` registers the resolved tokenizer bundles served at
    /// `GET /tokenizer-manifest` and `GET /tokenizer-file`; an empty map makes
    /// both routes `404`, which is what a same-host or tokenizer-free run
    /// registers.
    // Same independent serve inputs as `start_with_dataset_plan`, plus the
    // caller-reserved listener.
    #[allow(clippy::too_many_arguments)]
    pub async fn start_with_dataset_plan_on_listener(
        identity: ArtifactTlsIdentity,
        listener: std::net::TcpListener,
        temp_root: PathBuf,
        allowed: HashSet<String>,
        datasets: HashMap<String, DatasetSource>,
        manifest: Option<DatasetManifest>,
        tokenizers: HashMap<String, TokenizerBundleFiles>,
        worker_group_count: u32,
    ) -> Result<Self> {
        listener
            .set_nonblocking(true)
            .context("setting artifact upload listener nonblocking")?;
        let listener = tokio::net::TcpListener::from_std(listener)
            .context("adopting artifact upload listener")?;
        #[cfg(feature = "test-util")]
        let task_monitor = TestTaskMonitor::new();
        let certificate_der = identity.certificate_der().to_vec();
        let server_config = identity.server_config();
        let local_addr = listener
            .local_addr()
            .context("reading artifact upload server address")?;
        let done = watch::Sender::new(HashSet::new());
        let registrar = ArtifactChannelRegistrar {
            custody: Arc::new(ArtifactCustody::new(temp_root)),
            done: done.clone(),
            authorization_state: Arc::new(parking_lot::RwLock::new(ArtifactAuthorizationState {
                committed_digests: HashSet::new(),
                slots: vec![ArtifactAuthorizationSlot::Vacant; worker_group_count as usize]
                    .into_boxed_slice(),
            })),
            server_config: ArtifactChannelServerConfig::new(certificate_der, local_addr.port())
                .with_record_receiver(!allowed.is_empty()),
        };
        // All fallible setup is complete before the supervisor exists, so a
        // failed bind/configuration cannot detach its blocking children.
        let blocking_tasks = ArtifactBlockingTasks::start(
            #[cfg(feature = "test-util")]
            task_monitor.clone(),
        );
        let state = Arc::new(UploadState {
            allowed,
            blocking_tasks: blocking_tasks.sender.clone(),
            #[cfg(feature = "test-util")]
            task_monitor: task_monitor.clone(),
            datasets,
            manifest,
            tokenizers,
            done,
        });
        let app = Router::new()
            .route(
                "/worker-group/{worker_group_id}/artifact/{*file}",
                post(upload_artifact),
            )
            .route(
                "/worker-group/{worker_group_id}/done",
                post(worker_group_done),
            )
            .route("/dataset/{*name}", get(serve_dataset))
            .route("/dataset-manifest", get(serve_dataset_manifest))
            .route("/tokenizer-manifest", get(serve_tokenizer_manifest))
            .route("/tokenizer-file", get(serve_tokenizer_file))
            // The body is streamed frame by frame (bounded); lift the default 2 MB
            // request-body cap so a large records.jsonl upload is not truncated.
            .layer(DefaultBodyLimit::disable())
            .layer(axum::middleware::from_fn_with_state(
                registrar.authorization_state.clone(),
                authenticate_artifact_request,
            ))
            .with_state(state.clone());
        let runtime = tokio::runtime::Handle::current();
        let (application_shutdown_tx, application_shutdown_rx) = oneshot::channel();
        let (application_force_tx, application_force_rx) = oneshot::channel();
        #[cfg(feature = "test-util")]
        let application_supervisor = task_monitor.enter(TestTaskKind::ApplicationSupervisor);
        let (tls_listener, admission_shutdown_tx, admission_task) = TlsListener::admit(
            listener,
            TlsAcceptor::from(server_config),
            local_addr,
            #[cfg(feature = "test-util")]
            task_monitor.clone(),
        );
        let application_task = tokio::spawn(serve_artifact_uploads(
            tls_listener,
            app,
            application_shutdown_rx,
            application_force_rx,
            #[cfg(feature = "test-util")]
            task_monitor.clone(),
            #[cfg(feature = "test-util")]
            application_supervisor,
        ));
        Ok(Self {
            local_addr,
            state,
            registrar,
            lifecycle: Some(ArtifactUploadLifecycle {
                runtime,
                can_spawn_reaper: true,
                application_shutdown_tx: Some(application_shutdown_tx),
                application_force_tx: Some(application_force_tx),
                admission_shutdown_tx: Some(admission_shutdown_tx),
                application_task: Some(application_task),
                admission_task: Some(admission_task),
                application_error: None,
                admission_error: None,
                blocking_tasks: Some(blocking_tasks),
                #[cfg(feature = "test-util")]
                task_monitor: task_monitor.clone(),
            }),
            #[cfg(feature = "test-util")]
            task_monitor,
        })
    }

    /// The bound address (host + OS-assigned port when bound to `:0`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// A cheap clone that binds one registered bearer digest to each expected worker group.
    pub(crate) fn registrar(&self) -> ArtifactChannelRegistrar {
        self.registrar.clone()
    }

    /// Wait until every explicitly expected worker identity has signaled `/done`.
    /// An evicted or unrelated uploader cannot satisfy another worker's barrier.
    pub async fn wait_for_worker_groups(
        &self,
        expected_worker_groups: impl IntoIterator<Item = u32>,
        timeout: std::time::Duration,
    ) -> Result<()> {
        let expected = expected_worker_groups
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        // A `watch` receiver is version-tracked: `borrow_and_update` marks the
        // currently-seen version, and `changed()` returns immediately if a worker group's
        // `/done` bumped the version since — even one that landed between the
        // set-size check and the `.await`. That closes the lost-wakeup race a bare
        // `Notify::notify_waiters()` (no stored permit) would open, where the final
        // worker group's notification fired before the barrier registered a waiter and the
        // run then hung until the timeout despite every upload succeeding.
        let mut rx = self.state.done.subscribe();
        let wait = async {
            loop {
                if expected.is_subset(&rx.borrow_and_update()) {
                    return;
                }
                if rx.changed().await.is_err() {
                    // All senders dropped (server shutting down): no further worker group can
                    // signal, so stop waiting and let the caller's completeness check
                    // (concat over the landed dirs) decide.
                    return;
                }
            }
        };
        tokio::time::timeout(timeout, wait).await.map_err(|_| {
            let done = self.state.done.borrow();
            let completed = done.intersection(&expected).count();
            let mut missing: Vec<u32> = expected.difference(&done).copied().collect();
            missing.sort_unstable();
            anyhow::anyhow!(
                "artifact upload barrier timed out after {timeout:?} with {completed} of {} \
                 expected worker groups done (missing worker groups: {missing:?})",
                expected.len(),
            )
        })
    }

    /// Stop serving and reap all server tasks within a finite deadline.
    pub async fn shutdown(mut self) -> Result<()> {
        match self.lifecycle.take() {
            Some(lifecycle) => lifecycle.shutdown().await,
            None => Ok(()),
        }
    }
}

impl Drop for ArtifactUploadServer {
    fn drop(&mut self) {
        let Some(mut lifecycle) = self.lifecycle.take() else {
            return;
        };
        tracing::debug!(
            pid = std::process::id(),
            stage = "drop begin",
            "artifact teardown checkpoint"
        );
        lifecycle.signal_shutdown();
        drop(lifecycle);
        tracing::debug!(
            pid = std::process::id(),
            stage = "drop complete",
            "artifact teardown checkpoint"
        );
    }
}

fn unauthorized_artifact_response() -> Response {
    StatusCode::UNAUTHORIZED.into_response()
}

async fn authenticate_artifact_request(
    State(authorization_state): State<Arc<parking_lot::RwLock<ArtifactAuthorizationState>>>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(value) = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|token| {
            token.len() == 64
                && token.bytes().all(|byte| {
                    byte.is_ascii_digit() || (byte.is_ascii_lowercase() && byte.is_ascii_hexdigit())
                })
        })
    else {
        tracing::debug!(
            target: "aiperf_distributed_artifact",
            route_class = "artifact",
            outcome = "unauthorized",
            "artifact authorization rejected"
        );
        return unauthorized_artifact_response();
    };
    let digest = *blake3::hash(value.as_bytes()).as_bytes();
    let worker_group_id = authorization_state
        .read()
        .slots
        .iter()
        .enumerate()
        .find_map(|(id, slot)| match slot {
            ArtifactAuthorizationSlot::Authorized(expected, generation) if *expected == digest => {
                u32::try_from(id).ok().map(|id| (id, generation.clone()))
            }
            _ => None,
        });
    let Some((worker_group_id, generation)) = worker_group_id else {
        tracing::debug!(
            target: "aiperf_distributed_artifact",
            route_class = "artifact",
            outcome = "unauthorized",
            "artifact authorization rejected"
        );
        return unauthorized_artifact_response();
    };
    request
        .extensions_mut()
        .insert(AuthenticatedWorkerGroupId(worker_group_id, generation));
    next.run(request).await
}

/// `POST /worker_group/{worker_group_id}/artifact/{*file}` — stream the (zstd) request body into
/// `temp_root/worker-group-{worker_group_id}/{file}` via `.part` + atomic rename. Path-validated
/// against the run allowlist; bounded memory throughout.
async fn upload_artifact(
    State(state): State<Arc<UploadState>>,
    Extension(AuthenticatedWorkerGroupId(authenticated_worker_group_id, generation)): Extension<
        AuthenticatedWorkerGroupId,
    >,
    AxumPath((worker_group_id, file)): AxumPath<(u32, String)>,
    headers: HeaderMap,
    body: Body,
) -> Result<StatusCode, (StatusCode, String)> {
    if authenticated_worker_group_id != worker_group_id {
        return Err((StatusCode::UNAUTHORIZED, String::new()));
    }
    let rel = validate_artifact_relpath(&file, &state.allowed)
        .map_err(|error| (StatusCode::BAD_REQUEST, error.to_string()))?;
    let custody = generation
        .begin(
            rel.to_str()
                .ok_or((StatusCode::BAD_REQUEST, String::new()))?,
        )
        .map_err(|_| {
            (
                StatusCode::CONFLICT,
                "artifact generation is not writable".to_owned(),
            )
        })?;
    let dest = custody.path();
    let zstd = headers
        .get(axum::http::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .map(|value| value.eq_ignore_ascii_case(ZSTD_CONTENT_ENCODING))
        .unwrap_or(false);

    // Async body frames → bounded channel → blocking decode/rename task. The
    // channel bound (4) is the backpressure that keeps in-flight bytes O(chunk).
    let (tx, rx) = mpsc::channel::<UploadChunk>(4);
    let writer = state
        .blocking_tasks
        .start_upload(
            rx,
            dest,
            custody,
            zstd,
            #[cfg(feature = "test-util")]
            state.task_monitor.clone(),
        )
        .await
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;

    // Count the on-wire (post-compression) body bytes so the completion log below is
    // an unambiguous observable that this artifact really crossed the HTTP socket —
    // and, with `content_encoding=zstd`, that it did so compressed, not via a
    // same-host shared filesystem. A multi-process distributed test greps the
    // controller's stderr for one such line per worker group × file.
    let mut received_bytes: u64 = 0;
    let mut stream = body.into_data_stream();
    let mut body_error = None;
    loop {
        let frame = tokio::select! {
            _ = generation.cancelled() => {
                body_error = Some((StatusCode::CONFLICT, "artifact generation was replaced".to_owned()));
                break;
            }
            frame = stream.next() => frame,
        };
        let Some(frame) = frame else { break };
        let bytes = match frame {
            Ok(bytes) => bytes,
            Err(error) => {
                body_error = Some((
                    StatusCode::BAD_REQUEST,
                    format!("reading upload body: {error}"),
                ));
                break;
            }
        };
        received_bytes += bytes.len() as u64;
        if tx.send(UploadChunk::Data(bytes)).await.is_err() {
            // The writer task failed and dropped rx; surface its error below.
            break;
        }
    }
    if body_error.is_none() {
        let _ = tx.send(UploadChunk::Complete).await;
    }
    drop(tx);
    let writer_result = writer.await.map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("artifact writer supervisor for worker group {worker_group_id} stopped"),
        )
    })?;
    if let Some(error) = body_error {
        let _ = writer_result;
        return Err(error);
    }
    match writer_result {
        Ok(()) => {
            // Emit wire encoding and byte count on a dedicated target so operators
            // can enable this event
            // to `info` (`AIPERF_RUNNER_LOG=warn,aiperf_distributed_artifact=info`)
            // without unmuting the whole runner. See
            // [`crate::distributed::worker_group::DISTRIBUTED_ARTIFACT_HTTP_FORCE_ENV`].
            tracing::info!(
                target: "aiperf_distributed_artifact",
                worker_group_id,
                artifact = %file,
                content_encoding = if zstd {
                    ZSTD_CONTENT_ENCODING
                } else {
                    "identity"
                },
                bytes = received_bytes,
                "received artifact upload over HTTP"
            );
            generation.current(|| StatusCode::OK).map_err(|_| {
                (
                    StatusCode::CONFLICT,
                    "artifact generation was replaced".to_owned(),
                )
            })
        }
        Err(error) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("writing worker group {worker_group_id} artifact {file:?}: {error}"),
        )),
    }
}

/// Whether every expected worker group id has signaled done. Ids outside
/// `expected` (an evicted group's retained marker) never count toward release.
#[cfg(test)]
pub(crate) fn all_worker_groups_done(done: &HashSet<u32>, expected: &[u32]) -> bool {
    expected.iter().all(|id| done.contains(id))
}

/// The expected worker group ids that have not signaled done, in `expected` order.
#[cfg(test)]
pub(crate) fn missing_worker_groups(done: &HashSet<u32>, expected: &[u32]) -> Vec<u32> {
    expected
        .iter()
        .copied()
        .filter(|id| !done.contains(id))
        .collect()
}

/// `POST /worker_group/{worker_group_id}/done` — record that this worker group has uploaded all its files
/// and wake the controller's [`wait_for_worker_groups`](ArtifactUploadServer::wait_for_worker_groups)
/// barrier.
async fn worker_group_done(
    State(state): State<Arc<UploadState>>,
    Extension(AuthenticatedWorkerGroupId(authenticated_worker_group_id, generation)): Extension<
        AuthenticatedWorkerGroupId,
    >,
    AxumPath(worker_group_id): AxumPath<u32>,
) -> StatusCode {
    if authenticated_worker_group_id != worker_group_id {
        return StatusCode::UNAUTHORIZED;
    }
    #[cfg(debug_assertions)]
    if matches!(
        aiperf_core::env::read_raw("AIPERF_TEST_FAIL_ARTIFACT_DONE"),
        Ok(Some(value)) if value == "1"
    ) {
        return StatusCode::INTERNAL_SERVER_ERROR;
    }
    // `send_modify` mutates the set and bumps the watch version even when no
    // receiver is currently parked, so a barrier that has not yet registered still
    // observes this worker group on its next `borrow_and_update` — the wakeup cannot be lost.
    match generation.finish(|| {
        state.done.send_modify(|done| {
            done.insert(worker_group_id);
        })
    }) {
        Ok(()) => StatusCode::OK,
        Err(error) => {
            tracing::warn!(target: "aiperf_distributed_artifact",
                worker_group_id, error_kind = ?error.kind(), error = %error,
                "artifact DONE could not publish its generation");
            StatusCode::CONFLICT
        }
    }
}

/// `GET /dataset/{name}` — stream the registered dataset source file `name`
/// to the worker group with `Content-Encoding: zstd`, bounded memory
/// ([`FileCompressor`], one [`CHUNK_SIZE`] chunk at a time). A name absent from
/// the run's dataset allowlist is `404` (a worker group can only fetch a source the
/// controller registered). The whole file is never resident on either end.
async fn serve_dataset(
    State(state): State<Arc<UploadState>>,
    AxumPath(name): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let source = state
        .datasets
        .get(&name)
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("no dataset source {name:?}")))?;

    // Blocking chunked read + zstd on a blocking task → bounded channel; the axum
    // response body streams from that channel (whole-file never resident). A read
    // error mid-stream is forwarded as a stream error, truncating the body so the
    // worker group's decoder fails rather than landing a partial file.
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
    state
        .blocking_tasks
        .start_dataset(
            source,
            "dataset",
            None,
            tx,
            #[cfg(feature = "test-util")]
            state.task_monitor.clone(),
        )
        .await
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;

    // Use the shared artifact target so this event can be enabled independently.
    tracing::event!(
        target: "aiperf_distributed_artifact",
        DATASET_SERVE_EVENT_LEVEL,
        dataset = %name,
        content_encoding = ZSTD_CONTENT_ENCODING,
        "served dataset source over TLS/authenticated transfer"
    );

    let body = Body::from_stream(receiver_stream(rx));
    Response::builder()
        .header(axum::http::header::CONTENT_ENCODING, ZSTD_CONTENT_ENCODING)
        .body(body)
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))
}

/// `GET /dataset-manifest` returns the registered multi-file [`DatasetManifest`]
/// as JSON, so a worker group learns the layout kind and file set before fetching each
/// shard via `GET /dataset/{name}`. `404` when no manifest is registered (a
/// synthetic / same-host / no-dataset run).
async fn serve_dataset_manifest(
    State(state): State<Arc<UploadState>>,
) -> Result<axum::Json<DatasetManifest>, (StatusCode, String)> {
    state.manifest.clone().map(axum::Json).ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            "no dataset manifest registered".to_owned(),
        )
    })
}

/// The query for `GET /tokenizer-file`: the authored tokenizer name and the
/// artifact file name within that bundle. Both travel as query parameters
/// rather than path segments because a Hub tokenizer name contains `/`.
#[derive(Debug, serde::Deserialize)]
struct TokenizerFileQuery {
    name: String,
    file: String,
}

/// `GET /tokenizer-manifest` returns the registered tokenizer bundles as JSON
/// (`{ "bundles": { "<name>": ["tokenizer.json", ...] } }`), so a worker group
/// learns every file it must fetch before requesting any. `404` when the
/// controller registered no bundles (a same-host run, a run with no Hub
/// tokenizer, or shipping disabled).
async fn serve_tokenizer_manifest(
    State(state): State<Arc<UploadState>>,
) -> Result<axum::Json<TokenizerBundleManifest>, (StatusCode, String)> {
    if state.tokenizers.is_empty() {
        return Err((
            StatusCode::NOT_FOUND,
            "no tokenizer bundles registered".to_owned(),
        ));
    }
    let bundles = state
        .tokenizers
        .iter()
        .map(|(name, files)| (name.clone(), files.keys().cloned().collect()))
        .collect();
    Ok(axum::Json(TokenizerBundleManifest { bundles }))
}

/// `GET /tokenizer-file?name=..&file=..` — stream one file of a registered
/// tokenizer bundle with `Content-Encoding: zstd`, bounded memory, exactly as
/// [`serve_dataset`] streams a dataset source. A `(name, file)` pair the
/// controller did not register is `404`, so a worker group can only fetch
/// files the run's own resolution produced.
async fn serve_tokenizer_file(
    State(state): State<Arc<UploadState>>,
    axum::extract::Query(query): axum::extract::Query<TokenizerFileQuery>,
) -> Result<Response, (StatusCode, String)> {
    let source = state
        .tokenizers
        .get(&query.name)
        .and_then(|files| files.get(&query.file))
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!(
                    "no tokenizer bundle file {:?} for tokenizer {:?}",
                    query.file, query.name
                ),
            )
        })?;
    // The registered path is canonical. If it no longer resolves to itself, the
    // source was replaced between enumeration and serving — refuse rather than
    // stream something the controller never vetted.
    match std::fs::canonicalize(&source) {
        Ok(current) if current == source => {}
        _ => {
            tracing::warn!(
                tokenizer = %query.name,
                file = %query.file,
                "registered tokenizer artifact no longer resolves to itself; refusing to serve it"
            );
            return Err((
                StatusCode::CONFLICT,
                "the registered tokenizer artifact changed after registration".to_owned(),
            ));
        }
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
    state
        .blocking_tasks
        .start_dataset(
            DatasetSource::Path(source),
            "tokenizer",
            Some(MAX_TOKENIZER_ARTIFACT_BYTES),
            tx,
            #[cfg(feature = "test-util")]
            state.task_monitor.clone(),
        )
        .await
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;

    tracing::event!(
        target: "aiperf_distributed_artifact",
        DATASET_SERVE_EVENT_LEVEL,
        tokenizer = %query.name,
        file = %query.file,
        content_encoding = ZSTD_CONTENT_ENCODING,
        "served tokenizer bundle file over TLS/authenticated transfer"
    );

    let body = Body::from_stream(receiver_stream(rx));
    Response::builder()
        .header(axum::http::header::CONTENT_ENCODING, ZSTD_CONTENT_ENCODING)
        .body(body)
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))
}

/// Ship one worker group's per-record artifact files (+ `inputs.json`) to the controller
/// over HTTP with streaming zstd, then POST the per-worker-group `/done` marker.
///
/// `client` carries the controller's artifact `host:port` (DNS-resolved, so a k8s
/// service name works) and this worker group's bearer; `worker_group_dir` is this worker group's own artifact dir; `relatives`
/// is the set of relative artifact paths to ship (only those that exist on disk
/// are sent — a metrics-only or lazy-CSV run legitimately omits some). Bounded
/// memory: each file streams through a [`FileCompressor`] over a bounded channel.
pub(crate) async fn ship_worker_group_artifacts(
    client: &ArtifactChannelClient,
    worker_group_id: u32,
    worker_group_dir: &Path,
    relatives: &[String],
) -> Result<()> {
    let client = ArtifactChannelClient {
        dns_recovery_budget: Some(DnsRecoveryBudget::new(artifact_upload_timeout())),
        ..client.clone()
    };
    let mut shipped_files = 0_usize;
    for rel in relatives {
        let src = worker_group_dir.join(rel);
        if !src.exists() {
            continue;
        }
        upload_one(&client, worker_group_id, rel, &src)
            .await
            .with_context(|| format!("worker group {worker_group_id} shipping artifact {rel:?}"))?;
        shipped_files += 1;
    }
    post_done(&client, worker_group_id)
        .await
        .with_context(|| format!("worker group {worker_group_id} posting artifact done"))?;
    let artifact_port = client
        .authority
        .parse::<hyper::http::uri::Authority>()
        .ok()
        .and_then(|authority| authority.port_u16());
    tracing::debug!(
        worker_group_id,
        shipped_files,
        artifact_port,
        "shipped authenticated HTTP artifacts"
    );
    Ok(())
}

/// Adapts a bounded Tokio receiver into a [`futures::Stream`] that ends when
/// every sender is dropped.
fn receiver_stream<T>(mut rx: mpsc::Receiver<T>) -> impl futures::Stream<Item = T> {
    futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

/// Stream one file to `POST /worker_group/{worker_group_id}/artifact/{rel}` with
/// `Content-Encoding: zstd`. Compression runs on a blocking task feeding a bounded
/// channel; the request body streams from that channel (whole-file never resident).
async fn upload_one(
    client: &ArtifactChannelClient,
    worker_group_id: u32,
    rel: &str,
    src: &Path,
) -> Result<()> {
    use http_body_util::StreamBody;
    use hyper::body::Frame;

    // Producer: chunked read + zstd on a blocking task → bounded channel.
    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, io::Error>>(4);
    let path = src.to_path_buf();
    let mut producer = OwnedBlockingIoTask::new(
        tokio::task::spawn_blocking(move || -> io::Result<()> {
            let result: io::Result<()> = (|| {
                let mut compressor = FileCompressor::open(&path)?;
                while let Some(chunk) = compressor.next_chunk()? {
                    if tx.blocking_send(Ok(Bytes::from(chunk))).is_err() {
                        break; // receiver dropped (request failed); stop early
                    }
                }
                Ok(())
            })();
            if let Err(error) = &result {
                let _ = tx.blocking_send(Err(io::Error::new(error.kind(), error.to_string())));
            }
            result
        }),
        "artifact",
        "streaming artifact compressor",
    );

    let body_stream = receiver_stream(rx).map(|chunk| chunk.map(Frame::data));
    let body = StreamBody::new(body_stream);

    let mut request = client.request(
        "POST",
        &format!(
            "/worker-group/{worker_group_id}/artifact/{}",
            encoded_relative_path(rel)
        ),
        body,
    )?;
    request.headers_mut().insert(
        hyper::header::CONTENT_ENCODING,
        hyper::header::HeaderValue::from_static(ZSTD_CONTENT_ENCODING),
    );

    // Always join the producer, including when the request itself failed. That
    // keeps a compressor error from becoming a clean EOF and keeps cancellation
    // ownership with `OwnedBlockingIoTask`.
    let response = send_request(client, request).await;
    let producer_result = producer.join().await;
    let status = response?;
    producer_result?;
    ensure!(
        status.is_success(),
        "artifact upload returned HTTP {status}"
    );
    Ok(())
}

/// POST the empty-bodied `/worker_group/{worker_group_id}/done` completion marker.
async fn post_done(client: &ArtifactChannelClient, worker_group_id: u32) -> Result<()> {
    use http_body_util::Empty;

    let request = client.request(
        "POST",
        &format!("/worker-group/{worker_group_id}/done"),
        Empty::<Bytes>::new(),
    )?;
    let status = send_request(client, request).await?;
    ensure!(status.is_success(), "done marker returned HTTP {status}");
    Ok(())
}

/// Open a pinned-TLS HTTP/1.1 connection to the client's authority (DNS-resolved),
/// send `request`, and return its status after draining the response. Uses a raw
/// hyper client connection.
async fn send_request<B>(
    client: &ArtifactChannelClient,
    request: hyper::Request<B>,
) -> Result<StatusCode>
where
    B: hyper::body::Body + Send + 'static,
    B::Data: Send,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    use http_body_util::BodyExt;

    let response = client.connect_and_send(request, "artifact").await?;
    let status = response.status();
    // Drain the (small) response body so the connection closes cleanly.
    let _ = response.into_body().collect().await;
    Ok(status)
}

/// Fetch a controller dataset source over `GET /dataset/{name}` and
/// stream it to `dest`, decompressing when the response is `Content-Encoding:
/// zstd`. Bounded memory: response frames flow through a bounded channel into a
/// blocking streaming decode (`.part` + atomic rename), so a crashed transfer
/// never leaves a truncated final file — the same discipline as the upload leg.
///
/// `client` carries the controller's artifact `host:port`; a same-host worker group never
/// calls this (it reads the controller-local path directly).
pub(crate) async fn fetch_dataset_to_file(
    client: &ArtifactChannelClient,
    name: &str,
    dest: &Path,
) -> Result<()> {
    fetch_shipped_file(
        client,
        &dataset_request_path(name),
        "dataset",
        &format!("dataset {name:?}"),
        dest,
        None,
        (),
    )
    .await
}

/// Stream one controller-served file at `request_path` to `dest`, decompressing
/// when the response is `Content-Encoding: zstd`. `route_class` and `label` only
/// shape diagnostics; the dataset and tokenizer routes share this bounded-memory
/// receive leg so their crash-safety discipline cannot drift apart.
async fn fetch_shipped_file<O: Send + 'static>(
    client: &ArtifactChannelClient,
    request_path: &str,
    route_class: &'static str,
    label: &str,
    dest: &Path,
    max_bytes: Option<u64>,
    owner: O,
) -> Result<()> {
    use http_body_util::Empty;

    let request = client.request("GET", request_path, Empty::<Bytes>::new())?;

    let response = client.connect_and_send(request, route_class).await?;
    ensure!(
        response.status().is_success(),
        "{label} fetch returned HTTP {}",
        response.status()
    );
    let zstd = response
        .headers()
        .get(hyper::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .map(|value| value.eq_ignore_ascii_case(ZSTD_CONTENT_ENCODING))
        .unwrap_or(false);

    receive_shipped_response(response, dest, zstd, max_bytes, route_class, label, owner).await
}

/// Land an HTTP response using the shared bounded-channel and atomic-file sink.
/// Callers carrying an already-compressed archive pass `zstd = false` so its
/// announced bytes remain intact for content verification.
pub(crate) async fn receive_shipped_response<O: Send + 'static>(
    response: hyper::Response<hyper::body::Incoming>,
    dest: &Path,
    zstd: bool,
    max_bytes: Option<u64>,
    route_class: &'static str,
    label: &str,
    owner: O,
) -> Result<()> {
    use http_body_util::BodyExt;

    // Response frames → bounded channel → blocking decode/rename task.
    let (tx, rx) = mpsc::channel::<UploadChunk>(4);
    let dest_buf = dest.to_path_buf();
    let mut writer = OwnedBlockingIoTask::new(
        start_shipped_file_writer(rx, dest_buf, zstd, max_bytes, owner),
        route_class,
        "streaming shipped-file writer",
    );

    let mut body = response.into_body();
    let mut body_error = None;
    while let Some(frame) = body.frame().await {
        let frame = match frame {
            Ok(frame) => frame,
            Err(error) => {
                body_error = Some(anyhow::anyhow!("reading {label} body: {error}"));
                break;
            }
        };
        if let Ok(data) = frame.into_data()
            && tx.send(UploadChunk::Data(data)).await.is_err()
        {
            break; // writer task failed and dropped rx; surface its error below
        }
    }
    if body_error.is_none() {
        let _ = tx.send(UploadChunk::Complete).await;
    }
    drop(tx);
    let writer_result = writer.join().await;
    if let Some(error) = body_error {
        let _ = writer_result;
        return Err(error);
    }
    writer_result.with_context(|| format!("writing {label}"))
}

fn start_shipped_file_writer<O: Send + 'static>(
    rx: mpsc::Receiver<UploadChunk>,
    dest: PathBuf,
    zstd: bool,
    max_bytes: Option<u64>,
    owner: O,
) -> JoinHandle<io::Result<()>> {
    tokio::task::spawn_blocking(move || {
        // A cancelled caller cannot remove or recreate the landing beneath a
        // queued/running writer, including on Windows with open file handles.
        let _owner = owner;
        decode_channel_to_file(rx, &dest, zstd, max_bytes)
    })
}

// Preserve component boundaries while treating names as data, never URI syntax.
// The authenticated receiver still decodes once and applies its run allowlist.
fn encoded_relative_path(name: &str) -> String {
    name.split('/')
        .map(|component| {
            percent_encoding::utf8_percent_encode(component, percent_encoding::NON_ALPHANUMERIC)
                .to_string()
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn dataset_request_path(name: &str) -> String {
    format!("/dataset/{}", encoded_relative_path(name))
}

/// Fetch the multi-file dataset [`DatasetManifest`] over `GET /dataset-manifest`.
/// The response is a small JSON body containing file names, not file bytes,
/// so it is collected whole; each named file is then streamed by
/// [`reconstruct_shipped_dataset`] with the bounded-memory [`fetch_dataset_to_file`].
pub(crate) async fn fetch_dataset_manifest(
    client: &ArtifactChannelClient,
) -> Result<DatasetManifest> {
    fetch_json_manifest(
        client,
        "/dataset-manifest",
        "dataset manifest",
        "dataset manifest",
    )
    .await?
    .ok_or_else(|| anyhow::anyhow!("dataset manifest returned HTTP 404"))
}

/// Fetch and decode one small JSON manifest route, returning `None` when the
/// controller answers `404` (nothing registered on that plane).
///
/// The body holds names, not file bytes, so it is collected whole — but
/// through a bounded read, so a peer cannot make the worker group allocate an
/// unbounded manifest. The files it names are streamed separately by
/// [`fetch_shipped_file`].
async fn fetch_json_manifest<T>(
    client: &ArtifactChannelClient,
    request_path: &str,
    route_class: &'static str,
    label: &str,
) -> Result<Option<T>>
where
    T: serde::de::DeserializeOwned,
{
    use http_body_util::{BodyExt, Empty, Limited};

    // A tokenizer or dataset manifest is a list of file names; 1 MiB is far
    // above any real one and bounds a hostile or runaway response.
    const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

    let request = client.request("GET", request_path, Empty::<Bytes>::new())?;
    let response = client.connect_and_send(request, route_class).await?;
    if response.status() == StatusCode::NOT_FOUND {
        return Ok(None);
    }
    ensure!(
        response.status().is_success(),
        "{label} returned HTTP {}",
        response.status()
    );
    // `Limited`'s error is `Box<dyn Error + Send + Sync>`, which does not
    // satisfy `Context`'s `StdError` bound, so it is converted explicitly.
    let bytes = Limited::new(response.into_body(), MAX_MANIFEST_BYTES)
        .collect()
        .await
        .map_err(|error| anyhow::anyhow!("reading {label} body: {error}"))?
        .to_bytes();
    serde_json::from_slice(&bytes)
        .with_context(|| format!("decoding {label}"))
        .map(Some)
}

/// Fetch the controller's tokenizer bundle manifest over
/// `GET /tokenizer-manifest`.
///
/// `Ok(None)` when the controller registered no bundles (`404`): a same-host
/// run, a run with no Hub tokenizer, or a run with HTTP shipping disabled. In
/// every one of those cases the worker group's ordinary resolution applies and
/// no bundle is expected.
pub(crate) async fn fetch_tokenizer_bundle_manifest(
    client: &ArtifactChannelClient,
) -> Result<Option<TokenizerBundleManifest>> {
    fetch_json_manifest(
        client,
        "/tokenizer-manifest",
        "tokenizer manifest",
        "tokenizer manifest",
    )
    .await
}

/// The on-disk directory name for one authored tokenizer name.
///
/// Percent-encodes every byte outside `[A-Za-z0-9._-]`, so the result is a
/// single safe path segment and two distinct authored names can never collide
/// (the encoding is injective). Same shape as Python's `quote(name, safe="")`
/// slug, which exists so the layout is debuggable from a shell inside the pod;
/// the one difference is that `~`, which Python leaves unescaped, is encoded
/// here as `%7E`.
fn tokenizer_bundle_slug(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_') {
            slug.push(char::from(byte));
        } else {
            slug.push_str(&format!("%{byte:02X}"));
        }
    }
    slug
}

fn tokenizer_file_request_path(name: &str, file: &str) -> String {
    let encode = |value: &str| {
        percent_encoding::utf8_percent_encode(value, percent_encoding::NON_ALPHANUMERIC).to_string()
    };
    format!(
        "/tokenizer-file?name={}&file={}",
        encode(name),
        encode(file)
    )
}

/// Validate one controller-registered tokenizer bundle before any request.
///
/// The manifest is authenticated peer data, but it names an on-disk layout, so
/// an empty or control-character name and any escaping file name are refused
/// rather than turned into a path.
fn validate_tokenizer_bundle(name: &str, files: &[String]) -> Result<()> {
    ensure!(
        !name.is_empty() && !name.chars().any(char::is_control),
        "tokenizer bundle name {name:?} is empty or contains control characters"
    );
    // The name becomes the landing directory, so the slug itself must be a safe
    // relative path. `.` and `..` are the dangerous cases: `.` would make the
    // landing destination the landing root and `..` its parent, and
    // `land_tokenizer_bundle` clears an existing destination before renaming —
    // a recursive delete outside the bundle's own directory.
    let slug = tokenizer_bundle_slug(name);
    validate_shipped_relname(&slug)
        .with_context(|| format!("validating the landing slug {slug:?} for {name:?}"))?;
    ensure!(
        !files.is_empty(),
        "tokenizer bundle {name:?} lists no files"
    );
    let mut seen = HashSet::with_capacity(files.len());
    for file in files {
        validate_shipped_relname(file)
            .with_context(|| format!("validating tokenizer bundle file {file:?} for {name:?}"))?;
        ensure!(
            seen.insert(file),
            "tokenizer bundle {name:?} lists duplicate file {file:?}"
        );
    }
    Ok(())
}

struct TokenizerStaging {
    directory: tempfile::TempDir,
    _landing: Arc<tempfile::TempDir>,
}

/// Land one controller-shipped tokenizer bundle under `dest_root/<slug>/` and
/// return that directory.
///
/// Crash-atomic in the shape Python's worker-pod downloader uses: every file
/// streams into a private create-new staging directory, a `.ready` sentinel is written inside, and the
/// directory is renamed into place, so a reader always sees a fully-extracted
/// bundle or nothing. An existing `<slug>/` carrying its `.ready` sentinel is
/// reused without any fetch; a directory without one is a crashed partial and
/// is replaced.
pub(crate) async fn land_tokenizer_bundle(
    client: &ArtifactChannelClient,
    name: &str,
    files: &[String],
    landing: Arc<tempfile::TempDir>,
) -> Result<PathBuf> {
    validate_tokenizer_bundle(name, files)?;
    let dest_root = landing.path();
    let slug = tokenizer_bundle_slug(name);
    let destination = prepare_dataset_destination(dest_root, Path::new(&slug))?;
    if let Ok(metadata) = std::fs::symlink_metadata(&destination) {
        ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "unsafe tokenizer bundle destination"
        );
    }
    if std::fs::symlink_metadata(destination.join(".ready"))
        .is_ok_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
    {
        return Ok(destination);
    }
    // Own staging across every await: errors and cancellation drop it immediately.
    // Create-new random names also refuse pre-planted predictable staging links.
    let directory = tempfile::Builder::new()
        .prefix(&format!("{slug}-"))
        .suffix(".tmp")
        .tempdir_in(dest_root)
        .context("creating private tokenizer staging directory")?;
    let staging_owner = Arc::new(TokenizerStaging {
        directory,
        _landing: landing,
    });
    let staging = staging_owner.directory.path();
    for file in files {
        let dest = staging.join(file);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating tokenizer file parent {}", parent.display()))?;
        }
        fetch_shipped_file(
            client,
            &tokenizer_file_request_path(name, file),
            "tokenizer",
            &format!("tokenizer {name:?} file {file:?}"),
            &dest,
            Some(MAX_TOKENIZER_ARTIFACT_BYTES),
            Arc::clone(&staging_owner),
        )
        .await
        .with_context(|| format!("fetching shipped tokenizer {name:?} file {file:?}"))?;
    }
    std::fs::write(staging.join(".ready"), b"ok")
        .with_context(|| format!("writing tokenizer ready sentinel in {}", staging.display()))?;
    // Atomic swap: a reader sees the previous bundle or the complete new one.
    match std::fs::remove_dir_all(&destination) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| {
                format!("clearing stale tokenizer bundle {}", destination.display())
            });
        }
    }
    std::fs::rename(staging, &destination).with_context(|| {
        format!(
            "moving tokenizer bundle {} into place at {}",
            staging.display(),
            destination.display()
        )
    })?;
    Ok(destination)
}

/// Validate a manifest-supplied relative path without allowing traversal.
///
/// Shared by the dataset and tokenizer bundle manifests: both name files the
/// controller streams, and neither may escape the worker group's landing root.
fn validate_shipped_relname(name: &str) -> Result<()> {
    ensure!(!name.is_empty(), "empty shipped file name");
    let path = Path::new(name);
    let normalized = path.components().collect::<PathBuf>();
    ensure!(
        !path.is_absolute()
            && name.split('/').all(|component| !component.is_empty())
            && path
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
            && normalized == path,
        "shipped file name {name:?} is not a safe relative path (traversal rejected)"
    );
    Ok(())
}

fn prepare_dataset_destination(dest_dir: &Path, relative: &Path) -> Result<PathBuf> {
    match std::fs::symlink_metadata(dest_dir) {
        Ok(metadata) => ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "worker group dataset root {} is not a real directory",
            dest_dir.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            std::fs::create_dir_all(dest_dir).with_context(|| {
                format!("creating worker group dataset dir {}", dest_dir.display())
            })?;
        }
        Err(error) => {
            return Err(error).with_context(|| {
                format!("inspecting worker group dataset dir {}", dest_dir.display())
            });
        }
    }
    let destination = dest_dir.join(relative);
    let mut current = dest_dir.to_path_buf();
    if let Some(parent) = relative.parent() {
        for component in parent.components() {
            let Component::Normal(component) = component else {
                bail!("dataset destination contains a non-normal component")
            };
            current.push(component);
            match std::fs::symlink_metadata(&current) {
                Ok(metadata) => ensure!(
                    metadata.is_dir() && !metadata.file_type().is_symlink(),
                    "worker group dataset parent {} is not a real directory",
                    current.display()
                ),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    std::fs::create_dir(&current).with_context(|| {
                        format!("creating worker group dataset parent {}", current.display())
                    })?;
                }
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!(
                            "inspecting worker group dataset parent {}",
                            current.display()
                        )
                    });
                }
            }
        }
    }
    if std::fs::symlink_metadata(&destination)
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        bail!(
            "worker group dataset destination {} is a symlink",
            destination.display()
        );
    }
    Ok(destination)
}

// Validate every manifest path before making any dataset request.
fn validate_dataset_manifest(manifest: &DatasetManifest) -> Result<()> {
    let mut seen = HashSet::with_capacity(manifest.files.len());
    for name in &manifest.files {
        validate_shipped_relname(name)
            .with_context(|| format!("validating shipped dataset file {name:?}"))?;
        ensure!(
            seen.insert(name),
            "duplicate dataset manifest path {name:?}"
        );
    }
    match manifest.kind.as_str() {
        "dir" => Ok(()),
        "file" | "prefix" | "replay_root" | "agent_session_set" => {
            if matches!(manifest.kind.as_str(), "replay_root" | "agent_session_set")
                && manifest.base_name.is_empty()
            {
                Ok(())
            } else {
                validate_shipped_relname(&manifest.base_name).with_context(|| {
                    format!("validating dataset base name {:?}", manifest.base_name)
                })
            }
        }
        other => bail!("unknown dataset manifest kind {other:?}"),
    }
}

/// Reconstruct a shipped directory / segmented-prefix / single-file graph trace
/// under `dest_dir` and return the local path `datasets/0.path` should
/// point at.
///
/// Fetches every file named in `manifest` (in order) via the bounded-memory
/// [`fetch_dataset_to_file`], landing each at `dest_dir/<name>` preserving its
/// relative name (each name is path-validated). Each file streams independently, so
/// peak memory is O(chunk) regardless of the number or size of shards. Returns:
/// - `"dir"` → `dest_dir` (the loader scans the reconstructed directory);
/// - `"file"` / `"prefix"` / `"replay_root"` / `"agent_session_set"` →
///   `dest_dir/base_name` (a single file, segmented-prefix stem, recording beneath
///   its replay root, or an imported session selected from its discovery root).
pub(crate) async fn reconstruct_shipped_dataset(
    client: &ArtifactChannelClient,
    manifest: &DatasetManifest,
    dest_dir: &Path,
) -> Result<PathBuf> {
    validate_dataset_manifest(manifest)?;
    for name in &manifest.files {
        let dest = prepare_dataset_destination(dest_dir, Path::new(name))?;
        fetch_dataset_to_file(client, name, &dest)
            .await
            .with_context(|| format!("fetching shipped dataset file {name:?}"))?;
    }
    match manifest.kind.as_str() {
        "dir" => Ok(dest_dir.to_path_buf()),
        "file" | "prefix" | "replay_root" | "agent_session_set" => {
            if matches!(manifest.kind.as_str(), "replay_root" | "agent_session_set")
                && manifest.base_name.is_empty()
            {
                Ok(dest_dir.to_path_buf())
            } else {
                Ok(dest_dir.join(&manifest.base_name))
            }
        }
        other => bail!("unknown dataset manifest kind {other:?}"),
    }
}

/// The relative artifact paths a run may ship over HTTP, derived from its
/// `ArtifactSpec` — every per-record file (records/raw/CSV/parquet/outputs), the
/// per-session `inputs.json`, and the per-worker-group graph replay artifacts (tool time,
/// trace summary, replay metrics JSON/CSV, failures, provenance, backend
/// metadata). Both the controller's server allowlist and the
/// worker group's client shipping list come from this single function, so they can never
/// disagree on which files cross the wire.
pub fn shippable_relatives(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
) -> Vec<String> {
    let mut relatives = Vec::new();
    for path in [
        artifacts.records_path.as_ref(),
        artifacts.raw_path.as_ref(),
        artifacts.records_csv_path.as_ref(),
        artifacts.records_parquet_path.as_ref(),
        artifacts.outputs_path.as_ref(),
        artifacts.inputs_path.as_ref(),
        artifacts.graph_tool_time_path.as_ref(),
        artifacts.graph_trace_summary_path.as_ref(),
        artifacts.graph_replay_metrics_path.as_ref(),
        artifacts.graph_replay_metrics_csv_path.as_ref(),
        artifacts.graph_replay_failures_path.as_ref(),
        artifacts.graph_replay_provenance_path.as_ref(),
        artifacts.graph_replay_backend_metadata_path.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        relatives.push(path.to_string_lossy().into_owned());
    }
    relatives
}

/// Extends the authored artifact shipping list with runtime-derived files.
///
/// Both the controller allowlist and worker sender call this function. Paths
/// are validated before transport setup, and duplicates retain their first
/// position so selection is stable across processes.
pub fn shippable_relatives_with_additional(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional: &[PathBuf],
) -> Result<Vec<String>> {
    let mut relatives = Vec::new();
    let mut seen = HashSet::new();
    for path in shippable_relatives(artifacts)
        .into_iter()
        .map(PathBuf::from)
        .chain(additional.iter().cloned())
    {
        let relative = validate_shippable_relative(&path)?;
        if seen.insert(relative.clone()) {
            relatives.push(relative);
        }
    }
    Ok(relatives)
}

fn validate_shippable_relative(path: &Path) -> Result<String> {
    ensure!(!path.as_os_str().is_empty(), "empty artifact relative path");
    ensure!(
        !path.is_absolute(),
        "artifact path {:?} must be relative",
        path
    );
    ensure!(
        path.components()
            .all(|component| matches!(component, Component::Normal(_))),
        "artifact path {:?} has a non-normal component (traversal rejected)",
        path
    );
    path.to_str()
        .map(str::to_owned)
        .context("artifact relative path is not valid UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::join::binding::RegistrationBinding;

    mod dns_retry_unit;

    #[test]
    fn artifact_paths_encode_uri_syntax_without_changing_components() {
        let encoded = encoded_relative_path("sub dir/my bench λ %2F #.jsonl");
        assert_eq!(
            encoded,
            "sub%20dir/my%20bench%20%CE%BB%20%252F%20%23%2Ejsonl"
        );
        let uri: hyper::Uri = format!("/worker-group/0/artifact/{encoded}")
            .parse()
            .unwrap();
        assert!(uri.query().is_none());
        assert_eq!(encoded.matches('/').count(), 1);
    }

    #[tokio::test]
    async fn authenticated_artifact_upload_round_trips_space_unicode_and_percent_names() {
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        let name = "sub dir/my bench λ %2F #.jsonl";
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from([name.to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let bearer = ArtifactBearer::from_test_bytes([91; 32]);
        registrar
            .prepare(0, bearer.digest_bytes())
            .unwrap()
            .commit();
        let client = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            bearer,
        )
        .unwrap();
        let source = root.path().join("source.jsonl");
        let bytes = b"{\"record\":1}\n";
        std::fs::write(&source, bytes).unwrap();
        upload_one(&client, 0, name, &source).await.unwrap();
        post_done(&client, 0).await.unwrap();
        server
            .wait_for_worker_groups([0], std::time::Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(landing.join("worker-group-0").join(name)).unwrap(),
            bytes
        );
        assert!(!landing.join("worker-group-0/sub dir/my bench λ ").exists());
        server.shutdown().await.unwrap();
    }

    fn unreachable_test_client() -> ArtifactChannelClient {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let tls = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(rustls::RootCertStore::empty())
            .with_no_client_auth();
        ArtifactChannelClient {
            authority: "127.0.0.1:1".to_owned(),
            authorization: axum::http::HeaderValue::from_static(
                "Bearer 0000000000000000000000000000000000000000000000000000000000000000",
            ),
            tls: Arc::new(tls),
            record_receiver_expected: false,
            resolver: artifact_resolver(),
            dns_recovery_budget: None,
        }
    }

    fn sample_bytes(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        while out.len() < len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn compress_to_chunks(path: &Path) -> Vec<Vec<u8>> {
        let mut compressor = FileCompressor::open(path).unwrap();
        let mut chunks = Vec::new();
        while let Some(chunk) = compressor.next_chunk().unwrap() {
            assert!(
                chunk.len() <= CHUNK_SIZE,
                "compressed chunk {} exceeds CHUNK_SIZE {CHUNK_SIZE}",
                chunk.len()
            );
            chunks.push(chunk);
        }
        chunks
    }

    /// Two worker groups: group 1 posts `/done` and is then evicted while group 0 is
    /// still uploading. The controller's surviving set is `[0]`; group 1's retained
    /// marker must not release the barrier, which waits for group 0 itself.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_evicted_groups_retained_done_does_not_release_the_surviving_barrier() {
        use std::time::Duration;

        let root = tempfile::tempdir().unwrap();
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            root.path().to_path_buf(),
            HashSet::new(),
            2,
        )
        .await
        .unwrap();
        server.state.done.send_modify(|done| {
            done.insert(1);
        });
        let surviving = [0_u32];

        let error = server
            .wait_for_worker_groups(surviving, Duration::from_millis(200))
            .await
            .expect_err("an evicted group's DONE must not stand in for a surviving group");
        let message = error.to_string();
        assert!(
            message.contains("0 of 1 expected") && message.contains("[0]"),
            "timeout must name the surviving group still missing: {message}"
        );

        server.state.done.send_modify(|done| {
            done.insert(0);
        });
        server
            .wait_for_worker_groups(surviving, Duration::from_secs(5))
            .await
            .expect("the barrier releases once the surviving group itself is done");
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn terminal_pinned_http_generation_refuses_replacement_without_clearing_readiness() {
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from(["records.jsonl".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let bearer = ArtifactBearer::from_test_bytes([51; 32]);
        let plan = registrar.prepare(0, bearer.digest_bytes()).unwrap();
        let generation = plan.generation();
        plan.commit();
        let client = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            bearer,
        )
        .unwrap();
        let source = root.path().join("records.jsonl");
        std::fs::write(&source, b"accepted records\n").unwrap();
        upload_one(&client, 0, "records.jsonl", &source)
            .await
            .unwrap();
        post_done(&client, 0).await.unwrap();
        generation
            .pin_terminal(&["records.jsonl".to_owned()])
            .unwrap();
        let successor = ArtifactBearer::from_test_bytes([52; 32]);
        assert!(registrar.replace(0, successor.digest_bytes()).is_err());
        assert!(registrar.done.borrow().contains(&0));
        assert!(
            matches!(&registrar.authorization_state.read().slots[0], ArtifactAuthorizationSlot::Authorized(_, selected) if Arc::ptr_eq(selected, &generation))
        );
        assert!(generation.is_complete());
        post_done(&client, 0).await.unwrap();
        assert!(
            upload_one(&client, 0, "records.jsonl", &source)
                .await
                .is_err()
        );
        assert_eq!(
            std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
            b"accepted records\n"
        );
        server.shutdown().await.unwrap();
    }

    /// A successor's DONE must certify only files belonging to that successor,
    /// including when its predecessor committed an optional file before dying.
    #[tokio::test]
    async fn replacement_artifact_custody_excludes_predecessor_only_optional_file() {
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from(["records.jsonl".to_owned(), "outputs.json".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let predecessor = ArtifactBearer::from_test_bytes([31; 32]);
        registrar
            .prepare(0, predecessor.digest_bytes())
            .unwrap()
            .commit();
        let predecessor = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            predecessor,
        )
        .unwrap();
        let source = root.path().join("predecessor-output");
        std::fs::write(&source, b"predecessor-only optional bytes").unwrap();
        upload_one(&predecessor, 0, "outputs.json", &source)
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(match &registrar.authorization_state.read().slots[0] {
                ArtifactAuthorizationSlot::Authorized(_, generation) =>
                    generation.path.join("outputs.json"),
                _ => panic!("predecessor must be admitted"),
            })
            .unwrap(),
            b"predecessor-only optional bytes"
        );

        let successor = ArtifactBearer::from_test_bytes([32; 32]);
        registrar
            .replace(0, successor.digest_bytes())
            .unwrap()
            .commit();
        let successor = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            successor,
        )
        .unwrap();
        assert!(
            post_done(&predecessor, 0).await.is_err(),
            "old bearer really is revoked"
        );
        let source = root.path().join("successor");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("records.jsonl"), b"successor records\n").unwrap();
        ship_worker_group_artifacts(
            &successor,
            0,
            &source,
            &["records.jsonl".to_owned(), "outputs.json".to_owned()],
        )
        .await
        .unwrap();
        server
            .wait_for_worker_groups([0], std::time::Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
            b"successor records\n"
        );
        server.shutdown().await.unwrap();
        assert!(
            !landing.join("worker-group-0/outputs.json").exists(),
            "successor DONE accepted a predecessor-only optional artifact"
        );
    }

    /// Authentication at request start cannot authorize a delayed writer to
    /// publish predecessor bytes after the successor's upload and DONE.
    #[cfg(feature = "test-util")]
    #[tokio::test]
    async fn replacement_artifact_custody_rejects_delayed_predecessor_writer() {
        use http_body_util::{BodyExt, StreamBody};
        use hyper::body::Frame;

        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from(["records.jsonl".to_owned(), "outputs.json".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let predecessor = ArtifactBearer::from_test_bytes([41; 32]);
        registrar
            .prepare(0, predecessor.digest_bytes())
            .unwrap()
            .commit();
        let predecessor = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            predecessor,
        )
        .unwrap();
        let (chunks, stream) = mpsc::channel::<std::result::Result<Frame<Bytes>, io::Error>>(1);
        let request = predecessor
            .request(
                "POST",
                "/worker-group/0/artifact/outputs.json",
                StreamBody::new(receiver_stream(stream)),
            )
            .unwrap();
        let pending = tokio::spawn(async move {
            let response = predecessor
                .connect_and_send(request, "delayed predecessor")
                .await
                .unwrap();
            let status = response.status();
            response.into_body().collect().await.unwrap();
            status
        });
        chunks
            .send(Ok(Frame::data(Bytes::from_static(
                b"delayed predecessor bytes",
            ))))
            .await
            .unwrap();
        // This signal comes from the actual authenticated handler/writer, not
        // a sleep or a guess that the request has reached the controller.
        server.task_monitor.wait_for_upload_writer().await;
        let successor = ArtifactBearer::from_test_bytes([42; 32]);
        registrar
            .replace(0, successor.digest_bytes())
            .unwrap()
            .commit();
        let successor = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            successor,
        )
        .unwrap();
        let source = root.path().join("successor");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("records.jsonl"), b"successor records\n").unwrap();
        ship_worker_group_artifacts(&successor, 0, &source, &["records.jsonl".to_owned()])
            .await
            .unwrap();
        server
            .wait_for_worker_groups([0], std::time::Duration::from_secs(5))
            .await
            .unwrap();
        drop(chunks);
        let predecessor_status = pending.await.unwrap();
        let contamination = std::fs::read(landing.join("worker-group-0/outputs.json")).ok();
        server.shutdown().await.unwrap();
        assert!(
            !predecessor_status.is_success() && contamination.is_none(),
            "delayed predecessor committed after successor DONE: status={predecessor_status}, bytes={contamination:?}"
        );
    }

    #[tokio::test]
    async fn http_preterminal_done_replacement_and_same_attempt_retries_select_exact_files() {
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        std::fs::create_dir_all(landing.join("worker-group-0")).unwrap();
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from(["records.jsonl".to_owned(), "outputs.json".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let bearer = ArtifactBearer::from_test_bytes([51; 32]);
        registrar
            .prepare(0, bearer.digest_bytes())
            .unwrap()
            .commit();
        let old = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            bearer,
        )
        .unwrap();
        let source = root.path().join("file");
        std::fs::write(&source, b"preterminal old optional").unwrap();
        upload_one(&old, 0, "outputs.json", &source).await.unwrap();
        post_done(&old, 0).await.unwrap();
        post_done(&old, 0).await.unwrap();
        assert!(server.state.done.borrow().contains(&0));
        let bearer = ArtifactBearer::from_test_bytes([52; 32]);
        registrar
            .replace(0, bearer.digest_bytes())
            .unwrap()
            .commit();
        assert!(
            !server.state.done.borrow().contains(&0),
            "old DONE must not certify a successor"
        );
        assert!(post_done(&old, 0).await.is_err());
        let new = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            bearer,
        )
        .unwrap();
        std::fs::write(&source, b"exact successor records").unwrap();
        upload_one(&new, 0, "records.jsonl", &source).await.unwrap();
        upload_one(&new, 0, "records.jsonl", &source).await.unwrap();
        post_done(&new, 0).await.unwrap();
        post_done(&new, 0).await.unwrap();
        server
            .wait_for_worker_groups([0], std::time::Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
            b"exact successor records"
        );
        assert!(!landing.join("worker-group-0/outputs.json").exists());
        assert!(
            upload_one(&new, 0, "records.jsonl", &source).await.is_err(),
            "sealed bytes cannot change"
        );
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn replacement_artifact_custody_never_revives_a_committed_bearer() {
        async fn done_status(client: &ArtifactChannelClient) -> StatusCode {
            let request = client
                .request(
                    "POST",
                    "/worker-group/0/done",
                    http_body_util::Empty::<Bytes>::new(),
                )
                .unwrap();
            client
                .connect_and_send(request, "custody refusal")
                .await
                .unwrap()
                .status()
        }
        let root = tempfile::tempdir().unwrap();
        let landing = root.path().join("landing");
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            landing.clone(),
            HashSet::from(["records.jsonl".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let registrar = server.registrar();
        let a = ArtifactBearer::from_test_bytes([61; 32]);
        let a_digest = a.digest_bytes();
        registrar.prepare(0, a_digest).unwrap().commit();
        let a = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            a,
        )
        .unwrap();
        post_done(&a, 0).await.unwrap();
        assert!(registrar.replace(0, a_digest).is_err());
        assert_eq!(
            done_status(&a).await,
            StatusCode::UNAUTHORIZED,
            "failed replacement cannot leave predecessor HTTP authority live"
        );
        assert!(!server.state.done.borrow().contains(&0));
        assert!(registrar.prepare(0, a_digest).is_err());
        let b = ArtifactBearer::from_test_bytes([62; 32]);
        registrar.prepare(0, b.digest_bytes()).unwrap().commit();
        let b = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            b,
        )
        .unwrap();
        let source = root.path().join("file");
        std::fs::write(&source, b"accepted B candidate").unwrap();
        upload_one(&b, 0, "records.jsonl", &source).await.unwrap();
        post_done(&b, 0).await.unwrap();
        assert!(
            registrar.replace(0, a_digest).is_err(),
            "A-to-B-to-A must not revive old authority"
        );
        assert_eq!(done_status(&b).await, StatusCode::UNAUTHORIZED);
        assert!(!server.state.done.borrow().contains(&0));
        let c = ArtifactBearer::from_test_bytes([63; 32]);
        registrar.prepare(0, c.digest_bytes()).unwrap().commit();
        let c = ArtifactChannelClient::new(
            server.local_addr().to_string(),
            registrar.server_config(),
            c,
        )
        .unwrap();
        std::fs::write(&source, b"fresh C candidate").unwrap();
        upload_one(&c, 0, "records.jsonl", &source).await.unwrap();
        post_done(&c, 0).await.unwrap();
        post_done(&c, 0).await.unwrap();
        server
            .wait_for_worker_groups([0], std::time::Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
            b"fresh C candidate"
        );
        assert_eq!(done_status(&a).await, StatusCode::UNAUTHORIZED);
        server.shutdown().await.unwrap();
    }

    #[test]
    fn worker_group_done_set_is_matched_by_identity_not_by_count() {
        let done: HashSet<u32> = [1].into_iter().collect();
        assert!(!all_worker_groups_done(&done, &[0]));
        assert_eq!(missing_worker_groups(&done, &[0]), vec![0]);
        let done: HashSet<u32> = [0, 1].into_iter().collect();
        assert!(all_worker_groups_done(&done, &[0]));
        assert!(missing_worker_groups(&done, &[0]).is_empty());
    }

    #[test]
    fn telemetry_artifacts_extend_shipping_selection_once_in_stable_order() {
        let artifacts = aiperf_core::protocol::protocol_dto::ArtifactSpec {
            records_path: Some(PathBuf::from("profile_export.jsonl")),
            inputs_path: Some(PathBuf::from("inputs.json")),
            ..Default::default()
        };
        let telemetry = [
            PathBuf::from("gpu_telemetry_export.jsonl"),
            PathBuf::from("server_metrics_export.jsonl"),
            PathBuf::from(".aiperf-server-metrics-parquet-wire.jsonl"),
            PathBuf::from("profile_export_network_latency.jsonl"),
            PathBuf::from("gpu_telemetry_export.jsonl"),
        ];

        assert_eq!(
            shippable_relatives_with_additional(&artifacts, &telemetry).unwrap(),
            vec![
                "profile_export.jsonl",
                "inputs.json",
                "gpu_telemetry_export.jsonl",
                "server_metrics_export.jsonl",
                ".aiperf-server-metrics-parquet-wire.jsonl",
                "profile_export_network_latency.jsonl",
            ]
        );
    }

    #[test]
    fn telemetry_shipping_selection_rejects_hostile_paths() {
        let artifacts = aiperf_core::protocol::protocol_dto::ArtifactSpec::default();
        for hostile in [
            PathBuf::from("../escape.jsonl"),
            PathBuf::from("/tmp/escape.jsonl"),
            PathBuf::from("./alias.jsonl"),
        ] {
            assert!(
                shippable_relatives_with_additional(&artifacts, &[hostile]).is_err(),
                "hostile telemetry path must be rejected"
            );
        }
    }

    #[test]
    fn dataset_serve_event_is_debug_level() {
        assert_eq!(DATASET_SERVE_EVENT_LEVEL, tracing::Level::DEBUG);
    }

    #[test]
    fn artifact_channel_secrets_are_redacted() {
        let bearer = ArtifactBearer::from_test_bytes([0xA5; 32]);
        assert_eq!(format!("{bearer:?}"), "ArtifactBearer([REDACTED])");
        let binding =
            RegistrationBinding::new(&[1; 16], &[2], &[3; 16], &[4], Some(bearer.digest_bytes()))
                .expect("registration binding");
        let encoded = rmp_serde::to_vec(&binding).unwrap();
        assert!(!encoded.windows(32).any(|window| window == [0xA5; 32]));
    }

    #[test]
    fn streaming_zstd_round_trips_byte_for_byte() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("source.bin");
        let payload = sample_bytes(CHUNK_SIZE * 5 + 12345);
        std::fs::write(&src, &payload).unwrap();

        let chunks = compress_to_chunks(&src);
        assert!(chunks.len() >= 2, "payload must span multiple chunks");

        let dest = dir.path().join("nested").join("dest.bin");
        let mut sink = DecompressToFile::create(&dest).unwrap();
        assert!(
            part_path_for(&dest).exists(),
            ".part staged during transfer"
        );
        assert!(!dest.exists(), "final file not created until finish()");
        for chunk in &chunks {
            sink.write_chunk(chunk).unwrap();
        }
        sink.finish().unwrap();

        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        assert!(
            !part_path_for(&dest).exists(),
            ".part renamed away on finish"
        );
    }

    #[test]
    fn empty_file_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("empty.bin");
        std::fs::File::create(&src).unwrap();
        let chunks = compress_to_chunks(&src);
        let dest = dir.path().join("empty-out.bin");
        let mut sink = DecompressToFile::create(&dest).unwrap();
        for chunk in &chunks {
            sink.write_chunk(chunk).unwrap();
        }
        sink.finish().unwrap();
        assert!(std::fs::read(&dest).unwrap().is_empty());
    }

    #[test]
    fn path_validation_rejects_traversal_and_unknown() {
        let mut allowed = HashSet::new();
        allowed.insert("profile_export.jsonl".to_owned());
        allowed.insert("inputs.json".to_owned());

        assert!(validate_artifact_relpath("profile_export.jsonl", &allowed).is_ok());
        assert!(validate_artifact_relpath("inputs.json", &allowed).is_ok());

        for bad in [
            "../etc/passwd",
            "/etc/passwd",
            "a/../b",
            "./profile_export.jsonl",
            "profile_export.parquet", // valid shape but not in this run's allowlist
            "",
        ] {
            assert!(
                validate_artifact_relpath(bad, &allowed).is_err(),
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn plain_uncompressed_sink_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("plain.bin");
        let payload = sample_bytes(1000);
        let mut sink = PlainToFile::create(&dest).unwrap();
        sink.write_chunk(&payload[..400]).unwrap();
        sink.write_chunk(&payload[400..]).unwrap();
        sink.finish(None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
    }

    #[test]
    fn truncated_zstd_frame_never_renames_the_part_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("truncated.bin");
        let (tx, rx) = mpsc::channel(2);
        tx.blocking_send(UploadChunk::Data(Bytes::from_static(b"\x28\xb5\x2f\xfd")))
            .unwrap();
        tx.blocking_send(UploadChunk::Complete).unwrap();
        drop(tx);

        assert!(decode_channel_to_file(rx, &dest, true, None).is_err());
        assert!(!dest.exists(), "truncated zstd input must not be published");
    }

    /// The worker-side half of the tokenizer artifact ceiling: the decoded
    /// output is refused once it passes the limit, so a source that grows
    /// between registration and serving cannot be committed.
    #[test]
    fn a_decoded_transfer_past_its_ceiling_is_refused() {
        let directory = tempfile::tempdir().unwrap();

        // Plain (non-zstd) sink.
        let plain_dest = directory.path().join("plain.bin");
        let mut plain = PlainToFile::create(&plain_dest).unwrap();
        plain.set_max_bytes(Some(4));
        plain
            .write_chunk(b"1234")
            .expect("exactly the ceiling is allowed");
        let error = plain
            .write_chunk(b"5")
            .expect_err("one byte past is refused");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
        assert!(
            !plain_dest.exists(),
            "a refused transfer never publishes its final file"
        );

        // zstd sink: the ceiling applies to the DECODED bytes, not the
        // compressed ones.
        let payload = vec![b'x'; 64];
        let compressed = zstd::encode_all(payload.as_slice(), 3).unwrap();
        assert!(
            compressed.len() < payload.len(),
            "the fixture must compress"
        );
        let zstd_dest = directory.path().join("zstd.bin");
        let mut sink = DecompressToFile::create(&zstd_dest).unwrap();
        sink.set_max_bytes(Some(16));
        let error = sink
            .write_chunk(&compressed)
            .expect_err("64 decoded bytes past a 16-byte ceiling is refused");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
        assert!(
            !zstd_dest.exists(),
            "a refused transfer never publishes its final file"
        );
    }

    /// A sink with no ceiling (every dataset transfer) is unaffected.
    #[test]
    fn an_unbounded_transfer_has_no_ceiling() {
        let directory = tempfile::tempdir().unwrap();
        let dest = directory.path().join("unbounded.bin");
        let mut plain = PlainToFile::create(&dest).unwrap();
        plain.set_max_bytes(None);
        plain.write_chunk(&vec![b'x'; 4096]).unwrap();
        plain.finish(None).expect("an unbounded transfer commits");
        assert_eq!(std::fs::metadata(&dest).unwrap().len(), 4096);
    }

    #[test]
    fn dataset_relname_validation_rejects_traversal() {
        assert!(validate_shipped_relname("shard-000.jsonl").is_ok());
        assert!(validate_shipped_relname("sub/deep.json").is_ok());
        for bad in ["", "../x", "a/../b", "/etc/passwd", ".", "a//b"] {
            assert!(
                validate_shipped_relname(bad).is_err(),
                "must reject {bad:?}"
            );
        }
    }

    #[test]
    fn tokenizer_bundle_slugs_are_safe_segments_and_never_collide() {
        // A Hub repository id contains `/`, which must not become a path
        // separator in the landing root.
        assert_eq!(
            tokenizer_bundle_slug("meta-llama/Llama-3.1-8B"),
            "meta-llama%2FLlama-3.1-8B"
        );
        assert_eq!(tokenizer_bundle_slug("gpt2"), "gpt2");
        // Distinct authored names must never share a landing directory.
        let names = [
            "a/b", "a%2Fb", "a b", "a_b", "a.b", "a-b", "a.b/c", "a.b%2Fc",
        ];
        let slugs = names.map(tokenizer_bundle_slug).to_vec();
        let unique: std::collections::HashSet<&String> = slugs.iter().collect();
        assert_eq!(unique.len(), slugs.len(), "slugs must be injective");
        for slug in &slugs {
            assert!(
                !slug.contains('/') && !slug.contains('\\') && !slug.contains(".."),
                "slug {slug:?} must be a single safe path segment"
            );
        }
    }

    /// The hub cache layout `hf-hub` actually writes: `snapshots/<commit>/<file>`
    /// is a **symlink** into the sibling `blobs/` directory, not a regular file.
    /// A regular-file-only enumerator would register nothing here and the
    /// default `main` revision would ship no bundle at all.
    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_follows_hub_cache_blob_symlinks() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let model = cache.path().join("models--meta-llama--Llama-3.1-8B");
        let blobs = model.join("blobs");
        let snapshot = model.join("snapshots").join("0123456789abcdef");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let tokenizer_blob = blobs.join("etag-tokenizer");
        std::fs::write(&tokenizer_blob, b"{\"model\":{}}").unwrap();
        symlink(
            "../../blobs/etag-tokenizer",
            snapshot.join("tokenizer.json"),
        )
        .unwrap();
        symlink(
            "../../blobs/etag-tokenizer",
            snapshot.join("tokenizer_config.json"),
        )
        .unwrap();
        // A symlink that escapes the model cache's blobs directory is refused.
        let outside = cache.path().join("outside.json");
        std::fs::write(&outside, b"secret").unwrap();
        symlink(&outside, snapshot.join("special_tokens_map.json")).unwrap();

        let files = tokenizer_bundle_files(&snapshot).expect("the hub layout is servable");
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            vec![
                "tokenizer.json".to_owned(),
                "tokenizer_config.json".to_owned()
            ],
            "the escaping symlink is skipped, not served"
        );
        for source in files.values() {
            assert_eq!(
                std::fs::canonicalize(source).unwrap(),
                std::fs::canonicalize(&tokenizer_blob).unwrap(),
                "the blob path is served under the flat artifact name"
            );
        }
    }

    /// The cache's deduplicated layout: the per-model `blobs/<etag>` entry is
    /// itself a symlink into the hub cache's shared `blobs/<xx>/<sha>` store,
    /// which sits beside the `models--*` directory, so that shared store is
    /// accepted as a blob root and `tokenizer.json` ships with the bundle.
    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_follows_the_shared_deduplicated_blob_store() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let model = cache.path().join("models--openai--gpt-oss-120b");
        let model_blobs = model.join("blobs");
        let shared_blobs = cache.path().join("blobs").join("c5");
        let snapshot = model.join("snapshots").join("0123456789abcdef");
        std::fs::create_dir_all(&model_blobs).unwrap();
        std::fs::create_dir_all(&shared_blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let shared =
            shared_blobs.join("c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6");
        std::fs::write(&shared, b"{\"model\":{}}").unwrap();
        // `blobs/<etag>` is a link into the shared store...
        symlink(
            "../../blobs/c5/c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6",
            model_blobs.join("etag-tokenizer"),
        )
        .unwrap();
        // ...and the snapshot link points at that entry.
        symlink(
            "../../blobs/etag-tokenizer",
            snapshot.join("tokenizer.json"),
        )
        .unwrap();
        // A flat-layout sibling keeps being served from this model's own blobs.
        let flat_blob = model_blobs.join("flat-config");
        std::fs::write(&flat_blob, b"{}").unwrap();
        symlink("../../blobs/flat-config", snapshot.join("config.json")).unwrap();
        // Anything resolving outside the cache is still refused.
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.json");
        std::fs::write(&secret, b"secret").unwrap();
        symlink(&secret, snapshot.join("special_tokens_map.json")).unwrap();
        // The widened root is the hub's `blobs/`, not the hub directory itself:
        // a link to a hub-level file outside every blob store is refused.
        let hub_file = cache.path().join("version.txt");
        std::fs::write(&hub_file, b"1").unwrap();
        symlink(&hub_file, snapshot.join("generation_config.json")).unwrap();

        let files = tokenizer_bundle_files(&snapshot).expect("both cache layouts are servable");
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            vec!["config.json".to_owned(), "tokenizer.json".to_owned()],
            "the shared-store blob and the flat blob are served; the escaping link and the \
             hub-level file outside the blob stores are not"
        );
        assert_eq!(
            std::fs::canonicalize(&files["tokenizer.json"]).unwrap(),
            std::fs::canonicalize(&shared).unwrap(),
            "the deduplicated artifact is served from the shared store"
        );
    }

    /// The hub cache root may itself be reached through symlinks: an overlay
    /// that materializes only the `models--*` directories (the shape an
    /// environment sharing a read-only cache uses) has no lexical `blobs/`
    /// entry of its own. The shared store must be located beside the canonical
    /// model directory — the namespace the snapshot links' canonical targets
    /// live in — or the bundle ships without `tokenizer.json` and every worker
    /// group fails at preparation with "failed to load local tokenizer ... No
    /// such file". This fixture reproduces the actual gpt-oss-120b cache: the
    /// tokenizer's blob is deduplicated into the hub-level store while every
    /// other artifact is a flat model-local file.
    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_follows_the_shared_store_through_a_symlinked_hub_root() {
        use std::os::unix::fs::symlink;

        let real = tempfile::tempdir().unwrap();
        let hub = real.path().join("hub");
        let model = hub.join("models--openai--gpt-oss-120b");
        let model_blobs = model.join("blobs");
        let shared_blobs = hub.join("blobs").join("c5");
        let snapshot = model
            .join("snapshots")
            .join("b5c939de8f754692c1647ca79fbf85e8c1e70f8a");
        std::fs::create_dir_all(&model_blobs).unwrap();
        std::fs::create_dir_all(&shared_blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let shared =
            shared_blobs.join("c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6");
        std::fs::write(&shared, b"{\"model\":{}}").unwrap();
        // `blobs/<etag>` is a link into the shared store...
        symlink(
            "../../blobs/c5/c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6",
            model_blobs.join("0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"),
        )
        .unwrap();
        // ...and the snapshot link points at that entry.
        symlink(
            "../../blobs/0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
            snapshot.join("tokenizer.json"),
        )
        .unwrap();
        // A flat-layout sibling keeps being served from this model's own blobs.
        let flat_blob = model_blobs.join("flat-config");
        std::fs::write(&flat_blob, b"{}").unwrap();
        symlink("../../blobs/flat-config", snapshot.join("config.json")).unwrap();
        // The no-follow boundary is unchanged: a link resolving outside every
        // canonical store is still refused through the overlay.
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.json");
        std::fs::write(&secret, b"secret").unwrap();
        symlink(&secret, snapshot.join("special_tokens_map.json")).unwrap();

        // The overlay hub root materializes only the model directory; it has
        // no `blobs/` entry of its own, so the lexical hub cannot locate the
        // shared store.
        let overlay = tempfile::tempdir().unwrap();
        symlink(&model, overlay.path().join("models--openai--gpt-oss-120b")).unwrap();
        let overlay_snapshot = overlay
            .path()
            .join("models--openai--gpt-oss-120b")
            .join("snapshots")
            .join("b5c939de8f754692c1647ca79fbf85e8c1e70f8a");

        let files = tokenizer_bundle_files(&overlay_snapshot)
            .expect("the overlay must not hide the canonical shared store");
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            vec!["config.json".to_owned(), "tokenizer.json".to_owned()],
            "the deduplicated tokenizer is served through the overlay; the escaping link is not"
        );
        assert_eq!(
            std::fs::canonicalize(&files["tokenizer.json"]).unwrap(),
            std::fs::canonicalize(&shared).unwrap(),
            "the deduplicated artifact is served from the canonical shared store"
        );
    }

    /// The `models--*` gate holds in the canonical namespace too: an overlay
    /// entry named like a hub model that resolves to a differently named
    /// directory must not inherit the shared store beside the target — the
    /// widened root applies only to layouts the cache actually produces. The
    /// model's own `blobs/` keep serving: the gate withholds only the shared
    /// store, never the flat layout.
    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_withholds_the_shared_root_from_a_renamed_model_symlink() {
        use std::os::unix::fs::symlink;

        let real = tempfile::tempdir().unwrap();
        let hub = real.path().join("hub");
        let renamed = hub.join("renamed-model");
        let model_blobs = renamed.join("blobs");
        let shared_blobs = hub.join("blobs").join("c5");
        let snapshot = renamed.join("snapshots").join("0123456789abcdef");
        std::fs::create_dir_all(&model_blobs).unwrap();
        std::fs::create_dir_all(&shared_blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let shared =
            shared_blobs.join("c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6");
        std::fs::write(&shared, b"{\"model\":{}}").unwrap();
        symlink(
            "../../blobs/c5/c55846686d68918bb333fea55bb0c66fba7ff4aa4b2c3f34145a521ddf4050c6",
            model_blobs.join("etag-tokenizer"),
        )
        .unwrap();
        symlink(
            "../../blobs/etag-tokenizer",
            snapshot.join("tokenizer.json"),
        )
        .unwrap();
        let flat_blob = model_blobs.join("flat-config");
        std::fs::write(&flat_blob, b"{}").unwrap();
        symlink("../../blobs/flat-config", snapshot.join("config.json")).unwrap();

        // The overlay entry wears a hub-model name but resolves to a
        // differently named directory.
        let overlay = tempfile::tempdir().unwrap();
        symlink(
            &renamed,
            overlay.path().join("models--openai--gpt-oss-120b"),
        )
        .unwrap();
        let overlay_snapshot = overlay
            .path()
            .join("models--openai--gpt-oss-120b")
            .join("snapshots")
            .join("0123456789abcdef");

        let files = tokenizer_bundle_files(&overlay_snapshot)
            .expect("the model-local flat blob remains servable");
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            vec!["config.json".to_owned()],
            "the renamed model keeps its own blobs but is withheld the shared store"
        );
    }

    /// The shared store is only a root for a real hub-cache model directory.
    /// A resolved directory that merely sits beside a `blobs/` tree must not
    /// inherit it, or the widened root would apply to layouts the cache never
    /// produces.
    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_withholds_the_shared_root_from_a_non_hub_directory() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let shared_blobs = cache.path().join("blobs");
        let resolved = cache.path().join("resolved-tokenizer");
        let snapshot = resolved.join("snapshots").join("0123456789abcdef");
        std::fs::create_dir_all(&shared_blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let blob = shared_blobs.join("tokenizer.json");
        std::fs::write(&blob, b"{\"model\":{}}").unwrap();
        symlink(
            "../../../blobs/tokenizer.json",
            snapshot.join("tokenizer.json"),
        )
        .unwrap();

        let error = tokenizer_bundle_files(&snapshot)
            .expect_err("a non-hub directory must not borrow the hub-level blob store");
        assert!(
            format!("{error:#}").contains("holds no shippable tokenizer artifact"),
            "the refusal names the empty artifact set: {error:#}"
        );
    }

    /// A pinned-revision resolution writes real files into a commit-keyed
    /// directory (no `snapshots/`/`blobs/` layout); those are served directly.
    #[test]
    fn tokenizer_bundle_files_serves_regular_files_from_a_pinned_directory() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
        let files = tokenizer_bundle_files(directory.path()).expect("a regular file is servable");
        assert_eq!(
            files.get("tokenizer.json"),
            Some(&std::fs::canonicalize(directory.path().join("tokenizer.json")).unwrap()),
            "the registered source is the canonical path, so serving can re-check it"
        );
    }

    #[cfg(unix)]
    #[test]
    fn tokenizer_bundle_files_refuses_an_unservable_model_config() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), b"{}").unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.json");
        std::fs::write(&secret, b"secret").unwrap();
        symlink(&secret, directory.path().join("config.json")).unwrap();

        let error = tokenizer_bundle_files(directory.path())
            .expect_err("a present model config must not be silently dropped");
        assert!(
            format!("{error:#}").contains("required tokenizer model config"),
            "{error:#}"
        );
    }

    #[test]
    fn tokenizer_bundle_validation_rejects_unsafe_manifests() {
        let files = vec![
            "tokenizer.json".to_owned(),
            "tokenizer_config.json".to_owned(),
        ];
        assert!(validate_tokenizer_bundle("gpt2", &files).is_ok());
        assert!(validate_tokenizer_bundle("", &files).is_err());
        assert!(validate_tokenizer_bundle("bad\nname", &files).is_err());
        // `.` and `..` would make the landing destination the landing root or
        // its parent, which `land_tokenizer_bundle` clears recursively.
        assert!(
            validate_tokenizer_bundle(".", &files).is_err(),
            "a dot name must be refused"
        );
        assert!(
            validate_tokenizer_bundle("..", &files).is_err(),
            "a dot-dot name must be refused"
        );
        assert!(validate_tokenizer_bundle("gpt2", &[]).is_err());
        assert!(
            validate_tokenizer_bundle("gpt2", &["../escape.json".to_owned()]).is_err(),
            "a traversal file name must be refused"
        );
        assert!(
            validate_tokenizer_bundle(
                "gpt2",
                &["tokenizer.json".to_owned(), "tokenizer.json".to_owned()]
            )
            .is_err(),
            "a duplicate file name must be refused"
        );
    }

    #[test]
    fn tokenizer_file_request_encodes_the_name_and_file() {
        assert_eq!(
            tokenizer_file_request_path("meta-llama/Llama-3.1-8B", "tokenizer.json"),
            "/tokenizer-file?name=meta%2Dllama%2FLlama%2D3%2E1%2D8B&file=tokenizer%2Ejson"
        );
    }

    #[test]
    fn tokenizer_bundle_manifest_rejects_unknown_fields() {
        let manifest = TokenizerBundleManifest {
            bundles: BTreeMap::from([("gpt2".to_owned(), vec!["tokenizer.json".to_owned()])]),
        };
        let encoded = serde_json::to_vec(&manifest).unwrap();
        assert_eq!(
            serde_json::from_slice::<TokenizerBundleManifest>(&encoded).unwrap(),
            manifest
        );
        assert!(
            serde_json::from_slice::<TokenizerBundleManifest>(br#"{"bundles":{},"extra":1}"#)
                .is_err(),
            "a strict control-input manifest must refuse unknown fields"
        );
    }

    mod tokenizer_bundle_plane {
        use super::*;

        /// Start an artifact server with `tokenizers` registered and return a
        /// worker-group client for it, plus the tempdir that owns both.
        async fn serve_tokenizers(
            tokenizers: HashMap<String, TokenizerBundleFiles>,
        ) -> (
            tempfile::TempDir,
            ArtifactUploadServer,
            ArtifactChannelClient,
        ) {
            let temporary = tempfile::tempdir().unwrap();
            let server = ArtifactUploadServer::start_with_dataset_plan_on_listener(
                ArtifactTlsIdentity::generate().unwrap(),
                std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
                temporary.path().join("controller-temp"),
                HashSet::new(),
                HashMap::new(),
                None,
                tokenizers,
                1,
            )
            .await
            .unwrap();
            let bearer = ArtifactBearer::from_test_bytes([0xD5; 32]);
            let registrar = server.registrar();
            registrar
                .prepare(0, bearer.digest_bytes())
                .unwrap()
                .commit();
            let client = ArtifactChannelClient::new(
                server.local_addr().to_string(),
                registrar.server_config(),
                bearer,
            )
            .unwrap();
            (temporary, server, client)
        }

        /// One real tokenizer artifact registered under `name`, returned with
        /// the tempdir that owns it.
        fn one_file_bundle() -> (tempfile::TempDir, TokenizerBundleFiles) {
            let temporary = tempfile::tempdir().unwrap();
            let snapshot = temporary.path().join("snapshot");
            std::fs::create_dir(&snapshot).unwrap();
            std::fs::write(snapshot.join("tokenizer.json"), b"{\"model\":{}}").unwrap();
            let registered = tokenizer_bundle_files(&snapshot).unwrap();
            (temporary, registered)
        }

        /// The bounded manifest read. A manifest larger than the 1 MiB ceiling
        /// must fail with the reading context, not be buffered whole.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn an_oversized_manifest_is_refused_by_the_bounded_read() {
            let (owner, registered) = one_file_bundle();
            let source = registered.get("tokenizer.json").cloned().unwrap();
            // Enough names that the serialized manifest exceeds 1 MiB.
            let mut files = TokenizerBundleFiles::new();
            for index in 0..80_000 {
                files.insert(format!("tokenizer-{index:06}.json"), source.clone());
            }
            let (_temporary, server, client) =
                serve_tokenizers(HashMap::from([("gpt2".to_owned(), files)])).await;

            let error = fetch_tokenizer_bundle_manifest(&client)
                .await
                .expect_err("an oversized manifest must be refused");
            assert!(
                format!("{error:#}").contains("reading tokenizer manifest body"),
                "the bounded read must name the stage it failed at: {error:#}"
            );

            server.shutdown().await.unwrap();
            drop(owner);
        }

        /// A failed landing leaves no completed bundle, and the next attempt
        /// clears the staging directory before re-fetching. This is the
        /// invariant the retry loop and the attempt deadline rely on.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_failed_landing_cleans_staging_before_the_next_attempt() {
            let (owner, registered) = one_file_bundle();
            let (_temporary, server, client) =
                serve_tokenizers(HashMap::from([("gpt2".to_owned(), registered)])).await;
            let landing_owner = Arc::new(tempfile::tempdir_in(owner.path()).unwrap());
            let landing = landing_owner.path().to_owned();
            let slug = tokenizer_bundle_slug("gpt2");
            let destination = landing.join(&slug);

            // `absent.json` is not registered, so the second file 404s after the
            // first has already streamed into staging.
            let error = land_tokenizer_bundle(
                &client,
                "gpt2",
                &["tokenizer.json".to_owned(), "absent.json".to_owned()],
                Arc::clone(&landing_owner),
            )
            .await
            .expect_err("an unregistered file must fail the landing");
            assert!(
                format!("{error:#}").contains("absent.json"),
                "the error must name the file that failed: {error:#}"
            );
            assert!(
                !destination.exists(),
                "a failed attempt must not publish a bundle directory"
            );
            assert!(
                !destination.join(".ready").exists(),
                "a failed attempt must not publish a ready sentinel"
            );
            assert!(
                std::fs::read_dir(&landing).unwrap().next().is_none(),
                "a failed attempt must clean its staging directory immediately"
            );

            // The next attempt clears staging and completes.
            let landed = land_tokenizer_bundle(
                &client,
                "gpt2",
                &["tokenizer.json".to_owned()],
                Arc::clone(&landing_owner),
            )
            .await
            .expect("the retry lands the bundle");
            assert_eq!(landed, destination);
            assert!(destination.join(".ready").is_file());
            assert!(
                std::fs::read_dir(&landing).unwrap().count() == 1,
                "only the completed bundle remains"
            );
            assert!(
                !destination.join("absent.json").exists(),
                "the failed attempt's partial file is not carried into the bundle"
            );

            server.shutdown().await.unwrap();
        }

        #[test]
        fn cancelled_queued_writer_retains_staging_until_its_last_access() {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(1)
                .enable_all()
                .build()
                .unwrap();
            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let blocker = runtime.spawn_blocking(move || {
                entered_tx.send(()).unwrap();
                let _ = release_rx.recv();
            });
            entered_rx.recv().unwrap();
            let landing = Arc::new(tempfile::tempdir().unwrap());
            let root_path = landing.path().to_owned();
            let directory = tempfile::tempdir_in(landing.path()).unwrap();
            let staging_path = directory.path().to_owned();
            let owner = Arc::new(TokenizerStaging {
                directory,
                _landing: landing,
            });
            let (tx, rx) = mpsc::channel(1);
            let writer = {
                let _entered = runtime.enter();
                start_shipped_file_writer(
                    rx,
                    staging_path.join("tokenizer.json"),
                    false,
                    None,
                    owner,
                )
            };
            // The async receiver was cancelled while its writer is still queued.
            drop(tx);
            assert!(staging_path.is_dir(), "queued writer must own staging");
            release_tx.send(()).unwrap();
            runtime.block_on(async {
                blocker.await.unwrap();
                assert!(writer.await.unwrap().is_err());
            });
            assert!(!staging_path.exists());
            assert!(
                !root_path.exists(),
                "no writer may recreate a removed landing root"
            );
        }

        #[tokio::test]
        async fn cancelling_a_bundle_fetch_removes_its_staging_directory() {
            let (owner, registered) = one_file_bundle();
            let (_temporary, server, client) =
                serve_tokenizers(HashMap::from([("gpt2".to_owned(), registered)])).await;
            let landing_owner = Arc::new(tempfile::tempdir_in(owner.path()).unwrap());
            let landing = landing_owner.path().to_owned();
            let files = ["tokenizer.json".to_owned()];
            let mut fetch = Box::pin(land_tokenizer_bundle(
                &client,
                "gpt2",
                &files,
                Arc::clone(&landing_owner),
            ));
            assert!(futures::poll!(&mut fetch).is_pending());
            assert_eq!(std::fs::read_dir(&landing).unwrap().count(), 1);
            drop(fetch);
            assert_eq!(std::fs::read_dir(&landing).unwrap().count(), 0);
            server.shutdown().await.unwrap();
        }

        /// The controller refuses to serve a registered source that no longer
        /// resolves to itself, so a replacement between enumeration and serving
        /// cannot stream something the controller never vetted.
        #[cfg(unix)]
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn serving_refuses_a_source_that_no_longer_resolves_to_itself() {
            let (owner, registered) = one_file_bundle();
            let source = registered.get("tokenizer.json").cloned().unwrap();
            let (_temporary, server, client) =
                serve_tokenizers(HashMap::from([("gpt2".to_owned(), registered)])).await;

            // Replace the registered file with a symlink pointing elsewhere.
            let elsewhere = owner.path().join("elsewhere.json");
            std::fs::write(&elsewhere, b"not the registered artifact").unwrap();
            std::fs::remove_file(&source).unwrap();
            std::os::unix::fs::symlink(&elsewhere, &source).unwrap();

            let error = fetch_shipped_file(
                &client,
                &tokenizer_file_request_path("gpt2", "tokenizer.json"),
                "tokenizer",
                "tokenizer file",
                &owner.path().join("landed"),
                Some(MAX_TOKENIZER_ARTIFACT_BYTES),
                (),
            )
            .await
            .expect_err("a replaced source must be refused");
            assert!(
                format!("{error:#}").contains("HTTP 409"),
                "the controller must answer CONFLICT: {error:#}"
            );

            server.shutdown().await.unwrap();
        }

        /// The controller-side half of the ceiling: the compressor counts the
        /// source bytes it actually reads and stops with `InvalidData`, cutting
        /// the body off so the worker's decoder fails instead of committing an
        /// oversized artifact. The fixture is incompressible so the compressed
        /// stream really does pass the limit.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_controller_stops_serving_a_source_past_the_ceiling() {
            let owner = tempfile::tempdir().unwrap();
            let oversized = owner.path().join("oversized.bin");
            std::fs::write(
                &oversized,
                sample_bytes(MAX_TOKENIZER_ARTIFACT_BYTES as usize + 1024 * 1024),
            )
            .unwrap();
            let (_temporary, server, client) = serve_tokenizers(HashMap::from([(
                "gpt2".to_owned(),
                TokenizerBundleFiles::from([("tokenizer.json".to_owned(), oversized.clone())]),
            )]))
            .await;

            let error = fetch_shipped_file(
                &client,
                &tokenizer_file_request_path("gpt2", "tokenizer.json"),
                "tokenizer",
                "tokenizer file",
                &owner.path().join("landed"),
                Some(MAX_TOKENIZER_ARTIFACT_BYTES),
                (),
            )
            .await
            .expect_err("a source past the ceiling must not be served to completion");
            assert!(
                !owner.path().join("landed").exists(),
                "the truncated transfer must not be published: {error:#}"
            );

            server.shutdown().await.unwrap();
        }

        /// The full controller→worker tokenizer bundle path over the real
        /// authenticated TLS artifact plane: the controller registers a
        /// resolved snapshot directory, the worker group fetches the manifest,
        /// lands every file crash-atomically, and reads back the exact bytes.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn controller_serves_and_worker_lands_the_resolved_tokenizer_bundle() {
            let temporary = tempfile::tempdir().unwrap();
            let snapshot = temporary.path().join("snapshot");
            std::fs::create_dir(&snapshot).unwrap();
            let tokenizer_json = sample_bytes(4096);
            std::fs::write(snapshot.join("tokenizer.json"), &tokenizer_json).unwrap();
            std::fs::write(snapshot.join("tokenizer_config.json"), b"{}").unwrap();
            // A file outside the documented artifact predicate is never served.
            std::fs::write(snapshot.join("README.md"), b"not a tokenizer artifact").unwrap();

            let registered = tokenizer_bundle_files(&snapshot).unwrap();
            assert_eq!(
                registered.keys().cloned().collect::<Vec<_>>(),
                vec![
                    "tokenizer.json".to_owned(),
                    "tokenizer_config.json".to_owned()
                ]
            );
            let server = ArtifactUploadServer::start_with_dataset_plan_on_listener(
                ArtifactTlsIdentity::generate().unwrap(),
                std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
                temporary.path().join("controller-temp"),
                HashSet::new(),
                HashMap::new(),
                None,
                HashMap::from([("meta-llama/Llama-3.1-8B".to_owned(), registered)]),
                1,
            )
            .await
            .unwrap();
            let bearer = ArtifactBearer::from_test_bytes([0xD2; 32]);
            let registrar = server.registrar();
            registrar
                .prepare(0, bearer.digest_bytes())
                .unwrap()
                .commit();
            let client = ArtifactChannelClient::new(
                server.local_addr().to_string(),
                registrar.server_config(),
                bearer,
            )
            .unwrap();

            let manifest = fetch_tokenizer_bundle_manifest(&client)
                .await
                .unwrap()
                .expect("the controller registered a bundle");
            assert_eq!(
                manifest.bundles.get("meta-llama/Llama-3.1-8B"),
                Some(&vec![
                    "tokenizer.json".to_owned(),
                    "tokenizer_config.json".to_owned()
                ])
            );

            let landing_owner = Arc::new(tempfile::tempdir_in(temporary.path()).unwrap());
            let landing = landing_owner.path().to_owned();
            let files = manifest.bundles.get("meta-llama/Llama-3.1-8B").unwrap();
            let directory = land_tokenizer_bundle(
                &client,
                "meta-llama/Llama-3.1-8B",
                files,
                Arc::clone(&landing_owner),
            )
            .await
            .unwrap();
            assert_eq!(
                directory,
                landing.join("meta-llama%2FLlama-3.1-8B"),
                "the landed directory is a single safe slug segment"
            );
            assert_eq!(
                std::fs::read(directory.join("tokenizer.json")).unwrap(),
                tokenizer_json
            );
            assert_eq!(
                std::fs::read(directory.join("tokenizer_config.json")).unwrap(),
                b"{}"
            );
            assert!(directory.join(".ready").is_file());
            assert!(!directory.join("README.md").exists());
            assert!(
                !landing.join("meta-llama%2FLlama-3.1-8B.tmp").exists(),
                "the staging directory is renamed, never left behind"
            );

            // A second landing reuses the completed bundle without a fetch.
            let reused = land_tokenizer_bundle(
                &client,
                "meta-llama/Llama-3.1-8B",
                files,
                Arc::clone(&landing_owner),
            )
            .await
            .unwrap();
            assert_eq!(reused, directory);

            server.shutdown().await.unwrap();
        }

        /// The controller's plain-bind topology (k8s, SLURM) uses
        /// `start_with_dataset_plan`, not the inherited-listener variant. The
        /// plan must be threaded through both, or every real cross-host run
        /// would `404` its tokenizer manifest and silently fall back to the Hub.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_plain_bind_constructor_serves_the_registered_tokenizer_bundle() {
            let temporary = tempfile::tempdir().unwrap();
            let snapshot = temporary.path().join("snapshot");
            std::fs::create_dir(&snapshot).unwrap();
            std::fs::write(snapshot.join("tokenizer.json"), b"{\"model\":{}}").unwrap();
            let registered = tokenizer_bundle_files(&snapshot).unwrap();

            let server = ArtifactUploadServer::start_with_dataset_plan(
                ArtifactTlsIdentity::generate().unwrap(),
                "127.0.0.1:0".parse().unwrap(),
                temporary.path().join("controller-temp"),
                HashSet::new(),
                HashMap::new(),
                None,
                HashMap::from([("gpt2".to_owned(), registered)]),
                1,
            )
            .await
            .unwrap();
            let bearer = ArtifactBearer::from_test_bytes([0xD4; 32]);
            let registrar = server.registrar();
            registrar
                .prepare(0, bearer.digest_bytes())
                .unwrap()
                .commit();
            let client = ArtifactChannelClient::new(
                server.local_addr().to_string(),
                registrar.server_config(),
                bearer,
            )
            .unwrap();

            let manifest = fetch_tokenizer_bundle_manifest(&client)
                .await
                .unwrap()
                .expect("the plain-bind topology serves the registered bundle");
            assert_eq!(
                manifest.bundles.get("gpt2"),
                Some(&vec!["tokenizer.json".to_owned()])
            );
            server.shutdown().await.unwrap();
        }

        /// A controller that registered no bundles answers `404`, which the
        /// worker group treats as "nothing shipped" rather than an error.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn an_unregistered_tokenizer_plane_is_absent_not_an_error() {
            let temporary = tempfile::tempdir().unwrap();
            let server = ArtifactUploadServer::start_with_dataset_plan_on_listener(
                ArtifactTlsIdentity::generate().unwrap(),
                std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
                temporary.path().join("controller-temp"),
                HashSet::new(),
                HashMap::new(),
                None,
                HashMap::new(),
                1,
            )
            .await
            .unwrap();
            let bearer = ArtifactBearer::from_test_bytes([0xD3; 32]);
            let registrar = server.registrar();
            registrar
                .prepare(0, bearer.digest_bytes())
                .unwrap()
                .commit();
            let client = ArtifactChannelClient::new(
                server.local_addr().to_string(),
                registrar.server_config(),
                bearer,
            )
            .unwrap();
            assert!(
                fetch_tokenizer_bundle_manifest(&client)
                    .await
                    .unwrap()
                    .is_none(),
                "no registered bundle is reported as absent"
            );
            server.shutdown().await.unwrap();
        }
    }

    mod artifact_upload_server {
        use super::*;

        #[tokio::test]
        async fn task_monitor_retains_updates_without_subscribers() {
            use futures::FutureExt as _;

            for kind in [
                TestTaskKind::TlsSupervisor,
                TestTaskKind::TlsHandshake,
                TestTaskKind::ApplicationSupervisor,
                TestTaskKind::Connection,
                TestTaskKind::BlockingSupervisor,
                TestTaskKind::UploadWriter,
                TestTaskKind::DatasetCompressor,
                TestTaskKind::Reaper,
            ] {
                let monitor = TestTaskMonitor::new();
                let guard = monitor.enter(kind);
                assert!(
                    monitor.wait_for_at_least(1).now_or_never().is_some(),
                    "monitor must retain the live-task count before subscription"
                );
                if kind == TestTaskKind::UploadWriter {
                    assert!(
                        monitor.wait_for_upload_writer().now_or_never().is_some(),
                        "monitor must retain upload-writer ownership before subscription"
                    );
                }
                drop(guard);
                assert!(
                    monitor.wait_for_idle().now_or_never().is_some(),
                    "dropping the last guard must publish idle before subscription"
                );
            }
        }
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
