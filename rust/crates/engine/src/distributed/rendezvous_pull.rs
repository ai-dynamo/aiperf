// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional bounded pull of staged bytes over the shared Velo instance.
//!
//! A node stages a bounded body in the shared instance's local store and hands
//! out a secret-free descriptor. The admitted consumer pulls it over three
//! guarded unary routes — metadata, chunk, release — each authenticated by the
//! admitted-session guard before any lookup, allocation, or work. This is the
//! experiment's engine only: the default push/pinned-TLS paths are untouched,
//! and the built-in `_rv_*` rendezvous handlers stay unregistered on the
//! factory shape this runs on (`install_rendezvous_handlers(false)` plus eager
//! large payloads).
//!
//! Ownership and direction are fixed: the controller owns datasets, a worker
//! owns artifacts. The guard answers admission; this module keeps no session
//! registry of its own.
//!
//! # Bounds
//!
//! Every resource the engine touches is bounded before use: staged bytes and
//! items by [`PullLimits`](crate::distributed::rendezvous_pull::PullLimits), request/reply frames by fixed small ceilings, and
//! chunk replies by the transport's real eager budget minus the guard's
//! framing overhead, checked at send. In-flight work is one outstanding RPC
//! per operation per engine.
//!
//! # Cleanup
//!
//! Cleanup is explicit, on the injected clock: release removes the staged
//! entry at once, a dropped or cancelled pull is reclaimed by the expiry
//! sweep, and teardown drops everything. There is no TTL claim: the sweep is
//! this module's own deadline, not an upstream guarantee.
//!
//! # Ordering
//!
//! One RPC per operation is in flight at a time: the engine's custody spans
//! mint, send, await, and authenticated open, so a slow reply can never be
//! overtaken by a newer same-purpose frame and age out of the guard's replay
//! window. Chunks within a transfer are strictly sequential. Throughput label,
//! truthfully: pull RPCs serialize per operation.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use bytes::{Bytes, BytesMut};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use velo::{Context, Handler, InstanceId, Velo};

use crate::distributed::admitted_session::{AdmittedPayload, AdmittedSessionGuard};
use crate::distributed::join::MemberId;
use crate::distributed::join::mac::MacPurpose;

/// The default chunk size: 64 KiB, far under the transport's eager budget.
const DEFAULT_CHUNK_LEN: usize = 64 * 1024;

/// The largest encoded metadata/release/request frame. The fixed-shape
/// requests and replies are far smaller; the cap exists so nothing allocates
/// on an unbounded length first.
const METADATA_MAX_BYTES: usize = 4096;

/// The largest encoded chunk reply: one chunk plus the frame's own budget.
const CHUNK_REPLY_MAX_BYTES: usize = 64 * 1024 + 4096;

/// The handler names the engine registers. Plain names: these are
/// application routes, not velo system handlers. Public so a test can drive
/// raw frames at a route without the engine's custody path.
pub const HANDLER_METADATA: &str = "c7_pull_metadata";
/// The chunk route; see [`HANDLER_METADATA`].
pub const HANDLER_CHUNK: &str = "c7_pull_chunk";
/// The release route; see [`HANDLER_METADATA`].
pub const HANDLER_RELEASE: &str = "c7_pull_release";

/// Which bounded transfer this is. Direction is fixed: a dataset is owned by
/// the controller and pulled by a worker; an artifact is owned by a worker
/// and pulled by the controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferKind {
    /// Dataset content, controller-owned.
    Dataset,
    /// Produced artifact, worker-owned.
    Artifact,
}

impl TransferKind {
    /// The side that owns (stages and serves) this kind.
    fn owner_is_worker(self) -> bool {
        match self {
            Self::Dataset => false,
            Self::Artifact => true,
        }
    }
}

/// A staged transfer's public descriptor. Secret-free by construction: it
/// carries identity, size, integrity, the exact consumer binding, and the
/// owner route — never credentials or endpoint material.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferDescriptor {
    /// Owner-local transfer identity.
    pub transfer_id: u64,
    /// Dataset or artifact.
    pub kind: TransferKind,
    /// The owner's planned worker group, for the controller's outbound route
    /// on an artifact pull. `None` for a controller-owned dataset.
    pub owner_group: Option<u32>,
    /// Total body size in bytes.
    pub total_len: u64,
    /// Bytes per chunk.
    pub chunk_len: u32,
    /// Number of chunks.
    pub chunk_count: u32,
    /// BLAKE3 of the whole body.
    pub checksum: [u8; 32],
    /// The one consumer admitted to pull it.
    pub consumer: InstanceId,
}

/// The engine's bounds. All of them are enforced before allocation or work.
#[derive(Clone, Copy, Debug)]
pub struct PullLimits {
    /// Total staged bytes across all live transfers.
    pub max_staged_bytes: usize,
    /// Total live transfers.
    pub max_staged_items: usize,
    /// Bytes per chunk, at most `DEFAULT_CHUNK_LEN`.
    pub chunk_len: usize,
    /// Encoded ceiling for metadata, release, and request frames.
    pub metadata_max_bytes: usize,
    /// A staged entry's lifetime until the owner's reaper reclaims it unread.
    ///
    /// This is storage hygiene on the owner's injected clock, not a serve-time
    /// access boundary: the handlers hold no clock (the clock is not `Send`,
    /// and the handler futures must be), so an expired-but-unswept entry is
    /// still served to the admitted consumer. Access control is the guard's —
    /// attributed peer, purpose MAC, and exact consumer binding.
    pub staged_ttl: Duration,
}

impl Default for PullLimits {
    fn default() -> Self {
        Self {
            max_staged_bytes: 64 * 1024 * 1024,
            max_staged_items: 64,
            chunk_len: DEFAULT_CHUNK_LEN,
            metadata_max_bytes: METADATA_MAX_BYTES,
            staged_ttl: Duration::from_secs(300),
        }
    }
}

/// Why the engine refused.
#[derive(Debug, thiserror::Error)]
pub enum PullError {
    /// A limit was exceeded before work or allocation.
    #[error("pull limit: {0}")]
    Limit(String),
    /// The guard rejected the frame or the route.
    #[error("admission: {0}")]
    Admission(String),
    /// The transfer is unknown, released, or expired.
    #[error("transfer not found")]
    NotFound,
    /// This node does not serve the transfer's kind.
    #[error("wrong owner for this transfer kind")]
    WrongOwner,
    /// The admitted peer is not the transfer's consumer.
    #[error("caller is not the transfer's consumer")]
    WrongConsumer,
    /// The descriptor and the owner's record disagree.
    #[error("descriptor mismatch")]
    DescriptorMismatch,
    /// The body failed its checksum after the last chunk.
    #[error("checksum mismatch")]
    Checksum,
    /// The transport call failed.
    #[error("transport: {0}")]
    Transport(String),
    /// The engine is shut down.
    #[error("engine closed")]
    Closed,
}

/// One staged transfer's owner-side record. The body lives in the shared
/// store; this is the bounded metadata plus the consumer binding.
struct StagedTransfer {
    descriptor: TransferDescriptor,
    /// The body in the shared store.
    local_id: u64,
    /// When it was staged, on the injected clock.
    staged_at_ns: i64,
}

/// The state the handlers share. No clock here: the clock is not `Send`, and
/// the handler futures must be — expiry is the reaper's job, off the
/// handlers' path.
struct Inner {
    velo: Arc<Velo>,
    store: Arc<velo::rendezvous::store::DataStore>,
    guard: Arc<AdmittedSessionGuard>,
    limits: PullLimits,
    /// The live transfers. A `Mutex` because there is no lock-free need: the
    /// pull rate is low, and no guard is ever held across an await.
    staged: Mutex<HashMap<u64, StagedTransfer>>,
    staged_bytes: AtomicUsize,
    staged_items: AtomicUsize,
    next_transfer: AtomicU64,
    /// One outstanding RPC per operation: the custody spans mint, send, await,
    /// and authenticated open, so no same-purpose frame can overtake another
    /// and age out of the guard's replay window.
    metadata_rpc: tokio::sync::Mutex<()>,
    chunk_rpc: tokio::sync::Mutex<()>,
    release_rpc: tokio::sync::Mutex<()>,
    closed: AtomicBool,
}

impl Inner {
    /// This engine's owning role: whether its node stages worker-owned
    /// transfers (artifacts) or controller-owned ones (datasets).
    fn serves_worker_owned(&self) -> bool {
        self.guard.worker_group_id().is_some()
    }
}

/// The bounded custom pull engine. One per shared Velo instance.
///
/// The engine's `Drop` tears down what it staged: staged entries are removed
/// from the store and the reaper stops. A dropped engine mid-pull leaves the
/// consumer's call to fail on its own — the in-flight guard state is the
/// guard's, not the engine's.
pub struct PullEngine {
    inner: Arc<Inner>,
    /// The injected clock: staged-at stamps and the expiry sweep. Kept off
    /// `Inner` because it is not `Send`, and the handler futures must be.
    clock: Rc<dyn Clock>,
    /// Prompt wakeup for the reaper: teardown cancels it rather than waiting
    /// out an injected-clock sleep.
    reaper_cancel: RunCancellation,
    /// The reaper's task, so `shutdown` can await its prompt exit.
    reaper: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl Drop for PullEngine {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// A `Send`+`Sync` handle to the engine's shared state, for the hub/plugin
/// side. It exposes the consumer operations and the serving-side descriptor
/// lookup only; staging, the clock, and teardown stay on the owner-local
/// engine, so a cloned handle can never kill the owner.
#[derive(Clone)]
pub struct PullHandle {
    inner: Arc<Inner>,
}

impl PullHandle {
    /// Pull a staged transfer; see [`PullEngine::pull`].
    pub async fn pull(&self, descriptor: &TransferDescriptor) -> Result<Bytes, PullError> {
        self.inner.pull(descriptor).await
    }

    /// Release a staged transfer; see [`PullEngine::release`].
    pub async fn release(&self, descriptor: &TransferDescriptor) -> Result<(), PullError> {
        self.inner.release(descriptor).await
    }

    /// The descriptor staged for this member, when exactly one is live.
    ///
    /// A pure read of the staged registry: no clock, no teardown, no
    /// mutation. Staging never deletes a live entry, so zero matches means
    /// none was published and several mean the host published twice without a
    /// pull — either way the honest answer is None, and the caller routes by
    /// the explicit descriptor instead.
    pub fn staged_descriptor(&self, member: MemberId) -> Option<TransferDescriptor> {
        let peer = self.inner.guard.peer(member)?;
        let staged = self.inner.staged.lock();
        let mut matches = staged
            .values()
            .filter(|staged| staged.descriptor.consumer == peer.instance_id());
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(first.descriptor.clone())
    }
}

// ── Wire shapes ────────────────────────────────────────────────────────────
//
// Fixed binary framing, not serde: a chunk's bytes inside a JSON array would
// cost several times their size and break the wire cap, and a fixed layout
// is bounded by construction. Requests and replies sit inside the guard's
// MAC frame; the caps below are what the guard enforces for these purposes.

/// Metadata request: the transfer id alone.
fn encode_metadata_request(transfer_id: u64) -> Bytes {
    Bytes::from(transfer_id.to_be_bytes().to_vec())
}

/// Metadata reply: tag 0 is a refusal; tag 1 is the transfer's shape.
fn encode_metadata_reply(reply: &MetadataReply) -> Bytes {
    match reply {
        MetadataReply::Refused => Bytes::from_static(&[0]),
        MetadataReply::Ready {
            total_len,
            chunk_len,
            chunk_count,
            checksum,
        } => {
            let mut out = Vec::with_capacity(1 + 8 + 4 + 4 + 32);
            out.push(1);
            out.extend_from_slice(&total_len.to_be_bytes());
            out.extend_from_slice(&chunk_len.to_be_bytes());
            out.extend_from_slice(&chunk_count.to_be_bytes());
            out.extend_from_slice(checksum);
            Bytes::from(out)
        }
    }
}

fn decode_metadata_reply(bytes: &Bytes) -> Result<MetadataReply, PullError> {
    let tag = bytes
        .first()
        .ok_or(PullError::Transport("empty reply".into()))?;
    if *tag == 0 {
        return Ok(MetadataReply::Refused);
    }
    // tag, total length (u64), chunk length (u32), chunk count (u32), checksum.
    let Ok(frame) = <[u8; 1 + 8 + 4 + 4 + 32]>::try_from(&bytes[..]) else {
        return Err(PullError::Transport("malformed metadata reply".into()));
    };
    let [
        _,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        l0,
        l1,
        l2,
        l3,
        n0,
        n1,
        n2,
        n3,
        checksum @ ..,
    ] = frame;
    Ok(MetadataReply::Ready {
        total_len: u64::from_be_bytes([t0, t1, t2, t3, t4, t5, t6, t7]),
        chunk_len: u32::from_be_bytes([l0, l1, l2, l3]),
        chunk_count: u32::from_be_bytes([n0, n1, n2, n3]),
        checksum,
    })
}

/// Chunk request: transfer id and chunk index.
fn encode_chunk_request(transfer_id: u64, chunk_index: u32) -> Bytes {
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(&transfer_id.to_be_bytes());
    out.extend_from_slice(&chunk_index.to_be_bytes());
    Bytes::from(out)
}

fn decode_chunk_request(bytes: &Bytes) -> Result<(u64, u32), PullError> {
    let Ok([t0, t1, t2, t3, t4, t5, t6, t7, c0, c1, c2, c3]) = <[u8; 12]>::try_from(&bytes[..])
    else {
        return Err(PullError::Transport("malformed chunk request".into()));
    };
    let transfer_id = u64::from_be_bytes([t0, t1, t2, t3, t4, t5, t6, t7]);
    let chunk_index = u32::from_be_bytes([c0, c1, c2, c3]);
    Ok((transfer_id, chunk_index))
}

/// Chunk reply: tag 0 is a refusal; tag 1 prefixes the chunk's bytes.
fn encode_chunk_reply(reply: &ChunkReply) -> Bytes {
    match reply {
        ChunkReply::Refused => Bytes::from_static(&[0]),
        ChunkReply::Data(bytes) => {
            let mut out = Vec::with_capacity(1 + bytes.len());
            out.push(1);
            out.extend_from_slice(bytes);
            Bytes::from(out)
        }
    }
}

fn decode_chunk_reply(bytes: Bytes) -> Result<ChunkReply, PullError> {
    // The owning bound, checked before the body is copied out: one chunk plus
    // the frame's own room.
    if bytes.len() > CHUNK_REPLY_MAX_BYTES {
        return Err(PullError::Limit("chunk reply oversize".into()));
    }
    let (tag, body) = bytes
        .split_first()
        .ok_or(PullError::Transport("empty reply".into()))?;
    if *tag == 0 {
        return Ok(ChunkReply::Refused);
    }
    Ok(ChunkReply::Data(body.to_vec()))
}

/// Release request: the transfer id alone.
fn encode_release_request(transfer_id: u64) -> Bytes {
    Bytes::from(transfer_id.to_be_bytes().to_vec())
}

/// Release reply: one byte, nonzero means freed.
fn encode_release_reply(freed: bool) -> Bytes {
    Bytes::from_static(if freed { &[1] } else { &[0] })
}

/// The release reply on the wire: exactly one byte — 1 freed, 0 refused.
/// Empty, unknown, or trailing bytes are malformed, never a default.
fn decode_release_reply(bytes: &Bytes) -> Result<bool, PullError> {
    match bytes.as_ref() {
        [0] => Ok(false),
        [1] => Ok(true),
        _ => Err(PullError::Transport("malformed release reply".into())),
    }
}

/// The metadata reply as the handler produces it.
enum MetadataReply {
    /// The transfer's shape and integrity.
    Ready {
        total_len: u64,
        chunk_len: u32,
        chunk_count: u32,
        checksum: [u8; 32],
    },
    /// The owner refused.
    Refused,
}

/// The owner's chunk answer.
enum ChunkReply {
    /// The chunk's bytes, bounded by the negotiated chunk length.
    Data(Vec<u8>),
    /// The owner refused.
    Refused,
}

impl PullEngine {
    /// Build the engine on a shared Velo instance and register its three
    /// guarded routes. The instance must be the factory shape: no built-in
    /// rendezvous handlers and eager large payloads.
    ///
    /// Called from the local task set: the reaper is spawned there, and the
    /// clock stays off the handler path (see [`PullEngine`]).
    pub fn new(
        velo: Arc<Velo>,
        guard: Arc<AdmittedSessionGuard>,
        clock: Rc<dyn Clock>,
        limits: PullLimits,
    ) -> Result<Self, PullError> {
        validate_limits(&limits)?;
        let store = Arc::clone(velo.rendezvous_manager().data_store());
        let inner = Arc::new(Inner {
            velo: Arc::clone(&velo),
            store,
            guard,
            limits,
            staged: Mutex::new(HashMap::new()),
            staged_bytes: AtomicUsize::new(0),
            staged_items: AtomicUsize::new(0),
            next_transfer: AtomicU64::new(1),
            metadata_rpc: tokio::sync::Mutex::new(()),
            chunk_rpc: tokio::sync::Mutex::new(()),
            release_rpc: tokio::sync::Mutex::new(()),
            closed: AtomicBool::new(false),
        });
        Inner::register_handlers(&inner, &velo)?;
        let engine = Self {
            inner,
            clock,
            reaper_cancel: RunCancellation::new(),
            reaper: Mutex::new(None),
        };
        engine.spawn_reaper();
        Ok(engine)
    }

    /// Stage a dataset body for one consumer. Controller-owned.
    pub fn stage_dataset(
        &self,
        body: Bytes,
        consumer: InstanceId,
    ) -> Result<TransferDescriptor, PullError> {
        self.stage(TransferKind::Dataset, body, consumer)
    }

    /// Stage an artifact body for one consumer. Worker-owned.
    pub fn stage_artifact(
        &self,
        body: Bytes,
        consumer: InstanceId,
    ) -> Result<TransferDescriptor, PullError> {
        self.stage(TransferKind::Artifact, body, consumer)
    }

    fn stage(
        &self,
        kind: TransferKind,
        body: Bytes,
        consumer: InstanceId,
    ) -> Result<TransferDescriptor, PullError> {
        let inner = &self.inner;
        if inner.closed.load(Ordering::Acquire) {
            return Err(PullError::Closed);
        }
        // Direction is fixed: a dataset is staged by the controller, an
        // artifact by a worker.
        if kind.owner_is_worker() != inner.serves_worker_owned() {
            return Err(PullError::WrongOwner);
        }
        // Bounds before allocation: the budget is reserved, and rolled back
        // if anything after it fails.
        if body.len() > inner.limits.max_staged_bytes {
            return Err(PullError::Limit("body over the staged-bytes cap".into()));
        }
        // Reserve both budgets atomically, and roll both back if either cap
        // is over: check-then-insert on the map would race a second stage.
        let staged_items = inner.staged_items.fetch_add(1, Ordering::AcqRel);
        let staged_bytes = inner.staged_bytes.fetch_add(body.len(), Ordering::AcqRel);
        if staged_items + 1 > inner.limits.max_staged_items
            || staged_bytes + body.len() > inner.limits.max_staged_bytes
        {
            inner.staged_items.fetch_sub(1, Ordering::AcqRel);
            inner.staged_bytes.fetch_sub(body.len(), Ordering::AcqRel);
            return Err(PullError::Limit("over the staged caps".into()));
        }
        let body_len = body.len();
        // A plain block, so the caller's reserve/rollback below keeps its
        // exact error path without a wrapper function.
        let result = {
            let chunk_len = inner.limits.chunk_len;
            let descriptor = TransferDescriptor {
                transfer_id: inner.next_transfer.fetch_add(1, Ordering::Relaxed),
                kind,
                owner_group: inner.guard.worker_group_id(),
                total_len: body.len() as u64,
                chunk_len: chunk_len as u32,
                chunk_count: body.len().div_ceil(chunk_len) as u32,
                checksum: *blake3::hash(&body).as_bytes(),
                consumer,
            };
            let local_id = inner.store.register(body, None);
            let staged_at_ns = self.clock.now_ns();
            inner.staged.lock().insert(
                descriptor.transfer_id,
                StagedTransfer {
                    descriptor: descriptor.clone(),
                    local_id,
                    staged_at_ns,
                },
            );
            Ok(descriptor)
        };
        if result.is_err() {
            inner.staged_items.fetch_sub(1, Ordering::AcqRel);
            inner.staged_bytes.fetch_sub(body_len, Ordering::AcqRel);
        }
        result
    }

    /// Pull a staged transfer, verifying its integrity before returning it.
    pub async fn pull(&self, descriptor: &TransferDescriptor) -> Result<Bytes, PullError> {
        self.inner.pull(descriptor).await
    }

    /// Release a staged transfer early. Idempotent: a replayed release is a
    /// successful no-op, so a retry after a lost reply cannot fail.
    pub async fn release(&self, descriptor: &TransferDescriptor) -> Result<(), PullError> {
        self.inner.release(descriptor).await
    }

    /// Remove every staged entry and stop the reaper. The reaper is cancelled
    /// — it exits at its next scheduler turn, not after an unadvanced
    /// virtual-clock sleep.
    pub fn teardown(&self) {
        let inner = &self.inner;
        self.reaper_cancel.cancel();
        inner.closed.store(true, Ordering::Release);
        let ids: Vec<u64> = inner.staged.lock().keys().copied().collect();
        for id in ids {
            if let Some(staged) = inner.staged.lock().remove(&id) {
                inner.staged_items.fetch_sub(1, Ordering::AcqRel);
                inner
                    .staged_bytes
                    .fetch_sub(staged.descriptor.total_len as usize, Ordering::AcqRel);
                let _ = inner.store.remove(staged.local_id);
            }
        }
    }

    /// The `Send`+`Sync` handle for the consumer/plugin side: it pulls,
    /// releases, and answers the serving-side descriptor lookup. It cannot
    /// stage or tear down; that authority stays on this engine.
    pub fn handle(&self) -> PullHandle {
        PullHandle {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Cancel the reaper and await its exit, then clear staged entries.
    /// Deterministic: the reaper exits on the cancellation without the
    /// injected clock advancing.
    pub async fn shutdown(&self) {
        self.teardown();
        let task = self.reaper.lock().take();
        if let Some(task) = task {
            let _ = task.await;
        }
    }

    fn spawn_reaper(&self) {
        let inner = Arc::downgrade(&self.inner);
        let clock = Rc::clone(&self.clock);
        let cancel = self.reaper_cancel.clone();
        let ttl = self.inner.limits.staged_ttl;
        // The sweep ticks on the injected clock, and exits promptly on
        // cancellation — a teardown does not wait out a virtual sleep.
        let task = tokio::task::spawn_local(async move {
            let tick = ttl.max(Duration::from_millis(10));
            loop {
                tokio::select! {
                    _ = Rc::clone(&clock).sleep(tick.as_nanos() as i64) => {}
                    _ = cancel.cancelled() => return,
                }
                let Some(inner) = inner.upgrade() else {
                    return;
                };
                if inner.closed.load(Ordering::Acquire) {
                    return;
                }
                let now = clock.now_ns();
                let ttl_ns = ttl.as_nanos() as i64;
                let expired: Vec<u64> = inner
                    .staged
                    .lock()
                    .iter()
                    .filter(|(_, staged)| now - staged.staged_at_ns >= ttl_ns)
                    .map(|(id, _)| *id)
                    .collect();
                for id in expired {
                    if let Some(staged) = inner.staged.lock().remove(&id) {
                        inner.staged_items.fetch_sub(1, Ordering::AcqRel);
                        inner
                            .staged_bytes
                            .fetch_sub(staged.descriptor.total_len as usize, Ordering::AcqRel);
                        let _ = inner.store.remove(staged.local_id);
                    }
                }
            }
        });
        *self.reaper.lock() = Some(task);
    }
}

/// The metadata reply as the caller reads it.
struct MetadataOk {
    total_len: u64,
    chunk_len: u32,
    chunk_count: u32,
    checksum: [u8; 32],
}

/// Validate the limits before anything is built on them.
fn validate_limits(limits: &PullLimits) -> Result<(), PullError> {
    if limits.chunk_len == 0 || limits.chunk_len > DEFAULT_CHUNK_LEN {
        return Err(PullError::Limit("chunk_len must be in 1..=64KiB".into()));
    }
    if limits.metadata_max_bytes > METADATA_MAX_BYTES {
        return Err(PullError::Limit(
            "metadata cap exceeds the hard ceiling".into(),
        ));
    }
    Ok(())
}

impl Inner {
    /// Validate a host-supplied descriptor against the limits and its own
    /// internal consistency BEFORE any RPC or allocation: the protocol's
    /// control inputs bound the real loop and buffer — an authenticated peer
    /// does not waive them. Returns the checked total length.
    fn validate_descriptor(&self, descriptor: &TransferDescriptor) -> Result<usize, PullError> {
        let total_len = usize::try_from(descriptor.total_len)
            .map_err(|_| PullError::Limit("total_len is not addressable".into()))?;
        if total_len > self.limits.max_staged_bytes {
            return Err(PullError::Limit("descriptor over the pull caps".into()));
        }
        let chunk_len = descriptor.chunk_len as usize;
        if chunk_len == 0 || chunk_len > self.limits.chunk_len {
            return Err(PullError::Limit(
                "chunk_len must be positive and within the limit".into(),
            ));
        }
        // Exact self-consistency with the owner's staging formula: ceil
        // division, an empty body staging as zero chunks.
        if descriptor.chunk_count as usize != total_len.div_ceil(chunk_len) {
            return Err(PullError::DescriptorMismatch);
        }
        Ok(total_len)
    }

    /// The full pull: metadata, sequential chunks, integrity check, release.
    pub(crate) async fn pull(&self, descriptor: &TransferDescriptor) -> Result<Bytes, PullError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(PullError::Closed);
        }
        // Bounds before allocation: the descriptor is host-supplied, so it is
        // validated against the limits and its own consistency before any
        // buffer or RPC exists.
        let total_len = self.validate_descriptor(descriptor)?;

        let meta = self.metadata(descriptor).await?;
        if meta.total_len != descriptor.total_len
            || meta.chunk_len != descriptor.chunk_len
            || meta.chunk_count != descriptor.chunk_count
            || meta.checksum != descriptor.checksum
        {
            return Err(PullError::DescriptorMismatch);
        }

        let chunk_len = descriptor.chunk_len as usize;
        let chunk_count = descriptor.chunk_count as usize;
        let mut body = BytesMut::with_capacity(total_len);
        // A partial pull fails here: the buffer dies, nothing is released,
        // and the staged entry is reclaimed by the expiry sweep. Every chunk
        // must be exactly its expected length — full chunks are chunk_len,
        // the last is the remainder — so the cumulative body is always exactly
        // the bytes declared so far and the buffer never grows past the
        // validated total.
        for chunk_index in 0..chunk_count {
            let chunk = self.chunk(descriptor, chunk_index as u32).await?;
            let expected = chunk_len.min(total_len - chunk_index * chunk_len);
            if chunk.len() != expected {
                return Err(PullError::DescriptorMismatch);
            }
            body.extend_from_slice(&chunk);
        }
        if blake3::hash(&body).as_bytes() != &descriptor.checksum {
            return Err(PullError::Checksum);
        }
        self.release(descriptor).await?;
        Ok(body.freeze())
    }

    /// Release a staged transfer early. Idempotent: the server answers an
    /// unknown or already-freed id with freed=true, so a replayed release
    /// after a lost reply cannot fail. A sealed refusal (freed=false) is an
    /// explicit error — a denied action is never acknowledged as success.
    pub(crate) async fn release(&self, descriptor: &TransferDescriptor) -> Result<(), PullError> {
        let _custody = self.release_rpc.lock().await;
        let freed = self
            .rpc(
                HANDLER_RELEASE,
                MacPurpose::PullReleaseRequest,
                MacPurpose::PullReleaseReply,
                descriptor.owner_group,
                encode_release_request(descriptor.transfer_id),
                |bytes| decode_release_reply(&bytes),
            )
            .await?;
        if freed {
            Ok(())
        } else {
            Err(PullError::Admission("release refused".into()))
        }
    }

    /// The metadata RPC, under the metadata custody.
    async fn metadata(&self, descriptor: &TransferDescriptor) -> Result<MetadataOk, PullError> {
        let _custody = self.metadata_rpc.lock().await;
        let reply = self
            .rpc(
                HANDLER_METADATA,
                MacPurpose::PullMetadataRequest,
                MacPurpose::PullMetadataReply,
                descriptor.owner_group,
                encode_metadata_request(descriptor.transfer_id),
                |bytes| decode_metadata_reply(&bytes),
            )
            .await?;
        match reply {
            MetadataReply::Ready {
                total_len,
                chunk_len,
                chunk_count,
                checksum,
            } => Ok(MetadataOk {
                total_len,
                chunk_len,
                chunk_count,
                checksum,
            }),
            MetadataReply::Refused => Err(PullError::Admission("refused".into())),
        }
    }

    /// One chunk RPC, under the chunk custody.
    async fn chunk(
        &self,
        descriptor: &TransferDescriptor,
        chunk_index: u32,
    ) -> Result<Vec<u8>, PullError> {
        let _custody = self.chunk_rpc.lock().await;
        let reply = self
            .rpc(
                HANDLER_CHUNK,
                MacPurpose::PullChunkRequest,
                MacPurpose::PullChunkReply,
                descriptor.owner_group,
                encode_chunk_request(descriptor.transfer_id, chunk_index),
                decode_chunk_reply,
            )
            .await?;
        match reply {
            ChunkReply::Data(bytes) => Ok(bytes),
            ChunkReply::Refused => Err(PullError::Admission("refused".into())),
        }
    }

    /// One guarded round trip: seal the request under its purpose, send it,
    /// await the reply, and authenticate it against the expected peer. The
    /// caller's custody spans all of it.
    async fn rpc<Reply, F>(
        &self,
        handler: &'static str,
        request_purpose: MacPurpose,
        reply_purpose: MacPurpose,
        owner_group: Option<u32>,
        bytes: Bytes,
        decode: F,
    ) -> Result<Reply, PullError>
    where
        F: FnOnce(Bytes) -> Result<Reply, PullError>,
    {
        if bytes.len() > self.limits.metadata_max_bytes {
            return Err(PullError::Limit("request oversize".into()));
        }
        let velo = Arc::clone(&self.velo);
        let guard = &self.guard;
        let reply = if guard.worker_group_id().is_some() {
            // This consumer is a worker pulling from its controller.
            guard
                .submit_worker(request_purpose, bytes, move |peer, framed| {
                    let velo = Arc::clone(&velo);
                    async move {
                        velo.unary(handler)
                            .map_err(|e| PullError::Transport(e.to_string()))?
                            .raw_payload(framed)
                            .instance(peer.instance_id())
                            .send()
                            .await
                            .map_err(|e| PullError::Transport(e.to_string()))
                    }
                })
                .await
                .map_err(|e| PullError::Admission(e.to_string()))?
        } else {
            // This consumer is the controller pulling from a worker group.
            let member = MemberId::WorkerGroup(owner_group.ok_or(PullError::NotFound)?);
            guard
                .submit_controller(member, request_purpose, bytes, move |peer, framed| {
                    let velo = Arc::clone(&velo);
                    async move {
                        velo.unary(handler)
                            .map_err(|e| PullError::Transport(e.to_string()))?
                            .raw_payload(framed)
                            .instance(peer.instance_id())
                            .send()
                            .await
                            .map_err(|e| PullError::Transport(e.to_string()))
                    }
                })
                .await
                .map_err(|e| PullError::Admission(e.to_string()))?
        };
        let reply = reply?;
        // Authenticate the reply against the expected owner before decoding.
        let opened = if guard.worker_group_id().is_some() {
            let peer = guard
                .admitted_peers()
                .into_iter()
                .next()
                .ok_or(PullError::Admission("no admitted controller".into()))?;
            guard
                .open_controller_response(reply_purpose, &peer, reply)
                .map_err(|e| PullError::Admission(e.to_string()))?
        } else {
            let member = MemberId::WorkerGroup(owner_group.ok_or(PullError::NotFound)?);
            let peer = guard
                .peer(member)
                .ok_or(PullError::Admission("owner not admitted".into()))?;
            guard
                .open_worker_response(member, reply_purpose, &peer, reply)
                .map_err(|e| PullError::Admission(e.to_string()))?
        };
        decode(opened)
    }
    fn register_handlers(self: &Arc<Self>, velo: &Velo) -> Result<(), PullError> {
        let this = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_METADATA, move |ctx: Context| {
                let this = Arc::clone(&this);
                async move { this.handle_metadata(ctx).await }
            })
            .build(),
        )
        .map_err(|e| PullError::Transport(e.to_string()))?;
        let this = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_CHUNK, move |ctx: Context| {
                let this = Arc::clone(&this);
                async move { this.handle_chunk(ctx).await }
            })
            .build(),
        )
        .map_err(|e| PullError::Transport(e.to_string()))?;
        let this = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_RELEASE, move |ctx: Context| {
                let this = Arc::clone(&this);
                async move { this.handle_release(ctx).await }
            })
            .build(),
        )
        .map_err(|e| PullError::Transport(e.to_string()))?;
        Ok(())
    }

    /// Open an inbound request through the guard: the admitted peer, the
    /// authenticated payload, and nothing decoded before both exist.
    fn open(
        &self,
        purpose: MacPurpose,
        ctx: &Context,
    ) -> Result<crate::distributed::admitted_session::AdmittedPayload, PullError> {
        let opened = if self.guard.worker_group_id().is_some() {
            self.guard.open_controller(purpose, ctx)
        } else {
            self.guard.open_worker(purpose, ctx)
        };
        opened.map_err(|e| PullError::Admission(e.to_string()))
    }

    /// Frame a reply under the reply purpose without sending it: the custody
    /// spans the seal, and the bytes are what the handler returns.
    async fn frame_reply(
        &self,
        member: MemberId,
        purpose: MacPurpose,
        bytes: Bytes,
    ) -> Result<Bytes, PullError> {
        let result = if self.guard.worker_group_id().is_some() {
            self.guard
                .submit_worker(purpose, bytes, |_, framed| async move { framed })
                .await
        } else {
            self.guard
                .submit_controller(member, purpose, bytes, |_, framed| async move { framed })
                .await
        };
        result.map_err(|e| PullError::Admission(e.to_string()))
    }

    /// Look up a live transfer and check the caller is its exact consumer.
    fn admitted_transfer(
        &self,
        transfer_id: u64,
        peer: &velo::PeerInfo,
    ) -> Result<(TransferDescriptor, u64), PullError> {
        let staged = self.staged.lock();
        let staged = staged.get(&transfer_id).ok_or(PullError::NotFound)?;
        if staged.descriptor.consumer != peer.instance_id() {
            return Err(PullError::WrongConsumer);
        }
        Ok((staged.descriptor.clone(), staged.local_id))
    }

    async fn handle_metadata(&self, ctx: Context) -> anyhow::Result<Option<Bytes>> {
        // Authenticate exactly once at entry: under MAC the replay window
        // consumes the frame, so a second open of the same frame fails — and
        // an authenticated semantic refusal must reach the caller as a sealed
        // reply, or it is indistinguishable from a forged one.
        let admitted = self
            .open(MacPurpose::PullMetadataRequest, &ctx)
            .map_err(anyhow::Error::new)?;
        let reply = match self.metadata_inner(&admitted) {
            Ok(reply) => encode_metadata_reply(&reply),
            Err(_) => encode_metadata_reply(&MetadataReply::Refused),
        };
        let framed = self
            .frame_reply(admitted.member, MacPurpose::PullMetadataReply, reply)
            .await?;
        Ok(Some(framed))
    }

    fn metadata_inner(&self, admitted: &AdmittedPayload) -> Result<MetadataReply, PullError> {
        if admitted.payload.len() > self.limits.metadata_max_bytes {
            return Err(PullError::Limit("metadata request oversize".into()));
        }
        let Ok(transfer_id) = <[u8; 8]>::try_from(&admitted.payload[..]) else {
            return Err(PullError::Transport("malformed metadata request".into()));
        };
        let transfer_id = u64::from_be_bytes(transfer_id);
        let (descriptor, _) = self.admitted_transfer(transfer_id, &admitted.peer)?;
        // The kind's direction is fixed; this node serves only its own.
        if descriptor.kind.owner_is_worker() != self.serves_worker_owned() {
            return Err(PullError::WrongOwner);
        }
        Ok(MetadataReply::Ready {
            total_len: descriptor.total_len,
            chunk_len: descriptor.chunk_len,
            chunk_count: descriptor.chunk_count,
            checksum: descriptor.checksum,
        })
    }

    async fn handle_chunk(&self, ctx: Context) -> anyhow::Result<Option<Bytes>> {
        // Single authentication at entry; see handle_metadata.
        let admitted = self
            .open(MacPurpose::PullChunkRequest, &ctx)
            .map_err(anyhow::Error::new)?;
        let reply = match self.chunk_inner(&admitted) {
            Ok(reply) => encode_chunk_reply(&reply),
            Err(_) => encode_chunk_reply(&ChunkReply::Refused),
        };
        let framed = self
            .frame_reply(admitted.member, MacPurpose::PullChunkReply, reply)
            .await?;
        Ok(Some(framed))
    }

    fn chunk_inner(&self, admitted: &AdmittedPayload) -> Result<ChunkReply, PullError> {
        if admitted.payload.len() > self.limits.metadata_max_bytes {
            return Err(PullError::Limit("chunk request oversize".into()));
        }
        let (transfer_id, chunk_index) = decode_chunk_request(&admitted.payload)?;
        let (descriptor, local_id) = self.admitted_transfer(transfer_id, &admitted.peer)?;
        if descriptor.kind.owner_is_worker() != self.serves_worker_owned() {
            return Err(PullError::WrongOwner);
        }
        let chunk_len = descriptor.chunk_len as usize;
        let start = chunk_index as usize * chunk_len;
        let body = self.store.get_data(local_id).ok_or(PullError::NotFound)?;
        if start >= body.len() {
            return Err(PullError::Limit("chunk index out of range".into()));
        }
        let end = (start + chunk_len).min(body.len());
        Ok(ChunkReply::Data(body.slice(start..end).to_vec()))
    }

    async fn handle_release(&self, ctx: Context) -> anyhow::Result<Option<Bytes>> {
        // Single authentication at entry; see handle_metadata.
        let admitted = self
            .open(MacPurpose::PullReleaseRequest, &ctx)
            .map_err(anyhow::Error::new)?;
        let freed = self.release_inner(&admitted).is_ok();
        let framed = self
            .frame_reply(
                admitted.member,
                MacPurpose::PullReleaseReply,
                encode_release_reply(freed),
            )
            .await?;
        Ok(Some(framed))
    }

    /// Authorize under the registry lock BEFORE any mutation: only the
    /// transfer's exact consumer may release it, and only for the direction
    /// this node serves — an unauthorized release changes no counter and
    /// removes nothing. An unknown or already-freed id stays a successful
    /// no-op, so a replayed release cannot wedge a retry.
    fn release_inner(&self, admitted: &AdmittedPayload) -> Result<(), PullError> {
        if admitted.payload.len() > self.limits.metadata_max_bytes {
            return Err(PullError::Limit("release request oversize".into()));
        }
        let Ok(transfer_id) = <[u8; 8]>::try_from(&admitted.payload[..]) else {
            return Err(PullError::Transport("malformed release request".into()));
        };
        let transfer_id = u64::from_be_bytes(transfer_id);
        let mut registry = self.staged.lock();
        let Some(entry) = registry.get(&transfer_id) else {
            return Ok(());
        };
        if entry.descriptor.consumer != admitted.peer.instance_id() {
            return Err(PullError::WrongConsumer);
        }
        if entry.descriptor.kind.owner_is_worker() != self.serves_worker_owned() {
            return Err(PullError::WrongOwner);
        }
        // Checked present above under the same lock.
        let Some(entry) = registry.remove(&transfer_id) else {
            return Ok(());
        };
        drop(registry);
        self.staged_items.fetch_sub(1, Ordering::AcqRel);
        self.staged_bytes
            .fetch_sub(entry.descriptor.total_len as usize, Ordering::AcqRel);
        let _ = self.store.remove(entry.local_id);
        Ok(())
    }
}
