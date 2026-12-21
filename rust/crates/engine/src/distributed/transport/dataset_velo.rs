// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo distribution for the dataset data plane.
//!
//! Makes the in-process
//! [`DatasetPublisher`] /
//! [`DatasetIndex`] a distributed
//! fan-out: the controller generates the dataset once and `add`s chunks; each worker group
//! subscribes over velo and receives **replay-on-attach** (every chunk so far in the
//! subscribe reply) then the **live tail** (pushed as more chunks land), and builds
//! its owned index. Two handlers, identical in shape to
//! [`phaser_velo`](crate::distributed::transport::phaser_velo):
//!
//! - `aiperf.dataset.subscribe` (unary, worker group → controller): the worker group sends its
//!   `PeerInfo`; the controller atomically attaches a broadcast consumer, returns
//!   the snapshot, and spawns a pump forwarding the tail.
//! - `aiperf.dataset.chunk` (fire-and-forget, controller → worker group): one pushed chunk event.
//!
//! The payload is opaque `Vec<u8>` (the worker group decodes its own request shape).
//!
//! # Trust boundary
//!
//! The local benchmark deployment trusts the controller/worker group routing plane: raw Velo
//! controller pushes provide no per-push authenticity or replay rejection. Generation
//! ordering remains the delivery invariant, while this codec enforces its independent
//! resource bound before decoding a payload.

use std::collections::HashMap;
use std::io::Read;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use velo::{Context, Handler, PeerInfo, Velo};

use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::broadcast::{BroadcastEvent, Subscription};
use crate::distributed::dataset_session::{
    DatasetChunk, DatasetIndex, DatasetPublisher, DatasetRequest,
};
use crate::distributed::join::MemberId;
use crate::distributed::join::mac::MacPurpose;

/// The opaque dataset payload on the wire (the worker group decodes its own request shape).
pub type WirePayload = Vec<u8>;

/// zstd level for the fan-out wire.
const ZSTD_LEVEL: i32 = 3;

// The controller currently emits 16 requests per fan-out chunk. Velo TCP
// limits the header plus payload to 16 MiB; reserve its 11-byte preamble, the
// 22-byte ActiveMessage header, and the longest dataset handler name. This is a
// benchmark codec resource bound, not a transport-security guarantee.
const MAX_VELO_FRAME_BYTES: usize = 16 * 1024 * 1024;
const VELO_TCP_PREAMBLE_BYTES: usize = 11;
const VELO_ACTIVE_MESSAGE_FIXED_HEADER_BYTES: usize = 22;
const MAX_DATASET_HANDLER_BYTES: usize = "aiperf.dataset.subscribe".len();
const DATASET_LIVE_PROGRESS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn dataset_compressed_limit() -> anyhow::Result<usize> {
    MAX_VELO_FRAME_BYTES
        .checked_sub(VELO_TCP_PREAMBLE_BYTES)
        .and_then(|limit| limit.checked_sub(VELO_ACTIVE_MESSAGE_FIXED_HEADER_BYTES))
        .and_then(|limit| limit.checked_sub(MAX_DATASET_HANDLER_BYTES))
        .ok_or_else(|| anyhow::anyhow!("dataset Velo payload limit underflow"))
}

fn dataset_wire_output_limit() -> anyhow::Result<usize> {
    let compressed_limit = dataset_compressed_limit()?;
    let mut lower = 0;
    let mut upper = compressed_limit;
    while lower < upper {
        let span = upper
            .checked_sub(lower)
            .ok_or_else(|| anyhow::anyhow!("dataset wire output limit overflow"))?;
        let midpoint = lower
            .checked_add(span / 2)
            .and_then(|midpoint| midpoint.checked_add(span % 2))
            .ok_or_else(|| anyhow::anyhow!("dataset wire output limit overflow"))?;
        if zstd::zstd_safe::compress_bound(midpoint) <= compressed_limit {
            lower = midpoint;
        } else {
            upper = midpoint
                .checked_sub(1)
                .ok_or_else(|| anyhow::anyhow!("dataset wire output limit underflow"))?;
        }
    }
    Ok(lower)
}

/// Encoded size of the two fixed parts of a sealed replay reply: the empty
/// [`DatasetSubscribeReply`] without its array header, and the terminal
/// [`BroadcastEvent::Finalized`] marker.
///
/// Both are constants of the wire types, so they are encoded once for the
/// process rather than once per admitted chunk.
fn sealed_replay_fixed_bytes() -> anyhow::Result<(usize, usize)> {
    static FIXED: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    if let Some(fixed) = FIXED.get() {
        return Ok(*fixed);
    }
    let reply_empty = rmp_serde::to_vec(&DatasetSubscribeReply {
        replay: Vec::new(),
        descriptor: None,
    })
    .map_err(|error| anyhow::anyhow!("encode empty dataset replay: {error}"))?
    .len();
    let empty_array_header = 1;
    let reply_fixed = reply_empty
        .checked_sub(empty_array_header)
        .ok_or_else(|| anyhow::anyhow!("dataset replay size underflow"))?;
    let terminal_bytes = rmp_serde::to_vec(&BroadcastEvent::<DatasetChunk<WirePayload>>::Finalized)
        .map_err(|error| anyhow::anyhow!("encode dataset terminal event: {error}"))?
        .len();
    Ok(*FIXED.get_or_init(|| (reply_fixed, terminal_bytes)))
}

/// Serialize `value` as MessagePack then zstd-compress it — the fan-out wire form. The
/// dataset broadcast replays whole chunks to every worker group, so compressing the redundant
/// request bodies (same model/structure, only content differs) is a real win over the
/// uncompressed rmp the phaser control plane can use (its events are tiny).
fn zpack<T: Serialize>(value: &T) -> anyhow::Result<Vec<u8>> {
    let packed = rmp_serde::to_vec(value)
        .map_err(|error| anyhow::anyhow!("encode dataset wire value: {error}"))?;
    if packed.len() > dataset_wire_output_limit()? {
        anyhow::bail!("dataset wire value exceeds the protocol output limit");
    }
    let compressed = zstd::encode_all(packed.as_slice(), ZSTD_LEVEL)
        .map_err(|error| anyhow::anyhow!("zstd-compress dataset wire value: {error}"))?;
    if compressed.len() > dataset_compressed_limit()? {
        anyhow::bail!("dataset wire value exceeds Velo payload capacity");
    }
    Ok(compressed)
}

/// Inverse of [`zpack`]: zstd-decompress then MessagePack-decode.
fn zunpack<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> anyhow::Result<T> {
    zunpack_with_limit(bytes, dataset_wire_output_limit()?)
}

fn zunpack_with_limit<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    max_output_bytes: usize,
) -> anyhow::Result<T> {
    let decoder = zstd::stream::read::Decoder::new(bytes)
        .map_err(|error| anyhow::anyhow!("zstd-decompress dataset wire value: {error}"))?;
    let read_limit = u64::try_from(max_output_bytes)
        .map_err(|_| anyhow::anyhow!("dataset wire output limit does not fit u64"))?
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("dataset wire output limit overflow"))?;
    let initial_capacity = max_output_bytes.min(64 * 1024);
    let mut packed = Vec::with_capacity(initial_capacity);
    decoder
        .take(read_limit)
        .read_to_end(&mut packed)
        .map_err(|error| anyhow::anyhow!("zstd-decompress dataset wire value: {error}"))?;
    if packed.len() > max_output_bytes {
        anyhow::bail!("dataset wire value exceeds the protocol output limit");
    }
    rmp_serde::from_slice(&packed)
        .map_err(|error| anyhow::anyhow!("decode dataset wire value: {error}"))
}

/// Handler: a worker group subscribes to the dataset broadcast and gets the replay snapshot.
pub const HANDLER_DATASET_SUBSCRIBE: &str = "aiperf.dataset.subscribe";
/// Handler: the controller pushes one live dataset chunk to a subscribed worker group.
pub const HANDLER_DATASET_CHUNK: &str = "aiperf.dataset.chunk";

#[derive(Serialize, Deserialize)]
struct DatasetSubscribeRequest {
    worker_group_id: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DatasetSubscribeReply {
    replay: Vec<BroadcastEvent<DatasetChunk<WirePayload>>>,
    /// The pull plane: this member's explicit staged-shard descriptor, when the
    /// run opted into rendezvous-pull. The publish path records it at stage
    /// time; the answer never comes from an ambiguous registry lookup.
    descriptor: Option<crate::distributed::rendezvous_pull::TransferDescriptor>,
}

#[derive(Serialize, Deserialize)]
enum DatasetWireEvent {
    Item(DatasetChunk<WirePayload>),
    Finalized,
    Failed(String),
}

async fn build_owned_wire_index(
    replay: Vec<BroadcastEvent<DatasetChunk<WirePayload>>>,
    mut live: mpsc::UnboundedReceiver<DatasetWireEvent>,
    owns: impl Fn(u64) -> bool,
    progress_timeout: Option<std::time::Duration>,
) -> anyhow::Result<DatasetIndex<WirePayload>> {
    let mut owned = HashMap::new();
    let mut accept = |event: BroadcastEvent<DatasetChunk<WirePayload>>| {
        if let BroadcastEvent::Item(chunk) = event {
            for request in chunk.requests {
                if owns(request.request_id) {
                    owned.insert(request.request_id, request.payload);
                }
            }
        }
    };
    for event in replay {
        if matches!(event, BroadcastEvent::Finalized) {
            return Ok(DatasetIndex::from_owned(owned));
        }
        accept(event);
    }
    loop {
        let event = match progress_timeout {
            Some(timeout) => tokio::time::timeout(timeout, live.recv())
                .await
                .map_err(|_| anyhow::anyhow!("dataset Velo live stream timed out"))?,
            None => live.recv().await,
        };
        let Some(event) = event else {
            break;
        };
        match event {
            DatasetWireEvent::Item(chunk) => accept(BroadcastEvent::Item(chunk)),
            DatasetWireEvent::Finalized => return Ok(DatasetIndex::from_owned(owned)),
            DatasetWireEvent::Failed(error) => anyhow::bail!(error),
        }
    }
    anyhow::bail!("dataset Velo live stream ended before finalization")
}

async fn build_owned_wire_index_with_timeout(
    replay: Vec<BroadcastEvent<DatasetChunk<WirePayload>>>,
    live: mpsc::UnboundedReceiver<DatasetWireEvent>,
    owns: impl Fn(u64) -> bool,
    timeout: std::time::Duration,
) -> anyhow::Result<DatasetIndex<WirePayload>> {
    build_owned_wire_index(replay, live, owns, Some(timeout)).await
}

/// Controller-owned admission boundary for Velo request fan-out replay.
pub(crate) struct DatasetWirePublisher {
    publisher: DatasetPublisher<WirePayload>,
    replay_event_bytes: usize,
    replay_len: usize,
}

impl DatasetWirePublisher {
    /// Create an empty checked publisher.
    pub(crate) fn new() -> Self {
        Self {
            publisher: DatasetPublisher::new(),
            replay_event_bytes: 0,
            replay_len: 0,
        }
    }

    /// Clone the publisher for a test's direct subscription. Production takes
    /// ownership via `into_publisher`; this clone accessor exists for tests only.
    #[cfg(test)]
    pub(crate) fn publisher(&self) -> DatasetPublisher<WirePayload> {
        self.publisher.clone()
    }

    /// Number of accepted chunks.
    pub(crate) fn chunk_count(&self) -> u64 {
        self.publisher.chunk_count()
    }

    /// Admit a live event and its complete candidate replay before mutation.
    pub(crate) fn add(
        &mut self,
        requests: Vec<DatasetRequest<WirePayload>>,
    ) -> anyhow::Result<u64> {
        let chunk = DatasetChunk {
            chunk_id: self.publisher.chunk_count(),
            requests,
        };
        let event = BroadcastEvent::Item(&chunk);
        let event_bytes = rmp_serde::to_vec(&event)
            .map_err(|error| anyhow::anyhow!("encode dataset wire event: {error}"))?
            .len();
        let replay_event_bytes = self
            .replay_event_bytes
            .checked_add(event_bytes)
            .ok_or_else(|| anyhow::anyhow!("dataset replay size overflow"))?;
        let replay_len = self
            .replay_len
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("dataset replay length overflow"))?;
        if Self::sealed_replay_size(replay_event_bytes, replay_len)? > dataset_wire_output_limit()?
        {
            anyhow::bail!("dataset wire value exceeds the protocol output limit");
        }

        let chunk_id = self.publisher.add(chunk.requests);
        self.replay_event_bytes = replay_event_bytes;
        self.replay_len = replay_len;
        Ok(chunk_id)
    }

    /// Seal the replay after every add admitted its prospective terminal form.
    pub(crate) fn finalize(&self) -> anyhow::Result<()> {
        self.publisher.finalize();
        Ok(())
    }

    /// Consume this boundary after the controller has sealed it.
    pub(crate) fn into_publisher(self) -> DatasetPublisher<WirePayload> {
        self.publisher
    }

    fn sealed_replay_size(event_bytes: usize, replay_len: usize) -> anyhow::Result<usize> {
        let (reply_fixed, terminal_bytes) = sealed_replay_fixed_bytes()?;
        let count = replay_len
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("dataset replay length overflow"))?;
        let array_header = match count {
            0..=15 => 1,
            16..=65_535 => 3,
            _ => 5,
        };
        reply_fixed
            .checked_add(array_header)
            .and_then(|size| size.checked_add(event_bytes))
            .and_then(|size| size.checked_add(terminal_bytes))
            .ok_or_else(|| anyhow::anyhow!("dataset replay size overflow"))
    }

    #[cfg(test)]
    fn tracked_sealed_replay_size(&self) -> usize {
        Self::sealed_replay_size(self.replay_event_bytes, self.replay_len)
            .expect("tracked replay size is bounded")
    }
}

/// Controller-side dataset service. Holds the velo instance so the handler + per-worker-group
/// pumps outlive it.
pub struct DatasetServer {
    _velo: std::sync::Arc<Velo>,
}

/// The publish path's explicit per-member pull descriptors: staged shards
/// are answered from this record, never by an ambiguous registry lookup.
/// One in-flight shard per member; a re-publish is refused while the previous
/// shard is still live (staging never deletes a live entry).
pub(crate) type DatasetDescriptorMap = std::sync::Arc<
    std::sync::Mutex<
        std::collections::HashMap<u32, crate::distributed::rendezvous_pull::TransferDescriptor>,
    >,
>;

impl DatasetServer {
    /// Register the `subscribe` handler on `velo`, serving the given `publisher`. Each
    /// subscribing worker group gets the current replay and a pump forwarding the live tail.
    /// When `pull_descriptors` is present (the run opted into rendezvous-pull), the
    /// subscribe reply carries the member's explicit staged-shard descriptor and no
    /// pump runs.
    pub(crate) fn bind(
        velo: std::sync::Arc<Velo>,
        publisher: DatasetPublisher<WirePayload>,
        guard: std::sync::Arc<AdmittedSessionGuard>,
        pull_descriptors: Option<DatasetDescriptorMap>,
    ) -> anyhow::Result<Self> {
        let push_velo = velo.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_DATASET_SUBSCRIBE, move |ctx: Context| {
                let publisher = publisher.clone();
                let push_velo = push_velo.clone();
                let guard = guard.clone();
                let pull_descriptors = pull_descriptors.clone();
                async move {
                    // Admit the caller from the committed roster: connection
                    // provenance, never payload claims.
                    let admitted = guard
                        .open_worker(MacPurpose::DatasetSubscribe, &ctx)
                        .map_err(|error| anyhow::anyhow!("AdmissionRejected: {error}"))?;
                    let request: DatasetSubscribeRequest = rmp_serde::from_slice(&admitted.payload)
                        .map_err(|error| anyhow::anyhow!("subscribe request decode: {error}"))?;
                    anyhow::ensure!(
                        admitted.member == MemberId::WorkerGroup(request.worker_group_id),
                        "AdmissionRejected"
                    );
                    let member = admitted.member;
                    let peer = admitted.peer.clone();
                    push_velo
                        .register_peer(peer)
                        .map_err(|error| anyhow::anyhow!("register_peer worker group: {error}"))?;

                    // Pull mode: the publish path staged this member's shard; the
                    // reply carries its explicit descriptor and no pump runs.
                    if let Some(descriptors) = &pull_descriptors {
                        let descriptor = descriptors
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .get(&request.worker_group_id)
                            .cloned()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "no staged shard descriptor for worker group {}",
                                    request.worker_group_id
                                )
                            })?;
                        let reply = DatasetSubscribeReply {
                            replay: Vec::new(),
                            descriptor: Some(descriptor),
                        };
                        let bytes = zpack(&reply)?;
                        return guard
                            .submit_controller(
                                member,
                                MacPurpose::DatasetSubscribeReply,
                                Bytes::from(bytes),
                                |_peer, framed| async move { framed },
                            )
                            .await
                            .map(Some)
                            .map_err(|error| {
                                anyhow::anyhow!("frame DatasetSubscribeReply: {error}")
                            });
                    }

                    let Subscription { replay, mut live } = publisher.attach_raw();

                    let pump_guard = guard.clone();
                    // Must outlive this handler, which returns once the subscription is
                    // registered; the pump keeps forwarding live events to the peer after that.
                    tokio::spawn(async move {
                        while let Some(event) = live.recv().await {
                            let terminal = matches!(event, BroadcastEvent::Finalized);
                            let wire_event = match event {
                                BroadcastEvent::Item(chunk) => DatasetWireEvent::Item(chunk),
                                BroadcastEvent::Finalized => DatasetWireEvent::Finalized,
                            };
                            let body = match zpack(&wire_event) {
                                Ok(body) => body,
                                Err(error) => {
                                    let failed = DatasetWireEvent::Failed(error.to_string());
                                    let Ok(body) = zpack(&failed) else {
                                        break;
                                    };
                                    let _ = pump_guard
                                        .submit_controller(
                                            member,
                                            MacPurpose::DatasetPush,
                                            Bytes::from(body),
                                            |_peer, framed| {
                                                let pump_velo = push_velo.clone();
                                                async move {
                                                    match pump_velo.am_send(HANDLER_DATASET_CHUNK) {
                                                        Ok(builder) => builder
                                                            .raw_payload(framed)
                                                            .instance(_peer.instance_id())
                                                            .send()
                                                            .await
                                                            .is_ok(),
                                                        Err(_) => false,
                                                    }
                                                }
                                            },
                                        )
                                        .await;
                                    break;
                                }
                            };
                            let sent = pump_guard
                                .submit_controller(
                                    member,
                                    MacPurpose::DatasetPush,
                                    Bytes::from(body),
                                    |peer, framed| {
                                        let pump_velo = push_velo.clone();
                                        async move {
                                            match pump_velo.am_send(HANDLER_DATASET_CHUNK) {
                                                Ok(builder) => builder
                                                    .raw_payload(framed)
                                                    .instance(peer.instance_id())
                                                    .send()
                                                    .await
                                                    .is_ok(),
                                                Err(_) => false,
                                            }
                                        }
                                    },
                                )
                                .await;
                            if !matches!(sent, Ok(true)) || terminal {
                                break;
                            }
                        }
                    });

                    let reply = DatasetSubscribeReply {
                        replay,
                        descriptor: None,
                    };
                    let bytes = zpack(&reply)?;
                    guard
                        .submit_controller(
                            member,
                            MacPurpose::DatasetSubscribeReply,
                            Bytes::from(bytes),
                            |_peer, framed| async move { framed },
                        )
                        .await
                        .map(Some)
                        .map_err(|error| anyhow::anyhow!("frame DatasetSubscribeReply: {error}"))
                }
            })
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering dataset subscribe handler: {error}"))?;
        Ok(Self { _velo: velo })
    }

    /// Stage one pull shard per planned worker group: the member's OWNED slice
    /// of the finalized replay, bound to its exact committed instance and
    /// recorded in `descriptors` for the subscribe handler to answer.
    ///
    /// The shard filter is the production partition rule (`request_id %
    /// planned == member`, the same rule the worker's owned-index filter
    /// applies), keeping the global request ids and the terminal marker and
    /// dropping chunks the filter empties — so aggregate staged bytes across
    /// the plan stay O(dataset), not O(members × dataset). Encoding happens
    /// before anything is staged; a mid-plan stage failure tears the plane's
    /// staged entries down and fails the run rather than stranding the early
    /// members.
    ///
    /// The controller calls this after every planned member's admission is
    /// committed (post-preflight) and before START completes — the only point
    /// where every consumer instance is known to the guard and no worker group
    /// can have subscribed yet (subscribe happens after a worker observes
    /// START, and START requires every planned member's arrival). A missing
    /// peer or a re-stage over a live entry fails closed: a second publish
    /// would strand the first member's staged transfer, which the engine's
    /// contract forbids deleting.
    pub(crate) fn stage_dataset_shards(
        engine: &crate::distributed::rendezvous_pull::PullEngine,
        descriptors: &DatasetDescriptorMap,
        replay: &[BroadcastEvent<DatasetChunk<WirePayload>>],
        guard: &AdmittedSessionGuard,
        planned: u32,
    ) -> anyhow::Result<()> {
        // Phase 1 — encode every member's owned shard BEFORE the engine is
        // touched: an encode failure stages nothing. Each member's shard
        // borrows the replay's request payloads rather than copying them, so
        // staging the whole plan does not duplicate the dataset.
        let mut bodies = Vec::with_capacity(planned as usize);
        for id in 0..planned {
            let shard: Vec<BroadcastEvent<DatasetChunk<&WirePayload>>> = replay
                .iter()
                .filter_map(|event| match event {
                    BroadcastEvent::Item(chunk) => {
                        let requests: Vec<DatasetRequest<&WirePayload>> = chunk
                            .requests
                            .iter()
                            .filter(|request| {
                                request.request_id % u64::from(planned) == u64::from(id)
                            })
                            .map(|request| DatasetRequest {
                                request_id: request.request_id,
                                payload: &request.payload,
                            })
                            .collect();
                        (!requests.is_empty()).then_some(BroadcastEvent::Item(DatasetChunk {
                            chunk_id: chunk.chunk_id,
                            requests,
                        }))
                    }
                    BroadcastEvent::Finalized => Some(BroadcastEvent::Finalized),
                })
                .collect();
            bodies.push(zpack(&shard)?);
        }

        // Phase 2 — one critical section: refuse any re-stage before touching
        // the engine, then stage + record each member. A mid-plan failure
        // rolls the whole plane back so no early member's transfer strands.
        let mut map = descriptors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for id in 0..planned {
            if map.contains_key(&id) {
                anyhow::bail!("worker group {id} already has a live staged shard");
            }
        }
        let result = (|| {
            for (id, body) in bodies.into_iter().enumerate() {
                let id = id as u32;
                let member = MemberId::WorkerGroup(id);
                let peer = guard
                    .peer(member)
                    .ok_or_else(|| anyhow::anyhow!("no committed peer for planned {member:?}"))?;
                let descriptor = engine
                    .stage_dataset(Bytes::from(body), peer.instance_id())
                    .map_err(|error| {
                        anyhow::anyhow!("stage dataset shard for {member:?}: {error}")
                    })?;
                map.insert(id, descriptor);
            }
            Ok(())
        })();
        if result.is_err() {
            map.clear();
            drop(map);
            engine.teardown();
        }
        result
    }

    /// The publisher's complete finalized replay: every chunk plus the
    /// terminal marker. The publisher must be finalized first. The pull plane
    /// stages each member's owned shard filtered from this replay; the push
    /// plane's subscribe handler replays it as-is.
    pub(crate) fn finalized_replay(
        publisher: &DatasetPublisher<WirePayload>,
    ) -> Vec<BroadcastEvent<DatasetChunk<WirePayload>>> {
        publisher.attach_raw().replay
    }
}

/// Worker-group-side dataset client.
pub struct DatasetClient;

impl DatasetClient {
    /// Subscribe to the controller's dataset broadcast and build this worker group's owned index
    /// (the requests where `owns(request_id)`), draining to `finalize`. RAM is O(owned)
    /// even though every chunk is observed.
    ///
    /// `pull_engine` is this worker's engine when the run opted into
    /// rendezvous-pull: the subscribe reply then carries this member's explicit
    /// staged-shard descriptor, pulled through the engine (the pull is
    /// fetch-and-release). A descriptor reply with no engine fails closed.
    pub(crate) async fn build_owned_index(
        velo: std::sync::Arc<Velo>,
        controller: &PeerInfo,
        worker_group_id: u32,
        guard: &std::sync::Arc<AdmittedSessionGuard>,
        owns: impl Fn(u64) -> bool,
        pull_engine: Option<&crate::distributed::rendezvous_pull::PullEngine>,
    ) -> anyhow::Result<DatasetIndex<WirePayload>> {
        let (tx, live) = mpsc::unbounded_channel::<DatasetWireEvent>();
        let chunk_guard = guard.clone();
        velo.register_handler(
            Handler::am_handler_async(HANDLER_DATASET_CHUNK, move |ctx: Context| {
                let tx = tx.clone();
                let guard = chunk_guard.clone();
                async move {
                    // Admit each pushed chunk from the committed controller session.
                    let admitted = guard
                        .open_controller(MacPurpose::DatasetPush, &ctx)
                        .map_err(|error| anyhow::anyhow!("dataset push rejected: {error}"))?;
                    let event: DatasetWireEvent = zunpack(&admitted.payload)?;
                    let _ = tx.send(event);
                    Ok(())
                }
            })
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering dataset chunk handler: {error}"))?;

        velo.register_peer(controller.clone())
            .map_err(|error| anyhow::anyhow!("register_peer controller: {error}"))?;

        if guard.worker_group_id() != Some(worker_group_id) {
            anyhow::bail!("dataset guard does not match the worker group identity");
        }
        let request = DatasetSubscribeRequest { worker_group_id };
        let body = rmp_serde::to_vec(&request)
            .map_err(|error| anyhow::anyhow!("encode DatasetSubscribeRequest: {error}"))?;
        let reply_bytes = guard
            .submit_worker(
                MacPurpose::DatasetSubscribe,
                Bytes::from(body),
                |peer, framed| {
                    let velo = velo.clone();
                    async move {
                        velo.unary(HANDLER_DATASET_SUBSCRIBE)
                            .map_err(|error| anyhow::anyhow!("dataset subscribe builder: {error}"))?
                            .raw_payload(framed)
                            .instance(peer.instance_id())
                            .send()
                            .await
                            .map_err(|error| anyhow::anyhow!("dataset subscribe send: {error}"))
                    }
                },
            )
            .await
            .map_err(|error| anyhow::anyhow!("dataset subscribe admission: {error}"))??;
        let reply_bytes = guard
            .open_controller_response(MacPurpose::DatasetSubscribeReply, controller, reply_bytes)
            .map_err(|error| anyhow::anyhow!("dataset subscribe reply rejected: {error}"))?;
        let reply: DatasetSubscribeReply = zunpack(&reply_bytes)?;

        // Pull mode: the reply carries this member's explicit staged-shard
        // descriptor. The pull is fetch-AND-release: a completed pull already
        // consumed the staged transfer (a partial pull leaves it to the
        // owner's expiry sweep), so nothing here releases again.
        let replay = if let Some(descriptor) = reply.descriptor {
            if descriptor.kind != crate::distributed::rendezvous_pull::TransferKind::Dataset
                || descriptor.owner_group.is_some()
                || descriptor.consumer != velo.instance_id()
            {
                anyhow::bail!("dataset pull descriptor does not match this worker group");
            }
            let Some(pull_engine) = pull_engine else {
                anyhow::bail!("controller offered a pull shard but this worker has no pull engine");
            };
            let body = pull_engine
                .pull(&descriptor)
                .await
                .map_err(|error| anyhow::anyhow!("dataset shard pull: {error}"))?;
            let pulled: Vec<BroadcastEvent<DatasetChunk<WirePayload>>> = zunpack(&body)?;
            tracing::info!(
                worker_group_id,
                transport = "velo",
                mode = "rendezvous-pull",
                "received dataset shard over velo"
            );
            pulled
        } else {
            reply.replay
        };

        build_owned_wire_index_with_timeout(replay, live, owns, DATASET_LIVE_PROGRESS_TIMEOUT).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::dataset_session::DatasetRequest;
    use crate::distributed::transport::connect::{BindSpec, build_velo};
    use aiperf_core::protocol::controller::join::TrustMode;

    #[test]
    fn zunpack_rejects_expansion_beyond_protocol_cap() {
        let packed = rmp_serde::to_vec(&vec![0_u8; 62]).expect("encode fixture");
        assert_eq!(packed.len(), 65, "fixture must exceed the supplied cap");
        let compressed = zstd::encode_all(packed.as_slice(), ZSTD_LEVEL).expect("compress fixture");

        let error = zunpack_with_limit::<Vec<u8>>(&compressed, 64).expect_err("must reject");

        assert!(error.to_string().contains("dataset wire value exceeds"));
    }

    #[test]
    fn zunpack_accepts_protocol_maximum() {
        let value = vec![0_u8; 61];
        let packed = rmp_serde::to_vec(&value).expect("encode fixture");
        assert_eq!(
            packed.len(),
            64,
            "fixture must exactly reach the supplied cap"
        );
        let compressed = zstd::encode_all(packed.as_slice(), ZSTD_LEVEL).expect("compress fixture");

        assert_eq!(
            zunpack_with_limit::<Vec<u8>>(&compressed, 64).expect("round trip"),
            value
        );
    }

    fn deterministic_incompressible_bytes(len: usize) -> Vec<u8> {
        let mut state = 0x4d59_5df4_d0f3_3173_u64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect()
    }

    struct BinaryPayload<'a>(&'a [u8]);

    impl Serialize for BinaryPayload<'_> {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            serializer.serialize_bytes(self.0)
        }
    }

    fn sample_chunk(chunk_id: u64, start: u64) -> DatasetChunk<WirePayload> {
        DatasetChunk {
            chunk_id,
            requests: (start..start + 4)
                .map(|request_id| DatasetRequest {
                    request_id,
                    payload: format!("payload-{request_id}").into_bytes(),
                })
                .collect(),
        }
    }

    /// `add` measures its prospective replay by serializing a *borrowed* chunk
    /// instead of cloning it. That must be byte-for-byte the owned encoding.
    #[test]
    fn borrowed_chunk_event_encodes_identically_to_the_owned_chunk() {
        let chunk = sample_chunk(2, 8);
        assert_eq!(
            rmp_serde::to_vec(&BroadcastEvent::Item(&chunk)).expect("encode borrowed chunk"),
            rmp_serde::to_vec(&BroadcastEvent::Item(chunk.clone())).expect("encode owned chunk"),
        );
    }

    /// Shard staging serializes a borrowed view of the replay's request
    /// payloads instead of cloning every request. The staged bytes must equal
    /// what the owned shard would have produced, for every member.
    #[test]
    fn borrowed_shard_encodes_identically_to_the_owned_shard() {
        let replay = [
            BroadcastEvent::Item(sample_chunk(0, 0)),
            BroadcastEvent::Item(sample_chunk(1, 4)),
            BroadcastEvent::Finalized,
        ];
        let planned = 2_u32;
        for id in 0..planned {
            let owned: Vec<BroadcastEvent<DatasetChunk<WirePayload>>> = replay
                .iter()
                .filter_map(|event| match event {
                    BroadcastEvent::Item(chunk) => {
                        let requests: Vec<DatasetRequest<WirePayload>> = chunk
                            .requests
                            .iter()
                            .filter(|request| {
                                request.request_id % u64::from(planned) == u64::from(id)
                            })
                            .cloned()
                            .collect();
                        (!requests.is_empty()).then_some(BroadcastEvent::Item(DatasetChunk {
                            chunk_id: chunk.chunk_id,
                            requests,
                        }))
                    }
                    BroadcastEvent::Finalized => Some(BroadcastEvent::Finalized),
                })
                .collect();
            let borrowed: Vec<BroadcastEvent<DatasetChunk<&WirePayload>>> = replay
                .iter()
                .filter_map(|event| match event {
                    BroadcastEvent::Item(chunk) => {
                        let requests: Vec<DatasetRequest<&WirePayload>> = chunk
                            .requests
                            .iter()
                            .filter(|request| {
                                request.request_id % u64::from(planned) == u64::from(id)
                            })
                            .map(|request| DatasetRequest {
                                request_id: request.request_id,
                                payload: &request.payload,
                            })
                            .collect();
                        (!requests.is_empty()).then_some(BroadcastEvent::Item(DatasetChunk {
                            chunk_id: chunk.chunk_id,
                            requests,
                        }))
                    }
                    BroadcastEvent::Finalized => Some(BroadcastEvent::Finalized),
                })
                .collect();
            assert_eq!(
                rmp_serde::to_vec(&owned).expect("encode owned shard"),
                rmp_serde::to_vec(&borrowed).expect("encode borrowed shard"),
                "member {id}'s staged shard must encode identically"
            );
        }
    }

    /// The cached fixed replay sizes must equal what the direct encoding of the
    /// two constant wire values computes.
    #[test]
    fn sealed_replay_fixed_bytes_matches_direct_encoding() {
        let reply_empty = rmp_serde::to_vec(&DatasetSubscribeReply {
            replay: Vec::new(),
            descriptor: None,
        })
        .expect("encode empty replay")
        .len();
        let terminal = rmp_serde::to_vec(&BroadcastEvent::<DatasetChunk<WirePayload>>::Finalized)
            .expect("encode terminal event")
            .len();
        assert_eq!(
            sealed_replay_fixed_bytes().expect("fixed replay sizes"),
            (reply_empty - 1, terminal)
        );
    }

    #[test]
    fn zpack_rejects_incompressible_value_at_the_frame_limit() {
        let old_limit = MAX_VELO_FRAME_BYTES;
        let value = deterministic_incompressible_bytes(old_limit - 5);
        assert_eq!(
            rmp_serde::to_vec(&BinaryPayload(&value))
                .expect("encode exact old-limit fixture")
                .len(),
            old_limit
        );

        let error = zpack(&BinaryPayload(&value)).expect_err("must reject before publish");

        assert!(error.to_string().contains("protocol output limit"));
    }

    #[test]
    fn zpack_round_trips_incompressible_value_at_safe_logical_limit() {
        let value = deterministic_incompressible_bytes(
            dataset_wire_output_limit().expect("safe limit") - 5,
        );

        let compressed = zpack(&BinaryPayload(&value)).expect("safe value must publish");

        assert_eq!(zunpack::<Vec<u8>>(&compressed).expect("round trip"), value);
    }

    #[test]
    fn zpack_rejects_incompressible_value_beyond_safe_logical_limit() {
        let value = deterministic_incompressible_bytes(
            dataset_wire_output_limit().expect("safe limit") - 4,
        );

        let error = zpack(&BinaryPayload(&value)).expect_err("must reject before publish");

        assert!(error.to_string().contains("protocol output limit"));
    }

    #[test]
    fn oversized_producer_chunk_does_not_advance_history() {
        let mut publisher = DatasetWirePublisher::new();
        let subscription = publisher.publisher().attach_raw();
        let oversized = vec![DatasetRequest {
            request_id: 0,
            payload: vec![u8::MAX; dataset_wire_output_limit().expect("safe limit") / 2],
        }];

        let error = publisher
            .add(oversized)
            .expect_err("must reject oversized chunk");

        assert!(error.to_string().contains("protocol output limit"));
        assert_eq!(publisher.chunk_count(), 0);
        assert!(subscription.replay.is_empty());
        assert!(subscription.live.is_empty());
    }

    #[test]
    fn checked_publisher_rejects_replay_growth_without_advancing_history() {
        let mut publisher = DatasetWirePublisher::new();
        let payload = vec![u8::MAX; dataset_wire_output_limit().expect("safe limit") / 4];

        publisher
            .add(vec![DatasetRequest {
                request_id: 0,
                payload: payload.clone(),
            }])
            .expect("first event fits");
        let error = publisher
            .add(vec![DatasetRequest {
                request_id: 1,
                payload,
            }])
            .expect_err("complete replay must reject");

        assert!(error.to_string().contains("protocol output limit"));
        assert_eq!(publisher.chunk_count(), 1);
    }

    #[test]
    fn add_rejects_when_only_the_prospective_terminal_replay_overflows() {
        let mut publisher = DatasetWirePublisher::new();
        let empty = DatasetChunk {
            chunk_id: 0,
            requests: vec![DatasetRequest {
                request_id: 0,
                payload: Vec::new(),
            }],
        };
        let empty_item = BroadcastEvent::Item(empty.clone());
        let item_base = rmp_serde::to_vec(&empty_item)
            .expect("encode empty item")
            .len();
        let item_one_byte = rmp_serde::to_vec(&BroadcastEvent::Item(DatasetChunk {
            chunk_id: 0,
            requests: vec![DatasetRequest {
                request_id: 0,
                payload: vec![u8::MAX],
            }],
        }))
        .expect("encode one-byte item")
        .len();
        let payload_byte_size = item_one_byte - item_base;
        let unsealed_base = rmp_serde::to_vec(&DatasetSubscribeReply {
            replay: vec![BroadcastEvent::Item(empty)],
            descriptor: None,
        })
        .expect("encode empty replay")
        .len();
        let limit = dataset_wire_output_limit().expect("safe limit");
        let mut payload = vec![u8::MAX; (limit - item_base.max(unsealed_base)) / payload_byte_size];
        let candidate = BroadcastEvent::Item(DatasetChunk {
            chunk_id: 0,
            requests: vec![DatasetRequest {
                request_id: 0,
                payload: payload.clone(),
            }],
        });
        let excess = rmp_serde::to_vec(&candidate)
            .expect("encode candidate item")
            .len()
            .saturating_sub(limit);
        payload.truncate(payload.len() - excess);
        let unsealed_candidate = DatasetSubscribeReply {
            replay: vec![BroadcastEvent::Item(DatasetChunk {
                chunk_id: 0,
                requests: vec![DatasetRequest {
                    request_id: 0,
                    payload: payload.clone(),
                }],
            })],
            descriptor: None,
        };
        let excess = rmp_serde::to_vec(&unsealed_candidate)
            .expect("encode candidate replay")
            .len()
            .saturating_sub(limit);
        payload.truncate(payload.len() - excess);
        let chunk = DatasetChunk {
            chunk_id: 0,
            requests: vec![DatasetRequest {
                request_id: 0,
                payload: payload.clone(),
            }],
        };
        let item = BroadcastEvent::Item(chunk.clone());
        assert!(zpack(&item).is_ok(), "item-only event fits");
        let unsealed = DatasetSubscribeReply {
            replay: vec![item.clone()],
            descriptor: None,
        };
        assert!(zpack(&unsealed).is_ok(), "unsealed replay fits");
        let sealed = DatasetSubscribeReply {
            replay: vec![item, BroadcastEvent::Finalized],
            descriptor: None,
        };
        assert!(
            zpack(&sealed).is_err(),
            "sealed replay exceeds the logical cap"
        );

        let error = publisher
            .add(vec![DatasetRequest {
                request_id: 0,
                payload,
            }])
            .expect_err("sealed replay must be admitted before history mutation");

        assert!(error.to_string().contains("protocol output limit"));
        assert_eq!(publisher.chunk_count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn failed_live_wire_event_returns_promptly() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(DatasetWireEvent::Failed("controller encode failed".into()))
            .expect("test receiver is live");

        let result = crate::distributed::testing::paused_timeout(
            std::time::Duration::from_millis(100),
            build_owned_wire_index(Vec::new(), rx, |_| true, None),
        )
        .await
        .expect("failed event must not hang");
        let Err(error) = result else {
            panic!("failed event must reach the worker group");
        };

        assert!(error.to_string().contains("controller encode failed"));
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_live_wire_stream_times_out() {
        let (_tx, rx) = mpsc::unbounded_channel();

        let result = build_owned_wire_index_with_timeout(
            Vec::new(),
            rx,
            |_| true,
            std::time::Duration::from_millis(10),
        )
        .await;
        let Err(error) = result else {
            panic!("stalled live stream must fail");
        };

        assert!(error.to_string().contains("timed out"));
    }

    #[tokio::test(start_paused = true)]
    async fn progressing_live_wire_stream_does_not_use_a_global_timeout() {
        // Each 10ms paused gap fits a 15ms progress budget, while the whole
        // 40ms stream exceeds it: this distinguishes per-event from global bounds.
        let timeline = crate::distributed::paused_clock::PausedClock::new();
        let (tx, rx) = mpsc::unbounded_channel();
        // Must outlive this test fn's setup so the events trickle in concurrently
        // with `build_owned_wire_index_with_timeout` polling `rx` below.
        tokio::spawn(async move {
            for request_id in 0..3 {
                crate::distributed::paused_clock::PausedClock::sleep_for(
                    std::time::Duration::from_millis(10),
                )
                .await;
                tx.send(DatasetWireEvent::Item(DatasetChunk {
                    chunk_id: request_id,
                    requests: Vec::new(),
                }))
                .expect("test receiver is live");
            }
            crate::distributed::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_millis(10),
            )
            .await;
            tx.send(DatasetWireEvent::Finalized)
                .expect("test receiver is live");
        });

        build_owned_wire_index_with_timeout(
            Vec::new(),
            rx,
            |_| true,
            std::time::Duration::from_millis(15),
        )
        .await
        .expect("each live event arrives before the progress timeout");
        assert_eq!(timeline.elapsed(), std::time::Duration::from_millis(40));
    }

    #[test]
    fn tracked_sealed_replay_size_matches_messagepack_at_array_threshold() {
        let mut publisher = DatasetWirePublisher::new();
        for request_id in 0..16 {
            publisher
                .add(vec![DatasetRequest {
                    request_id,
                    payload: vec![0],
                }])
                .expect("small event fits");
        }

        let expected = rmp_serde::to_vec(&DatasetSubscribeReply {
            replay: (0..16)
                .map(|request_id| {
                    BroadcastEvent::Item(DatasetChunk {
                        chunk_id: request_id,
                        requests: vec![DatasetRequest {
                            request_id,
                            payload: vec![0],
                        }],
                    })
                })
                .chain(std::iter::once(BroadcastEvent::Finalized))
                .collect(),
            descriptor: None,
        })
        .expect("encode sealed replay")
        .len();

        assert_eq!(publisher.tracked_sealed_replay_size(), expected);
    }

    #[tokio::test]
    async fn worker_groups_build_disjoint_owned_indexes_over_velo() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let controller_velo = build_velo(BindSpec::TcpListener(listener))
            .await
            .expect("controller velo");
        let publisher = DatasetPublisher::<WirePayload>::new();
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 3).expect("controller guard");
        let _server = DatasetServer::bind(
            controller_velo.clone(),
            publisher.clone(),
            controller_guard.clone(),
            None,
        )
        .expect("bind");

        // Publish 12 requests in two chunks, then finalize.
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

        // Two worker groups (of 3) build their owned indexes over velo.
        let mut owned_all = Vec::new();
        for worker_group_id in [0u64, 1] {
            let worker_group_velo = build_velo(BindSpec::TcpLoopback)
                .await
                .expect("worker group velo");
            let controller = controller_velo.messenger().peer_info();
            // The admitted-session guard reads the peer through the messenger's
            // registry (a committed session pins the instance, but the frame's
            // provenance check reads the registry), so the fixture registers the
            // peer on the controller the way the join handshake would.
            controller_velo
                .register_peer(worker_group_velo.messenger().peer_info())
                .expect("register worker on the controller messenger");
            controller_guard
                .prepare(
                    MemberId::WorkerGroup(worker_group_id as u32),
                    [7; 16],
                    worker_group_velo.messenger().peer_info(),
                    None,
                )
                .expect("prepare worker session")
                .commit();
            let guard = AdmittedSessionGuard::worker(TrustMode::Token, worker_group_id as u32)
                .expect("worker guard");
            guard
                .prepare(
                    MemberId::WorkerGroup(worker_group_id as u32),
                    [7; 16],
                    controller.clone(),
                    None,
                )
                .expect("prepare controller session")
                .commit();
            let index = DatasetClient::build_owned_index(
                worker_group_velo,
                &controller,
                worker_group_id as u32,
                &guard,
                move |id| id % 3 == worker_group_id,
                None,
            )
            .await
            .expect("build index");
            let expected: Vec<u64> = (0..12).filter(|id| id % 3 == worker_group_id).collect();
            assert_eq!(
                index.owned_ids(),
                expected,
                "worker group {worker_group_id} owned set over velo"
            );
            assert_eq!(
                index
                    .get(worker_group_id)
                    .map(|p| String::from_utf8_lossy(p).into_owned()),
                Some(format!("req-{worker_group_id}"))
            );
            owned_all.extend(index.owned_ids());
        }
        assert_eq!(
            owned_all.len(),
            8,
            "worker groups 0 and 1 of 3 own 4 each, disjoint"
        );
    }

    /// The pull-plane fixture: one controller (velo + guard + engine + descriptor
    /// record + subscribe handler) serving `planned` admitted members, plus one
    /// real subscriber (velo + guard + engine) that pulls its shard. Non-subscriber
    /// members get a live loopback velo so their committed peers resolve the way
    /// the join handshake would leave them. All engines are owner-local, so the
    /// fixture body runs on a `LocalSet` and the rig retains them for its life.
    struct PullRig {
        /// Retained for the controller velo's lifetime (its handlers serve the
        /// plane); the rig never reads it directly.
        _controller_velo: std::sync::Arc<Velo>,
        controller_peer: PeerInfo,
        controller_guard: std::sync::Arc<AdmittedSessionGuard>,
        controller_engine: crate::distributed::rendezvous_pull::PullEngine,
        descriptors: DatasetDescriptorMap,
        /// Every planned member's velo; entry `subscriber` is the real worker's.
        member_velos: Vec<std::sync::Arc<Velo>>,
        worker_guard: std::sync::Arc<AdmittedSessionGuard>,
        worker_engine: crate::distributed::rendezvous_pull::PullEngine,
    }

    async fn pull_rig(
        publisher: DatasetPublisher<WirePayload>,
        planned: u32,
        subscriber: u32,
    ) -> (PullRig, crate::distributed::rendezvous_pull::PullHandle) {
        pull_rig_with_limits(
            publisher,
            planned,
            subscriber,
            crate::distributed::rendezvous_pull::PullLimits::default(),
        )
        .await
    }

    async fn pull_rig_with_limits(
        publisher: DatasetPublisher<WirePayload>,
        planned: u32,
        subscriber: u32,
        limits: crate::distributed::rendezvous_pull::PullLimits,
    ) -> (PullRig, crate::distributed::rendezvous_pull::PullHandle) {
        use crate::distributed::rendezvous_pull::PullEngine;

        let clock = || {
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                aiperf_core::clock::RealClock::from_anchor(
                    aiperf_core::clock::RealClockAnchor::now(),
                );
            clock
        };
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let controller_velo = build_velo(BindSpec::TcpListener(listener))
            .await
            .expect("controller velo");
        let controller_peer = controller_velo.messenger().peer_info();
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, planned).expect("controller guard");
        let descriptors: DatasetDescriptorMap = Default::default();
        let _server = DatasetServer::bind(
            controller_velo.clone(),
            publisher,
            controller_guard.clone(),
            Some(descriptors.clone()),
        )
        .expect("bind");
        let controller_engine = PullEngine::new(
            controller_velo.clone(),
            controller_guard.clone(),
            clock(),
            limits,
        )
        .expect("controller engine");

        // Commit every planned member the way the join handshake would: register
        // the peer on the controller's messenger (the guard's provenance check
        // reads the registry), then prepare + commit its session.
        let mut member_velos = Vec::new();
        for id in 0..planned {
            let member_velo = build_velo(BindSpec::TcpLoopback)
                .await
                .expect("member velo");
            // Both registry directions, the way the join handshake leaves them:
            // the member's peer on the controller's messenger (the guard's
            // provenance check reads it) and the controller's peer on the
            // member's messenger (the member's outbound RPCs dial it).
            controller_velo
                .register_peer(member_velo.messenger().peer_info())
                .expect("register member on the controller messenger");
            member_velo
                .register_peer(controller_peer.clone())
                .expect("register controller on the member messenger");
            controller_guard
                .prepare(
                    MemberId::WorkerGroup(id),
                    [7; 16],
                    member_velo.messenger().peer_info(),
                    None,
                )
                .expect("prepare member session")
                .commit();
            member_velos.push(member_velo);
        }

        let worker_guard =
            AdmittedSessionGuard::worker(TrustMode::Token, subscriber).expect("worker guard");
        worker_guard
            .prepare(
                MemberId::WorkerGroup(subscriber),
                [7; 16],
                controller_peer.clone(),
                None,
            )
            .expect("prepare controller session")
            .commit();
        let worker_engine = PullEngine::new(
            member_velos[subscriber as usize].clone(),
            worker_guard.clone(),
            clock(),
            crate::distributed::rendezvous_pull::PullLimits::default(),
        )
        .expect("worker engine");
        let controller_handle = controller_engine.handle();
        (
            PullRig {
                _controller_velo: controller_velo,
                controller_peer,
                controller_guard,
                controller_engine,
                descriptors,
                member_velos,
                worker_guard,
                worker_engine,
            },
            controller_handle,
        )
    }

    /// Stage the fixture's publisher through the rig for all `planned` members.
    fn stage_shards(rig: &PullRig, publisher: &DatasetPublisher<WirePayload>, planned: u32) {
        let replay = DatasetServer::finalized_replay(publisher);
        DatasetServer::stage_dataset_shards(
            &rig.controller_engine,
            &rig.descriptors,
            &replay,
            &rig.controller_guard,
            planned,
        )
        .expect("stage shards");
    }

    /// Pull mode round trip: the staged shard's explicit descriptor rides the
    /// subscribe reply, the worker pulls the exact body through its own engine,
    /// builds its owned index, and its release removes the staged entry.
    #[tokio::test]
    async fn pull_shard_round_trips_the_owned_index_and_releases() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(
                    (0..6)
                        .map(|request_id| DatasetRequest {
                            request_id,
                            payload: format!("req-{request_id}").into_bytes(),
                        })
                        .collect(),
                );
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 1, 0).await;
                stage_shards(&rig, &publisher, 1);
                // Exactly one live shard answers for the member before the pull.
                assert!(
                    controller_handle
                        .staged_descriptor(MemberId::WorkerGroup(0))
                        .is_some(),
                    "exactly one live shard staged for worker group 0"
                );

                let index = DatasetClient::build_owned_index(
                    rig.member_velos[0].clone(),
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    |_| true,
                    Some(&rig.worker_engine),
                )
                .await
                .expect("build index over pull");
                assert_eq!(index.owned_ids(), (0..6).collect::<Vec<_>>());
                assert_eq!(
                    index
                        .get(3)
                        .map(|p| String::from_utf8_lossy(p).into_owned()),
                    Some("req-3".to_owned()),
                    "the pulled body is byte-exact"
                );
                assert!(
                    controller_handle
                        .staged_descriptor(MemberId::WorkerGroup(0))
                        .is_none(),
                    "the completed pull consumed the staged shard (fetch-and-release)"
                );
            })
            .await;
    }

    #[tokio::test]
    async fn pull_shard_rejects_kind_owner_and_consumer_before_fetching() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for malformed in 0..3 {
                    let publisher = DatasetPublisher::<WirePayload>::new();
                    publisher.add(vec![DatasetRequest {
                        request_id: 0,
                        payload: b"body".to_vec(),
                    }]);
                    publisher.finalize();
                    let (rig, controller_handle) = pull_rig(publisher.clone(), 1, 0).await;
                    stage_shards(&rig, &publisher, 1);
                    {
                        let mut descriptors = rig.descriptors.lock().unwrap();
                        let descriptor = descriptors.get_mut(&0).unwrap();
                        match malformed {
                            0 => {
                                descriptor.kind =
                                    crate::distributed::rendezvous_pull::TransferKind::Artifact
                            }
                            1 => descriptor.owner_group = Some(0),
                            _ => descriptor.consumer = velo::InstanceId::new_v4(),
                        }
                    }
                    let error = DatasetClient::build_owned_index(
                        rig.member_velos[0].clone(),
                        &rig.controller_peer,
                        0,
                        &rig.worker_guard,
                        |_| true,
                        Some(&rig.worker_engine),
                    )
                    .await
                    .err()
                    .expect("malformed descriptor must be refused");
                    assert!(
                        error
                            .to_string()
                            .contains("dataset pull descriptor does not match"),
                        "{error:#}"
                    );
                    assert!(
                        controller_handle
                            .staged_descriptor(MemberId::WorkerGroup(0))
                            .is_some(),
                        "refusal must not fetch or release the staged body"
                    );
                }
            })
            .await;
    }

    /// Integrity: a descriptor whose checksum no longer matches the staged body
    /// is refused at the metadata cross-check before any chunk moves.
    #[tokio::test]
    async fn pull_rejects_a_tampered_descriptor() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(vec![DatasetRequest {
                    request_id: 0,
                    payload: b"body".to_vec(),
                }]);
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 1, 0).await;
                stage_shards(&rig, &publisher, 1);
                let mut descriptor = controller_handle
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .expect("staged shard");
                descriptor.checksum[0] ^= 0xFF;
                let error = rig
                    .worker_engine
                    .pull(&descriptor)
                    .await
                    .expect_err("tampered checksum must fail");
                assert!(
                    matches!(
                        error,
                        crate::distributed::rendezvous_pull::PullError::DescriptorMismatch
                    ),
                    "unexpected error: {error:?}"
                );
            })
            .await;
    }

    /// Exact-consumer binding: a second admitted worker pulling the first
    /// member's shard is refused — the descriptor binds one consumer instance.
    #[tokio::test]
    async fn pull_rejects_the_wrong_consumer() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(vec![DatasetRequest {
                    request_id: 0,
                    payload: b"body".to_vec(),
                }]);
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 2, 0).await;
                stage_shards(&rig, &publisher, 1);
                let descriptor = controller_handle
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .expect("staged shard");

                // The second admitted member (committed by the rig) pulls the
                // first member's shard: unknown to the descriptor's consumer.
                let other_velo = rig.member_velos[1].clone();
                let other_guard =
                    AdmittedSessionGuard::worker(TrustMode::Token, 1).expect("other guard");
                other_guard
                    .prepare(
                        MemberId::WorkerGroup(1),
                        [7; 16],
                        rig.controller_peer.clone(),
                        None,
                    )
                    .expect("prepare controller session")
                    .commit();
                let reply = other_guard
                    .submit_worker(
                        MacPurpose::PullMetadataRequest,
                        Bytes::from(descriptor.transfer_id.to_be_bytes().to_vec()),
                        {
                            let velo = other_velo.clone();
                            move |peer, framed| {
                                let velo = velo.clone();
                                async move {
                                    velo.unary(
                                        crate::distributed::rendezvous_pull::HANDLER_METADATA,
                                    )
                                    .expect("metadata unary")
                                    .raw_payload(framed)
                                    .instance(peer.instance_id())
                                    .send()
                                    .await
                                    .expect("metadata send")
                                }
                            }
                        },
                    )
                    .await
                    .expect("admitted metadata round trip");
                let reply = other_guard
                    .open_controller_response(
                        MacPurpose::PullMetadataReply,
                        &rig.controller_peer,
                        reply,
                    )
                    .expect("reply opens");
                // Tag 0 is the sealed refusal: an authenticated wrong consumer
                // gets a refusal, not the transfer's shape.
                assert_eq!(reply[0], 0, "wrong consumer must be refused");
            })
            .await;
    }

    /// Per-member shards: the staged shard for member 1 of 3 contains exactly
    /// the requests the production partition rule assigns it (`id % 3 == 1`),
    /// with the global request ids preserved — a pull consumer that keeps
    /// EVERYTHING still lands exactly the owned set, because the server already
    /// filtered. The full owned-index path agrees.
    #[tokio::test]
    async fn pull_serves_each_member_its_owned_shard() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(
                    (0..12)
                        .map(|request_id| DatasetRequest {
                            request_id,
                            payload: format!("req-{request_id}").into_bytes(),
                        })
                        .collect(),
                );
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 3, 1).await;
                stage_shards(&rig, &publisher, 3);
                for id in 0..3 {
                    assert!(
                        controller_handle
                            .staged_descriptor(MemberId::WorkerGroup(id))
                            .is_some(),
                        "member {id} has its staged shard"
                    );
                }

                // Keep-everything consumer: proves the SHARD itself was filtered
                // (global request ids preserved, terminal marker kept).
                let index = DatasetClient::build_owned_index(
                    rig.member_velos[1].clone(),
                    &rig.controller_peer,
                    1,
                    &rig.worker_guard,
                    |_| true,
                    Some(&rig.worker_engine),
                )
                .await
                .expect("build index over pull");
                assert_eq!(
                    index.owned_ids(),
                    vec![1, 4, 7, 10],
                    "member 1 of 3 owns id % 3 == 1, with global ids"
                );
                assert_eq!(
                    index
                        .get(4)
                        .map(|p| String::from_utf8_lossy(p).into_owned()),
                    Some("req-4".to_owned()),
                    "shard payload is byte-exact"
                );
            })
            .await;
    }

    /// Aggregate staging accounting: 64 members each stage their owned shard
    /// under a byte budget barely over ONE encoded full replay — if the plane
    /// staged the whole body per member, 64 × body would blow the cap. Every
    /// member's descriptor answers afterwards.
    #[tokio::test]
    async fn pull_stages_64_members_within_one_dataset_budget() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                // Incompressible-ish payloads so encoded sizes are predictable.
                let mut body = Vec::with_capacity(256);
                for i in 0..256u32 {
                    body.push((i.wrapping_mul(2654435761) >> 24) as u8);
                }
                for chunk_start in (0..128).step_by(16) {
                    publisher.add(
                        (chunk_start..chunk_start + 16)
                            .map(|request_id| DatasetRequest {
                                request_id,
                                payload: body.clone(),
                            })
                            .collect(),
                    );
                }
                publisher.finalize();

                let full_body_len = zpack(&DatasetServer::finalized_replay(&publisher))
                    .expect("encode")
                    .len();
                let limits = crate::distributed::rendezvous_pull::PullLimits {
                    max_staged_bytes: full_body_len + 64 * 1024,
                    max_staged_items: 64,
                    ..crate::distributed::rendezvous_pull::PullLimits::default()
                };
                let (rig, controller_handle) =
                    pull_rig_with_limits(publisher.clone(), 64, 0, limits).await;
                stage_shards(&rig, &publisher, 64);

                for id in 0..64 {
                    assert!(
                        controller_handle
                            .staged_descriptor(MemberId::WorkerGroup(id))
                            .is_some(),
                        "member {id} has its staged shard within the shared budget"
                    );
                }
            })
            .await;
    }

    /// Restage refusal is checked BEFORE the engine is touched: a second
    /// publish over the live plan fails closed and stages nothing new — the
    /// original descriptor still answers with the same transfer id.
    #[tokio::test]
    async fn pull_restage_refuses_without_staging_again() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(vec![DatasetRequest {
                    request_id: 0,
                    payload: b"body".to_vec(),
                }]);
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 1, 0).await;
                stage_shards(&rig, &publisher, 1);
                let original = controller_handle
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .expect("staged shard")
                    .transfer_id;

                let replay = DatasetServer::finalized_replay(&publisher);
                let error = DatasetServer::stage_dataset_shards(
                    &rig.controller_engine,
                    &rig.descriptors,
                    &replay,
                    &rig.controller_guard,
                    1,
                )
                .expect_err("re-stage over a live entry must fail closed");
                assert!(
                    format!("{error:#}").contains("already has a live staged shard"),
                    "unexpected error: {error:#}"
                );
                assert_eq!(
                    controller_handle
                        .staged_descriptor(MemberId::WorkerGroup(0))
                        .expect("original shard still live")
                        .transfer_id,
                    original,
                    "the refusal staged nothing new"
                );
            })
            .await;
    }

    /// Mid-plan failure rolls the whole plan back: with only member 0 admitted
    /// but a plan of 2, member 0's stage succeeds and member 1's missing peer
    /// fails the call — the map is cleared and the engine torn down, so nothing
    /// strands and the plane reports itself closed to any later stage trial.
    #[tokio::test]
    async fn pull_mid_plan_failure_rolls_back_everything() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let publisher = DatasetPublisher::<WirePayload>::new();
                publisher.add(vec![DatasetRequest {
                    request_id: 0,
                    payload: b"body".to_vec(),
                }]);
                publisher.finalize();

                let (rig, controller_handle) = pull_rig(publisher.clone(), 1, 0).await;
                let replay = DatasetServer::finalized_replay(&publisher);
                let error = DatasetServer::stage_dataset_shards(
                    &rig.controller_engine,
                    &rig.descriptors,
                    &replay,
                    &rig.controller_guard,
                    2,
                )
                .expect_err("a planned member without a committed peer must fail the plan");
                assert!(
                    format!("{error:#}").contains("no committed peer"),
                    "unexpected error: {error:#}"
                );
                assert!(
                    controller_handle
                        .staged_descriptor(MemberId::WorkerGroup(0))
                        .is_none(),
                    "member 0's successfully staged shard was rolled back"
                );
                let again = DatasetServer::stage_dataset_shards(
                    &rig.controller_engine,
                    &rig.descriptors,
                    &replay,
                    &rig.controller_guard,
                    1,
                );
                assert!(
                    matches!(
                        again,
                        Err(ref error) if format!("{error:#}").contains("closed")
                    ),
                    "the torn-down plane refuses later staging: {}",
                    again.err().map(|e| format!("{e:#}")).unwrap_or_default()
                );
            })
            .await;
    }
}
