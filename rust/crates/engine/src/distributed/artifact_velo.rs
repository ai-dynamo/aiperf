// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded-memory cross-host artifact shipping over the **velo** streaming plane.
//!
//! This is the velo sibling of [`crate::distributed::artifact_shipping`] (raw-hyper
//! HTTP/1 + streaming zstd on a second port). It carries the exact same bytes —
//! per-record artifact files streamed as zstd chunks — but rides the SAME velo
//! instance/bootstrap the distributed control plane already uses (the controller's
//! `AIPERF_DISTRIBUTED_CONTROLLER_ADDR` endpoint, default port 9500), so no second port
//! for artifact uploads has to be exposed cross-host.
//!
//! ## Transport primitive
//!
//! velo exposes a native ordered, backpressured streaming primitive —
//! [`velo::StreamAnchor`] / [`velo::StreamSender`] (see the pinned velo dep,
//! `lib/velo/src/streaming/{anchor,sender,frame}.rs`; `Velo::create_anchor` /
//! `Velo::attach_anchor` in `lib/velo/src/lib.rs`). We use it directly rather than
//! an application-level windowed `am_send` scheme, because:
//!
//! - **Ordering is guaranteed.** The messenger AM dispatcher is explicitly
//!   unordered (velo deprecates `VeloFrameTransport` for exactly this), so a naive
//!   `am_send` chunk stream would need seq numbers + an unbounded reorder buffer.
//!   The anchor's `TcpFrameTransport` delivers frames in order.
//! - **Backpressure is built in.** [`velo::StreamSender::send`] awaits, so in-flight
//!   bytes stay `O(window · chunk)`, never `O(file)`.
//! - **No per-chunk lock.** Each file gets its own anchor with a dedicated
//!   consumer task, so there is no `Arc<Mutex<_>>` on the chunk path.
//!
//! ## Protocol
//!
//! The controller (data receiver) is the anchor **creator/consumer**; a worker group (data
//! sender) is the anchor **attacher/producer**. Three unary handlers frame each
//! file so the producer learns the handle and the consumer's commit is observable:
//!
//! - [`HANDLER_ARTIFACT_OPEN`] (unary): a worker group sends `OpenRequest`
//!   (`worker_group_id` and the relative artifact path). The admitted-session guard
//!   checks the actual sender and the artifact-open domain before the controller
//!   validates the path against the run allowlist and creates a per-file
//!   [`velo::StreamAnchor`], spawns a consumer that streaming-decompresses each
//!   frame into a `.part` file (bounded memory), and replies with the anchor
//!   `OpenReply::handle`.
//! - The worker group `attach_anchor`s that handle and streams zstd chunks
//!   ([`crate::distributed::artifact_shipping::FileCompressor`]), then `finalize`s.
//! - [`HANDLER_ARTIFACT_CLOSE`] (unary): the worker group blocks here until the controller's
//!   consumer task has committed (fsync + atomic rename) the `.part` file, so the
//!   worker group never reports done before the bytes are durably landed.
//! - [`HANDLER_ARTIFACT_DONE`] (unary): the worker group signals it has shipped every file;
//!   the controller's [`ArtifactVeloReceiver::wait_for_worker_groups`] barrier releases once
//!   all worker groups are done — the velo mirror of the HTTP `/worker_group/{id}/done` barrier.
//!
//! Bodies are `rmp-serde`; chunks are `Vec<u8>` velo stream items.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use bytes::Bytes;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use super::artifact_custody::{ArtifactCustody, ArtifactGeneration, ArtifactWrite};
use velo::{Context, Handler, PeerInfo, StreamAnchorHandle, StreamFrame, Velo};

use crate::distributed::admitted_session::{AdmittedIncarnation, AdmittedSessionGuard};
use crate::distributed::join::MemberId;
use crate::distributed::join::mac::MacPurpose;

use crate::distributed::artifact_shipping::{
    DecompressToFile, FileCompressor, commit_part_file, create_part_file,
    shippable_relatives_with_additional, validate_artifact_relpath,
};

/// Unary handler: open a per-file artifact stream and return its anchor handle.
pub const HANDLER_ARTIFACT_OPEN: &str = "aiperf.artifact.open";
/// Unary handler: wait for a per-file artifact stream to be committed on disk.
pub const HANDLER_ARTIFACT_CLOSE: &str = "aiperf.artifact.close";
/// Unary handler: a worker group signals it has shipped all of its artifact files.
pub const HANDLER_ARTIFACT_DONE: &str = "aiperf.artifact.done";

/// A worker group's request to open a per-file artifact stream. The session guard
/// checks its identity against the attributed admitted peer before opening the stream.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenRequest {
    worker_group_id: u32,
    /// The relative artifact path (validated against the run allowlist).
    rel: String,
    /// The pull plane: the descriptor of the body this worker staged for the
    /// controller to pull, when the run opted into rendezvous-pull. The explicit
    /// descriptor is the only artifact identity; nothing is looked up by
    /// consumer ambiguity.
    descriptor: Option<crate::distributed::rendezvous_pull::TransferDescriptor>,
}

/// The controller's reply to `OpenRequest`: the anchor handle the worker group attaches
/// to, plus the controller's full `PeerInfo`. The endpoint-first `velo.connect`
/// handshake does not always propagate the controller's STREAMING endpoint into the
/// worker-group-visible `PeerInfo` (it registers the peer for messaging), so the anchor
/// attach would fail with "peer not registered". Carrying the controller's complete
/// `peer_info()` here (which advertises the streaming key) lets the worker group
/// `register_peer` it before attaching, fanning the streaming endpoint out reliably.
#[derive(Debug, Serialize, Deserialize)]
struct OpenReply {
    handle: StreamAnchorHandle,
    /// The controller's full `PeerInfo` (`rmp`), advertising its streaming endpoint.
    controller_peer: Vec<u8>,
}

/// A worker group's request to wait for a per-file stream's on-disk commit.
#[derive(Debug, Serialize, Deserialize)]
struct CloseRequest {
    worker_group_id: u32,
    rel: String,
}

/// A worker group's signal that it has shipped every artifact file.
#[derive(Debug, Serialize, Deserialize)]
struct DoneRequest {
    worker_group_id: u32,
}

/// A unary reply carrying success or a `Display` error string.
#[derive(Debug, Serialize, Deserialize)]
struct Ack {
    ok: bool,
    error: Option<String>,
}

impl Ack {
    fn ok() -> Self {
        Self {
            ok: true,
            error: None,
        }
    }
    fn err(error: impl std::fmt::Display) -> Self {
        Self {
            ok: false,
            error: Some(error.to_string()),
        }
    }
}

/// One transfer's worker group, derived admitted generation and relative path.
type FileKey = (u32, [u8; 32], String);
type FileCompletion = watch::Receiver<Option<Result<(), String>>>;

/// Encode a value as an rmp `Bytes` unary reply.
fn encode_reply<T: Serialize>(value: &T) -> anyhow::Result<Option<Bytes>> {
    let bytes =
        rmp_serde::to_vec(value).map_err(|error| anyhow::anyhow!("encode reply: {error}"))?;
    Ok(Some(Bytes::from(bytes)))
}

/// Controller-side shared state for the velo artifact plane.
struct ReceiverState {
    /// Where worker group files land (`temp_root/worker-group-{id}/{rel}`).
    custody: ArtifactCustody,
    candidates: parking_lot::Mutex<HashMap<u32, (AdmittedIncarnation, Arc<ArtifactGeneration>)>>,
    guard: Arc<AdmittedSessionGuard>,
    #[cfg(test)]
    before_pull_commit: std::sync::Mutex<Option<Arc<PullCommitGate>>>,
    /// The exact set of relative artifact paths the run may ship (fail-closed).
    allowed: HashSet<String>,
    /// Per-file commit signals: OPEN stores the receiver, the consumer task fires the
    /// sender after fsync+rename, and CLOSE awaits the receiver. Each critical
    /// section is one map operation, so a panicking holder cannot tear an entry
    /// and the registry uses non-poisoning `parking_lot`.
    completions: parking_lot::Mutex<HashMap<FileKey, FileCompletion>>,
    /// Worker groups that have signaled DONE, published through a version-tracked [`watch`]
    /// so a completion landing between the barrier's size check and its `.await`
    /// still wakes it — the same lost-wakeup guard the HTTP barrier uses.
    done: watch::Sender<HashSet<u32>>,
}

impl ReceiverState {
    fn candidate(
        &self,
        group: u32,
        incarnation: &AdmittedIncarnation,
    ) -> Result<Arc<ArtifactGeneration>> {
        let identity = incarnation
            .artifact_generation_identity()
            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
        self.guard
            .with_current_incarnation(MemberId::WorkerGroup(group), incarnation, || {
                let mut candidates = self.candidates.lock();
                if let Some((previous, generation)) = candidates.get(&group) {
                    if previous.same(incarnation) {
                        return Ok(generation.clone());
                    }
                    generation
                        .revoke()
                        .context("accepted terminal artifact generation cannot be replaced")?;
                    self.done.send_modify(|done| {
                        done.remove(&group);
                    });
                    self.completions.lock().retain(|(id, _, _), _| *id != group);
                }
                let generation = self.custody.candidate(group, identity);
                candidates.insert(group, (incarnation.clone(), generation.clone()));
                Ok(generation)
            })
            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?
    }

    fn completed_current(&self, group: u32) -> bool {
        let candidate = self.candidates.lock().get(&group).cloned();
        candidate.is_some_and(|(incarnation, generation)| {
            if self.guard.owns_accepted_terminal(&incarnation) {
                return generation.is_complete();
            }
            self.guard
                .with_current_incarnation(MemberId::WorkerGroup(group), &incarnation, || {
                    generation.is_complete()
                })
                .unwrap_or(false)
        })
    }
}

/// The controller endpoint for the velo artifact plane: registers the
/// open/close/done handlers on the shared control-plane velo instance and exposes a
/// worker-group-completion barrier ([`wait_for_worker_groups`](Self::wait_for_worker_groups)).
///
/// Unlike the HTTP [`ArtifactUploadServer`](crate::distributed::artifact_shipping::ArtifactUploadServer),
/// this does NOT own a listener or a second port — it hangs handlers off the velo
/// instance the distributed control plane already bound, so artifact bytes ride the
/// one messaging endpoint.
pub struct ArtifactVeloReceiver {
    state: Arc<ReceiverState>,
    /// Held so the velo instance (and its registered handlers) outlives the receiver.
    _velo: Arc<Velo>,
}

impl ArtifactVeloReceiver {
    /// Borrow only an existing candidate for this exact authenticated identity.
    /// The caller revalidates current admission under the registry's seal lock
    /// before pinning; this getter never mints, replaces or infers a generation.
    pub(crate) fn generation_for_incarnation(
        &self,
        group: u32,
        incarnation: &AdmittedIncarnation,
    ) -> Option<Arc<ArtifactGeneration>> {
        self.state
            .candidates
            .lock()
            .get(&group)
            .filter(|(owner, _)| owner.same(incarnation))
            .map(|(_, generation)| generation.clone())
    }

    /// Register the artifact handlers on `velo`. `temp_root` is the controller's
    /// distributed scratch root (files land at `temp_root/worker-group-{id}/{rel}`); `allowed`
    /// is the exact set of relative artifact paths the run may ship.
    pub(crate) fn register(
        velo: Arc<Velo>,
        temp_root: PathBuf,
        allowed: HashSet<String>,
        guard: Arc<AdmittedSessionGuard>,
        pull: Option<crate::distributed::rendezvous_pull::PullHandle>,
    ) -> Result<Self> {
        let state = Arc::new(ReceiverState {
            custody: ArtifactCustody::new(temp_root),
            candidates: parking_lot::Mutex::new(HashMap::new()),
            guard: guard.clone(),
            #[cfg(test)]
            before_pull_commit: std::sync::Mutex::new(None),
            allowed,
            completions: parking_lot::Mutex::new(HashMap::new()),
            done: watch::Sender::new(HashSet::new()),
        });

        // OPEN (unary): register the worker group, create the per-file anchor + consumer,
        // reply with the handle. Capture a `Weak<Velo>` (not `Arc`) so the handler
        // does not form a reference cycle with the velo instance that owns it —
        // `create_anchor` lives on `Velo`, not the messenger `ctx.msg`.
        let open_state = state.clone();
        let open_velo = Arc::downgrade(&velo);
        let open_guard = guard.clone();
        let open_pull = pull.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_ARTIFACT_OPEN, move |ctx: Context| {
                let state = open_state.clone();
                let velo = open_velo.clone();
                let guard = open_guard.clone();
                let pull = open_pull.clone();
                async move {
                    let Some(velo) = velo.upgrade() else {
                        return Err(anyhow::anyhow!(
                            "velo instance dropped before artifact open"
                        ));
                    };
                    // Admit the caller from the committed roster: connection
                    // provenance, never payload claims.
                    let admitted = match guard.open_worker(MacPurpose::ArtifactOpen, &ctx) {
                        Ok(admitted) => admitted,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    let request: OpenRequest = match rmp_serde::from_slice(&admitted.payload) {
                        Ok(request) => request,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    if admitted.member != MemberId::WorkerGroup(request.worker_group_id) {
                        return encode_reply(&Ack::err("AdmissionRejected"));
                    }
                    let reply = handle_open(
                        &state,
                        &velo,
                        ctx,
                        request,
                        admitted.incarnation.clone(),
                        &pull,
                    )
                    .await;
                    frame_reply(
                        &guard,
                        admitted.member,
                        &admitted.incarnation,
                        MacPurpose::ArtifactOpen,
                        reply,
                    )
                    .await
                }
            })
            .build(),
        )
        .context("register artifact open handler")?;

        // CLOSE (unary): await the per-file commit, reply with its result.
        let close_state = state.clone();
        let close_guard = guard.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_ARTIFACT_CLOSE, move |ctx: Context| {
                let state = close_state.clone();
                let guard = close_guard.clone();
                async move {
                    let admitted = match guard.open_worker(MacPurpose::ArtifactClose, &ctx) {
                        Ok(admitted) => admitted,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    let request: CloseRequest = match rmp_serde::from_slice(&admitted.payload) {
                        Ok(request) => request,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    if admitted.member != MemberId::WorkerGroup(request.worker_group_id) {
                        return encode_reply(&Ack::err("AdmissionRejected"));
                    }
                    let reply = handle_close(&state, request, &admitted.incarnation).await;
                    frame_reply(
                        &guard,
                        admitted.member,
                        &admitted.incarnation,
                        MacPurpose::ArtifactClose,
                        reply,
                    )
                    .await
                }
            })
            .build(),
        )
        .context("register artifact close handler")?;

        // DONE (unary): mark the worker group done, wake the barrier.
        let done_state = state.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_ARTIFACT_DONE, move |ctx: Context| {
                let state = done_state.clone();
                let guard = guard.clone();
                async move {
                    let admitted = match guard.open_worker(MacPurpose::ArtifactDone, &ctx) {
                        Ok(admitted) => admitted,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    let request: DoneRequest = match rmp_serde::from_slice(&admitted.payload) {
                        Ok(request) => request,
                        Err(_) => return encode_reply(&Ack::err("AdmissionRejected")),
                    };
                    if admitted.member != MemberId::WorkerGroup(request.worker_group_id) {
                        return encode_reply(&Ack::err("AdmissionRejected"));
                    }
                    // Match the trusted debug-only HTTP DONE failure control;
                    // admission and authenticated reply framing remain mandatory.
                    #[cfg(debug_assertions)]
                    if matches!(aiperf_core::env::read_raw("AIPERF_TEST_FAIL_ARTIFACT_DONE"),
                        Ok(Some(value)) if value == "1")
                    {
                        return frame_reply(
                            &guard,
                            admitted.member,
                            &admitted.incarnation,
                            MacPurpose::ArtifactDone,
                            encode_reply(&Ack::err("trusted-test artifact done failure")),
                        )
                        .await;
                    }
                    // `send_modify` bumps the watch version even with no parked
                    // receiver, so a barrier not yet registered still observes this.
                    let generation =
                        state.candidate(request.worker_group_id, &admitted.incarnation)?;
                    let completed = guard
                        .with_current_incarnation(admitted.member, &admitted.incarnation, || {
                            generation.finish(|| {
                                state.done.send_modify(|done| {
                                    done.insert(request.worker_group_id);
                                })
                            })
                        })
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;

                    frame_reply(
                        &guard,
                        admitted.member,
                        &admitted.incarnation,
                        MacPurpose::ArtifactDone,
                        encode_reply(&match completed {
                            Ok(()) => Ack::ok(),
                            Err(error) => Ack::err(error),
                        }),
                    )
                    .await
                }
            })
            .build(),
        )
        .context("register artifact done handler")?;

        Ok(Self { state, _velo: velo })
    }

    /// Wait until every explicitly expected worker identity has signaled DONE.
    /// The velo mirror of the HTTP artifact barrier: it is keyed on identity,
    /// so an evicted group's retained DONE never releases it for a survivor.
    pub async fn wait_for_worker_groups(
        &self,
        expected_worker_groups: impl IntoIterator<Item = u32>,
        timeout: Duration,
    ) -> Result<()> {
        let expected = expected_worker_groups
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        let mut rx = self.state.done.subscribe();
        let wait = async {
            loop {
                let done = rx.borrow_and_update().clone();
                if expected.is_subset(&done)
                    && expected.iter().all(|id| self.state.completed_current(*id))
                {
                    return;
                }
                if rx.changed().await.is_err() {
                    return;
                }
            }
        };
        tokio::time::timeout(timeout, wait).await.map_err(|_| {
            let mut done = self.state.done.borrow().clone();
            done.retain(|id| self.state.completed_current(*id));
            let completed = done.intersection(&expected).count();
            let mut missing: Vec<u32> = expected.difference(&done).copied().collect();
            missing.sort_unstable();
            anyhow::anyhow!(
                "velo artifact barrier timed out after {timeout:?} with {completed} of {} \
                 expected worker groups done (missing worker groups: {missing:?})",
                expected.len(),
            )
        })
    }
}

/// Frame a reply to an admitted worker through the session's channel for the
/// request's purpose (the artifact purposes are bidirectional: the reply rides
/// the request's channel). Admission-rejected requests return their Ack
/// unframed — there is no committed session to frame with, and the caller's
/// reply validation fails closed on it.
async fn frame_reply(
    guard: &Arc<AdmittedSessionGuard>,
    member: MemberId,
    incarnation: &AdmittedIncarnation,
    purpose: MacPurpose,
    reply: anyhow::Result<Option<Bytes>>,
) -> anyhow::Result<Option<Bytes>> {
    let Some(bytes) = reply? else { return Ok(None) };
    let framed = guard
        .submit_controller_admission(
            member,
            incarnation,
            purpose,
            bytes,
            |_peer, framed| async move { framed },
        )
        .await
        .map_err(|error| anyhow::anyhow!("frame artifact reply: {error}"))?;
    Ok(Some(framed))
}

/// Handle an OPEN in pull mode: fetch the staged body through the handle (the
/// pull is fetch-and-release) and write it to the destination. The completion
/// slot resolves after the write so the CLOSE barrier observes the commit
/// exactly as the stream path's.
#[cfg(test)]
#[derive(Default)]
struct PullCommitGate {
    entered: tokio::sync::Notify,
    released: std::sync::Mutex<bool>,
    resume: std::sync::Condvar,
}

#[cfg(test)]
impl PullCommitGate {
    fn hold(&self) {
        self.entered.notify_one();
        let mut released = self.released.lock().unwrap();
        while !*released {
            released = self.resume.wait(released).unwrap();
        }
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.resume.notify_all();
    }
}

struct VeloArtifactWrite {
    custody: ArtifactWrite,
    guard: Arc<AdmittedSessionGuard>,
    incarnation: AdmittedIncarnation,
    group: u32,
}

impl VeloArtifactWrite {
    fn current(&self) -> std::io::Result<()> {
        self.guard
            .with_current_incarnation(MemberId::WorkerGroup(self.group), &self.incarnation, || {
                self.custody.current()
            })
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "artifact incarnation was replaced",
                )
            })?
    }

    fn commit(&self, action: impl FnOnce() -> std::io::Result<()>) -> std::io::Result<()> {
        self.guard
            .with_current_incarnation(MemberId::WorkerGroup(self.group), &self.incarnation, || {
                self.custody.commit(action)
            })
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "artifact incarnation was replaced",
                )
            })?
    }
}

async fn handle_open_pull(
    state: &Arc<ReceiverState>,
    write: VeloArtifactWrite,
    key: FileKey,
    descriptor: crate::distributed::rendezvous_pull::TransferDescriptor,
    pull: &crate::distributed::rendezvous_pull::PullHandle,
) -> anyhow::Result<Option<Bytes>> {
    let (commit_tx, commit_rx) = watch::channel(None);
    state.completions.lock().insert(key.clone(), commit_rx);
    let body = match pull.pull(&descriptor).await {
        Ok(body) => body,
        Err(error) => {
            state.completions.lock().remove(&key);
            return encode_reply(&Ack::err(format!("artifact pull: {error}")));
        }
    };
    #[cfg(test)]
    let gate = state.before_pull_commit.lock().unwrap().take();
    let result = tokio::task::spawn_blocking(move || {
        use std::io::Write as _;
        let dest = write.custody.path();
        create_part_file(&dest)
            .and_then(|(mut file, part)| {
                file.write_all(&body)?;
                #[cfg(test)]
                if let Some(gate) = gate {
                    gate.hold();
                }
                write.commit(|| commit_part_file(file, &part, &dest))
            })
            .map_err(|error| error.to_string())
    })
    .await
    .map_err(|error| anyhow::anyhow!("artifact write task: {error}"))?;
    commit_tx.send_replace(Some(result.clone()));
    match result {
        Ok(()) => {
            tracing::info!(
                worker_group_id = key.0,
                rel = key.2,
                transport = "velo",
                mode = "rendezvous-pull",
                "received artifact pull over velo"
            );
            encode_reply(&Ack::ok())
        }
        Err(error) => encode_reply(&Ack::err(error)),
    }
}

/// Handle an OPEN: validate the path, register the worker group peer, create the per-file
/// anchor + streaming-decompress consumer, and reply with the anchor handle.
async fn handle_open(
    state: &Arc<ReceiverState>,
    velo: &Arc<Velo>,
    ctx: Context,
    request: OpenRequest,
    incarnation: AdmittedIncarnation,
    pull: &Option<crate::distributed::rendezvous_pull::PullHandle>,
) -> anyhow::Result<Option<Bytes>> {
    // Validate the relative path against the run allowlist (fail closed on traversal
    // or unknown artifacts) before creating any anchor or file.
    let rel = match validate_artifact_relpath(&request.rel, &state.allowed) {
        Ok(rel) => rel,
        Err(error) => return encode_reply(&Ack::err(error)),
    };
    // Register the admitted shipping peer so the streaming attach routes back.
    ctx.msg
        .register_peer(incarnation.peer().clone())
        .map_err(|error| anyhow::anyhow!("register_peer artifact shipper: {error}"))?;

    let generation = state.candidate(request.worker_group_id, &incarnation)?;
    let key = (request.worker_group_id, generation.id, request.rel.clone());
    let custody = generation.begin(rel.to_str().context("invalid artifact path")?)?;
    let write = VeloArtifactWrite {
        custody,
        guard: state.guard.clone(),
        incarnation,
        group: request.worker_group_id,
    };

    // Pull mode: the worker staged the body in the store; fetch it through the
    // handle and write it. No anchor, no stream.
    if let Some(descriptor) = request.descriptor {
        let Some(pull) = pull else {
            return encode_reply(&Ack::err("rendezvous-pull is not enabled on this receiver"));
        };
        // Bind the descriptor to THIS OPEN's admitted attribution before any
        // pull: the controller only ever pulls a worker-owned artifact its own
        // instance staged for it, opened by the same worker group. A
        // descriptor naming another kind, another owner group, or another
        // consumer is a contract violation — refused without touching the
        // store, so the transfer it points at stays live for its real owner.
        if descriptor.kind != crate::distributed::rendezvous_pull::TransferKind::Artifact
            || descriptor.owner_group != Some(request.worker_group_id)
            || descriptor.consumer != velo.instance_id()
        {
            return encode_reply(&Ack::err(
                "artifact pull descriptor does not match this worker group",
            ));
        }
        return handle_open_pull(state, write, key, descriptor, pull).await;
    }

    // One anchor + consumer per file: no shared per-chunk lock.
    let anchor = velo.create_anchor::<Vec<u8>>();
    let handle = anchor.handle();

    let (commit_tx, commit_rx) = watch::channel(None);
    state.completions.lock().insert(key, commit_rx);

    let rel_label = request.rel.clone();
    let worker_group_id = request.worker_group_id;
    // Must outlive this handler, which returns immediately after registering
    // the completion slot; the stream keeps draining into `dest` after that.
    tokio::spawn(async move {
        let result = consume_stream_to_file(anchor, write).await;
        if let Ok(bytes) = &result {
            // A dedicated observable (mirrors the HTTP plane's "received artifact
            // upload over HTTP" line) so an operator/test can confirm the bytes really
            // crossed the velo stream. Enable with
            // `AIPERF_RUNNER_LOG=warn,aiperf_distributed_artifact=info`.
            tracing::info!(
                target: "aiperf_distributed_artifact",
                worker_group_id,
                artifact = %rel_label,
                transport = "velo",
                bytes = *bytes,
                "received artifact stream over velo"
            );
        }
        commit_tx.send_replace(Some(result.map(|_| ()).map_err(|error| error.to_string())));
    });

    let controller_peer = rmp_serde::to_vec(&velo.peer_info())
        .map_err(|error| anyhow::anyhow!("encode controller peer: {error}"))?;
    encode_reply(&OpenReply {
        handle,
        controller_peer,
    })
}

/// Drive one per-file [`velo::StreamAnchor`] to terminal, streaming each zstd chunk
/// into a `.part` file and atomically committing on `Finalized`. Bounded memory:
/// one chunk decompressed at a time (the sync zstd write is microsecond-scale and
/// off the benchmark hot path).
async fn consume_stream_to_file(
    mut anchor: velo::StreamAnchor<Vec<u8>>,
    write: VeloArtifactWrite,
) -> Result<u64> {
    let dest = write.custody.path();
    let mut sink = DecompressToFile::create(&dest)
        .with_context(|| format!("creating artifact sink {}", dest.display()))?;
    let mut received: u64 = 0;
    loop {
        let frame = tokio::select! {
            _ = write.incarnation.cancelled() => bail!("artifact incarnation was replaced"),
            _ = write.custody.cancelled() => bail!("artifact generation was replaced"),
            frame = anchor.next() => frame,
        };
        let Some(frame) = frame else {
            bail!("artifact stream ended without a Finalized sentinel")
        };
        write.current()?;
        match frame {
            Ok(StreamFrame::Item(chunk)) => {
                received += chunk.len() as u64;
                sink.write_chunk(&chunk).context("writing artifact chunk")?;
            }
            Ok(StreamFrame::Finalized) => {
                sink.finish_with(|file, part, dest| {
                    write.commit(|| commit_part_file(file, part, dest))
                })
                .context("committing artifact file")?;
                return Ok(received);
            }
            Ok(StreamFrame::Dropped) => {
                bail!("artifact stream sender dropped before finalize")
            }
            Ok(StreamFrame::Heartbeat) => {}
            Ok(other) => bail!("unexpected artifact stream sentinel: {other:?}"),
            Err(error) => bail!("artifact stream error: {error}"),
        }
    }
}

/// Handle a CLOSE: await the per-file commit and report its result.
async fn handle_close(
    state: &Arc<ReceiverState>,
    request: CloseRequest,
    incarnation: &AdmittedIncarnation,
) -> anyhow::Result<Option<Bytes>> {
    let generation = state.candidate(request.worker_group_id, incarnation)?;
    let key: FileKey = (request.worker_group_id, generation.id, request.rel.clone());
    let rx = state.completions.lock().get(&key).cloned();
    let Some(mut rx) = rx else {
        return encode_reply(&Ack::err(format!(
            "no open artifact stream for worker group {} {:?}",
            request.worker_group_id, request.rel
        )));
    };
    loop {
        if let Some(result) = rx.borrow_and_update().clone() {
            state
                .guard
                .with_current_incarnation(
                    MemberId::WorkerGroup(request.worker_group_id),
                    incarnation,
                    || (),
                )
                .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
            return encode_reply(&match result {
                Ok(()) => Ack::ok(),
                Err(error) => Ack::err(error),
            });
        }
        if rx.changed().await.is_err() {
            return encode_reply(&Ack::err("artifact consumer dropped before commit"));
        }
    }
}

/// Ship one worker group's per-record artifact files (+ `inputs.json`) to the controller
/// over the velo streaming plane, then signal DONE.
///
/// `velo` has the trusted controller peer locally registered by the caller;
/// `controller` is the resolved controller `PeerInfo`; `worker_group_dir` is this worker group's own
/// artifact dir; `relatives` is the set of relative artifact paths to ship (only
/// those present on disk are sent). Bounded memory: each file streams through a
/// [`FileCompressor`] over a bounded channel into a backpressured [`velo::StreamSender`].
pub(crate) async fn ship_worker_group_artifacts_velo(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    worker_group_dir: &Path,
    relatives: &[String],
) -> Result<()> {
    // Register the controller peer so the streaming (anchor-attach) transport can
    // resolve its endpoint — `velo.connect`'s `_hello` handshake registers the peer
    // for messaging, but the anchor attach dials the streaming transport, which needs
    // the peer fanned out to it explicitly (idempotent; a re-register is harmless).
    let _ = velo.register_peer(controller.clone());
    for rel in relatives {
        let src = worker_group_dir.join(rel);
        if !src.exists() {
            continue;
        }
        ship_one_velo(velo, controller, worker_group_id, guard, rel, &src)
            .await
            .with_context(|| {
                format!("worker group {worker_group_id} shipping artifact {rel:?} over velo")
            })?;
    }
    signal_done(velo, controller, worker_group_id, guard).await
}

/// Signal DONE: the controller's barrier releases once every worker group signals.
async fn signal_done(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
) -> Result<()> {
    let body = rmp_serde::to_vec(&DoneRequest { worker_group_id })
        .map_err(|error| anyhow::anyhow!("encode DoneRequest: {error}"))?;
    let reply = guard
        .submit_worker(
            MacPurpose::ArtifactDone,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    velo.unary(HANDLER_ARTIFACT_DONE)
                        .context("artifact done unary")?
                        .raw_payload(framed)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .context("sending artifact done")
                }
            },
        )
        .await
        .map_err(|error| anyhow::anyhow!("artifact done admission: {error}"))??;
    let reply = guard
        .open_controller_response(MacPurpose::ArtifactDone, controller, reply)
        .map_err(|error| anyhow::anyhow!("artifact done reply rejected: {error}"))?;
    let ack: Ack = rmp_serde::from_slice(&reply).context("decode done ack")?;
    ensure!(ack.ok, "controller nacked artifact done: {:?}", ack.error);
    Ok(())
}

/// Bound one artifact-control reply with the existing upload budget. Dropping
/// the timed-out send future cancels its local wait; the caller returns the
/// error through the process host's reply channel instead of parking finalization.
async fn artifact_response<T>(
    clock: &Rc<dyn aiperf_core::clock::Clock>,
    operation: &str,
    wait: impl Future<Output = T>,
) -> Result<T> {
    let budget = crate::distributed::artifact_shipping::artifact_upload_timeout();
    let budget_ns = i64::try_from(budget.as_nanos()).unwrap_or(i64::MAX);
    aiperf_core::clock::timeout(clock, budget_ns, wait)
        .await
        .map_err(|_| anyhow::anyhow!("artifact {operation} reply timed out after {budget:?}"))
}

/// Stream one file: OPEN → attach → pump zstd chunks (backpressured) → finalize →
/// CLOSE (awaits the controller commit). Compression runs on a blocking task feeding
/// a bounded channel; the whole file is never resident.
async fn ship_one_velo(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    rel: &str,
    src: &Path,
) -> Result<()> {
    // OPEN: authenticate our peer + path, then receive the anchor handle.
    ensure!(
        guard.worker_group_id() == Some(worker_group_id),
        "artifact guard does not match the worker group identity"
    );
    let open = OpenRequest {
        worker_group_id,
        rel: rel.to_owned(),
        descriptor: None,
    };
    let body =
        rmp_serde::to_vec(&open).map_err(|error| anyhow::anyhow!("encode OpenRequest: {error}"))?;
    let clock: Rc<dyn aiperf_core::clock::Clock> =
        aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now());
    let reply = artifact_response(
        &clock,
        "OPEN",
        guard.submit_worker(
            MacPurpose::ArtifactOpen,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    velo.unary(HANDLER_ARTIFACT_OPEN)
                        .context("artifact open unary")?
                        .raw_payload(framed)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .context("sending artifact open")
                }
            },
        ),
    )
    .await
    .map_err(|error| anyhow::anyhow!("artifact open admission: {error}"))???;
    let reply = guard
        .open_controller_response(MacPurpose::ArtifactOpen, controller, reply)
        .map_err(|error| anyhow::anyhow!("artifact open reply rejected: {error}"))?;
    // A validation failure comes back as an Ack (never an OpenReply); decode that
    // shape first so a rejected path surfaces a clean error, not a decode failure.
    if let Ok(ack) = rmp_serde::from_slice::<Ack>(&reply)
        && !ack.ok
    {
        bail!("controller rejected artifact open: {:?}", ack.error);
    }
    let open_reply: OpenReply = rmp_serde::from_slice(&reply).context("decode OpenReply")?;

    // Register the controller's full PeerInfo so its STREAMING endpoint is known to
    // this worker group's anchor transport before we attach (the connect handshake alone may
    // not have propagated it). Idempotent for the messaging side.
    let controller_full: PeerInfo =
        rmp_serde::from_slice(&open_reply.controller_peer).context("decode controller peer")?;
    let _ = velo.register_peer(controller_full);

    // Attach the backpressured sender to the controller's anchor.
    let sender = velo
        .attach_anchor::<Vec<u8>>(open_reply.handle)
        .await
        .map_err(|error| anyhow::anyhow!("attach artifact anchor: {error}"))?;

    // Producer: chunked read + zstd on a blocking task → bounded channel.
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(4);
    let path = src.to_path_buf();
    let producer = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        let mut compressor = FileCompressor::open(&path)?;
        while let Some(chunk) = compressor.next_chunk()? {
            if tx.blocking_send(chunk).is_err() {
                break; // receiver dropped (stream failed); stop early
            }
        }
        Ok(())
    });

    // Pump chunks into the backpressured velo sender (in-flight bytes O(window·chunk)).
    while let Some(chunk) = rx.recv().await {
        sender
            .send(chunk)
            .await
            .map_err(|error| anyhow::anyhow!("send artifact chunk: {error}"))?;
    }
    match producer.await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(error).context("streaming compress"),
        Err(join) => bail!("compression task panicked: {join}"),
    }
    sender
        .finalize()
        .map_err(|error| anyhow::anyhow!("finalize artifact stream: {error}"))?;

    // CLOSE: block until the controller has committed the file to disk.
    let close = CloseRequest {
        worker_group_id,
        rel: rel.to_owned(),
    };
    let body = rmp_serde::to_vec(&close)
        .map_err(|error| anyhow::anyhow!("encode CloseRequest: {error}"))?;
    let reply = artifact_response(
        &clock,
        "CLOSE",
        guard.submit_worker(
            MacPurpose::ArtifactClose,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    velo.unary(HANDLER_ARTIFACT_CLOSE)
                        .context("artifact close unary")?
                        .raw_payload(framed)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .context("sending artifact close")
                }
            },
        ),
    )
    .await
    .map_err(|error| anyhow::anyhow!("artifact close admission: {error}"))???;
    let reply = guard
        .open_controller_response(MacPurpose::ArtifactClose, controller, reply)
        .map_err(|error| anyhow::anyhow!("artifact close reply rejected: {error}"))?;
    let ack: Ack = rmp_serde::from_slice(&reply).context("decode close ack")?;
    ensure!(
        ack.ok,
        "controller failed to commit artifact {rel:?}: {:?}",
        ack.error
    );
    Ok(())
}

/// Ship one worker group's artifact files on the opt-in rendezvous-pull plane:
/// each file's body is staged in this worker's engine for the controller to
/// pull, and the OPEN carries the explicit descriptor. The default push planes
/// (pinned-TLS HTTP, velo stream) are unchanged.
pub(crate) async fn ship_worker_group_artifacts_pull(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    pull_engine: &crate::distributed::rendezvous_pull::PullEngine,
    worker_group_dir: &Path,
    relatives: &[String],
) -> Result<()> {
    let _ = velo.register_peer(controller.clone());
    for rel in relatives {
        let src = worker_group_dir.join(rel);
        if !src.exists() {
            continue;
        }
        ship_one_velo_pull(
            velo,
            controller,
            worker_group_id,
            guard,
            pull_engine,
            rel,
            &src,
        )
        .await
        .with_context(|| {
            format!("worker group {worker_group_id} pulling artifact {rel:?} over rendezvous")
        })?;
    }
    signal_done(velo, controller, worker_group_id, guard).await
}

/// Ship one file on the pull plane: bound the stage before allocating, stage
/// the body for the controller, then OPEN with the explicit descriptor and
/// CLOSE when the controller has committed the file.
/// Send the pull OPEN carrying an explicit descriptor and return the
/// controller's ack (refusals included — the caller decides whether a
/// rejected OPEN is an error).
async fn send_pull_open(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    rel: &str,
    descriptor: crate::distributed::rendezvous_pull::TransferDescriptor,
) -> Result<Ack> {
    let open = OpenRequest {
        worker_group_id,
        rel: rel.to_owned(),
        descriptor: Some(descriptor),
    };
    let body =
        rmp_serde::to_vec(&open).map_err(|error| anyhow::anyhow!("encode OpenRequest: {error}"))?;
    let reply = guard
        .submit_worker(
            MacPurpose::ArtifactOpen,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    velo.unary(HANDLER_ARTIFACT_OPEN)
                        .context("artifact open unary")?
                        .raw_payload(framed)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .context("sending artifact open")
                }
            },
        )
        .await
        .map_err(|error| anyhow::anyhow!("artifact open admission: {error}"))??;
    let reply = guard
        .open_controller_response(MacPurpose::ArtifactOpen, controller, reply)
        .map_err(|error| anyhow::anyhow!("artifact open reply rejected: {error}"))?;
    rmp_serde::from_slice(&reply).context("decode open ack")
}

async fn ship_one_velo_pull(
    velo: &Arc<Velo>,
    controller: &PeerInfo,
    worker_group_id: u32,
    guard: &Arc<AdmittedSessionGuard>,
    pull_engine: &crate::distributed::rendezvous_pull::PullEngine,
    rel: &str,
    src: &Path,
) -> Result<()> {
    ensure!(
        guard.worker_group_id() == Some(worker_group_id),
        "artifact guard does not match the worker group identity"
    );
    // Bound the stage before allocating: the file must fit the engine's staged
    // cap (the receiver's pull is bounded the same way).
    let cap = crate::distributed::rendezvous_pull::PullLimits::default().max_staged_bytes as u64;
    let len = std::fs::metadata(src)
        .with_context(|| format!("reading artifact metadata for {rel:?}"))?
        .len();
    ensure!(
        len <= cap,
        "artifact {rel:?} is {len} bytes, over the {cap}-byte staged cap"
    );
    let body = tokio::task::spawn_blocking({
        let src = src.to_path_buf();
        move || std::fs::read(&src)
    })
    .await
    .map_err(|error| anyhow::anyhow!("artifact read task panicked: {error}"))?
    .with_context(|| format!("reading artifact {rel:?}"))?;
    let descriptor = pull_engine
        .stage_artifact(Bytes::from(body), controller.instance_id())
        .map_err(|error| anyhow::anyhow!("stage artifact {rel:?}: {error}"))?;

    // OPEN with the explicit descriptor; the receiver pulls + writes + commits.
    let ack = send_pull_open(velo, controller, worker_group_id, guard, rel, descriptor).await?;
    ensure!(
        ack.ok,
        "controller rejected artifact pull open: {:?}",
        ack.error
    );

    // CLOSE: the pull path resolves the completion at OPEN; CLOSE observes it.
    let close = CloseRequest {
        worker_group_id,
        rel: rel.to_owned(),
    };
    let body = rmp_serde::to_vec(&close)
        .map_err(|error| anyhow::anyhow!("encode CloseRequest: {error}"))?;
    let reply = guard
        .submit_worker(
            MacPurpose::ArtifactClose,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    velo.unary(HANDLER_ARTIFACT_CLOSE)
                        .context("artifact close unary")?
                        .raw_payload(framed)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .context("sending artifact close")
                }
            },
        )
        .await
        .map_err(|error| anyhow::anyhow!("artifact close admission: {error}"))??;
    let reply = guard
        .open_controller_response(MacPurpose::ArtifactClose, controller, reply)
        .map_err(|error| anyhow::anyhow!("artifact close reply rejected: {error}"))?;
    let ack: Ack = rmp_serde::from_slice(&reply).context("decode close ack")?;
    ensure!(
        ack.ok,
        "controller failed to commit artifact {rel:?}: {:?}",
        ack.error
    );
    Ok(())
}

/// The relative artifact paths a run may ship over velo — identical to the HTTP
/// plane's set ([`crate::distributed::artifact_shipping::shippable_relatives`]), so the two transports ship the same files.
pub fn shippable_relatives_velo(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional: &[PathBuf],
) -> Result<Vec<String>> {
    shippable_relatives_with_additional(artifacts, additional)
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::transport::connect::{BindSpec, build_velo};
    use aiperf_core::protocol::controller::join::TrustMode;
    use std::io::Write;

    #[tokio::test(start_paused = true)]
    async fn artifact_open_and_close_reply_deadlines_release_pending_waits() {
        let clock: Rc<dyn aiperf_core::clock::Clock> =
            crate::distributed::paused_clock::PausedClock::new();
        for operation in ["OPEN", "CLOSE"] {
            let error = artifact_response(&clock, operation, std::future::pending::<()>())
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("artifact {operation} reply timed out")),
                "unexpected error: {error:#}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn velo_unexpected_done_does_not_satisfy_surviving_roster() {
        let controller_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("controller velo");
        let guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 3).expect("controller guard");
        let directory = tempfile::tempdir().unwrap();
        let receiver = ArtifactVeloReceiver::register(
            controller_velo,
            directory.path().to_path_buf(),
            HashSet::new(),
            guard,
            None,
        )
        .expect("register receiver");
        receiver.state.done.send_modify(|done| {
            done.insert(2);
        });

        let error = receiver
            .wait_for_worker_groups([0, 1], Duration::from_millis(50))
            .await
            .expect_err("an evicted uploader cannot stand in for surviving workers");
        let message = error.to_string();
        assert!(message.contains("with 0 of 2"), "{message}");
        assert!(
            message.contains("missing worker groups: [0, 1]"),
            "{message}"
        );
    }

    /// The worker-side guard with its controller session committed.
    fn worker_guard(controller_peer: &PeerInfo, worker_group_id: u32) -> Arc<AdmittedSessionGuard> {
        let guard =
            AdmittedSessionGuard::worker(TrustMode::Token, worker_group_id).expect("worker guard");
        guard
            .prepare(
                MemberId::WorkerGroup(worker_group_id),
                [7; 16],
                controller_peer.clone(),
                None,
            )
            .expect("prepare controller session")
            .commit();
        guard
    }

    /// Commit one worker's peer into the controller guard's roster and register
    /// it on the controller's messenger (the production join's handshake does
    /// both; the guard's provenance check reads the registry).
    async fn admit_worker(
        controller_velo: &Arc<Velo>,
        controller_guard: &Arc<AdmittedSessionGuard>,
        worker_group_id: u32,
        worker_peer: PeerInfo,
    ) {
        controller_velo
            .register_peer(worker_peer.clone())
            .expect("register worker on the controller messenger");
        let mut prepared = controller_guard
            .prepare(
                MemberId::WorkerGroup(worker_group_id),
                [7; 16],
                worker_peer,
                None,
            )
            .expect("prepare worker session");
        prepared
            .encode_join_reply(Bytes::from_static(b"artifact-fixture-admission-one"))
            .await
            .expect("encode admitted reply");
        prepared.commit();
    }

    /// A deterministic pseudo-random payload of `len` bytes (no allocator noise).
    fn sample_bytes(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        while out.len() < len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    /// Set in the isolated child so the measured transfer runs exactly once
    /// with no other test allocating into the process-global probe interval.
    const LIVE_MEMORY_TEST_CHILD_ENV: &str = "AIPERF_ARTIFACT_VELO_LIVE_MEMORY_CHILD";
    const LIVE_MEMORY_TEST_NAME: &str = concat!(
        module_path!(),
        "::",
        "velo_stream_large_artifact_round_trips_with_bounded_memory"
    );
    /// Live-memory ceiling for the 64 MiB transfer, kept below the source size
    /// so a whole-file buffering regression still fails. Only the non-Windows
    /// branch asserts it: this test binary installs no counting allocator on
    /// Windows.
    #[cfg(not(windows))]
    const LIVE_MEMORY_CEILING_BYTES: u64 = 56 * 1024 * 1024;
    /// Wall-clock budget for the isolated child. A wedged transfer fails this
    /// test instead of parking the suite forever.
    const LIVE_MEMORY_CHILD_TIMEOUT: Duration = Duration::from_secs(300);
    /// Poll interval while the parent waits for the isolated child to exit.
    const LIVE_MEMORY_CHILD_POLL: Duration = Duration::from_millis(10);

    /// Run the measured transfer in an exact-filtered child process and fail
    /// loudly unless exactly one test ran and passed within the budget.
    ///
    /// This mirrors `run_isolated_child_test` but adds a deadline: the shared
    /// helper blocks on `Command::output()` with no bound, so a wedged velo
    /// stream would hang the whole suite instead of failing this test.
    fn run_live_memory_transfer_test_in_child() {
        let executable = std::env::current_exe().expect("current test executable");
        let test_name = LIVE_MEMORY_TEST_NAME
            .split_once("::")
            .map(|(_, crate_relative)| crate_relative)
            .unwrap_or(LIVE_MEMORY_TEST_NAME);
        let mut child = std::process::Command::new(executable)
            .args(["--exact", test_name, "--nocapture"])
            .env(LIVE_MEMORY_TEST_CHILD_ENV, "1")
            .env("RUST_TEST_THREADS", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn isolated child test");
        // Drain both pipes on their own threads so a child that fills a pipe
        // buffer while the parent is parked never deadlocks against it.
        let stdout = child.stdout.take().map(drain_child_pipe);
        let stderr = child.stderr.take().map(drain_child_pipe);

        // Count poll intervals instead of reading a clock: the test-gated
        // real-time gate counts `Instant::now`, and the deadline only has to be
        // approximate.
        let mut remaining_polls =
            LIVE_MEMORY_CHILD_TIMEOUT.as_millis() / LIVE_MEMORY_CHILD_POLL.as_millis();
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if remaining_polls == 0 => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "isolated child test {test_name} exceeded \
                         {LIVE_MEMORY_CHILD_TIMEOUT:?}; killed it"
                    );
                }
                Ok(None) => {
                    remaining_polls -= 1;
                    std::thread::park_timeout(LIVE_MEMORY_CHILD_POLL);
                }
                Err(error) => panic!("waiting for isolated child test {test_name}: {error}"),
            }
        };
        let stdout = stdout.map(join_child_pipe).unwrap_or_default();
        let stderr = stderr.map(join_child_pipe).unwrap_or_default();
        assert!(
            status.success(),
            "isolated child test {test_name} failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains("1 passed"),
            "isolated child test {test_name} ran zero tests — a stale --exact \
             name exits 0 on a zero-match\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    fn drain_child_pipe<R: std::io::Read + Send + 'static>(
        mut reader: R,
    ) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let mut buffer = Vec::new();
            let _ = reader.read_to_end(&mut buffer);
            String::from_utf8_lossy(&buffer).into_owned()
        })
    }

    fn join_child_pipe(handle: std::thread::JoinHandle<String>) -> String {
        handle.join().unwrap_or_default()
    }

    // Stream a large (64 MiB) synthetic artifact over two REAL velo instances on
    // loopback TCP and assert: (1) the receiver reassembles byte-identical, and
    // (2) the transfer's live memory growth is bounded (O(window·chunk)), not
    // O(file) — the whole file is never resident on either end.
    //
    // The bound reads the process-global allocation probe's high-water mark of
    // net outstanding bytes, not resident set size: the engine lib-test binary's
    // allocator is mimalloc, which retains freed pages in its arenas, so RSS no
    // longer tracks a stream's live bytes. That deliberately drops resident-set
    // coverage in favour of an allocator-independent live-memory bound. The
    // bound is enforced only where this test binary installs the counting
    // allocator (`cfg(all(test, not(windows)))` in the `aiperf_engine` crate root)
    // and the probe is not disabled by `AIPERF_BENCH_DISABLE_ALLOC_PROBE`;
    // elsewhere the test skips it with an explicit reason and still proves
    // byte-identical reassembly.
    #[test]
    fn velo_stream_large_artifact_round_trips_with_bounded_memory() {
        // The live-memory probe is process-wide, so the parent libtest process
        // can be polluted by unrelated concurrent unit tests. Run the real
        // transfer in an exact-filtered child process so the measurement
        // isolates the artifact stream itself rather than suite background
        // allocation noise.
        if std::env::var_os(LIVE_MEMORY_TEST_CHILD_ENV).is_none() {
            run_live_memory_transfer_test_in_child();
            return;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .expect("artifact-stream live-memory runtime");
        runtime.block_on(async {
            velo_stream_large_artifact_round_trips_with_bounded_memory_impl().await;
        });
    }

    async fn velo_stream_large_artifact_round_trips_with_bounded_memory_impl() {
        let dir = tempfile::tempdir().unwrap();

        // A 64 MB incompressible-ish artifact spanning ~1000 chunks.
        let payload_len = 64 * 1024 * 1024;
        let src_dir = dir.path().join("worker-group-src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let rel = "profile_export.jsonl";
        {
            let mut file = std::fs::File::create(src_dir.join(rel)).unwrap();
            file.write_all(&sample_bytes(payload_len)).unwrap();
        }
        let source_bytes = std::fs::read(src_dir.join(rel)).unwrap();

        let allowed: HashSet<String> = [rel.to_owned()].into_iter().collect();
        let landing = dir.path().join("controller-landing");

        // Controller velo + artifact receiver.
        let controller_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("controller velo");
        let controller_addr = controller_velo.messenger().peer_info();
        let controller_endpoint = {
            // Rebuild from a bound listener so the worker group can connect by endpoint.
            controller_addr.clone()
        };
        let _ = controller_endpoint;
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard");
        let receiver = ArtifactVeloReceiver::register(
            controller_velo.clone(),
            landing.clone(),
            allowed,
            controller_guard.clone(),
            None,
        )
        .expect("register receiver");

        // Worker group velo connects to the controller by its PeerInfo (loopback).
        let worker_group_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        // Register the controller peer directly (same as VeloWorkerGroupClient::connect).
        worker_group_velo
            .register_peer(controller_addr.clone())
            .expect("register controller peer");
        admit_worker(
            &controller_velo,
            &controller_guard,
            0,
            worker_group_velo.messenger().peer_info(),
        )
        .await;
        let guard = worker_guard(&controller_addr, 0);

        // Live-memory probe: the process-global outstanding total moves with
        // every alloc and free, so its high-water mark is the stream's live set
        // regardless of the allocator's arena retention. Start it after the
        // source bytes are read, so the fixture is not part of the measurement.
        let probe =
            aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe::start();

        ship_worker_group_artifacts_velo(
            &worker_group_velo,
            &controller_addr,
            0,
            &guard,
            &src_dir,
            &[rel.to_owned()],
        )
        .await
        .expect("ship over velo");

        receiver
            .wait_for_worker_groups(std::iter::once(0), Duration::from_secs(30))
            .await
            .expect("barrier");

        // Read the high-water mark HERE — before reading the landed file — so
        // the byte comparison below (another full `Vec<u8>` load) does not
        // inflate the measured peak.
        let peak =
            aiperf_core::host_probe::allocation_probe::process_global::outstanding_peak_bytes();
        let sample = probe.finish();

        // `outstanding_peak_bytes()` returns `None` when the probe is disabled
        // by `AIPERF_BENCH_DISABLE_ALLOC_PROBE`, and the engine lib-test binary
        // installs its counting allocator only on non-Windows. Neither case is
        // a measured zero, so skip the bound with an explicit reason rather
        // than assert against a reading nothing produced.
        #[cfg(not(windows))]
        {
            match peak {
                Some(peak) => {
                    assert!(
                        sample.allocation_count > 0,
                        "the live-memory probe observed no allocations during a \
                         {payload_len}-byte transfer — a zero reading here is not a \
                         measured zero"
                    );
                    assert!(
                        peak < LIVE_MEMORY_CEILING_BYTES,
                        "live memory peaked at {peak} bytes during a \
                         {payload_len}-byte transfer — not O(window · chunk)"
                    );
                }
                None => eprintln!(
                    "skipping the live-memory bound: the allocation probe is disabled \
                     by AIPERF_BENCH_DISABLE_ALLOC_PROBE"
                ),
            }
        }
        #[cfg(windows)]
        {
            // No counting allocator in this test binary on Windows, so the
            // probe cannot observe the transfer: a `Some(0)` would be "not
            // measured", not a measured zero.
            let _ = (peak, sample);
            eprintln!(
                "skipping the live-memory bound: this test binary installs no \
                 counting allocator on Windows"
            );
        }

        // Byte-identical reassembly.
        let landed = landing.join("worker-group-0").join(rel);
        assert_eq!(
            std::fs::read(&landed).unwrap(),
            source_bytes,
            "velo-shipped artifact landed byte-identical"
        );
    }

    // A path outside the run allowlist is rejected at OPEN (fail closed), and the
    // worker group surfaces a clean error rather than landing bytes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn velo_rejects_unallowed_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let src_dir = dir.path().join("worker-group-src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("secret.parquet"), b"nope").unwrap();

        let allowed: HashSet<String> = ["profile_export.jsonl".to_owned()].into_iter().collect();
        let controller_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("controller velo");
        let controller_peer = controller_velo.messenger().peer_info();
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard");
        let _receiver = ArtifactVeloReceiver::register(
            controller_velo.clone(),
            dir.path().join("landing"),
            allowed,
            controller_guard.clone(),
            None,
        )
        .expect("register");

        let worker_group_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        admit_worker(
            &controller_velo,
            &controller_guard,
            0,
            worker_group_velo.messenger().peer_info(),
        )
        .await;
        let guard = worker_guard(&controller_peer, 0);

        let result = ship_worker_group_artifacts_velo(
            &worker_group_velo,
            &controller_peer,
            0,
            &guard,
            &src_dir,
            &["secret.parquet".to_owned()],
        )
        .await;
        assert!(result.is_err(), "unallowed artifact must be rejected");
    }

    // A trusted controller peer plus a controller-minted credential carries the
    // streaming attach without Velo's endpoint-first `_hello` bootstrap.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn velo_stream_over_connect_by_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let src_dir = dir.path().join("worker-group-src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let rel = "inputs.json";
        std::fs::write(src_dir.join(rel), sample_bytes(200_000)).unwrap();
        let source_bytes = std::fs::read(src_dir.join(rel)).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let controller_velo = build_velo(BindSpec::TcpListener(listener))
            .await
            .expect("controller velo");
        let allowed: HashSet<String> = [rel.to_owned()].into_iter().collect();
        let landing = dir.path().join("landing");
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, 3).expect("controller guard");
        let receiver = ArtifactVeloReceiver::register(
            controller_velo.clone(),
            landing.clone(),
            allowed,
            controller_guard.clone(),
            None,
        )
        .expect("register");

        let worker_group_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        let controller_peer = controller_velo.messenger().peer_info();
        admit_worker(
            &controller_velo,
            &controller_guard,
            2,
            worker_group_velo.messenger().peer_info(),
        )
        .await;
        let guard = worker_guard(&controller_peer, 2);

        ship_worker_group_artifacts_velo(
            &worker_group_velo,
            &controller_peer,
            2,
            &guard,
            &src_dir,
            &[rel.to_owned()],
        )
        .await
        .expect("ship");
        receiver
            .wait_for_worker_groups(std::iter::once(2), Duration::from_secs(30))
            .await
            .expect("barrier");

        assert_eq!(
            std::fs::read(landing.join("worker-group-2").join(rel)).unwrap(),
            source_bytes,
        );
    }

    /// A pull-plane artifact rig: the controller's receiver takes its engine's
    /// handle, the worker stages on its own engine. Both engines are
    /// owner-local, so the tests drive them inside a `LocalSet`; both are
    /// retained for the fixture's life (dropping an engine tears down its
    /// staged entries and closes it).
    struct ArtifactPullRig {
        worker_velo: Arc<Velo>,
        worker_guard: Arc<AdmittedSessionGuard>,
        worker_engine: crate::distributed::rendezvous_pull::PullEngine,
        controller_velo: Arc<Velo>,
        controller_guard: Arc<AdmittedSessionGuard>,
        /// Retained for its lifetime: dropping the engine closes it (teardown),
        /// which would break the receiver's pulls through its handle.
        _controller_engine: crate::distributed::rendezvous_pull::PullEngine,
        controller_peer: PeerInfo,
        receiver: ArtifactVeloReceiver,
    }

    async fn artifact_pull_rig(
        landing: PathBuf,
        allowed: HashSet<String>,
        roster: u32,
    ) -> (
        ArtifactPullRig,
        crate::distributed::rendezvous_pull::PullHandle,
    ) {
        use crate::distributed::rendezvous_pull::{PullEngine, PullLimits};

        let clock = || {
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                aiperf_core::clock::RealClock::from_anchor(
                    aiperf_core::clock::RealClockAnchor::now(),
                );
            clock
        };
        let controller_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("controller velo");
        let controller_peer = controller_velo.messenger().peer_info();
        let controller_guard =
            AdmittedSessionGuard::controller(TrustMode::Token, roster).expect("controller guard");
        let controller_engine = PullEngine::new(
            controller_velo.clone(),
            controller_guard.clone(),
            clock(),
            PullLimits::default(),
        )
        .expect("controller engine");
        let controller_handle = controller_engine.handle();
        let receiver = ArtifactVeloReceiver::register(
            controller_velo.clone(),
            landing,
            allowed,
            controller_guard.clone(),
            Some(controller_handle.clone()),
        )
        .expect("register receiver");

        let worker_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker group velo");
        worker_velo
            .register_peer(controller_peer.clone())
            .expect("register controller peer");
        admit_worker(
            &controller_velo,
            &controller_guard,
            0,
            worker_velo.messenger().peer_info(),
        )
        .await;
        let worker_guard = worker_guard(&controller_peer, 0);
        let worker_engine = PullEngine::new(
            worker_velo.clone(),
            worker_guard.clone(),
            clock(),
            PullLimits::default(),
        )
        .expect("worker engine");
        (
            ArtifactPullRig {
                worker_velo,
                worker_guard,
                worker_engine,
                controller_velo,
                controller_guard,
                _controller_engine: controller_engine,
                controller_peer,
                receiver,
            },
            controller_handle,
        )
    }

    async fn replacement_worker(
        controller: &Arc<Velo>,
        guard: &Arc<AdmittedSessionGuard>,
        peer: &PeerInfo,
    ) -> (Arc<Velo>, Arc<AdmittedSessionGuard>) {
        let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
        worker.register_peer(peer.clone()).unwrap();
        let new_peer = worker.messenger().peer_info();
        controller.register_peer(new_peer.clone()).unwrap();
        let (mut prepared, _) = guard
            .prepare_replacement_for_test(MemberId::WorkerGroup(0), [7; 16], new_peer, None)
            .unwrap();
        prepared
            .encode_join_reply(Bytes::from_static(b"artifact-fixture-admission-two"))
            .await
            .unwrap();
        prepared.commit();
        (worker, worker_guard(peer, 0))
    }

    async fn test_artifact_unary(
        worker: &Arc<Velo>,
        guard: &Arc<AdmittedSessionGuard>,
        controller: &PeerInfo,
        purpose: MacPurpose,
        handler: &'static str,
        body: Vec<u8>,
    ) -> Result<Bytes> {
        let reply = guard
            .submit_worker(purpose, Bytes::from(body), |peer, bytes| {
                let worker = worker.clone();
                async move {
                    worker
                        .unary(handler)
                        .unwrap()
                        .raw_payload(bytes)
                        .instance(peer.instance_id())
                        .send()
                        .await
                }
            })
            .await
            .map_err(|error| anyhow::anyhow!("{error}"))??;
        guard
            .open_controller_response(purpose, controller, reply)
            .map_err(|error| anyhow::anyhow!("{error}"))
    }

    fn test_pull_engine(
        worker: &Arc<Velo>,
        guard: &Arc<AdmittedSessionGuard>,
    ) -> crate::distributed::rendezvous_pull::PullEngine {
        crate::distributed::rendezvous_pull::PullEngine::new(
            worker.clone(),
            guard.clone(),
            aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now()),
            crate::distributed::rendezvous_pull::PullLimits::default(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn velo_and_pull_preterminal_done_replacement_selects_only_successor_manifest() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for (pull, reuse_peer) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let root = tempfile::tempdir().unwrap();
                    let landing = root.path().join("landing");
                    std::fs::create_dir_all(landing.join("worker-group-0")).unwrap();
                    let (rig, _) = artifact_pull_rig(
                        landing.clone(),
                        HashSet::from(["records.jsonl".into(), "outputs.json".into()]),
                        1,
                    )
                    .await;
                    let source = root.path().join("file");
                    std::fs::write(&source, b"preterminal predecessor optional").unwrap();
                    if pull {
                        ship_one_velo_pull(
                            &rig.worker_velo,
                            &rig.controller_peer,
                            0,
                            &rig.worker_guard,
                            &rig.worker_engine,
                            "outputs.json",
                            &source,
                        )
                        .await
                        .unwrap();
                    } else {
                        ship_one_velo(
                            &rig.worker_velo,
                            &rig.controller_peer,
                            0,
                            &rig.worker_guard,
                            "outputs.json",
                            &source,
                        )
                        .await
                        .unwrap();
                    }
                    // CLOSE retry does not consume another generation's completion slot.
                    for _ in 0..2 {
                        let reply = test_artifact_unary(
                            &rig.worker_velo,
                            &rig.worker_guard,
                            &rig.controller_peer,
                            MacPurpose::ArtifactClose,
                            HANDLER_ARTIFACT_CLOSE,
                            rmp_serde::to_vec(&CloseRequest {
                                worker_group_id: 0,
                                rel: "outputs.json".into(),
                            })
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                        assert!(rmp_serde::from_slice::<Ack>(&reply).unwrap().ok);
                    }
                    signal_done(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard)
                        .await
                        .unwrap();
                    signal_done(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard)
                        .await
                        .unwrap();
                    let (old_incarnation, old_generation) = rig
                        .receiver
                        .state
                        .candidates
                        .lock()
                        .get(&0)
                        .unwrap()
                        .clone();
                    assert!(Arc::ptr_eq(
                        &old_generation,
                        &rig.receiver
                            .generation_for_incarnation(0, &old_incarnation)
                            .unwrap(),
                    ));
                    if reuse_peer {
                        assert!(
                            rig.controller_guard
                                .prepare_replacement_for_test(
                                    MemberId::WorkerGroup(0),
                                    [7; 16],
                                    rig.worker_velo.messenger().peer_info(),
                                    None,
                                )
                                .is_err(),
                            "same-peer raw-token admission has no process epoch proof"
                        );
                        assert!(rig.receiver.state.completed_current(0));
                        assert!(Arc::ptr_eq(
                            &old_generation,
                            &rig.receiver
                                .generation_for_incarnation(0, &old_incarnation)
                                .unwrap()
                        ));
                        signal_done(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard)
                            .await
                            .unwrap();
                        assert_eq!(
                            std::fs::read(landing.join("worker-group-0/outputs.json")).unwrap(),
                            b"preterminal predecessor optional"
                        );
                        continue;
                    }
                    let (new_worker, new_guard) = replacement_worker(
                        &rig.controller_velo,
                        &rig.controller_guard,
                        &rig.controller_peer,
                    )
                    .await;
                    assert!(
                        !rig.receiver.state.completed_current(0),
                        "predecessor DONE cannot certify successor"
                    );
                    assert!(
                        signal_done(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard,)
                            .await
                            .is_err()
                    );
                    std::fs::write(&source, b"exact successor file bytes").unwrap();
                    let engine = test_pull_engine(&new_worker, &new_guard);
                    for _ in 0..2 {
                        if pull {
                            ship_one_velo_pull(
                                &new_worker,
                                &rig.controller_peer,
                                0,
                                &new_guard,
                                &engine,
                                "records.jsonl",
                                &source,
                            )
                            .await
                            .unwrap();
                        } else {
                            ship_one_velo(
                                &new_worker,
                                &rig.controller_peer,
                                0,
                                &new_guard,
                                "records.jsonl",
                                &source,
                            )
                            .await
                            .unwrap();
                        }
                    }
                    signal_done(&new_worker, &rig.controller_peer, 0, &new_guard)
                        .await
                        .unwrap();
                    rig.receiver
                        .wait_for_worker_groups([0], Duration::from_secs(5))
                        .await
                        .unwrap();
                    let selected_generation = rig
                        .receiver
                        .state
                        .candidates
                        .lock()
                        .get(&0)
                        .unwrap()
                        .1
                        .clone();
                    assert_ne!(
                        selected_generation.id, old_generation.id,
                        "fresh same-peer admission must own a distinct derived generation"
                    );
                    assert_ne!(selected_generation.path, old_generation.path);
                    assert!(
                        rig.receiver
                            .generation_for_incarnation(0, &old_incarnation)
                            .is_none()
                    );
                    assert_eq!(
                        std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                        b"exact successor file bytes"
                    );
                    assert!(!landing.join("worker-group-0/outputs.json").exists());
                    assert_eq!(
                        std::fs::read(old_generation.path.join("outputs.json")).unwrap(),
                        b"preterminal predecessor optional"
                    );
                }
            })
            .await;
    }

    #[tokio::test]
    async fn velo_stale_done_timeout_reports_the_current_incarnation_as_missing() {
        tokio::task::LocalSet::new().run_until(async {
            let root = tempfile::tempdir().unwrap();
            let (rig, _) = artifact_pull_rig(root.path().join("landing"), HashSet::from(["records.jsonl".into()]), 1).await;
            let source = root.path().join("source");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("records.jsonl"), b"predecessor complete bytes").unwrap();
            ship_worker_group_artifacts_velo(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard, &source, &["records.jsonl".into()]).await.unwrap();
            let (_successor, _guard) = replacement_worker(&rig.controller_velo, &rig.controller_guard, &rig.controller_peer).await;
            assert!(rig.receiver.state.done.borrow().contains(&0), "retain the raw predecessor receipt");
            assert!(!rig.receiver.state.completed_current(0));
            let error = rig.receiver.wait_for_worker_groups([0], Duration::ZERO).await.unwrap_err();
            assert_eq!(error.to_string(), "velo artifact barrier timed out after 0ns with 0 of 1 expected worker groups done (missing worker groups: [0])");
        }).await;
    }

    #[tokio::test]
    async fn velo_predecessor_done_snapshot_cannot_certify_an_open_successor_generation() {
        tokio::task::LocalSet::new().run_until(async {
            let root = tempfile::tempdir().unwrap();
            let landing = root.path().join("landing");
            let (rig, _) = artifact_pull_rig(landing.clone(), HashSet::from(["records.jsonl".into()]), 1).await;
            let source = root.path().join("source");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("records.jsonl"), b"predecessor DONE bytes").unwrap();
            ship_worker_group_artifacts_velo(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard, &source, &["records.jsonl".into()]).await.unwrap();
            // The barrier may be descheduled after reading the watch snapshot.
            let saved_done = rig.receiver.state.done.borrow().clone();
            let (worker, guard) = replacement_worker(&rig.controller_velo, &rig.controller_guard, &rig.controller_peer).await;
            let reply = test_artifact_unary(&worker, &guard, &rig.controller_peer, MacPurpose::ArtifactOpen,
                HANDLER_ARTIFACT_OPEN, rmp_serde::to_vec(&OpenRequest { worker_group_id: 0, rel: "records.jsonl".into(), descriptor: None }).unwrap()).await.unwrap();
            let opened: OpenReply = rmp_serde::from_slice(&reply).unwrap();
            worker.register_peer(rmp_serde::from_slice::<PeerInfo>(&opened.controller_peer).unwrap()).unwrap();
            let sender = worker.attach_anchor::<Vec<u8>>(opened.handle).await.unwrap();
            assert!(!rig.receiver.state.done.borrow().contains(&0));
            let generation = rig.receiver.state.candidates.lock().get(&0).unwrap().1.clone();
            let mut completion = rig.receiver.state.completions.lock().get(&(0, generation.id, "records.jsonl".into())).unwrap().clone();
            // This is the same conjunction the waiter evaluates when resumed.
            let would_certify = saved_done.contains(&0) && rig.receiver.state.completed_current(0);
            drop(sender);
            while completion.borrow_and_update().is_none() { completion.changed().await.unwrap(); }
            assert!(completion.borrow().as_ref().unwrap().is_err());
            assert!(!would_certify, "a saved predecessor DONE must not certify a current but unsealed successor generation");
            std::fs::write(source.join("records.jsonl"), b"successor actually complete bytes").unwrap();
            ship_worker_group_artifacts_velo(&worker, &rig.controller_peer, 0, &guard, &source, &["records.jsonl".into()]).await.unwrap();
            rig.receiver.wait_for_worker_groups([0], Duration::ZERO).await.unwrap();
            assert_eq!(std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(), b"successor actually complete bytes");
        }).await;
    }

    #[tokio::test]
    async fn velo_delayed_predecessor_stream_cannot_commit_after_successor_done() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let root = tempfile::tempdir().unwrap();
                let landing = root.path().join("landing");
                let (rig, _) = artifact_pull_rig(
                    landing.clone(),
                    HashSet::from(["records.jsonl".into(), "outputs.json".into()]),
                    1,
                )
                .await;
                let reply = test_artifact_unary(
                    &rig.worker_velo,
                    &rig.worker_guard,
                    &rig.controller_peer,
                    MacPurpose::ArtifactOpen,
                    HANDLER_ARTIFACT_OPEN,
                    rmp_serde::to_vec(&OpenRequest {
                        worker_group_id: 0,
                        rel: "outputs.json".into(),
                        descriptor: None,
                    })
                    .unwrap(),
                )
                .await
                .unwrap();
                let opened: OpenReply = rmp_serde::from_slice(&reply).unwrap();
                let controller: PeerInfo = rmp_serde::from_slice(&opened.controller_peer).unwrap();
                rig.worker_velo.register_peer(controller).unwrap();
                let sender = rig
                    .worker_velo
                    .attach_anchor::<Vec<u8>>(opened.handle)
                    .await
                    .unwrap();
                let source = root.path().join("file");
                std::fs::write(&source, b"delayed old stream bytes").unwrap();
                let mut compressor = FileCompressor::open(&source).unwrap();
                while let Some(chunk) = compressor.next_chunk().unwrap() {
                    sender.send(chunk).await.unwrap();
                }
                let old = rig
                    .receiver
                    .state
                    .candidates
                    .lock()
                    .get(&0)
                    .unwrap()
                    .1
                    .clone();
                let old_completion = rig
                    .receiver
                    .state
                    .completions
                    .lock()
                    .get(&(0, old.id, "outputs.json".into()))
                    .unwrap()
                    .clone();
                let (new_worker, new_guard) = replacement_worker(
                    &rig.controller_velo,
                    &rig.controller_guard,
                    &rig.controller_peer,
                )
                .await;
                std::fs::write(&source, b"selected successor stream bytes").unwrap();
                ship_one_velo(
                    &new_worker,
                    &rig.controller_peer,
                    0,
                    &new_guard,
                    "records.jsonl",
                    &source,
                )
                .await
                .unwrap();
                signal_done(&new_worker, &rig.controller_peer, 0, &new_guard)
                    .await
                    .unwrap();
                // A queued old chunk may already have closed the anchor. Both
                // that early rejection and rejection at Finalized must leave an
                // explicit failed completion and no committed predecessor file.
                let _ = sender.finalize();
                let mut completion = old_completion;
                while completion.borrow_and_update().is_none() {
                    completion.changed().await.unwrap();
                }
                assert!(completion.borrow().as_ref().unwrap().is_err());
                assert!(!old.path.join("outputs.json.part").exists());
                assert!(!landing.join("worker-group-0/outputs.json").exists());
                assert_eq!(
                    std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                    b"selected successor stream bytes"
                );
            })
            .await;
    }

    #[tokio::test]
    async fn velo_cancelled_stream_cleans_staging_and_allows_same_attempt_retry() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let root = tempfile::tempdir().unwrap();
                let landing = root.path().join("landing");
                let (rig, _) =
                    artifact_pull_rig(landing.clone(), HashSet::from(["records.jsonl".into()]), 1)
                        .await;
                let reply = test_artifact_unary(
                    &rig.worker_velo,
                    &rig.worker_guard,
                    &rig.controller_peer,
                    MacPurpose::ArtifactOpen,
                    HANDLER_ARTIFACT_OPEN,
                    rmp_serde::to_vec(&OpenRequest {
                        worker_group_id: 0,
                        rel: "records.jsonl".into(),
                        descriptor: None,
                    })
                    .unwrap(),
                )
                .await
                .unwrap();
                let opened: OpenReply = rmp_serde::from_slice(&reply).unwrap();
                let controller: PeerInfo = rmp_serde::from_slice(&opened.controller_peer).unwrap();
                rig.worker_velo.register_peer(controller).unwrap();
                let sender = rig
                    .worker_velo
                    .attach_anchor::<Vec<u8>>(opened.handle)
                    .await
                    .unwrap();
                sender.send(vec![0x28]).await.unwrap();
                let generation = rig
                    .receiver
                    .state
                    .candidates
                    .lock()
                    .get(&0)
                    .unwrap()
                    .1
                    .clone();
                let mut completion = rig
                    .receiver
                    .state
                    .completions
                    .lock()
                    .get(&(0, generation.id, "records.jsonl".into()))
                    .unwrap()
                    .clone();
                drop(sender);
                while completion.borrow_and_update().is_none() {
                    completion.changed().await.unwrap();
                }
                assert!(completion.borrow().as_ref().unwrap().is_err());
                assert!(!generation.path.join("records.jsonl.part").exists());
                assert!(!landing.join("worker-group-0").exists());
                let source = root.path().join("file");
                std::fs::write(&source, b"exact same-attempt recovery bytes").unwrap();
                ship_one_velo(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    "records.jsonl",
                    &source,
                )
                .await
                .unwrap();
                signal_done(&rig.worker_velo, &rig.controller_peer, 0, &rig.worker_guard)
                    .await
                    .unwrap();
                assert_eq!(
                    std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                    b"exact same-attempt recovery bytes"
                );
            })
            .await;
    }

    #[tokio::test]
    async fn pull_delayed_predecessor_write_cannot_commit_after_successor_done() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let root = tempfile::tempdir().unwrap();
                let landing = root.path().join("landing");
                let (rig, _) = artifact_pull_rig(
                    landing.clone(),
                    HashSet::from(["records.jsonl".into(), "outputs.json".into()]),
                    1,
                )
                .await;
                let gate = Arc::new(PullCommitGate::default());
                struct ReleaseGate(Arc<PullCommitGate>);
                impl Drop for ReleaseGate {
                    fn drop(&mut self) {
                        self.0.release();
                    }
                }
                let release = ReleaseGate(gate.clone());
                *rig.receiver.state.before_pull_commit.lock().unwrap() = Some(gate.clone());
                let source = root.path().join("old");
                std::fs::write(&source, b"delayed old pulled bytes").unwrap();
                let worker = rig.worker_velo.clone();
                let guard = rig.worker_guard.clone();
                let controller = rig.controller_peer.clone();
                let engine = rig.worker_engine;
                let pending = tokio::task::spawn_local(async move {
                    ship_one_velo_pull(
                        &worker,
                        &controller,
                        0,
                        &guard,
                        &engine,
                        "outputs.json",
                        &source,
                    )
                    .await
                });
                gate.entered.notified().await;
                let old = rig
                    .receiver
                    .state
                    .candidates
                    .lock()
                    .get(&0)
                    .unwrap()
                    .1
                    .clone();
                let (new_worker, new_guard) = replacement_worker(
                    &rig.controller_velo,
                    &rig.controller_guard,
                    &rig.controller_peer,
                )
                .await;
                let source = root.path().join("new");
                std::fs::write(&source, b"selected successor pull bytes").unwrap();
                let new_engine = test_pull_engine(&new_worker, &new_guard);
                ship_one_velo_pull(
                    &new_worker,
                    &rig.controller_peer,
                    0,
                    &new_guard,
                    &new_engine,
                    "records.jsonl",
                    &source,
                )
                .await
                .unwrap();
                signal_done(&new_worker, &rig.controller_peer, 0, &new_guard)
                    .await
                    .unwrap();
                drop(release);
                assert!(pending.await.unwrap().is_err());
                assert!(!old.path.join("outputs.json.part").exists());
                assert!(!landing.join("worker-group-0/outputs.json").exists());
                assert_eq!(
                    std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                    b"selected successor pull bytes"
                );
            })
            .await;
    }

    /// The pull plane end to end: the worker stages the file, OPEN carries the
    /// explicit descriptor, the controller pulls + writes + commits, CLOSE
    /// observes the commit, and the release removes the worker's staged entry.
    #[tokio::test]
    async fn pull_ships_an_artifact_byte_identical_and_releases() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let dir = tempfile::tempdir().unwrap();
                let src_dir = dir.path().join("worker-group-src");
                std::fs::create_dir_all(&src_dir).unwrap();
                let rel = "inputs.json";
                std::fs::write(src_dir.join(rel), vec![7u8; 200_000]).unwrap();
                let source_bytes = std::fs::read(src_dir.join(rel)).unwrap();
                let landing = dir.path().join("landing");
                let allowed: HashSet<String> = [rel.to_owned()].into_iter().collect();

                let (rig, _controller_handle) =
                    artifact_pull_rig(landing.clone(), allowed, 1).await;
                ship_worker_group_artifacts_pull(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    &rig.worker_engine,
                    &src_dir,
                    &[rel.to_owned()],
                )
                .await
                .expect("ship over pull");
                rig.receiver
                    .wait_for_worker_groups(std::iter::once(0), Duration::from_secs(30))
                    .await
                    .expect("barrier");

                assert_eq!(
                    std::fs::read(landing.join("worker-group-0").join(rel)).unwrap(),
                    source_bytes,
                    "pull plane landed the file byte-identical"
                );
                // The pull is fetch-and-release: the controller's completed
                // pull consumed the worker's staged entry — the descriptor
                // (consumer = the controller instance, resolved through the
                // worker guard's committed session) no longer answers.
                assert!(
                    rig.worker_engine
                        .handle()
                        .staged_descriptor(MemberId::WorkerGroup(0))
                        .is_none(),
                    "the staged artifact was consumed by the pull"
                );
            })
            .await;
    }

    /// Fail closed: an OPEN carrying a pull descriptor to a receiver without
    /// the pull plane is an error, never a silent fallback to an unguarded path.
    #[tokio::test]
    async fn pull_open_rejected_when_the_receiver_has_no_pull_plane() {
        tokio::task::LocalSet::new()
            .run_until(async {
                use crate::distributed::rendezvous_pull::{PullEngine, PullLimits};

                let dir = tempfile::tempdir().unwrap();
                let src_dir = dir.path().join("worker-group-src");
                std::fs::create_dir_all(&src_dir).unwrap();
                let rel = "inputs.json";
                std::fs::write(src_dir.join(rel), b"body").unwrap();
                let landing = dir.path().join("landing");
                let allowed: HashSet<String> = [rel.to_owned()].into_iter().collect();

                let controller_velo = build_velo(BindSpec::TcpLoopback)
                    .await
                    .expect("controller velo");
                let controller_peer = controller_velo.messenger().peer_info();
                let controller_guard = AdmittedSessionGuard::controller(TrustMode::Token, 1)
                    .expect("controller guard");
                // No engine, no handle: the receiver never opted into pull.
                let _receiver = ArtifactVeloReceiver::register(
                    controller_velo.clone(),
                    landing,
                    allowed,
                    controller_guard.clone(),
                    None,
                )
                .expect("register receiver");

                let worker_velo = build_velo(BindSpec::TcpLoopback)
                    .await
                    .expect("worker group velo");
                worker_velo
                    .register_peer(controller_peer.clone())
                    .expect("register controller peer");
                admit_worker(
                    &controller_velo,
                    &controller_guard,
                    0,
                    worker_velo.messenger().peer_info(),
                )
                .await;
                let worker_guard = worker_guard(&controller_peer, 0);
                let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                    aiperf_core::clock::RealClock::from_anchor(
                        aiperf_core::clock::RealClockAnchor::now(),
                    );
                let worker_engine = PullEngine::new(
                    worker_velo.clone(),
                    worker_guard.clone(),
                    clock,
                    PullLimits::default(),
                )
                .expect("worker engine");

                let error = ship_worker_group_artifacts_pull(
                    &worker_velo,
                    &controller_peer,
                    0,
                    &worker_guard,
                    &worker_engine,
                    &src_dir,
                    &[rel.to_owned()],
                )
                .await
                .expect_err("OPEN with a descriptor must fail against a push-only receiver");
                assert!(
                    format!("{error:#}").contains("rendezvous-pull is not enabled"),
                    "unexpected error: {error:#}"
                );
            })
            .await;
    }

    /// Descriptor binding: an OPEN is honored only for a worker-owned artifact
    /// descriptor staged BY the opening worker group FOR this controller
    /// instance. A descriptor naming another owner group, kind, or consumer is
    /// refused without touching the store — and the transfer it pointed at
    /// stays live for its real owner.
    #[tokio::test]
    async fn pull_descriptor_is_bound_to_the_admitted_opener() {
        tokio::task::LocalSet::new()
            .run_until(async {
                use crate::distributed::rendezvous_pull::{PullEngine, PullLimits, TransferKind};

                let dir = tempfile::tempdir().unwrap();
                let rel = "inputs.json";
                let landing = dir.path().join("landing");
                let allowed: HashSet<String> = [rel.to_owned()].into_iter().collect();
                let (rig, _controller_handle) = artifact_pull_rig(landing, allowed, 2).await;

                // A second admitted worker group with its own engine.
                let b_velo = build_velo(BindSpec::TcpLoopback)
                    .await
                    .expect("worker B velo");
                b_velo
                    .register_peer(rig.controller_peer.clone())
                    .expect("register controller peer");
                admit_worker(
                    &rig.controller_velo,
                    &rig.controller_guard,
                    1,
                    b_velo.messenger().peer_info(),
                )
                .await;
                let b_guard = worker_guard(&rig.controller_peer, 1);
                let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                    aiperf_core::clock::RealClock::from_anchor(
                        aiperf_core::clock::RealClockAnchor::now(),
                    );
                let b_engine = PullEngine::new(
                    b_velo.clone(),
                    b_guard.clone(),
                    clock,
                    PullLimits::default(),
                )
                .expect("worker B engine");

                // Cross-owner: A opens its own file naming B's staged transfer.
                // Refused; B's transfer stays live.
                let b_descriptor = b_engine
                    .stage_artifact(
                        Bytes::from_static(b"b-bytes"),
                        rig.controller_peer.instance_id(),
                    )
                    .expect("B stages for the controller");
                let ack = send_pull_open(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    rel,
                    b_descriptor.clone(),
                )
                .await
                .expect("open round trip");
                assert!(!ack.ok, "cross-owner descriptor must be refused");
                assert!(
                    b_engine
                        .handle()
                        .staged_descriptor(MemberId::WorkerGroup(1))
                        .is_some(),
                    "B's staged transfer is untouched by A's refused OPEN"
                );

                // Cross-kind: A's own staged transfer, with the kind flipped to
                // Dataset — refused before the store is read.
                let mut wrong_kind = rig
                    .worker_engine
                    .stage_artifact(
                        Bytes::from_static(b"a-bytes"),
                        rig.controller_peer.instance_id(),
                    )
                    .expect("A stages");
                wrong_kind.kind = TransferKind::Dataset;
                let ack = send_pull_open(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    rel,
                    wrong_kind,
                )
                .await
                .expect("open round trip");
                assert!(!ack.ok, "dataset-kind descriptor refused at artifact OPEN");

                // Cross-consumer: A's own staged transfer, but bound to A's own
                // instance instead of the controller's.
                let wrong_consumer = rig
                    .worker_engine
                    .stage_artifact(Bytes::from_static(b"a-self"), rig.worker_velo.instance_id())
                    .expect("A stages self-bound");
                let ack = send_pull_open(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    rel,
                    wrong_consumer,
                )
                .await
                .expect("open round trip");
                assert!(!ack.ok, "descriptor bound to another consumer refused");

                // The honest A→controller transfer still ships.
                let good = rig
                    .worker_engine
                    .stage_artifact(
                        Bytes::from_static(b"a-good"),
                        rig.controller_peer.instance_id(),
                    )
                    .expect("A stages the honest transfer");
                let ack = send_pull_open(
                    &rig.worker_velo,
                    &rig.controller_peer,
                    0,
                    &rig.worker_guard,
                    rel,
                    good,
                )
                .await
                .expect("open round trip");
                assert!(ack.ok, "correctly bound descriptor ships: {:?}", ack.error);
            })
            .await;
    }
}
