// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo distribution for the monotonic [`Phaser`].
//!
//! Makes the in-process phaser a distributed control plane: the controller owns the
//! phaser and `advance`s it; worker groups subscribe over velo and each receives
//! **replay-on-attach** (the current generation history in the subscribe response) then
//! the **live tail** (pushed as the controller advances). Three handlers:
//!
//! - `aiperf.phaser.subscribe` (unary, worker group → controller): the controller
//!   admits the caller from its committed roster, atomically attaches a broadcast
//!   consumer (snapshot + live receiver split at the seam), returns the snapshot
//!   as the reply, and spawns a **pump** that forwards the live tail.
//! - `aiperf.phaser.snapshot` (unary): the bounded recovery suffix past the
//!   caller's observed generation. A pure read — registers no pump.
//! - `aiperf.phaser.arrive` (unary): an acknowledged, idempotent planned-member
//!   gate arrival.
//! - `aiperf.phaser.event` (fire-and-forget, controller → worker group): each live
//!   [`BroadcastEvent`]`<PhaseEvent>` the pump pushes into the worker's live channel.
//!
//! The replay/live split happens under the broadcast's one lock (see
//! [`Broadcast::attach`](crate::distributed::broadcast::Broadcast::attach)), so a
//! generation advanced concurrently with a subscribe lands in exactly one of {reply
//! snapshot, pushed live}, with no missed transition or double count.
//!
//! # Trust boundary
//!
//! Phaser traffic rides the admitted session: handlers authenticate the actual
//! Velo source by connection provenance (never payload claims) against the
//! committed roster, and replies/pushes are framed and validated on per-purpose
//! channels of the committed session. The replay/live seam preserves generation
//! ordering and no missed legitimate transitions.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use velo::{Context, Handler, PeerInfo, Velo};

use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::broadcast::{BroadcastEvent, Subscription};
use crate::distributed::join::MemberId;
use crate::distributed::join::mac::MacPurpose;
use crate::distributed::phaser::{
    GateArrival, GateArrivalRejection, GateId, PhaseEvent, Phaser, PhaserRecovery,
    PhaserSubscription, RecoveryPullBudget,
};
use crate::distributed::transport::connect::RegistrationDeadline;

/// Handler: a worker group subscribes to the phaser and gets the replay snapshot.
pub const HANDLER_PHASER_SUBSCRIBE: &str = "aiperf.phaser.subscribe";
/// Handler: the controller pushes one live phaser event to a subscribed worker group.
pub const HANDLER_PHASER_EVENT: &str = "aiperf.phaser.event";
/// Handler: a worker group pulls the bounded snapshot suffix past a generation it
/// observed — the loss-recovery path for dropped pushes (including the terminal
/// one) and post-reconnect silence. Registers no pump.
pub const HANDLER_PHASER_SNAPSHOT: &str = "aiperf.phaser.snapshot";
/// Handler: a worker group arrives at one controller-opened planned-membership
/// gate and is acknowledged idempotently.
pub const HANDLER_PHASER_ARRIVE: &str = "aiperf.phaser.arrive";

/// A worker group's subscribe request: empty by contract — the admitted session
/// supplies the worker identity; payload fields never carry authority.
#[derive(Serialize, Deserialize)]
struct PhaserSubscribeRequest {}

/// The controller's reply: the replay snapshot (everything advanced before this
/// subscribe, in generation order, plus a trailing `Finalized` if already sealed).
#[derive(Serialize, Deserialize)]
struct PhaserSubscribeReply {
    replay: Vec<BroadcastEvent<PhaseEvent>>,
}

/// A recovery pull: the events past the highest generation the worker group has
/// observed. The reply carries at most [`PHASER_SNAPSHOT_MAX_EVENTS`] and the
/// terminal marker only when the whole suffix fit.
#[derive(Serialize, Deserialize)]
struct PhaserSnapshotRequest {
    after_generation: u64,
}

/// The controller's snapshot suffix reply.
#[derive(Serialize, Deserialize)]
struct PhaserSnapshotReply {
    events: Vec<BroadcastEvent<PhaseEvent>>,
}

/// A worker group's arrival at one controller-opened gate. The admitted session
/// supplies the member identity; the request names only the gate.
#[derive(Serialize, Deserialize)]
struct PhaserArriveRequest {
    gate: GateId,
}

/// The controller's acknowledged arrival outcome. A `Rejected` reply is an
/// acknowledgement — the arrival was seen and refused, so the caller must not
/// retry it; only a missing reply retries.
#[derive(Serialize, Deserialize)]
enum PhaserArriveReply {
    /// The arrival is committed (idempotently).
    Accepted(GateArrival),
    /// The arrival was rejected without counting.
    Rejected(GateArrivalRejection),
}

/// Events at most per snapshot reply. Normal recovery gaps are single digits;
/// the cap keeps one RPC bounded and a deeper gap continues through the waiter
/// tick's next pull.
const PHASER_SNAPSHOT_MAX_EVENTS: usize = 4096;

/// One recovery pull's retry-until-ack budget. Each trial and backoff is
/// bounded by this single non-resetting deadline, so a dead controller fails the
/// pull (and the waiter's next tick retries) instead of hanging the waiter.
const SNAPSHOT_PULL_TIMEOUT: Duration = Duration::from_secs(10);

/// The single-trial bound for a pull verifying a DELIVERED (MAC-attested)
/// terminal hint. The hint already sealed the stream by an attested act, so a
/// fenced-out caller — refused on any trial — fails the pull at once instead of
/// burning the full dead-controller budget, and an unanswered trial (a
/// controller that died right after sealing) is bounded tightly and re-driven
/// by the waiter tick.
const TERMINAL_VERIFICATION_PULL_TIMEOUT: Duration = Duration::from_secs(1);

/// How often a pending threshold waiter re-pulls while its target is unmet. No
/// waiter pending ⇒ no pulls: there is no steady-state polling.
const RECOVERY_TICK: Duration = Duration::from_millis(500);

/// Consecutive failed recovery pulls that terminate a subscription unhealthy —
/// the hard-death budget. Any successful pull (even an empty suffix) resets it.
const RECOVERY_MAX_CONSECUTIVE_PULL_FAILURES: u32 = 6;

/// Controller-side phaser service. Holds the velo instance so the registered handler
/// (and the per-worker-group pump tasks) outlive it; drop to tear the control plane down.
pub struct PhaserServer {
    _velo: std::sync::Arc<Velo>,
    /// One live pump per worker group, for re-subscribe replacement; kept here so
    /// the set is observable (and bounded by the planned membership).
    pumps: Arc<std::sync::Mutex<std::collections::BTreeMap<u32, tokio::task::AbortHandle>>>,
}

impl PhaserServer {
    /// The number of tracked pumps — one per subscribed worker group.
    pub(crate) fn tracked_pump_count(&self) -> usize {
        self.pumps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Snapshot whether any tracked forwarding task has not yet terminated.
    pub(crate) fn has_pending_pumps(&self) -> bool {
        self.pumps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .any(|pump| !pump.is_finished())
    }

    /// Register the `subscribe`, `snapshot` and `arrive` handlers on `velo`, serving
    /// the given `phaser`. Each subscribing worker group gets the current replay and
    /// a pump that forwards the live tail; a re-subscribe from the same worker group
    /// (e.g. after a reconnect) aborts and replaces its old pump, so repeated
    /// subscribes never leak pump tasks. The snapshot handler is a pure read: it
    /// registers no pump consumer.
    pub(crate) fn bind(
        velo: std::sync::Arc<Velo>,
        phaser: Phaser,
        guard: Arc<AdmittedSessionGuard>,
    ) -> anyhow::Result<Self> {
        let push_velo = velo.clone();
        // One live pump per planned worker group; a re-subscribe supersedes the
        // previous pump. Keyed by worker-group id (bounded by the planned
        // membership), not by the caller's reconnect-volatile instance id.
        let pumps: Arc<
            std::sync::Mutex<std::collections::BTreeMap<u32, tokio::task::AbortHandle>>,
        > = Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::new()));
        let handler_pumps = pumps.clone();
        // Clones for the snapshot and arrive handlers must exist before the
        // subscribe closure moves the originals.
        let snapshot_phaser = phaser.clone();
        let snapshot_guard = guard.clone();
        let arrive_phaser = phaser.clone();
        let arrive_guard = guard.clone();
        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PHASER_SUBSCRIBE, move |ctx: Context| {
                let phaser = phaser.clone();
                let push_velo = push_velo.clone();
                let pumps = handler_pumps.clone();
                let guard = guard.clone();
                async move {
                    // Admit the caller from the committed roster: connection
                    // provenance, never payload claims.
                    let admitted = guard
                        .open_worker(MacPurpose::PhaserSubscribe, &ctx)
                        .map_err(|error| anyhow::anyhow!("AdmissionRejected: {error}"))?;
                    let MemberId::WorkerGroup(worker_group_id) = admitted.member;
                    let _: PhaserSubscribeRequest = rmp_serde::from_slice(&admitted.payload)
                        .map_err(|error| anyhow::anyhow!("subscribe request decode: {error}"))?;
                    let peer = admitted.peer.clone();
                    // Register the worker group so the pump's `am_send` can route to it.
                    push_velo
                        .register_peer(peer)
                        .map_err(|error| anyhow::anyhow!("register_peer worker group: {error}"))?;

                    // Attach atomically across the snapshot/live boundary.
                    let Subscription { replay, mut live } = phaser.attach_raw();

                    // Pump the live tail to the worker group over the admitted
                    // session's phaser-push channel. Forwarding stops when the
                    // broadcast is finalized (live yields `Finalized` then closes)
                    // or the worker group goes away — either way the task ends,
                    // not the run.
                    let pump_guard = guard.clone();
                    let pump_velo = push_velo.clone();
                    // Must outlive this handler, which returns once the subscription is
                    // registered; the pump keeps forwarding live events to the peer after that.
                    let pump = tokio::spawn(async move {
                        while let Some(event) = live.recv().await {
                            let terminal = matches!(event, BroadcastEvent::Finalized);
                            let Ok(body) = rmp_serde::to_vec(&event) else {
                                break;
                            };
                            let sent = pump_guard
                                .submit_controller(
                                    admitted.member,
                                    MacPurpose::PhaserPush,
                                    Bytes::from(body),
                                    |peer, framed| {
                                        let pump_velo = pump_velo.clone();
                                        async move {
                                            match pump_velo.am_send(HANDLER_PHASER_EVENT) {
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
                    // A re-subscribe replaces this worker group's previous pump:
                    // after a reconnect the old pump would otherwise either push to
                    // a dead instance or double-deliver alongside the new one.
                    if let Some(previous) = pumps
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(worker_group_id, pump.abort_handle())
                    {
                        previous.abort();
                    }
                    tracing::debug!(worker_group_id, "phaser subscriber attached");

                    let reply = PhaserSubscribeReply { replay };
                    let bytes = rmp_serde::to_vec(&reply)
                        .map_err(|error| anyhow::anyhow!("encode PhaserSubscribeReply: {error}"))?;
                    // The initial snapshot reply rides the snapshot-reply channel.
                    guard
                        .submit_controller(
                            admitted.member,
                            MacPurpose::PhaserSnapshotReply,
                            Bytes::from(bytes),
                            |_peer, framed| async move { framed },
                        )
                        .await
                        .map(Some)
                        .map_err(|error| anyhow::anyhow!("frame PhaserSubscribeReply: {error}"))
                }
            })
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering phaser subscribe handler: {error}"))?;

        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PHASER_SNAPSHOT, move |ctx: Context| {
                let phaser = snapshot_phaser.clone();
                let guard = snapshot_guard.clone();
                async move {
                    let admitted = guard
                        .open_worker(MacPurpose::PhaserSubscribe, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let request: PhaserSnapshotRequest =
                        rmp_serde::from_slice(&admitted.payload)
                            .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    // Pure read: the bounded suffix past the caller's observed
                    // generation. No pump, no registered consumer.
                    let reply = PhaserSnapshotReply {
                        events: phaser.snapshot_events_after(
                            request.after_generation,
                            PHASER_SNAPSHOT_MAX_EVENTS,
                        ),
                    };
                    let bytes = rmp_serde::to_vec(&reply)
                        .map_err(|error| anyhow::anyhow!("encode PhaserSnapshotReply: {error}"))?;
                    guard
                        .submit_controller(
                            admitted.member,
                            MacPurpose::PhaserSnapshotReply,
                            Bytes::from(bytes),
                            |_peer, framed| async move { framed },
                        )
                        .await
                        .map(Some)
                        .map_err(|error| anyhow::anyhow!("frame PhaserSnapshotReply: {error}"))
                }
            })
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering phaser snapshot handler: {error}"))?;

        velo.register_handler(
            Handler::unary_handler_async(HANDLER_PHASER_ARRIVE, move |ctx: Context| {
                let phaser = arrive_phaser.clone();
                let guard = arrive_guard.clone();
                async move {
                    let admitted = guard
                        .open_worker(MacPurpose::PhaseSignal, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let request: PhaserArriveRequest = rmp_serde::from_slice(&admitted.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    // A worker group arrives only as itself: the admitted session
                    // supplies the member identity. The gate accounting is
                    // idempotent, so a retried arrival (lost reply) re-acks the
                    // committed result instead of double counting.
                    let MemberId::WorkerGroup(worker_group_id) = admitted.member;
                    // Controller-owned gates require phase hooks or terminal
                    // writer evidence: generic arrivals cannot bypass either.
                    let reply = if phaser.gate_is_deferred(request.gate) == Some(true) {
                        PhaserArriveReply::Rejected(GateArrivalRejection::HookedGate {
                            gate: request.gate,
                        })
                    } else {
                        match phaser.arrive(request.gate, worker_group_id) {
                            Ok(arrival) => PhaserArriveReply::Accepted(arrival),
                            Err(rejection) => PhaserArriveReply::Rejected(rejection),
                        }
                    };
                    let bytes = rmp_serde::to_vec(&reply)
                        .map_err(|error| anyhow::anyhow!("encode PhaserArriveReply: {error}"))?;
                    guard
                        .submit_controller(
                            admitted.member,
                            MacPurpose::PhaserArrivalReply,
                            Bytes::from(bytes),
                            |_peer, framed| async move { framed },
                        )
                        .await
                        .map(Some)
                        .map_err(|error| anyhow::anyhow!("frame PhaserArriveReply: {error}"))
                }
            })
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering phaser arrive handler: {error}"))?;
        Ok(Self { _velo: velo, pumps })
    }
}

impl Drop for PhaserServer {
    /// Abort tracked pumps at owner teardown. `Phaser::finalize` queues terminal
    /// events but does not await delivery; callers retain the server until their
    /// required lifecycle acknowledgements finish. Finished pumps need no work.
    fn drop(&mut self) {
        let pumps = self
            .pumps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for handle in pumps.values() {
            handle.abort();
        }
    }
}

/// Push the terminal phaser event to a fenced-out predecessor incarnation on
/// its own evicted session, exactly as the live-tail pump would deliver it.
/// The admission ledger re-admitted a successor of the same derived member
/// identity, which fenced the predecessor's instance out of the admitted
/// registry; the displaced process's parked start-wait observes this terminal
/// event, fails its recovery verification against the fenced registry, and
/// exits at the moment of displacement instead of holding its pod/rank until
/// its consecutive-pull budget expires. Best effort: a predecessor that already
/// died fails the send, and a predecessor whose subscription attached late
/// fails its own subscribe against the fenced registry instead.
pub(crate) async fn signal_fenced_subscription(
    guard: &Arc<AdmittedSessionGuard>,
    velo: &Arc<Velo>,
    fenced: &crate::distributed::admitted_session::FencedPeer,
) {
    let Ok(body) = rmp_serde::to_vec(&BroadcastEvent::<PhaseEvent>::Finalized) else {
        return;
    };
    let outcome = guard
        .submit_fenced(
            fenced,
            MacPurpose::PhaserPush,
            Bytes::from(body),
            |peer, framed| {
                let velo = velo.clone();
                async move {
                    match velo.am_send(HANDLER_PHASER_EVENT) {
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
    // Best effort, but never silent: the send outcome is the only observability
    // a displaced-but-alive predecessor's release gets.
    tracing::debug!(
        instance = %fenced.peer().instance_id(),
        outcome = ?outcome,
        "fenced predecessor terminal phaser signal"
    );
}

/// Worker-group-side phaser client: subscribes to the controller's phaser and exposes a
/// [`PhaserSubscription`] over the replay it received plus the live tail the controller
/// pushes into a local channel.
pub struct PhaserClient;

/// One bounded snapshot pull with retry-until-ack under a single non-resetting
/// deadline: every trial and backoff fits inside `deadline` (the caller's
/// budget), and each trial re-frames through the admitted session's purpose
/// channel (fresh sequence custody per trial). An acknowledged reply returns
/// its events; a missing reply or a transport failure retries until the
/// deadline, then fails the pull — a waiter tick may retry later.
///
/// `budget` is the caller's own verified knowledge, never wire state: with
/// [`RecoveryPullBudget::TerminalVerification`] the pull verifies a terminal
/// hint that was DELIVERED through the admitted push channel (MAC-verified
/// against the committed controller session), so the stream is already sealed
/// by an attested act and the pull makes a single bounded trial — a fenced-out
/// caller is refused on that trial and fails within the waiter tick. Error
/// replies (including admission refusals) stay opaque human-diagnostic text:
/// nothing here parses them, branches on them, or derives retry policy from
/// them.
async fn snapshot_pull_until(
    velo: Arc<Velo>,
    controller: PeerInfo,
    guard: Arc<AdmittedSessionGuard>,
    after_generation: u64,
    deadline: RegistrationDeadline,
    budget: RecoveryPullBudget,
) -> anyhow::Result<Vec<BroadcastEvent<PhaseEvent>>> {
    velo.register_peer(controller.clone())
        .map_err(|error| anyhow::anyhow!("register_peer controller: {error}"))?;
    let mut backoff = Duration::from_millis(25);
    let mut last_error: Option<anyhow::Error> = None;
    loop {
        if deadline.is_elapsed() {
            break;
        }
        let request = PhaserSnapshotRequest { after_generation };
        let attempt = async {
            let body = rmp_serde::to_vec(&request)
                .map_err(|error| anyhow::anyhow!("encode PhaserSnapshotRequest: {error}"))?;
            let reply_bytes = guard
                .submit_worker(
                    MacPurpose::PhaserSubscribe,
                    Bytes::from(body),
                    |peer, framed| {
                        let velo = velo.clone();
                        async move {
                            velo.unary(HANDLER_PHASER_SNAPSHOT)
                                .map_err(|error| {
                                    anyhow::anyhow!("phaser snapshot builder: {error}")
                                })?
                                .raw_payload(framed)
                                .instance(peer.instance_id())
                                .send()
                                .await
                                .map_err(|error| anyhow::anyhow!("phaser snapshot send: {error}"))
                        }
                    },
                )
                .await
                .map_err(|error| anyhow::anyhow!("phaser snapshot admission: {error}"))??;
            let reply_bytes = guard
                .open_controller_response(MacPurpose::PhaserSnapshotReply, &controller, reply_bytes)
                .map_err(|error| anyhow::anyhow!("phaser snapshot reply rejected: {error}"))?;
            let reply: PhaserSnapshotReply = rmp_serde::from_slice(&reply_bytes)
                .map_err(|error| anyhow::anyhow!("decode PhaserSnapshotReply: {error}"))?;
            Ok::<_, anyhow::Error>(reply.events)
        };
        match tokio::time::timeout_at(deadline.instant(), attempt).await {
            Ok(Ok(events)) => return Ok(events),
            Ok(Err(error)) => {
                last_error = Some(error);
                if matches!(budget, RecoveryPullBudget::TerminalVerification) {
                    // One bounded trial only: the attested terminal hint this
                    // pull verifies already sealed the stream, so an
                    // unanswered or refused trial is re-driven by the waiter
                    // tick, not retried inline. The error's text is never
                    // inspected.
                    tracing::debug!("terminal-hint verification pull unanswered");
                    break;
                }
            }
            Err(_) => break,
        }
        let remaining = deadline
            .instant()
            .saturating_duration_since(tokio::time::Instant::now());
        let sleep_for = backoff.min(remaining);
        if !sleep_for.is_zero() {
            tokio::time::sleep(sleep_for).await;
        }
        backoff = (backoff * 2).min(Duration::from_millis(400));
    }
    Err(last_error
        .unwrap_or_else(|| anyhow::anyhow!("phaser snapshot pull deadline elapsed before any ack")))
}

impl PhaserClient {
    /// Subscribe `velo` to the controller's phaser at `controller`. Registers the
    /// `event` handler (feeds a local channel), sends the subscribe request, and returns
    /// a [`PhaserSubscription`] whose replay is the controller's snapshot and whose live
    /// tail is the pushed events — the same shape an in-process `Phaser::subscribe`
    /// yields, plus bounded loss recovery: a generation gap in the live tail pulls
    /// the missed prefix, and while a threshold waiter pends, a bounded pull per
    /// [`RECOVERY_TICK`] recovers a lost push (including the terminal one) or a
    /// silent post-reconnect channel. No pulls happen without a pending waiter.
    pub(crate) async fn subscribe(
        velo: std::sync::Arc<Velo>,
        controller: &PeerInfo,
        worker_group_id: u32,
        guard: &Arc<AdmittedSessionGuard>,
    ) -> anyhow::Result<PhaserSubscription> {
        // Register the push handler BEFORE subscribing, so no live event pushed between
        // the subscribe reply and handler registration is lost (the controller only
        // pushes after it has processed the subscribe, but registering first is safe).
        // Each push is admitted from the committed controller session.
        let (tx, live) = mpsc::unbounded_channel::<BroadcastEvent<PhaseEvent>>();
        let push_guard = guard.clone();
        velo.register_handler(
            Handler::am_handler_async(HANDLER_PHASER_EVENT, move |ctx: Context| {
                let tx = tx.clone();
                let guard = push_guard.clone();
                async move {
                    tracing::debug!("phaser push received");
                    let admitted = match guard.open_controller(MacPurpose::PhaserPush, &ctx) {
                        Ok(admitted) => admitted,
                        Err(error) => {
                            tracing::debug!(%error, "phaser push rejected");
                            return Err(anyhow::anyhow!("phaser push rejected: {error}"));
                        }
                    };
                    let event: BroadcastEvent<PhaseEvent> =
                        rmp_serde::from_slice(&admitted.payload).map_err(|error| {
                            anyhow::anyhow!("decode pushed PhaseEvent: {error}")
                        })?;
                    let _ = tx.send(event);
                    Ok(())
                }
            })
            .ordered()
            .build(),
        )
        .map_err(|error| anyhow::anyhow!("registering phaser event handler: {error}"))?;

        velo.register_peer(controller.clone())
            .map_err(|error| anyhow::anyhow!("register_peer controller: {error}"))?;

        if guard.worker_group_id() != Some(worker_group_id) {
            anyhow::bail!("phaser guard does not match the worker group identity");
        }
        let body = rmp_serde::to_vec(&PhaserSubscribeRequest {})
            .map_err(|error| anyhow::anyhow!("encode PhaserSubscribeRequest: {error}"))?;
        let reply_bytes = guard
            .submit_worker(
                MacPurpose::PhaserSubscribe,
                Bytes::from(body),
                |peer, framed| {
                    let velo = velo.clone();
                    async move {
                        velo.unary(HANDLER_PHASER_SUBSCRIBE)
                            .map_err(|error| anyhow::anyhow!("phaser subscribe builder: {error}"))?
                            .raw_payload(framed)
                            .instance(peer.instance_id())
                            .send()
                            .await
                            .map_err(|error| anyhow::anyhow!("phaser subscribe send: {error}"))
                    }
                },
            )
            .await
            .map_err(|error| anyhow::anyhow!("phaser subscribe admission: {error}"))??;
        let reply_bytes = guard
            .open_controller_response(MacPurpose::PhaserSnapshotReply, controller, reply_bytes)
            .map_err(|error| anyhow::anyhow!("phaser subscribe reply rejected: {error}"))?;
        let reply: PhaserSubscribeReply = rmp_serde::from_slice(&reply_bytes)
            .map_err(|error| anyhow::anyhow!("decode PhaserSubscribeReply: {error}"))?;

        // Reconstruct the broadcast subscription: replay from the reply, live from the
        // push channel — the same split the in-process broadcast produces.
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: reply.replay,
            live,
        });
        let (pull_velo, pull_controller, pull_guard) = (
            velo.clone(),
            controller.clone(),
            std::sync::Arc::clone(guard),
        );
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(move |after_generation, budget| {
                let (velo, controller, guard) = (
                    pull_velo.clone(),
                    pull_controller.clone(),
                    std::sync::Arc::clone(&pull_guard),
                );
                Box::pin(async move {
                    let timeout = match budget {
                        RecoveryPullBudget::Full => SNAPSHOT_PULL_TIMEOUT,
                        RecoveryPullBudget::TerminalVerification => {
                            TERMINAL_VERIFICATION_PULL_TIMEOUT
                        }
                    };
                    snapshot_pull_until(
                        velo,
                        controller,
                        guard,
                        after_generation,
                        RegistrationDeadline::after(timeout),
                        budget,
                    )
                    .await
                })
            }),
            tick: RECOVERY_TICK,
            max_consecutive_pull_failures: RECOVERY_MAX_CONSECUTIVE_PULL_FAILURES,
        });
        Ok(subscription)
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn admitted_push_trust_boundary_is_disclosed() {
        let production_module = include_str!("phaser_velo.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("module source has a test boundary");

        assert!(production_module.contains("connection provenance"));
        assert!(production_module.contains("committed roster"));
        assert!(production_module.contains("no missed transition or double count"));
    }
}

/// Timing-free access to the actual phaser service for integration proofs.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe {
    use super::*;

    /// Pull the actual authenticated bounded suffix under the integration's absolute deadline.
    pub async fn snapshot_pull_until_for_probe(
        velo: Arc<Velo>,
        controller: PeerInfo,
        guard: Arc<AdmittedSessionGuard>,
        after_generation: u64,
        deadline: super::super::connect::probe::RegistrationDeadline,
        budget: RecoveryPullBudget,
    ) -> anyhow::Result<Vec<BroadcastEvent<PhaseEvent>>> {
        super::snapshot_pull_until(
            velo,
            controller,
            guard,
            after_generation,
            deadline.0,
            budget,
        )
        .await
    }

    impl PhaserServer {
        /// Bind the production service to an authored admitted roster and phaser.
        pub fn bind_for_probe(
            velo: Arc<Velo>,
            phaser: Phaser,
            guard: Arc<AdmittedSessionGuard>,
        ) -> anyhow::Result<Self> {
            Self::bind(velo, phaser, guard)
        }
        /// Observe the actual tracked push-pump population.
        pub fn tracked_pump_count_for_probe(&self) -> usize {
            self.tracked_pump_count()
        }
        /// Clone actual abort handles so integration can prove task retirement.
        pub fn pumps_for_probe(&self) -> Vec<tokio::task::AbortHandle> {
            self.pumps
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .cloned()
                .collect()
        }
    }
    impl PhaserClient {
        /// Subscribe through the production authenticated replay and live-push path.
        pub async fn subscribe_for_probe(
            velo: Arc<Velo>,
            controller: &PeerInfo,
            worker_group_id: u32,
            guard: &Arc<AdmittedSessionGuard>,
        ) -> anyhow::Result<PhaserSubscription> {
            Self::subscribe(velo, controller, worker_group_id, guard).await
        }
    }
}
