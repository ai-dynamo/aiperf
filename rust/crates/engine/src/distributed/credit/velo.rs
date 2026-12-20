// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo carriage for the controller-owned credit lane.
//!
//! [`super::protocol`] defines the messages, [`super::router`]
//! decides placement, and [`super::transport`] defines the transport
//! seam plus a bare in-process implementation of it. This module is the real
//! one: the same three traits ([`CreditCommandSink`], [`CreditEventSource`],
//! [`WorkerGroupCreditClient`]) over two fire-and-forget Velo handlers,
//! [`HANDLER_CREDIT_COMMAND`] and [`HANDLER_CREDIT_EVENT`].
//!
//! # Admission in both directions
//!
//! The process-lifetime [`AdmittedSessionGuard`] checks the actual connection's
//! retained peer before credit decoding. Token mode carries raw bytes within
//! the run's trusted-network boundary. MAC mode adds directional, purpose-bound
//! replay integrity, not confidentiality or isolation from other PSK holders.
//! Routes come only from committed admission; event payloads never learn peers.
//!
//! # The credit codec stays the only credit codec
//!
//! What is sealed is the protocol's strict binary eager batch, carried as
//! opaque bytes. Semantic commands/events split before the transport commits
//! contiguous per-direction sequences; sender ownership extends through every
//! AM submission. Eager budgets use the target's effective payload capacity and
//! actual guard overhead: zero bytes for token, 42 for MAC, without byte-vector
//! expansion. The final submitted bytes are checked against that same capacity.
//!
//! Receivers validate the complete batch before forwarding its first item and
//! keep its items contiguous through bounded `send().await`. Production registers
//! asynchronous ordered handlers: Velo serializes each member's batches through
//! an unbounded ordering queue. A granted member also passes its admitted window;
//! neither that window nor the local channel establishes a total transport-memory
//! bound. Inline dispatch and physical reserved progress are not activated here.
//!
//! # Fault isolation
//!
//! Both inbound handlers are merged streams, so a fault attributable to one
//! frame is delivered as one `Err` item and the *lane itself* stays open,
//! exactly as [`CreditEventSource`]'s contract requires and as
//! [`ControllerCreditDispatcher::pump_until_closed`](super::transport::ControllerCreditDispatcher::pump_until_closed)
//! relies on. An admission rejection is not delivered at all: it is
//! unattributable by construction (the frame failed to prove who sent it), the
//! guard refuses that source/purpose without letting a payload choose a route.
//!
//! The transport's isolation does not, by itself, mean a single bad frame
//! leaves the *run* unaffected: `ControllerCreditIssuer`'s service loop
//! (`issuer.rs`'s `match frame? { ... }` call sites) propagates any
//! delivered `Err` with `?`, failing the whole run rather than skipping the
//! one frame. That is a deliberate fail-closed choice at the consumer, not a
//! gap in this module's isolation guarantee -- an authenticated frame that
//! still failed to decode or apply is treated as a fault serious enough to
//! distrust the run's state, matching this repository's fail-closed
//! convention for corrupted input, not a bug to relax.
//!
//! # Backpressure does not reach the remote sender
//!
//! Each lane is a bounded channel and the pump *awaits* capacity rather than
//! dropping on a full lane, because a dropped credit event would leak a credit
//! in the controller's router with nothing able to reconstruct it. That await
//! bounds the application channel, not total local memory: the channel itself
//! never grows past `CREDIT_LANE_CAPACITY`. **It does not throttle the remote
//! sender by itself.** Negotiated windows constrain granted logical operations,
//! but the active async ordered handlers and Velo's pre-handler transport channel
//! (`flume::unbounded()` in `make_channels`) remain unbounded queues. No inline
//! callback or bounded staging pump is active here.
//!
//! A finite authored concurrency/count budget can bound outstanding credits;
//! genuinely uncapped authoring cannot. These channels do not prove a complete
//! task/byte bound and do not enable inline dispatch or an enforced-total-bound
//! capability. Lossless reports and authored pacing must not acquire a hidden
//! HTTP-active cap merely because the transport is temporarily full. The worker
//! consumer deliberately does not drop a command the controller owns. Both lanes are taken by a real run:
//! [`crate::distributed::controller::run_distributed`] takes the controller's when
//! [`activation`](super::activation) admits controller-owned
//! routing, and the worker group binds its own from
//! `crate::runtime`'s `connect_credit_work_source` hook.

use std::sync::{Arc, OnceLock};

use aiperf_core::model::distributed::credit_flow::{
    CreditBatchReceipt, DirectionBudget, FlowDirection, OperationBudget, ReceiptStatus,
};
use bytes::Bytes;
use parking_lot::Mutex;
use tokio::sync::mpsc;
use velo::{Context, Handler, InstanceId, PeerInfo, Velo};

use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::credit::protocol::{
    ControllerCreditCommand, ControllerCreditFrame, CreditProtocolError, HANDLER_CREDIT_COMMAND,
    HANDLER_CREDIT_COMMAND_RECEIPT, HANDLER_CREDIT_EVENT, HANDLER_CREDIT_EVENT_RECEIPT,
    RoutedCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
    eager::{self, EagerBudget},
};
use crate::distributed::credit::transport::flow::{
    BatchDequeue, Charge, DequeueTicket, FlowWindow, GateVerdict, IngressGate, Inventory,
    SubmissionSlot,
};
use crate::distributed::credit::transport::{
    CreditCommandSink, CreditEventSource, CreditSubmission, CreditTransportError,
    WorkerGroupCreditClient, WorkerGroupEventSink,
};
use crate::distributed::join::{MemberId, mac::MacPurpose};
use crate::distributed::transport::WorkerGroupTransportError;

/// Capacity of each Velo-backed credit lane.
///
/// Matches the controller's other control-plane channels. Bounded for the
/// reason stated in the module documentation: the alternative to backpressure
/// here is unbounded memory growth, not faster delivery.
const CREDIT_LANE_CAPACITY: usize = 1024;

/// One inbound credit lane item: a decoded frame, or the per-frame protocol
/// fault that consumed its bytes.
type Inbound<T> = Result<QueuedFrame<T>, CreditProtocolError>;

/// Transport ownership follows the queued frame until its actual consumer
/// removes it. Dropping an unread frame aborts the batch's receipt.
struct QueuedFrame<T> {
    frame: T,
    ticket: Option<DequeueTicket>,
}

impl<T> QueuedFrame<T> {
    fn take(mut self) -> T {
        if let Some(ticket) = self.ticket.take() {
            ticket.transferred();
        }
        self.frame
    }
}

fn io(error: impl std::fmt::Display) -> WorkerGroupTransportError {
    WorkerGroupTransportError::Io(error.to_string())
}

/// Forward one inbound item, awaiting lane capacity rather than dropping it.
/// Returns whether the item's ownership actually transferred: a closed lane
/// means the queued work was dropped, which a dequeue receipt must report as
/// aborted rather than release.
async fn forward<T>(
    sender: &mpsc::Sender<Inbound<T>>,
    item: Result<T, CreditProtocolError>,
    lane: &'static str,
    ticket: Option<DequeueTicket>,
) -> bool {
    let item = item.map(|frame| QueuedFrame { frame, ticket });
    if sender.send(item).await.is_err() {
        tracing::debug!(
            component = "distributed_credit",
            lane,
            "dropping a credit frame whose receiving lane is gone"
        );
        return false;
    }
    true
}

fn eager_capacity(velo: &Velo, peer: &PeerInfo, handler: &str) -> usize {
    velo.messenger()
        .effective_eager_payload(peer.instance_id(), handler, None)
        .min(eager::CREDIT_EAGER_CEILING - 1)
}

/// The encoding budget for one admitted target. A granted sealed-message cap
/// tightens — never widens — the transport's eager ceiling, so every batch the
/// grant's window is later asked to reserve already fits the grant by
/// construction instead of being refused after its sequences were committed.
fn admitted_budget(
    velo: &Velo,
    guard: &AdmittedSessionGuard,
    peer: &PeerInfo,
    handler: &str,
    grant: Option<&DirectionBudget>,
) -> Result<EagerBudget, CreditTransportError> {
    let mut ceiling = eager_capacity(velo, peer, handler);
    if let Some(grant) = grant {
        ceiling = ceiling.min(grant.max_message_bytes as usize);
    }
    Ok(EagerBudget::with_ceiling(
        ceiling,
        guard.framing_overhead(),
        0,
        1,
    )?)
}

async fn submit_raw(
    velo: &Velo,
    peer: PeerInfo,
    handler: &str,
    bytes: Bytes,
) -> Result<(), CreditTransportError> {
    if bytes.len() > eager_capacity(velo, &peer, handler) {
        return Err(CreditTransportError::Io(
            "sealed credit batch exceeds the eager safety budget".into(),
        ));
    }
    velo.am_send(handler)
        .map_err(|error| CreditTransportError::Io(error.to_string()))?
        .raw_payload(bytes)
        .instance(peer.instance_id())
        .send()
        .await
        .map_err(|error| CreditTransportError::Io(error.to_string()))
}

/// Which conserved inventory one command draws from. Cancellation and
/// finalization keep their own inventory so they progress at a full ordinary
/// window; the window's contiguous sequence authority still orders them after
/// every earlier admitted command.
fn command_inventory(command: &ControllerCreditCommand) -> Inventory {
    match command {
        ControllerCreditCommand::Cancel { .. }
        | ControllerCreditCommand::Revoke { .. }
        | ControllerCreditCommand::Shutdown { .. } => Inventory::Reserved,
        _ => Inventory::Ordinary,
    }
}

/// Which conserved inventory one event draws from: loss reports, non-normal
/// terminals and the graph flush fence are cancellation/finalization progress.
fn event_inventory(event: &WorkerGroupCreditEvent) -> Inventory {
    match event {
        WorkerGroupCreditEvent::WorkerLost(_)
        | WorkerGroupCreditEvent::RevokeAttestation { .. }
        | WorkerGroupCreditEvent::GraphWindowFlushed { .. } => Inventory::Reserved,
        WorkerGroupCreditEvent::Return(event)
            if !matches!(
                event.kind,
                aiperf_workloads::routing::events::CreditReturnKind::Normal
            ) =>
        {
            Inventory::Reserved
        }
        _ => Inventory::Ordinary,
    }
}

/// Bind one encoded batch's exact identity for its dequeue receipt. The
/// identity comes from the actual final bytes — the same decoding the
/// receiver applies — so sender and receiver cannot disagree about the batch.
/// `sealed_overhead` is the guard's exact authentication framing bytes, making
/// `sealed_bytes` identical to the wire payload length the receiver sees.
fn batch_receipt(
    session_id: [u8; 16],
    group: u32,
    direction: FlowDirection,
    first_sequence: u64,
    items: u32,
    body: &[u8],
    sealed_overhead: usize,
) -> Result<CreditBatchReceipt, CreditTransportError> {
    if items == 0 {
        return Err(CreditTransportError::Io(
            "credit receipt cannot bind an empty batch".into(),
        ));
    }
    Ok(CreditBatchReceipt {
        session_id,
        worker_group_id: group,
        direction,
        first_sequence,
        last_sequence: first_sequence + u64::from(items) - 1,
        items,
        sealed_bytes: (body.len() + sealed_overhead) as u64,
        body_digest: *blake3::hash(body).as_bytes(),
        status: ReceiptStatus::Dequeued,
    })
}

/// Recover a command batch's identity from its final encoded bytes.
fn command_receipt(
    session_id: [u8; 16],
    group: u32,
    body: &[u8],
    sealed_overhead: usize,
    authority_items: u32,
) -> Result<CreditBatchReceipt, CreditTransportError> {
    let frames = eager::decode_controller_batch(body)?;
    if command_batch_weight(&frames) != authority_items {
        return Err(CreditTransportError::Io(
            "encoded command authority differs from its reserved weight".into(),
        ));
    }
    let first = frames
        .first()
        .ok_or_else(|| CreditTransportError::Io("credit batch produced no frames".into()))?;
    batch_receipt(
        session_id,
        group,
        FlowDirection::Commands,
        first.sequence,
        frames.len() as u32,
        body,
        sealed_overhead,
    )
}

/// Recover an event batch's identity from its final encoded bytes.
fn event_receipt(
    session_id: [u8; 16],
    group: u32,
    body: &[u8],
    sealed_overhead: usize,
) -> Result<CreditBatchReceipt, CreditTransportError> {
    let frames = eager::decode_worker_group_batch(body)?;
    let first = frames
        .first()
        .ok_or_else(|| CreditTransportError::Io("credit batch produced no frames".into()))?;
    batch_receipt(
        session_id,
        group,
        FlowDirection::Events,
        first.sequence,
        frames.len() as u32,
        body,
        sealed_overhead,
    )
}

/// Authenticated member and direction whose window owns the submitted work.
struct FlowRoute {
    group: u32,
    direction: FlowDirection,
}

/// Build the immutable admitted window and start its resend ticker once.
fn send_window(
    guard: &Arc<AdmittedSessionGuard>,
    cell: &OnceLock<Arc<FlowWindow>>,
    route: FlowRoute,
    velo: &Arc<Velo>,
    custody: &Arc<SubmissionSlot<CreditSubmission>>,
    retry_timer: &Arc<dyn RetryTimer>,
) -> Result<Option<Arc<FlowWindow>>, CreditTransportError> {
    if let Some(window) = cell.get() {
        return Ok(Some(Arc::clone(window)));
    }
    let FlowRoute { group, direction } = route;
    let member = MemberId::WorkerGroup(group);
    let Some(grant) = guard.admitted_flow(member) else {
        return Ok(None);
    };
    let session_id = guard.session_id(member).ok_or_else(|| {
        CreditTransportError::Io("admitted credit grant without a session".into())
    })?;
    let budget = match direction {
        FlowDirection::Commands => grant.commands,
        FlowDirection::Events => grant.events,
    };
    let window = FlowWindow::new(session_id, group, direction, budget)?;
    let stored = Arc::clone(cell.get_or_init(|| window.clone()));
    if Arc::as_ptr(&stored) == Arc::as_ptr(&window) {
        // This call created the window: its resend ticker starts with it.
        spawn_resend_ticker(
            &stored,
            custody,
            velo,
            guard,
            member,
            direction,
            retry_timer,
        );
    }
    Ok(Some(stored))
}

/// The resend backoff schedule: driven by each batch's own physical
/// retransmission count, capped — and never a lifetime cap, so a
/// live-but-slow receiver is not a lost one.
const RESEND_BACKOFF_BASE: std::time::Duration = std::time::Duration::from_millis(5);
const RESEND_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_millis(100);

/// Spawn the send window's resend ticker: while the oldest batch stays pending
/// past its (count-driven, capped) backoff, re-send its exact bytes under a
/// fresh MAC seal, through the same submission custody as production sends.
/// Never a lifetime cap — a live-but-slow receiver is not a lost one. Route
/// preparation, handler readiness and predecessor transport failures are
/// retryable delivery states, not integrity aborts; admission/liveness owns any
/// eventual member-loss verdict. The ticker parks on the
/// window's change notification instead of polling an empty window, and holds
/// every session object WEAKLY — the parked task retains nothing but the tiny
/// notification handle, so a dropped sink wakes it (the window's Drop
/// notifies) and it exits instead of retaining Velo. One ticker per window and
/// one outstanding resend per cycle, so concurrent retry ownership and
/// retained bytes stay bounded by the window's own accounting.
fn spawn_resend_ticker(
    window: &Arc<FlowWindow>,
    custody: &Arc<SubmissionSlot<CreditSubmission>>,
    velo: &Arc<Velo>,
    guard: &Arc<AdmittedSessionGuard>,
    member: MemberId,
    direction: FlowDirection,
    timer: &Arc<dyn RetryTimer>,
) {
    let window = Arc::downgrade(window);
    let custody = Arc::downgrade(custody);
    let velo = Arc::downgrade(velo);
    let guard = Arc::downgrade(guard);
    let timer = Arc::clone(timer);
    tokio::spawn(async move {
        let mut interval = RESEND_BACKOFF_BASE;
        // Retained directly: the notification handle owns nothing, unlike the
        // window it belongs to. A cloned handle also survives the window's
        // Drop, whose notify is this task's wake-up-to-exit.
        let Some(changes) = window.upgrade().map(|window| window.changes()) else {
            return;
        };
        loop {
            // Notification-driven, never an idle poll: park until a batch is
            // pending; the window's Drop wakes the park and fails the upgrade.
            let window = loop {
                let notified = changes.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let Some(window) = window.upgrade() else {
                    return;
                };
                if window.has_pending() {
                    break window;
                }
                if window.is_aborted() {
                    // Terminal and drained: nothing will ever be pending again.
                    return;
                }
                drop(window);
                notified.await;
            };
            timer.sleep(interval).await;
            let Some((receipt, body)) = window.oldest_pending() else {
                interval = RESEND_BACKOFF_BASE;
                continue;
            };
            let Some(custody) = custody.upgrade() else {
                return;
            };
            // A resend never waits behind — or delays — an in-progress
            // production send; the next cycle retries. A CLOSED custody is
            // terminal for the ticker, not busy.
            let acquired = match custody.try_acquire() {
                Ok(acquired) => acquired,
                Err(_) => return,
            };
            let Some(_custody) = acquired else {
                continue;
            };
            let Ok(attempts) = window.note_resend(receipt.first_sequence) else {
                return;
            };
            if attempts == 0 {
                // Settled between the read and the note: nothing to resend.
                interval = RESEND_BACKOFF_BASE;
                continue;
            }
            // The batch's own physical retransmission count drives the capped
            // backoff — never a local interval guess.
            interval = RESEND_BACKOFF_BASE
                .saturating_mul(attempts)
                .min(RESEND_BACKOFF_CAP);
            let (Some(velo), Some(guard)) = (velo.upgrade(), guard.upgrade()) else {
                return;
            };
            let sent = match direction {
                FlowDirection::Commands => {
                    guard
                        .submit_controller(
                            member,
                            MacPurpose::CreditCommand,
                            body,
                            |peer, bytes| submit_raw(&velo, peer, HANDLER_CREDIT_COMMAND, bytes),
                        )
                        .await
                }
                FlowDirection::Events => {
                    guard
                        .submit_worker(MacPurpose::CreditEvent, body, |peer, bytes| {
                            submit_raw(&velo, peer, HANDLER_CREDIT_EVENT, bytes)
                        })
                        .await
                }
            };
            if !matches!(sent, Ok(Ok(()))) {
                // Preparing routes, handlers that are not registered yet and
                // predecessor disconnects are retryable. Keep the exact pending
                // batch and charge for the next capped backoff; only an
                // authenticated integrity/receiver abort is terminal.
                tracing::debug!(
                    component = "distributed_credit",
                    "credit batch resend was not delivered; retrying without latching abort"
                );
                continue;
            }
        }
    });
}

/// One batch's conserved charge: its LOGICAL authority items (a Grant's record
/// count per frame, one otherwise — the same unit the receiver's gate
/// enforces), the exact sealed bytes, and the one submitted message. The
/// receipt's `items` field stays the frame count for the sequence identity.
fn batch_charge(receipt: &CreditBatchReceipt, authority_items: u32) -> Charge {
    Charge {
        items: authority_items,
        bytes: receipt.sealed_bytes,
        messages: 1,
    }
}

/// Emit one authenticated ingress-dequeue receipt on the reverse lane's
/// receipt handler, with bounded immediate retry: a closed connection does not
/// heal in-process, so there is no backoff to buy — and none is owed, since the
/// sender's own resend re-asks for the receipt. Terminal failure surfaces to
/// the caller, which faults the direction by name instead of silently
/// stranding the peer's conserved window.
async fn emit_receipt(
    velo: &Arc<Velo>,
    guard: &Arc<AdmittedSessionGuard>,
    receipt: CreditBatchReceipt,
    #[cfg(feature = "test-util")] drop_hook: &DropReceiptHook,
) -> Result<(), CreditTransportError> {
    let wire = receipt
        .encode()
        .map_err(|error| CreditTransportError::Io(error.to_string()))?;
    let member = MemberId::WorkerGroup(receipt.worker_group_id);
    let mut attempt = 0_u32;
    loop {
        attempt += 1;
        #[cfg(feature = "test-util")]
        if drop_hook
            .try_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |remaining| remaining.checked_sub(1),
            )
            .is_ok()
        {
            // Test hook: this emission is lost on the wire. The sender's resend
            // will re-ask; the receiver re-answers from the settled identity.
            return Ok(());
        }
        let bytes = Bytes::copy_from_slice(&wire);
        let outcome = match receipt.direction {
            FlowDirection::Commands => {
                guard
                    .submit_worker(MacPurpose::CreditCommandReceipt, bytes, |peer, bytes| {
                        submit_raw(velo, peer, HANDLER_CREDIT_COMMAND_RECEIPT, bytes)
                    })
                    .await
            }
            FlowDirection::Events => {
                guard
                    .submit_controller(
                        member,
                        MacPurpose::CreditEventReceipt,
                        bytes,
                        |peer, bytes| submit_raw(velo, peer, HANDLER_CREDIT_EVENT_RECEIPT, bytes),
                    )
                    .await
            }
        };
        if matches!(outcome, Ok(Ok(()))) {
            return Ok(());
        }
        if attempt >= RECEIPT_SEND_ATTEMPTS {
            return Err(CreditTransportError::Io(format!(
                "credit {:?} receipt for batch at sequence {} could not be delivered after \
                 {RECEIPT_SEND_ATTEMPTS} attempts; the peer's conserved window cannot settle",
                receipt.direction, receipt.first_sequence
            )));
        }
    }
}

/// Receipt emission trials before the failure is terminal for the direction.
const RECEIPT_SEND_ATTEMPTS: u32 = 3;

/// The resend ticker's clock seam: production sleeps on the real tokio timer;
/// tests inject determinism. Futures are Send so the ticker runs on any
/// runtime — the engine's `Rc<dyn Clock>` cannot cross a spawned task, and the
/// sink constructors' call sites are the transport owner's, so this seam is
/// the injection point instead.
pub(crate) trait RetryTimer: Send + Sync {
    /// Sleep for `duration` of this timer's time.
    fn sleep(
        &self,
        duration: std::time::Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
}

/// The production timer: real wall-clock sleeps via tokio.
pub(crate) struct TokioRetryTimer;

impl RetryTimer for TokioRetryTimer {
    fn sleep(
        &self,
        duration: std::time::Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
        Box::pin(tokio::time::sleep(duration))
    }
}

/// Test-only receipt-loss injection, one per endpoint instance so parallel
/// tests never interfere: the next N emissions report success without
/// sending, so the sender's resend path is what repairs the batch.
#[cfg(feature = "test-util")]
type DropReceiptHook = std::sync::Arc<std::sync::atomic::AtomicUsize>;

/// One member's granted ingress pipeline: the receiver-side gate plus the
/// re-answer drain. Batches forward on the member's ORDERED per-sender lane
/// task (the vendor's dispatch), so there is no separate staging queue to
/// overflow — a granted sender's own window bounds what can be in flight, and
/// an ungranted member's lane holds exactly what it always did. The re-answer
/// queue is independent and drop-on-full: a re-answer never waits behind a
/// forward parked on a full consumer lane, and the sender's resend re-asks.
struct IngressPipeline {
    /// Admitted process instance. The derived member session id is stable over
    /// restarts, so only this identity distinguishes a successor's sequence space.
    incarnation: InstanceId,
    gate: Option<Arc<IngressGate>>,
    reanswer: mpsc::Sender<CreditBatchReceipt>,
}

/// Drain one pipeline's re-answer queue, independent of the forward lane: a
/// re-answer never waits behind a forward parked on a full consumer lane.
/// Best-effort per item — the sender's resend re-asks on any loss.
async fn reanswer_pump(
    mut inbox: mpsc::Receiver<CreditBatchReceipt>,
    velo: Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    #[cfg(feature = "test-util")] drop_hook: DropReceiptHook,
) {
    while let Some(receipt) = inbox.recv().await {
        if let Err(error) = emit_receipt(
            &velo,
            &guard,
            receipt,
            #[cfg(feature = "test-util")]
            &drop_hook,
        )
        .await
        {
            tracing::debug!(
                component = "distributed_credit",
                %error,
                "dropping a credit reanswer the sender will re-ask for"
            );
        }
    }
}

/// Return the current instance's pipeline, replacing every gate and high-water
/// when admission hands the member to a successor process. The ordered handler
/// normally makes this uncontended; the mutex also keeps test dispatch controls
/// from ever returning the predecessor's gate to a successor.
fn pipeline_for_incarnation(
    cell: &Mutex<Option<Arc<IngressPipeline>>>,
    incarnation: InstanceId,
    build: impl FnOnce() -> Option<Arc<IngressPipeline>>,
) -> Option<Arc<IngressPipeline>> {
    let mut cell = cell.lock();
    if let Some(pipeline) = cell.as_ref()
        && pipeline.incarnation == incarnation
    {
        return Some(Arc::clone(pipeline));
    }
    let pipeline = build()?;
    *cell = Some(Arc::clone(&pipeline));
    Some(pipeline)
}

/// Build or return the member's current-instance ingress pipeline: a fresh gate
/// from its admitted grant and sequence base, plus the re-answer drain. A
/// successor starts its own event numbering at zero and therefore never shares
/// the predecessor's expected-next high-water.
fn pipeline_for(
    cell: &Mutex<Option<Arc<IngressPipeline>>>,
    incarnation: InstanceId,
    group: u32,
    direction: FlowDirection,
    guard: &Arc<AdmittedSessionGuard>,
    velo: &Arc<Velo>,
    #[cfg(feature = "test-util")] drop_hook: &DropReceiptHook,
) -> Option<Arc<IngressPipeline>> {
    pipeline_for_incarnation(cell, incarnation, || {
        let member = MemberId::WorkerGroup(group);
        let gate = match guard.admitted_flow(member) {
            Some(grant) => {
                let session_id = guard.session_id(member)?;
                let budget = match direction {
                    FlowDirection::Commands => grant.commands,
                    FlowDirection::Events => grant.events,
                };
                let ingress_base = guard.credit_ingress_base(member)?;
                let gate = IngressGate::new(session_id, group, direction, budget, ingress_base)
                    .map_err(|error| {
                        tracing::debug!(
                            component = "distributed_credit",
                            %error,
                            "dropping a batch whose admitted grant failed validation"
                        );
                        error
                    })
                    .ok()?;
                Some(Arc::new(gate))
            }
            None => None,
        };
        let (reanswer, reanswer_inbox) =
            mpsc::channel(gate.as_ref().map_or(1, |gate| gate.queue_capacity()));
        let pipeline = Arc::new(IngressPipeline {
            incarnation,
            gate,
            reanswer,
        });
        tokio::spawn(reanswer_pump(
            reanswer_inbox,
            Arc::clone(velo),
            Arc::clone(guard),
            #[cfg(feature = "test-util")]
            Arc::clone(drop_hook),
        ));
        Some(pipeline)
    })
}

/// One batch's conserved inventory class from its trusted decoded frames. The
/// production cursor never mixes classes within a batch, so a mixed batch is
/// fabricated — the caller faults it terminally.
fn event_batch_inventory(
    frames: &[WorkerGroupCreditFrame],
) -> Result<Inventory, CreditProtocolError> {
    classify_inventory(frames.iter().map(|frame| event_inventory(&frame.event)))
}

fn command_batch_inventory(
    frames: &[ControllerCreditFrame],
) -> Result<Inventory, CreditProtocolError> {
    classify_inventory(frames.iter().map(|frame| command_inventory(&frame.command)))
}

fn classify_inventory(
    mut classes: impl Iterator<Item = Inventory>,
) -> Result<Inventory, CreditProtocolError> {
    let Some(first) = classes.next() else {
        return Ok(Inventory::Ordinary);
    };
    if classes.any(|class| class != first) {
        return Err(CreditProtocolError::Decode(
            "credit batch mixes ordinary and reserved inventory".into(),
        ));
    }
    Ok(first)
}

/// A command batch's LOGICAL authority weight: one per frame, plus the record
/// count of each Grant — the unit the granted window's item budget is in,
/// recomputed from the decoded frames on both sides.
fn command_batch_weight(frames: &[ControllerCreditFrame]) -> u32 {
    frames
        .iter()
        .map(|frame| frame.command.authority_items())
        .fold(0_u32, |sum, items| {
            sum.saturating_add(u32::try_from(items).unwrap_or(u32::MAX))
        })
}

/// Register the controller's command-receipt handler at most once, on the
/// first granted send. Receipts can arrive only after the batch they
/// acknowledge was sent, so registering here still precedes every receipt.
async fn ensure_command_receipt_handler(
    velo: &Arc<Velo>,
    guard: &Arc<AdmittedSessionGuard>,
    windows: &Arc<Vec<OnceLock<Arc<FlowWindow>>>>,
    registered: &tokio::sync::OnceCell<()>,
) -> Result<(), CreditTransportError> {
    registered
        .get_or_try_init(|| async move {
            let handler_guard = Arc::clone(guard);
            let windows = Arc::clone(windows);
            velo.register_handler(
                Handler::am_handler(HANDLER_CREDIT_COMMAND_RECEIPT, move |ctx: Context| {
                    let guard = Arc::clone(&handler_guard);
                    let windows = Arc::clone(&windows);
                    {
                        let Ok(opened) = guard.open_worker(MacPurpose::CreditCommandReceipt, &ctx)
                        else {
                            return Ok(());
                        };
                        let Ok(receipt) = CreditBatchReceipt::decode(&opened.payload) else {
                            tracing::debug!(
                                component = "distributed_credit",
                                "dropping an undecodable credit command receipt"
                            );
                            return Ok(());
                        };
                        let MemberId::WorkerGroup(group) = opened.member;
                        let Some(window) = windows.get(group as usize).and_then(|cell| cell.get())
                        else {
                            tracing::debug!(
                                component = "distributed_credit",
                                worker_group_id = group,
                                "dropping a credit receipt for a member without a send window"
                            );
                            return Ok(());
                        };
                        // `open_worker` authenticated the current incarnation
                        // and selected its member. The conserved window does
                        // not pin the predecessor's process peer across a
                        // same-session replacement.
                        if let Err(error) = window.settle_authenticated(receipt) {
                            // A wrong, stale, duplicate or aborted receipt never
                            // replenishes capacity; the abort itself poisons the
                            // window, so a dropped batch cannot be hidden.
                            tracing::debug!(
                                component = "distributed_credit",
                                worker_group_id = group,
                                %error,
                                "refusing a credit command receipt"
                            );
                        }
                        Ok(())
                    }
                })
                .inline()
                .build(),
            )
            .map_err(|error| CreditTransportError::Io(error.to_string()))?;
            Ok::<(), CreditTransportError>(())
        })
        .await?;
    Ok(())
}

/// The controller's outbound half of the credit lane over Velo.
///
/// Each command targets the worker's committed process-lifetime Velo peer.
/// Admission, not a later event or payload-asserted address, owns that route.
#[derive(Clone)]
pub struct VeloCreditCommandSink {
    velo: Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    submissions: Vec<Arc<super::transport::flow::SubmissionSlot<CreditSubmission>>>,
    /// Per-group conserved Commands-direction send windows. A cell stays empty
    /// until the member's committed session carries an exact admitted grant;
    /// without one, sends proceed on the bounded lane exactly as before.
    windows: Arc<Vec<OnceLock<Arc<FlowWindow>>>>,
    /// The shared command-receipt ingress handler, registered at most once on
    /// the first granted send (receipts can only follow a send).
    receipt_handler: Arc<tokio::sync::OnceCell<()>>,
    /// The resend ticker's injected clock seam: production sleeps on the real
    /// tokio timer; tests drive a deterministic one.
    retry_timer: Arc<dyn RetryTimer>,
}

impl VeloCreditCommandSink {
    // Constructed by `VeloControllerTransport::take_credit_lane`.
    pub(crate) fn new(velo: Arc<Velo>, guard: Arc<AdmittedSessionGuard>) -> Self {
        let groups = guard.planned_member_count();
        let submissions = guard
            .credit_command_sequence_probes()
            .into_iter()
            .map(|probe| {
                super::transport::flow::SubmissionSlot::new(CreditSubmission::with_published_next(
                    probe,
                ))
            })
            .collect();
        Self {
            velo,
            guard,
            submissions,
            windows: Arc::new((0..groups).map(|_| OnceLock::new()).collect()),
            receipt_handler: Arc::new(tokio::sync::OnceCell::new()),
            retry_timer: Arc::new(TokioRetryTimer),
        }
    }

    /// The controller's velo instance, for a test that ships a raw frame.
    #[cfg(feature = "test-util")]
    pub fn velo(&self) -> &Arc<Velo> {
        &self.velo
    }

    fn route(&self, worker_group_id: u32) -> Result<PeerInfo, CreditTransportError> {
        self.guard
            .peer(MemberId::WorkerGroup(worker_group_id))
            .ok_or_else(|| {
                CreditTransportError::Io(format!(
                    "worker group {worker_group_id} has no committed credit route"
                ))
            })
    }
}

#[async_trait::async_trait(?Send)]
impl CreditCommandSink for VeloCreditCommandSink {
    /// The member's admitted operation inventory, when its session carries an
    /// exact grant. `None` asserts no bound; it is never replaced by a local
    /// default.
    fn operation_budget(&self, worker_group_id: u32) -> Option<OperationBudget> {
        self.guard
            .admitted_flow(MemberId::WorkerGroup(worker_group_id))
            .map(|flow| flow.operations)
    }

    fn send_cursor(&mut self, command: RoutedCreditCommand) -> super::transport::CreditSend {
        let velo = self.velo.clone();
        let guard = self.guard.clone();
        let group = command.worker_group_id;
        let route = self.route(group);
        let submission = self.submissions.get(group as usize).cloned();
        let windows = Arc::clone(&self.windows);
        let receipt_handler = Arc::clone(&self.receipt_handler);
        let inventory = command_inventory(&command.command);
        let retry_timer = Arc::clone(&self.retry_timer);
        Box::pin(async move {
            let peer = route?;
            let slot = submission.ok_or_else(|| {
                CreditTransportError::Io("credit submission has no planned worker group".into())
            })?;
            let mut custody = slot.clone().acquire().await?;
            let submission = custody.get_mut()?;
            // Everything fallible that does not mutate the submission runs
            // first: the grant-tightened budget, the conserved send window's
            // one-time construction, and the receipt handler's one-time
            // registration. Sequences commit only after all of it succeeded.
            let grant = guard.admitted_flow(MemberId::WorkerGroup(group));
            let budget = admitted_budget(
                &velo,
                &guard,
                &peer,
                HANDLER_CREDIT_COMMAND,
                grant.as_ref().map(|flow| &flow.commands),
            )?;
            let window = match windows.get(group as usize) {
                Some(cell) => send_window(
                    &guard,
                    cell,
                    FlowRoute {
                        group,
                        direction: FlowDirection::Commands,
                    },
                    &velo,
                    &slot,
                    &retry_timer,
                )?,
                None => None,
            };
            if window.is_some() {
                ensure_command_receipt_handler(&velo, &guard, &windows, &receipt_handler).await?;
            }
            let max_batch_items = grant.as_ref().map(|flow| flow.commands.max_batch_items);
            let input = [command.command];
            let mut batches = submission.command_batches(group, &input, budget, max_batch_items)?;
            while let Some((body, weight)) = batches.next_batch()? {
                let body = Bytes::from(body);
                if let Some(window) = &window {
                    // Charge and bind the exact sealed batch before the first
                    // ambiguous network effect: a failed or cancelled send can
                    // never be replenished without the peer's authenticated
                    // ingress-dequeue receipt. The window retains the exact
                    // bytes within the charged accounting for resends.
                    let session_id =
                        guard
                            .session_id(MemberId::WorkerGroup(group))
                            .ok_or_else(|| {
                                CreditTransportError::Io(
                                    "admitted credit grant without a session".into(),
                                )
                            })?;
                    let receipt = command_receipt(
                        session_id,
                        group,
                        &body,
                        guard.framing_overhead(),
                        weight,
                    )?;
                    // A reserve that would block means a receipt is missing:
                    // while THIS path — not the idle ticker — holds the
                    // submission custody, keep re-sending the oldest due batch
                    // under capped backoff until capacity frees or the window
                    // faults. One lost reanswer can never strand the window.
                    while let Some((old_receipt, old_body)) =
                        window.due_resend_before_wait(inventory, batch_charge(&receipt, weight))
                    {
                        let attempts = window.note_resend(old_receipt.first_sequence)?;
                        if attempts == 0 {
                            // Settled between the read and the note.
                            continue;
                        }
                        guard
                            .submit_controller(
                                MemberId::WorkerGroup(group),
                                MacPurpose::CreditCommand,
                                old_body,
                                |peer, bytes| {
                                    submit_raw(&velo, peer, HANDLER_CREDIT_COMMAND, bytes)
                                },
                            )
                            .await
                            .map_err(|error| CreditTransportError::Io(error.to_string()))??;
                        // Capped backoff from the batch's own resend count; an
                        // integrity fault cuts the wait short.
                        tokio::select! {
                            () = retry_timer.sleep(
                                RESEND_BACKOFF_BASE
                                    .saturating_mul(attempts)
                                    .min(RESEND_BACKOFF_CAP),
                            ) => {}
                            () = window.wait_for_abort() => {}
                        }
                    }
                    window
                        .clone()
                        .reserve(inventory, batch_charge(&receipt, weight))
                        .await?
                        .submit(receipt, body.clone())?;
                }
                let sent = if window.is_some() {
                    guard
                        .submit_controller_incarnation(
                            MemberId::WorkerGroup(group),
                            &peer,
                            MacPurpose::CreditCommand,
                            body,
                            |peer, bytes| submit_raw(&velo, peer, HANDLER_CREDIT_COMMAND, bytes),
                        )
                        .await
                } else {
                    // No granted gate or resume base exists on this path. Keep
                    // the original current-route replacement semantics.
                    guard
                        .submit_controller(
                            MemberId::WorkerGroup(group),
                            MacPurpose::CreditCommand,
                            body,
                            |peer, bytes| submit_raw(&velo, peer, HANDLER_CREDIT_COMMAND, bytes),
                        )
                        .await
                };
                sent.map_err(|error| CreditTransportError::Io(error.to_string()))??;
            }
            // End the cursor's borrow before the allocator is touched again.
            drop(batches);
            submission.submitted();
            Ok(())
        })
    }

    async fn send_batch(
        &mut self,
        commands: &[RoutedCreditCommand],
    ) -> Result<(), CreditTransportError> {
        let mut start = 0;
        while start < commands.len() {
            let group = commands[start].worker_group_id;
            let inventory = command_inventory(&commands[start].command);
            // Coalesce consecutive same-peer work of one inventory class, so a
            // batch never mixes ordinary and reserved charges.
            let count = commands[start..]
                .iter()
                .take_while(|command| {
                    command.worker_group_id == group
                        && command_inventory(&command.command) == inventory
                })
                .count();
            let peer = self.route(group)?;
            let index = group as usize;
            let mut custody = self.submissions[index].clone().acquire().await?;
            let submission = custody.get_mut()?;
            // Everything fallible that does not mutate the submission runs
            // first: the grant-tightened budget, the conserved send window's
            // one-time construction, and the receipt handler's one-time
            // registration. Sequences commit only after all of it succeeded.
            let grant = self.guard.admitted_flow(MemberId::WorkerGroup(group));
            let budget = admitted_budget(
                &self.velo,
                &self.guard,
                &peer,
                HANDLER_CREDIT_COMMAND,
                grant.as_ref().map(|flow| &flow.commands),
            )?;
            let window = match self.windows.get(index) {
                Some(cell) => send_window(
                    &self.guard,
                    cell,
                    FlowRoute {
                        group,
                        direction: FlowDirection::Commands,
                    },
                    &self.velo,
                    &self.submissions[index],
                    &self.retry_timer,
                )?,
                None => None,
            };
            if window.is_some() {
                ensure_command_receipt_handler(
                    &self.velo,
                    &self.guard,
                    &self.windows,
                    &self.receipt_handler,
                )
                .await?;
            }
            let max_batch_items = grant.as_ref().map(|flow| flow.commands.max_batch_items);
            let semantic = commands[start..start + count]
                .iter()
                .map(|command| command.command.clone())
                .collect::<Vec<_>>();
            let mut batches =
                submission.command_batches(group, &semantic, budget, max_batch_items)?;
            // This exclusive sender borrow covers reservation, sealing and every
            // submission. Route/socket reconnect never resets the run counter.
            while let Some((body, weight)) = batches.next_batch()? {
                let body = Bytes::from(body);
                if let Some(window) = &window {
                    let session_id = self
                        .guard
                        .session_id(MemberId::WorkerGroup(group))
                        .ok_or_else(|| {
                            CreditTransportError::Io(
                                "admitted credit grant without a session".into(),
                            )
                        })?;
                    let receipt = command_receipt(
                        session_id,
                        group,
                        &body,
                        self.guard.framing_overhead(),
                        weight,
                    )?;
                    // A reserve that would block means a receipt is missing:
                    // while THIS path — not the idle ticker — holds the
                    // submission custody, keep re-sending the oldest due batch
                    // under capped backoff until capacity frees or the window
                    // faults. One lost reanswer can never strand the window —
                    // including a reserved cancel behind a full ordinary class.
                    while let Some((old_receipt, old_body)) =
                        window.due_resend_before_wait(inventory, batch_charge(&receipt, weight))
                    {
                        let attempts = window.note_resend(old_receipt.first_sequence)?;
                        if attempts == 0 {
                            // Settled between the read and the note.
                            continue;
                        }
                        self.guard
                            .submit_controller(
                                MemberId::WorkerGroup(group),
                                MacPurpose::CreditCommand,
                                old_body,
                                |peer, bytes| {
                                    submit_raw(&self.velo, peer, HANDLER_CREDIT_COMMAND, bytes)
                                },
                            )
                            .await
                            .map_err(|error| CreditTransportError::Io(error.to_string()))??;
                        // Capped backoff from the batch's own resend count; an
                        // integrity fault cuts the wait short.
                        tokio::select! {
                            () = self.retry_timer.sleep(
                                RESEND_BACKOFF_BASE
                                    .saturating_mul(attempts)
                                    .min(RESEND_BACKOFF_CAP),
                            ) => {}
                            () = window.wait_for_abort() => {}
                        }
                    }
                    window
                        .clone()
                        .reserve(inventory, batch_charge(&receipt, weight))
                        .await?
                        .submit(receipt, body.clone())?;
                }
                let sent = if window.is_some() {
                    self.guard
                        .submit_controller_incarnation(
                            MemberId::WorkerGroup(group),
                            &peer,
                            MacPurpose::CreditCommand,
                            body,
                            |peer, bytes| {
                                submit_raw(&self.velo, peer, HANDLER_CREDIT_COMMAND, bytes)
                            },
                        )
                        .await
                } else {
                    // No granted gate or resume base exists on this path. Keep
                    // the original current-route replacement semantics.
                    self.guard
                        .submit_controller(
                            MemberId::WorkerGroup(group),
                            MacPurpose::CreditCommand,
                            body,
                            |peer, bytes| {
                                submit_raw(&self.velo, peer, HANDLER_CREDIT_COMMAND, bytes)
                            },
                        )
                        .await
                };
                sent.map_err(|error| CreditTransportError::Io(error.to_string()))??;
            }
            // End the cursor's borrow before the allocator is touched again.
            drop(batches);
            submission.submitted();
            start += count;
        }
        Ok(())
    }
}

mod heartbeat;

use heartbeat::LatestHeartbeats;

/// Per-instance pause after authentication/decoding, before the first frame is
/// forwarded. The latch lets ordering tests submit later AMs while it is held.
#[cfg(feature = "test-util")]
#[derive(Debug, Default)]
struct CreditEventHold {
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

/// The controller's inbound half: lossless events plus one latest heartbeat per member.
pub struct VeloCreditEventSource {
    receiver: mpsc::Receiver<Inbound<WorkerGroupCreditFrame>>,
    heartbeats: Arc<LatestHeartbeats>,
    heartbeat_turn: bool,
    /// Test-only receipt-loss injection for this controller's event-receipt
    /// emissions; per-instance so parallel tests never interfere.
    #[cfg(feature = "test-util")]
    drop_receipt_hook: DropReceiptHook,
    #[cfg(feature = "test-util")]
    event_hold_hook: Arc<OnceLock<Arc<CreditEventHold>>>,
}

impl VeloCreditEventSource {
    fn new(receiver: mpsc::Receiver<Inbound<WorkerGroupCreditFrame>>, groups: usize) -> Self {
        Self {
            receiver,
            heartbeats: Arc::new(LatestHeartbeats::new(groups)),
            heartbeat_turn: false,
            #[cfg(feature = "test-util")]
            drop_receipt_hook: DropReceiptHook::default(),
            #[cfg(feature = "test-util")]
            event_hold_hook: Arc::new(OnceLock::new()),
        }
    }

    fn latest_if_live(&self) -> Option<WorkerGroupCreditFrame> {
        if self.receiver.is_closed() {
            self.heartbeats.close();
            None
        } else {
            self.heartbeats.take()
        }
    }
}

#[async_trait::async_trait(?Send)]
impl CreditEventSource for VeloCreditEventSource {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        // Capture both frontiers once. Repeated try_recv/take until empty can
        // chase concurrent ingress forever and prevent the issuer's next fence.
        let queued = self.receiver.len();
        let latest = if self.receiver.is_closed() {
            self.heartbeats.close();
            Vec::new()
        } else {
            self.heartbeats.take_snapshot()
        };
        let mut frames = Vec::new();
        for _ in 0..queued {
            let Ok(item) = self.receiver.try_recv() else {
                break;
            };
            frames.push(item.map(QueuedFrame::take).map_err(Into::into));
        }
        frames.extend(latest.into_iter().map(Ok));
        frames
    }

    /// Alternate a ready liveness update with lossless work: neither a heartbeat
    /// flood nor permanently ready data can starve the other. Closed peers cannot
    /// be kept alive by stale latest-value slots; queued lossless events still drain.
    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        loop {
            if self.heartbeat_turn
                && let Some(frame) = self.latest_if_live()
            {
                self.heartbeat_turn = false;
                return Ok(Some(frame));
            }
            match self.receiver.try_recv() {
                Ok(item) => {
                    self.heartbeat_turn = true;
                    return item.map(|frame| Some(frame.take())).map_err(Into::into);
                }
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.heartbeats.close();
                    return Ok(None);
                }
                Err(mpsc::error::TryRecvError::Empty) => {}
            }
            if let Some(frame) = self.latest_if_live() {
                self.heartbeat_turn = false;
                return Ok(Some(frame));
            }
            tokio::select! {
                item = self.receiver.recv() => {
                    self.heartbeat_turn = true;
                    if item.is_none() { self.heartbeats.close(); }
                    return item.map(|frame| frame.map(QueuedFrame::take)).transpose().map_err(Into::into);
                }
                () = self.heartbeats.changed() => {}
            }
        }
    }
}

/// Register the controller-side [`HANDLER_CREDIT_EVENT`] handler and return the
/// source its frames arrive on.
///
/// Called while the controller transport binds, so the route is live for the
/// whole run: a worker group's `Connected` event cannot be lost to a handler
/// that was not published yet.
///
/// Fixed heartbeat storage is sized from the planned roster before any joins.
pub(crate) fn register_controller_credit_event_handler(
    velo: &Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
) -> Result<VeloCreditEventSource, WorkerGroupTransportError> {
    register_controller_credit_event_handler_with_dispatch(
        velo,
        guard,
        #[cfg(feature = "test-util")]
        false,
    )
}

fn register_controller_credit_event_handler_with_dispatch(
    velo: &Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    #[cfg(feature = "test-util")] is_spawn_control: bool,
) -> Result<VeloCreditEventSource, WorkerGroupTransportError> {
    let (sender, receiver) = mpsc::channel(CREDIT_LANE_CAPACITY);
    let source = VeloCreditEventSource::new(receiver, guard.planned_member_count());
    let heartbeats = Arc::clone(&source.heartbeats);
    // The 'static handler closure moves an owned Velo, never the borrowed one.
    let handler_velo = Arc::clone(velo);
    let cells: Arc<Vec<Mutex<Option<Arc<IngressPipeline>>>>> = Arc::new(
        (0..guard.planned_member_count())
            .map(|_| Mutex::new(None))
            .collect(),
    );
    #[cfg(feature = "test-util")]
    let drop_hook = Arc::clone(&source.drop_receipt_hook);
    #[cfg(feature = "test-util")]
    let event_hold_hook = Arc::clone(&source.event_hold_hook);
    let handler = Handler::am_handler_async(HANDLER_CREDIT_EVENT, move |ctx: Context| {
        let sender = sender.clone();
        let guard = Arc::clone(&guard);
        let heartbeats = Arc::clone(&heartbeats);
        let velo = Arc::clone(&handler_velo);
        let cells = Arc::clone(&cells);
        #[cfg(feature = "test-util")]
        let drop_hook = Arc::clone(&drop_hook);
        #[cfg(feature = "test-util")]
        let event_hold_hook = Arc::clone(&event_hold_hook);
        async move {
            // The ordered per-sender lane runs this body on the member's single
            // task: authenticate, decode, classify, gate, forward, settle, emit.
            let sealed_len = ctx.payload.len();
            let Ok(opened) = guard.open_worker(MacPurpose::CreditEvent, &ctx) else {
                return Ok(());
            };
            let MemberId::WorkerGroup(group) = opened.member;
            let Some(pipeline) = pipeline_for(
                &cells[group as usize],
                opened.peer.instance_id(),
                group,
                FlowDirection::Events,
                &guard,
                &velo,
                #[cfg(feature = "test-util")]
                &drop_hook,
            ) else {
                return Ok(());
            };
            let frames = match eager::decode_worker_group_batch(&opened.payload) {
                Ok(frames) => frames,
                Err(error) => {
                    // Per-frame protocol faults reach the consumer, exactly as
                    // before.
                    forward(&sender, Err(error), "credit_event", None).await;
                    return Ok(());
                }
            };
            if frames.iter().any(|frame| frame.worker_group_id != group) {
                tracing::debug!(
                    component = "distributed_credit",
                    "refusing a credit batch framed for another group"
                );
                return Ok(());
            }
            #[cfg(feature = "test-util")]
            if frames.first().is_some_and(|frame| frame.sequence == 0)
                && let Some(hold) = event_hold_hook.get()
            {
                hold.entered.notify_one();
                hold.release.notified().await;
            }
            // Identify the batch from its actual decoded items before anything
            // is filtered: the receipt binds the WHOLE batch, matching the
            // sender's charge — including bounded latest-value transfers.
            let Some((first_sequence, items, body_digest)) = frames.first().map(|first| {
                (
                    first.sequence,
                    frames.len() as u32,
                    *blake3::hash(&opened.payload).as_bytes(),
                )
            }) else {
                return Ok(());
            };
            let Some(gate) = pipeline.gate.clone() else {
                // Ungranted: ordered by the per-sender lane; no gate, no
                // receipt — exactly the pre-grant behavior.
                for frame in frames {
                    if matches!(frame.event, WorkerGroupCreditEvent::Heartbeat(_)) {
                        heartbeats.store(frame);
                    } else {
                        forward(&sender, Ok(frame), "credit_event", None).await;
                    }
                }
                return Ok(());
            };
            let inventory = match event_batch_inventory(&frames) {
                Ok(inventory) => inventory,
                Err(error) => {
                    gate.abort(format!("{error}"));
                    forward(&sender, Err(error), "credit_event", None).await;
                    return Ok(());
                }
            };
            let receipt = CreditBatchReceipt {
                session_id: opened.session_id,
                worker_group_id: group,
                direction: FlowDirection::Events,
                first_sequence,
                last_sequence: first_sequence + u64::from(items) - 1,
                items,
                sealed_bytes: sealed_len as u64,
                body_digest,
                status: ReceiptStatus::Dequeued,
            };
            match gate.evaluate(&receipt, inventory, items) {
                GateVerdict::Admit => {
                    let (dequeue, completed) = BatchDequeue::new(receipt)?;
                    for frame in frames {
                        let ticket = dequeue.ticket()?;
                        // A replaceable heartbeat transfers into its fixed
                        // latest slot; lossless frames retain queue custody.
                        if matches!(frame.event, WorkerGroupCreditEvent::Heartbeat(_)) {
                            if heartbeats.store(frame) {
                                ticket.transferred();
                            }
                        } else {
                            forward(&sender, Ok(frame), "credit_event", Some(ticket)).await;
                        }
                    }
                    drop(dequeue);
                    let receipt = completed.await.unwrap_or(CreditBatchReceipt {
                        status: ReceiptStatus::Aborted,
                        ..receipt
                    });
                    // Settle before emit: the sender's next batch must never
                    // meet a charge its receipt already cleared.
                    gate.settle(&receipt, inventory);
                    if let Err(error) = emit_receipt(
                        &velo,
                        &guard,
                        receipt,
                        #[cfg(feature = "test-util")]
                        &drop_hook,
                    )
                    .await
                    {
                        // The gate already settled the batch, so a transiently
                        // failed emission is repaired when the sender's resend
                        // re-asks — never a false abort, never a local-only hang.
                        tracing::debug!(
                            component = "distributed_credit",
                            %error,
                            "credit receipt emission failed; the sender's resend re-asks"
                        );
                    }
                }
                GateVerdict::Duplicate(Some(receipt)) => {
                    // Droppable under pressure: the sender's resend re-asks.
                    let _ = pipeline.reanswer.try_send(receipt);
                }
                GateVerdict::Duplicate(None) => {}
                GateVerdict::Terminal(reason) => {
                    // Propagate the terminal to the sender, preserving each
                    // admitted batch's authenticated identity: every
                    // admitted-but-unsettled batch gets its Aborted receipt
                    // emission-retried, NEVER parked on the droppable
                    // re-answer queue — a dropped one would leave the peer's
                    // conserved window retrying forever.
                    for aborted in gate.abort_pending() {
                        if let Err(error) = emit_receipt(
                            &velo,
                            &guard,
                            aborted,
                            #[cfg(feature = "test-util")]
                            &drop_hook,
                        )
                        .await
                        {
                            // The direction is already terminal; a failed abort
                            // receipt must never replenish the sender's charge.
                            tracing::debug!(
                                component = "distributed_credit",
                                %error,
                                "credit abort receipt emission failed on a terminal direction"
                            );
                        }
                    }
                    forward(
                        &sender,
                        Err(CreditProtocolError::Decode(reason)),
                        "credit_event",
                        None,
                    )
                    .await;
                }
            }
            Ok(())
        }
    })
    .ordered();
    // Only the oracle control overrides dispatch; production and every normal
    // fixture keep this exact handler's per-sender ordered builder.
    #[cfg(feature = "test-util")]
    let handler = if is_spawn_control {
        handler.spawn()
    } else {
        handler
    };
    velo.register_handler(handler.build()).map_err(io)?;
    Ok(source)
}

/// One worker group's end of the credit lane over Velo.
///
/// Symmetric to the controller's two halves: inbound commands arrive on the
/// registered [`HANDLER_CREDIT_COMMAND`] handler, outbound events are sealed
/// and `am_send`ed to the controller's [`HANDLER_CREDIT_EVENT`].
pub struct VeloWorkerGroupCreditClient {
    events: VeloWorkerGroupEventSink,
    commands: mpsc::Receiver<Inbound<ControllerCreditFrame>>,
    /// Test-only receipt-loss injection for this worker's command-receipt
    /// emissions; per-instance so parallel tests never interfere.
    #[cfg(feature = "test-util")]
    drop_receipt_hook: DropReceiptHook,
}

impl VeloWorkerGroupCreditClient {
    /// Register the inbound command handler and return this group's lane.
    ///
    /// The guard belongs to this worker's process-lifetime admitted session.
    // Called by `VeloWorkerGroupClient::bind_credit_lane`.
    pub(crate) fn bind(
        velo: Arc<Velo>,
        guard: Arc<AdmittedSessionGuard>,
    ) -> Result<Self, WorkerGroupTransportError> {
        let group = guard
            .worker_group_id()
            .ok_or_else(|| io("controller guard used for worker credit lane"))?;
        let (sender, commands) = mpsc::channel(CREDIT_LANE_CAPACITY);
        let handler_guard = Arc::clone(&guard);
        let handler_velo = Arc::clone(&velo);
        let pipeline_cell: Arc<Mutex<Option<Arc<IngressPipeline>>>> = Arc::new(Mutex::new(None));
        let cell = Arc::clone(&pipeline_cell);
        #[cfg(feature = "test-util")]
        let drop_hook = DropReceiptHook::default();
        #[cfg(feature = "test-util")]
        let handler_drop_hook = Arc::clone(&drop_hook);
        velo.register_handler(
            Handler::am_handler_async(HANDLER_CREDIT_COMMAND, move |ctx: Context| {
                let sender = sender.clone();
                let guard = Arc::clone(&handler_guard);
                let velo = Arc::clone(&handler_velo);
                let cell = Arc::clone(&cell);
                #[cfg(feature = "test-util")]
                let drop_hook = Arc::clone(&handler_drop_hook);
                async move {
                // The ordered per-sender lane runs this body on the member's
                // single task: authenticate, decode, classify, gate, forward,
                // settle, emit.
                let sealed_len = ctx.payload.len();
                let Ok(opened) = guard.open_controller(MacPurpose::CreditCommand, &ctx) else {
                    return Ok(());
                };
                if opened.member != MemberId::WorkerGroup(group) {
                    return Ok(());
                }
                let Some(pipeline) =
                    pipeline_for(&cell, opened.peer.instance_id(), group, FlowDirection::Commands, &guard, &velo, #[cfg(feature = "test-util")] &drop_hook)
                else {
                    return Ok(());
                };
                let frames = match eager::decode_controller_batch(&opened.payload) {
                    Ok(frames) => frames,
                    Err(error) => {
                        forward(&sender, Err(error), "credit_command", None).await;
                        return Ok(());
                    }
                };
                if frames.iter().any(|frame| frame.worker_group_id != group) {
                    tracing::debug!(
                        component = "distributed_credit",
                        "refusing a credit batch addressed to another group"
                    );
                    return Ok(());
                }
                // Identify the batch from its actual decoded items: the receipt
                // binds the whole batch, matching the sender's charge.
                let Some((first_sequence, items, body_digest)) = frames.first().map(|first| {
                    (
                        first.sequence,
                        frames.len() as u32,
                        *blake3::hash(&opened.payload).as_bytes(),
                    )
                }) else {
                    return Ok(());
                };
                let Some(gate) = pipeline.gate.clone() else {
                    // Ungranted: ordered by the per-sender lane; no gate, no
                    // receipt — exactly the pre-grant behavior.
                    for frame in frames {
                        forward(&sender, Ok(frame), "credit_command", None).await;
                    }
                    return Ok(());
                };
                let inventory = match command_batch_inventory(&frames) {
                    Ok(inventory) => inventory,
                    Err(error) => {
                        gate.abort(format!("{error}"));
                        forward(&sender, Err(error), "credit_command", None).await;
                        return Ok(());
                    }
                };
                let receipt = CreditBatchReceipt {
                    session_id: opened.session_id,
                    worker_group_id: group,
                    direction: FlowDirection::Commands,
                    first_sequence,
                    last_sequence: first_sequence + u64::from(items) - 1,
                    items,
                    sealed_bytes: sealed_len as u64,
                    body_digest,
                    status: ReceiptStatus::Dequeued,
                };
                match gate.evaluate(&receipt, inventory, command_batch_weight(&frames)) {
                    GateVerdict::Admit => {
                        let (dequeue, completed) = BatchDequeue::new(receipt)?;
                        for frame in frames {
                            let ticket = dequeue.ticket()?;
                            forward(&sender, Ok(frame), "credit_command", Some(ticket)).await;
                        }
                        drop(dequeue);
                        let receipt = completed.await.unwrap_or(CreditBatchReceipt {
                            status: ReceiptStatus::Aborted,
                            ..receipt
                        });
                        // Settle before emit: the sender's next batch must never
                        // meet a charge its receipt already cleared.
                        gate.settle(&receipt, inventory);
                        if let Err(error) = emit_receipt(
                            &velo,
                            &guard,
                            receipt,
                            #[cfg(feature = "test-util")]
                            &drop_hook,
                        )
                        .await
                        {
                            // The gate already settled the batch, so a
                            // transiently failed emission is repaired when the
                            // sender's resend re-asks — never a false abort,
                            // never a local-only hang.
                            tracing::debug!(
                                component = "distributed_credit",
                                %error,
                                "credit receipt emission failed; the sender's resend re-asks"
                            );
                        }
                    }
                    GateVerdict::Duplicate(Some(receipt)) => {
                        // Droppable under pressure: the sender's resend re-asks.
                        let _ = pipeline.reanswer.try_send(receipt);
                    }
                    GateVerdict::Duplicate(None) => {}
                    GateVerdict::Terminal(reason) => {
                        // Propagate the terminal to the sender, preserving each
                        // admitted batch's authenticated identity: every
                        // admitted-but-unsettled batch gets its Aborted
                        // receipt emission-retried, NEVER parked on the
                        // droppable re-answer queue — a dropped one would
                        // leave the peer's conserved window retrying forever.
                        for aborted in gate.abort_pending() {
                            if let Err(error) = emit_receipt(
                                &velo,
                                &guard,
                                aborted,
                                #[cfg(feature = "test-util")]
                                &drop_hook,
                            )
                            .await
                            {
                                // The direction is already terminal; a failed
                                // abort receipt never replenishes sender charge.
                                tracing::debug!(
                                    component = "distributed_credit",
                                    %error,
                                    "credit abort receipt emission failed on a terminal direction"
                                );
                            }
                        }
                        forward(&sender, Err(CreditProtocolError::Decode(reason)), "credit_command", None)
                        .await;
                    }
                }
                Ok(())
                }
            })
            .ordered()
            .build(),
        )
        .map_err(io)?;
        let events: Arc<OnceLock<Arc<FlowWindow>>> = Arc::new(OnceLock::new());
        let receipt_guard = Arc::clone(&guard);
        let receipt_window = Arc::clone(&events);
        velo.register_handler(
            Handler::am_handler(HANDLER_CREDIT_EVENT_RECEIPT, move |ctx: Context| {
                let guard = Arc::clone(&receipt_guard);
                let window = Arc::clone(&receipt_window);
                // Inline and synchronous: open, decode, settle — nothing awaits.
                let Ok(opened) = guard.open_controller(MacPurpose::CreditEventReceipt, &ctx) else {
                    return Ok(());
                };
                let Ok(receipt) = CreditBatchReceipt::decode(&opened.payload) else {
                    tracing::debug!(
                        component = "distributed_credit",
                        "dropping an undecodable credit event receipt"
                    );
                    return Ok(());
                };
                if let Some(window) = window.get()
                    && let Err(error) = window.settle_authenticated(receipt)
                {
                    tracing::debug!(
                        component = "distributed_credit",
                        %error,
                        "refusing a credit event receipt"
                    );
                }
                Ok(())
            })
            .inline()
            .build(),
        )
        .map_err(io)?;
        Ok(Self {
            events: VeloWorkerGroupEventSink {
                velo,
                guard,
                group,
                submission: SubmissionSlot::new(CreditSubmission::default()),
                window: events,
                retry_timer: Arc::new(TokioRetryTimer),
            },
            commands,
            #[cfg(feature = "test-util")]
            drop_receipt_hook: drop_hook,
        })
    }
}

impl VeloWorkerGroupCreditClient {
    /// Split this lane into its two independently-borrowable halves.
    ///
    /// An executing worker group parks its receive loop on the inbound half for
    /// the whole time a completed request's terminal callback reports through
    /// the outbound one, so the two cannot share a `&mut self`. The controller's
    /// own lane is handed out pre-split for the same reason.
    #[must_use]
    pub(crate) fn split(self) -> (VeloWorkerGroupCommandStream, Box<VeloWorkerGroupEventSink>) {
        (
            VeloWorkerGroupCommandStream {
                commands: self.commands,
            },
            Box::new(self.events),
        )
    }
}

/// The inbound half of a split [`VeloWorkerGroupCreditClient`].
pub struct VeloWorkerGroupCommandStream {
    commands: mpsc::Receiver<Inbound<ControllerCreditFrame>>,
}

#[async_trait::async_trait(?Send)]
impl crate::distributed::credit::transport::WorkerGroupCommandStream
    for VeloWorkerGroupCommandStream
{
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
        match self.commands.recv().await {
            Some(Ok(frame)) => Ok(Some(frame.take())),
            Some(Err(error)) => Err(error.into()),
            None => Ok(None),
        }
    }
}

/// The outbound half of a split [`VeloWorkerGroupCreditClient`].
pub struct VeloWorkerGroupEventSink {
    velo: Arc<Velo>,
    guard: Arc<AdmittedSessionGuard>,
    group: u32,
    /// Run-lifetime sequence authority in its custody slot, shared with the
    /// window's resend ticker so a resend never interleaves an in-progress
    /// production send.
    submission: Arc<SubmissionSlot<CreditSubmission>>,
    /// This group's conserved Events-direction send window, built from the
    /// admitted grant on the first granted send and settled by the
    /// controller's authenticated dequeue receipts.
    window: Arc<OnceLock<Arc<FlowWindow>>>,
    /// The resend ticker's injected clock seam: production sleeps on the real
    /// tokio timer; tests drive a deterministic one.
    retry_timer: Arc<dyn RetryTimer>,
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupEventSink for VeloWorkerGroupEventSink {
    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError> {
        self.send_batch(std::slice::from_ref(event)).await
    }

    async fn send_batch(
        &mut self,
        events: &[WorkerGroupCreditEvent],
    ) -> Result<(), CreditTransportError> {
        let member = MemberId::WorkerGroup(self.group);
        let peer = self.guard.peer(member).ok_or_else(|| {
            CreditTransportError::Io("worker has no committed controller route".into())
        })?;
        // Everything fallible that does not mutate the submission runs first:
        // the grant-tightened budget and the conserved send window's one-time
        // construction. Sequences commit only after both succeeded.
        let grant = self.guard.admitted_flow(member);
        let budget = admitted_budget(
            &self.velo,
            &self.guard,
            &peer,
            HANDLER_CREDIT_EVENT,
            grant.as_ref().map(|flow| &flow.events),
        )?;
        let window = send_window(
            &self.guard,
            &self.window,
            FlowRoute {
                group: self.group,
                direction: FlowDirection::Events,
            },
            &self.velo,
            &self.submission,
            &self.retry_timer,
        )?;
        let max_batch_items = grant.as_ref().map(|flow| flow.events.max_batch_items);
        let mut start = 0;
        while start < events.len() {
            let inventory = event_inventory(&events[start]);
            // Coalesce consecutive events of one inventory class, so a batch
            // never mixes ordinary and reserved charges.
            let count = events[start..]
                .iter()
                .take_while(|event| event_inventory(event) == inventory)
                .count();
            let mut custody = self.submission.clone().acquire().await?;
            let submission = custody.get_mut()?;
            let mut batches = submission.event_batches(
                self.group,
                &events[start..start + count],
                budget,
                max_batch_items,
            )?;
            while let Some((body, weight)) = batches.next_batch()? {
                let body = Bytes::from(body);
                if let Some(window) = &window {
                    // Charge and bind the exact sealed batch before the first
                    // ambiguous network effect; only the controller's
                    // authenticated ingress-dequeue receipt can replenish it.
                    // The window retains the exact bytes within the charged
                    // accounting for resends.
                    let session_id = self.guard.session_id(member).ok_or_else(|| {
                        CreditTransportError::Io("admitted credit grant without a session".into())
                    })?;
                    let receipt = event_receipt(
                        session_id,
                        self.group,
                        &body,
                        self.guard.framing_overhead(),
                    )?;
                    // A reserve that would block means a receipt is missing:
                    // while THIS path — not the idle ticker — holds the
                    // submission custody, keep re-sending the oldest due batch
                    // under capped backoff until capacity frees or the window
                    // faults. One lost reanswer can never strand the window.
                    while let Some((old_receipt, old_body)) =
                        window.due_resend_before_wait(inventory, batch_charge(&receipt, weight))
                    {
                        let attempts = window.note_resend(old_receipt.first_sequence)?;
                        if attempts == 0 {
                            // Settled between the read and the note.
                            continue;
                        }
                        self.guard
                            .submit_worker(MacPurpose::CreditEvent, old_body, |peer, bytes| {
                                submit_raw(&self.velo, peer, HANDLER_CREDIT_EVENT, bytes)
                            })
                            .await
                            .map_err(|error| CreditTransportError::Io(error.to_string()))??;
                        // Capped backoff from the batch's own resend count; an
                        // integrity fault cuts the wait short.
                        tokio::select! {
                            () = self.retry_timer.sleep(
                                RESEND_BACKOFF_BASE
                                    .saturating_mul(attempts)
                                    .min(RESEND_BACKOFF_CAP),
                            ) => {}
                            () = window.wait_for_abort() => {}
                        }
                    }
                    window
                        .clone()
                        .reserve(inventory, batch_charge(&receipt, weight))
                        .await?
                        .submit(receipt, body.clone())?;
                }
                self.guard
                    .submit_worker(MacPurpose::CreditEvent, body, |peer, bytes| {
                        submit_raw(&self.velo, peer, HANDLER_CREDIT_EVENT, bytes)
                    })
                    .await
                    .map_err(|error| CreditTransportError::Io(error.to_string()))??;
            }
            // End the cursor's borrow before the allocator is touched again.
            drop(batches);
            submission.submitted();
            drop(custody);
            start += count;
        }
        Ok(())
    }
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupCreditClient for VeloWorkerGroupCreditClient {
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
        match self.commands.recv().await {
            Some(Ok(frame)) => Ok(Some(frame.take())),
            Some(Err(error)) => Err(error.into()),
            None => Ok(None),
        }
    }

    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError> {
        WorkerGroupEventSink::send(&mut self.events, event).await
    }

    async fn send_batch(
        &mut self,
        events: &[WorkerGroupCreditEvent],
    ) -> Result<(), CreditTransportError> {
        WorkerGroupEventSink::send_batch(&mut self.events, events).await
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;

#[cfg(test)]
mod channel_tests {
    use super::*;
    use crate::distributed::credit::protocol::worker_group_worker_id;
    use aiperf_workloads::routing::events::{CreditReturnEvent, CreditReturnKind};
    use aiperf_workloads::routing::ids::Tick;

    fn heartbeat_frame(sequence: u64) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            0,
            sequence,
            WorkerGroupCreditEvent::Heartbeat(
                aiperf_workloads::routing::events::CreditHeartbeatEvent {
                    worker: worker_group_worker_id(0),
                    credit: aiperf_workloads::routing::ids::CreditId(sequence),
                    at: Tick(sequence),
                },
            ),
        )
    }

    fn returned_frame(credit: u64) -> WorkerGroupCreditFrame {
        WorkerGroupCreditFrame::new(
            0,
            credit,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(0),
                credit: aiperf_workloads::routing::ids::CreditId(credit),
                kind: CreditReturnKind::Normal,
                at: Tick(credit),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
        )
    }

    fn ingress_pipeline(incarnation: InstanceId) -> Arc<IngressPipeline> {
        let (reanswer, _inbox) = mpsc::channel(4);
        let gate = IngressGate::new(
            [1; 16],
            0,
            FlowDirection::Events,
            DirectionBudget {
                ordinary: aiperf_core::model::distributed::credit_flow::WindowBudget {
                    items: 4,
                    bytes: 100,
                    messages: 4,
                },
                reserved: aiperf_core::model::distributed::credit_flow::WindowBudget {
                    items: 4,
                    bytes: 100,
                    messages: 4,
                },
                max_message_bytes: 100,
                max_batch_items: 4,
            },
            0,
        )
        .unwrap();
        Arc::new(IngressPipeline {
            incarnation,
            gate: Some(Arc::new(gate)),
            reanswer,
        })
    }

    fn event_receipt(sequence: u64) -> CreditBatchReceipt {
        CreditBatchReceipt {
            session_id: [1; 16],
            worker_group_id: 0,
            direction: FlowDirection::Events,
            first_sequence: sequence,
            last_sequence: sequence,
            items: 1,
            sealed_bytes: 1,
            body_digest: [9; 32],
            status: ReceiptStatus::Dequeued,
        }
    }

    #[test]
    fn successor_handover_rekeys_ingress_and_admits_initial_event_zero() {
        let cell = Mutex::new(None);
        let predecessor = InstanceId::new_v4();
        let first =
            pipeline_for_incarnation(&cell, predecessor, || Some(ingress_pipeline(predecessor)))
                .unwrap();
        let gate = first.gate.as_ref().unwrap();
        for sequence in 0..2 {
            let receipt = event_receipt(sequence);
            assert!(matches!(
                gate.evaluate(&receipt, Inventory::Ordinary, receipt.items),
                GateVerdict::Admit
            ));
            gate.settle(&receipt, Inventory::Ordinary);
        }
        assert!(Arc::ptr_eq(
            &first,
            &pipeline_for_incarnation(&cell, predecessor, || {
                Some(ingress_pipeline(predecessor))
            })
            .unwrap()
        ));

        let successor = InstanceId::new_v4();
        let second =
            pipeline_for_incarnation(&cell, successor, || Some(ingress_pipeline(successor)))
                .unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        let initial = event_receipt(0);
        assert!(matches!(
            second
                .gate
                .as_ref()
                .unwrap()
                .evaluate(&initial, Inventory::Ordinary, initial.items),
            GateVerdict::Admit
        ));
    }

    #[test]
    fn snapshot_owns_all_queued_lossless_items_errors_and_one_latest_slot() {
        let (sender, receiver) = mpsc::channel(256);
        let mut source = VeloCreditEventSource::new(receiver, 1);
        for credit in 0..130 {
            assert!(
                sender
                    .try_send(Ok(QueuedFrame {
                        frame: returned_frame(credit),
                        ticket: None,
                    }))
                    .is_ok()
            );
        }
        assert!(
            sender
                .try_send(Err(CreditProtocolError::Decode("bad frame".into())))
                .is_ok()
        );
        assert!(
            sender
                .try_send(Ok(QueuedFrame {
                    frame: WorkerGroupCreditFrame::new(
                        0,
                        131,
                        WorkerGroupCreditEvent::Connected {
                            worker: worker_group_worker_id(0),
                            worker_slots: 1,
                            at: Tick(131),
                        },
                    ),
                    ticket: None,
                }))
                .is_ok()
        );
        source.heartbeats.store(heartbeat_frame(10_000));
        let snapshot = source.take_ready_snapshot();
        // Replenishment cannot extend the already-owned frontier.
        assert!(
            sender
                .try_send(Ok(QueuedFrame {
                    frame: returned_frame(999),
                    ticket: None,
                }))
                .is_ok()
        );
        source.heartbeats.store(heartbeat_frame(20_000));
        assert_eq!(snapshot.len(), 133);
        for (credit, frame) in snapshot[..130].iter().enumerate() {
            assert_eq!(frame.as_ref().unwrap().sequence, credit as u64);
        }
        assert!(matches!(
            &snapshot[130],
            Err(CreditTransportError::Protocol(_))
        ));
        assert!(matches!(
            &snapshot[131].as_ref().unwrap().event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        assert_eq!(snapshot[132].as_ref().unwrap().sequence, 10_000);
        let next = source.take_ready_snapshot();
        assert_eq!(next.len(), 2);
        assert_eq!(next[0].as_ref().unwrap().sequence, 999);
        assert_eq!(next[1].as_ref().unwrap().sequence, 20_000);
        assert!(source.take_ready_snapshot().is_empty());
    }

    #[tokio::test]
    async fn latest_heartbeat_and_lossless_data_both_progress_when_permanently_ready() {
        let (sender, receiver) = mpsc::channel(2);
        let mut source = VeloCreditEventSource::new(receiver, 1);
        for credit in 0..2 {
            assert!(
                sender
                    .try_send(Ok(QueuedFrame {
                        frame: returned_frame(credit),
                        ticket: None
                    }))
                    .is_ok()
            );
        }
        let mut next_queued = 2;
        let mut returned = 0;
        let mut heartbeats = 0;
        for turn in 0..1000 {
            source.heartbeats.store(heartbeat_frame(10_000 + turn));
            assert_eq!(sender.capacity(), 0, "lossless data is permanently ready");
            let frame = source.recv().await.unwrap().unwrap();
            match frame.event {
                WorkerGroupCreditEvent::Heartbeat(_) => {
                    assert_eq!(frame.sequence, 10_000 + turn);
                    heartbeats += 1;
                }
                WorkerGroupCreditEvent::Return(event) => {
                    assert_eq!(event.credit.0, returned, "no lossless item lost or stolen");
                    returned += 1;
                    assert!(
                        sender
                            .try_send(Ok(QueuedFrame {
                                frame: returned_frame(next_queued),
                                ticket: None
                            }))
                            .is_ok()
                    );
                    next_queued += 1;
                }
                _ => panic!("unexpected event"),
            }
            assert!((returned as i64 - heartbeats as i64).abs() <= 1);
        }
        assert_eq!((returned, heartbeats), (500, 500));
    }

    #[tokio::test]
    async fn latest_slots_do_not_resurrect_liveness_after_lossless_channel_closes() {
        let (sender, receiver) = mpsc::channel(2);
        let mut source = VeloCreditEventSource::new(receiver, 1);
        assert!(
            sender
                .try_send(Ok(QueuedFrame {
                    frame: returned_frame(7),
                    ticket: None
                }))
                .is_ok()
        );
        source.heartbeats.store(heartbeat_frame(10));
        drop(sender);
        assert!(matches!(
            source.recv().await.unwrap().unwrap().event,
            WorkerGroupCreditEvent::Return(_)
        ));
        assert!(source.recv().await.unwrap().is_none());
        source.heartbeats.store(heartbeat_frame(11));
        assert!(source.recv().await.unwrap().is_none());
        assert!(source.heartbeats.take().is_none());
    }
}
