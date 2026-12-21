// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The credit lane's transport seam and the controller-side driver that owns
//! it.
//!
//! [`super::protocol`] defines the messages and [`super::router`]
//! decides placement; this module is the narrow boundary between them and
//! whatever carries the bytes. Two traits describe the seam:
//!
//! - [`CreditCommandSink`] — the controller's outbound half: hand one addressed
//!   semantic command to the transport for one worker group.
//! - [`CreditEventSource`] — the controller's inbound half: a merged stream of
//!   every worker group's credit events.
//!
//! They mirror [`WorkerGroupClient`](super::transport::WorkerGroupClient) and
//! [`ControllerTransport`](super::transport::ControllerTransport), the existing
//! coarse control-plane seam, deliberately: [`super::velo`]'s Velo
//! implementation of these traits is a direct analogue of
//! [`velo_transport`](super::transport::velo_transport)'s, and is what carries
//! them across processes in a live run.
//!
//! [`LoopbackCreditTransport`] is a complete, in-process implementation that
//! encodes and decodes through the real wire codec rather than passing typed
//! values, so a caller driving the seam exercises the same
//! serialization/validation path a network transport would. It is what makes
//! the controller driver testable end-to-end across the boundary today.
//!
//! [`ControllerCreditDispatcher`] is the driver: it owns the run's one
//! [`ControllerCreditRouter`] plus the outbound sink, routes each credit the
//! caller decides to issue, ships the resulting command, and applies every
//! inbound event back into the router. Deferred `no_request` returns are queued
//! rather than delivered inline, preserving the contract routing imposes on
//! every caller.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::model::distributed::credit_flow::OperationBudget;
use aiperf_workloads::routing::ids::CreditId;
use aiperf_workloads::routing::transitions::{DeferredCreditReturn, WorkerLossReport};

use super::protocol::{
    ControllerCreditCommand, ControllerCreditFrame, CreditProtocolError, RoutedCreditCommand,
    ShutdownReason, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
    eager::{self, EagerBudget},
};
use super::router::{
    ControllerCreditRouter, CreditEventOutcome, CreditPlacement, CreditRouterError, IssueCredit,
};

pub(crate) mod flow;
pub(crate) mod offered;
mod operations;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;

/// Error moving a credit frame across the seam.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CreditTransportError {
    /// A frame could not be encoded, decoded, or validated.
    #[error(transparent)]
    Protocol(#[from] CreditProtocolError),
    /// The underlying transport failed or was closed.
    #[error("credit transport io error: {0}")]
    Io(String),
    /// The router refused the operation the frame represents.
    #[error(transparent)]
    Router(#[from] CreditRouterError),
}

/// One caller-owned submission cursor, borrowing neither dispatcher nor sink.
/// Poll it alongside inbound events; never spawn it as an acknowledgement pump.
pub type CreditFuture<T> = Pin<Box<dyn Future<Output = Result<T, CreditTransportError>>>>;

/// One caller-owned outbound message submission.
pub type CreditSend = CreditFuture<()>;

/// The controller's outbound half of the credit lane.
#[async_trait::async_trait(?Send)]
pub trait CreditCommandSink {
    /// Actual immutable operation inventory bound by this peer's admitted sink.
    /// `None` establishes no fixed bound; it must not be replaced by a local
    /// default or inferred from authored HTTP concurrency/retention.
    fn operation_budget(&self, _worker_group_id: u32) -> Option<OperationBudget> {
        None
    }

    /// Abandon queued/in-progress submissions only after the controller has
    /// permanently fenced this peer's run identity. This is not a receipt:
    /// implementations must retain unacknowledged flow/operation charges and
    /// must not suppress failures already recorded before retirement.
    fn retire_worker_group(&mut self, _worker_group_id: u32) -> Result<(), CreditTransportError> {
        Ok(())
    }

    /// Split and deliver one addressed semantic command. The transport allocates
    /// wire sequences only after splitting, and serializes allocation through
    /// submission. An ambiguous failed/cancelled submission cannot reuse them.
    ///
    /// Resolves once owned transport submission accepts the command, never once
    /// the worker group has processed it. The offered-load adapter accepts into
    /// its explicit unbounded FIFO and reports later admission failures through
    /// its paired event source; control frames also await the FIFO's drain.
    /// A raw sink is **not** unconditionally
    /// non-blocking: an implementation over a bounded local lane (as
    /// [`LoopbackCreditTransport`] is) applies real backpressure once that
    /// lane fills, stalling the controller's issue loop until it drains — an
    /// issuer that must not block on one slow group has to bound its own
    /// outstanding work rather than assume this call always returns
    /// promptly. A transport carried over an RPC layer that dispatches each
    /// inbound message on its own task (as the real Velo implementation
    /// does; see its module documentation) can bound its own local channel
    /// the same way, but that bound stops at the local receiving side — it
    /// does not propagate back to throttle the remote sender, which keeps
    /// succeeding while the local backlog grows. Implementations MUST
    /// document which of the two they provide.
    async fn send(&mut self, command: &RoutedCreditCommand) -> Result<(), CreditTransportError> {
        self.send_cursor(command.clone()).await
    }

    /// Accept one command into an owned FIFO submission cursor. Construction
    /// must not send; the caller records accepted work before polling the cursor
    /// so an early Return/FirstToken cannot outrun its exact credit ledger.
    fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend;

    /// Submit only commands already available, preserving order without waiting
    /// for another arrival. Concrete transports coalesce consecutive same-peer work.
    async fn send_batch(
        &mut self,
        commands: &[RoutedCreditCommand],
    ) -> Result<(), CreditTransportError> {
        for command in commands {
            self.send(command).await?;
        }
        Ok(())
    }
}

/// The controller's inbound half of the credit lane: a merged stream of every
/// worker group's events.
#[async_trait::async_trait(?Send)]
pub trait CreditEventSource {
    /// Move one finite, source-owned ingress frontier without waiting or polling
    /// for later arrivals. Include every already-queued lossless frame (and each
    /// latest-value slot once), preserving lossless order, not an event quantum.
    /// New arrivals remain for the next snapshot or `recv`.
    ///
    /// Errors occupy their ordered position in the snapshot; taking a snapshot
    /// must not suppress per-frame faults or clear a terminal adapter failure.
    /// The issuer reconciles this frontier synchronously before a terminal fence.
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>>;

    /// Receive the next event from any worker group, or `None` once the stream
    /// closes.
    ///
    /// This is a *merged* stream, so an implementation must keep the two error
    /// classes distinguishable for the caller:
    ///
    /// - [`CreditTransportError::Protocol`] is **per frame**. The offending
    ///   bytes must already have been consumed, and a later `recv` must still
    ///   deliver subsequent frames from every group — one malformed or hostile
    ///   frame from one sender may not end the stream for all of them.
    /// - [`CreditTransportError::Io`] is **terminal for the stream**.
    ///
    /// [`ControllerCreditDispatcher::pump_until_closed`] relies on exactly this
    /// split to isolate faults to their sender.
    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError>;
}

/// The worker-group side of the credit lane.
#[async_trait::async_trait(?Send)]
pub trait WorkerGroupCreditClient {
    /// Receive the next controller command, or `None` once the lane closes.
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError>;

    /// Report one lifecycle or terminal event back to the controller.
    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError>;

    /// Submit already-queued events in order, without a batching delay.
    async fn send_batch(
        &mut self,
        events: &[WorkerGroupCreditEvent],
    ) -> Result<(), CreditTransportError> {
        for event in events {
            self.send(event).await?;
        }
        Ok(())
    }
}

/// The inbound half of a split worker-group credit lane.
///
/// [`WorkerGroupCreditClient`] owns both directions behind one `&mut self`,
/// which is right for a caller that strictly alternates. An *executing* worker
/// group does not: its receive loop is parked on [`Self::recv`] for the whole
/// time a completed request's terminal callback reports through
/// [`WorkerGroupEventSink::send`]. Splitting the lane is what makes those two
/// borrows independent — the same reason the controller's own lane is handed out
/// as two halves.
#[async_trait::async_trait(?Send)]
pub trait WorkerGroupCommandStream {
    /// Receive the next controller command, or `None` once the lane closes.
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError>;
}

/// The outbound half of a split worker-group credit lane.
#[async_trait::async_trait(?Send)]
pub trait WorkerGroupEventSink {
    /// Report one lifecycle or terminal event back to the controller.
    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError>;

    /// Submit already-queued events in order, without a batching delay.
    async fn send_batch(
        &mut self,
        events: &[WorkerGroupCreditEvent],
    ) -> Result<(), CreditTransportError> {
        for event in events {
            self.send(event).await?;
        }
        Ok(())
    }
}

/// Run-lifetime outbound sequence authority. The sender's exclusive borrow must
/// extend from split/prepare through actual submission. An ambiguous failed or
/// cancelled submission poisons the direction; retrying cannot reuse/reset ids.
#[derive(Default)]
pub(crate) struct CreditSubmission {
    next: u64,
    unresolved: bool,
    /// High-water visible to successor admission after it fences the old route.
    published_next: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl CreditSubmission {
    pub(crate) fn with_published_next(
        published_next: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) -> Self {
        Self {
            published_next,
            ..Self::default()
        }
    }

    fn check(&self) -> Result<(), CreditTransportError> {
        if self.unresolved {
            return Err(CreditTransportError::Io(
                "previous credit submission is unresolved; sequence reuse is refused".into(),
            ));
        }
        Ok(())
    }

    fn next_frame(&self, count: usize) -> Result<u64, CreditTransportError> {
        self.next
            .checked_add(
                u64::try_from(count).map_err(|_| {
                    CreditTransportError::Io("credit sequence count overflow".into())
                })?,
            )
            .ok_or_else(|| CreditTransportError::Io("credit sequence exhausted".into()))
    }

    /// Begin one-batch-at-a-time production over `commands`. Every piece is
    /// validated and counted first — without retaining any of them — and the
    /// whole sequence range is proven to fit, so no pull on the returned cursor
    /// can fail after an earlier batch was handed out. `max_batch_items` is the
    /// member's granted per-message item cap in LOGICAL authority items (a
    /// Grant's weight is its record count); `None` asserts no grant and applies
    /// the byte budget alone.
    pub(crate) fn command_batches<'a>(
        &'a mut self,
        group: u32,
        commands: &'a [ControllerCreditCommand],
        budget: EagerBudget,
        max_batch_items: Option<u32>,
    ) -> Result<CommandBatches<'a>, CreditTransportError> {
        self.check()?;
        // The precheck walks the same lazy split the cursor will produce, but
        // borrows each whole piece instead of owning it: it only needs the
        // piece's weight. A whole piece that is not a cancellation is therefore
        // not copied. Every non-empty `Cancel`, under budget or over, is chunked
        // and owned by both the precheck and the cursor.
        let pieces = eager::split_commands(commands, budget)
            .map(|piece| {
                piece.and_then(|piece| {
                    // A single piece heavier than the granted cap can never
                    // pack: refuse before any sequence commits.
                    if let Some(cap) = max_batch_items
                        && piece.authority_items() > cap as usize
                    {
                        return Err(CreditProtocolError::Encode(
                            "a single credit item exceeds the granted batch item cap".into(),
                        ));
                    }
                    Ok(piece)
                })
            })
            .try_fold(0usize, |count, piece| piece.map(|_| count + 1))?;
        self.next_frame(pieces)?;
        let local_next = self.next;
        Ok(CommandBatches {
            submission: self,
            group,
            local_next,
            pieces: Box::new(eager::split_commands(commands, budget)),
            packer: eager::BatchPacker::commands(budget, max_batch_items)?,
        })
    }

    /// Begin one-batch-at-a-time production over `events`, under the same
    /// rules as [`Self::command_batches`]. The precheck additionally validates
    /// every piece as a frame carrying the REAL group: the frame's embedded
    /// router-identity check is group-dependent, so a mismatched event must be
    /// refused here — before any sequence commits — never mid-production after
    /// an earlier batch was already handed out.
    pub(crate) fn event_batches<'a>(
        &'a mut self,
        group: u32,
        events: &'a [WorkerGroupCreditEvent],
        budget: EagerBudget,
        max_batch_items: Option<u32>,
    ) -> Result<EventBatches<'a>, CreditTransportError> {
        self.check()?;
        // As in `command_batches`, the precheck borrows each piece: the
        // frame-level identity/body check runs against the borrowed event, so
        // no piece is cloned before it is actually framed.
        let pieces = eager::split_events(events, budget)
            .map(|piece| {
                piece.and_then(|piece| {
                    piece.validate_for(group)?;
                    Ok(piece)
                })
            })
            .try_fold(0usize, |count, piece| piece.map(|_| count + 1))?;
        self.next_frame(pieces)?;
        let local_next = self.next;
        Ok(EventBatches {
            submission: self,
            group,
            local_next,
            pieces: Box::new(eager::split_events(events, budget)),
            packer: eager::BatchPacker::events(budget, max_batch_items)?,
        })
    }

    /// Called only after every prepared batch has been handed to the transport.
    pub(crate) fn submitted(&mut self) {
        self.unresolved = false;
    }
}

/// One-batch-at-a-time credit command production over one send call's input.
///
/// The granted window — not this encoder — decides how many sealed messages
/// exist unsent: each [`Self::next_batch`] packs exactly one message under the
/// byte budget and the grant's item cap. The retained working set is the
/// caller's own input plus the one batch under construction, never the
/// expanded split of the whole input.
pub(crate) struct CommandBatches<'a> {
    submission: &'a mut CreditSubmission,
    group: u32,
    local_next: u64,
    pieces: Box<
        dyn Iterator<Item = Result<Cow<'a, ControllerCreditCommand>, CreditProtocolError>> + 'a,
    >,
    packer: eager::BatchPacker,
}

impl CommandBatches<'_> {
    /// Pack and commit the next single message, or `None` when the input is
    /// exhausted, returning the batch's bytes and its total LOGICAL authority
    /// weight (a Grant's record count per frame, one otherwise) — the unit the
    /// window charges and the gate enforces. A returned batch's sequences are
    /// committed exactly once, at hand-out: abandoning the cursor afterwards
    /// poisons the direction exactly as an ambiguous failed submission does,
    /// while a failure before the first hand-out leaves the submission
    /// untouched.
    pub(crate) fn next_batch(&mut self) -> Result<Option<(Vec<u8>, u32)>, CreditTransportError> {
        loop {
            match self.pieces.next() {
                Some(Ok(piece)) => {
                    let weight = u32::try_from(piece.authority_items()).unwrap_or(u32::MAX);
                    // The one clone a whole command pays: it becomes an owned
                    // frame here. A Cancel chunk arrives already owned.
                    let frame =
                        ControllerCreditFrame::new(self.group, self.local_next, piece.into_owned());
                    let bytes = frame.encode()?;
                    self.local_next = self.local_next.checked_add(1).ok_or_else(|| {
                        CreditTransportError::Io("credit sequence exhausted".into())
                    })?;
                    if let Some(batch) = self.packer.push(bytes, weight)? {
                        self.commit();
                        return Ok(Some(batch));
                    }
                }
                Some(Err(error)) => return Err(error.into()),
                None => {
                    let batch = self.packer.finish()?;
                    if batch.is_some() {
                        self.commit();
                    }
                    return Ok(batch);
                }
            }
        }
    }

    fn commit(&mut self) {
        self.submission.next = self.local_next;
        self.submission
            .published_next
            .store(self.local_next, std::sync::atomic::Ordering::Release);
        self.submission.unresolved = true;
    }
}

/// One-batch-at-a-time credit event production, the inbound-direction analogue
/// of [`CommandBatches`].
pub(crate) struct EventBatches<'a> {
    submission: &'a mut CreditSubmission,
    group: u32,
    local_next: u64,
    pieces:
        Box<dyn Iterator<Item = Result<Cow<'a, WorkerGroupCreditEvent>, CreditProtocolError>> + 'a>,
    packer: eager::BatchPacker,
}

impl EventBatches<'_> {
    /// Pack and commit the next single message, under the same rules as
    /// [`CommandBatches::next_batch`]. Events carry no authority records, so
    /// the returned weight is the batch's frame count.
    pub(crate) fn next_batch(&mut self) -> Result<Option<(Vec<u8>, u32)>, CreditTransportError> {
        loop {
            match self.pieces.next() {
                Some(Ok(piece)) => {
                    let frame = WorkerGroupCreditFrame::new(
                        self.group,
                        self.local_next,
                        piece.into_owned(),
                    );
                    let bytes = frame.encode()?;
                    self.local_next = self.local_next.checked_add(1).ok_or_else(|| {
                        CreditTransportError::Io("credit sequence exhausted".into())
                    })?;
                    if let Some(batch) = self.packer.push(bytes, 1)? {
                        self.commit();
                        return Ok(Some(batch));
                    }
                }
                Some(Err(error)) => return Err(error.into()),
                None => {
                    let batch = self.packer.finish()?;
                    if batch.is_some() {
                        self.commit();
                    }
                    return Ok(batch);
                }
            }
        }
    }

    fn commit(&mut self) {
        self.submission.next = self.local_next;
        self.submission
            .published_next
            .store(self.local_next, std::sync::atomic::Ordering::Release);
        self.submission.unresolved = true;
    }
}

struct FrameInbox<T> {
    receiver: tokio::sync::mpsc::Receiver<Vec<u8>>,
    ready: VecDeque<T>,
    decode: fn(&[u8]) -> Result<Vec<T>, CreditProtocolError>,
}

impl<T> FrameInbox<T> {
    fn new(
        receiver: tokio::sync::mpsc::Receiver<Vec<u8>>,
        decode: fn(&[u8]) -> Result<Vec<T>, CreditProtocolError>,
    ) -> Self {
        Self {
            receiver,
            ready: VecDeque::new(),
            decode,
        }
    }

    fn take_ready_snapshot(&mut self) -> Vec<Result<T, CreditTransportError>> {
        let queued = self.receiver.len();
        let mut frames: Vec<_> = self.ready.drain(..).map(Ok).collect();
        for _ in 0..queued {
            let Ok(bytes) = self.receiver.try_recv() else {
                break;
            };
            // A complete wire batch belongs to the captured queue frontier.
            match (self.decode)(&bytes) {
                Ok(batch) => frames.extend(batch.into_iter().map(Ok)),
                Err(error) => frames.push(Err(error.into())),
            }
        }
        frames
    }

    async fn recv(&mut self) -> Result<Option<T>, CreditTransportError> {
        if let Some(frame) = self.ready.pop_front() {
            return Ok(Some(frame));
        }
        let Some(bytes) = self.receiver.recv().await else {
            return Ok(None);
        };
        // Validate a complete batch before exposing its first member.
        self.ready.extend((self.decode)(&bytes)?);
        Ok(self.ready.pop_front())
    }
}

/// Capacity of each loopback lane.
///
/// Bounded, like every other channel on this crate's control plane: an
/// unbounded lane would let a stalled consumer convert backpressure into
/// unbounded memory growth.
const LOOPBACK_CAPACITY: usize = 1024;

/// An in-process credit lane that still crosses the real wire codec.
///
/// Every frame is encoded into a binary eager batch on the sending side and decoded and
/// validated on the receiving side, so a caller driving this transport
/// exercises exactly the serialization, version check, and identity check a
/// cross-process transport performs. The only thing it does not model is the
/// network itself.
pub struct LoopbackCreditTransport {
    commands: Vec<std::sync::Arc<flow::SubmissionSlot<LoopbackCommandLane>>>,
    events: FrameInbox<WorkerGroupCreditFrame>,
}

struct LoopbackCommandLane {
    sender: tokio::sync::mpsc::Sender<Vec<u8>>,
    submission: CreditSubmission,
}

/// One worker group's end of a [`LoopbackCreditTransport`].
pub struct LoopbackWorkerGroupCredits {
    commands: FrameInbox<ControllerCreditFrame>,
    events: LoopbackWorkerGroupEvents,
}

impl LoopbackCreditTransport {
    /// Build a controller end plus one end per worker group.
    #[must_use]
    pub fn pair(worker_group_count: u32) -> (Self, Vec<LoopbackWorkerGroupCredits>) {
        let (event_sender, event_receiver) = tokio::sync::mpsc::channel(LOOPBACK_CAPACITY);
        let mut commands = Vec::with_capacity(worker_group_count as usize);
        let mut ends = Vec::with_capacity(worker_group_count as usize);
        for worker_group_id in 0..worker_group_count {
            let (command_sender, command_receiver) = tokio::sync::mpsc::channel(LOOPBACK_CAPACITY);
            commands.push(flow::SubmissionSlot::new(LoopbackCommandLane {
                sender: command_sender,
                submission: CreditSubmission::default(),
            }));
            ends.push(LoopbackWorkerGroupCredits {
                commands: FrameInbox::new(command_receiver, eager::decode_controller_batch),
                events: LoopbackWorkerGroupEvents {
                    worker_group_id,
                    sender: event_sender.clone(),
                    submission: CreditSubmission::default(),
                },
            });
        }
        (
            Self {
                commands,
                events: FrameInbox::new(event_receiver, eager::decode_worker_group_batch),
            },
            ends,
        )
    }

    /// Split the controller end into its two independently-owned halves.
    ///
    /// The real Velo transport hands its two halves out separately
    /// (`VeloControllerTransport::take_credit_lane`),
    /// because a driver that owns the outbound sink cannot also hold a mutable
    /// borrow of the inbound source through it. This gives the in-process lane
    /// the same shape, so a caller written against one transport compiles
    /// against the other.
    #[must_use]
    pub fn split(self) -> (LoopbackCommandSink, LoopbackEventSource) {
        (
            LoopbackCommandSink {
                commands: self.commands,
            },
            LoopbackEventSource {
                events: self.events,
            },
        )
    }
}

/// The outbound half of a split [`LoopbackCreditTransport`].
pub struct LoopbackCommandSink {
    commands: Vec<std::sync::Arc<flow::SubmissionSlot<LoopbackCommandLane>>>,
}

/// The inbound half of a split [`LoopbackCreditTransport`].
pub struct LoopbackEventSource {
    events: FrameInbox<WorkerGroupCreditFrame>,
}

fn loopback_send_cursor(
    lanes: &[std::sync::Arc<flow::SubmissionSlot<LoopbackCommandLane>>],
    command: RoutedCreditCommand,
) -> CreditSend {
    let group = command.worker_group_id;
    let lane = lanes.get(group as usize).cloned();
    Box::pin(async move {
        let lane = lane.ok_or_else(|| {
            CreditTransportError::Io(format!("no credit lane for worker group {group}"))
        })?;
        let mut custody = lane.clone().acquire().await?;
        let lane = custody.get_mut()?;
        let input = [command.command];
        let mut batches =
            lane.submission
                .command_batches(group, &input, EagerBudget::new(0, 0, 1)?, None)?;
        while let Some((bytes, _weight)) = batches.next_batch()? {
            lane.sender
                .send(bytes)
                .await
                .map_err(|_| CreditTransportError::Io("credit command lane is closed".into()))?;
        }
        // End the cursor's borrow before the allocator is touched again:
        // its fields' destructor would otherwise extend the borrow past this.
        drop(batches);
        lane.submission.submitted();
        Ok(())
    })
}

/// Encode one framed command and hand it to the destination group's lane.
async fn send_loopback_commands(
    lanes: &[std::sync::Arc<flow::SubmissionSlot<LoopbackCommandLane>>],
    commands: &[RoutedCreditCommand],
) -> Result<(), CreditTransportError> {
    let budget = EagerBudget::new(0, 0, 1)?;
    let mut start = 0;
    while start < commands.len() {
        let group = commands[start].worker_group_id;
        let count = commands[start..]
            .iter()
            .take_while(|command| command.worker_group_id == group)
            .count();
        let lane = lanes.get(group as usize).ok_or_else(|| {
            CreditTransportError::Io(format!("no credit lane for worker group {group}"))
        })?;
        let mut custody = lane.clone().acquire().await?;
        let lane = custody.get_mut()?;
        let semantic = commands[start..start + count]
            .iter()
            .map(|command| command.command.clone())
            .collect::<Vec<_>>();
        let mut batches = lane
            .submission
            .command_batches(group, &semantic, budget, None)?;
        while let Some((bytes, _weight)) = batches.next_batch()? {
            lane.sender
                .send(bytes)
                .await
                .map_err(|_| CreditTransportError::Io("credit command lane is closed".into()))?;
        }
        // End the cursor's borrow before the allocator is touched again.
        drop(batches);
        lane.submission.submitted();
        start += count;
    }
    Ok(())
}

#[async_trait::async_trait(?Send)]
impl CreditCommandSink for LoopbackCommandSink {
    fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
        loopback_send_cursor(&self.commands, command)
    }

    async fn send_batch(
        &mut self,
        commands: &[RoutedCreditCommand],
    ) -> Result<(), CreditTransportError> {
        send_loopback_commands(&self.commands, commands).await
    }
}

#[async_trait::async_trait(?Send)]
impl CreditEventSource for LoopbackEventSource {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        self.events.take_ready_snapshot()
    }

    /// Per-frame protocol faults keep the lane open; only closure ends it —
    /// the same split [`LoopbackCreditTransport`] itself provides.
    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        self.events.recv().await
    }
}

#[async_trait::async_trait(?Send)]
impl CreditCommandSink for LoopbackCreditTransport {
    fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
        loopback_send_cursor(&self.commands, command)
    }

    async fn send_batch(
        &mut self,
        commands: &[RoutedCreditCommand],
    ) -> Result<(), CreditTransportError> {
        send_loopback_commands(&self.commands, commands).await
    }
}

#[async_trait::async_trait(?Send)]
impl CreditEventSource for LoopbackCreditTransport {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        self.events.take_ready_snapshot()
    }

    /// A decode or validation failure is reported per frame and the lane stays
    /// open: the bad bytes are already dequeued, so the next call resumes
    /// delivering every other worker group's events. Only a closed lane ends
    /// the stream (as `None`).
    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        self.events.recv().await
    }
}

impl LoopbackWorkerGroupCredits {
    /// Split this end into its two independently-borrowable halves, matching
    /// what the real Velo worker-group lane provides.
    #[must_use]
    pub fn split(self) -> (LoopbackWorkerGroupCommands, LoopbackWorkerGroupEvents) {
        (
            LoopbackWorkerGroupCommands {
                commands: self.commands,
            },
            self.events,
        )
    }
}

/// The inbound half of a split [`LoopbackWorkerGroupCredits`].
pub struct LoopbackWorkerGroupCommands {
    commands: FrameInbox<ControllerCreditFrame>,
}

/// The outbound half of a split [`LoopbackWorkerGroupCredits`].
pub struct LoopbackWorkerGroupEvents {
    worker_group_id: u32,
    sender: tokio::sync::mpsc::Sender<Vec<u8>>,
    submission: CreditSubmission,
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupCommandStream for LoopbackWorkerGroupCommands {
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
        self.commands.recv().await
    }
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupEventSink for LoopbackWorkerGroupEvents {
    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError> {
        self.send_batch(std::slice::from_ref(event)).await
    }

    async fn send_batch(
        &mut self,
        events: &[WorkerGroupCreditEvent],
    ) -> Result<(), CreditTransportError> {
        let mut batches = self.submission.event_batches(
            self.worker_group_id,
            events,
            EagerBudget::new(0, 0, 1)?,
            None,
        )?;
        while let Some((batch, _weight)) = batches.next_batch()? {
            self.sender
                .send(batch)
                .await
                .map_err(|_| CreditTransportError::Io("credit event lane is closed".into()))?;
        }
        // End the cursor's borrow before the allocator is touched again.
        drop(batches);
        self.submission.submitted();
        Ok(())
    }
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupCreditClient for LoopbackWorkerGroupCredits {
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
        self.commands.recv().await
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

/// What one [`ControllerCreditDispatcher::cancel_all`] sweep did.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CancelSweep {
    /// Worker groups the router marked cancelled and framed a command for.
    pub swept: usize,
    /// Groups whose cancel command the transport refused, with the reason.
    /// The router considers them cancelled regardless; these are the ones
    /// that will not act on it until the caller retries or retires them.
    pub undelivered: Vec<(u32, String)>,
}

/// Where one dispatched credit went, and under which identity.
///
/// The caller needs both halves: the worker group to account placement, and the
/// [`CreditId`] to correlate the terminal return that eventually settles it.
/// A controller-side issuer driving multi-turn conversations cannot release a
/// session's next turn without knowing *which* credit just returned, so the id
/// is part of the result rather than something the caller reconstructs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IssuedCreditPlacement {
    /// Controller-assigned identity of the credit that was shipped.
    pub credit: CreditId,
    /// Worker group the router placed it on.
    pub worker_group_id: u32,
}

/// A retirement that reclaimed the group's credits but could not ship its
/// shutdown frame.
///
/// Carries the [`WorkerLossReport`] the router already produced so the
/// terminal returns for that group's credits are not lost with the error.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct RetireFailure {
    /// Why the retirement could not be completed.
    pub error: CreditTransportError,
    /// The terminals the router minted before the failure, when the router
    /// half succeeded. `None` when the router itself refused the retirement,
    /// in which case nothing was reclaimed.
    pub report: Option<WorkerLossReport>,
}

/// One reserved ping operation. Dropping before submission returns its capacity.
/// Once submitted, only the exact owning peer's `Pong { ping_at }` settles it,
/// including when a send fails or its future is cancelled ambiguously.
pub struct PingPermit {
    reservation: operations::PingReservation,
}

/// The controller's credit-lane driver: one router, one outbound sink.
///
/// This is the seam a controller-side issuer loop (sampler cursor, phase
/// pacing, concurrency admission) plugs into. It owns placement and delivery;
/// it does not decide *which* conversation to issue next.
pub struct ControllerCreditDispatcher<S: CreditCommandSink> {
    router: ControllerCreditRouter,
    sink: S,
    /// `no_request` returns awaiting delivery on a later loop iteration. They
    /// must never be handed back from the same call that produced them — see
    /// [`aiperf_workloads::routing::transitions::DeferredCreditReturn`].
    deferred: VecDeque<DeferredCreditReturn>,
    pings: Rc<operations::PingOperations>,
}

impl<S: CreditCommandSink> ControllerCreditDispatcher<S> {
    /// Drive `router` over `sink`.
    pub fn new(router: ControllerCreditRouter, sink: S) -> Self {
        Self {
            router,
            sink,
            deferred: VecDeque::new(),
            pings: Rc::default(),
        }
    }

    /// The router, for inspection (placement, registration, load).
    pub fn router(&self) -> &ControllerCreditRouter {
        &self.router
    }

    /// The router, for the operations that change membership without producing
    /// a frame to send — today, staleness eviction.
    pub fn router_mut(&mut self) -> &mut ControllerCreditRouter {
        &mut self.router
    }

    /// The outbound sink, for a transport that is also this controller's
    /// inbound [`CreditEventSource`] (both halves of one duplex connection).
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// Place one credit and ship it.
    ///
    /// Returns the credit's identity and the worker group it was placed on, or
    /// `None` for a `no_request` credit, whose synthesized terminal return is
    /// queued for [`Self::take_deferred_return`] instead of being sent anywhere.
    pub async fn issue(
        &mut self,
        issue: &IssueCredit,
    ) -> Result<Option<IssuedCreditPlacement>, CreditTransportError> {
        let (placement, send) = self.issue_cursor(issue)?;
        send.await?;
        Ok(placement)
    }

    /// Route now, then let the issuer poll the owned send while servicing events.
    /// Record the returned credit in the issuer ledger before the first poll.
    pub fn issue_cursor(
        &mut self,
        issue: &IssueCredit,
    ) -> Result<(Option<IssuedCreditPlacement>, CreditSend), CreditTransportError> {
        match self.router.route(issue)? {
            CreditPlacement::Dispatch(frame) => {
                let worker_group_id = frame.worker_group_id;
                let credit = match &frame.command {
                    ControllerCreditCommand::Credit(dispatch) => dispatch.credit,
                    // `CreditPlacement::Dispatch` is produced by exactly one
                    // site, which always frames a `Credit` command; any other
                    // variant here would mean the router changed shape under
                    // this accessor.
                    other => {
                        return Err(CreditTransportError::Io(format!(
                            "credit router framed a non-credit command for a placement: {other:?}"
                        )));
                    }
                };
                let send = self.sink.send_cursor(*frame);
                Ok((
                    Some(IssuedCreditPlacement {
                        credit,
                        worker_group_id,
                    }),
                    send,
                ))
            }
            CreditPlacement::Deferred(deferred) => {
                self.deferred.push_back(deferred);
                Ok((None, Box::pin(async { Ok(()) })))
            }
        }
    }

    /// Take one queued `no_request` return, if any.
    pub fn take_deferred_return(&mut self) -> Option<DeferredCreditReturn> {
        self.deferred.pop_front()
    }

    /// Apply one inbound worker-group event to the router.
    pub fn apply_event(
        &mut self,
        frame: &WorkerGroupCreditFrame,
    ) -> Result<CreditEventOutcome, CreditTransportError> {
        frame.validate()?;
        let outcome = self.router.apply_event(frame)?;
        if let WorkerGroupCreditEvent::Pong { ping_at, .. } = &frame.event {
            self.pings.complete(frame.worker_group_id, *ping_at);
        }
        Ok(outcome)
    }

    /// Apply every inbound event until `source` closes.
    ///
    /// This parks on an idle source rather than returning; it is the
    /// controller's inbound loop, not a poll.
    ///
    /// # Per-frame faults do not end the loop
    ///
    /// The source is a *merged* stream of every worker group's events, so
    /// anything this loop propagates stops serving every group, not just the
    /// one at fault. Two classes of fault are therefore isolated to the frame
    /// that caused them and logged rather than returned:
    ///
    /// - [`CreditTransportError::Protocol`] — a frame that failed to decode or
    ///   validate. It is attributable to one sender and possibly hostile; the
    ///   bytes have already been consumed, so the stream itself is intact and
    ///   the remaining groups keep being served.
    /// - [`CreditRouterError::Unregistered`] — precisely the benign race
    ///   [`ControllerCreditRouter::retire_worker_group`] documents: a return
    ///   that was already in flight when its group was retired. That credit's
    ///   terminal is already in the retirement's
    ///   [`WorkerLossReport`], so discarding the event loses nothing.
    ///
    /// Everything else still ends the loop: a
    /// [`CreditTransportError::Io`] means the lane itself failed, and any
    /// other router error is a real state-machine violation rather than a
    /// per-sender fault.
    pub async fn pump_until_closed<E: CreditEventSource>(
        &mut self,
        source: &mut E,
    ) -> Result<(), CreditTransportError> {
        loop {
            let frame = match source.recv().await {
                Ok(Some(frame)) => frame,
                Ok(None) => return Ok(()),
                Err(error @ CreditTransportError::Protocol(_)) => {
                    tracing::warn!(
                        %error,
                        "discarding an undecodable credit event frame; the \
                         inbound lane keeps serving every other worker group"
                    );
                    continue;
                }
                Err(error) => return Err(error),
            };
            match self.apply_event(&frame) {
                Ok(_) => {}
                Err(CreditTransportError::Router(CreditRouterError::Unregistered(worker))) => {
                    tracing::debug!(
                        %worker,
                        "discarding a credit event from a retired worker group; \
                         its terminal was already reported by the retirement"
                    );
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Reserve before accepting/enqueueing a ping or allocating its wire sequence.
    /// The owned future borrows neither dispatcher nor sink: keep applying events
    /// while it waits for the exact Pong that releases a full operation window.
    /// Repeated probes wait for a strictly newer observed injected-clock tick.
    pub fn reserve_ping(
        &self,
        worker_group_id: u32,
    ) -> Pin<Box<dyn Future<Output = Result<PingPermit, CreditTransportError>>>> {
        let operations = self.pings.clone();
        let clock = self.router.clock();
        let count = self.router.worker_group_count();
        let budget = (worker_group_id < count)
            .then(|| self.sink.operation_budget(worker_group_id))
            .flatten();
        Box::pin(async move {
            if worker_group_id >= count {
                return Err(CreditRouterError::UnknownWorkerGroup {
                    worker_group_id,
                    worker_group_count: count,
                }
                .into());
            }
            let reservation = operations.reserve(worker_group_id, budget, clock).await?;
            Ok(PingPermit { reservation })
        })
    }

    /// Submit a reserved probe in the sink's ordinary FIFO/sequence order.
    /// Transfer ownership before the first send await: ambiguous cancellation
    /// cannot make its operation capacity available for another ping.
    pub fn submit_ping(&mut self, permit: PingPermit) -> CreditSend {
        let frame = self
            .router
            .ping(permit.reservation.group(), permit.reservation.at())
            .map_err(Into::into)
            .and_then(|frame| {
                permit.reservation.submit(&self.pings)?;
                Ok(frame)
            });
        match frame {
            Ok(frame) => self.sink.send_cursor(frame),
            Err(error) => Box::pin(async move { Err(error) }),
        }
    }

    /// Echo one worker group's round-trip probe back to it.
    ///
    /// The frame carries the worker's own sequence and send instant verbatim, so
    /// the measurement is taken entirely on the worker's clock. Delivery is
    /// fire-and-forget from the issuer's point of view: a lost echo just means
    /// that probe times out and the next one retries, so the caller treats a
    /// failure as a diagnostic rather than a run-level fault.
    pub fn send_time_pong(
        &mut self,
        worker_group_id: u32,
        sequence: u64,
        sent_at_ns: i64,
    ) -> CreditSend {
        match self.router.time_pong(worker_group_id, sequence, sent_at_ns) {
            Ok(frame) => self.sink.send_cursor(frame),
            Err(error) => Box::pin(async move { Err(error.into()) }),
        }
    }

    /// Prepare independently owned peer cursors without polling or spawning them.
    /// Callers independently service peers, park recoverable ordinary identities,
    /// and drop a lost peer's cursor only after permanent fencing and actual
    /// adapter retirement. Dropping acknowledges no charged inventory.
    fn command_cursors(
        &mut self,
        command: impl Fn(
            &mut ControllerCreditRouter,
            u32,
        ) -> Result<RoutedCreditCommand, CreditRouterError>,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        let mut sends = std::collections::BTreeMap::new();
        for group in 0..self.router.worker_group_count() {
            if self.router.is_registered(group) {
                let frame = command(&mut self.router, group)?;
                sends.insert(group, self.sink.send_cursor(frame));
            }
        }
        Ok(sends)
    }

    /// Prepare phase boundaries for independent retirement/parking-aware servicing.
    pub(crate) fn phase_complete_cursors(
        &mut self,
        phase: u32,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        self.command_cursors(|router, group| router.phase_complete(group, phase))
    }

    /// Prepare the completed phase prefix for one re-admitted member. The
    /// issuer queues it behind that member's original still-owned submissions
    /// and polls only its FIFO head. An absent member owns no new replay yet.
    pub(crate) fn phase_boundary_replay_cursors(
        &mut self,
        worker_group_id: u32,
        phases_completed: u32,
    ) -> Result<std::collections::VecDeque<CreditSend>, CreditTransportError> {
        let mut sends = std::collections::VecDeque::new();
        if self.router.is_registered(worker_group_id) {
            for phase in 0..phases_completed {
                let frame = self.router.phase_complete(worker_group_id, phase)?;
                sends.push_back(self.sink.send_cursor(frame));
            }
        }
        Ok(sends)
    }

    /// Prepare sustain cutoffs for independent retirement/parking-aware servicing. Delivery
    /// errors remain best-effort warnings at the issuer, unlike event failures.
    pub(crate) fn adaptive_sustain_cursors(
        &mut self,
        phase: u32,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        self.command_cursors(|router, group| router.adaptive_sustain(group, phase))
    }

    /// Start the named graph warmup on every registered worker group without credits.
    pub(crate) fn graph_phase_start_cursors(
        &mut self,
        phase: u32,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        self.command_cursors(|router, group| router.graph_phase_start(group, phase))
    }

    /// Flush every registered graph sampler before adaptive finalization.
    pub(crate) fn graph_window_flush_cursors(
        &mut self,
        phase: u32,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        self.command_cursors(|router, group| router.graph_window_flush(group, phase))
    }

    /// Tell every worker group the graph loop of `phase` finished: truncate
    /// in-flight traces and drain the wire. Ordered after every credit of the
    /// phase on each group's lane.
    pub(crate) fn graph_loop_finish_cursors(
        &mut self,
        phase: u32,
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        self.command_cursors(|router, group| router.graph_loop_finish(group, phase))
    }

    /// Send an already-partitioned node-target vector. The issuer awaits applied
    /// acknowledgements separately before any further credit admission.
    pub(crate) fn graph_prefill_cursors(
        &mut self,
        phase: u32,
        generation: u64,
        targets: &[u32],
    ) -> Result<std::collections::BTreeMap<u32, CreditSend>, CreditTransportError> {
        if targets.len() != self.router.worker_group_count() as usize || targets.contains(&0) {
            return Err(CreditProtocolError::GraphDirective(
                "invalid node target topology or zero limit".into(),
            )
            .into());
        }
        self.command_cursors(|router, group| {
            router.graph_prefill_target(group, phase, generation, targets[group as usize])
        })
    }

    /// Cancel exactly one active credit on the worker group holding it.
    /// Resolves `false` when it had already settled.
    pub fn cancel_credit(&mut self, credit: CreditId) -> CreditFuture<bool> {
        let frame = match self.router.cancel_credit(credit) {
            Ok(Some(frame)) => frame,
            Ok(None) => return Box::pin(async { Ok(false) }),
            Err(error) => return Box::pin(async move { Err(error.into()) }),
        };
        let send = self.sink.send_cursor(frame);
        Box::pin(async move {
            send.await?;
            Ok(true)
        })
    }

    /// Mark the run cancelled and ship one cancel command per worker group
    /// that still holds credits, in deterministic worker group order.
    ///
    /// The router is swept before the first send, so the returned count is
    /// how many groups were swept, not how many frames the transport
    /// accepted. A send failure is reported as
    /// [`CancelSweep::undelivered`] rather than an `Err`: the cancellation
    /// already happened router-side, and the caller needs to know which
    /// groups never heard about it.
    pub fn cancel_all(&mut self) -> CreditFuture<CancelSweep> {
        let frames = match self.router.cancel_all() {
            Ok(frames) => frames,
            Err(error) => return Box::pin(async move { Err(error.into()) }),
        };
        let swept = frames.len();
        let sends: Vec<_> = frames
            .into_iter()
            .map(|frame| (frame.worker_group_id, self.sink.send_cursor(frame)))
            .collect();
        Box::pin(async move {
            let mut undelivered = Vec::new();
            for (group, send) in sends {
                if let Err(error) = send.await {
                    undelivered.push((group, error.to_string()));
                }
            }
            Ok(CancelSweep { swept, undelivered })
        })
    }

    /// Retire one worker group: reclaim everything it owned and ship its
    /// shutdown.
    ///
    /// The router state is updated before the send, so a transport failure
    /// cannot leave the controller still routing to a group it has decided to
    /// retire. That ordering means the [`WorkerLossReport`] exists before the
    /// send can fail, and it is the only record of the terminal returns the
    /// router just minted for every credit that group held — so it is
    /// returned on the failure path too, paired with the transport error,
    /// rather than dropped with it. A caller that discards the report on
    /// `Err` silently loses those terminals.
    pub async fn retire(
        &mut self,
        worker_group_id: u32,
        reason: ShutdownReason,
    ) -> Result<WorkerLossReport, RetireFailure> {
        let (report, send) = self.retire_cursor(worker_group_id, reason)?;
        if let Err(error) = send.await {
            return Err(RetireFailure {
                error,
                report: Some(report),
            });
        }
        Ok(report)
    }

    /// Transfer the retirement report before waiting on its owned shutdown send.
    /// The issuer settles these minted terminals once, even if the lane closes.
    pub fn retire_cursor(
        &mut self,
        worker_group_id: u32,
        reason: ShutdownReason,
    ) -> Result<(WorkerLossReport, CreditSend), RetireFailure> {
        let (report, frame) = self
            .router
            .retire_worker_group(worker_group_id, reason)
            .map_err(|error| RetireFailure {
                error: error.into(),
                report: None,
            })?;
        Ok((report, self.sink.send_cursor(frame)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::testing::StampedClock;
    use aiperf_workloads::routing::events::{CreditReturnEvent, CreditReturnKind};
    use aiperf_workloads::routing::ids::{CorrelationId, Tick};

    use super::super::protocol::{CreditDispatch, WorkerGroupCreditEvent, worker_group_worker_id};

    fn issue(correlation: &str, turn_index: u32, is_final_turn: bool) -> IssueCredit {
        IssueCredit {
            cache_bust: None,
            x_correlation_id: CorrelationId::from(correlation),
            parent_correlation_id: None,
            conversation_index: u64::from(turn_index),
            turn_index,
            is_final_turn,
            has_forks: false,
            dispatch_ordinal: u64::from(turn_index),
            phase_credit_index: u64::from(turn_index),
            no_request: false,
            agentic: None,
            graph_loop: None,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_multiturn_session_stays_on_one_worker_group_across_the_real_codec() {
        // Two ends of the same loopback: the controller's sink and its event
        // source are the same object, so it is split by borrow at each step
        // rather than held twice.
        let (mut transport, mut groups) = LoopbackCreditTransport::pair(4);

        // Every worker group reports its lane up.
        for (worker_group_id, group) in groups.iter_mut().enumerate() {
            group
                .send(&WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(worker_group_id as u32),
                    worker_slots: 2,
                    at: Tick(0),
                })
                .await
                .expect("sends");
        }

        let mut router = ControllerCreditRouter::new(4, StampedClock::new());
        for _ in 0..4 {
            let frame = transport
                .recv()
                .await
                .expect("receives")
                .expect("a connected frame");
            assert_eq!(
                router.apply_event(&frame).expect("registers"),
                CreditEventOutcome::Registered
            );
        }

        let mut dispatcher = ControllerCreditDispatcher::new(router, transport);

        // Turn 0 places the session; every later turn must land on the same
        // worker group, proving stickiness survives encode/decode.
        let placed = dispatcher
            .issue(&issue("session-a", 0, false))
            .await
            .expect("issues")
            .expect("dispatched")
            .worker_group_id;

        // Load the topology so a load-only policy would move the session.
        for index in 0..9 {
            dispatcher
                .issue(&issue(&format!("filler-{index}"), 0, false))
                .await
                .expect("issues")
                .expect("dispatched");
        }

        for turn in 1..4 {
            assert_eq!(
                dispatcher
                    .issue(&issue("session-a", turn, false))
                    .await
                    .expect("issues")
                    .expect("dispatched")
                    .worker_group_id,
                placed,
                "turn {turn} left the session's worker group"
            );
        }

        // The placed worker group observes exactly the session's four turns,
        // decoded from real bytes, all naming the same correlation.
        let group = &mut groups[placed as usize];
        let mut session_turns = Vec::new();
        while let Ok(Some(frame)) = crate::distributed::testing::paused_timeout(
            std::time::Duration::from_millis(50),
            WorkerGroupCreditClient::recv(group),
        )
        .await
        .unwrap_or(Ok(None))
        {
            assert_eq!(frame.worker_group_id, placed);
            if let ControllerCreditCommand::Credit(dispatch) = &frame.command {
                let CreditDispatch {
                    x_correlation_id,
                    turn_index,
                    ..
                } = dispatch.as_ref();
                if x_correlation_id.as_str() == "session-a" {
                    session_turns.push(*turn_index);
                }
            }
        }
        assert_eq!(session_turns, vec![0, 1, 2, 3]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_returned_credit_releases_its_placement_over_the_seam() {
        let (mut transport, mut groups) = LoopbackCreditTransport::pair(1);
        groups[0]
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 1,
                at: Tick(0),
            })
            .await
            .expect("sends");
        let mut router = ControllerCreditRouter::new(1, StampedClock::new());
        let connected = transport.recv().await.expect("receives").expect("a frame");
        router.apply_event(&connected).expect("registers");
        let mut dispatcher = ControllerCreditDispatcher::new(router, transport);

        dispatcher
            .issue(&issue("session-a", 0, true))
            .await
            .expect("issues")
            .expect("dispatched");
        assert_eq!(dispatcher.router().active_credits(0).unwrap(), 1);

        // The worker group executes and returns it.
        let command = WorkerGroupCreditClient::recv(&mut groups[0])
            .await
            .expect("receives")
            .expect("a command");
        let credit = match &command.command {
            ControllerCreditCommand::Credit(dispatch) => dispatch.credit,
            other => panic!("expected a credit, got {other:?}"),
        };
        groups[0]
            .send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(0),
                credit,
                kind: CreditReturnKind::Normal,
                at: Tick(0),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }))
            .await
            .expect("sends");

        // The dispatcher owns the duplex transport, so its inbound half is
        // reached through the same handle its outbound half uses.
        let frame = dispatcher
            .sink_mut()
            .recv()
            .await
            .expect("receives")
            .expect("a return frame");
        assert_eq!(
            dispatcher.apply_event(&frame).expect("applies"),
            CreditEventOutcome::Settled {
                kind: CreditReturnKind::Normal
            }
        );
        assert_eq!(dispatcher.router().active_credits(0).unwrap(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_deferred_no_request_return_is_queued_not_sent() {
        let (mut transport, mut groups) = LoopbackCreditTransport::pair(1);
        groups[0]
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 1,
                at: Tick(0),
            })
            .await
            .expect("sends");
        let mut router = ControllerCreditRouter::new(1, StampedClock::new());
        let connected = transport.recv().await.expect("receives").expect("a frame");
        router.apply_event(&connected).expect("registers");
        let mut dispatcher = ControllerCreditDispatcher::new(router, transport);

        let mut virtual_credit = issue("session-a", 0, false);
        virtual_credit.no_request = true;
        assert_eq!(
            dispatcher.issue(&virtual_credit).await.expect("issues"),
            None
        );
        assert!(
            crate::distributed::testing::paused_timeout(
                std::time::Duration::from_millis(20),
                WorkerGroupCreditClient::recv(&mut groups[0]),
            )
            .await
            .is_err(),
            "a no_request credit must not reach a worker group"
        );
        assert!(dispatcher.take_deferred_return().is_some());
        assert!(dispatcher.take_deferred_return().is_none());
    }

    #[tokio::test]
    async fn inbox_snapshot_includes_decoded_remainder_and_every_captured_wire_batch() {
        fn decode(bytes: &[u8]) -> Result<Vec<u8>, CreditProtocolError> {
            if bytes == [255] {
                Err(CreditProtocolError::Decode("bad batch".into()))
            } else {
                Ok(bytes.to_vec())
            }
        }
        let (sender, receiver) = tokio::sync::mpsc::channel(4);
        let mut inbox = FrameInbox::new(receiver, decode);
        sender.try_send(vec![1, 2, 3]).unwrap();
        assert_eq!(inbox.recv().await.unwrap(), Some(1));
        sender.try_send(vec![255]).unwrap();
        sender.try_send(vec![4, 5]).unwrap();
        let snapshot = inbox.take_ready_snapshot();
        sender.try_send(vec![6]).unwrap();
        assert_eq!(snapshot.len(), 5);
        assert_eq!(snapshot[0].as_ref().unwrap(), &2);
        assert_eq!(snapshot[1].as_ref().unwrap(), &3);
        assert!(matches!(
            &snapshot[2],
            Err(CreditTransportError::Protocol(_))
        ));
        assert_eq!(snapshot[3].as_ref().unwrap(), &4);
        assert_eq!(snapshot[4].as_ref().unwrap(), &5);
        assert_eq!(inbox.recv().await.unwrap(), Some(6));
        assert!(inbox.take_ready_snapshot().is_empty());
    }

    /// A sink whose lanes are all gone, so every send fails.
    struct DeadSink;

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for DeadSink {
        fn send_cursor(&mut self, _: RoutedCreditCommand) -> CreditSend {
            Box::pin(async { Err(CreditTransportError::Io("lane is gone".to_owned())) })
        }
    }

    /// The router reclaims a retired group's credits before the shutdown
    /// frame is sent, so the terminals exist by the time the transport can
    /// fail. They must come back with the error, not be dropped by it --
    /// nothing else in the system can reconstruct them.
    #[tokio::test(start_paused = true)]
    async fn a_failed_retirement_still_returns_the_terminals_it_reclaimed() {
        let mut router = ControllerCreditRouter::new(1, StampedClock::new());
        router
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))
            .expect("registers");
        let mut dispatcher = ControllerCreditDispatcher::new(router, DeadSink);

        // The issue itself fails to ship, but the router already reserved it.
        assert!(
            dispatcher
                .issue(&issue("session-a", 0, false))
                .await
                .is_err()
        );
        assert_eq!(
            dispatcher.router().active_credits(0).expect("registered"),
            1
        );

        let failure = dispatcher
            .retire(0, ShutdownReason::RunComplete)
            .await
            .expect_err("the dead sink refuses the shutdown frame");
        let report = failure
            .report
            .expect("a failed send must still surrender the reclaimed terminals");
        assert_eq!(report.terminal_returns.len(), 1);
        assert_eq!(
            report.terminal_returns[0].kind,
            aiperf_workloads::routing::events::CreditReturnKind::WorkerLoss
        );
    }

    /// A sink that accepts everything, so a test can exercise the inbound
    /// pump without borrowing the dispatcher's own duplex transport twice.
    struct NullSink;

    #[async_trait::async_trait(?Send)]
    impl CreditCommandSink for NullSink {
        fn send_cursor(&mut self, _: RoutedCreditCommand) -> CreditSend {
            Box::pin(async { Ok(()) })
        }
    }

    /// Build a dispatcher over `groups` worker groups, all registered, with a
    /// sink that discards commands, plus the loopback's inbound half.
    async fn registered_dispatcher(
        groups: u32,
    ) -> (
        ControllerCreditDispatcher<NullSink>,
        LoopbackCreditTransport,
        Vec<LoopbackWorkerGroupCredits>,
    ) {
        let (mut transport, mut ends) = LoopbackCreditTransport::pair(groups);
        for (worker_group_id, end) in ends.iter_mut().enumerate() {
            end.send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id as u32),
                worker_slots: 2,
                at: Tick(0),
            })
            .await
            .expect("sends");
        }
        let mut router = ControllerCreditRouter::new(groups, StampedClock::new());
        for _ in 0..groups {
            let frame = transport
                .recv()
                .await
                .expect("receives")
                .expect("a connected frame");
            router.apply_event(&frame).expect("registers");
        }
        (
            ControllerCreditDispatcher::new(router, NullSink),
            transport,
            ends,
        )
    }

    /// The inbound source is a merged stream of every worker group, so an
    /// error attributable to one sender must not stop serving the rest.
    /// `retire_worker_group` documents `Unregistered` as the *expected*,
    /// benign outcome of an ordinary retire-versus-in-flight-return race.
    #[tokio::test(start_paused = true)]
    async fn the_pump_survives_a_benign_unregistered_race_and_keeps_serving_other_groups() {
        let (mut dispatcher, mut transport, mut ends) = registered_dispatcher(2).await;
        dispatcher
            .retire(0, ShutdownReason::RunComplete)
            .await
            .expect("retires");
        assert!(!dispatcher.router().is_registered(0));

        // A return that was already in flight when group 0 was retired.
        ends[0]
            .send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(0),
                credit: aiperf_workloads::routing::ids::CreditId(0),
                kind: CreditReturnKind::Normal,
                at: Tick(0),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }))
            .await
            .expect("sends");

        // Group 1 is healthy and its event must still be applied.
        ends[1]
            .send(&WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(1),
                dispatchable: false,
                at: Tick(0),
            })
            .await
            .expect("sends");

        drop(ends);
        dispatcher
            .pump_until_closed(&mut transport)
            .await
            .expect("a benign Unregistered race must not end the inbound loop");
        assert!(dispatcher.router().is_registered(1));
        assert!(
            !dispatcher.router().is_dispatchable(1),
            "the healthy group's event was applied after the racing one was discarded"
        );
    }

    /// One malformed or hostile frame from one worker group must not end the
    /// merged stream for every other group. Both per-frame fault shapes are
    /// covered: bytes that do not decode at all, and a well-formed frame whose
    /// embedded router identity does not match the group it claims to be.
    #[tokio::test(start_paused = true)]
    async fn the_pump_discards_undecodable_frames_without_ending_the_stream() {
        let (mut dispatcher, mut transport, mut ends) = registered_dispatcher(2).await;

        ends[0]
            .events
            .sender
            .send(vec![0xc1, 0xff, 0x00, 0x42])
            .await
            .expect("sends garbage");
        // Start from a valid batch, then change its group bytes without changing
        // the embedded worker. Public encoders refuse invalid semantic input.
        let valid = WorkerGroupCreditFrame::new(
            0,
            1,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(0),
                dispatchable: false,
                at: Tick(0),
            },
        );
        let mut spoofed =
            eager::encode_worker_group_batches(&[valid], EagerBudget::new(0, 0, 1).unwrap())
                .unwrap()
                .remove(0);
        spoofed[11 + 4 + 7..11 + 4 + 11].copy_from_slice(&1_u32.to_le_bytes());
        ends[0]
            .events
            .sender
            .send(spoofed)
            .await
            .expect("sends a spoofed frame");
        ends[1]
            .send(&WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(1),
                dispatchable: false,
                at: Tick(0),
            })
            .await
            .expect("sends");

        drop(ends);
        dispatcher
            .pump_until_closed(&mut transport)
            .await
            .expect("a per-frame decode fault must not end the merged stream");
        assert!(
            !dispatcher.router().is_dispatchable(1),
            "group 1's legitimate event survived group 0's two bad frames"
        );
        assert!(
            dispatcher.router().is_dispatchable(0),
            "the spoofed frame must not have taken effect on the group it named"
        );
    }

    /// A closed lane, unlike a bad frame, is terminal -- but it ends the pump
    /// cleanly rather than as an error.
    #[tokio::test(start_paused = true)]
    async fn the_pump_returns_once_every_worker_group_end_is_gone() {
        let (mut dispatcher, mut transport, ends) = registered_dispatcher(1).await;
        drop(ends);
        dispatcher
            .pump_until_closed(&mut transport)
            .await
            .expect("a closed lane ends the pump cleanly");
    }

    #[tokio::test(start_paused = true)]
    async fn loopback_sequences_are_per_peer_and_survive_client_split_after_large_cancel() {
        let (controller, mut ends) = LoopbackCreditTransport::pair(2);
        let (mut sink, mut events) = controller.split();
        sink.send_batch(&[
            RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: (0..33_000).map(CreditId).collect(),
                    at: Tick(9),
                },
            ),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(10) }),
            RoutedCreditCommand::new(1, ControllerCreditCommand::Ping { at: Tick(11) }),
        ])
        .await
        .unwrap();
        let mut expected = 0;
        let mut count = 0;
        loop {
            let frame = ends[0].recv().await.unwrap().unwrap();
            assert_eq!(frame.sequence, expected);
            expected += 1;
            match frame.command {
                ControllerCreditCommand::Cancel { credits, at } => {
                    assert!(!credits.is_empty());
                    count += credits.len();
                    assert_eq!(at, Tick(9));
                }
                ControllerCreditCommand::Ping { at: Tick(10) } => break,
                _ => panic!("unexpected command"),
            }
        }
        assert_eq!(count, 33_000);
        assert_eq!(ends[1].recv().await.unwrap().unwrap().sequence, 0);
        let mut end = ends.remove(0);
        end.send(&WorkerGroupCreditEvent::Connected {
            worker: worker_group_worker_id(0),
            worker_slots: 1,
            at: Tick(0),
        })
        .await
        .unwrap();
        assert_eq!(events.recv().await.unwrap().unwrap().sequence, 0);
        let (_commands, mut reports) = end.split();
        reports
            .send(&WorkerGroupCreditEvent::GraphWindowFlushed {
                worker: worker_group_worker_id(0),
                phase: 1,
                at: Tick(1),
            })
            .await
            .unwrap();
        assert_eq!(events.recv().await.unwrap().unwrap().sequence, 1);
    }

    #[test]
    fn failed_preflight_does_not_consume_sequences_and_unresolved_submission_cannot_retry() {
        let mut submission = CreditSubmission::default();
        let budget = EagerBudget::new(0, 0, 1).unwrap();
        let invalid = ControllerCreditCommand::GraphPrefillTarget {
            phase: 0,
            generation: 1,
            limit: 0,
        };
        assert!(
            submission
                .command_batches(0, &[invalid], budget, None)
                .is_err()
        );
        let command = ControllerCreditCommand::Ping { at: Tick(1) };
        let body = {
            let mut batches = submission
                .command_batches(0, std::slice::from_ref(&command), budget, None)
                .unwrap();
            let (body, _weight) = batches.next_batch().unwrap().expect("one batch");
            assert!(batches.next_batch().unwrap().is_none());
            body
        };
        assert_eq!(
            eager::decode_controller_batch(&body).unwrap()[0].sequence,
            0
        );
        // Handed out but never submitted: the direction stays poisoned.
        assert!(
            submission
                .command_batches(0, std::slice::from_ref(&command), budget, None)
                .is_err()
        );
        submission.submitted();
        let body = {
            let mut batches = submission
                .command_batches(0, std::slice::from_ref(&command), budget, None)
                .unwrap();
            let (body, _weight) = batches.next_batch().unwrap().expect("one batch");
            assert!(batches.next_batch().unwrap().is_none());
            body
        };
        assert_eq!(
            eager::decode_controller_batch(&body).unwrap()[0].sequence,
            1
        );
    }

    /// A granted per-message item cap splits one burst into multiple batches
    /// instead of rejecting it: three commands under a two-item grant pack 2+1
    /// with contiguous sequences, and nothing is committed until each batch is
    /// actually handed out.
    #[test]
    fn a_granted_item_cap_splits_one_burst_across_batches_in_order() {
        let mut submission = CreditSubmission::default();
        let budget = EagerBudget::new(0, 0, 1).unwrap();
        let input = [1_u64, 2, 3].map(|at| ControllerCreditCommand::Ping { at: Tick(at) });
        let mut produced = Vec::new();
        {
            let mut batches = submission
                .command_batches(0, &input, budget, Some(2))
                .unwrap();
            while let Some((batch, _weight)) = batches.next_batch().unwrap() {
                produced.push(batch);
            }
        }
        assert_eq!(
            produced.len(),
            2,
            "three items under a two-item cap split 2+1"
        );
        let sequences = produced
            .iter()
            .flat_map(|batch| eager::decode_controller_batch(batch).unwrap())
            .map(|frame| frame.sequence)
            .collect::<Vec<_>>();
        assert_eq!(sequences, [0, 1, 2], "contiguous across the split");
        assert_eq!(
            eager::decode_controller_batch(&produced[0]).unwrap().len(),
            2
        );
        assert_eq!(
            eager::decode_controller_batch(&produced[1]).unwrap().len(),
            1
        );
    }

    /// An event whose embedded router identity does not belong to the lane's
    /// real group is refused at precheck — before any sequence commits: zero
    /// batches are produced, the submission is left untouched, and a following
    /// valid burst continues at sequence 0 with no poison. A length-only
    /// precheck would miss the mismatch and production encode would fail only
    /// after an earlier batch had already committed and sent.
    #[test]
    fn an_event_failing_real_group_validation_refuses_cleanly_before_any_send() {
        let mut submission = CreditSubmission::default();
        let budget = EagerBudget::new(0, 0, 1).unwrap();
        let ok = || WorkerGroupCreditEvent::Pong {
            worker: worker_group_worker_id(0),
            ping_at: Tick(0),
            at: Tick(0),
        };
        // The embedded identity belongs to group 1; this lane's group is 0.
        let mismatched = WorkerGroupCreditEvent::Pong {
            worker: worker_group_worker_id(1),
            ping_at: Tick(0),
            at: Tick(0),
        };
        let input = [ok(), ok(), mismatched];
        assert!(
            submission
                .event_batches(0, &input, budget, Some(2))
                .is_err(),
            "real-group identity validation must refuse the whole burst"
        );
        let mut produced = Vec::new();
        {
            let mut batches = submission
                .event_batches(0, &input[..2], budget, Some(2))
                .expect("the unpoisoned submission still produces");
            while let Some((batch, _weight)) = batches.next_batch().unwrap() {
                produced.push(batch);
            }
        }
        assert_eq!(produced.len(), 1, "two events under a two-item cap");
        assert_eq!(
            eager::decode_worker_group_batch(&produced[0]).unwrap()[0].sequence,
            0,
            "no sequence was consumed by the refused burst"
        );
        submission.submitted();
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_during_bounded_submission_poison_is_per_peer_and_never_resets() {
        use futures::FutureExt;
        let (controller, _ends) = LoopbackCreditTransport::pair(2);
        let (mut sink, _events) = controller.split();
        let command = RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(0) });
        for _ in 0..LOOPBACK_CAPACITY {
            sink.send(&command).await.unwrap();
        }
        // The fill loop can land exactly on Tokio's cooperative poll budget, so
        // a bare `now_or_never` probe is allowed to yield at the custody
        // acquire — before any sequence allocation — and a dropped probe would
        // then leave nothing to poison. Yield first so the probe's poll
        // deterministically allocates its sequence and only then parks on the
        // full lane.
        tokio::task::yield_now().await;
        assert!(
            sink.send(&command).now_or_never().is_none(),
            "the bounded lane is full, so the send must be waiting on capacity"
        );
        // Witness that the cancelled send actually entered its submission: the
        // custody it abandoned restored an unresolved allocator, which is what
        // poisons the lane.
        let mut custody = sink.commands[0].clone().acquire().await.unwrap();
        assert!(
            custody.get_mut().unwrap().submission.unresolved,
            "a send cancelled after sequence allocation must poison the lane"
        );
        drop(custody);
        // The poison never resets.
        let error = sink.send(&command).await.unwrap_err();
        assert!(error.to_string().contains("unresolved"));
        let error = sink.send(&command).await.unwrap_err();
        assert!(error.to_string().contains("unresolved"));
        // ... and it is per-peer: group 1's lane is unaffected.
        sink.send(&RoutedCreditCommand::new(
            1,
            ControllerCreditCommand::Ping { at: Tick(1) },
        ))
        .await
        .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn a_command_for_an_absent_lane_is_a_transport_error_not_a_panic() {
        let (mut transport, _groups) = LoopbackCreditTransport::pair(1);
        let frame = RoutedCreditCommand::new(
            9,
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::RunComplete,
            },
        );
        assert!(matches!(
            transport.send(&frame).await,
            Err(CreditTransportError::Io(_))
        ));
    }
}
