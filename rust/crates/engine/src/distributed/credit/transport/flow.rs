// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact transport ownership, independent of HTTP and operation completion.
//!
//! These owners conserve an explicitly supplied inventory. Their existence alone
//! does not negotiate it or bound producer waiters, codecs, or Velo dispatch.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::distributed::credit_flow::{
    CreditBatchReceipt, DirectionBudget, FlowDirection, ReceiptStatus, WindowBudget,
};
use bytes::Bytes;
use parking_lot::{Mutex, MutexGuard};
use tokio::sync::{Notify, oneshot};

use super::CreditTransportError;

fn invalid(message: &str) -> CreditTransportError {
    CreditTransportError::Io(message.into())
}

/// The terminal error a latched window reports, naming the first abort's
/// reason so the failure surfaces into the run, not just a debug log.
fn aborted_error(state: &WindowState) -> CreditTransportError {
    match &state.abort_reason {
        Some(reason) => invalid(&format!("credit flow direction aborted: {reason}")),
        None => invalid("credit flow direction aborted"),
    }
}

/// Nonclone sender state can leave its slot during I/O. No lock survives await;
/// cancellation restores the same advanced allocator, never a reconstructed one.
pub(crate) struct SubmissionSlot<T> {
    value: Mutex<Option<T>>,
    available: Arc<tokio::sync::Semaphore>,
}

impl<T> SubmissionSlot<T> {
    pub(crate) fn new(value: T) -> Arc<Self> {
        Arc::new(Self {
            value: Mutex::new(Some(value)),
            available: Arc::new(tokio::sync::Semaphore::new(1)),
        })
    }

    pub(crate) async fn acquire(
        self: Arc<Self>,
    ) -> Result<SubmissionCustody<T>, CreditTransportError> {
        let permit = self
            .available
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| invalid("credit submission slot is closed"))?;
        let value = self
            .value
            .lock()
            .take()
            .ok_or_else(|| invalid("credit submission slot lost sender custody"))?;
        Ok(SubmissionCustody {
            slot: self.clone(),
            value: Some(value),
            _permit: permit,
        })
    }

    /// Non-blocking custody for a resend tick: a resend must never wait behind
    /// — or delay — an in-progress production send; the next tick retries. A
    /// CLOSED slot is terminal, not busy: the owning sink is gone and no future
    /// tick can succeed, so the caller must exit instead of polling on.
    pub(crate) fn try_acquire(
        self: &Arc<Self>,
    ) -> Result<Option<SubmissionCustody<T>>, CreditTransportError> {
        let permit = match self.available.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(tokio::sync::TryAcquireError::NoPermits) => return Ok(None),
            Err(tokio::sync::TryAcquireError::Closed) => {
                return Err(invalid("credit submission slot is closed"));
            }
        };
        let value = self
            .value
            .lock()
            .take()
            .ok_or_else(|| invalid("credit submission slot lost sender custody"))?;
        Ok(Some(SubmissionCustody {
            slot: self.clone(),
            value: Some(value),
            _permit: permit,
        }))
    }
}

pub(crate) struct SubmissionCustody<T> {
    slot: Arc<SubmissionSlot<T>>,
    value: Option<T>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl<T> SubmissionCustody<T> {
    pub(crate) fn get_mut(&mut self) -> Result<&mut T, CreditTransportError> {
        self.value
            .as_mut()
            .ok_or_else(|| invalid("credit submission custody is empty"))
    }
}

impl<T> Drop for SubmissionCustody<T> {
    fn drop(&mut self) {
        *self.slot.value.lock() = self.value.take();
        // The FIFO semaphore permit drops after this sender state is restored.
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Inventory {
    Ordinary,
    Reserved,
}

impl Inventory {
    fn index(self) -> usize {
        match self {
            Self::Ordinary => 0,
            Self::Reserved => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Charge {
    pub(crate) items: u32,
    pub(crate) bytes: u64,
    pub(crate) messages: u32,
}

impl Charge {
    fn fits(self, used: Self, limit: WindowBudget) -> bool {
        self.items <= limit.items.saturating_sub(used.items)
            && self.bytes <= limit.bytes.saturating_sub(used.bytes)
            && self.messages <= limit.messages.saturating_sub(used.messages)
    }

    fn add(&mut self, charge: Self) {
        self.items += charge.items;
        self.bytes += charge.bytes;
        self.messages += charge.messages;
    }

    fn subtract(&mut self, charge: Self) {
        self.items -= charge.items;
        self.bytes -= charge.bytes;
        self.messages -= charge.messages;
    }
}

struct Pending {
    receipt: CreditBatchReceipt,
    inventory: Inventory,
    charge: Charge,
    /// The batch's exact sealed-input bytes, retained within the charge's
    /// already-accounted bytes so a resend re-seals identical content under a
    /// fresh MAC sequence instead of reconstructing anything.
    body: Bytes,
    /// Physical retransmissions of this batch, driving the capped backoff
    /// schedule. Deliberately NOT a lifetime cap: a batch legitimately pending
    /// behind a slow receiver must never fault on a retry count — the bound is
    /// on concurrent resend ownership (one outstanding per window). Route
    /// failures retry under the same schedule; membership/liveness owns any
    /// eventual member-loss verdict.
    resends: u32,
}

struct WindowState {
    used: [Charge; 2],
    pending: BTreeMap<u64, Pending>,
    next_sequence: u64,
    is_aborted: bool,
    /// The first abort's reason, kept so the next reserve/settle surfaces it
    /// by name into the run instead of a bare "aborted".
    abort_reason: Option<String>,
}

pub(crate) struct FlowWindow {
    session_id: [u8; 16],
    group: u32,
    direction: FlowDirection,
    budget: DirectionBudget,
    state: Mutex<WindowState>,
    /// Submit/settle/abort notifications. Arc'd so a resend ticker can park on
    /// a clone without holding the window — and the session's Velo — alive;
    /// the window's own Drop notifies it so the parked task wakes to exit.
    available: Arc<Notify>,
}

impl FlowWindow {
    pub(crate) fn new(
        session_id: [u8; 16],
        group: u32,
        direction: FlowDirection,
        budget: DirectionBudget,
    ) -> Result<Arc<Self>, CreditTransportError> {
        budget
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        if session_id == [0; 16] {
            return Err(invalid("credit flow requires an admitted session"));
        }
        Ok(Arc::new(Self {
            session_id,
            group,
            direction,
            budget,
            state: Mutex::new(WindowState {
                used: [Charge::default(); 2],
                pending: BTreeMap::new(),
                next_sequence: 0,
                is_aborted: false,
                abort_reason: None,
            }),
            available: Arc::new(Notify::new()),
        }))
    }

    fn limit(&self, inventory: Inventory) -> WindowBudget {
        match inventory {
            Inventory::Ordinary => self.budget.ordinary,
            Inventory::Reserved => self.budget.reserved,
        }
    }

    /// Reserve all units atomically before allocation/sealing. Normal full waits;
    /// no item/byte/message semaphore can hold one unit while starving another.
    /// The existing producer cursor owns this future, not a detached waiter task.
    pub(crate) async fn reserve(
        self: Arc<Self>,
        inventory: Inventory,
        charge: Charge,
    ) -> Result<FlowReservation, CreditTransportError> {
        if charge.items == 0
            || charge.bytes == 0
            || charge.messages != 1
            || charge.items > self.budget.max_batch_items
            || charge.bytes > u64::from(self.budget.max_message_bytes)
        {
            return Err(invalid(
                "credit preparation exceeds admitted message inventory",
            ));
        }
        loop {
            let notified = self.available.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.state.lock();
                if state.is_aborted {
                    return Err(aborted_error(&state));
                }
                let used = &mut state.used[inventory.index()];
                if charge.fits(*used, self.limit(inventory)) {
                    used.add(charge);
                    return Ok(FlowReservation {
                        owner: self.clone(),
                        inventory,
                        charge,
                        is_submitted: false,
                    });
                }
            }
            notified.await;
        }
    }

    /// Only call after the directional guard authenticated the actual response
    /// peer and selected its admitted member. Peer lifetime is deliberately not
    /// cached here: same-session re-admission replaces the process incarnation
    /// while this window retains its pending batches, charges and sequences.
    /// Identity faults — a receipt naming another session, member, or direction,
    /// content disagreeing with pending ownership, an overlap with pending
    /// ranges, a range beyond the submitted high-water, or a retired abort —
    /// latch the window aborted and wake every waiter: they are terminal for
    /// the direction, never a debug-only log. A redelivered receipt for an
    /// already-settled batch is an idempotent no-op exactly when it cannot be
    /// confused with anything outstanding.
    pub(crate) fn settle_authenticated(
        &self,
        receipt: CreditBatchReceipt,
    ) -> Result<(), CreditTransportError> {
        receipt
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        let mut state = self.state.lock();
        if state.is_aborted {
            return Err(aborted_error(&state));
        }
        if receipt.session_id != self.session_id
            || receipt.worker_group_id != self.group
            || receipt.direction != self.direction
        {
            return self.fault(
                state,
                "credit receipt names another session, member, or direction",
            );
        }
        let (has_pending, pending_mismatch) = match state.pending.get(&receipt.first_sequence) {
            Some(pending) => (true, !pending.receipt.same_batch(&receipt)),
            None => (false, false),
        };
        if pending_mismatch {
            return self.fault(state, "credit receipt differs from pending ownership");
        }
        if !has_pending {
            if receipt.status == ReceiptStatus::Aborted {
                return self.fault(state, "credit receipt claims a retired batch was dropped");
            }
            let overlaps_pending = state
                .pending
                .range(..=receipt.last_sequence)
                .next_back()
                .is_some_and(|(_, pending)| {
                    pending.receipt.last_sequence >= receipt.first_sequence
                });
            if overlaps_pending {
                return self.fault(state, "credit receipt overlaps pending ownership");
            }
            if receipt.last_sequence >= state.next_sequence {
                return self.fault(state, "credit receipt straddles the submitted high-water");
            }
            // Retired: already settled, within the submitted high-water,
            // overlapping nothing pending. An idempotent no-op — only an exact
            // pending match ever releases capacity.
            return Ok(());
        }
        if receipt.status == ReceiptStatus::Aborted {
            state.is_aborted = true;
            drop(state);
            self.available.notify_waiters();
            return Err(invalid("credit receiver dropped pending ownership"));
        }
        let pending = state
            .pending
            .remove(&receipt.first_sequence)
            .ok_or_else(|| invalid("credit receipt owner disappeared"))?;
        state.used[pending.inventory.index()].subtract(pending.charge);
        drop(state);
        self.available.notify_waiters();
        Ok(())
    }

    /// Latch the window aborted and wake every waiter: an integrity fault is
    /// terminal for the direction, not a log line.
    fn fault<T>(
        &self,
        mut state: MutexGuard<'_, WindowState>,
        reason: &str,
    ) -> Result<T, CreditTransportError> {
        state.is_aborted = true;
        // The first reason names the original break.
        state.abort_reason.get_or_insert(reason.to_string());
        drop(state);
        self.available.notify_waiters();
        Err(invalid(reason))
    }

    /// The oldest pending batch's identity and exact sealed-input bytes, for a
    /// resend tick. The bytes are retained within the batch's already-charged
    /// window accounting, never on top of it.
    pub(crate) fn oldest_pending(&self) -> Option<(CreditBatchReceipt, Bytes)> {
        self.state
            .lock()
            .pending
            .first_key_value()
            .map(|(_, pending)| (pending.receipt, pending.body.clone()))
    }

    /// The oldest pending batch to re-send before this charge parks on a full
    /// window — Some only when the reserve would actually block: a full window
    /// means a receipt is missing, and the producer holding the submission
    /// custody is then the only one who can service the resend.
    pub(crate) fn due_resend_before_wait(
        &self,
        inventory: Inventory,
        charge: Charge,
    ) -> Option<(CreditBatchReceipt, Bytes)> {
        let state = self.state.lock();
        if state.is_aborted {
            return None;
        }
        if charge.fits(state.used[inventory.index()], self.limit(inventory)) {
            return None;
        }
        state
            .pending
            .first_key_value()
            .map(|(_, pending)| (pending.receipt, pending.body.clone()))
    }

    /// Count one physical retransmission of a pending batch and return the
    /// trial count, driving the capped backoff schedule. Never a lifetime
    /// cap: a batch legitimately pending behind a slow receiver must not fault
    /// on a count. A settle between the tick's read and this note reports zero
    /// — there is nothing left to resend.
    pub(crate) fn note_resend(&self, first_sequence: u64) -> Result<u32, CreditTransportError> {
        let mut state = self.state.lock();
        if state.is_aborted {
            return Err(aborted_error(&state));
        }
        let Some(pending) = state.pending.get_mut(&first_sequence) else {
            return Ok(0);
        };
        pending.resends = pending.resends.saturating_add(1);
        Ok(pending.resends)
    }

    /// The window's change notification handle: notified on submit, settle,
    /// abort, and the window's own Drop, so a Weak-holding resend ticker can
    /// park without keeping the window (or the session's Velo) alive and
    /// still wake to exit when the owning sink drops.
    pub(crate) fn changes(&self) -> Arc<Notify> {
        Arc::clone(&self.available)
    }

    /// Whether any batch is pending. Pair with [`Self::changes`] for a
    /// notification-driven wait that never idle-polls.
    pub(crate) fn has_pending(&self) -> bool {
        !self.state.lock().pending.is_empty()
    }

    /// Whether the window latched terminal. The ticker's exit condition when
    /// nothing is left pending.
    pub(crate) fn is_aborted(&self) -> bool {
        self.state.lock().is_aborted
    }

    /// Park until the window latches aborted: an integrity fault cuts a
    /// resend's backoff sleep short instead of surfacing one capped interval
    /// late.
    pub(crate) async fn wait_for_abort(&self) {
        loop {
            let notified = self.available.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.state.lock().is_aborted {
                return;
            }
            notified.await;
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn census(&self) -> ([Charge; 2], usize) {
        let state = self.state.lock();
        (state.used, state.pending.len())
    }
}

impl Drop for FlowWindow {
    fn drop(&mut self) {
        // Wake a parked resend ticker (it holds only a Weak window plus a
        // cloned notification handle) so it observes the drop and exits
        // instead of leaking the task for the runtime's lifetime.
        self.available.notify_waiters();
    }
}

pub(crate) struct FlowReservation {
    owner: Arc<FlowWindow>,
    inventory: Inventory,
    charge: Charge,
    is_submitted: bool,
}

impl FlowReservation {
    /// Transfer custody before the first potentially ambiguous network effect.
    /// Once this succeeds, dropping a send/reply future cannot return capacity.
    /// Reserved capacity does not bypass the same contiguous sequence authority.
    /// The batch's exact sealed-input bytes are retained with the pending entry
    /// — within its already-charged bytes — so a resend re-seals identical
    /// content under a fresh MAC sequence.
    pub(crate) fn submit(
        mut self,
        receipt: CreditBatchReceipt,
        body: Bytes,
    ) -> Result<(), CreditTransportError> {
        receipt
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        if receipt.session_id != self.owner.session_id
            || receipt.worker_group_id != self.owner.group
            || receipt.direction != self.owner.direction
            // Receipt items are sequenced frames; the encoder-derived charge
            // counts authority (a Grant frame may carry several credits).
            || receipt.items > self.charge.items
            || receipt.sealed_bytes != self.charge.bytes
            || receipt.status != ReceiptStatus::Dequeued
        {
            return Err(invalid("credit submission differs from reserved ownership"));
        }
        let next = receipt
            .last_sequence
            .checked_add(1)
            .ok_or_else(|| invalid("credit transport sequence exhausted"))?;
        let mut state = self.owner.state.lock();
        if state.is_aborted || receipt.first_sequence != state.next_sequence {
            return Err(invalid("credit submission is aborted or not contiguous"));
        }
        state.pending.insert(
            receipt.first_sequence,
            Pending {
                receipt,
                inventory: self.inventory,
                charge: self.charge,
                body,
                resends: 0,
            },
        );
        state.next_sequence = next;
        drop(state);
        // Wake the resend ticker: it parks on this notification while no batch
        // is pending, so every submission must announce itself.
        self.owner.available.notify_waiters();
        self.is_submitted = true;
        Ok(())
    }
}

impl Drop for FlowReservation {
    fn drop(&mut self) {
        if !self.is_submitted {
            self.owner.state.lock().used[self.inventory.index()].subtract(self.charge);
            self.owner.available.notify_waiters();
        }
    }
}

struct DequeueState {
    remaining: u32,
    issued: u32,
    receipt: CreditBatchReceipt,
    reply: Option<oneshot::Sender<CreditBatchReceipt>>,
}

/// One fixed completion cell per accepted batch, never one receipt task per item.
#[derive(Clone)]
pub(crate) struct BatchDequeue(Arc<Mutex<DequeueState>>);

impl BatchDequeue {
    pub(crate) fn new(
        receipt: CreditBatchReceipt,
    ) -> Result<(Self, oneshot::Receiver<CreditBatchReceipt>), CreditTransportError> {
        receipt
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        if receipt.status != ReceiptStatus::Dequeued {
            return Err(invalid("credit ingress starts with an aborted receipt"));
        }
        let (reply, receive) = oneshot::channel();
        Ok((
            Self(Arc::new(Mutex::new(DequeueState {
                remaining: receipt.items,
                issued: 0,
                receipt,
                reply: Some(reply),
            }))),
            receive,
        ))
    }

    pub(crate) fn ticket(&self) -> Result<DequeueTicket, CreditTransportError> {
        let mut state = self.0.lock();
        if state.issued == state.receipt.items {
            return Err(invalid(
                "credit batch created more dequeue tickets than items",
            ));
        }
        state.issued += 1;
        Ok(DequeueTicket {
            batch: self.clone(),
            is_transferred: false,
        })
    }
}

/// Move with the queued frame. Explicit transfer is success; dropping an unread
/// frame or a closed receiver is abort, never a synthetic dequeue acknowledgement.
pub(crate) struct DequeueTicket {
    batch: BatchDequeue,
    is_transferred: bool,
}

impl DequeueTicket {
    pub(crate) fn transferred(mut self) {
        self.is_transferred = true;
        let mut state = self.batch.0.lock();
        state.remaining -= 1;
        if state.remaining == 0
            && let Some(reply) = state.reply.take()
        {
            let _ = reply.send(state.receipt);
        }
    }
}

impl Drop for DequeueTicket {
    fn drop(&mut self) {
        if !self.is_transferred {
            let mut state = self.batch.0.lock();
            state.receipt.status = ReceiptStatus::Aborted;
            if let Some(reply) = state.reply.take() {
                let _ = reply.send(state.receipt);
            }
        }
    }
}

/// What one decoded batch may do, decided before its forwarding begins.
pub(crate) enum GateVerdict {
    /// Forward the batch, call [`IngressGate::settle`] — releasing the charge
    /// BEFORE the receipt can reach the sender — then emit the receipt.
    Admit,
    /// The batch's range was already admitted: forward nothing and mint
    /// nothing. `Some` re-answers with a receipt, `None` drops silently.
    Duplicate(Option<CreditBatchReceipt>),
    /// Terminal integrity violation: the run fails with this diagnostic. A
    /// violating batch was never legitimately submitted, so nothing fabricates
    /// a receipt for it and no sender window strands silently.
    Terminal(String),
}

/// Receiver-side admission for one granted (session, member, direction): the
/// grant's per-message caps, per-inventory-class window capacity, and the
/// contiguous per-direction sequence authority, enforced after authentication
/// and decode but before any decoded frame is retained or its forwarding
/// parks.
///
/// The sender's own window already bounds an honest peer's outstanding work,
/// so the gate's capacity check can only fire on a peer that violated its
/// grant — which is terminal by name, never a silent stall. Reserved capacity
/// is never permission to overtake the shared ordered stream: the sequence
/// authority is per direction, the capacity per inventory class.
///
/// Receipt ownership is exact, never assumed: every admitted batch lives in
/// the per-class admitted-unsettled map until its own exactly-once settle.
/// Post-base covered ranges are contiguous deliveries; pre-base ranges are
/// predecessor replays and use the separate bounded settled-replay map, so an
/// unseen old batch is delivered rather than falsely acknowledged. A covered
/// post-base retry re-answers its own decoded identity: the sender releases
/// capacity only for an exact pending match, so retaining every settled body
/// would cost unbounded memory without strengthening that ownership check. No
/// evicting recent-N cache can strand a pending batch. Under the
/// retry-or-terminal emission rule, a receipt that could not be delivered
/// faults the direction by name instead of silently stranding.
/// A member without an admitted grant builds no gate at all: that path stays
/// honestly unbounded and claims nothing.
pub(crate) struct IngressGate {
    session_id: [u8; 16],
    group: u32,
    direction: FlowDirection,
    budget: DirectionBudget,
    /// Authenticated next new sequence when this process started. Older ranges
    /// are predecessor replays, never assumed to have been delivered here.
    sequence_base: u64,
    state: Mutex<IngressGateState>,
}

struct IngressGateState {
    /// Next first_sequence this direction accepts. One ordered stream: both
    /// inventory classes draw from the same per-direction sequence.
    expected_next: u64,
    /// Admitted but not yet settled batch identities AND their logical
    /// authority charges, per inventory class, keyed by first sequence.
    /// Bounded by the class's message window. This is the actual outstanding
    /// set: anything not here was fully settled.
    admitted: [BTreeMap<u64, (CreditBatchReceipt, Charge)>; 2],
    /// Pre-base ranges actually dequeued by THIS process. The map is bounded by
    /// the granted message window: an honest predecessor can have no more than
    /// that many pending batches for its successor to replay.
    settled_replays: BTreeMap<u64, CreditBatchReceipt>,
    /// The charges those maps hold, per class.
    charges: [Charge; 2],
    /// The latched terminal violation: once the stream is known-broken (a lost
    /// batch's receipt can never be fabricated), every later batch faults the
    /// same way.
    terminal: Option<String>,
}

impl IngressGateState {
    fn latch(&mut self, reason: String) -> GateVerdict {
        self.terminal = Some(reason.clone());
        GateVerdict::Terminal(reason)
    }
}

impl IngressGate {
    pub(crate) fn new(
        session_id: [u8; 16],
        group: u32,
        direction: FlowDirection,
        budget: DirectionBudget,
        sequence_base: u64,
    ) -> Result<Self, CreditTransportError> {
        budget
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        Ok(Self {
            session_id,
            group,
            direction,
            budget,
            sequence_base,
            state: Mutex::new(IngressGateState {
                expected_next: sequence_base,
                admitted: [BTreeMap::new(), BTreeMap::new()],
                settled_replays: BTreeMap::new(),
                charges: [Charge::default(); 2],
                terminal: None,
            }),
        })
    }

    fn limit(&self, inventory: Inventory) -> WindowBudget {
        match inventory {
            Inventory::Ordinary => self.budget.ordinary,
            Inventory::Reserved => self.budget.reserved,
        }
    }

    /// Evaluate one decoded batch's exact receipt identity before its
    /// forwarding begins. The identity comes from the receiver's own decode of
    /// the actual final bytes, so sender and receiver cannot disagree about
    /// the batch. `charge_items` is the batch's LOGICAL authority weight (a
    /// Grant's record count per frame, one otherwise) — the unit the granted
    /// window's item budget is in; the receipt's `items` field stays the frame
    /// count for the sequence identity. No lock survives this call; no part of
    /// it awaits.
    pub(crate) fn evaluate(
        &self,
        receipt: &CreditBatchReceipt,
        inventory: Inventory,
        charge_items: u32,
    ) -> GateVerdict {
        let mut state = self.state.lock();
        if let Some(reason) = &state.terminal {
            return GateVerdict::Terminal(reason.clone());
        }
        if let Err(error) = receipt.validate() {
            return state.latch(format!(
                "credit {:?} batch identity is invalid: {error}",
                self.direction
            ));
        }
        // The gate binds exactly one admitted session/member/direction: an
        // identity naming anything else is an integrity fault, not a route.
        if receipt.session_id != self.session_id
            || receipt.worker_group_id != self.group
            || receipt.direction != self.direction
        {
            return state.latch(format!(
                "credit {:?} batch does not belong to this admitted session and member",
                self.direction
            ));
        }
        if charge_items > self.budget.max_batch_items
            || receipt.sealed_bytes > u64::from(self.budget.max_message_bytes)
        {
            return state.latch(format!(
                "credit {:?} batch of {} authority item(s)/{} sealed byte(s) exceeds the admitted grant",
                self.direction, charge_items, receipt.sealed_bytes
            ));
        }
        // Overlap authority over BOTH classes' admitted-but-unsettled ranges
        // (one ordered stream, so interval overlap crosses classes): an exact
        // in-flight match is a duplicate whose original receipt is on its way;
        // ANY other intersection — an unaligned sub-range, a coalesced span, or
        // same-range different content — is fabricated and faults terminal.
        let overlap = state.admitted.iter().find_map(|entries| {
            // Contiguous non-overlapping admitted ranges: the one entry with
            // the greatest first <= this batch's last is the only possible
            // intersection on this class's map.
            entries
                .range(..=receipt.last_sequence)
                .next_back()
                .filter(|(_, (admitted, _))| admitted.last_sequence >= receipt.first_sequence)
                .map(|(_, (admitted, _))| *admitted)
        });
        if let Some(admitted) = overlap {
            if admitted.same_batch(receipt) {
                return GateVerdict::Duplicate(None);
            }
            return state.latch(format!(
                "credit {:?} batch [{}, {}] overlaps an admitted but unsettled batch",
                self.direction, receipt.first_sequence, receipt.last_sequence
            ));
        }
        let is_replay = receipt.last_sequence < self.sequence_base;
        if is_replay {
            // The resume base says nothing about predecessor delivery. Admit an
            // unseen old range as an actual replay; only a range THIS process
            // already settled may be re-answered without another delivery.
            let settled = state
                .settled_replays
                .range(..=receipt.last_sequence)
                .next_back()
                .filter(|(_, settled)| settled.last_sequence >= receipt.first_sequence)
                .map(|(_, settled)| *settled);
            if let Some(settled) = settled {
                if settled.same_batch(receipt) {
                    return GateVerdict::Duplicate(Some(CreditBatchReceipt {
                        status: ReceiptStatus::Dequeued,
                        ..*receipt
                    }));
                }
                return state.latch(format!(
                    "credit {:?} batch [{}, {}] overlaps a settled successor replay",
                    self.direction, receipt.first_sequence, receipt.last_sequence
                ));
            }
            if state.settled_replays.len() >= self.queue_capacity() {
                return state.latch(format!(
                    "credit {:?} successor replay exceeds the granted replay window",
                    self.direction
                ));
            }
        } else {
            if receipt.first_sequence < self.sequence_base {
                return state.latch(format!(
                    "credit {:?} batch straddles the successor sequence base {}",
                    self.direction, self.sequence_base
                ));
            }
            // Every post-base range below the high-water and outside the
            // admitted set is covered by batches this process settled. Re-answer
            // the decoded identity itself: an exact pending match is the only way
            // the sender can release capacity; a retired or equivocated body is a
            // no-op.
            if receipt.last_sequence < state.expected_next {
                return GateVerdict::Duplicate(Some(CreditBatchReceipt {
                    status: ReceiptStatus::Dequeued,
                    ..*receipt
                }));
            }
            if receipt.first_sequence != state.expected_next {
                let expected_next = state.expected_next;
                return state.latch(format!(
                    "credit {:?} batch sequence gap: expected first sequence {}, got {}",
                    self.direction, expected_next, receipt.first_sequence
                ));
            }
        }
        let charge = Charge {
            items: charge_items,
            bytes: receipt.sealed_bytes,
            messages: 1,
        };
        if !charge.fits(state.charges[inventory.index()], self.limit(inventory)) {
            return state.latch(format!(
                "credit {:?} batch exceeds the admitted {inventory:?} window",
                self.direction
            ));
        }
        let next = if is_replay {
            state.expected_next
        } else {
            let Some(next) = receipt.last_sequence.checked_add(1) else {
                return state.latch(format!(
                    "credit {:?} batch exhausts the sequence space",
                    self.direction
                ));
            };
            next
        };
        state.admitted[inventory.index()].insert(receipt.first_sequence, (*receipt, charge));
        state.charges[inventory.index()].add(charge);
        state.expected_next = next;
        GateVerdict::Admit
    }

    /// Release one admitted batch's charge exactly once. The caller settles
    /// only a batch this gate admitted and only once — a settle naming an
    /// unknown, mismatched, or repeated admission is a no-op, so capacity can
    /// never underflow or be minted twice. Called BEFORE the receipt is
    /// emitted: the forwarded batch's ownership has already transferred, so
    /// the sender's next batch must never meet a charge its receipt already
    /// cleared. An aborted forward (the consumer lane is gone) also latches
    /// the direction terminal: nothing further can be consumed, so later
    /// batches fault by name instead of piling up behind a dead lane.
    pub(crate) fn settle(&self, receipt: &CreditBatchReceipt, inventory: Inventory) {
        let mut state = self.state.lock();
        let index = inventory.index();
        let matches = state.admitted[index]
            .get(&receipt.first_sequence)
            .is_some_and(|(admitted, _)| admitted.same_batch(receipt));
        if !matches {
            // A settle naming the OTHER class's admitted batch strands the
            // charge in the class that actually holds it: that is a caller
            // bug, so it latches terminal rather than passing silently. An
            // unknown or repeated settle stays a no-op.
            let other = match inventory {
                Inventory::Ordinary => Inventory::Reserved,
                Inventory::Reserved => Inventory::Ordinary,
            };
            if state.admitted[other.index()].contains_key(&receipt.first_sequence) {
                state.terminal.get_or_insert(format!(
                    "credit {:?} settle named the wrong inventory class",
                    self.direction
                ));
            }
            return;
        }
        // Release the charge recorded at admission: the receipt's items field
        // is the frame count, but the window's accounting is in the logical
        // authority items the sender charged.
        if let Some((_, charge)) = state.admitted[index].remove(&receipt.first_sequence) {
            state.charges[index].subtract(charge);
        }
        if receipt.status == ReceiptStatus::Dequeued && receipt.last_sequence < self.sequence_base {
            state
                .settled_replays
                .insert(receipt.first_sequence, *receipt);
        }
        if receipt.status == ReceiptStatus::Aborted {
            state
                .terminal
                .get_or_insert(format!("credit {:?} batch forward aborted", self.direction));
        }
    }

    /// Drain every admitted-but-unsettled batch as an Aborted receipt so the
    /// sender's window faults by name instead of retrying forever. Called when
    /// the direction latches terminal; each identity is the admitted batch's
    /// own, and the charges release with them.
    pub(crate) fn abort_pending(&self) -> Vec<CreditBatchReceipt> {
        let mut state = self.state.lock();
        let mut drained = Vec::new();
        for entries in state.admitted.iter_mut() {
            for (_, (receipt, _)) in std::mem::take(entries) {
                drained.push(CreditBatchReceipt {
                    status: ReceiptStatus::Aborted,
                    ..receipt
                });
            }
        }
        state.charges = [Charge::default(); 2];
        drained
    }

    /// Latch a terminal failure from the emission path itself (a receipt that
    /// could not be delivered after bounded retry): every later batch faults
    /// the same way instead of silently stranding. The first reason is kept —
    /// it names the original break.
    pub(crate) fn abort(&self, reason: String) {
        self.state.lock().terminal.get_or_insert(reason);
    }

    /// The staging capacity a bounded ingress queue needs so a sender honoring
    /// its grant can never fill it: the total message window.
    pub(crate) fn queue_capacity(&self) -> usize {
        (self.budget.ordinary.messages + self.budget.reserved.messages) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    #[tokio::test]
    async fn submission_custody_is_fifo_and_cancellation_preserves_the_same_sender() {
        let slot = SubmissionSlot::new(0_u64);
        let mut held = slot.clone().acquire().await.unwrap();
        *held.get_mut().unwrap() = 9;
        let mut first = Box::pin(slot.clone().acquire());
        let mut second = Box::pin(slot.clone().acquire());
        assert!(first.as_mut().now_or_never().is_none());
        assert!(second.as_mut().now_or_never().is_none());
        drop(held);
        assert!(
            second.as_mut().now_or_never().is_none(),
            "later waiter must not barge"
        );
        let mut held = first.await.unwrap();
        assert_eq!(*held.get_mut().unwrap(), 9);
        *held.get_mut().unwrap() = 10;
        drop(held);
        let mut held = second.await.unwrap();
        assert_eq!(*held.get_mut().unwrap(), 10);
        let mut cancelled = Box::pin(slot.clone().acquire());
        assert!(cancelled.as_mut().now_or_never().is_none());
        drop(cancelled);
        drop(held);
        assert_eq!(*slot.acquire().await.unwrap().get_mut().unwrap(), 10);
    }

    fn receipt(first: u64, inventory: Inventory) -> CreditBatchReceipt {
        CreditBatchReceipt {
            session_id: [1; 16],
            worker_group_id: 0,
            direction: FlowDirection::Commands,
            first_sequence: first,
            last_sequence: first + 1,
            items: 2,
            sealed_bytes: 100,
            body_digest: [if inventory == Inventory::Ordinary {
                2
            } else {
                3
            }; 32],
            status: ReceiptStatus::Dequeued,
        }
    }

    fn charge() -> Charge {
        Charge {
            items: 2,
            bytes: 100,
            messages: 1,
        }
    }

    fn window_with(messages: u32) -> Arc<FlowWindow> {
        let capacity = WindowBudget {
            items: 4,
            bytes: 200,
            messages,
        };
        FlowWindow::new(
            [1; 16],
            0,
            FlowDirection::Commands,
            DirectionBudget {
                ordinary: capacity,
                reserved: capacity,
                max_message_bytes: 100,
                max_batch_items: 2,
            },
        )
        .unwrap()
    }

    fn window() -> Arc<FlowWindow> {
        let capacity = WindowBudget {
            items: 2,
            bytes: 100,
            messages: 1,
        };
        FlowWindow::new(
            [1; 16],
            0,
            FlowDirection::Commands,
            DirectionBudget {
                ordinary: capacity,
                reserved: capacity,
                max_message_bytes: 100,
                max_batch_items: 2,
            },
        )
        .unwrap()
    }

    #[tokio::test]
    async fn normal_full_waits_and_only_the_exact_authenticated_dequeue_releases() {
        let owner = window();
        let expected = receipt(0, Inventory::Ordinary);
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(expected, Bytes::from_static(b"batch"))
            .unwrap();
        let mut waiting = Box::pin(owner.clone().reserve(Inventory::Ordinary, charge()));
        assert!(waiting.as_mut().now_or_never().is_none());
        owner.settle_authenticated(expected).unwrap();
        // A redelivered receipt for the settled batch is an idempotent no-op:
        // no pending entry matches, no overlap exists, nothing releases twice.
        owner.settle_authenticated(expected).unwrap();
        let reservation = waiting.await.unwrap();
        assert_eq!(owner.census(), ([charge(), Charge::default()], 0));
        drop(reservation);
        assert_eq!(owner.census(), ([Charge::default(); 2], 0));
    }

    /// Every integrity fault — foreign identity, content disagreeing with
    /// pending ownership, an overlap into a pending range, a straddle past the
    /// submitted high-water, a retired abort — latches the window aborted and
    /// wakes its waiters instead of passing as a debug log.
    #[tokio::test]
    async fn an_integrity_fault_latches_the_window_and_wakes_its_waiters() {
        let expected = receipt(0, Inventory::Ordinary);
        for bad in [
            CreditBatchReceipt {
                session_id: [2; 16],
                ..expected
            },
            CreditBatchReceipt {
                worker_group_id: 1,
                ..expected
            },
            CreditBatchReceipt {
                direction: FlowDirection::Events,
                ..expected
            },
            CreditBatchReceipt {
                first_sequence: 1,
                last_sequence: 2,
                ..expected
            },
            CreditBatchReceipt {
                items: 1,
                last_sequence: 0,
                ..expected
            },
            CreditBatchReceipt {
                sealed_bytes: 99,
                ..expected
            },
            CreditBatchReceipt {
                body_digest: [4; 32],
                ..expected
            },
            CreditBatchReceipt {
                status: ReceiptStatus::Aborted,
                first_sequence: 2,
                last_sequence: 3,
                ..expected
            },
        ] {
            let owner = window();
            owner
                .clone()
                .reserve(Inventory::Ordinary, charge())
                .await
                .unwrap()
                .submit(expected, Bytes::from_static(b"batch"))
                .unwrap();
            let mut waiting = Box::pin(owner.clone().reserve(Inventory::Ordinary, charge()));
            assert!(waiting.as_mut().now_or_never().is_none());
            assert!(owner.settle_authenticated(bad).is_err());
            // The fault wakes and fails a waiting reserve instead of stranding it.
            assert!(waiting.await.is_err());
        }
    }

    /// Resends are counted per pending batch to drive the capped backoff
    /// schedule — and never fault on a count: a batch legitimately pending
    /// behind a slow receiver is not a lost one. Settling between the tick's
    /// read and the note is a no-op.
    #[tokio::test]
    async fn a_resend_is_counted_for_backoff_without_a_false_terminal() {
        let owner = window();
        let expected = receipt(0, Inventory::Ordinary);
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(expected, Bytes::from_static(b"batch"))
            .unwrap();
        // The oldest pending batch is the one just submitted, carrying its
        // exact sealed-input bytes for an identical re-seal.
        let (oldest, _body) = owner.oldest_pending().unwrap();
        assert!(oldest.same_batch(&expected));
        // Any number of resends of a legitimately pending batch is fine...
        for _ in 0..32 {
            owner.note_resend(0).unwrap();
        }
        // Saturation keeps the capped backoff without overflow or a lifetime cap.
        owner.state.lock().pending.get_mut(&0).unwrap().resends = u32::MAX - 1;
        assert_eq!(owner.note_resend(0).unwrap(), u32::MAX);
        assert_eq!(owner.note_resend(0).unwrap(), u32::MAX);
        assert!(owner.oldest_pending().is_some());
        // ... and settling it ends the notes without error.
        owner.settle_authenticated(expected).unwrap();
        assert_eq!(owner.note_resend(0).unwrap(), 0);
        assert_eq!(owner.census(), ([Charge::default(); 2], 0));
    }

    /// A redelivered receipt for an already-settled batch is an idempotent
    /// no-op exactly when it cannot be confused with outstanding ownership:
    /// within the submitted high-water and overlapping no pending range. The
    /// still-pending batch keeps its charge; the duplicate refunds nothing.
    #[tokio::test]
    async fn a_retired_receipt_is_an_idempotent_nop_and_pending_overlap_still_faults() {
        let owner = window_with(2);
        let first = receipt(0, Inventory::Ordinary);
        let second = receipt(2, Inventory::Ordinary);
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(first, Bytes::from_static(b"batch"))
            .unwrap();
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(second, Bytes::from_static(b"batch"))
            .unwrap();
        // The second batch settles first (out-of-order arrival is legal;
        // identity is what matches).
        owner.settle_authenticated(second).unwrap();
        // Its redelivery is a no-op: the first batch is still pending and
        // nothing is refunded twice.
        owner.settle_authenticated(second).unwrap();
        assert_eq!(owner.census(), ([charge(), Charge::default()], 1));
        owner.settle_authenticated(first).unwrap();
        assert_eq!(owner.census(), ([Charge::default(); 2], 0));
        // Retired content disagreement is a no-op too — nothing is pending for
        // it to corrupt — but a fabricated abort over a retired range faults
        // and latches the window...
        let mismatched = CreditBatchReceipt {
            sealed_bytes: 99,
            ..first
        };
        owner.settle_authenticated(mismatched).unwrap();
        let aborted_retired = CreditBatchReceipt {
            status: ReceiptStatus::Aborted,
            ..first
        };
        assert!(owner.settle_authenticated(aborted_retired).is_err());
        // ... and a straddle past the submitted high-water faults as well.
        let future = receipt(4, Inventory::Ordinary);
        assert!(owner.settle_authenticated(future).is_err());
    }

    #[tokio::test]
    async fn reserved_progress_is_separate_but_cannot_overtake_sequence_ownership() {
        let owner = window();
        let first = receipt(0, Inventory::Ordinary);
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(first, Bytes::from_static(b"batch"))
            .unwrap();
        let reserved = owner
            .clone()
            .reserve(Inventory::Reserved, charge())
            .await
            .unwrap();
        assert!(
            reserved
                .submit(
                    receipt(4, Inventory::Reserved),
                    Bytes::from_static(b"batch")
                )
                .is_err()
        );
        assert_eq!(owner.census(), ([charge(), Charge::default()], 1));
        let last = receipt(2, Inventory::Reserved);
        owner
            .clone()
            .reserve(Inventory::Reserved, charge())
            .await
            .unwrap()
            .submit(last, Bytes::from_static(b"batch"))
            .unwrap();
        assert_eq!(owner.census(), ([charge(); 2], 2));
        owner.settle_authenticated(last).unwrap();
        assert_eq!(owner.census(), ([charge(), Charge::default()], 1));
        owner.settle_authenticated(first).unwrap();
    }

    #[tokio::test]
    async fn aborted_or_dropped_network_ownership_is_never_replenished() {
        let owner = window();
        let expected = receipt(0, Inventory::Ordinary);
        let reservation = owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap();
        drop(reservation);
        assert_eq!(owner.census(), ([Charge::default(); 2], 0));
        owner
            .clone()
            .reserve(Inventory::Ordinary, charge())
            .await
            .unwrap()
            .submit(expected, Bytes::from_static(b"batch"))
            .unwrap();
        let waiting = Box::pin(owner.clone().reserve(Inventory::Ordinary, charge()));
        drop(waiting);
        assert_eq!(owner.census(), ([charge(), Charge::default()], 1));
        assert!(
            owner
                .settle_authenticated(CreditBatchReceipt {
                    status: ReceiptStatus::Aborted,
                    ..expected
                })
                .is_err()
        );
        assert_eq!(owner.census(), ([charge(), Charge::default()], 1));
        assert!(
            owner
                .clone()
                .reserve(Inventory::Reserved, charge())
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn enqueue_is_not_dequeue_and_unread_receiver_drop_is_abort() {
        for abort in [false, true] {
            let expected = receipt(0, Inventory::Ordinary);
            let (batch, mut reply) = BatchDequeue::new(expected).unwrap();
            let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
            assert!(sender.send(batch.ticket().unwrap()).await.is_ok());
            assert!(sender.send(batch.ticket().unwrap()).await.is_ok());
            assert!(batch.ticket().is_err());
            assert!(reply.try_recv().is_err());
            receiver.recv().await.unwrap().transferred();
            assert!(reply.try_recv().is_err());
            if abort {
                drop(receiver);
            } else {
                receiver.recv().await.unwrap().transferred();
            }
            let actual = reply.await.unwrap();
            assert!(actual.same_batch(&expected));
            assert_eq!(
                actual.status,
                if abort {
                    ReceiptStatus::Aborted
                } else {
                    ReceiptStatus::Dequeued
                }
            );
        }
    }

    fn gate_at(sequence_base: u64) -> IngressGate {
        IngressGate::new(
            [1; 16],
            0,
            FlowDirection::Commands,
            DirectionBudget {
                ordinary: WindowBudget {
                    items: 2,
                    bytes: 100,
                    messages: 1,
                },
                reserved: WindowBudget {
                    items: 2,
                    bytes: 100,
                    messages: 1,
                },
                max_message_bytes: 100,
                max_batch_items: 2,
            },
            sequence_base,
        )
        .unwrap()
    }

    fn gate() -> IngressGate {
        gate_at(0)
    }

    #[test]
    fn a_resumed_gate_replays_predecessors_without_false_dequeue_or_later_gaps() {
        let gate = gate_at(2);
        let predecessor = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&predecessor, Inventory::Ordinary, predecessor.items),
            GateVerdict::Admit
        ));
        assert!(
            matches!(
                gate.evaluate(&predecessor, Inventory::Ordinary, predecessor.items),
                GateVerdict::Duplicate(None)
            ),
            "an in-flight replay is not delivered or acknowledged twice",
        );
        gate.settle(&predecessor, Inventory::Ordinary);
        let GateVerdict::Duplicate(Some(reanswered)) =
            gate.evaluate(&predecessor, Inventory::Ordinary, predecessor.items)
        else {
            panic!("only actual replay settlement permits a dequeue reanswer");
        };
        assert_eq!(reanswered.status, ReceiptStatus::Dequeued);

        let resumed = receipt(2, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&resumed, Inventory::Ordinary, resumed.items),
            GateVerdict::Admit
        ));
        gate.settle(&resumed, Inventory::Ordinary);
        let straddling = CreditBatchReceipt {
            first_sequence: 1,
            last_sequence: 2,
            ..receipt(1, Inventory::Ordinary)
        };
        assert!(matches!(
            gate.evaluate(&straddling, Inventory::Ordinary, straddling.items),
            GateVerdict::Terminal(_)
        ));
        let gap = receipt(5, Inventory::Ordinary);
        assert!(matches!(
            gate_at(2).evaluate(&gap, Inventory::Ordinary, gap.items),
            GateVerdict::Terminal(_)
        ));
    }

    #[test]
    fn successor_replay_history_is_bounded_by_the_granted_message_window() {
        let gate = gate_at(6);
        for (first, inventory) in [(0, Inventory::Ordinary), (2, Inventory::Reserved)] {
            let replay = receipt(first, inventory);
            assert!(matches!(
                gate.evaluate(&replay, inventory, replay.items),
                GateVerdict::Admit
            ));
            gate.settle(&replay, inventory);
        }
        let excessive = receipt(4, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&excessive, Inventory::Ordinary, excessive.items),
            GateVerdict::Terminal(_)
        ));
    }

    #[test]
    fn an_in_grant_batch_admits_then_settles_and_a_duplicate_reanswers() {
        let gate = gate();
        let batch = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&batch, Inventory::Ordinary, batch.items),
            GateVerdict::Admit
        ));
        let next = receipt(2, Inventory::Reserved);
        assert!(matches!(
            gate.evaluate(&next, Inventory::Reserved, next.items),
            GateVerdict::Admit
        ));
        gate.settle(&batch, Inventory::Ordinary);
        // Re-answering the settled batch forwards nothing and mints nothing:
        // the re-answer carries the batch's own decoded identity.
        let GateVerdict::Duplicate(Some(retained)) =
            gate.evaluate(&batch, Inventory::Ordinary, batch.items)
        else {
            panic!("a settled batch is a duplicate, never a re-admission");
        };
        assert!(retained.same_batch(&batch));
    }

    #[test]
    fn settled_postbase_duplicates_do_not_require_retained_receipts() {
        let gate = gate();
        for first in (0..12).step_by(2) {
            let batch = receipt(first, Inventory::Ordinary);
            assert!(matches!(
                gate.evaluate(&batch, Inventory::Ordinary, batch.items),
                GateVerdict::Admit
            ));
            gate.settle(&batch, Inventory::Ordinary);
            let decoded_retry = CreditBatchReceipt {
                body_digest: [first as u8 + 1; 32],
                ..batch
            };
            let GateVerdict::Duplicate(Some(reanswered)) =
                gate.evaluate(&decoded_retry, Inventory::Ordinary, decoded_retry.items)
            else {
                panic!("a covered retry must not require settled receipt history");
            };
            assert_eq!(reanswered.body_digest, decoded_retry.body_digest);
        }
    }

    /// The handler settles before emitting the receipt, so the sender's next
    /// contiguous batch — already allowed once its receipt cleared the sender
    /// window — never meets the stale receiver-side charge.
    #[test]
    fn a_settled_charge_releases_before_the_receipt_can_trigger_the_next_batch() {
        let gate = gate();
        let first = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&first, Inventory::Ordinary, first.items),
            GateVerdict::Admit
        ));
        gate.settle(&first, Inventory::Ordinary);
        let second = receipt(2, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&second, Inventory::Ordinary, second.items),
            GateVerdict::Admit
        ));
    }

    #[test]
    fn a_sequence_gap_is_terminal_and_latched() {
        let gate = gate();
        let gap = receipt(2, Inventory::Ordinary);
        let GateVerdict::Terminal(reason) = gate.evaluate(&gap, Inventory::Ordinary, gap.items)
        else {
            panic!("a non-contiguous first batch is a terminal gap");
        };
        assert!(reason.contains("gap"), "{reason}");
        // Even the missing batch itself faults after the latch: the stream is
        // known-broken and no receipt can be fabricated for it.
        assert!(matches!(
            gate.evaluate(
                &receipt(0, Inventory::Ordinary),
                Inventory::Ordinary,
                receipt(0, Inventory::Ordinary).items
            ),
            GateVerdict::Terminal(_)
        ));
    }

    #[test]
    fn over_grant_dimensions_are_terminal_before_any_state_moves() {
        let oversized = CreditBatchReceipt {
            items: 3,
            last_sequence: 2,
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate().evaluate(&oversized, Inventory::Ordinary, oversized.items),
            GateVerdict::Terminal(_)
        ));
        let over_bytes = CreditBatchReceipt {
            sealed_bytes: 101,
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate().evaluate(&over_bytes, Inventory::Ordinary, over_bytes.items),
            GateVerdict::Terminal(_)
        ));
    }

    #[test]
    fn a_batch_identity_outside_the_bound_session_is_terminal() {
        let foreign_session = CreditBatchReceipt {
            session_id: [2; 16],
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate().evaluate(&foreign_session, Inventory::Ordinary, foreign_session.items),
            GateVerdict::Terminal(_)
        ));
        let foreign_group = CreditBatchReceipt {
            worker_group_id: 1,
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate().evaluate(&foreign_group, Inventory::Ordinary, foreign_group.items),
            GateVerdict::Terminal(_)
        ));
    }

    #[test]
    fn a_full_inventory_class_is_terminal_but_reserved_still_progresses() {
        let gate = gate();
        let first = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&first, Inventory::Ordinary, first.items),
            GateVerdict::Admit
        ));
        // Reserved capacity is separate headroom on the same ordered stream,
        // never permission to overtake it: the contiguous reserved batch
        // admits while the ordinary window is full.
        let reserved = receipt(2, Inventory::Reserved);
        assert!(matches!(
            gate.evaluate(&reserved, Inventory::Reserved, reserved.items),
            GateVerdict::Admit
        ));
        // A second unreceipted ordinary message exceeds the one-message
        // ordinary window — something only a peer violating its own grant can
        // produce, so the direction faults by name.
        let third = receipt(4, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&third, Inventory::Ordinary, third.items),
            GateVerdict::Terminal(_)
        ));
    }

    /// A settled-range duplicate re-answers with its OWN decoded identity — no
    /// settled-history cache is consulted, so nothing can be evicted and no
    /// pending batch can strand. An equivocated duplicate (same range, other
    /// content) re-answers only its own content: it cannot match pending
    /// ownership, and a retired range is an idempotent no-op at the sender.
    /// Capacity is never minted either way.
    #[test]
    fn a_covered_settled_range_reanswers_its_own_identity_without_retained_history() {
        let gate = gate();
        let first = receipt(0, Inventory::Ordinary);
        let second = receipt(2, Inventory::Ordinary);
        let third = receipt(4, Inventory::Reserved);
        for (batch, inventory) in [
            (&first, Inventory::Ordinary),
            (&second, Inventory::Ordinary),
            (&third, Inventory::Reserved),
        ] {
            assert!(matches!(
                gate.evaluate(batch, inventory, batch.items),
                GateVerdict::Admit
            ));
            gate.settle(batch, inventory);
        }
        // Every settled duplicate re-answers, however often — the answer is
        // derived from the batch itself, never cached.
        for (batch, inventory) in [
            (&first, Inventory::Ordinary),
            (&second, Inventory::Ordinary),
            (&third, Inventory::Reserved),
        ] {
            assert!(matches!(
                gate.evaluate(batch, inventory, batch.items),
                GateVerdict::Duplicate(Some(_))
            ));
        }
        let equivocated = CreditBatchReceipt {
            body_digest: [9; 32],
            ..first
        };
        let GateVerdict::Duplicate(Some(reanswered)) =
            gate.evaluate(&equivocated, Inventory::Ordinary, equivocated.items)
        else {
            panic!("an equivocated duplicate re-answers its own content for the sender to reject");
        };
        assert_eq!(reanswered.body_digest, [9; 32]);
    }

    /// An exact duplicate of a batch still being forwarded drops silently —
    /// the original's receipt is on its way — but the same range with
    /// different content is equivocation against an unsettled batch and faults
    /// terminal, never a false dequeue.
    #[test]
    fn an_in_flight_duplicate_drops_only_when_identical() {
        let gate = gate();
        let batch = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&batch, Inventory::Ordinary, batch.items),
            GateVerdict::Admit
        ));
        assert!(matches!(
            gate.evaluate(&batch, Inventory::Ordinary, batch.items),
            GateVerdict::Duplicate(None)
        ));
        let equivocated = CreditBatchReceipt {
            body_digest: [9; 32],
            ..batch
        };
        assert!(matches!(
            gate.evaluate(&equivocated, Inventory::Ordinary, equivocated.items),
            GateVerdict::Terminal(_)
        ));
    }

    /// An unaligned sub-range of an unsettled batch is fabricated overlap: it
    /// must fault terminal, never be re-answered as if it had dequeued.
    #[test]
    fn an_unaligned_overlap_with_an_unsettled_batch_is_terminal() {
        let gate = gate();
        let batch = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&batch, Inventory::Ordinary, batch.items),
            GateVerdict::Admit
        ));
        let unaligned = CreditBatchReceipt {
            first_sequence: 1,
            last_sequence: 1,
            items: 1,
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate.evaluate(&unaligned, Inventory::Ordinary, unaligned.items),
            GateVerdict::Terminal(_)
        ));
    }

    /// A span coalescing two unsettled batches' ranges faults terminal against
    /// the first one it intersects — across classes, since the sequence stream
    /// is shared.
    #[test]
    fn a_coalesced_range_over_unsettled_batches_is_terminal() {
        let gate = gate();
        let ordinary = CreditBatchReceipt {
            last_sequence: 0,
            items: 1,
            ..receipt(0, Inventory::Ordinary)
        };
        let reserved = CreditBatchReceipt {
            first_sequence: 1,
            last_sequence: 1,
            items: 1,
            ..receipt(1, Inventory::Reserved)
        };
        assert!(matches!(
            gate.evaluate(&ordinary, Inventory::Ordinary, ordinary.items),
            GateVerdict::Admit
        ));
        assert!(matches!(
            gate.evaluate(&reserved, Inventory::Reserved, reserved.items),
            GateVerdict::Admit
        ));
        // A batch claiming the combined [0, 1] range overlaps both.
        assert!(matches!(
            gate.evaluate(
                &receipt(0, Inventory::Ordinary),
                Inventory::Ordinary,
                receipt(0, Inventory::Ordinary).items
            ),
            GateVerdict::Terminal(_)
        ));
    }

    /// A settle naming the class that does NOT hold the batch strands the
    /// charge in the class that does: that caller bug latches terminal rather
    /// than passing silently.
    #[test]
    fn a_settle_in_the_wrong_class_is_terminal_caller_bug() {
        let gate = gate();
        let batch = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&batch, Inventory::Ordinary, batch.items),
            GateVerdict::Admit
        ));
        gate.settle(&batch, Inventory::Reserved);
        assert!(matches!(
            gate.evaluate(
                &receipt(2, Inventory::Ordinary),
                Inventory::Ordinary,
                receipt(2, Inventory::Ordinary).items
            ),
            GateVerdict::Terminal(_)
        ));
    }

    /// Settle is exactly-once per admitted batch: a repeated or unknown settle
    /// changes nothing, so the one-message window still bounds the next
    /// unreceipted ordinary batch.
    #[test]
    fn an_unknown_or_repeated_settle_never_underflows_or_refunds() {
        let gate = gate();
        let first = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&first, Inventory::Ordinary, first.items),
            GateVerdict::Admit
        ));
        gate.settle(&first, Inventory::Ordinary);
        gate.settle(&first, Inventory::Ordinary);
        let never_admitted = CreditBatchReceipt {
            body_digest: [9; 32],
            ..receipt(0, Inventory::Reserved)
        };
        gate.settle(&never_admitted, Inventory::Reserved);
        let second = receipt(2, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&second, Inventory::Ordinary, second.items),
            GateVerdict::Admit
        ));
        let third = receipt(4, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&third, Inventory::Ordinary, third.items),
            GateVerdict::Terminal(_)
        ));
    }

    /// An aborted forward settles exactly once, then latches: the consumer
    /// lane is gone, so later batches — duplicate or new — fault by name
    /// instead of piling up behind a dead lane.
    #[test]
    fn an_aborted_settle_releases_once_then_latches_terminal() {
        let gate = gate();
        let admitted = receipt(0, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&admitted, Inventory::Ordinary, admitted.items),
            GateVerdict::Admit
        ));
        let aborted = CreditBatchReceipt {
            status: ReceiptStatus::Aborted,
            ..admitted
        };
        gate.settle(&aborted, Inventory::Ordinary);
        // A repeated settle is a no-op even across the latch...
        gate.settle(&aborted, Inventory::Ordinary);
        // ...and every later batch faults terminal.
        assert!(matches!(
            gate.evaluate(&admitted, Inventory::Ordinary, admitted.items),
            GateVerdict::Terminal(_)
        ));
        let next = receipt(2, Inventory::Ordinary);
        assert!(matches!(
            gate.evaluate(&next, Inventory::Ordinary, next.items),
            GateVerdict::Terminal(_)
        ));
    }

    /// A range at the u64 edge faults terminal through the comparison path —
    /// never a wrapped or panicking advance.
    #[test]
    fn a_sequence_range_at_the_u64_edge_is_terminal_not_wrapped() {
        let gate = gate();
        let edge = CreditBatchReceipt {
            first_sequence: u64::MAX - 1,
            last_sequence: u64::MAX,
            ..receipt(0, Inventory::Ordinary)
        };
        assert!(matches!(
            gate.evaluate(&edge, Inventory::Ordinary, edge.items),
            GateVerdict::Terminal(_)
        ));
    }
}
