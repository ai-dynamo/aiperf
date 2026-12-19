// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen event reservations and causal prefix acknowledgement.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

use tokio::sync::Notify;
use {
    aiperf_results::playback::capture::CaptureBudget,
    aiperf_results::playback::capture::CaptureError,
    aiperf_results::playback::capture::CaptureEvent,
    aiperf_results::playback::capture::PlaybackEventCapture,
};

#[derive(Clone, Debug, thiserror::Error)]
pub enum PlaybackCaptureError {
    #[error(transparent)]
    Capture(#[from] CaptureError),
    #[error("required model-call evidence did not complete")]
    RequiredEvidence,
    #[error("playback capture reservation lifecycle is invalid")]
    InvalidLifecycle,
}

#[derive(Default)]
struct Commit {
    result: RefCell<Option<Result<(), PlaybackCaptureError>>>,
    changed: Notify,
}

impl Commit {
    fn finish(&self, result: Result<(), PlaybackCaptureError>) {
        *self.result.borrow_mut() = Some(result);
        self.changed.notify_waiters();
    }
}

pub struct CaptureReceipt(Rc<Commit>);

impl CaptureReceipt {
    pub async fn wait(&self) -> Result<(), PlaybackCaptureError> {
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.0.result.borrow().clone() {
                return result;
            }
            changed.await;
        }
    }
}

struct QueuedEvent {
    event: Option<CaptureEvent>,
    commit: Rc<Commit>,
}

#[derive(Default)]
struct OrderState {
    pending: RefCell<VecDeque<QueuedEvent>>,
    next_sequence: Cell<u64>,
    committed_sequence: Cell<u64>,
    failure: RefCell<Option<PlaybackCaptureError>>,
}

impl OrderState {
    fn fail(&self, error: PlaybackCaptureError) {
        let error = self.failure.borrow_mut().get_or_insert(error).clone();
        for queued in self.pending.borrow_mut().drain(..) {
            queued.commit.finish(Err(error.clone()));
        }
    }
}

/// Dropping an unfinished reservation poisons and wakes every dependent receipt.
pub struct ReservedModelTerminal {
    pub event: CaptureEvent,
    sequence: u64,
    order: Rc<OrderState>,
    is_completed: bool,
}

impl Drop for ReservedModelTerminal {
    fn drop(&mut self) {
        if !self.is_completed {
            self.order.fail(PlaybackCaptureError::RequiredEvidence);
        }
    }
}

#[derive(Default)]
pub struct CaptureOrder(Rc<OrderState>);

impl CaptureOrder {
    pub fn reserve(
        &self,
        event: CaptureEvent,
    ) -> Result<ReservedModelTerminal, PlaybackCaptureError> {
        self.check()?;
        let sequence = self.0.next_sequence.get();
        // Apply the existing capture budget to reservations as well as emitted
        // events; one slot is already occupied by execution_started.
        if sequence >= CaptureBudget::default().max_events.saturating_sub(1) as u64 {
            return Err(CaptureError::BudgetExhausted.into());
        }
        self.0.next_sequence.set(sequence + 1);
        self.0.pending.borrow_mut().push_back(QueuedEvent {
            event: None,
            commit: Rc::new(Commit::default()),
        });
        Ok(ReservedModelTerminal {
            event,
            sequence,
            order: self.0.clone(),
            is_completed: false,
        })
    }

    pub fn complete(
        &self,
        mut reservation: ReservedModelTerminal,
    ) -> Result<CaptureReceipt, PlaybackCaptureError> {
        self.check()?;
        if !Rc::ptr_eq(&self.0, &reservation.order) {
            return Err(PlaybackCaptureError::InvalidLifecycle);
        }
        let offset = reservation
            .sequence
            .checked_sub(self.0.committed_sequence.get())
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(PlaybackCaptureError::InvalidLifecycle)?;
        let mut pending = self.0.pending.borrow_mut();
        let slot = pending
            .get_mut(offset)
            .ok_or(PlaybackCaptureError::InvalidLifecycle)?;
        if slot.event.is_some() {
            return Err(PlaybackCaptureError::InvalidLifecycle);
        }
        // Move the real, fully populated event; no placeholder reaches capture.
        slot.event = Some(CaptureEvent {
            event_id: std::mem::take(&mut reservation.event.event_id),
            observed_ns: reservation.event.observed_ns,
            parent_event_ids: std::mem::take(&mut reservation.event.parent_event_ids),
            detail: reservation.event.detail.clone(),
        });
        let receipt = CaptureReceipt(slot.commit.clone());
        reservation.is_completed = true;
        Ok(receipt)
    }

    pub fn flush(&self, capture: &mut PlaybackEventCapture) -> Result<(), PlaybackCaptureError> {
        self.check()?;
        loop {
            let next = {
                let mut pending = self.0.pending.borrow_mut();
                if pending.front().is_some_and(|queued| queued.event.is_some()) {
                    pending.pop_front()
                } else {
                    None
                }
            };
            let Some(mut queued) = next else { break };
            let Some(event) = queued.event.take() else {
                self.0.fail(PlaybackCaptureError::InvalidLifecycle);
                return Err(PlaybackCaptureError::InvalidLifecycle);
            };
            if let Err(error) = capture.capture(event) {
                let error = PlaybackCaptureError::Capture(error);
                queued.commit.finish(Err(error.clone()));
                self.0.fail(error.clone());
                return Err(error);
            }
            self.0
                .committed_sequence
                .set(self.0.committed_sequence.get() + 1);
            queued.commit.finish(Ok(()));
        }
        Ok(())
    }

    pub fn check(&self) -> Result<(), PlaybackCaptureError> {
        self.0.failure.borrow().clone().map_or(Ok(()), Err)
    }

    pub fn ensure_drained(&self) -> Result<(), PlaybackCaptureError> {
        self.check()?;
        if !self.0.pending.borrow().is_empty() {
            return Err(PlaybackCaptureError::RequiredEvidence);
        }
        Ok(())
    }
}
