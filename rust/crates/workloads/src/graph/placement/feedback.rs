// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Placement feedback: how a whole-trace worker pool reaches the graph
//! crate's router-backed load accounting.
//!
//! A pool decides nothing about worker selection itself. It asks
//! [`PlacementFeedback::reserve`] for a worker, holds the returned
//! [`PlacementReservation`] for the trace's whole execution, and reports worker
//! loss and dispatchability changes back. The reservation releases its load
//! when dropped, so every exit — completion, an error return, a failed enqueue,
//! a worker-loss branch that already reclaimed it, or the placement future
//! being cancelled outright — returns the worker's load to its true in-flight
//! count without a manual settle call site.

use crate::graph::errors::TraceError;
use crate::graph::placement::GraphPlacementError;
use crate::graph::trace_router::{TracePlacementTicket, TraceRouter};

/// Load-accounting feedback for a whole-trace worker pool.
///
/// Every method takes `&self` and completes synchronously, so a pool may hold
/// a reservation across `.await` points without holding any borrow of the
/// accounting state.
pub trait PlacementFeedback {
    /// Select a worker for one whole trace and count it as that worker's load
    /// until the returned reservation drops.
    fn reserve(&self, trace_id: &str) -> Result<PlacementReservation<'_>, TraceError>;

    /// Remove a worker that cannot accept traces, reclaiming every
    /// reservation it still owned. Returns `None` for an unknown worker index.
    fn worker_lost(&self, worker_index: usize) -> Option<WorkerLossSummary>;

    /// Include or exclude a worker from selection without disturbing its
    /// reservations. A worker already lost stays lost.
    fn set_dispatchable(&self, worker_index: usize, dispatchable: bool);

    /// Reservations currently counted as load on a worker.
    fn active_reservations(&self, worker_index: usize) -> usize;

    /// Whether a worker is still registered for selection bookkeeping.
    fn is_registered(&self, worker_index: usize) -> bool;
}

/// Router-backed feedback for `worker_count` placement workers, indexed
/// `0..worker_count`, applying `aiperf-routing`'s Python-parity least-loaded
/// selection.
pub fn trace_router_feedback(
    worker_count: usize,
) -> Result<Box<dyn PlacementFeedback + Send>, GraphPlacementError> {
    Ok(Box::new(TraceRouter::new(worker_count)?))
}

/// What a worker loss reclaimed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkerLossSummary {
    /// Whether the loss should be logged as anomalous: the worker still owned
    /// work outside a cancellation drain or end-of-run teardown.
    pub anomalous: bool,
    /// In-flight traces whose reservations the loss reclaimed.
    pub orphaned_traces: usize,
}

/// A placed trace's reservation, released when this value drops.
///
/// Release is idempotent and safe after the worker was lost, so dropping is
/// correct on every path.
pub struct PlacementReservation<'a> {
    pub(crate) router: &'a TraceRouter,
    pub(crate) ticket: TracePlacementTicket,
}

impl PlacementReservation<'_> {
    /// Placement worker index this trace was routed to.
    pub fn worker_index(&self) -> usize {
        self.ticket.worker_index
    }
}

impl Drop for PlacementReservation<'_> {
    fn drop(&mut self) {
        self.router.settle(self.ticket);
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;

    fn active(feedback: &dyn PlacementFeedback, workers: usize) -> usize {
        (0..workers)
            .map(|worker| feedback.active_reservations(worker))
            .sum()
    }

    #[test]
    fn a_dropped_reservation_releases_its_load() {
        let feedback = trace_router_feedback(2).unwrap();
        let reservation = feedback.reserve("trace-a").unwrap();
        let worker = reservation.worker_index();
        assert_eq!(feedback.active_reservations(worker), 1);
        drop(reservation);
        assert_eq!(feedback.active_reservations(worker), 0);
    }

    /// A reservation held across an `.await` is released when the owning
    /// future is dropped mid-flight, which is how a cancelled placement
    /// returns its load without a manual settle.
    #[test]
    fn a_cancelled_future_holding_a_reservation_releases_it() {
        let feedback = trace_router_feedback(2).unwrap();
        let mut parked = Box::pin(async {
            let _reservation = feedback.reserve("parked").unwrap();
            std::future::pending::<()>().await;
        });
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(parked.as_mut().poll(&mut cx).is_pending());
        assert_eq!(active(feedback.as_ref(), 2), 1);
        drop(parked);
        assert_eq!(active(feedback.as_ref(), 2), 0);
    }

    #[test]
    fn worker_loss_releases_all_its_reservations() {
        let feedback = trace_router_feedback(1).unwrap();
        let first = feedback.reserve("trace-a").unwrap();
        let second = feedback.reserve("trace-b").unwrap();
        assert_eq!(feedback.active_reservations(0), 2);
        let summary = feedback.worker_lost(0).unwrap();
        assert_eq!(summary.orphaned_traces, 2);
        assert!(!feedback.is_registered(0));
        assert_eq!(feedback.active_reservations(0), 0);
        // Dropping reservations the loss already reclaimed releases nothing
        // twice and does not resurrect the worker.
        drop(first);
        drop(second);
        assert_eq!(feedback.active_reservations(0), 0);
        assert!(!feedback.is_registered(0));
    }

    #[test]
    fn an_unknown_worker_loss_reports_nothing() {
        let feedback = trace_router_feedback(1).unwrap();
        assert_eq!(feedback.worker_lost(5), None);
    }

    #[test]
    fn an_undispatchable_worker_is_skipped_but_keeps_its_load() {
        let feedback = trace_router_feedback(2).unwrap();
        let held = feedback.reserve("held").unwrap();
        let busy = held.worker_index();
        feedback.set_dispatchable(1 - busy, false);
        let next = feedback.reserve("next").unwrap();
        assert_eq!(next.worker_index(), busy);
        assert_eq!(feedback.active_reservations(busy), 2);
        feedback.set_dispatchable(1 - busy, true);
        let idle = feedback.reserve("idle").unwrap();
        assert_eq!(idle.worker_index(), 1 - busy);
    }
}
