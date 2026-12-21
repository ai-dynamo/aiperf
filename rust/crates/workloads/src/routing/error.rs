// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router state-machine error type.

use thiserror::Error;

use crate::routing::ids::{CorrelationId, CreditId, WorkerId};

/// Errors raised by [`crate::routing::state::RouterState`] and [`crate::routing::transitions`].
///
/// The first group describes container-level misuse (unknown or duplicate
/// keys); the remainder are transition-policy rejections.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RouterError {
    /// A mutation referenced a worker that was never registered (or was
    /// already removed by worker-loss handling).
    #[error("worker {0} is not registered")]
    UnknownWorker(WorkerId),

    /// `register_worker` was called twice for the same identity without an
    /// intervening removal.
    #[error("worker {0} is already registered")]
    DuplicateWorker(WorkerId),

    /// `dispatch_credit` was called with a credit id already active on the
    /// target worker.
    #[error("credit {1:?} is already active on worker {0}")]
    DuplicateCredit(WorkerId, CreditId),

    /// A sticky lookup/refcount/eviction mutation referenced a root that has
    /// no binding.
    #[error("unknown sticky root {0}")]
    UnknownStickyRoot(CorrelationId),

    /// `bind_sticky_root` was called for a root that already has a live
    /// binding.
    #[error("sticky root {0} is already bound")]
    DuplicateStickyRoot(CorrelationId),

    /// A route request's correlation id was absent/empty. Rejected before
    /// any state mutation.
    #[error("x_correlation_id must be set and non-empty")]
    EmptyCorrelationId,

    /// A route request's identity was self-contradictory: either the
    /// parent correlation id was present-but-empty, or it equaled the
    /// credit's own correlation id (a DAG child cannot be its own parent).
    /// Rejected before any state mutation.
    #[error("correlation id {0} has an inconsistent parent correlation id")]
    InconsistentCorrelation(CorrelationId),

    /// Least-loaded selection was attempted with no dispatchable worker
    /// registered, mirroring Python's "No workers available for routing".
    #[error("no dispatchable workers available for routing")]
    NoDispatchableWorkers,

    /// A pinned route or sticky continuation named a registered worker that
    /// is not currently dispatchable (it is draining). The pin is not relaxed
    /// to another worker; the caller decides whether to wait or fail.
    #[error("pinned worker {0} is registered but not dispatchable")]
    PinnedWorkerUndispatchable(Box<WorkerId>),

    /// A pinned route's session already holds a live sticky binding to a
    /// different worker, so honoring either placement would silently break
    /// the other.
    #[error(transparent)]
    PinnedPlacementConflict(Box<PinnedPlacementConflict>),
}

/// A pinned route's session already holds a live sticky binding to a
/// different worker, so honoring either placement would silently break the
/// other. Boxed inside [`RouterError::PinnedPlacementConflict`] so the error
/// enum stays small enough for the workspace's `result_large_err` policy.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[error("credit for {correlation_id} is pinned to {pinned} but its session is bound to {bound}")]
pub struct PinnedPlacementConflict {
    /// Routing key whose sticky binding disagrees with the pin.
    pub correlation_id: CorrelationId,
    /// Worker the caller pinned the credit to.
    pub pinned: WorkerId,
    /// Worker the live sticky binding names.
    pub bound: WorkerId,
}
