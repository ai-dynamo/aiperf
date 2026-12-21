// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict, wire-safe credit lifecycle DTOs.
//!
//! These are the payload shapes the controller and worker groups exchange
//! over `aiperf_engine::distributed`'s credit lane. This crate defines the shapes and
//! the container mutations they drive; [`crate::routing::transitions`] decides *when*
//! to emit which event.

use serde::{Deserialize, Serialize};

use crate::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};

/// A live credit reservation: the record of one in-flight dispatch on a
/// worker, keyed by [`CreditId`] within that worker's active-credit set.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CreditReservation {
    /// Worker the credit was dispatched to.
    pub worker: WorkerId,
    /// Caller-assigned credit identity, unique per worker while active.
    pub credit: CreditId,
    /// Routing key (session root or child) this credit belongs to.
    pub correlation_id: CorrelationId,
    /// Tick at which the credit was dispatched.
    pub dispatched_at: Tick,
}

/// Emitted on a worker's first-token or periodic in-flight heartbeat for a
/// credit (liveness signal; does not settle the credit).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CreditHeartbeatEvent {
    /// Worker reporting liveness.
    pub worker: WorkerId,
    /// Credit the heartbeat is reporting progress for.
    pub credit: CreditId,
    /// Tick at which the heartbeat was observed.
    pub at: Tick,
}

/// How a credit reached a terminal state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CreditReturnKind {
    /// The request completed successfully.
    Normal,
    /// The request failed on the worker.
    Failed,
    /// The request was cancelled before completion.
    Cancelled,
    /// A return arrived for a credit that was already settled.
    Duplicate,
    /// The credit was force-terminated because its owning worker was lost.
    WorkerLoss,
}

/// Emitted when a credit reaches a terminal state.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CreditReturnEvent {
    /// Worker the credit was active on.
    pub worker: WorkerId,
    /// Credit being settled.
    pub credit: CreditId,
    /// How the credit terminated.
    pub kind: CreditReturnKind,
    /// Tick at which the return was observed.
    pub at: Tick,
    /// The executing side classified the terminal as a context-length
    /// overflow. Only an agentic replay driver reads it: its single-process
    /// driver ends a member's chain on overflow, so a distributed controller
    /// must learn it from the worker that saw the response.
    #[serde(default)]
    pub context_overflow: bool,
    /// The executing side's completion-error evidence for this terminal.
    /// `Unreported` for a terminal minted without an executed response
    /// (worker loss, a lane-side cancel, an older producer).
    #[serde(default)]
    pub completion_error: CompletionEvidence,
    /// A successful non-final turn ended its conversation at the output-token
    /// cap under the dataset's truncation policy. The controller must retire
    /// the session instead of releasing its next turn.
    #[serde(default)]
    pub end_conversation_on_truncation: bool,
}

/// Completion-error evidence for one executed terminal, carried separately
/// from the terminal kind because the two can disagree on some transports.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionEvidence {
    /// No executed response reported evidence.
    #[default]
    Unreported,
    /// The response carried no authoritative error evidence.
    Unknown,
    /// The response carried no error.
    Absent,
    /// The response carried an actual error.
    Present,
}

/// Whether a terminal is a worker's refusal of a credit before it issued the
/// request: `Failed` with no completion evidence, because no response was
/// executed, so the worker parked no continuation for the session's next turn.
///
/// Every failure that executed a response reports `Unknown`, `Absent` or
/// `Present` evidence. The whole-session producers (graph and Agent) also
/// report an executed final credit as `Unreported`, which is harmless here:
/// a session's final credit has no next turn to strand.
#[must_use]
pub fn is_refusal_before_issue(kind: CreditReturnKind, evidence: CompletionEvidence) -> bool {
    kind == CreditReturnKind::Failed && evidence == CompletionEvidence::Unreported
}

/// What an executing side reported about one terminal beyond its kind.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReturnDetail {
    /// See [`CreditReturnEvent::context_overflow`].
    pub context_overflow: bool,
    /// See [`CreditReturnEvent::completion_error`].
    pub completion_error: CompletionEvidence,
    /// See [`CreditReturnEvent::end_conversation_on_truncation`].
    pub end_conversation_on_truncation: bool,
}

/// Emitted when a worker is removed (crash, disconnect, graceful drain
/// completion) and everything it owned must be reclaimed.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkerLossEvent {
    /// Worker that was lost.
    pub worker: WorkerId,
    /// Tick at which the loss was observed.
    pub at: Tick,
}

/// Emitted when a worker asked for work and none was available, so it can be
/// handed the very next unit of work without a full re-scan.
/// [`crate::routing::state::RouterState`] owns the FIFO the deferral lives in.
///
/// **This has no Python counterpart.** The oracle has no worker-deferral
/// mechanism of any kind: its `no_request` concept is a *credit* that never
/// reaches a worker, which this crate models separately as
/// [`crate::routing::transitions::DeferredCreditReturn`]. The FIFO is a Rust-side
/// addition serving the distributed controller's pull shape, where a worker
/// group announces idleness on the credit lane.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NoRequestEvent {
    /// Worker that had no work available.
    pub worker: WorkerId,
    /// Tick at which the deferred-return was observed.
    pub at: Tick,
}
