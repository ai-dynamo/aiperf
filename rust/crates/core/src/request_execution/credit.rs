// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The centralized credit protocol between one issuer and its workers.
//!
//! After Python's `StickyCreditRouter` and its worker: one issuer routes a
//! credit to a worker and returns to scheduling; the worker owns the request
//! round trip and reports `FirstToken`
//! and `CreditReturn` back on one shared stream. A [`RoutedCredit`] carries the
//! request plus its per-credit capabilities:
//!
//! - [`CreditCancellation`] — the credit's own cancellation (the workload's
//!   per-turn cancellation and its phase's grace escalation), routed to the
//!   worker that owns the credit. Firing it makes that worker abandon the
//!   request; the credit is still returned (`Cancelled`, or the endpoint-owned
//!   cleanup terminal for transports that tear down provider-side state).
//! - [`CreditResponses`] — live endpoint-normalized frames streamed back to an
//!   issuer-side observer on a per-credit unbounded stream, so a slow observer
//!   never backpressures the worker producing the frames, nor the shared return
//!   stream.
//!
//! [`CreditTransport`] is the placement seam both the cross-thread
//! thread-per-core executor and the co-located single-reactor host implement,
//! so the issuer drives every worker count, transport, and clock through the
//! same protocol.

use std::cell::RefCell;
use std::task::{Context, Poll};

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::model::exchange::endpoint_models::ParsedResponse;
use crate::model::exchange::measure::TurnResponseObserver;

use {
    crate::request_execution::dispatch::MeasuredContext,
    crate::request_execution::dispatch::PreparedTurn,
    crate::request_execution::dispatch::WorkerCreditReport,
};

/// One credit routed from the issuer to a worker.
pub struct RoutedCredit {
    /// The scheduler-free request command.
    pub turn: PreparedTurn,
    /// Coordinator-known measurement context the worker registers locally.
    pub context: MeasuredContext,
    /// This credit's own cancellation, fired by its issuer.
    pub cancellation: CreditCancellation,
    /// Live response observation requested by the issuing workload.
    pub responses: CreditResponses,
}

/// Optional per-credit cancellation, carried with its credit.
///
/// [`Self::none`] allocates no token, for callers that never cancel a credit
/// individually; either way the worker gets one uniform `cancelled()` future
/// to race its dispatch against.
#[derive(Clone, Debug, Default)]
pub struct CreditCancellation {
    token: Option<CancellationToken>,
}

impl CreditCancellation {
    /// A credit nobody cancels individually; only the placement-wide latch
    /// can end it.
    pub const fn none() -> Self {
        Self { token: None }
    }

    /// A credit its issuer cancels individually through `token` (the
    /// workload's per-turn cancellation, phase-wide cancellation, or both).
    pub fn from_token(token: CancellationToken) -> Self {
        Self { token: Some(token) }
    }

    /// Whether the issuer can cancel this credit individually.
    pub fn is_cancellable(&self) -> bool {
        self.token.is_some()
    }

    /// Whether the issuer already cancelled this credit.
    pub fn is_cancelled(&self) -> bool {
        self.token
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
    }

    /// Resolves when the issuer cancels this credit; never for a credit
    /// without its own token.
    pub async fn cancelled(&self) {
        match &self.token {
            Some(token) => token.cancelled().await,
            None => std::future::pending().await,
        }
    }

    /// Propagate this credit's cancellation into `merged`, for endpoint-owned
    /// cleanup paths that consume a single token: drive it alongside the
    /// dispatch over a child of the placement's own token. Resolves once
    /// propagated, never for a credit without its own token.
    pub async fn bridge(&self, merged: &CancellationToken) {
        self.cancelled().await;
        merged.cancel();
    }
}

/// Live response observation for one credit.
///
/// The worker forwards endpoint-normalized frames into a per-credit stream and
/// drops its sender before returning the credit, so an issuer that drains the
/// stream to closed has observed every frame the terminal covers.
#[derive(Default)]
pub struct CreditResponses {
    sender: Option<mpsc::UnboundedSender<ParsedResponse>>,
}

impl CreditResponses {
    /// No issuer-side observer: the worker runs the terminal-only path.
    pub const fn none() -> Self {
        Self { sender: None }
    }

    /// Stream frames into `sender`.
    pub fn stream(sender: mpsc::UnboundedSender<ParsedResponse>) -> Self {
        Self {
            sender: Some(sender),
        }
    }

    /// Whether the issuer asked for live frames.
    pub fn is_requested(&self) -> bool {
        self.sender.is_some()
    }

    /// The worker-side observer forwarding into this credit's stream, or
    /// `None` when no frames were requested.
    pub fn into_observer(self) -> Option<CreditResponseForwarder> {
        self.sender.map(|sender| CreditResponseForwarder {
            sender: RefCell::new(sender),
        })
    }
}

/// Worker-side [`TurnResponseObserver`] forwarding one credit's frames to the
/// issuer.
///
/// The lane is unbounded, so a frame is always acceptable and the observer
/// never parks the worker producing it. A parked worker is not issuing
/// requests, so a bounded lane would make the streaming request's own timing
/// measure the issuer's forwarding rate instead of the endpoint's.
pub struct CreditResponseForwarder {
    sender: RefCell<mpsc::UnboundedSender<ParsedResponse>>,
}

impl TurnResponseObserver for CreditResponseForwarder {
    fn poll_ready(&self, _context: &mut Context<'_>) -> Poll<Result<()>> {
        // The lane is unbounded, so a frame is always acceptable.
        Poll::Ready(Ok(()))
    }

    fn start_send(&self, response: ParsedResponse) -> Result<()> {
        self.sender
            .borrow()
            .send(response)
            .map_err(|_| anyhow!("credit response stream closed before terminal"))
    }
}

/// Shared custody of an owned issue envelope across worker acceptance and recovery.
///
/// The composition layer keeps its concrete capture facts private. Forwarding
/// must be idempotent for the same worker and retain custody when intake fails.
pub trait CreditIssue: Send + Sync {
    /// Send issue facts before the first report on the worker's ordered intake.
    fn forward(&self, worker: usize) -> Result<()>;
}

/// A placement that cannot carry the centralized credit protocol at all.
///
/// [`CreditTransport::next_credit_report`] yields `None` both for a clean
/// end-of-stream and for a placement that never owned a transport. Carrying
/// the reason on the transport keeps those outcomes distinguishable, so a
/// dropped transport fails the run instead of being recorded as a completed
/// stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreditTransportFault {
    placement: String,
    detail: String,
}

impl CreditTransportFault {
    /// A fault for `placement`, naming the missing capability in `detail`.
    pub fn new(placement: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            placement: placement.into(),
            detail: detail.into(),
        }
    }

    /// The placement that cannot speak the credit protocol.
    pub fn placement(&self) -> &str {
        &self.placement
    }

    /// What the placement is missing.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl std::fmt::Display for CreditTransportFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "credit transport unavailable for the {} placement: {}",
            self.placement, self.detail
        )
    }
}

impl std::error::Error for CreditTransportFault {}

/// The placement seam of the centralized credit protocol.
///
/// The issuer calls [`Self::send_credit`] from its single scheduling loop and
/// returns immediately; reports for every outstanding credit arrive,
/// interleaved and tagged by request UUID, on [`Self::next_credit_report`].
/// Per-credit ordering is preserved, so `FirstToken` precedes the terminal.
#[async_trait(?Send)]
pub trait CreditTransport {
    /// Route one credit to its worker WITHOUT awaiting the round trip.
    ///
    /// Synchronous on purpose: no issuer future stays resident for the
    /// request's lifetime. Failing here means no worker took the credit, so
    /// the caller settles it.
    fn send_credit(&self, credit: RoutedCredit) -> Result<()>;

    /// Route a credit with composition-owned issue custody. Placements without
    /// a separate capture owner reject it before accepting the credit.
    fn send_credit_with_issue(
        &self,
        _credit: RoutedCredit,
        _issue: std::sync::Arc<dyn CreditIssue>,
    ) -> Result<()> {
        Err(anyhow!(
            "execution placement does not support owned credit issues"
        ))
    }

    /// Receive the next worker report, or `None` once no worker can report
    /// again.
    async fn next_credit_report(&self) -> Option<WorkerCreditReport>;

    /// Ask every worker to abandon the credits it holds; each is still
    /// returned with a cancelled terminal.
    fn cancel_credits(&self);

    /// Release routing and worker-local transport state for a retired
    /// session that may not have reached its planned final turn.
    fn close_session(&self, session_id: &str);

    /// Execution workers this placement lost unexpectedly, counted
    /// monotonically for the whole run.
    fn local_worker_losses(&self) -> u64;

    /// The terminal fault that keeps this transport from carrying the
    /// protocol, if any.
    ///
    /// A final report-seal owner must consult this after
    /// [`Self::next_credit_report`] returns `None`: `None` with a reported
    /// fault is a lost transport that fails the run, not a normal end-of-stream.
    /// The issuer-side demux has no typed fault channel; it only settles credits
    /// that are still outstanding when its stream ends.
    ///
    /// Required so every transport explicitly declares whether its EOF is clean.
    fn transport_fault(&self) -> Option<CreditTransportFault>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn a_credit_without_cancellation_never_resolves_cancelled() {
        let cancellation = CreditCancellation::none();
        assert!(!cancellation.is_cancelled());
        let raced = tokio::select! {
            biased;
            () = cancellation.cancelled() => true,
            () = tokio::task::yield_now() => false,
        };
        assert!(!raced);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_bridged_credit_cancellation_reaches_the_merged_token() {
        let token = CancellationToken::new();
        let cancellation = CreditCancellation::from_token(token.clone());
        let parent = CancellationToken::new();
        let merged = parent.child_token();
        token.cancel();
        cancellation.bridge(&merged).await;
        assert!(merged.is_cancelled());
        assert!(!parent.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn forwarded_frames_arrive_and_the_stream_closes_with_the_forwarder() {
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let responses = CreditResponses::stream(sender);
        assert!(responses.is_requested());
        let forwarder = responses.into_observer().expect("requested");
        std::future::poll_fn(|context| forwarder.poll_ready(context))
            .await
            .unwrap();
        forwarder.start_send(ParsedResponse::default()).unwrap();
        drop(forwarder);
        assert!(receiver.recv().await.is_some());
        assert!(receiver.recv().await.is_none());
    }
}
