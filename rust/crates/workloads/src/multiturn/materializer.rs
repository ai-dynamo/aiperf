// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local rebuild of identity-only routed credits.
//!
//! `--dispatch centralized` routes a credit carrying only identity and has the
//! receiving worker build the body. The concrete implementation owns a dataset
//! and a tokenizer; neither may reach the plugin boundary, so the boundary sees
//! only this trait.

use crate::multiturn::TurnToSend;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::credit::TurnResponse;
use anyhow::Result;

/// Rebuilds one routed credit into a dispatchable turn.
///
/// Object-safe on purpose: the host owns the dataset and tokenizer behind the
/// implementation, and a transport plugin only ever calls through this trait.
#[async_trait::async_trait(?Send)]
pub trait CreditMaterializer {
    /// Rebuild the turn identified by `identity` from resident run state.
    /// `request_id` is the dispatch's authoritative request UUID; a stateful
    /// implementation records it as the retained session's generation.
    fn materialize(
        &self,
        identity: CreditIdentity,
        request_id: uuid::Uuid,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend>;

    /// Rebuild a routed credit and atomically prepare its byte-native gRPC operation.
    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        _request_id: uuid::Uuid,
        _capture: aiperf_core::endpoints::RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, aiperf_core::endpoints::PreparedGrpcOperation)> {
        anyhow::bail!("credit materializer does not support byte-native gRPC preparation")
    }

    /// Commit a terminal response before the next routed turn is materialized.
    /// Produced assistant content is retained for failed replies and gRPC
    /// request cancellation; an HTTP task/phase Canceled abort is filtered
    /// before this call. A terminal without content stores no empty turn,
    /// except the native-vLLM
    /// empty-token sentinel. A stateful
    /// implementation ignores a `request_id` that is not the retained session's
    /// current generation (a late completion of a closed or replaced session).
    /// Stateless materializers may leave this as a no-op. A native commit is
    /// replay authority; its absent assistant turn is intentional empty replay,
    /// not permission to reconstruct artifact JSON.
    async fn record_completed_response(
        &self,
        _identity: &CreditIdentity,
        _request_id: uuid::Uuid,
        _response: TurnResponse,
        _grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Drop retained conversation state when terminal processing or explicit
    /// retirement requires cleanup. A stateful implementation acts only when
    /// `request_id` is the retained session's current generation, so a late
    /// completion cannot release a same-ID successor.
    fn discard_session(&self, _identity: &CreditIdentity, _request_id: uuid::Uuid) {}

    /// Drop all retained conversation state for a runtime session, keyed by
    /// the `x_correlation_id` its credits carry, regardless of generation.
    /// Callers order it with the session's own work (retirement, or in-order
    /// worker dequeue). Must be idempotent for completed and unknown sessions.
    /// Co-located executors forward explicit retirement; centralized executors
    /// forward it only while the router still names an owning worker. Ordinary
    /// dataset workloads do not retire through this seam.
    fn close_session(&self, _session_id: &str) {}
}

#[async_trait::async_trait(?Send)]
impl CreditMaterializer for crate::multiturn::WorkerMaterializer {
    fn materialize(
        &self,
        identity: CreditIdentity,
        request_id: uuid::Uuid,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        crate::multiturn::WorkerMaterializer::materialize(self, &identity, request_id, phase)
    }

    fn materialize_grpc(
        &self,
        identity: CreditIdentity,
        request_id: uuid::Uuid,
        capture: aiperf_core::endpoints::RawCapturePolicy,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, aiperf_core::endpoints::PreparedGrpcOperation)> {
        crate::multiturn::WorkerMaterializer::materialize_grpc(
            self, &identity, request_id, capture, phase,
        )
    }

    async fn record_completed_response(
        &self,
        identity: &CreditIdentity,
        request_id: uuid::Uuid,
        response: TurnResponse,
        grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> Result<()> {
        crate::multiturn::WorkerMaterializer::record_completed_response(
            self,
            identity,
            request_id,
            response,
            grpc_commit,
        )
        .await
    }

    fn discard_session(&self, identity: &CreditIdentity, request_id: uuid::Uuid) {
        crate::multiturn::WorkerMaterializer::discard_session(self, identity, request_id);
    }

    fn close_session(&self, session_id: &str) {
        crate::multiturn::WorkerMaterializer::close_session(self, session_id);
    }
}
