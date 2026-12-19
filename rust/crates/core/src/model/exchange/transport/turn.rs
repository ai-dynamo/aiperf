// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The owned execution command a transport plugin is handed.
//!
//! The runtime's scheduling-side turn retains an `Rc` session backend so a
//! continuation can be materialized locally. [`DispatchableTurn`] deliberately
//! drops that: every field is owned and `Send`, so the value crosses the
//! coordinator-to-worker hop under `workers > 1` without the scheduler's `!Send`
//! state following it onto the worker thread.
//!
//! The endpoint is carried as an already-resolved store-free projection, not as
//! a resolved endpoint object: the dense prepared-table lookup happens on the
//! runtime side before the turn crosses, so no endpoint binding — and no
//! segment store reachable through one — ever reaches a plugin. The canonical
//! id travels inside that projection so a worker can still verify that the
//! endpoint the coordinator selected is the one it is about to dispatch to, and
//! fail closed if it is not.

use crate::model::exchange::transport::endpoint::TransportEndpointDescriptor;
use crate::model::exchange::transport::request::TransportRequest;

/// One owned, scheduler-free execution command.
#[derive(Clone, Debug)]
pub struct DispatchableTurn {
    /// Transport-ready request fields.
    pub request: TransportRequest,
    /// Effective model selected for this turn.
    pub model: String,
    /// Store-free projection of the endpoint resolved before dispatch.
    pub endpoint: TransportEndpointDescriptor,
    /// Whether this turn's response may be served from a result cache.
    pub allows_result_cache: bool,
    /// Runtime-owned session identity used for sticky transport affinity.
    pub runtime_session_id: String,
    /// Whether the issuer routed this credit WITHOUT materializing its body.
    ///
    /// Every body-bearing field of `request` is then a placeholder and the
    /// receiving worker rebuilds the request from its resident dataset. This is
    /// the `--dispatch centralized` path: it keeps the single issuer out of both
    /// the request's lifetime and its body construction.
    pub deferred: bool,
}

/// What a transport needs to know about a turn to report its dimensions.
///
/// Dimension reporting must not perform I/O and must resolve the *same* endpoint
/// and model that dispatch will actually use — otherwise a per-record label names
/// a different endpoint than the request it labels.
pub trait TurnDimensions {
    /// Effective endpoint index for this turn.
    fn url_index(&self) -> Option<u32>;

    /// Endpoint path selected by the request formatter.
    fn endpoint_path(&self) -> Option<&str>;

    /// Model selected for this turn.
    fn effective_model(&self) -> Option<&str>;
}

impl TurnDimensions for DispatchableTurn {
    fn url_index(&self) -> Option<u32> {
        self.request.url_index
    }

    fn endpoint_path(&self) -> Option<&str> {
        self.request.endpoint_path.as_deref()
    }

    fn effective_model(&self) -> Option<&str> {
        Some(&self.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn turn() -> DispatchableTurn {
        DispatchableTurn {
            request: TransportRequest::new(Uuid::nil(), 4, 2),
            model: "model-a".to_string(),
            endpoint: TransportEndpointDescriptor::new("chat"),
            allows_result_cache: false,
            runtime_session_id: "session".to_string(),
            deferred: false,
        }
    }

    /// The turn crosses the worker hop, so it must be `Send`.
    #[test]
    fn a_turn_stays_send() {
        const fn assert_send<T: Send>() {}
        assert_send::<DispatchableTurn>();
    }

    #[test]
    fn dimensions_read_the_same_selection_dispatch_uses() {
        let mut turn = turn();
        turn.request.url_index = Some(3);
        turn.request.endpoint_path = Some("/v1/chat/completions".to_string());

        assert_eq!(turn.url_index(), Some(3));
        assert_eq!(turn.endpoint_path(), Some("/v1/chat/completions"));
        assert_eq!(turn.effective_model(), Some("model-a"));
    }
}
