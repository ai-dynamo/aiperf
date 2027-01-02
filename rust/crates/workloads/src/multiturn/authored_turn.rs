// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored-turn construction seam for turns whose body is written, not sampled.
//!
//! A streaming `session_request.v1` action already carries the exact request
//! bytes its format decoded, and an agent session's model call is authored by
//! the session runner from its own history; neither has a conversation
//! template to sample nor a virtual history to walk. Both need only to wrap
//! their authored parts in the [`TurnToSend`] the scheduled issuer accepts.
//!
//! The backend deliberately refuses every conversation-walking operation. An
//! authored session's continuation is written by its owner — a streaming
//! session's program emits a separate action with its own stable identity, and
//! an agent session's runner builds each call after the previous one settles —
//! so silently walking a turn here would issue a request the owner never
//! authored.

use std::rc::Rc;

use anyhow::{Result, bail};
use uuid::Uuid;

use crate::multiturn::{
    RuntimeSessionBackend, SampledSession, TurnDataPolicy, TurnEndpoint, TurnMetadata, TurnToSend,
};
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::segment_store::body_plan::RequestBody;

/// The caller-owned content of one authored turn: everything except the
/// session identity and turn position, which the session owner stamps.
pub struct AuthoredTurn {
    /// Prepared endpoint the turn is bound to.
    pub endpoint: TurnEndpoint,
    /// Pre-built request body resolved by the author.
    pub request_body: Option<RequestBody>,
    /// Complete request headers for the turn. A pre-built body never passes
    /// through the dataset materializer, which is where every other turn picks
    /// up its prepared endpoint's headers (the endpoint's credential and
    /// authored headers). An author therefore supplies the bound prepared
    /// endpoint's `headers()` here, then any turn-specific headers layered
    /// over them, the same order the materializer uses. Leaving this empty for
    /// a keyed endpoint sends the request without its credential.
    pub request_headers: aiperf_core::model::exchange::headers::HeaderList,
    /// Effective wire model, when the author selected one.
    pub effective_model: Option<String>,
    /// Authored input-token accounting for issuer-side admission.
    pub input_length: usize,
    /// Requested output-token cap.
    pub max_output_tokens: usize,
    /// Whether the endpoint should stream its response.
    pub is_streaming: bool,
    /// Typed capture policy for the response; `Auto` keeps the endpoint's
    /// default retention behavior.
    pub response_capture: ResponseCapture,
}

/// Prints header names only: `request_headers` carries the endpoint
/// credential.
impl std::fmt::Debug for AuthoredTurn {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthoredTurn")
            .field("endpoint", &self.endpoint)
            .field("request_body", &self.request_body)
            .field(
                "request_header_names",
                &self.request_headers.keys().collect::<Vec<_>>(),
            )
            .field("effective_model", &self.effective_model)
            .field("input_length", &self.input_length)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("is_streaming", &self.is_streaming)
            .field("response_capture", &self.response_capture)
            .finish()
    }
}

/// Session identity and turn position the session owner stamps on an authored
/// turn, so a caller cannot supply identities the owner owns.
#[derive(Debug)]
pub struct AuthoredTurnStamp {
    /// Stable session identity, reused as the conversation identity.
    pub session_id: String,
    /// Correlation identity sent to the backend.
    pub correlation_id: String,
    /// Zero-based position of this turn within the session.
    pub turn_index: usize,
    /// Total turns the session plans to issue; at least one.
    pub planned_turns: usize,
    /// Whether guard retirement, rather than a physical final turn, closes the session.
    pub is_owner_managed: bool,
}

/// Session backend for an authored turn stream.
///
/// It reports exactly the session's planned turn count and refuses every
/// conversation-walking operation: an authored session's continuation is
/// written by its owner (a streaming session's program or an agent session's
/// runner), never rebuilt from stored walking state.
#[derive(Debug)]
pub struct AuthoredTurnBackend {
    /// Total turns the owning session plans to issue.
    pub planned_turns: usize,
    /// Owner-managed sessions retire transport state with their guard.
    pub is_owner_managed: bool,
}

impl RuntimeSessionBackend for AuthoredTurnBackend {
    fn reformat_current_turn(
        &self,
        _turn: &mut TurnToSend,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> Result<()> {
        bail!("an authored turn is reformatted by its session owner, not rebuilt")
    }

    fn is_owner_managed(&self) -> bool {
        self.is_owner_managed
    }

    fn has_walking_state(&self) -> bool {
        false
    }

    fn available_turns(&self) -> usize {
        self.planned_turns
    }

    fn build_first_turn(
        &self,
        _owner: &SampledSession,
        _max_turns: Option<usize>,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        bail!("an authored turn is materialized by its session owner, not rebuilt")
    }

    fn build_turn_at(
        &self,
        _owner: &SampledSession,
        _start_index: usize,
        _max_turns: Option<usize>,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        bail!("an authored turn is materialized by its session owner, not rebuilt")
    }

    fn next_metadata(&self, _turn_index: usize) -> Result<TurnMetadata> {
        bail!("an authored turn carries no successor turn metadata")
    }

    fn build_next_turn(
        &self,
        _owner: &SampledSession,
        _current: &TurnToSend,
        _response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        bail!("an authored session's continuation is written by its session owner")
    }

    fn build_next_turn_at(
        &self,
        _owner: &SampledSession,
        _index: usize,
        _num_turns: usize,
        _response: aiperf_core::dispatch::turn::PreparedTurnResponse,
        _options: aiperf_core::dispatch::turn::TurnBuildOptions,
    ) -> Result<TurnToSend> {
        bail!("an authored turn is materialized by its session owner, not rebuilt")
    }
}

/// Build one schedulable turn from authored parts, the owner's stamp, and an
/// identity already minted by the coordinate-owning issuer. This builder never
/// derives identity from incomplete authored metadata.
///
/// `trace_hash_ids` and `raw_token_ids` are left `None`: the streaming session
/// owner supplies logical authored content, not a precomputed token projection.
#[must_use]
pub fn authored_turn(
    stamp: AuthoredTurnStamp,
    turn: AuthoredTurn,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
    uuid: Uuid,
) -> TurnToSend {
    debug_assert!(
        stamp.planned_turns >= 1,
        "an authored session plans at least one turn"
    );
    debug_assert!(
        stamp.turn_index < stamp.planned_turns,
        "an authored turn's index stays within the session's planned turns"
    );
    let session = SampledSession {
        conversation_id: stamp.session_id.clone(),
        x_correlation_id: stamp.correlation_id.clone(),
        backend: Rc::new(AuthoredTurnBackend {
            planned_turns: stamp.planned_turns,
            is_owner_managed: stamp.is_owner_managed,
        }),
    };
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: phase,
        uuid,
        effective_model: turn.effective_model,
        conversation_id: stamp.session_id,
        x_correlation_id: stamp.correlation_id.clone(),
        request_correlation_id: stamp.correlation_id,
        turn_index: stamp.turn_index,
        num_turns: stamp.planned_turns,
        input_length: turn.input_length,
        input_tokens: Some(turn.input_length as u64),
        max_output_tokens: turn.max_output_tokens,
        // Zero denotes no authored cap in the accounting plane. A pre-built
        // request body independently preserves omission on the wire.
        max_output_tokens_authored: turn.max_output_tokens > 0,
        messages: Vec::new(),
        request_body: turn.request_body,
        request_headers: turn.request_headers,
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: turn.endpoint,
        streaming: turn.is_streaming,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: turn.response_capture,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session,
        generate: None,
        source_kind: None,
        replay_source: None,
        // An authored turn's DAG identity starts at the root defaults; a
        // delegation-aware owner restamps them before issue.
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        // Root-session accounting; an agent child session's owner stamps
        // `TurnAccounting::DagChild` before issue.
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::credit::PreparedEndpointReference;
    use aiperf_core::model::exchange::endpoint_models::EndpointKey;
    use aiperf_core::registry::registry_id::RegistryId;

    fn stamp(planned_turns: usize) -> AuthoredTurnStamp {
        AuthoredTurnStamp {
            session_id: "session".to_string(),
            correlation_id: "correlation".to_string(),
            turn_index: 0,
            planned_turns,
            is_owner_managed: false,
        }
    }

    fn part() -> AuthoredTurn {
        AuthoredTurn {
            endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: RegistryId::new("chat").unwrap(),
            }),
            request_body: None,
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            effective_model: None,
            input_length: 4,
            max_output_tokens: 2,
            is_streaming: false,
            response_capture: ResponseCapture::Auto,
        }
    }

    #[test]
    fn builder_forwards_the_authored_request_headers() {
        let mut part = part();
        let headers = aiperf_core::model::exchange::headers::HeaderList::from([
            ("Authorization".to_string(), "Bearer test-key".to_string()),
            ("X-Authored".to_string(), "value".to_string()),
        ]);
        part.request_headers = headers.clone();
        let turn = authored_turn(
            stamp(1),
            part,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            Uuid::from_u128(1),
        );
        assert_eq!(
            turn.request_headers, headers,
            "an authored turn sends exactly the headers its author supplied"
        );
    }

    #[test]
    fn debug_prints_header_names_never_values() {
        let mut part = part();
        part.request_headers = aiperf_core::model::exchange::headers::HeaderList::from([(
            "Authorization".to_string(),
            "Bearer test-key".to_string(),
        )]);
        let rendered = format!("{part:?}");
        assert!(rendered.contains("Authorization"), "{rendered}");
        assert!(!rendered.contains("test-key"), "{rendered}");
    }

    #[test]
    fn backend_reports_planned_turns_and_refuses_walking() {
        let backend = AuthoredTurnBackend {
            planned_turns: 3,
            is_owner_managed: false,
        };
        assert!(!backend.has_walking_state());
        assert_eq!(backend.available_turns(), 3);
        let owner = SampledSession {
            conversation_id: "c".to_string(),
            x_correlation_id: "x".to_string(),
            backend: Rc::new(AuthoredTurnBackend {
                planned_turns: 3,
                is_owner_managed: false,
            }),
        };
        assert!(
            owner
                .backend
                .build_first_turn(&owner, None, Default::default())
                .is_err()
        );
        assert!(
            owner
                .backend
                .build_turn_at(&owner, 0, None, Default::default())
                .is_err()
        );
        assert_eq!(
            owner
                .bind_session_value(aiperf_core::segment_store::program::SpliceKey(0), b"value")
                .unwrap(),
            aiperf_core::dispatch::turn::SessionValueBinding::Unsupported
        );
        assert!(owner.backend.next_metadata(0).is_err());
    }

    #[test]
    fn builder_preserves_owner_managed_finality() {
        for is_owner_managed in [false, true] {
            let mut stamp = stamp(1);
            stamp.is_owner_managed = is_owner_managed;
            let turn = authored_turn(
                stamp,
                part(),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                Uuid::from_u128(1),
            );
            assert_eq!(turn.session.backend.is_owner_managed(), is_owner_managed);
            assert_eq!(turn.session.backend.available_turns(), 1);
            assert_eq!(turn.num_turns, 1);
        }
    }

    #[test]
    fn builder_stamps_num_turns_and_turn_index_from_the_stamp() {
        let turn = authored_turn(
            stamp(4),
            part(),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            Uuid::from_u128(1),
        );
        assert_eq!(turn.num_turns, 4);
        assert_eq!(turn.turn_index, 0);
        assert_eq!(turn.session.backend.available_turns(), 4);
        assert_eq!(turn.conversation_id, "session");
        assert_eq!(turn.x_correlation_id, "correlation");
        assert_eq!(turn.request_correlation_id, "correlation");
        assert!(turn.max_output_tokens_authored);
        assert!(!turn.streaming);
    }

    #[test]
    fn builder_marks_only_positive_output_caps_as_authored() {
        for (cap, authored) in [(0, false), (64, true)] {
            let mut part = part();
            part.max_output_tokens = cap;
            let turn = authored_turn(
                stamp(1),
                part,
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                Uuid::from_u128(1),
            );
            assert_eq!(
                (turn.max_output_tokens, turn.max_output_tokens_authored),
                (cap, authored),
                "the server-default sentinel must not become an authored cap"
            );
        }
    }

    #[test]
    fn builder_carries_the_authored_capture_policy() {
        let mut part = part();
        part.response_capture = ResponseCapture::ChatMessage {
            max_response_bytes: std::num::NonZeroU32::MIN,
            max_retained_bytes: std::num::NonZeroU32::MIN,
            max_tool_calls: None,
        };
        let turn = authored_turn(
            stamp(1),
            part,
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            Uuid::from_u128(1),
        );
        assert!(matches!(
            turn.response_capture,
            ResponseCapture::ChatMessage { .. }
        ));
    }
}
