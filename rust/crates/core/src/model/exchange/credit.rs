// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Credit types for multi-turn conversation scheduling and execution.
//!
//! These types flow from the issuer through scheduling to the execution worker,
//! carrying the minimal identity and metadata needed to route, materialize,
//! and account for a single turn dispatch.

use std::fmt;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::registry::EndpointId;

use crate::model::exchange::endpoint_models::EndpointKey;

/// Active execution phase supplied to request materialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CreditPhase {
    /// Warmup phase.
    Warmup,
    /// Profiling phase.
    #[default]
    Profiling,
}

/// Session-accounting class of a turn: which arm of the issuance counters it
/// takes. Mirrors the role Python's `agent_depth > 0` key plays in
/// `CreditCounter.increment_sent` while staying an explicit stamp rather
/// than a derivation from lineage fields.
///
/// Accounting is explicit rather than inferred from lineage. Ordinary dataset
/// sessions use [`TurnAccounting::Session`]; delegated children and admitted
/// tree members use their respective child and owned-root arms without changing
/// the request's original turn position.
///
/// The enum lives here in the exchange vocabulary (not beside
/// `TurnToSend` in `aiperf-dispatch`) because [`IssuedCredit`] carries it:
/// shared contracts sit at the lowest crate every consumer can import.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TurnAccounting {
    /// Ordinary root-session accounting: turn zero admits a session and its
    /// physical final turn completes that session.
    #[default]
    Session,
    /// DAG-child accounting: the child inherits its parent's session slot, so
    /// issuance bumps the wire-request counter only and its final turn never
    /// closes a session.
    DagChild,
    /// Root wire of an explicitly admitted tree owner. Physical turn finality
    /// closes its transport stream, but only owner retirement closes the session.
    OwnedRoot,
}

/// One coordinator-local prepared binding selected for request materialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedEndpointReference {
    /// Worker-local dense table key.
    pub key: EndpointKey,
    /// Canonical open endpoint identity expected at that key.
    pub endpoint_id: EndpointId,
}

/// Endpoint selection retained by one schedulable turn.
///
/// The enum keeps endpoint-binding details explicit at turn-consumer boundaries.
#[derive(Clone, Debug)]
pub enum TurnEndpoint {
    /// Protocol-v2 open prepared binding selected only by stable key and ID.
    Prepared(PreparedEndpointReference),
}

/// Content retention/cache/diagnostic policy fixed during materialization.
#[derive(Clone, Copy, Debug, Default)]
pub struct TurnDataPolicy {
    pub(super) restricted_transient: bool,
}

impl TurnDataPolicy {
    /// Ordinary benchmark content may use configured capture/export paths.
    pub const fn ordinary() -> Self {
        Self {
            restricted_transient: false,
        }
    }

    /// Restricted evaluator content may exist only for the live dispatch.
    pub const fn restricted_transient() -> Self {
        Self {
            restricted_transient: true,
        }
    }

    /// Whether raw request/response content may be retained after dispatch.
    pub const fn retain_raw_exchange(self) -> bool {
        !self.restricted_transient
    }

    /// Whether a result cache may retain content from this turn.
    pub const fn allow_result_cache(self) -> bool {
        !self.restricted_transient
    }

    /// Whether content-bearing failure detail may enter diagnostics.
    pub const fn allow_content_diagnostics(self) -> bool {
        !self.restricted_transient
    }

    /// Whether raw content may participate in a public digest.
    pub const fn allow_public_content_hash(self) -> bool {
        !self.restricted_transient
    }
}

/// The identity half of a routed credit: everything a worker needs to rebuild
/// the request, and nothing more.
///
/// The Rust counterpart of Python's `Credit`, which likewise carries ids and
/// indices rather than a materialized body.
#[derive(Clone, Debug)]
pub struct CreditIdentity {
    /// Dataset template this credit draws from.
    pub conversation_id: String,
    /// Runtime session id; the sticky-routing key and the session-cache key.
    pub x_correlation_id: String,
    /// Zero-based turn index within the conversation.
    pub turn_index: usize,
    /// Total turns this runtime session will send.
    pub num_turns: usize,
    /// Resolved session marker, carried without worker-local regeneration.
    pub cache_bust: Option<crate::model::exchange::cache_bust::CacheBustMarker>,
}

/// Minimal issued-credit metadata used across scheduling, capture, streaming,
/// accuracy, realtime, and agentx. Contains only the fields these modules
/// actually access, avoiding a dependency on `TurnToSend`'s heavy segment
/// handles and request bodies.
#[derive(Clone, Debug)]
pub struct IssuedCredit {
    /// Monotonic credit id assigned before dispatch.
    pub id: u64,
    /// Clock timestamp at the issuer boundary before backend dispatch.
    pub issued_ns: i64,
    /// Stable request id used by measurement observers.
    pub turn_uuid: Uuid,
    /// Template identifier.
    pub conversation_id: String,
    /// Runtime session identifier.
    pub x_correlation_id: String,
    /// Correlation identity sent to the backend and metrics association.
    pub request_correlation_id: String,
    /// Zero-based turn index.
    pub turn_index: usize,
    /// Total turns this runtime session will send.
    pub num_turns: usize,
    /// Resolved session marker, carried without worker-local regeneration.
    pub cache_bust: Option<crate::model::exchange::cache_bust::CacheBustMarker>,
    /// Full accumulated input length used for scheduling and sizing.
    pub input_length: usize,
    /// Optional client input measurement, independent of the sizing hint.
    /// Absence stays absent; a genuine measured zero is `Some(0)`.
    pub input_tokens: Option<u64>,
    /// Requested output tokens.
    pub max_output_tokens: usize,
    /// Fixed cancellation delay selected at issuance and armed at send-complete.
    pub cancel_after_ns: Option<i64>,
    /// Effective endpoint index, including a continuation's session pin.
    pub url_index: Option<u32>,
    /// Static DAG nesting level (0 = tree root, parent depth + 1 for branch
    /// children); 0 on non-DAG turns. Agentic replay stamps its canonical
    /// instance lineage onto every wire request, including primers and
    /// continuations. Mirrors Python `Credit.agent_depth`.
    pub agent_depth: u32,
    /// Parent session's runtime correlation id for a DAG branch child; `None`
    /// for roots and non-DAG turns. Mirrors Python
    /// `Credit.parent_correlation_id`.
    pub parent_correlation_id: Option<String>,
    /// Lineage root's runtime correlation id. Ordinary non-agentic paths may
    /// leave it absent. Agentic replay explicitly stamps the tree root UUID on
    /// every request, including the root's own wire and children of a rootless
    /// snapshot. Mirrors Python `Credit.root_correlation_id`.
    pub root_correlation_id: Option<String>,
    /// Session-accounting class, chained from the issuing turn so
    /// continuations rebuilt from this credit keep the class. Mirrors the
    /// propagation Python gets for free by deriving accounting from
    /// `agent_depth`; the explicit stamp is chained explicitly.
    pub accounting: TurnAccounting,
    /// Original recorded source coordinates, independent of runtime identities.
    pub replay_source: Option<crate::model::exchange::replay_source::ReplaySource>,
    /// Pre-rendered cache-bust marker text for this credit's session history
    /// (oracle `Credit.cache_bust_marker`), chained verbatim from the issuing
    /// turn; `None` when cache-bust is disabled.
    pub cache_bust_marker: Option<String>,
    /// Oracle `CacheBustTarget` snake value (`Credit.cache_bust_target`);
    /// present exactly when `cache_bust_marker` is.
    pub cache_bust_target: Option<String>,
    /// True when a loop scenario sent this request for load, not for
    /// measurement (oracle `Credit.outside_slice`); chained from the issuing
    /// turn so a pre-transport fallback record keeps it.
    pub outside_slice: bool,
    /// The loop lane whose measured slice holds this request (oracle
    /// `Credit.slice_lane`); `None` outside a slice.
    pub slice_lane: Option<u32>,
    /// Whether the issuing turn was built with a one-token generation
    /// override (a priming request), chained like the slice fields.
    pub asks_for_one_token: bool,
    /// Whether the issuing turn suppresses inference (`generate: false`, a
    /// prewarm), chained like the slice fields so a turn that fails before a
    /// worker staged its record keeps the suppression: the pre-transport
    /// fallback must build the same `is_prewarm` metadata the normal issue
    /// path does, or the fallback row joins the aggregate as a real request.
    pub is_prewarm: bool,
    /// The instant to export as `credit_issued_ns`, when it differs from
    /// [`issued_ns`](Self::issued_ns).
    ///
    /// Under controller-owned routing in a distributed run the controller is
    /// the rate limiter, so the exported credit-issued stamp must name the
    /// controller's issue tick — mapped into this member's timeline through the
    /// estimated cross-host clock offset — rather than this worker group's
    /// admission tick. `issued_ns` stays the local stamp because scheduling,
    /// pacing observation, and adaptive window sampling all belong to this
    /// group's own clock; only the exported measurement crosses the frame.
    ///
    /// `None` on every single-clock-domain path, where the two coincide.
    pub admit_override_ns: Option<i64>,
}

impl IssuedCredit {
    /// Build issued-credit metadata from lightweight fields.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u64,
        issued_ns: i64,
        turn_uuid: Uuid,
        conversation_id: String,
        x_correlation_id: String,
        request_correlation_id: String,
        turn_index: usize,
        num_turns: usize,
        input_length: usize,
        input_tokens: Option<u64>,
        max_output_tokens: usize,
        cancel_after_ns: Option<i64>,
        url_index: Option<u32>,
        agent_depth: u32,
        parent_correlation_id: Option<String>,
        root_correlation_id: Option<String>,
        accounting: TurnAccounting,
    ) -> Self {
        Self {
            id,
            issued_ns,
            turn_uuid,
            conversation_id,
            x_correlation_id,
            request_correlation_id,
            turn_index,
            num_turns,
            cache_bust: None,
            input_length,
            input_tokens,
            max_output_tokens,
            cancel_after_ns,
            url_index,
            agent_depth,
            parent_correlation_id,
            root_correlation_id,
            accounting,
            replay_source: None,
            cache_bust_marker: None,
            cache_bust_target: None,
            outside_slice: false,
            slice_lane: None,
            asks_for_one_token: false,
            is_prewarm: false,
            admit_override_ns: None,
        }
    }

    /// Whether this credit represents the final turn for its session.
    pub fn is_final_turn(&self) -> bool {
        self.num_turns == self.turn_index + 1
    }

    /// The instant to export as `credit_issued_ns`.
    ///
    /// [`admit_override_ns`](Self::admit_override_ns) when a cross-host
    /// correction applies, otherwise the local issue stamp — which is the same
    /// value on every single-clock-domain path.
    pub fn admit_ns(&self) -> i64 {
        self.admit_override_ns.unwrap_or(self.issued_ns)
    }

    /// Extract the lightweight identity portion of this issued credit.
    pub fn to_identity(&self) -> CreditIdentity {
        CreditIdentity {
            conversation_id: self.conversation_id.clone(),
            x_correlation_id: self.x_correlation_id.clone(),
            turn_index: self.turn_index,
            num_turns: self.num_turns,
            cache_bust: self.cache_bust.clone(),
        }
    }

    /// Build issued-credit metadata from explicit fields (use this when the
    /// caller already has a fully materialized turn with all fields available).
    #[allow(clippy::too_many_arguments)]
    pub fn from_fields(
        id: u64,
        issued_ns: i64,
        turn_uuid: Uuid,
        conversation_id: String,
        x_correlation_id: String,
        request_correlation_id: String,
        turn_index: usize,
        num_turns: usize,
        input_length: usize,
        input_tokens: Option<u64>,
        max_output_tokens: usize,
        cancel_after_ns: Option<i64>,
        url_index: Option<u32>,
        agent_depth: u32,
        parent_correlation_id: Option<String>,
        root_correlation_id: Option<String>,
        accounting: TurnAccounting,
    ) -> Self {
        Self {
            id,
            issued_ns,
            turn_uuid,
            conversation_id,
            x_correlation_id,
            request_correlation_id,
            turn_index,
            num_turns,
            cache_bust: None,
            input_length,
            input_tokens,
            max_output_tokens,
            cancel_after_ns,
            url_index,
            agent_depth,
            parent_correlation_id,
            root_correlation_id,
            accounting,
            replay_source: None,
            cache_bust_marker: None,
            cache_bust_target: None,
            outside_slice: false,
            slice_lane: None,
            asks_for_one_token: false,
            is_prewarm: false,
            admit_override_ns: None,
        }
    }
}

/// Terminal response data needed to construct a continuation request.
#[derive(Clone, Debug)]
pub struct TurnResponse {
    /// Endpoint-normalized assistant text.
    pub text: String,
    /// Endpoint-normalized assistant message for lossless history replay.
    ///
    /// Singular artifact/response-ID projection. Continuation capture prefers
    /// [`Self::assistant_raw_messages`] so every retained item replays in order.
    pub assistant_message: Option<serde_json::Value>,
    /// Full ordered assistant turn for continuation replay. `None` when this
    /// projection has no structured turn; gRPC continuation uses its commit
    /// instead of duplicating the ordered turn here.
    pub assistant_raw_messages: Option<Vec<serde_json::Value>>,
    /// Exact token-native assistant IDs for continuation replay.
    pub output_token_ids: Option<Vec<u32>>,
    /// Authoritative completion-token usage, when emitted by the server.
    pub completion_tokens: Option<u64>,
    /// Client count of replayed assistant content: explicit exact IDs for
    /// non-completed terminals and for token-native replay turns, otherwise
    /// the selected replay text, computed before synchronous capture.
    pub client_completion_tokens: Option<u64>,
    /// Dispatch terminal state.
    pub terminal: crate::model::exchange::dispatch::ReplayTerminalStatus,
}

impl TurnResponse {
    /// Whether the endpoint produced assistant content that can join later context.
    pub fn has_capturable_content(&self) -> bool {
        !self.text.is_empty()
            || self.assistant_message.is_some()
            || self
                .assistant_raw_messages
                .as_ref()
                .is_some_and(|messages| !messages.is_empty())
            || self
                .output_token_ids
                .as_ref()
                .is_some_and(|ids| !ids.is_empty())
    }

    /// Whether reply capture still needs an exact-text client count.
    pub fn needs_capture_count(&self) -> bool {
        (self.terminal == crate::model::exchange::dispatch::ReplayTerminalStatus::Completed
            || self.has_capturable_content())
            && self.completion_tokens.is_none()
            && self.client_completion_tokens.is_none()
    }
}

/// Why the scheduled runtime refused to issue a turn.
///
/// One fieldless variant per producing site in
/// `ScheduledRuntime::issue_turn_internal`, so a caller (the agent workload's
/// awaitable issue) can name the refusal instead of observing a bare `false`.
/// This is a native
/// vocabulary with no Python-oracle equivalent: the oracle refuses on
/// `_issuing_stopped` and on failed session/prefill slot acquisition, a
/// structurally different set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TurnIssueRefusal {
    /// A stop condition (request count, session count, duration, or the
    /// lifecycle latch) rejected the turn.
    StopCondition,
    /// The installed external admission gate (`IssuanceGate`) refused the turn.
    IssuanceGate,
    /// The `TurnLifecycleObserver::on_issue` hook rejected the turn.
    LifecycleRejected,
}

impl fmt::Display for TurnIssueRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StopCondition => formatter.write_str("a stop condition rejected the turn"),
            Self::IssuanceGate => {
                formatter.write_str("the installed issuance gate refused the turn")
            }
            Self::LifecycleRejected => {
                formatter.write_str("the turn lifecycle observer rejected the turn")
            }
        }
    }
}

impl std::error::Error for TurnIssueRefusal {}

// The fallible issue return must stay word-free so `issue_turn`'s callers keep
// their current branch cost; the compile-time size assertion below pins it.
const _: () = assert!(
    size_of::<Result<(), TurnIssueRefusal>>() == size_of::<bool>(),
    "Result<(), TurnIssueRefusal> must stay one byte, like bool"
);

#[cfg(test)]
mod tests {
    use super::*;

    fn credit(issued_ns: i64) -> IssuedCredit {
        IssuedCredit::new(
            0,
            issued_ns,
            Uuid::nil(),
            "conversation".to_owned(),
            "session".to_owned(),
            "correlation".to_owned(),
            0,
            1,
            0,
            None,
            1,
            None,
            None,
            0,
            None,
            None,
            TurnAccounting::Session,
        )
    }

    #[test]
    fn admit_ns_is_the_local_issue_stamp_without_an_override() {
        let credit = credit(1_000);
        assert_eq!(credit.admit_override_ns, None);
        assert_eq!(credit.admit_ns(), 1_000);
    }

    #[test]
    fn admit_ns_prefers_the_cross_host_override() {
        let mut credit = credit(1_000);
        credit.admit_override_ns = Some(250);
        assert_eq!(credit.admit_ns(), 250);
        // The local stamp is untouched: scheduling, pacing and adaptive window
        // sampling keep reading it.
        assert_eq!(credit.issued_ns, 1_000);
    }
}
