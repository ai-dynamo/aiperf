// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Node-level agentic replay credits.
//!
//! # Why a node credit, not a whole-trace credit
//!
//! A graph credit names one whole authored trace and the receiving worker group
//! executes its entire lowered DAG atomically. Trajectory WEKA `agentic_replay`
//! cannot be expressed that way: its lane selection, root recycling, warmup
//! handoff, join gates and cross-lane phase-start alignment are global
//! scheduling state that only the controller's single agentic driver holds. So
//! under controller-owned routing the controller runs that driver unchanged and
//! routes each individual turn it issues — one node of one realized tree
//! instance — as its own credit.
//!
//! [`AgenticTurnIdentity`] is that node's identity. It never carries a request
//! body: the executing worker group rebuilds the body from its own compiled
//! copy of the same dataset with
//! [`SampledSession::build_turn_at`](aiperf_core::dispatch::turn::SampledSession::build_turn_at),
//! which is faithful for agentic replay because its dataset is compiled with
//! authored responses (`DeltasWithResponses`): no turn's body depends on a live
//! model reply. Records are produced where the request runs, on the worker
//! group, exactly as on every other distributed path.
//!
//! # Fail-closed rebuild
//!
//! The controller builds every node's full request body (its driver needs the
//! built turn) and ships a BLAKE3 digest of the exact wire bytes plus the
//! lowered phase index. [`rebuild_agentic_turn`] rebuilds the body on the
//! worker group and refuses the node unless the rebuilt **content** hashes to
//! the controller's digest and the node names this worker group's current
//! phase. A worker group with a different tokenizer revision, prompt corpus or
//! seed therefore cannot run a same-length, different-token prompt under the
//! controller's identity. Turn count, output cap and input length are compared
//! too, only so a refusal names which authored fact diverged.
//!
//! Each node is rebuilt from a fresh session (jump-resume from the compiled
//! dataset), never from a session the worker group cached for an earlier node:
//! nodes of one session may land on different worker groups, and a cached
//! session that already walked past a node's turn would refuse it. The session
//! is released after the build, so a worker group retains no per-session state
//! between nodes.

use std::num::NonZeroU32;

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use aiperf_core::dispatch::turn::{SessionValueBinding, TurnToSend};

/// Longest refusal cause a worker group reports to the controller, in bytes.
pub const MAX_NODE_REFUSAL_REASON_BYTES: usize = 4096;

/// Truncate a refusal cause to [`MAX_NODE_REFUSAL_REASON_BYTES`] on a UTF-8
/// boundary.
pub fn bounded_refusal_reason(reason: &str) -> String {
    if reason.len() <= MAX_NODE_REFUSAL_REASON_BYTES {
        return reason.to_owned();
    }
    let mut end = MAX_NODE_REFUSAL_REASON_BYTES;
    while !reason.is_char_boundary(end) {
        end -= 1;
    }
    reason[..end].to_owned()
}

/// Most session scalars one agentic node may rebind on the worker group.
///
/// Agentic replay binds exactly one today (the cache-bust marker digest); the
/// bound keeps a corrupted or hostile frame from forcing unbounded work.
pub const MAX_AGENTIC_SESSION_VALUES: usize = 8;

/// Largest single session scalar, in bytes, one agentic node may carry.
pub const MAX_AGENTIC_SESSION_VALUE_BYTES: usize = 1024;

/// Largest identity string (template id, session/correlation ids, marker text).
pub const MAX_AGENTIC_IDENTITY_STRING_BYTES: usize = 64 * 1024;

/// One controller-scheduled agentic replay turn: a single graph node of one
/// realized tree instance, never a whole trace.
///
/// Every field is either an identity the controller's driver minted (session
/// and correlation ids, the request uuid), a position in the shared compiled
/// dataset (template id, turn index), or an observation the worker group's
/// rebuild must reproduce exactly (turn count, output cap, input length).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgenticTurnIdentity {
    /// The request identity the controller's runtime admitted this turn under,
    /// exported as the record's `x_request_id`.
    pub request_uuid: Uuid,
    /// Compiled conversation (tree member template) this node replays.
    pub template_id: String,
    /// The member's minted live session id (the record's `x_correlation_id`).
    pub session_id: String,
    /// Per-request correlation id stamped by the controller's build.
    pub request_correlation_id: String,
    /// Zero-based original turn position within the template.
    pub turn_index: u32,
    /// Turn count the controller built this turn under.
    pub num_turns: u32,
    /// Output-token cap the controller's build resolved; the rebuild must match.
    pub max_output_tokens: u64,
    /// Input length the controller's build measured; the rebuild must match.
    pub input_length: u64,
    /// Session scalars bound before the controller built the body (the
    /// cache-bust marker digest), as `(splice key, value)` in key order.
    pub session_values: Vec<(u32, Vec<u8>)>,
    /// Static tree depth of the member (`0` for the root).
    pub agent_depth: u32,
    /// Whether the member was reached through a SPAWN (not FORK) branch.
    pub is_spawn: bool,
    /// The parent occurrence's live session id, absent for the root.
    pub parent_correlation_id: Option<String>,
    /// The tree instance's root id.
    pub root_correlation_id: Option<String>,
    /// Minted cache-bust marker text exported on the raw record.
    pub cache_bust_marker: Option<String>,
    /// Snake-case cache-bust target accompanying [`Self::cache_bust_marker`].
    pub cache_bust_target: Option<String>,
    /// The controller's lowered phase index (warmup barrier included) the node
    /// was issued in. A worker group refuses a node for any other phase.
    pub phase_index: u32,
    /// BLAKE3 digest of the exact request body bytes the controller built.
    pub body_digest: [u8; 32],
    /// The controller's driver sent this turn of a loop scenario for load,
    /// not measurement ([`TurnToSend::outside_slice`]). The slice marks are
    /// scheduling facts only the controller's driver knows (its lane cursors
    /// on the loop), so they cross the wire rather than being rebuilt.
    pub outside_slice: bool,
    /// The loop lane whose measured slice holds this turn
    /// ([`TurnToSend::slice_lane`]); never set together with
    /// [`Self::outside_slice`].
    pub slice_lane: Option<u32>,
    /// The generation limit the controller's build applied in place of the
    /// dataset's ([`TurnToSend::output_token_limit_override`]): one token on a
    /// priming turn. The rebuild derives its own from the phase and must match.
    pub output_token_limit_override: Option<NonZeroU32>,
}

/// BLAKE3 digest of a built turn's exact wire body.
pub fn turn_body_digest(turn: &TurnToSend) -> Result<[u8; 32]> {
    let body = turn.request_body.as_ref().ok_or_else(|| {
        anyhow!(
            "agentic node {} has no materialized request body",
            turn.uuid
        )
    })?;
    let wire = body
        .to_wire()
        .map_err(|error| anyhow!("agentic node {} body is not wire bytes: {error}", turn.uuid))?;
    Ok(*blake3::hash(&wire).as_bytes())
}

impl AgenticTurnIdentity {
    /// Capture a controller-built turn's node identity, binding the session
    /// scalars the controller's session actually holds.
    pub fn from_built_turn(turn: &TurnToSend, phase_index: u32) -> Result<Self> {
        let identity = Self {
            phase_index,
            body_digest: turn_body_digest(turn)?,
            request_uuid: turn.uuid,
            template_id: turn.conversation_id.clone(),
            session_id: turn.x_correlation_id.clone(),
            request_correlation_id: turn.request_correlation_id.clone(),
            turn_index: u32::try_from(turn.turn_index)
                .map_err(|_| anyhow!("agentic turn index {} exceeds u32", turn.turn_index))?,
            num_turns: u32::try_from(turn.num_turns)
                .map_err(|_| anyhow!("agentic turn count {} exceeds u32", turn.num_turns))?,
            max_output_tokens: turn.max_output_tokens as u64,
            input_length: turn.input_length as u64,
            session_values: turn
                .session
                .backend
                .bound_session_values()
                .into_iter()
                .map(|(key, value)| (key.0, value))
                .collect(),
            agent_depth: turn.agent_depth,
            is_spawn: turn.is_spawn,
            parent_correlation_id: turn.parent_correlation_id.clone(),
            root_correlation_id: turn.root_correlation_id.clone(),
            cache_bust_marker: turn.cache_bust_marker.clone(),
            cache_bust_target: turn.cache_bust_target.clone(),
            outside_slice: turn.outside_slice,
            slice_lane: turn.slice_lane,
            output_token_limit_override: turn.output_token_limit_override,
        };
        identity.validate()?;
        Ok(identity)
    }

    /// Enforce the static bounds a strict decoder applies to an inbound node.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.template_id.is_empty(),
            "agentic node has an empty template id"
        );
        ensure!(
            !self.session_id.is_empty(),
            "agentic node has an empty session id"
        );
        ensure!(
            self.turn_index < self.num_turns,
            "agentic node turn {} is outside its {} turn(s)",
            self.turn_index,
            self.num_turns
        );
        ensure!(
            !(self.outside_slice && self.slice_lane.is_some()),
            "agentic node is marked both outside every loop slice and inside lane {:?}'s slice",
            self.slice_lane
        );
        ensure!(
            self.session_values.len() <= MAX_AGENTIC_SESSION_VALUES,
            "agentic node carries {} session values (limit {MAX_AGENTIC_SESSION_VALUES})",
            self.session_values.len()
        );
        let mut previous = None;
        for (key, value) in &self.session_values {
            ensure!(
                value.len() <= MAX_AGENTIC_SESSION_VALUE_BYTES,
                "agentic node session value exceeds {MAX_AGENTIC_SESSION_VALUE_BYTES} bytes"
            );
            ensure!(
                previous.is_none_or(|previous| previous < *key),
                "agentic node session values are not in strictly increasing key order"
            );
            previous = Some(*key);
        }
        for text in [
            Some(&self.template_id),
            Some(&self.session_id),
            Some(&self.request_correlation_id),
            self.parent_correlation_id.as_ref(),
            self.root_correlation_id.as_ref(),
            self.cache_bust_marker.as_ref(),
            self.cache_bust_target.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                text.len() <= MAX_AGENTIC_IDENTITY_STRING_BYTES,
                "agentic node identity string exceeds {MAX_AGENTIC_IDENTITY_STRING_BYTES} bytes"
            );
        }
        Ok(())
    }
}

/// How a worker group's agentic phase materializes the turns it is handed.
///
/// The output cap is phase-level build policy (one token on baseline and
/// accelerated warmup, the recorded cap on profiling), derived by the worker
/// group from its own lowered phase exactly as the single-process driver derives
/// it, then checked
/// against the controller's observation on every node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AgenticCreditMode {
    /// Output-token cap the phase's build options apply.
    pub output_token_limit: Option<NonZeroU32>,
}

/// Rebuild the turn an agentic node names over this worker group's dataset.
///
/// Fails closed on any divergence from what the controller built: a worker
/// group must never execute a different request under the controller's
/// identity.
pub fn rebuild_agentic_turn(
    conversations: &dyn crate::multiturn::ConversationSource,
    identity: &AgenticTurnIdentity,
    mode: AgenticCreditMode,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
    phase_index: u32,
) -> Result<TurnToSend> {
    identity.validate()?;
    ensure!(
        identity.phase_index == phase_index,
        "agentic node for template {} turn {} was issued in lowered phase {}, but this worker \
         group is executing phase {phase_index}; refusing to run it under another phase's \
         identity",
        identity.template_id,
        identity.turn_index,
        identity.phase_index
    );
    // Rebuild from the compiled dataset, never from a session cached for an
    // earlier node of this session (see the module docs).
    conversations.release_session(&identity.session_id);
    let turn = rebuild_from_fresh_session(conversations, identity, mode, phase);
    conversations.release_session(&identity.session_id);
    turn
}

fn rebuild_from_fresh_session(
    conversations: &dyn crate::multiturn::ConversationSource,
    identity: &AgenticTurnIdentity,
    mode: AgenticCreditMode,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
) -> Result<TurnToSend> {
    let session = conversations.session_for(&identity.template_id, identity.session_id.clone())?;
    for (key, value) in &identity.session_values {
        match session
            .bind_session_value(aiperf_core::segment_store::program::SpliceKey(*key), value)?
        {
            SessionValueBinding::Bound | SessionValueBinding::Unused => {}
            SessionValueBinding::Unsupported => bail!(
                "agentic node binds a session value this worker group's session backend cannot \
                 bind (template {})",
                identity.template_id
            ),
        }
    }
    let mut turn = session.build_turn_at(
        identity.turn_index as usize,
        Some(identity.num_turns as usize),
        aiperf_core::dispatch::turn::TurnBuildOptions {
            phase,
            output_token_limit: mode.output_token_limit,
            // This is reconstruction of a controller-issued request, not a
            // second producer claiming a new identity for the same turn.
            request_id: Some(identity.request_uuid),
            ..Default::default()
        },
    )?;
    // The phase's priming override first: it also changes the output cap, so
    // the authored-facts check below would otherwise name the wrong cause.
    ensure!(
        turn.output_token_limit_override == identity.output_token_limit_override,
        "agentic node rebuild applied generation limit override {:?} at template {} turn {}, but \
         the controller built it under {:?}; the worker group lowered this phase's priming \
         differently from the controller",
        turn.output_token_limit_override.map(NonZeroU32::get),
        identity.template_id,
        identity.turn_index,
        identity.output_token_limit_override.map(NonZeroU32::get)
    );
    // Authored facts first, so a refusal names which one diverged; the body
    // digest below is what proves the content is the controller's.
    let observed = (
        turn.conversation_id.as_str(),
        turn.num_turns as u64,
        turn.max_output_tokens as u64,
        turn.input_length as u64,
    );
    let expected = (
        identity.template_id.as_str(),
        u64::from(identity.num_turns),
        identity.max_output_tokens,
        identity.input_length,
    );
    ensure!(
        observed == expected,
        "agentic node rebuild diverged from the controller's build at turn {}: controller built \
         (conversation, turns, max_output_tokens, input_length) = {expected:?}, this worker \
         group rebuilt {observed:?}; the worker group's tokenizer, prompt corpus, seed or \
         dataset lowering differs from the controller's",
        identity.turn_index
    );
    let rebuilt = turn_body_digest(&turn)?;
    ensure!(
        rebuilt == identity.body_digest,
        "agentic node rebuild produced different request body content than the controller \
         built for template {} turn {} (body digest {} vs controller {}); the worker group's \
         tokenizer, prompt corpus, seed or endpoint materialization differs from the \
         controller's",
        identity.template_id,
        identity.turn_index,
        blake3::Hash::from(rebuilt).to_hex(),
        blake3::Hash::from(identity.body_digest).to_hex()
    );
    turn.request_correlation_id = identity.request_correlation_id.clone();
    turn.agent_depth = identity.agent_depth;
    turn.is_spawn = identity.is_spawn;
    turn.parent_correlation_id = identity.parent_correlation_id.clone();
    turn.root_correlation_id = identity.root_correlation_id.clone();
    turn.cache_bust_marker = identity.cache_bust_marker.clone();
    turn.cache_bust_target = identity.cache_bust_target.clone();
    turn.outside_slice = identity.outside_slice;
    turn.slice_lane = identity.slice_lane;
    Ok(turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> AgenticTurnIdentity {
        AgenticTurnIdentity {
            request_uuid: Uuid::nil(),
            template_id: "trace-a::root".into(),
            session_id: "session".into(),
            request_correlation_id: "request".into(),
            turn_index: 1,
            num_turns: 3,
            max_output_tokens: 16,
            input_length: 128,
            session_values: vec![(7, b"0123456789ab".to_vec())],
            agent_depth: 1,
            is_spawn: true,
            parent_correlation_id: Some("parent".into()),
            root_correlation_id: Some("root".into()),
            cache_bust_marker: None,
            cache_bust_target: None,
            phase_index: 0,
            body_digest: [7; 32],
            outside_slice: false,
            slice_lane: Some(2),
            output_token_limit_override: None,
        }
    }

    #[tokio::test]
    async fn worker_reconstruction_preserves_issued_identity_without_claiming_again() {
        let mut source =
            crate::scheduling::test_util::synthetic_prepared_source(1, 4, 2, None, "m").await;
        let session = source.next(None).unwrap();
        let issued = session.build_first_turn(None, Default::default()).unwrap();
        let node = AgenticTurnIdentity::from_built_turn(&issued, 0).unwrap();
        let mint = source.identity_mint().unwrap();
        let before = mint.borrow().len();
        assert!(before > 0, "the producer really claimed its identity");
        for _ in 0..2 {
            let rebuilt = rebuild_agentic_turn(
                source.as_ref(),
                &node,
                AgenticCreditMode {
                    output_token_limit: None,
                },
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                0,
            )
            .unwrap();
            assert_eq!(rebuilt.uuid, issued.uuid, "worker preserves producer UUID");
            assert_eq!(turn_body_digest(&rebuilt).unwrap(), node.body_digest);
            assert_eq!(
                mint.borrow().len(),
                before,
                "reconstruction must not mint a UUID and discard it after building"
            );
        }
    }

    async fn issued_turn(
        output_token_limit: Option<NonZeroU32>,
    ) -> (Box<dyn crate::multiturn::ConversationSource>, TurnToSend) {
        let mut source =
            crate::scheduling::test_util::synthetic_prepared_source(1, 4, 2, None, "m").await;
        let session = source.next(None).unwrap();
        let issued = session
            .build_first_turn(
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    output_token_limit,
                    ..Default::default()
                },
            )
            .unwrap();
        (source, issued)
    }

    fn rebuild(
        source: &dyn crate::multiturn::ConversationSource,
        node: &AgenticTurnIdentity,
        output_token_limit: Option<NonZeroU32>,
    ) -> Result<TurnToSend> {
        rebuild_agentic_turn(
            source,
            node,
            AgenticCreditMode { output_token_limit },
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            0,
        )
    }

    #[tokio::test]
    async fn loop_slice_marks_survive_the_worker_rebuild() {
        for (outside_slice, slice_lane) in [(false, Some(3)), (true, None), (false, None)] {
            let (source, mut issued) = issued_turn(None).await;
            issued.outside_slice = outside_slice;
            issued.slice_lane = slice_lane;
            let node = AgenticTurnIdentity::from_built_turn(&issued, 0).unwrap();
            assert_eq!(
                (node.outside_slice, node.slice_lane),
                (outside_slice, slice_lane)
            );
            let rebuilt = rebuild(source.as_ref(), &node, None).unwrap();
            assert_eq!(rebuilt.outside_slice, outside_slice);
            assert_eq!(rebuilt.slice_lane, slice_lane);
            // Exported on the worker group's record through the issued credit.
            let credit = rebuilt.to_issued_credit(1, 0, None);
            assert_eq!(
                (credit.outside_slice, credit.slice_lane),
                (outside_slice, slice_lane)
            );
        }
    }

    #[tokio::test]
    async fn a_one_token_primer_rebuilds_as_one_token_and_a_mismatch_is_refused() {
        let one = crate::phase_decision::agentic_replay::agentic_output_token_limit(
            crate::phase_decision::agentic_replay::AgenticPhase::Warmup,
            None,
        );
        assert_eq!(one.map(NonZeroU32::get), Some(1));
        let (source, issued) = issued_turn(one).await;
        assert!(issued.asks_for_one_token());
        let node = AgenticTurnIdentity::from_built_turn(&issued, 0).unwrap();
        assert_eq!(node.output_token_limit_override, one);
        let rebuilt = rebuild(source.as_ref(), &node, one).unwrap();
        assert!(rebuilt.asks_for_one_token());
        assert!(rebuilt.to_issued_credit(1, 0, None).asks_for_one_token);

        // A worker group that lowered the phase without the primer override
        // refuses the node and names the override, not the output cap.
        let error = rebuild(source.as_ref(), &node, None).unwrap_err();
        assert!(
            error.to_string().contains("generation limit override None"),
            "{error:#}"
        );
    }

    #[test]
    fn a_node_both_outside_and_inside_a_slice_is_refused() {
        let node = AgenticTurnIdentity {
            outside_slice: true,
            slice_lane: Some(0),
            ..identity()
        };
        assert!(node.validate().is_err());
    }

    #[test]
    fn a_well_formed_node_validates() {
        identity().validate().unwrap();
    }

    #[test]
    fn a_turn_outside_its_template_is_refused() {
        let node = AgenticTurnIdentity {
            turn_index: 3,
            ..identity()
        };
        assert!(node.validate().is_err());
    }

    #[test]
    fn unbounded_or_unordered_session_values_are_refused() {
        let too_many = AgenticTurnIdentity {
            session_values: (0..=MAX_AGENTIC_SESSION_VALUES as u32)
                .map(|key| (key, Vec::new()))
                .collect(),
            ..identity()
        };
        assert!(too_many.validate().is_err());
        let too_large = AgenticTurnIdentity {
            session_values: vec![(0, vec![0; MAX_AGENTIC_SESSION_VALUE_BYTES + 1])],
            ..identity()
        };
        assert!(too_large.validate().is_err());
        let unordered = AgenticTurnIdentity {
            session_values: vec![(2, Vec::new()), (1, Vec::new())],
            ..identity()
        };
        assert!(unordered.validate().is_err());
    }

    #[test]
    fn empty_identities_are_refused() {
        assert!(
            AgenticTurnIdentity {
                template_id: String::new(),
                ..identity()
            }
            .validate()
            .is_err()
        );
        assert!(
            AgenticTurnIdentity {
                session_id: String::new(),
                ..identity()
            }
            .validate()
            .is_err()
        );
    }
}
