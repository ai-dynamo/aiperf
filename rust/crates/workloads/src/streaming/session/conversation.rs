// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-partition conversation session program.
//!
//! One coordinator owns every live conversation for a run. Fragments are joined
//! by `(stream_identity, StableSessionKey)` so a conversation spans arbitrary
//! partition boundaries; partition exhaustion is a decoder event and is never
//! session closure. Endpoint replies observed on the execution edge are folded
//! into the same transcript as authored turns, which is what makes an
//! authored/endpoint pair one durable, checkpointable unit.
//!
//! Inferred closure, missing-predecessor disposition, and quarantine tombstones
//! are decided by the checked policies in [`super::closure`]. Partition
//! exhaustion is never closure evidence, an unresolved declared predecessor is
//! held pending rather than given an invented disposition, and a quarantined
//! session is retired into a durable budgeted tombstone that a later fragment
//! extends instead of resurrecting.

use std::{cell::RefCell, collections::BTreeMap, mem::size_of, rc::Rc};

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use smallvec::SmallVec;

use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramId;

use crate::streaming::{
    action::{ActionExecutionEvent, EndpointSessionUpdate},
    budget::{BudgetError, BudgetLease, StreamingResourceBudget},
    eviction::RetainedProgramFrontier,
    failure::SessionFailureCode,
    format::{SessionWatermark, StreamingFormatDescriptor},
    identity::{
        ContentDigest, DuplicateDisposition, GlobalSequence, LogicalRecordReceipt,
        SessionCausalFrontier, StableActionId, StableOrderKey, StableRecordId, StableSessionKey,
        classify_logical_duplicate, stable_action_id_from_causes,
    },
    policy::{SessionTargetPolicy, TargetDivergence, TargetReplyFold, fold_target_reply},
    reliability::StreamingInputDomainIdentity,
    session::{
        DatasetActionSink, SessionClosureCapability, SessionCoordinatorError, SessionPlacement,
        SessionQuarantineTombstoneMap, SessionSealReceipt, SessionStateRetention,
        StreamingSessionCoordinator, StreamingSessionPrepareContext,
        StreamingSessionProgramDescriptor, StreamingSessionProgramFactory,
        ValidatedStreamingSessionProgramConfig,
        closure::{
            SessionCausalityLimits, SessionClosureDecision, SessionClosureEvidence,
            SessionClosurePolicy, SessionQuarantineClosureProof, validate_session_limits,
        },
    },
    source::SourceSeal,
    unit::{
        ActionContentLeaseSet, DatasetActionKind, DatasetActionV1, EventTimeUtc,
        ExecutableDatasetAction, RequestTokenLimits, SessionFragmentLease, SessionMutationV1,
        SessionRequestAction, SessionTerminalAction, SourcePosition, StateBudgetFailureCode,
        StreamingSessionFragment, UnitProvenance,
    },
};
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;

/// Stable registry identity of this session program.
pub const CONVERSATION_SESSION_PROGRAM_ID: &str = "conversation";

/// Canonical fragment schema this program joins.
pub const CONVERSATION_FRAGMENT_SCHEMA: &str = "aiperf.stream.session-fragment.v1";

/// Canonical action schema this program emits.
///
/// Matches `canonical_action_schema(DatasetActionKind::Request)`.
pub const CONVERSATION_ACTION_SCHEMA: &str = "aiperf.action.request.v1";

/// Monotonic version of one conversation's canonical retained state.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionStateVersion(u64);

impl SessionStateVersion {
    /// Version of a session that has incorporated nothing.
    pub const INITIAL: Self = Self(0);

    /// Return the underlying version number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Advance one version, refusing instead of wrapping.
    pub const fn next(self) -> Result<Self, SessionCoordinatorError> {
        match self.0.checked_add(1) {
            Some(value) => Ok(Self(value)),
            None => Err(SessionCoordinatorError::state_budget(
                StateBudgetFailureCode::ItemCapacity,
            )),
        }
    }
}

/// Cross-partition identity of one conversation.
///
/// The immutable partition is deliberately excluded: including it would make a
/// conversation unable to span partitions, which is this program's whole
/// purpose.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationSessionScope {
    stream_identity: ContentDigest,
    session_key: StableSessionKey,
}

impl ConversationSessionScope {
    /// Bind a frozen stream identity to one stable session key.
    #[must_use]
    pub const fn new(stream_identity: ContentDigest, session_key: StableSessionKey) -> Self {
        Self {
            stream_identity,
            session_key,
        }
    }

    /// Return the frozen semantic identity of the owning stream.
    #[must_use]
    pub const fn stream_identity(&self) -> ContentDigest {
        self.stream_identity
    }

    /// Return the stable session key joining fragments across partitions.
    #[must_use]
    pub const fn session_key(&self) -> StableSessionKey {
        self.session_key
    }

    /// Derive the stable external session ordinal reported as `session_num`.
    ///
    /// `as_bytes` returns `&[u8; 32]`, so the eight-byte prefix copy is total.
    /// BLAKE3 output is uniform, so any fixed prefix is as good a projection as
    /// any other, and the value is identical before and after a restart.
    #[must_use]
    pub fn stable_ordinal(&self) -> u64 {
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&self.session_key.as_bytes()[..8]);
        u64::from_le_bytes(prefix)
    }
}

/// Origin of one transcript entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptOrigin {
    /// The entry came from a decoded authored source mutation.
    Authored,
    /// The entry came from an observed endpoint session update.
    Endpoint,
}

/// One entry of a conversation's durable transcript.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptEntry {
    /// Authored conversation role.
    pub role: String,
    /// Canonical content bytes retained for re-ingestion on restart.
    pub content: Vec<u8>,
    /// Authored turn ordinal this entry belongs to.
    pub turn_ordinal: u64,
    /// Whether the entry was authored or produced by the endpoint.
    pub origin: TranscriptOrigin,
    /// Prefix-shared transcript root in the run's program arena.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<ProgramId>,
    /// KV-cache block hash IDs and block size for deferred trace requests.
    ///
    /// Present when the entry was folded from a [`crate::streaming::unit::DeferredRecordedRequestFragment`];
    /// absent for ordinary authored or endpoint-observed turns. At action-build
    /// time these are interned via [`LayeredSegmentBuilder::intern_trace_hash_ids`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_hash_ids: Option<(Vec<i64>, usize)>,
    /// Recorded generation limits carried into this authored turn's request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_token_limits: Option<RequestTokenLimits>,
    /// Stable source record that caused this authored turn.
    ///
    /// The action built from this entry binds its identity to this one record,
    /// not to every receipt the session has ever incorporated. Absent for
    /// endpoint-observed entries, which are a reply to an action rather than a
    /// causal source record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<StableRecordId>,
}

/// Restart-durable continuity facts for one conversation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationContinuity {
    scope: ConversationSessionScope,
    version: SessionStateVersion,
    folded_through_turn: Option<u64>,
    emitted_through_turn: Option<u64>,
    terminal_through_turn: Option<u64>,
    next_causal_ordinal: u64,
    pending_close_reason: Option<String>,
    #[serde(default)]
    is_retiring: bool,
    #[serde(default)]
    has_emitted_close: bool,
}

impl ConversationContinuity {
    /// Begin continuity for a session that has incorporated nothing.
    #[must_use]
    pub const fn fresh(scope: ConversationSessionScope) -> Self {
        Self {
            scope,
            version: SessionStateVersion::INITIAL,
            folded_through_turn: None,
            emitted_through_turn: None,
            terminal_through_turn: None,
            next_causal_ordinal: 0,
            pending_close_reason: None,
            is_retiring: false,
            has_emitted_close: false,
        }
    }

    /// Borrow the cross-partition scope owning this continuity.
    #[must_use]
    pub const fn scope(&self) -> &ConversationSessionScope {
        &self.scope
    }

    /// Return the monotonic retained-state version.
    #[must_use]
    pub const fn version(&self) -> SessionStateVersion {
        self.version
    }

    /// Return the authored turn ordinal emitted but not yet terminal.
    ///
    /// This is the exact set that must be re-emitted after a restart.
    #[must_use]
    pub const fn in_flight_turn(&self) -> Option<u64> {
        match (self.emitted_through_turn, self.terminal_through_turn) {
            (Some(emitted), Some(terminal)) if emitted > terminal => Some(emitted),
            (Some(emitted), None) => Some(emitted),
            _ => None,
        }
    }

    /// Whether a retained close reason has not yet been emitted.
    ///
    /// Producer-authored explicit closes and inferred retirements both set it.
    #[must_use]
    pub const fn has_pending_close(&self) -> bool {
        self.pending_close_reason.is_some()
    }
}

/// Validated startup-only configuration for the `conversation` program.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationProgramConfig {
    /// Maximum simultaneously live conversations.
    #[serde(default = "default_max_active_sessions")]
    pub max_active_sessions: usize,
    /// Maximum authored turns retained for one conversation.
    #[serde(default = "default_max_turns_per_session")]
    pub max_turns_per_session: u64,
    /// Maximum retained transcript bytes for one conversation.
    #[serde(default = "default_max_transcript_bytes")]
    pub max_transcript_bytes: usize,
    /// Maximum out-of-order authored turns held for one conversation.
    #[serde(default = "default_max_pending_mutations")]
    pub max_pending_mutations_per_session: usize,
    /// Maximum retained quarantine tombstones for this run.
    #[serde(default = "default_max_quarantine_tombstones")]
    pub max_quarantine_tombstones: usize,
    /// Inferred-closure and missing-predecessor policy.
    #[serde(default)]
    pub closure: SessionClosurePolicy,
    /// How an observed endpoint reply is disposed of.
    ///
    /// Defaults to `recorded_inputs`: a replay is a fixed script, so the reply
    /// is compared against the recording for divergence and then dropped, and
    /// later authored turns are emitted exactly as recorded. `target_closed_loop`
    /// instead retains the reply as the state later requests are built from.
    #[serde(default)]
    pub target_policy: SessionTargetPolicy,
}

const fn default_max_active_sessions() -> usize {
    4096
}

const fn default_max_turns_per_session() -> u64 {
    256
}

const fn default_max_transcript_bytes() -> usize {
    1 << 20
}

const fn default_max_pending_mutations() -> usize {
    16
}

const fn default_max_quarantine_tombstones() -> usize {
    4096
}

impl Default for ConversationProgramConfig {
    fn default() -> Self {
        Self {
            max_active_sessions: default_max_active_sessions(),
            max_turns_per_session: default_max_turns_per_session(),
            max_transcript_bytes: default_max_transcript_bytes(),
            max_pending_mutations_per_session: default_max_pending_mutations(),
            max_quarantine_tombstones: default_max_quarantine_tombstones(),
            closure: SessionClosurePolicy::default(),
            target_policy: SessionTargetPolicy::default(),
        }
    }
}

impl ConversationProgramConfig {
    fn validate_limits(self) -> Result<Self, SessionCoordinatorError> {
        if self.max_quarantine_tombstones == 0 {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnboundedCausalityState,
            ));
        }
        if let Some(deadline) = self.closure.inactivity_deadline_ns
            && deadline <= 0
        {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnboundedCausalityState,
            ));
        }
        // A zero bound is an unbounded causality state with extra steps, and the
        // shared refusal is what proves the authored policy can retire state.
        validate_session_limits(SessionCausalityLimits {
            max_active_sessions: Some(self.max_active_sessions),
            max_pending_per_session: Some(self.max_pending_mutations_per_session),
            max_retained_bytes_per_session: Some(self.max_transcript_bytes),
            missing_predecessor: self.closure.missing_predecessor,
        })?;
        if self.max_turns_per_session == 0 {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnboundedCausalityState,
            ));
        }
        Ok(self)
    }
}

/// Immutable registry metadata for the `conversation` session program.
pub static CONVERSATION_SESSION_PROGRAM: StreamingSessionProgramDescriptor =
    StreamingSessionProgramDescriptor {
        id: CONVERSATION_SESSION_PROGRAM_ID,
        description: "Cross-partition conversation session program",
        fragment_input_schemas: &[CONVERSATION_FRAGMENT_SCHEMA],
        action_schemas: &[
            CONVERSATION_ACTION_SCHEMA,
            "aiperf.action.session_terminal.v1",
        ],
        closure: &[
            SessionClosureCapability::ExplicitClose,
            SessionClosureCapability::MonotonicSequence,
            SessionClosureCapability::HardWatermark,
            SessionClosureCapability::FiniteSeal,
            SessionClosureCapability::LossyInactivity,
        ],
        retention: SessionStateRetention::BoundedMemory,
        placement: SessionPlacement::ControllerCanonical,
        supports_virtual_clock: true,
    };

/// Startup factory for the `conversation` session program.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingConversationProgramFactory;

impl StreamingSessionProgramFactory for StreamingConversationProgramFactory {
    fn descriptor(&self) -> &'static StreamingSessionProgramDescriptor {
        &CONVERSATION_SESSION_PROGRAM
    }

    fn validate(
        &self,
        authored: &RawValue,
        format: &StreamingFormatDescriptor,
        _workload: &WorkloadDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingSessionProgramConfig>, SessionCoordinatorError> {
        if !CONVERSATION_SESSION_PROGRAM
            .fragment_input_schemas
            .contains(&format.output_schema)
        {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }
        let config: ConversationProgramConfig =
            serde_json::from_str(authored.get()).map_err(|_| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
        Ok(Box::new(config.validate_limits()?))
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSessionProgramConfig>,
        context: &StreamingSessionPrepareContext,
    ) -> Result<Box<dyn StreamingSessionCoordinator>, SessionCoordinatorError> {
        // `Box<dyn ValidatedStreamingSessionProgramConfig>` itself satisfies the
        // blanket impl, so the erased value must be reached through an explicit
        // reborrow: `config.as_any()` would erase the box rather than the value.
        let config = *ValidatedStreamingSessionProgramConfig::as_any(config.as_ref())
            .downcast_ref::<ConversationProgramConfig>()
            .ok_or_else(|| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
        Ok(Box::new(StreamingConversationCoordinator::new(
            config,
            context,
            context.builder.clone(),
            context.programs.clone(),
        )))
    }
}

#[linkme::distributed_slice(crate::streaming::declaration::STREAMING_SESSION_PROGRAM_REGISTRATIONS)]
static CONVERSATION_SESSION_PROGRAM_DECLARATION:
    crate::streaming::declaration::StreamingSessionProgramRegistration =
    crate::streaming::declaration::StreamingSessionProgramRegistration {
        bundle_type_id:
            crate::streaming::declaration::builtin_streaming_session_programs_bundle_type_id,
        origin: crate::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(StreamingConversationProgramFactory),
        },
        id: "conversation",
        factory: || {
            ::std::sync::Arc::new(StreamingConversationProgramFactory)
                as ::std::sync::Arc<dyn crate::streaming::session::StreamingSessionProgramFactory>
        },
    };

#[derive(Debug)]
struct ConversationSession {
    continuity: ConversationContinuity,
    transcript: Vec<TranscriptEntry>,
    transcript_bytes: usize,
    receipts: BTreeMap<StableRecordId, LogicalRecordReceipt>,
    pending: BTreeMap<u64, PendingTurn>,
    last_action: Option<StableActionId>,
    last_provenance: UnitProvenance,
    last_stable_order: StableOrderKey,
    last_source_position: SourcePosition,
    first_source_position: SourcePosition,
    last_event_time: Option<EventTimeUtc>,
    needs_reemission: bool,
    // One lease per retained transcript entry, transferred from the pending
    // turn's own charge at fold (and acquired directly for endpoint replies).
    // A `BudgetLease` can only shrink, so a growing transcript charges
    // incrementally rather than reallocating a single lease and briefly
    // holding both charges.
    state_leases: Vec<BudgetLease>,
}

#[derive(Debug)]
struct PendingTurn {
    role: String,
    content: Vec<u8>,
    /// Stable source record this turn was folded from; the action's sole cause.
    record_id: StableRecordId,
    source_position: SourcePosition,
    event_time: Option<EventTimeUtc>,
    stable_order: StableOrderKey,
    predecessors: SmallVec<[StableRecordId; 2]>,
    provenance: UnitProvenance,
    /// KV-cache block hash IDs and block size for deferred trace entries.
    trace_hash_ids: Option<(Vec<i64>, usize)>,
    /// Recorded generation limits for this turn's executable request.
    request_token_limits: Option<RequestTokenLimits>,
    /// State charge for `content`, acquired at incorporation — before the turn
    /// is stored — and transferred into the session's transcript lease set when
    /// the turn folds. A rejected fold leaves the turn and this single charge
    /// untouched, so a retry neither loses nor doubles it.
    lease: BudgetLease,
}

/// Domain tag of the causal-frontier digest.
const FRONTIER_DIGEST_TAG: &[u8] = b"aiperf.stream.session.conversation.frontier.v1";
/// Width of the global sequence and of one session version in the digest input.
const FRONTIER_COUNTER_BYTES: usize = size_of::<u64>();
/// Width of one session key in the digest input.
const FRONTIER_SESSION_KEY_BYTES: usize = 32;
/// Bytes one live session contributes to the digest input.
const FRONTIER_SESSION_BYTES: usize = FRONTIER_SESSION_KEY_BYTES + FRONTIER_COUNTER_BYTES;
/// Offset of the global sequence in the digest input.
const FRONTIER_SEQUENCE_OFFSET: usize = FRONTIER_DIGEST_TAG.len();
/// Offset of the first session key in the digest input.
const FRONTIER_SESSIONS_OFFSET: usize = FRONTIER_SEQUENCE_OFFSET + FRONTIER_COUNTER_BYTES;

/// Incremental BLAKE3 tree over the causal-frontier digest input.
///
/// The frontier digest is `BLAKE3(tag ‖ next_global_sequence ‖ [(key, version)])`
/// over every live session in `sessions` order. Deriving it from scratch is
/// `O(live sessions)`, and a drain publishes one per fragment, so a run with `S`
/// live sessions and `F` fragments pays `O(S·F)` — quadratic in live sessions
/// once `F` grows with `S`.
///
/// The digest input is a fixed-shape byte stream whose only moving parts are the
/// 8-byte global sequence and one session's 8-byte version. This cache keeps the
/// BLAKE3 chaining value of every unchanged subtree and re-hashes only the chunks
/// that moved plus their ancestors, so a derivation costs `O(log chunks)` for a
/// byte-identical digest. A root with no children is a one-chunk input: it has
/// no parent to chain into, so it stores BLAKE3's root hash of the whole input
/// and reuses it rather than deriving a chaining value nothing reads. The tree
/// shape comes from
/// [`blake3::hazmat::left_subtree_len`] and the chaining values from
/// [`blake3::hazmat`], so the root is exactly `blake3::hash` of the same bytes.
/// [`StreamingConversationCoordinator::derive_frontier_uncached`] is the
/// from-scratch reference, and `derive_frontier` asserts the two agree in debug
/// builds.
#[derive(Debug, Default)]
struct FrontierDigestCache {
    /// The exact digest input: tag, sequence, then every session's key and version.
    bytes: Vec<u8>,
    /// Session keys in digest order.
    order: Vec<StableSessionKey>,
    /// `session_key -> index in order`. One coordinator owns exactly one stream
    /// identity, so session keys alone identify its scopes and digest order.
    positions: BTreeMap<StableSessionKey, usize>,
    /// Recursion-tree nodes; `nodes[root]` spans the whole input.
    nodes: Vec<FrontierNode>,
    /// Leaf node index per 1024-byte chunk.
    leaves: Vec<usize>,
    /// Root node index.
    root: usize,
    /// Chunk indices whose bytes moved since the last derivation.
    dirty: SmallVec<[usize; 2]>,
    /// Whether the session set moved and the tree must be rebuilt.
    needs_rebuild: bool,
}

/// One node of the incremental frontier digest tree.
#[derive(Debug)]
struct FrontierNode {
    /// Byte offset of this subtree in the digest input.
    start: usize,
    /// Byte length of this subtree.
    len: usize,
    /// BLAKE3 chaining value of this subtree, or the root hash when this node
    /// is the childless root of a one-chunk input.
    cv: [u8; 32],
    /// Parent node; absent only at the root.
    parent: Option<usize>,
    /// Left child; absent for a leaf chunk.
    left: Option<usize>,
    /// Right child; absent for a leaf chunk.
    right: Option<usize>,
}

/// BLAKE3 chaining value of one chunk of the digest input.
fn chunk_chaining_value(bytes: &[u8], offset: usize) -> [u8; 32] {
    use blake3::hazmat::HasherExt;
    let mut hasher = blake3::Hasher::new();
    hasher.set_input_offset(offset as u64);
    hasher.update(bytes);
    hasher.finalize_non_root()
}

impl FrontierDigestCache {
    /// Derive the frontier digest for the current session set and sequence.
    fn digest(
        &mut self,
        sessions: &BTreeMap<ConversationSessionScope, ConversationSession>,
        sequence: u64,
    ) -> [u8; 32] {
        // Every legitimate structural mutation announces invalidation. Keep
        // conservative recovery in release, but expose a missed announcement
        // in debug rather than silently paying a full rebuild every publish.
        let count_mismatch = self.order.len() != sessions.len();
        debug_assert!(
            self.needs_rebuild || self.nodes.is_empty() || !count_mismatch,
            "session-set mutation must invalidate the frontier cache"
        );
        if self.needs_rebuild || self.nodes.is_empty() || count_mismatch {
            self.rebuild(sessions, sequence);
            return self.root_digest();
        }
        self.set_sequence(sequence);
        self.rehash_dirty();
        self.root_digest()
    }

    /// Rebuild the whole tree from the live session set.
    fn rebuild(
        &mut self,
        sessions: &BTreeMap<ConversationSessionScope, ConversationSession>,
        sequence: u64,
    ) {
        self.bytes.clear();
        self.order.clear();
        // Preserve B-tree nodes for retained sessions; insert below updates
        // their ranks in place, and retain removes only retired membership.
        self.nodes.clear();
        self.dirty.clear();
        self.bytes.extend_from_slice(FRONTIER_DIGEST_TAG);
        self.bytes.extend_from_slice(&sequence.to_le_bytes());
        for (scope, session) in sessions {
            self.positions.insert(scope.session_key, self.order.len());
            self.order.push(scope.session_key);
            self.bytes.extend_from_slice(scope.session_key.as_bytes());
            self.bytes
                .extend_from_slice(&session.continuity.version.get().to_le_bytes());
        }
        let order = &self.order;
        self.positions
            .retain(|key, _| order.binary_search(key).is_ok());
        self.leaves
            .resize(self.bytes.len().div_ceil(blake3::CHUNK_LEN), usize::MAX);
        self.root = self.build(0, self.bytes.len());
        self.needs_rebuild = false;
    }

    /// Build the subtree covering `bytes[start..start + len]`, returning its node.
    fn build(&mut self, start: usize, len: usize) -> usize {
        if len <= blake3::CHUNK_LEN {
            // A leaf covering the whole input is also the root, so no parent
            // will ever chain its value: the frontier digest of one chunk or
            // less is BLAKE3's root hash of those bytes. Store that root hash
            // directly instead of a non-root chaining value that only
            // `root_digest` would ignore, plus a second hash of the same bytes.
            // Any other leaf is one chunk of a larger tree and keeps its
            // non-root chaining value.
            let cv = if start == 0 && len == self.bytes.len() {
                *blake3::hash(&self.bytes[start..start + len]).as_bytes()
            } else {
                chunk_chaining_value(&self.bytes[start..start + len], start)
            };
            let index = self.nodes.len();
            self.nodes.push(FrontierNode {
                start,
                len,
                cv,
                parent: None,
                left: None,
                right: None,
            });
            // A leaf always begins on a chunk boundary: the root starts at zero
            // and every right subtree starts after a power-of-two left subtree.
            self.leaves[start / blake3::CHUNK_LEN] = index;
            return index;
        }
        let left_len = blake3::hazmat::left_subtree_len(len as u64) as usize;
        let left = self.build(start, left_len);
        let right = self.build(start + left_len, len - left_len);
        let cv = blake3::hazmat::merge_subtrees_non_root(
            &self.nodes[left].cv,
            &self.nodes[right].cv,
            blake3::hazmat::Mode::Hash,
        );
        let index = self.nodes.len();
        self.nodes.push(FrontierNode {
            start,
            len,
            cv,
            parent: None,
            left: Some(left),
            right: Some(right),
        });
        self.nodes[left].parent = Some(index);
        self.nodes[right].parent = Some(index);
        index
    }

    /// Record a new global sequence, marking its chunk when the value moved.
    fn set_sequence(&mut self, sequence: u64) {
        // Before the first rebuild there is no byte stream to patch; the
        // pending rebuild reads the live sequence instead.
        if self.needs_rebuild || self.nodes.is_empty() {
            return;
        }
        let encoded = sequence.to_le_bytes();
        let slot = FRONTIER_SEQUENCE_OFFSET..FRONTIER_SEQUENCE_OFFSET + FRONTIER_COUNTER_BYTES;
        if self.bytes[slot.clone()] == encoded {
            return;
        }
        self.bytes[slot].copy_from_slice(&encoded);
        self.mark_dirty(FRONTIER_SEQUENCE_OFFSET, FRONTIER_COUNTER_BYTES);
    }

    /// Record a session's new version, marking its chunk when the value moved.
    fn set_version(&mut self, session_key: StableSessionKey, version: u64) {
        let Some(&index) = self.positions.get(&session_key) else {
            // A version for a session the cache has never seen means the session
            // set moved without a rebuild; rebuild rather than guess.
            self.needs_rebuild = true;
            return;
        };
        let offset =
            FRONTIER_SESSIONS_OFFSET + index * FRONTIER_SESSION_BYTES + FRONTIER_SESSION_KEY_BYTES;
        let encoded = version.to_le_bytes();
        let slot = offset..offset + FRONTIER_COUNTER_BYTES;
        if self.bytes[slot.clone()] == encoded {
            return;
        }
        self.bytes[slot].copy_from_slice(&encoded);
        self.mark_dirty(offset, FRONTIER_COUNTER_BYTES);
    }

    /// Announce that the live session set moved.
    fn invalidate_sessions(&mut self) {
        self.needs_rebuild = true;
    }

    /// Account the cache's heap storage in the memory census.
    ///
    /// The digest input, its session order and position index, the recursion
    /// tree and its leaf index, and any spilled dirty list are all owned by the
    /// cache and would otherwise be invisible to `record_memory`.
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        tracker.vector("streaming.conversation.frontier_digest.bytes", &self.bytes);
        tracker.vector("streaming.conversation.frontier_digest.order", &self.order);
        tracker.btree(
            "streaming.conversation.frontier_digest.positions",
            &self.positions,
        );
        tracker.vector("streaming.conversation.frontier_digest.nodes", &self.nodes);
        tracker.vector(
            "streaming.conversation.frontier_digest.leaves",
            &self.leaves,
        );
        tracker.small_vector("streaming.conversation.frontier_digest.dirty", &self.dirty);
    }

    fn mark_dirty(&mut self, offset: usize, len: usize) {
        // A counter write can straddle a chunk boundary. Version slots sit at
        // `FRONTIER_SESSIONS_OFFSET + index * FRONTIER_SESSION_BYTES +
        // FRONTIER_SESSION_KEY_BYTES`, which lands two bytes before the end of a
        // chunk at index 49, 177, 305, …; marking only the first chunk there
        // leaves the second chunk's chaining value stale, so `digest()` silently
        // diverges from `derive_frontier_uncached` — the equality check is a
        // `debug_assert` that release builds drop.
        if len == 0 {
            return;
        }
        let first = offset / blake3::CHUNK_LEN;
        let last = (offset + len - 1) / blake3::CHUNK_LEN;
        for chunk in first..=last {
            if !self.dirty.contains(&chunk) {
                self.dirty.push(chunk);
            }
        }
    }

    /// Re-hash every chunk that moved and the ancestors it feeds.
    fn rehash_dirty(&mut self) {
        while let Some(chunk) = self.dirty.pop() {
            let leaf = self.leaves[chunk];
            let (start, len) = (self.nodes[leaf].start, self.nodes[leaf].len);
            if self.nodes[leaf].parent.is_none() {
                // The root leaf of a one-chunk input has no parent: its stored
                // value is the root hash `root_digest` returns, so recompute
                // that root hash instead of a chaining value nothing reads.
                self.nodes[leaf].cv = *blake3::hash(&self.bytes[start..start + len]).as_bytes();
                continue;
            }
            self.nodes[leaf].cv = chunk_chaining_value(&self.bytes[start..start + len], start);
            self.rehash_ancestors(leaf);
        }
    }

    fn rehash_ancestors(&mut self, mut node: usize) {
        while let Some(parent) = self.nodes[node].parent {
            let (Some(left), Some(right)) = (self.nodes[parent].left, self.nodes[parent].right)
            else {
                debug_assert!(false, "a parent node always has both children");
                return;
            };
            let cv = blake3::hazmat::merge_subtrees_non_root(
                &self.nodes[left].cv,
                &self.nodes[right].cv,
                blake3::hazmat::Mode::Hash,
            );
            self.nodes[parent].cv = cv;
            node = parent;
        }
    }

    fn root_digest(&self) -> [u8; 32] {
        let root = &self.nodes[self.root];
        match (root.left, root.right) {
            (Some(left), Some(right)) => *blake3::hazmat::merge_subtrees_root(
                &self.nodes[left].cv,
                &self.nodes[right].cv,
                blake3::hazmat::Mode::Hash,
            )
            .as_bytes(),
            // A root with no children is a one-chunk input: `build` and
            // `rehash_dirty` store BLAKE3's root hash of the whole input in the
            // leaf, so return it instead of hashing the same bytes again.
            _ => root.cv,
        }
    }
}

/// Run-scoped owner of every live conversation.
#[derive(Debug)]
pub struct StreamingConversationCoordinator {
    program_semantic_digest: ContentDigest,
    stream_identity: ContentDigest,
    input_domain: StreamingInputDomainIdentity,
    limits: ConversationProgramConfig,
    state_budget: StreamingResourceBudget,
    sessions: BTreeMap<ConversationSessionScope, ConversationSession>,
    in_flight: BTreeMap<StableActionId, ConversationSessionScope>,
    tombstones: SessionQuarantineTombstoneMap,
    causal_frontier: SessionCausalFrontier,
    /// Whether retained state changed since `causal_frontier` was derived.
    ///
    /// The frontier folds the global sequence, every live session's key and
    /// version, and carries the latest event time. Session-set rebuilds cost
    /// O(live sessions log live sessions); stable-set version writes and tree
    /// patches use O(log live sessions) lookup plus O(log chunks) rehashing.
    /// A drain publishes the frontier after every event, and most events change
    /// none of those — a settled terminal with nothing newly ready, or a
    /// watermark no session closes under. Re-deriving then recomputes a value
    /// identical to the one already held, so this flag lets the publish reuse
    /// it. It is conservative: every setter of a frontier input sets it, and an
    /// unnecessary recompute is only a lost saving, never a wrong frontier. Any
    /// new writer of `next_global_sequence`, of a session's
    /// `continuity.version`, of the session map, or of `latest_event_time`
    /// owes the flag.
    frontier_stale: bool,
    /// Incremental tree behind [`Self::derive_frontier`].
    ///
    /// Every writer of `next_global_sequence`, of a session's
    /// `continuity.version`, or of the session map owes this cache the matching
    /// announcement; `derive_frontier` asserts the cached digest equals the
    /// from-scratch derivation in debug builds.
    frontier_cache: FrontierDigestCache,
    next_global_sequence: u64,
    /// Number of live sessions whose `needs_reemission` flag is set.
    ///
    /// Every fragment and every execution event replays retained emissions, so
    /// the empty case must not walk the whole live session map: this counter
    /// makes it one comparison. It is kept equal to the number of sessions with
    /// `needs_reemission` set; any new setter of that flag owes the increment.
    pending_reemissions: usize,
    /// Number of live sessions whose `continuity.is_retiring` flag is set.
    ///
    /// `has_pending_retirement` is polled on every cycle of the action-loop
    /// select, so it must not walk the live session map. `is_retiring` is
    /// monotone per session — set once and cleared only by removing the session
    /// — so a counter is an exact mirror of it.
    pending_retirements: usize,
    latest_event_time: Option<EventTimeUtc>,
    /// Shared layered segment builder. Transcript entries are interned
    /// as parentless content so dispatch-time body construction resolves
    /// handles through the frozen store.
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    /// Incremental frontier over every live session's transcript roots; a
    /// root is priced once against the arena and pinned until its session
    /// retires.
    retained_frontier: RetainedProgramFrontier,
}

impl StreamingConversationCoordinator {
    /// Construct one run-scoped coordinator from a validated configuration
    /// and the shared layered segment builder.
    #[must_use]
    pub fn new(
        config: ConversationProgramConfig,
        context: &StreamingSessionPrepareContext,
        builder: Rc<RefCell<LayeredSegmentBuilder>>,
        programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    ) -> Self {
        Self {
            program_semantic_digest: context.program_semantic_digest,
            stream_identity: context.stream_semantic_digest,
            input_domain: StreamingInputDomainIdentity::new(
                context.stream_semantic_digest,
                context.source_identity,
            ),
            limits: config,
            state_budget: context.session_state_budget.clone(),
            sessions: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            tombstones: SessionQuarantineTombstoneMap::new(
                context.run,
                context.session_state_budget.clone(),
                config.max_quarantine_tombstones,
            ),
            causal_frontier: SessionCausalFrontier {
                through_sequence: GlobalSequence::new(0),
                event_time: None,
                digest: ContentDigest::from_bytes([0; 32]),
            },
            next_global_sequence: 0,
            frontier_stale: true,
            frontier_cache: FrontierDigestCache::default(),
            pending_reemissions: 0,
            pending_retirements: 0,
            latest_event_time: None,
            builder,
            programs,
            retained_frontier: RetainedProgramFrontier::default(),
        }
    }

    /// Return the number of live conversations.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Borrow one conversation's restart-durable continuity facts.
    #[must_use]
    pub fn continuity(&self, scope: &ConversationSessionScope) -> Option<&ConversationContinuity> {
        self.sessions.get(scope).map(|session| &session.continuity)
    }

    /// Borrow one conversation's durable authored-and-endpoint transcript.
    #[must_use]
    #[cfg(any(test, feature = "test-util"))]
    pub fn transcript(&self, scope: &ConversationSessionScope) -> Option<&[TranscriptEntry]> {
        self.sessions
            .get(scope)
            .map(|session| session.transcript.as_slice())
    }

    async fn ingest_mutation(
        &mut self,
        mut fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.flush_reemissions(output).await?;
        let scope = ConversationSessionScope::new(self.stream_identity, fragment.session_key);
        if self
            .tombstones
            .contains(&self.input_domain, fragment.session_key)
        {
            // A retired session is never recreated. The later fragment is
            // excluded and checked-extends the retained frontier, which moves
            // the tombstone root and invalidates any prepared acknowledgement.
            return self.exclude_into_tombstone(fragment, output).await;
        }
        // Vocabulary acceptance precedes every state change, so an unaccepted
        // mutation never opens a session.
        let accepted = AcceptedMutation::classify(&mut fragment.mutation)?;
        let receipt = logical_receipt(&fragment, &accepted);

        if let Some(session) = self.sessions.get(&scope)
            && let Some(existing) = session.receipts.get(&fragment.record_id)
        {
            let disposition = classify_logical_duplicate(existing, &receipt).map_err(|_| {
                SessionCoordinatorError::session(SessionFailureCode::ConflictingMutation)
            })?;
            if matches!(disposition, DuplicateDisposition::Identical) {
                // Idempotent replay: dropping the fragment returns its charge.
                return Ok(());
            }
        }

        self.admit_session(scope, &fragment)?;
        self.incorporate(scope, fragment, accepted, receipt)?;
        self.drain_ready(scope, output).await
    }

    fn admit_session(
        &mut self,
        scope: ConversationSessionScope,
        fragment: &StreamingSessionFragment,
    ) -> Result<(), SessionCoordinatorError> {
        if self.sessions.contains_key(&scope) {
            return Ok(());
        }
        if self.sessions.len() >= self.limits.max_active_sessions {
            return Err(SessionCoordinatorError::state_budget(
                StateBudgetFailureCode::ItemCapacity,
            ));
        }
        self.frontier_stale = true;
        self.frontier_cache.invalidate_sessions();
        self.sessions.insert(
            scope,
            ConversationSession {
                continuity: ConversationContinuity::fresh(scope),
                transcript: Vec::new(),
                transcript_bytes: 0,
                receipts: BTreeMap::new(),
                pending: BTreeMap::new(),
                last_action: None,
                last_provenance: fragment.provenance.clone(),
                last_stable_order: fragment.stable_tie_break,
                last_source_position: fragment.source_position,
                first_source_position: fragment.source_position,
                last_event_time: fragment.event_time,
                needs_reemission: false,
                state_leases: Vec::new(),
            },
        );
        Ok(())
    }

    fn incorporate(
        &mut self,
        scope: ConversationSessionScope,
        fragment: StreamingSessionFragment,
        accepted: AcceptedMutation,
        receipt: LogicalRecordReceipt,
    ) -> Result<(), SessionCoordinatorError> {
        let limits = self.limits;
        // The fragment's own stable record is the turn's causal source; it is
        // captured before the mutation arm consumes the fragment.
        let record_id = fragment.record_id;
        let session = self.sessions.get_mut(&scope).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let next_version = session.continuity.version.next()?;

        match accepted {
            AcceptedMutation::Turn {
                role,
                content,
                turn_ordinal,
                trace_hash_ids,
                request_token_limits,
            } => {
                if turn_ordinal >= limits.max_turns_per_session {
                    return Err(SessionCoordinatorError::state_budget(
                        StateBudgetFailureCode::ItemCapacity,
                    ));
                }
                // The per-session byte cap covers everything this coordinator
                // retains for the session: folded transcript bytes plus every
                // other pending turn, not just the new turn in isolation.
                let pending_bytes = session
                    .pending
                    .values()
                    .map(|turn| turn.content.len())
                    .fold(0usize, usize::saturating_add);
                if session
                    .transcript_bytes
                    .saturating_add(pending_bytes)
                    .saturating_add(content.len())
                    > limits.max_transcript_bytes
                {
                    return Err(SessionCoordinatorError::state_budget(
                        StateBudgetFailureCode::ByteCapacity,
                    ));
                }
                if session.pending.contains_key(&turn_ordinal) {
                    // An ordinal already held pending under a different
                    // record identity is a producer conflict, not a replay.
                    return Err(SessionCoordinatorError::session(
                        SessionFailureCode::ConflictingMutation,
                    ));
                }
                if limits.max_pending_mutations_per_session == 0 {
                    return Err(SessionCoordinatorError::session(
                        SessionFailureCode::UnboundedCausalityState,
                    ));
                }
                // Capacity is checked before storage so a refused turn is
                // never inserted (and never acquires a charge) first.
                if session.pending.len() >= limits.max_pending_mutations_per_session {
                    return Err(SessionCoordinatorError::state_budget(
                        StateBudgetFailureCode::ItemCapacity,
                    ));
                }
                // Charge the turn before storing it: pending bytes are never
                // unaccounted between incorporation and fold. The fragment's
                // own lease is released first so the handoff peaks at
                // max(fragment, turn) rather than their sum, and this
                // synchronous section cannot interleave an observer between
                // release and acquire. The budget is borrowed field-wise
                // because `session` already borrows `self.sessions` mutably.
                drop(fragment.lease);
                let lease = self
                    .state_budget
                    .try_acquire(1, content.len())
                    .map_err(map_budget_error)?;
                session.continuity.has_emitted_close = false;
                session.pending.insert(
                    turn_ordinal,
                    PendingTurn {
                        role,
                        content,
                        record_id,
                        source_position: fragment.source_position,
                        event_time: fragment.event_time,
                        stable_order: fragment.stable_tie_break,
                        predecessors: fragment.predecessors.clone(),
                        provenance: fragment.provenance.clone(),
                        trace_hash_ids,
                        request_token_limits,
                        lease,
                    },
                );
            }
            AcceptedMutation::Close { reason } => {
                session.continuity.pending_close_reason = Some(reason);
                drop(fragment.lease);
            }
            AcceptedMutation::Inert => {
                // Metadata-only fragment (e.g. AgentEvent with recorded replay
                // facts). Executable token limits travel on the preceding
                // ConversationTurn, so this event needs no retained lease.
                drop(fragment.lease);
            }
        }

        session.receipts.insert(fragment.record_id, receipt);
        session.continuity.version = next_version;
        self.frontier_stale = true;
        self.frontier_cache
            .set_version(scope.session_key, next_version.get());
        session.last_provenance = fragment.provenance.clone();
        session.last_source_position = fragment.source_position;
        if fragment.event_time.is_some() {
            session.last_event_time = fragment.event_time;
        }
        if fragment.source_position < session.first_source_position {
            session.first_source_position = fragment.source_position;
        }
        self.observe_event_time(fragment.event_time);
        // The fragment's own lease was released by the mutation arm above: a
        // turn's bytes live under the pending turn's state charge (transferred
        // to the transcript lease set at fold); close and inert fragments
        // retain no content here.
        Ok(())
    }

    async fn drain_ready(
        &mut self,
        scope: ConversationSessionScope,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        while let Some(next_ordinal) = self.next_ready_ordinal(&scope) {
            self.fold_authored_turn(scope, next_ordinal)?;
            let action = self.build_request_action(scope, next_ordinal)?;
            let action_id = action.action_id();
            output.send_action(action).await?;
            self.record_emission(scope, next_ordinal, action_id)?;
        }
        self.settle_pending_close(scope, output).await?;
        self.publish_frontier(output).await
    }

    fn next_ready_ordinal(&self, scope: &ConversationSessionScope) -> Option<u64> {
        let session = self.sessions.get(scope)?;
        let next = session.continuity.folded_through_turn.map_or(0, |t| t + 1);
        let turn = session.pending.get(&next)?;
        // An unresolved declared predecessor is held, never given a
        // disposition here.
        turn.predecessors
            .iter()
            .all(|record| session.receipts.contains_key(record))
            .then_some(next)
    }

    fn fold_authored_turn(
        &mut self,
        scope: ConversationSessionScope,
        ordinal: u64,
    ) -> Result<(), SessionCoordinatorError> {
        let session = self.sessions.get_mut(&scope).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let turn = session.pending.get(&ordinal).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let prefix = session.transcript.last().and_then(|entry| entry.program);
        let mut builder = self.builder.borrow_mut();
        let mut programs = self.programs.borrow_mut();
        let handle = builder
            .try_transaction(|builder| {
                programs.try_transaction(|programs| {
                    let item = if let Some((ref ids, block_size)) = turn.trace_hash_ids {
                        let content = builder.intern_trace_hash_ids(ids, block_size)?;
                        aiperf_core::segment_store::program::PromptItem::TraceHashIds(content)
                    } else {
                        let content = builder
                            .intern_raw(serialize_turn_message(&turn.role, &turn.content))?;
                        aiperf_core::segment_store::program::PromptItem::Transcript(content)
                    };
                    // Recorded geometry is a complete request, not a conversation delta.
                    let prefix = if turn.trace_hash_ids.is_some() {
                        None
                    } else {
                        prefix
                    };
                    programs.node(prefix, &[item], 0, 0, builder)
                })
            })
            .map_err(|_| {
                SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
            })?;
        // The pending turn and its charge stay untouched when either writer
        // rejects above; on commit the same lease moves into the transcript's
        // lease set — no release and re-acquire, so a fold can neither
        // double-charge nor leave the entry uncharged.
        let turn = session.pending.remove(&ordinal).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        session.transcript_bytes = session.transcript_bytes.saturating_add(turn.content.len());
        session.transcript.push(TranscriptEntry {
            role: turn.role,
            content: turn.content,
            turn_ordinal: ordinal,
            origin: TranscriptOrigin::Authored,
            program: Some(handle),
            trace_hash_ids: turn.trace_hash_ids,
            request_token_limits: turn.request_token_limits,
            cause: Some(turn.record_id),
        });
        session.state_leases.push(turn.lease);
        // Pin the folded root only after both writers committed above, so a
        // rejected fold never enters the retained frontier.
        self.retained_frontier.track(handle);
        session.continuity.folded_through_turn = Some(ordinal);
        session.last_provenance = turn.provenance;
        session.last_stable_order = turn.stable_order;
        session.last_source_position = turn.source_position;
        if turn.event_time.is_some() {
            session.last_event_time = turn.event_time;
        }
        Ok(())
    }

    fn record_emission(
        &mut self,
        scope: ConversationSessionScope,
        ordinal: u64,
        action_id: StableActionId,
    ) -> Result<(), SessionCoordinatorError> {
        self.in_flight.insert(action_id, scope);
        self.next_global_sequence = self.next_global_sequence.saturating_add(1);
        self.frontier_stale = true;
        self.frontier_cache.set_sequence(self.next_global_sequence);
        let session = self.sessions.get_mut(&scope).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        session.continuity.emitted_through_turn = Some(ordinal);
        session.continuity.next_causal_ordinal = ordinal.saturating_add(1);
        session.last_action = Some(action_id);
        if session.needs_reemission {
            session.needs_reemission = false;
            self.pending_reemissions = self.pending_reemissions.saturating_sub(1);
        }
        Ok(())
    }

    /// Build one conversation-pair request over the whole accumulated transcript.
    ///
    /// Entries are parentless content referenced by prefix-shared transcript
    /// programs. Recorded geometry is represented by typed trace programs.
    /// The action retains only the program root; publication supplies its
    /// matching immutable content and program owners.
    ///
    /// The action identity is a pure function of program digest, session key,
    /// the stable record that caused this turn, and the authored turn ordinal,
    /// so re-deriving it after a restart yields the identical
    /// [`StableActionId`]. The cause set is bounded: binding it to every receipt
    /// the session has incorporated would make each action hash the whole
    /// receipt map (quadratic in turns) and would make the identity depend on
    /// fragment arrival interleaving rather than on the turn itself.
    fn build_request_action(
        &self,
        scope: ConversationSessionScope,
        causal_ordinal: u64,
    ) -> Result<ExecutableDatasetAction, SessionCoordinatorError> {
        let session = self.sessions.get(&scope).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let authored_turn = session.transcript.last().ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let leaf_handle = authored_turn.program.ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let cause = authored_turn_cause(session, causal_ordinal);
        let action_id = stable_action_id_from_causes(
            self.program_semantic_digest.as_bytes(),
            scope.session_key,
            cause.as_slice().iter().copied(),
            DatasetActionKind::Request,
            causal_ordinal,
        );
        let predecessors: SmallVec<[StableActionId; 2]> = session.last_action.into_iter().collect();
        // ProgramId is Copy — the content bytes live in the frozen
        // store, not the action payload. Use a zero-byte retained charge for
        // the envelope: ExecutableDatasetAction::new covers the action identity
        // and predecessors, which are Copy or small stack values.
        let retained = acquire_retained(&self.state_budget, 0)?;
        ExecutableDatasetAction::new(
            action_id,
            scope.session_key,
            predecessors,
            session.last_event_time,
            session.last_stable_order,
            session.last_source_position,
            session.last_provenance.clone(),
            DatasetActionV1::Request(SessionRequestAction {
                request: leaf_handle,
                request_token_limits: authored_turn.request_token_limits,
            }),
            ActionContentLeaseSet::from_retained(retained),
        )
        .map_err(map_budget_error)
    }

    async fn settle_pending_close(
        &mut self,
        scope: ConversationSessionScope,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let Some(session) = self.sessions.get(&scope) else {
            return Ok(());
        };
        if !session.continuity.has_pending_close()
            || self.in_flight.values().any(|owner| *owner == scope)
        {
            return Ok(());
        }
        if !session.pending.is_empty() {
            return Ok(());
        }
        let is_retiring = session.continuity.is_retiring;
        if !session.continuity.has_emitted_close {
            let action = self.build_terminal_action(scope)?;
            output.send_action(action).await?;
            self.next_global_sequence = self.next_global_sequence.saturating_add(1);
            self.frontier_stale = true;
            self.frontier_cache.set_sequence(self.next_global_sequence);
        }
        if is_retiring {
            self.retire_session(scope);
        } else if let Some(session) = self.sessions.get_mut(&scope) {
            session.continuity.has_emitted_close = true;
            session.continuity.pending_close_reason = None;
        }
        Ok(())
    }

    fn build_terminal_action(
        &self,
        scope: ConversationSessionScope,
    ) -> Result<ExecutableDatasetAction, SessionCoordinatorError> {
        let session = self.sessions.get(&scope).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let reason = session
            .continuity
            .pending_close_reason
            .clone()
            .ok_or_else(|| {
                SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
            })?;
        let cause = session
            .continuity
            .folded_through_turn
            .and_then(|ordinal| authored_turn_cause(session, ordinal));
        let action_id = stable_action_id_from_causes(
            self.program_semantic_digest.as_bytes(),
            scope.session_key,
            cause.as_slice().iter().copied(),
            DatasetActionKind::SessionTerminal,
            session.continuity.next_causal_ordinal,
        );
        let predecessors: SmallVec<[StableActionId; 2]> = session.last_action.into_iter().collect();
        let envelope = acquire_retained(&self.state_budget, reason.capacity())?;
        ExecutableDatasetAction::new(
            action_id,
            scope.session_key,
            predecessors,
            session.last_event_time,
            session.last_stable_order,
            session.last_source_position,
            session.last_provenance.clone(),
            DatasetActionV1::SessionTerminal(SessionTerminalAction { reason }),
            ActionContentLeaseSet::from_retained(envelope),
        )
        .map_err(map_budget_error)
    }

    /// Emit every action a session already produced before the last restart.
    ///
    /// The re-emitted action is byte-identical and carries the identical stable
    /// identity, so an action host keyed by [`StableActionId`] absorbs it as a
    /// duplicate submission rather than a second logical request.
    async fn flush_reemissions(
        &mut self,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        // Both `ingest_mutation` and `apply_execution` arm the replay on every
        // event, so the ordinary case (nothing to replay) must cost one
        // comparison rather than a walk of every live session.
        if self.pending_reemissions == 0 {
            return Ok(());
        }
        let pending: Vec<(ConversationSessionScope, u64)> = self
            .sessions
            .iter()
            .filter(|(_, session)| session.needs_reemission)
            .filter_map(|(scope, session)| {
                session
                    .continuity
                    .in_flight_turn()
                    .map(|ordinal| (*scope, ordinal))
            })
            .collect();
        for (scope, ordinal) in pending {
            let action = self.build_request_action(scope, ordinal)?;
            let action_id = action.action_id();
            output.send_action(action).await?;
            self.in_flight.insert(action_id, scope);
            if let Some(session) = self.sessions.get_mut(&scope) {
                if session.needs_reemission {
                    session.needs_reemission = false;
                    self.pending_reemissions = self.pending_reemissions.saturating_sub(1);
                }
                session.last_action = Some(action_id);
            }
        }
        Ok(())
    }

    async fn apply_watermark(
        &mut self,
        watermark: SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.flush_reemissions(output).await?;
        self.observe_event_time(Some(watermark.through));
        // A format watermark is soft completeness evidence. It closes a session
        // only through an authored inactivity deadline or the hard-watermark
        // policy; on its own it proves nothing about session closure.
        for (scope, proof) in self.closable_under_watermark(watermark.through) {
            self.request_retirement(scope, proof);
            self.settle_pending_close(scope, output).await?;
        }
        self.publish_frontier(output).await
    }

    /// Return every session the authored closure policy closes at `watermark`.
    fn closable_under_watermark(
        &self,
        watermark: EventTimeUtc,
    ) -> Vec<(ConversationSessionScope, SessionQuarantineClosureProof)> {
        self.sessions
            .iter()
            .filter_map(|(scope, session)| {
                let session_event_time = session.last_event_time?;
                let inactivity = self.limits.closure.decide(
                    SessionClosureEvidence::SoftWatermarkBelowDeadline {
                        watermark,
                        session_event_time,
                    },
                );
                let decision = match inactivity {
                    SessionClosureDecision::Wait => self.limits.closure.decide(
                        SessionClosureEvidence::HardWatermarkPastSession {
                            watermark,
                            session_event_time,
                        },
                    ),
                    closed => closed,
                };
                match decision {
                    SessionClosureDecision::Close(proof) => Some((*scope, proof)),
                    _ => None,
                }
            })
            .collect()
    }

    fn request_retirement(
        &mut self,
        scope: ConversationSessionScope,
        proof: SessionQuarantineClosureProof,
    ) {
        if let Some(session) = self.sessions.get_mut(&scope) {
            // Counted only on the transition: a session already retiring can
            // meet a later watermark and must not be counted twice.
            if !session.continuity.is_retiring {
                session.continuity.is_retiring = true;
                self.pending_retirements = self.pending_retirements.saturating_add(1);
            }
            session
                .continuity
                .pending_close_reason
                .get_or_insert_with(|| proof.tag().to_owned());
        }
    }

    /// Drop one session's live state and return its retained charge.
    fn retire_session(&mut self, scope: ConversationSessionScope) {
        if let Some(session) = self.sessions.remove(&scope) {
            self.frontier_stale = true;
            self.frontier_cache.invalidate_sessions();
            if session.continuity.is_retiring {
                self.pending_retirements = self.pending_retirements.saturating_sub(1);
            }
            if session.needs_reemission {
                self.pending_reemissions = self.pending_reemissions.saturating_sub(1);
            }
            self.in_flight.retain(|_, owner| *owner != scope);
            // Release this session's retained program pins; every pinned root
            // came from one of its transcript entries.
            for program in session.transcript.iter().filter_map(|entry| entry.program) {
                let released = self.retained_frontier.release(program);
                if !released {
                    tracing::warn!(
                        ?scope,
                        ?program,
                        "conversation retirement found no retained program pin"
                    );
                }
                debug_assert!(released, "retirement releases only tracked roots");
            }
            // `state_leases` release the retained transcript charge on drop.
            drop(session);
        }
    }

    /// Retire one session into a durable budgeted quarantine tombstone.
    ///
    /// The tombstone binds the run, exact input domain, session key, issue
    /// identity, retained causal frontier, and the checked closure proof; live,
    /// pending, and emitted state is retired in the same call.
    ///
    /// No live producer route selects this synchronous quarantine API:
    /// nothing maps an exhausted session- or record-scope retry budget to
    /// session quarantine, so the map is empty in production and the
    /// tombstone-exclusion arm of `ingest_mutation` is dormant. Whole-run
    /// cleanup is the transport backstop.
    pub fn quarantine_session(
        &mut self,
        session_key: StableSessionKey,
        issue_id: ContentDigest,
        closure_proof: SessionQuarantineClosureProof,
    ) -> Result<(), SessionCoordinatorError> {
        let scope = ConversationSessionScope::new(self.stream_identity, session_key);
        self.tombstones.install(
            self.input_domain.clone(),
            session_key,
            issue_id,
            self.causal_frontier.clone(),
            closure_proof,
        )?;
        self.retire_session(scope);
        Ok(())
    }

    /// Borrow the retained quarantine tombstone map.
    #[must_use]
    pub const fn tombstones(&self) -> &SessionQuarantineTombstoneMap {
        &self.tombstones
    }

    /// Exclude one fragment addressed to a retired session.
    async fn exclude_into_tombstone(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let session_key = fragment.session_key;
        self.observe_event_time(fragment.event_time);
        self.next_global_sequence = self.next_global_sequence.saturating_add(1);
        self.frontier_stale = true;
        self.frontier_cache.set_sequence(self.next_global_sequence);
        drop(fragment.lease);
        // Derive once and publish the same value: the tombstone extension and
        // the published frontier must agree, so the publish must not re-derive.
        self.causal_frontier = self.derive_frontier();
        self.frontier_stale = false;
        self.tombstones.extend_frontier(
            &self.input_domain,
            session_key,
            self.causal_frontier.clone(),
        )?;
        self.publish_frontier(output).await
    }

    async fn apply_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        // Callers must route this through the action host, never from inside a
        // terminal-lane record processor: that processor runs on the lane's
        // single drain owner and cannot hold `&mut` to this coordinator.
        self.flush_reemissions(output).await?;
        match event {
            ActionExecutionEvent::Admitted(_) | ActionExecutionEvent::FirstToken(_) => Ok(()),
            ActionExecutionEvent::SessionUpdate(update) => self.fold_endpoint_reply(update),
            ActionExecutionEvent::Terminal(receipt) => {
                let Some(scope) = self.in_flight.remove(&receipt.event.action_id) else {
                    return Ok(());
                };
                self.settle_terminal(scope, output).await
            }
        }
    }

    fn fold_endpoint_reply(
        &mut self,
        update: EndpointSessionUpdate,
    ) -> Result<(), SessionCoordinatorError> {
        // A missing update for an admitted action is absent state, not a fatal
        // invariant: the entry is simply not appended.
        let Some(scope) = self.in_flight.get(&update.event.action_id).copied() else {
            return Ok(());
        };
        let Some(session) = self.sessions.get(&scope) else {
            return Ok(());
        };
        // A deferred replay records no assistant text, so the recorded side is
        // empty and the comparison is vacuous. The comparison still happens,
        // because the divergence report is the only thing `recorded_inputs`
        // produces and suppressing it here would make the policy unobservable —
        // but it is decided before the payload is materialized: the `ReportOnly`
        // arm drops the observed bytes unread, so the default policy must not
        // copy them in the first place.
        let recorded: &[u8] = &[];
        let observed_bytes = update.payload.as_bytes();
        let fold = if self.limits.target_policy.retains_target_output() {
            fold_target_reply(self.limits.target_policy, recorded, observed_bytes.to_vec())
        } else {
            TargetReplyFold::ReportOnly(TargetDivergence {
                is_divergent: recorded != observed_bytes,
                recorded_len: recorded.len(),
                observed_len: observed_bytes.len(),
            })
        };
        let observed = match fold {
            TargetReplyFold::ReportOnly(divergence) => {
                // Nothing is retained: no lease is taken, the transcript does
                // not grow, and the retained-state version does not advance,
                // because retained state did not change. This is what stops a
                // `recorded_inputs` replay from re-sending prior replies on
                // every later turn.
                if !recorded.is_empty() && divergence.is_divergent {
                    tracing::debug!(
                        recorded_len = divergence.recorded_len,
                        observed_len = divergence.observed_len,
                        "recorded-inputs reply diverged from the recording"
                    );
                }
                return Ok(());
            }
            TargetReplyFold::Retain { observed, .. } => observed,
        };
        if session.transcript_bytes.saturating_add(observed.len())
            > self.limits.max_transcript_bytes
        {
            return Err(SessionCoordinatorError::state_budget(
                StateBudgetFailureCode::ByteCapacity,
            ));
        }
        let lease = self.acquire_state_lease(observed.len())?;
        let Some(session) = self.sessions.get_mut(&scope) else {
            return Ok(());
        };
        let prefix = session.transcript.last().and_then(|entry| entry.program);
        let reply_wire = serialize_turn_message("assistant", &observed);
        let mut builder = self.builder.borrow_mut();
        let mut programs = self.programs.borrow_mut();
        let handle = builder
            .try_transaction(|builder| {
                programs.try_transaction(|programs| {
                    let content = builder.intern_raw(&reply_wire)?;
                    programs.node(
                        prefix,
                        &[aiperf_core::segment_store::program::PromptItem::Transcript(
                            content,
                        )],
                        0,
                        0,
                        builder,
                    )
                })
            })
            .map_err(|_| {
                SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
            })?;
        let turn_ordinal = session.continuity.emitted_through_turn.unwrap_or(0);
        let next_version = session.continuity.version.next()?;
        session.continuity.version = next_version;
        self.frontier_stale = true;
        self.frontier_cache
            .set_version(scope.session_key, next_version.get());
        session.transcript_bytes = session.transcript_bytes.saturating_add(observed.len());
        session.transcript.push(TranscriptEntry {
            role: "assistant".to_string(),
            content: observed,
            turn_ordinal,
            origin: TranscriptOrigin::Endpoint,
            program: Some(handle),
            trace_hash_ids: None,
            request_token_limits: None,
            cause: None,
        });
        session.state_leases.push(lease);
        // Pin the folded reply's root only after both writers committed above.
        self.retained_frontier.track(handle);
        Ok(())
    }

    async fn settle_terminal(
        &mut self,
        scope: ConversationSessionScope,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        if let Some(session) = self.sessions.get_mut(&scope) {
            session.continuity.terminal_through_turn = session.continuity.emitted_through_turn;
        }
        self.drain_ready(scope, output).await
    }

    async fn seal_explicit(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.flush_reemissions(output).await?;
        // A finite seal is hard completeness evidence: a session that still
        // holds an unresolved causal gap can never complete, so it fails rather
        // than waiting forever, and the rest close under a verified seal.
        let sealed: Vec<(ConversationSessionScope, bool)> = self
            .sessions
            .iter()
            .map(|(scope, session)| (*scope, !session.pending.is_empty()))
            .collect();
        for (scope, has_causal_gap) in sealed {
            match self
                .limits
                .closure
                .decide(SessionClosureEvidence::FiniteSeal { has_causal_gap })
            {
                SessionClosureDecision::Close(proof) => {
                    self.request_retirement(scope, proof);
                    self.settle_pending_close(scope, output).await?;
                }
                SessionClosureDecision::Wait => {}
                SessionClosureDecision::Fail(code) => {
                    return Err(SessionCoordinatorError::session(code));
                }
            }
        }
        self.publish_frontier(output).await?;
        Ok(SessionSealReceipt {
            digest: self.seal_digest(&seal),
            causal_frontier: self.causal_frontier.clone(),
        })
    }

    fn seal_digest(&self, seal: &SourceSeal) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.stream.session.conversation.seal.v1");
        hasher.update(seal.digest.as_bytes());
        hasher.update(
            &seal
                .final_position
                .map_or(u64::MAX, SourcePosition::get)
                .to_le_bytes(),
        );
        hasher.update(self.stream_identity.as_bytes());
        hasher.update(&(self.sessions.len() as u64).to_le_bytes());
        for (scope, session) in &self.sessions {
            hasher.update(scope.session_key.as_bytes());
            hasher.update(&session.continuity.version.get().to_le_bytes());
        }
        ContentDigest::from_bytes(*hasher.finalize().as_bytes())
    }

    /// Derive the causal frontier from current retained state.
    ///
    /// The digest is `BLAKE3(tag ‖ sequence ‖ [(key, version)])` over every live
    /// session. It is derived through the incremental tree cache, which returns
    /// the identical bytes in `O(log chunks)` instead of `O(live sessions)`. The
    /// from-scratch derivation is retained as [`Self::derive_frontier_uncached`]
    /// and asserted equal in debug builds.
    fn derive_frontier(&mut self) -> SessionCausalFrontier {
        let digest = self
            .frontier_cache
            .digest(&self.sessions, self.next_global_sequence);
        debug_assert_eq!(
            digest,
            *self.derive_frontier_uncached().digest.as_bytes(),
            "incremental frontier digest must equal the from-scratch derivation",
        );
        SessionCausalFrontier {
            through_sequence: GlobalSequence::new(self.next_global_sequence),
            event_time: self.latest_event_time,
            digest: ContentDigest::from_bytes(digest),
        }
    }

    /// Derive the causal frontier from scratch, without the incremental cache.
    ///
    /// This is the reference definition of the frontier digest: the cache must
    /// reproduce it byte for byte.
    fn derive_frontier_uncached(&self) -> SessionCausalFrontier {
        let mut hasher = blake3::Hasher::new();
        hasher.update(FRONTIER_DIGEST_TAG);
        hasher.update(&self.next_global_sequence.to_le_bytes());
        for (scope, session) in &self.sessions {
            hasher.update(scope.session_key.as_bytes());
            hasher.update(&session.continuity.version.get().to_le_bytes());
        }
        SessionCausalFrontier {
            through_sequence: GlobalSequence::new(self.next_global_sequence),
            event_time: self.latest_event_time,
            digest: ContentDigest::from_bytes(*hasher.finalize().as_bytes()),
        }
    }

    async fn publish_frontier(
        &mut self,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        // Only re-derive when a digest input moved. The published value is
        // identical either way, so this changes cost, not emitted bytes.
        if self.frontier_stale {
            self.causal_frontier = self.derive_frontier();
            self.frontier_stale = false;
        }
        output
            .advance_causal_frontier(self.causal_frontier.clone())
            .await
    }

    fn observe_event_time(&mut self, event_time: Option<EventTimeUtc>) {
        let Some(candidate) = event_time else {
            return;
        };
        let observed = match self.latest_event_time {
            Some(existing) if existing >= candidate => existing,
            _ => candidate,
        };
        // The event-time watermark is carried by the published frontier even
        // though it is not part of its digest, so a monotonic advance must
        // invalidate the retained frontier too.
        if self.latest_event_time != Some(observed) {
            self.latest_event_time = Some(observed);
            self.frontier_stale = true;
        }
    }

    fn acquire_state_lease(&self, bytes: usize) -> Result<BudgetLease, SessionCoordinatorError> {
        self.state_budget
            .try_acquire(1, bytes)
            .map_err(map_budget_error)
    }
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for StreamingConversationCoordinator {
    fn has_pending_retirement(&self) -> bool {
        self.pending_retirements != 0
    }

    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;

        self.retained_frontier.record_memory(tracker);
        self.frontier_cache.record_memory(tracker);
        tracker.btree("streaming.conversation.sessions", &self.sessions);
        tracker.btree("streaming.conversation.in_flight", &self.in_flight);
        for session in self.sessions.values() {
            tracker.vector("streaming.conversation.transcript", &session.transcript);
            for entry in &session.transcript {
                tracker.string("streaming.conversation.transcript.role", &entry.role);
                tracker.vector("streaming.conversation.transcript.content", &entry.content);
                if let Some((hashes, _)) = &entry.trace_hash_ids {
                    tracker.vector("streaming.conversation.transcript.hashes", hashes);
                }
            }
            tracker.btree("streaming.conversation.receipts", &session.receipts);
            tracker.btree("streaming.conversation.pending", &session.pending);
            for pending in session.pending.values() {
                tracker.string("streaming.conversation.pending.role", &pending.role);
                tracker.vector("streaming.conversation.pending.content", &pending.content);
                tracker.small_vector(
                    "streaming.conversation.pending.predecessors",
                    &pending.predecessors,
                );
                if let Some((hashes, _)) = &pending.trace_hash_ids {
                    tracker.vector("streaming.conversation.pending.hashes", hashes);
                }
            }
            tracker.vector("streaming.conversation.state_leases", &session.state_leases);
            if let Some(reason) = &session.continuity.pending_close_reason {
                tracker.string("streaming.conversation.pending_close_reason", reason);
            }
        }
        // Their owning types do not expose allocation visitors yet.
        tracker.unknown("streaming.conversation.shared_budget_and_leases");
        tracker.unknown("streaming.conversation.quarantine_tombstones");
    }

    fn retained_program_frontier(
        &mut self,
        arena: &aiperf_core::segment_store::program::ProgramArena,
    ) -> Result<Option<u32>, crate::streaming::eviction::RetainedFrontierError> {
        self.retained_frontier.frontier(arena)
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.ingest_mutation(fragment, output).await
    }

    async fn advance_watermark(
        &mut self,
        watermark: SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.apply_watermark(watermark, output).await
    }

    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.apply_execution(event, output).await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.seal_explicit(seal, output).await
    }
}

/// Mutation vocabulary this program accepts, already projected to its content.
#[derive(Debug)]
enum AcceptedMutation {
    Turn {
        role: String,
        content: Vec<u8>,
        turn_ordinal: u64,
        /// KV-cache block hash IDs (as i64) and block size for deferred requests.
        trace_hash_ids: Option<(Vec<i64>, usize)>,
        /// Recorded generation limits for the executable request.
        request_token_limits: Option<RequestTokenLimits>,
    },
    Close {
        reason: String,
    },
    /// A metadata-only fragment that does not mutate the transcript or its
    /// executable request. AgentEvent retains recorded replay facts in the
    /// canonical archive; token limits travel on ConversationTurn instead.
    Inert,
}

impl AcceptedMutation {
    /// Project one mutation onto this program's content.
    ///
    /// The mutation is taken by `&mut` because the fragment that carries it is
    /// consumed by the same ingest call: the role and content are moved into
    /// session state instead of being copied out of a fragment that is dropped
    /// immediately afterwards.
    fn classify(mutation: &mut SessionMutationV1) -> Result<Self, SessionCoordinatorError> {
        match mutation {
            SessionMutationV1::ConversationTurn(turn) => Ok(Self::Turn {
                role: std::mem::take(&mut turn.role),
                content: std::mem::take(&mut turn.content),
                turn_ordinal: turn.turn_ordinal,
                trace_hash_ids: None,
                request_token_limits: turn.request_token_limits,
            }),
            SessionMutationV1::SessionClose(close) => Ok(Self::Close {
                reason: std::mem::take(&mut close.reason),
            }),
            // A deferred recorded request carries replay geometry but no
            // synthesized text content. Extract the complete-block hashes
            // and block size; the layered builder interns them at action-build
            // time via `intern_trace_hash_ids`.
            SessionMutationV1::DeferredRecordedRequest(fragment) => {
                let hashes = &fragment.replay.complete_block_hashes;
                let trace_hash_ids = if hashes.is_empty() {
                    None
                } else {
                    let ids: Vec<i64> = hashes.iter().map(|h| h.get() as i64).collect();
                    Some((ids, fragment.replay.block_size as usize))
                };
                Ok(Self::Turn {
                    role: "user".to_owned(),
                    content: Vec::new(),
                    turn_ordinal: 0,
                    trace_hash_ids,
                    request_token_limits: None,
                })
            }
            SessionMutationV1::AgentEvent(_) => Ok(Self::Inert),
            SessionMutationV1::GraphNode(_) | SessionMutationV1::GraphEdge(_) => Err(
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation),
            ),
        }
    }

    fn canonical_content_digest(&self) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.stream.session.conversation.content.v1");
        match self {
            Self::Turn {
                role,
                content,
                turn_ordinal,
                trace_hash_ids,
                request_token_limits,
            } => {
                hasher.update(&[0u8]);
                hasher.update(&turn_ordinal.to_le_bytes());
                hasher.update(&(role.len() as u64).to_le_bytes());
                hasher.update(role.as_bytes());
                hasher.update(&(content.len() as u64).to_le_bytes());
                hasher.update(content);
                // Trace hash IDs are the identity for deferred requests with no content.
                if let Some((ids, block_size)) = trace_hash_ids {
                    hasher.update(&(ids.len() as u64).to_le_bytes());
                    for id in ids {
                        hasher.update(&id.to_le_bytes());
                    }
                    hasher.update(&(*block_size as u64).to_le_bytes());
                }
                hasher.update(&[u8::from(request_token_limits.is_some())]);
                if let Some(limits) = request_token_limits {
                    hasher.update(&[u8::from(limits.min_tokens.is_some())]);
                    if let Some(min_tokens) = limits.min_tokens {
                        hasher.update(&min_tokens.to_le_bytes());
                    }
                    hasher.update(&[u8::from(limits.max_tokens.is_some())]);
                    if let Some(max_tokens) = limits.max_tokens {
                        hasher.update(&max_tokens.to_le_bytes());
                    }
                }
            }
            Self::Close { reason } => {
                hasher.update(&[1u8]);
                hasher.update(&(reason.len() as u64).to_le_bytes());
                hasher.update(reason.as_bytes());
            }
            Self::Inert => {
                hasher.update(&[2u8]);
                // Inert fragments carry no transcript content — their record_id
                // is the sole distinguishing field (already in the receipt).
            }
        }
        ContentDigest::from_bytes(*hasher.finalize().as_bytes())
    }
}

/// Return the stable source record that caused authored turn `ordinal`.
///
/// Authored entries are appended in strictly increasing turn order and endpoint
/// replies carry the ordinal of the turn they answer, so the transcript is
/// non-decreasing in `turn_ordinal`. The authored entry for one ordinal is
/// therefore found by binary search plus a scan of that ordinal's at-most-two
/// entries, never by walking the transcript.
fn authored_turn_cause(session: &ConversationSession, ordinal: u64) -> Option<StableRecordId> {
    let start = session
        .transcript
        .partition_point(|entry| entry.turn_ordinal < ordinal);
    session.transcript[start..]
        .iter()
        .take_while(|entry| entry.turn_ordinal == ordinal)
        .find(|entry| entry.origin == TranscriptOrigin::Authored)
        .and_then(|entry| entry.cause)
}

fn logical_receipt(
    fragment: &StreamingSessionFragment,
    accepted: &AcceptedMutation,
) -> LogicalRecordReceipt {
    LogicalRecordReceipt {
        record_id: fragment.record_id,
        content_digest: accepted.canonical_content_digest(),
        provenance: fragment.provenance.clone(),
    }
}

/// Serialize one conversation turn as a `{"role":"...","content":"..."}` JSON
/// object for parentless raw-content interning.
fn serialize_turn_message(role: &str, content: &[u8]) -> Bytes {
    use std::io::Write;
    let mut buf = Vec::with_capacity(32 + role.len() + content.len());
    let _ = write!(buf, "{{\"role\":\"{}\",\"content\":\"", role);
    // JSON-encode content bytes inline: escape backslash, quote, and control chars
    for &byte in content {
        match byte {
            b'\\' => buf.extend_from_slice(b"\\\\"),
            b'"' => buf.extend_from_slice(b"\\\""),
            b'\n' => buf.extend_from_slice(b"\\n"),
            b'\r' => buf.extend_from_slice(b"\\r"),
            b'\t' => buf.extend_from_slice(b"\\t"),
            b if b < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", b);
            }
            _ => buf.push(byte),
        }
    }
    buf.extend_from_slice(b"\"}");
    Bytes::from(buf)
}

fn acquire_retained(
    budget: &StreamingResourceBudget,
    bytes: usize,
) -> Result<crate::streaming::unit::RetainedContentLease, SessionCoordinatorError> {
    let lease = budget.try_acquire(1, bytes).map_err(map_budget_error)?;
    Ok(SessionFragmentLease::try_from(lease)
        .map_err(map_budget_error)?
        .into_retained())
}

const fn map_budget_error(error: BudgetError) -> SessionCoordinatorError {
    match error {
        BudgetError::CapacityUnavailable
        | BudgetError::RequestExceedsCapacity
        | BudgetError::ActionPayloadUndercharged { .. } => {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        }
        _ => SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use aiperf_core::segment_store::program::ProgramBuilder;

    use crate::streaming::{
        action::{
            ActionEventIdentity, ActionTerminalDisposition, ActionTerminalReceipt,
            BudgetedActionUpdate,
        },
        budget::BudgetLimits,
        identity::{
            ActionAttemptId, ImmutableObjectIdentity, LogicalReplayRunId, SessionOwnershipEpoch,
            stable_record_id_from_key, stable_session_key,
        },
        progress::StreamRunIdentity,
        reliability::{
            OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
            StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
        },
        unit::{AgentEventFragment, ConversationTurnFragment},
    };

    const NAMESPACE: &[u8] = b"aiperf.test.conversation.pending";

    #[derive(Debug, Default)]
    struct SilentReporter;

    #[async_trait(?Send)]
    impl StreamingIssueReporterEndpoint for SilentReporter {
        async fn report(
            &self,
            _issue: OrdinaryStreamingIssue,
        ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
            Ok(StreamingIssueReportStatus::Accepted)
        }
    }

    #[derive(Default)]
    struct CollectingSink {
        actions: Vec<ExecutableDatasetAction>,
        frontiers: Vec<SessionCausalFrontier>,
    }

    #[async_trait(?Send)]
    impl DatasetActionSink for CollectingSink {
        async fn send_action(
            &mut self,
            action: ExecutableDatasetAction,
        ) -> Result<(), SessionCoordinatorError> {
            self.actions.push(action);
            Ok(())
        }

        async fn advance_causal_frontier(
            &mut self,
            frontier: SessionCausalFrontier,
        ) -> Result<(), SessionCoordinatorError> {
            self.frontiers.push(frontier);
            Ok(())
        }
    }

    fn budget(items: usize, bytes: usize) -> StreamingResourceBudget {
        StreamingResourceBudget::new(BudgetLimits {
            max_items: items,
            max_bytes: bytes,
        })
        .expect("valid harness budget")
    }

    fn config(max_transcript_bytes: usize, max_pending: usize) -> ConversationProgramConfig {
        ConversationProgramConfig {
            max_active_sessions: 4,
            max_turns_per_session: 64,
            max_transcript_bytes,
            max_pending_mutations_per_session: max_pending,
            max_quarantine_tombstones: 1,
            closure: SessionClosurePolicy::default(),
            target_policy: SessionTargetPolicy::default(),
        }
    }

    fn harness(
        config: ConversationProgramConfig,
        state_budget: &StreamingResourceBudget,
    ) -> (
        StreamingConversationCoordinator,
        Rc<RefCell<LayeredSegmentBuilder>>,
        Rc<RefCell<ProgramBuilder>>,
    ) {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: state_budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: programs.clone(),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        (
            StreamingConversationCoordinator::new(
                config,
                &context,
                builder.clone(),
                programs.clone(),
            ),
            builder,
            programs,
        )
    }

    fn scope_for(session: &str) -> ConversationSessionScope {
        ConversationSessionScope::new(
            ContentDigest::from_bytes([4u8; 32]),
            stable_session_key(NAMESPACE, session.as_bytes()),
        )
    }

    fn no_predecessors() -> SmallVec<[StableRecordId; 2]> {
        SmallVec::new()
    }

    fn turn_fragment_at(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        record: &str,
        ordinal: u64,
        content: &[u8],
        event_time_ms: i64,
    ) -> StreamingSessionFragment {
        let mut fragment = turn_fragment(
            fragment_budget,
            session,
            record,
            ordinal,
            content,
            no_predecessors(),
        );
        fragment.event_time =
            Some(EventTimeUtc::new(event_time_ms * 1_000_000).expect("non-negative event time"));
        fragment
    }

    fn terminal_event(action_id: StableActionId) -> ActionExecutionEvent {
        ActionExecutionEvent::Terminal(ActionTerminalReceipt {
            event: ActionEventIdentity {
                action_id,
                attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                ownership_epoch: SessionOwnershipEpoch::new(0),
                event_ordinal: 0,
            },
            disposition: ActionTerminalDisposition::Completed,
        })
    }

    fn watermark_at(ms: i64) -> SessionWatermark {
        SessionWatermark {
            through: EventTimeUtc::new(ms * 1_000_000).expect("non-negative watermark"),
            digest: ContentDigest::from_bytes([0x78; 32]),
        }
    }

    fn turn_fragment(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        record: &str,
        ordinal: u64,
        content: &[u8],
        predecessors: SmallVec<[StableRecordId; 2]>,
    ) -> StreamingSessionFragment {
        let lease = SessionFragmentLease::try_from(
            fragment_budget
                .try_acquire(1, content.len())
                .expect("fragment charge fits the harness budget"),
        )
        .expect("one-item fragment lease");
        StreamingSessionFragment {
            record_id: stable_record_id_from_key(NAMESPACE, record.as_bytes()),
            session_key: stable_session_key(NAMESPACE, session.as_bytes()),
            source_position: SourcePosition::new(ordinal),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: None,
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors,
            mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
                role: "user".to_owned(),
                content: content.to_vec(),
                turn_ordinal: ordinal,
                request_token_limits: None,
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(ordinal),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    /// An inert metadata fragment: it acquires a receipt but mutates no
    /// transcript, pending turn, or closure state.
    fn inert_fragment(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        record: &str,
    ) -> StreamingSessionFragment {
        let lease = SessionFragmentLease::try_from(
            fragment_budget
                .try_acquire(1, 0)
                .expect("fragment charge fits the harness budget"),
        )
        .expect("one-item fragment lease");
        StreamingSessionFragment {
            record_id: stable_record_id_from_key(NAMESPACE, record.as_bytes()),
            session_key: stable_session_key(NAMESPACE, session.as_bytes()),
            source_position: SourcePosition::new(0),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: None,
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors: no_predecessors(),
            mutation: SessionMutationV1::AgentEvent(AgentEventFragment {
                event_kind: "playback".to_owned(),
                payload: Vec::new(),
                event_ordinal: 0,
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(0),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    /// Drive one session's single authored turn through to its terminal and
    /// return the emitted request and terminal identities.
    ///
    /// The two perturbation flags incorporate an extra fragment before turn 0
    /// without changing the turn itself: `held_later_turn` adds a later turn
    /// that stays pending (so it blocks closure and no terminal is emitted),
    /// and `inert` adds a metadata-only fragment that leaves closure intact.
    async fn single_turn_identities(
        held_later_turn: bool,
        inert: bool,
    ) -> (StableActionId, Option<StableActionId>) {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        if held_later_turn {
            coordinator
                .ingest(
                    turn_fragment_at(&fragments, "s", "r9", 9, b"later", 9),
                    &mut sink,
                )
                .await
                .expect("a turn with no turn 0 yet is held pending");
            assert!(sink.actions.is_empty(), "no action is ready yet");
        }
        if inert {
            coordinator
                .ingest(inert_fragment(&fragments, "s", "meta"), &mut sink)
                .await
                .expect("a metadata-only fragment is incorporated");
            assert!(sink.actions.is_empty(), "an inert fragment emits nothing");
        }
        coordinator
            .ingest(
                turn_fragment_at(&fragments, "s", "r0", 0, b"hello", 10),
                &mut sink,
            )
            .await
            .expect("turn 0 is admitted");
        let request = sink.actions.last().expect("request action").action_id();
        coordinator
            .observe_execution(terminal_event(request), &mut sink)
            .await
            .expect("the request settles");
        coordinator
            .advance_watermark(watermark_at(20), &mut sink)
            .await
            .expect("the watermark advances");
        let terminal = sink
            .actions
            .iter()
            .rev()
            .find(|action| matches!(action.payload(), DatasetActionV1::SessionTerminal(_)))
            .map(ExecutableDatasetAction::action_id);
        (request, terminal)
    }

    /// A request action's identity is bound to the record that caused it, not
    /// to every receipt the session has incorporated.
    ///
    /// Binding it to the whole receipt map made each action hash the entire
    /// map — quadratic in turns — and made the identity depend on fragment
    /// arrival interleaving rather than on the turn itself.
    #[tokio::test]
    async fn request_action_identity_ignores_unrelated_incorporated_receipts() {
        let (baseline, _) = single_turn_identities(false, false).await;
        let (loaded, _) = single_turn_identities(true, false).await;
        assert_eq!(
            baseline, loaded,
            "an unrelated already-incorporated turn must not change the request identity"
        );
    }

    /// A terminal action's identity is likewise bounded to the turn that closed
    /// the transcript, so an unrelated receipt does not change it either.
    #[tokio::test]
    async fn terminal_action_identity_ignores_unrelated_incorporated_receipts() {
        let (_, baseline) = single_turn_identities(false, false).await;
        let (_, loaded) = single_turn_identities(false, true).await;
        assert_eq!(
            baseline.expect("the baseline session closes"),
            loaded.expect("the loaded session closes"),
            "an unrelated already-incorporated receipt must not change the terminal identity"
        );
    }

    /// Every published frontier equals a freshly derived one.
    ///
    /// `publish_frontier` reuses the retained frontier when no digest input
    /// moved. That is only sound if the staleness flag is set at every writer
    /// of the global sequence, of a session version, and of the session map, so
    /// this drives each of those transitions and re-derives independently after
    /// every published frontier.
    #[tokio::test]
    async fn published_frontier_always_matches_a_fresh_derivation() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(
                turn_fragment_at(&fragments, "a", "a0", 0, &[1u8; 8], 10),
                &mut sink,
            )
            .await
            .expect("first turn is admitted");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "ingest that opens a session and advances the sequence"
        );

        let action = sink.actions.last().expect("request action").action_id();
        coordinator
            .observe_execution(terminal_event(action), &mut sink)
            .await
            .expect("terminal settles");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "a settled terminal with nothing newly ready reuses the frontier"
        );

        coordinator
            .advance_watermark(watermark_at(20), &mut sink)
            .await
            .expect("watermark advances");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "a watermark no session closes under reuses the frontier"
        );

        // A second session moves the session map and the sequence again.
        coordinator
            .ingest(
                turn_fragment_at(&fragments, "b", "b0", 0, &[2u8; 8], 30),
                &mut sink,
            )
            .await
            .expect("second session is admitted");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "a new session key enters the digest"
        );

        // Retirement removes a session key, which must invalidate the frontier.
        coordinator
            .quarantine_session(
                stable_session_key(NAMESPACE, b"a"),
                ContentDigest::from_bytes([9u8; 32]),
                SessionQuarantineClosureProof::AuthoredClose,
            )
            .expect("session quarantines");
        coordinator
            .advance_watermark(watermark_at(40), &mut sink)
            .await
            .expect("watermark after retirement");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "a retired session key leaves the digest"
        );
    }

    /// The incremental frontier digest equals the from-scratch derivation.
    ///
    /// The cache re-hashes only the chunks that moved, so every mutation that
    /// changes the digest input — a global-sequence advance, a session version
    /// bump, an endpoint fold, an admission, and a retirement — must invalidate
    /// the right nodes. The digest input here spans several BLAKE3 chunks, so a
    /// missed invalidation changes the root instead of hiding inside one chunk.
    #[tokio::test]
    async fn incremental_frontier_digest_matches_from_scratch() {
        const SESSIONS: usize = 96;
        let state = budget(4096, 1 << 24);
        let fragments = budget(4096, 1 << 24);
        let mut limits = config(1 << 20, 8);
        limits.max_active_sessions = SESSIONS;
        limits.max_turns_per_session = 8;
        // Retain endpoint output so an endpoint reply bumps the session version
        // through `fold_endpoint_reply`, a different writer than `incorporate`.
        limits.target_policy = SessionTargetPolicy::TargetClosedLoop;
        // Keep the watermark from closing sessions: this test drives the digest
        // inputs, not closure.
        limits.closure.honors_hard_watermark = false;
        let (mut coordinator, _, _) = harness(limits, &state);
        let mut sink = CollectingSink::default();
        let mut settled = 0;

        // 54 + 40 * 96 = 3894 bytes of digest input: four BLAKE3 chunks.
        for turn in 0..3u64 {
            for session in 0..SESSIONS {
                let key = format!("s{session:03}");
                let record = format!("{key}-t{turn}");
                coordinator
                    .ingest(
                        turn_fragment_at(
                            &fragments,
                            &key,
                            &record,
                            turn,
                            b"hi",
                            (turn as i64 + 1) * 10 + session as i64,
                        ),
                        &mut sink,
                    )
                    .await
                    .expect("authored turn is admitted");
                assert_eq!(
                    sink.frontiers.last(),
                    Some(&coordinator.derive_frontier_uncached()),
                    "ingest of session {session} turn {turn}",
                );

                let pending: Vec<StableActionId> = sink.actions[settled..]
                    .iter()
                    .map(ExecutableDatasetAction::action_id)
                    .collect();
                settled = sink.actions.len();
                for action_id in pending {
                    let reply = Bytes::from_static(b"reply");
                    let lease = state.try_acquire(1, reply.len()).expect("reply charge");
                    let payload = BudgetedActionUpdate::new(reply, lease).expect("one-item update");
                    coordinator
                        .observe_execution(
                            ActionExecutionEvent::SessionUpdate(EndpointSessionUpdate {
                                event: ActionEventIdentity {
                                    action_id,
                                    attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                                    ownership_epoch: SessionOwnershipEpoch::new(0),
                                    event_ordinal: 1,
                                },
                                payload,
                            }),
                            &mut sink,
                        )
                        .await
                        .expect("endpoint reply folds");
                    // The fold publishes no frontier of its own; the terminal
                    // below is the first publication that observes the bumped
                    // session version, and its digest must include it.
                    coordinator
                        .observe_execution(terminal_event(action_id), &mut sink)
                        .await
                        .expect("terminal settles");
                    assert_eq!(
                        sink.frontiers.last(),
                        Some(&coordinator.derive_frontier_uncached()),
                        "terminal for session {session} turn {turn}",
                    );
                }
            }
            coordinator
                .advance_watermark(watermark_at((turn as i64 + 1) * 10 + 1000), &mut sink)
                .await
                .expect("watermark advances");
            assert_eq!(
                sink.frontiers.last(),
                Some(&coordinator.derive_frontier_uncached()),
                "watermark after turn {turn}",
            );
        }

        // Retirement removes a session key from the middle of the digest input.
        coordinator
            .quarantine_session(
                stable_session_key(NAMESPACE, b"s047"),
                ContentDigest::from_bytes([9u8; 32]),
                SessionQuarantineClosureProof::AuthoredClose,
            )
            .expect("session quarantines");
        coordinator
            .advance_watermark(watermark_at(10_000), &mut sink)
            .await
            .expect("watermark after retirement");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "a retired session key leaves the digest",
        );
    }

    #[test]
    fn frontier_rebuild_reuses_leaf_capacity_and_removes_retired_positions() {
        let mut cache = FrontierDigestCache::default();
        cache.leaves.reserve(64);
        cache.leaves.resize(32, usize::MAX);
        let capacity = cache.leaves.capacity();
        cache
            .positions
            .insert(stable_session_key(NAMESPACE, b"retired"), 0);
        cache.rebuild(&BTreeMap::new(), 0);
        assert_eq!(cache.leaves.capacity(), capacity);
        assert_eq!(cache.leaves.len(), 1);
        assert!(cache.positions.is_empty());
        assert_eq!(cache.root_digest(), *blake3::hash(&cache.bytes).as_bytes());
    }

    /// Synthetic sessions in scope order, for digest-cache tests that do not
    /// need an admitted coordinator.
    fn cache_sessions(count: usize) -> BTreeMap<ConversationSessionScope, ConversationSession> {
        (0..count)
            .map(|index| {
                let scope = scope_for(&format!("cache-{index:03}"));
                (
                    scope,
                    ConversationSession {
                        continuity: ConversationContinuity::fresh(scope),
                        transcript: Vec::new(),
                        transcript_bytes: 0,
                        receipts: BTreeMap::new(),
                        pending: BTreeMap::new(),
                        last_action: None,
                        last_provenance: UnitProvenance {
                            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                            source_position: SourcePosition::new(0),
                            format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
                        },
                        last_stable_order: StableOrderKey::from_bytes([5u8; 32]),
                        last_source_position: SourcePosition::new(0),
                        first_source_position: SourcePosition::new(0),
                        last_event_time: None,
                        needs_reemission: false,
                        state_leases: Vec::new(),
                    },
                )
            })
            .collect()
    }

    /// A one-chunk frontier stores BLAKE3's root hash once and reuses it.
    ///
    /// A childless root has no parent to chain into, so the only derived value
    /// the cache can hold for it is the digest itself. Asserting the stored
    /// value equals the flat hash is a deterministic work control: an
    /// implementation that stores a non-root chunk chaining value there and
    /// hashes the input again in `root_digest` leaves `cv != flat`, so this
    /// fails if that redundant pass returns. Session counts straddle the
    /// one-chunk boundary exactly — the tag plus sequence plus 40 bytes per
    /// session is 1014 bytes for 24 sessions and 1054 for 25.
    #[test]
    fn a_one_chunk_frontier_stores_the_root_hash_once_across_the_chunk_transition() {
        let mut cache = FrontierDigestCache::default();
        let narrow = cache_sessions(24);
        cache.rebuild(&narrow, 7);
        assert!(cache.bytes.len() <= blake3::CHUNK_LEN);
        assert_eq!(cache.nodes.len(), 1, "one chunk builds exactly one node");
        let root = &cache.nodes[cache.root];
        assert_eq!(
            (root.left, root.right),
            (None, None),
            "the root has no children"
        );
        let flat = *blake3::hash(&cache.bytes).as_bytes();
        assert_eq!(
            root.cv, flat,
            "the only stored derivation must be the root hash"
        );
        assert_eq!(cache.root_digest(), flat);

        // Patching the sequence dirties the only chunk; the refreshed stored
        // value must still be the root hash, not an unread chaining value.
        cache.set_sequence(9);
        cache.rehash_dirty();
        let flat = *blake3::hash(&cache.bytes).as_bytes();
        assert_eq!(cache.nodes[cache.root].cv, flat);
        assert_eq!(cache.digest(&narrow, 9), flat);

        // One more session crosses into a two-chunk merge tree and back to one
        // chunk. Both derivatives must stay byte-identical to the flat hash.
        let wide = cache_sessions(25);
        cache.rebuild(&wide, 9);
        assert!(cache.bytes.len() > blake3::CHUNK_LEN);
        assert!(
            cache.nodes[cache.root].left.is_some(),
            "the root has children"
        );
        assert_eq!(cache.root_digest(), *blake3::hash(&cache.bytes).as_bytes());
        cache.rebuild(&narrow, 9);
        assert!(cache.bytes.len() <= blake3::CHUNK_LEN);
        assert_eq!(cache.root_digest(), *blake3::hash(&cache.bytes).as_bytes());
    }

    #[test]
    fn unannounced_session_count_change_is_detected_with_release_recovery() {
        let sessions = BTreeMap::new();
        let mut cache = FrontierDigestCache::default();
        cache.rebuild(&sessions, 0);
        cache
            .order
            .push(stable_session_key(NAMESPACE, b"unannounced"));
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cache.digest(&sessions, 0)));
        if cfg!(debug_assertions) {
            assert!(result.is_err(), "debug must detect a missing invalidation");
        } else {
            assert_eq!(result.unwrap(), *blake3::hash(&cache.bytes).as_bytes());
            assert!(
                cache.order.is_empty(),
                "release rebuild removes stale membership"
            );
        }
    }

    /// A counter write that straddles a BLAKE3 chunk boundary must dirty both
    /// chunks.
    ///
    /// Version slots sit at `FRONTIER_SESSIONS_OFFSET + index *
    /// FRONTIER_SESSION_BYTES + FRONTIER_SESSION_KEY_BYTES`, which is two bytes
    /// before the end of a chunk at index 49, 177, 305, … . Marking only
    /// `offset / CHUNK_LEN` leaves the second chunk's chaining value stale, and
    /// `digest()` then diverges from `derive_frontier_uncached` — silently,
    /// because the equality check is a `debug_assert` that release builds drop.
    ///
    /// Session names are not digest ranks: keys are hashed before ordering.
    /// Resolve the straddling rank from the built cache, seed its version at a
    /// carry boundary, then update only that session. A first-chunk-only
    /// negative control must disagree with a flat hash of the patched bytes.
    #[tokio::test]
    async fn a_straddling_version_write_dirties_both_chunks() {
        // 54 + 40 * 50 = 2054 bytes of digest input, so the slot for index 49
        // (offset 2046) spans chunks 1 and 2.
        const SESSIONS: usize = 50;
        let state = budget(4096, 1 << 24);
        let fragments = budget(4096, 1 << 24);
        let mut limits = config(1 << 20, 8);
        limits.max_active_sessions = SESSIONS;
        limits.max_turns_per_session = 8;
        limits.target_policy = SessionTargetPolicy::TargetClosedLoop;
        limits.closure.honors_hard_watermark = false;
        let (mut coordinator, _, _) = harness(limits, &state);
        let mut sink = CollectingSink::default();
        let mut settled = 0;

        for session in 0..SESSIONS {
            let key = format!("s{session:03}");
            let record = format!("{key}-t0");
            coordinator
                .ingest(
                    turn_fragment_at(&fragments, &key, &record, 0, b"hi", session as i64 + 1),
                    &mut sink,
                )
                .await
                .expect("authored turn is admitted");

            let pending: Vec<StableActionId> = sink.actions[settled..]
                .iter()
                .map(ExecutableDatasetAction::action_id)
                .collect();
            settled = sink.actions.len();
            for action_id in pending {
                let reply = Bytes::from_static(b"reply");
                let lease = state.try_acquire(1, reply.len()).expect("reply charge");
                let payload = BudgetedActionUpdate::new(reply, lease).expect("one-item update");
                coordinator
                    .observe_execution(
                        ActionExecutionEvent::SessionUpdate(EndpointSessionUpdate {
                            event: ActionEventIdentity {
                                action_id,
                                attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                                ownership_epoch: SessionOwnershipEpoch::new(0),
                                event_ordinal: 1,
                            },
                            payload,
                        }),
                        &mut sink,
                    )
                    .await
                    .expect("endpoint reply folds");
                coordinator
                    .observe_execution(terminal_event(action_id), &mut sink)
                    .await
                    .expect("terminal settles");
            }

            assert_eq!(
                sink.frontiers.last(),
                Some(&coordinator.derive_frontier_uncached()),
                "session {session} admission and settlement",
            );
        }

        // The versions above only reach 50, so little-endian 1 -> 50 changes
        // byte 2046 alone and never exercises chunk 2. Seed the straddling
        // session's version at the 16-bit boundary and advance it alone:
        // 65535 -> 65536 changes byte 2046 (chunk 1) and byte 2048 (chunk 2),
        // so an implementation that dirties only the first chunk leaves chunk
        // 2's chaining value stale and the digest diverges here.
        let (&straddling, &rank) = coordinator
            .frontier_cache
            .positions
            .iter()
            .find(|(_, rank)| {
                let offset = FRONTIER_SESSIONS_OFFSET
                    + **rank * FRONTIER_SESSION_BYTES
                    + FRONTIER_SESSION_KEY_BYTES;
                offset / blake3::CHUNK_LEN
                    != (offset + FRONTIER_COUNTER_BYTES - 1) / blake3::CHUNK_LEN
            })
            .expect("the fixture contains a straddling hashed-key rank");
        let offset =
            FRONTIER_SESSIONS_OFFSET + rank * FRONTIER_SESSION_BYTES + FRONTIER_SESSION_KEY_BYTES;
        assert_eq!(rank, 49);
        assert_eq!(offset, 2046);
        let name = (0..SESSIONS)
            .map(|session| format!("s{session:03}"))
            .find(|name| stable_session_key(NAMESPACE, name.as_bytes()) == straddling)
            .expect("the hashed key has an authored fixture name");
        let scope = ConversationSessionScope::new(coordinator.stream_identity, straddling);
        coordinator
            .sessions
            .get_mut(&scope)
            .expect("the straddling session is admitted")
            .continuity
            .version = SessionStateVersion(65535);
        coordinator.frontier_cache.set_version(straddling, 65535);
        coordinator.frontier_stale = true;
        assert_eq!(
            coordinator.derive_frontier(),
            coordinator.derive_frontier_uncached()
        );

        let mut mutant = FrontierDigestCache::default();
        mutant.rebuild(&coordinator.sessions, coordinator.next_global_sequence);
        mutant.set_version(straddling, 65536);
        assert!(mutant.dirty.contains(&(offset / blake3::CHUNK_LEN)));
        assert!(
            mutant
                .dirty
                .contains(&((offset + FRONTIER_COUNTER_BYTES - 1) / blake3::CHUNK_LEN))
        );
        // Model a first-chunk-only dirtying bug, without letting a
        // neighbour or global-sequence update dirty the omitted chunk.
        mutant
            .dirty
            .retain(|chunk| *chunk == offset / blake3::CHUNK_LEN);
        mutant.rehash_dirty();
        assert_ne!(
            mutant.root_digest(),
            *blake3::hash(&mutant.bytes).as_bytes()
        );

        coordinator
            .ingest(
                turn_fragment_at(
                    &fragments,
                    &name,
                    &format!("{name}-v65536"),
                    0,
                    b"hi",
                    65536,
                ),
                &mut sink,
            )
            .await
            .expect("authored turn is admitted");
        let pending: Vec<StableActionId> = sink.actions[settled..]
            .iter()
            .map(ExecutableDatasetAction::action_id)
            .collect();
        for action_id in pending {
            let reply = Bytes::from_static(b"reply");
            let lease = state.try_acquire(1, reply.len()).expect("reply charge");
            let payload = BudgetedActionUpdate::new(reply, lease).expect("one-item update");
            coordinator
                .observe_execution(
                    ActionExecutionEvent::SessionUpdate(EndpointSessionUpdate {
                        event: ActionEventIdentity {
                            action_id,
                            attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                            ownership_epoch: SessionOwnershipEpoch::new(0),
                            event_ordinal: 1,
                        },
                        payload,
                    }),
                    &mut sink,
                )
                .await
                .expect("endpoint reply folds");
            coordinator
                .observe_execution(terminal_event(action_id), &mut sink)
                .await
                .expect("terminal settles");
        }
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "version 65536 must dirty both chunks the counter write spans",
        );
    }

    /// A fragment addressed to a retired session takes the tombstone-exclusion
    /// arm, the one path that derives through the cache mid-procedure. It
    /// advances the global sequence and must leave the cached digest equal to
    /// the from-scratch derivation.
    #[tokio::test]
    async fn a_fragment_for_a_retired_session_keeps_the_digest_consistent() {
        let state = budget(4096, 1 << 24);
        let fragments = budget(4096, 1 << 24);
        let mut limits = config(1 << 20, 8);
        limits.max_active_sessions = 4;
        limits.max_turns_per_session = 8;
        let (mut coordinator, _, _) = harness(limits, &state);
        let mut sink = CollectingSink::default();

        for (session, content) in [("a", [1u8; 8]), ("b", [2u8; 8]), ("c", [3u8; 8])] {
            coordinator
                .ingest(
                    turn_fragment_at(&fragments, session, &format!("{session}0"), 0, &content, 1),
                    &mut sink,
                )
                .await
                .expect("session is admitted");
        }
        coordinator
            .quarantine_session(
                stable_session_key(NAMESPACE, b"b"),
                ContentDigest::from_bytes([9u8; 32]),
                SessionQuarantineClosureProof::AuthoredClose,
            )
            .expect("session quarantines");
        coordinator
            .ingest(
                turn_fragment_at(&fragments, "b", "b1", 0, &[4u8; 8], 2),
                &mut sink,
            )
            .await
            .expect("a retired session's fragment is excluded");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier_uncached()),
            "the tombstone-exclusion arm must keep the cached digest consistent",
        );
    }

    /// A turn with an unresolved declared predecessor stays pending, and its
    /// bytes count toward the per-session cap: a later turn that would fit
    /// against the folded transcript alone is refused.
    #[tokio::test]
    async fn pending_turn_bytes_count_toward_the_per_session_transcript_cap() {
        let state = budget(8, 1 << 20);
        let fragments = budget(8, 1 << 20);
        let (mut coordinator, _, _) = harness(config(100, 8), &state);
        let mut sink = CollectingSink::default();
        let scope = scope_for("s");
        let missing: SmallVec<[StableRecordId; 2]> =
            [stable_record_id_from_key(NAMESPACE, b"never-arrives")]
                .into_iter()
                .collect();

        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r0", 0, &[0u8; 40], missing),
                &mut sink,
            )
            .await
            .expect("first turn waits on its predecessor");
        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r1", 1, &[0u8; 40], no_predecessors()),
                &mut sink,
            )
            .await
            .expect("second turn still fits the aggregated pending cap");
        let error = coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r2", 2, &[0u8; 30], no_predecessors()),
                &mut sink,
            )
            .await
            .expect_err("pending bytes (80) plus the new turn (30) exceed the cap of 100");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        );
        let session = coordinator.sessions.get(&scope).expect("session");
        assert!(session.pending.contains_key(&0));
        assert!(session.pending.contains_key(&1));
        assert!(
            !session.pending.contains_key(&2),
            "refused turn is not stored"
        );
        let snapshot = state.snapshot();
        assert_eq!(
            (snapshot.used_items, snapshot.used_bytes),
            (2, 80),
            "the refusal neither stored nor charged the third turn"
        );
        assert!(
            sink.actions.is_empty(),
            "nothing folded past the blocked turn"
        );
    }

    /// A state-budget refusal happens before storage: no pending entry, no
    /// charge, and no high-water transient.
    #[tokio::test]
    async fn state_budget_refusal_stores_no_pending_turn_and_holds_no_charge() {
        let state = budget(4, 16);
        let fragments = budget(4, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        let scope = scope_for("s");
        let missing: SmallVec<[StableRecordId; 2]> =
            [stable_record_id_from_key(NAMESPACE, b"never-arrives")]
                .into_iter()
                .collect();

        let error = coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r0", 0, &[0u8; 32], missing),
                &mut sink,
            )
            .await
            .expect_err("the turn exceeds the state byte budget");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        );
        let session = coordinator.sessions.get(&scope).expect("session");
        assert!(session.pending.is_empty(), "a refused turn is never stored");
        let snapshot = state.snapshot();
        assert_eq!(
            (snapshot.used_items, snapshot.used_bytes),
            (0, 0),
            "no charge survives the refusal"
        );
        assert_eq!(
            (snapshot.high_water_items, snapshot.high_water_bytes),
            (0, 0),
            "refusal happens before any acquisition"
        );
    }

    /// The pending-capacity bound refuses before storage: the previously
    /// admitted pending turn keeps its charge and the refused turn never
    /// acquires one.
    #[tokio::test]
    async fn pending_capacity_refusal_stores_nothing_and_charges_nothing() {
        let state = budget(8, 1 << 20);
        let fragments = budget(8, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 1), &state);
        let mut sink = CollectingSink::default();
        let scope = scope_for("s");
        let missing: SmallVec<[StableRecordId; 2]> =
            [stable_record_id_from_key(NAMESPACE, b"never-arrives")]
                .into_iter()
                .collect();

        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r0", 0, &[0u8; 4], missing),
                &mut sink,
            )
            .await
            .expect("first turn fills the single pending slot");
        let error = coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r1", 1, &[0u8; 4], no_predecessors()),
                &mut sink,
            )
            .await
            .expect_err("the second pending turn exceeds the capacity of one");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity)
        );
        let session = coordinator.sessions.get(&scope).expect("session");
        assert_eq!(session.pending.len(), 1);
        assert!(session.pending.contains_key(&0));
        let snapshot = state.snapshot();
        assert_eq!(
            (snapshot.used_items, snapshot.used_bytes),
            (1, 4),
            "the admitted turn keeps exactly its one charge"
        );
        assert_eq!(
            (snapshot.high_water_items, snapshot.high_water_bytes),
            (1, 4),
            "the refused turn never acquired, even transiently"
        );
    }

    /// Folding moves the pending turn's charge into the transcript lease set:
    /// total accounting after the fold equals the sum of the individual
    /// charges, with no double charge and no uncharged window.
    #[tokio::test]
    async fn fold_transfers_the_pending_charge_without_double_counting() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        let scope = scope_for("s");
        let gate: SmallVec<[StableRecordId; 2]> = [stable_record_id_from_key(NAMESPACE, b"gate")]
            .into_iter()
            .collect();

        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r0", 0, b"aaaa", gate),
                &mut sink,
            )
            .await
            .expect("turn 0 waits on its predecessor");
        let snapshot = state.snapshot();
        assert_eq!(
            (snapshot.used_items, snapshot.used_bytes),
            (1, 4),
            "the blocked turn is charged while pending"
        );

        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "gate", 1, b"bb", no_predecessors()),
                &mut sink,
            )
            .await
            .expect("the predecessor unblocks both folds");
        assert_eq!(sink.actions.len(), 2, "both turns folded and emitted");
        assert_eq!(sink.frontiers.len(), 2, "each ingest publishes a frontier");
        assert!(
            coordinator
                .sessions
                .get(&scope)
                .expect("session")
                .pending
                .is_empty()
        );
        assert_eq!(coordinator.transcript(&scope).expect("session").len(), 2);
        sink.actions.clear();
        let snapshot = state.snapshot();
        assert_eq!(
            (snapshot.used_items, snapshot.used_bytes),
            (2, 6),
            "each folded turn holds exactly its one transferred charge"
        );
        assert_eq!(
            snapshot.high_water_bytes, 6,
            "the transfer never double-charged, even transiently"
        );
    }

    /// A writer rejection at fold keeps the pending turn and its single
    /// charge; the rejection is deterministic and a later retry drifts
    /// neither state nor accounting.
    #[tokio::test]
    async fn fold_rejection_keeps_the_pending_turn_and_its_single_charge() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, builder, programs) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        let scope = scope_for("s");

        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r0", 0, b"aaaa", no_predecessors()),
                &mut sink,
            )
            .await
            .expect("turn 0 folds");
        sink.actions.clear();
        assert_eq!(
            coordinator.retained_frontier.total_pins(),
            1,
            "the folded turn pinned its root"
        );
        let root = coordinator.transcript(&scope).expect("session")[0]
            .program
            .expect("folded transcript root");

        // Evict the published prefix: the next turn's fold references a
        // program root the arena no longer knows, and the writer must refuse.
        builder
            .borrow_mut()
            .freeze_with_programs(&mut programs.borrow_mut())
            .expect("seal the window");
        let frontier = builder
            .borrow()
            .write_layer()
            .min(programs.borrow().write_layer());
        builder
            .borrow_mut()
            .evict_with_programs(&mut programs.borrow_mut(), frontier)
            .expect("evict below the published frontier");
        assert!(
            programs.borrow().arena().node(root).is_err(),
            "the prefix is unknown after eviction"
        );
        let before = state.snapshot();

        let error = coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r1", 1, b"bbbb", no_predecessors()),
                &mut sink,
            )
            .await
            .expect_err("folding onto an evicted prefix fails closed");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        );
        {
            let session = coordinator.sessions.get(&scope).expect("session");
            assert!(
                session.pending.contains_key(&1),
                "a rejected fold keeps the pending turn"
            );
            assert_eq!(session.transcript.len(), 1, "no partial fold is committed");
        }
        let after = state.snapshot();
        assert_eq!(
            (after.used_items, after.used_bytes),
            (before.used_items + 1, before.used_bytes + 4),
            "the rejected turn holds exactly its one pending charge"
        );
        assert_eq!(
            coordinator.retained_frontier.total_pins(),
            1,
            "a rejected fold tracks nothing new"
        );

        let error = coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r2", 2, b"cc", no_predecessors()),
                &mut sink,
            )
            .await
            .expect_err("the rejection is deterministic");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        );
        let session = coordinator.sessions.get(&scope).expect("session");
        assert!(session.pending.contains_key(&1));
        assert!(session.pending.contains_key(&2));
        let after = state.snapshot();
        assert_eq!(
            (after.used_items, after.used_bytes),
            (before.used_items + 2, before.used_bytes + 6),
            "a retried rejection still holds exactly one charge per pending turn"
        );
        assert_eq!(
            coordinator.retained_frontier.total_pins(),
            1,
            "a retried rejection still tracks nothing new"
        );
    }

    #[tokio::test]
    async fn census_records_transcript_and_frontier_without_pricing() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        coordinator
            .ingest(
                turn_fragment(&fragments, "census", "r0", 0, b"content", no_predecessors()),
                &mut sink,
            )
            .await
            .expect("folded turn");
        let before = state.snapshot();
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        coordinator.record_memory(&mut tracker);
        let census = tracker.finish();
        assert!(census.components.iter().any(|row| {
            row.name == "streaming.retained_program_frontier.unpriced" && row.elements == 1
        }));
        assert!(census.components.iter().any(|row| {
            row.name == "streaming.conversation.transcript.content" && row.live_bytes == 7
        }));
        assert_eq!(coordinator.retained_frontier.priced_query_count(), 0);
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);
        assert_eq!(state.snapshot(), before);
        assert!(
            !census.untracked_owners.is_empty(),
            "opaque children remain explicit"
        );
    }

    #[tokio::test]
    async fn retiring_one_session_keeps_another_sessions_shared_root_pinned() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, _, programs) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        for session in ["a", "b"] {
            coordinator
                .ingest(
                    turn_fragment(&fragments, session, session, 0, b"same", no_predecessors()),
                    &mut sink,
                )
                .await
                .expect("shared turn folds");
        }
        let root_a = coordinator.transcript(&scope_for("a")).expect("A")[0]
            .program
            .expect("A root");
        let root_b = coordinator.transcript(&scope_for("b")).expect("B")[0]
            .program
            .expect("B root");
        assert_eq!(root_a, root_b, "identical content is hash-consed");
        assert_eq!(coordinator.retained_frontier.pin_count(root_a), 2);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
        );
        coordinator.retire_session(scope_for("a"));
        assert_eq!(coordinator.retained_frontier.pin_count(root_b), 1);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
            "B still owns the shared root after A retires",
        );
        coordinator.retire_session(scope_for("b"));
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            None,
        );
    }

    #[tokio::test]
    async fn inferred_close_waits_for_every_physical_receipt_and_reopens_bounded() {
        let state = budget(12, 1 << 20);
        let fragments = budget(4, 1 << 20);
        let mut limits = config(1 << 20, 8);
        limits.max_active_sessions = 1;
        let (mut coordinator, _, _) = harness(limits, &state);
        let baseline = state.snapshot().used_items;
        let mut sink = CollectingSink::default();
        for cycle in 0..12 {
            for ordinal in 0..2 {
                coordinator
                    .ingest(
                        turn_fragment_at(
                            &fragments,
                            "same",
                            &format!("{cycle}-{ordinal}"),
                            ordinal,
                            b"hi",
                            cycle * 10 + 1,
                        ),
                        &mut sink,
                    )
                    .await
                    .unwrap();
            }
            let first = sink.actions[0].action_id();
            let second = sink.actions[1].action_id();
            coordinator
                .advance_watermark(watermark_at(cycle * 10 + 2), &mut sink)
                .await
                .unwrap();
            assert_eq!(
                sink.actions.len(),
                2,
                "watermark must not close beneath live requests"
            );
            coordinator
                .observe_execution(terminal_event(first), &mut sink)
                .await
                .unwrap();
            assert_eq!(
                sink.actions.len(),
                2,
                "one receipt must not settle its live sibling"
            );
            coordinator
                .observe_execution(terminal_event(second), &mut sink)
                .await
                .unwrap();
            assert_eq!(sink.actions.len(), 3);
            let terminal = &sink.actions[2];
            assert_eq!(terminal.predecessors(), &[second]);
            assert!(
                matches!(terminal.payload(), DatasetActionV1::SessionTerminal(close) if close.reason == "hard_watermark")
            );
            assert!(coordinator.transcript(&scope_for("same")).is_none());
            assert_eq!(coordinator.retained_frontier.total_pins(), 0);
            sink.actions.clear();
            assert_eq!(state.snapshot().used_items, baseline);
        }
    }

    #[tokio::test]
    async fn explicit_close_precedes_inferred_retirement_and_is_not_reemitted() {
        let state = budget(16, 1 << 20);
        let fragments = budget(8, 1 << 20);
        for settle_before_watermark in [false, true] {
            let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
            let mut sink = CollectingSink::default();
            coordinator
                .ingest(
                    turn_fragment_at(&fragments, "s", "request", 0, b"hi", 1),
                    &mut sink,
                )
                .await
                .unwrap();
            let request = sink.actions[0].action_id();
            let mut close = turn_fragment_at(&fragments, "s", "close", 1, b"", 1);
            close.mutation =
                SessionMutationV1::SessionClose(crate::streaming::unit::SessionCloseFragment {
                    reason: "explicit".into(),
                });
            coordinator.ingest(close, &mut sink).await.unwrap();
            if settle_before_watermark {
                coordinator
                    .observe_execution(terminal_event(request), &mut sink)
                    .await
                    .unwrap();
            }
            coordinator
                .advance_watermark(watermark_at(2), &mut sink)
                .await
                .unwrap();
            assert_eq!(
                coordinator.has_pending_retirement(),
                !settle_before_watermark
            );
            if !settle_before_watermark {
                coordinator
                    .observe_execution(terminal_event(request), &mut sink)
                    .await
                    .unwrap();
            }
            assert!(!coordinator.has_pending_retirement());
            assert_eq!(
                sink.actions.len(),
                2,
                "retirement emits no duplicate explicit close"
            );
            assert!(
                matches!(sink.actions[1].payload(), DatasetActionV1::SessionTerminal(close) if close.reason == "explicit")
            );
            assert!(coordinator.transcript(&scope_for("s")).is_none());
            drop(sink);
            assert_eq!(state.snapshot().used_items, 0);
        }
    }

    #[tokio::test]
    async fn finite_seal_defers_terminal_notification_until_request_settles() {
        let state = budget(8, 1 << 20);
        let fragments = budget(4, 1 << 20);
        let (mut coordinator, _, _) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        coordinator
            .ingest(
                turn_fragment(&fragments, "s", "r", 0, b"hi", no_predecessors()),
                &mut sink,
            )
            .await
            .unwrap();
        let request = sink.actions[0].action_id();
        coordinator
            .seal_explicit(
                SourceSeal {
                    final_position: Some(SourcePosition::new(0)),
                    digest: ContentDigest::from_bytes([8; 32]),
                },
                &mut sink,
            )
            .await
            .unwrap();
        assert_eq!(sink.actions.len(), 1);
        assert!(coordinator.transcript(&scope_for("s")).is_some());
        coordinator
            .observe_execution(terminal_event(request), &mut sink)
            .await
            .unwrap();
        assert_eq!(sink.actions.len(), 2);
        assert!(
            matches!(sink.actions[1].payload(), DatasetActionV1::SessionTerminal(close) if close.reason == "verified_finite_seal")
        );
        assert!(coordinator.transcript(&scope_for("s")).is_none());
    }

    /// Retiring one session releases exactly its pins: the frontier advances
    /// past the retired session's roots while another session's stay pinned.
    #[tokio::test]
    async fn retiring_a_session_releases_its_roots_and_advances_the_frontier() {
        let state = budget(16, 1 << 20);
        let fragments = budget(16, 1 << 20);
        let (mut coordinator, builder, programs) = harness(config(1 << 20, 8), &state);
        let mut sink = CollectingSink::default();
        let scope_a = scope_for("a");
        let scope_b = scope_for("b");

        // Session A folds a turn whose root lands in layer 0, then settles.
        coordinator
            .ingest(
                turn_fragment_at(&fragments, "a", "a0", 0, b"aaaa", 1_000),
                &mut sink,
            )
            .await
            .expect("session A folds");
        let action_a = sink.actions[0].action_id();
        coordinator
            .observe_execution(terminal_event(action_a), &mut sink)
            .await
            .expect("session A's turn settles");
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);

        // Seal layer 0, then fold session B's turn into layer 1.
        builder
            .borrow_mut()
            .freeze_with_programs(&mut programs.borrow_mut())
            .expect("seal layer 0");
        coordinator
            .ingest(
                turn_fragment(&fragments, "b", "b0", 0, b"bb", no_predecessors()),
                &mut sink,
            )
            .await
            .expect("session B folds");
        assert_eq!(coordinator.retained_frontier.total_pins(), 2);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
            "session A's layer-0 root pins the frontier"
        );

        // A hard watermark past A's last event time retires it; B carries no
        // event time and stays.
        coordinator
            .advance_watermark(watermark_at(2_000), &mut sink)
            .await
            .expect("watermark retires the inactive session");
        assert!(coordinator.transcript(&scope_a).is_none(), "A is retired");
        assert!(coordinator.transcript(&scope_b).is_some(), "B is retained");
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(1),
            "the frontier advances past the retired session's root"
        );
    }
}
