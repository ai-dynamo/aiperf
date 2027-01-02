// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Handle-only conversation and turn domain model.
//!
//! The fields retain every dataset value that affects dispatch, scheduling,
//! context reconstruction, multimodal metrics, accuracy association, or DAG
//! reporting. Large or wire-sensitive values are always [`Handle`]s;
//! projection into metadata therefore never copies or strips media bytes.

use std::borrow::Cow;
use std::fmt::{self, Display};
use std::sync::Arc;

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::endpoint::Handle;
use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

macro_rules! string_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            /// Construct an identifier from an owned or borrowed string.
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            /// Borrow the identifier text.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl MemoryFootprintSource for $name {
            fn record_memory(&self, tracker: &mut MemoryTracker) {
                tracker.string(concat!("dataset.id.", stringify!($name)), &self.0);
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self::new(value)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::new(value)
            }
        }

        impl Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

/// Identifier whose text is one shared allocation, so `clone` is a refcount
/// bump rather than a heap copy.
///
/// [`SessionId`] is cloned once into the resident position index and again into
/// every projected [`ConversationMetadata`] — two allocations per conversation
/// across all dataset formats. The wire form stays the plain JSON string the
/// `String`-backed newtypes emit, so the custom `Serialize`/`Deserialize` here
/// are the plain JSON string encoding; `Arc<str>`
/// also hashes, orders, and compares by pointee, preserving `HashMap` keying.
///
/// The trade is not free: `Arc<str>` needs its refcount and its bytes in one
/// allocation, so [`From<String>`] copies the text once more than the `String`
/// newtype did. A format that builds each identifier through the owned-`String`
/// generator therefore nets one allocation less per conversation rather than
/// two, a format that builds it from a borrowed `&str` nets two, and a format
/// that clones the identifier again per row nets more.
macro_rules! shared_string_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(Arc<str>);

        impl $name {
            /// Construct an identifier from an owned or borrowed string.
            pub fn new(value: impl Into<Arc<str>>) -> Self {
                Self(value.into())
            }

            /// Borrow the identifier text.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl MemoryFootprintSource for $name {
            fn record_memory(&self, tracker: &mut MemoryTracker) {
                // Every clone shares one backing allocation, so the bytes are
                // recorded once per traversal instead of once per owner.
                tracker.shared_bytes(
                    concat!("dataset.id.", stringify!($name)),
                    self.0.as_bytes(),
                );
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(Arc::from(value))
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(Arc::from(value))
            }
        }

        impl std::borrow::Borrow<str> for $name {
            /// Borrow the identifier text so a `HashMap<Self, _>` can be
            /// probed without first allocating an owned identifier.
            ///
            /// `Hash` and `Eq` both delegate to the pointee text, so a lookup
            /// by `&str` is consistent with the keyed `Self` type.
            fn borrow(&self) -> &str {
                &self.0
            }
        }

        impl Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                String::deserialize(deserializer).map(|value| Self(Arc::from(value)))
            }
        }
    };
}

shared_string_id!(
    /// Authored dataset conversation identifier.
    SessionId
);
string_id!(
    /// Per-turn model override.
    ModelId
);
string_id!(
    /// Graph node identifier retained from DAG authoring.
    NodeId
);
string_id!(
    /// Opaque DAG branch identifier.
    BranchId
);
string_id!(
    /// Stable opaque response-to-evaluator association identifier.
    CorrelationId
);

/// Supported content categories owned by the packed content store.
pub(crate) use aiperf_core::segment_store::segment::MediaKind;

/// How authored turns and live responses accumulate into request context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationContextMode {
    /// Turns are deltas; live inference replies are appended between later turns.
    #[default]
    DeltasWithoutResponses,
    /// Turns are deltas containing authored responses; live replies are not appended.
    DeltasWithResponses,
    /// Every turn is a self-contained message array containing authored responses.
    MessageArrayWithResponses,
    /// Every turn is a self-contained user-only message array and live replies are
    /// merged before the next dispatch.
    MessageArrayWithoutResponses,
}

impl ConversationContextMode {
    /// Wire spelling of the mode, as accepted by the CLI and serialized by
    /// serde. This is the single owner of the spelling; diagnostics derive it
    /// here rather than maintaining a parallel match.
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::DeltasWithoutResponses => "deltas_without_responses",
            Self::DeltasWithResponses => "deltas_with_responses",
            Self::MessageArrayWithResponses => "message_array_with_responses",
            Self::MessageArrayWithoutResponses => "message_array_without_responses",
        }
    }
}

/// DAG child-context behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationBranchMode {
    /// Child inherits its parent's materialized context.
    Fork,
    /// Child starts with fresh context.
    Spawn,
}

/// When a DAG branch begins relative to its declaring parent turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchTiming {
    /// Dispatch before the parent's first turn.
    Pre,
    /// Dispatch after the declaring turn completes.
    #[default]
    Post,
}

/// Condition that can gate an authored turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrerequisiteKind {
    /// Every selected child from a spawn branch has completed.
    SpawnJoin,
    /// One or more named child sessions have completed.
    ChildSessionComplete,
    /// A relative timer has elapsed.
    Timer,
    /// A named external event was emitted.
    ExternalEvent,
    /// Participants sharing a barrier identifier have arrived.
    Barrier,
}

/// A condition attached to the turn that consumes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnPrerequisite {
    /// Prerequisite behavior.
    pub kind: PrerequisiteKind,
    /// Branch whose children participate, when branch-scoped.
    pub branch_id: Option<BranchId>,
    /// Optional child subset; absent means every child in the branch.
    pub child_conversation_ids: SmallVec<[SessionId; 1]>,
    /// Shared barrier identifier for multi-parent synchronization.
    pub barrier_id: Option<String>,
    /// Timer duration in seconds.
    pub timer_seconds: Option<f64>,
    /// External event name.
    pub event_name: Option<String>,
}

/// A branch from one parent turn to child conversations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationBranch {
    /// Opaque branch identifier referenced by turns and prerequisites.
    pub branch_id: BranchId,
    /// Authored child conversation identifiers.
    pub child_conversation_ids: SmallVec<[SessionId; 1]>,
    /// Parent-context fork or fresh-context spawn.
    pub mode: ConversationBranchMode,
    /// Pre-session or post-turn dispatch.
    pub dispatch_timing: DispatchTiming,
    /// Whether a forked parent continues after creating its children.
    pub background: bool,
}

/// One named batch of same-kind content handles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentGroup {
    /// Endpoint field category.
    pub kind: MediaKind,
    /// Endpoint field name, such as `text`, `image_url`, or `input_audio`.
    ///
    /// Every composer names a group from a compile-time constant, so the
    /// borrowed form is the hot path and costs no allocation per row. A
    /// decoded snapshot has no `'static` backing to borrow from, so it takes
    /// the owned form; the wire form is a plain string either way.
    pub name: Cow<'static, str>,
    /// Ordered batched content handles.
    pub handles: SmallVec<[Handle; 1]>,
    /// Image-only, vLLM-extension cache UUIDs aligned 1:1 with `handles`.
    /// Empty when unused; when set, always the same length as `handles`
    /// (validated at load time). See `aiperf_core::endpoints::models::Media::uuids`.
    #[serde(default)]
    pub uuids: SmallVec<[String; 1]>,
    /// An intentionally present, empty media batch. Only synthetic composition
    /// creates this representation; ordinary empty groups remain invalid.
    #[serde(default, skip_serializing_if = "is_false")]
    pub intentional_empty: bool,
}

fn is_false(value: &bool) -> bool {
    !value
}

/// Opaque evaluator identity for an accuracy conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccuracyAssociation {
    /// Stable identity propagated into the dispatched request and grading record.
    pub correlation_id: CorrelationId,
    /// Benchmark sub-task name.
    ///
    /// A benchmark's problems name a small closed set of tasks, so the label
    /// is a shared handle: every conversation carrying the same task keeps one
    /// allocation instead of one per problem.
    #[serde(with = "shared_str_serde")]
    pub task: Arc<str>,
}

/// Serde for a shared string field: the wire form stays a plain string.
///
/// `serde`'s `rc` feature only implements `Serialize` for `Arc`, not
/// `Deserialize`, so both directions are hand-written here rather than
/// changing the workspace's `serde` feature set for one field.
mod shared_str_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        value: &Arc<str>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<str>, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Arc::from(raw))
    }
}

/// Ground-truth outcome captured by a recorded trace.
///
/// These values describe the source request. They do not alter replay timing,
/// request construction, or token accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordedOutcome {
    /// Recorded end-to-end request duration in milliseconds.
    pub duration_e2e_ms: Option<f64>,
    /// Recorded time to first token in milliseconds.
    pub duration_ttft_ms: Option<f64>,
    /// Recorded reference count of cached input tokens.
    pub cached_tokens_reference: Option<u64>,
}

/// Per-turn dispatch data; every potentially large value is a segment handle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    /// Optional authored role; endpoint adapters default missing roles as needed.
    pub role: Option<String>,
    /// Per-turn model override.
    pub model: Option<ModelId>,
    /// Per-turn endpoint/dialect override.
    pub endpoint: Option<String>,
    /// Maximum generated tokens.
    pub max_tokens: Option<u32>,
    /// Authored streaming override. Raw payload replay derives this directly
    /// from the preserved body without rewriting it.
    pub streaming: Option<bool>,
    /// Load-time token count for this turn's authored request content, excluding
    /// tools supplied by another turn and live assistant replies.
    ///
    /// `None` means composition did not establish a client token count (for
    /// example verbatim opaque `raw_payload` / `inputs_json` bodies). Token-native
    /// endpoints that require authored `token_ids` record `Some(length)`.
    pub input_tokens: Option<u64>,
    /// Load-time token count for this turn's tool definitions, when present.
    pub tool_tokens: u64,
    /// Absolute authored timestamp in milliseconds.
    pub timestamp_ms: Option<f64>,
    /// Relative authored delay in milliseconds.
    pub delay_ms: Option<f64>,
    /// Source-recorded outcome retained for later fidelity comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_outcome: Option<RecordedOutcome>,
    /// Source-trace cache identities, when the loader received `hash_ids`.
    #[serde(default)]
    pub trace_hash_ids: Option<aiperf_core::segment_store::program::ProgramId>,
    /// Complete recorded message window in the dataset's source program arena.
    /// Each transcript node owns only its new authored message-array fragment;
    /// its prefix selects retained history without a runtime reset operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_program: Option<aiperf_core::segment_store::program::ProgramId>,
    /// Content root of the first original request in this logical recorded window.
    /// Content prefixes may be shared across replacements; the explicit root
    /// and original first-turn index select the reply-splice lineage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_window: Option<crate::dataset::program_bindings::MessageWindow>,
    /// Intrinsic insertion layout for the selected recorded window, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_patch: Option<crate::dataset::program_bindings::MessageTextPatch>,
    /// Named text and multimodal groups for endpoint formatting.
    ///
    /// Content is the endpoint-independent source rendered into a `Message`
    /// segment (recorded on [`body`](Turn::body)) at endpoint-bind lowering; it
    /// is retained because the lowering render is endpoint-specific and cannot
    /// run at load, and because carve-out turns (per-turn endpoint override,
    /// shapes that cannot render at load) still render it at dispatch.
    pub content: SmallVec<[ContentGroup; 1]>,
    /// Complete preformatted messages array.
    pub raw_messages: Option<Handle>,
    /// Replace prior authored turns and captured replies with this message delta.
    /// Valid only for recorded message arrays in delta context modes.
    #[serde(default, skip_serializing_if = "is_false")]
    pub reset_context: bool,
    /// Preformatted tool definitions.
    pub tools: Option<Handle>,
    /// Preformatted vendor-shaped top-level system content blocks.
    pub raw_system: Option<Handle>,
    /// Earliest prior turn included when walking backward for the most recent tools.
    pub tool_walk_start: Option<u32>,
    /// Per-turn extra request-body fields.
    pub extra_body: Option<Handle>,
    /// Per-turn HTTP headers.
    pub extra_headers: Option<Handle>,
    /// Endpoint-specific request parameters kept separate from body extras.
    pub request_parameters: Option<Handle>,
    /// DAG prerequisites attached to this consuming turn.
    pub prerequisites: SmallVec<[TurnPrerequisite; 0]>,
    /// DAG branches declared by this turn.
    pub branch_ids: SmallVec<[BranchId; 0]>,
    /// Audio duration used by ASR metrics such as RTFx.
    pub audio_duration_seconds: Option<f64>,
    /// Loader-specific label for the turn's origin; the SPEED-Bench composer
    /// sets the row's benchmark category (`coding`, `math`, `low_entropy`).
    /// Exported as `metadata.source_kind` on each record so a single run over
    /// an aggregate split stays per-category attributable without the source
    /// JSONL, which the artifact directory does not contain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_kind: Option<String>,
    /// Original recorded-request coordinates, independent of replay position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_source: Option<aiperf_core::model::exchange::replay_source::ReplaySource>,
    /// Unified ordered dispatch body handles for prebuilt-body, token-native,
    /// and message-array representations. The disjoint segment
    /// `domain` determines dispatch:
    /// `message` handles format as an array, a leading `raw` handle is a complete body
    /// (endpoint bypass), a `token-ids` handle is the token-native path. A raw
    /// body may coexist with its token-ids handle (`[raw, token]`); the raw body
    /// wins dispatch and the token handle stays reachable for validation and
    /// token-native backends. Content and preformatted `raw_messages` are not
    /// per-handle body segments and stay in their own fields until lowered.
    #[serde(default, skip_serializing_if = "SmallVec::is_empty")]
    pub body: SmallVec<[Handle; 1]>,
    /// Whether `body`'s message handles are this turn's lowered message wires
    /// (produced by resident or inline lowering), as opposed to a message-array
    /// snapshot awaiting prefix-diff resolution. Resolution splices the stored
    /// wires when this is set, or when the turn still carries composed content
    /// — the fallback that keeps archives written before the flag existed on
    /// the wire path they were lowered under. Content-free unflagged handles
    /// stay on the snapshot parse-and-diff path.
    #[serde(default, skip_serializing_if = "is_false")]
    pub body_is_lowered: bool,
    /// The lowered wires came from structured text rather than authored raw messages.
    /// Retained when inline lowering omits the separately stored prompt text.
    #[serde(default, skip_serializing_if = "is_false")]
    pub lowered_from_text: bool,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            role: None,
            model: None,
            endpoint: None,
            max_tokens: None,
            streaming: None,
            input_tokens: None,
            tool_tokens: 0,
            timestamp_ms: None,
            delay_ms: None,
            recorded_outcome: None,
            trace_hash_ids: None,
            message_program: None,
            message_window: None,
            message_patch: None,
            content: SmallVec::new(),
            raw_messages: None,
            reset_context: false,
            tools: None,
            raw_system: None,
            tool_walk_start: None,
            extra_body: None,
            extra_headers: None,
            request_parameters: None,
            prerequisites: SmallVec::new(),
            branch_ids: SmallVec::new(),
            audio_duration_seconds: None,
            source_kind: None,
            replay_source: None,
            body: SmallVec::new(),
            body_is_lowered: false,
            lowered_from_text: false,
        }
    }
}

impl Turn {
    /// Build ordered [`body`](Turn::body) handles from prebuilt-body,
    /// token-native, and message representations.
    ///
    /// Ordering encodes dispatch precedence and keeps every handle reachable: a
    /// complete `raw_payload` leads (endpoint bypass), a `raw_token_ids` handle
    /// follows so it survives the raw+token coexistence case (`[raw, token]`)
    /// for token-count validation and native backends, and the ordered message
    /// handles are used only when there is neither a raw body nor token IDs.
    /// Content groups and `raw_messages` arrays are not per-handle body segments
    /// and are not represented here.
    pub fn dispatch_body(
        raw_payload: Option<Handle>,
        raw_token_ids: Option<Handle>,
        messages: &[Handle],
    ) -> SmallVec<[Handle; 1]> {
        let mut body = SmallVec::new();
        if let Some(raw) = raw_payload {
            body.push(raw);
        }
        if let Some(token_ids) = raw_token_ids {
            body.push(token_ids);
        }
        if raw_payload.is_none() && raw_token_ids.is_none() {
            body.extend_from_slice(messages);
        }
        body
    }

    /// Readdress every content handle this turn holds from one store into
    /// another.
    ///
    /// This visits every handle-bearing field on [`Turn`], including the two
    /// optional edges of a [`MessageTextPatch`](crate::dataset::program_bindings::MessageTextPatch).
    /// A new handle field must be added here, or it would keep resolving
    /// against the store the turn was composed into.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentError::UnknownHandle`] when a handle is not part of
    /// `relocation`'s source.
    pub fn relocate_handles(
        &mut self,
        relocation: &aiperf_core::segment_store::StoreRelocation,
    ) -> std::result::Result<(), aiperf_core::segment_store::error::SegmentError> {
        for group in &mut self.content {
            for handle in &mut group.handles {
                *handle = relocation.handle(*handle)?;
            }
        }
        for slot in [
            &mut self.raw_messages,
            &mut self.tools,
            &mut self.raw_system,
            &mut self.extra_body,
            &mut self.extra_headers,
            &mut self.request_parameters,
        ]
        .into_iter()
        .flatten()
        {
            *slot = relocation.handle(*slot)?;
        }
        for handle in &mut self.body {
            *handle = relocation.handle(*handle)?;
        }
        if let Some(patch) = &mut self.message_patch {
            for slot in [&mut patch.before, &mut patch.after].into_iter().flatten() {
                *slot = relocation.handle(*slot)?;
            }
        }
        Ok(())
    }
}

/// Media-free scheduling and reporting projection of one turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnMetadata {
    /// Absolute authored timestamp in milliseconds.
    pub timestamp_ms: Option<f64>,
    /// Relative authored delay in milliseconds.
    pub delay_ms: Option<f64>,
    /// Source-trace cache identities retained without resolving prompt bytes.
    #[serde(default)]
    pub trace_hash_ids: Option<aiperf_core::segment_store::program::ProgramId>,
    /// Load-time token count for authored request content.
    ///
    /// `None` when composition left the count unset (opaque raw bodies).
    pub input_tokens: Option<u64>,
    /// Declared branch identifiers.
    pub branch_ids: SmallVec<[BranchId; 0]>,
    /// Whether any declared branch is a fork.
    pub has_forks: bool,
    /// Turn prerequisites.
    pub prerequisites: SmallVec<[TurnPrerequisite; 0]>,
    /// Audio duration retained for ASR metrics without resolving audio bytes.
    pub audio_duration_seconds: Option<f64>,
    /// Loader-specific origin label retained without resolving content bytes,
    /// so deferred issuance (`--dispatch centralized`) attributes the turn's
    /// category from the metadata projection alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_kind: Option<String>,
    /// Original recorded-request coordinates, independent of replay position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_source: Option<aiperf_core::model::exchange::replay_source::ReplaySource>,
}

/// DAG topology and lineage attached to a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagMetadata {
    /// Branch descriptors declared in this conversation.
    pub branches: SmallVec<[ConversationBranch; 0]>,
    /// Whether this conversation can be sampled as a root.
    pub is_root: bool,
    /// Static nesting depth, with roots at zero.
    pub agent_depth: u32,
    /// Direct parent conversation, if any.
    pub parent_conversation_id: Option<SessionId>,
    /// Root conversation for lineage-wide reporting.
    pub root_conversation_id: SessionId,
}

/// One complete authored conversation backed by a shared segment store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    /// Authored stable dataset identifier.
    pub session_id: SessionId,
    /// Ordered authored turns.
    pub turns: Vec<Turn>,
    /// Optional shared system prompt.
    pub system: Option<Handle>,
    /// Optional per-conversation user context prompt.
    pub user_context: Option<Handle>,
    /// Conversation-specific context behavior; absent inherits dataset default.
    pub context_mode: Option<ConversationContextMode>,
    /// Whether this session replays `assistant_responses='live'` mooncake
    /// delta rows, where every row depends on every earlier row of its
    /// session. Fixed-schedule timestamp-offset windows are rejected for
    /// datasets containing such sessions rather than applied, since a window
    /// cannot drop rows without corrupting the delta chain.
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_live_delta_rows: bool,
    /// Opaque association used to return completed text to an external evaluator.
    pub accuracy: Option<AccuracyAssociation>,
    /// DAG topology and lineage.
    pub dag: Option<DagMetadata>,
}

impl Conversation {
    /// Construct an empty non-DAG conversation.
    ///
    /// The turn buffer reserves exactly one slot. Every valid conversation
    /// holds at least one turn, and a `Vec`'s first allocation for an element
    /// this size otherwise reserves four — so a row-oriented corpus of
    /// single-turn conversations would keep three unused slots per
    /// conversation. Reserving one makes the first `push` free and leaves the
    /// buffer at its live length for the common case; a multi-turn
    /// conversation grows from there exactly as before.
    pub fn new(session_id: impl Into<SessionId>) -> Self {
        Self {
            session_id: session_id.into(),
            turns: Vec::with_capacity(1),
            system: None,
            user_context: None,
            context_mode: None,
            has_live_delta_rows: false,
            accuracy: None,
            dag: None,
        }
    }

    /// Build the media-free metadata projection without resolving any handles.
    pub fn metadata(&self) -> ConversationMetadata {
        let branch_modes = self.dag.as_ref().map(|dag| {
            dag.branches
                .iter()
                .map(|branch| (&branch.branch_id, branch.mode))
                .collect::<std::collections::HashMap<_, _>>()
        });
        let turns = self
            .turns
            .iter()
            .map(|turn| TurnMetadata {
                timestamp_ms: turn.timestamp_ms,
                delay_ms: turn.delay_ms,
                trace_hash_ids: turn.trace_hash_ids,
                input_tokens: turn.input_tokens,
                has_forks: branch_modes.as_ref().is_some_and(|modes| {
                    turn.branch_ids
                        .iter()
                        .any(|id| modes.get(id).copied() == Some(ConversationBranchMode::Fork))
                }),
                branch_ids: turn.branch_ids.clone(),
                prerequisites: turn.prerequisites.clone(),
                audio_duration_seconds: turn.audio_duration_seconds,
                source_kind: turn.source_kind.clone(),
                replay_source: turn.replay_source.clone(),
            })
            .collect();
        ConversationMetadata {
            conversation_id: self.session_id.clone(),
            turns,
            context_mode: self.context_mode,
            accuracy: self.accuracy.clone(),
            dag: self.dag.clone(),
        }
    }

    /// Readdress every content handle this conversation holds from one store
    /// into another.
    ///
    /// A composer that lowers rows into a private staging store and then adopts
    /// its layers into the resident store keeps the conversations it built, so
    /// each handle they carry must be mapped onto the adopted owner. Every
    /// handle-bearing field is visited: a new one must be added here, or its
    /// content would keep resolving against the staging store after the merge.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentError::UnknownHandle`] when a handle is not part of
    /// `relocation`'s source, which means the conversation did not come from the
    /// store this relocation was built for.
    pub fn relocate_handles(
        &mut self,
        relocation: &aiperf_core::segment_store::StoreRelocation,
    ) -> std::result::Result<(), aiperf_core::segment_store::error::SegmentError> {
        if let Some(handle) = self.system {
            self.system = Some(relocation.handle(handle)?);
        }
        if let Some(handle) = self.user_context {
            self.user_context = Some(relocation.handle(handle)?);
        }
        for turn in &mut self.turns {
            turn.relocate_handles(relocation)?;
        }
        Ok(())
    }
}

/// Media-free dataset view consumed by samplers, timing, and reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationMetadata {
    /// Authored conversation identifier.
    pub conversation_id: SessionId,
    /// Per-turn timing and DAG shape. Inline for the single-turn conversation
    /// that dominates row-oriented loads; a heap allocation only for a
    /// multi-turn conversation.
    pub turns: SmallVec<[TurnMetadata; 1]>,
    /// Conversation-specific context behavior.
    pub context_mode: Option<ConversationContextMode>,
    /// Opaque external-evaluator association.
    pub accuracy: Option<AccuracyAssociation>,
    /// DAG topology and lineage.
    pub dag: Option<DagMetadata>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accuracy_association_task_stays_a_plain_string_on_the_wire() {
        let association = AccuracyAssociation {
            correlation_id: CorrelationId::from("problem-1"),
            task: Arc::from("math"),
        };
        let encoded = serde_json::to_value(&association).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({"correlation_id": "problem-1", "task": "math"})
        );
        let restored: AccuracyAssociation = serde_json::from_value(encoded).unwrap();
        assert_eq!(&*restored.task, "math");
        assert_eq!(restored.correlation_id, association.correlation_id);
    }

    #[test]
    fn a_constant_group_name_borrows_instead_of_allocating() {
        // Every composer names a group from a compile-time constant, so the
        // per-row name must be a borrow into static data rather than a fresh
        // heap buffer. The pointer identity check also proves no allocation:
        // an owned name would sit at a different address than the literal.
        let literal = "text";
        let group = ContentGroup {
            kind: MediaKind::Text,
            name: literal.into(),
            handles: SmallVec::new(),
            uuids: SmallVec::new(),
            intentional_empty: false,
        };
        assert!(matches!(group.name, Cow::Borrowed(_)));
        assert!(std::ptr::eq(group.name.as_ref().as_ptr(), literal.as_ptr()));
    }

    #[test]
    fn a_group_name_keeps_its_plain_string_wire_form() {
        // The borrowed and owned forms must be indistinguishable on the wire,
        // and a decoded snapshot (which has no `'static` backing) must take the
        // owned form without changing the encoded bytes.
        let group = |name: Cow<'static, str>| ContentGroup {
            kind: MediaKind::Text,
            name,
            handles: SmallVec::new(),
            uuids: SmallVec::new(),
            intentional_empty: false,
        };
        let borrowed = serde_json::to_value(group("text".into())).unwrap();
        let owned = serde_json::to_value(group(String::from("text").into())).unwrap();
        assert_eq!(borrowed, owned);
        assert_eq!(borrowed["name"], serde_json::json!("text"));
        let restored: ContentGroup = serde_json::from_value(borrowed).unwrap();
        assert_eq!(restored.name, "text");
        assert!(matches!(restored.name, Cow::Owned(_)));
    }

    #[test]
    fn session_id_clones_share_one_backing_allocation() {
        // Dataset assembly clones the identifier into the resident position
        // index and into the metadata projection for every conversation. Those
        // clones must be refcount bumps; a `String`-backed identifier heap-copies
        // the text at both sites, so the two copies would sit at different
        // addresses. Pointer identity is the assertion rather than a type
        // assertion so this fails on the `String` representation instead of
        // failing to compile against it.
        let id = SessionId::from("conversation-0");
        let index_key = id.clone();
        assert!(std::ptr::eq(
            id.as_str().as_ptr(),
            index_key.as_str().as_ptr()
        ));
        assert_eq!(index_key.as_str(), "conversation-0");
    }

    #[test]
    fn metadata_projection_shares_the_conversation_identifier_allocation() {
        // The second assembly-site clone is `ConversationMetadata::conversation_id`.
        let conversation = Conversation::new("session-0");
        let metadata = conversation.metadata();
        assert!(std::ptr::eq(
            conversation.session_id.as_str().as_ptr(),
            metadata.conversation_id.as_str().as_ptr()
        ));
    }

    #[test]
    fn session_id_wire_form_is_the_plain_json_string() {
        // The identifier was `#[serde(transparent)]` over `String`; the shared
        // representation must not leak its backing type into serialized bytes,
        // so pin the encoding against the raw string encoding itself.
        for text in [
            "session-0",
            "",
            "weka/trace::fa:003",
            "unicode-\u{1F680}",
            "quote\"and\\backslash",
        ] {
            let id = SessionId::from(text);
            let encoded = serde_json::to_string(&id).unwrap();
            assert_eq!(encoded, serde_json::to_string(text).unwrap());
            assert_eq!(encoded, serde_json::to_value(text).unwrap().to_string());
            let restored: SessionId = serde_json::from_str(&encoded).unwrap();
            assert_eq!(restored, id);
            assert_eq!(restored.as_str(), text);
        }
    }

    #[test]
    fn session_id_keeps_string_equality_hashing_and_ordering() {
        // `index` is a `HashMap<SessionId, usize>`; shared ownership must not
        // change key identity, equality, or sort order relative to the text.
        let a = SessionId::from("alpha");
        let a_again = SessionId::from("alpha".to_string());
        let b = SessionId::from("beta");
        assert_eq!(a, a_again);
        assert_ne!(a, b);
        assert!(a < b);
        assert_eq!(a.to_string(), "alpha");

        let mut keyed = std::collections::HashMap::new();
        keyed.insert(a.clone(), 0_usize);
        keyed.insert(b.clone(), 1_usize);
        assert_eq!(keyed.get(&a_again), Some(&0));
        assert_eq!(keyed.get(&SessionId::from("beta")), Some(&1));

        let mut sorted = [b.clone(), a.clone(), a_again];
        sorted.sort();
        assert_eq!(
            sorted.iter().map(SessionId::as_str).collect::<Vec<_>>(),
            vec!["alpha", "alpha", "beta"]
        );
    }

    #[test]
    fn lowered_text_provenance_round_trips_without_changing_unmarked_turn_encoding() {
        let ordinary = serde_json::to_value(Turn::default()).unwrap();
        assert!(ordinary.get("lowered_from_text").is_none());
        let mut lowered = Turn {
            body_is_lowered: true,
            lowered_from_text: true,
            ..Default::default()
        };
        let encoded = serde_json::to_value(&lowered).unwrap();
        assert_eq!(encoded["lowered_from_text"], true);
        let restored: Turn = serde_json::from_value(encoded).unwrap();
        assert!(restored.lowered_from_text);
        lowered.lowered_from_text = false;
        assert!(
            serde_json::to_value(&lowered)
                .unwrap()
                .get("lowered_from_text")
                .is_none()
        );
    }

    #[test]
    fn context_mode_wire_names_match_serde() {
        // `wire_name` is the single owner of the CLI/serde spelling; pin it
        // against the serde encoding so `rename_all = "snake_case"` drift
        // fails here instead of changing diagnostics silently.
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            assert_eq!(
                serde_json::to_value(mode).unwrap(),
                serde_json::Value::String(mode.wire_name().to_string())
            );
        }
    }

    #[test]
    fn live_delta_lineage_flag_is_additive_archive_data() {
        // Archives without this optional flag deserialize it as false,
        // so the external stored representation remains readable.
        let without_live_delta_flag = serde_json::json!({
            "session_id": "s",
            "turns": [],
            "system": null,
            "user_context": null,
            "context_mode": null,
            "accuracy": null,
            "dag": null,
        });
        let restored: Conversation = serde_json::from_value(without_live_delta_flag).unwrap();
        assert!(!restored.has_live_delta_rows);

        // A set flag round-trips; a false flag stays out of the JSON entirely.
        let mut live = Conversation::new("s");
        live.has_live_delta_rows = true;
        let encoded = serde_json::to_value(&live).unwrap();
        assert_eq!(
            encoded["has_live_delta_rows"],
            serde_json::Value::Bool(true)
        );
        let decoded: Conversation = serde_json::from_value(encoded).unwrap();
        assert!(decoded.has_live_delta_rows);

        let unmarked = serde_json::to_value(Conversation::new("s")).unwrap();
        assert!(unmarked.get("has_live_delta_rows").is_none());
    }

    #[test]
    fn dispatch_body_orders_the_representations_and_keeps_coexisting_tokens() {
        let raw = Handle::new(1);
        let token = Handle::new(2);
        let msg_a = Handle::new(3);
        let msg_b = Handle::new(4);

        // A raw body wins dispatch but the coexisting token handle stays
        // reachable at `[raw, token]` for token-count validation.
        assert_eq!(
            Turn::dispatch_body(Some(raw), Some(token), &[msg_a, msg_b]).as_slice(),
            &[raw, token]
        );

        assert_eq!(Turn::dispatch_body(Some(raw), None, &[]).as_slice(), &[raw]);

        assert_eq!(
            Turn::dispatch_body(None, Some(token), &[]).as_slice(),
            &[token]
        );

        assert_eq!(
            Turn::dispatch_body(None, None, &[msg_a, msg_b]).as_slice(),
            &[msg_a, msg_b]
        );

        assert!(Turn::dispatch_body(None, None, &[]).is_empty());
    }

    #[test]
    fn metadata_projects_forks_and_accuracy_without_payload_bytes() {
        let branch_id = BranchId::from("root:0");
        let mut conversation = Conversation::new("root");
        conversation.turns.push(Turn {
            branch_ids: smallvec::smallvec![branch_id.clone()],
            audio_duration_seconds: Some(1.25),
            ..Turn::default()
        });
        conversation.accuracy = Some(AccuracyAssociation {
            correlation_id: CorrelationId::from("corr-1"),
            task: "math".into(),
        });
        conversation.dag = Some(DagMetadata {
            branches: smallvec::smallvec![ConversationBranch {
                branch_id,
                child_conversation_ids: smallvec::smallvec![SessionId::from("child")],
                mode: ConversationBranchMode::Fork,
                dispatch_timing: DispatchTiming::Post,
                background: false,
            }],
            is_root: true,
            agent_depth: 0,
            parent_conversation_id: None,
            root_conversation_id: SessionId::from("root"),
        });

        let metadata = conversation.metadata();
        assert!(metadata.turns[0].has_forks);
        assert_eq!(metadata.turns[0].audio_duration_seconds, Some(1.25));
        assert_eq!(metadata.accuracy.unwrap().correlation_id.as_str(), "corr-1");
    }

    #[test]
    fn metadata_turns_keep_their_plain_array_wire_shape() {
        // `ConversationMetadata::turns` is inline storage for the single-turn
        // case; the serialized contract stays a JSON array, so a snapshot or
        // report written before the representation change still decodes.
        let mut conversation = Conversation::new("session");
        conversation.turns.push(Turn::default());
        let metadata = conversation.metadata();
        let encoded = serde_json::to_value(&metadata).unwrap();
        assert!(encoded["turns"].is_array());
        assert_eq!(encoded["turns"].as_array().unwrap().len(), 1);

        let restored: ConversationMetadata = serde_json::from_value(encoded).unwrap();
        assert_eq!(restored, metadata);

        conversation.turns.push(Turn::default());
        let two = conversation.metadata();
        assert_eq!(two.turns.len(), 2);
        let encoded = serde_json::to_value(&two).unwrap();
        assert_eq!(encoded["turns"].as_array().unwrap().len(), 2);
        assert_eq!(
            serde_json::from_value::<ConversationMetadata>(encoded).unwrap(),
            two
        );
    }
}
