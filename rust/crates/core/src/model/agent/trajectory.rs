// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.trajectory/1` record types.
//!
//! The trajectory is the source of truth for one agent session: an append-only
//! sequence of [`TrajectoryRecord`]s whose `event` field holds an externally
//! tagged [`TrajectoryEvent`]. Every struct denies unknown fields and the
//! record has an explicit `event` field, so a flattened or extended document
//! is rejected. The JSON contract lives at
//! `record.schema.json`.
//!
//! An in-memory record carries its payloads as refcounted [`Bytes`] beside
//! each [`BlobRef`] (see [`Blob`]); the JSON form holds only the reference.
//! The writer thread computes digests and persists payloads off the
//! measurement thread; the measurement thread never hashes or writes.

/// Payload-free observations for independently selected trajectory projections.
pub mod metadata;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::model::exchange::measure::FinishReason;
use crate::model::exchange::wire::ToolCallId;

use crate::model::agent::limits::{AgentCounters, AgentLimits, AgentTimeLedger};
use crate::model::agent::stop::{AgentStopReason, ChildFault, ProviderFailureClass};
use crate::model::agent::tool::ToolTermination;

/// The inline-record bound. Payloads never count against it; they are always
/// separate blobs, so a record's size grows with the NUMBER of tool calls in
/// one model response (escaped 256-byte id + 256-byte name + reference
/// envelope ≈ 3.3 KiB each), never with argument or result bytes. No
/// provider-policy cap keeps a record under this bound by construction; the
/// bound is the artifact
/// family's record-row envelope (the suite journal's 16 MiB row), beyond any
/// provider's per-completion tool-call capacity (a 128k-token completion of
/// minimal ~25-token calls carries ≈5,000 such headers). The writer enforces
/// it on the serialized record including its newline, and importers reject
/// longer lines; writer and readers share this one constant so the writer
/// can never emit a record its own readers refuse. A legitimate run hitting
/// it is a recorded scale defect (a bug), classified as infrastructure
/// (`TrajectoryStorage`), never a scored outcome.
pub const MAX_INLINE_RECORD_BYTES: usize = 16 * 1024 * 1024;

/// The per-blob payload bound, shared by the writer (which refuses a larger
/// payload, failing closed as `TrajectoryStorage` infrastructure) and the
/// index reader (which refuses an entry declaring a larger length). Harbor
/// has no trajectory artifact to match; this is the bounded-read integrity
/// guard at the artifact boundary, sized at 64 MiB — over 1,300× the largest
/// retained message (47,665 B) and 4× the 16 MiB response-allocation
/// envelope in the pinned-corpus sizing evidence. A legitimate run needing a
/// larger single payload is a recorded scale defect, never silently
/// unreadable evidence and never a scored outcome. The redacted projection
/// elides payloads instead of reading them, so it never trips this bound.
pub const MAX_BLOB_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;

/// A payload reference as serialized in `aiperf.trajectory/1`.
///
/// Both arms are live in the schema: the writer stores payloads as `Stored`,
/// and the redacted projection writes `Elided` (payload dropped, length
/// kept). `blob_seq` is dense per trial and assigned by the trial's single
/// sink; `len` is the payload length in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum BlobRef {
    /// The payload is stored under `blobs/<sha256>` at this sequence number.
    Stored {
        /// Dense per-trial payload sequence number.
        blob_seq: u32,
        /// Payload length in bytes.
        len: u64,
    },
    /// The payload was elided (a redacted replay export); only its length is
    /// known.
    Elided {
        /// Elided payload length in bytes.
        len: u64,
    },
}

/// A [`BlobRef`] plus, in memory, its resolved payload.
///
/// Serde serializes only the reference; deserialization yields no payload.
/// Reloaded records regain their payloads through the resolver on replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    reference: BlobRef,
    payload: Option<Bytes>,
}

/// A resolved payload's length did not match its reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobLengthMismatch {
    /// The length the reference declares.
    pub expected: u64,
    /// The resolved payload's length.
    pub actual: u64,
}

impl std::fmt::Display for BlobLengthMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "blob payload length {} does not match reference length {}",
            self.actual, self.expected
        )
    }
}

impl std::error::Error for BlobLengthMismatch {}

impl Blob {
    /// A stored blob whose payload is present; the reference's length is
    /// computed from the payload.
    pub fn stored(blob_seq: u32, payload: Bytes) -> Self {
        Self {
            reference: BlobRef::Stored {
                blob_seq,
                len: payload.len() as u64,
            },
            payload: Some(payload),
        }
    }

    /// An elided blob (never carries a payload).
    pub fn elided(len: u64) -> Self {
        Self {
            reference: BlobRef::Elided { len },
            payload: None,
        }
    }

    /// A reference without its payload (the deserialized form).
    pub fn from_reference(reference: BlobRef) -> Self {
        Self {
            reference,
            payload: None,
        }
    }

    /// The serialized reference.
    pub fn reference(&self) -> BlobRef {
        self.reference
    }

    /// The in-memory payload, when present.
    pub fn payload(&self) -> Option<&Bytes> {
        self.payload.as_ref()
    }

    /// Attach a resolved payload, checking its length against the reference.
    pub fn with_payload(&self, payload: Bytes) -> Result<Self, BlobLengthMismatch> {
        let declared = match self.reference {
            BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
        };
        if payload.len() as u64 != declared {
            return Err(BlobLengthMismatch {
                expected: declared,
                actual: payload.len() as u64,
            });
        }
        Ok(Self {
            reference: self.reference,
            payload: Some(payload),
        })
    }
}

impl Serialize for Blob {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.reference.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Blob {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self::from_reference(BlobRef::deserialize(deserializer)?))
    }
}

/// The digest of a resolved agent definition (prompt, tools, observation and
/// preset config): exactly 64 lowercase hex characters (a SHA-256).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct AgentDefinitionDigest(String);

/// A definition digest was not exactly 64 lowercase hex characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentDefinitionDigestError;

impl std::fmt::Display for AgentDefinitionDigestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "agent definition digest must be exactly 64 lowercase hex characters"
        )
    }
}

impl std::error::Error for AgentDefinitionDigestError {}

impl AgentDefinitionDigest {
    /// Validate a digest string. Validation errors do not echo the input.
    pub fn new(digest: impl Into<String>) -> Result<Self, AgentDefinitionDigestError> {
        let digest = digest.into();
        let is_valid = digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !is_valid {
            return Err(AgentDefinitionDigestError);
        }
        Ok(Self(digest))
    }

    /// Borrow the validated digest.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for AgentDefinitionDigest {
    type Error = AgentDefinitionDigestError;

    fn try_from(digest: String) -> Result<Self, Self::Error> {
        Self::new(digest)
    }
}

impl<'de> Deserialize<'de> for AgentDefinitionDigest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let digest = String::deserialize(deserializer)?;
        Self::new(digest).map_err(serde::de::Error::custom)
    }
}

/// The index of one model call within a session, dense from zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelCallIndex(u32);

impl ModelCallIndex {
    /// Wrap a dense call index.
    pub fn new(index: u32) -> Self {
        Self(index)
    }

    /// The wrapped index.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for ModelCallIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A session's position in the delegation tree: the root session is the empty
/// path, and a child's path extends its parent's by one segment.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AgentPath(Vec<u32>);

impl AgentPath {
    /// The root session's path.
    pub fn root() -> Self {
        Self(Vec::new())
    }

    /// The path segments; the root's is empty.
    pub fn segments(&self) -> &[u32] {
        &self.0
    }

    /// Whether this is the root session's path.
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    /// The delegation depth (the root is at depth zero).
    pub fn depth(&self) -> usize {
        self.0.len()
    }

    /// The child path formed by appending `index`.
    pub fn child(&self, index: u32) -> Self {
        let mut segments = self.0.clone();
        segments.push(index);
        Self(segments)
    }

    /// The parent path, or `None` at the root.
    pub fn parent(&self) -> Option<Self> {
        let (.., rest) = self.0.split_last()?;
        Some(Self(rest.to_vec()))
    }

    /// Whether this path is exactly `parent` plus one final segment.
    pub fn is_direct_child_of(&self, parent: &AgentPath) -> bool {
        self.0.len() == parent.0.len() + 1 && self.0.starts_with(&parent.0)
    }
}

impl std::fmt::Display for AgentPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[")?;
        for (index, segment) in self.0.iter().enumerate() {
            if index > 0 {
                write!(f, ".")?;
            }
            write!(f, "{segment}")?;
        }
        write!(f, "]")
    }
}

/// Server-reported token usage of one completed model call.
///
/// This is the trajectory's artifact snapshot of usage, a different concept
/// from the endpoint layer's streaming decode DTO (the same two-concepts
/// split as the text segment type versus the tool-calling chat message in
/// `crate::model::exchange::wire`). The token ledger charges uncached input as
/// `prompt_tokens − cached_prompt_tokens`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Usage {
    /// Total input (prompt) tokens, including cached ones.
    pub prompt_tokens: u32,
    /// The cached subset of the input tokens.
    pub cached_prompt_tokens: u32,
    /// Output (completion) tokens.
    pub completion_tokens: u32,
}

impl Usage {
    /// Uncached input tokens.
    pub fn uncached_prompt_tokens(&self) -> u32 {
        self.prompt_tokens.saturating_sub(self.cached_prompt_tokens)
    }

    /// Total tokens: input plus output.
    pub fn total_tokens(&self) -> u64 {
        u64::from(self.prompt_tokens) + u64::from(self.completion_tokens)
    }
}

/// The kind of a model-output format error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatErrorKind {
    /// The reply ended on the length finish without a valid call.
    Length,
    /// The reply carried no tool call where one was required.
    NoToolCall,
    /// The reply carried more tool calls than the per-turn bound (a provider
    /// cap rejection by the assembler is model output, not transport).
    TooManyToolCalls,
    /// The reply declared a tool-call id the session already holds (planned
    /// by an earlier completion or twice in this one). The fold's
    /// session-unique id invariant rejects such a completion, so the runner
    /// settles it as the model's format error instead: a provider that
    /// recycles ids produces an ambiguous reply, never a storage fault.
    DuplicateToolCallId,
}

crate::model::agent::serde_util::strict_unit_enum!(
    FormatErrorKind,
    "format error kind",
    "length" => FormatErrorKind::Length,
    "no_tool_call" => FormatErrorKind::NoToolCall,
    "too_many_tool_calls" => FormatErrorKind::TooManyToolCalls,
    "duplicate_tool_call_id" => FormatErrorKind::DuplicateToolCallId,
);

/// What triggered a context compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    /// The provider rejected the issued call for context length (Harbor
    /// bfc6c005 `ContextLengthExceededError`).
    ProviderOverflow,
    /// The pre-issue projection fired: the previous server-reported usage
    /// plus the call's output cap exceeds the authored context window. Harbor
    /// reaches this state only reactively; the native loop refuses to issue a
    /// request it already knows the provider must reject, and recovers by the
    /// same summarization path.
    ProjectedOverflow,
    /// The estimated free context dropped below the authored proactive
    /// threshold (Harbor, default 8000 free tokens).
    ProactiveThreshold,
}

crate::model::agent::serde_util::strict_unit_enum!(
    CompactionTrigger,
    "compaction trigger",
    "provider_overflow" => CompactionTrigger::ProviderOverflow,
    "projected_overflow" => CompactionTrigger::ProjectedOverflow,
    "proactive_threshold" => CompactionTrigger::ProactiveThreshold,
);

/// Which recovery tier produced the handoff (Harbor bfc6c005's
/// fallback chain).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTier {
    /// The full three-step summarization handoff (summary, then questions,
    /// then answers): the history is replaced by its
    /// first message, the question exchange, and the handoff.
    Summarized,
    /// The short-summary fallback: the unwound history is kept and the
    /// handoff carries the task plus a brief continuation summary.
    ShortSummary,
    /// The no-model recovery class: the oracle's screen fallback or a host
    /// policy's deterministic replacement. Host sidecars distinguish the latter.
    ScreenOnly,
}

crate::model::agent::serde_util::strict_unit_enum!(
    CompactionTier,
    "compaction tier",
    "summarized" => CompactionTier::Summarized,
    "short_summary" => CompactionTier::ShortSummary,
    "screen_only" => CompactionTier::ScreenOnly,
);

/// The kind of a recorded harness-side wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitKind {
    /// Queued for issuance.
    Queue,
    /// Retry backoff.
    Backoff,
    /// Environment provisioning.
    Provision,
    /// Sink wait recorded by bounded-sink producers in retained artifacts.
    /// Current unbounded native trajectory producers never emit this kind.
    Sink,
}

crate::model::agent::serde_util::strict_unit_enum!(
    WaitKind,
    "wait kind",
    "queue" => WaitKind::Queue,
    "backoff" => WaitKind::Backoff,
    "provision" => WaitKind::Provision,
    "sink" => WaitKind::Sink,
);

/// One tool invocation as declared by a completed model call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallHeader {
    /// The invocation identity.
    pub call_id: ToolCallId,
    /// The tool name.
    pub name: String,
    /// The argument payload reference.
    pub args: Blob,
}

/// The `started` event payload: session open, written first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartedEvent {
    /// Digest of the resolved program (prompt, tools, observation, preset).
    pub program: AgentDefinitionDigest,
    /// The session's limits.
    pub limits: AgentLimits,
    /// The parent tool call that delegated this session, when this is a child.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub parent_call: Option<ToolCallId>,
    /// The request-plane session identity.
    pub session_id: String,
}

/// The `model_call_planned` event payload: the write-ahead intent for one
/// model call, carrying no request digest (the measurement thread never
/// hashes; every request is reconstructible from the blobs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCallPlannedEvent {
    /// The planned call.
    pub call: ModelCallIndex,
    /// References to the newly appended history messages since the last call.
    pub appended: Vec<Blob>,
    /// Complete current host-owned record sidecars on the session's first plan.
    /// Empty on later plans and omitted when no host records exist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy_records: Vec<Blob>,
    /// The request `tools` payload reference, when tools are offered.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub tools: Option<Blob>,
    /// The sampling payload reference.
    pub sampling: Blob,
    /// The call's output cap; explicit null records the server default.
    #[serde(deserialize_with = "deserialize_output_cap")]
    pub max_output_tokens: Option<u32>,
}

fn deserialize_output_cap<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<u32>::deserialize(deserializer)
}

/// The `model_call_first_token` event payload: first-token observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCallFirstTokenEvent {
    /// The call that produced its first token.
    pub call: ModelCallIndex,
}

/// The `model_call_completed` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCallCompletedEvent {
    /// The settled call.
    pub call: ModelCallIndex,
    /// The assembled assistant message payload reference.
    pub message: Blob,
    /// The tool invocations the message declared.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallHeader>,
    /// Why the provider stopped generating.
    pub finish: FinishReason,
    /// Server-reported usage.
    pub usage: Usage,
    /// Links this call to its standard request record.
    pub record_uuid: Uuid,
}

/// The `model_call_failed` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCallFailedEvent {
    /// The failed call.
    pub call: ModelCallIndex,
    /// The typed provider-failure class.
    pub class: ProviderFailureClass,
}

/// The `format_error` event payload: a model-output format error observation.
///
/// When the rejected call settled with an assembled reply (a `Completed`
/// outcome the program then refused — the length finish, no valid tool call,
/// or more declared calls than the authored per-turn cap), the record retains
/// that reply exactly as a completion would: the assembled assistant message
/// and its declared tool-call argument payloads. The `format_error` event and
/// its `kind` are the honest label: these bytes are the REJECTED output —
/// partial on a length finish, malformed for the program otherwise — never a
/// valid completion.
///
/// A plan-level rejection (`ModelOutputRejected`) carries no assembly: the
/// endpoint refuses the stream before a finish frame, so no native assembly
/// exists to retain. Its `message`, `tool_calls` and `finish` stay absent
/// (never null), and the raw capture lane's bytes remain the lossless record of
/// that output — joined by `record_uuid`, which IS present there: the request
/// was issued. Among records written by producers that carry the field the
/// plan-level rejection is the only assembly-free form of this event:
/// capture-overflow and
/// provider or transport failures never produce a `format_error` event at all
/// (they stop as provider failures or harness faults), and a cancellation
/// settles the call with no capture. (Artifacts written before these fields existed carry
/// none of the four optional fields on any `format_error` record.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FormatErrorEvent {
    /// The call whose output was rejected.
    pub call: ModelCallIndex,
    /// The format-error kind.
    pub kind: FormatErrorKind,
    /// The usage the provider reported for the rejected call; rejected outputs
    /// still consumed tokens, and the fold charges them. Zero when the outcome
    /// carried no usage (a plan-level `ModelOutputRejected`).
    pub usage: Usage,
    /// The rejected assembled assistant message payload; absent for a
    /// plan-level rejection, where no assembly exists.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub message: Option<Blob>,
    /// The tool invocations the rejected message declared, with their raw
    /// argument payloads retained verbatim (they may be the malformed bytes
    /// the program rejected); absent when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallHeader>,
    /// Why the provider stopped generating, exactly as a completion records
    /// it; absent for a plan-level rejection, whose stream was refused before
    /// a finish frame.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub finish: Option<FinishReason>,
    /// The standard request record this call links to — the join key to the
    /// request plane's raw capture, which pairs the retained assembly with
    /// the lossless raw capture bytes. Present on every format_error record a
    /// current producer writes, including a plan-level rejection (the request
    /// was issued, so the linkage exists); absent only on artifacts from
    /// producers that predate the field.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub record_uuid: Option<Uuid>,
}

/// The `budget_refused` event payload: a model call was refused at issuance
/// because its budget reservation failed.
///
/// This is an observation only: no request was issued, no usage was charged,
/// and the session's terminal `stopped` record carries the resulting stop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetRefusedEvent {
    /// Why the budget reservation failed.
    pub cause: String,
    /// The budget unit whose reservation failed.
    pub unit: String,
    /// The amount requested for the refused reservation.
    pub requested: u64,
    /// The amount already committed against the budget.
    pub committed: u64,
    /// The configured budget cap, when one exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    /// The remaining budget headroom, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u64>,
}

/// The `context_compaction` event payload: the session's conversation history
/// was compacted by oracle summarization or a host policy and the trial continued.
///
/// The record is the replay-visible boundary the oracle marks with
/// `extra.context_management = {"type": "compaction", "boundary": "replace"}`.
/// `history` is the COMPLETE post-compaction native request history, so replay
/// reconstructs later request windows from this record alone, even when the
/// compaction preceded the session's first planned call or dropped messages
/// that no planned window had recorded yet. Oracle tiers retain a prefix and
/// append their handoff; a host policy may retain arbitrary native indices and
/// carries its non-chat elision records in `policy_records`.
///
/// When `call` is present the provider rejected that issued call for context
/// length and this record settles it (the fold charges no usage for the
/// rejected call itself; the request plane's raw capture is its lossless
/// record). The summarization sub-calls are not session model calls — Harbor
/// tracks them as subagent metrics and folds their tokens into the reported
/// totals — so they are not planned or settled
/// here; their combined usage is charged to the session's counters from
/// `usage`, and their requests stay lossless on the request plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextCompactionEvent {
    /// The issued call whose provider rejection triggered recovery; absent
    /// for the projected/proactive triggers, which fire before the next call
    /// is planned.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub call: Option<ModelCallIndex>,
    /// What triggered the compaction.
    pub trigger: CompactionTrigger,
    /// Which recovery tier produced the handoff.
    pub tier: CompactionTier,
    /// Number of pre-compaction native messages retained verbatim. Oracle
    /// tiers retain a prefix; a host policy may retain an interior selection.
    pub retained: u32,
    /// Messages dropped by the unwind and the replacement together.
    pub dropped: u32,
    /// The complete post-compaction native request history, in order.
    pub history: Vec<Blob>,
    /// Complete post-compaction host-owned record sidecars. Empty for oracle
    /// recovery and omitted from its serialized records byte-for-byte.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy_records: Vec<Blob>,
    /// Combined server-reported usage of the summarization sub-calls; zero
    /// for the no-model fallback tier.
    pub usage: Usage,
}

/// The `tool_call_planned` event payload: the write-ahead intent for one tool
/// call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallPlannedEvent {
    /// The invocation identity.
    pub call_id: ToolCallId,
    /// The tool name.
    pub tool: String,
    /// The argument payload reference.
    pub args: Blob,
}

/// The `tool_call_completed` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallCompletedEvent {
    /// The invocation identity.
    pub call_id: ToolCallId,
    /// How the call terminated.
    pub termination: ToolTermination,
    /// The output payload reference.
    pub output: Blob,
    /// The output size before bounding.
    pub raw_output_bytes: u64,
    /// Wall duration of the call.
    pub duration_ns: u64,
}

/// The `waited` event payload: a harness-side wait, subtracted from working
/// time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaitedEvent {
    /// The wait kind.
    pub kind: WaitKind,
    /// The wait duration in nanoseconds.
    pub ns: u64,
}

/// The `child_started` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChildStartedEvent {
    /// The child's path.
    pub child: AgentPath,
    /// The child's resolved program digest.
    pub program: AgentDefinitionDigest,
    /// The child's limits (the minimum of requested and parent-remaining).
    pub limits: AgentLimits,
}

/// The `child_stopped` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChildStoppedEvent {
    /// The child's path.
    pub child: AgentPath,
    /// Why the child stopped.
    pub stop: AgentStopReason,
    /// The child's terminal counters (its own subtree's charges). The parent
    /// folds them into its own counters, so a delegated child's model calls,
    /// tool calls and tokens charge the parent's budgets: the parent's fold
    /// stays a pure function of the parent's own records.
    pub counters: AgentCounters,
}

/// The `stopped` event payload: session terminal, written last.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoppedEvent {
    /// Why the session stopped.
    pub stop: AgentStopReason,
    /// The folded time ledger.
    pub ledger: AgentTimeLedger,
    /// The folded counters.
    pub counters: AgentCounters,
}

/// One trajectory event. `event` is an explicit record field holding this
/// externally tagged enum; large variants are boxed so a record on the stack
/// stays small.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryEvent {
    /// Session open.
    Started(Box<StartedEvent>),
    /// Write-ahead model-call intent.
    ModelCallPlanned(ModelCallPlannedEvent),
    /// First token of a model call observed.
    ModelCallFirstToken(ModelCallFirstTokenEvent),
    /// A model call settled successfully.
    ModelCallCompleted(ModelCallCompletedEvent),
    /// A model call failed with a typed provider class.
    ModelCallFailed(ModelCallFailedEvent),
    /// The model's output was rejected as malformed for the program.
    FormatError(FormatErrorEvent),
    /// A model call was refused at issuance by budget reservation.
    BudgetRefused(BudgetRefusedEvent),
    /// The conversation history was compacted and the session continued
    /// (see [`ContextCompactionEvent`]).
    ContextCompaction(ContextCompactionEvent),
    /// Write-ahead tool-call intent.
    ToolCallPlanned(ToolCallPlannedEvent),
    /// A tool call terminated.
    ToolCallCompleted(ToolCallCompletedEvent),
    /// A harness-side wait.
    Waited(WaitedEvent),
    /// A delegated child session started.
    ChildStarted(Box<ChildStartedEvent>),
    /// A delegated child session stopped.
    ChildStopped(ChildStoppedEvent),
    /// Session terminal.
    Stopped(Box<StoppedEvent>),
}

impl TrajectoryEvent {
    /// The wire name of the event variant.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Started(_) => "started",
            Self::ModelCallPlanned(_) => "model_call_planned",
            Self::ModelCallFirstToken(_) => "model_call_first_token",
            Self::ModelCallCompleted(_) => "model_call_completed",
            Self::ModelCallFailed(_) => "model_call_failed",
            Self::FormatError(_) => "format_error",
            Self::BudgetRefused(_) => "budget_refused",
            Self::ContextCompaction(_) => "context_compaction",
            Self::ToolCallPlanned(_) => "tool_call_planned",
            Self::ToolCallCompleted(_) => "tool_call_completed",
            Self::Waited(_) => "waited",
            Self::ChildStarted(_) => "child_started",
            Self::ChildStopped(_) => "child_stopped",
            Self::Stopped(_) => "stopped",
        }
    }
}

/// One trajectory record. `seq` is dense per trial: the trial's one
/// trajectory sink assigns it at submission, so a delegated child session's
/// records interleave into the parent's sequence (each session's own records
/// are strictly increasing, not dense). Records are never rewritten.
///
/// Deserialization enforces the canonical JSON form: the input must equal
/// what serialization produces — objects only (serde's derived struct route
/// also accepts positional arrays, which the schema forbids), unit variants
/// as plain strings, optional fields absent rather than null, no unknown
/// keys, and no duplicate object members (the streaming parse rejects a
/// repeated member the moment it arrives; a plain `serde_json::Value` buffer
/// would erase repeats last-wins before decoding could see them).
/// Replay/import is not the measurement path, so the check can
/// afford to buffer the value, decode it, and require the re-serialized form
/// to equal the input (member-based equality; object order is not
/// contractual).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TrajectoryRecord {
    /// Persistence-only transformation. Present only when secret values matched;
    /// these records cannot reconstruct the original byte-exact conversation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persistence: Option<PersistenceProvenance>,
    /// Dense per-trial sequence number, assigned by the trial's one sink
    /// at submission.
    pub seq: u64,
    /// The session path this record belongs to (child sessions interleave
    /// into the trial's one sequence).
    pub path: AgentPath,
    /// Event timestamp in nanoseconds from the injected clock.
    pub at_ns: i64,
    /// The event.
    pub event: TrajectoryEvent,
}

/// A selective persistence transformation, not an original-conversation replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistenceProvenance {
    /// Exact runtime environment-sourced values were replaced with visible markers.
    EnvSourcedRedacted,
}

crate::model::agent::serde_util::strict_unit_enum!(
    PersistenceProvenance,
    "persistence provenance",
    "env_sourced_redacted" => PersistenceProvenance::EnvSourcedRedacted,
);

/// The deserialization shadow of [`TrajectoryRecord`] (the canonical-form
/// check below needs a derived decode to compare against).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrajectoryRecordShadow {
    #[serde(
        default,
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    persistence: Option<PersistenceProvenance>,
    seq: u64,
    path: AgentPath,
    at_ns: i64,
    event: TrajectoryEvent,
}

/// Buffer the input as a `serde_json::Value`, rejecting repeated object
/// members as they arrive: the stream's map access yields repeats, while a
/// plain `Value` would erase them (last-wins) before any strictness check
/// could see them. `Map::insert` returns the evicted member, which is the
/// detection point.
fn parse_unique_json<'de, D>(deserializer: D) -> Result<serde_json::Value, D::Error>
where
    D: serde::Deserializer<'de>,
{
    /// A `Value` built through the duplicate-rejecting visitor, for the
    /// recursion into array items and object members.
    struct DupCheckedValue(serde_json::Value);

    impl<'de> Deserialize<'de> for DupCheckedValue {
        fn deserialize<D2>(deserializer: D2) -> Result<Self, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            deserializer
                .deserialize_any(NodeVisitor)
                .map(DupCheckedValue)
        }
    }

    struct NodeVisitor;

    impl<'de> serde::de::Visitor<'de> for NodeVisitor {
        type Value = serde_json::Value;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON value with unique object members")
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Bool(value))
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Number(value.into()))
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Number(value.into()))
        }

        fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            serde_json::Number::from_f64(value)
                .map(serde_json::Value::Number)
                .ok_or_else(|| E::custom("non-finite number"))
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
            Ok(serde_json::Value::String(value.to_string()))
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
            Ok(serde_json::Value::String(value))
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Null)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(serde_json::Value::Null)
        }

        fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
        where
            D2: serde::Deserializer<'de>,
        {
            deserializer.deserialize_any(NodeVisitor)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut items = Vec::new();
            while let Some(item) = seq.next_element::<DupCheckedValue>()? {
                items.push(item.0);
            }
            Ok(serde_json::Value::Array(items))
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut members = serde_json::Map::new();
            while let Some(key) = map.next_key::<String>()? {
                let value = map.next_value::<DupCheckedValue>()?.0;
                if members.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate object member"));
                }
            }
            Ok(serde_json::Value::Object(members))
        }
    }

    deserializer.deserialize_any(NodeVisitor)
}

impl<'de> Deserialize<'de> for TrajectoryRecord {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error;
        let input = parse_unique_json(deserializer)?;
        let shadow = TrajectoryRecordShadow::deserialize(&input).map_err(Error::custom)?;
        let record = Self {
            persistence: shadow.persistence,
            seq: shadow.seq,
            path: shadow.path,
            at_ns: shadow.at_ns,
            event: shadow.event,
        };
        // serde_json's object equality is member-based under either map
        // implementation, so the comparison is key-order insensitive.
        let canonical = serde_json::to_value(&record).map_err(Error::custom)?;
        if canonical != input {
            return Err(Error::custom(
                "trajectory record is not in canonical JSON form",
            ));
        }
        Ok(record)
    }
}

impl TrajectoryRecord {
    /// Every payload reference this record carries, in event field order.
    ///
    /// This is the one walk over a record's [`Blob`]s: the writer persists
    /// these payloads, and importers scan them (a redacted trajectory's
    /// `Elided` references are refused through this same view).
    ///
    /// `blobs` and [`Self::blobs_mut`] are deliberately twin enumerations of
    /// the same payload set in the same order: the security-critical "every
    /// payload" property stays auditable by eye, which a macro generating
    /// both would hide. Any change to one must mirror in the other; the
    /// reader (attach) and the redactor (elide) both fail their tests when
    /// an arm is dropped.
    pub fn blobs(&self) -> Vec<&Blob> {
        match &self.event {
            TrajectoryEvent::ModelCallPlanned(e) => e
                .appended
                .iter()
                .chain(&e.policy_records)
                .chain(e.tools.iter())
                .chain(std::iter::once(&e.sampling))
                .collect(),
            TrajectoryEvent::ModelCallCompleted(e) => std::iter::once(&e.message)
                .chain(e.tool_calls.iter().map(|t| &t.args))
                .collect(),
            TrajectoryEvent::FormatError(e) => e
                .message
                .iter()
                .chain(e.tool_calls.iter().map(|t| &t.args))
                .collect(),
            TrajectoryEvent::ContextCompaction(e) => {
                e.history.iter().chain(&e.policy_records).collect()
            }
            TrajectoryEvent::ToolCallPlanned(e) => vec![&e.args],
            TrajectoryEvent::ToolCallCompleted(e) => vec![&e.output],
            _ => vec![],
        }
    }

    /// The mutable form of [`Self::blobs`], used by the read path to attach
    /// verified payloads to their references and by the redactor to elide
    /// them. The two must enumerate the same payloads in the same order —
    /// see the comment above `blobs`.
    pub fn blobs_mut(&mut self) -> Vec<&mut Blob> {
        match &mut self.event {
            TrajectoryEvent::ModelCallPlanned(e) => e
                .appended
                .iter_mut()
                .chain(&mut e.policy_records)
                .chain(e.tools.iter_mut())
                .chain(std::iter::once(&mut e.sampling))
                .collect(),
            TrajectoryEvent::ModelCallCompleted(e) => std::iter::once(&mut e.message)
                .chain(e.tool_calls.iter_mut().map(|t| &mut t.args))
                .collect(),
            TrajectoryEvent::FormatError(e) => e
                .message
                .iter_mut()
                .chain(e.tool_calls.iter_mut().map(|t| &mut t.args))
                .collect(),
            TrajectoryEvent::ContextCompaction(e) => {
                e.history.iter_mut().chain(&mut e.policy_records).collect()
            }
            TrajectoryEvent::ToolCallPlanned(e) => vec![&mut e.args],
            TrajectoryEvent::ToolCallCompleted(e) => vec![&mut e.output],
            _ => vec![],
        }
    }
}

/// The durable identity of a closed trajectory, returned by the sink's
/// close acknowledgement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryRef {
    /// Lowercase hex SHA-256 of the written `trajectory.jsonl`; empty when no
    /// log was written (`Off` recording or the in-memory sink make no durable
    /// hash claim).
    pub sha256: String,
    /// The number of records written.
    pub records: u64,
}

/// Errors from the trajectory sink (`submit`/`close`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrajectoryError {
    /// The writer thread latched an I/O error (for example ENOSPC); the
    /// session's next submit or close observes it.
    Io(std::io::ErrorKind),
    /// The sink was closed before this submit.
    Closed,
}

impl std::fmt::Display for TrajectoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(kind) => write!(f, "trajectory writer I/O error: {kind}"),
            Self::Closed => write!(f, "trajectory sink is closed"),
        }
    }
}

impl std::error::Error for TrajectoryError {}

/// Everything needed to open a session's state machine and write its
/// `started` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentHeader {
    /// The request-plane session identity.
    pub session_id: String,
    /// The session's delegation path.
    pub path: AgentPath,
    /// Session start timestamp in nanoseconds.
    pub started_at_ns: i64,
    /// The resolved program digest.
    pub definition_digest: AgentDefinitionDigest,
    /// The parent tool call that delegated this session, when a child.
    pub parent_call: Option<ToolCallId>,
}

/// The runner's terminal outcome for one session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentOutcome {
    /// Why the session stopped.
    pub stop: AgentStopReason,
    /// The folded time ledger.
    pub ledger: AgentTimeLedger,
    /// The folded counters.
    pub counters: AgentCounters,
    /// The closed trajectory, when recording was on.
    pub trajectory: Option<TrajectoryRef>,
    /// The call that submitted, when the stop was a submission.
    pub submit_call: Option<ModelCallIndex>,
    /// The first infrastructure death in the session's delegated subtree:
    /// the earliest settled child's own non-attributable stop or
    /// its own carried fault, in deterministic settlement order (call order
    /// within a delegate batch, batch order across a session). `None` when no
    /// delegated descendant faulted. The delegation loop's parent keeps
    /// running and answering the faulting child's call `Exited{1}`; this
    /// field is how the trial classifier nonetheless sees the fault.
    pub child_fault: Option<ChildFault>,
}
