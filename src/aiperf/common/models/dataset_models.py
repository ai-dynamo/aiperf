# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from functools import cached_property
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import Field, field_validator, model_validator

from aiperf.common.enums import (
    ConversationBranchMode,
    ConversationContextMode,
    MediaType,
    MemoryMapFormat,
    ReplayDependencyEvent,
    TurnInputKind,
)
from aiperf.common.enums.enums import SubagentType
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.branch import ConversationBranchInfo
from aiperf.common.models.prerequisites import TurnPrerequisite
from aiperf.common.types import MediaTypeT
from aiperf.plugin.enums import DatasetClientStoreType, DatasetSamplingStrategy


class DatasetClientMetadata(AIPerfBaseModel):
    """Base class for dataset client access metadata.

    Uses discriminated union pattern based on client_type for extensibility.
    Workers receive this metadata to know how to access the dataset backing store.
    """

    discriminator_field: ClassVar[str] = "client_type"

    client_type: DatasetClientStoreType = Field(
        ...,
        description="The type of client store to use for dataset access.",
    )


class MemoryMapClientMetadata(DatasetClientMetadata):
    """Client metadata for memory-mapped dataset access.

    Contains paths to mmap files that workers use for zero-copy,
    O(1) conversation lookups.
    """

    client_type: DatasetClientStoreType = DatasetClientStoreType.MEMORY_MAP

    format: MemoryMapFormat = Field(
        default=MemoryMapFormat.CONVERSATION,
        description="Storage format of the memory-mapped dataset files "
        "(serialized Conversations vs pre-encoded per-turn payload bytes).",
    )
    data_file_path: Path = Field(
        ...,
        description="Path to the memory-mapped data file containing serialized conversations.",
    )
    index_file_path: Path = Field(
        ...,
        description="Path to the memory-mapped index file for O(1) conversation lookups.",
    )
    conversation_count: int = Field(
        default=0,
        ge=0,
        description="Number of conversations stored in the mmap files.",
    )
    total_size_bytes: int = Field(
        default=0,
        ge=0,
        description="Total (uncompressed) size of the data file in bytes.",
    )
    # Pre-compressed files for Kubernetes HTTP transfer (optional). main's mmap
    # writer (memory_map_utils.MemoryMapWriter) populates the explicit path
    # fields; agentx's compress-only mode keys off the ``compressed`` flag.
    # Both are kept so neither writer/reader breaks during the staged port.
    compressed: bool = Field(
        default=False,
        description="Whether the data/index files referenced here are themselves "
        "zstd-compressed in place (agentx k8s compress_only mode).",
    )
    compressed_data_file_path: Path | None = Field(
        default=None,
        description="Path to zstd-compressed data file for HTTP transfer (K8s only).",
    )
    compressed_index_file_path: Path | None = Field(
        default=None,
        description="Path to zstd-compressed index file for HTTP transfer (K8s only).",
    )
    compressed_size_bytes: int = Field(
        default=0,
        ge=0,
        description="Total size of the compressed data file in bytes. 0 when not compressed.",
    )


class Media(AIPerfBaseModel):
    """Base class for all media fields. Contains name and contents of the media data."""

    name: str = Field(default="", description="Name of the media field.")

    contents: list[str] = Field(
        default=[],
        description="List of media contents. Supports batched media payload in a single turn.",
    )


class Text(Media):
    """Media that contains text/prompt data."""

    media_type: ClassVar[MediaTypeT] = MediaType.TEXT


class Image(Media):
    """Media that contains image data."""

    media_type: ClassVar[MediaTypeT] = MediaType.IMAGE

    uuids: list[str] = Field(
        default_factory=list,
        description="Optional cache UUIDs aligned 1:1 with `contents`. "
        "UUID-only references normalize omitted contents to empty strings; "
        "otherwise lengths must match. "
        "vLLM-extension only: opaque IDs that let the server reuse a cached "
        "processed image embedding across requests. Authored UUIDs pass through "
        "on the chat endpoint regardless of automatic stripping.",
    )

    @model_validator(mode="after")
    def _validate_uuid_alignment(self) -> "Image":
        if self.uuids and not self.contents:
            self.contents = [""] * len(self.uuids)
        elif self.uuids and len(self.uuids) != len(self.contents):
            raise ValueError(
                f"Image.uuids length ({len(self.uuids)}) must match "
                f"contents length ({len(self.contents)}) when set."
            )
        if any(uuid == "" for uuid in self.uuids):
            raise ValueError("Image.uuids must not contain empty strings")
        return self


class Audio(Media):
    """Media that contains audio data."""

    media_type: ClassVar[MediaTypeT] = MediaType.AUDIO


class Video(Media):
    """Media that contains video data."""

    media_type: ClassVar[MediaTypeT] = MediaType.VIDEO


class ReplayTurnReference(AIPerfBaseModel):
    """Dataset-stable reference to one request in a replay dependency graph."""

    conversation_id: str = Field(description="Referenced conversation ID.")
    turn_index: int = Field(ge=0, description="Referenced turn index.")
    event: ReplayDependencyEvent = Field(
        default=ReplayDependencyEvent.COMPLETION,
        description="Required predecessor transport boundary.",
    )
    delay_ns: int = Field(
        default=0,
        ge=0,
        le=2**63 - 1,
        description="Delay after the predecessor event in nanoseconds.",
    )


class TurnMetadata(AIPerfBaseModel):
    """Metadata of a turn."""

    timestamp_ms: int | float | None = Field(
        default=None,
        description="The absolute timestamp of the turn in milliseconds.",
    )
    delay_ms: int | float | None = Field(
        default=None,
        ge=0,
        description="The delay of the turn in the conversation (in milliseconds).",
    )
    api_time_ms: int | float | None = Field(
        default=None,
        ge=0,
        description=(
            "Recorded server processing duration of this turn in milliseconds "
            "(the capture's per-request api_time). With timestamp_ms it gives the "
            "turn's recorded interval [timestamp_ms, timestamp_ms + api_time_ms], "
            "which happens-before completion gating uses to derive cross-turn "
            "predecessors and the end-to-start residual. A duration, not warped "
            "(only inter-request idle gaps are compressed). None for loaders "
            "without per-request timing."
        ),
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "The turn's max_tokens: the output length the replay requests for this "
            "turn. Trace loaders set it from the recorded output length. "
            "AGENTIC_REPLAY's output-tokens start weighting uses it as an estimate of "
            "how long the turn holds a lane. None for loaders without one."
        ),
    )
    source_trace_id: str | None = Field(
        default=None,
        description=(
            "Original trace/conversation id that produced this reconstructed turn. "
            "Set by trace loaders when replay conversations are split or reshaped."
        ),
    )
    source_outer_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index of the original top-level source request within "
            "source_trace_id. Set by Weka trace loaders for turns that map to a "
            "raw top-level request."
        ),
    )
    source_inner_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index within the nested source request list identified "
            "by source_outer_idx. Set by Weka trace loaders for subagent child "
            "requests."
        ),
    )
    source_kind: str | None = Field(
        default=None,
        description=(
            "Loader-specific label for the turn's origin: Weka trace loaders "
            "set the reconstruction kind (weka_main, weka_flat), the "
            "SPEED-Bench loader sets the row's benchmark category (coding, "
            "math, low_entropy)."
        ),
    )
    replay_predecessors: list["ReplayTurnReference"] = Field(
        default_factory=list,
        description=(
            "Cross-stream requests that reached a recorded terminal outcome before "
            "this request began and must complete before agentic replay may issue it."
        ),
    )
    branch_ids: list[str] = Field(
        default_factory=list,
        description="Branch IDs declared on this turn (DAG projection). "
        "Mirrors ``Turn.branch_ids`` for ``ConversationMetadata`` consumers.",
    )
    has_forks: bool = Field(
        default=False,
        description="True if this turn triggers any FORK-mode branch. Stamped at "
        "load time by the dag_jsonl loader's topology walk so the sticky router "
        "can defer parent-session eviction until all forks have spawned. Stays "
        "False on non-DAG datasets.",
    )
    no_request: bool = Field(
        default=False,
        description="True if this turn is a virtual orchestrator firing that issues "
        "no HTTP request. Propagated into the issued Credit so the worker returns it "
        "immediately without contacting the inference server. Stays False for normal "
        "turns.",
    )
    prerequisites: list["TurnPrerequisite"] = Field(
        default_factory=list,
        description="Conditions gating dispatch of this turn (DAG projection). "
        "Mirrors ``Turn.prerequisites`` so consumers of "
        "``ConversationMetadata`` can reach prereqs without holding the full "
        "Turn list.",
    )
    raw_messages_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Number of OpenAI-compatible raw messages on the source Turn. "
            "None means Turn.raw_messages is None; zero means an explicit empty "
            "messages delta."
        ),
    )
    theoretical_prefix_cache_hit_blocks: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Number of leading hash-id blocks that would be prefix-cache hits "
            "for this turn under an infinite per-session cache. None when the "
            "dataset loader did not provide hash-block metadata."
        ),
    )
    theoretical_prefix_cache_total_blocks: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Number of hash-id blocks considered for theoretical prefix-cache "
            "hit accounting. Pairs with theoretical_prefix_cache_hit_blocks."
        ),
    )
    input_kind: TurnInputKind | None = Field(
        default=None,
        description=(
            "Classification of what produced this turn's new input: genuine "
            "user/agent text input vs tool-result continuation. None when the "
            "dataset loader did not provide the signal."
        ),
    )


class Turn(AIPerfBaseModel):
    """A dataset representation of a single turn within a conversation.

    A turn is a single interaction between a user and an AI assistant,
    and it contains timestamp, delay, and raw data that user sends in each turn.
    """

    model: str | None = Field(default=None, description="Model name used for the turn.")
    role: str | None = Field(default=None, description="Role of the turn.")
    timestamp: int | float | None = Field(
        default=None,
        description="The absolute timestamp of the turn in milliseconds.",
    )
    delay: int | float | None = Field(
        default=None,
        description="The delay of the turn in the conversation (in milliseconds).",
    )
    api_time_ms: int | float | None = Field(
        default=None,
        ge=0,
        description=(
            "Recorded server processing duration of this turn in milliseconds "
            "(capture per-request api_time). Pairs with timestamp to give the "
            "recorded interval used by happens-before completion gating. A "
            "duration (not warped). None for loaders without per-request timing."
        ),
    )
    source_trace_id: str | None = Field(
        default=None,
        description=(
            "Original trace/conversation id that produced this reconstructed turn. "
            "Set by trace loaders when replay conversations are split or reshaped."
        ),
    )
    source_outer_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index of the original top-level source request within "
            "source_trace_id. Set by Weka trace loaders for turns that map to a "
            "raw top-level request."
        ),
    )
    source_inner_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index within the nested source request list identified "
            "by source_outer_idx. Set by Weka trace loaders for subagent child "
            "requests."
        ),
    )
    source_kind: str | None = Field(
        default=None,
        description=(
            "Loader-specific label for the turn's origin: Weka trace loaders "
            "set the reconstruction kind (weka_main, weka_flat), the "
            "SPEED-Bench loader sets the row's benchmark category (coding, "
            "math, low_entropy)."
        ),
    )
    replay_predecessors: list["ReplayTurnReference"] = Field(
        default_factory=list,
        exclude=True,
        description=(
            "Explicit cross-stream completion frontier inferred from recorded "
            "request intervals by trace-aware loaders."
        ),
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of tokens to generate for this turn.",
    )
    raw_messages: list[dict[str, Any]] | None = Field(
        default=None,
        description="Pre-formatted OpenAI-compatible messages array. "
        "When set, bypasses normal turn-based message construction in endpoints. "
        "Typed list[dict[str, Any]] rather than a narrower TypedDict because callers "
        "such as MooncakeTrace pass the full OpenAI message spec, which includes "
        "tool-call messages, assistant messages with tool_calls, and multi-modal "
        "content arrays — shapes that do not fit a single narrow TypedDict.",
    )
    raw_tools: list[dict[str, Any]] | None = Field(
        default=None,
        description="Pre-formatted OpenAI-compatible tool definitions. "
        "When set alongside raw_messages, injected into the API payload.",
    )
    raw_system: list[dict[str, Any]] | None = Field(
        default=None,
        description="Pre-formatted vendor-shaped ``system`` field (list of "
        "content blocks). Latest-non-None turn wins. Currently only "
        "MessagesEndpoint reads this; lets callers attach per-block "
        "``cache_control`` without going through extra_body.",
    )
    texts: list[Text] = Field(
        default=[], description="Collection of text data in each turn."
    )
    images: list[Image] = Field(
        default=[], description="Collection of image data in each turn."
    )
    audios: list[Audio] = Field(
        default=[], description="Collection of audio data in each turn."
    )
    videos: list[Video] = Field(
        default=[], description="Collection of video data in each turn."
    )
    raw_payload: dict[str, Any] | None = Field(
        default=None,
        description="Complete pre-built API request payload for verbatim replay. "
        "When set, bypasses all endpoint payload construction (format_payload) "
        "and sends this dict directly to the transport. Populated by the "
        "raw_payload, inputs_json, and mooncake_trace (payload mode) loaders. "
        "Mutually exclusive with normal turn-content fields in spirit, but no "
        "validator enforces that — loaders construct one or the other.",
    )
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description="Non-native per-turn request-body fields (temperature, "
        "top_p, seed, stop, vendor tunables like ignore_eos/min_tokens). "
        "Merged into the top level of the chat-completions payload at "
        "dispatch time, after endpoint-level extra values, matching the "
        "OpenAI SDK's extra_body convention.",
    )
    extra_headers: dict[str, str] | None = Field(
        default=None,
        description="Per-turn HTTP headers merged into the request at dispatch time.",
    )
    prerequisites: list[TurnPrerequisite] = Field(
        default_factory=list,
        description="Conditions gating dispatch of this turn (DAG authoring). "
        "Attached to the gated turn; resolved against branch_ids declared on "
        "prior turns. Empty on non-DAG datasets.",
    )
    branch_ids: list[str] = Field(
        default_factory=list,
        description="Branch IDs declared on this turn (DAG authoring). Each "
        "entry resolves to a ``ConversationBranchInfo`` on the parent. "
        "Empty on non-DAG datasets.",
    )
    audio_duration_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Duration of the audio content in seconds. Used by ASR-specific "
        "metrics like RTFx. Set by ASR dataset loaders.",
    )
    reset_context: bool = Field(
        default=False,
        description=(
            "When True, the endpoint formatter discards messages accumulated "
            "from prior turns in this conversation before applying this turn's "
            "raw_messages. Used by delta-encoded multi-turn conversations to "
            "express a non-monotonic context change (e.g. weka's mid-segment "
            "LCP cut, or any source that needs to rewrite an earlier prefix). "
            "Has no effect when raw_messages is None or when the surrounding "
            "Conversation.context_mode is a MESSAGE_ARRAY mode (each turn "
            "already carries a self-contained array)."
        ),
    )
    theoretical_prefix_cache_hit_blocks: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Number of leading hash-id blocks that would hit an infinite "
            "per-session prefix cache for this turn. Set by trace loaders that "
            "already walk hash_ids during reconstruction."
        ),
    )
    theoretical_prefix_cache_total_blocks: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Number of hash-id blocks considered for theoretical prefix-cache "
            "hit accounting for this turn."
        ),
    )
    input_kind: TurnInputKind | None = Field(
        default=None,
        description=(
            "Classification of what produced this turn's new input: genuine "
            "user/agent text input vs tool-result continuation. Set by trace "
            "loaders whose source records the signal (weka input_types/stop); "
            "None otherwise."
        ),
    )
    no_request: bool = Field(
        default=False,
        description="True if this is a synthesized virtual orchestrator turn that "
        "issues no HTTP request. Propagated into ``TurnMetadata.no_request`` and the "
        "issued Credit so the worker returns it immediately. Stays False for normal "
        "turns.",
    )

    def metadata(self) -> TurnMetadata:
        """Get the metadata of the turn."""
        return TurnMetadata(
            timestamp_ms=self.timestamp,
            delay_ms=self.delay,
            api_time_ms=self.api_time_ms,
            max_tokens=self.max_tokens,
            source_trace_id=self.source_trace_id,
            source_outer_idx=self.source_outer_idx,
            source_inner_idx=self.source_inner_idx,
            source_kind=self.source_kind,
            replay_predecessors=list(self.replay_predecessors),
            branch_ids=list(self.branch_ids),
            prerequisites=list(self.prerequisites),
            raw_messages_count=None
            if self.raw_messages is None
            else len(self.raw_messages),
            theoretical_prefix_cache_hit_blocks=self.theoretical_prefix_cache_hit_blocks,
            theoretical_prefix_cache_total_blocks=(
                self.theoretical_prefix_cache_total_blocks
            ),
            input_kind=self.input_kind,
            no_request=self.no_request,
        )


class ThinkTimeSpec(AIPerfBaseModel):
    """Lognormal distribution for an orchestrator spine's per-round think-time.

    The distribution MEDIAN is the per-round ``delay_ms`` stamped on each spine
    turn; this carries the lognormal shape (``sigma``) and an optional clamp.
    The value is sampled independently per (conversation instance, round) at
    join release, so runs are reproducible under ``--random-seed`` and no value
    is shared across instances or rounds. A mean-pinned lognormal/weibull
    sampler (e.g. PR #1188's ``common/distributions.py``) can replace the draw
    in place without changing this carrier.
    """

    sigma: float = Field(
        gt=0.0,
        le=10.0,
        description="Lognormal shape parameter (standard deviation in log space); "
        "larger = more right-skew. The median is the turn's stamped think-time. "
        "Bounded finite (<=10) so an absurd shape cannot overflow math.exp.",
    )
    min_ms: float | None = Field(
        default=None, ge=0.0, description="Optional lower clamp on the draw (ms)."
    )
    max_ms: float | None = Field(
        default=None, ge=0.0, description="Optional upper clamp on the draw (ms)."
    )

    @model_validator(mode="after")
    def _validate_clamp_order(self) -> "ThinkTimeSpec":
        if (
            self.min_ms is not None
            and self.max_ms is not None
            and self.min_ms > self.max_ms
        ):
            raise ValueError(
                f"think-time min_ms ({self.min_ms}) must be <= max_ms ({self.max_ms})"
            )
        return self


class ConversationMetadata(AIPerfBaseModel):
    """Metadata of a conversation."""

    conversation_id: str = Field(
        ...,
        description="The ID of the conversation.",
    )
    turns: list[TurnMetadata] = Field(
        default_factory=list,
        description="The metadata of the turns in the conversation.",
    )
    system_message: str | None = Field(
        default=None,
        description=(
            "Optional shared system message prepended to the first request. "
            "Timing strategies use this to decide whether an otherwise empty "
            "per-turn raw-message delta can still start a valid request."
        ),
    )
    user_context_message: str | None = Field(
        default=None,
        description=(
            "Optional per-conversation user context prepended to the first request. "
            "Timing strategies use this to decide whether an otherwise empty "
            "per-turn raw-message delta can still start a valid request."
        ),
    )
    branches: list[ConversationBranchInfo] = Field(
        default_factory=list,
        description="Branch descriptors (DAG projection); empty on non-DAG datasets.",
    )
    is_root: bool = Field(
        default=True,
        description="True for sampleable roots; False for fork/spawn children.",
    )
    is_orchestrator: bool = Field(
        default=False,
        description="True for a request-less orchestrator conversation that fires "
        "its conversation-level SPAWN children on every sampled iteration via a "
        "synthesized no-op (no_request) turn.",
    )
    think_time: ThinkTimeSpec | None = Field(
        default=None,
        description="Optional lognormal distribution for an orchestrator spine's "
        "per-round think-time (median = each spine turn's delay_ms). Sampled per "
        "(instance, round) at join release. None => the fixed delay_ms is used.",
    )
    agent_depth: int = Field(
        default=0,
        description="DAG nesting level (0 = root). Mirrors Conversation.agent_depth.",
    )
    subagent_type: SubagentType | None = Field(
        default=None,
        description="Optional sub-agent classification (EXPLORE/GENERAL/PLAN) for metrics/routing.",
    )
    parent_conversation_id: str | None = Field(
        default=None,
        description="DAG child's parent conversation_id; None for roots.",
    )
    replay_scope_id: str | None = Field(
        default=None,
        description=(
            "Logical agent/subagent scope whose request intervals participate in "
            "one replay dependency graph. Independent scopes are never joined."
        ),
    )
    context_mode: ConversationContextMode | None = Field(
        default=None,
        description="Optional per-conversation context-mode override. Falls back "
        "to DatasetMetadata.default_context_mode when unset.",
    )
    accuracy_ground_truth: str | None = Field(
        default=None,
        description="Ground-truth answer for this conversation (accuracy mode only). "
        "Set by AccuracyDatasetLoader; None for all other dataset types.",
    )
    accuracy_task: str | None = Field(
        default=None,
        description="Benchmark sub-task name for this conversation (accuracy mode only). "
        "Set by AccuracyDatasetLoader; None for all other dataset types.",
    )


class DatasetMetadata(AIPerfBaseModel):
    """Metadata of a dataset's structure.

    Contains dataset structure information (conversations, timing) used by
    timing strategies to schedule requests. Does NOT contain data access
    metadata - that's in DatasetClientMetadata (sent separately in
    DatasetConfiguredNotification).
    """

    conversations: list[ConversationMetadata] = Field(
        default_factory=list,
        description="The conversation metadata of the dataset.",
    )
    sampling_strategy: DatasetSamplingStrategy = Field(
        ...,
        description="The sampling strategy to use when choosing conversations from the dataset.",
    )
    has_timing_data: bool = Field(
        default=False,
        description="Whether the dataset has timing data (timestamps/delays in turns).",
    )
    default_context_mode: ConversationContextMode | None = Field(
        default=None,
        description="Dataset-level default for how prior turns are accumulated. "
        "Set by the loader based on dataset format semantics. "
        "Individual conversations can override this via their own context_mode field.",
    )

    @field_validator("default_context_mode")
    @classmethod
    def _reject_unimplemented_context_mode(
        cls,
        v: ConversationContextMode | None,
    ) -> ConversationContextMode | None:
        if v == ConversationContextMode.MESSAGE_ARRAY_WITHOUT_RESPONSES:
            raise ValueError(
                f"{ConversationContextMode.MESSAGE_ARRAY_WITHOUT_RESPONSES} is not yet supported"
            )
        return v

    @cached_property
    def total_turn_count(self) -> int:
        """Get the total number of turns in the dataset."""
        return sum(len(conversation.turns) for conversation in self.conversations)

    @cached_property
    def total_request_count(self) -> int:
        """Count wire requests for one pass, expanding shared child instances."""
        conversations = {c.conversation_id: c for c in self.conversations}
        children: dict[str, list[str]] = {}
        for cid, conversation in conversations.items():
            branches = {branch.branch_id: branch for branch in conversation.branches}
            children[cid] = []
            dispatched_pre: set[str] = set()
            # Runtime dispatch follows declarations, not descriptor inventory.
            # POST descriptors can fire on multiple turns; PRE fires only once.
            for turn in conversation.turns:
                for bid in turn.branch_ids:
                    branch = branches.get(bid)
                    if branch is None:
                        continue
                    if branch.dispatch_timing == "pre":
                        if bid in dispatched_pre:
                            continue
                        dispatched_pre.add(bid)
                    children[cid].extend(branch.child_conversation_ids)
        requests: dict[str, int] = {}
        # Dependencies precede their parents; memoize template totals while
        # retaining every edge, including repeated/shared SPAWN invocations.
        for cid in TopologicalSorter(children).static_order():
            requests[cid] = sum(
                not turn.no_request for turn in conversations[cid].turns
            ) + sum(requests[child] for child in children[cid])
        return sum(requests[cid] for cid in self.sampleable_conversation_ids)

    @cached_property
    def average_turn_count(self) -> float:
        """Get the average number of turns across all conversations in the dataset."""
        if len(self.conversations) == 0:
            return 0
        return self.total_turn_count / len(self.conversations)

    @cached_property
    def sampleable_conversation_ids(self) -> list[str]:
        """Conversations the dataset sampler draws sessions from.

        Only roots are sampled: DAG fork/spawn children belong to their root's
        session and are dispatched by the BranchOrchestrator. Filters on
        ``is_root`` rather than ``agent_depth == 0`` so SPAWN-mode children
        (which keep ``agent_depth == 0`` for fresh-context semantics but carry
        ``is_root=False``) are also excluded. Falls back to every conversation
        when none is marked root.
        """
        roots = [c.conversation_id for c in self.conversations if c.is_root]
        return roots or [c.conversation_id for c in self.conversations]


class Conversation(AIPerfBaseModel):
    """A dataset representation of a full conversation.

    A conversation is a sequence of turns between a user and an endpoint,
    and it contains the session ID and all the turns that consists the conversation.
    """

    session_id: str = Field(
        default="", description="Unique identifier for the conversation."
    )
    context_mode: ConversationContextMode | None = Field(
        default=None,
        description="How prior turns are accumulated for this conversation. "
        "When None, inherits the dataset-level default.",
    )

    @field_validator("context_mode")
    @classmethod
    def _reject_unimplemented_context_mode(
        cls,
        v: ConversationContextMode | None,
    ) -> ConversationContextMode | None:
        if v == ConversationContextMode.MESSAGE_ARRAY_WITHOUT_RESPONSES:
            raise ValueError(
                f"{ConversationContextMode.MESSAGE_ARRAY_WITHOUT_RESPONSES} is not yet supported"
            )
        return v

    turns: list[Turn] = Field(
        default=[], description="List of turns in the conversation."
    )
    system_message: str | None = Field(
        default=None,
        description="Optional shared system message prepended to the first turn. "
        "Identical across all conversations when using --shared-system-prompt-length.",
    )
    user_context_message: str | None = Field(
        default=None,
        description="Optional per-conversation user context prepended to the first turn. "
        "Unique for each conversation when using --user-context-prompt-length.",
    )
    accuracy_ground_truth: str | None = Field(
        default=None,
        description="Ground-truth answer for this conversation (accuracy mode only). "
        "Propagated to ConversationMetadata so processors receive it via "
        "DatasetConfiguredNotification without re-loading the benchmark.",
    )
    accuracy_task: str | None = Field(
        default=None,
        description="Benchmark sub-task name for this conversation (accuracy mode only). "
        "Propagated to ConversationMetadata so processors receive it via "
        "DatasetConfiguredNotification without re-loading the benchmark.",
    )
    agent_depth: int = Field(
        default=0,
        description="Static DAG nesting level — 0 for sampleable roots, "
        "``parent_depth + 1`` for fork-spawned descendants. Stamped by the "
        "dag_jsonl loader's topology walk; non-DAG conversations stay at 0. "
        "The sampler treats ``agent_depth == 0`` as the root predicate.",
    )
    branches: list[ConversationBranchInfo] = Field(
        default_factory=list,
        description="Branch descriptors (DAG authoring). Empty on non-DAG datasets.",
    )
    is_root: bool = Field(
        default=True,
        description="True for sampleable roots; False for fork/spawn children.",
    )
    subagent_type: SubagentType | None = Field(
        default=None,
        description="Optional sub-agent classification (EXPLORE/GENERAL/PLAN) for metrics/routing.",
    )
    is_orchestrator: bool = Field(
        default=False,
        description="True for a request-less orchestrator conversation that fires "
        "its conversation-level SPAWN children on every sampled iteration via a "
        "synthesized no-op (no_request) turn.",
    )
    think_time: ThinkTimeSpec | None = Field(
        default=None,
        description="Optional lognormal distribution for an orchestrator spine's "
        "per-round think-time (median = each spine turn's delay_ms). Sampled per "
        "(instance, round) at join release. None => the fixed delay_ms is used.",
    )
    parent_conversation_id: str | None = Field(
        default=None,
        description="DAG child's parent conversation_id; None for roots.",
    )
    replay_scope_id: str | None = Field(
        default=None,
        exclude=True,
        description=(
            "Logical agent/subagent scope used to infer cross-stream replay barriers."
        ),
    )

    def metadata(self) -> ConversationMetadata:
        """Project this Conversation into its DatasetMetadata form.

        Used by loaders to invoke ``validate_for_orchestrator_v1`` without
        round-tripping through DatasetManager. Each turn's metadata is built
        via ``Turn.metadata()`` so the additive per-turn fields
        (raw_messages_count, theoretical_prefix_cache_*, input_kind) flow
        through; ``has_forks`` is computed here from the branch topology.
        """
        modes = {b.branch_id: b.mode for b in self.branches}
        turn_metas: list[TurnMetadata] = []
        for t in self.turns:
            has_forks = any(
                modes.get(bid) == ConversationBranchMode.FORK for bid in t.branch_ids
            )
            turn_metas.append(t.metadata().model_copy(update={"has_forks": has_forks}))
        return ConversationMetadata(
            conversation_id=self.session_id,
            turns=turn_metas,
            system_message=self.system_message,
            user_context_message=self.user_context_message,
            branches=list(self.branches),
            is_root=self.is_root,
            is_orchestrator=self.is_orchestrator,
            think_time=self.think_time,
            agent_depth=self.agent_depth,
            subagent_type=self.subagent_type,
            parent_conversation_id=self.parent_conversation_id,
            replay_scope_id=self.replay_scope_id,
            context_mode=self.context_mode,
            accuracy_ground_truth=self.accuracy_ground_truth,
            accuracy_task=self.accuracy_task,
        )

    def to_metadata(self) -> ConversationMetadata:
        """Alias for :meth:`metadata` (agentx engine callers use ``to_metadata``)."""
        return self.metadata()


class SessionPayloads(AIPerfBaseModel):
    """A single session, with its session ID and a list of formatted payloads (one per turn)."""

    session_id: str | None = Field(
        default=None, description="Session ID of the conversation."
    )
    payloads: list[dict[str, Any]] = Field(
        default=[],
        description="List of formatted payloads in the session (one per turn). These have been formatted for the model and endpoint.",
    )


class InputsFile(AIPerfBaseModel):
    """A list of all dataset sessions. Each session contains a list of formatted payloads (one per turn).
    This is similar to the format used by GenAI-Perf for the inputs.json file.
    """

    data: list[SessionPayloads] = Field(
        default=[], description="List of all dataset sessions."
    )


class _FixedScheduleTurnProtocol(Protocol):
    """Structural shape for turn metadata duck-typed in tests."""

    @property
    def timestamp_ms(self) -> int | float | None: ...


class _FixedScheduleConversationProtocol(Protocol):
    """Structural shape for conversation metadata duck-typed in tests."""

    @property
    def conversation_id(self) -> str: ...

    @property
    def turns(self) -> Sequence[_FixedScheduleTurnProtocol]: ...


def _turn_has_fixed_schedule_timing(turn: Turn | _FixedScheduleTurnProtocol) -> bool:
    if isinstance(turn, Turn):
        return turn.timestamp is not None or turn.delay is not None
    return turn.timestamp_ms is not None or getattr(turn, "delay_ms", None) is not None


def validate_fixed_schedule_conversation_timing(
    conv: Conversation | ConversationMetadata | _FixedScheduleConversationProtocol,
) -> int | float | None:
    """Validate that a root conversation has timing on every non-virtual turn.

    Returns turn 0's timestamp (in ms) for valid root conversations, or ``None``
    for empty conversations and DAG children (``is_root=False``) which are
    dispatched by ``BranchOrchestrator`` rather than the fixed schedule.

    Raises:
        ValueError: If turn 0 lacks a timestamp or any later non-virtual turn
            lacks both timestamp and delay.

    Example:
        ```python
        for conv in dataset_metadata.conversations:
            first_ts = validate_fixed_schedule_conversation_timing(conv)
            if first_ts is None:
                continue  # empty conversation or DAG child (is_root=False)
            schedule.append(ScheduleEntry(timestamp_ms=first_ts, ...))
        ```
    """
    if not conv.turns or not getattr(conv, "is_root", True):
        return None

    if isinstance(conv, Conversation):
        conv_id = conv.session_id
        first_ts = conv.turns[0].timestamp
        later_turns: Sequence[Turn | _FixedScheduleTurnProtocol] = conv.turns[1:]
    else:
        conv_id = conv.conversation_id
        first_ts = conv.turns[0].timestamp_ms
        later_turns = conv.turns[1:]

    if first_ts is None:
        raise ValueError(
            f"First turn of conversation '{conv_id}' is missing "
            f"timestamp_ms (required for fixed_schedule mode). Add a "
            f"'timestamp' to the first turn of every root conversation, "
            f"or disable fixed-schedule mode (remove --fixed-schedule or "
            f"pass --no-fixed-schedule)."
        )

    for turn_index, turn in enumerate(later_turns, start=1):
        if getattr(turn, "no_request", False):
            continue
        if not _turn_has_fixed_schedule_timing(turn):
            raise ValueError(
                f"Conversation '{conv_id}' turn {turn_index} has neither "
                f"timestamp nor delay (required for fixed_schedule mode). "
                f"Add a 'timestamp' or 'delay' to every turn, or disable "
                f"fixed-schedule mode (remove --fixed-schedule or pass "
                f"--no-fixed-schedule)."
            )

    return first_ts
