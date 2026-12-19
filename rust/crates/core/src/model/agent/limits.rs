// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent limits, limit kinds, and the folded time/counter vocabulary.
//!
//! These types are the vocabulary only: limit *enforcement* and ledger
//! accounting live with the runner. Every struct denies unknown fields so a
//! trajectory imported as hostile input cannot smuggle ignored data.

use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

use serde::{Deserialize, Serialize};

/// serde helper: a false flag serializes absent (never `false`, never null),
/// so artifacts written before the flag existed stay canonical.
fn is_false(value: &bool) -> bool {
    !*value
}

/// serde helper: the serial default (one) serializes absent, so a trajectory
/// written before the concurrency policy existed decodes as the
/// Harbor-comparable serial configuration.
fn is_one(value: &NonZeroU8) -> bool {
    value.get() == 1
}

/// serde helper: the absent default for [`AgentLimits::max_parallel_tool_calls`].
fn one() -> NonZeroU8 {
    NonZeroU8::MIN
}

/// A resolved concurrency limit: at least one, never above
/// [`crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS`].
///
/// [`AgentLimits::max_parallel_tool_calls`] carries the authored value as a
/// `NonZeroU8` and the resolver refuses one above the ceiling, so a value
/// reaching dispatch is always in range. Carrying that as this type keeps the
/// invariant attached instead of re-deriving it from a bare `usize` at each
/// admission check, where a future caller could pass zero or an unbounded
/// count and only find out at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParallelToolCallLimit(NonZeroU8);

impl ParallelToolCallLimit {
    /// One: the reference harness's strictly-sequential command semantics, and
    /// the value that serializes absent.
    pub const SERIAL: Self = Self(NonZeroU8::MIN);

    /// The validated ceiling.
    pub const MAX: Self =
        match NonZeroU8::new(crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS as u8) {
            Some(value) => Self(value),
            None => panic!("MAX_PARALLEL_TOOL_CALLS is nonzero"),
        };

    /// Validate an authored value against the ceiling.
    ///
    /// `None` for a value above [`crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS`]; the
    /// resolver already refuses those, so this is the type's own guard.
    pub fn new(value: NonZeroU8) -> Option<Self> {
        (usize::from(value.get()) <= crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS)
            .then_some(Self(value))
    }

    /// The limit as a count.
    pub fn get(self) -> usize {
        usize::from(self.0.get())
    }
}

impl Default for ParallelToolCallLimit {
    fn default() -> Self {
        Self::SERIAL
    }
}

impl AgentLimits {
    /// The resolved concurrency limit.
    ///
    /// The resolver refuses an authored value above
    /// [`crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS`], so this is infallible for a
    /// resolved spec. It panics rather than substituting a default because
    /// batching and dispatch both read this: a silent fallback here would let
    /// batching form a batch from the unvalidated value while dispatch admitted
    /// only the fallback, and the batch would then be refused for capacity the
    /// harness itself created.
    #[expect(
        clippy::expect_used,
        reason = "invariant: the resolver refuses max_parallel_tool_calls above the ceiling, and a silent fallback would desynchronize batching from dispatch"
    )]
    pub fn parallel_tool_call_limit(&self) -> ParallelToolCallLimit {
        ParallelToolCallLimit::new(self.max_parallel_tool_calls)
            .expect("the resolver validated max_parallel_tool_calls against the ceiling")
    }
}

impl From<ParallelToolCallLimit> for usize {
    fn from(limit: ParallelToolCallLimit) -> Self {
        limit.get()
    }
}

/// Per-session agent limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentLimits {
    /// Maximum model calls; required, and becomes the session's planned
    /// `num_turns` on the request plane.
    pub model_calls: NonZeroU32,
    /// Maximum tool calls; absent means unbounded.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub tool_calls: Option<NonZeroU32>,
    /// Maximum tool calls in one turn; absent is unbounded within the
    /// separately charged response-allocation envelope.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub max_tool_calls_per_turn: Option<NonZeroU32>,
    /// How many `Shared` tool calls one turn may run concurrently.
    ///
    /// One — the default, and the value that serializes absent — reproduces
    /// the reference harness's strictly-sequential command semantics: a shared
    /// batch holds at most this many calls, and an executor refuses a new
    /// command once this many are live. Values above one are a deliberate
    /// capability the pinned reference harness does not have, so they are a
    /// distinct comparability input rather than a free tuning knob: this field
    /// serializes into the started record's limits and the suite
    /// score-comparability key, exactly as `enable_summarize` does.
    ///
    /// [`crate::model::agent::spec::MAX_PARALLEL_TOOL_CALLS`] is the validated ceiling.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub max_parallel_tool_calls: NonZeroU8,
    /// Per-tool-call timeout; a timeout is an observation, never a session
    /// terminal.
    pub command_timeout_ns: NonZeroU64,
    /// Token budgets.
    pub tokens: TokenLimits,
    /// Context-window size; when set, a call projected to overflow is
    /// recovered by summarization when `enable_summarize` holds, and stops as
    /// context overflow before issue otherwise.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub context_tokens: Option<NonZeroU32>,
    /// Harbor terminus_2 `enable_summarize` (oracle bfc6c005, default true): on
    /// a provider context-overflow
    /// rejection — or when the projected/proactive triggers below fire —
    /// compact the conversation history by summarization and continue the
    /// session instead of stopping `ContextOverflow`. The aiperf-shell
    /// presets carry `true`; Harbor never terminates a trial solely for
    /// context overflow while this holds. Absent in the canonical form when
    /// false so trajectories written before the field existed still decode
    /// (the same absent-not-null rule as the optional limits).
    #[serde(default, skip_serializing_if = "is_false")]
    pub enable_summarize: bool,
    /// Harbor terminus_2 `proactive_summarization_threshold` (oracle default
    /// 8000): with `context_tokens` set,
    /// compact proactively when the estimated free context drops below this
    /// many tokens. Absent disables only the proactive trigger; the reactive
    /// and projected triggers stay armed while `enable_summarize` holds.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub proactive_summarization_threshold: Option<NonZeroU32>,
    /// Wall-clock budget; configuration may name the task deadline, resolved
    /// at plan time.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub wall_time_ns: Option<NonZeroU64>,
    /// Working-time budget: wall minus queue, provision, backoff and sink
    /// stall.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub working_time_ns: Option<NonZeroU64>,
    /// Cumulative history-content byte cap; absent is unbounded. Response
    /// allocation safety is separate and never narrows conversation history.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub history_bytes: Option<NonZeroU32>,
    /// One response's raw capture cap (a memory guard, not a history measure).
    pub max_response_bytes: NonZeroU32,
    /// Consecutive format errors that stop the session; absent is unbounded.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub consecutive_format_errors: Option<NonZeroU8>,
    /// Delegation bounds.
    pub children: ChildLimits,
}

/// Token budgets. An absent field is unbounded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenLimits {
    /// Uncached input-token budget.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub uncached_input: Option<u64>,
    /// Cached input-token budget.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub cached_input: Option<u64>,
    /// Output-token budget.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub output: Option<u64>,
    /// Total-token budget.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::agent::serde_util::some_or_absent"
    )]
    pub total: Option<u64>,
}

/// Delegation bounds. A zero field admits no children along that axis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChildLimits {
    /// Maximum simultaneously live children.
    pub max_live: u32,
    /// Maximum total children over the session.
    pub max_total: u32,
    /// Maximum delegation depth.
    pub max_depth: u32,
}

/// Which limit stopped a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentLimitKind {
    /// `model_calls` was reached.
    ModelCalls,
    /// `tool_calls` was reached.
    ToolCalls,
    /// The uncached input-token budget was reached.
    UncachedInputTokens,
    /// The cached input-token budget was reached.
    CachedInputTokens,
    /// The output-token budget was reached.
    OutputTokens,
    /// The total-token budget was reached.
    TotalTokens,
    /// The history-content byte cap was reached (charged in history-content
    /// bytes, never SSE envelope bytes).
    HistoryBytes,
    /// The wall-time budget was reached.
    WallTime,
    /// The working-time budget was reached.
    WorkingTime,
}

crate::model::agent::serde_util::strict_unit_enum!(
    AgentLimitKind,
    "agent limit kind",
    "model_calls" => AgentLimitKind::ModelCalls,
    "tool_calls" => AgentLimitKind::ToolCalls,
    "uncached_input_tokens" => AgentLimitKind::UncachedInputTokens,
    "cached_input_tokens" => AgentLimitKind::CachedInputTokens,
    "output_tokens" => AgentLimitKind::OutputTokens,
    "total_tokens" => AgentLimitKind::TotalTokens,
    "history_bytes" => AgentLimitKind::HistoryBytes,
    "wall_time" => AgentLimitKind::WallTime,
    "working_time" => AgentLimitKind::WorkingTime,
);

/// The folded time ledger recorded at session stop.
///
/// Working time is derived, never stored: `wall − queue − provision − backoff
/// − sink`, so harness-side stalls never charge the model-attributable
/// working-time limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTimeLedger {
    /// Wall time from the session's `started` record to its `stopped` record.
    pub wall_time_ns: u64,
    /// Time queued for issuance.
    pub queue_ns: u64,
    /// Time spent provisioning the environment.
    pub provision_ns: u64,
    /// Time spent in retry backoff.
    pub backoff_ns: u64,
    /// Sink-stall time folded from retained bounded-producer wait records.
    /// Current unbounded native trajectory producers emit zero here; the field
    /// remains part of the accepted artifact contract and reader arithmetic.
    pub sink_ns: u64,
}

impl AgentTimeLedger {
    /// `wall − queue − provision − backoff − sink`, saturating: a hostile log
    /// can make the buckets exceed wall, and saturation keeps the derived
    /// value from wrapping.
    pub fn working_time_ns(&self) -> u64 {
        let charged = self
            .queue_ns
            .saturating_add(self.provision_ns)
            .saturating_add(self.backoff_ns)
            .saturating_add(self.sink_ns);
        self.wall_time_ns.saturating_sub(charged)
    }
}

/// The folded counters recorded at session stop.
///
/// A session's counters are its subtree's charges: each delegated child's
/// terminal counters fold into its parent's at `child_stopped`, so the
/// session's limits (including `model_calls`) bound the delegated work too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentCounters {
    /// Model calls issued (planned).
    pub model_calls: u32,
    /// Tool calls issued (planned).
    pub tool_calls: u32,
    /// Uncached input tokens charged by completed calls.
    pub uncached_input_tokens: u64,
    /// Cached input tokens charged by completed calls.
    pub cached_input_tokens: u64,
    /// Output tokens charged by completed calls.
    pub output_tokens: u64,
    /// Model-output format errors observed.
    pub format_errors: u32,
}

impl AgentCounters {
    /// Total tokens charged: input (cached and uncached) plus output.
    pub fn total_tokens(&self) -> u64 {
        self.uncached_input_tokens
            .saturating_add(self.cached_input_tokens)
            .saturating_add(self.output_tokens)
    }
}
