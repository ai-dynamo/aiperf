// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent specification vocabulary: what one agent session is configured to do.
//!
//! [`AgentSpec`] is `Arc`-shared: the suite scheduler resolves it once and
//! hands it read-only to every worker thread. Only the resolved
//! [`AgentDefinitionDigest`] is
//! serialized (into the trajectory's `started` record); the spec types
//! themselves are in-memory plan-time values and deliberately carry no serde
//! surface until a consumer (the Config v2 `agent:` block) needs one.

use bytes::Bytes;

use crate::model::agent::limits::AgentLimits;
use crate::model::agent::trajectory::AgentDefinitionDigest;

/// The closed set of agent programs. `ToolLoop` is the only program.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentProgram {
    /// A loop of model calls separated by tool execution.
    ToolLoop(ToolLoopSpec),
}

/// One tool-loop configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolLoopSpec {
    /// The preset the loop runs (registry-owned; resolved at plan time).
    pub preset: AgentPresetId,
    /// How a completed assistant reply ends this program's execution turn.
    pub completion: CompletionPolicy,
    /// The resolved prompt the preset registry produced.
    pub prompt: PromptRef,
    /// The one tool-catalog owner: it feeds the [`AgentDefinitionDigest`] and
    /// the request `tools` field. The dispatcher trait has no catalog method;
    /// at session open the runner checks the dispatcher supports every tool
    /// named here.
    pub tools: ToolCatalog,
    /// How tool output is rendered into an observation message.
    pub observation: ObservationSpec,
    /// Delegation policy; `None` disables the built-in `delegate` tool.
    pub delegation: Option<DelegationSpec>,
}

/// Program-owned completion policy, independent of tool-catalog membership.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompletionPolicy {
    /// Preserve native benchmark semantics: the reserved submit tool completes
    /// the program; a prose-only model reply is a format error.
    #[default]
    SubmitTool,
    /// A nonempty, ordinarily finished assistant reply without tool calls ends
    /// the turn. The name submit has no built-in meaning in this policy.
    AssistantText,
}

/// The closed preset vocabulary.
///
/// The serde spelling is the Config v2 `agent.preset` vocabulary
/// (`echo` | `aiperf-shell-v1` | `aiperf-shell-editor-v1`), the one consumer the module
/// header anticipates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentPresetId {
    /// An embedding host supplies the complete prompt, catalog and definition
    /// digest. This is not a Config v2 preset and cannot be serialized as one.
    #[serde(skip)]
    HostDefined,
    /// The scripted echo preset (no environment).
    Echo,
    /// The AIPerf shell agent preset (v1).
    AiperfShellV1,
    /// The AIPerf shell agent + editor preset (v1).
    AiperfShellEditorV1,
}

/// A resolved prompt: the template text a preset registry entry carries.
///
/// The `<pr_description>` placeholder substitution is the renderer's job, not
/// this type's. The resolved text feeds the [`AgentDefinitionDigest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRef {
    /// The system-prompt template text.
    pub system: String,
    /// The task-prompt template text.
    pub task: String,
}

/// Batching semantics of one tool in a turn (the agent tool-batch barrier
/// rule).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolConcurrency {
    /// Consecutive shared calls in one turn may run concurrently.
    Shared,
    /// An exclusive call is a barrier: it runs alone in its batch. Unknown
    /// tools are treated as exclusive.
    Exclusive,
}

/// The validated ceiling on
/// [`AgentLimits::max_parallel_tool_calls`](crate::model::agent::limits::AgentLimits::max_parallel_tool_calls).
///
/// The session's actual policy is that limit, which defaults to one — the
/// serial, reference-comparable configuration. This constant only bounds what a
/// caller may author: the runtime retains one record per concurrent command, so
/// an unbounded value would let a single turn pin an unbounded amount of
/// retained command output.
pub const MAX_PARALLEL_TOOL_CALLS: usize = 4;

/// The default observation window for one shell command, in nanoseconds.
///
/// Harbor's command parser gives a command that authors no `duration` this
/// value (pinned Harbor `bf991e49`, `terminus_xml_plain_parser.py:337`,
/// `terminus_json_plain_parser.py:281`), and the runner clamps an authored
/// value to 60 s (`terminus_2.py:1310`). The preset's `bash` schema therefore
/// documents one second as the default, and the dispatchers resolve an absent
/// `duration` to this constant rather than to the session's
/// `command_timeout_ns`.
pub const SHELL_COMMAND_DEFAULT_DURATION_NS: u64 = 1_000_000_000;

/// One provider-visible tool definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// The provider-visible tool name (also the dispatcher lookup key).
    pub name: String,
    /// Optional human/provider-facing description.
    pub description: Option<String>,
    /// The JSON Schema for the tool's arguments, kept verbatim as text and
    /// spliced into the request `tools` field without re-parsing.
    pub parameters: Bytes,
    /// Batching semantics for this tool.
    pub concurrency: ToolConcurrency,
}

/// The ordered tool catalog for one agent program.
///
/// This is the single owner of the tool list; there is no `catalog()` method
/// on the dispatcher trait.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCatalog {
    entries: Vec<ToolSpec>,
}

/// Two catalog entries carried the same tool name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateToolName(pub String);

impl std::fmt::Display for DuplicateToolName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "duplicate tool name in catalog: {}", self.0)
    }
}

impl std::error::Error for DuplicateToolName {}

impl ToolCatalog {
    /// Build a catalog, rejecting duplicate tool names (fail closed: an
    /// ambiguous catalog would make dispatcher selection order-dependent).
    pub fn new(entries: Vec<ToolSpec>) -> Result<Self, DuplicateToolName> {
        for (index, entry) in entries.iter().enumerate() {
            if entries[..index].iter().any(|e| e.name == entry.name) {
                return Err(DuplicateToolName(entry.name.clone()));
            }
        }
        Ok(Self { entries })
    }

    /// The catalog entry for `name`, if present.
    pub fn get(&self, name: &str) -> Option<&ToolSpec> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The batching semantics for `name`; unknown tools are
    /// [`ToolConcurrency::Exclusive`].
    pub fn concurrency_of(&self, name: &str) -> ToolConcurrency {
        self.get(name)
            .map(|e| e.concurrency)
            .unwrap_or(ToolConcurrency::Exclusive)
    }

    /// The ordered entries.
    pub fn entries(&self) -> &[ToolSpec] {
        &self.entries
    }

    /// Whether the catalog is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// How a tool outcome is rendered into the observation message appended to
/// history (the renderer consumes these knobs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservationSpec {
    /// Output at or under this many bytes is rendered whole.
    pub max_bytes: u64,
    /// Above `max_bytes`, the first `head_bytes` are kept.
    pub head_bytes: u64,
    /// Above `max_bytes`, the last `tail_bytes` are kept.
    pub tail_bytes: u64,
    /// The observation message layout.
    pub format: ObservationFormat,
}

/// The layout of one rendered tool observation. Part of the preset's
/// definition (it changes what the model reads), so it feeds the
/// [`AgentDefinitionDigest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationFormat {
    /// The output text, prefixed with the termination only when it is not a
    /// zero exit; truncation keeps a labelled head and tail.
    Plain,
    /// The SWE layout: `<returncode>`, `<exception>` on a timeout or
    /// a non-exit termination, and `<output>` when within `max_bytes`;
    /// otherwise a warning, `<output_head>`, `<elided_bytes>` and
    /// `<output_tail>`. Truncation respects UTF-8 boundaries.
    Tagged,
}

/// Delegation policy.
///
/// Presence enables the built-in `delegate` tool, which the catalog must then
/// name (it is how the model sees the tool); absence disables it, and a
/// catalog naming `delegate` is refused at session open (a dispatcher never
/// shadows a built-in). The session's own child bounds (live, total, depth)
/// are [`AgentLimits::children`].
///
/// A child runs this session's program with the `delegate` call's
/// `instruction` as its task. The model supplies only that instruction; the
/// limits a child requests are authored policy, never model output. The
/// runner grants each child the minimum of [`Self::child_limits`] and the
/// parent's remaining limits (cumulative budgets net of the live siblings'
/// grants), so delegation can never raise a budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationSpec {
    /// The limits each delegated child requests.
    pub child_limits: AgentLimits,
}

/// Sampling configuration for model calls; absent values use provider defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingSpec {
    /// Sampling temperature; absent omits the request field.
    pub temperature: Option<f64>,
    /// Maximum output tokens per model call; absent omits the request cap.
    pub max_output_tokens: Option<u32>,
}

/// Trajectory recording mode.
///
/// The serde spelling is the Config v2 `agent.trajectory` vocabulary
/// (`off` | `summary` | `full`); `off` is the authoring default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryMode {
    /// No trajectory is recorded.
    #[default]
    Off,
    /// Records without payloads.
    Summary,
    /// Full records including payloads.
    Full,
}

/// Finite physical-request retry policy for each logical model call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelRetryPolicy {
    /// Maximum physical tries, including the first; one preserves fail-fast behavior.
    pub max_attempts: std::num::NonZeroU32,
    /// Stable run/task seed for retry jitter; request UUIDs remain independent.
    pub seed: u64,
}

impl Default for ModelRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: std::num::NonZeroU32::MIN,
            seed: 0,
        }
    }
}

/// What one agent session is configured to do.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentSpec {
    /// The closed program.
    pub program: AgentProgram,
    /// The session limits; `model_calls` is required and becomes the session's
    /// planned turn count.
    pub limits: AgentLimits,
    /// Sampling; absent values use provider defaults.
    pub sampling: SamplingSpec,
    /// Physical request retries; disabled unless explicitly enabled by the caller.
    pub model_retry: ModelRetryPolicy,
    /// Trajectory recording mode.
    pub trajectory: TrajectoryMode,
    /// Digest of the resolved prompt, tools, observation and preset config
    /// (limits and sampling are separate comparability-key inputs).
    pub definition_digest: AgentDefinitionDigest,
}
