// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Graph data model: the runtime-relevant subset of a parsed graph workload.
//!
//! Inference nodes carry compiled program identities, not authored prompt
//! instructions. Their strict decoder refuses flat item lists; the input adapters
//! own authoring grammars and compile them before publishing this model.

use crate::model::exchange::endpoint::Handle;
use crate::model::graph::driver::{ReplayTraceMetadata, TraceDriverSpec, TraceEnvironmentSpec};
use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::program::{ProgramArena, ProgramId};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Reserved virtual entry node id (valid edge source only).
pub const START_NODE_ID: &str = "START";
/// Reserved virtual exit node id (valid edge target only).
pub const END_NODE_ID: &str = "END";

/// Node-metadata key carrying a planned client-abort deadline in milliseconds.
///
/// A `generated_agent` compaction attempt whose planned effect is
/// `no_mutation_aborted` is dispatched and then canceled client-side this many
/// milliseconds after dispatch. The lowering stamps it; the executor turns it
/// into the dispatch's post-send cancellation delay and treats the resulting
/// cancellation as an expected plan outcome rather than a node failure.
pub const PLANNED_ABORT_AFTER_MS_METADATA_KEY: &str = "planned_abort_after_ms";

/// Node-metadata key carrying one node's agent-record facts.
///
/// The `generated_agent` lowering stamps the serialized
/// `crate::model::metrics::ingest::AgentRecordFields` for a coding-agent node; the
/// runtime reads it back to account the node's request class, effect and
/// predecessor failure.
pub const AGENT_RECORD_METADATA_KEY: &str = "agent_record";

/// Node-metadata key listing the node ids one node planned to wait on.
///
/// The `generated_agent` lowering stamps it; the dispatcher derives the node's
/// `predecessor_failed` fact from it.
pub const AGENT_DEPENDENCIES_METADATA_KEY: &str = "agent_dependencies";

/// Node-metadata key carrying the segment handle of one node's exact input
/// token IDs.
///
/// A source that plans token-exact prompts (`generated_agent`) interns each
/// node's IDs as a `TokenIds` segment and stamps its handle here. The executor
/// resolves it into the turn's typed `raw_token_ids` and pre-serialized wire,
/// exactly as the dataset path does for a token-native endpoint, so the
/// endpoint splices the IDs into its body plan. The hosted binding also consumes
/// it directly. A source must supply [`TOKEN_IDS_PROVENANCE_METADATA_KEY`].
pub const TOKEN_IDS_HANDLE_METADATA_KEY: &str = "token_ids_handle";

/// Mandatory provenance of a token-native graph prompt: `authored` for exact
/// authored prompt IDs, or `length_only` for hash-expanded/synthesized geometry.
/// Materialization refuses a handle without this marker; representation alone
/// never establishes authored provenance.
pub const TOKEN_IDS_PROVENANCE_METADATA_KEY: &str = "token_ids_provenance";

/// The node-metadata keys a lowering must refuse to copy through.
///
/// [`LlmNode::metadata`] is a free-form map, and an authored graph writes to the
/// same map. A lowering that copies authored metadata through unchanged must
/// refuse these keys: an ordinary annotation that happens to use one of these
/// names would otherwise silently change execution — `planned_abort_after_ms`
/// turns a cancellation into a successful empty output, while `agent_record` and
/// `agent_dependencies` rewrite failure accounting. The names live here, beside
/// the field they are read from, so every reader and every guard names the same
/// string.
///
/// This is the set a *lowering* has to reject, not every key the executor reads:
/// the executor also reads keys other formats author legitimately (`turn_index`,
/// `lineage_*`, `input_tokens`, …), and refusing those would break those formats.
pub const RESERVED_EXECUTOR_METADATA_KEYS: &[&str] = &[
    PLANNED_ABORT_AFTER_MS_METADATA_KEY,
    AGENT_RECORD_METADATA_KEY,
    AGENT_DEPENDENCIES_METADATA_KEY,
    TOKEN_IDS_HANDLE_METADATA_KEY,
    TOKEN_IDS_PROVENANCE_METADATA_KEY,
];

/// The first reserved executor key present in `metadata`, in
/// [`RESERVED_EXECUTOR_METADATA_KEYS`] order.
///
/// Returns `None` when the map carries no reserved key. Trusted compilers may
/// stamp these keys themselves; only authored metadata copy-through is refused.
pub fn reserved_executor_metadata_key(
    metadata: &BTreeMap<String, serde_json::Value>,
) -> Option<&'static str> {
    RESERVED_EXECUTOR_METADATA_KEYS
        .iter()
        .copied()
        .find(|key| metadata.contains_key(*key))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ChannelType {
    #[serde(rename = "text")]
    #[default]
    Text,
    #[serde(rename = "messages")]
    Messages,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ReducerName {
    #[serde(rename = "overwrite")]
    #[default]
    Overwrite,
    #[serde(rename = "add_messages")]
    AddMessages,
}

impl std::fmt::Display for ReducerName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Overwrite => "overwrite",
            Self::AddMessages => "add_messages",
        })
    }
}

/// A state-channel declaration (`ChannelSpec`).
///
/// The derived `Default` matches the field defaults exactly: `ChannelType`
/// defaults to `Text`, `ReducerName` to `Overwrite`, and `unused_output` to
/// `false` (payload retained).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ChannelSpec {
    #[serde(rename = "type", default)]
    pub channel_type: ChannelType,
    #[serde(default)]
    pub reducer: ReducerName,
    /// Compiler-internal claim that no value consumer exists for this channel:
    /// no prompt splices it, no reducer accumulates it, nothing seeds it, and
    /// no staged-driver or result snapshot is observed. Executors keep full
    /// readiness/accounting (arrival counts, sequence numbers, single-writer
    /// and orphan rules) but retain no written payload. Only a compiler that
    /// proves the absence of every value consumer may set this; validation
    /// rejects contradictory graphs instead of silently dropping values.
    /// Wire-compatible: absent means `false`, and older readers ignore the
    /// field and keep retaining (the fail-safe direction).
    #[serde(default, skip_serializing_if = "is_false")]
    pub unused_output: bool,
}

fn is_false(value: &bool) -> bool {
    !value
}

/// Required arrival count on a channel input: `count: int` or `count: "all"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Count {
    N(i64),
    Word(String),
}

impl std::fmt::Display for Count {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::N(count) => write!(f, "{count}"),
            Self::Word(word) => write!(f, "{word:?}"),
        }
    }
}

/// Why an authored channel count cannot be used by the graph runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CountValidationError {
    /// Integer counts must not be negative.
    Negative(i64),
    /// The target platform cannot represent the integer count.
    OutOfRange(i64),
    /// The only supported word count is the `"all"` sentinel.
    UnknownWord(String),
}

impl std::fmt::Display for CountValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Negative(count) => write!(f, "{count} (counts must be non-negative)"),
            Self::OutOfRange(count) => write!(f, "{count} (count is too large for this platform)"),
            Self::UnknownWord(word) => write!(f, "{word:?} (expected an integer or \"all\")"),
        }
    }
}

impl std::error::Error for CountValidationError {}

impl Count {
    /// Resolve an authored count, retaining `None` for the `"all"` sentinel.
    pub fn validate(&self) -> Result<Option<usize>, CountValidationError> {
        match self {
            Self::N(count) if *count >= 0 => usize::try_from(*count)
                .map(Some)
                .map_err(|_| CountValidationError::OutOfRange(*count)),
            Self::N(count) => Err(CountValidationError::Negative(*count)),
            Self::Word(word) if word == "all" => Ok(None),
            Self::Word(word) => Err(CountValidationError::UnknownWord(word.clone())),
        }
    }

    /// True for the `"all"` sentinel (resolved to the static producer count).
    pub fn is_all(&self) -> bool {
        matches!(self, Count::Word(w) if w == "all")
    }

    /// The explicit integer count, or `None` for `"all"`.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Count::N(n) => Some(*n),
            Count::Word(_) => None,
        }
    }
}

impl Default for Count {
    fn default() -> Self {
        Count::N(1)
    }
}

/// AND-fan-in input requirement on a node (`ChannelRequirement`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelRequirement {
    pub channel: String,
    #[serde(default)]
    pub count: Count,
}

/// Unconditional edge (`StaticEdge`). The `edge_type` tag is ignored on decode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticEdge {
    pub source: String,
    pub target: String,
    #[serde(default)]
    pub delay_after_predecessor_us: Option<f64>,
    #[serde(default)]
    pub min_start_delay_us: Option<f64>,
    #[serde(default)]
    pub delay_after_predecessor_start_us: Option<f64>,
    #[serde(default)]
    pub delay_after_predecessor_first_token_us: Option<f64>,
}

/// One inference node referencing its topology's immutable prompt programs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmNode {
    pub output: String,
    #[serde(default = "default_true")]
    pub streaming: bool,
    #[serde(default)]
    pub inputs: Vec<ChannelRequirement>,
    #[serde(default)]
    pub min_start_delay_us: Option<f64>,
    /// Generation cap mapped to the endpoint's token field.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Prefix-shared prompt in the containing graph's arena.
    #[serde(default)]
    pub program: ProgramId,
    /// Exact ordered messages authored for this call, excluding inherited context.
    /// `None` is unavailable provenance; `Some([])` is authoritatively empty.
    /// Nonempty scope must match this program's own compiled message items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_turn_messages: Option<Vec<Handle>>,
    /// Optional request fields retained separately from prompt construction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<LlmRequestSpec>,
    /// Exact strict-source assistant response selected after a successful live call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_assistant_response: Option<Handle>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Optional, request-level fields retained with an LLM graph node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmRequestSpec {
    /// Serialized tools payload selected for this call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Handle>,
    /// Explicit model override for this call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Serialized additional request-body payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_body: Option<Handle>,
    #[serde(skip)]
    rendering: LlmRequestRendering,
}

#[derive(Debug, Clone, Copy, Default)]
enum LlmRequestRendering {
    #[default]
    LoweredWires,
    RecordedRawMessages,
}

impl LlmRequestSpec {
    /// Create request fields that preserve the standard lowered-wire route.
    pub fn new(
        tools: Option<Handle>,
        model: Option<String>,
        additional_body: Option<Handle>,
    ) -> Self {
        Self {
            tools,
            model,
            additional_body,
            rendering: LlmRequestRendering::LoweredWires,
        }
    }

    /// Create request fields that preserve raw-message rendering.
    pub fn raw_messages(
        tools: Option<Handle>,
        model: Option<String>,
        additional_body: Option<Handle>,
    ) -> Self {
        Self {
            tools,
            model,
            additional_body,
            rendering: LlmRequestRendering::RecordedRawMessages,
        }
    }

    pub fn uses_recorded_raw_messages(&self) -> bool {
        matches!(self.rendering, LlmRequestRendering::RecordedRawMessages)
    }
}

fn default_true() -> bool {
    true
}

impl LlmNode {
    /// Channels this node writes: `[output]`.
    ///
    /// Returns an iterator so callers do not heap-allocate a single-element
    /// `Vec` for the one output channel.
    pub fn write_channels(&self) -> std::iter::Once<&str> {
        std::iter::once(self.output.as_str())
    }

    /// Borrow the unique dynamic channels of this prompt without expanding history.
    /// Invalid program or channel identities fail before any channel is selected.
    pub fn splice_channels<'a>(
        &self,
        graph: &'a GraphRecord,
    ) -> SegmentResult<impl Iterator<Item = &'a str> + 'a> {
        for key in graph.programs.splice_keys(self.program)? {
            if graph.program_channels.get(key.0 as usize).is_none() {
                return Err(SegmentError::Validation(
                    "unknown graph prompt channel key".into(),
                ));
            }
        }
        Ok(graph
            .programs
            .splice_keys(self.program)?
            .map(move |key| graph.program_channels[key.0 as usize].as_str()))
    }
}

/// Runtime behavior for a predetermined tool node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutionSemantics {
    /// Execute every command and concatenate their raw output.
    #[default]
    Standard,
    /// Reproduce OpenLAB action observations and submission termination.
    OpenlabRecordedReplay,
}

impl ToolExecutionSemantics {
    fn is_standard(&self) -> bool {
        *self == Self::Standard
    }
}

/// The declared execution disposition of one recorded tool call.
///
/// Every recorded call receives exactly one disposition before execution, and
/// the run's evidence carries it. `Poll` and `Submit` are control operations,
/// not shell work: polls are never executed and never retained as think time,
/// and submissions end the trajectory as recorded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisposition {
    /// The shell command runs live in the sandbox and is measured.
    #[default]
    Execute,
    /// `bash_poll` semantics: observes a still-running command. Never
    /// executed; its recorded observation window belongs to the polled
    /// command's replaced interval, never to think time.
    Poll,
    /// Terminal control operation; ends the trajectory as recorded.
    Submit,
    /// The recording shows the call was refused by policy; the refusal is
    /// replayed as evidence, never executed.
    RecordedDenied,
    /// The recorded call did not complete (interrupted, or no recorded
    /// outcome). It is never executed: the interruption is retained as
    /// control-flow evidence, and execution continues with the next recorded
    /// command exactly as the recorded session did (the Harbor golden
    /// trajectories show the agent continuing after a timed-out call).
    Interrupted,
}

/// One recorded tool call's disposition and outcome expectation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedToolDisposition {
    /// The assigned execution disposition.
    pub disposition: ToolDisposition,
    /// The recorded exit code, when the recorded call completed with one.
    /// Divergence between the live and recorded codes is recorded as a
    /// divergence fact without altering the trajectory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// BLAKE3 hex of the recorded output bytes, when the recording retained
    /// them; a live output whose digest differs is a divergence fact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_blake3: Option<String>,
}

/// Predetermined tool work carried between LLM graph turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolNode {
    /// Channel receiving this tool invocation's observation.
    pub output: String,
    /// Completed source commands to replay in order.
    pub commands: Vec<String>,
    /// Source OpenAI-compatible tool-call identifiers aligned with `commands`.
    ///
    /// An empty vector denotes a generic authored graph node whose call IDs are
    /// minted by the runtime. Recorded replay nodes carry one stable non-empty
    /// ID for every command, preserving source IDs where they are available.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_call_ids: Vec<String>,
    /// Per-command declared dispositions aligned with `commands`. An empty
    /// vector executes every command (standard authored graphs and
    /// disposition-free recordings).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dispositions: Vec<RecordedToolDisposition>,
    /// Explicit execution contract for this node.
    #[serde(default, skip_serializing_if = "ToolExecutionSemantics::is_standard")]
    pub execution_semantics: ToolExecutionSemantics,
    /// Optional upper bound for the complete tool node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ns: Option<u64>,
}

/// Think-time distribution attached to one request-free orchestrator round.
///
/// The median and optional bounds are milliseconds. Sampling uses the Python
/// compatible RNG backend at execution time; this model carries no sampled
/// runtime state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThinkTimeSpec {
    pub median_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ms: Option<f64>,
}

/// Execution semantics synthesized for a request-free orchestrator turn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoRequestSpec {
    /// Think time applied after this node's joins become ready and before its
    /// children are released. Terminal gates never carry a distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_time: Option<ThinkTimeSpec>,
    /// Zero-based orchestrator round used in the deterministic RNG stream id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_index: Option<usize>,
    /// Whether this is turn zero of a request-free orchestrator conversation.
    pub is_graph_entry: bool,
    /// Whether this is the terminal no-branch gate of a gated spine.
    pub is_graph_terminal: bool,
}

/// A control-flow-only node. It publishes readiness without dispatching a
/// request, executing a tool, or fabricating an assistant message.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoRequestNode {
    pub output: String,
    #[serde(default)]
    pub inputs: Vec<ChannelRequirement>,
    #[serde(flatten)]
    pub control: NoRequestSpec,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// One executable graph node.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecutableGraphNode {
    /// A measured inference request.
    Llm(LlmNode),
    /// A non-inference tool observation producer.
    Tool(ToolNode),
    /// A request-free orchestrator gate.
    NoRequest(NoRequestNode),
}

impl<'de> Deserialize<'de> for ExecutableGraphNode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut value = serde_json::Value::deserialize(deserializer)?;
        let Some(object) = value.as_object_mut() else {
            return Err(D::Error::custom("graph node must be an object"));
        };
        match object.remove("kind") {
            None => serde_json::from_value(value)
                .map(ExecutableGraphNode::Llm)
                .map_err(D::Error::custom),
            Some(serde_json::Value::String(kind)) if kind == "llm" => serde_json::from_value(value)
                .map(ExecutableGraphNode::Llm)
                .map_err(D::Error::custom),
            Some(serde_json::Value::String(kind)) if kind == "tool" => {
                serde_json::from_value(value)
                    .map(ExecutableGraphNode::Tool)
                    .map_err(D::Error::custom)
            }
            Some(serde_json::Value::String(kind)) if kind == "no_request" => {
                serde_json::from_value(value)
                    .map(ExecutableGraphNode::NoRequest)
                    .map_err(D::Error::custom)
            }
            Some(serde_json::Value::String(kind)) => Err(D::Error::custom(format!(
                "unknown graph node kind {kind:?}"
            ))),
            Some(_) => Err(D::Error::custom("graph node kind must be a string")),
        }
    }
}

impl ExecutableGraphNode {
    /// The channel written by this node.
    pub fn output(&self) -> &str {
        match self {
            ExecutableGraphNode::Llm(node) => &node.output,
            ExecutableGraphNode::Tool(node) => &node.output,
            ExecutableGraphNode::NoRequest(node) => &node.output,
        }
    }

    /// Channels this node observes before it can run.
    pub fn read_channels<'a>(&'a self, graph: &'a GraphRecord) -> SegmentResult<Vec<&'a str>> {
        match self {
            ExecutableGraphNode::Llm(node) => Ok(node
                .inputs
                .iter()
                .map(|requirement| requirement.channel.as_str())
                .chain(node.splice_channels(graph)?)
                .collect()),
            ExecutableGraphNode::NoRequest(node) => Ok(node
                .inputs
                .iter()
                .map(|requirement| requirement.channel.as_str())
                .collect()),
            ExecutableGraphNode::Tool(_) => Ok(Vec::new()),
        }
    }

    /// Input requirements used by static firing gates.
    pub fn input_requirements(&self) -> &[ChannelRequirement] {
        match self {
            ExecutableGraphNode::Llm(node) => &node.inputs,
            ExecutableGraphNode::NoRequest(node) => &node.inputs,
            ExecutableGraphNode::Tool(_) => &[],
        }
    }

    /// Mutable input requirements used by trusted graph lowerings.
    pub fn input_requirements_mut(&mut self) -> Option<&mut Vec<ChannelRequirement>> {
        match self {
            ExecutableGraphNode::Llm(node) => Some(&mut node.inputs),
            ExecutableGraphNode::NoRequest(node) => Some(&mut node.inputs),
            ExecutableGraphNode::Tool(_) => None,
        }
    }

    /// Channels this node produces once it completes.
    pub fn write_channels(&self) -> std::iter::Once<&str> {
        match self {
            ExecutableGraphNode::Llm(node) => node.write_channels(),
            ExecutableGraphNode::Tool(node) => std::iter::once(node.output.as_str()),
            ExecutableGraphNode::NoRequest(node) => std::iter::once(node.output.as_str()),
        }
    }

    /// Static inference credits consumed by this node.
    pub const fn static_request_count(&self) -> u64 {
        match self {
            ExecutableGraphNode::Llm(_) => 1,
            ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => 0,
        }
    }

    /// Borrow the inference node when this is an LLM node.
    pub const fn as_llm(&self) -> Option<&LlmNode> {
        match self {
            ExecutableGraphNode::Llm(node) => Some(node),
            ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => None,
        }
    }

    /// Borrow lineage metadata when this node carries it.
    pub fn metadata(&self) -> Option<&BTreeMap<String, serde_json::Value>> {
        match self {
            ExecutableGraphNode::Llm(node) => Some(&node.metadata),
            ExecutableGraphNode::NoRequest(node) => Some(&node.metadata),
            ExecutableGraphNode::Tool(_) => None,
        }
    }

    /// Borrow the inference node mutably when this is an LLM node.
    pub fn as_llm_mut(&mut self) -> Option<&mut LlmNode> {
        match self {
            ExecutableGraphNode::Llm(node) => Some(node),
            ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => None,
        }
    }
}

impl From<LlmNode> for ExecutableGraphNode {
    fn from(node: LlmNode) -> Self {
        Self::Llm(node)
    }
}

/// Topology record (`GraphRecord`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct GraphRecord {
    /// Immutable prefix programs owned by this topology and shared by its views.
    #[serde(default, skip_serializing_if = "ProgramArena::is_empty")]
    pub programs: Arc<ProgramArena>,
    /// Dense channel-name table addressed by the programs' splice keys.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program_channels: Arc<Vec<String>>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    /// Declared channel specs, shared by every trace lowered from one authored
    /// graph.
    ///
    /// The specs come from the authored graph's `state` block, so a source that
    /// lowers many traces rebuilds an identical map for each of them. Sharing
    /// the map lets one construction serve all of them. Readers are unchanged —
    /// `Arc` derefs to the map — and a writer takes `Arc::make_mut`, which
    /// copies only when the map is still shared.
    #[serde(default)]
    pub state: Arc<BTreeMap<String, ChannelSpec>>,
    /// Executable nodes, shared by every trace that lowers to this topology.
    ///
    /// A conditional-graph source lowers one trace per authored trace, and
    /// traces that resolve to the same topology emit an identical node map:
    /// every node payload is built from the authored node with that id. Sharing
    /// the map lets one construction serve all of them instead of rebuilding
    /// the same nodes once per trace. Readers are unchanged — `Arc` derefs to
    /// the map — and a writer takes `Arc::make_mut`, which copies only when the
    /// map is still shared.
    #[serde(default)]
    pub nodes: Arc<BTreeMap<String, ExecutableGraphNode>>,
    #[serde(default)]
    pub edges: Vec<StaticEdge>,
}

impl GraphRecord {
    /// Number of static inference requests in this topology.
    pub fn llm_node_count(&self) -> usize {
        self.nodes
            .values()
            .filter(|node| matches!(node, ExecutableGraphNode::Llm(_)))
            .count()
    }

    /// Number of all executable graph nodes, including tool nodes.
    pub fn total_node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// Format one fresh graph trace instance in its source-owned namespace.
///
/// Native phase sources supply the authored phase index, including excluded
/// warmup phases. Standalone sources without a phase owner use `None`.
pub fn graph_trace_instance_id(
    template_id: &str,
    phase_index: Option<usize>,
    ordinal: u64,
) -> String {
    match phase_index {
        Some(phase) => format!("phase-{phase}::{template_id}::instance-{ordinal}"),
        None => format!("{template_id}::instance-{ordinal}"),
    }
}

/// Recover a fresh instance's original template without changing authored ids.
///
/// Recognizes `phase-N::{template}::instance-M` and the unscoped
/// `{template}::instance-M` emitted by standalone sources. Both numbers must be
/// nonempty ASCII decimal strings, and the template must be nonempty. Only the
/// outermost phase prefix and rightmost instance suffix belong to the instance;
/// identical text inside the template is retained. Non-instance ids return
/// `None`, even when they start with `phase-N::`. Consumers with an authored
/// template catalog must prefer an exact catalog match before this extraction.
pub fn graph_trace_instance_template_id(trace_id: &str) -> Option<&str> {
    graph_trace_instance_parts(trace_id).map(|(_, template, _)| template)
}

/// Suffix appended to authored session headers so a Dynamo session id names one
/// trace instance.
///
/// The suffix is the instance's **whole minting identity**, so it is unique per
/// trace without relying on any allocator invariant, and it is stable across a
/// resume: a trace resumed in profiling still carries the phase that minted it.
/// The executing phase is deliberately absent — a per-phase variant changed the
/// session id on handoff and dropped the prefix cache the handoff exists for.
///
/// A non-instance id with a `::` retains its declared suffix, and an id with no
/// `::` returns `None` so the caller sends the authored headers verbatim.
pub fn graph_trace_instance_session_suffix(trace_id: &str) -> Option<String> {
    let Some((phase, template, ordinal)) = graph_trace_instance_parts(trace_id) else {
        return trace_id
            .split_once("::")
            .map(|(_, suffix)| suffix.to_owned());
    };
    // Keep the template: without it two traces are distinguishable only by
    // ordinal, which holds only while ordinals are unique per phase — a property
    // of the allocator rather than of the identity, and a session id that silently
    // depends on an allocator invariant is the kind of coupling that breaks when
    // the allocator changes. Including it costs nothing.
    let nonce = format!("{template}::instance-{ordinal}");
    Some(match phase {
        Some(phase) => format!("phase-{phase}::{nonce}"),
        None => nonce,
    })
}

fn graph_trace_instance_parts(trace_id: &str) -> Option<(Option<&str>, &str, &str)> {
    let (template, ordinal) = trace_id.rsplit_once("::instance-")?;
    if template.is_empty()
        || ordinal.is_empty()
        || !ordinal.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let (phase, template) = template
        .strip_prefix("phase-")
        .and_then(|scoped| scoped.split_once("::"))
        .filter(|(phase, _)| !phase.is_empty() && phase.bytes().all(|byte| byte.is_ascii_digit()))
        .map_or((None, template), |(phase, template)| {
            (Some(phase), template)
        });
    (!template.is_empty()).then_some((phase, template, ordinal))
}

/// Per-trace data (`TraceRecord`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRecord {
    pub id: String,
    #[serde(default)]
    pub graph_ref: Option<String>,
    #[serde(default)]
    pub initial_state: BTreeMap<String, serde_json::Value>,
}

/// Complete data-plane command for one root trace.
///
/// Placement boundaries move this value as one unit. They never distribute
/// individual node turns, because fan-out, joins, firing gates, and dynamic
/// reply splices are trace-local state owned by one executor. Dense segment
/// handles refer to the immutable segment catalog installed in the selected
/// backend; a remote implementation can provision that catalog once and send
/// this serde-ready command for every trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphTracePlan {
    /// Resolved graph for this trace instance.
    pub graph: GraphRecord,
    /// Per-trace identity and initial channel state.
    pub trace: TraceRecord,
    /// Optional arrival offset from workload start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_offset_ns: Option<i64>,
}

/// Complete placement-owned trace command including optional replay context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphTraceProgram {
    /// Phase-local report admission ordinal, independent of source and routing identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_session_num: Option<u64>,
    /// Wire request identity of a session this trace continues, when it differs
    /// from `profiling.trace.id`. It supplies the request `x_correlation_id`,
    /// the cache-bust marker digest, the routing session ordinal and the dynamo
    /// session-header suffix, so a continued session reaches the prefix KV its
    /// earlier instance built. The trace id stays the unique bookkeeping key
    /// (admission, report and evidence ownership). `None` uses the trace id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_identity: Option<String>,
    /// Profiling graph trace.
    pub profiling: GraphTracePlan,
    /// Optional trace-local warmup graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup: Option<GraphTracePlan>,
    /// Optional selected environment recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<TraceEnvironmentSpec>,
    /// Optional recorded-replay source facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<ReplayTraceMetadata>,
    /// Registered trace program driver.
    pub driver: TraceDriverSpec,
}

impl GraphTraceProgram {
    /// Wrap a generic graph trace in the built-in static driver.
    pub fn static_graph(profiling: GraphTracePlan) -> Self {
        Self {
            report_session_num: None,
            request_identity: None,
            profiling,
            warmup: None,
            environment: None,
            replay: None,
            driver: TraceDriverSpec::static_graph(),
        }
    }

    /// The identity this trace's requests carry on the wire: `request_identity`
    /// when it continues an earlier session, else the profiling trace id.
    pub fn wire_identity(&self) -> &str {
        self.request_identity
            .as_deref()
            .unwrap_or(&self.profiling.trace.id)
    }

    /// Whether this program can use the static-graph executor.
    pub fn is_static_graph_program(&self) -> bool {
        self.driver.is_static_graph()
            && self.warmup.is_none()
            && self.environment.is_none()
            && self.replay.is_none()
    }
}

/// Parsed graph workload (`ParsedGraph`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParsedGraph {
    #[serde(default)]
    pub graph: GraphRecord,
    #[serde(default)]
    pub graphs: BTreeMap<String, GraphRecord>,
    #[serde(default)]
    pub traces: Vec<TraceRecord>,
}

impl ParsedGraph {
    /// The top-level graph a trace runs against (`resolve_trace_graph`).
    pub fn resolve_trace_graph(&self, trace: &TraceRecord) -> &GraphRecord {
        match &trace.graph_ref {
            None => &self.graph,
            Some(reference) => self.graphs.get(reference).unwrap_or_else(|| {
                // A named graph_ref that resolves to nothing is a config error;
                // the fallback keeps the trace runnable but must not do so
                // silently, or a mistyped ref masquerades as the default graph.
                tracing::warn!(
                    graph_ref = %reference,
                    "unknown graph_ref; falling back to top-level graph"
                );
                &self.graph
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_instance_session_suffix_keeps_complete_minting_identity() {
        for identity in [
            "phase-2::private-template::instance-7",
            "root::nonce::instance-7",
            "phase-2::root::nonce::instance-7",
            "phase-2::phase-9::root::instance-11::instance-7",
        ] {
            assert_eq!(
                graph_trace_instance_session_suffix(identity).as_deref(),
                Some(identity)
            );
        }
        assert_ne!(
            graph_trace_instance_session_suffix("phase-2::first-template::instance-7"),
            graph_trace_instance_session_suffix("phase-2::second-template::instance-7"),
            "session affinity must retain template identity even for equal ordinals"
        );
        assert_eq!(graph_trace_instance_session_suffix("root"), None);
    }

    #[test]
    fn graph_instance_templates_round_trip_phase_and_standalone_names() {
        for template in ["root", "phase-7::root", "root::instance-9", "α::β"] {
            for phase in [0, 2] {
                let id = graph_trace_instance_id(template, Some(phase), 42);
                assert_eq!(graph_trace_instance_template_id(&id), Some(template));
            }
        }
        for template in ["root", "root::instance-9", "α::β"] {
            let id = graph_trace_instance_id(template, None, 42);
            assert_eq!(graph_trace_instance_template_id(&id), Some(template));
        }
        assert_eq!(
            graph_trace_instance_id("root", Some(2), 42),
            "phase-2::root::instance-42"
        );
        assert_eq!(
            graph_trace_instance_id("root", None, 42),
            "root::instance-42"
        );
    }

    #[test]
    fn graph_instance_template_extractor_preserves_non_instances_and_inner_grammar() {
        for id in [
            "root",
            "phase-2::root",
            "root::instance-",
            "root::instance--1",
            "root::instance-+1",
            "root::instance-１２",
            "root::instance-1::extra",
            "::instance-1",
            "phase-2::::instance-1",
        ] {
            assert_eq!(graph_trace_instance_template_id(id), None, "{id}");
        }
        assert_eq!(
            graph_trace_instance_template_id("phase-2::phase-7::root::instance-9::instance-42"),
            Some("phase-7::root::instance-9")
        );
        for template in ["phase-x::root", "phase-::root", "phase--1::root"] {
            assert_eq!(
                graph_trace_instance_template_id(&format!("{template}::instance-1")),
                Some(template)
            );
        }
    }

    #[test]
    fn deserialize_minimal_graph() {
        let json = r#"{
            "graph": {
                "state": {"out": {"type": "text", "reducer": "overwrite"}},
                "nodes": {"n0": {"kind": "llm", "output": "out"}},
                "edges": [
                    {"edge_type": "static", "source": "START", "target": "n0"},
                    {"edge_type": "static", "source": "n0", "target": "END"}
                ]
            },
            "traces": [{"id": "t-1", "initial_state": {}}]
        }"#;
        let parsed: ParsedGraph = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.traces.len(), 1);
        assert_eq!(parsed.traces[0].id, "t-1");
        let node = parsed.graph.nodes.get("n0").unwrap();
        let node = node.as_llm().unwrap();
        assert_eq!(node.output, "out");
        assert!(node.streaming);
        assert_eq!(node.write_channels().collect::<Vec<_>>(), vec!["out"]);
        assert_eq!(parsed.graph.edges.len(), 2);
    }

    #[test]
    fn compiled_nodes_refuse_flat_prompt_items_instead_of_silently_emptying_them() {
        for items in [
            serde_json::json!([]),
            serde_json::json!([{"splice":"reply"}]),
        ] {
            assert!(
                serde_json::from_value::<ExecutableGraphNode>(serde_json::json!({
                    "kind":"llm", "output":"reply", "items":items
                }))
                .is_err()
            );
        }
        let node: ExecutableGraphNode = serde_json::from_value(serde_json::json!({
            "kind":"llm", "output":"reply"
        }))
        .unwrap();
        assert_eq!(node.as_llm().unwrap().program, ProgramId::EMPTY);
    }

    #[test]
    fn count_all_and_default() {
        let req: ChannelRequirement =
            serde_json::from_str(r#"{"channel": "c", "count": "all"}"#).unwrap();
        assert!(req.count.is_all());
        let req2: ChannelRequirement = serde_json::from_str(r#"{"channel": "c"}"#).unwrap();
        assert_eq!(req2.count.as_int(), Some(1));
        let req3: ChannelRequirement =
            serde_json::from_str(r#"{"channel": "c", "count": 3}"#).unwrap();
        assert_eq!(req3.count.as_int(), Some(3));
    }

    #[test]
    fn graph_trace_program_serde_decodes_kindless_llm_nodes_and_rejects_unknown_node_kinds() {
        let kindless = r#"{
            "nodes": {"call": {"output": "reply"}},
            "edges": []
        }"#;
        let graph: GraphRecord = serde_json::from_str(kindless).unwrap();
        assert!(matches!(graph.nodes["call"], ExecutableGraphNode::Llm(_)));

        let unknown = r#"{
            "nodes": {"call": {"kind": "unsupported", "output": "reply"}},
            "edges": []
        }"#;
        assert!(serde_json::from_str::<GraphRecord>(unknown).is_err());
    }

    #[test]
    fn graph_trace_program_tool_node_writes_a_channel_without_consuming_request_credit() {
        let graph = GraphRecord {
            nodes: BTreeMap::from([
                (
                    "call".into(),
                    ExecutableGraphNode::Llm(LlmNode {
                        output: "reply".into(),
                        streaming: true,
                        inputs: Vec::new(),
                        min_start_delay_us: None,
                        max_tokens: Some(1),
                        program: ProgramId::EMPTY,
                        request: None,
                        recorded_assistant_response: None,
                        current_turn_messages: None,
                        metadata: BTreeMap::new(),
                    }),
                ),
                (
                    "tool".into(),
                    ExecutableGraphNode::Tool(ToolNode {
                        output: "observation".into(),
                        commands: vec!["pwd".into()],
                        tool_call_ids: Vec::new(),
                        dispositions: Vec::new(),
                        execution_semantics: Default::default(),
                        timeout_ns: None,
                    }),
                ),
            ])
            .into(),
            ..GraphRecord::default()
        };

        assert_eq!(graph.llm_node_count(), 1);
        assert_eq!(graph.total_node_count(), 2);
        assert_eq!(
            graph.nodes["tool"].write_channels().collect::<Vec<_>>(),
            vec!["observation"]
        );
        assert_eq!(graph.nodes["tool"].static_request_count(), 0);
    }
}
