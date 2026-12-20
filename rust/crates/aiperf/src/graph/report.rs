// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Stable fatal-error vocabulary for native graph commands.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use aiperf_core::model::graph::model::{ChannelType, ReducerName};
use aiperf_workloads::graph::inspect::{
    GraphBundleInspection, GraphChannelInspection, GraphEdgeInspection, GraphEdgeScheduleAnchor,
    GraphInspectionIssue, GraphInspectionSeverity, GraphNodeInspection, GraphNodeKind,
    GraphPlanInspection, GraphPlanPhase, GraphPlanSummary, GraphProgramInspection,
    GraphTopologyInspection, ReadinessInspection, ReadinessWave,
};
use serde::{Deserialize, Serialize};

/// Native graph operation selected by the caller.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GraphOperation {
    /// Validate one graph input.
    Validate,
    /// Explain one graph input.
    Explain,
    /// Visualize one graph input.
    Visualize,
    /// Export a generated-agent plan.
    ExportPlan,
}

impl GraphOperation {
    /// Return the stable operation name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validate => "validate",
            Self::Explain => "explain",
            Self::Visualize => "visualize",
            Self::ExportPlan => "export-plan",
        }
    }
}

/// Stable class of a graph-command fatal error.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GraphCommandErrorCode {
    /// Clap rejected the public argument shape.
    InvalidArguments,
    /// An option was supplied for a graph format that cannot consume it.
    OptionNotApplicable,
    /// The local source does not exist.
    SourceNotFound,
    /// The source is not a local path.
    SourceNotLocal,
    /// The local source exists but is neither a regular file nor a directory.
    SourceKindUnsupported,
    /// The tokenizer is neither built in nor local.
    TokenizerUnsupported,
    /// The local tokenizer could not be loaded.
    TokenizerLoadFailed,
    /// The adapter could not decode the source.
    InputDecodeFailed,
    /// The adapter could not lower the source.
    InputLoweringFailed,
    /// A planner limit override in the process environment could not be read.
    EnvironmentInvalid,
    /// A selected trace does not exist.
    TraceNotFound,
    /// The output target is invalid.
    OutputInvalid,
    /// The output target could not be written.
    OutputWriteFailed,
}

impl GraphCommandErrorCode {
    /// Return the process exit code for this failure class.
    ///
    /// The command surface's exit-code policy (stated for users in
    /// `docs/rust/reference/cli-exit-codes.md`) reserves exit
    /// `2` for a usage error decided from argv alone and assigns exit `1` to
    /// every failure that requires inspecting files, the environment, or the
    /// input. The graph commands follow that policy rather than carrying a
    /// second axis: only the argument-shape refusals are usage errors, while a
    /// missing source, a tokenizer failure, a decode or lowering failure, an
    /// environment refusal, a missing trace, and an output I/O failure are
    /// runtime failures. `graph validate` still exits `1` for error-severity
    /// validation findings, which are a result of the command, not a refusal.
    pub const fn exit_code(self) -> i32 {
        match self {
            // Argv-only refusals. `source-not-local` is the PATH argument's
            // value being a URL, a Hugging Face descriptor, or stdin — a
            // refusal decided from the argument's spelling, with no
            // filesystem access (URLs, Hugging Face descriptors, and stdin are
            // rejected before adapter invocation).
            Self::InvalidArguments | Self::OptionNotApplicable | Self::SourceNotLocal => 2,
            // Runtime failures: deciding any of these needs the filesystem,
            // the process environment, or the lowered input.
            //
            // `source-kind-unsupported` belongs on this side even though its
            // message reads like a shape refusal: whether the path names a
            // special file (a FIFO, a socket, a device) is a `fs::metadata`
            // observation, not an argv fact, so it is exactly the
            // filesystem-dependent failure the policy assigns exit 1. Only the
            // lexical source refusals above are usage errors.
            Self::SourceNotFound
            | Self::SourceKindUnsupported
            | Self::TokenizerUnsupported
            | Self::TokenizerLoadFailed
            | Self::InputDecodeFailed
            | Self::InputLoweringFailed
            | Self::EnvironmentInvalid
            | Self::TraceNotFound
            | Self::OutputInvalid
            | Self::OutputWriteFailed => 1,
        }
    }

    /// Return the stable kebab-case code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidArguments => "invalid-arguments",
            Self::OptionNotApplicable => "option-not-applicable",
            Self::SourceNotFound => "source-not-found",
            Self::SourceNotLocal => "source-not-local",
            Self::SourceKindUnsupported => "source-kind-unsupported",
            Self::TokenizerUnsupported => "tokenizer-unsupported",
            Self::TokenizerLoadFailed => "tokenizer-load-failed",
            Self::InputDecodeFailed => "input-decode-failed",
            Self::InputLoweringFailed => "input-lowering-failed",
            Self::EnvironmentInvalid => "environment-invalid",
            Self::TraceNotFound => "trace-not-found",
            Self::OutputInvalid => "output-invalid",
            Self::OutputWriteFailed => "output-write-failed",
        }
    }
}

/// Versioned JSON envelope for expected graph-command failures.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphErrorReport {
    /// Schema identifier.
    pub schema_version: String,
    /// Selected operation.
    pub operation: GraphOperation,
    /// Stable error class.
    pub code: GraphCommandErrorCode,
    /// Bounded message; text sinks must neutralize authored control characters.
    pub message: String,
    /// Canonical local source if it was reached.
    pub source: Option<String>,
    /// The structured refusal, when the failure carried one.
    ///
    /// The `message` is prose, so a machine consumer that needs the field, the
    /// limit or the value it refused would otherwise have to parse it. These
    /// keys are the same ones the planner's own error variants carry, and every
    /// value is code-owned: a limit name, a cap, a count, a tree index, an
    /// environment variable name. Absent when the failure carried no
    /// structured refusal, and omitted from the document entirely when empty,
    /// so a failure with no structured refusal carries no extra keys.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: BTreeMap<String, String>,
}

/// Versioned JSON document returned by `aiperf graph validate --output-format json`.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphValidateReport {
    /// Schema identifier.
    pub schema_version: String,
    /// Canonical local source that was lowered.
    pub source: String,
    /// Adapter-reported input format.
    pub format: String,
    /// Adapter-reported root trace count.
    pub root_count: usize,
    /// Adapter-reported aggregate LLM node count.
    pub node_count: usize,
    /// Deterministically ordered inspection issues.
    pub issues: Vec<GraphIssueReport>,
    /// Aggregate issue counts.
    pub summary: GraphIssueSummary,
}

/// Versioned JSON document returned by `aiperf graph explain --output-format json`.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphExplainReport {
    /// Schema identifier.
    pub schema_version: String,
    /// Input-wide facts safe for public presentation.
    pub input: GraphExplainInputReport,
    /// Resolved programs in adapter-authored order.
    pub programs: Vec<GraphProgramReport>,
}

/// Public input facts shared by all explained programs.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphExplainInputReport {
    /// Canonical local source that was lowered.
    pub source: String,
    /// Adapter-reported input format.
    pub format: String,
    /// Adapter-reported root trace count.
    pub root_count: usize,
    /// Adapter-reported aggregate LLM node count.
    pub node_count: usize,
    /// Number of retained immutable segments, without exposing their handles or payloads.
    pub segment_count: usize,
    /// Bundle-level warning findings only.
    pub adapter_warnings: Vec<GraphIssueReport>,
    /// Bundle-level findings retained without severity filtering.
    pub bundle_findings: Vec<GraphIssueReport>,
}

/// One resolved trace program safe for public explanation.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphProgramReport {
    /// Profiling trace identifier.
    pub trace_id: String,
    /// Registered runtime driver kind.
    pub driver: String,
    /// Profiling arrival offset, when authored.
    pub arrival_offset_ns: Option<i64>,
    /// Whether a warmup plan is retained.
    pub has_warmup: bool,
    /// Whether an environment recipe is retained, without exposing its contents.
    pub has_environment: bool,
    /// Whether recorded replay metadata is retained, without exposing its contents.
    pub has_replay: bool,
    /// Profiling-plan topology and analysis.
    pub profiling: GraphPlanReport,
    /// Warmup-plan topology and analysis, when retained.
    pub warmup: Option<GraphPlanReport>,
}

/// One resolved graph-plan explanation.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphPlanReport {
    /// Aggregate topology facts.
    pub summary: GraphPlanSummaryReport,
    /// Deterministically normalized runtime topology.
    pub topology: GraphTopologyReport,
    /// Plan-scoped validation findings.
    pub issues: Vec<GraphIssueReport>,
    /// Illustrative readiness waves, when static analysis is available.
    pub readiness_waves: Option<Vec<ReadinessWaveReport>>,
    /// Typed reason illustrative readiness waves are unavailable.
    pub readiness_unavailable: Option<ReadinessUnavailableReport>,
}

/// Aggregate count facts for one graph plan.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphPlanSummaryReport {
    /// Number of executable nodes, including tools.
    pub node_count: usize,
    /// Number of LLM nodes.
    pub llm_node_count: usize,
    /// Number of tool nodes.
    pub tool_node_count: usize,
    /// Number of static edges.
    pub edge_count: usize,
    /// Number of declared state channels.
    pub channel_count: usize,
}

/// Deterministically normalized topology safe for public serialization.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphTopologyReport {
    /// Nodes in inspection order.
    pub nodes: Vec<GraphNodeReport>,
    /// Channels in lexical name order.
    pub channels: Vec<GraphChannelReport>,
    /// Edges in normalized dependency order.
    pub edges: Vec<GraphEdgeReport>,
}

/// Public executable-node kind.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphNodeKindReport {
    /// A measured LLM invocation.
    Llm,
    /// A tool observation producer.
    Tool,
    /// A request-free orchestrator gate.
    NoRequest,
}

/// Public state-channel value type.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphChannelTypeReport {
    /// Text channel values.
    Text,
    /// Message channel values.
    Messages,
}

/// Public state-channel reducer.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphReducerReport {
    /// Last-write-wins reducer.
    Overwrite,
    /// Message append reducer.
    AddMessages,
}

/// Public edge scheduler event.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphEdgeScheduleAnchorReport {
    /// The predecessor completion gates the successor.
    Completion,
    /// The predecessor dispatch gates the successor.
    Dispatch,
}

/// One input-channel requirement.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphNodeInputReport {
    /// Required channel name.
    pub channel: String,
    /// Authored count rendered as decimal or `all`.
    pub count: String,
}

/// One presentation-safe executable-node record.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphNodeReport {
    /// Node identity.
    pub id: String,
    /// Runtime node kind.
    pub kind: GraphNodeKindReport,
    /// Declared output channel.
    pub output: String,
    /// Declared firing-gate inputs.
    pub inputs: Vec<GraphNodeInputReport>,
    /// Dynamic prompt splice-channel names.
    pub prompt_splice_channels: Vec<String>,
    /// LLM streaming setting, absent for tools.
    pub streaming: Option<bool>,
    /// LLM request model override, absent for tools.
    pub model_override: Option<String>,
    /// LLM generation cap, absent for tools.
    pub max_tokens: Option<usize>,
    /// LLM minimum start delay, absent for tools.
    pub min_start_delay_us: Option<f64>,
}

/// One declared state channel.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphChannelReport {
    /// Channel name.
    pub name: String,
    /// Runtime channel value type.
    #[serde(rename = "type")]
    pub channel_type: GraphChannelTypeReport,
    /// Runtime channel reducer.
    pub reducer: GraphReducerReport,
}

/// One normalized static dependency edge.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphEdgeReport {
    /// Source node identity, START, or END.
    pub source: String,
    /// Target node identity, START, or END.
    pub target: String,
    /// Runtime scheduler event selected by the edge's dispatch routing.
    pub schedule_anchor: GraphEdgeScheduleAnchorReport,
    /// Completion-relative delay, retaining an authored zero.
    pub completion_delay_us: Option<f64>,
    /// Minimum start delay, when authored.
    pub min_start_delay_us: Option<f64>,
    /// Dispatch-relative delay, retaining an authored zero.
    pub dispatch_delay_us: Option<f64>,
    /// First-token-relative delay, retaining an authored zero.
    pub first_token_delay_us: Option<f64>,
}

/// One deterministic illustrative readiness wave.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct ReadinessWaveReport {
    /// Zero-based wave index.
    pub wave: usize,
    /// Nodes admitted in this wave.
    pub node_ids: Vec<String>,
    /// Illustrative trigger summary.
    pub trigger: String,
}

/// Typed reason illustrative readiness waves cannot be rendered.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct ReadinessUnavailableReport {
    /// Stable analysis reason identifier.
    pub code: String,
    /// Bounded explanation; text sinks neutralize authored control characters.
    pub message: String,
}

/// One stable graph-validation issue suitable for public output.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphIssueReport {
    /// Stable issue code.
    pub code: String,
    /// Issue severity.
    pub severity: GraphIssueSeverityReport,
    /// Trace scope, when applicable.
    pub trace_id: Option<String>,
    /// Plan phase, when applicable.
    pub phase: Option<GraphPlanPhaseReport>,
    /// Stable graph location, when applicable.
    pub location: Option<String>,
    /// Bounded issue message; text sinks neutralize authored control characters.
    pub message: String,
    /// Deterministically ordered issue details.
    pub context: BTreeMap<String, String>,
}

/// Public severity vocabulary for graph-validation reports.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphIssueSeverityReport {
    /// The graph cannot be executed as authored.
    Error,
    /// The graph remains executable but has a notable condition.
    Warning,
}

/// Public plan-phase vocabulary for graph-validation reports.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphPlanPhaseReport {
    /// Profiling plan.
    Profiling,
    /// Warmup plan.
    Warmup,
}

/// Aggregate issue counts for a graph-validation report.
#[derive(Debug, Deserialize, Serialize)]
pub struct GraphIssueSummary {
    /// Number of error-severity issues.
    pub errors: usize,
    /// Number of warning-severity issues.
    pub warnings: usize,
}

impl GraphValidateReport {
    /// Convert one retained inspection into the stable validation wire document.
    pub fn from_inspection(source: String, inspection: GraphBundleInspection) -> Self {
        let GraphBundleInspection {
            format,
            root_count,
            node_count,
            mut issues,
            programs,
            ..
        } = inspection;
        for program in programs {
            issues.extend(program.profiling.issues);
            if let Some(warmup) = program.warmup {
                issues.extend(warmup.issues);
            }
        }
        let issues = issues
            .into_iter()
            .map(GraphIssueReport::from)
            .collect::<Vec<_>>();
        let summary = GraphIssueSummary {
            errors: issues
                .iter()
                .filter(|issue| matches!(issue.severity, GraphIssueSeverityReport::Error))
                .count(),
            warnings: issues
                .iter()
                .filter(|issue| matches!(issue.severity, GraphIssueSeverityReport::Warning))
                .count(),
        };
        Self {
            schema_version: "aiperf.graph.validate.v1".to_owned(),
            source,
            format,
            root_count,
            node_count,
            issues,
            summary,
        }
    }
}

impl GraphExplainReport {
    /// Convert one retained inspection into the stable explanation wire document.
    pub fn from_inspection(source: String, inspection: GraphBundleInspection) -> Self {
        let GraphBundleInspection {
            format,
            root_count,
            node_count,
            segment_count,
            issues,
            programs,
        } = inspection;
        Self {
            schema_version: "aiperf.graph.explain.v1".to_owned(),
            input: GraphExplainInputReport {
                source,
                format,
                root_count,
                node_count,
                segment_count,
                adapter_warnings: issues
                    .iter()
                    .filter(|issue| issue.severity == GraphInspectionSeverity::Warning)
                    .cloned()
                    .map(GraphIssueReport::from)
                    .collect(),
                bundle_findings: issues.into_iter().map(GraphIssueReport::from).collect(),
            },
            programs: programs.into_iter().map(GraphProgramReport::from).collect(),
        }
    }
}

impl From<GraphProgramInspection> for GraphProgramReport {
    fn from(program: GraphProgramInspection) -> Self {
        Self {
            trace_id: program.trace_id,
            driver: program.driver,
            arrival_offset_ns: program.arrival_offset_ns,
            has_warmup: program.warmup.is_some(),
            has_environment: program.has_environment,
            has_replay: program.has_replay,
            profiling: program.profiling.into(),
            warmup: program.warmup.map(GraphPlanReport::from),
        }
    }
}

impl From<GraphPlanInspection> for GraphPlanReport {
    fn from(plan: GraphPlanInspection) -> Self {
        let (readiness_waves, readiness_unavailable) = match plan.readiness {
            ReadinessInspection::Available { waves } => (
                Some(waves.into_iter().map(ReadinessWaveReport::from).collect()),
                None,
            ),
            ReadinessInspection::Unavailable { code, message } => {
                (None, Some(ReadinessUnavailableReport { code, message }))
            }
        };
        Self {
            summary: plan.summary.into(),
            topology: plan.topology.into(),
            issues: plan
                .issues
                .into_iter()
                .map(GraphIssueReport::from)
                .collect(),
            readiness_waves,
            readiness_unavailable,
        }
    }
}

impl From<GraphPlanSummary> for GraphPlanSummaryReport {
    fn from(summary: GraphPlanSummary) -> Self {
        Self {
            node_count: summary.node_count,
            llm_node_count: summary.llm_node_count,
            tool_node_count: summary.tool_node_count,
            edge_count: summary.edge_count,
            channel_count: summary.channel_count,
        }
    }
}

impl From<GraphTopologyInspection> for GraphTopologyReport {
    fn from(topology: GraphTopologyInspection) -> Self {
        Self {
            nodes: topology
                .nodes
                .into_iter()
                .map(GraphNodeReport::from)
                .collect(),
            channels: topology
                .channels
                .into_iter()
                .map(GraphChannelReport::from)
                .collect(),
            edges: topology
                .edges
                .into_iter()
                .map(GraphEdgeReport::from)
                .collect(),
        }
    }
}

impl From<GraphNodeInspection> for GraphNodeReport {
    fn from(node: GraphNodeInspection) -> Self {
        Self {
            id: node.id,
            kind: match node.kind {
                GraphNodeKind::Llm => GraphNodeKindReport::Llm,
                GraphNodeKind::Tool => GraphNodeKindReport::Tool,
                GraphNodeKind::NoRequest => GraphNodeKindReport::NoRequest,
            },
            output: node.output,
            inputs: node
                .inputs
                .into_iter()
                .map(|input| GraphNodeInputReport {
                    channel: input.channel,
                    count: input.count,
                })
                .collect(),
            prompt_splice_channels: node.prompt_splice_channels,
            streaming: node.streaming,
            model_override: node.model_override,
            max_tokens: node.max_tokens,
            min_start_delay_us: node.min_start_delay_us,
        }
    }
}

impl From<GraphChannelInspection> for GraphChannelReport {
    fn from(channel: GraphChannelInspection) -> Self {
        Self {
            name: channel.name,
            channel_type: match channel.channel_type {
                ChannelType::Text => GraphChannelTypeReport::Text,
                ChannelType::Messages => GraphChannelTypeReport::Messages,
            },
            reducer: match channel.reducer {
                ReducerName::Overwrite => GraphReducerReport::Overwrite,
                ReducerName::AddMessages => GraphReducerReport::AddMessages,
            },
        }
    }
}

impl From<GraphEdgeInspection> for GraphEdgeReport {
    fn from(edge: GraphEdgeInspection) -> Self {
        Self {
            source: edge.source,
            target: edge.target,
            schedule_anchor: match edge.schedule_anchor {
                GraphEdgeScheduleAnchor::Completion => GraphEdgeScheduleAnchorReport::Completion,
                GraphEdgeScheduleAnchor::Dispatch => GraphEdgeScheduleAnchorReport::Dispatch,
            },
            completion_delay_us: edge.completion_delay_us,
            min_start_delay_us: edge.min_start_delay_us,
            dispatch_delay_us: edge.dispatch_delay_us,
            first_token_delay_us: edge.first_token_delay_us,
        }
    }
}

impl From<ReadinessWave> for ReadinessWaveReport {
    fn from(wave: ReadinessWave) -> Self {
        Self {
            wave: wave.wave,
            node_ids: wave.node_ids,
            trigger: wave.trigger,
        }
    }
}

impl From<GraphInspectionIssue> for GraphIssueReport {
    fn from(issue: GraphInspectionIssue) -> Self {
        Self {
            code: issue.code,
            severity: match issue.severity {
                GraphInspectionSeverity::Error => GraphIssueSeverityReport::Error,
                GraphInspectionSeverity::Warning => GraphIssueSeverityReport::Warning,
            },
            trace_id: issue.trace_id,
            phase: issue.phase.map(|phase| match phase {
                GraphPlanPhase::Profiling => GraphPlanPhaseReport::Profiling,
                GraphPlanPhase::Warmup => GraphPlanPhaseReport::Warmup,
            }),
            location: issue.location,
            message: issue.message,
            context: issue.context,
        }
    }
}

/// An expected graph-command failure retained until dispatcher-owned rendering.
#[derive(Debug)]
pub struct GraphCommandError {
    /// Stable error class.
    pub code: GraphCommandErrorCode,
    /// Bounded message; text sinks must neutralize authored control characters.
    pub message: String,
    /// Canonical local source if it was reached.
    pub source: Option<String>,
    /// Opaque expected-failure chain retained for logging and callers only.
    cause: Option<anyhow::Error>,
}

impl GraphCommandError {
    /// Build an expected command failure.
    pub fn new(
        code: GraphCommandErrorCode,
        message: impl Into<String>,
        source: Option<String>,
    ) -> Self {
        Self {
            code,
            message: bound_message(message.into()),
            source,
            cause: None,
        }
    }

    /// Build an expected command failure while retaining its opaque source chain.
    pub fn with_cause(
        code: GraphCommandErrorCode,
        message: impl Into<String>,
        source: Option<String>,
        cause: anyhow::Error,
    ) -> Self {
        Self {
            code,
            message: bound_message(message.into()),
            source,
            cause: Some(cause),
        }
    }

    /// Convert to the public JSON envelope.
    pub fn report(&self, operation: GraphOperation) -> GraphErrorReport {
        GraphErrorReport {
            schema_version: "aiperf.graph.error.v1".to_owned(),
            operation,
            code: self.code,
            message: self.message.clone(),
            source: self.source.clone(),
            details: self
                .cause
                .as_ref()
                .map_or_else(BTreeMap::new, refusal_details),
        }
    }
}

/// The structured fields of the first refusal in `error`'s chain.
///
/// Only the planner variants whose every field is code-owned are lifted:
/// `Limit` names the profile field, AIPerf's cap and the declared value,
/// `PlanBound` names the bound, its limit and the tree that reached it, and
/// `Environment` names the limit override variable — a code-owned constant, so
/// the envelope carries the same name the console reason renders and the two
/// surfaces cannot diverge. The `Decode` and `Field` variants are deliberately
/// left out even though they are refusals too: their message is the decoder's
/// own text, which can quote the authored profile, and this envelope is
/// content-free by contract. A consumer that needs those reads the console
/// line, which is where the authored fragment belongs.
fn refusal_details(error: &anyhow::Error) -> BTreeMap<String, String> {
    use aiperf_workloads::graph::generated_agent::Error as PlannerError;

    for cause in error.chain() {
        let Some(planner) = cause.downcast_ref::<PlannerError>() else {
            continue;
        };
        return match planner {
            PlannerError::Environment { var, .. } => {
                BTreeMap::from([("variable".to_owned(), (*var).to_owned())])
            }
            PlannerError::Limit {
                limit,
                cap,
                declared,
            } => BTreeMap::from([
                ("limit".to_owned(), limit.clone()),
                ("cap".to_owned(), cap.to_string()),
                ("declared".to_owned(), declared.to_string()),
            ]),
            PlannerError::PlanBound {
                bound,
                limit,
                reached,
            } => BTreeMap::from([
                ("bound".to_owned(), bound.clone()),
                ("limit".to_owned(), limit.to_string()),
                ("reached".to_owned(), reached.clone()),
            ]),
            _ => BTreeMap::new(),
        };
    }
    BTreeMap::new()
}

impl fmt::Display for GraphCommandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for GraphCommandError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause.as_ref().map(|cause| cause.as_ref())
    }
}

/// Restrict public messages to 1024 Unicode scalar values.
pub fn bound_message(message: String) -> String {
    const MAX_SCALARS: usize = 1024;
    if message.chars().count() <= MAX_SCALARS {
        return message;
    }
    let prefix: String = message.chars().take(MAX_SCALARS - 1).collect();
    format!("{prefix}…")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error as _;
    use std::sync::Arc;

    use aiperf_core::model::graph::driver::{
        ReplayTaskIdentity, ReplayTraceMetadata, TraceDriverSpec, TraceEnvironmentSpec,
    };
    use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
    use aiperf_core::model::graph::model::{
        ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode,
        LlmRequestSpec, StaticEdge, ToolNode, TraceRecord,
    };
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_workloads::graph::inspect::{
        GraphBundleInspection, GraphInspectionIssue, GraphInspectionOptions,
        GraphInspectionSeverity, GraphPlanInspection, GraphPlanPhase, GraphPlanSummary,
        GraphProgramInspection, GraphTopologyInspection, ReadinessInspection, inspect_bundle,
    };

    use super::{
        GraphCommandError, GraphCommandErrorCode, GraphExplainReport, GraphIssueSeverityReport,
        GraphOperation, GraphPlanPhaseReport, GraphValidateReport,
    };

    #[test]
    fn the_console_table_covers_every_character_the_fsio_sanitizer_guards() {
        // The graph console has no table of its own: it rides
        // `aiperf_core::fsio::text::terminal_safe_field`, so the membership and the
        // U+FFFD substitution are one implementation. This pins the 32
        // unassigned members the table carries beyond the assigned Cf/Zl/Zp
        // assignment (U+2065, U+E0000 and U+E0002..=U+E001F) plus spot checks of
        // the shared ranges, so a future narrowing of the fsio table fails here.
        for character in [
            '\u{2065}',
            '\u{E0000}',
            '\u{E001F}',
            '\u{061C}',
            '\u{202E}',
            '\u{2069}',
            '\u{FEFF}',
        ] {
            assert_eq!(
                crate::graph::sanitize_console_field(&format!("a{character}b")),
                "a\u{FFFD}b",
                "the console table must guard U+{:04X}",
                character as u32
            );
        }
        assert_eq!(
            crate::graph::sanitize_console_field("a\u{2065}b\u{E0000}c"),
            "a\u{FFFD}b\u{FFFD}c"
        );
    }

    #[test]
    fn a_structured_refusal_reaches_the_envelope_without_being_parsed_from_prose() {
        // The envelope's `message` is one bounded sentence, so a machine
        // consumer that needs the field, the cap and the value it refused reads
        // them here rather than from the text.
        let error = GraphCommandError::with_cause(
            GraphCommandErrorCode::InputLoweringFailed,
            "graph input could not be lowered",
            Some("/tmp/profile.toml".to_owned()),
            anyhow::Error::new(aiperf_workloads::graph::generated_agent::Error::Limit {
                limit: "limits.max_nodes".to_owned(),
                cap: 100_000,
                declared: 100_001,
            })
            .context("planning the generated_agent run"),
        );
        let report = error.report(GraphOperation::Validate);

        assert_eq!(
            report.details.get("limit").map(String::as_str),
            Some("limits.max_nodes")
        );
        assert_eq!(
            report.details.get("cap").map(String::as_str),
            Some("100000")
        );
        assert_eq!(
            report.details.get("declared").map(String::as_str),
            Some("100001")
        );
    }

    #[test]
    fn a_refusal_with_no_structured_fields_omits_the_map_entirely() {
        // Absent rather than empty: the document omits the key entirely, so
        // consumers see no `details` field.
        let error = GraphCommandError::new(
            GraphCommandErrorCode::SourceNotFound,
            "graph input does not exist",
            Some("/tmp/missing.graph".to_owned()),
        );
        let report = error.report(GraphOperation::Validate);
        let json = serde_json::to_value(&report).expect("the envelope serializes");

        assert!(report.details.is_empty());
        assert!(
            json.get("details").is_none(),
            "an empty map must not appear in the document: {json}"
        );
    }

    #[test]
    fn an_environment_refusal_names_the_variable_in_the_envelope() {
        // A malformed `AIPERF_GENERATED_AGENT_*` override is the operator's own
        // environment, not the profile. The envelope lifts the variable name
        // from the same retained cause the console reason renders, so the two
        // surfaces cannot diverge, and the rejected value — the operator's own
        // input — stays on the console line rather than entering the
        // content-free envelope.
        let error = GraphCommandError::with_cause(
            GraphCommandErrorCode::EnvironmentInvalid,
            "a generated-agent limit override could not be read",
            Some("/tmp/profile.toml".to_owned()),
            anyhow::Error::new(
                aiperf_workloads::graph::generated_agent::Error::Environment {
                    var: "AIPERF_GENERATED_AGENT_MAX_NODES",
                    message: "is not a whole number: \"10k\"".to_owned(),
                },
            )
            .context("reading generated_agent profile"),
        );
        let report = error.report(GraphOperation::Explain);

        assert_eq!(report.code.as_str(), "environment-invalid");
        assert_eq!(
            report.details.get("variable").map(String::as_str),
            Some("AIPERF_GENERATED_AGENT_MAX_NODES")
        );
        assert!(
            !report.details.values().any(|value| value.contains("10k")),
            "the rejected value stays out of the envelope: {:?}",
            report.details
        );
    }

    #[test]
    fn a_decoder_refusal_keeps_its_authored_text_out_of_the_envelope() {
        // `Decode` and `Field` carry the decoder's own message, which can quote
        // the profile the user authored. The envelope is content-free by
        // contract, so those variants contribute no structured fields.
        let error = GraphCommandError::with_cause(
            GraphCommandErrorCode::InputDecodeFailed,
            "graph input could not be decoded",
            Some("/tmp/profile.toml".to_owned()),
            anyhow::Error::new(aiperf_workloads::graph::generated_agent::Error::Decode {
                message: "unknown field `agent` at line 4".to_owned(),
            }),
        );

        assert!(error.report(GraphOperation::Validate).details.is_empty());
    }

    #[test]
    fn graph_error_codes_render_stable_kebab_case() {
        // The error vocabulary is a compatibility contract for machine
        // consumers of `aiperf.graph.error.v1`; pin every code.
        for (code, expected) in [
            (GraphCommandErrorCode::InvalidArguments, "invalid-arguments"),
            (
                GraphCommandErrorCode::OptionNotApplicable,
                "option-not-applicable",
            ),
            (GraphCommandErrorCode::SourceNotFound, "source-not-found"),
            (GraphCommandErrorCode::SourceNotLocal, "source-not-local"),
            (
                GraphCommandErrorCode::SourceKindUnsupported,
                "source-kind-unsupported",
            ),
            (
                GraphCommandErrorCode::TokenizerUnsupported,
                "tokenizer-unsupported",
            ),
            (
                GraphCommandErrorCode::TokenizerLoadFailed,
                "tokenizer-load-failed",
            ),
            (
                GraphCommandErrorCode::InputDecodeFailed,
                "input-decode-failed",
            ),
            (
                GraphCommandErrorCode::InputLoweringFailed,
                "input-lowering-failed",
            ),
            (
                GraphCommandErrorCode::EnvironmentInvalid,
                "environment-invalid",
            ),
            (GraphCommandErrorCode::TraceNotFound, "trace-not-found"),
            (GraphCommandErrorCode::OutputInvalid, "output-invalid"),
            (
                GraphCommandErrorCode::OutputWriteFailed,
                "output-write-failed",
            ),
        ] {
            assert_eq!(code.as_str(), expected);
        }
    }

    #[test]
    fn graph_error_codes_carry_the_command_surface_exit_class() {
        // Exit 2 is the usage class decided from argv alone; every failure that
        // needs the filesystem, the environment, or the lowered input is the
        // runtime-failure class, exit 1. Pin the split so a new code cannot
        // silently join the wrong axis.
        for (code, expected) in [
            (GraphCommandErrorCode::InvalidArguments, 2),
            (GraphCommandErrorCode::OptionNotApplicable, 2),
            (GraphCommandErrorCode::SourceNotLocal, 2),
            (GraphCommandErrorCode::SourceKindUnsupported, 1),
            (GraphCommandErrorCode::SourceNotFound, 1),
            (GraphCommandErrorCode::TokenizerUnsupported, 1),
            (GraphCommandErrorCode::TokenizerLoadFailed, 1),
            (GraphCommandErrorCode::InputDecodeFailed, 1),
            (GraphCommandErrorCode::InputLoweringFailed, 1),
            (GraphCommandErrorCode::EnvironmentInvalid, 1),
            (GraphCommandErrorCode::TraceNotFound, 1),
            (GraphCommandErrorCode::OutputInvalid, 1),
            (GraphCommandErrorCode::OutputWriteFailed, 1),
        ] {
            assert_eq!(code.exit_code(), expected, "{}", code.as_str());
        }
    }

    fn issue(
        code: &str,
        severity: GraphInspectionSeverity,
        trace_id: Option<&str>,
        phase: Option<GraphPlanPhase>,
        location: Option<&str>,
        context: BTreeMap<String, String>,
    ) -> GraphInspectionIssue {
        GraphInspectionIssue {
            code: code.to_owned(),
            severity,
            trace_id: trace_id.map(str::to_owned),
            phase,
            location: location.map(str::to_owned),
            message: format!("{code} message"),
            context,
        }
    }

    fn plan(phase: GraphPlanPhase, issues: Vec<GraphInspectionIssue>) -> GraphPlanInspection {
        GraphPlanInspection {
            phase,
            summary: GraphPlanSummary {
                node_count: 0,
                llm_node_count: 0,
                tool_node_count: 0,
                edge_count: 0,
                channel_count: 0,
            },
            topology: GraphTopologyInspection {
                nodes: Vec::new(),
                channels: Vec::new(),
                edges: Vec::new(),
            },
            issues,
            readiness: ReadinessInspection::Unavailable {
                code: "test".to_owned(),
                message: "test only".to_owned(),
            },
        }
    }

    #[test]
    fn opaque_cause_is_retained_without_reaching_the_public_report() {
        let error = GraphCommandError::with_cause(
            GraphCommandErrorCode::InputLoweringFailed,
            "graph input could not be lowered",
            Some("/tmp/input.json".to_owned()),
            anyhow::anyhow!("sensitive adapter context"),
        );

        assert_eq!(
            error.source().map(ToString::to_string).as_deref(),
            Some("sensitive adapter context")
        );
        let serialized = serde_json::to_string(&error.report(GraphOperation::Validate))
            .expect("serialize public error report");
        assert!(!serialized.contains("sensitive adapter context"));
    }

    #[test]
    fn validation_report_flattens_bundle_then_profiling_then_warmup() {
        let bundle_issue = issue(
            "bundle-warning",
            GraphInspectionSeverity::Warning,
            None,
            None,
            None,
            BTreeMap::from([
                ("z".to_owned(), "last".to_owned()),
                ("a".to_owned(), "first".to_owned()),
            ]),
        );
        let profiling_issue = issue(
            "profiling-error",
            GraphInspectionSeverity::Error,
            Some("trace-1"),
            Some(GraphPlanPhase::Profiling),
            Some("graph.nodes.p"),
            BTreeMap::new(),
        );
        let warmup_issue = issue(
            "warmup-warning",
            GraphInspectionSeverity::Warning,
            Some("trace-1"),
            Some(GraphPlanPhase::Warmup),
            Some("graph.nodes.w"),
            BTreeMap::new(),
        );
        let second_profiling_issue = issue(
            "second-profiling-warning",
            GraphInspectionSeverity::Warning,
            Some("trace-2"),
            Some(GraphPlanPhase::Profiling),
            Some("graph.nodes.p2"),
            BTreeMap::new(),
        );
        let second_warmup_issue = issue(
            "second-warmup-error",
            GraphInspectionSeverity::Error,
            Some("trace-2"),
            Some(GraphPlanPhase::Warmup),
            Some("graph.nodes.w2"),
            BTreeMap::new(),
        );
        let inspection = GraphBundleInspection {
            format: "conditional_graph".to_owned(),
            root_count: 1,
            node_count: 2,
            segment_count: 0,
            issues: vec![bundle_issue],
            programs: vec![
                GraphProgramInspection {
                    trace_id: "trace-1".to_owned(),
                    driver: "static_graph".to_owned(),
                    arrival_offset_ns: None,
                    has_environment: false,
                    has_replay: false,
                    profiling: plan(GraphPlanPhase::Profiling, vec![profiling_issue]),
                    warmup: Some(plan(GraphPlanPhase::Warmup, vec![warmup_issue])),
                },
                GraphProgramInspection {
                    trace_id: "trace-2".to_owned(),
                    driver: "static_graph".to_owned(),
                    arrival_offset_ns: None,
                    has_environment: false,
                    has_replay: false,
                    profiling: plan(GraphPlanPhase::Profiling, vec![second_profiling_issue]),
                    warmup: Some(plan(GraphPlanPhase::Warmup, vec![second_warmup_issue])),
                },
            ],
        };

        let report = GraphValidateReport::from_inspection("/tmp/source".to_owned(), inspection);

        assert_eq!(
            report
                .issues
                .iter()
                .map(|issue| issue.code.as_str())
                .collect::<Vec<_>>(),
            [
                "bundle-warning",
                "profiling-error",
                "warmup-warning",
                "second-profiling-warning",
                "second-warmup-error",
            ]
        );
        assert!(matches!(
            report.issues[0].severity,
            GraphIssueSeverityReport::Warning
        ));
        assert_eq!(report.issues[0].trace_id, None);
        assert!(report.issues[0].phase.is_none());
        assert_eq!(report.issues[0].location, None);
        assert_eq!(
            report.issues[0]
                .context
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["a", "z"]
        );
        assert!(matches!(
            report.issues[2].phase,
            Some(GraphPlanPhaseReport::Warmup)
        ));
        assert!(matches!(
            report.issues[3].severity,
            GraphIssueSeverityReport::Warning
        ));
        assert!(matches!(
            report.issues[3].phase,
            Some(GraphPlanPhaseReport::Profiling)
        ));
        assert!(matches!(
            report.issues[4].severity,
            GraphIssueSeverityReport::Error
        ));
        assert!(matches!(
            report.issues[4].phase,
            Some(GraphPlanPhaseReport::Warmup)
        ));
        assert_eq!(report.summary.errors, 2);
        assert_eq!(report.summary.warnings, 3);
        let json = serde_json::to_value(report).expect("serialize validation report");
        assert!(json["issues"][0]["trace_id"].is_null());
        assert!(json["issues"][0]["phase"].is_null());
        assert!(json["issues"][0]["location"].is_null());
    }

    #[test]
    fn explanation_retains_bundle_errors_in_authored_order() {
        let inspection = GraphBundleInspection {
            format: "dag_jsonl".to_owned(),
            root_count: 0,
            node_count: 0,
            segment_count: 0,
            issues: vec![
                issue(
                    "trace-id-empty",
                    GraphInspectionSeverity::Error,
                    None,
                    None,
                    None,
                    BTreeMap::new(),
                ),
                issue(
                    "trace-id-duplicate",
                    GraphInspectionSeverity::Error,
                    None,
                    None,
                    None,
                    BTreeMap::new(),
                ),
                issue(
                    "metadata-root-count-mismatch",
                    GraphInspectionSeverity::Error,
                    None,
                    None,
                    None,
                    BTreeMap::new(),
                ),
            ],
            programs: Vec::new(),
        };
        let report = GraphExplainReport::from_inspection("/tmp/source".to_owned(), inspection);
        assert_eq!(
            report
                .input
                .bundle_findings
                .iter()
                .map(|issue| issue.code.as_str())
                .collect::<Vec<_>>(),
            [
                "trace-id-empty",
                "trace-id-duplicate",
                "metadata-root-count-mismatch"
            ]
        );
        assert!(report.input.adapter_warnings.is_empty());
    }

    #[test]
    fn recorded_replay_inspection_never_serializes_retained_secret_payloads() {
        let secret_payload = "secret-prompt-payload";
        let secret_tool = "secret-tool-command";
        let secret_environment = "secret-environment-value";
        let secret_driver = "secret-driver-value";
        let mut pool = LayeredSegmentBuilder::new();
        let prompt = pool
            .intern_raw(
                serde_json::to_vec(&serde_json::json!({
                    "role": "user", "content": secret_payload
                }))
                .unwrap(),
            )
            .expect("prompt segment");
        let tools = pool.intern_raw(secret_tool).expect("tool segment");
        use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem};
        let mut programs = ProgramBuilder::default();
        let program = programs
            .node(
                None,
                &[PromptItem::Seg(ByteView::new(&pool, prompt).unwrap())],
                0,
                0,
                &pool,
            )
            .unwrap();
        let mut graph = GraphRecord {
            programs: programs.finish(),
            ..GraphRecord::default()
        };
        Arc::make_mut(&mut graph.nodes).insert(
            "llm".into(),
            ExecutableGraphNode::Llm(LlmNode {
                output: "reply".into(),
                recorded_assistant_response: None,
                current_turn_messages: None,
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: Some(7.0),
                max_tokens: Some(7),
                program,
                request: Some(LlmRequestSpec::new(
                    Some(tools),
                    Some("recorded-model".into()),
                    None,
                )),
                metadata: BTreeMap::new(),
            }),
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "tool".into(),
            ExecutableGraphNode::Tool(ToolNode {
                output: "tool_out".into(),
                commands: vec![secret_tool.into()],
                tool_call_ids: Vec::new(),
                dispositions: Vec::new(),
                execution_semantics: Default::default(),
                timeout_ns: None,
            }),
        );
        graph.edges = vec![
            StaticEdge {
                source: "START".into(),
                target: "llm".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
            StaticEdge {
                source: "llm".into(),
                target: "tool".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: Some(0.0),
                delay_after_predecessor_start_us: Some(20.0),
                delay_after_predecessor_first_token_us: Some(5.0),
            },
            StaticEdge {
                source: "tool".into(),
                target: "END".into(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            },
        ];
        let program = GraphTraceProgram {
            report_session_num: None,
            request_identity: None,
            profiling: GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: "recorded-trace".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: Some(11),
            },
            warmup: None,
            environment: Some(TraceEnvironmentSpec {
                kind: "recorded".into(),
                data: BTreeMap::from([("secret".into(), secret_environment.into())]),
            }),
            replay: Some(ReplayTraceMetadata {
                manifest_ordinal: 0,
                identity: ReplayTaskIdentity {
                    adapter: "recorded".into(),
                    family: "fixture".into(),
                    task_id: "secret-task".into(),
                    primary_role: None,
                },
                source_digest: "secret-source-digest".into(),
                normalization_target_digest: None,
                target_output_tokens: vec![7],
                expected_llm_node_count: 1,
                expected_tool_node_count: 1,
                request_profile_identity: "secret-profile".into(),
                comparability_annotations: BTreeMap::new(),
            }),
            driver: TraceDriverSpec::with_data(
                "recorded_replay".into(),
                BTreeMap::from([("secret".into(), secret_driver.into())]),
            ),
        };
        let warmup = GraphTracePlan {
            graph: program.profiling.graph.clone(),
            trace: TraceRecord {
                id: "warmup-trace".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        };
        let second = GraphTraceProgram {
            report_session_num: None,
            request_identity: None,
            profiling: GraphTracePlan {
                graph: program.profiling.graph.clone(),
                trace: TraceRecord {
                    id: "second-trace".into(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: Some(12),
            },
            warmup: Some(warmup),
            environment: None,
            replay: None,
            driver: TraceDriverSpec::static_graph(),
        };
        let bundle = GraphInputBundle {
            programs: vec![program, second],
            segments: Arc::new(pool.freeze().unwrap()),
            metadata: GraphInputMetadata {
                format: "agent_recording".into(),
                root_count: 2,
                node_count: 2,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        };
        let report = GraphExplainReport::from_inspection(
            "/tmp/recording.json".into(),
            inspect_bundle(&bundle, GraphInspectionOptions::default()),
        );
        assert_eq!(report.programs[0].driver, "recorded_replay");
        assert_eq!(report.programs[0].profiling.readiness_waves, None);
        assert_eq!(
            report.programs[0]
                .profiling
                .readiness_unavailable
                .as_ref()
                .map(|value| value.code.as_str()),
            Some("non-static-driver")
        );
        assert_eq!(report.programs[0].profiling.summary.tool_node_count, 1);
        assert_eq!(
            report
                .programs
                .iter()
                .map(|program| program.trace_id.as_str())
                .collect::<Vec<_>>(),
            ["recorded-trace", "second-trace"]
        );
        assert!(report.programs[1].warmup.is_some());
        let timed_edge = report.programs[0]
            .profiling
            .topology
            .edges
            .iter()
            .find(|edge| edge.source == "llm" && edge.target == "tool")
            .expect("timed edge");
        assert!(matches!(
            timed_edge.schedule_anchor,
            super::GraphEdgeScheduleAnchorReport::Dispatch
        ));
        assert_eq!(timed_edge.completion_delay_us, None);
        assert_eq!(timed_edge.min_start_delay_us, Some(0.0));
        assert_eq!(timed_edge.dispatch_delay_us, Some(20.0));
        assert_eq!(timed_edge.first_token_delay_us, Some(5.0));
        let json = serde_json::to_string(&report).expect("serialize report");
        let value: serde_json::Value = serde_json::from_str(&json).expect("report JSON is valid");
        let edge = &value["programs"][0]["profiling"]["topology"]["edges"][1];
        assert_eq!(edge["schedule_anchor"], "dispatch");
        assert_eq!(edge["dispatch_delay_us"], 20.0);
        assert_eq!(edge["first_token_delay_us"], 5.0);
        assert_eq!(edge["min_start_delay_us"], 0.0);
        for forbidden in [
            secret_payload,
            secret_tool,
            secret_environment,
            secret_driver,
            "source_digest",
            "request_profile_identity",
            "commands",
            "items",
            "data",
            "table",
        ] {
            assert!(!json.contains(forbidden), "public JSON leaked {forbidden}");
        }
    }
}
