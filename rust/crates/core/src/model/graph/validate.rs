// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Structural graph validation — fail-fast on topologies the runtime cannot run
//! (and that would otherwise deadlock/hang on the live clock).
//!
//! This is deliberately small: it checks only the structural invariants the
//! dataflow runtime depends on, not the parse-plane grammar. It is not a
//! complete deadlock-freedom prover — a Sim dry-run remains the backstop — but
//! it catches the common breakages: dangling edges, undeclared channels,
//! unreachable nodes, and channels no reachable producer can satisfy.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use crate::segment_store::program::{ProgramArena, PromptItem};
use crate::segment_store::segment::{ContentKind, SegmentStore};

use crate::model::graph::model::{
    Count, END_NODE_ID, GraphRecord, LlmNode, ReducerName, START_NODE_ID, StaticEdge,
};
use crate::model::graph::timing::{TimingRangeError, validate_microseconds};

/// One structural problem found in a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError(pub String);

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for ValidationError {}

/// One stable, machine-readable structural validation diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphValidationIssue {
    /// Stable identifier for the kind of finding.
    pub code: String,
    /// Source location within the graph payload, when available.
    pub location: Option<String>,
    /// Human-readable compatibility message.
    pub message: String,
    /// Deterministic, machine-readable details for the finding.
    pub context: BTreeMap<String, String>,
}

/// Validate `graph`, returning every structural problem found (empty = valid).
///
/// Findings are the concatenation of [`validate_structure`], [`validate_timing`]
/// and [`validate_programs`], in that order. Callers that lower several graphs
/// sharing one topology can reuse the structural and program facets and still
/// recompute timing.
pub fn validate(graph: &GraphRecord) -> Vec<ValidationError> {
    let mut errors = validate_structure(graph);
    errors.extend(validate_timing(graph));
    errors.extend(validate_programs(graph));
    errors
}

/// Topology and channel findings: dangling edges, cycles, undeclared channels,
/// unreachable nodes, and channels no fireable producer can satisfy.
///
/// Depends only on the node ids, their payloads, the edge endpoints and the
/// declared channel specs — never on edge or node timing values.
///
/// A cache key for these findings must therefore cover the node payloads as well
/// as the ids and edge endpoints, unless every payload is id-invariant: a key
/// that omits a payload would reuse findings computed for different content.
pub fn validate_structure(graph: &GraphRecord) -> Vec<ValidationError> {
    collect_findings(graph)
        .into_iter()
        .map(|finding| ValidationError(finding.message()))
        .collect()
}

/// The same topology and channel findings [`validate_structure`] reports, with
/// their stable machine-readable codes and inspection data, and **without** the
/// timing and prompt-program facets.
///
/// This is the structure-only prefix of [`validate_detailed`]. It exists for
/// callers that reuse structural findings across several graphs sharing one
/// topology and therefore must not cache the per-graph timing facet: they need
/// the codes (to tell a retained `graph-cycle` from a refusal) at the same
/// granularity they already cache the messages.
///
/// Note the one asymmetry with [`validate_structure`]: a `node-never-fireable`
/// finding whose gating input is itself undeclared has no detailed issue (the
/// undeclared read is the finding worth reporting), so it appears in
/// `validate_structure`'s messages but not here.
pub fn validate_structure_detailed(graph: &GraphRecord) -> Vec<GraphValidationIssue> {
    structure_issues(&collect_findings(graph))
}

/// [`validate_structure`] and [`validate_structure_detailed`] from one
/// structural pass over `graph`.
///
/// A caller that needs both the messages and the codes for the same topology
/// would otherwise walk the graph twice; this walks it once and renders both
/// views from the same findings.
pub fn validate_structure_with_issues(
    graph: &GraphRecord,
) -> (Vec<ValidationError>, Vec<GraphValidationIssue>) {
    let findings = collect_findings(graph);
    let issues = structure_issues(&findings);
    let errors = findings
        .into_iter()
        .map(|finding| ValidationError(finding.message()))
        .collect();
    (errors, issues)
}

/// The detailed issues for `findings`, in [`validate_detailed`]'s rank order.
fn structure_issues(findings: &[Finding]) -> Vec<GraphValidationIssue> {
    let mut issues = Vec::new();
    for rank in 0..=7 {
        for finding in findings {
            if finding.detailed_rank() != rank {
                continue;
            }
            if let Some(issue) = finding.detailed_issue() {
                issues.push(issue);
            }
        }
    }
    issues
}

/// Timing-anchor findings: non-finite or out-of-range edge and node delays, and
/// start-anchored edges that cannot carry a start or first-token event.
pub fn validate_timing(graph: &GraphRecord) -> Vec<ValidationError> {
    let mut errors = non_completion_start_errors(graph)
        .into_iter()
        .map(|(_, error)| error)
        .collect::<Vec<_>>();
    errors.extend(
        edge_timing_errors(graph)
            .into_iter()
            .map(|(_, _, error)| error),
    );
    errors.extend(
        node_timing_errors(graph)
            .into_iter()
            .map(|(_, _, error)| error),
    );
    errors
}

/// Prompt-program findings: duplicate channel names, invalid splices, and
/// malformed current-turn scopes.
pub fn validate_programs(graph: &GraphRecord) -> Vec<ValidationError> {
    program_errors(graph)
        .into_iter()
        .map(|issue| ValidationError(issue.message))
        .collect()
}

/// Validate `graph`, returning structural problems with stable inspection data.
pub fn validate_detailed(graph: &GraphRecord) -> Vec<GraphValidationIssue> {
    let mut issues = validate_structure_detailed(graph);
    issues.extend(
        non_completion_start_errors(graph)
            .into_iter()
            .map(|(edge_index, error)| {
                issue(
                    "start-anchor-non-completion",
                    Some(format!("graph.edges[{edge_index}]")),
                    error.0,
                    [("edge_index", &edge_index.to_string())],
                )
            }),
    );
    issues.extend(
        edge_timing_errors(graph)
            .into_iter()
            .map(|(edge_index, range, error)| {
                issue(
                    timing_issue_code(range),
                    Some(format!("graph.edges[{edge_index}]")),
                    error.0,
                    [("edge_index", &edge_index.to_string())],
                )
            }),
    );
    issues.extend(
        node_timing_errors(graph)
            .into_iter()
            .map(|(node_id, range, error)| {
                issue(
                    timing_issue_code(range),
                    Some(format!("graph.nodes.{node_id}")),
                    error.0,
                    [("node_id", &node_id)],
                )
            }),
    );
    issues.extend(program_errors(graph));
    issues
}

/// The first finding a caller that refuses only `refused_codes` would report.
///
/// [`validate_detailed`] builds every facet — structure, timing and programs —
/// and a caller that keeps only a few codes pays for all of them. The execution
/// and inspection boundaries keep three and two codes respectively (see
/// [`crate::model::graph::input`]), so most of that work is discarded. This walks only the
/// facets that can produce a refused code, in the order [`validate_detailed`]
/// emits them, so the message a refusal returns is identical while the
/// discarded facets are never built.
///
/// The order is the one a caller's `find(|issue| refused_codes.contains(..))`
/// over [`validate_detailed`] would see: the cycle finding is structural rank 4
/// and therefore precedes every timing finding, edge timing findings follow in
/// edge order, then node timing findings in node order. Findings outside
/// `refused_codes` — `start-anchor-non-completion`, the program findings, and
/// every structural finding other than the cycle — are skipped exactly as that
/// `find` skips them.
///
/// This is a cost reduction, not a weaker gate: the caller's refusal decision
/// and its message are unchanged. It is only valid for a caller that refuses on
/// codes drawn from the cycle and timing facets.
#[must_use]
pub fn first_refused_issue(
    graph: &GraphRecord,
    refused_codes: &[&str],
) -> Option<GraphValidationIssue> {
    if refused_codes.contains(&"graph-cycle") {
        let node_ids: BTreeSet<&str> = graph.nodes.keys().map(String::as_str).collect();
        if let Some(cycle) = find_graph_cycle(
            &node_ids,
            graph
                .edges
                .iter()
                .map(|edge| (edge.source.as_str(), edge.target.as_str())),
        ) {
            let context = cycle.join(",");
            return Some(issue(
                "graph-cycle",
                Some("graph.edges".to_string()),
                graph_cycle_message(&cycle),
                [("node_ids", context.as_str())],
            ));
        }
    }
    for (edge_index, range, error) in edge_timing_errors(graph) {
        let code = timing_issue_code(range);
        if !refused_codes.contains(&code) {
            continue;
        }
        return Some(issue(
            code,
            Some(format!("graph.edges[{edge_index}]")),
            error.0,
            [("edge_index", &edge_index.to_string())],
        ));
    }
    for (node_id, range, error) in node_timing_errors(graph) {
        let code = timing_issue_code(range);
        if !refused_codes.contains(&code) {
            continue;
        }
        return Some(issue(
            code,
            Some(format!("graph.nodes.{node_id}")),
            error.0,
            [("node_id", &node_id)],
        ));
    }
    None
}

fn program_errors(graph: &GraphRecord) -> Vec<GraphValidationIssue> {
    let mut errors = Vec::new();
    let mut names = BTreeSet::new();
    for (index, name) in graph.program_channels.iter().enumerate() {
        if !names.insert(name) {
            errors.push(issue(
                "invalid-prompt-program",
                Some(format!("graph.program_channels[{index}]")),
                "duplicate graph prompt channel name".into(),
                [("channel", name.as_str())],
            ));
        }
    }
    for (node_id, node) in graph.nodes.iter() {
        let Some(node) = node.as_llm() else {
            continue;
        };
        if let Err(error) = node.splice_channels(graph) {
            errors.push(issue(
                "invalid-prompt-program",
                Some(format!("graph.nodes.{node_id}.program")),
                error.to_string(),
                [("node_id", node_id.as_str())],
            ));
        }
        if let Err(error) = current_turn_items(node, &graph.programs) {
            errors.push(issue(
                "invalid-current-turn-messages",
                Some(format!("graph.nodes.{node_id}.current_turn_messages")),
                error.to_string(),
                [("node_id", node_id.as_str())],
            ));
        }
    }
    errors
}

fn current_turn_items<'a>(
    node: &LlmNode,
    programs: &'a ProgramArena,
) -> Result<&'a [PromptItem], ValidationError> {
    let Some(handles) = &node.current_turn_messages else {
        return Ok(&[]);
    };
    // Empty own-items can collapse to an inherited program. An explicit empty
    // source scope must never reinterpret that inherited leaf as current input.
    if handles.is_empty() {
        return Ok(&[]);
    }
    let items = programs
        .own_items(node.program)
        .map_err(|error| ValidationError(error.to_string()))?;
    if items.len() != handles.len() || items.iter().any(|item| !matches!(item, PromptItem::Seg(_)))
    {
        return Err(ValidationError(
            "current turn messages must name exactly the program's own static message items".into(),
        ));
    }
    Ok(items)
}

/// Validate current-authored scope against its program and associated segment store.
/// Unknown and explicitly empty scope stay distinct; nonempty handles must name
/// message objects whose exact views match the ordered own-items, never history.
pub fn validate_current_turn_messages(
    node: &LlmNode,
    programs: &ProgramArena,
    segments: &dyn SegmentStore,
) -> Result<(), ValidationError> {
    let items = current_turn_items(node, programs)?;
    for (handle, item) in node.current_turn_messages.iter().flatten().zip(items) {
        let message = segments.required_node(*handle).map_err(|error| {
            ValidationError(format!("invalid current message handle {handle}: {error}"))
        })?;
        if message.kind() != ContentKind::Message {
            return Err(ValidationError(format!(
                "current message handle {handle} must contain a compiled message"
            )));
        }
        let view = segments
            .view(*handle)
            .map_err(|error| ValidationError(error.to_string()))?;
        if !matches!(item, PromptItem::Seg(expected) if *expected == view) {
            return Err(ValidationError(format!(
                "current message handle {handle} does not match its ordered own-item"
            )));
        }
    }
    Ok(())
}

fn timing_issue_code(error: TimingRangeError) -> &'static str {
    match error {
        TimingRangeError::NonFinite => "non-finite-timing",
        TimingRangeError::OutsideI64Nanoseconds => "out-of-range-timing",
    }
}

type EdgeTimingField = (&'static str, fn(&StaticEdge) -> Option<f64>);

fn edge_timing_errors(graph: &GraphRecord) -> Vec<(usize, TimingRangeError, ValidationError)> {
    const FIELDS: [EdgeTimingField; 4] = [
        ("delay_after_predecessor_us", |edge| {
            edge.delay_after_predecessor_us
        }),
        ("min_start_delay_us", |edge| edge.min_start_delay_us),
        ("delay_after_predecessor_start_us", |edge| {
            edge.delay_after_predecessor_start_us
        }),
        ("delay_after_predecessor_first_token_us", |edge| {
            edge.delay_after_predecessor_first_token_us
        }),
    ];
    graph
        .edges
        .iter()
        .enumerate()
        .flat_map(|(edge_index, edge)| {
            FIELDS.into_iter().filter_map(move |(field, read)| {
                read(edge)
                    .and_then(|value| validate_microseconds(value).err())
                    .map(|range| {
                        let constraint = match range {
                            TimingRangeError::NonFinite => "be finite",
                            TimingRangeError::OutsideI64Nanoseconds => "fit i64 nanoseconds",
                        };
                        (
                            edge_index,
                            range,
                            ValidationError(format!(
                                "{field} must {constraint} on edge {:?} -> {:?}",
                                edge.source, edge.target
                            )),
                        )
                    })
            })
        })
        .collect()
}

fn node_timing_errors(graph: &GraphRecord) -> Vec<(String, TimingRangeError, ValidationError)> {
    graph
        .nodes
        .iter()
        .filter_map(|(node_id, node)| {
            let value = node.as_llm()?.min_start_delay_us?;
            let range = validate_microseconds(value).err()?;
            let constraint = match range {
                TimingRangeError::NonFinite => "be finite",
                TimingRangeError::OutsideI64Nanoseconds => "fit i64 nanoseconds",
            };
            Some((
                node_id.clone(),
                range,
                ValidationError(format!(
                    "min_start_delay_us must {constraint} on node {node_id:?}"
                )),
            ))
        })
        .collect()
}

fn non_completion_start_errors(graph: &GraphRecord) -> Vec<(usize, ValidationError)> {
    graph.edges.iter().enumerate().filter(|(_, edge)| edge.source == START_NODE_ID
        && (edge.delay_after_predecessor_start_us.is_some() || edge.delay_after_predecessor_first_token_us.is_some()))
        .map(|(index, _)| (index, ValidationError("START edges must use completion anchoring because START has no dispatch or first-token event".to_owned())))
        .collect()
}

#[derive(Clone, Debug)]
enum Finding {
    EdgeSourceUnknown {
        edge_index: usize,
        source: String,
        target: String,
    },
    EdgeTargetUnknown {
        edge_index: usize,
        source: String,
        target: String,
    },
    ChannelWriteUndeclared {
        node_id: String,
        channel: String,
    },
    ChannelReadUndeclared {
        node_id: String,
        channel: String,
        location: ChannelReadLocation,
    },
    /// A prompt splices a channel whose declaration marks it `unused_output`:
    /// a value consumer contradicts the compiler's no-consumer claim, so the
    /// graph is rejected rather than silently reading an elided payload.
    UnusedOutputSpliced {
        node_id: String,
        channel: String,
        splice_index: usize,
    },
    /// An `unused_output` channel declares an accumulating reducer: reducing
    /// elided payloads is meaningless, so only `overwrite` may be marked.
    UnusedOutputReducer {
        channel: String,
        reducer: ReducerName,
    },
    ChannelCountInvalid {
        node_id: String,
        input_index: usize,
        count: Count,
    },
    GraphCycle {
        node_ids: Vec<String>,
    },
    NodeUnreachable {
        node_id: String,
    },
    NodeNeverFireable {
        node_id: String,
        channel: String,
        needed: usize,
        fireable_producers: usize,
        all_producers: usize,
        reason: String,
        has_undeclared_gate_input: bool,
    },
}

#[derive(Clone, Debug)]
enum ChannelReadLocation {
    Input(usize),
    Splice(usize),
}

impl Finding {
    fn message(&self) -> String {
        match self {
            Finding::EdgeSourceUnknown { source, .. } => {
                format!("edge source {source:?} is not a declared node")
            }
            Finding::EdgeTargetUnknown { target, .. } => {
                format!("edge target {target:?} is not a declared node")
            }
            Finding::ChannelWriteUndeclared { node_id, channel } => {
                format!("node {node_id:?} writes undeclared channel {channel:?}")
            }
            Finding::ChannelReadUndeclared {
                node_id, channel, ..
            } => format!("node {node_id:?} reads undeclared channel {channel:?}"),
            Finding::UnusedOutputSpliced {
                node_id, channel, ..
            } => format!(
                "node {node_id:?} splices channel {channel:?}, which is declared \
                 unused_output; a value consumer contradicts payload elision"
            ),
            Finding::UnusedOutputReducer { channel, reducer } => format!(
                "channel {channel:?} is declared unused_output but uses reducer \
                 {reducer}; only overwrite channels can be proven unread"
            ),
            Finding::ChannelCountInvalid {
                node_id,
                input_index,
                count,
            } => match count.validate() {
                Err(error) => format!(
                    "node {node_id:?} input {input_index} has invalid channel count {count}: {error}"
                ),
                Ok(_) => "channel count validation finding has a valid count".to_string(),
            },
            Finding::GraphCycle { node_ids } => graph_cycle_message(node_ids),
            Finding::NodeUnreachable { node_id } => {
                format!("node {node_id:?} is unreachable from START (it would never fire)")
            }
            Finding::NodeNeverFireable {
                node_id,
                channel,
                needed,
                reason,
                ..
            } => format!(
                "node {node_id:?} can never fire: input channel {channel:?} needs {needed} \
producer(s) but {reason}"
            ),
        }
    }

    const fn detailed_rank(&self) -> usize {
        match self {
            Finding::EdgeSourceUnknown { .. } | Finding::EdgeTargetUnknown { .. } => 0,
            Finding::ChannelWriteUndeclared { .. } => 1,
            Finding::ChannelReadUndeclared { .. }
            | Finding::UnusedOutputSpliced { .. }
            | Finding::UnusedOutputReducer { .. } => 2,
            Finding::ChannelCountInvalid { .. } => 3,
            Finding::GraphCycle { .. } => 4,
            Finding::NodeUnreachable { .. } => 5,
            Finding::NodeNeverFireable { .. } => 6,
        }
    }

    fn detailed_issue(&self) -> Option<GraphValidationIssue> {
        match self {
            Finding::EdgeSourceUnknown {
                edge_index,
                source,
                target,
            } => Some(issue(
                "edge-source-unknown",
                Some(format!("graph.edges[{edge_index}].source")),
                self.message(),
                [
                    ("source", source.as_str()),
                    ("target", target.as_str()),
                    ("edge_index", &edge_index.to_string()),
                ],
            )),
            Finding::EdgeTargetUnknown {
                edge_index,
                source,
                target,
            } => Some(issue(
                "edge-target-unknown",
                Some(format!("graph.edges[{edge_index}].target")),
                self.message(),
                [
                    ("source", source.as_str()),
                    ("target", target.as_str()),
                    ("edge_index", &edge_index.to_string()),
                ],
            )),
            Finding::ChannelWriteUndeclared { node_id, channel } => Some(issue(
                "channel-write-undeclared",
                Some(format!("graph.nodes.{node_id}.output")),
                self.message(),
                [("node_id", node_id.as_str()), ("channel", channel.as_str())],
            )),
            Finding::ChannelReadUndeclared {
                node_id,
                channel,
                location,
            } => {
                let location = match location {
                    ChannelReadLocation::Input(index) => {
                        format!("graph.nodes.{node_id}.inputs[{index}]")
                    }
                    ChannelReadLocation::Splice(index) => {
                        format!("graph.nodes.{node_id}.program.splices[{index}]")
                    }
                };
                Some(issue(
                    "channel-read-undeclared",
                    Some(location),
                    self.message(),
                    [("node_id", node_id.as_str()), ("channel", channel.as_str())],
                ))
            }
            Finding::ChannelCountInvalid {
                node_id,
                input_index,
                count,
            } => Some(issue(
                "channel-count-invalid",
                Some(format!("graph.nodes.{node_id}.inputs[{input_index}].count")),
                self.message(),
                [
                    ("node_id", node_id.as_str()),
                    ("input_index", &input_index.to_string()),
                    ("count", &count.to_string()),
                ],
            )),
            Finding::UnusedOutputSpliced {
                node_id,
                channel,
                splice_index,
            } => Some(issue(
                "unused-output-spliced",
                Some(format!(
                    "graph.nodes.{node_id}.program.splices[{splice_index}]"
                )),
                self.message(),
                [("node_id", node_id.as_str()), ("channel", channel.as_str())],
            )),
            Finding::UnusedOutputReducer { channel, reducer } => Some(issue(
                "unused-output-reducer",
                Some(format!("graph.state.{channel}.reducer")),
                self.message(),
                [
                    ("channel", channel.as_str()),
                    ("reducer", reducer.to_string().as_str()),
                ],
            )),
            Finding::GraphCycle { node_ids } => Some(issue(
                "graph-cycle",
                Some("graph.edges".to_string()),
                self.message(),
                [("node_ids", &node_ids.join(","))],
            )),
            Finding::NodeUnreachable { node_id } => Some(issue(
                "node-unreachable",
                Some(format!("graph.nodes.{node_id}")),
                self.message(),
                [("node_id", node_id.as_str())],
            )),
            Finding::NodeNeverFireable {
                node_id,
                channel,
                needed,
                fireable_producers,
                all_producers,
                has_undeclared_gate_input,
                ..
            } => {
                if *has_undeclared_gate_input {
                    return None;
                }
                Some(issue(
                    "node-never-fireable",
                    Some(format!("graph.nodes.{node_id}")),
                    self.message(),
                    [
                        ("node_id", node_id.as_str()),
                        ("channel", channel.as_str()),
                        ("needed", &needed.to_string()),
                        ("fireable_producers", &fireable_producers.to_string()),
                        ("all_producers", &all_producers.to_string()),
                    ],
                ))
            }
        }
    }
}

/// Check payload-elision assertions independently of whole-graph topology.
/// Streaming admission may contain only a window's nodes and merged channel specs.
pub fn validate_output_retention(graph: &GraphRecord) -> Result<(), ValidationError> {
    if !graph.state.values().any(|spec| spec.unused_output) {
        return Ok(());
    }
    for node in graph.nodes.values().filter_map(|node| node.as_llm()) {
        let _ = node
            .splice_channels(graph)
            .map_err(|error| ValidationError(error.to_string()))?;
    }
    if let Some(finding) = output_retention_findings(graph).into_iter().next() {
        return Err(ValidationError(finding.message()));
    }
    Ok(())
}

fn output_retention_findings(graph: &GraphRecord) -> Vec<Finding> {
    // Every finding below requires an `unused_output` channel, and the node
    // loop's only other effect is an arena walk per node. A graph with none
    // therefore has nothing to report; skipping the walk is what
    // `validate_output_retention` already does.
    if !graph.state.values().any(|spec| spec.unused_output) {
        return Vec::new();
    }
    let mut findings = Vec::new();
    for (node_id, node) in graph.nodes.iter() {
        if let Some(llm) = node.as_llm()
            && let Ok(channels) = llm.splice_channels(graph)
        {
            for (splice_index, channel) in channels.enumerate() {
                if graph
                    .state
                    .get(channel)
                    .is_some_and(|spec| spec.unused_output)
                {
                    findings.push(Finding::UnusedOutputSpliced {
                        node_id: node_id.clone(),
                        channel: channel.to_owned(),
                        splice_index,
                    });
                }
            }
        }
    }
    // Arrival-count gates do not observe payloads, but accumulating reducers do.
    for (channel, spec) in graph.state.iter() {
        if spec.unused_output && spec.reducer != ReducerName::Overwrite {
            findings.push(Finding::UnusedOutputReducer {
                channel: channel.clone(),
                reducer: spec.reducer,
            });
        }
    }
    findings
}

fn collect_findings(graph: &GraphRecord) -> Vec<Finding> {
    let mut findings = Vec::new();
    let node_ids: BTreeSet<&str> = graph.nodes.keys().map(String::as_str).collect();

    for (edge_index, edge) in graph.edges.iter().enumerate() {
        if edge.source != START_NODE_ID && !node_ids.contains(edge.source.as_str()) {
            findings.push(Finding::EdgeSourceUnknown {
                edge_index,
                source: edge.source.clone(),
                target: edge.target.clone(),
            });
        }
        if edge.target != END_NODE_ID && !node_ids.contains(edge.target.as_str()) {
            findings.push(Finding::EdgeTargetUnknown {
                edge_index,
                source: edge.source.clone(),
                target: edge.target.clone(),
            });
        }
    }

    // Borrow the ids and endpoints the graph already owns: the cycle search
    // only reads them, so materializing owned copies of every node id and both
    // endpoints of every edge allocated three strings per edge on a graph that
    // may carry millions of them, once per trace.
    if let Some(node_ids) = find_graph_cycle(
        &node_ids,
        graph
            .edges
            .iter()
            .map(|edge| (edge.source.as_str(), edge.target.as_str())),
    ) {
        findings.push(Finding::GraphCycle { node_ids });
    }

    for (nid, node) in graph.nodes.iter() {
        if !graph.state.contains_key(node.output()) {
            findings.push(Finding::ChannelWriteUndeclared {
                node_id: nid.clone(),
                channel: node.output().to_string(),
            });
        }
        for (input_index, requirement) in node.input_requirements().iter().enumerate() {
            if !graph.state.contains_key(&requirement.channel) {
                findings.push(Finding::ChannelReadUndeclared {
                    node_id: nid.clone(),
                    channel: requirement.channel.clone(),
                    location: ChannelReadLocation::Input(input_index),
                });
            }
            if requirement.count.validate().is_err() {
                findings.push(Finding::ChannelCountInvalid {
                    node_id: nid.clone(),
                    input_index,
                    count: requirement.count.clone(),
                });
            }
        }
        if let Some(llm) = node.as_llm()
            && let Ok(channels) = llm.splice_channels(graph)
        {
            for (splice_index, splice) in channels.enumerate() {
                if !graph.state.contains_key(splice) {
                    findings.push(Finding::ChannelReadUndeclared {
                        node_id: nid.clone(),
                        channel: splice.to_owned(),
                        location: ChannelReadLocation::Splice(splice_index),
                    });
                }
            }
        }
    }

    findings.extend(output_retention_findings(graph));

    if findings
        .iter()
        .any(|finding| matches!(finding, Finding::ChannelCountInvalid { .. }))
    {
        return findings;
    }

    let reachable = reachable_from_start(graph);
    for nid in &node_ids {
        if !reachable.contains(*nid) {
            findings.push(Finding::NodeUnreachable {
                node_id: (*nid).to_string(),
            });
        }
    }

    let mut writers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (nid, node) in graph.nodes.iter() {
        writers.entry(node.output()).or_default().push(nid);
    }
    let target = |chan: &str, count: &Count| -> Option<usize> {
        match count.validate() {
            Ok(Some(count)) => Some(count),
            Ok(None) => Some(writers.get(chan).map_or(0, Vec::len)),
            Err(_) => None,
        }
    };
    let fireable_producers = |chan: &str, fireable: &BTreeSet<&str>| -> usize {
        writers.get(chan).map_or(0, |ws| {
            ws.iter()
                .filter(|writer| fireable.contains(**writer))
                .count()
        })
    };

    // Least fixpoint of "every input requirement has enough fireable
    // producers". The verdict for a node can only change when a writer of one
    // of its required channels becomes fireable, so a worklist seeded with
    // every reachable node and extended with the readers of each newly
    // fireable node's output reaches the same fixpoint as rescanning the whole
    // graph once per admission wave — but in O(V + E) instead of O(V × depth).
    // A deep chain is the pathological case for the rescanning form: it admits
    // one node per pass, so a million-node chain cost a million passes.
    let mut readers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (nid, node) in graph.nodes.iter() {
        for requirement in node.input_requirements() {
            readers
                .entry(requirement.channel.as_str())
                .or_default()
                .push(nid.as_str());
        }
    }
    let mut fireable: BTreeSet<&str> = BTreeSet::new();
    let mut queued: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for nid in &node_ids {
        if reachable.contains(*nid) {
            queue.push_back(*nid);
            queued.insert(*nid);
        }
    }
    while let Some(nid) = queue.pop_front() {
        queued.remove(nid);
        if fireable.contains(nid) {
            continue;
        }
        let Some(node) = graph.nodes.get(nid) else {
            continue;
        };
        let gated = node.input_requirements().iter().any(|requirement| {
            target(&requirement.channel, &requirement.count)
                .is_none_or(|needed| fireable_producers(&requirement.channel, &fireable) < needed)
        });
        if gated {
            continue;
        }
        fireable.insert(nid);
        for reader in readers.get(node.output()).map(Vec::as_slice).unwrap_or(&[]) {
            // An unreachable node must never be admitted, even when a fireable
            // producer satisfies its channels: it would then count as a
            // fireable producer itself and suppress the `NodeNeverFireable`
            // finding its reachable consumer is owed. The rescan this worklist
            // replaces skipped unreachable nodes unconditionally.
            if !reachable.contains(*reader) {
                continue;
            }
            if !fireable.contains(*reader) && queued.insert(*reader) {
                queue.push_back(*reader);
            }
        }
    }

    for (nid, node) in graph.nodes.iter() {
        if !reachable.contains(nid.as_str()) || fireable.contains(nid.as_str()) {
            continue;
        }
        for requirement in node.input_requirements() {
            let channel = requirement.channel.as_str();
            let Some(needed) = target(channel, &requirement.count) else {
                continue;
            };
            let fireable_producers = fireable_producers(channel, &fireable);
            if fireable_producers >= needed {
                continue;
            }
            let all_producers = writers.get(channel).map_or(0, Vec::len);
            let reason = if writers.get(channel).map(Vec::as_slice) == Some(&[nid.as_str()]) {
                "it is the sole producer (self-deadlock)".to_string()
            } else if all_producers < needed {
                format!("only {all_producers} producer(s) exist")
            } else {
                format!(
                    "only {fireable_producers} of {all_producers} producer(s) can fire (dependency cycle)"
                )
            };
            findings.push(Finding::NodeNeverFireable {
                node_id: nid.clone(),
                channel: channel.to_string(),
                needed,
                fireable_producers,
                all_producers,
                reason,
                has_undeclared_gate_input: node
                    .input_requirements()
                    .iter()
                    .any(|input| !graph.state.contains_key(&input.channel)),
            });
            break;
        }
    }

    findings
}

/// Find one normalized closed cycle among declared graph nodes.
///
/// The node ids and edge endpoints are borrowed from the caller's graph and
/// cloned only to render a cycle that was actually found, so a valid graph
/// performs no per-node or per-edge string allocation here.
///
/// The search runs over dense indices into the caller's own sorted node order
/// rather than over borrowed string keys. A `BTreeMap<&str, _>` lookup per edge
/// endpoint and per visited node made the tree walk — one string comparison per
/// level — and its per-key allocation the dominant cost on a two-thousand-node
/// trace. The adjacency is one compressed-sparse-row pair of vectors, the
/// depth-first state and stack positions are flat vectors, and a name is
/// resolved to its index once per edge endpoint through a hash map built from
/// the sorted ids. The map is only ever looked up, never iterated, so it cannot
/// reorder the search: index order is name order, and the reported cycle is the
/// same normalized one.
pub fn find_graph_cycle<'a>(
    node_ids: &BTreeSet<&'a str>,
    edges: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Option<Vec<String>> {
    let ids: Vec<&'a str> = node_ids.iter().copied().collect();
    let count = ids.len();
    let mut index: HashMap<&'a str, usize> = HashMap::with_capacity(count);
    for (position, id) in ids.iter().enumerate() {
        index.insert(*id, position);
    }

    // Resolve both endpoints of every edge to a dense index. An edge with an
    // undeclared endpoint is not part of the topology and is skipped, exactly
    // as the membership test skipped it.
    let edge_iter = edges.into_iter();
    let mut resolved: Vec<(usize, usize)> = Vec::with_capacity(edge_iter.size_hint().0);
    for (source, target) in edge_iter {
        let (Some(&source), Some(&target)) = (index.get(source), index.get(target)) else {
            continue;
        };
        resolved.push((source, target));
    }

    // Compressed sparse row: `offsets[index]..offsets[index + 1]` is row
    // `index`'s slice of `targets`, and `row_len[index]` is its length after
    // deduplication.
    let mut offsets = vec![0_usize; count + 1];
    for &(source, _) in &resolved {
        offsets[source + 1] += 1;
    }
    for index in 0..count {
        offsets[index + 1] += offsets[index];
    }
    let mut targets = vec![0_usize; resolved.len()];
    let mut cursor = offsets[..count].to_vec();
    for &(source, target) in &resolved {
        targets[cursor[source]] = target;
        cursor[source] += 1;
    }
    // Sort each row so the reported cycle is the same normalized one the
    // sorted-key adjacency produced, and deduplicate it: a repeated edge must
    // not read as a back edge to a node already on the stack.
    let mut row_len = vec![0_usize; count];
    for index in 0..count {
        let start = offsets[index];
        let end = offsets[index + 1];
        let row = &mut targets[start..end];
        row.sort_unstable();
        let mut unique = 0;
        for position in 0..row.len() {
            if position == 0 || row[position] != row[position - 1] {
                row[unique] = row[position];
                unique += 1;
            }
        }
        row_len[index] = unique;
    }

    const UNVISITED: u8 = 0;
    const ON_STACK: u8 = 1;
    const COMPLETED: u8 = 2;
    let mut state = vec![UNVISITED; count];
    let mut positions = vec![usize::MAX; count];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(count);
    for root in 0..count {
        if state[root] != UNVISITED {
            continue;
        }
        stack.push((root, 0));
        positions[root] = 0;
        state[root] = ON_STACK;
        while let Some(&(current, target_index)) = stack.last() {
            if target_index == row_len[current] {
                let (completed, _) = stack.pop()?;
                positions[completed] = usize::MAX;
                state[completed] = COMPLETED;
                continue;
            }
            let target = targets[offsets[current] + target_index];
            stack.last_mut()?.1 += 1;
            match state[target] {
                ON_STACK => {
                    let begin = positions[target];
                    let mut cycle = stack[begin..]
                        .iter()
                        .map(|&(node, _)| ids[node].to_owned())
                        .collect::<Vec<_>>();
                    cycle.push(ids[target].to_owned());
                    return Some(cycle);
                }
                COMPLETED => {}
                _ => {
                    positions[target] = stack.len();
                    state[target] = ON_STACK;
                    stack.push((target, 0));
                }
            }
        }
    }
    None
}

/// Render the stable cycle error shared by graph inspection and input adapters.
pub fn graph_cycle_message(node_ids: &[String]) -> String {
    format!(
        "graph-cycle: {}",
        node_ids
            .iter()
            .map(|node| format!("{node:?}"))
            .collect::<Vec<_>>()
            .join(" -> ")
    )
}

fn issue<'a, const N: usize>(
    code: &str,
    location: Option<String>,
    message: String,
    context: [(&'a str, &'a str); N],
) -> GraphValidationIssue {
    GraphValidationIssue {
        code: code.to_string(),
        location,
        message,
        context: context
            .into_iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
    }
}

/// Node ids reachable from START via any static edge (including start-anchored).
///
/// The returned set borrows the graph's own node-id strings; the traversal
/// needs identity only, so copying each id into an owned `String` allocated
/// once per node per trace for nothing.
fn reachable_from_start(graph: &GraphRecord) -> BTreeSet<&str> {
    let mut succ: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for edge in &graph.edges {
        succ.entry(edge.source.as_str())
            .or_default()
            .push(edge.target.as_str());
    }
    let mut seen = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    queue.push_back(START_NODE_ID);
    while let Some(cur) = queue.pop_front() {
        for &next in succ.get(cur).map(Vec::as_slice).unwrap_or(&[]) {
            if next != END_NODE_ID && seen.insert(next) {
                queue.push_back(next);
            }
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::graph::model::ExecutableGraphNode;
    use serde_json::json;
    use std::sync::Arc;

    fn graph(v: serde_json::Value) -> GraphRecord {
        serde_json::from_value(v).unwrap()
    }

    fn issue_pairs(issues: &[GraphValidationIssue]) -> Vec<(&str, Option<&str>)> {
        issues
            .iter()
            .map(|issue| (issue.code.as_str(), issue.location.as_deref()))
            .collect()
    }

    #[test]
    fn flat_validation_preserves_message_order_and_cardinality() {
        let g = graph(json!({
            "state": {
                "blocked_input": {"type":"messages","reducer":"add_messages"},
                "good": {"type":"messages","reducer":"add_messages"}
            },
            "nodes": {
                "blocked": {"kind":"llm","output":"good","inputs":[{"channel":"blocked_input","count":1}]},
                "orphan": {"kind":"llm","output":"good"},
                "reader": {"kind":"llm","output":"good","inputs":[{"channel":"missing_read","count":1}]},
                "writer": {"kind":"llm","output":"missing_write"}
            },
            "edges": [
                {"edge_type":"static","source":"ghost_source","target":"writer"},
                {"edge_type":"static","source":"START","target":"ghost_target"},
                {"edge_type":"static","source":"START","target":"writer"},
                {"edge_type":"static","source":"START","target":"reader"},
                {"edge_type":"static","source":"START","target":"blocked"}
            ]
        }));

        assert_eq!(
            validate(&g)
                .into_iter()
                .map(|error| error.0)
                .collect::<Vec<_>>(),
            vec![
                "edge source \"ghost_source\" is not a declared node",
                "edge target \"ghost_target\" is not a declared node",
                "node \"reader\" reads undeclared channel \"missing_read\"",
                "node \"writer\" writes undeclared channel \"missing_write\"",
                "node \"orphan\" is unreachable from START (it would never fire)",
                "node \"blocked\" can never fire: input channel \"blocked_input\" needs 1 producer(s) but only 0 producer(s) exist",
                "node \"reader\" can never fire: input channel \"missing_read\" needs 1 producer(s) but only 0 producer(s) exist",
            ],
        );
    }

    /// `validate_structure_detailed` is the structural prefix of
    /// `validate_detailed`, in detailed rank order, and it is not the same list
    /// as `validate_structure` in the one documented case.
    ///
    /// Callers that cache structural findings across graphs sharing one topology
    /// read a finding's code from the detailed form, and the conditional fold's
    /// retention decision reads `graph-cycle` (rank 4) from it. Every expectation
    /// below is written out rather than derived from another validator, so a
    /// change to the rank order, to which findings carry a detailed issue, or to
    /// which facets the structural prefix includes fails here.
    #[test]
    fn structure_detailed_is_the_prefix_of_detailed() {
        let g = cycle_undeclared_gate_and_start_anchor();

        let structure = validate_structure_detailed(&g);
        assert_eq!(
            issue_pairs(&structure),
            vec![
                (
                    "channel-read-undeclared",
                    Some("graph.nodes.blocked.inputs[0]")
                ),
                ("graph-cycle", Some("graph.edges")),
            ],
            "rank 2 before rank 4, and no timing facet in the structural prefix"
        );

        let detailed = validate_detailed(&g);
        assert_eq!(
            issue_pairs(&detailed),
            vec![
                (
                    "channel-read-undeclared",
                    Some("graph.nodes.blocked.inputs[0]")
                ),
                ("graph-cycle", Some("graph.edges")),
                ("start-anchor-non-completion", Some("graph.edges[0]")),
            ],
            "the full pass is the structural prefix followed by the timing facet"
        );
        assert_eq!(detailed[..structure.len()], structure[..]);

        let messages = validate_structure(&g);
        assert!(
            messages[0].0.starts_with("graph-cycle"),
            "the flat message view keeps collection order, where the cycle comes first: {messages:?}"
        );
        assert!(
            messages
                .iter()
                .any(|error| error.0.contains("\"blocked\" can never fire")),
            "the undeclared-gate node is still reported in the flat message view"
        );
        assert!(
            structure
                .iter()
                .all(|issue| issue.code != "node-never-fireable"),
            "but it has no detailed issue, because the undeclared read is the finding"
        );
    }

    /// A reachable two-node cycle, a node gated on an undeclared channel, and a
    /// start-anchored `START` edge: structural findings at ranks 2 and 4 (the
    /// cycle is collected first but ranked after the undeclared read), a
    /// `node-never-fireable` finding with no detailed issue, and one timing
    /// finding that only the full detailed pass reports.
    fn cycle_undeclared_gate_and_start_anchor() -> GraphRecord {
        graph(json!({
            "state": {"good": {"type":"messages","reducer":"add_messages"}},
            "nodes": {
                "a": {"kind":"llm","output":"good"},
                "b": {"kind":"llm","output":"good"},
                "blocked": {"kind":"llm","output":"good","inputs":[{"channel":"missing","count":1}]}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"a",
                 "delay_after_predecessor_start_us": 1.0},
                {"edge_type":"static","source":"a","target":"b"},
                {"edge_type":"static","source":"b","target":"a"},
                {"edge_type":"static","source":"START","target":"blocked"}
            ]
        }))
    }

    /// One structural pass yields exactly what the two single-view functions
    /// yield separately, so a caller that caches both from it cannot disagree
    /// with either.
    #[test]
    fn structure_with_issues_is_both_single_view_passes() {
        let g = cycle_undeclared_gate_and_start_anchor();
        let (errors, issues) = validate_structure_with_issues(&g);
        assert_eq!(errors, validate_structure(&g));
        assert_eq!(issues, validate_structure_detailed(&g));
        assert_eq!(errors.len(), 3, "cycle, undeclared read, never-fireable");
        assert_eq!(issues.len(), 2, "never-fireable has no detailed issue");
    }

    /// An unreachable node must not be admitted to the fireable set, even when a
    /// fireable producer satisfies its channels.
    ///
    /// If it were admitted it would count as a fireable producer itself and
    /// suppress the `NodeNeverFireable` finding its reachable consumer is owed —
    /// a validation finding silently disappearing, which is worse than the
    /// whole-graph rescan this worklist replaced.
    #[test]
    fn an_unreachable_reader_of_a_fireable_channel_does_not_suppress_a_finding() {
        // START -> x (outputs c, no inputs)
        // START -> n (requires d:1)
        // r (requires c:1, outputs d) has NO edge from START.
        let g = graph(json!({
            "state": {
                "c": {"type":"messages","reducer":"add_messages"},
                "d": {"type":"messages","reducer":"add_messages"}
            },
            "nodes": {
                "x": {"kind":"llm","output":"c"},
                "n": {"kind":"llm","output":"d","inputs":[{"channel":"d","count":1}]},
                "r": {"kind":"llm","output":"d","inputs":[{"channel":"c","count":1}]}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"x"},
                {"edge_type":"static","source":"START","target":"n"}
            ]
        }));

        let issues = validate_detailed(&g);
        let pairs = issue_pairs(&issues);

        // `r` is unreachable and must be reported as such.
        assert!(
            pairs
                .iter()
                .any(|(code, loc)| *code == "node-unreachable" && *loc == Some("graph.nodes.r")),
            "r must be reported unreachable, got {pairs:?}"
        );
        // `n` reads `d`, whose only producer is the unreachable `r`, so `n` can
        // never fire. Admitting `r` would erase this finding.
        assert!(
            pairs
                .iter()
                .any(|(code, loc)| *code == "node-never-fireable" && *loc == Some("graph.nodes.n")),
            "n must be reported never-fireable; admitting the unreachable r erased it: {pairs:?}"
        );
    }

    #[test]
    fn deep_chain_reaches_the_fireable_fixpoint_and_reports_only_true_blockers() {
        // A chain admits one node per admission wave, so it is the case a
        // whole-graph rescan handles worst. Every node must still be admitted,
        // and the only reported blocker must be the node whose input channel
        // has no producer at all.
        const CHAIN: usize = 64;
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        for index in 0..CHAIN {
            let channel = format!("c{index}");
            state.insert(channel.clone(), json!({"type": "text"}));
            let inputs = if index == 0 {
                json!([])
            } else {
                json!([{"channel": format!("c{}", index - 1), "count": 1}])
            };
            nodes.insert(
                format!("n{index}"),
                json!({"kind": "llm", "output": channel, "inputs": inputs}),
            );
            let source = if index == 0 {
                "START".to_string()
            } else {
                format!("n{}", index - 1)
            };
            edges.push(json!({
                "edge_type": "static",
                "source": source,
                "target": format!("n{index}"),
            }));
        }
        state.insert("orphan_in".into(), json!({"type": "text"}));
        state.insert("orphan_out".into(), json!({"type": "text"}));
        nodes.insert(
            "orphan".into(),
            json!({
                "kind": "llm",
                "output": "orphan_out",
                "inputs": [{"channel": "orphan_in", "count": 1}],
            }),
        );
        edges.push(json!({"edge_type": "static", "source": "START", "target": "orphan"}));

        let g = graph(json!({"state": state, "nodes": nodes, "edges": edges}));
        assert_eq!(
            validate(&g)
                .into_iter()
                .map(|error| error.0)
                .collect::<Vec<_>>(),
            vec![
                "node \"orphan\" can never fire: input channel \"orphan_in\" needs 1 \
                 producer(s) but only 0 producer(s) exist"
            ],
        );
    }

    #[test]
    fn detailed_distinguishes_input_and_splice_read_locations() {
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let store = crate::segment_store::LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let mut g = graph(json!({
            "state": {"output": {"type":"messages","reducer":"add_messages"}},
            "nodes": {
                "reader": {
                    "output":"output",
                    "inputs":[{"channel":"missing_input","count":1}],
                    "program": program
                }
            },
            "edges": [{"edge_type":"static","source":"START","target":"reader"}]
        }));
        g.programs = programs.finish();
        g.program_channels = std::sync::Arc::new(vec!["missing_splice".into()]);

        assert_eq!(
            issue_pairs(
                &validate_detailed(&g)
                    .into_iter()
                    .filter(|issue| issue.code == "channel-read-undeclared")
                    .collect::<Vec<_>>(),
            ),
            vec![
                (
                    "channel-read-undeclared",
                    Some("graph.nodes.reader.inputs[0]")
                ),
                (
                    "channel-read-undeclared",
                    Some("graph.nodes.reader.program.splices[0]")
                ),
            ],
        );
    }

    #[test]
    fn unused_output_splice_read_is_rejected() {
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let store = crate::segment_store::LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let mut g = graph(json!({
            "state": {
                "source_out": {"type":"text","reducer":"overwrite","unused_output":true},
                "reader_out": {"type":"text","reducer":"overwrite","unused_output":true}
            },
            "nodes": {
                "source": {"output":"source_out"},
                "reader": {"output":"reader_out","program": program}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"source"},
                {"edge_type":"static","source":"source","target":"reader"}
            ]
        }));
        g.programs = programs.finish();
        g.program_channels = std::sync::Arc::new(vec!["source_out".into()]);

        assert_eq!(
            issue_pairs(&validate_detailed(&g)),
            vec![(
                "unused-output-spliced",
                Some("graph.nodes.reader.program.splices[0]")
            )],
        );
    }

    #[test]
    fn unused_output_accumulating_reducer_is_rejected() {
        let g = graph(json!({
            "state": {
                "shared": {"type":"messages","reducer":"add_messages","unused_output":true}
            },
            "nodes": {
                "writer": {"output":"shared"}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"writer"}
            ]
        }));

        let issues = validate_detailed(&g);
        assert_eq!(
            issue_pairs(&issues),
            vec![("unused-output-reducer", Some("graph.state.shared.reducer"))],
        );
        assert_eq!(issues[0].context["reducer"], "add_messages");
        assert_eq!(ReducerName::Overwrite.to_string(), "overwrite");
        for reducer in [ReducerName::Overwrite, ReducerName::AddMessages] {
            assert_eq!(
                serde_json::to_value(reducer).unwrap(),
                json!(reducer.to_string())
            );
        }
        assert_eq!(
            validate(&g)[0].0,
            "channel \"shared\" is declared unused_output but uses reducer add_messages; \
             only overwrite channels can be proven unread"
        );
    }

    #[test]
    fn unused_output_with_gating_inputs_only_is_accepted() {
        // The native recorded-trace shape: a unique overwrite output channel per
        // node, referenced by successors only as a count-gated input (arrival
        // readiness, never a payload read).
        let g = graph(json!({
            "state": {
                "a_out": {"type":"text","reducer":"overwrite","unused_output":true},
                "b_out": {"type":"text","reducer":"overwrite","unused_output":true}
            },
            "nodes": {
                "a": {"output":"a_out"},
                "b": {"output":"b_out","inputs":[{"channel":"a_out","count":1}]}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"a"},
                {"edge_type":"static","source":"a","target":"b"}
            ]
        }));

        assert_eq!(validate(&g), Vec::<ValidationError>::new());
        assert_eq!(validate_detailed(&g), Vec::<GraphValidationIssue>::new());
    }

    #[test]
    fn flat_and_detailed_share_messages_for_common_findings() {
        let g = graph(json!({
            "state": {
                "blocked_input": {"type":"messages","reducer":"add_messages"},
                "good": {"type":"messages","reducer":"add_messages"}
            },
            "nodes": {
                "blocked": {"kind":"llm","output":"good","inputs":[{"channel":"blocked_input","count":1}]},
                "writer": {"kind":"llm","output":"missing_write"}
            },
            "edges": [
                {"edge_type":"static","source":"ghost_source","target":"writer"},
                {"edge_type":"static","source":"START","target":"writer"},
                {"edge_type":"static","source":"START","target":"blocked"}
            ]
        }));

        assert_eq!(
            validate(&g)
                .into_iter()
                .map(|error| error.0)
                .collect::<Vec<_>>(),
            validate_detailed(&g)
                .into_iter()
                .map(|issue| issue.message)
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn detailed_reports_stable_code_locations_and_context() {
        let g = graph(json!({
            "state": {
                "blocked_input": {"type":"messages","reducer":"add_messages"},
                "good": {"type":"messages","reducer":"add_messages"}
            },
            "nodes": {
                "blocked": {"kind":"llm","output":"good","inputs":[{"channel":"blocked_input","count":1}]},
                "orphan": {"kind":"llm","output":"good"},
                "reader": {"kind":"llm","output":"good","inputs":[{"channel":"missing_read","count":1}]},
                "writer": {"kind":"llm","output":"missing_write"}
            },
            "edges": [
                {"edge_type":"static","source":"ghost_source","target":"writer"},
                {"edge_type":"static","source":"START","target":"ghost_target"},
                {"edge_type":"static","source":"START","target":"writer"},
                {"edge_type":"static","source":"START","target":"reader"},
                {"edge_type":"static","source":"START","target":"blocked"}
            ]
        }));

        let issues = validate_detailed(&g);
        assert_eq!(
            issue_pairs(&issues),
            vec![
                ("edge-source-unknown", Some("graph.edges[0].source")),
                ("edge-target-unknown", Some("graph.edges[1].target")),
                (
                    "channel-write-undeclared",
                    Some("graph.nodes.writer.output")
                ),
                (
                    "channel-read-undeclared",
                    Some("graph.nodes.reader.inputs[0]")
                ),
                ("node-unreachable", Some("graph.nodes.orphan")),
                ("node-never-fireable", Some("graph.nodes.blocked")),
            ],
        );

        let expected_contexts = [
            [
                ("edge_index", "0"),
                ("source", "ghost_source"),
                ("target", "writer"),
            ]
            .as_slice(),
            [
                ("edge_index", "1"),
                ("source", "START"),
                ("target", "ghost_target"),
            ]
            .as_slice(),
            [("channel", "missing_write"), ("node_id", "writer")].as_slice(),
            [("channel", "missing_read"), ("node_id", "reader")].as_slice(),
            [("node_id", "orphan")].as_slice(),
            [
                ("all_producers", "0"),
                ("channel", "blocked_input"),
                ("fireable_producers", "0"),
                ("needed", "1"),
                ("node_id", "blocked"),
            ]
            .as_slice(),
        ];
        for (issue, expected_context) in issues.iter().zip(expected_contexts) {
            assert!(!issue.message.is_empty() && issue.message.len() <= 512);
            assert_eq!(
                issue
                    .context
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.as_str()))
                    .collect::<Vec<_>>(),
                expected_context,
            );
        }
    }

    #[test]
    fn current_turn_scope_rejects_dynamic_own_items_structurally() {
        use crate::model::exchange::endpoint::Handle;
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let store = crate::segment_store::LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let mut graph = graph(json!({
            "state":{"reply":{}},
            "nodes":{"call":{"output":"reply","program":program,"current_turn_messages":[Handle::from_parts(0,0)]}},
            "edges":[{"source":"START","target":"call"}]
        }));
        graph.programs = programs.finish();
        graph.program_channels = std::sync::Arc::new(vec!["reply".into()]);
        let issues = validate_detailed(&graph);
        assert!(
            issues
                .iter()
                .any(|issue| issue.code == "invalid-current-turn-messages"
                    && issue.location.as_deref() == Some("graph.nodes.call.current_turn_messages"))
        );
        let node = graph.nodes["call"].as_llm().unwrap();
        assert!(validate_current_turn_messages(node, &graph.programs, &store).is_err());
    }

    #[test]
    fn an_unknown_prompt_identity_is_not_treated_as_an_empty_prompt() {
        let g = graph(json!({
            "state":{"reply":{}}, "nodes":{"call":{"output":"reply", "program":0}},
            "edges":[{"source":"START", "target":"call"}]
        }));
        assert!(
            validate_detailed(&g)
                .iter()
                .any(|issue| issue.code == "invalid-prompt-program"
                    && issue.location.as_deref() == Some("graph.nodes.call.program"))
        );
        assert!(!validate(&g).is_empty());
    }

    #[test]
    fn accepts_a_valid_chain() {
        let g = graph(json!({
            "state": {"a": {"type":"messages","reducer":"add_messages"},
                      "b": {"type":"messages","reducer":"add_messages"}},
            "nodes": {
                "n0": {"kind":"llm","output":"a"},
                "n1": {"kind":"llm","output":"b","inputs":[{"channel":"a","count":1}]}},
            "edges": [
                {"edge_type":"static","source":"START","target":"n0"},
                {"edge_type":"static","source":"n0","target":"n1"},
                {"edge_type":"static","source":"n1","target":"END"}]
        }));
        assert!(validate(&g).is_empty());
    }

    #[test]
    fn rejects_non_completion_start_anchors() {
        for timing in [
            "\"delay_after_predecessor_start_us\":5.0",
            "\"delay_after_predecessor_first_token_us\":5.0",
        ] {
            let graph: GraphRecord = serde_json::from_str(&format!(
                r#"{{"nodes":{{"n":{{"kind":"llm","output":"out"}}}},"edges":[{{"edge_type":"static","source":"START","target":"n",{timing}}}]}}"#
            ))
            .expect("valid graph");
            assert!(!validate(&graph).is_empty(), "{timing}");
        }
    }

    #[test]
    fn rejects_non_finite_static_edge_timing() {
        for field in [
            "delay_after_predecessor_us",
            "min_start_delay_us",
            "delay_after_predecessor_start_us",
            "delay_after_predecessor_first_token_us",
        ] {
            let mut graph = graph(
                json!({"state": {"out": {}}, "nodes": {"n": {"output": "out"}}, "edges": [{"source": "START", "target": "n"}]}),
            );
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                match field {
                    "delay_after_predecessor_us" => {
                        graph.edges[0].delay_after_predecessor_us = Some(value)
                    }
                    "min_start_delay_us" => graph.edges[0].min_start_delay_us = Some(value),
                    "delay_after_predecessor_start_us" => {
                        graph.edges[0].delay_after_predecessor_start_us = Some(value)
                    }
                    "delay_after_predecessor_first_token_us" => {
                        graph.edges[0].delay_after_predecessor_first_token_us = Some(value)
                    }
                    _ => panic!("unexpected test case"),
                }
                assert!(validate_detailed(&graph).iter().any(|issue| issue.code
                    == "non-finite-timing"
                    && issue.message.contains(field)));
            }
        }
    }

    #[test]
    fn rejects_non_finite_llm_node_timing() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut graph = graph(
                json!({"state": {"out": {}}, "nodes": {"n": {"output": "out"}}, "edges": [{"source": "START", "target": "n"}]}),
            );
            let Some(crate::model::graph::model::ExecutableGraphNode::Llm(node)) =
                Arc::make_mut(&mut graph.nodes).get_mut("n")
            else {
                panic!("fixture node must be LLM");
            };
            node.min_start_delay_us = Some(value);
            let issue = validate_detailed(&graph)
                .into_iter()
                .find(|issue| issue.code == "non-finite-timing")
                .expect("non-finite node timing issue");
            assert_eq!(issue.location.as_deref(), Some("graph.nodes.n"));
            assert!(issue.message.contains("min_start_delay_us must be finite"));
        }
    }

    #[test]
    fn out_of_range_graph_timing_is_structural_issue() {
        let mut graph = graph(json!({
            "state": {"out": {}},
            "nodes": {"n": {"output": "out"}},
            "edges": [{"source": "START", "target": "n"}]
        }));
        graph.edges[0].delay_after_predecessor_us = Some(1.0e308);
        let issue = validate_detailed(&graph)
            .into_iter()
            .find(|issue| issue.code == "out-of-range-timing")
            .expect("out-of-range edge timing issue");
        assert!(issue.message.contains("delay_after_predecessor_us"));
    }

    #[test]
    fn flags_the_exotic_breakages() {
        // dangling edge target
        assert!(!validate(&graph(json!({
            "state":{}, "nodes":{}, "edges":[{"edge_type":"static","source":"START","target":"ghost"}]
        }))).is_empty());
        // self-dependency
        assert!(
            validate(&graph(json!({
                "state":{"a":{"type":"messages","reducer":"add_messages"}},
                "nodes":{"n0":{"kind":"llm","output":"a","inputs":[{"channel":"a","count":1}]}},
                "edges":[{"edge_type":"static","source":"START","target":"n0"}]
            })))
            .iter()
            .any(|e| e.0.contains("self-deadlock"))
        );
        // unreachable producer
        assert!(validate(&graph(json!({
            "state":{"c":{"type":"messages","reducer":"add_messages"},"z":{"type":"messages","reducer":"add_messages"}},
            "nodes":{"producer":{"kind":"llm","output":"c"},
                     "reader":{"kind":"llm","output":"z","inputs":[{"channel":"c","count":1}]}},
            "edges":[{"edge_type":"static","source":"START","target":"reader"}]
        }))).iter().any(|e| e.0.contains("unreachable")));
        // count exceeds producers
        assert!(validate(&graph(json!({
            "state":{"c":{"type":"messages","reducer":"add_messages"},"z":{"type":"messages","reducer":"add_messages"}},
            "nodes":{"p0":{"kind":"llm","output":"c"},
                     "j":{"kind":"llm","output":"z","inputs":[{"channel":"c","count":2}]}},
            "edges":[{"edge_type":"static","source":"START","target":"p0"},
                     {"edge_type":"static","source":"START","target":"j"}]
        }))).iter().any(|e| e.0.contains("needs 2 producer")));
    }

    /// One declared `messages` channel spec, as the authored sources spell it.
    fn spec() -> serde_json::Value {
        json!({"type": "messages", "reducer": "add_messages"})
    }

    /// A deep chain: `n_i` gates on `n_{i-1}`'s output, so the fireable
    /// fixpoint admits exactly one node per wave.
    fn chain_graph(n: usize) -> GraphRecord {
        graph(chain_value(n, 1))
    }

    /// The chain with every gate needing two arrivals from a channel only one
    /// node writes, so every node after the first is never fireable: the graph
    /// carries `n - 1` `node-never-fireable` findings and runs the
    /// per-requirement body of the `NodeNeverFireable` pass for each of them.
    /// A graph with findings is the case `graph validate` exists for.
    fn never_fireable_chain_graph(n: usize) -> GraphRecord {
        graph(chain_value(n, 2))
    }

    /// The chain with every node after the first also splicing its
    /// predecessor's output into its prompt, so the per-node splice walk in
    /// `collect_findings` visits one splice per node after the first instead of
    /// none.
    fn splice_chain_graph(n: usize) -> GraphRecord {
        use crate::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let store = crate::segment_store::LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut value = chain_value(n, 1);
        for i in 1..n {
            let key = SpliceKey(u32::try_from(i - 1).expect("splice key fits in u32"));
            let program = programs
                .node(None, &[PromptItem::Splice(key)], 0, 0, &store)
                .unwrap();
            value["nodes"][format!("n_{i:06}").as_str()]["program"] = json!(program);
        }
        let mut g = graph(value);
        g.programs = programs.finish();
        g.program_channels = Arc::new((0..n).map(|i| format!("out_{i:06}")).collect());
        g
    }

    /// The authored chain: `n_i` needs `count` arrivals on `n_{i-1}`'s output.
    fn chain_value(n: usize, count: usize) -> serde_json::Value {
        assert!(n > 0, "a chain needs at least one node");
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        for i in 0..n {
            state.insert(format!("out_{i:06}"), spec());
            let mut node = json!({"kind": "llm", "output": format!("out_{i:06}")});
            if i > 0 {
                node["inputs"] = json!([{"channel": format!("out_{:06}", i - 1), "count": count}]);
            }
            nodes.insert(format!("n_{i:06}"), node);
        }
        edges.push(json!({"edge_type": "static", "source": "START", "target": "n_000000"}));
        for i in 1..n {
            edges.push(json!({
                "edge_type": "static",
                "source": format!("n_{:06}", i - 1),
                "target": format!("n_{i:06}")
            }));
        }
        edges.push(
            json!({"edge_type": "static", "source": format!("n_{:06}", n - 1), "target": "END"}),
        );
        json!({"state": state, "nodes": nodes, "edges": edges})
    }

    /// One root fanning out to `n` leaves, each reading the same channel. The
    /// `readers["root"]` vec is `n` long and every leaf is admitted in wave 2.
    fn fan_out_graph(n: usize) -> GraphRecord {
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = vec![json!({"edge_type": "static", "source": "START", "target": "root"})];
        state.insert("root".into(), spec());
        nodes.insert("root".into(), json!({"kind": "llm", "output": "root"}));
        for i in 0..n {
            state.insert(format!("leaf_{i:06}"), spec());
            nodes.insert(
                format!("leaf_{i:06}"),
                json!({
                    "kind": "llm",
                    "output": format!("leaf_{i:06}"),
                    "inputs": [{"channel": "root", "count": 1}]
                }),
            );
            edges.push(
                json!({"edge_type": "static", "source": "root", "target": format!("leaf_{i:06}")}),
            );
            edges.push(
                json!({"edge_type": "static", "source": format!("leaf_{i:06}"), "target": "END"}),
            );
        }
        graph(json!({"state": state, "nodes": nodes, "edges": edges}))
    }

    /// `n` independent producers fanning in to one consumer that requires every
    /// one of them: the consumer carries `n` input requirements.
    fn fan_in_graph(n: usize) -> GraphRecord {
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        let mut inputs = Vec::new();
        for i in 0..n {
            state.insert(format!("p_{i:06}"), spec());
            nodes.insert(
                format!("p_{i:06}"),
                json!({"kind": "llm", "output": format!("p_{i:06}")}),
            );
            edges.push(
                json!({"edge_type": "static", "source": "START", "target": format!("p_{i:06}")}),
            );
            edges.push(
                json!({"edge_type": "static", "source": format!("p_{i:06}"), "target": "con"}),
            );
            inputs.push(json!({"channel": format!("p_{i:06}"), "count": 1}));
        }
        state.insert("out".into(), spec());
        nodes.insert(
            "con".into(),
            json!({"kind": "llm", "output": "out", "inputs": inputs}),
        );
        edges.push(json!({"edge_type": "static", "source": "con", "target": "END"}));
        graph(json!({"state": state, "nodes": nodes, "edges": edges}))
    }

    /// `n` producers all writing the *same* channel, read by one consumer that
    /// requires all of them. `writers["c"]` is `n` long, so every
    /// `fireable_producers` call over that channel scans `n` entries.
    fn wide_same_channel_graph(n: usize) -> GraphRecord {
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        state.insert("c".into(), spec());
        state.insert("out".into(), spec());
        for i in 0..n {
            nodes.insert(format!("p_{i:06}"), json!({"kind": "llm", "output": "c"}));
            edges.push(
                json!({"edge_type": "static", "source": "START", "target": format!("p_{i:06}")}),
            );
            edges.push(
                json!({"edge_type": "static", "source": format!("p_{i:06}"), "target": "con"}),
            );
        }
        nodes.insert(
            "con".into(),
            json!({"kind": "llm", "output": "out", "inputs": [{"channel": "c", "count": n}]}),
        );
        edges.push(json!({"edge_type": "static", "source": "con", "target": "END"}));
        graph(json!({"state": state, "nodes": nodes, "edges": edges}))
    }

    /// `n` producers `a_i`, each gated on step `i` of a gate chain, all writing
    /// the same channel, read by one consumer that requires all of them.
    ///
    /// The gate ids *ascend* with the chain (`g_0 → g_1 → …`), and
    /// `collect_findings` seeds its worklist with every reachable node in id
    /// order, so every gate finds its predecessor already fireable during the
    /// seed pass. The producers then fire back to back and the consumer is
    /// popped exactly twice: once gated as a seed, once admitted. This shape is
    /// therefore linear and does not exercise per-producer re-evaluation; see
    /// `anti_aligned_incremental_fan_in_graph` for the shape that does.
    fn incremental_fan_in_graph(n: usize) -> GraphRecord {
        gated_fan_in_graph(n, |step| format!("g_{step:06}"))
    }

    /// `incremental_fan_in_graph` with the gate ids *descending* along the
    /// chain, so the seed pass admits only the chain's first gate and each
    /// later gate is admitted one worklist generation after its predecessor.
    ///
    /// Each generation fires one producer, which re-queues the consumer; the
    /// consumer is popped before the next producer fires, so `queued` has
    /// nothing to collapse: it only merges re-pushes made while the consumer is
    /// still pending. The consumer is therefore popped Θ(n) times, and every pop
    /// counts fireable producers over the whole `n`-long `writers["c"]` vec —
    /// Θ(n²) with the `queued` dedup intact. This is the re-evaluation
    /// quadratic the aligned shape cannot show.
    fn anti_aligned_incremental_fan_in_graph(n: usize) -> GraphRecord {
        gated_fan_in_graph(n, |step| format!("g_{:06}", n - 1 - step))
    }

    /// The gated fan-in behind `incremental_fan_in_graph` and
    /// `anti_aligned_incremental_fan_in_graph`; `gate_id(step)` names the
    /// gate at chain position `step`.
    fn gated_fan_in_graph(n: usize, gate_id: impl Fn(usize) -> String) -> GraphRecord {
        let mut state = serde_json::Map::new();
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        state.insert("c".into(), spec());
        state.insert("out".into(), spec());
        for i in 0..n {
            state.insert(format!("s_{i:06}"), spec());
            let mut gate = json!({"kind": "llm", "output": format!("s_{i:06}")});
            if i > 0 {
                gate["inputs"] = json!([{"channel": format!("s_{:06}", i - 1), "count": 1}]);
                edges.push(json!({
                    "edge_type": "static",
                    "source": gate_id(i - 1),
                    "target": gate_id(i)
                }));
            }
            nodes.insert(gate_id(i), gate);
            edges.push(json!({"edge_type": "static", "source": "START", "target": gate_id(i)}));
            nodes.insert(
                format!("a_{i:06}"),
                json!({
                    "kind": "llm",
                    "output": "c",
                    "inputs": [{"channel": format!("s_{i:06}"), "count": 1}]
                }),
            );
            edges.push(
                json!({"edge_type": "static", "source": gate_id(i), "target": format!("a_{i:06}")}),
            );
            edges.push(
                json!({"edge_type": "static", "source": format!("a_{i:06}"), "target": "con"}),
            );
        }
        nodes.insert(
            "con".into(),
            json!({"kind": "llm", "output": "out", "inputs": [{"channel": "c", "count": n}]}),
        );
        edges.push(json!({"edge_type": "static", "source": "con", "target": "END"}));
        graph(json!({"state": state, "nodes": nodes, "edges": edges}))
    }

    /// Every cost-instrument shape at size `n`, with the number of
    /// `node-never-fireable` findings it is built to carry. Every other shape
    /// is built to validate clean.
    fn cost_shapes(n: usize) -> Vec<(&'static str, GraphRecord, usize)> {
        vec![
            ("chain", chain_graph(n), 0),
            ("splice_chain", splice_chain_graph(n), 0),
            ("never_fireable", never_fireable_chain_graph(n), n - 1),
            ("fan_out", fan_out_graph(n), 0),
            ("fan_in", fan_in_graph(n), 0),
            ("wide_same_channel", wide_same_channel_graph(n), 0),
            ("incremental_fan_in", incremental_fan_in_graph(n), 0),
            (
                "anti_aligned_incremental_fan_in",
                anti_aligned_incremental_fan_in_graph(n),
                0,
            ),
        ]
    }

    /// Fail unless `graph` reports exactly `never_fireable` issues, all of them
    /// `node-never-fireable`. Every measured layer has a cheaper early exit on
    /// an invalid graph, so a shape that silently stopped validating as built
    /// would otherwise publish the cost of that exit as a better number.
    fn assert_shape_findings(name: &str, graph: &GraphRecord, never_fireable: usize) {
        let issues = validate_detailed(graph);
        assert!(
            issues.len() == never_fireable
                && issues
                    .iter()
                    .all(|issue| issue.code == "node-never-fireable"),
            "{name}: expected exactly {never_fireable} node-never-fireable issue(s), got {:?}",
            issue_pairs(&issues)
        );
    }

    /// Fail unless the `splice_chain` fixture's programs resolve one splice per
    /// node after the first, each naming its predecessor's output channel.
    ///
    /// The finding pin alone cannot observe this path: the fixture is built to
    /// validate clean, so dropping the attachment loop or replacing the splice
    /// item still leaves a valid splice-free chain that reports zero findings.
    /// Asserting a nonempty arena would not help either, because a splice-free
    /// chain has programs too. Only resolving the splices proves the instrument
    /// still measures the per-node splice walk it names.
    fn assert_splice_chain_retains_predecessor_splices(graph: &GraphRecord) {
        let mut resolved: Vec<String> = Vec::new();
        for node in graph.nodes.values() {
            let Some(llm) = node.as_llm() else {
                continue;
            };
            resolved.extend(
                llm.splice_channels(graph)
                    .expect("the splice fixture's programs and channel keys resolve")
                    .map(str::to_owned),
            );
        }
        resolved.sort_unstable();
        let expected: Vec<String> = (0..graph.nodes.len().saturating_sub(1))
            .map(|i| format!("out_{i:06}"))
            .collect();
        assert_eq!(
            resolved, expected,
            "splice_chain: expected every node after the first to resolve its predecessor's splice"
        );
    }

    /// How many times the fastest kept sample a sample may take before it is
    /// treated as a clock or scheduler artefact rather than a call cost.
    /// `elapsed` only reports a *backwards* step as an error; a forward one (an
    /// NTP correction, a VM resume) leaves a large positive duration that would
    /// otherwise be published as a real measurement, and a descheduled thread
    /// has the same shape.
    const OUTLIER_FACTOR: u32 = 20;

    /// Median of the kept samples with the slowest/fastest ratio beside it, so a
    /// co-tenant trend that moved every sample in one direction is visible
    /// instead of hidden by the median's robustness.
    ///
    /// A sample more than `OUTLIER_FACTOR` times the fastest kept sample is
    /// dropped: that is the forward half of the same guard as the backwards
    /// clock-step drop below. Too few kept samples fail the run rather than
    /// publish a median of noise.
    fn median_and_spread(mut samples: Vec<std::time::Duration>) -> (std::time::Duration, f64) {
        let fastest = samples.iter().min().copied().unwrap_or_default();
        let ceiling = fastest
            .checked_mul(OUTLIER_FACTOR)
            .unwrap_or(std::time::Duration::MAX);
        let kept = samples.len();
        samples.retain(|sample| *sample <= ceiling);
        assert!(
            samples.len() >= 5,
            "{} of 9 samples were dropped ({} wall-clock steps backwards, {} over {OUTLIER_FACTOR}x \
             the fastest sample); rerun on an idle host",
            9 - samples.len(),
            9 - kept,
            kept - samples.len()
        );
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        let slowest = samples[samples.len() - 1];
        let spread = if fastest.is_zero() {
            1.0
        } else {
            slowest.as_secs_f64() / fastest.as_secs_f64()
        };
        (median, spread)
    }

    fn median_validate_cost(graph: &GraphRecord) -> (std::time::Duration, f64) {
        // Warm the allocator and the branch predictor before timing.
        std::hint::black_box(validate_detailed(graph));
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            // `SystemTime`, not `Instant`: this instrument measures real elapsed
            // cost rather than a correctness wait. The policy gate's
            // `Instant::now` ratchet does not license `SystemTime`; a
            // measurement of real cost is the reason for it.
            let start = std::time::SystemTime::now();
            std::hint::black_box(validate_detailed(graph));
            // `elapsed` fails when the wall clock stepped backwards during the
            // call. Drop that sample: recording it as zero would make a failed
            // clock indistinguishable from an instant call.
            if let Ok(elapsed) = start.elapsed() {
                samples.push(elapsed);
            }
        }
        median_and_spread(samples)
    }

    /// The instrument's shapes carry exactly the findings they are built to
    /// carry, so the ignored instrument below measures the path it names. The
    /// `splice_chain` row additionally resolves its splices: a clean splice-free
    /// chain would satisfy the finding pin while measuring no splice walk.
    #[test]
    fn cost_instrument_shapes_report_exactly_their_built_findings() {
        for (name, graph, never_fireable) in cost_shapes(8) {
            assert_shape_findings(name, &graph, never_fireable);
            if name == "splice_chain" {
                assert_splice_chain_retains_predecessor_splices(&graph);
            }
        }
    }

    /// Cost instrument for `collect_findings`, the whole-graph structural walk
    /// behind `validate_detailed`, `validate` and `validate_structure`. Ignored
    /// so it costs CI nothing; run with `--ignored --nocapture`.
    ///
    /// Its payers: `graph validate`, `explain` and `visualize`, once per plan
    /// through the engine `validate_detailed` in `inspect_plan`; the conditional
    /// fold, through its cached `validate_structure` and, when exactly one
    /// finding remains, a `validate_detailed` retention check; the recorded-trace
    /// adapter's `validate_recorded_graph` (`validate`) and the Weka-trace
    /// adapter's post-assembly `validate_detailed`; the generated-agent input
    /// adapter's `finish_graph` and the `otel_genai` input adapter, each calling
    /// `validate` once per generated graph; and the engine `validate` behind
    /// `run_trace`, which has no production caller. The
    /// execution admission gate (`validate_lowered_bundle`) does not pay it: it
    /// refuses through `first_refused_issue`, which walks only the cycle and
    /// timing facets.
    ///
    /// A wide graph exercises different maps in `collect_findings` — `readers`
    /// and `writers` are per channel — so the shapes are measured side by side.
    /// `splice_chain` adds the per-node splice walk and `never_fireable`
    /// the per-requirement `NodeNeverFireable` body, both of which a clean
    /// splice-free graph never enters. The shapes differ in node and edge
    /// count at the same `n`, so each row prints both; compare growth along a
    /// shape, not rows across shapes. `anti_aligned_incremental_fan_in` is
    /// expected to grow quadratically (see its builder); every row asserts its
    /// findings before it is timed. That row is why this instrument dominates
    /// its own runtime at n = 10 000: the consumer is popped Θ(n) times, each
    /// pop scans the n-long `writers["c"]`, and the row is timed 10 times (1
    /// warm-up + 9 samples) in a debug build.
    ///
    /// Load: each sample is a single call, so these numbers are load-sensitive.
    /// Every median prints the slowest/fastest ratio beside it; a spread much
    /// above ~1.3 means the host moved during the run and the row should be
    /// re-taken.
    #[test]
    #[ignore = "measurement instrument"]
    fn per_call_validation_cost_by_shape() {
        for n in [100usize, 1_000, 10_000] {
            for (name, graph, never_fireable) in cost_shapes(n) {
                assert_shape_findings(name, &graph, never_fireable);
                let (median, spread) = median_validate_cost(&graph);
                println!(
                    "shape={name:<32} n={n:>6} nodes={:>6} edges={:>6} model_validate_detailed {median:>12?} spread={spread:>5.2}x",
                    graph.nodes.len(),
                    graph.edges.len(),
                );
            }
        }
    }

    #[test]
    fn catches_mutual_gate_cycle() {
        // n0 gates on c1 (only n1 writes it); n1 gates on c0 (only n0 writes it).
        // Both reachable from START, but neither can ever fire — a dependency
        // cycle the fixpoint catches.
        let g = graph(json!({
            "state":{"c0":{"type":"messages","reducer":"add_messages"},
                     "c1":{"type":"messages","reducer":"add_messages"}},
            "nodes":{
                "n0":{"kind":"llm","output":"c0","inputs":[{"channel":"c1","count":1}]},
                "n1":{"kind":"llm","output":"c1","inputs":[{"channel":"c0","count":1}]}},
            "edges":[{"edge_type":"static","source":"START","target":"n0"},
                     {"edge_type":"static","source":"START","target":"n1"}]
        }));
        let errs = validate(&g);
        assert!(
            errs.iter()
                .any(|e| e.0.contains("can never fire") && e.0.contains("cycle")),
            "expected a dependency-cycle deadlock, got {errs:?}"
        );
    }

    /// The execution boundary's refusal set, as `input.rs` names it.
    const EXECUTION_REFUSALS: [&str; 3] =
        ["graph-cycle", "non-finite-timing", "out-of-range-timing"];
    /// The inspection boundary's refusal set, as `input.rs` names it.
    const INSPECTION_REFUSALS: [&str; 2] = ["non-finite-timing", "out-of-range-timing"];

    /// Every graph a refusal boundary can be handed, valid or not.
    fn refusal_fixtures() -> Vec<(&'static str, GraphRecord)> {
        let mut non_finite_edge = graph(json!({
            "state":{"c":{"type":"messages","reducer":"add_messages"}},
            "nodes":{"n":{"kind":"llm","output":"c"}},
            "edges":[{"edge_type":"static","source":"START","target":"n"}]
        }));
        non_finite_edge.edges[0].delay_after_predecessor_us = Some(f64::NAN);

        let mut out_of_range_node = graph(json!({
            "state":{"c":{"type":"messages","reducer":"add_messages"}},
            "nodes":{"n":{"kind":"llm","output":"c"}},
            "edges":[{"edge_type":"static","source":"START","target":"n"}]
        }));
        let Some(ExecutableGraphNode::Llm(node)) =
            Arc::make_mut(&mut out_of_range_node.nodes).get_mut("n")
        else {
            panic!("the fixture declares one LLM node")
        };
        // Finite, non-negative, and outside the scheduler's signed-nanosecond
        // domain: exactly the case a finite-only bound would let through.
        node.min_start_delay_us = Some(1.0e300);

        vec![
            (
                "clean",
                graph(json!({
                    "state":{"c":{"type":"messages","reducer":"add_messages"}},
                    "nodes":{"n":{"kind":"llm","output":"c"}},
                    "edges":[{"edge_type":"static","source":"START","target":"n"},
                             {"edge_type":"static","source":"n","target":"END"}]
                })),
            ),
            (
                "cycle",
                graph(json!({
                    "state":{"a":{"type":"messages","reducer":"add_messages"},
                             "b":{"type":"messages","reducer":"add_messages"}},
                    "nodes":{"a":{"kind":"llm","output":"a"},
                             "b":{"kind":"llm","output":"b"}},
                    "edges":[{"edge_type":"static","source":"START","target":"a"},
                             {"edge_type":"static","source":"a","target":"b"},
                             {"edge_type":"static","source":"b","target":"a"}]
                })),
            ),
            ("non-finite edge delay", non_finite_edge),
            ("out-of-range node delay", out_of_range_node),
            (
                "start-anchor only",
                graph(json!({
                    "state":{"c":{"type":"messages","reducer":"add_messages"}},
                    "nodes":{"n":{"kind":"llm","output":"c"}},
                    "edges":[{"edge_type":"static","source":"START","target":"n",
                              "delay_after_predecessor_start_us": 1.0}]
                })),
            ),
            (
                "unreachable and never-fireable",
                graph(json!({
                    "state":{"c":{"type":"messages","reducer":"add_messages"},
                             "z":{"type":"messages","reducer":"add_messages"}},
                    "nodes":{"producer":{"kind":"llm","output":"c"},
                             "reader":{"kind":"llm","output":"z",
                                       "inputs":[{"channel":"c","count":1}]}},
                    "edges":[{"edge_type":"static","source":"START","target":"reader"}]
                })),
            ),
        ]
    }

    /// `first_refused_issue` must return exactly the message a caller's `find`
    /// over `validate_detailed` would, for both boundary refusal sets. This is
    /// the equivalence the cost reduction rests on: the boundary keeps only a
    /// few codes, so walking only their facets cannot change a refusal.
    #[test]
    fn first_refused_issue_matches_the_detailed_find_for_every_refusal_set() {
        for (name, g) in refusal_fixtures() {
            let detailed = validate_detailed(&g);
            for codes in [
                EXECUTION_REFUSALS.as_slice(),
                INSPECTION_REFUSALS.as_slice(),
            ] {
                let expected = detailed
                    .iter()
                    .find(|issue| codes.contains(&issue.code.as_str()))
                    .map(|issue| issue.message.clone());
                let actual = first_refused_issue(&g, codes).map(|issue| issue.message);
                assert_eq!(actual, expected, "fixture {name:?}, codes {codes:?}");
            }
        }
    }

    /// The structural and program facets the boundary discards must not be able
    /// to change its decision: a graph whose only findings are unreachable or
    /// never-fireable nodes is accepted, exactly as before.
    #[test]
    fn first_refused_issue_ignores_findings_outside_the_refusal_set() {
        let g = graph(json!({
            "state":{"c":{"type":"messages","reducer":"add_messages"},
                     "z":{"type":"messages","reducer":"add_messages"}},
            "nodes":{"producer":{"kind":"llm","output":"c"},
                     "reader":{"kind":"llm","output":"z",
                               "inputs":[{"channel":"c","count":1}]}},
            "edges":[{"edge_type":"static","source":"START","target":"reader"}]
        }));
        assert!(
            !validate_detailed(&g).is_empty(),
            "the fixture must carry findings the boundary discards"
        );
        assert!(first_refused_issue(&g, &EXECUTION_REFUSALS).is_none());
        assert!(first_refused_issue(&g, &INSPECTION_REFUSALS).is_none());
    }

    /// The pre-flattening search, kept as the reference the indexed search must
    /// match. It is the sorted-key `BTreeMap` adjacency the flat search
    /// replaced, so agreement is checked against the behavior that shipped, not
    /// against a restatement of the new algorithm.
    fn reference_find_graph_cycle<'a>(
        node_ids: &BTreeSet<&'a str>,
        edges: &[(&'a str, &'a str)],
    ) -> Option<Vec<String>> {
        let mut adjacent = BTreeMap::<&'a str, Vec<&'a str>>::new();
        for (source, target) in edges {
            if node_ids.contains(source) && node_ids.contains(target) {
                adjacent.entry(*source).or_default().push(*target);
            }
        }
        for targets in adjacent.values_mut() {
            targets.sort_unstable();
            targets.dedup();
        }
        let mut state = BTreeMap::<&'a str, u8>::new();
        for node in node_ids {
            if state.contains_key(node) {
                continue;
            }
            let mut stack = vec![(*node, 0_usize)];
            let mut positions = BTreeMap::from([(*node, 0_usize)]);
            state.insert(*node, 1);
            while let Some((current, target_index)) = stack.last_mut() {
                let targets = adjacent
                    .get(*current)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                if *target_index == targets.len() {
                    let (completed, _) = stack.pop()?;
                    positions.remove(completed);
                    state.insert(completed, 2);
                    continue;
                }
                let target = targets[*target_index];
                *target_index += 1;
                match state.get(target).copied().unwrap_or_default() {
                    1 => {
                        let start = positions[target];
                        let mut cycle = stack[start..]
                            .iter()
                            .map(|(node, _)| (*node).to_string())
                            .collect::<Vec<_>>();
                        cycle.push(target.to_string());
                        return Some(cycle);
                    }
                    2 => {}
                    _ => {
                        let position = stack.len();
                        positions.insert(target, position);
                        state.insert(target, 1);
                        stack.push((target, 0));
                    }
                }
            }
        }
        None
    }

    /// The indexed search must return exactly what the sorted-key adjacency
    /// returned, including the normalized cycle it picks when several exist and
    /// the cases a dense index could get wrong: a self-loop, a repeated edge
    /// that is not a cycle, an undeclared endpoint, a row whose edges arrive out
    /// of name order, and an empty graph.
    #[test]
    fn indexed_cycle_search_matches_the_sorted_key_adjacency() {
        /// Name, declared node ids, and edges for one case.
        type Case = (
            &'static str,
            Vec<&'static str>,
            Vec<(&'static str, &'static str)>,
        );
        let cases: Vec<Case> = vec![
            ("chain", vec!["a", "b", "c"], vec![("a", "b"), ("b", "c")]),
            ("two-cycle", vec!["a", "b"], vec![("a", "b"), ("b", "a")]),
            ("self-loop", vec!["a"], vec![("a", "a")]),
            (
                "duplicate-edge",
                vec!["a", "b"],
                vec![("a", "b"), ("a", "b")],
            ),
            (
                "undeclared-endpoint",
                vec!["a", "b"],
                vec![("a", "b"), ("b", "zzz"), ("zzz", "a")],
            ),
            (
                "diamond",
                vec!["a", "b", "c", "d"],
                vec![("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")],
            ),
            (
                "disjoint-cycle",
                vec!["a", "b", "c", "d"],
                vec![("a", "b"), ("c", "d"), ("d", "c")],
            ),
            (
                "cycle-with-tail",
                vec!["a", "b", "c", "d"],
                vec![("a", "b"), ("b", "c"), ("c", "b"), ("c", "d")],
            ),
            (
                "out-of-order-targets",
                vec!["a", "b", "c"],
                vec![("a", "c"), ("c", "a"), ("a", "b"), ("b", "a")],
            ),
            (
                "out-of-order-duplicate-edge",
                vec!["a", "b", "c"],
                vec![("a", "c"), ("c", "a"), ("a", "b"), ("a", "c"), ("b", "a")],
            ),
            ("empty", vec![], vec![]),
        ];
        for (name, ids, edges) in cases {
            let node_ids: BTreeSet<&str> = ids.iter().copied().collect();
            let expected = reference_find_graph_cycle(&node_ids, &edges);
            let actual = find_graph_cycle(&node_ids, edges.iter().copied());
            assert_eq!(actual, expected, "case {name:?}");
        }

        // Pin the normalized cycle itself, so a future change cannot agree with
        // the reference on "some cycle" while reporting a different one.
        let ids: BTreeSet<&str> = ["a", "b"].into_iter().collect();
        assert_eq!(
            find_graph_cycle(&ids, [("a", "b"), ("b", "a")]),
            Some(vec!["a".to_string(), "b".to_string(), "a".to_string()])
        );

        // A node with two outgoing edges presented out of name order: sorting
        // the row visits "b" before "c", so the reported cycle is a -> b -> a.
        // Without the per-row sort the row stays [c, b] and the search reports
        // a -> c -> a instead.
        let ids: BTreeSet<&str> = ["a", "b", "c"].into_iter().collect();
        assert_eq!(
            find_graph_cycle(&ids, [("a", "c"), ("c", "a"), ("a", "b"), ("b", "a")]),
            Some(vec!["a".to_string(), "b".to_string(), "a".to_string()])
        );
        // The same ordering guard with a repeated edge: unsorted, "c" is not
        // adjacent to its duplicate, so deduplication keeps both and the search
        // reports a -> c -> a instead of the sorted a -> b -> a.
        assert_eq!(
            find_graph_cycle(
                &ids,
                [("a", "c"), ("c", "a"), ("a", "b"), ("a", "c"), ("b", "a")]
            ),
            Some(vec!["a".to_string(), "b".to_string(), "a".to_string()])
        );
    }

    /// A long chain exercises the compressed-sparse-row rows and the flat state
    /// vectors past any small-graph shortcut, with and without a back edge.
    #[test]
    fn indexed_cycle_search_matches_on_a_long_chain() {
        let ids: Vec<String> = (0..1000).map(|index| format!("n{index}")).collect();
        let node_ids: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
        let edges: Vec<(&str, &str)> = (0..999)
            .map(|index| (ids[index].as_str(), ids[index + 1].as_str()))
            .collect();
        assert_eq!(reference_find_graph_cycle(&node_ids, &edges), None);
        assert_eq!(find_graph_cycle(&node_ids, edges.iter().copied()), None);

        let mut with_back_edge = edges;
        with_back_edge.push((ids[999].as_str(), ids[0].as_str()));
        assert_eq!(
            find_graph_cycle(&node_ids, with_back_edge.iter().copied()),
            reference_find_graph_cycle(&node_ids, &with_back_edge)
        );
    }
}
