// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! t* frontier chop for a segment-trie [`ParsedGraph`].
//!
//! Format-agnostic: operates purely on `ParsedGraph`
//! topology, [`StaticEdge`]s, per-node `arrival_offset_us`, and AND-fan-in
//! `inputs` — no recorded-trace (weka/dynamo) types. Any adapter that emits the
//! segment-trie IR (a graph of [`LlmNode`] + [`StaticEdge`] with
//! `metadata["arrival_offset_us"]`) can be snapshotted here.

use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphRecord, LlmNode, ParsedGraph, START_NODE_ID, StaticEdge,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

/// The LLM node's recorded arrival offset in microseconds, or `0.0` when absent.
///
/// Missing, non-numeric, and zero `metadata["arrival_offset_us"]` values resolve
/// to `0.0`. Tool and request-free nodes have no recorded dispatch instant and
/// use infinity only so survivor selection retains them.
fn arrival_offset_us(node: &ExecutableGraphNode) -> f64 {
    match node {
        ExecutableGraphNode::Llm(node) => node
            .metadata
            .get(aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0),
        // Tool and request-free nodes carry no recorded arrival metadata in the
        // first model. Keeping them preserves control flow during a chop.
        ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => f64::INFINITY,
    }
}

/// Compute a survivor's replay-origin offset for a synthetic START edge or a
/// dropped binding predecessor.
///
/// Infinity keeps control-flow nodes alive through survivor selection; it is not
/// a recorded dispatch instant. Request-free nodes start once their dependencies
/// are ready, and any authored think time remains owned by their execution path.
/// Graphs containing tool nodes bypass the chop before this helper is used.
fn re_root_offset_us(node: &ExecutableGraphNode, t_star_us: f64) -> f64 {
    match node {
        ExecutableGraphNode::Llm(_) => (arrival_offset_us(node) - t_star_us).max(0.0),
        ExecutableGraphNode::Tool(_) | ExecutableGraphNode::NoRequest(_) => 0.0,
    }
}

/// Rebase a surviving node's recorded arrival onto the chopped graph's origin.
///
/// The chop drops the pre-`t*` prefix and re-roots survivors at
/// `arrival_offset_us - t*`. The node's own metadata must carry that same
/// rebased offset: the fixed-schedule executor floors every node at
/// `anchor + metadata["arrival_offset_us"]`, so leaving the original value
/// there fires the remainder `t*` late. Integer offsets stay integers so the
/// dataset-analysis ordering (`as_u64`) keeps reading them.
fn rebase_arrival_offset(node: &mut ExecutableGraphNode, t_star_us: f64) {
    let Some(node) = node.as_llm_mut() else {
        return;
    };
    let Some(value) = node
        .metadata
        .get_mut(aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA)
    else {
        return;
    };
    let Some(arrival) = value.as_f64() else {
        return;
    };
    let rebased = (arrival - t_star_us).max(0.0);
    *value = if value.is_u64() {
        serde_json::json!(rebased.round() as u64)
    } else {
        serde_json::json!(rebased)
    };
}

/// Whether a transform must preserve this graph verbatim until tool execution exists.
fn has_tool_node(graph: &GraphRecord) -> bool {
    graph
        .nodes
        .values()
        .any(|node| matches!(node, ExecutableGraphNode::Tool(_)))
}

/// Chop a segment-trie [`ParsedGraph`] to its live frontier at `t*`.
///
/// The segment-trie graph is the trivial [`LlmNode`] + [`StaticEdge`]
/// realization of one recorded trace; LLM nodes carry `arrival_offset_us`
/// (their recorded `t` * 1e6, stored in `metadata`). Request-free nodes instead
/// survive via an infinity sentinel, not a recorded instant. Graphs containing
/// tool nodes are returned unchanged. The snapshot chop:
///
/// * Drops every node whose `arrival_offset_us < t_star_us`.
/// * Re-roots each surviving LLM node that lost all predecessors to the chop
///   from `START` via a synthetic [`StaticEdge`] whose `min_start_delay_us =
///   arrival_offset_us - t_star_us` — the node's absolute offset from the
///   instance run-origin `t*`. Request-free nodes receive zero-delay re-root
///   edges instead; their authored think time is not an edge delay. Inter-turn
///   edges between two surviving nodes are kept verbatim (whichever delay kind
///   they carry is unchanged).
/// * Keeps a surviving node's `inputs` requirement exactly when a surviving
///   node writes that channel (its `output`), so a SPAWN join on a live child
///   keeps gating its parent.
/// * Leaves each surviving node's prompt segment program unchanged: the full
///   pre-`t*` prefix stays in the path so the worker still materializes the
///   exact resume prompt.
///
/// `t_star_us <= 0` returns the graph unchanged (full `t*=0` replay).
///
/// Only `graph.graph` is chopped; named graphs and traces remain unchanged.
pub fn chop_trie_at_tstar(graph: &ParsedGraph, t_star_us: f64) -> ParsedGraph {
    if t_star_us <= 0.0 || has_tool_node(&graph.graph) {
        return graph.clone();
    }

    let old_graph = &graph.graph;

    // BTreeMap iteration keeps survivor order deterministic.
    let survivor_ids: BTreeSet<&str> = old_graph
        .nodes
        .iter()
        .filter(|(_, node)| arrival_offset_us(node) >= t_star_us)
        .map(|(nid, _)| nid.as_str())
        .collect();

    let new_edges = chop_edges(&old_graph.edges, &survivor_ids, &old_graph.nodes, t_star_us);
    let surviving_outputs = surviving_output_channels(&old_graph.nodes, &survivor_ids);

    let mut rescoped: BTreeMap<String, ExecutableGraphNode> = BTreeMap::new();
    for nid in &survivor_ids {
        let node = &old_graph.nodes[*nid];
        let mut node = chop_node_inputs(node, &surviving_outputs);
        rebase_arrival_offset(&mut node, t_star_us);
        rescoped.insert((*nid).to_owned(), node);
    }

    let mut new_graph = old_graph.clone();
    new_graph.nodes = Arc::new(rescoped);
    new_graph.edges = new_edges;

    let mut out = graph.clone();
    out.graph = new_graph;
    out
}

/// Recompute the chopped graph's edge set against the surviving frontier.
///
/// An edge survives only when BOTH endpoints survive (or it roots an explicitly
/// kept node at `START`). Each surviving node that lost ALL its predecessors to
/// the chop is re-rooted from `START` at its `t*`-relative absolute offset,
/// dropping any kept `START` edge for it.
fn chop_edges(
    edges: &[StaticEdge],
    survivors: &BTreeSet<&str>,
    nodes: &BTreeMap<String, ExecutableGraphNode>,
    t_star_us: f64,
) -> Vec<StaticEdge> {
    let mut kept_edges: Vec<StaticEdge> = Vec::new();
    let mut has_surviving_pred: BTreeSet<&str> = BTreeSet::new();
    for edge in edges {
        let (src, tgt) = (edge.source.as_str(), edge.target.as_str());
        if !survivors.contains(tgt) {
            continue;
        }
        if src == START_NODE_ID || survivors.contains(src) {
            kept_edges.push(edge.clone());
            if src != START_NODE_ID {
                // `tgt` is a survivor id (checked above); reborrow it from the
                // survivor set so the reference outlives this loop iteration.
                if let Some(id) = survivors.get(tgt) {
                    has_surviving_pred.insert(*id);
                }
            }
        }
    }

    let mut new_edges: Vec<StaticEdge> = kept_edges
        .into_iter()
        // Drop a kept START edge only when its target gained a re-root.
        .filter(|e| e.source != START_NODE_ID || has_surviving_pred.contains(e.target.as_str()))
        .collect();

    for nid in survivors {
        if !has_surviving_pred.contains(nid) {
            new_edges.push(StaticEdge {
                source: START_NODE_ID.to_owned(),
                target: (*nid).to_owned(),
                delay_after_predecessor_us: None,
                min_start_delay_us: Some(re_root_offset_us(&nodes[*nid], t_star_us)),
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        }
    }
    new_edges
}

/// The channels the chopped graph still writes: each survivor's written channels.
///
/// A requirement on a channel only dropped nodes write would deadlock
/// `await_inputs`, because nothing writes it after the chop. A requirement on a
/// channel a survivor writes must stay, whatever the channel is called: the
/// `dag_jsonl` lowering names outputs `reply_*`/`control_*` and records a SPAWN
/// join as requirements on the children's terminal channels, so a parent
/// waiting at a join keeps waiting for every child still live after the chop.
///
/// A kept requirement keeps its count, which assumes each channel has a single
/// writer, as in every chopped format today (`reply_*`/`control_*`, `{nid}_out`).
/// A `Count::N(k)` channel with several writers, only some surviving, would
/// still ask for `k` writes.
fn surviving_output_channels<'a>(
    nodes: &'a BTreeMap<String, ExecutableGraphNode>,
    survivors: &BTreeSet<&str>,
) -> BTreeSet<&'a str> {
    survivors
        .iter()
        .flat_map(|nid| nodes[*nid].write_channels())
        .collect()
}

/// Drop a surviving node's `inputs` requirements on channels no survivor writes.
///
/// Re-rooting from `START` does not clear `inputs`: a parent re-rooted at its
/// join deadline keeps its requirements on live children's channels, and only
/// a node whose every required channel lost its writer ends input-free. An
/// input-free node passes through untouched, and an `inputs` list whose
/// surviving subset equals the original is returned unchanged.
fn chop_node_inputs(
    node: &ExecutableGraphNode,
    surviving_outputs: &BTreeSet<&str>,
) -> ExecutableGraphNode {
    match node {
        ExecutableGraphNode::Llm(node) => {
            if node.inputs.is_empty() {
                return ExecutableGraphNode::Llm(node.clone());
            }
            let kept: Vec<_> = node
                .inputs
                .iter()
                .filter(|req| surviving_outputs.contains(req.channel.as_str()))
                .cloned()
                .collect();
            if kept.len() == node.inputs.len() {
                return ExecutableGraphNode::Llm(node.clone());
            }
            let mut out = node.clone();
            out.inputs = kept;
            ExecutableGraphNode::Llm(out)
        }
        ExecutableGraphNode::NoRequest(node) => {
            let kept: Vec<_> = node
                .inputs
                .iter()
                .filter(|req| surviving_outputs.contains(req.channel.as_str()))
                .cloned()
                .collect();
            if kept.len() == node.inputs.len() {
                return ExecutableGraphNode::NoRequest(node.clone());
            }
            let mut out = node.clone();
            out.inputs = kept;
            ExecutableGraphNode::NoRequest(out)
        }
        ExecutableGraphNode::Tool(node) => ExecutableGraphNode::Tool(node.clone()),
    }
}

/// Chop a segment-trie [`ParsedGraph`] to its extended-warmup handoff frontier.
///
/// The extended (cache-pressure) warmup replays the post-`t*` remainder with
/// zero idle delay; at drain, profiling must resume each chain at its first
/// NOT-yet-executed node rather than re-firing from `t*`. The chop:
///
/// * Drops every node with `arrival_offset_us < t_star_us` (pre-`t*` history,
///   primed by the boundary warmup) and every node in `executed`
///   (dispatched-and-returned during warmup/pressure — the server holds their
///   KV).
/// * Keeps inter-survivor edges verbatim (recorded pacing resumes past the
///   frontier).
/// * Re-roots surviving LLM nodes that lost all real predecessors at the full
///   recorded offset `max(0, arrival_offset_us - t_star_us)`. Request-free
///   nodes receive zero-delay re-root edges instead of using the infinity
///   sentinel as a dispatch instant. Return and drain wall times never shorten
///   these offsets and no sixty-second cap applies.
/// * Rescopes AND-fan-in inputs exactly like [`chop_trie_at_tstar`]: a
///   requirement stays while a survivor writes its channel. A surviving
///   join that lost its binding predecessor keeps the full replay-origin gate
///   node-level, in addition to its remaining child readiness constraints.
///   `absolute_start_offsets` anchors that gate to the new profiling origin.
///
/// Unlike [`chop_trie_at_tstar`], this chop also removes executed nodes when
/// `t_star_us <= 0`, preserving the live frontier of recycled instances.
pub fn chop_trie_at_frontier(
    graph: &ParsedGraph,
    t_star_us: f64,
    executed: &HashSet<String>,
) -> ParsedGraph {
    if has_tool_node(&graph.graph) {
        return graph.clone();
    }
    let old_graph = &graph.graph;

    // Survivors: post-`t*` AND not-yet-executed, in stable node-id order.
    let survivor_ids: BTreeSet<&str> = old_graph
        .nodes
        .iter()
        .filter(|(nid, node)| {
            arrival_offset_us(node) >= t_star_us && !executed.contains(nid.as_str())
        })
        .map(|(nid, _)| nid.as_str())
        .collect();

    let (new_edges, kept_pred_offsets) =
        frontier_edges(&old_graph.edges, &survivor_ids, &old_graph.nodes, t_star_us);

    let surviving_outputs = surviving_output_channels(&old_graph.nodes, &survivor_ids);

    let mut rescoped: BTreeMap<String, ExecutableGraphNode> = BTreeMap::new();
    for nid in &survivor_ids {
        let node = &old_graph.nodes[*nid];
        let mut node = chop_node_inputs(node, &surviving_outputs);
        // Preserve the dropped binding edge's full replay-origin gate even
        // when a zero-delay dependency from a surviving predecessor remains.
        if let Some(&offset) = kept_pred_offsets.get(*nid)
            && let Some(node) = node.as_llm_mut()
        {
            node.min_start_delay_us = Some(node.min_start_delay_us.unwrap_or(0.0).max(offset));
        }
        rebase_arrival_offset(&mut node, t_star_us);
        rescoped.insert((*nid).to_owned(), node);
    }

    let mut new_graph = old_graph.clone();
    new_graph.nodes = Arc::new(rescoped);
    new_graph.edges = new_edges;

    let mut out = graph.clone();
    out.graph = new_graph;
    out
}

/// Keep inter-survivor edges and re-root at full replay-origin offsets.
/// A lost binding predecessor contributes that same offset node-level when a
/// child dependency survives, preserving both readiness and the recorded gate.
/// Returns the new edges and offsets for targets with surviving predecessors.
fn frontier_edges(
    edges: &[StaticEdge],
    survivors: &BTreeSet<&str>,
    nodes: &BTreeMap<String, ExecutableGraphNode>,
    t_star_us: f64,
) -> (Vec<StaticEdge>, BTreeMap<String, f64>) {
    let mut kept_edges: Vec<StaticEdge> = Vec::new();
    let mut has_surviving_pred: BTreeSet<&str> = BTreeSet::new();
    let mut offset_by_target: BTreeMap<&str, f64> = BTreeMap::new();
    for edge in edges {
        let (src, tgt) = (edge.source.as_str(), edge.target.as_str());
        if !survivors.contains(tgt) {
            continue;
        }
        if src == START_NODE_ID || survivors.contains(src) {
            kept_edges.push(edge.clone());
            if src != START_NODE_ID
                && let Some(id) = survivors.get(tgt)
            {
                has_surviving_pred.insert(*id);
            }
            continue;
        }
        // The next turn retains its full recorded offset from this tree's
        // sampled replay origin, regardless of warmup return or drain time.
        let offset = re_root_offset_us(&nodes[tgt], t_star_us);
        // `tgt` is a survivor id (checked above); reborrow it so the key
        // reference outlives this loop iteration.
        if let Some(id) = survivors.get(tgt) {
            let slot = offset_by_target.entry(*id).or_insert(0.0);
            *slot = slot.max(offset);
        }
    }

    let mut new_edges: Vec<StaticEdge> = kept_edges
        .into_iter()
        // Drop a kept START edge only when its target gained a re-root (lost all
        // surviving preds) — same De Morgan filter as [`chop_edges`].
        .filter(|e| e.source != START_NODE_ID || has_surviving_pred.contains(e.target.as_str()))
        .collect();

    let mut kept_pred_offsets: BTreeMap<String, f64> = BTreeMap::new();
    for nid in survivors {
        if !has_surviving_pred.contains(nid) {
            new_edges.push(StaticEdge {
                source: START_NODE_ID.to_owned(),
                target: (*nid).to_owned(),
                delay_after_predecessor_us: None,
                min_start_delay_us: Some(re_root_offset_us(&nodes[*nid], t_star_us)),
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        } else {
            let offset = offset_by_target.get(nid).copied().unwrap_or(0.0);
            if offset > 0.0 {
                kept_pred_offsets.insert((*nid).to_owned(), offset);
            }
        }
    }
    (new_edges, kept_pred_offsets)
}

// A chain is one session's linear path. `dag_jsonl` lowering expands a
// conversation referenced by several branches once per reference, every copy
// stamped with the same `conversation_id` but its own `lineage_session` (`x`,
// then `x#<occurrence>`), so the lineage session identifies the chain and each
// reference primes on its own (oracle `_snapshot_for`: one state per branch
// reference). Recorded tries carry only `conversation_id`; nodes with neither
// form singleton chains keyed by node ID.
fn chain_key(node_id: &str, node: &LlmNode) -> String {
    ["lineage_session", "conversation_id"]
        .into_iter()
        .find_map(|key| node.metadata.get(key).and_then(serde_json::Value::as_str))
        .map_or_else(|| node_id.to_owned(), str::to_owned)
}

/// Return `{node_id: node}` of each chain-live-at-`t*` boundary turn.
///
/// Chains are the per-session linear paths keyed by `metadata["lineage_session"]`,
/// else `metadata["conversation_id"]`, else the node id (`chain_key`), ordered
/// by recorded arrival. A chain is LIVE when it has
/// BOTH a node arriving before `t*` and a node arriving at/after `t*`; its
/// boundary is the LAST pre-`t*` node. Chains with no pre-`t*` node need no
/// priming (profiling replays them from their own start); chains entirely
/// pre-`t*` are not live (nothing of them is profiled). The returned map borrows
/// the boundary nodes from `graph` unchanged — the warmup re-root is applied by
/// [`rewrite_for_warmup`].
pub fn warmup_boundary_nodes(graph: &GraphRecord, t_star_us: f64) -> BTreeMap<String, &LlmNode> {
    let mut chains: BTreeMap<String, Vec<(f64, &str)>> = BTreeMap::new();
    for (nid, node) in graph.nodes.iter() {
        let Some(node) = node.as_llm() else {
            continue;
        };
        chains.entry(chain_key(nid, node)).or_default().push((
            node.metadata
                .get(aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            nid.as_str(),
        ));
    }
    let mut boundary: BTreeMap<String, &LlmNode> = BTreeMap::new();
    for members in chains.values_mut() {
        // Recorded offsets are finite, so this comparison is total.
        #[expect(
            clippy::expect_used,
            reason = "invariant: recorded arrival offsets are finite JSON numbers, so partial_cmp is total"
        )]
        members.sort_by(|a, b| a.partial_cmp(b).expect("finite arrival offsets"));
        let last_pre = members
            .iter()
            .rfind(|(arrival, _)| *arrival < t_star_us)
            .map(|(_, nid)| *nid);
        let any_post = members.iter().any(|(arrival, _)| *arrival >= t_star_us);
        if let Some(nid) = last_pre
            && any_post
            && let Some(node) = graph.nodes[nid].as_llm()
        {
            boundary.insert(nid.to_owned(), node);
        }
    }
    boundary
}

/// Rewrite `parsed` into the WARMUP boundary-priming graph at `t*`.
///
/// Warmup dispatches exactly one priming credit per chain live at `t*`: the
/// chain's boundary turn, the last node of that
/// per-session chain whose recorded arrival precedes `t*`
/// ([`warmup_boundary_nodes`]). Because trie prompts are cumulative along a
/// chain, priming the boundary turn's prompt (at the worker-side warmup
/// `max_tokens` cap, keyed off the `"warmup"` phase variant) warms the chain's
/// whole prefix.
///
/// The produced graph is flat: only the boundary nodes survive, each re-rooted
/// from `START` with no leading offset (warmup bursts every priming credit at
/// phase start rather than replaying recorded gaps — the synthetic edge carries
/// no delay of any kind) and with fan-in `inputs` cleared and `min_start_delay_us`
/// dropped (their predecessors are gone). Node identity, the trie envelope
/// (`metadata`, including the retained `arrival_offset_us`), `max_tokens`, and
/// the prompt program (`items`) are preserved so the worker resolves the
/// unmodified catalog ordinal and materializes the exact recorded prompt.
/// `t_star_us <= 0` (full replay or a zero-duration trace) yields an
/// empty graph so the warmup phase finalizes immediately. The worker applies the
/// warmup `max_tokens` cap downstream; the node remains unchanged.
pub fn rewrite_for_warmup(parsed: &ParsedGraph, t_star_us: f64) -> ParsedGraph {
    // The boundary rewrite would otherwise retain only LLM nodes. Until tools
    // acquire execution semantics, preserve mixed graphs exactly; the execution
    // boundaries reject them with `TraceError::UnsupportedNode`.
    if has_tool_node(&parsed.graph) {
        return parsed.clone();
    }
    let boundary = if t_star_us > 0.0 {
        warmup_boundary_nodes(&parsed.graph, t_star_us)
    } else {
        BTreeMap::new()
    };

    let mut new_nodes: BTreeMap<String, ExecutableGraphNode> = BTreeMap::new();
    for (nid, node) in &boundary {
        let mut rewritten = (*node).clone();
        rewritten.inputs = Vec::new();
        rewritten.min_start_delay_us = None;
        new_nodes.insert(nid.clone(), ExecutableGraphNode::Llm(rewritten));
    }

    let new_edges: Vec<StaticEdge> = new_nodes
        .keys()
        .map(|nid| StaticEdge {
            source: START_NODE_ID.to_owned(),
            target: nid.clone(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        })
        .collect();

    let mut new_graph = parsed.graph.clone();
    new_graph.nodes = Arc::new(new_nodes);
    new_graph.edges = new_edges;

    let mut out = parsed.clone();
    out.graph = new_graph;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::graph::model::{
        ChannelRequirement, GraphRecord, NoRequestNode, NoRequestSpec, ThinkTimeSpec,
    };
    use serde_json::json;

    fn llm_node(arrival_us: u64, input_channels: &[&str]) -> LlmNode {
        let mut metadata = BTreeMap::new();
        metadata.insert("arrival_offset_us".to_owned(), json!(arrival_us));
        LlmNode {
            output: "unused_out".to_owned(),
            streaming: true,
            inputs: input_channels
                .iter()
                .map(|c| ChannelRequirement {
                    channel: (*c).to_owned(),
                    count: Default::default(),
                })
                .collect(),
            min_start_delay_us: None,
            max_tokens: None,
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        }
    }

    fn node(arrival_us: u64, input_channels: &[&str]) -> ExecutableGraphNode {
        ExecutableGraphNode::Llm(llm_node(arrival_us, input_channels))
    }

    fn llm(node: &ExecutableGraphNode) -> &LlmNode {
        node.as_llm().unwrap()
    }

    /// Name each node's output `{nid}_out`, the channel its successors'
    /// `inputs` read, so a fixture's requirements name channels its nodes write.
    fn wire_outputs(nodes: &mut BTreeMap<String, ExecutableGraphNode>) {
        for (nid, node) in nodes.iter_mut() {
            if let Some(node) = node.as_llm_mut() {
                node.output = format!("{nid}_out");
            }
        }
    }

    /// A single-graph fixture with self-consistent output channels.
    fn parsed(
        mut nodes: BTreeMap<String, ExecutableGraphNode>,
        edges: Vec<StaticEdge>,
    ) -> ParsedGraph {
        wire_outputs(&mut nodes);
        ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Replace one fixture node, keeping its `{nid}_out` output.
    fn replace_node(graph: &mut ParsedGraph, nid: &str, node: ExecutableGraphNode) {
        let nodes = Arc::make_mut(&mut graph.graph.nodes);
        nodes.insert(nid.to_owned(), node);
        wire_outputs(nodes);
    }

    fn edge(
        source: &str,
        target: &str,
        delay_after: Option<f64>,
        min_start: Option<f64>,
    ) -> StaticEdge {
        StaticEdge {
            source: source.to_owned(),
            target: target.to_owned(),
            delay_after_predecessor_us: delay_after,
            min_start_delay_us: min_start,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        }
    }

    // 3-node chain n0 -> n1 -> n2 at arrival offsets 0 / 1e6 / 2e6 us, edges
    // START->n0, n0->n1, n1->n2, n2->END.
    fn fixture() -> ParsedGraph {
        let mut nodes = BTreeMap::new();
        nodes.insert("n0".to_owned(), node(0, &[]));
        nodes.insert("n1".to_owned(), node(1_000_000, &["n0_out"]));
        nodes.insert("n2".to_owned(), node(2_000_000, &["n1_out"]));
        let edges = vec![
            edge("START", "n0", None, Some(0.0)),
            edge("n0", "n1", Some(1_000_000.0), None),
            edge("n1", "n2", Some(1_000_000.0), None),
            edge("n2", "END", None, None),
        ];
        parsed(nodes, edges)
    }

    fn edge_tuples(g: &ParsedGraph) -> Vec<(String, String, Option<f64>, Option<f64>)> {
        g.graph
            .edges
            .iter()
            .map(|e| {
                (
                    e.source.clone(),
                    e.target.clone(),
                    e.min_start_delay_us,
                    e.delay_after_predecessor_us,
                )
            })
            .collect()
    }

    #[test]
    fn chop_tstar_mid_chain_drops_n0_reroots_n1() {
        let chopped = chop_trie_at_tstar(&fixture(), 1_000_000.0);

        // Survivors: n1, n2 (n0 dropped: arrival 0 < t*).
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["n1".to_owned(), "n2".to_owned()]
        );
        // n1 lost its only pred (n0) -> inputs rescoped to empty.
        assert!(llm(&chopped.graph.nodes["n1"]).inputs.is_empty());
        // n2 keeps its surviving-pred requirement on n1_out.
        assert_eq!(llm(&chopped.graph.nodes["n2"]).inputs.len(), 1);
        assert_eq!(llm(&chopped.graph.nodes["n2"]).inputs[0].channel, "n1_out");
        // Node-level min_start_delay untouched by the t* chop.
        assert_eq!(llm(&chopped.graph.nodes["n1"]).min_start_delay_us, None);

        // Edges: kept inter-survivor n1->n2 (verbatim), plus re-root START->n1
        // at arrival(1e6) - t*(1e6) = 0.0. n2 keeps its surviving pred so is NOT
        // re-rooted.
        assert_eq!(
            edge_tuples(&chopped),
            vec![
                ("n1".to_owned(), "n2".to_owned(), None, Some(1_000_000.0)),
                ("START".to_owned(), "n1".to_owned(), Some(0.0), None),
            ]
        );
    }

    #[test]
    fn chop_tstar_request_free_reroot_is_finite_and_preserves_think_time() {
        let think_time = ThinkTimeSpec {
            median_ms: 50.0,
            sigma: None,
            min_ms: None,
            max_ms: None,
        };
        let gate = ExecutableGraphNode::NoRequest(NoRequestNode {
            output: "gate_out".to_owned(),
            inputs: vec![ChannelRequirement {
                channel: "n0_out".to_owned(),
                count: Default::default(),
            }],
            control: NoRequestSpec {
                think_time: Some(think_time),
                round_index: Some(0),
                is_graph_entry: true,
                is_graph_terminal: false,
            },
            metadata: BTreeMap::new(),
        });
        let parsed = parsed(
            BTreeMap::from([("n0".to_owned(), node(0, &[])), ("gate".to_owned(), gate)]),
            vec![
                edge("START", "n0", None, Some(0.0)),
                edge("n0", "gate", Some(50_000.0), None),
            ],
        );

        let chopped = chop_trie_at_tstar(&parsed, 1_000_000.0);

        assert_eq!(chopped.graph.nodes.len(), 1);
        let ExecutableGraphNode::NoRequest(gate) = &chopped.graph.nodes["gate"] else {
            panic!("the request-free control survives as a control");
        };
        assert_eq!(gate.control.think_time, Some(think_time));
        assert!(gate.inputs.is_empty());
        assert_eq!(chopped.graph.edges.len(), 1);
        let reroot = &chopped.graph.edges[0];
        assert_eq!(reroot.source, START_NODE_ID);
        assert_eq!(reroot.target, "gate");
        assert_eq!(reroot.min_start_delay_us, Some(0.0));
        assert!(reroot.min_start_delay_us.unwrap().is_finite());
    }

    #[test]
    fn chop_tstar_rebases_each_survivor_arrival_offset() {
        let chopped = chop_trie_at_tstar(&fixture(), 1_000_000.0);
        // The fixed-schedule executor floors every node at
        // `anchor + metadata["arrival_offset_us"]`. The chopped graph must carry
        // the same `t*`-relative offsets its re-rooted edges use, or the
        // remainder fires `t*` late.
        assert_eq!(
            llm(&chopped.graph.nodes["n1"]).metadata["arrival_offset_us"],
            json!(0)
        );
        assert_eq!(
            llm(&chopped.graph.nodes["n2"]).metadata["arrival_offset_us"],
            json!(1_000_000)
        );
    }

    #[test]
    fn chop_tstar_zero_returns_unchanged() {
        let chopped = chop_trie_at_tstar(&fixture(), 0.0);
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["n0".to_owned(), "n1".to_owned(), "n2".to_owned()]
        );
        assert_eq!(edge_tuples(&chopped), edge_tuples(&fixture()));
    }

    #[test]
    fn chop_tstar_negative_returns_unchanged() {
        let chopped = chop_trie_at_tstar(&fixture(), -5.0);
        assert_eq!(chopped.graph.nodes.len(), 3);
        assert_eq!(edge_tuples(&chopped), edge_tuples(&fixture()));
    }

    #[test]
    fn chop_tstar_all_dropped_yields_empty() {
        let chopped = chop_trie_at_tstar(&fixture(), 5_000_000.0);
        assert!(chopped.graph.nodes.is_empty());
        assert!(chopped.graph.edges.is_empty());
    }

    // Node with `metadata["conversation_id"] = chain`, arrival, inputs, optional
    // min-start-delay, and optional `max_tokens`, so warmup preservation/clearing
    // is observable. Chain identity comes from the conversation_id metadata (as
    // the recorded trie lowerer writes it), NOT the node id's `_`-suffix.
    fn wnode(
        chain: &str,
        arrival_us: u64,
        inputs: &[&str],
        min_start: Option<f64>,
        max_tokens: Option<usize>,
    ) -> ExecutableGraphNode {
        let mut n = llm_node(arrival_us, inputs);
        n.min_start_delay_us = min_start;
        n.max_tokens = max_tokens;
        n.metadata
            .insert("conversation_id".to_owned(), json!(chain));
        ExecutableGraphNode::Llm(n)
    }

    // Four chains at `t* = 1.5e6`: `chainA` straddles t* (boundary = chainA_1),
    // `chainB` entirely pre-t* (not live), `chainC` entirely post-t* (no prime),
    // `chainD` straddles with a node-level min-start-delay + max_tokens on its
    // boundary (boundary = chainD_1).
    fn warmup_fixture() -> ParsedGraph {
        let mut nodes = BTreeMap::new();
        nodes.insert("chainA_0".to_owned(), wnode("chainA", 0, &[], None, None));
        nodes.insert(
            "chainA_1".to_owned(),
            wnode("chainA", 1_000_000, &["chainA_0_out"], None, None),
        );
        nodes.insert(
            "chainA_2".to_owned(),
            wnode("chainA", 2_000_000, &["chainA_1_out"], None, None),
        );
        nodes.insert("chainB_0".to_owned(), wnode("chainB", 0, &[], None, None));
        nodes.insert(
            "chainB_1".to_owned(),
            wnode("chainB", 500_000, &["chainB_0_out"], None, None),
        );
        nodes.insert(
            "chainC_0".to_owned(),
            wnode("chainC", 3_000_000, &[], None, None),
        );
        nodes.insert("chainD_0".to_owned(), wnode("chainD", 0, &[], None, None));
        nodes.insert(
            "chainD_1".to_owned(),
            wnode(
                "chainD",
                1_000_000,
                &["chainD_0_out"],
                Some(999.0),
                Some(42),
            ),
        );
        nodes.insert(
            "chainD_2".to_owned(),
            wnode("chainD", 2_000_000, &["chainD_1_out"], None, None),
        );
        ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    const TSTAR: f64 = 1_500_000.0;

    #[test]
    fn warmup_boundary_is_last_pre_tstar_of_each_live_chain() {
        let g = warmup_fixture();
        let boundary = warmup_boundary_nodes(&g.graph, TSTAR);
        // chainA_1 and chainD_1 straddle t*; chainB (all pre) and chainC (all
        // post) are not live.
        assert_eq!(
            boundary.keys().cloned().collect::<Vec<_>>(),
            vec!["chainA_1".to_owned(), "chainD_1".to_owned()]
        );
    }

    #[test]
    fn rewrite_for_warmup_flattens_and_reroots_from_start() {
        let g = warmup_fixture();
        let warmup = rewrite_for_warmup(&g, TSTAR);

        assert_eq!(
            warmup.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["chainA_1".to_owned(), "chainD_1".to_owned()]
        );

        // Boundary nodes: inputs cleared, node-level min_start_delay dropped, but
        // max_tokens + trie envelope (arrival metadata) preserved.
        let d1 = llm(&warmup.graph.nodes["chainD_1"]);
        assert!(d1.inputs.is_empty());
        assert_eq!(d1.min_start_delay_us, None);
        assert_eq!(d1.max_tokens, Some(42));
        assert_eq!(
            arrival_offset_us(&warmup.graph.nodes["chainD_1"]),
            1_000_000.0
        );
        assert!(llm(&warmup.graph.nodes["chainA_1"]).inputs.is_empty());

        // One priming edge per boundary node, rooted at START with NO delay of
        // any kind (bursts at phase start).
        let edges: Vec<_> = warmup
            .graph
            .edges
            .iter()
            .map(|e| {
                (
                    e.source.clone(),
                    e.target.clone(),
                    e.delay_after_predecessor_us,
                    e.min_start_delay_us,
                    e.delay_after_predecessor_start_us,
                    e.delay_after_predecessor_first_token_us,
                )
            })
            .collect();
        assert_eq!(
            edges,
            vec![
                (
                    "START".to_owned(),
                    "chainA_1".to_owned(),
                    None,
                    None,
                    None,
                    None
                ),
                (
                    "START".to_owned(),
                    "chainD_1".to_owned(),
                    None,
                    None,
                    None,
                    None
                ),
            ]
        );
    }

    // A recorded-id node: id uses the Rust `:` ordinal separator and carries
    // the authoritative chain identity in `metadata["conversation_id"]` (as the
    // recorded trie lowerer writes it).
    fn rnode(conversation_id: &str, arrival_us: u64) -> ExecutableGraphNode {
        let mut n = llm_node(arrival_us, &[]);
        n.metadata
            .insert("conversation_id".to_owned(), json!(conversation_id));
        ExecutableGraphNode::Llm(n)
    }

    // One recorded session chain "root" with two `:`-ordinal-id turns straddling
    // `t*`: `root:0` (arrival 0, pre-t*) and `root:1` (arrival 2e6, post-t*).
    // Both carry `metadata["conversation_id"] = "root"`. The chain is LIVE, so
    // its boundary must be the LAST pre-t* node, `root:0`.
    #[test]
    fn warmup_boundary_groups_colon_recorded_ids_by_conversation_id() {
        let mut nodes = BTreeMap::new();
        nodes.insert("root:0".to_owned(), rnode("root", 0));
        nodes.insert("root:1".to_owned(), rnode("root", 2_000_000));
        let g = ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        };
        let boundary = warmup_boundary_nodes(&g.graph, 1_000_000.0);
        assert_eq!(
            boundary.keys().cloned().collect::<Vec<_>>(),
            vec!["root:0".to_owned()],
            "chain 'root' straddles t*; boundary is its last pre-t* node"
        );
    }

    // A nested subagent chain: the subagent's conversation_id is the PARENT
    // turn id (`root:1`), and its own turns are `root:1:0` / `root:1:1`. Grouping
    // by `conversation_id` metadata (not id-suffix) is what makes this correct —
    // an id-suffix split of `root:1:0` on any separator would misgroup it.
    #[test]
    fn warmup_boundary_groups_nested_subagent_chain_by_conversation_id() {
        let mut nodes = BTreeMap::new();
        // Root chain: single pre-t* node — not live on its own.
        nodes.insert("root:0".to_owned(), rnode("root", 0));
        // Subagent chain conversation_id="root:1", straddling t*.
        nodes.insert("root:1:0".to_owned(), rnode("root:1", 500_000));
        nodes.insert("root:1:1".to_owned(), rnode("root:1", 3_000_000));
        let g = ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        };
        let boundary = warmup_boundary_nodes(&g.graph, 1_000_000.0);
        assert_eq!(
            boundary.keys().cloned().collect::<Vec<_>>(),
            vec!["root:1:0".to_owned()],
            "subagent chain 'root:1' straddles t*; boundary is its last pre-t* node"
        );
    }

    // Fallback: a node with NO `conversation_id` metadata (e.g. a synthetic/dag
    // graph reaching this path) forms a defensive singleton keyed by its own id.
    // Two such nodes never group, so a lone
    // straddle across two DIFFERENT synthetic ids yields no boundary.
    #[test]
    fn warmup_boundary_falls_back_to_node_id_without_conversation_id() {
        let mut nodes = BTreeMap::new();
        nodes.insert("syn_0".to_owned(), node(0, &[]));
        nodes.insert("syn_1".to_owned(), node(2_000_000, &[]));
        let g = ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        };
        // Each is its own singleton chain (no conversation_id, distinct ids), so
        // neither is live -> empty boundary.
        let boundary = warmup_boundary_nodes(&g.graph, 1_000_000.0);
        assert!(boundary.is_empty());
    }

    // A `dag_jsonl` node: the lowering stamps the catalog `conversation_id`
    // on every copy of a repeated conversation and the copy's own
    // `lineage_session` (`x`, then `x#<occurrence>`).
    fn lnode(conversation_id: &str, session: &str, arrival_us: u64) -> ExecutableGraphNode {
        let mut n = llm_node(arrival_us, &[]);
        n.metadata
            .insert("conversation_id".to_owned(), json!(conversation_id));
        n.metadata
            .insert("lineage_session".to_owned(), json!(session));
        ExecutableGraphNode::Llm(n)
    }

    // Root `r` spawns `x`, then `y`, then `x` again: three child copies, two
    // sharing `conversation_id = "x"`, each straddling `t*`. Every lineage
    // session is its own chain, so each copy keeps its own boundary (oracle
    // `_snapshot_for` builds one state per branch reference).
    fn repeated_spawn_fixture() -> ParsedGraph {
        let mut nodes = BTreeMap::new();
        for (prefix, conversation, session) in [
            ("n0", "r", "r"),
            ("n1", "x", "x"),
            ("n2", "y", "y"),
            ("n3", "x", "x#3"),
        ] {
            nodes.insert(format!("{prefix}_0"), lnode(conversation, session, 0));
            nodes.insert(
                format!("{prefix}_1"),
                lnode(conversation, session, 2_000_000),
            );
        }
        ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn warmup_boundary_keys_chains_by_lineage_session() {
        let g = repeated_spawn_fixture();
        let boundary = warmup_boundary_nodes(&g.graph, 1_000_000.0);
        assert_eq!(
            boundary.keys().cloned().collect::<Vec<_>>(),
            vec![
                "n0_0".to_owned(),
                "n1_0".to_owned(),
                "n2_0".to_owned(),
                "n3_0".to_owned()
            ],
            "one boundary per lineage session, so both copies of `x` prime"
        );
        let sessions: Vec<&str> = boundary
            .values()
            .map(|node| node.metadata["lineage_session"].as_str().unwrap())
            .collect();
        assert_eq!(sessions, ["r", "x", "y", "x#3"]);
    }

    #[test]
    fn rewrite_for_warmup_primes_every_repeated_reference() {
        let warmup = rewrite_for_warmup(&repeated_spawn_fixture(), 1_000_000.0);
        assert_eq!(
            warmup.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec![
                "n0_0".to_owned(),
                "n1_0".to_owned(),
                "n2_0".to_owned(),
                "n3_0".to_owned()
            ]
        );
        assert_eq!(warmup.graph.edges.len(), 4);
        assert!(
            warmup
                .graph
                .edges
                .iter()
                .all(|edge| edge.source == START_NODE_ID)
        );
    }

    // Control: without `lineage_session` the chain falls back to
    // `conversation_id`, so nodes sharing it still form ONE chain (one
    // boundary, the last pre-`t*` node) even across distinct node ids.
    #[test]
    fn warmup_boundary_without_lineage_session_keys_by_conversation_id() {
        let mut nodes = BTreeMap::new();
        nodes.insert("a".to_owned(), rnode("x", 0));
        nodes.insert("b".to_owned(), rnode("x", 500_000));
        nodes.insert("c".to_owned(), rnode("x", 2_000_000));
        let g = ParsedGraph {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: Vec::new(),
                ..Default::default()
            },
            ..Default::default()
        };
        let boundary = warmup_boundary_nodes(&g.graph, 1_000_000.0);
        assert_eq!(
            boundary.keys().cloned().collect::<Vec<_>>(),
            vec!["b".to_owned()]
        );
    }

    #[test]
    fn rewrite_for_warmup_tstar_zero_yields_empty_graph() {
        let warmup = rewrite_for_warmup(&warmup_fixture(), 0.0);
        assert!(warmup.graph.nodes.is_empty());
        assert!(warmup.graph.edges.is_empty());
    }

    #[test]
    fn rewrite_for_warmup_tstar_negative_yields_empty_graph() {
        let warmup = rewrite_for_warmup(&warmup_fixture(), -5.0);
        assert!(warmup.graph.nodes.is_empty());
        assert!(warmup.graph.edges.is_empty());
    }

    // Linear chain `n0 -> n1 -> n2 -> n3` at arrivals 0/1e6/2e6/3e6 us, edges
    // START->n0, n0->n1, n1->n2, n2->n3, n3->END (each inter-node edge carries
    // an end-anchored `delay_after_predecessor_us = 1e6`).
    fn frontier_fixture() -> ParsedGraph {
        let mut nodes = BTreeMap::new();
        nodes.insert("n0".to_owned(), node(0, &[]));
        nodes.insert("n1".to_owned(), node(1_000_000, &["n0_out"]));
        nodes.insert("n2".to_owned(), node(2_000_000, &["n1_out"]));
        nodes.insert("n3".to_owned(), node(3_000_000, &["n2_out"]));
        let edges = vec![
            edge("START", "n0", None, Some(0.0)),
            edge("n0", "n1", Some(1_000_000.0), None),
            edge("n1", "n2", Some(1_000_000.0), None),
            edge("n2", "n3", Some(1_000_000.0), None),
            edge("n3", "END", None, None),
        ];
        parsed(nodes, edges)
    }

    fn set(ids: &[&str]) -> HashSet<String> {
        ids.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn frontier_drops_pre_tstar_and_executed_nodes_at_full_origin_offset() {
        // t*=1e6 drops n0 (arrival 0 < t*); executed={n1} drops n1 mid-graph.
        // Survivors n2, n3. n2 lost pred n1 (dropped) -> re-root from START at
        // the full recorded offset 2e6 - t*=1e6.
        let chopped = chop_trie_at_frontier(&frontier_fixture(), 1_000_000.0, &set(&["n1"]));

        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["n2".to_owned(), "n3".to_owned()]
        );
        // n2 lost its only pred -> inputs rescoped to empty; n3 keeps n2_out.
        assert!(llm(&chopped.graph.nodes["n2"]).inputs.is_empty());
        assert_eq!(llm(&chopped.graph.nodes["n3"]).inputs.len(), 1);
        assert_eq!(llm(&chopped.graph.nodes["n3"]).inputs[0].channel, "n2_out");
        // Kept inter-survivor n2->n3 verbatim; re-root START->n2 at residual.
        assert_eq!(
            edge_tuples(&chopped),
            vec![
                ("n2".to_owned(), "n3".to_owned(), None, Some(1_000_000.0)),
                ("START".to_owned(), "n2".to_owned(), Some(1_000_000.0), None),
            ]
        );
    }

    #[test]
    fn frontier_keeps_full_offsets_beyond_sixty_seconds() {
        let mut graph = frontier_fixture();
        replace_node(&mut graph, "n2", node(200_000_000, &["n1_out"]));
        let chopped = chop_trie_at_frontier(&graph, 1_000_000.0, &set(&["n1"]));
        assert!(edge_tuples(&chopped).contains(&(
            "START".to_owned(),
            "n2".to_owned(),
            Some(199_000_000.0),
            None,
        )));
    }

    #[test]
    fn returned_and_pending_frontiers_keep_full_next_turn_offset() {
        for is_returned in [true, false] {
            let origin = if is_returned { 0 } else { 1_000_000 };
            let mut graph = frontier_fixture();
            replace_node(&mut graph, "n1", node(origin + 30_000_000, &["n0_out"]));
            let executed = if is_returned { set(&["n0"]) } else { set(&[]) };
            let chopped = chop_trie_at_frontier(&graph, origin as f64, &executed);
            assert!(edge_tuples(&chopped).contains(&(
                "START".to_owned(),
                "n1".to_owned(),
                Some(30_000_000.0),
                None,
            )));
        }
    }

    #[test]
    fn frontier_tstar_zero_still_drops_executed_no_early_return() {
        // Unlike chop_trie_at_tstar, t*<=0 does NOT short-circuit: executed
        // nodes are still dropped. executed={n0,n2} -> survivors n1, n3.
        // n1 and n3 retain their full source offsets 1e6 and 3e6.
        let chopped = chop_trie_at_frontier(&frontier_fixture(), 0.0, &set(&["n0", "n2"]));
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["n1".to_owned(), "n3".to_owned()]
        );
        assert!(llm(&chopped.graph.nodes["n1"]).inputs.is_empty());
        assert!(llm(&chopped.graph.nodes["n3"]).inputs.is_empty());
        assert_eq!(
            edge_tuples(&chopped),
            vec![
                ("START".to_owned(), "n1".to_owned(), Some(1_000_000.0), None),
                ("START".to_owned(), "n3".to_owned(), Some(3_000_000.0), None),
            ]
        );
    }

    // AND-fan-in `j` depends on both `a1` (recorded chain pred) and `x` (a
    // binding pred). Dropping `x` while `a1` survives exercises the
    // fold-into-kept-survivor path: `j` is NOT re-rooted (it keeps a1->j) but
    // x->j's residual is folded into `j.min_start_delay_us`.
    fn fold_fixture() -> ParsedGraph {
        let mut nodes = BTreeMap::new();
        nodes.insert("a0".to_owned(), node(0, &[]));
        nodes.insert("a1".to_owned(), node(1_000_000, &["a0_out"]));
        nodes.insert("x".to_owned(), node(1_000_000, &[]));
        nodes.insert("j".to_owned(), node(2_000_000, &["a1_out", "x_out"]));
        let edges = vec![
            edge("START", "a0", None, Some(0.0)),
            edge("a0", "a1", Some(1_000_000.0), None),
            edge("START", "x", None, Some(1_000_000.0)),
            edge("a1", "j", Some(500_000.0), None),
            edge("x", "j", Some(800_000.0), None),
        ];
        parsed(nodes, edges)
    }

    #[test]
    fn frontier_folds_full_origin_offset_into_kept_join() {
        // t*=5e5 drops a0 (pre-t*); executed={x} drops the binding pred x.
        // Survivors a1, j. a1 re-roots at its full offset 1e6 - t*=5e5.
        // j keeps a1->j and its full replay gate 2e6 - t*=1.5e6 node-level.
        // j's inputs rescope to just a1_out (x_out dropped).
        let chopped = chop_trie_at_frontier(&fold_fixture(), 500_000.0, &set(&["x"]));
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            vec!["a1".to_owned(), "j".to_owned()]
        );
        assert!(llm(&chopped.graph.nodes["a1"]).inputs.is_empty());
        assert_eq!(llm(&chopped.graph.nodes["a1"]).min_start_delay_us, None);
        // j: binding x_out dropped, a1_out kept; residual folded node-level.
        assert_eq!(llm(&chopped.graph.nodes["j"]).inputs.len(), 1);
        assert_eq!(llm(&chopped.graph.nodes["j"]).inputs[0].channel, "a1_out");
        assert_eq!(
            llm(&chopped.graph.nodes["j"]).min_start_delay_us,
            Some(1_500_000.0)
        );
        // Keep a1->j; re-root START->a1 at 0.5s. No START->j.
        assert_eq!(
            edge_tuples(&chopped),
            vec![
                ("a1".to_owned(), "j".to_owned(), None, Some(500_000.0)),
                ("START".to_owned(), "a1".to_owned(), Some(500_000.0), None),
            ]
        );
    }

    /// One lowered `dag_jsonl` root: `p` (0 / 10 / 20 s) spawns `c` at turn 0
    /// and joins it at turn 2; `c` sends its two turns at `child_ms`. Each
    /// node's `arrival_offset_us` is stamped from its recorded turn timestamp,
    /// as the graph loop plan stamps it.
    fn lowered_spawn_join(child_ms: [u64; 2]) -> ParsedGraph {
        let mut p0 = timed_turn("p0", 0);
        p0["spawns"] = json!([{"children":["c"],"join_at":2}]);
        lowered_root(json!([
            {"session_id":"p","turns":[p0, timed_turn("p1", 10_000), timed_turn("p2", 20_000)]},
            {"session_id":"c","turns":[timed_turn("c0", child_ms[0]), timed_turn("c1", child_ms[1])]},
        ]))
    }

    fn timed_turn(text: &str, ms: u64) -> serde_json::Value {
        json!({"messages":[{"role":"user","content":text}],"timestamp":ms,"max_tokens":4})
    }

    /// Lower `records` (one root tree) and stamp each node's
    /// `arrival_offset_us` from its recorded turn timestamp.
    fn lowered_root(records: serde_json::Value) -> ParsedGraph {
        use crate::dataset::graph_input_config::GraphInputConfig;
        use crate::dataset::loader::{DatasetSource, LoadConfig};
        use aiperf_core::model::graph::input::TURN_TIMESTAMP_METADATA;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let bundle = runtime
            .block_on(crate::graph::input::compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Inline(records)),
                    root_limit: None,
                },
                &TiktokenTokenizer::builtin(),
            ))
            .unwrap();
        assert_eq!(bundle.programs.len(), 1, "one root tree");
        let mut graph = bundle.programs[0].profiling.graph.clone();
        for node in Arc::make_mut(&mut graph.nodes).values_mut() {
            let node = node.as_llm_mut().unwrap();
            let ms = node.metadata[TURN_TIMESTAMP_METADATA].as_f64().unwrap();
            node.metadata
                .insert("arrival_offset_us".to_owned(), json!(ms * 1_000.0));
        }
        ParsedGraph {
            graph,
            ..Default::default()
        }
    }

    /// The node id of `conversation`'s turn `turn` in `graph`.
    fn turn_node(graph: &GraphRecord, conversation: &str, turn: u64) -> String {
        let mut copies = turn_copies(graph, conversation, turn);
        assert_eq!(copies.len(), 1, "{conversation}:{turn} lowered once");
        copies.remove(0)
    }

    /// The node ids of every lowered copy of `conversation`'s turn `turn`.
    fn turn_copies(graph: &GraphRecord, conversation: &str, turn: u64) -> Vec<String> {
        graph
            .nodes
            .iter()
            .filter(|(_, node)| {
                node.as_llm().is_some_and(|node| {
                    node.metadata["conversation_id"] == conversation
                        && node.metadata["turn_index"] == turn
                })
            })
            .map(|(nid, _)| nid.clone())
            .collect()
    }

    fn start_delay(graph: &GraphRecord, nid: &str) -> Option<f64> {
        graph
            .edges
            .iter()
            .find(|edge| edge.source == START_NODE_ID && edge.target == nid)
            .and_then(|edge| edge.min_start_delay_us)
    }

    #[test]
    fn chop_keeps_a_lowered_spawn_join_on_a_live_child() {
        let parsed = lowered_spawn_join([1_000, 16_000]);
        let p2 = turn_node(&parsed.graph, "p", 2);
        let c1 = turn_node(&parsed.graph, "c", 1);
        let c1_output = parsed.graph.nodes[&c1].output().to_owned();
        // The lowering names outputs `reply_*`, never `{nid}_out`, and records
        // the join as `p:2`'s requirement on `c`'s terminal channel.
        assert!(c1_output.starts_with("reply_"), "{c1_output}");
        let channels = |graph: &GraphRecord| -> Vec<String> {
            graph.nodes[&p2]
                .input_requirements()
                .iter()
                .map(|requirement| requirement.channel.clone())
                .collect()
        };
        assert_eq!(channels(&parsed.graph), std::slice::from_ref(&c1_output));

        // At 15.5 s `p:2` waits at its join while `c:1` is still to come.
        let chopped = chop_trie_at_tstar(&parsed, 15_500_000.0);
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from([p2.clone(), c1.clone()])
        );
        assert_eq!(channels(&chopped.graph), std::slice::from_ref(&c1_output));
        // `p:2` lost its chain predecessor, so it is re-rooted at its recorded
        // join deadline, and the kept requirement still gates it on `c:1`.
        assert_eq!(start_delay(&chopped.graph, &p2), Some(4_500_000.0));
        assert_eq!(start_delay(&chopped.graph, &c1), Some(500_000.0));

        // The handoff frontier keeps the join while `c:1` has not executed and
        // drops it once warmup executed `c:1`.
        let pending = chop_trie_at_frontier(&parsed, 15_500_000.0, &HashSet::new());
        assert_eq!(channels(&pending.graph), [c1_output]);
        let executed = chop_trie_at_frontier(&parsed, 15_500_000.0, &HashSet::from([c1]));
        assert!(channels(&executed.graph).is_empty());
    }

    #[test]
    fn chop_drops_a_lowered_join_whose_children_all_finished_before_tstar() {
        let parsed = lowered_spawn_join([1_000, 5_000]);
        let p2 = turn_node(&parsed.graph, "p", 2);
        assert_eq!(parsed.graph.nodes[&p2].input_requirements().len(), 1);

        let chopped = chop_trie_at_tstar(&parsed, 15_500_000.0);
        // Only `p:2` is left: nothing writes its join channel any more, so it
        // leads its tree from START at its recorded offset, ungated.
        assert_eq!(
            chopped.graph.nodes.keys().cloned().collect::<Vec<_>>(),
            std::slice::from_ref(&p2)
        );
        assert!(chopped.graph.nodes[&p2].input_requirements().is_empty());
        assert_eq!(start_delay(&chopped.graph, &p2), Some(4_500_000.0));
        assert_eq!(chopped.graph.edges.len(), 1);
    }

    /// A conversation SPAWNed twice lowers into two copies, each with its own
    /// lineage session and terminal channel; the parent joins both, and the
    /// chop keeps each copy's requirement on its own live terminal.
    #[test]
    fn chop_keeps_each_repeated_spawn_copys_own_join() {
        let mut r0 = timed_turn("r0", 0);
        r0["spawns"] = json!([{"children":["x"],"join_at":2}]);
        let mut r1 = timed_turn("r1", 10_000);
        r1["spawns"] = json!([{"children":["x"],"join_at":2}]);
        let parsed = lowered_root(json!([
            {"session_id":"r","turns":[r0, r1, timed_turn("r2", 20_000)]},
            {"session_id":"x","turns":[timed_turn("x0", 12_000), timed_turn("x1", 16_000)]},
        ]));
        let r2 = turn_node(&parsed.graph, "r", 2);
        let copies = turn_copies(&parsed.graph, "x", 1);
        assert_eq!(copies.len(), 2, "one copy per SPAWN reference");
        let sessions: BTreeSet<&str> = copies
            .iter()
            .map(|nid| {
                parsed.graph.nodes[nid].as_llm().unwrap().metadata["lineage_session"]
                    .as_str()
                    .unwrap()
            })
            .collect();
        assert_eq!(sessions.len(), 2, "distinct lineage sessions: {sessions:?}");
        let terminals: BTreeSet<String> = copies
            .iter()
            .map(|nid| parsed.graph.nodes[nid].output().to_owned())
            .collect();
        assert_eq!(terminals.len(), 2, "each copy writes its own channel");
        let joins = |graph: &GraphRecord| -> BTreeSet<String> {
            graph.nodes[&r2]
                .input_requirements()
                .iter()
                .map(|requirement| requirement.channel.clone())
                .collect()
        };
        assert_eq!(joins(&parsed.graph), terminals);

        let chopped = chop_trie_at_tstar(&parsed, 15_500_000.0);
        assert_eq!(joins(&chopped.graph), terminals);
        // Once warmup executed one copy, only the other copy's join remains.
        let executed = HashSet::from([copies[0].clone()]);
        let frontier = chop_trie_at_frontier(&parsed, 15_500_000.0, &executed);
        assert_eq!(
            joins(&frontier.graph),
            BTreeSet::from([parsed.graph.nodes[&copies[1]].output().to_owned()])
        );
    }
}
