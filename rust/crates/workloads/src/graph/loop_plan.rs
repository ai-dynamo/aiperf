// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AgentPerf v2 loop laid out over graph programs.
//!
//! A loop scenario (`ScenarioSpec.loop_rules`) spaces one lane per
//! concurrency slot evenly along the timeline the roots' turn timestamps
//! define ([`LoopLayout`]). On the graph engine every root is one lowered
//! [`GraphTracePlan`], so a lane's live state at its entry instant is that plan
//! chopped at the instant ([`chop_trie_at_tstar`]) and its priming requests
//! are the chop's boundary turns ([`warmup_boundary_nodes`]): one request per
//! chain (root or subagent) that sent a turn before the instant and has one
//! after it, each carrying that chain's full prompt.
//!
//! This module is pure: it builds the immutable plan once per run and stamps a
//! lane's instance plan for its current loop position. The phase runtime owns
//! lane recycling, slice completion and phase termination.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::agentx::loop_layout::{LoopLaneCursor, LoopLayout, LoopLayoutError, LoopRootBounds};
use crate::agentx::scenario::LoopRules;
use crate::graph::snapshot::{chop_trie_at_tstar, warmup_boundary_nodes};
use aiperf_core::model::graph::input::{
    ARRIVAL_OFFSET_US_METADATA, LOOP_OUTSIDE_SLICE_METADATA, LOOP_PRIMER_METADATA,
    LOOP_SLICE_LANE_METADATA, TURN_TIMESTAMP_METADATA,
};
use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode, ParsedGraph,
    START_NODE_ID, StaticEdge, TraceRecord,
};
use aiperf_core::model::graph::timing::{TimingRangeError, milliseconds_to_microseconds};
use anyhow::{Result, bail, ensure};

const MICROS_PER_MILLI: f64 = 1_000.0;

/// Recorded timeline position of one LLM node (`dag_jsonl` turn `timestamp`),
/// or `None` when the turn has none.
#[must_use]
pub fn node_timestamp_ms(node: &LlmNode) -> Option<f64> {
    node.metadata
        .get(TURN_TIMESTAMP_METADATA)
        .and_then(serde_json::Value::as_f64)
        .filter(|value| value.is_finite())
}

/// Stamp a timed node's recorded start, relative to `zero_ms`, as its
/// [`ARRIVAL_OFFSET_US_METADATA`] floor in microseconds, checked against the
/// graph clock's signed-nanosecond domain. An instant before `zero_ms` is
/// stamped at zero: its floor is already due when the schedule starts.
/// Returns the stamped offset, or `None` (stamping nothing) for an untimed
/// node. The loop scenario and a `dag_jsonl` fixed schedule share this one
/// stamp.
///
/// # Errors
/// Returns the [`TimingRangeError`] of an offset the clock cannot hold.
pub(crate) fn stamp_arrival_offset(
    node: &mut LlmNode,
    zero_ms: f64,
) -> std::result::Result<Option<f64>, TimingRangeError> {
    let Some(timestamp_ms) = node_timestamp_ms(node) else {
        return Ok(None);
    };
    let offset_us = milliseconds_to_microseconds((timestamp_ms - zero_ms).max(0.0))?;
    node.metadata.insert(
        ARRIVAL_OFFSET_US_METADATA.into(),
        serde_json::Value::from(offset_us),
    );
    Ok(Some(offset_us))
}

/// One lane's initial work.
#[derive(Debug, Clone)]
pub struct GraphLoopLane {
    /// The lane's first replay: its root chopped at the lane's entry instant
    /// (burn-in included), or the next root from its start when the entry
    /// falls past every live turn of its root.
    pub first: GraphTracePlan,
    /// The lane's priming requests (one per chain live at the entry instant,
    /// one-token cap, ramp delays on their `START` edges); `None` when nothing
    /// was live before the entry.
    pub primer: Option<GraphTracePlan>,
}

/// How one stamped lane instance relates to its lane's slice.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoopInstanceStamp {
    /// LLM nodes recorded past the end of the lane's slice: the first of them
    /// to return finishes the lane.
    pub past_slice_nodes: BTreeSet<String>,
    /// LLM nodes with no timestamp, stamped outside every slice.
    pub untimed_nodes: Vec<String>,
}

/// The immutable loop plan of one run: layout, per-root plans and each lane's
/// initial work.
#[derive(Debug, Clone)]
pub struct GraphLoopPlan {
    layout: LoopLayout,
    /// Root plans in loop order, with `arrival_offset_us` stamped from turn
    /// timestamps relative to the root tree's first one.
    roots: Vec<GraphTracePlan>,
    lanes: Vec<GraphLoopLane>,
    primer_requests: usize,
}

impl GraphLoopPlan {
    /// Lay `concurrency` lanes out on the loop of `programs`' roots.
    ///
    /// Every program must be a static LLM-only graph and every root tree must
    /// carry at least one finite turn timestamp (oracle `Loop root ... has no
    /// turn timestamps.`). With `burst` (`--burst-phase-starts`) every priming
    /// request fires at once; otherwise the `position`-th of `n` priming
    /// requests (lane order, then root chain first, then children by depth
    /// and authored catalog order) fires `ramp_ms * position / n` after the
    /// first (oracle `agentic_replay` pass 2). `burst` anchors each lane's earliest live
    /// post-entry request at profiling zero and preserves every other chain's
    /// offset relative to that anchor (oracle `_dispatch_snapshot_for_profiling`).
    pub fn build(
        programs: &[GraphTraceProgram],
        rules: &LoopRules,
        concurrency: usize,
        burst: bool,
    ) -> Result<Self> {
        ensure!(
            concurrency > 0,
            "the loop scenario needs a concurrency of at least one lane"
        );
        let mut timed = Vec::with_capacity(programs.len());
        for program in programs {
            ensure!(
                program.is_static_graph_program(),
                "the loop scenario replays static graph programs only; root {:?} is not one",
                program.profiling.trace.id
            );
            timed.push(stamp_arrival_offsets(program.profiling.clone())?);
        }
        let by_id: HashMap<&str, usize> = timed
            .iter()
            .enumerate()
            .map(|(index, (plan, _, _))| (plan.trace.id.as_str(), index))
            .collect();
        ensure!(
            by_id.len() == timed.len(),
            "the loop scenario needs unique root ids"
        );
        let bounds = timed.iter().map(|(plan, start_ms, end_ms)| LoopRootBounds {
            id: plan.trace.id.as_str(),
            start_ms: *start_ms,
            end_ms: *end_ms,
        });
        let (layout, starts) = LoopLayout::build_timeline(
            bounds,
            rules,
            concurrency,
            |root, instant_ms| -> Result<Option<(GraphTracePlan, f64)>, LoopLayoutError> {
                // The layout names only roots it was given, so a miss is a
                // broken layout, not an empty pool.
                let index = by_id
                    .get(root)
                    .copied()
                    .ok_or(LoopLayoutError::InvalidLayout(
                        "the layout named a root that is not in the loop pool",
                    ))?;
                let (plan, start_ms, _) = &timed[index];
                Ok(live_at(plan, (instant_ms - start_ms) * MICROS_PER_MILLI))
            },
        )?;

        let mut primers = Vec::with_capacity(concurrency);
        let mut lanes = Vec::with_capacity(concurrency);
        for (lane, (mut first, t_star_us)) in starts.into_iter().enumerate() {
            let entry = layout.lanes()[lane];
            let root_id = layout.roots()[entry.root_index].as_str();
            let (root, _, _) = &timed[by_id[root_id]];
            primers.push(boundary_primers(root, t_star_us));
            if burst {
                // The oracle anchors only the lane's earliest post-t* request
                // at profiling zero. Every other chain keeps its recorded
                // offset relative to that anchor.
                first.graph = anchor_leading_start_offsets(&first.graph);
            }
            lanes.push(GraphLoopLane {
                first,
                primer: None,
            });
        }
        let primer_requests: usize = primers.iter().map(Vec::len).sum();
        let ramp_ms = layout.ramp_ms();
        let mut position = 0_usize;
        for (lane, nodes) in primers.into_iter().enumerate() {
            if nodes.is_empty() {
                continue;
            }
            let entry = layout.lanes()[lane];
            let root_id = layout.roots()[entry.root_index].as_str();
            let (root, _, _) = &timed[by_id[root_id]];
            let mut graph_nodes = BTreeMap::new();
            let mut edges = Vec::with_capacity(nodes.len());
            for (node_id, mut node) in nodes {
                // Oracle pass 2: lead = ramp * (1 - position / n), fired at
                // max_lead - lead with max_lead = ramp (position 0).
                let offset_ms = if burst {
                    0.0
                } else {
                    let lead_ms = ramp_ms * (1.0 - position as f64 / primer_requests as f64);
                    ramp_ms - lead_ms
                };
                position += 1;
                node.inputs.clear();
                node.min_start_delay_us = None;
                node.max_tokens = Some(1);
                node.metadata
                    .insert(LOOP_PRIMER_METADATA.into(), serde_json::Value::Bool(true));
                edges.push(StaticEdge {
                    source: START_NODE_ID.to_owned(),
                    target: node_id.clone(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: (offset_ms > 0.0).then_some(offset_ms * MICROS_PER_MILLI),
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                });
                graph_nodes.insert(node_id, ExecutableGraphNode::Llm(node));
            }
            // The primer keeps the root's identity and topology tables but
            // replaces its nodes and edges, so neither is copied from the root.
            lanes[lane].primer = Some(GraphTracePlan {
                graph: GraphRecord {
                    programs: root.graph.programs.clone(),
                    program_channels: root.graph.program_channels.clone(),
                    version: root.graph.version.clone(),
                    system: root.graph.system.clone(),
                    state: root.graph.state.clone(),
                    nodes: Arc::new(graph_nodes),
                    edges,
                },
                trace: root.trace.clone(),
                arrival_offset_ns: root.arrival_offset_ns,
            });
        }
        let roots = layout
            .roots()
            .iter()
            .map(|root| timed[by_id[root.as_str()]].0.clone())
            .collect();
        Ok(Self {
            layout,
            roots,
            lanes,
            primer_requests,
        })
    }

    /// The loop layout: roots, lanes, slices and their arithmetic.
    #[must_use]
    pub fn layout(&self) -> &LoopLayout {
        &self.layout
    }

    /// Each lane's initial work, in lane order.
    #[must_use]
    pub fn lanes(&self) -> &[GraphLoopLane] {
        &self.lanes
    }

    /// The full plan of the root at `root_index` in loop order.
    #[must_use]
    pub fn root_plan(&self, root_index: usize) -> Option<&GraphTracePlan> {
        self.roots.get(root_index)
    }

    /// Number of priming requests across every lane.
    #[must_use]
    pub fn primer_requests(&self) -> usize {
        self.primer_requests
    }

    /// Whether each lane primes, in lane order.
    #[must_use]
    pub fn primed_lanes(&self) -> Vec<bool> {
        self.lanes
            .iter()
            .map(|lane| lane.primer.is_some())
            .collect()
    }

    /// The loop's structural digest, which a controller-driven lane instance
    /// carries so a worker group refuses an instance of a different loop
    /// ([`crate::scheduling::credit_work::graph_loop::graph_loop_digest`]).
    pub fn digest(&self) -> Result<[u8; 32]> {
        crate::scheduling::credit_work::graph_loop::graph_loop_digest(
            &self.layout,
            &self.primed_lanes(),
        )
    }

    /// Build `lane`'s replay instance after `advances` loop advances of its
    /// cursor from its entry, stamped for that position: the lane's chopped
    /// first replay at `0`, else the full root the cursor reached. The lane
    /// driver and a controller-driven worker group build instances through
    /// this one function, so both stamp the same nodes.
    pub fn replay_instance(
        &self,
        lane: usize,
        advances: u64,
    ) -> Result<(GraphTracePlan, LoopInstanceStamp)> {
        let cursor = self.layout.cursor_after(lane, advances).ok_or_else(|| {
            anyhow::anyhow!(
                "loop lane {lane} after {advances} advance(s) is outside the loop's {} lane(s)",
                self.lanes.len()
            )
        })?;
        let mut plan = if advances == 0 {
            self.lanes[lane].first.clone()
        } else {
            self.roots
                .get(cursor.root_index())
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!("loop root {} has no graph plan", cursor.root_index())
                })?
        };
        let stamp = self.stamp_instance(&mut plan, &cursor);
        Ok((plan, stamp))
    }

    /// Stamp each LLM node of a lane instance with its slice membership for the
    /// lane's current loop position (oracle `_mark_outside_slice`): a node in
    /// the lane's slice gets `loop_slice_lane`, any other node
    /// `loop_outside_slice`. The cursor does not move while one instance runs
    /// (the oracle advances it only when the lane recycles), so stamping at
    /// build time equals stamping at issue time.
    pub fn stamp_instance(
        &self,
        plan: &mut GraphTracePlan,
        cursor: &LoopLaneCursor,
    ) -> LoopInstanceStamp {
        let mut stamp = LoopInstanceStamp::default();
        let lane = cursor.lane();
        for (node_id, node) in std::sync::Arc::make_mut(&mut plan.graph.nodes).iter_mut() {
            let Some(node) = node.as_llm_mut() else {
                continue;
            };
            let Some(timestamp_ms) = node_timestamp_ms(node) else {
                stamp.untimed_nodes.push(node_id.clone());
                node.metadata.insert(
                    LOOP_OUTSIDE_SLICE_METADATA.into(),
                    serde_json::Value::Bool(true),
                );
                continue;
            };
            if self.layout.in_slice(cursor, timestamp_ms) {
                node.metadata.insert(
                    LOOP_SLICE_LANE_METADATA.into(),
                    serde_json::Value::from(lane as u64),
                );
            } else {
                node.metadata.insert(
                    LOOP_OUTSIDE_SLICE_METADATA.into(),
                    serde_json::Value::Bool(true),
                );
            }
            if self.layout.past_slice(cursor, timestamp_ms) {
                stamp.past_slice_nodes.insert(node_id.clone());
            }
        }
        stamp
    }
}

/// Anchor one lane's earliest dispatchable post-entry request at zero while
/// preserving the recorded offsets of its other live chains.
///
/// Only real delays on leading chains count: a chain whose delay is absent
/// (already at zero, or carried by neither its `START` edge nor its node)
/// contributes nothing, so an edge-encoded delay is never mistaken for a zero
/// anchor. A `START` edge targeting a node with a real predecessor is not a
/// leading chain and participates in neither selection nor subtraction.
///
/// A node gated on input channels (a parent waiting at a SPAWN join, the
/// oracle's `waiting_on_children`) is not dispatchable, so it never selects
/// the anchor, but its re-rooted join deadline shifts by the same anchor as
/// every other request of the lane (`_dispatch_snapshot_for_profiling`
/// `join_release_delays_ms` in the Python oracle at `a56e98737861`; this
/// field is absent from the `62510dc2b` reference).
fn anchor_leading_start_offsets(graph: &GraphRecord) -> GraphRecord {
    let has_real_pred: std::collections::HashSet<&str> = graph
        .edges
        .iter()
        .filter(|edge| edge.source != START_NODE_ID)
        .map(|edge| edge.target.as_str())
        .collect();
    let is_dispatchable = |node_id: &str| {
        !has_real_pred.contains(node_id)
            && graph
                .nodes
                .get(node_id)
                .and_then(ExecutableGraphNode::as_llm)
                .is_none_or(|node| node.inputs.is_empty())
    };
    let anchor = graph
        .edges
        .iter()
        .filter(|edge| edge.source == START_NODE_ID && is_dispatchable(edge.target.as_str()))
        .filter_map(|edge| edge.min_start_delay_us)
        .chain(graph.nodes.iter().filter_map(|(node_id, node)| {
            is_dispatchable(node_id.as_str())
                .then(|| node.as_llm().and_then(|node| node.min_start_delay_us))
                .flatten()
        }))
        .fold(f64::INFINITY, f64::min);
    if !anchor.is_finite() || anchor <= 0.0 {
        return graph.clone();
    }
    let mut anchored = graph.clone();
    for edge in &mut anchored.edges {
        if edge.source == START_NODE_ID
            && !has_real_pred.contains(edge.target.as_str())
            && let Some(delay) = edge.min_start_delay_us
        {
            edge.min_start_delay_us = Some((delay - anchor).max(0.0));
        }
    }
    for (node_id, node) in Arc::make_mut(&mut anchored.nodes).iter_mut() {
        if !has_real_pred.contains(node_id.as_str())
            && let Some(node) = node.as_llm_mut()
            && let Some(delay) = node.min_start_delay_us
        {
            node.min_start_delay_us = Some((delay - anchor).max(0.0));
        }
    }
    anchored
}

/// Stamp `arrival_offset_us` on every timed LLM node relative to the root
/// tree's first timestamp, returning the plan and the tree's recorded bounds.
fn stamp_arrival_offsets(mut plan: GraphTracePlan) -> Result<(GraphTracePlan, f64, f64)> {
    let id = plan.trace.id.clone();
    let mut bounds: Option<(f64, f64)> = None;
    for node in plan.graph.nodes.values() {
        match node {
            ExecutableGraphNode::Llm(node) => {
                if let Some(timestamp) = node_timestamp_ms(node) {
                    bounds = Some(bounds.map_or((timestamp, timestamp), |(lo, hi)| {
                        (lo.min(timestamp), hi.max(timestamp))
                    }));
                }
            }
            ExecutableGraphNode::Tool(_) => {
                bail!("the loop scenario replays LLM-only graphs; root {id:?} has a tool node")
            }
            ExecutableGraphNode::NoRequest(_) => {
                bail!(
                    "the loop scenario replays LLM-only graphs; root {id:?} has a request-free node"
                )
            }
        }
    }
    let (start_ms, end_ms) = bounds.ok_or_else(|| LoopLayoutError::UntimedRoot(id.clone()))?;
    for (node_id, node) in std::sync::Arc::make_mut(&mut plan.graph.nodes).iter_mut() {
        let Some(node) = node.as_llm_mut() else {
            continue;
        };
        stamp_arrival_offset(node, start_ms).map_err(|error| {
            anyhow::anyhow!(
                "root {id:?} node {node_id:?} has a recorded timestamp the graph clock \
                 cannot place: {error}"
            )
        })?;
    }
    Ok((plan, start_ms, end_ms))
}

/// The root's live remainder at `t_star_us` from its tree start, or `None`
/// when nothing of it is left to send.
fn live_at(plan: &GraphTracePlan, t_star_us: f64) -> Option<(GraphTracePlan, f64)> {
    if t_star_us <= 0.0 {
        return Some((plan.clone(), 0.0));
    }
    let chopped = chop_trie_at_tstar(&single_trace_parsed(plan), t_star_us);
    (chopped.graph.llm_node_count() > 0).then(|| {
        (
            GraphTracePlan {
                graph: chopped.graph,
                trace: plan.trace.clone(),
                arrival_offset_ns: plan.arrival_offset_ns,
            },
            t_star_us,
        )
    })
}

/// The chain boundary turns live at `t_star_us`, root chain first, then
/// children by agent depth and then authored catalog order.
///
/// The lowering allocates node ids as zero-padded ordinals (`n{:08}`) while
/// walking the catalog depth first: pre-session spawns, then each turn's
/// branches in their declared order (foreground forks, background forks,
/// spawn groups), each child conversation fully before its next sibling. The
/// boundary nodes of two sibling chains therefore compare in their authored
/// declaration order, which is the order the oracle's snapshot lists a root's
/// child states (`_snapshot_for` over `branches`, then
/// `child_conversation_ids`). The ordinal comparison ([`lowering_order`]) is
/// numeric, so a node count past the padding width cannot reorder siblings.
///
/// A conversation SPAWNed by more than one branch lowers into one copy per
/// reference, each with its own lineage session (`x`, then `x#<occurrence>`)
/// and agent depth. [`warmup_boundary_nodes`] keys chains by lineage session,
/// so every copy primes at its own position and depth. Among the root's direct
/// children that is the oracle's one state per branch reference; a copy below
/// depth 1 is a grandchild chain, which the oracle does not prime.
fn boundary_primers(plan: &GraphTracePlan, t_star_us: f64) -> Vec<(String, LlmNode)> {
    if t_star_us <= 0.0 {
        return Vec::new();
    }
    let mut nodes: Vec<(u64, String, LlmNode)> = warmup_boundary_nodes(&plan.graph, t_star_us)
        .into_iter()
        .map(|(node_id, node)| {
            let depth = node
                .metadata
                .get("agent_depth")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            (depth, node_id, node.clone())
        })
        .collect();
    nodes.sort_by(|(a_depth, a_id, _), (b_depth, b_id, _)| {
        a_depth
            .cmp(b_depth)
            .then_with(|| lowering_order(a_id).cmp(&lowering_order(b_id)))
    });
    nodes
        .into_iter()
        .map(|(_, node_id, node)| (node_id, node))
        .collect()
}

/// Sort key putting lowered node ids in allocation order: a longer id is a
/// later ordinal once the zero padding is exhausted, and equal-length ids
/// compare digit by digit.
fn lowering_order(node_id: &str) -> (usize, &str) {
    (node_id.len(), node_id)
}

fn single_trace_parsed(plan: &GraphTracePlan) -> ParsedGraph {
    ParsedGraph {
        graph: plan.graph.clone(),
        graphs: BTreeMap::new(),
        traces: vec![TraceRecord {
            id: plan.trace.id.clone(),
            graph_ref: None,
            initial_state: plan.trace.initial_state.clone(),
        }],
    }
}

#[cfg(test)]
mod tests;
