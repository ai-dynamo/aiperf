// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical original-index AgentX tree facts and portable lane plans.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use crate::agentx::trajectory_snapshot::{CanonicalTraceIndex, LaneSnapshot, SnapshotError};
use serde::{Deserialize, Serialize};

/// Static lineage keyed by canonical template identity, never runtime UUID.
#[derive(Debug, Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TreeMemberLineage {
    /// Number of explicit parent links from the canonical root.
    pub depth: u32,
    /// Direct canonical parent, absent only for the root.
    #[serde(deserialize_with = "required_option")]
    pub parent: Option<String>,
}

/// A consuming join on any parent in a canonical tree.
#[derive(Debug, Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JoinGateSpec {
    /// Canonical owner of the consuming request.
    pub parent_template: String,
    /// ORIGINAL reconstructed vector position, never a retained/sliced index.
    pub turn_index: usize,
    /// Logical branch identifier, distinct from a source branch object's ordinal.
    pub branch_id: String,
    /// Known canonical children in source order, including repeated occurrences.
    /// Missing source metadata is skipped, never synthesized as a live child.
    pub required_children: Vec<String>,
}

/// One source branch object; identity is `(parent_template, source_order)`.
#[derive(Debug, Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BranchSpec {
    /// Canonical declaring parent.
    pub parent_template: String,
    /// ORIGINAL declaring request position.
    pub declaring_turn_index: usize,
    /// Contiguous original branch-list ordinal within the parent.
    pub source_order: usize,
    /// Logical identifier used by joins; multiple objects may share it.
    pub branch_id: String,
    /// Raw child occurrences in original order, including absent metadata slots.
    /// Consumers skip absent children without renumbering later occurrences.
    pub child_session_ids: Vec<String>,
    /// FORK waits for parent return; SPAWN can release at admitted issue.
    pub mode_fork: bool,
    /// Whether the branch does not gate parent completion.
    pub background: bool,
    /// Explicit original branch start; runtime may use child-min when absent.
    #[serde(deserialize_with = "required_option")]
    pub start_timestamp_ms: Option<f64>,
    /// Strict original branch-start overlap with the parent's API interval.
    pub overlaps_parent_issue: bool,
}

/// Original recorded interval used for per-tree cross-stream inference.
///
/// `TreeSpec.recorded_intervals` is grouped root first then `children` order;
/// each member has every original position in ascending gap-free `0..len` order.
/// No timestamps are rebased and no history positions are removed.
#[derive(Debug, Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OriginalRecordedTurnInterval {
    /// Canonical stream identity (also the replay dependency stream id).
    pub template_id: String,
    /// ORIGINAL reconstructed vector position.
    pub turn_index: usize,
    /// Finite recorded request start, absent when unknown/nonfinite.
    #[serde(deserialize_with = "required_option")]
    pub timestamp_ms: Option<f64>,
    /// Finite recorded API duration; negative values normalize to zero in inference.
    #[serde(deserialize_with = "required_option")]
    pub api_time_ms: Option<f64>,
    /// Finite recorded continuation delay, before API/timestamp fallback.
    #[serde(deserialize_with = "required_option")]
    pub delay_ms: Option<f64>,
}

/// Unclamped loader block counts at one original reconstructed turn position.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OriginalTurnPrefixBlocks {
    /// Recorded theoretical prefix-cache hits, before per-request clamping.
    pub hit_blocks: i64,
    /// Recorded total blocks; nonpositive values do not contribute a metric.
    pub total_blocks: i64,
}

/// Complete static facts of one canonical tree, including childless roots.
#[derive(Debug, Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TreeSpec {
    /// Real canonical root metadata identity, even for rootless live snapshots.
    pub root: String,
    /// Unique transitive membership in first-appearance source branch order.
    pub children: Vec<String>,
    /// Explicit lineage covering exactly root plus children.
    pub lineage: BTreeMap<String, TreeMemberLineage>,
    /// All parent joins, in member/turn/source declaration order.
    pub joins: Vec<JoinGateSpec>,
    /// All source branch objects, in member/source-ordinal order.
    pub branches: Vec<BranchSpec>,
    /// Full original intervals, grouped by member and original turn position.
    pub recorded_intervals: Vec<OriginalRecordedTurnInterval>,
    /// Full original block-count vectors keyed by canonical member template.
    pub prefix_cache_blocks_by_member: BTreeMap<String, Vec<OriginalTurnPrefixBlocks>>,
    /// Whether profiling gates this tree's turns on the cross-stream
    /// completion frontiers inferred from its recorded intervals. Trace
    /// sources carry them; a `dag_jsonl` tree does not, because the oracle
    /// installs `replay_predecessors` only on Weka trace conversations and a
    /// DAG member's order is owned by its spawns and joins alone.
    #[serde(default = "replay_dependencies_default")]
    pub replay_dependencies: bool,
}

fn replay_dependencies_default() -> bool {
    true
}

/// Invalid canonical topology, static facts, source programs, or lane state.
#[derive(Debug, thiserror::Error)]
pub enum AgenticTreeError {
    /// Duplicate run identity, including the complete rejected coordinate.
    #[error("canonical agentic identity: {0}")]
    Identity(#[from] aiperf_core::dispatch::identity::DuplicateCoordinate),
    /// Source index construction or exact snapshot validation failed.
    #[error("canonical agentic snapshot: {0}")]
    Snapshot(#[from] SnapshotError),
    /// A parent is missing, cyclic, or inconsistent with tree ownership.
    #[error("invalid canonical agentic topology")]
    InvalidTopology,
    /// Branch object ordinals are not contiguous within a parent.
    #[error("invalid canonical agentic branch order")]
    InvalidBranchOrder,
    /// A branch or join refers outside its canonical tree or logical branch.
    #[error("invalid canonical agentic branch reference")]
    InvalidBranchReference,
    /// A join's requirement resolves to a branch object whose declaration does
    /// not strictly precede the join's own original turn; the parked gate
    /// could never release because the declaring turn sits behind — or IS —
    /// the parked turn.
    #[error(
        "invalid canonical agentic join order: join at {parent_template} turn {join_turn} binds branch {branch_id:?} declared at turn {declaration_turn}, not strictly before it"
    )]
    InvalidJoinOrder {
        /// Canonical parent owning both the join and the branch objects.
        parent_template: String,
        /// Logical branch identifier the join consumes.
        branch_id: String,
        /// The join's original parent turn index.
        join_turn: usize,
        /// The declaring turn the requirement resolves to.
        declaration_turn: usize,
    },
    /// Original intervals are incomplete or contain unrepresentable arithmetic.
    #[error("invalid canonical agentic recorded intervals")]
    InvalidInterval,
    /// Portable facts do not match the restored full canonical dataset.
    #[error("canonical agentic plan differs from its source dataset")]
    SourceMismatch,
}

/// Build full unsliced tree facts; no suffix parsing or sliced-parent fallback.
pub fn build_tree_specs(
    source: &[ReconstructedConversation],
) -> Result<Vec<TreeSpec>, AgenticTreeError> {
    CanonicalTraceIndex::build(source)?;
    let lookup: BTreeMap<_, _> = source
        .iter()
        .map(|conversation| (conversation.session_id.as_str(), conversation))
        .collect();
    let mut roots = BTreeMap::new();
    let mut lineages = BTreeMap::new();
    for conversation in source {
        if conversation.session_id.is_empty() {
            return Err(AgenticTreeError::InvalidTopology);
        }
        let mut current = conversation;
        let mut visited = BTreeSet::new();
        let mut depth = 0_u32;
        loop {
            if !visited.insert(current.session_id.as_str()) {
                return Err(AgenticTreeError::InvalidTopology);
            }
            let Some(parent) = current.parent_conversation_id.as_deref() else {
                break;
            };
            current = lookup
                .get(parent)
                .copied()
                .ok_or(AgenticTreeError::InvalidTopology)?;
            depth = depth
                .checked_add(1)
                .ok_or(AgenticTreeError::InvalidTopology)?;
        }
        roots.insert(
            conversation.session_id.as_str(),
            current.session_id.as_str(),
        );
        lineages.insert(
            conversation.session_id.as_str(),
            TreeMemberLineage {
                depth,
                parent: conversation.parent_conversation_id.clone(),
            },
        );
    }
    // Group every conversation under its root in one pass, preserving source
    // order, so the per-root member walk below never rescans the whole source
    // (O(roots x conversations) lookups on the full dataset).
    let mut members_by_root: BTreeMap<&str, Vec<&ReconstructedConversation>> = BTreeMap::new();
    for conversation in source {
        if let Some(root) = roots.get(conversation.session_id.as_str()) {
            members_by_root.entry(*root).or_default().push(conversation);
        }
    }
    let mut specs = Vec::new();
    for root in source
        .iter()
        .filter(|conversation| conversation.parent_conversation_id.is_none())
    {
        let mut ordered = Vec::new();
        let mut visited = BTreeSet::new();
        collect_members(
            &root.session_id,
            &lookup,
            &roots,
            &mut visited,
            &mut ordered,
        )?;
        // Parent metadata remains complete even for members with no spawn reference.
        for conversation in members_by_root
            .get(root.session_id.as_str())
            .into_iter()
            .flatten()
        {
            collect_members(
                &conversation.session_id,
                &lookup,
                &roots,
                &mut visited,
                &mut ordered,
            )?;
        }
        let mut spec = TreeSpec {
            root: root.session_id.clone(),
            children: ordered.iter().skip(1).map(|id| (*id).to_owned()).collect(),
            lineage: BTreeMap::new(),
            joins: Vec::new(),
            branches: Vec::new(),
            recorded_intervals: Vec::new(),
            prefix_cache_blocks_by_member: BTreeMap::new(),
            replay_dependencies: true,
        };
        for id in ordered {
            let conversation = lookup[id];
            spec.lineage.insert(id.to_owned(), lineages[id].clone());
            spec.prefix_cache_blocks_by_member.insert(
                id.to_owned(),
                conversation
                    .turns
                    .iter()
                    .map(|turn| OriginalTurnPrefixBlocks {
                        hit_blocks: turn.theoretical_prefix_cache_hit_blocks,
                        total_blocks: turn.theoretical_prefix_cache_total_blocks,
                    })
                    .collect(),
            );
            let mut branches = Vec::new();
            // Branch id -> declared children for this member conversation,
            // built once so join validation is a lookup rather than a rescan of
            // every turn's spawn branches per join (O(joins x turns x branches)).
            let mut declared_children: HashMap<&str, Vec<&str>> = HashMap::new();
            for branch in conversation
                .turns
                .iter()
                .flat_map(|turn| &turn.spawn_branch)
            {
                declared_children
                    .entry(branch.branch_id.as_str())
                    .or_default()
                    .extend(branch.child_session_ids.iter().map(String::as_str));
            }
            for (position, turn) in conversation.turns.iter().enumerate() {
                let timestamp_ms = finite(turn.timestamp_ms);
                let api_time_ms = finite(turn.api_time_ms);
                if timestamp_ms
                    .zip(api_time_ms)
                    .is_some_and(|(start, duration)| !(start + duration.max(0.0)).is_finite())
                {
                    return Err(AgenticTreeError::InvalidInterval);
                }
                spec.recorded_intervals.push(OriginalRecordedTurnInterval {
                    template_id: id.to_owned(),
                    turn_index: position,
                    timestamp_ms,
                    api_time_ms,
                    delay_ms: finite(turn.delay_ms),
                });
                for branch in &turn.spawn_branch {
                    branches.push(BranchSpec {
                        parent_template: id.to_owned(),
                        declaring_turn_index: position,
                        source_order: branch.source_order,
                        branch_id: branch.branch_id.clone(),
                        child_session_ids: branch.child_session_ids.clone(),
                        mode_fork: branch.mode_fork,
                        background: branch.background,
                        start_timestamp_ms: finite(branch.start_timestamp_ms),
                        overlaps_parent_issue: branch.overlaps_parent_issue,
                    });
                }
                for join in &turn.join_prerequisite {
                    let declared = declared_children.get(join.branch_id.as_str());
                    if declared.is_none_or(|children| {
                        join.child_session_ids
                            .iter()
                            .any(|child| !children.contains(&child.as_str()))
                    }) {
                        return Err(AgenticTreeError::InvalidBranchReference);
                    }
                    spec.joins.push(JoinGateSpec {
                        parent_template: id.to_owned(),
                        turn_index: position,
                        branch_id: join.branch_id.clone(),
                        required_children: join
                            .child_session_ids
                            .iter()
                            .filter(|child| lookup.contains_key(child.as_str()))
                            .cloned()
                            .collect(),
                    });
                }
            }
            branches.sort_by_key(|branch| branch.source_order);
            if branches
                .iter()
                .enumerate()
                .any(|(position, branch)| position != branch.source_order)
            {
                return Err(AgenticTreeError::InvalidBranchOrder);
            }
            spec.branches.extend(branches);
        }
        validate_join_declaration_order(&spec)?;
        specs.push(spec);
    }
    Ok(specs)
}

/// Reject every join whose required children resolve to a branch object that
/// does not strictly precede the join's own original turn.
///
/// A join gates its parent turn until every required child occurrence is
/// terminal, but a branch fires only when its declaring turn issues or returns
/// — a turn that can never be reached when it sits behind the parked gate, and
/// a same-turn declaration is equally unreleasable: the driver parks the
/// unsatisfied join BEFORE dispatching that turn, so the declaring turn never
/// issues and the branch never fires. The canonical loader always anchors a
/// join strictly after its branch declaration (`branch_join_index` in the
/// agent graph loader), so this fails closed on hand-authored
/// orderings only. Required children bind to candidate occurrences in the same
/// member/source-ordinal order
/// `crate::phase_decision::agentic_replay::instance::TreeShape::build` walks them, so a
/// later re-declaration of the same logical branch does not condemn a join
/// whose requirements all bind to earlier declarations.
pub fn validate_join_declaration_order(spec: &TreeSpec) -> Result<(), AgenticTreeError> {
    for join in &spec.joins {
        let mut candidates: Vec<(&str, usize)> = Vec::new();
        for branch in &spec.branches {
            if branch.parent_template != join.parent_template || branch.branch_id != join.branch_id
            {
                continue;
            }
            for child in &branch.child_session_ids {
                // Children with no canonical source row hold no occurrence and
                // are skipped without renumbering, exactly as in shape wiring.
                if spec.lineage.contains_key(child.as_str()) {
                    candidates.push((child.as_str(), branch.declaring_turn_index));
                }
            }
        }
        let mut cursor = 0;
        for required in &join.required_children {
            let mut bound = None;
            while cursor < candidates.len() {
                let candidate = candidates[cursor];
                cursor += 1;
                if candidate.0 == required.as_str() {
                    bound = Some(candidate);
                    break;
                }
            }
            // Reference integrity is validated by the builder's join loop and
            // re-checked by shape resolution; report an unbound requirement
            // through the same variant.
            let (_, declaration_turn) = bound.ok_or(AgenticTreeError::InvalidBranchReference)?;
            if declaration_turn >= join.turn_index {
                return Err(AgenticTreeError::InvalidJoinOrder {
                    parent_template: join.parent_template.clone(),
                    branch_id: join.branch_id.clone(),
                    join_turn: join.turn_index,
                    declaration_turn,
                });
            }
        }
    }
    Ok(())
}

fn collect_members<'a>(
    id: &'a str,
    lookup: &BTreeMap<&'a str, &'a ReconstructedConversation>,
    roots: &BTreeMap<&'a str, &'a str>,
    visited: &mut BTreeSet<&'a str>,
    ordered: &mut Vec<&'a str>,
) -> Result<(), AgenticTreeError> {
    let mut pending = vec![id];
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        let conversation = lookup
            .get(id)
            .copied()
            .ok_or(AgenticTreeError::InvalidBranchReference)?;
        ordered.push(id);
        let mut branches: Vec<_> = conversation
            .turns
            .iter()
            .flat_map(|turn| &turn.spawn_branch)
            .collect();
        branches.sort_by_key(|branch| branch.source_order);
        for branch in branches.into_iter().rev() {
            for child in branch.child_session_ids.iter().rev() {
                let Some(child_source) = lookup.get(child.as_str()).copied() else {
                    // The oracle skips absent metadata, not the source branch slot.
                    continue;
                };
                if child == roots[id]
                    || roots.get(child.as_str()) != roots.get(id)
                    || child_source.parent_conversation_id.as_deref() != Some(id)
                {
                    return Err(AgenticTreeError::InvalidBranchReference);
                }
                pending.push(child.as_str());
            }
        }
    }
    Ok(())
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite())
}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// Concurrency lanes over one full canonical dataset, without runtime realization.
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgenticLanePlan {
    /// Full original-index snapshots in absolute concurrency-lane order.
    pub lanes: Vec<LaneSnapshot>,
    /// Real original root identities in sequential sampler order.
    pub recycle_roots: Vec<String>,
    /// Initial draws consumed, including rejected snapshots.
    pub sampler_draws: u64,
    /// The loop the lanes are spaced along, for a loop scenario only. When present, a drained lane recycles into its own next loop
    /// root, and profiling stamps slice membership and ends once every lane
    /// has replayed past its slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_layout: Option<crate::agentx::loop_layout::LoopLayout>,
}

impl AgenticLanePlan {
    /// Whether there are no initial live lanes.
    pub fn is_empty(&self) -> bool {
        self.lanes.is_empty()
    }
}

/// Re-prove static source facts and exact snapshots against a restored dataset.
///
/// Only immutable canonical source programs are admitted. Static metadata is
/// rebuilt without message bodies, checked for complete original coordinates,
/// then passed through the same source index used for initial selection.
pub fn validate_agentic_plan(
    dataset: &crate::dataset::Dataset,
    trees: &[TreeSpec],
    lanes: &AgenticLanePlan,
) -> Result<(), AgenticTreeError> {
    if trees.is_empty() || lanes.is_empty() {
        return Err(AgenticTreeError::SourceMismatch);
    }
    let dataset_lookup: BTreeMap<_, _> = dataset
        .conversations()
        .iter()
        .map(|conversation| (conversation.session_id.as_str(), conversation))
        .collect();
    let mut restored = Vec::new();
    let mut seen = BTreeSet::new();
    for tree in trees {
        let ids: Vec<_> = std::iter::once(&tree.root).chain(&tree.children).collect();
        if tree.lineage.len() != ids.len() || tree.prefix_cache_blocks_by_member.len() != ids.len()
        {
            return Err(AgenticTreeError::SourceMismatch);
        }
        let mut interval_cursor = 0;
        for id in ids {
            if !seen.insert(id.as_str()) {
                return Err(AgenticTreeError::SourceMismatch);
            }
            let conversation = dataset_lookup
                .get(id.as_str())
                .copied()
                .ok_or(AgenticTreeError::SourceMismatch)?;
            let lineage = tree
                .lineage
                .get(id)
                .ok_or(AgenticTreeError::SourceMismatch)?;
            let prefix_blocks = tree
                .prefix_cache_blocks_by_member
                .get(id)
                .filter(|blocks| blocks.len() == conversation.turns.len())
                .ok_or(AgenticTreeError::SourceMismatch)?;
            let mut turns = Vec::new();
            for (position, turn) in conversation.turns.iter().enumerate() {
                if turn.message_program.is_none()
                    || turn.raw_messages.is_some()
                    || !turn.body.is_empty()
                    || turn.reset_context
                {
                    return Err(AgenticTreeError::SourceMismatch);
                }
                let interval = tree
                    .recorded_intervals
                    .get(interval_cursor)
                    .ok_or(AgenticTreeError::InvalidInterval)?;
                interval_cursor += 1;
                if interval.template_id != *id
                    || interval.turn_index != position
                    || interval.timestamp_ms != turn.timestamp_ms
                    || interval.delay_ms != turn.delay_ms
                    || interval.api_time_ms
                        != turn
                            .recorded_outcome
                            .and_then(|outcome| outcome.duration_e2e_ms)
                    || [
                        interval.timestamp_ms,
                        interval.api_time_ms,
                        interval.delay_ms,
                    ]
                    .into_iter()
                    .flatten()
                    .any(|value| !value.is_finite())
                {
                    return Err(AgenticTreeError::InvalidInterval);
                }
                turns.push(ReconstructedTurn {
                    raw_messages: Vec::new(),
                    timestamp_ms: interval.timestamp_ms,
                    delay_ms: interval.delay_ms,
                    api_time_ms: interval.api_time_ms,
                    source_trace_id: String::new(),
                    source_outer_idx: 0,
                    source_inner_idx: None,
                    source_kind: String::new(),
                    model: String::new(),
                    max_tokens: 1,
                    reset_context: false,
                    theoretical_prefix_cache_hit_blocks: prefix_blocks[position].hit_blocks,
                    theoretical_prefix_cache_total_blocks: prefix_blocks[position].total_blocks,
                    input_kind: None,
                    spawn_branch: Vec::new(),
                    join_prerequisite: Vec::new(),
                });
            }
            restored.push(ReconstructedConversation {
                session_id: id.clone(),
                replay_scope_id: tree.root.clone(),
                parent_conversation_id: lineage.parent.clone(),
                turns,
            });
        }
        if interval_cursor != tree.recorded_intervals.len() {
            return Err(AgenticTreeError::InvalidInterval);
        }
    }
    if seen.len() != dataset_lookup.len() {
        return Err(AgenticTreeError::SourceMismatch);
    }
    let positions: BTreeMap<_, _> = restored
        .iter()
        .enumerate()
        .map(|(position, conversation)| (conversation.session_id.clone(), position))
        .collect();
    for tree in trees {
        for branch in &tree.branches {
            if branch
                .start_timestamp_ms
                .is_some_and(|value| !value.is_finite())
            {
                return Err(AgenticTreeError::InvalidInterval);
            }
            let parent = positions
                .get(&branch.parent_template)
                .copied()
                .ok_or(AgenticTreeError::InvalidBranchReference)?;
            if !tree.lineage.contains_key(&branch.parent_template) {
                return Err(AgenticTreeError::InvalidBranchReference);
            }
            let turn = restored[parent]
                .turns
                .get_mut(branch.declaring_turn_index)
                .ok_or(AgenticTreeError::InvalidBranchReference)?;
            turn.spawn_branch.push(SpawnBranch {
                branch_id: branch.branch_id.clone(),
                source_order: branch.source_order,
                child_session_ids: branch.child_session_ids.clone(),
                background: branch.background,
                mode_fork: branch.mode_fork,
                start_timestamp_ms: branch.start_timestamp_ms,
                overlaps_parent_issue: branch.overlaps_parent_issue,
            });
        }
        for join in &tree.joins {
            let parent = positions
                .get(&join.parent_template)
                .copied()
                .ok_or(AgenticTreeError::InvalidBranchReference)?;
            if !tree.lineage.contains_key(&join.parent_template) {
                return Err(AgenticTreeError::InvalidBranchReference);
            }
            let turn = restored[parent]
                .turns
                .get_mut(join.turn_index)
                .ok_or(AgenticTreeError::InvalidBranchReference)?;
            turn.join_prerequisite.push(JoinPrerequisite {
                branch_id: join.branch_id.clone(),
                child_session_ids: join.required_children.clone(),
            });
        }
    }
    // Dependency gating is a property of the source format, not of the
    // restored conversations: carry each plan's choice into its rebuild.
    let mut rebuilt = build_tree_specs(&restored)?;
    for (rebuilt, tree) in rebuilt.iter_mut().zip(trees) {
        rebuilt.replay_dependencies = tree.replay_dependencies;
    }
    if rebuilt != trees {
        return Err(AgenticTreeError::SourceMismatch);
    }
    let roots: Vec<_> = trees.iter().map(|tree| tree.root.clone()).collect();
    // An empty recycle pool is the opt-in finite no-recycle plan; a non-empty
    // pool must still enumerate the dataset's roots in sampler order.
    if (!lanes.recycle_roots.is_empty() && lanes.recycle_roots != roots)
        || lanes.sampler_draws < lanes.lanes.len() as u64
    {
        return Err(AgenticTreeError::SourceMismatch);
    }
    let index = CanonicalTraceIndex::build(&restored)?;
    for lane in &lanes.lanes {
        if !roots.contains(&lane.root_id) {
            return Err(AgenticTreeError::SourceMismatch);
        }
        index.validate_snapshot(lane)?;
    }
    if let Some(layout) = &lanes.loop_layout {
        validate_loop_layout(layout, &roots, lanes)?;
    }
    Ok(())
}

/// A loop plan recycles, starts each lane on its layout entry's loop root,
/// and loops over distinct dataset roots out of a pool of every dataset root.
fn validate_loop_layout(
    layout: &crate::agentx::loop_layout::LoopLayout,
    roots: &[String],
    lanes: &AgenticLanePlan,
) -> Result<(), AgenticTreeError> {
    let distinct: BTreeSet<_> = layout.roots().iter().collect();
    let lane_roots_match = layout
        .lanes()
        .iter()
        .zip(&lanes.lanes)
        .all(|(entry, snapshot)| layout.roots()[entry.root_index] == snapshot.root_id);
    if lanes.recycle_roots.is_empty()
        || layout.total_roots() != roots.len()
        || layout.lanes().len() != lanes.lanes.len()
        || distinct.len() != layout.roots().len()
        || !layout.roots().iter().all(|root| roots.contains(root))
        || !lane_roots_match
    {
        return Err(AgenticTreeError::SourceMismatch);
    }
    Ok(())
}

/// Type-erased accelerated-warmup handoff carrier; never serialized.
pub type WarmupHandoffCarrierAny = std::sync::Arc<dyn std::any::Any + Send + Sync>;

/// Empty carrier for non-agentic and non-accelerated runs.
pub fn empty_warmup_handoff_carrier() -> WarmupHandoffCarrierAny {
    std::sync::Arc::new(())
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod test_support;

#[cfg(test)]
mod tests {
    use super::test_support::{ghost_source_fixture, lane_fixture, source_fixture};
    use super::*;
    use crate::agentx::trajectory_snapshot::BranchRef;

    #[test]
    fn full_original_facts_retain_all_joins_occurrences_and_source_order() {
        let mut source = source_fixture();
        let mut repeated = source[0].turns[0].spawn_branch[0].clone();
        repeated.source_order = 1;
        source[0].turns[2].spawn_branch.push(repeated);
        let trees = build_tree_specs(&source).unwrap();
        assert_eq!(trees.len(), 1);
        let tree = &trees[0];
        assert_eq!(tree.children, ["child"]);
        assert_eq!(tree.lineage["child"].depth, 1);
        assert_eq!(tree.branches.len(), 2);
        assert_eq!(tree.branches[1].declaring_turn_index, 2);
        assert_eq!(tree.branches[1].source_order, 1);
        assert_eq!(
            tree.joins
                .iter()
                .map(|join| join.turn_index)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(tree.recorded_intervals.len(), 5);
        assert_eq!(tree.recorded_intervals[3].template_id, "child");
        assert_eq!(tree.recorded_intervals[3].turn_index, 0);
        let lanes = lane_fixture(&source);
        assert_eq!(lanes.lanes[0].members.len(), 3);
        assert_eq!(
            lanes.lanes[0].members[2].incoming_branch,
            Some(BranchRef {
                parent_template: "root".into(),
                source_branch_ordinal: 1,
            })
        );
    }

    #[test]
    fn static_builder_rejects_invalid_known_topology_joins_orders_and_duplicate_ids() {
        let mut source = source_fixture();
        source[1].parent_conversation_id = Some("missing".into());
        assert!(matches!(
            build_tree_specs(&source),
            Err(AgenticTreeError::InvalidTopology)
        ));
        let mut source = source_fixture();
        source[0].turns[0].spawn_branch[0].child_session_ids = vec!["missing".into()];
        assert!(matches!(
            build_tree_specs(&source),
            Err(AgenticTreeError::InvalidBranchReference)
        ));
        let mut source = source_fixture();
        let mut other_root = source[0].clone();
        other_root.session_id = "other-root".into();
        for turn in &mut other_root.turns {
            turn.spawn_branch.clear();
            turn.join_prerequisite.clear();
        }
        source[1].parent_conversation_id = Some(other_root.session_id.clone());
        source.push(other_root);
        assert!(matches!(
            build_tree_specs(&source),
            Err(AgenticTreeError::InvalidBranchReference)
        ));
        let mut source = source_fixture();
        source[0].turns[0].spawn_branch[0].source_order = 1;
        assert!(build_tree_specs(&source).is_err());
        // A join whose requirement binds to a LATER declaration can never
        // release: the declaring turn sits behind the parked gate. The builder
        // fails closed, naming the join and declaration positions.
        let mut source = source_fixture();
        let branch = source[0].turns[0].spawn_branch.remove(0);
        source[0].turns[2].spawn_branch.push(branch);
        let error = build_tree_specs(&source).unwrap_err();
        assert!(matches!(
            &error,
            AgenticTreeError::InvalidJoinOrder {
                join_turn: 1,
                declaration_turn: 2,
                ..
            }
        ));
        let message = error.to_string();
        assert!(message.contains("turn 1") && message.contains("turn 2"));
        // A SAME-turn bound declaration is equally unreleasable: the join
        // parks its own turn before the branch's declaring turn can issue.
        let mut source = source_fixture();
        source[0].turns[0].join_prerequisite.push(JoinPrerequisite {
            branch_id: "logical".into(),
            child_session_ids: vec!["child".into()],
        });
        let error = build_tree_specs(&source).unwrap_err();
        assert!(matches!(
            &error,
            AgenticTreeError::InvalidJoinOrder {
                join_turn: 0,
                declaration_turn: 0,
                ..
            }
        ));
        // A later RE-declaration of the same logical branch does not condemn a
        // join whose requirements all bind to the earlier declaration.
        let mut source = source_fixture();
        let mut repeated = source[0].turns[0].spawn_branch[0].clone();
        repeated.source_order = 1;
        source[0].turns[2].spawn_branch.push(repeated);
        assert!(build_tree_specs(&source).is_ok());
        let mut source = source_fixture();
        source.push(source[0].clone());
        assert!(matches!(
            build_tree_specs(&source),
            Err(AgenticTreeError::Snapshot(
                SnapshotError::DuplicateConversation
            ))
        ));
    }

    #[test]
    fn missing_child_metadata_preserves_branch_slots_and_known_occurrences() {
        let source = ghost_source_fixture();
        let trees = build_tree_specs(&source).unwrap();
        let tree = &trees[0];
        assert_eq!(tree.children, ["child"]);
        assert_eq!(tree.lineage.len(), 2);
        assert_eq!(tree.recorded_intervals.len(), 5);
        assert_eq!(tree.branches[0].source_order, 0);
        assert_eq!(
            tree.branches[0].child_session_ids,
            ["ghost", "child", "child"]
        );
        assert!(
            tree.joins
                .iter()
                .all(|join| join.required_children == ["child", "child"])
        );
        let lanes = lane_fixture(&source);
        let snapshot = &lanes.lanes[0];
        assert_eq!(
            snapshot
                .members
                .iter()
                .map(|member| member.template_id.as_str())
                .collect::<Vec<_>>(),
            ["root", "child", "child"]
        );
        assert_eq!(snapshot.branches[0].live_member_indices, [1, 2]);
        assert!(!snapshot.completed_prefixes.contains_key("ghost"));
        assert_eq!(snapshot.completed_prefixes["child"], 1);
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        validate_agentic_plan(&dataset, &trees, &lanes).unwrap();
        let mut forged = trees.clone();
        forged[0].children.insert(0, "ghost".into());
        assert!(validate_agentic_plan(&dataset, &forged, &lanes).is_err());
        let mut forged = lanes.clone();
        forged.lanes[0].completed_prefixes.insert("ghost".into(), 0);
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
        let mut forged = lanes.clone();
        forged.lanes[0].members.remove(1);
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
        let mut invalid_known = source.clone();
        invalid_known[0].parent_conversation_id = Some("child".into());
        assert!(matches!(
            build_tree_specs(&invalid_known),
            Err(AgenticTreeError::InvalidTopology)
        ));
    }

    #[test]
    fn restored_plan_validation_requires_exact_frontiers_and_static_intervals() {
        let source = source_fixture();
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let trees = build_tree_specs(&source).unwrap();
        let lanes = lane_fixture(&source);
        validate_agentic_plan(&dataset, &trees, &lanes).unwrap();
        let mut forged = lanes.clone();
        forged.lanes[0].completed_prefixes.remove("child");
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
        let mut forged = lanes.clone();
        forged.lanes[0].members[0].next_turn_index = 0;
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
        let mut forged = trees.clone();
        forged[0].recorded_intervals.pop();
        assert!(validate_agentic_plan(&dataset, &forged, &lanes).is_err());
        let mut forged = trees.clone();
        forged[0].recorded_intervals[0].api_time_ms = Some(9.0);
        assert!(validate_agentic_plan(&dataset, &forged, &lanes).is_err());
        let mut forged = trees.clone();
        forged[0].branches[0].source_order = 2;
        assert!(validate_agentic_plan(&dataset, &forged, &lanes).is_err());
    }

    #[test]
    fn timestamp_less_plan_restores_compiled_sources_and_rejects_forged_live_members() {
        let mut source = source_fixture();
        source[0].turns[1].join_prerequisite.clear();
        for conversation in &mut source {
            for turn in &mut conversation.turns {
                turn.timestamp_ms = None;
                turn.delay_ms = None;
                turn.api_time_ms = None;
            }
        }
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        assert!(dataset.conversations().iter().all(|conversation| {
            conversation
                .turns
                .iter()
                .all(|turn| turn.raw_messages.is_none() && turn.message_program.is_some())
        }));
        let trees = build_tree_specs(&source).unwrap();
        let selected = crate::agentx::weka_dataset::select_trajectory_lanes(
            &source,
            &crate::agentx::weka_dataset::TrajectoryLaneOptions {
                concurrency: 1,
                base_seed: 7,
                start_min_ratio: 0.0,
                start_max_ratio: 0.0,
                allow_dataset_wrap: true,
                cache_bust_enabled: false,
                expected_num_sessions: None,
                full_pass: false,
                total_expected_requests: None,
                expected_duration_sec: None,
            },
        )
        .unwrap();
        let lanes = AgenticLanePlan {
            lanes: selected.lanes,
            recycle_roots: selected.recycle_roots,
            sampler_draws: selected.sampler_draws,
            loop_layout: None,
        };
        assert_eq!(lanes.lanes[0].members[0].next_turn_index, 1);
        assert_eq!(lanes.lanes[0].members.len(), 1);
        assert!(
            lanes.lanes[0]
                .branches
                .iter()
                .all(|seed| seed.live_member_indices.is_empty())
        );
        validate_agentic_plan(&dataset, &trees, &lanes).unwrap();

        let mut forged_cursor = lanes.clone();
        forged_cursor.lanes[0].members[0].next_turn_index = 0;
        assert!(matches!(
            validate_agentic_plan(&dataset, &trees, &forged_cursor),
            Err(AgenticTreeError::Snapshot(SnapshotError::SourceMismatch))
        ));
        for wrong_indices in [vec![0], vec![1]] {
            let mut forged = lanes.clone();
            forged.lanes[0].branches[0].live_member_indices = wrong_indices;
            assert!(matches!(
                validate_agentic_plan(&dataset, &trees, &forged),
                Err(AgenticTreeError::Snapshot(SnapshotError::SourceMismatch))
            ));
        }
    }

    #[test]
    fn loop_plans_round_trip_and_validate_their_layout_against_the_dataset() {
        let source = source_fixture();
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let trees = build_tree_specs(&source).unwrap();
        let selected = crate::agentx::weka_dataset::select_loop_trajectory_lanes(
            &source,
            &crate::agentx::scenario::LoopRules::new(0.0, 0.0, vec![1.0], 3_600.0).unwrap(),
            &crate::agentx::weka_dataset::TrajectoryLaneOptions {
                concurrency: 2,
                base_seed: 0,
                start_min_ratio: 0.0,
                start_max_ratio: 1.0,
                allow_dataset_wrap: true,
                cache_bust_enabled: false,
                expected_num_sessions: None,
                full_pass: false,
                total_expected_requests: None,
                expected_duration_sec: None,
            },
        )
        .unwrap();
        let lanes = AgenticLanePlan {
            lanes: selected.lanes,
            recycle_roots: selected.recycle_roots,
            sampler_draws: selected.sampler_draws,
            loop_layout: selected.loop_layout,
        };
        validate_agentic_plan(&dataset, &trees, &lanes).unwrap();
        let encoded = serde_json::to_value(&lanes).unwrap();
        assert!(encoded.get("loop_layout").is_some());
        let restored: AgenticLanePlan = serde_json::from_value(encoded).unwrap();
        assert_eq!(restored, lanes);
        // A plan without a layout omits the key entirely.
        let plain = AgenticLanePlan {
            loop_layout: None,
            ..lanes.clone()
        };
        assert!(
            serde_json::to_value(&plain)
                .unwrap()
                .get("loop_layout")
                .is_none()
        );

        // A loop plan always recycles, and its lanes must match the layout.
        let mut forged = lanes.clone();
        forged.recycle_roots.clear();
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
        let mut forged = lanes.clone();
        forged.lanes.pop();
        assert!(validate_agentic_plan(&dataset, &trees, &forged).is_err());
    }

    #[test]
    fn source_prefix_blocks_preserve_signed_original_vectors_and_reject_wrong_shapes() {
        let mut source = source_fixture();
        for (turn, (hit, total)) in source.iter_mut().flat_map(|row| &mut row.turns).zip([
            (1, 2),
            (-7, 0),
            (999, 10),
            (90, 100),
            (-2, -5),
        ]) {
            turn.theoretical_prefix_cache_hit_blocks = hit;
            turn.theoretical_prefix_cache_total_blocks = total;
        }
        let trees = build_tree_specs(&source).unwrap();
        let blocks = &trees[0].prefix_cache_blocks_by_member;
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks["root"]
                .iter()
                .map(|block| (block.hit_blocks, block.total_blocks))
                .collect::<Vec<_>>(),
            [(1, 2), (-7, 0), (999, 10)]
        );
        assert_eq!(
            blocks["child"]
                .iter()
                .map(|block| (block.hit_blocks, block.total_blocks))
                .collect::<Vec<_>>(),
            [(90, 100), (-2, -5)]
        );
        let encoded = serde_json::to_vec(&trees).unwrap();
        let restored: Vec<TreeSpec> = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(restored, trees);
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let lanes = lane_fixture(&source);
        validate_agentic_plan(&dataset, &restored, &lanes).unwrap();
        let mut finite = lanes.clone();
        finite.recycle_roots.clear();
        validate_agentic_plan(&dataset, &restored, &finite)
            .expect("a finite no-recycle plan validates");
        for kind in 0..4 {
            let mut forged = restored.clone();
            let blocks = &mut forged[0].prefix_cache_blocks_by_member;
            match kind {
                0 => {
                    blocks.remove("child");
                }
                1 => {
                    blocks.insert("extra".into(), Vec::new());
                }
                2 => {
                    blocks.get_mut("root").unwrap().pop();
                }
                _ => {
                    blocks
                        .get_mut("child")
                        .unwrap()
                        .push(OriginalTurnPrefixBlocks {
                            hit_blocks: 1,
                            total_blocks: 2,
                        });
                }
            }
            assert!(validate_agentic_plan(&dataset, &forged, &lanes).is_err());
        }
    }

    #[test]
    fn rootless_lane_keeps_completed_root_and_full_child_block_facts() {
        let mut source = source_fixture();
        source[0].turns.truncate(1);
        source[0].turns[0].theoretical_prefix_cache_hit_blocks = 1;
        source[0].turns[0].theoretical_prefix_cache_total_blocks = 2;
        source[1].turns[1].theoretical_prefix_cache_hit_blocks = 90;
        source[1].turns[1].theoretical_prefix_cache_total_blocks = 100;
        let trees = build_tree_specs(&source).unwrap();
        let snapshot = CanonicalTraceIndex::build(&source)
            .unwrap()
            .snapshot_at("root", 100.0)
            .unwrap()
            .unwrap();
        assert!(
            snapshot
                .members
                .iter()
                .all(|member| member.template_id != "root")
        );
        let lanes = AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: vec!["root".into()],
            sampler_draws: 1,
            loop_layout: None,
        };
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            false,
            false,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        validate_agentic_plan(&dataset, &trees, &lanes).unwrap();
        assert_eq!(
            trees[0].prefix_cache_blocks_by_member["root"],
            [OriginalTurnPrefixBlocks {
                hit_blocks: 1,
                total_blocks: 2
            }]
        );
        assert_eq!(trees[0].prefix_cache_blocks_by_member["child"].len(), 2);
        assert_eq!(
            trees[0].prefix_cache_blocks_by_member["child"][1],
            OriginalTurnPrefixBlocks {
                hit_blocks: 90,
                total_blocks: 100
            }
        );
    }

    #[test]
    fn strict_serde_refuses_missing_frontiers_and_static_facts() {
        let source = source_fixture();
        let lane = lane_fixture(&source).lanes.remove(0);
        let mut value = serde_json::to_value(lane).unwrap();
        value.as_object_mut().unwrap().remove("completed_prefixes");
        assert!(serde_json::from_value::<LaneSnapshot>(value).is_err());
        let mut value = serde_json::to_value(&build_tree_specs(&source).unwrap()[0]).unwrap();
        value.as_object_mut().unwrap().remove("recorded_intervals");
        assert!(serde_json::from_value::<TreeSpec>(value).is_err());
        let mut value = serde_json::to_value(&build_tree_specs(&source).unwrap()[0]).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("prefix_cache_blocks_by_member");
        assert!(serde_json::from_value::<TreeSpec>(value).is_err());
    }
}
