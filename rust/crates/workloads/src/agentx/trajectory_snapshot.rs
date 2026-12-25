// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! UUID-free original-index trajectory snapshots over canonical WEKA source.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::agentx::loader::{ReconstructedConversation, SpawnBranch};

/// Identity of a source branch object, distinct from its logical join identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchRef {
    /// Canonical parent template.
    pub parent_template: String,
    /// Position in the parent's original branch list.
    pub source_branch_ordinal: usize,
}

/// One consuming join gate. Initial snapshots retain the first join only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinMembership {
    /// Canonical parent template.
    pub parent_template: String,
    /// Logical source branch identifier.
    pub branch_id: String,
    /// Original parent turn position.
    pub target_turn_index: usize,
}

/// Snapshot admission, independent of recorded completed-prefix facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchDisposition {
    /// The oracle's initial-snapshot branch predicate admitted this branch.
    Activated,
    /// The future-start branch's declaring request has not passed the snapshot.
    Unborn,
}

/// Initial branch state, retaining occurrence identity for repeated child templates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchSeed {
    /// Source branch object.
    pub branch: BranchRef,
    /// Initial snapshot eligibility, not proof of API completion.
    pub disposition: BranchDisposition,
    /// Positions in `LaneSnapshot.members`, not deduplicated template names.
    pub live_member_indices: Vec<usize>,
}

/// One live stream occurrence at an original reconstructed turn position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotMember {
    /// Canonical full conversation identity.
    pub template_id: String,
    /// Original reconstructed vector position, never a source outer index.
    pub next_turn_index: usize,
    /// Original next request start minus the snapshot origin, floored at zero.
    pub next_dispatch_offset_ms: f64,
    /// Source branch that owns this occurrence; absent for the root.
    pub incoming_branch: Option<BranchRef>,
    /// Root depth zero or direct WEKA child depth one.
    pub agent_depth: u32,
    /// Whether the root's next request waits for live children at that join.
    pub waiting_on_children: bool,
    /// Consuming gates; handoff can retain more than the first initial membership.
    pub join_memberships: Vec<JoinMembership>,
}

/// Portable initial lane state; realization allocates runtime identities separately.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaneSnapshot {
    /// Canonical root metadata identity, retained even without a live root stream.
    pub root_id: String,
    /// Finite original recorded snapshot instant.
    pub t_star_ms: f64,
    /// Root first when live, then source branch-list and branch child-list order.
    pub members: Vec<SnapshotMember>,
    /// Exclusive completed prefixes of all recursively reachable known streams.
    pub completed_prefixes: BTreeMap<String, usize>,
    /// Admission state of every root branch object in source order.
    pub branches: Vec<BranchSeed>,
}

/// Invalid source or unrepresentable snapshot arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotError {
    /// Canonical conversation identifiers must identify exactly one source row.
    DuplicateConversation,
    /// The requested root must have real source metadata.
    MissingRootMetadata,
    /// Source branch ordinals must be unique and contiguous within their parent.
    InvalidBranchOrder,
    /// Snapshot origin must be finite.
    InvalidOrigin,
    /// A derived time offset does not fit finite floating-point milliseconds.
    OffsetOverflow,
    /// A portable snapshot does not match its canonical source and origin.
    SourceMismatch,
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DuplicateConversation => "duplicate canonical conversation identity",
            Self::MissingRootMetadata => "trajectory root metadata is missing",
            Self::InvalidBranchOrder => "invalid canonical source branch order",
            Self::InvalidOrigin => "trajectory snapshot origin must be finite",
            Self::OffsetOverflow => "trajectory snapshot offset is not finite",
            Self::SourceMismatch => "trajectory snapshot differs from canonical source",
        })
    }
}

impl std::error::Error for SnapshotError {}

struct IndexedBranch<'a> {
    source: &'a SpawnBranch,
    first_declaration: usize,
    first_join: Option<usize>,
}

/// Preparation-only borrowed index; it stores no body, runtime identity, or ledger.
pub struct CanonicalTraceIndex<'a> {
    conversations: BTreeMap<&'a str, &'a ReconstructedConversation>,
    branches: BTreeMap<&'a str, Vec<IndexedBranch<'a>>>,
}

impl<'a> CanonicalTraceIndex<'a> {
    /// Index full source rows without changing source order or turn positions.
    pub fn build(source: &'a [ReconstructedConversation]) -> Result<Self, SnapshotError> {
        let mut conversations = BTreeMap::new();
        let mut branches = BTreeMap::new();
        for conversation in source {
            let id = conversation.session_id.as_str();
            if conversations.insert(id, conversation).is_some() {
                return Err(SnapshotError::DuplicateConversation);
            }
            let mut declarations = BTreeMap::new();
            let mut joins = BTreeMap::new();
            let mut ordered = Vec::new();
            for (position, turn) in conversation.turns.iter().enumerate() {
                for branch in &turn.spawn_branch {
                    declarations
                        .entry(branch.branch_id.as_str())
                        .or_insert(position);
                    ordered.push(branch);
                }
                for join in &turn.join_prerequisite {
                    joins.entry(join.branch_id.as_str()).or_insert(position);
                }
            }
            ordered.sort_unstable_by_key(|branch| branch.source_order);
            let mut indexed = Vec::with_capacity(ordered.len());
            for (position, branch) in ordered.into_iter().enumerate() {
                if position != branch.source_order {
                    return Err(SnapshotError::InvalidBranchOrder);
                }
                indexed.push(IndexedBranch {
                    source: branch,
                    first_declaration: declarations
                        .get(branch.branch_id.as_str())
                        .copied()
                        .ok_or(SnapshotError::InvalidBranchOrder)?,
                    first_join: if branch.background {
                        None
                    } else {
                        joins.get(branch.branch_id.as_str()).copied()
                    },
                });
            }
            branches.insert(id, indexed);
        }
        Ok(Self {
            conversations,
            branches,
        })
    }

    /// Recorded bounds over root plus recursively branch-reachable known streams.
    pub fn time_bounds(&self, root: &str) -> Result<Option<(f64, f64)>, SnapshotError> {
        self.root(root)?;
        let mut bounds: Option<(f64, f64)> = None;
        for id in self.reachable(root) {
            if let Some(conversation) = self.conversations.get(id) {
                for turn in &conversation.turns {
                    if let Some(timestamp) = turn.timestamp_ms.filter(|value| value.is_finite()) {
                        bounds = Some(bounds.map_or((timestamp, timestamp), |(lo, hi)| {
                            (lo.min(timestamp), hi.max(timestamp))
                        }));
                    }
                }
            }
        }
        Ok(bounds)
    }

    /// Construct the pinned oracle's initial snapshot without allocating UUIDs.
    pub fn snapshot_at(
        &self,
        root: &str,
        t_star_ms: f64,
    ) -> Result<Option<LaneSnapshot>, SnapshotError> {
        if !t_star_ms.is_finite() {
            return Err(SnapshotError::InvalidOrigin);
        }
        let root_source = self.root(root)?;
        let root_next = next_index(root_source, t_star_ms);
        let root_slots = usize::from(root_next.is_some());
        let mut completed_prefixes = BTreeMap::new();
        for id in self.reachable(root) {
            if let Some(source) = self.conversations.get(id) {
                completed_prefixes.insert(
                    id.to_owned(),
                    next_index(source, t_star_ms).unwrap_or(source.turns.len()),
                );
            }
        }
        let mut children = Vec::new();
        let mut branches = Vec::new();
        let mut pending_root_targets = BTreeSet::new();
        let root_branches = self
            .branches
            .get(root)
            .ok_or(SnapshotError::MissingRootMetadata)?;
        for indexed in root_branches {
            let branch = indexed.source;
            let branch_ref = BranchRef {
                parent_template: root.to_owned(),
                source_branch_ordinal: branch.source_order,
            };
            let start = branch
                .start_timestamp_ms
                .filter(|value| value.is_finite())
                .or_else(|| {
                    branch
                        .child_session_ids
                        .iter()
                        .filter_map(|id| self.conversations.get(id.as_str()))
                        .filter_map(|source| stamp(source, 0))
                        .reduce(f64::min)
                });
            let not_completed = stamp(root_source, indexed.first_declaration)
                .is_none_or(|timestamp| t_star_ms < timestamp)
                || root_next.is_some_and(|next| next <= indexed.first_declaration);
            let admitted = !start.is_some_and(|start| t_star_ms < start && not_completed);
            let mut live_member_indices = Vec::new();
            if admitted {
                for child_id in &branch.child_session_ids {
                    let Some(child) = self.conversations.get(child_id.as_str()) else {
                        continue;
                    };
                    let Some(next) = next_index(child, t_star_ms) else {
                        continue;
                    };
                    if start.is_none() && stamp(child, 0).is_some_and(|first| t_star_ms < first) {
                        continue;
                    }
                    live_member_indices.push(root_slots + children.len());
                    children.push(SnapshotMember {
                        template_id: child_id.clone(),
                        next_turn_index: next,
                        next_dispatch_offset_ms: offset(child, next, t_star_ms)?,
                        incoming_branch: Some(branch_ref.clone()),
                        agent_depth: 1,
                        waiting_on_children: false,
                        join_memberships: indexed
                            .first_join
                            .map(|target_turn_index| JoinMembership {
                                parent_template: root.to_owned(),
                                branch_id: branch.branch_id.clone(),
                                target_turn_index,
                            })
                            .into_iter()
                            .collect(),
                    });
                }
            }
            if !live_member_indices.is_empty()
                && let Some(join) = indexed.first_join
            {
                pending_root_targets.insert(join);
            }
            branches.push(BranchSeed {
                branch: branch_ref,
                disposition: if admitted {
                    BranchDisposition::Activated
                } else {
                    BranchDisposition::Unborn
                },
                live_member_indices,
            });
        }
        let mut members = Vec::with_capacity(root_slots + children.len());
        if let Some(next) = root_next {
            members.push(SnapshotMember {
                template_id: root.to_owned(),
                next_turn_index: next,
                next_dispatch_offset_ms: offset(root_source, next, t_star_ms)?,
                incoming_branch: None,
                agent_depth: 0,
                waiting_on_children: pending_root_targets.contains(&next),
                join_memberships: Vec::new(),
            });
        }
        members.extend(children);
        if members.is_empty() || members.iter().all(|member| member.waiting_on_children) {
            return Ok(None);
        }
        Ok(Some(LaneSnapshot {
            root_id: root.to_owned(),
            t_star_ms,
            members,
            completed_prefixes,
            branches,
        }))
    }

    /// Construct the oracle's snapshot-less timestamp-free trajectory at an original
    /// root cursor. Turn 0 is the native finite-replay cold start; a cursor
    /// after turn 0 resumes ordinary timestamp-less profiling after warming
    /// the preceding root turn. The oracle creates only that depth-0 root:
    /// pre-cursor branches have no live members, so their children are
    /// terminal and their joins satisfied. Later declarations remain unborn
    /// and fire causally. No recorded cross-stream resume facts are synthesized.
    pub fn snapshot_without_timestamps(
        &self,
        root: &str,
        next_turn_index: usize,
    ) -> Result<Option<LaneSnapshot>, SnapshotError> {
        let root_source = self.root(root)?;
        if next_turn_index >= root_source.turns.len() {
            return Ok(None);
        }
        let branches = self
            .branches
            .get(root)
            .ok_or(SnapshotError::MissingRootMetadata)?
            .iter()
            .map(|indexed| {
                let activated = indexed.first_declaration < next_turn_index;
                BranchSeed {
                    branch: BranchRef {
                        parent_template: root.to_owned(),
                        source_branch_ordinal: indexed.source.source_order,
                    },
                    disposition: if activated {
                        BranchDisposition::Activated
                    } else {
                        BranchDisposition::Unborn
                    },
                    live_member_indices: Vec::new(),
                }
            })
            .collect();
        Ok(Some(LaneSnapshot {
            root_id: root.to_owned(),
            // No recorded origin exists. Offsets and continuation delays are
            // all zero after ignore-delays has stripped the source timing.
            t_star_ms: 0.0,
            members: vec![SnapshotMember {
                template_id: root.to_owned(),
                next_turn_index,
                next_dispatch_offset_ms: 0.0,
                incoming_branch: None,
                agent_depth: 0,
                waiting_on_children: false,
                join_memberships: Vec::new(),
            }],
            completed_prefixes: BTreeMap::new(),
            branches,
        }))
    }

    /// Recorded timeline position of one original turn (Python
    /// `TrajectorySource.turn_timestamp_ms`): absent for an unknown
    /// conversation, an out-of-range position, or a missing or non-finite
    /// timestamp.
    pub fn turn_timestamp_ms(&self, conversation_id: &str, turn_index: usize) -> Option<f64> {
        stamp(self.conversations.get(conversation_id)?, turn_index)
    }

    /// Re-prove portable snapshot fields against the source before runtime admission.
    pub fn validate_snapshot(&self, snapshot: &LaneSnapshot) -> Result<(), SnapshotError> {
        if self
            .snapshot_at(&snapshot.root_id, snapshot.t_star_ms)?
            .as_ref()
            == Some(snapshot)
        {
            return Ok(());
        }
        // Ignore-delays produces no finite t* bounds. Accept only the exact
        // root-only representation: finite replay at turn 0, or the oracle's
        // valid warmup/profile pair at k_i / k_i + 1.
        if self.time_bounds(&snapshot.root_id)?.is_some()
            || snapshot
                .members
                .first()
                .is_none_or(|member| member.template_id != snapshot.root_id)
        {
            return Err(SnapshotError::SourceMismatch);
        }
        // Restored source programs intentionally carry no raw_messages.
        // Selection already checked sendability on canonical input; exact
        // cursor and live-member equality is the restoration check. The
        // constructor yields no snapshot for a cursor at or past the root's
        // last turn, so every admissible cursor is 0 (finite replay) or a
        // warmup/profile pair's `k_i + 1`.
        let next_turn_index = snapshot.members[0].next_turn_index;
        if self
            .snapshot_without_timestamps(&snapshot.root_id, next_turn_index)?
            .as_ref()
            == Some(snapshot)
        {
            Ok(())
        } else {
            Err(SnapshotError::SourceMismatch)
        }
    }

    fn root(&self, root: &str) -> Result<&'a ReconstructedConversation, SnapshotError> {
        self.conversations
            .get(root)
            .copied()
            .ok_or(SnapshotError::MissingRootMetadata)
    }

    fn reachable<'b>(&'b self, root: &'b str) -> BTreeSet<&'b str> {
        let mut visited = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if visited.insert(id)
                && let Some(branches) = self.branches.get(id)
            {
                pending.extend(
                    branches.iter().flat_map(|branch| {
                        branch.source.child_session_ids.iter().map(String::as_str)
                    }),
                );
            }
        }
        visited
    }
}

/// Whether an original root turn can begin a fresh trajectory session. Canonical
/// reconstruction owns the complete message list here; an empty delta has no
/// separate conversation-level context to make it sendable.
pub(crate) fn legacy_start_is_sendable(
    source: &ReconstructedConversation,
    position: usize,
) -> bool {
    source
        .turns
        .get(position)
        .is_some_and(|turn| !turn.raw_messages.is_empty())
}

fn next_index(source: &ReconstructedConversation, origin: f64) -> Option<usize> {
    source.turns.iter().position(|turn| {
        turn.timestamp_ms
            .is_some_and(|value| value.is_finite() && value >= origin)
    })
}

fn stamp(source: &ReconstructedConversation, position: usize) -> Option<f64> {
    source
        .turns
        .get(position)?
        .timestamp_ms
        .filter(|value| value.is_finite())
}

fn offset(
    source: &ReconstructedConversation,
    position: usize,
    origin: f64,
) -> Result<f64, SnapshotError> {
    let delta = stamp(source, position).map_or(0.0, |timestamp| timestamp - origin);
    if !delta.is_finite() {
        return Err(SnapshotError::OffsetOverflow);
    }
    Ok(delta.max(0.0))
}
