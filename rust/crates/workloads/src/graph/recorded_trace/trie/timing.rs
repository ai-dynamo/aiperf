// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Active-idle warp and interval-order dependency derivation.

#[cfg(test)]
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashMap;

use aiperf_core::model::graph::model::{START_NODE_ID, StaticEdge};

use super::TrieNode;

/// How idle gaps are measured before capping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleWarpMode {
    /// Gap between a request start and the running max end of all prior requests
    /// (busy-period aware). The mode every recorded compiler selects.
    BusyPeriod,
    #[cfg(test)]
    /// Gap between consecutive request *starts*, ignoring durations. Byte-exact
    /// match for the Python WEKA oracle's `_IdleGapTimeWarp`.
    StartToStart,
}

pub(super) fn apply_idle_warp(nodes: &mut [TrieNode], cap: Option<f64>, mode: IdleWarpMode) {
    let Some(cap) = cap else {
        return;
    };
    let mut intervals = nodes
        .iter()
        .map(|node| (node.request.start_seconds, node.request.raw_end()))
        .collect::<Vec<_>>();
    intervals.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    let mut cuts = Vec::new();
    if let Some(first) = intervals.first().copied() {
        let mut running_end = first.1;
        #[cfg(test)]
        let mut prev_start = first.0;
        let mut cumulative = 0.0;
        for (start, end) in intervals.into_iter().skip(1) {
            let idle = match mode {
                IdleWarpMode::BusyPeriod => start - running_end,
                #[cfg(test)]
                IdleWarpMode::StartToStart => start - prev_start,
            };
            if idle > cap {
                cumulative += idle - cap;
                cuts.push((start, cumulative));
            }
            running_end = running_end.max(end);
            #[cfg(test)]
            let () = {
                prev_start = start;
            };
        }
    }
    for node in nodes {
        let shift = cuts
            .iter()
            .take_while(|(start, _)| node.request.start_seconds >= *start)
            .last()
            .map_or(0.0, |(_, shift)| *shift);
        node.warped_start = node.request.start_seconds - shift;
    }
}

pub(super) fn compute_ranks(nodes: &mut [TrieNode]) {
    let mut indices = (0..nodes.len()).collect::<Vec<_>>();
    indices.sort_by(|left, right| compare_nodes(&nodes[*left], &nodes[*right]));
    for (rank, index) in indices.into_iter().enumerate() {
        nodes[index].rank = rank;
    }
}

fn compare_nodes(left: &TrieNode, right: &TrieNode) -> Ordering {
    left.warped_start
        .total_cmp(&right.warped_start)
        // Immutable global admission order is authoritative for equal-time
        // records. Caller-provided source metadata remains untouched, while a
        // later streaming window cannot retroactively insert by supplying a
        // smaller source order, duration, or node id.
        .then_with(|| left.admission_order.cmp(&right.admission_order))
        .then_with(|| left.end().total_cmp(&right.end()))
        .then_with(|| left.request.node_id.cmp(&right.request.node_id))
}

fn async_excluded(candidate: &TrieNode, target: &TrieNode) -> bool {
    !candidate
        .request
        .async_ancestors
        .is_subset(&target.request.async_ancestors)
}

#[cfg(test)]
thread_local! {
    static COMPLETE_EDGE_MAP_BUILDS: Cell<usize> = const { Cell::new(0) };
    /// Number of `by_rank` entries the candidate gather has inspected.
    static CANDIDATE_SCAN_VISITS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn reset_complete_edge_map_builds() {
    COMPLETE_EDGE_MAP_BUILDS.with(|count| count.set(0));
}

#[cfg(test)]
pub(super) fn complete_edge_map_builds() -> usize {
    COMPLETE_EDGE_MAP_BUILDS.with(Cell::get)
}

#[cfg(test)]
pub(super) fn reset_candidate_scan_visits() {
    CANDIDATE_SCAN_VISITS.with(|count| count.set(0));
}

#[cfg(test)]
pub(super) fn candidate_scan_visits() -> usize {
    CANDIDATE_SCAN_VISITS.with(Cell::get)
}

pub(super) fn ranked_indices(nodes: &[TrieNode]) -> Vec<usize> {
    let mut by_rank = (0..nodes.len()).collect::<Vec<_>>();
    by_rank.sort_by_key(|index| nodes[*index].rank);
    by_rank
}

/// Reusable candidate/frontier buffers for [`build_interval_edges_for_target`].
///
/// The interval frontier is derived per target node, so a fresh pair of vectors
/// per target would allocate twice per node on every trace. One scratch value
/// per lowering pass keeps both buffers at their high-water mark instead.
#[derive(Default)]
pub(super) struct EdgeScratch {
    candidates: Vec<usize>,
    frontier: Vec<usize>,
    /// Suffix maximum of the candidate start times, used to decide coverage in
    /// one pass instead of a pairwise scan.
    suffix_max_start: Vec<f64>,
}

pub(super) fn build_interval_edges_for_target(
    nodes: &[TrieNode],
    by_rank: &[usize],
    target_index: usize,
    scratch: &mut EdgeScratch,
) -> Vec<StaticEdge> {
    let target = &nodes[target_index];
    let candidates = &mut scratch.candidates;
    candidates.clear();
    // `by_rank` is ascending by rank, so `rank < target.rank` holds for a
    // prefix and fails for everything after it. Stopping at the first element
    // that cannot match therefore drops exactly the elements the predicate
    // would have rejected, and both adapters (`take_while`, `filter`) preserve
    // the order of what they keep: the candidate sequence is identical, not
    // just the set. Order matters downstream because it decides the suffix-max
    // coverage pass and the frontier's emission order.
    candidates.extend(
        by_rank
            .iter()
            .copied()
            .take_while(|candidate_index| {
                #[cfg(test)]
                CANDIDATE_SCAN_VISITS.with(|count| count.update(|value| value + 1));
                nodes[*candidate_index].rank < target.rank
            })
            .filter(|candidate_index| {
                *candidate_index != target_index
                    && nodes[*candidate_index].request.raw_end() <= target.request.start_seconds
                    && !async_excluded(&nodes[*candidate_index], target)
            }),
    );
    if candidates.is_empty() {
        return vec![StaticEdge {
            source: START_NODE_ID.into(),
            target: target.request.node_id.clone(),
            delay_after_predecessor_us: None,
            min_start_delay_us: Some(target.warped_start * 1_000_000.0),
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        }];
    }
    let frontier = &mut scratch.frontier;
    frontier.clear();
    // A candidate is covered when some LATER candidate starts at or after its
    // recorded end and is not async-excluded. For a candidate with no async
    // ancestors the exclusion never fires (`is_subset` of an empty set always
    // holds), so coverage reduces to "the latest later start reaches this
    // candidate's end" — a suffix maximum, linear instead of the pairwise scan
    // that made this pass quadratic in the frontier width. Candidates that do
    // carry async ancestors, and any trace with a non-finite start time, keep
    // the exact pairwise test.
    let suffix_max_start = &mut scratch.suffix_max_start;
    suffix_max_start.clear();
    let finite_starts = candidates
        .iter()
        .all(|index| nodes[*index].request.start_seconds.is_finite());
    if finite_starts {
        suffix_max_start.resize(candidates.len() + 1, f64::NEG_INFINITY);
        for position in (0..candidates.len()).rev() {
            suffix_max_start[position] = suffix_max_start[position + 1]
                .max(nodes[candidates[position]].request.start_seconds);
        }
    }
    for (position, candidate_index) in candidates.iter().copied().enumerate() {
        let candidate = &nodes[candidate_index];
        let covered = if finite_starts && candidate.request.async_ancestors.is_empty() {
            suffix_max_start[position + 1] >= candidate.request.raw_end()
        } else {
            candidates[position + 1..].iter().any(|later_index| {
                let later = &nodes[*later_index];
                candidate.request.raw_end() <= later.request.start_seconds
                    && !async_excluded(candidate, later)
            })
        };
        if !covered {
            frontier.push(candidate_index);
        }
    }
    let mut binding = frontier[0];
    for index in frontier.iter().copied().skip(1) {
        if nodes[index].end() > nodes[binding].end() {
            binding = index;
        }
    }
    frontier
        .iter()
        .copied()
        .map(|index| {
            let predecessor = &nodes[index];
            StaticEdge {
                source: predecessor.request.node_id.clone(),
                target: target.request.node_id.clone(),
                delay_after_predecessor_us: Some(if index == binding {
                    (target.warped_start - predecessor.end()).max(0.0) * 1_000_000.0
                } else {
                    0.0
                }),
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            }
        })
        .collect()
}

/// Per-target incoming edges, keyed by the target node's id.
///
/// The keys borrow the node ids rather than cloning them: every node already
/// owns its id, and a cloned key was one `String` allocation per request for a
/// map that is consumed by the same pass that built it.
pub(super) fn build_interval_edges(nodes: &[TrieNode]) -> HashMap<&str, Vec<StaticEdge>> {
    #[cfg(test)]
    COMPLETE_EDGE_MAP_BUILDS.with(|count| count.update(|value| value + 1));
    let by_rank = ranked_indices(nodes);
    let mut scratch = EdgeScratch::default();
    nodes
        .iter()
        .enumerate()
        .map(|(target_index, target)| {
            (
                target.request.node_id.as_str(),
                build_interval_edges_for_target(nodes, &by_rank, target_index, &mut scratch),
            )
        })
        .collect()
}

/// First-occurrence index of every node id, built once per lowering pass.
///
/// `apply_start_anchor_for_target` and `causal_join_terminals` both resolve a
/// node id to its node. Scanning the whole node slice per target is quadratic
/// in the trace size, and rebuilding a `HashMap` of every node per target is
/// worse: both now share this one index.
pub(super) fn node_index_by_id(nodes: &[TrieNode]) -> HashMap<&str, usize> {
    let mut by_id = HashMap::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        by_id.entry(node.request.node_id.as_str()).or_insert(index);
    }
    by_id
}

pub(super) fn apply_start_anchor_for_target(
    nodes: &[TrieNode],
    by_id: &HashMap<&str, usize>,
    target_index: usize,
    incoming: &mut Vec<StaticEdge>,
) {
    let node = &nodes[target_index];
    let Some(parent_index) = node
        .request
        .causal_parent_id
        .as_deref()
        .and_then(|parent_id| by_id.get(parent_id).copied())
    else {
        return;
    };
    let parent = &nodes[parent_index];
    // Explicit same-chain continuations replay the full inter-turn delay from
    // the previous turn's ACTUAL completion. Child readiness is independent:
    // never anchor this delay on the interval frontier's latest child end.
    if !node.causal_parent_from_content && parent.request.chain_id == node.request.chain_id {
        *incoming = vec![completion_edge(parent, node, true)];
        incoming.extend(
            causal_join_terminals(nodes, by_id, parent, node)
                .into_iter()
                .map(|child| completion_edge(child, node, false)),
        );
        return;
    }
    if parent.request.start_seconds <= node.request.start_seconds
        && node.request.start_seconds < parent.request.raw_end()
    {
        let delay_us = (node.warped_start - parent.warped_start).max(0.0) * 1_000_000.0;
        let first_token_delay = parent.request.ttft_seconds.and_then(|ttft| {
            (node.request.start_seconds - parent.request.start_seconds >= ttft)
                .then_some((delay_us - ttft * 1_000_000.0).max(0.0))
        });
        *incoming = vec![StaticEdge {
            source: parent.request.node_id.clone(),
            target: node.request.node_id.clone(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: Some(delay_us),
            delay_after_predecessor_first_token_us: first_token_delay,
        }];
        return;
    }
    if parent.request.raw_end() <= node.request.start_seconds {
        // A finished explicit spawner is causal too; unrelated interval
        // predecessors must not delay its child launch.
        *incoming = vec![completion_edge(parent, node, true)];
    }
}

fn completion_edge(source: &TrieNode, target: &TrieNode, has_replay_delay: bool) -> StaticEdge {
    StaticEdge {
        source: source.request.node_id.clone(),
        target: target.request.node_id.clone(),
        delay_after_predecessor_us: Some(if has_replay_delay {
            (target.warped_start - source.end()).max(0.0) * 1_000_000.0
        } else {
            0.0
        }),
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    }
}

fn causal_join_terminals<'a>(
    nodes: &'a [TrieNode],
    by_id: &HashMap<&str, usize>,
    previous: &TrieNode,
    target: &TrieNode,
) -> Vec<&'a TrieNode> {
    let mut terminals: HashMap<&str, &TrieNode> = HashMap::new();
    // `nodes` is in admission order, and only a node admitted strictly between
    // `previous` and `target` can be a candidate, so the candidate set is one
    // contiguous slice. Scanning the whole trace here made this pass quadratic
    // in the trace's node count, and it runs once per node: on the largest
    // recorded traces that is millions of comparisons per trace, paid on the
    // single trace that already bounds the lowering fan-out's makespan.
    let start = nodes.partition_point(|node| node.admission_order <= previous.admission_order);
    let end = nodes.partition_point(|node| node.admission_order < target.admission_order);
    for candidate in &nodes[start..end] {
        if candidate.request.chain_id == target.request.chain_id
            || async_excluded(candidate, target)
        {
            continue;
        }
        let mut ancestor = candidate.request.causal_parent_id.as_deref();
        // Bound malformed cyclic ancestry; structural validation still rejects
        // a resulting cycle instead of letting lowering loop indefinitely.
        for _ in 0..nodes.len() {
            let Some(id) = ancestor else { break };
            if id == previous.request.node_id {
                let terminal = terminals
                    .entry(candidate.request.chain_id.as_str())
                    .or_insert(candidate);
                if candidate.admission_order > terminal.admission_order {
                    *terminal = candidate;
                }
                break;
            }
            ancestor = by_id
                .get(id)
                .and_then(|&index| nodes[index].request.causal_parent_id.as_deref());
        }
    }
    let mut terminals = terminals.into_values().collect::<Vec<_>>();
    terminals.sort_by_key(|node| node.rank);
    terminals
}

pub(super) fn apply_start_anchors(nodes: &[TrieNode], edges: &mut HashMap<&str, Vec<StaticEdge>>) {
    let by_id = node_index_by_id(nodes);
    for (target_index, node) in nodes.iter().enumerate() {
        if let Some(incoming) = edges.get_mut(node.request.node_id.as_str()) {
            apply_start_anchor_for_target(nodes, &by_id, target_index, incoming);
        }
    }
}

#[cfg(test)]
mod parity_tests {
    use std::collections::{BTreeMap, HashSet};

    use super::*;
    use crate::graph::recorded_trace::trie::RecordedRequest;

    fn node(id: &str, order: usize, start: f64, duration: f64) -> TrieNode {
        TrieNode {
            request: RecordedRequest {
                node_id: id.into(),
                chain_id: "chain".into(),
                turn_index: order,
                order,
                hash_ids: vec![(order + 1) as i128],
                input_tokens: 16,
                output_tokens: 1,
                start_seconds: start,
                duration_seconds: duration,
                model: None,
                streaming: false,
                ttft_seconds: None,
                causal_parent_id: None,
                async_ancestors: HashSet::new(),
                max_tokens: 1,
                extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                adapter_metadata: BTreeMap::new(),
                explicit_tags: None,
                block_lens: None,
            },
            admission_order: order,
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            warped_start: start,
            rank: 0,
        }
    }

    #[test]
    fn idle_warp_cuts_only_union_idle_and_accumulates_multiple_gaps() {
        let mut nodes = vec![
            node("a", 0, 0.0, 5.0),
            node("overlap", 1, 2.0, 1.0),
            node("c", 2, 100.0, 1.0),
            node("d", 3, 200.0, 1.0),
        ];
        apply_idle_warp(&mut nodes, Some(10.0), IdleWarpMode::BusyPeriod);
        assert_eq!(nodes[0].warped_start, 0.0);
        assert_eq!(nodes[1].warped_start, 2.0);
        assert_eq!(nodes[2].warped_start, 15.0);
        assert_eq!(nodes[3].warped_start, 26.0);
        assert_eq!(nodes[0].end(), 5.0, "active duration is never compressed");
    }

    #[test]
    fn start_to_start_mode_ignores_durations_matching_python_weka_oracle() {
        // Same nodes as the busy-period test. StartToStart measures gaps between
        // consecutive request *starts* (not the running max end), so the active
        // duration of `a` (end 5.0) does not shrink the 0->2 or 2->100 gap.
        //   starts: 0, 2, 100, 200
        //   0->2   : gap 2   (<=10, no cut)
        //   2->100 : gap 98  (excess 88, cumulative 88, cut at 100)
        //   100->200: gap 100 (excess 90, cumulative 178, cut at 200)
        let mut nodes = vec![
            node("a", 0, 0.0, 5.0),
            node("overlap", 1, 2.0, 1.0),
            node("c", 2, 100.0, 1.0),
            node("d", 3, 200.0, 1.0),
        ];
        apply_idle_warp(&mut nodes, Some(10.0), IdleWarpMode::StartToStart);
        assert_eq!(nodes[0].warped_start, 0.0);
        assert_eq!(nodes[1].warped_start, 2.0);
        assert_eq!(nodes[2].warped_start, 12.0);
        assert_eq!(nodes[3].warped_start, 22.0);
    }

    #[test]
    fn overlapping_causal_child_gets_dispatch_and_first_token_anchors() {
        let mut parent = node("parent", 0, 0.0, 5.0);
        parent.request.streaming = true;
        parent.request.ttft_seconds = Some(1.0);
        let mut child = node("child", 1, 2.0, 1.0);
        child.request.chain_id = "child-chain".into();
        child.request.causal_parent_id = Some("parent".into());
        let mut nodes = vec![parent, child];
        compute_ranks(&mut nodes);
        let mut edges = build_interval_edges(&nodes);
        apply_start_anchors(&nodes, &mut edges);
        let edge = &edges["child"][0];
        assert_eq!(edge.source, "parent");
        assert_eq!(edge.delay_after_predecessor_start_us, Some(2_000_000.0));
        assert_eq!(
            edge.delay_after_predecessor_first_token_us,
            Some(1_000_000.0)
        );
        assert_eq!(edge.delay_after_predecessor_us, None);
    }

    #[test]
    fn content_derived_parent_that_already_finished_gets_end_anchored_edge() {
        // parent: [0.0, 5.0). decoy: [6.0, 8.0), finishes later than parent so
        // the plain interval frontier binds to decoy, not parent, for "child".
        // child starts at 20.0, well after both finish (no overlap at all), so
        // the pre-existing in-flight gate (parent.start <= child.start <
        // parent.raw_end()) is false for parent -- this concretely proves the
        // in-flight gate would reject this content-derived case.
        let parent = node("parent", 0, 0.0, 5.0);
        let decoy = node("decoy", 1, 6.0, 2.0);
        let mut child = node("child", 2, 20.0, 1.0);
        child.request.causal_parent_id = Some("parent".into());
        child.causal_parent_from_content = true;
        assert!(
            !(parent.request.start_seconds <= child.request.start_seconds
                && child.request.start_seconds < parent.request.raw_end()),
            "the in-flight gate must reject this case so the finished-parent branch is exercised"
        );
        let mut nodes = vec![parent, decoy, child];
        compute_ranks(&mut nodes);
        let mut edges = build_interval_edges(&nodes);
        // Sanity: the plain interval frontier (pre-anchor) binds to decoy, not
        // parent, confirming the anchor step is what changes the source below.
        assert_eq!(edges["child"].len(), 1);
        assert_eq!(edges["child"][0].source, "decoy");
        apply_start_anchors(&nodes, &mut edges);
        let incoming = &edges["child"];
        assert_eq!(incoming.len(), 1);
        let edge = &incoming[0];
        assert_eq!(edge.source, "parent");
        assert_eq!(edge.delay_after_predecessor_us, Some(15_000_000.0));
        assert_eq!(edge.delay_after_predecessor_start_us, None);
        assert_eq!(edge.delay_after_predecessor_first_token_us, None);
    }

    #[test]
    fn explicit_chain_parent_replaces_noncausal_interval_frontier() {
        for chain in ["chain", "child-chain"] {
            let parent = node("parent", 0, 0.0, 5.0);
            let decoy = node("decoy", 1, 6.0, 2.0);
            let mut child = node("child", 2, 20.0, 1.0);
            child.request.chain_id = chain.into();
            child.request.causal_parent_id = Some("parent".into());
            let mut nodes = vec![parent, decoy, child];
            compute_ranks(&mut nodes);
            let mut edges = build_interval_edges(&nodes);
            assert_eq!(edges["child"][0].source, "decoy");
            apply_start_anchors(&nodes, &mut edges);
            let [edge] = edges["child"].as_slice() else {
                panic!("noncausal frontier must not gate an explicit continuation or spawn")
            };
            assert_eq!(edge.source, "parent");
            assert_eq!(edge.delay_after_predecessor_us, Some(15_000_000.0));
        }
    }

    #[test]
    fn causal_join_uses_parent_deadline_and_zero_delay_child_terminals() {
        let parent = node("parent", 0, 0.0, 1.0);
        let mut child = node("child", 1, 0.5, 1.5);
        child.request.chain_id = "child-chain".into();
        child.request.causal_parent_id = Some("parent".into());
        let mut child_next = node("child-next", 2, 3.0, 2.0);
        child_next.request.chain_id = "child-chain".into();
        child_next.request.causal_parent_id = Some("child".into());
        let mut grandchild = node("grandchild", 3, 3.5, 0.5);
        grandchild.request.chain_id = "grandchild-chain".into();
        grandchild.request.causal_parent_id = Some("child-next".into());
        let mut detached = node("detached", 4, 4.0, 1.0);
        detached.request.chain_id = "async-chain".into();
        detached.request.causal_parent_id = Some("parent".into());
        detached
            .request
            .async_ancestors
            .insert("async-chain".into());
        let decoy = node("decoy", 5, 5.0, 1.0);
        let mut resume = node("resume", 6, 10.0, 1.0);
        resume.request.causal_parent_id = Some("parent".into());
        let mut nodes = vec![
            parent, child, child_next, grandchild, detached, decoy, resume,
        ];
        compute_ranks(&mut nodes);
        let mut edges = build_interval_edges(&nodes);
        apply_start_anchors(&nodes, &mut edges);
        let incoming = &edges["resume"];
        assert_eq!(incoming.len(), 3);
        assert_eq!(incoming[0].source, "parent");
        assert_eq!(incoming[0].delay_after_predecessor_us, Some(9_000_000.0));
        assert_eq!(incoming[1].source, "child-next");
        assert_eq!(incoming[2].source, "grandchild");
        assert!(
            incoming[1..]
                .iter()
                .all(|edge| edge.delay_after_predecessor_us == Some(0.0))
        );
    }

    #[test]
    fn overlapping_same_chain_turn_floors_completion_delay_at_zero() {
        let parent = node("parent", 0, 0.0, 5.0);
        let mut resume = node("resume", 1, 2.0, 1.0);
        resume.request.causal_parent_id = Some("parent".into());
        let mut nodes = vec![parent, resume];
        compute_ranks(&mut nodes);
        let mut edges = build_interval_edges(&nodes);
        apply_start_anchors(&nodes, &mut edges);
        assert_eq!(edges["resume"][0].delay_after_predecessor_us, Some(0.0));
        assert_eq!(edges["resume"][0].delay_after_predecessor_start_us, None);
    }

    #[test]
    fn interval_frontier_preserves_and_fan_in_and_async_exclusion() {
        let a = node("a", 0, 0.0, 4.0);
        let b = node("b", 1, 1.0, 2.0);
        let target = node("target", 2, 6.0, 1.0);
        let mut nodes = vec![a, b, target];
        compute_ranks(&mut nodes);
        let edges = build_interval_edges(&nodes);
        let incoming = &edges["target"];
        assert_eq!(incoming.len(), 2);
        assert_eq!(incoming[0].source, "a");
        assert_eq!(incoming[0].delay_after_predecessor_us, Some(2_000_000.0));
        assert_eq!(incoming[1].source, "b");
        assert_eq!(incoming[1].delay_after_predecessor_us, Some(0.0));

        nodes[0]
            .request
            .async_ancestors
            .insert("fire-and-forget".into());
        let edges = build_interval_edges(&nodes);
        assert_eq!(
            edges["target"]
                .iter()
                .map(|edge| edge.source.as_str())
                .collect::<Vec<_>>(),
            ["b"]
        );
    }

    /// A candidate carrying async ancestors is not covered by a later plain
    /// candidate, so the suffix-maximum shortcut must keep it in the frontier.
    ///
    /// The target carries the same async scope, which is what admits `a` as a
    /// candidate at all. `a` ends at 1.0 and `b` starts at 2.0, so a plain `a`
    /// would be covered; `a`'s async scope is not a subset of `b`'s, which
    /// excludes that pair.
    #[test]
    fn async_candidate_is_not_covered_by_a_later_plain_candidate() {
        let mut a = node("a", 0, 0.0, 1.0);
        a.request.async_ancestors.insert("agent".into());
        let b = node("b", 1, 2.0, 1.0);
        let mut target = node("target", 2, 5.0, 1.0);
        target.request.async_ancestors.insert("agent".into());
        let mut nodes = vec![a, b, target];
        compute_ranks(&mut nodes);
        let edges = build_interval_edges(&nodes);
        assert_eq!(
            edges["target"]
                .iter()
                .map(|edge| edge.source.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"],
            "an async-scoped candidate stays in the frontier"
        );
    }

    /// A candidate whose async scope the later candidate shares is covered, so
    /// the pairwise branch drops it exactly as the plain shortcut would.
    #[test]
    fn async_candidate_is_covered_by_a_later_candidate_sharing_its_scope() {
        let mut a = node("a", 0, 0.0, 1.0);
        a.request.async_ancestors.insert("agent".into());
        let mut b = node("b", 1, 2.0, 1.0);
        b.request.async_ancestors.insert("agent".into());
        let mut target = node("target", 2, 5.0, 1.0);
        target.request.async_ancestors.insert("agent".into());
        let mut nodes = vec![a, b, target];
        compute_ranks(&mut nodes);
        let edges = build_interval_edges(&nodes);
        assert_eq!(
            edges["target"]
                .iter()
                .map(|edge| edge.source.as_str())
                .collect::<Vec<_>>(),
            ["b"]
        );
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};

    use super::*;
    use crate::graph::recorded_trace::trie::RecordedRequest;

    fn node(id: &str, order: usize, start: f64, duration: f64) -> TrieNode {
        TrieNode {
            request: RecordedRequest {
                node_id: id.into(),
                chain_id: "chain".into(),
                turn_index: order,
                order,
                hash_ids: vec![order as i128],
                input_tokens: 1,
                output_tokens: 1,
                start_seconds: start,
                duration_seconds: duration,
                model: None,
                streaming: false,
                ttft_seconds: None,
                causal_parent_id: None,
                async_ancestors: HashSet::new(),
                max_tokens: 1,
                extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                adapter_metadata: BTreeMap::new(),
                explicit_tags: None,
                block_lens: None,
            },
            admission_order: order,
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            warped_start: start,
            rank: 0,
        }
    }

    #[test]
    fn idle_warp_caps_only_dead_time_after_the_active_interval() {
        let mut nodes = vec![node("a", 0, 0.0, 2.0), node("b", 1, 137_124.0, 1.0)];
        apply_idle_warp(&mut nodes, Some(60.0), IdleWarpMode::BusyPeriod);
        assert_eq!(nodes[0].warped_start, 0.0);
        assert_eq!(nodes[1].warped_start, 62.0);
        assert_eq!(nodes[0].end(), 2.0);
        assert_eq!(nodes[1].end(), 63.0);
    }

    // `None` disables warping, an
    // over-cap idle gap collapses to the cap, and a sub-cap gap is untouched.
    #[test]
    fn idle_warp_tri_state_matches_python_cap_semantics() {
        // Over-cap gap: intervals (0,2),(100,101); idle 100-2=98 > 60 cap,
        // excess 98-60=38, so b warps 100-38=62.
        let mut over = vec![node("a", 0, 0.0, 2.0), node("b", 1, 100.0, 1.0)];
        apply_idle_warp(&mut over, Some(60.0), IdleWarpMode::BusyPeriod);
        assert_eq!(over[0].warped_start, 0.0);
        assert_eq!(over[1].warped_start, 62.0);

        // `None` leaves warped_start at the raw start_seconds.
        let mut disabled = vec![node("a", 0, 0.0, 2.0), node("b", 1, 100.0, 1.0)];
        apply_idle_warp(&mut disabled, None, IdleWarpMode::BusyPeriod);
        assert_eq!(disabled[0].warped_start, 0.0);
        assert_eq!(disabled[1].warped_start, 100.0);

        // Sub-cap gap: idle 50-2=48 <= 60 cap → no cut, raw passthrough.
        let mut under = vec![node("a", 0, 0.0, 2.0), node("b", 1, 50.0, 1.0)];
        apply_idle_warp(&mut under, Some(60.0), IdleWarpMode::BusyPeriod);
        assert_eq!(under[0].warped_start, 0.0);
        assert_eq!(under[1].warped_start, 50.0);
    }

    #[test]
    fn interval_frontier_keeps_concurrent_predecessors_and_binds_latest_end() {
        let mut nodes = vec![
            node("root", 0, 0.0, 1.0),
            node("left", 1, 1.2, 2.8),
            node("right", 2, 1.3, 3.7),
            node("join", 3, 5.2, 1.0),
        ];
        compute_ranks(&mut nodes);
        let incoming = build_interval_edges(&nodes);
        let join = &incoming["join"];
        assert_eq!(join.len(), 2);
        let left = join.iter().find(|edge| edge.source == "left").unwrap();
        let right = join.iter().find(|edge| edge.source == "right").unwrap();
        assert_eq!(left.delay_after_predecessor_us, Some(0.0));
        assert!((right.delay_after_predecessor_us.unwrap() - 200_000.0).abs() < 1.0e-6);
    }

    #[test]
    fn async_subtree_completion_does_not_join_the_launching_scope() {
        let root = node("root", 0, 0.0, 0.5);
        let mut child = node("async", 1, 0.6, 0.2);
        child.request.async_ancestors.insert("agent".into());
        let resume = node("resume", 2, 3.0, 0.5);
        let mut nodes = vec![root, child, resume];
        compute_ranks(&mut nodes);
        let incoming = build_interval_edges(&nodes);
        assert!(incoming["resume"].iter().all(|edge| edge.source != "async"));
    }

    #[test]
    fn overlapping_streaming_cause_gets_dispatch_and_first_token_anchors() {
        let mut parent = node("parent", 0, 0.0, 8.0);
        parent.request.streaming = true;
        parent.request.ttft_seconds = Some(1.5);
        let mut child = node("child", 1, 2.5, 1.0);
        child.request.chain_id = "child-chain".into();
        child.request.causal_parent_id = Some("parent".into());
        let mut nodes = vec![parent, child];
        compute_ranks(&mut nodes);
        let mut incoming = build_interval_edges(&nodes);
        apply_start_anchors(&nodes, &mut incoming);
        let [edge] = incoming["child"].as_slice() else {
            panic!("overlapping cause must collapse to one start anchor")
        };
        assert_eq!(edge.source, "parent");
        assert_eq!(edge.delay_after_predecessor_start_us, Some(2_500_000.0));
        assert_eq!(
            edge.delay_after_predecessor_first_token_us,
            Some(1_000_000.0)
        );
        assert_eq!(edge.delay_after_predecessor_us, None);
    }

    /// The full-scan candidate gather: scan the whole rank-ordered list and
    /// filter it. Kept as the reference the bounded scan must reproduce
    /// exactly, ordering included.
    fn gather_candidates_by_full_scan(
        nodes: &[TrieNode],
        by_rank: &[usize],
        target_index: usize,
    ) -> Vec<usize> {
        let target = &nodes[target_index];
        by_rank
            .iter()
            .copied()
            .filter(|candidate_index| {
                *candidate_index != target_index
                    && nodes[*candidate_index].rank < target.rank
                    && nodes[*candidate_index].request.raw_end() <= target.request.start_seconds
                    && !async_excluded(&nodes[*candidate_index], target)
            })
            .collect()
    }

    /// Adversarial interval mix for the gather checks: sequential, overlapping,
    /// and tied starts, plus async-scoped requests that the pairwise coverage
    /// branch has to keep separate.
    fn adversarial_trace(count: usize) -> Vec<TrieNode> {
        let mut nodes = (0..count)
            .map(|index| {
                let start = match index % 7 {
                    0 => index as f64 * 3.0,
                    1 | 2 => (index / 7) as f64 * 2.0,
                    3 => 0.0,
                    _ => (index / 3) as f64 * 0.5,
                };
                let duration = 0.25 + ((index * 5) % 9) as f64 * 0.5;
                let mut built = node(&format!("n{index}"), index, start, duration);
                if index % 5 == 0 {
                    built
                        .request
                        .async_ancestors
                        .insert(format!("scope{}", index % 3));
                }
                built
            })
            .collect::<Vec<_>>();
        compute_ranks(&mut nodes);
        nodes
    }

    /// The bounded gather must return the same candidates in the same order as
    /// the unbounded scan. Order is load-bearing: it decides the suffix-maximum
    /// coverage pass and the order edges are emitted in the frontier.
    #[test]
    fn candidate_gather_matches_the_full_scan_including_order() {
        let nodes = adversarial_trace(240);
        let by_rank = ranked_indices(&nodes);
        let mut scratch = EdgeScratch::default();
        for target_index in 0..nodes.len() {
            let _ = build_interval_edges_for_target(&nodes, &by_rank, target_index, &mut scratch);
            assert_eq!(
                scratch.candidates,
                gather_candidates_by_full_scan(&nodes, &by_rank, target_index),
                "candidate gather diverged for target {target_index}"
            );
        }
    }

    /// The gather must inspect the target's rank prefix, never the whole rank
    /// list. A target of rank `r` inspects `r` predecessors plus the one entry
    /// that ends the prefix, so a pass over `n` targets inspects `n(n+1)/2`
    /// entries. Restoring the unbounded filter makes this `n^2`.
    #[test]
    fn candidate_gather_inspects_only_the_targets_rank_prefix() {
        const COUNT: usize = 64;
        let nodes = adversarial_trace(COUNT);
        let by_rank = ranked_indices(&nodes);
        reset_candidate_scan_visits();
        let mut scratch = EdgeScratch::default();
        for target_index in 0..nodes.len() {
            let _ = build_interval_edges_for_target(&nodes, &by_rank, target_index, &mut scratch);
        }
        let visited = candidate_scan_visits();
        assert_eq!(visited, COUNT * (COUNT + 1) / 2);
        assert!(
            visited < COUNT * COUNT,
            "the gather must not inspect the whole rank list for every target"
        );
    }
}
