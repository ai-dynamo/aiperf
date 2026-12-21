// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linear-time longest-prefix content-parent resolution.

use rustc_hash::FxHashMap;

use super::{BlockHash, TrieNode};

#[derive(Clone, Copy)]
struct RecordedEndTerminal {
    node_index: usize,
    finish: f64,
    ambiguous: bool,
}

/// One depth's unambiguous, recorded-time-latest content-matching owner,
/// as recorded onto a node by `resolve_content_parents`. "Latest" here means
/// latest by recorded finish time among owners sharing this depth's prefix —
/// it says nothing about whether that owner has finished relative to any one
/// child; that check is `derive_causal_parents_from_content`'s job.
#[derive(Debug, Clone, Copy)]
pub(super) struct CausalContentCandidate {
    pub(super) node_index: usize,
    pub(super) match_len: usize,
}

#[derive(Default)]
struct State {
    latest_terminal: Option<usize>,
    earliest_passer: Option<usize>,
    latest_terminal_by_recorded_end: Option<RecordedEndTerminal>,
}

pub(super) fn resolve_content_parents(nodes: &mut [TrieNode]) {
    let mut states = vec![State::default()];
    // Trie edges live in one flat `(parent state, block hash) -> child state`
    // map instead of a `HashMap` per state. A per-state map reserved its own
    // table on the first child, so a trace with one state per distinct block
    // paid one heap allocation per block; the flat map pays one table for the
    // whole trace. The walk, the state numbering, and every recorded value are
    // unchanged, so the resulting trie is identical.
    let mut children: FxHashMap<(usize, BlockHash), usize> = FxHashMap::default();
    // node_index is the node's identity, not just an array offset: it is
    // stored into `states` and into `CausalContentCandidate` for later
    // owner lookups, so `enumerate()` would still need the index kept
    // alongside the item.
    #[allow(clippy::needless_range_loop)]
    for node_index in 0..nodes.len() {
        // Read the block ids through the node instead of cloning the whole
        // vector: the trie walk only needs `Copy` `BlockHash` values, and a
        // per-node clone is one heap allocation per request on a trace that may
        // carry millions of blocks.
        let finish = nodes[node_index].request.raw_end();
        let mut state = 0_usize;
        let mut matched = 0_usize;
        let mut best_full = None;
        let mut best_partial = None;
        // One entry per depth that has an unambiguous finished terminal,
        // shallowest first. Kept as a chain (not just the deepest) so
        // `derive_causal_parents_from_content` can fall back to a shallower,
        // already-finished owner when the deepest match is still in flight
        // relative to a given child — a deeper candidate is not always the
        // right one, since "deepest" here means longest content match, not
        // "most eligible causal parent".
        let mut finished_chain: Vec<CausalContentCandidate> = Vec::new();
        for hash in &nodes[node_index].request.hash_ids {
            let Some(next) = children.get(&(state, *hash)).copied() else {
                break;
            };
            state = next;
            matched += 1;
            if let Some(owner) = states[state].latest_terminal {
                best_full = Some(owner);
            }
            if let Some(owner) = states[state].earliest_passer {
                best_partial = Some(owner);
            }
            if let Some(candidate) = states[state].latest_terminal_by_recorded_end
                && !candidate.ambiguous
            {
                finished_chain.push(CausalContentCandidate {
                    node_index: candidate.node_index,
                    match_len: matched,
                });
            }
        }

        nodes[node_index].content_parent = best_full.or(best_partial);
        nodes[node_index].causal_content_candidates = finished_chain;

        if nodes[node_index].request.hash_ids.is_empty() {
            continue;
        }
        for hash in &nodes[node_index].request.hash_ids[matched..] {
            let next = if let Some(next) = children.get(&(state, *hash)).copied() {
                next
            } else {
                let next = states.len();
                states.push(State::default());
                children.insert((state, *hash), next);
                next
            };
            state = next;
            if states[state].earliest_passer.is_none() {
                states[state].earliest_passer = Some(node_index);
            }
        }
        states[state].latest_terminal = Some(node_index);

        // `finish` can only be non-finite via a non-finite `duration_seconds`
        // (start_seconds is derived from an integer millisecond field). A
        // non-finite duration is only ever `+-inf`, never NaN, and `inf`
        // compares correctly under both `>` and `==` below — so this slot
        // never gets wedged by an unresolvable comparison.
        let entry = &mut states[state].latest_terminal_by_recorded_end;
        match entry {
            None => {
                *entry = Some(RecordedEndTerminal {
                    node_index,
                    finish,
                    ambiguous: false,
                });
            }
            Some(existing) if finish > existing.finish => {
                *entry = Some(RecordedEndTerminal {
                    node_index,
                    finish,
                    ambiguous: false,
                });
            }
            Some(existing) if finish == existing.finish && existing.node_index != node_index => {
                existing.ambiguous = true;
            }
            _ => {}
        }
    }
}

/// Derive `causal_parent_id` for nodes lacking an explicit causal parent from
/// each node's resolved `causal_content_candidates` chain, guarded by a
/// minimum matched content-block count and by the candidate having already
/// finished (`raw_end() <= start_seconds`) before the child started.
/// `min_match_blocks == None` disables derivation entirely, leaving
/// `causal_parent_id` untouched.
///
/// Walks the chain deepest-first so a still-in-flight deepest match falls
/// back to the nearest shallower candidate that has both cleared the guard
/// and already finished, rather than yielding no parent at all — the
/// longest content match is not always the earliest-eligible causal parent.
pub(super) fn derive_causal_parents_from_content(
    nodes: &mut [TrieNode],
    min_match_blocks: Option<usize>,
) {
    let Some(min_match_blocks) = min_match_blocks else {
        return;
    };
    let decisions: Vec<(usize, Option<usize>)> = nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.request.causal_parent_id.is_none())
        .map(|(index, node)| {
            let candidate = node
                .causal_content_candidates
                .iter()
                .rev()
                .filter(|candidate| candidate.match_len >= min_match_blocks)
                .map(|candidate| candidate.node_index)
                .find(|&parent_index| {
                    nodes[parent_index].request.raw_end() <= node.request.start_seconds
                });
            (index, candidate)
        })
        .collect();
    for (index, parent_index) in decisions {
        if let Some(parent_index) = parent_index {
            let parent_node_id = nodes[parent_index].request.node_id.clone();
            nodes[index].request.causal_parent_id = Some(parent_node_id);
            nodes[index].causal_parent_from_content = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};

    use super::*;
    use crate::graph::recorded_trace::trie::RecordedRequest;

    fn node(id: &str, order: usize, hashes: &[i64]) -> TrieNode {
        TrieNode {
            request: RecordedRequest {
                node_id: id.into(),
                chain_id: "c".into(),
                turn_index: order,
                order,
                hash_ids: hashes.iter().map(|value| i128::from(*value)).collect(),
                input_tokens: hashes.len(),
                output_tokens: 1,
                start_seconds: order as f64,
                duration_seconds: 1.0,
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
            warped_start: order as f64,
            rank: 0,
        }
    }

    /// Extends `node` with explicit start/duration so `raw_end()` can be
    /// controlled independently of admission order, for causal-candidate
    /// recorded-time tie-break tests.
    fn node_with_timing(
        order: usize,
        hash_ids: Vec<BlockHash>,
        start_seconds: f64,
        duration_seconds: f64,
    ) -> TrieNode {
        let hashes: Vec<i64> = hash_ids.iter().map(|value| *value as i64).collect();
        let mut n = node(&order.to_string(), order, &hashes);
        n.request.start_seconds = start_seconds;
        n.request.duration_seconds = duration_seconds;
        n
    }

    #[test]
    fn full_prefix_prefers_latest_and_partial_prefers_earliest() {
        let mut nodes = vec![
            node("a", 0, &[1, 2]),
            node("b", 1, &[1, 2]),
            node("full", 2, &[1, 2, 3]),
            node("partial", 3, &[1, 9]),
        ];
        resolve_content_parents(&mut nodes);
        assert_eq!(nodes[2].content_parent, Some(1));
        assert_eq!(nodes[3].content_parent, Some(0));
    }

    #[test]
    fn a_shared_trailing_hash_resolves_within_its_own_prefix() {
        let mut nodes = vec![
            node("a", 0, &[1, 7]),
            node("b", 1, &[2, 7]),
            node("child", 2, &[1, 7, 9]),
        ];
        resolve_content_parents(&mut nodes);
        // The `(state, BlockHash)` key keeps a hash reused beneath a different
        // prefix from resolving to that other prefix's owner.
        assert_eq!(nodes[2].content_parent, Some(0));
    }

    #[test]
    fn causal_candidate_prefers_latest_recorded_finish_not_admission_order() {
        // Admitted in order A, B, C. A finishes last (raw_end = 100) despite being
        // admitted first; C finishes first (raw_end = 12) despite being admitted last.
        // The causal candidate for a later full-prefix match must be A, not C.
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 100.0), // A: raw_end = 100.0
            node_with_timing(1, vec![1, 2], 10.0, 5.0),  // B: raw_end = 15.0
            node_with_timing(2, vec![1, 2], 10.0, 2.0),  // C: raw_end = 12.0
            node_with_timing(3, vec![1, 2, 3], 20.0, 1.0), // child: full match at depth 2
        ];
        resolve_content_parents(&mut nodes);
        let deepest = nodes[3].causal_content_candidates.last().unwrap();
        assert_eq!(deepest.node_index, 0);
        assert_eq!(deepest.match_len, 2);
    }

    #[test]
    fn causal_candidate_tie_at_deepest_depth_resolves_to_no_match() {
        // A and B both finish at raw_end = 50.0 with identical full hash sequences.
        // The tie must not be silently broken; the child gets no causal candidate.
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 50.0), // A: raw_end = 50.0
            node_with_timing(1, vec![1, 2], 10.0, 40.0), // B: raw_end = 50.0, ties A
            node_with_timing(2, vec![1, 2, 3], 60.0, 1.0), // child
        ];
        resolve_content_parents(&mut nodes);
        assert!(nodes[2].causal_content_candidates.is_empty());
    }

    #[test]
    fn causal_candidate_falls_back_to_shallower_unambiguous_match() {
        // X is the sole depth-1 terminal (unambiguous). A and B both terminate at
        // depth 2 with identical raw_end = 30.0, tying and setting `ambiguous` on
        // that depth-2 trie state. The child's walk passes depth 1 (pushes X onto
        // the chain) then depth 2 (A then B tie, ambiguous -> nothing pushed at
        // depth 2). The chain ends up holding only X, from depth 1.
        let mut nodes = vec![
            node_with_timing(0, vec![1], 0.0, 50.0), // X: sole depth-1 terminal, raw_end = 50.0
            node_with_timing(1, vec![1, 2], 0.0, 30.0), // A: depth-2 terminal, raw_end = 30.0
            node_with_timing(2, vec![1, 2], 10.0, 20.0), // B: depth-2 terminal, raw_end = 30.0, ties A
            node_with_timing(3, vec![1, 2, 3], 60.0, 1.0), // child: depth1=X (unambiguous), depth2=A/B tie (ambiguous)
        ];
        resolve_content_parents(&mut nodes);
        assert_eq!(nodes[3].causal_content_candidates.len(), 1);
        let only = nodes[3].causal_content_candidates[0];
        assert_eq!(only.node_index, 0);
        assert_eq!(only.match_len, 1);
    }

    #[test]
    fn causal_candidate_none_when_no_full_prefix_match() {
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 5.0),
            node_with_timing(1, vec![1, 9], 10.0, 1.0), // partial match only, diverges at depth 2
        ];
        resolve_content_parents(&mut nodes);
        assert!(nodes[1].causal_content_candidates.is_empty());
        assert_eq!(nodes[1].content_parent, Some(0)); // earliest_passer fallback unaffected
    }

    #[test]
    fn derive_causal_parent_falls_back_past_deeper_still_in_flight_match() {
        // X ([1]) finishes early (raw_end = 1.0) and is a genuine, unambiguous
        // depth-1 content ancestor. A ([1,2]) matches more deeply but is still
        // running relative to the child's start (raw_end = 100.0 > child's
        // start_seconds = 10.0). The deepest match must not shadow the valid,
        // already-finished shallower one — the derived parent should be X, not
        // "no parent at all".
        let mut nodes = vec![
            node_with_timing(0, vec![1], 0.0, 1.0), // X: raw_end = 1.0
            node_with_timing(1, vec![1, 2], 0.0, 100.0), // A: raw_end = 100.0, still in flight
            node_with_timing(2, vec![1, 2, 3], 10.0, 1.0), // child
        ];
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, Some(1));
        assert_eq!(
            nodes[2].request.causal_parent_id,
            Some(nodes[0].request.node_id.clone())
        );
    }

    #[test]
    fn derive_causal_parent_sets_id_when_above_guard_and_already_finished() {
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 10.0), // parent: raw_end = 10.0, node_id "n0"
            node_with_timing(1, vec![1, 2, 3], 15.0, 1.0), // child: starts after parent finished
        ];
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, Some(2));
        assert_eq!(
            nodes[1].request.causal_parent_id,
            Some(nodes[0].request.node_id.clone())
        );
    }

    #[test]
    fn derive_causal_parent_skips_below_guard() {
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 10.0),
            node_with_timing(1, vec![1, 2, 3], 15.0, 1.0),
        ];
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, Some(3)); // match_len is 2, guard requires 3
        assert_eq!(nodes[1].request.causal_parent_id, None);
    }

    #[test]
    fn derive_causal_parent_disabled_when_threshold_unset() {
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 10.0),
            node_with_timing(1, vec![1, 2, 3], 15.0, 1.0),
        ];
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, None);
        assert_eq!(nodes[1].request.causal_parent_id, None);
    }

    #[test]
    fn derive_causal_parent_rejects_candidate_not_yet_finished() {
        // Candidate's raw_end() (12.0) is after the child's start_seconds (10.0) -
        // they overlap in time, so the candidate cannot be a valid causal parent
        // even though it is the only entry in the causal content candidate chain.
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 5.0, 7.0), // raw_end = 12.0
            node_with_timing(1, vec![1, 2, 3], 10.0, 1.0), // starts at 10.0, before parent finishes
        ];
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, Some(2));
        assert_eq!(nodes[1].request.causal_parent_id, None);
    }

    #[test]
    fn derive_causal_parent_never_overwrites_explicit_chain() {
        let mut nodes = vec![
            node_with_timing(0, vec![1, 2], 0.0, 10.0),
            node_with_timing(1, vec![1, 2, 3], 15.0, 1.0),
        ];
        nodes[1].request.causal_parent_id = Some("explicit-parent".to_string());
        resolve_content_parents(&mut nodes);
        derive_causal_parents_from_content(&mut nodes, Some(2));
        assert_eq!(
            nodes[1].request.causal_parent_id,
            Some("explicit-parent".to_string())
        );
    }
}
