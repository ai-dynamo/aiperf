// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Graph-derived adjacency helper for the async-dataflow executor.
//!
//! A pure adjacency view over the parsed graph's static edges; holds no per-trace
//! state (that lives on `TraceContext`), so it is shared across every trace.

use aiperf_core::model::graph::model::{END_NODE_ID, GraphRecord, START_NODE_ID, StaticEdge};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A scheduler construction error for an edge anchored on an event its source
/// can never produce.
///
/// A START edge is the only such topology: START is the trace-origin marker, so
/// it has no dispatch or first-token event to measure a successor from. A node
/// with any other anchored fan-in shape — mixed anchors, or several
/// dispatch-anchored in-edges — is scheduled, and its firing gate measures each
/// edge from a real event the executor records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartAnchorError(pub String);

impl std::fmt::Display for StartAnchorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for StartAnchorError {}

pub struct Scheduler {
    static_succ: BTreeMap<String, Vec<String>>,
    start_anchored_succ: BTreeMap<String, Vec<String>>,
    first_token_anchored_succ: BTreeMap<String, Vec<String>>,
    static_pred_edges: BTreeMap<String, Vec<StaticEdge>>,
    entry: Vec<String>,
}

impl Scheduler {
    pub fn new(graph: &GraphRecord) -> Result<Self, StartAnchorError> {
        let mut scheduler = Scheduler {
            static_succ: BTreeMap::new(),
            start_anchored_succ: BTreeMap::new(),
            first_token_anchored_succ: BTreeMap::new(),
            static_pred_edges: BTreeMap::new(),
            entry: Vec::new(),
        };
        scheduler.extend(&graph.edges)?;
        Ok(scheduler)
    }

    /// Fold additional edges into this scheduler's adjacency in place.
    ///
    /// Used by windowed streaming replay to extend an already-running trace's
    /// scheduler as new nodes/edges arrive, without discarding the adjacency
    /// (and therefore the firing state) already built for earlier windows. A
    /// rejected edge (non-completion START anchor) leaves the scheduler
    /// unchanged: the anchor check runs over the batch before anything is
    /// folded into `self`.
    ///
    /// Anchored fan-in needs no admission rule here. A target may combine
    /// dispatch-, completion- and first-token-anchored in-edges, or carry
    /// several dispatch-anchored in-edges; the executor parks such a target on
    /// every in-edge event before it reads its firing gate, so each edge's
    /// deadline is measured from an event that actually happened.
    pub fn extend(&mut self, edges: &[StaticEdge]) -> Result<(), StartAnchorError> {
        // Reject an edge whose START anchor START cannot provide, in edge order.
        for edge in edges {
            if let Some(message) = non_completion_start_message(edge) {
                return Err(StartAnchorError(message));
            }
        }

        for edge in edges {
            if edge.delay_after_predecessor_first_token_us.is_some() {
                self.first_token_anchored_succ
                    .entry(edge.source.clone())
                    .or_default()
                    .push(edge.target.clone());
            } else if edge.delay_after_predecessor_start_us.is_some() {
                self.start_anchored_succ
                    .entry(edge.source.clone())
                    .or_default()
                    .push(edge.target.clone());
            } else {
                self.static_succ
                    .entry(edge.source.clone())
                    .or_default()
                    .push(edge.target.clone());
            }
            self.static_pred_edges
                .entry(edge.target.clone())
                .or_default()
                .push(edge.clone());
        }

        // Recompute entry nodes: successors of START (dedup, END suppressed),
        // edge order. Cheap relative to a window's node count and keeps this
        // correct if a later window ever adds a new START edge.
        let mut entry: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        if let Some(targets) = self.static_succ.get(START_NODE_ID) {
            for target in targets {
                if target == END_NODE_ID || seen.contains(target) {
                    continue;
                }
                seen.insert(target.clone());
                entry.push(target.clone());
            }
        }
        self.entry = entry;
        Ok(())
    }

    /// Node ids that fire at trace start (successors of START; END suppressed).
    ///
    /// Borrows the precomputed entry list; hot scheduling path, so no per-call
    /// allocation or id clone.
    pub fn entry_nodes(&self) -> impl Iterator<Item = &str> {
        self.entry.iter().map(String::as_str)
    }

    /// Static successors after `node_id` completes (start- and first-token-
    /// anchored edges excluded; END suppressed).
    ///
    /// Borrows the immutable adjacency; hot scheduling path, so no per-call
    /// allocation or id clone.
    pub fn successors_after(&self, node_id: &str) -> impl Iterator<Item = &str> {
        self.static_succ
            .get(node_id)
            .into_iter()
            .flatten()
            .filter(|t| *t != END_NODE_ID)
            .map(String::as_str)
    }

    /// StaticEdge objects targeting `node_id` (for gate computation).
    pub fn incoming_static_edges(&self, node_id: &str) -> &[StaticEdge] {
        self.static_pred_edges
            .get(node_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Successors wired via start-anchored edges; scheduled at `node_id`'s
    /// DISPATCH, not completion. END suppressed.
    ///
    /// Borrows the immutable adjacency; hot scheduling path, so no per-call
    /// allocation or id clone.
    pub fn start_anchored_successors(&self, node_id: &str) -> impl Iterator<Item = &str> {
        self.start_anchored_succ
            .get(node_id)
            .into_iter()
            .flatten()
            .filter(|t| *t != END_NODE_ID)
            .map(String::as_str)
    }

    /// Successors wired via first-token-anchored edges; scheduled when
    /// `node_id` observes its first token, not at completion. END suppressed.
    ///
    /// Borrows the immutable adjacency; hot scheduling path, so no per-call
    /// allocation or id clone.
    pub fn first_token_anchored_successors(&self, node_id: &str) -> impl Iterator<Item = &str> {
        self.first_token_anchored_succ
            .get(node_id)
            .into_iter()
            .flatten()
            .filter(|t| *t != END_NODE_ID)
            .map(String::as_str)
    }
}

/// Why this edge cannot be admitted, if its START anchor is one START cannot
/// provide. `None` admits the edge.
fn non_completion_start_message(edge: &StaticEdge) -> Option<String> {
    (edge.source == START_NODE_ID
        && (edge.delay_after_predecessor_start_us.is_some()
            || edge.delay_after_predecessor_first_token_us.is_some()))
    .then(|| {
        format!(
            "START edge to {:?} must use completion anchoring because START has no dispatch or first-token event",
            edge.target
        )
    })
}

/// Zero the leading phase-start offsets (`--burst-phase-starts` collapse).
///
/// Returns a rebuilt graph; identity-preserving for untouched nodes/edges.
pub fn collapse_leading_start_offsets(graph: &GraphRecord) -> GraphRecord {
    let has_real_pred: std::collections::HashSet<&str> = graph
        .edges
        .iter()
        .filter(|e| e.source != START_NODE_ID)
        .map(|e| e.target.as_str())
        .collect();

    let mut new_graph = graph.clone();
    for edge in &mut new_graph.edges {
        if edge.source == START_NODE_ID && edge.min_start_delay_us.unwrap_or(0.0) != 0.0 {
            edge.min_start_delay_us = Some(0.0);
        }
    }
    for (nid, node) in Arc::make_mut(&mut new_graph.nodes).iter_mut() {
        if let Some(node) = node.as_llm_mut() {
            let has_delay = node.min_start_delay_us.unwrap_or(0.0) != 0.0;
            if has_delay && !has_real_pred.contains(nid.as_str()) {
                node.min_start_delay_us = Some(0.0);
            }
        }
    }
    new_graph
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(json: &str) -> GraphRecord {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn public_error_tuple_source_compatibility() {
        let start_anchor = StartAnchorError("start anchor".to_owned());
        assert_eq!(start_anchor.0, "start anchor");
    }

    #[test]
    fn entry_successors_and_end_suppressed() {
        let g = graph(
            r#"{
            "nodes": {
                "a": {"kind":"llm","output":"oa"},
                "b": {"kind":"llm","output":"ob"}
            },
            "edges": [
                {"edge_type":"static","source":"START","target":"a"},
                {"edge_type":"static","source":"a","target":"b"},
                {"edge_type":"static","source":"b","target":"END"}
            ]
        }"#,
        );
        let sched = Scheduler::new(&g).unwrap();
        assert_eq!(sched.entry_nodes().collect::<Vec<_>>(), vec!["a"]);
        assert_eq!(sched.successors_after("a").collect::<Vec<_>>(), vec!["b"]);
        assert_eq!(sched.successors_after("b").count(), 0); // END suppressed
    }

    #[test]
    fn start_anchored_routed_separately() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"}},
            "edges": [
                {"edge_type":"static","source":"START","target":"a"},
                {"edge_type":"static","source":"a","target":"b","delay_after_predecessor_start_us":5.0}
            ]
        }"#,
        );
        let sched = Scheduler::new(&g).unwrap();
        assert_eq!(sched.successors_after("a").count(), 0);
        assert_eq!(
            sched.start_anchored_successors("a").collect::<Vec<_>>(),
            vec!["b"]
        );
    }

    #[test]
    fn first_token_successor_is_routed_before_completion_adjacency() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"}},
            "edges": [
                {"edge_type":"static","source":"START","target":"a"},
                {"edge_type":"static","source":"a","target":"b","delay_after_predecessor_first_token_us":5.0}
            ]
        }"#,
        );
        let sched = Scheduler::new(&g).unwrap();
        assert_eq!(sched.successors_after("a").count(), 0);
        assert_eq!(
            sched
                .first_token_anchored_successors("a")
                .collect::<Vec<_>>(),
            vec!["b"]
        );
    }

    #[test]
    fn start_edges_reject_dispatch_and_first_token_anchors() {
        for timing in [
            "\"delay_after_predecessor_start_us\":5.0",
            "\"delay_after_predecessor_first_token_us\":5.0",
        ] {
            let g = graph(&format!(
                r#"{{"nodes":{{"a":{{"kind":"llm","output":"oa"}}}},"edges":[{{"edge_type":"static","source":"START","target":"a",{timing}}}]}}"#
            ));
            assert!(Scheduler::new(&g).is_err(), "{timing}");
        }
    }

    #[test]
    fn mixed_anchor_fan_in_is_admitted_and_routed_by_anchor_kind() {
        // A target may combine a dispatch-anchored and a completion-anchored
        // in-edge. The executor parks such a target on every in-edge event
        // before it reads its firing gate, so both deadlines are measured from
        // events that actually happened.
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"},
                      "c": {"kind":"llm","output":"oc"}},
            "edges": [
                {"edge_type":"static","source":"a","target":"c","delay_after_predecessor_start_us":5.0},
                {"edge_type":"static","source":"b","target":"c"}
            ]
        }"#,
        );
        let sched = Scheduler::new(&g).expect("mixed-anchor fan-in is admitted");
        assert_eq!(sched.successors_after("a").count(), 0);
        assert_eq!(
            sched.start_anchored_successors("a").collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(sched.successors_after("b").collect::<Vec<_>>(), vec!["c"]);
        assert_eq!(sched.incoming_static_edges("c").len(), 2);
    }

    #[test]
    fn multi_start_anchor_fan_in_is_admitted_and_keeps_both_dispatch_edges() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"},
                      "c": {"kind":"llm","output":"oc"}},
            "edges": [
                {"edge_type":"static","source":"a","target":"c","delay_after_predecessor_start_us":5.0},
                {"edge_type":"static","source":"b","target":"c","delay_after_predecessor_start_us":6.0}
            ]
        }"#,
        );
        let sched = Scheduler::new(&g).expect("multi-start-anchored fan-in is admitted");
        assert_eq!(
            sched.start_anchored_successors("a").collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(
            sched.start_anchored_successors("b").collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(sched.incoming_static_edges("c").len(), 2);
    }

    #[test]
    fn extend_grows_adjacency_across_calls() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"}},
            "edges": [{"edge_type":"static","source":"START","target":"a"}]
        }"#,
        );
        let mut sched = Scheduler::new(&g).unwrap();
        assert_eq!(sched.entry_nodes().collect::<Vec<_>>(), vec!["a"]);

        let more_edges = vec![aiperf_test_edge("a", "b", None, None)];
        sched.extend(&more_edges).unwrap();
        assert_eq!(sched.successors_after("a").collect::<Vec<_>>(), vec!["b"]);
    }

    #[test]
    fn extend_admits_cross_window_mixed_fan_in_and_routes_the_new_edge() {
        // Streaming replay may learn a dispatch-anchored edge only in a later
        // window while an earlier window already contributed the completion
        // edge. The union is admitted; the executor's in-edge event barrier
        // covers the cross-window shape exactly like a same-window one.
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"},
                      "c": {"kind":"llm","output":"oc"}},
            "edges": [{"edge_type":"static","source":"a","target":"c"}]
        }"#,
        );
        let mut sched = Scheduler::new(&g).unwrap();
        assert_eq!(sched.successors_after("a").collect::<Vec<_>>(), vec!["c"]);

        sched
            .extend(&[aiperf_test_edge("b", "c", Some(5.0), None)])
            .unwrap();
        assert_eq!(
            sched.start_anchored_successors("b").collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(sched.successors_after("a").collect::<Vec<_>>(), vec!["c"]);
        assert_eq!(sched.incoming_static_edges("c").len(), 2);
    }

    #[test]
    fn extend_rejects_start_anchors_without_mutating() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa"},
                      "b": {"kind":"llm","output":"ob"}},
            "edges": [{"edge_type":"static","source":"a","target":"b"}]
        }"#,
        );
        let mut sched = Scheduler::new(&g).unwrap();
        let err = sched
            .extend(&[aiperf_test_edge(START_NODE_ID, "b", Some(1.0), None)])
            .unwrap_err();
        assert!(err.0.contains("START edge"), "{}", err.0);
        // Rejected extension must not have touched existing adjacency.
        assert_eq!(sched.successors_after("a").collect::<Vec<_>>(), vec!["b"]);
        assert_eq!(sched.start_anchored_successors(START_NODE_ID).count(), 0);
    }

    fn aiperf_test_edge(
        source: &str,
        target: &str,
        delay_after_predecessor_start_us: Option<f64>,
        delay_after_predecessor_first_token_us: Option<f64>,
    ) -> StaticEdge {
        StaticEdge {
            source: source.to_string(),
            target: target.to_string(),
            delay_after_predecessor_us: None,
            delay_after_predecessor_start_us,
            delay_after_predecessor_first_token_us,
            min_start_delay_us: None,
        }
    }

    #[test]
    fn collapse_zeros_leading_start_offset() {
        let g = graph(
            r#"{
            "nodes": {"a": {"kind":"llm","output":"oa","min_start_delay_us":9.0}},
            "edges": [
                {"edge_type":"static","source":"START","target":"a","min_start_delay_us":7.0}
            ]
        }"#,
        );
        let collapsed = collapse_leading_start_offsets(&g);
        assert_eq!(collapsed.edges[0].min_start_delay_us, Some(0.0));
        assert_eq!(
            collapsed
                .nodes
                .get("a")
                .unwrap()
                .as_llm()
                .unwrap()
                .min_start_delay_us,
            Some(0.0)
        );
    }
}
