// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eager per-trace branch resolution and taken-subgraph pruning.
//!
//! Every conditional edge is resolved to one branch key from pre-execution data
//! only — a pinned `selected_branches` entry, a per-trace distribution, or the
//! edge's static `branch_weights` (sampled by a deterministic RNG seeded on
//! `(workload_seed, trace.id, source)`). A conditional edge that offers none of
//! these is a branch-on-live-output request and is rejected, not accepted. The
//! taken targets and every static edge form the active edge set; a BFS from
//! `START` yields the fired node set, and everything unreached is pruned. The
//! result is a flat topology of surviving nodes and static edges, ready for the
//! replay fold in [`super::fold`].

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use aiperf_core::model::graph::model::{END_NODE_ID, START_NODE_ID};
use aiperf_core::rng::compat::numpy_pcg64::NumpyPcg64;
use aiperf_core::rng::derive_seed_parts;

use super::model::{
    AuthoredConditionalEdge, AuthoredEdge, AuthoredGraph, AuthoredNode, AuthoredTrace,
    ConditionalError,
};

/// A resolved, pruned topology: surviving nodes plus flattened static edges.
///
/// Nodes and edge endpoints borrow from the authored graph. Resolution runs
/// once per trace over the same authored nodes, so deep-copying every surviving
/// node here would duplicate payloads the fold only reads.
#[derive(Debug, Clone, PartialEq)]
pub struct TakenGraph<'a> {
    /// Surviving nodes by id (START/END are not nodes).
    pub nodes: BTreeMap<&'a str, &'a AuthoredNode>,
    /// Active edges whose source and target both survive (START/END allowed).
    pub edges: Vec<TakenEdge<'a>>,
}

/// One active edge after conditional resolution; a conditional edge contributes
/// its taken branch as a static edge carrying the conditional edge's delays.
#[derive(Debug, Clone, PartialEq)]
pub struct TakenEdge<'a> {
    pub source: &'a str,
    pub target: &'a str,
    pub delay_after_predecessor_us: Option<f64>,
    pub min_start_delay_us: Option<f64>,
    pub delay_after_predecessor_start_us: Option<f64>,
    pub delay_after_predecessor_first_token_us: Option<f64>,
}

/// Resolve one conditional edge's branch key from pre-execution data.
///
/// Precedence: pinned `selected_branches[source]`, then the per-trace
/// distribution `branch_distributions[source]`, then the edge's static
/// `branch_weights`. A key that resolves to nothing (no pin, no weights) is a
/// live-output branch and is rejected.
///
/// The key is borrowed from whichever authored map supplied it: resolution runs
/// once per conditional edge per trace, and the key is only read.
pub fn resolve_branch_key<'a>(
    edge: &'a AuthoredConditionalEdge,
    trace: &'a AuthoredTrace,
    workload_seed: u64,
) -> Result<Cow<'a, str>, ConditionalError> {
    let key = if let Some(pinned) = trace.selected_branches.get(&edge.source) {
        Cow::Borrowed(pinned.as_str())
    } else if let Some(distribution) = trace
        .branch_distributions
        .as_ref()
        .and_then(|distributions| distributions.get(&edge.source))
    {
        Cow::Borrowed(sample_weighted(
            distribution,
            workload_seed,
            &trace.id,
            &edge.source,
        )?)
    } else if let Some(weights) = &edge.branch_weights {
        Cow::Borrowed(sample_weighted(
            weights,
            workload_seed,
            &trace.id,
            &edge.source,
        )?)
    } else {
        return Err(ConditionalError::message(format!(
            "conditional edge from {:?} has no selected_branches pin, per-trace \
distribution, or branch_weights; branching on a live output is not supported",
            edge.source
        )));
    };
    if !edge.branches.contains_key(&*key) {
        return Err(ConditionalError::message(format!(
            "branch key {key:?} for conditional edge from {:?} is not one of {:?}",
            edge.source,
            edge.branches.keys().collect::<Vec<_>>()
        )));
    }
    Ok(key)
}

/// Deterministically pick a key by weight, seeded on `(seed, trace_id, source)`.
///
/// `BTreeMap` iteration is key-sorted, so the cumulative walk is order-stable and
/// the choice is reproducible for identical inputs.
fn sample_weighted<'a>(
    weights: &'a BTreeMap<String, f64>,
    workload_seed: u64,
    trace_id: &str,
    source: &str,
) -> Result<&'a str, ConditionalError> {
    // An empty map declares nothing to sample. Refusing it is unavoidable when
    // a trace actually reaches the edge, but the refusal must describe what the
    // author wrote instead of calling an empty set "all non-positive".
    if weights.is_empty() {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} declare no weights"
        )));
    }
    // A non-finite weight is an authored mistake, not a branch that simply
    // weighs nothing: `NaN > 0.0` is false, so filtering it out would leave the
    // branch silently unreachable, and `+inf` would make the total unusable.
    // Refuse both by name instead of reporting the all-non-positive refusal,
    // which is false for either.
    if weights.values().any(|weight| !weight.is_finite()) {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} must all be finite"
        )));
    }
    // A negative weight is not a probability and has no place in the cumulative
    // walk: the walk skips it, so the branch it names becomes unreachable and
    // the trace silently differs from the authored graph while the run exits
    // zero. `0.0` is the explicit way to disable a branch.
    if weights.values().any(|weight| *weight < 0.0) {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} must be non-negative"
        )));
    }
    let total: f64 = weights
        .values()
        .copied()
        .filter(|weight| *weight > 0.0)
        .sum();
    // Every weight is finite here, so a non-finite total is a positive-sum
    // overflow rather than an authored value.
    if !total.is_finite() {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} sum to a value that is not finite"
        )));
    }
    if total <= 0.0 {
        return Err(ConditionalError::message(format!(
            "branch weights for source {source:?} are all non-positive"
        )));
    }
    let seed = derive_seed_parts(&[
        &workload_seed.to_le_bytes(),
        trace_id.as_bytes(),
        source.as_bytes(),
    ]);
    let mut rng = NumpyPcg64::from_u64_seed(seed);
    let point = rng.next_double() * total;
    let mut cumulative = 0.0;
    for (key, weight) in weights {
        if *weight <= 0.0 {
            continue;
        }
        cumulative += *weight;
        if point < cumulative {
            return Ok(key.as_str());
        }
    }
    // Floating-point tail: the point rounded to `total`; award the last positive
    // key deterministically rather than failing.
    weights
        .iter()
        .rfind(|(_, weight)| **weight > 0.0)
        .map(|(key, _)| key.as_str())
        .ok_or_else(|| {
            ConditionalError::message(format!(
                "branch weights for source {source:?} have no positive weight"
            ))
        })
}

/// Resolve every conditional edge for `trace`, then prune to the taken subgraph.
pub fn resolve_and_prune<'a>(
    graph: &'a AuthoredGraph,
    trace: &AuthoredTrace,
    workload_seed: u64,
) -> Result<TakenGraph<'a>, ConditionalError> {
    // Flatten every edge to its active transitions: static edges pass through;
    // conditional edges resolve to the taken branch's targets.
    let mut active: Vec<TakenEdge<'a>> = Vec::with_capacity(graph.edges.len());
    for edge in &graph.edges {
        match edge {
            AuthoredEdge::Static(static_edge) => active.push(TakenEdge {
                source: static_edge.source.as_str(),
                target: static_edge.target.as_str(),
                delay_after_predecessor_us: static_edge.delay_after_predecessor_us,
                min_start_delay_us: static_edge.min_start_delay_us,
                delay_after_predecessor_start_us: static_edge.delay_after_predecessor_start_us,
                delay_after_predecessor_first_token_us: static_edge
                    .delay_after_predecessor_first_token_us,
            }),
            AuthoredEdge::Conditional(conditional) => {
                let key = resolve_branch_key(conditional, trace, workload_seed)?;
                for target in conditional.branches[&*key].target_slice() {
                    active.push(TakenEdge {
                        source: conditional.source.as_str(),
                        target: target.as_str(),
                        delay_after_predecessor_us: conditional.delay_after_predecessor_us,
                        min_start_delay_us: conditional.min_start_delay_us,
                        delay_after_predecessor_start_us: conditional
                            .delay_after_predecessor_start_us,
                        delay_after_predecessor_first_token_us: conditional
                            .delay_after_predecessor_first_token_us,
                    });
                }
            }
        }
    }

    // BFS from START over the active edges; collect reachable real nodes. The
    // adjacency map is only ever probed by source, never iterated, so its
    // ordering does not reach the result.
    let mut adjacency: HashMap<&str, Vec<&str>> = HashMap::new();
    for edge in &active {
        adjacency.entry(edge.source).or_default().push(edge.target);
    }
    // `fired` holds only BFS targets, so a declared node whose id happens to be
    // `START` is emitted only when an active edge actually reaches it; `visited`
    // additionally seeds `START` to keep the walk from re-queueing it.
    let mut fired: BTreeSet<&str> = BTreeSet::new();
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    queue.push_back(START_NODE_ID);
    visited.insert(START_NODE_ID);
    while let Some(node) = queue.pop_front() {
        for &target in adjacency.get(node).into_iter().flatten() {
            if target == END_NODE_ID {
                continue;
            }
            let Some((node_id, _)) = graph.nodes.get_key_value(target) else {
                return Err(ConditionalError::message(format!(
                    "edge targets undeclared node {target:?}"
                )));
            };
            // The fired set holds the declared node ids, so it borrows the
            // authored graph rather than the flattened edge list: no id is
            // copied per visited edge, and the edge list stays movable.
            fired.insert(node_id.as_str());
            if visited.insert(node_id.as_str()) {
                queue.push_back(node_id.as_str());
            }
        }
    }

    // Keep nodes in the fired set and edges whose endpoints both survive.
    let nodes = graph
        .nodes
        .iter()
        .filter(|(id, _)| fired.contains(id.as_str()))
        .map(|(id, node)| (id.as_str(), node))
        .collect();
    let survives = |id: &str| id == START_NODE_ID || id == END_NODE_ID || fired.contains(id);
    let edges = active
        .into_iter()
        .filter(|edge| survives(edge.source) && survives(edge.target))
        .collect();
    Ok(TakenGraph { nodes, edges })
}

#[cfg(test)]
mod tests {
    use super::super::model::parse_authored_graph;
    use super::*;

    // Diamond: START->route (branch shopping/non_shopping) and START->safety
    // (branch safe/unsafe). The shopping path chains route->plan->summarize.
    const DOC: &str = r#"
graph:
  state:
    intent: {type: text}
  nodes:
    route:     {node_type: llm, prompt: ["@intent"], output: intent}
    plan:      {node_type: llm, prompt: ["@intent"], output: plan}
    summarize: {node_type: llm, prompt: ["@plan"], output: summary}
    safety:    {node_type: llm, prompt: ["@intent"], output: safety}
    redirect:  {node_type: llm, prompt: ["@intent"], output: redirect}
  edges:
    - {source: START, target: route}
    - {source: START, target: safety}
    - {source: route, branches: {shopping: plan, non_shopping: END}}
    - {source: plan, target: summarize}
    - {source: safety, branches: {safe: END, unsafe: redirect}}
traces:
  - {id: t-shop, selected_branches: {route: shopping, safety: safe}}
  - {id: t-noshop, selected_branches: {route: non_shopping, safety: safe}}
  - {id: t-unsafe, selected_branches: {route: shopping, safety: unsafe}}
  - {id: t-weighted, branch_distributions: {route: {shopping: 1.0}, safety: {safe: 1.0}}}
"#;

    fn fired_ids(taken: &TakenGraph<'_>) -> BTreeSet<String> {
        taken.nodes.keys().map(|id| (*id).to_string()).collect()
    }

    #[test]
    fn pinned_branch_selects_subgraph() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0).unwrap();
        assert_eq!(
            fired_ids(&taken),
            ["route", "plan", "summarize", "safety"]
                .into_iter()
                .map(String::from)
                .collect()
        );
    }

    #[test]
    fn other_branch_prunes_complement() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let taken = resolve_and_prune(&doc.graph, &doc.traces[1], 0).unwrap();
        assert_eq!(
            fired_ids(&taken),
            ["route", "safety"].into_iter().map(String::from).collect()
        );
        // No edge should dangle into a pruned node.
        assert!(taken.edges.iter().all(|e| {
            (e.source == "START" || taken.nodes.contains_key(&e.source))
                && (e.target == "END" || taken.nodes.contains_key(&e.target))
        }));
    }

    #[test]
    fn diamond_retains_two_terminals() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let taken = resolve_and_prune(&doc.graph, &doc.traces[2], 0).unwrap();
        assert_eq!(
            fired_ids(&taken),
            ["route", "plan", "summarize", "safety", "redirect"]
                .into_iter()
                .map(String::from)
                .collect()
        );
    }

    #[test]
    fn non_finite_branch_weights_are_refused_by_name() {
        // `NaN > 0.0` is false, so a NaN weight filtered out of the total would
        // leave the branch it named silently unreachable, and `+inf` would make
        // the total unusable and read as "all non-positive", which is false for
        // both. Each refusal names what is actually wrong.
        for (weights, expected) in [
            (
                BTreeMap::from([("go".to_string(), f64::NAN), ("stop".to_string(), 1.0)]),
                "must all be finite",
            ),
            (
                BTreeMap::from([("go".to_string(), f64::INFINITY), ("stop".to_string(), 1.0)]),
                "must all be finite",
            ),
            (
                BTreeMap::from([
                    ("go".to_string(), f64::NEG_INFINITY),
                    ("stop".to_string(), 1.0),
                ]),
                "must all be finite",
            ),
            (
                BTreeMap::from([("go".to_string(), f64::NAN), ("stop".to_string(), f64::NAN)]),
                "must all be finite",
            ),
        ] {
            let error = sample_weighted(&weights, 0, "t", "START")
                .expect_err("a non-finite weight set is refused");
            assert!(error.to_string().contains(expected), "{weights:?}: {error}");
        }

        // Finite positive weights still sample, so the refusal is narrow.
        let finite = BTreeMap::from([("go".to_string(), 0.5), ("stop".to_string(), 0.5)]);
        let sampled =
            sample_weighted(&finite, 0, "t", "START").expect("finite positive weights sample");
        assert!(sampled == "go" || sampled == "stop", "{sampled}");
    }

    #[test]
    fn negative_branch_weights_are_refused_by_name() {
        // A negative weight next to a positive one must not pass: it would be
        // dropped from the total and skipped in the walk, so the branch it named
        // could never be sampled and the trace would silently differ from the
        // authored graph while the run exited zero. `0.0` is the explicit way
        // to disable a branch, so a negative has no legitimate meaning.
        for weights in [
            BTreeMap::from([("go".to_string(), -1.0), ("stop".to_string(), 1.0)]),
            BTreeMap::from([("go".to_string(), -1.0), ("stop".to_string(), -1.0)]),
            BTreeMap::from([("go".to_string(), -0.5), ("stop".to_string(), 0.0)]),
        ] {
            let error = sample_weighted(&weights, 0, "t", "START")
                .expect_err("a negative weight is refused by name");
            assert!(
                error.to_string().contains("must be non-negative"),
                "{weights:?}: {error}"
            );
        }
    }

    #[test]
    fn weight_sum_overflow_is_refused_by_name() {
        // Every weight is finite, so a non-finite total is a positive-sum
        // overflow rather than an authored value. Without this check the total
        // is `inf`, `point` is `inf`, and no cumulative comparison is ever true,
        // so the tail fallback would silently award the last key.
        let weights = BTreeMap::from([("a".to_string(), f64::MAX), ("b".to_string(), f64::MAX)]);
        let error =
            sample_weighted(&weights, 0, "t", "START").expect_err("overflowing sum is refused");
        assert!(
            error
                .to_string()
                .contains("sum to a value that is not finite"),
            "{error}"
        );
    }

    #[test]
    fn empty_branch_weight_map_is_refused_by_name() {
        // An empty map declares no weights. It cannot be sampled (there is no
        // branch to pick), so it is refused — but the message must describe the
        // empty set rather than calling it "all non-positive".
        let error = sample_weighted(&BTreeMap::new(), 0, "t", "START")
            .expect_err("an empty weight map declares nothing to sample");
        assert!(error.to_string().contains("declare no weights"), "{error}");
    }

    #[test]
    fn all_zero_branch_weights_are_refused_by_name() {
        // `0.0` disables a branch, so a map of only disabled branches leaves
        // nothing to sample.
        let weights = BTreeMap::from([("go".to_string(), 0.0), ("stop".to_string(), 0.0)]);
        let error =
            sample_weighted(&weights, 0, "t", "START").expect_err("all-zero weights are refused");
        assert!(
            error.to_string().contains("are all non-positive"),
            "{error}"
        );
    }

    #[test]
    fn weighted_branch_is_deterministic() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let taken_a = resolve_and_prune(&doc.graph, &doc.traces[3], 7).unwrap();
        let taken_b = resolve_and_prune(&doc.graph, &doc.traces[3], 7).unwrap();
        assert_eq!(taken_a, taken_b);
        // weight 1.0 on `shopping`/`safe` always fires the shopping path.
        assert!(taken_a.nodes.contains_key("plan"));
    }

    #[test]
    fn empty_static_weight_map_honors_pin_without_sampling() {
        let doc = parse_authored_graph(
            br#"graph:
  nodes: {n: {prompt: [x], output: out}}
  edges:
    - {source: START, branches: {go: n, stop: END}, branch_weights: {}}
traces: [{id: t, selected_branches: {START: go}}]
"#,
        )
        .expect("an empty weight map behind a pin converts");
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0)
            .expect("the pin resolves before the empty weight map can be sampled");
        assert_eq!(
            fired_ids(&taken),
            ["n"].into_iter().map(String::from).collect()
        );
    }

    #[test]
    fn selected_conditional_edge_preserves_all_finite_timing_anchors() {
        let doc = parse_authored_graph(br#"graph:
  nodes: {n: {prompt: [x], output: out}}
  edges:
    - {source: START, branches: {taken: n}, delay_after_predecessor_us: -1.0, min_start_delay_us: 0.0, delay_after_predecessor_start_us: 2.0, delay_after_predecessor_first_token_us: 3.0}
traces: [{id: t, selected_branches: {START: taken}}]
"#).expect("timed conditional graph");
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0).expect("selected branch");
        let edge = taken
            .edges
            .iter()
            .find(|edge| edge.target == "n")
            .expect("taken edge");
        assert_eq!(edge.delay_after_predecessor_us, Some(-1.0));
        assert_eq!(edge.min_start_delay_us, Some(0.0));
        assert_eq!(edge.delay_after_predecessor_start_us, Some(2.0));
        assert_eq!(edge.delay_after_predecessor_first_token_us, Some(3.0));
    }

    #[test]
    fn unknown_branch_key_errors() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let mut trace = doc.traces[0].clone();
        trace
            .selected_branches
            .insert("route".to_string(), "bogus".to_string());
        let err = resolve_and_prune(&doc.graph, &trace, 0).unwrap_err();
        assert!(err.to_string().contains("bogus"));
    }

    #[test]
    fn unresolvable_branch_errors() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        // A trace that pins nothing and offers no weights cannot resolve `route`.
        let trace = AuthoredTrace {
            id: "t-live".to_string(),
            initial_state: BTreeMap::new(),
            selected_branches: BTreeMap::new(),
            branch_distributions: None,
            replay_outputs: BTreeMap::new(),
            arrival_time: None,
            tags: Vec::new(),
        };
        let err = resolve_and_prune(&doc.graph, &trace, 0).unwrap_err();
        assert!(err.to_string().contains("live output"));
    }

    #[test]
    fn declared_start_node_is_pruned_when_no_active_edge_targets_it() {
        // A declared node whose id is `START` is not the synthetic start node.
        // Only BFS targets survive, so this node must be dropped: the edge
        // sources named `START` describe the synthetic start, not this node.
        let doc = parse_authored_graph(
            br#"graph:
  nodes:
    START: {prompt: [x], output: out}
    n: {prompt: [x], output: out}
  edges:
    - {source: START, target: n}
    - {source: n, target: END}
traces: [{id: t}]
"#,
        )
        .expect("graph declaring a node named START");
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0).expect("resolved");
        assert_eq!(
            fired_ids(&taken),
            ["n"].into_iter().map(String::from).collect()
        );
    }

    #[test]
    fn declared_start_node_survives_when_an_active_edge_targets_it() {
        // The same id survives only because `n` actually targets it, which is
        // the half of the rule the prune above must not over-apply.
        let doc = parse_authored_graph(
            br#"graph:
  nodes:
    START: {prompt: [x], output: out}
    n: {prompt: [x], output: out}
  edges:
    - {source: START, target: n}
    - {source: n, target: START}
traces: [{id: t}]
"#,
        )
        .expect("graph declaring a node named START");
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0).expect("resolved");
        assert_eq!(
            fired_ids(&taken),
            ["START", "n"].into_iter().map(String::from).collect()
        );
    }
}
