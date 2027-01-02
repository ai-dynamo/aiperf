// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Static scheduler-and-channel readiness analysis shared by validation and inspection.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::graph::scheduler::Scheduler;
use aiperf_core::model::graph::model::{
    ChannelRequirement, Count, CountValidationError, ExecutableGraphNode, GraphRecord,
    START_NODE_ID,
};

/// Deterministic static readiness facts for one declared graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StaticReadinessAnalysis {
    /// Illustrative admission waves in normalized node order.
    pub(crate) waves: Vec<StaticReadinessWave>,
    /// Declared nodes that no static schedule and channel state can admit.
    pub(crate) blocked_node_ids: Vec<String>,
    /// Blocked nodes parked by the in-edge event barrier, each with the blocked
    /// in-edge sources whose events it waits for.
    pub(crate) barrier_waits: Vec<(String, Vec<String>)>,
}

/// One deterministic readiness admission wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StaticReadinessWave {
    /// Nodes admitted in this wave.
    pub(crate) node_ids: Vec<String>,
    /// Explanatory scheduler event that made the wave available.
    pub(crate) trigger: String,
}

// Test-only tally of candidate nodes examined by the wave loop, so a regression
// back to rescanning the whole node order on every wave is observable without
// timing. It counts *candidates considered*, taken before any eligibility
// filtering, because a full-rescan loop is quadratic in exactly the candidates it
// examines before filtering: it evaluates channel readiness only for the handful of nodes
// that survive its scheduled/admitted filters, so counting readiness
// evaluations cannot tell the two algorithms apart — on a chain, where exactly one node is
// admitted per wave, both evaluate readiness about N times.
//
// Thread-local so parallel tests do not pollute each other's count.
//
// Plain comments rather than `///`: rustdoc does not document a macro
// invocation, and the workspace denies `unused_doc_comments`.
#[cfg(test)]
thread_local! {
    static CANDIDATE_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tally one candidate node examined by the wave loop. No-op outside tests.
#[inline]
fn note_candidate_scan() {
    #[cfg(test)]
    CANDIDATE_SCANS.with(|scans| scans.set(scans.get() + 1));
}

// Test-only tally of `analyze_static_readiness` invocations, so a regression
// back to running the analysis twice for one inspection is observable without
// timing: `validate_detailed` and `inspect_plan` share one analysis for the
// diagnostics and the admission waves. Counting invocations is the honest
// guard because a second pass would produce no diagnostic — it would be pure
// duplicated work, invisible to any assertion on the output.
//
// Thread-local so parallel tests do not pollute each other's count.
//
// Plain comments rather than `///`: rustdoc does not document a macro
// invocation, and the workspace denies `unused_doc_comments`.
#[cfg(test)]
thread_local! {
    static READINESS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reset the test-only readiness-invocation tally.
#[cfg(test)]
pub(crate) fn reset_readiness_calls() {
    READINESS_CALLS.with(|calls| calls.set(0));
}

/// Read the test-only readiness-invocation tally.
#[cfg(test)]
pub(crate) fn readiness_calls() -> usize {
    READINESS_CALLS.with(std::cell::Cell::get)
}

/// Tally one readiness analysis invocation. No-op outside tests.
#[inline]
fn note_readiness_call() {
    #[cfg(test)]
    READINESS_CALLS.with(|calls| calls.set(calls.get() + 1));
}

// Test-only tally of the single requirement checks the shared readiness predicate
// makes (one per declared input requirement and one per in-edge it examines), so
// the cutoff fixpoint's scan work is observable without timing. Evaluations are
// not the right unit: one evaluation of a node with N requirements scans all N.
//
// Thread-local so parallel tests do not pollute each other's count.
//
// Plain comments rather than `///`: rustdoc does not document a macro
// invocation, and the workspace denies `unused_doc_comments`.
#[cfg(test)]
thread_local! {
    static REQUIREMENT_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tally one single-requirement check. No-op outside tests.
#[inline]
pub(crate) fn note_requirement_check() {
    #[cfg(test)]
    REQUIREMENT_CHECKS.with(|checks| checks.set(checks.get() + 1));
}

/// Read the test-only requirement-check tally.
#[cfg(test)]
pub(crate) fn requirement_checks() -> usize {
    REQUIREMENT_CHECKS.with(std::cell::Cell::get)
}

/// Analyze the scheduler's OR-triggered static edges together with AND channel gates.
pub(crate) fn analyze_static_readiness(
    graph: &GraphRecord,
    scheduler: &Scheduler,
) -> Result<StaticReadinessAnalysis, CountValidationError> {
    note_readiness_call();
    for node in graph.nodes.values() {
        for requirement in node.input_requirements() {
            requirement.count.validate()?;
        }
    }
    let node_order = normalized_node_order(graph);
    // `node_order` holds every declared node exactly once, so this rank map is
    // a bijection over the graph's node ids.
    let rank_of = node_order
        .iter()
        .enumerate()
        .map(|(rank, node_id)| (node_id.as_str(), rank))
        .collect::<BTreeMap<_, _>>();
    let writers = channel_writer_counts(graph);
    let mut scheduled = BTreeSet::new();
    let mut admitted = BTreeSet::new();
    // Ranks of scheduled-but-unadmitted nodes, in normalized node order. Only
    // these can be admitted, so each wave examines exactly this set instead of
    // rescanning the whole node order. A full rescan would examine all N
    // candidates on every wave and then evaluate channel readiness for the one
    // node that survives its scheduled/admitted filters, so an N-node chain
    // would pay N full candidate scans of N nodes: its readiness evaluations
    // are not quadratic, but its candidate scans are.
    let mut pending = BTreeSet::new();
    let mut completed_channels = BTreeMap::<String, usize>::new();
    let mut triggers = BTreeMap::<String, TriggerSources>::new();
    let mut waves = Vec::new();
    let mut prior_wave_node_ids = Vec::new();

    for node_id in scheduler.entry_nodes() {
        if graph.nodes.contains_key(node_id) {
            scheduled.insert(node_id.to_string());
            if let Some(rank) = rank_of.get(node_id) {
                pending.insert(*rank);
            }
            triggers.entry(node_id.to_string()).or_default().has_start = true;
        }
    }

    for _ in 0..graph.nodes.len() {
        let node_ids = pending
            .iter()
            .copied()
            // Counted before the readiness evaluation and before any eligibility
            // filtering: `pending` is already the eligible set, so this tallies
            // every candidate the wave considers.
            .inspect(|_rank| note_candidate_scan())
            .filter(|rank| {
                let node_id = node_order[*rank].as_str();
                graph.nodes.get(node_id).is_some_and(|node| {
                    let facts = AdmittedFacts {
                        admitted: &admitted,
                        completed_channels: &completed_channels,
                    };
                    unmet_requirements(node_id, node, &writers, scheduler, &facts).is_empty()
                })
            })
            .map(|rank| node_order[rank].clone())
            .collect::<Vec<_>>();
        if node_ids.is_empty() {
            break;
        }

        let trigger = wave_trigger(
            graph,
            &node_ids,
            &triggers,
            &prior_wave_node_ids,
            &completed_channels,
            &writers,
        );
        for node_id in &node_ids {
            admitted.insert(node_id.clone());
            if let Some(rank) = rank_of.get(node_id.as_str()) {
                pending.remove(rank);
            }
            if let Some(node) = graph.nodes.get(node_id) {
                *completed_channels
                    .entry(node.output().to_string())
                    .or_default() += 1;
            }
        }
        for node_id in &node_ids {
            for successor in scheduler.start_anchored_successors(node_id) {
                schedule_successor(
                    graph,
                    &mut scheduled,
                    &mut pending,
                    &rank_of,
                    &mut triggers,
                    successor,
                    Trigger::Dispatched(node_id),
                );
            }
            for successor in scheduler.first_token_anchored_successors(node_id) {
                schedule_successor(
                    graph,
                    &mut scheduled,
                    &mut pending,
                    &rank_of,
                    &mut triggers,
                    successor,
                    Trigger::FirstToken(node_id),
                );
            }
            for successor in scheduler.successors_after(node_id) {
                schedule_successor(
                    graph,
                    &mut scheduled,
                    &mut pending,
                    &rank_of,
                    &mut triggers,
                    successor,
                    Trigger::Completed(node_id),
                );
            }
        }
        prior_wave_node_ids = node_ids.clone();
        waves.push(StaticReadinessWave { node_ids, trigger });
    }

    let blocked_node_ids: Vec<String> = node_order
        .iter()
        .filter(|node_id| !admitted.contains(node_id.as_str()))
        .cloned()
        .collect();
    let barrier_waits = barrier_waits(
        graph,
        &node_order,
        &blocked_node_ids,
        scheduler,
        &AdmittedFacts {
            admitted: &admitted,
            completed_channels: &completed_channels,
        },
    );
    Ok(StaticReadinessAnalysis {
        waves,
        blocked_node_ids,
        barrier_waits,
    })
}

pub(crate) fn normalized_node_order(graph: &GraphRecord) -> Vec<String> {
    let mut successors: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for edge in &graph.edges {
        successors
            .entry(edge.source.as_str())
            .or_default()
            .push(edge.target.as_str());
    }
    let mut queue = VecDeque::new();
    if let Some(entries) = successors.get(START_NODE_ID) {
        queue.extend(entries.iter().copied());
    }
    let mut seen = BTreeSet::new();
    let mut nodes = Vec::new();
    while let Some(node) = queue.pop_front() {
        if !graph.nodes.contains_key(node) || !seen.insert(node) {
            continue;
        }
        nodes.push(node.to_string());
        if let Some(next) = successors.get(node) {
            queue.extend(next.iter().copied());
        }
    }
    for node in graph.nodes.keys() {
        if seen.insert(node.as_str()) {
            nodes.push(node.clone());
        }
    }
    nodes
}

fn channel_writer_counts(graph: &GraphRecord) -> BTreeMap<String, usize> {
    let mut writers = BTreeMap::new();
    for node in graph.nodes.values() {
        *writers.entry(node.output().to_string()).or_default() += 1;
    }
    writers
}

/// What has happened, or is assumed to happen, that a node's readiness reads.
///
/// ONE readiness predicate ([`unmet_requirements`]) is evaluated over different
/// facts: the static analysis reads the nodes it has admitted, the executor reads
/// the live trace context (its waits, its stall check and its cutoff criterion),
/// and the cutoff criterion also reads a hypothetical in which every node the
/// cutoff abandoned completes. Keeping the rule in one place is what stops the
/// three from drifting apart.
pub(crate) trait ReadinessFacts {
    /// Writes that have arrived on `channel`.
    fn channel_writes(&self, channel: &str) -> usize;
    /// `node_id` has dispatched (a completed node has dispatched).
    fn has_dispatched(&self, node_id: &str) -> bool;
    /// `node_id` has produced its first token (a completed node has).
    fn has_first_token(&self, node_id: &str) -> bool;
    /// `node_id` has completed.
    fn has_completed(&self, node_id: &str) -> bool;
}

/// One requirement a node still has to see before it can run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Unmet {
    /// A declared input channel whose count has not been reached.
    Channel(String),
    /// The dispatch of an in-edge source.
    Dispatch(String),
    /// The first token of an in-edge source.
    FirstToken(String),
    /// The completion of an in-edge source.
    Completion(String),
}

/// The in-edge events `node_id` must still see before it fires, by the executor's
/// own barrier rule (`TraceExecutor::await_in_edge_events`): every first-token-
/// and dispatch-anchored source, and, for a node with a dispatch-anchored
/// in-edge, every completion-anchored source (a node without one keeps the
/// established model where declared channel inputs are the AND barrier). START is
/// the trace origin and never has to be seen.
///
/// A target with a dispatch-anchored in-edge is scheduled by one in-edge event,
/// but the executor parks it until EVERY in-edge event has landed. Readiness must
/// model that AND dependency, or a graph whose explicit edges are acyclic can
/// still deadlock: `a` dispatch-triggers `c`, `b` completion-triggers `c`, and `b`
/// reads `c`'s output; or `a` and `b` both dispatch-trigger `c` and `b` reads
/// `c`'s output.
///
/// A TOOL node mirrors `run_tool_node`, which skips the barrier unless the tool
/// has a dispatch-anchored in-edge: without one a tool fires when scheduled and no
/// in-edge event is a requirement (a first-token edge into it included).
pub(crate) fn unmet_in_edge_events(
    node_id: &str,
    node: &ExecutableGraphNode,
    scheduler: &Scheduler,
    facts: &dyn ReadinessFacts,
) -> Vec<Unmet> {
    let edges = scheduler.incoming_static_edges(node_id);
    let has_dispatch_edge = edges
        .iter()
        .any(|edge| edge.delay_after_predecessor_start_us.is_some());
    if matches!(node, ExecutableGraphNode::Tool(_)) && !has_dispatch_edge {
        return Vec::new();
    }
    let mut unmet = Vec::new();
    for edge in edges {
        let source = edge.source.as_str();
        if source == START_NODE_ID {
            continue;
        }
        note_requirement_check();
        if edge.delay_after_predecessor_first_token_us.is_some() {
            if !facts.has_first_token(source) {
                unmet.push(Unmet::FirstToken(source.to_string()));
            }
        } else if edge.delay_after_predecessor_start_us.is_some() {
            if !facts.has_dispatched(source) {
                unmet.push(Unmet::Dispatch(source.to_string()));
            }
        } else if has_dispatch_edge && !facts.has_completed(source) {
            unmet.push(Unmet::Completion(source.to_string()));
        }
    }
    unmet
}

/// Whether one declared input requirement is met: its count is valid and that many
/// writes have arrived on the channel. This is the single per-requirement rule of
/// [`unmet_requirements`]; the cutoff fixpoint calls it to recheck one requirement
/// when a writer of its channel joins instead of rescanning the whole node.
pub(crate) fn channel_requirement_met(
    requirement: &ChannelRequirement,
    writers: &BTreeMap<String, usize>,
    facts: &dyn ReadinessFacts,
) -> bool {
    note_requirement_check();
    required_count(&requirement.count, &requirement.channel, writers)
        .is_some_and(|needed| facts.channel_writes(&requirement.channel) >= needed)
}

/// Everything `node_id` still has to see before it can run: its unmet declared
/// input channels (all ANDed; an invalid count is never met) followed by its
/// unmet in-edge events. Empty means the node is ready. A tool node has no input
/// requirements (the executor never awaits inputs for one).
pub(crate) fn unmet_requirements(
    node_id: &str,
    node: &ExecutableGraphNode,
    writers: &BTreeMap<String, usize>,
    scheduler: &Scheduler,
    facts: &dyn ReadinessFacts,
) -> Vec<Unmet> {
    let mut unmet = Vec::new();
    for requirement in node.input_requirements() {
        if !channel_requirement_met(requirement, writers, facts) {
            unmet.push(Unmet::Channel(requirement.channel.clone()));
        }
    }
    unmet.extend(unmet_in_edge_events(node_id, node, scheduler, facts));
    unmet
}

/// The static analysis's facts: a node it has admitted has dispatched, produced
/// its first token and completed.
struct AdmittedFacts<'a> {
    admitted: &'a BTreeSet<String>,
    completed_channels: &'a BTreeMap<String, usize>,
}

impl ReadinessFacts for AdmittedFacts<'_> {
    fn channel_writes(&self, channel: &str) -> usize {
        self.completed_channels.get(channel).copied().unwrap_or(0)
    }

    fn has_dispatched(&self, node_id: &str) -> bool {
        self.admitted.contains(node_id)
    }

    fn has_first_token(&self, node_id: &str) -> bool {
        self.admitted.contains(node_id)
    }

    fn has_completed(&self, node_id: &str) -> bool {
        self.admitted.contains(node_id)
    }
}

/// For each blocked node that the in-edge event barrier parks, the in-edge
/// sources that are themselves blocked (the events it can never see), in node
/// order. The barrier rule is the shared predicate (`unmet_in_edge_events`), so a
/// first-token-anchored source is named like a dispatch- or completion-anchored
/// one. Empty when no blocked node waits on a barrier.
fn barrier_waits(
    graph: &GraphRecord,
    node_order: &[String],
    blocked: &[String],
    scheduler: &Scheduler,
    facts: &dyn ReadinessFacts,
) -> Vec<(String, Vec<String>)> {
    let blocked_set = blocked.iter().map(String::as_str).collect::<BTreeSet<_>>();
    node_order
        .iter()
        .filter(|node_id| blocked_set.contains(node_id.as_str()))
        .filter_map(|node_id| {
            let node = graph.nodes.get(node_id.as_str())?;
            let mut sources: Vec<String> = Vec::new();
            for unmet in unmet_in_edge_events(node_id, node, scheduler, facts) {
                let (Unmet::Dispatch(source)
                | Unmet::FirstToken(source)
                | Unmet::Completion(source)) = unmet
                else {
                    continue;
                };
                if source != node_id.as_str()
                    && blocked_set.contains(source.as_str())
                    && !sources.contains(&source)
                {
                    sources.push(source);
                }
            }
            (!sources.is_empty()).then(|| (node_id.clone(), sources))
        })
        .collect()
}

fn required_count(
    count: &Count,
    channel: &str,
    writers: &BTreeMap<String, usize>,
) -> Option<usize> {
    match count.validate() {
        Ok(Some(count)) => Some(count),
        Ok(None) => Some(writers.get(channel).copied().unwrap_or(0)),
        Err(_) => None,
    }
}

fn schedule_successor(
    graph: &GraphRecord,
    scheduled: &mut BTreeSet<String>,
    pending: &mut BTreeSet<usize>,
    rank_of: &BTreeMap<&str, usize>,
    triggers: &mut BTreeMap<String, TriggerSources>,
    successor: &str,
    trigger: Trigger<'_>,
) {
    if !graph.nodes.contains_key(successor) {
        return;
    }
    // A successor already in `scheduled` is either already pending or already
    // admitted; re-adding an admitted node's rank would admit it a second time.
    if scheduled.insert(successor.to_string())
        && let Some(rank) = rank_of.get(successor)
    {
        pending.insert(*rank);
    }
    let sources = triggers.entry(successor.to_string()).or_default();
    match trigger {
        Trigger::Dispatched(source) => {
            append_source(&mut sources.dispatched, source);
        }
        Trigger::FirstToken(source) => {
            append_source(&mut sources.first_token, source);
        }
        Trigger::Completed(source) => {
            append_source(&mut sources.completed, source);
        }
    }
}

fn append_source(sources: &mut Vec<String>, source: &str) {
    if !sources.iter().any(|candidate| candidate == source) {
        sources.push(source.to_string());
    }
}

#[derive(Default)]
struct TriggerSources {
    has_start: bool,
    dispatched: Vec<String>,
    first_token: Vec<String>,
    completed: Vec<String>,
}

enum Trigger<'a> {
    Dispatched(&'a str),
    FirstToken(&'a str),
    Completed(&'a str),
}

fn wave_trigger(
    graph: &GraphRecord,
    node_ids: &[String],
    triggers: &BTreeMap<String, TriggerSources>,
    prior_wave_node_ids: &[String],
    completed_channels: &BTreeMap<String, usize>,
    writers: &BTreeMap<String, usize>,
) -> String {
    let mut completed = Vec::new();
    let mut first_token = Vec::new();
    let mut dispatched = Vec::new();
    let mut has_start = false;
    for node_id in node_ids {
        let Some(sources) = triggers.get(node_id) else {
            continue;
        };
        has_start |= sources.has_start;
        for source in &sources.completed {
            append_source(&mut completed, source);
        }
        for source in &sources.first_token {
            append_source(&mut first_token, source);
        }
        for source in &sources.dispatched {
            append_source(&mut dispatched, source);
        }
    }
    if has_channel_gate_unlocked_by_prior_wave(
        graph,
        node_ids,
        prior_wave_node_ids,
        completed_channels,
        writers,
    ) {
        return format!("completed: {}", prior_wave_node_ids.join(","));
    }
    if !completed.is_empty() {
        return format!("completed: {}", completed.join(","));
    }
    if !first_token.is_empty() {
        return format!("first-token: {}", first_token.join(","));
    }
    if !dispatched.is_empty() {
        return format!("dispatched: {}", dispatched.join(","));
    }
    if has_start {
        return "START".to_string();
    }
    "completed: none".to_string()
}

fn has_channel_gate_unlocked_by_prior_wave(
    graph: &GraphRecord,
    node_ids: &[String],
    prior_wave_node_ids: &[String],
    completed_channels: &BTreeMap<String, usize>,
    writers: &BTreeMap<String, usize>,
) -> bool {
    node_ids.iter().any(|node_id| {
        let Some(node) = graph.nodes.get(node_id) else {
            return false;
        };
        node.input_requirements().iter().any(|requirement| {
            let Some(needed) = required_count(&requirement.count, &requirement.channel, writers)
            else {
                return false;
            };
            let completed = completed_channels
                .get(&requirement.channel)
                .copied()
                .unwrap_or(0);
            let contributed_by_prior_wave = prior_wave_node_ids
                .iter()
                .filter(|source| {
                    graph
                        .nodes
                        .get(source.as_str())
                        .is_some_and(|source_node| source_node.output() == requirement.channel)
                })
                .count();
            completed >= needed && completed.saturating_sub(contributed_by_prior_wave) < needed
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(source: &str) -> GraphRecord {
        serde_json::from_str(source).expect("valid graph")
    }

    #[test]
    fn static_channel_readiness_reports_scheduled_but_channel_blocked_nodes() {
        let graph = graph(
            r#"{
                "state":{"produced":{},"done":{}},
                "nodes":{
                    "reader":{"output":"done","inputs":[{"channel":"produced","count":1}]},
                    "producer":{"output":"produced"}
                },
                "edges":[
                    {"source":"START","target":"reader"},
                    {"source":"reader","target":"producer"}
                ]
            }"#,
        );
        let scheduler = Scheduler::new(&graph).expect("constructible scheduler");

        assert_eq!(
            analyze_static_readiness(&graph, &scheduler)
                .expect("valid channel counts")
                .blocked_node_ids,
            vec!["reader", "producer"]
        );
    }

    #[test]
    fn static_channel_readiness_keeps_dispatch_successors_scheduled_until_channels_complete() {
        let graph = graph(
            r#"{
                "state":{"produced":{},"done":{}},
                "nodes":{
                    "producer":{"output":"produced"},
                    "reader":{"output":"done","inputs":[{"channel":"produced","count":1}]}
                },
                "edges":[
                    {"source":"START","target":"producer"},
                    {"source":"producer","target":"reader","delay_after_predecessor_start_us":0.0}
                ]
            }"#,
        );
        let scheduler = Scheduler::new(&graph).expect("constructible scheduler");

        assert_eq!(
            analyze_static_readiness(&graph, &scheduler)
                .expect("valid channel counts")
                .waves,
            vec![
                StaticReadinessWave {
                    node_ids: vec!["producer".to_string()],
                    trigger: "START".to_string(),
                },
                StaticReadinessWave {
                    node_ids: vec!["reader".to_string()],
                    trigger: "completed: producer".to_string(),
                },
            ]
        );
    }

    #[test]
    fn first_token_successor_is_not_reported_as_static_readiness_blocked() {
        let graph = graph(
            r#"{
                "state":{"parent_output":{},"child_output":{}},
                "nodes":{
                    "parent":{"output":"parent_output"},
                    "child":{"output":"child_output"}
                },
                "edges":[
                    {"source":"START","target":"parent"},
                    {"source":"parent","target":"child","delay_after_predecessor_first_token_us":0.0}
                ]
            }"#,
        );
        let scheduler = Scheduler::new(&graph).expect("constructible scheduler");

        let analysis = analyze_static_readiness(&graph, &scheduler).expect("valid channel counts");
        assert!(analysis.blocked_node_ids.is_empty());
        assert_eq!(analysis.waves[1].trigger, "first-token: parent");
    }

    #[test]
    fn combined_dispatch_and_first_token_edges_remain_static_readiness_reachable() {
        let graph = graph(
            r#"{
                "state":{"parent_output":{},"child_output":{}},
                "nodes":{
                    "parent":{"output":"parent_output"},
                    "child":{"output":"child_output"}
                },
                "edges":[
                    {"source":"START","target":"parent"},
                    {"source":"parent","target":"child","delay_after_predecessor_start_us":0.0,"delay_after_predecessor_first_token_us":0.0}
                ]
            }"#,
        );
        let scheduler = Scheduler::new(&graph).expect("constructible scheduler");

        assert!(
            analyze_static_readiness(&graph, &scheduler)
                .expect("valid channel counts")
                .blocked_node_ids
                .is_empty()
        );
    }

    /// A chain admits one node per wave, so it is the shape that exposes a full
    /// node-order rescan per wave: such a loop examines every node on every
    /// wave, paying N candidate scans for each of N waves, while evaluating
    /// channel readiness only for the single node that survives its
    /// scheduled/admitted filters.
    ///
    /// This test therefore counts *candidate scans*, not readiness probes. A
    /// probe count would be about N under both algorithms and could not fail
    /// against the code it exists to reject.
    ///
    /// The bound covers candidate scans only. It does not make the whole
    /// analysis linear: the ordered sets and maps add logarithmic factors, and
    /// a graph whose pending set stays large across many waves still revisits
    /// those nodes wave after wave.
    #[test]
    fn deep_chain_candidate_scans_are_linear_in_node_count() {
        const DEPTH: usize = 2_000;
        let mut nodes = serde_json::Map::new();
        let mut edges = Vec::new();
        for index in 0..DEPTH {
            nodes.insert(
                format!("n{index}"),
                serde_json::json!({ "output": format!("c{index}") }),
            );
            let source = if index == 0 {
                "START".to_string()
            } else {
                format!("n{}", index - 1)
            };
            edges.push(serde_json::json!({ "source": source, "target": format!("n{index}") }));
        }
        edges.push(serde_json::json!({ "source": format!("n{}", DEPTH - 1), "target": "END" }));
        let graph = graph(
            &serde_json::json!({
                "state": (0..DEPTH)
                    .map(|index| (format!("c{index}"), serde_json::json!({})))
                    .collect::<serde_json::Map<_, _>>(),
                "nodes": nodes,
                "edges": edges,
            })
            .to_string(),
        );
        let scheduler = Scheduler::new(&graph).expect("constructible scheduler");

        CANDIDATE_SCANS.with(|scans| scans.set(0));
        let analysis = analyze_static_readiness(&graph, &scheduler).expect("valid channel counts");
        let scans = CANDIDATE_SCANS.with(std::cell::Cell::get);

        assert_eq!(analysis.waves.len(), DEPTH);
        assert!(analysis.blocked_node_ids.is_empty());
        assert!(
            scans <= 2 * DEPTH,
            "{scans} candidate scans for {DEPTH} chained nodes; a per-wave rescan \
             of the whole node order would be quadratic"
        );
    }
}
