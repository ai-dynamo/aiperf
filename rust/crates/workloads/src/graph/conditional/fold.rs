// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored-prompt compilation and replay-fold emission into the flat graph.
//!
//! Two steps run here. [`compile_prompts`] translates every authored LLM node's
//! prompt grammar into `PromptItem`s over one shared [`LayeredSegmentBuilder`]:
//! a `@channel` reference becomes a `Splice`, and a `{role, content}` message is
//! interned as a dense message segment. [`fold_replay_and_emit`] then lowers one
//! resolved, pruned trace: each surviving replay node's recorded `outputs` are
//! pre-seeded into `initial_state`, the node is dropped, and its recorded latency
//! moves onto the successor edge — leaving a flat `LlmNode`/`StaticEdge`
//! `GraphRecord` that the runtime executes unchanged.

use aiperf_core::model::graph::channel_keys::ChannelKeyBuilder;
use aiperf_core::segment_store::program::{ProgramArena, ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::segment::SegmentStore;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use serde_json::Value;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::model::{
    ChannelSpec, ExecutableGraphNode, GraphRecord, LlmNode, START_NODE_ID, StaticEdge,
};
use aiperf_core::model::graph::segment::intern_message;
use aiperf_core::model::graph::timing::{checked_add_microseconds, milliseconds_to_microseconds};
use aiperf_core::model::graph::validate::{
    GraphValidationIssue, ValidationError, validate_programs, validate_structure_with_issues,
    validate_timing,
};
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;

use super::model::{
    AuthoredChannelSpec, AuthoredGraph, AuthoredLlmNode, AuthoredNode, AuthoredTrace,
    ConditionalError, MessagePart, PromptGrammarItem,
};
use super::resolve::{TakenEdge, TakenGraph};

/// Compiled prompt programs keyed by authored node id.
#[derive(Debug, Clone)]
pub struct CompiledPrompts {
    pub per_node: BTreeMap<String, ProgramId>,
    pub programs: Arc<ProgramArena>,
    pub channels: Arc<Vec<String>>,
}

/// Compile every authored LLM node's prompt grammar into `PromptItem`s.
///
/// One shared builder interns all message segments so identical prompts across
/// nodes and traces deduplicate under the store's content identity.
pub fn compile_prompts(
    graph: &AuthoredGraph,
    store: &mut LayeredSegmentBuilder,
    tokenizer: &dyn TextTokenizer,
) -> Result<CompiledPrompts, ConditionalError> {
    let mut per_node = BTreeMap::new();
    let mut programs = ProgramBuilder::new();
    let mut channels = ChannelKeyBuilder::default();
    for (id, node) in graph.nodes.iter() {
        if let AuthoredNode::Llm(llm) = node {
            let items = compile_prompt_items(id, llm, store, tokenizer, &mut channels)?;
            let mut program = ProgramId::EMPTY;
            for (item, tokens) in items {
                program = programs
                    .node(Some(program), &[item], tokens, 0, store)
                    .map_err(|error| ConditionalError::message(error.to_string()))?;
            }
            per_node.insert(id.clone(), program);
        }
    }
    Ok(CompiledPrompts {
        per_node,
        programs: programs.finish(),
        channels: Arc::new(channels.finish()),
    })
}

/// Build the emitted channel-spec map from the authored `state` block.
///
/// The specs come from the authored graph, so every trace lowered from it emits
/// the same map: build it once and share it across the traces.
pub fn compile_state_map(
    state: &BTreeMap<String, AuthoredChannelSpec>,
) -> Arc<BTreeMap<String, ChannelSpec>> {
    Arc::new(
        state
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    ChannelSpec {
                        channel_type: spec.channel_type,
                        reducer: spec.reducer,
                        unused_output: false,
                    },
                )
            })
            .collect(),
    )
}

fn compile_prompt_items(
    id: &str,
    llm: &AuthoredLlmNode,
    store: &mut LayeredSegmentBuilder,
    tokenizer: &dyn TextTokenizer,
    channels: &mut ChannelKeyBuilder,
) -> Result<Vec<(PromptItem, u64)>, ConditionalError> {
    let mut items = Vec::new();
    for grammar in &llm.prompt {
        match grammar {
            PromptGrammarItem::ChannelRef(channel) => {
                items.push((
                    PromptItem::Splice(
                        channels
                            .intern(channel)
                            .map_err(|error| ConditionalError::message(error.to_string()))?,
                    ),
                    0,
                ));
            }
            PromptGrammarItem::Text(text) => {
                items.push(message_item(id, "user", text, store, tokenizer)?);
            }
            PromptGrammarItem::Message { role, content } => {
                // A message's literal parts form one message object; each
                // `@channel` part becomes a splice placed after it, so a message
                // assembled from channel content still carries its recorded
                // upstream values into the prompt.
                let mut literal = String::new();
                let mut refs = Vec::new();
                for part in content {
                    match part {
                        MessagePart::Text(text) => {
                            if !literal.is_empty() {
                                literal.push(' ');
                            }
                            literal.push_str(text);
                        }
                        MessagePart::ChannelRef(channel) => refs.push(channel.clone()),
                    }
                }
                items.push(message_item(id, role, &literal, store, tokenizer)?);
                for channel in refs {
                    items.push((
                        PromptItem::Splice(
                            channels
                                .intern(&channel)
                                .map_err(|error| ConditionalError::message(error.to_string()))?,
                        ),
                        0,
                    ));
                }
            }
        }
    }
    Ok(items)
}

fn message_item(
    id: &str,
    role: &str,
    content: &str,
    store: &mut LayeredSegmentBuilder,
    tokenizer: &dyn TextTokenizer,
) -> Result<(PromptItem, u64), ConditionalError> {
    let message = OpenAiChatMessage::new(role, content);
    let handle = intern_message(store, &message, tokenizer).map_err(|error| {
        ConditionalError::message(format!("node {id:?} prompt segment: {error}"))
    })?;
    let tokens = store
        .required_node(handle)
        .map_err(|error| ConditionalError::message(error.to_string()))?
        .token_count()
        .unwrap_or_default() as u64;
    Ok((
        PromptItem::Seg(
            store
                .view(handle)
                .map_err(|error| ConditionalError::message(error.to_string()))?,
        ),
        tokens,
    ))
}

/// The flat graph and seeded channel state for one resolved trace.
#[derive(Debug, Clone)]
pub struct FoldedTrace {
    pub graph: GraphRecord,
    pub initial_state: BTreeMap<String, Value>,
    /// Whether this trace's own validation pass refused every execution-refusal
    /// code. False only when the trace was retained for inspection with a lone
    /// `graph-cycle` finding, which the execution boundary must still refuse.
    ///
    /// The engine-owned `static-channel-readiness-deadlock` code is not part of
    /// this decision: the readiness analysis lives in the engine crate and this
    /// adapter lowers against `aiperf_core::model::graph`, so the model-level findings
    /// computed here cannot carry it. Engine placement analyzes readiness
    /// independently.
    pub refusal_checked: bool,
}

/// The exact topology a cached finding set was computed for: node ids in order,
/// then edge endpoints in order.
type TopologyKey = (Vec<String>, Vec<(String, String)>);

/// How many distinct topologies the cache retains.
///
/// The key is derived from corpus content — node ids and edge endpoints — so an
/// attacker-influenced corpus can declare arbitrarily many distinct topologies
/// across its traces. The cap bounds the retained set to `MAX_TOPOLOGIES`
/// entries, independent of how many traces the corpus declares.
///
/// The retained bytes are not bounded by the authored graph alone, because the
/// key and the findings are both taken from the *lowered* topology this trace
/// folds to. Each key is O(lowered nodes + emitted edge endpoints), each
/// identifier measured in bytes. Replay folding retains or removes nodes but
/// does not duplicate them, so the lowered node count never exceeds the authored
/// one; it can expand edges, though: `k` non-replay sources into one replay node
/// with `m` downstream targets emit `k × m` endpoint pairs from `O(k + m)`
/// authored nodes. The worst-case retained memory is therefore
/// `MAX_TOPOLOGIES` × (identifier bytes in the keys + lowered nodes + emitted
/// edge endpoints + the findings attached to them), and the emitted edge count
/// can exceed the authored edge count under replay-induced expansion.
///
/// Sixteen covers the branch-point counts of realistic authored graphs (a graph
/// with four conditional edges has at most 2⁴ = 16 lowered topologies) while
/// keeping the retained key set small for a large synthetic graph.
const MAX_TOPOLOGIES: usize = 16;

/// The findings computed for one topology, plus the digest that identifies it.
#[derive(Debug)]
struct CachedFindings {
    /// FNV-1a over the topology key; a filter only, never the authority.
    digest: u64,
    /// Node ids and edge endpoints the findings were computed for.
    key: TopologyKey,
    structure: Vec<ValidationError>,
    /// The detailed form of the same structural pass, with stable codes. Not a
    /// one-to-one image of `structure`: it is in detailed rank order, and a
    /// `node-never-fireable` finding gated on an undeclared input has no
    /// detailed issue (see `validate_structure_detailed`). Cached with the
    /// messages because the retention decision is made on a code, and the
    /// codes are a function of the topology exactly like the messages are.
    structure_detailed: Vec<GraphValidationIssue>,
    programs: Vec<ValidationError>,
}

impl CachedFindings {
    /// Whether `graph` lowers to exactly the topology these findings cover.
    #[inline]
    fn matches(&self, graph: &GraphRecord) -> bool {
        let (nodes, edges) = &self.key;
        nodes.len() == graph.nodes.len()
            && nodes.iter().eq(graph.nodes.keys())
            && edges.len() == graph.edges.len()
            && edges
                .iter()
                .map(|(source, target)| (source, target))
                .eq(graph.edges.iter().map(|edge| (&edge.source, &edge.target)))
    }
}

/// Stable 64-bit FNV-1a over a graph's topology key.
///
/// The digest only narrows the search: every candidate is confirmed with
/// [`CachedFindings::matches`] before its findings are reused, so a collision
/// costs one extra comparison and can never return another topology's findings.
fn topology_digest(graph: &GraphRecord) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    fn fold(digest: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *digest ^= u64::from(byte);
            *digest = digest.wrapping_mul(PRIME);
        }
    }
    fn field(digest: &mut u64, text: &str) {
        fold(digest, &(text.len() as u64).to_le_bytes());
        fold(digest, text.as_bytes());
    }
    let mut digest = OFFSET_BASIS;
    fold(&mut digest, &(graph.nodes.len() as u64).to_le_bytes());
    for id in graph.nodes.keys() {
        field(&mut digest, id);
    }
    fold(&mut digest, &(graph.edges.len() as u64).to_le_bytes());
    for edge in &graph.edges {
        field(&mut digest, &edge.source);
        field(&mut digest, &edge.target);
    }
    digest
}

/// Reuses whole-graph validation across traces that lower to the same topology.
///
/// Every trace's node payloads, prompt programs and channel specs are built from
/// the authored graph, so a trace's branch choices cannot change what a node
/// contains: identical node ids and identical edge endpoints imply identical
/// structural and prompt-program findings. Timing is still per trace: two
/// branches that collapse onto the same emitted endpoints carry different
/// delays, so timing findings are always recomputed.
///
/// A topology that differs in any way is a cache miss, so traces that prune to
/// different subgraphs still validate independently.
///
/// Traces routinely revisit a topology non-consecutively — a corpus sampled over
/// a handful of branch points interleaves them — so the cache retains several
/// topologies, most recently used first, up to [`MAX_TOPOLOGIES`].
///
/// The most recently refreshed topology is held inline rather than in the
/// retained vector, so a corpus that lowers every trace to one topology — the
/// replay-heavy shape — pays exactly what the single-entry cache paid: one key
/// comparison per trace and no allocation beyond the key itself.
#[derive(Debug, Default)]
pub struct StructuralValidationCache {
    /// The most recently refreshed topology; compared first, with no digest.
    front: Option<CachedFindings>,
    /// Older retained topologies, most recently used first.
    retained: Vec<CachedFindings>,
    /// Node maps already built for a fired node set, most recently used first.
    ///
    /// A node's payload is built from the authored node with that id and its
    /// compiled prompt program, never from the trace, so every trace that fires
    /// the same node set lowers to the same map. Retaining it is what lets one
    /// construction serve all of them instead of rebuilding the map per trace.
    /// The bound matches the findings cache: at most [`MAX_TOPOLOGIES`] maps,
    /// each O(nodes) of the one authored document, so a corpus that declares
    /// arbitrarily many traces cannot grow it.
    node_maps: Vec<SharedNodeMap>,
}

/// One fired node set and the node map built for it.
#[derive(Debug)]
struct SharedNodeMap {
    /// Fired node ids in sorted order — the whole key.
    ids: Vec<String>,
    nodes: Arc<BTreeMap<String, ExecutableGraphNode>>,
}

impl StructuralValidationCache {
    /// The node map for `taken`, built once and shared by every trace that
    /// fires the same node set.
    ///
    /// A node's payload is built from the authored node with that id and its
    /// compiled prompt program, so it cannot depend on which trace is being
    /// lowered. The fired id set is therefore the whole key.
    fn shared_nodes(
        &mut self,
        taken: &TakenGraph<'_>,
        build: impl FnOnce() -> Result<BTreeMap<String, ExecutableGraphNode>, ConditionalError>,
    ) -> Result<Arc<BTreeMap<String, ExecutableGraphNode>>, ConditionalError> {
        let repeats = self.node_maps.iter().position(|entry| {
            entry.ids.len() == taken.nodes.len()
                && entry
                    .ids
                    .iter()
                    .map(String::as_str)
                    .eq(taken.nodes.keys().copied())
        });
        if let Some(index) = repeats {
            // A revisited node set becomes the most recently used one.
            let entry = self.node_maps.remove(index);
            let nodes = entry.nodes.clone();
            self.node_maps.insert(0, entry);
            return Ok(nodes);
        }
        let built = Arc::new(build()?);
        if self.node_maps.len() == MAX_TOPOLOGIES {
            self.node_maps.pop();
        }
        self.node_maps.insert(
            0,
            SharedNodeMap {
                ids: taken.nodes.keys().map(|id| (*id).to_string()).collect(),
                nodes: built.clone(),
            },
        );
        Ok(built)
    }

    /// Recompute the cached findings when `graph` does not repeat a cached topology.
    #[inline]
    fn refresh(&mut self, graph: &GraphRecord) {
        // Fast path: the most recently refreshed topology, which is every trace
        // in a corpus that lowers to one topology.
        if let Some(front) = &self.front
            && front.matches(graph)
        {
            return;
        }
        let digest = topology_digest(graph);
        if let Some(index) = self
            .retained
            .iter()
            .position(|entry| entry.digest == digest && entry.matches(graph))
        {
            // A retained topology is revisited: it becomes the front and the
            // previous front joins the retained set.
            let hit = self.retained.remove(index);
            self.demote_front();
            self.front = Some(hit);
            return;
        }
        // One structural pass renders both the messages and the codes; walking
        // the graph once per view would double the per-topology cost.
        let (structure, structure_detailed) = validate_structure_with_issues(graph);
        let entry = CachedFindings {
            digest,
            key: (
                graph.nodes.keys().cloned().collect(),
                graph
                    .edges
                    .iter()
                    .map(|edge| (edge.source.clone(), edge.target.clone()))
                    .collect(),
            ),
            structure,
            structure_detailed,
            programs: validate_programs(graph),
        };
        self.demote_front();
        self.front = Some(entry);
    }

    /// Move the current front into the retained set, evicting the least recently
    /// used entry when the retained set is already at its bound.
    fn demote_front(&mut self) {
        let Some(previous) = self.front.take() else {
            return;
        };
        if self.retained.len() == MAX_TOPOLOGIES - 1 {
            self.retained.pop();
        }
        self.retained.insert(0, previous);
    }

    /// How many topologies the cache currently holds.
    #[cfg(test)]
    fn retained_len(&self) -> usize {
        usize::from(self.front.is_some()) + self.retained.len()
    }

    /// The structural messages, the structural issues with their stable codes,
    /// and the prompt-program findings for the topology last refreshed.
    ///
    /// [`Self::refresh`] leaves the refreshed entry at the front, so this always
    /// returns the findings that match the graph just passed to it.
    #[expect(
        clippy::expect_used,
        reason = "invariant: `refresh` is the only mutator and every path through it leaves a front entry"
    )]
    fn findings(
        &self,
    ) -> (
        &[ValidationError],
        &[GraphValidationIssue],
        &[ValidationError],
    ) {
        // Invariant: `refresh` is the only mutator, and every path through it
        // leaves a front entry, so this is never empty at a call site.
        let entry = self
            .front
            .as_ref()
            .expect("refresh leaves the refreshed entry at the front");
        (&entry.structure, &entry.structure_detailed, &entry.programs)
    }

    /// Whether `graph` repeats a topology this cache has retained.
    #[cfg(test)]
    fn matches(&self, graph: &GraphRecord) -> bool {
        self.front
            .as_ref()
            .is_some_and(|entry| entry.matches(graph))
            || self.retained.iter().any(|entry| entry.matches(graph))
    }
}

/// Build every fired LLM node's executable payload.
///
/// Pure in `(taken, prompts)`: a node's payload comes from the authored node
/// with that id and its compiled prompt program, never from the trace. That is
/// what lets [`StructuralValidationCache::shared_nodes`] serve several traces
/// from one build.
fn build_llm_nodes(
    taken: &TakenGraph<'_>,
    prompts: &CompiledPrompts,
) -> Result<BTreeMap<String, ExecutableGraphNode>, ConditionalError> {
    let mut nodes: BTreeMap<String, ExecutableGraphNode> = BTreeMap::new();
    for (&id, node) in taken.nodes.iter() {
        let AuthoredNode::Llm(llm) = node else {
            continue;
        };
        let program = prompts.per_node.get(id).copied().ok_or_else(|| {
            ConditionalError::message(format!("node {id:?} has no compiled prompt"))
        })?;
        let mut metadata = llm.metadata.clone();
        if llm.terminal_for_user {
            metadata.insert("terminal_for_user".to_string(), Value::Bool(true));
        }
        // A node's authored `endpoint` selects the endpoint profile the runtime
        // dispatches its request to. The executor reads that selector out of the
        // node's `metadata` (`metadata_string(&node, "endpoint")` in
        // `graph_execution.rs`), which is exactly where the sibling `dag_jsonl`
        // lowering writes it (`lowering.rs`). The dedicated field must be
        // written there, or the node dispatches to the run's default profile.
        // The dedicated field always wins over an `endpoint` key in authored
        // metadata; absent the dedicated field, that selector survives.
        if let Some(endpoint) = &llm.endpoint {
            metadata.insert("endpoint".to_string(), Value::String(endpoint.clone()));
        }
        nodes.insert(
            id.to_string(),
            ExecutableGraphNode::Llm(LlmNode {
                output: llm.output.clone(),
                streaming: llm.streaming,
                inputs: llm.inputs.clone(),
                min_start_delay_us: llm.min_start_delay_us,
                max_tokens: llm.max_tokens,
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata,
            }),
        );
    }
    Ok(nodes)
}

/// Fold recorded replay nodes into `initial_state` and emit a flat `GraphRecord`.
///
/// The trace is consumed: its recorded replay payloads and seeded channel state
/// move into the emitted plan. Cloning them instead would duplicate the largest
/// part of an authored document once per trace.
///
/// `state_map` is the emitted channel-spec map, built once from the authored
/// `state` block and shared by every trace: it cannot depend on the trace.
pub fn fold_replay_and_emit<'a>(
    taken: &'a TakenGraph<'a>,
    trace: AuthoredTrace,
    state: &BTreeMap<String, AuthoredChannelSpec>,
    state_map: Arc<BTreeMap<String, ChannelSpec>>,
    prompts: &CompiledPrompts,
    validation_cache: &mut StructuralValidationCache,
) -> Result<FoldedTrace, ConditionalError> {
    let AuthoredTrace {
        id: trace_id,
        mut initial_state,
        mut replay_outputs,
        ..
    } = trace;
    // Replay bookkeeping borrows the taken node ids: it is read once per trace
    // and never outlives it, so copying each id into its own `String` would buy
    // nothing.
    let mut replay_ids: BTreeSet<&'a str> = BTreeSet::new();
    let mut replay_duration_ms: BTreeMap<&'a str, f64> = BTreeMap::new();
    for (&id, node) in &taken.nodes {
        let AuthoredNode::Replay(replay) = node else {
            continue;
        };
        replay_ids.insert(id);
        replay_duration_ms.insert(id, replay.duration_ms);
        let mut recorded = replay_outputs.remove(id).ok_or_else(|| {
            ConditionalError::message(format!(
                "trace {trace_id:?} is missing replay_outputs for fired replay node {id:?}"
            ))
        })?;
        for channel in &replay.outputs {
            if !state.contains_key(channel) {
                return Err(ConditionalError::message(format!(
                    "replay node {id:?} writes undeclared channel {channel:?}"
                )));
            }
            let value = recorded.remove(channel).ok_or_else(|| {
                ConditionalError::message(format!(
                    "trace {trace_id:?} replay_outputs[{id:?}] is missing channel {channel:?}"
                ))
            })?;
            initial_state.insert(channel.clone(), value);
        }
    }

    // Every LLM node payload is built from the authored node with that id, so
    // traces that fire the same node set lower to the same map. Reuse the one
    // this cache already built instead of rebuilding it per trace.
    let nodes = validation_cache.shared_nodes(taken, || build_llm_nodes(taken, prompts))?;

    if let Some((id, _)) = taken.nodes.iter().find(|(_, node)| {
        matches!(node, AuthoredNode::Replay(replay) if replay.min_start_delay_us.is_some())
    }) {
        return Err(ConditionalError::message(format!(
            "cannot fold replay node {id:?} with min_start_delay_us"
        )));
    }

    let edges = emit_edges(taken, &replay_ids, &replay_duration_ms)?;

    let graph = GraphRecord {
        programs: prompts.programs.clone(),
        program_channels: prompts.channels.clone(),
        version: None,
        system: None,
        state: state_map,
        nodes,
        edges,
    };

    // Structural and prompt-program findings depend only on the lowered
    // topology; only the timing facets can differ between traces.
    validation_cache.refresh(&graph);
    let (cached_structure, cached_structure_detailed, cached_programs) =
        validation_cache.findings();
    let mut validation = cached_structure.to_vec();
    validation.extend(validate_timing(&graph));
    validation.extend(cached_programs.iter().cloned());
    // Keep a lone structural cycle in the retained graph so `graph validate`
    // can return its structured finding; the bundle then publishes `Unchecked`
    // and `input::validate_lowered_bundle` refuses the cycle before execution.
    //
    // Only `graph-cycle` is matched here. The engine-owned
    // `static-channel-readiness-deadlock` code is not visible at this layer:
    // this crate lowers against `aiperf_core::model::graph` and the readiness analysis
    // needs the engine's `Scheduler`, so no model-level finding computed here
    // can carry that code, and matching it would be an unreachable arm.
    // `aiperf graph validate` still reports a readiness deadlock, because
    // `inspect_plan` runs the engine-level `validate_detailed` over the emitted
    // plan. Engine placement independently refuses a complete static plan when
    // no node can fire, but admits a partial block with a fireable node.
    let retain_for_inspection = validation.len() == 1
        && cached_structure_detailed
            .iter()
            .any(|issue| issue.code == "graph-cycle");
    if !validation.is_empty() && !retain_for_inspection {
        let detail = validation
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        return Err(ConditionalError::message(format!(
            "trace {:?} lowered to an invalid graph: {detail}",
            trace_id
        )));
    }

    // Every seeded channel must be a declared state channel or the per-trace
    // store rejects it at construction.
    for channel in initial_state.keys() {
        if !state.contains_key(channel) {
            return Err(ConditionalError::message(format!(
                "trace {:?} seeds undeclared channel {channel:?}",
                trace_id
            )));
        }
    }

    Ok(FoldedTrace {
        graph,
        initial_state,
        refusal_checked: !retain_for_inspection,
    })
}

/// Preserve direct edges and replace replay paths with their maximum composed
/// completion delay for each reachable non-replay target.
fn emit_edges<'a>(
    taken: &'a TakenGraph<'a>,
    replay_ids: &BTreeSet<&'a str>,
    replay_duration_ms: &BTreeMap<&'a str, f64>,
) -> Result<Vec<StaticEdge>, ConditionalError> {
    let mut out_adjacency: HashMap<&'a str, Vec<&'a TakenEdge<'a>>> = HashMap::new();
    for edge in &taken.edges {
        out_adjacency.entry(edge.source).or_default().push(edge);
    }
    let replay_order = replay_topological_order(&out_adjacency, replay_ids)?;
    let replay_tails = replay_tail_delays(
        &out_adjacency,
        replay_ids,
        replay_duration_ms,
        &replay_order,
    )?;

    // Keys borrow the taken edge endpoints and the folded tail targets; they
    // live for the whole emission, so they need no owned copy.
    let mut folded_delays = BTreeMap::<(&'a str, &'a str), f64>::new();
    for edge in &taken.edges {
        if replay_ids.contains(edge.source) || !replay_ids.contains(edge.target) {
            continue;
        }
        reject_unfoldable_replay_edge_timing(edge)?;
        let Some(tails) = replay_tails.get(edge.target) else {
            return Err(ConditionalError::message(format!(
                "replay node {:?} has no folded timing state",
                edge.target
            )));
        };
        for (target, tail_delay) in tails {
            let total =
                add_replay_delay(edge.delay_after_predecessor_us.unwrap_or(0.0), *tail_delay)?;
            if edge.source == START_NODE_ID && total != 0.0 {
                return Err(ConditionalError::message(
                    "cannot fold nonzero replay completion delay from START",
                ));
            }
            folded_delays
                .entry((edge.source, *target))
                .and_modify(|current| *current = current.max(total))
                .or_insert(total);
        }
    }

    let mut result = Vec::with_capacity(taken.edges.len());
    let mut emitted_folded = BTreeSet::new();
    for edge in &taken.edges {
        if replay_ids.contains(edge.source) {
            continue;
        }
        if !replay_ids.contains(edge.target) {
            result.push(StaticEdge {
                source: edge.source.to_string(),
                target: edge.target.to_string(),
                delay_after_predecessor_us: edge.delay_after_predecessor_us,
                min_start_delay_us: edge.min_start_delay_us,
                delay_after_predecessor_start_us: edge.delay_after_predecessor_start_us,
                delay_after_predecessor_first_token_us: edge.delay_after_predecessor_first_token_us,
            });
            continue;
        }
        // Every replay target has an entry in `replay_tails` (the memo is built
        // for every node of `replay_order`, which is exactly `replay_ids`), and
        // the loop above already inserted a composed delay for every
        // `(non-replay source, folded target)` pair this loop can name. Both
        // lookups below therefore cannot miss. They refuse by name rather than
        // skipping the edge: a silent `continue` here would drop a folded edge
        // from the emitted graph with no diagnostic, which is the one outcome
        // this pass must never produce.
        let Some(tails) = replay_tails.get(edge.target) else {
            return Err(ConditionalError::message(format!(
                "replay node {:?} has no folded timing state",
                edge.target
            )));
        };
        for target in tails.keys() {
            let key = (edge.source, *target);
            if !emitted_folded.insert(key) {
                continue;
            }
            let Some(delay) = folded_delays.get(&key).copied() else {
                return Err(ConditionalError::message(format!(
                    "folded replay edge {:?} -> {:?} has no composed completion delay",
                    key.0, key.1
                )));
            };
            result.push(StaticEdge {
                source: key.0.to_string(),
                target: key.1.to_string(),
                delay_after_predecessor_us: Some(delay),
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        }
    }
    Ok(result)
}

fn replay_topological_order<'a>(
    out_adjacency: &HashMap<&'a str, Vec<&'a TakenEdge<'a>>>,
    replay_ids: &BTreeSet<&'a str>,
) -> Result<Vec<&'a str>, ConditionalError> {
    let replay_nodes = replay_ids.iter().copied().collect::<Vec<_>>();
    let node_index = replay_nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (*node, index))
        .collect::<HashMap<_, _>>();
    let mut replay_adjacency = vec![Vec::<usize>::new(); replay_nodes.len()];
    let mut indegree = vec![0_usize; replay_nodes.len()];
    for (source_index, source) in replay_nodes.iter().enumerate() {
        for edge in out_adjacency.get(source).into_iter().flatten() {
            if let Some(&target_index) = node_index.get(edge.target) {
                replay_adjacency[source_index].push(target_index);
                indegree[target_index] += 1;
            }
        }
    }
    let mut ready = indegree
        .iter()
        .enumerate()
        .filter_map(|(index, degree)| (*degree == 0).then_some(index))
        .collect::<VecDeque<_>>();
    let mut order = Vec::with_capacity(replay_nodes.len());
    while let Some(node_index) = ready.pop_front() {
        for &target_index in &replay_adjacency[node_index] {
            indegree[target_index] -= 1;
            if indegree[target_index] == 0 {
                ready.push_back(target_index);
            }
        }
        order.push(replay_nodes[node_index]);
    }
    if order.len() == replay_nodes.len() {
        return Ok(order);
    }
    let cyclic = replay_cycle_witness(&replay_nodes, &replay_adjacency, &indegree).join(", ");
    Err(ConditionalError::message(format!(
        "cannot fold replay cycle through [{cyclic}]"
    )))
}

fn replay_cycle_witness<'a>(
    replay_nodes: &[&'a str],
    adjacency: &[Vec<usize>],
    residual_indegree: &[usize],
) -> Vec<&'a str> {
    let mut state = vec![0_u8; replay_nodes.len()];
    let mut position = vec![usize::MAX; replay_nodes.len()];
    for start in 0..replay_nodes.len() {
        if residual_indegree[start] == 0 || state[start] != 0 {
            continue;
        }
        state[start] = 1;
        position[start] = 0;
        let mut stack = vec![(start, 0_usize)];
        while !stack.is_empty() {
            let frame_index = stack.len() - 1;
            let node = stack[frame_index].0;
            let next_edge = stack[frame_index].1;
            if next_edge == adjacency[node].len() {
                stack.pop();
                position[node] = usize::MAX;
                state[node] = 2;
                continue;
            }
            stack[frame_index].1 += 1;
            let target = adjacency[node][next_edge];
            if residual_indegree[target] == 0 {
                continue;
            }
            match state[target] {
                0 => {
                    state[target] = 1;
                    position[target] = stack.len();
                    stack.push((target, 0));
                }
                1 => {
                    return stack[position[target]..]
                        .iter()
                        .map(|(index, _)| replay_nodes[*index])
                        .collect();
                }
                _ => {}
            }
        }
    }
    Vec::new()
}

fn replay_tail_delays<'a>(
    out_adjacency: &HashMap<&'a str, Vec<&'a TakenEdge<'a>>>,
    replay_ids: &BTreeSet<&'a str>,
    replay_duration_ms: &BTreeMap<&'a str, f64>,
    replay_order: &[&'a str],
) -> Result<BTreeMap<&'a str, BTreeMap<&'a str, f64>>, ConditionalError> {
    let mut tails = BTreeMap::<&'a str, BTreeMap<&'a str, f64>>::new();
    for &node in replay_order.iter().rev() {
        let duration =
            milliseconds_to_microseconds(replay_duration_ms.get(node).copied().unwrap_or(0.0))
                .map_err(|_| {
                    ConditionalError::message(format!(
                        "duration_ms must fit i64 nanoseconds on replay node {node:?}"
                    ))
                })?;
        let mut node_tails = BTreeMap::<&'a str, f64>::new();
        for edge in out_adjacency.get(node).into_iter().flatten() {
            reject_unfoldable_replay_edge_timing(edge)?;
            let edge_delay = edge.delay_after_predecessor_us.unwrap_or(0.0);
            let prefix_delay = add_replay_delay(duration, edge_delay)?;
            if replay_ids.contains(edge.target) {
                let Some(child_tails) = tails.get(edge.target) else {
                    return Err(ConditionalError::message(format!(
                        "replay successor {:?} has no folded timing state",
                        edge.target
                    )));
                };
                for (target, child_delay) in child_tails {
                    let total = add_replay_delay(prefix_delay, *child_delay)?;
                    node_tails
                        .entry(*target)
                        .and_modify(|current| *current = current.max(total))
                        .or_insert(total);
                }
            } else {
                node_tails
                    .entry(edge.target)
                    .and_modify(|current| *current = current.max(prefix_delay))
                    .or_insert(prefix_delay);
            }
        }
        tails.insert(node, node_tails);
    }
    Ok(tails)
}

fn add_replay_delay(left: f64, right: f64) -> Result<f64, ConditionalError> {
    checked_add_microseconds(left, right).map_err(|_| {
        ConditionalError::message("folded replay completion delay must fit i64 nanoseconds")
    })
}

fn reject_unfoldable_replay_edge_timing(edge: &TakenEdge<'_>) -> Result<(), ConditionalError> {
    for (field, value) in [
        ("min_start_delay_us", edge.min_start_delay_us),
        (
            "delay_after_predecessor_start_us",
            edge.delay_after_predecessor_start_us,
        ),
        (
            "delay_after_predecessor_first_token_us",
            edge.delay_after_predecessor_first_token_us,
        ),
    ] {
        if value.is_some() {
            return Err(ConditionalError::message(format!(
                "cannot fold replay path with {field} on edge {:?} -> {:?}",
                edge.source, edge.target
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::model::parse_authored_graph;
    use super::super::resolve::resolve_and_prune;
    use super::*;
    use aiperf_core::model::graph::validate::{validate_structure, validate_structure_detailed};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    const DOC: &str = r#"
graph:
  state:
    messages:    {type: messages, reducer: add_messages}
    intent:      {type: text}
    plan:        {type: text}
    raw_results: {type: json}
    brand_cands: {type: text}
    brand_mapping: {type: text}
    preprocessed: {type: text}
    summary:     {type: text}
  nodes:
    route:
      node_type: llm
      prompt:
        - {role: system, content: "Classify intent."}
        - "@messages"
      output: intent
    plan:
      node_type: llm
      prompt: [{role: system, content: "Plan tool calls."}]
      output: plan
    tool_exec:
      node_type: replay
      outputs: [raw_results, brand_cands]
      duration_ms: 80
    brandmap:
      node_type: llm
      prompt: [{role: user, content: ["@brand_cands"]}]
      output: brand_mapping
    preprocess:
      node_type: replay
      outputs: [preprocessed]
      duration_ms: 5
    summarize:
      node_type: llm
      prompt: [{role: user, content: ["@preprocessed"]}]
      output: summary
      terminal_for_user: true
  edges:
    - {source: START, target: route}
    - {source: route, branches: {shopping: plan, non_shopping: END}}
    - {source: plan, target: tool_exec}
    - {source: tool_exec, target: brandmap}
    - {source: brandmap, target: preprocess}
    - {source: preprocess, target: summarize}
traces:
  - id: t-shop
    selected_branches: {route: shopping}
    initial_state: {messages: []}
    replay_outputs:
      tool_exec: {raw_results: [], brand_cands: "Nike, Adidas"}
      preprocess: {preprocessed: "Top hits"}
"#;

    fn fold_shopping() -> FoldedTrace {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0).unwrap();
        fold_replay_and_emit(
            &taken,
            doc.traces[0].clone(),
            &doc.graph.state,
            compile_state_map(&doc.graph.state),
            &prompts,
            &mut StructuralValidationCache::default(),
        )
        .unwrap()
    }

    fn fold_source(source: &str) -> std::result::Result<FoldedTrace, ConditionalError> {
        let doc = parse_authored_graph(source.as_bytes())?;
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer)?;
        let taken = resolve_and_prune(&doc.graph, &doc.traces[0], 0)?;
        fold_replay_and_emit(
            &taken,
            doc.traces[0].clone(),
            &doc.graph.state,
            compile_state_map(&doc.graph.state),
            &prompts,
            &mut StructuralValidationCache::default(),
        )
    }

    #[test]
    fn channel_ref_becomes_splice_and_message_interns_segment() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();
        let route = prompts.per_node["route"];
        let node = prompts.programs.node(route).unwrap();
        let prefix = node.prefix.unwrap();
        assert!(matches!(
            prompts.programs.own_items(prefix).unwrap(),
            [PromptItem::Seg(_)]
        ));
        let [PromptItem::Splice(key)] = prompts.programs.own_items(route).unwrap() else {
            panic!("route must end in a channel splice")
        };
        assert_eq!(prompts.channels[key.0 as usize], "messages");
    }

    #[test]
    fn replay_outputs_seed_initial_state_and_drop_node() {
        let folded = fold_shopping();
        assert!(folded.initial_state.contains_key("raw_results"));
        assert!(folded.initial_state.contains_key("brand_cands"));
        assert!(folded.initial_state.contains_key("preprocessed"));
        // Replay nodes are folded out; only LLM nodes remain.
        assert!(!folded.graph.nodes.contains_key("tool_exec"));
        assert!(!folded.graph.nodes.contains_key("preprocess"));
        let mut fired: Vec<&String> = folded.graph.nodes.keys().collect();
        fired.sort();
        assert_eq!(fired, vec!["brandmap", "plan", "route", "summarize"]);
    }

    #[test]
    fn replay_duration_moves_to_successor_edge() {
        let folded = fold_shopping();
        let plan_to_brandmap = folded
            .graph
            .edges
            .iter()
            .find(|e| e.source == "plan" && e.target == "brandmap")
            .expect("plan should connect straight to brandmap across tool_exec");
        assert!(plan_to_brandmap.delay_after_predecessor_us.unwrap() >= 80_000.0);
        let brandmap_to_summarize = folded
            .graph
            .edges
            .iter()
            .find(|e| e.source == "brandmap" && e.target == "summarize")
            .expect("brandmap should connect straight to summarize across preprocess");
        assert!(brandmap_to_summarize.delay_after_predecessor_us.unwrap() >= 5_000.0);
    }

    #[test]
    fn emitted_graph_is_llm_only_and_valid() {
        let folded = fold_shopping();
        assert!(validate_structure(&folded.graph).is_empty());
        assert!(validate_timing(&folded.graph).is_empty());
        assert!(validate_programs(&folded.graph).is_empty());
        // summarize kept its terminal marker in metadata.
        assert_eq!(
            folded.graph.nodes["summarize"]
                .as_llm()
                .unwrap()
                .metadata
                .get("terminal_for_user"),
            Some(&Value::Bool(true))
        );
    }

    #[test]
    fn authored_endpoint_reaches_the_emitted_node_metadata() {
        // The executor selects a node's endpoint profile from
        // `metadata["endpoint"]`, so an authored `endpoint` that never lands
        // there is silently ignored and the node dispatches to the run default.
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    ranked: {prompt: [x], output: out, endpoint: rankings}
    plain: {prompt: [x], output: out}
  edges:
    - {source: START, target: ranked}
    - {source: ranked, target: plain}
traces: [{id: t}]
"#,
        )
        .expect("graph authoring a node endpoint");
        assert_eq!(
            folded.graph.nodes["ranked"]
                .as_llm()
                .unwrap()
                .metadata
                .get("endpoint"),
            Some(&Value::String("rankings".to_string()))
        );
        // A node that authors no endpoint carries no selector, so the run
        // default still applies.
        assert!(
            !folded.graph.nodes["plain"]
                .as_llm()
                .unwrap()
                .metadata
                .contains_key("endpoint")
        );
    }

    #[test]
    fn dedicated_endpoint_wins_when_both_selector_spellings_are_authored() {
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    ranked: {prompt: [x], output: out, endpoint: rankings, metadata: {endpoint: fallback}}
  edges:
    - {source: START, target: ranked}
traces: [{id: t}]
"#,
        )
        .expect("both selector spellings have deterministic precedence");
        assert_eq!(
            folded.graph.nodes["ranked"]
                .as_llm()
                .unwrap()
                .metadata
                .get("endpoint"),
            Some(&Value::String("rankings".to_string()))
        );
    }

    #[test]
    fn authored_metadata_endpoint_survives_when_no_dedicated_field_is_set() {
        // `metadata` is copied verbatim, so the documented escape hatch keeps
        // working and the new dedicated field does not shadow it when absent.
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    node: {prompt: [x], output: out, metadata: {endpoint: media}}
  edges:
    - {source: START, target: node}
traces: [{id: t}]
"#,
        )
        .expect("graph authoring metadata.endpoint");
        assert_eq!(
            folded.graph.nodes["node"]
                .as_llm()
                .unwrap()
                .metadata
                .get("endpoint"),
            Some(&Value::String("media".to_string()))
        );
    }

    #[test]
    fn replay_fold_preserves_nonpositive_completion_delay() {
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    source: {prompt: [x], output: out}
    replay: {node_type: replay, outputs: [out], duration_ms: 0}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: source}
    - {source: source, target: replay, delay_after_predecessor_us: -1}
    - {source: replay, target: target}
traces:
  - id: trace
    replay_outputs: {replay: {out: replayed}}
"#,
        )
        .expect("folded replay graph");
        let edge = folded
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == "source" && edge.target == "target")
            .expect("folded edge");
        assert_eq!(edge.delay_after_predecessor_us, Some(-1.0));
    }

    #[test]
    fn replay_fold_refuses_unrepresentable_timing_and_cycles() {
        for timing in [
            "min_start_delay_us: 1",
            "delay_after_predecessor_start_us: 1",
            "delay_after_predecessor_first_token_us: 1",
        ] {
            let source = format!(
                "graph:\n  state: {{out: {{}}}}\n  nodes:\n    source: {{prompt: [x], output: out}}\n    replay: {{node_type: replay, outputs: [out]}}\n    target: {{prompt: [x], output: out}}\n  edges:\n    - {{source: START, target: source}}\n    - {{source: source, target: replay, {timing}}}\n    - {{source: replay, target: target}}\ntraces:\n  - id: trace\n    replay_outputs: {{replay: {{out: replayed}}}}\n"
            );
            let error = fold_source(&source).expect_err("unrepresentable replay timing");
            assert!(error.to_string().contains("cannot fold replay path"));
        }

        let error = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    source: {prompt: [x], output: out}
    r1: {node_type: replay, outputs: [out]}
    r2: {node_type: replay, outputs: [out]}
    tail: {node_type: replay, outputs: [out]}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: source}
    - {source: source, target: r1}
    - {source: r1, target: r2}
    - {source: r2, target: r1}
    - {source: r2, target: tail}
    - {source: tail, target: target}
traces:
  - id: trace
    replay_outputs: {r1: {out: one}, r2: {out: two}, tail: {out: tail}}
"#,
        )
        .expect_err("replay cycle");
        assert_eq!(
            error.to_string(),
            "cannot fold replay cycle through [r1, r2]"
        );
    }

    #[test]
    fn replay_fold_refuses_replay_node_min_start_delay() {
        let error = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    source: {prompt: [x], output: out}
    replay: {node_type: replay, outputs: [out], min_start_delay_us: 1}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: source}
    - {source: source, target: replay}
    - {source: replay, target: target}
traces:
  - id: trace
    replay_outputs: {replay: {out: replayed}}
"#,
        )
        .expect_err("replay node minimum-start delay");
        assert!(error.to_string().contains("cannot fold replay node"));
    }

    #[test]
    fn replay_fold_handles_a_long_acyclic_chain_without_path_copies() {
        const REPLAYS: usize = 256;
        let mut source = String::from(
            "graph:\n  state: {out: {}}\n  nodes:\n    source: {prompt: [x], output: out}\n    target: {prompt: [x], output: out}\n",
        );
        for index in 0..REPLAYS {
            source.push_str(&format!(
                "    r{index}: {{node_type: replay, outputs: [out]}}\n"
            ));
        }
        source.push_str("  edges:\n    - {source: START, target: source}\n");
        source.push_str("    - {source: source, target: r0}\n");
        for index in 0..REPLAYS - 1 {
            source.push_str(&format!(
                "    - {{source: r{index}, target: r{}}}\n",
                index + 1
            ));
        }
        source.push_str(&format!(
            "    - {{source: r{}, target: target}}\n",
            REPLAYS - 1
        ));
        source.push_str("traces:\n  - id: trace\n    replay_outputs:\n");
        for index in 0..REPLAYS {
            source.push_str(&format!("      r{index}: {{out: replayed}}\n"));
        }

        let folded = fold_source(&source).expect("long replay chain");
        assert!(
            folded
                .graph
                .edges
                .iter()
                .any(|edge| edge.source == "source" && edge.target == "target")
        );
    }

    #[test]
    fn replay_fold_uses_maximum_delay_across_reconvergent_paths() {
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    source: {prompt: [x], output: out}
    root: {node_type: replay, outputs: [out]}
    quick: {node_type: replay, outputs: [out], duration_ms: 0.005}
    slow: {node_type: replay, outputs: [out], duration_ms: 0.02}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: source}
    - {source: source, target: root}
    - {source: root, target: slow}
    - {source: slow, target: target, delay_after_predecessor_us: 13}
    - {source: root, target: quick}
    - {source: quick, target: target}
traces:
  - id: trace
    replay_outputs: {root: {out: root}, quick: {out: quick}, slow: {out: slow}}
"#,
        )
        .expect("reconvergent replay DAG");
        let edge = folded
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == "source" && edge.target == "target")
            .expect("collapsed edge");
        assert_eq!(edge.delay_after_predecessor_us, Some(33.0));
    }

    #[test]
    fn replay_fold_refuses_nonzero_start_completion_timing() {
        let error = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    replay: {node_type: replay, outputs: [out], duration_ms: 1}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: replay}
    - {source: replay, target: target}
traces:
  - id: trace
    replay_outputs: {replay: {out: replayed}}
"#,
        )
        .expect_err("START has no completion event");
        assert!(
            error
                .to_string()
                .contains("cannot fold nonzero replay completion delay from START")
        );
    }

    #[test]
    fn replay_fold_preserves_direct_edges_and_zero_start_delay() {
        let folded = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    replay: {node_type: replay, outputs: [out]}
    direct: {prompt: [x], output: out}
    folded: {prompt: [x], output: out}
  edges:
    - {source: START, target: replay}
    - {source: replay, target: folded}
    - {source: START, target: direct}
    - {source: direct, target: END, delay_after_predecessor_us: -1, min_start_delay_us: 2, delay_after_predecessor_start_us: 3, delay_after_predecessor_first_token_us: 4}
traces:
  - id: trace
    replay_outputs: {replay: {out: replayed}}
"#,
        )
        .expect("zero-delay START replay path");

        let start_edge = folded
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == START_NODE_ID && edge.target == "folded")
            .expect("folded START edge");
        assert_eq!(start_edge.delay_after_predecessor_us, Some(0.0));

        let direct_edge = folded
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == "direct" && edge.target == "END")
            .expect("direct edge");
        assert_eq!(direct_edge.delay_after_predecessor_us, Some(-1.0));
        assert_eq!(direct_edge.min_start_delay_us, Some(2.0));
        assert_eq!(direct_edge.delay_after_predecessor_start_us, Some(3.0));
        assert_eq!(
            direct_edge.delay_after_predecessor_first_token_us,
            Some(4.0)
        );
    }

    #[test]
    fn replay_fold_refuses_a_composed_out_of_range_delay() {
        let error = fold_source(
            r#"graph:
  state: {out: {}}
  nodes:
    source: {prompt: [x], output: out}
    replay: {node_type: replay, outputs: [out], duration_ms: 5000000000000}
    target: {prompt: [x], output: out}
  edges:
    - {source: START, target: source}
    - {source: source, target: replay, delay_after_predecessor_us: 5000000000000000}
    - {source: replay, target: target}
traces:
  - id: trace
    replay_outputs: {replay: {out: replayed}}
"#,
        )
        .expect_err("composed delay exceeds signed nanosecond range");
        assert_eq!(
            error.to_string(),
            "folded replay completion delay must fit i64 nanoseconds"
        );
    }

    // Two traces take different branches but fold to the same emitted topology:
    // the replay path collapses onto the direct edge, so only the delay differs.
    const REPLAY_OR_DIRECT: &str = r#"
graph:
  state:
    result: {type: text}
    recorded: {type: text}
    summary: {type: text}
  nodes:
    planner: {node_type: llm, prompt: ["Plan."], output: result}
    tool: {node_type: replay, outputs: [recorded], duration_ms: 80}
    writer: {node_type: llm, prompt: ["@recorded"], output: summary, terminal_for_user: true}
  edges:
    - {source: START, target: planner}
    - {source: planner, branches: {recorded: tool, direct: writer}, delay_after_predecessor_us: 1.0}
    - {source: tool, target: writer}
traces:
  - id: via-replay
    selected_branches: {planner: recorded}
    replay_outputs: {tool: {recorded: "tool output"}}
  - id: direct
    selected_branches: {planner: direct}
"#;

    fn fold_trace_with_cache(
        doc: &super::super::model::AuthoredGraphDoc,
        trace_index: usize,
        prompts: &CompiledPrompts,
        cache: &mut StructuralValidationCache,
    ) -> FoldedTrace {
        let taken = resolve_and_prune(&doc.graph, &doc.traces[trace_index], 0).unwrap();
        fold_replay_and_emit(
            &taken,
            doc.traces[trace_index].clone(),
            &doc.graph.state,
            compile_state_map(&doc.graph.state),
            prompts,
            cache,
        )
        .unwrap()
    }

    #[test]
    fn structural_cache_reuses_a_shared_topology_without_changing_findings() {
        let doc = parse_authored_graph(REPLAY_OR_DIRECT.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        let mut cache = StructuralValidationCache::default();
        let via_replay = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let direct_reused = fold_trace_with_cache(&doc, 1, &prompts, &mut cache);
        let direct_fresh = fold_trace_with_cache(&doc, 1, &prompts, &mut {
            StructuralValidationCache::default()
        });

        // The replay folds out of the emitted graph, so both traces lower to the
        // same nodes and endpoints and the cached findings apply to both.
        assert_eq!(
            via_replay.graph.nodes.keys().collect::<Vec<_>>(),
            direct_reused.graph.nodes.keys().collect::<Vec<_>>()
        );
        assert!(cache.matches(&direct_reused.graph));

        // Reusing the cache never changes a finding.
        assert_eq!(
            validate_structure(&direct_reused.graph),
            validate_structure(&direct_fresh.graph)
        );
        assert_eq!(
            validate_timing(&direct_reused.graph),
            validate_timing(&direct_fresh.graph)
        );
        assert_eq!(
            validate_programs(&direct_reused.graph),
            validate_programs(&direct_fresh.graph)
        );

        // Only the timing differs between the two traces: the replay duration
        // rides on the folded edge, while the structure stays identical.
        let folded_edge = via_replay
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == "planner" && edge.target == "writer")
            .expect("folded edge");
        let direct_edge = direct_reused
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == "planner" && edge.target == "writer")
            .expect("direct edge");
        assert!(
            folded_edge
                .delay_after_predecessor_us
                .expect("folded delay")
                > direct_edge
                    .delay_after_predecessor_us
                    .expect("direct delay")
        );
        assert_eq!(
            validate_structure(&via_replay.graph),
            validate_structure(&direct_reused.graph)
        );
    }

    #[test]
    fn structural_cache_misses_a_different_topology() {
        let doc = parse_authored_graph(DOC.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        let mut cache = StructuralValidationCache::default();
        let shopping = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let shopping_key = cache.front.as_ref().expect("front entry").key.clone();
        assert!(cache.matches(&shopping.graph));

        // The same authored graph pruned without the shopping branch keeps only
        // `route`, which is a different topology and must not reuse the cache.
        let pruned = parse_authored_graph(
            DOC.replace(
                "selected_branches: {route: shopping}",
                "selected_branches: {route: non_shopping}",
            )
            .as_bytes(),
        )
        .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let pruned_prompts = compile_prompts(&pruned.graph, &mut store, &tokenizer).unwrap();
        let non_shopping = fold_trace_with_cache(&pruned, 0, &pruned_prompts, &mut cache);

        assert_ne!(
            cache.front.as_ref().expect("front entry").key,
            shopping_key,
            "a different topology must be the one whose findings are returned"
        );
        assert!(
            cache.matches(&shopping.graph),
            "the earlier topology stays retained for a later trace that revisits it"
        );
        assert!(!non_shopping.graph.nodes.contains_key("plan"));

        // Recomputing on a miss yields the same findings as a cold cache.
        let mut fresh = StructuralValidationCache::default();
        let non_shopping_fresh = fold_trace_with_cache(&pruned, 0, &pruned_prompts, &mut fresh);
        assert_eq!(
            validate_structure(&non_shopping.graph),
            validate_structure(&non_shopping_fresh.graph)
        );
        assert_eq!(
            validate_programs(&non_shopping.graph),
            validate_programs(&non_shopping_fresh.graph)
        );
    }

    // Both traces fire the same two nodes and emit the same number of edges;
    // only the last edge's endpoint differs, and that endpoint closes a cycle.
    // The node ids and edge arity are therefore identical, so this pair isolates
    // the endpoint half of the topology key.
    const ACYCLIC_OR_CYCLE: &str = r#"
graph:
  state: {a: {type: text}, b: {type: text}}
  nodes:
    a: {node_type: llm, prompt: [x], output: a}
    b: {node_type: llm, prompt: [y], output: b}
  edges:
    - {source: START, target: a}
    - {source: a, target: b}
    - {source: b, branches: {back: a, done: END}}
traces:
  - {id: acyclic, selected_branches: {b: done}}
  - {id: cyclic, selected_branches: {b: back}}
"#;

    #[test]
    fn structural_cache_pins_the_edge_endpoints_not_just_the_node_shape() {
        let doc = parse_authored_graph(ACYCLIC_OR_CYCLE.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        // Prime the cache with the acyclic topology's clean findings.
        let mut cache = StructuralValidationCache::default();
        let acyclic = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let acyclic_key = cache.front.as_ref().expect("front entry").key.clone();
        assert!(cache.findings().0.is_empty());

        // Folding the cyclic trace must not reuse the acyclic findings: the node
        // ids and edge count alone would call it a hit.
        let cyclic = fold_trace_with_cache(&doc, 1, &prompts, &mut cache);

        assert_eq!(
            acyclic.graph.nodes.keys().collect::<Vec<_>>(),
            cyclic.graph.nodes.keys().collect::<Vec<_>>(),
            "the pair must share node ids for this test to isolate the endpoints"
        );
        assert_eq!(acyclic.graph.edges.len(), cyclic.graph.edges.len());
        assert_ne!(
            cache.front.as_ref().expect("front entry").key,
            acyclic_key,
            "an endpoint-only topology change must select the cyclic findings"
        );
        assert!(cache.matches(&acyclic.graph));
        assert!(cache.matches(&cyclic.graph));
        assert!(
            cache
                .findings()
                .0
                .iter()
                .any(|error| error.to_string().contains("graph-cycle")),
            "the cyclic topology must recompute structure and see the cycle, got {:?}",
            cache.findings().0
        );
    }

    /// A corpus that samples `branch_points` independent conditional edges
    /// interleaves its topologies: trace `mask` pins edge `i` to `left` when bit
    /// `i` is set and to `right` otherwise, so `2^branch_points` traces lower to
    /// `2^branch_points` distinct topologies.
    fn interleaved_topology_doc(branch_points: usize) -> String {
        let mut document = String::from("graph:\n  state:\n");
        for point in 0..branch_points {
            document.push_str(&format!("    left{point}: {{type: text}}\n"));
            document.push_str(&format!("    right{point}: {{type: text}}\n"));
        }
        document.push_str("  nodes:\n");
        for point in 0..branch_points {
            document.push_str(&format!(
                "    left{point}: {{node_type: llm, prompt: [x], output: left{point}}}\n"
            ));
            document.push_str(&format!(
                "    right{point}: {{node_type: llm, prompt: [y], output: right{point}}}\n"
            ));
        }
        document.push_str("  edges:\n    - {source: START, target: left0}\n");
        for point in 0..branch_points {
            let next = if point + 1 == branch_points {
                "END".to_string()
            } else {
                format!("left{}", point + 1)
            };
            document.push_str(&format!(
                "    - {{source: left{point}, branches: {{take: right{point}, skip: {next}}}}}\n"
            ));
            document.push_str(&format!("    - {{source: right{point}, target: {next}}}\n"));
        }
        document.push_str("traces:\n");
        for mask in 0..(1_usize << branch_points) {
            let pins = (0..branch_points)
                .map(|point| {
                    let branch = if mask >> point & 1 == 1 {
                        "take"
                    } else {
                        "skip"
                    };
                    format!("left{point}: {branch}")
                })
                .collect::<Vec<_>>()
                .join(", ");
            document.push_str(&format!(
                "  - {{id: t{mask}, selected_branches: {{{pins}}}}}\n"
            ));
        }
        document
    }

    // Guards the retained set: on a single-entry cache the
    // middle topology is evicted the moment the first one returns, so the final
    // assertion fails there; a multi-entry cache keeps both.
    #[test]
    fn structural_cache_retains_a_topology_revisited_after_another() {
        let doc = parse_authored_graph(ACYCLIC_OR_CYCLE.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        let mut cache = StructuralValidationCache::default();
        let acyclic = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let cyclic = fold_trace_with_cache(&doc, 1, &prompts, &mut cache);
        let acyclic_again = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);

        assert!(cache.matches(&acyclic_again.graph));
        assert!(
            cache.matches(&cyclic.graph),
            "the topology folded between the two acyclic traces must stay retained"
        );
        assert!(cache.matches(&acyclic.graph));
    }

    #[test]
    fn structural_cache_reuses_a_revisited_topology_without_changing_findings() {
        let doc = parse_authored_graph(ACYCLIC_OR_CYCLE.as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        let mut cache = StructuralValidationCache::default();
        let _acyclic = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let _cyclic = fold_trace_with_cache(&doc, 1, &prompts, &mut cache);
        let _acyclic_again = fold_trace_with_cache(&doc, 0, &prompts, &mut cache);
        let cyclic_again = fold_trace_with_cache(&doc, 1, &prompts, &mut cache);

        // The revisited topology's findings are exactly a recomputation's, and
        // they are the cyclic ones rather than the acyclic ones the cache also
        // holds.
        assert_eq!(
            cache.findings().0,
            validate_structure(&cyclic_again.graph).as_slice()
        );
        // The cached codes drive the retention decision, so they must be the
        // revisited topology's too, not the acyclic one's the cache also holds.
        assert_eq!(
            cache.findings().1,
            validate_structure_detailed(&cyclic_again.graph).as_slice()
        );
        assert_eq!(
            cache.findings().2,
            validate_programs(&cyclic_again.graph).as_slice()
        );
        assert!(
            cache
                .findings()
                .0
                .iter()
                .any(|error| error.to_string().contains("graph-cycle")),
            "the cyclic topology's findings must be the ones returned"
        );
    }

    #[test]
    fn structural_cache_bounds_retained_topologies() {
        // One more distinct topology than the cache retains.
        let branch_points = 5;
        assert!(
            (1_usize << branch_points) > MAX_TOPOLOGIES,
            "the fixture must exceed the retained-set bound"
        );
        let doc = parse_authored_graph(interleaved_topology_doc(branch_points).as_bytes()).unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).unwrap();

        let mut cache = StructuralValidationCache::default();
        let mut folded = Vec::new();
        for index in 0..=MAX_TOPOLOGIES {
            folded.push(fold_trace_with_cache(&doc, index, &prompts, &mut cache));
        }

        assert_eq!(
            cache.retained_len(),
            MAX_TOPOLOGIES,
            "retained keys must stay bounded regardless of corpus size"
        );
        assert!(
            !cache.matches(&folded[0].graph),
            "the least recently used topology is evicted first"
        );
        assert!(
            cache.matches(&folded[MAX_TOPOLOGIES].graph),
            "the most recently folded topology is retained"
        );
    }
}
