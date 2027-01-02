// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored conditional-graph compiler for the flat graph.
//!
//! This compiler ingests an authored graph whose edges may carry
//! model-independent conditional branches and whose nodes may be non-dispatching
//! *replay* nodes, and lowers it — per trace — into the flat `LlmNode` /
//! `StaticEdge` substrate the runtime executes. Branch keys resolve from
//! pre-execution data only (pinned `selected_branches`, per-trace distributions,
//! or static-seed `branch_weights`); the taken subgraph is pruned; recorded
//! replay outputs fold into `TraceRecord.initial_state`; and one validated
//! `GraphRecord` per trace is emitted as a `GraphTraceProgram` in the returned
//! `GraphInputBundle.programs`.
//! Completion-anchored edge delays and replay durations compose across folded
//! replay paths. Replay paths reject minimum-start, predecessor-start, and
//! predecessor-first-token anchors because the flat edge has no equivalent
//! event sequence; every authored timing value must be finite and fit signed
//! `i64` nanoseconds after applying its declared unit.
//!
//! No runtime node kind, edge kind, reducer, channel type, or reactive branch
//! machinery is introduced.

mod fold;
mod model;
mod resolve;

use std::collections::BTreeMap;
use std::fs;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::{DatasetSource, LoadConfig};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::input::GraphInputMetadata;
use aiperf_core::model::graph::input::GraphRefusalSet;
use aiperf_core::model::graph::model::{
    ChannelSpec, GraphTracePlan, GraphTraceProgram, TraceRecord,
};
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;

pub use fold::{
    CompiledPrompts, FoldedTrace, StructuralValidationCache, compile_prompts, compile_state_map,
    fold_replay_and_emit,
};
pub use model::{
    AuthoredChannelSpec, AuthoredConditionalEdge, AuthoredEdge, AuthoredGraph, AuthoredGraphDoc,
    AuthoredLlmNode, AuthoredNode, AuthoredReplayNode, AuthoredStaticEdge, AuthoredTrace,
    BranchTargets, ConditionalError, MessagePart, PromptGrammarItem, parse_authored_graph,
};
pub use resolve::{TakenEdge, TakenGraph, resolve_and_prune, resolve_branch_key};

/// Per-trace resolve-and-fold fan-out switch for authored conditional graphs.
///
/// @env type: bool
/// @env default: const
/// @env description: Runs the per-trace resolve, prune, fold, and emit loop for an authored conditional graph on a dedicated worker pool instead of the calling thread. `false` selects the identical serial loop in the same binary; the emitted programs and the reported error are the same either way. Graphs below the fan-out work floor stay serial regardless of this value.
pub const CONDITIONAL_FOLD_PARALLEL: &str = "AIPERF_CONDITIONAL_FOLD_PARALLEL";
const DEFAULT_CONDITIONAL_FOLD_PARALLEL: bool = true;

/// Internal classified conditional-graph input error for engine fatal handling.
#[derive(Debug)]
pub enum ConditionalGraphInputError {
    Decode(serde_yaml::Error),
    Conditional(ConditionalError),
}

/// Renders the failure class, not the retained cause.
///
/// [`Self::source`] returns the retained cause, and every chain renderer — the
/// CLI's console `reason:` line among them — prints each link's own `Display`.
/// Delegating to the cause here would therefore print the same sentence twice,
/// which halves the useful length of the bounded console reason and reads as a
/// duplicated diagnostic. The class label keeps both links informative and
/// leaves the cause to the link that owns it.
impl std::fmt::Display for ConditionalGraphInputError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(_) => formatter.write_str("conditional_graph input could not be decoded"),
            Self::Conditional(_) => formatter.write_str("conditional_graph input is invalid"),
        }
    }
}

impl std::error::Error for ConditionalGraphInputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Conditional(error) => Some(error),
        }
    }
}

impl From<ConditionalError> for ConditionalGraphInputError {
    fn from(error: ConditionalError) -> Self {
        Self::Conditional(error)
    }
}

impl ConditionalGraphInputError {
    fn into_compat(self) -> ConditionalError {
        match self {
            Self::Decode(error) => error.into(),
            Self::Conditional(error) => error,
        }
    }
}

/// Decode one authored conditional-graph source (YAML or JSON) from its
/// configured location.
///
/// An in-memory source is decoded straight from the caller's bytes: the strict
/// decoder only reads the slice, so copying the whole document into a fresh
/// `Vec` first would allocate and copy the entire authored graph on every load.
fn decode_authored_source(load: &LoadConfig) -> Result<model::RawDoc, ConditionalGraphInputError> {
    match &load.source {
        DatasetSource::Path(path) if path.is_file() => {
            let bytes = fs::read(path).map_err(|error| {
                ConditionalGraphInputError::Conditional(ConditionalError::message(format!(
                    "{}: {error}",
                    path.display()
                )))
            })?;
            model::decode_authored_graph(&bytes).map_err(ConditionalGraphInputError::Decode)
        }
        DatasetSource::Path(path) => Err(ConditionalGraphInputError::Conditional(
            ConditionalError::message(format!(
                "conditional_graph source {} is not a readable file",
                path.display()
            )),
        )),
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            model::decode_authored_graph(bytes).map_err(ConditionalGraphInputError::Decode)
        }
        DatasetSource::Inline(value) => {
            let bytes = serde_json::to_vec(value).map_err(ConditionalError::from)?;
            model::decode_authored_graph(&bytes).map_err(ConditionalGraphInputError::Decode)
        }
        DatasetSource::Url(_) | DatasetSource::HuggingFace { .. } => Err(
            ConditionalGraphInputError::Conditional(ConditionalError::message(
                "conditional_graph does not support URL or HuggingFace sources",
            )),
        ),
    }
}

/// Parse, resolve, prune, fold, and lower one authored conditional-graph source
/// into per-trace flat graph plans plus one frozen segment store.
///
/// Every conditional edge is resolved from pre-execution data with
/// `workload_seed` (used only when a trace samples a weighted branch), the taken
/// subgraph is pruned, recorded replay outputs fold into each trace's
/// `initial_state`, and one validated flat `GraphRecord` is emitted per trace.
pub async fn compile_conditional_graph_input(
    config: GraphInputConfig,
    tokenizer: &dyn TextTokenizer,
    workload_seed: u64,
) -> Result<GraphInputBundle, ConditionalError> {
    compile_conditional_graph_input_classified(config, tokenizer, workload_seed)
        .await
        .map(|(bundle, _)| bundle)
        .map_err(ConditionalGraphInputError::into_compat)
}

pub async fn compile_conditional_graph_input_classified(
    config: GraphInputConfig,
    tokenizer: &dyn TextTokenizer,
    workload_seed: u64,
) -> Result<(GraphInputBundle, GraphRefusalSet), ConditionalGraphInputError> {
    if config.root_limit == Some(0) {
        return Err(
            ConditionalError::message("graph root_limit must be positive when configured").into(),
        );
    }
    let raw = decode_authored_source(&config.load)?;
    let doc = model::convert_authored_graph(raw)?;
    compile_decoded_conditional_graph_input(config, doc, tokenizer, workload_seed)
        .await
        .map_err(ConditionalGraphInputError::from)
}

async fn compile_decoded_conditional_graph_input(
    config: GraphInputConfig,
    doc: AuthoredGraphDoc,
    tokenizer: &dyn TextTokenizer,
    workload_seed: u64,
) -> Result<(GraphInputBundle, GraphRefusalSet), ConditionalError> {
    if doc.traces.is_empty() {
        return Err(ConditionalError::message(
            "conditional_graph source declares no traces",
        ));
    }

    // Compile every authored prompt once into one shared segment builder.
    let mut store = LayeredSegmentBuilder::new();
    let prompts = compile_prompts(&doc.graph, &mut store, tokenizer)?;

    let selected_count = match config.root_limit {
        Some(limit) => limit.min(doc.traces.len()),
        None => doc.traces.len(),
    };

    // Traces that prune to the same topology repeat the same structural and
    // prompt-program validation; share it across the fan-out. Each worker keeps
    // its own cache: the findings are a pure function of the lowered topology,
    // so where a trace is compiled cannot change what it emits.
    let selected: Vec<AuthoredTrace> = doc.traces.into_iter().take(selected_count).collect();
    let pool = fold_pool().filter(|_| {
        fold_parallel_enabled() && is_fan_out_worthwhile(selected.len(), doc.graph.nodes.len())
    });
    // A trace retained for inspection keeps a lone `graph-cycle` finding so
    // `graph validate` can report it structurally; that is exactly the case the
    // execution boundary must still refuse, so the bundle cannot claim an empty
    // refusal set. The engine-owned `static-channel-readiness-deadlock` code is
    // not part of this decision — the readiness analysis needs the engine's
    // `Scheduler` and this adapter lowers against `aiperf_core::model::graph`, so this
    // pass cannot see it. Engine placement independently analyzes readiness.
    let mut refusal_checked = true;
    // The emitted channel-spec map comes from the authored `state` block, so it
    // is the same for every trace: build it once and share the `Arc` across the
    // fan-out instead of rebuilding it per trace.
    let state_map = compile_state_map(&doc.graph.state);
    // The fan-out may finish traces after the first failing one, so the error is
    // selected in trace order: a load fails on the same trace with the same
    // message as the serial loop.
    let results = compile_traces(
        &doc.graph,
        selected,
        workload_seed,
        &prompts,
        pool,
        &state_map,
    );
    let mut programs = Vec::with_capacity(results.len());
    for result in results {
        let (program, checked) = result?;
        refusal_checked &= checked;
        programs.push(program);
    }

    let node_count = programs
        .iter()
        .map(|program| program.profiling.graph.llm_node_count())
        .sum();
    // Start the tokenizer's one-time encode-path preparation after the load,
    // mirroring the dataset builders: this load's interval never pays it, and a
    // later load in the same process takes the linear-time encode path.
    tokenizer.warm_encode_path();
    let bundle = GraphInputBundle {
        programs,
        segments: Arc::new(
            store
                .freeze()
                .map_err(|error| ConditionalError::message(error.to_string()))?,
        ),
        metadata: GraphInputMetadata {
            format: "conditional_graph".to_string(),
            root_count: selected_count,
            node_count,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let refusal_set = if refusal_checked {
        GraphRefusalSet::Empty
    } else {
        GraphRefusalSet::Unchecked
    };
    Ok((bundle, refusal_set))
}

/// Widest the per-trace fan-out ever runs.
///
/// The fan-out has at most one item per trace and each item is a short,
/// allocation-heavy fold; beyond a handful of workers the pass is limited by
/// memory rather than cores, and every extra worker is a thread this load pays
/// to spawn.
const FOLD_MAX_THREADS: usize = 8;

/// Per-trace work below which the fan-out costs more than it saves.
///
/// One trace of a graph this size is a few microseconds of resolve, fold, and
/// validation; a fan-out dispatch is tens of microseconds. The product of trace
/// count and node count stands in for that work, and the floor is deliberately
/// conservative: a graph under it stays on the serial path, which produces
/// exactly the same programs.
const FOLD_MIN_TRACE_NODES: usize = 256;

/// Workers for the per-trace fan-out, or `None` when this host cannot run one.
///
/// A dedicated pool, not rayon's global one: the global pool is shared with the
/// tokenizer's batch encode, which deliberately keeps its first use off the
/// first build, and a load-time fan-out must not force that spawn early. The
/// pool is built once per process and reused by every later load.
fn fold_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = cpus.min(FOLD_MAX_THREADS);
        if threads < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-graph-fold-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Whether the per-trace fan-out is enabled for this process.
///
/// An unset or unparseable value keeps the default (enabled); the switch exists
/// so one binary can run both the serial and the fanned-out loop.
fn fold_parallel_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(
        || match aiperf_core::env::read_raw(CONDITIONAL_FOLD_PARALLEL) {
            Ok(Some(value)) => aiperf_core::env::parse_python_bool(
                CONDITIONAL_FOLD_PARALLEL,
                &value,
                aiperf_core::env::BoolValueRedaction::Expose,
            )
            .unwrap_or(DEFAULT_CONDITIONAL_FOLD_PARALLEL),
            Ok(None) | Err(_) => DEFAULT_CONDITIONAL_FOLD_PARALLEL,
        },
    )
}

/// Whether this load has enough per-trace work to pay for a fan-out.
fn is_fan_out_worthwhile(trace_count: usize, node_count: usize) -> bool {
    trace_count >= 2 && trace_count.saturating_mul(node_count) >= FOLD_MIN_TRACE_NODES
}

/// Compile every selected trace, in order, on `pool` or serially.
///
/// Order is the contract: the returned vector is indexed by trace position, so
/// the caller can select the first failure in trace order regardless of which
/// worker finished first. A `None` pool is the serial path and produces exactly
/// the same programs. Each entry carries the trace's own
/// [`FoldedTrace::refusal_checked`] flag; the caller ANDs them into the bundle's
/// refusal-set declaration.
fn compile_traces(
    graph: &AuthoredGraph,
    selected: Vec<AuthoredTrace>,
    workload_seed: u64,
    prompts: &CompiledPrompts,
    pool: Option<&rayon::ThreadPool>,
    state_map: &Arc<BTreeMap<String, ChannelSpec>>,
) -> Vec<Result<(GraphTraceProgram, bool), ConditionalError>> {
    match pool {
        Some(pool) => pool.install(|| {
            selected
                .into_par_iter()
                .map_init(StructuralValidationCache::default, |cache, trace| {
                    compile_trace(graph, trace, workload_seed, prompts, cache, state_map)
                })
                .collect()
        }),
        None => {
            let mut validation_cache = StructuralValidationCache::default();
            selected
                .into_iter()
                .map(|trace| {
                    compile_trace(
                        graph,
                        trace,
                        workload_seed,
                        prompts,
                        &mut validation_cache,
                        state_map,
                    )
                })
                .collect()
        }
    }
}

/// Resolve, prune, fold, and emit one trace's flat graph program.
///
/// Pure in `(graph, trace, workload_seed, prompts)`: the only state it mutates
/// is the caller's validation cache, whose contents are a function of the
/// lowered topology alone. That is what lets the fan-out run traces in any
/// order and still emit the serial loop's programs. The trace is consumed so its
/// recorded replay payloads and seeded channel state move into the emitted plan
/// instead of being duplicated.
fn compile_trace(
    graph: &AuthoredGraph,
    trace: AuthoredTrace,
    workload_seed: u64,
    prompts: &CompiledPrompts,
    validation_cache: &mut StructuralValidationCache,
    state_map: &Arc<BTreeMap<String, ChannelSpec>>,
) -> Result<(GraphTraceProgram, bool), ConditionalError> {
    let taken = resolve_and_prune(graph, &trace, workload_seed)?;
    let arrival_offset_ns = trace
        .arrival_time
        .map(|seconds| (seconds * 1_000_000_000.0) as i64);
    let trace_id = trace.id.clone();
    let folded = fold_replay_and_emit(
        &taken,
        trace,
        &graph.state,
        Arc::clone(state_map),
        prompts,
        validation_cache,
    )?;
    let program = GraphTraceProgram::static_graph(GraphTracePlan {
        graph: folded.graph,
        trace: TraceRecord {
            graph_ref: Some(trace_id.clone()),
            id: trace_id,
            initial_state: folded.initial_state,
        },
        arrival_offset_ns,
    });
    Ok((program, folded.refusal_checked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::DatasetSource;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use std::collections::BTreeSet;
    use std::error::Error;

    // A shopping-agent diamond: START fans to `route` (shopping/non_shopping) and
    // `safety` (safe/unsafe). The shopping path chains an LLM planner through two
    // recorded replay nodes to a terminal summarizer; the unsafe path adds a
    // redirect. Three traces pin the three branch combinations.
    const FIXTURE: &str = r#"
graph:
  state:
    messages:      {type: messages, reducer: add_messages}
    intent:        {type: text}
    plan:          {type: text}
    raw_results:   {type: json}
    brand_cands:   {type: text}
    brand_mapping: {type: text}
    preprocessed:  {type: text}
    summary:       {type: text}
    safety:        {type: text}
    redirect:      {type: text}
  nodes:
    route:     {node_type: llm, prompt: [{role: system, content: "Classify."}, "@messages"], output: intent, streaming: false}
    plan:      {node_type: llm, prompt: [{role: system, content: "Plan."}], output: plan}
    tool_exec: {node_type: replay, outputs: [raw_results, brand_cands], duration_ms: 80}
    brandmap:  {node_type: llm, prompt: [{role: user, content: ["@brand_cands"]}], output: brand_mapping}
    preprocess: {node_type: replay, outputs: [preprocessed], duration_ms: 5}
    summarize: {node_type: llm, prompt: [{role: user, content: ["@preprocessed"]}], output: summary, terminal_for_user: true}
    safety:    {node_type: llm, prompt: [{role: system, content: "Safe?"}], output: safety, streaming: false}
    redirect:  {node_type: llm, prompt: [{role: system, content: "Redirect."}], output: redirect, terminal_for_user: true}
  edges:
    - {source: START, target: route}
    - {source: START, target: safety}
    - {source: route, branches: {shopping: plan, non_shopping: END}}
    - {source: plan, target: tool_exec}
    - {source: tool_exec, target: brandmap}
    - {source: brandmap, target: preprocess}
    - {source: preprocess, target: summarize}
    - {source: safety, branches: {safe: END, unsafe: redirect}}
traces:
  - id: t-shopping
    selected_branches: {route: shopping, safety: safe}
    initial_state: {messages: []}
    replay_outputs:
      tool_exec: {raw_results: [], brand_cands: "Nike, Adidas"}
      preprocess: {preprocessed: "Top hits"}
  - id: t-non-shopping
    selected_branches: {route: non_shopping, safety: safe}
    initial_state: {messages: []}
  - id: t-unsafe
    selected_branches: {route: shopping, safety: unsafe}
    initial_state: {messages: []}
    replay_outputs:
      tool_exec: {raw_results: [], brand_cands: "Nike, Adidas"}
      preprocess: {preprocessed: "Top hits"}
"#;

    async fn compile() -> GraphInputBundle {
        let config = GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(FIXTURE.as_bytes().to_vec().into())),
            root_limit: None,
        };
        compile_conditional_graph_input(config, &TiktokenTokenizer::builtin(), 0)
            .await
            .unwrap()
    }

    fn config(source: &[u8]) -> GraphInputConfig {
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(source.to_vec().into())),
            root_limit: None,
        }
    }

    #[tokio::test]
    async fn a_cleanly_validated_source_publishes_an_empty_refusal_set() {
        let (bundle, refusal_set) = compile_conditional_graph_input_classified(
            config(FIXTURE.as_bytes()),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .expect("the diamond fixture lowers");
        assert_eq!(refusal_set, GraphRefusalSet::Empty);
        // The declaration is only sound because the gate would have agreed.
        assert!(aiperf_core::model::graph::input::validate_lowered_bundle(bundle).is_ok());
    }

    #[tokio::test]
    async fn an_inspection_retained_cycle_publishes_an_unchecked_refusal_set() {
        let source = br#"
graph:
  state: {a: {type: text}, b: {type: text}}
  nodes:
    a: {node_type: llm, prompt: [a], output: a}
    b: {node_type: llm, prompt: [b], output: b}
  edges:
    - {source: START, target: a}
    - {source: a, target: b}
    - {source: b, target: a}
traces: [{id: cycle}]
"#;
        let (bundle, refusal_set) = compile_conditional_graph_input_classified(
            config(source),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .expect("inspection lowering retains the selected cycle");
        assert_eq!(
            refusal_set,
            GraphRefusalSet::Unchecked,
            "a retained cycle must leave the boundary pass in place"
        );
        let Err(error) = aiperf_core::model::graph::input::validate_lowered_bundle(bundle) else {
            panic!("the retained cycle must still be refused at the boundary");
        };
        assert!(error.to_string().contains("graph-cycle"));
    }

    /// The adapter's own pass cannot see the engine-owned readiness code, so a
    /// lowered graph whose only defect is a channel-readiness deadlock publishes
    /// `Empty` — the refusal set it *did* compute (cycle / non-finite /
    /// out-of-range) really is empty.
    ///
    /// This pins the adapter's side of the layer boundary: the readiness
    /// analysis needs the engine's `Scheduler`, which this crate cannot reach,
    /// and the boundary's model-level gate does not refuse the graph either.
    /// Engine placement independently refuses a complete static plan when no
    /// node can fire; a partial block with a fireable node can still be
    /// admitted. If this adapter or the model-level gate changes, this test
    /// fails and the record must move with it.
    #[tokio::test]
    async fn a_channel_readiness_deadlock_is_not_the_adapters_finding() {
        // Every node is individually fireable and the edge graph is acyclic:
        // `reader` gates on `produced`, which `producer` writes, and the only
        // path to `producer` runs through `reader`. The model-level validators
        // see nothing; only the engine's static readiness analysis does.
        let source = br#"
graph:
  state: {produced: {type: text}, done: {type: text}}
  nodes:
    reader: {node_type: llm, prompt: [read], output: done, inputs: [{channel: produced, count: 1}]}
    producer: {node_type: llm, prompt: [write], output: produced}
  edges:
    - {source: START, target: reader}
    - {source: reader, target: producer}
traces: [{id: readiness-deadlock}]
"#;
        let (bundle, refusal_set) = compile_conditional_graph_input_classified(
            config(source),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .expect("the model-level pass admits this graph");
        assert_eq!(
            refusal_set,
            GraphRefusalSet::Empty,
            "the codes this adapter computes really are absent"
        );
        // The boundary's own model-level gate admits it too. Engine placement,
        // not this adapter's refusal set, owns the cannot-fire refusal.
        assert!(aiperf_core::model::graph::input::validate_lowered_bundle(bundle).is_ok());
    }

    #[tokio::test]
    async fn selected_conditional_cycle_is_rejected_by_execution_finalization() {
        let source = br#"
graph:
  state: {a: {type: text}, b: {type: text}}
  nodes:
    a: {node_type: llm, prompt: [a], output: a}
    b: {node_type: llm, prompt: [b], output: b}
  edges:
    - {source: START, target: a}
    - {source: a, target: b}
    - {source: b, target: a}
traces: [{id: cycle}]
"#;
        let bundle =
            compile_conditional_graph_input(config(source), &TiktokenTokenizer::builtin(), 0)
                .await
                .expect("inspection lowering retains the selected cycle");
        let Err(error) = aiperf_core::model::graph::input::validate_lowered_bundle(bundle) else {
            panic!("selected cycle must not leave execution finalization");
        };
        assert!(error.to_string().contains("graph-cycle"));
    }

    #[tokio::test]
    async fn structural_validation_cache_does_not_mask_a_cyclic_trace() {
        // Both traces fire the same two nodes and emit the same edge count; only
        // the last edge endpoint differs, closing a cycle in the second trace.
        let source = br#"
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
        let bundle =
            compile_conditional_graph_input(config(source), &TiktokenTokenizer::builtin(), 0)
                .await
                .expect("inspection lowering retains the selected cycle");
        let nodes = nodes_of(&bundle, "acyclic");
        assert_eq!(nodes, nodes_of(&bundle, "cyclic"));
        let Err(error) = aiperf_core::model::graph::input::validate_lowered_bundle(bundle) else {
            panic!("the cyclic trace must not reuse the acyclic topology's findings");
        };
        assert!(error.to_string().contains("graph-cycle"));
    }

    #[tokio::test]
    async fn classified_error_compatibility_preserves_yaml_decode_source() {
        let error = compile_conditional_graph_input_classified(
            config(b"traces: ["),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await;
        let Err(error) = error else {
            panic!("malformed YAML must fail decoding");
        };

        assert!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<serde_yaml::Error>())
                .is_some()
        );
    }

    #[tokio::test]
    async fn duplicate_node_ids_are_a_classified_decode_failure() {
        // A repeated id in `graph.nodes` is refused by the streaming visitor
        // while the document is still being decoded, so the failure is the
        // decoder's, not a semantic refusal about a document that decoded.
        // `parse_authored_graph` stringifies the YAML error into
        // `ConditionalError`, which cannot tell these apart; the classified
        // entry point is what the engine and the CLI classify on.
        let error = compile_conditional_graph_input_classified(
            config(
                br#"
graph:
  nodes:
    a: {prompt: [first], output: out}
    a: {prompt: [second], output: out}
traces: [{id: t}]
"#,
            ),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await;

        let error = match error {
            Err(ConditionalGraphInputError::Decode(error)) => error,
            Err(other) => panic!("a duplicate node id must be a decode failure, got {other:?}"),
            Ok(_) => panic!("a duplicate node id must not compile"),
        };
        assert!(
            error.to_string().contains("duplicate node id \"a\""),
            "the diagnostic names the duplicate: {error}"
        );
    }

    #[tokio::test]
    async fn duplicate_channel_and_branch_ids_are_a_classified_decode_failure() {
        // Every identity map in the authored document shares the same
        // duplicate-rejecting visitor, so a repeated channel or branch id is
        // the decoder's failure with the same classification as a node id.
        for (source, expected) in [
            (
                br#"
graph:
  state:
    a: {type: text}
    a: {type: json}
traces: [{id: t}]
"#
                .as_slice(),
                "duplicate channel id \"a\"",
            ),
            (
                br#"
graph:
  nodes:
    a: {prompt: [first], output: out}
    b: {prompt: [second], output: out}
  edges:
    - {source: START, branches: {shopping: a, shopping: b}}
traces: [{id: t}]
"#
                .as_slice(),
                "duplicate branch id \"shopping\"",
            ),
        ] {
            let error = compile_conditional_graph_input_classified(
                config(source),
                &TiktokenTokenizer::builtin(),
                0,
            )
            .await;

            let error = match error {
                Err(ConditionalGraphInputError::Decode(error)) => error,
                Err(other) => {
                    panic!("a duplicate id must be a decode failure, got {other:?}")
                }
                Ok(_) => panic!("a duplicate id must not compile"),
            };
            assert!(
                error.to_string().contains(expected),
                "the diagnostic names the duplicate: {error}"
            );
        }
    }

    #[tokio::test]
    async fn classified_error_compatibility_keeps_semantic_failure_out_of_yaml_chain() {
        let error = compile_conditional_graph_input_classified(
            config(
                br#"
graph:
  state:
    result: {type: text, reducer: unsupported}
  nodes: {}
  edges: []
traces: []
"#,
            ),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await;
        let Err(error) = error else {
            panic!("unsupported reducer must fail conversion");
        };

        assert!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<serde_yaml::Error>())
                .is_none()
        );
    }

    fn nodes_of(bundle: &GraphInputBundle, trace_id: &str) -> BTreeSet<String> {
        bundle
            .programs
            .iter()
            .find(|program| program.profiling.trace.id == trace_id)
            .unwrap()
            .profiling
            .graph
            .nodes
            .keys()
            .cloned()
            .collect()
    }

    /// Compile `source`'s traces both ways and require identical output.
    ///
    /// The emitted plan is compared as its serialized bytes: `GraphTracePlan`
    /// is the artifact the engine consumes, and every map in it is ordered, so
    /// byte equality is the strongest statement of equivalence available here.
    fn assert_fan_out_matches_serial(source: &str, workload_seed: u64) {
        let doc = parse_authored_graph(source.as_bytes()).expect("parse the fan-out fixture");
        let tokenizer = TiktokenTokenizer::builtin();
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile prompts");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("fan-out pool");

        let state_map = compile_state_map(&doc.graph.state);
        let serial = compile_traces(
            &doc.graph,
            doc.traces.clone(),
            workload_seed,
            &prompts,
            None,
            &state_map,
        );
        let parallel = compile_traces(
            &doc.graph,
            doc.traces.clone(),
            workload_seed,
            &prompts,
            Some(&pool),
            &state_map,
        );
        assert_eq!(serial.len(), parallel.len());
        assert!(
            !serial.is_empty(),
            "the fixture must select at least one trace"
        );
        for (index, (serial, parallel)) in serial.iter().zip(parallel.iter()).enumerate() {
            match (serial, parallel) {
                (Ok((serial, serial_checked)), Ok((parallel, parallel_checked))) => {
                    assert_eq!(
                        serial_checked, parallel_checked,
                        "trace {index} reports a different refusal-check flag"
                    );
                    let serial = serde_json::to_vec(&serial.profiling).expect("serialize");
                    let parallel = serde_json::to_vec(&parallel.profiling).expect("serialize");
                    assert_eq!(serial, parallel, "trace {index} differs between paths");
                }
                (Err(serial), Err(parallel)) => assert_eq!(
                    serial.to_string(),
                    parallel.to_string(),
                    "trace {index} reports a different error"
                ),
                (Ok(_), Err(error)) => {
                    panic!("fan-out failed trace {index} that the serial loop emitted: {error}")
                }
                (Err(error), Ok(_)) => {
                    panic!("fan-out emitted trace {index} that the serial loop rejected: {error}")
                }
            }
        }
    }

    #[test]
    fn fan_out_emits_the_serial_loops_programs() {
        // Three traces over two conditional edges, so the fixture prunes to
        // three distinct topologies and the per-worker validation caches are
        // exercised on both a hit and a miss.
        assert_fan_out_matches_serial(FIXTURE, 0);
        // A weighted trace resolves through the seeded sampler, which is the
        // only per-trace input the fan-out could reorder.
        assert_fan_out_matches_serial(FIXTURE, 0x5eed);
    }

    #[test]
    fn fan_out_reports_the_serial_loops_first_error_in_trace_order() {
        // The middle trace pins a branch key that does not exist; the serial
        // loop stops there, and the fan-out must report that same trace even
        // though a later trace fails too.
        let source = FIXTURE
            .replace(
                "route: non_shopping, safety: safe",
                "route: bogus, safety: safe",
            )
            .replace(
                "route: shopping, safety: unsafe",
                "route: also_bogus, safety: unsafe",
            );
        assert_fan_out_matches_serial(&source, 0);
    }

    #[tokio::test]
    async fn static_channel_readiness_preserves_authored_inputs_through_lowering() {
        let bundle = compile_conditional_graph_input(
            config(
                br#"
graph:
  state:
    produced: {type: messages, reducer: add_messages}
    done: {type: messages, reducer: add_messages}
  nodes:
    producer:
      node_type: llm
      prompt: ["producer"]
      output: produced
    reader:
      node_type: llm
      prompt: ["reader"]
      output: done
      inputs: [{channel: produced, count: 1}]
  edges:
    - {source: START, target: producer}
    - {source: producer, target: reader}
traces:
  - id: authored-inputs
"#,
            ),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .expect("authored channel inputs lower successfully");

        let node = bundle.programs[0]
            .profiling
            .graph
            .nodes
            .get("reader")
            .expect("reader node");
        assert_eq!(node.input_requirements().len(), 1);
        assert_eq!(node.input_requirements()[0].channel, "produced");
        assert_eq!(node.input_requirements()[0].count.as_int(), Some(1));
    }

    #[tokio::test]
    async fn replay_inputs_are_rejected_before_folding() {
        let result = compile_conditional_graph_input(
            config(
                br#"
graph:
  state:
    produced: {type: messages, reducer: add_messages}
  nodes:
    replay:
      node_type: replay
      outputs: [produced]
      inputs: [{channel: produced, count: 1}]
  edges:
    - {source: START, target: replay}
traces:
  - id: replay-inputs
    replay_outputs: {replay: {produced: []}}
"#,
            ),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await;
        let Err(error) = result else {
            panic!("replay inputs must not be silently dropped by folding")
        };

        assert!(error.to_string().contains("replay") && error.to_string().contains("inputs"));
    }

    #[tokio::test]
    async fn compiles_each_branch_to_its_pruned_flat_graph() {
        let bundle = compile().await;
        assert_eq!(bundle.metadata.format, "conditional_graph");
        assert_eq!(bundle.programs.len(), 3);

        // shopping: route/plan/brandmap/summarize + safety (tool_exec/preprocess folded out).
        assert_eq!(
            nodes_of(&bundle, "t-shopping"),
            ["brandmap", "plan", "route", "safety", "summarize"]
                .into_iter()
                .map(String::from)
                .collect()
        );
        // non_shopping: only route + safety fire.
        assert_eq!(
            nodes_of(&bundle, "t-non-shopping"),
            ["route", "safety"].into_iter().map(String::from).collect()
        );
        // unsafe: shopping path + redirect (dual terminal).
        assert_eq!(
            nodes_of(&bundle, "t-unsafe"),
            [
                "brandmap",
                "plan",
                "redirect",
                "route",
                "safety",
                "summarize"
            ]
            .into_iter()
            .map(String::from)
            .collect()
        );

        // Replay outputs fold into the shopping trace's seeded channel state.
        let shopping = bundle
            .programs
            .iter()
            .find(|program| program.profiling.trace.id == "t-shopping")
            .unwrap();
        assert!(
            shopping
                .profiling
                .trace
                .initial_state
                .contains_key("brand_cands")
        );
        assert!(
            shopping
                .profiling
                .trace
                .initial_state
                .contains_key("preprocessed")
        );
    }

    /// Render the error chain the way a chain-walking consumer does — the CLI's
    /// console `reason:` line is `successors(error.source(), ..).map(Display)`.
    fn rendered_chain(error: &dyn Error) -> Vec<String> {
        let mut rendered = vec![error.to_string()];
        let mut current = error.source();
        while let Some(cause) = current {
            rendered.push(cause.to_string());
            current = cause.source();
        }
        rendered
    }

    /// The wrapper's `Display` and its retained cause must not render the same
    /// sentence: the console reason joins every link, so a transparent wrapper
    /// printed each conditional-graph refusal twice and the bounded reason lost
    /// half its length to the repetition.
    #[tokio::test]
    async fn input_error_does_not_repeat_its_cause_in_the_rendered_chain() {
        // A lowering refusal (the `Conditional` variant).
        let error = compile_conditional_graph_input_classified(
            config(
                br#"
graph:
  state: {out: {type: text}}
  nodes:
    a: {prompt: [x], output: undeclared_sink}
  edges:
    - {source: START, target: a}
    - {source: a, target: END}
traces: [{id: t}]
"#,
            ),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .err()
        .expect("undeclared output channel must fail lowering");
        let rendered = rendered_chain(&error);
        assert!(
            rendered.len() >= 2,
            "the cause stays in the chain: {rendered:?}"
        );
        for pair in rendered.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "no chain link may repeat its own cause: {rendered:?}"
            );
        }
        assert!(
            rendered
                .iter()
                .any(|link| link.contains("writes undeclared channel")),
            "the cause is still rendered exactly once: {rendered:?}"
        );

        // A decode refusal (the `Decode` variant).
        let error = compile_conditional_graph_input_classified(
            config(b"graph:\n  nodes: [unclosed\n"),
            &TiktokenTokenizer::builtin(),
            0,
        )
        .await
        .err()
        .expect("malformed YAML must fail decode");
        let rendered = rendered_chain(&error);
        for pair in rendered.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "no chain link may repeat its own cause: {rendered:?}"
            );
        }
    }

    // Adapter registration + end-to-end routing of `conditional_graph` through
    // the resolver is proven by the product e2e (`test_conditional_graph.rs`),
    // which drives the real `aiperf` binary. A unit
    // test of the resolver here would require compiling the `engine`-feature lib
    // test target.
}
