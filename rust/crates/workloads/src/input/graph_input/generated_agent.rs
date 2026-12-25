// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `generated_agent` graph-input adapter.
//!
//! The adapter reads an agent-loadgen schema-5 TOML profile, plans its seeded
//! top-level session trees with `crate::graph::generated_agent`, and lowers each
//! tree to one static graph program:
//!
//! - one `LlmNode` per planned request, in the tree's node ordinal order;
//! - one `StaticEdge d → n` per planned dependency, carrying the sampled
//!   `delay_after_dependencies_ms` as `delay_after_predecessor_us`, so a join
//!   fires at `max(finish(d)) + delay`;
//! - one chat message per planned segment, never merged and never `tool`;
//! - `max_tokens` = the planned output budget per node;
//! - lineage and theoretical-prefix metadata under the existing keys.
//!
//! Generated trees never pass through the recorded trie lowering: the trie's
//! timestamp passes cannot express a sampled causal delay. They use the
//! trie-independent `emit_node_inputs` entry instead.
//!
//! Inspection (`load`, `load_for_endpoint`) lowers every profile with a finite
//! tree count. Only execution (`load_for_endpoint_with_policy`) refuses the
//! profile shapes the run cannot execute, so `graph validate` and
//! `graph explain` keep working for every vendored profile.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use async_trait::async_trait;
use rand::RngCore;
use serde::Deserialize;
use serde_json::{Map, Value, value::RawValue};
use uuid::Uuid;

use super::{
    CacheBustTarget, GraphInputAdapter, GraphInputContext, GraphInputExecutionPolicy,
    LazyGraphRecipe, PreparedRunnerGraphInput, TStarWindow, note_local_path_source,
};
use crate::graph::generated_agent::{
    AgentContext, CompactionExpectedEffect, GeneratedSession, GeneratorConfig, HeaderDialect,
    HeaderInput, PlannedTree, ResolvedLoad, SaltMode, TreePlanner, canonical_execution_nonce,
    is_managed_header, parse_execution_nonce, render, stable_uuid,
};
use crate::graph::recorded_trace::content::{CorpusContentSynthesizer, RecordedContentSynthesizer};
use crate::graph::recorded_trace::trie::graph_plan;
use crate::graph::recorded_trace::{
    BlockHash, BlockTag, NodeEmissionInput, PromptCorpus, PromptInput, RecordedRequest,
    emit_node_inputs, intern_block_message,
};
use crate::input::dataset_input::PromptSelectionSpec;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::graph::driver::StreamStart;
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
use aiperf_core::model::graph::model::{
    AGENT_DEPENDENCIES_METADATA_KEY, AGENT_RECORD_METADATA_KEY, END_NODE_ID, ExecutableGraphNode,
    GraphRecord, GraphTraceProgram, PLANNED_ABORT_AFTER_MS_METADATA_KEY, START_NODE_ID, StaticEdge,
    TOKEN_IDS_HANDLE_METADATA_KEY,
};
use aiperf_core::model::graph::validate::validate;
use aiperf_core::model::metrics::ingest::AgentRecordFields;
use aiperf_core::rng::agent_loadgen_v1;
use aiperf_core::segment_store::catalog::SegmentCatalog;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;

use self::lazy_source::{LazyGeneratedAgentRecipe, LazyGeneratedAgentRecipeParts};

// The lazy planning engine and the source that drives it. A duration-bounded
// stream has no finite tree count, so nothing can be lowered up front: the
// phase runtime installs the source built from a `LazyGeneratedAgentRecipe`
// instead of the (empty) program list.
mod lazy;
pub(crate) mod lazy_source;
mod tokens;

use tokens::TokenContent;

/// The graph-format token this adapter serves.
const FORMAT: &str = "generated_agent";

/// The profile read bound: 1 MiB, refused beyond rather than truncated.
const MAX_PROFILE_BYTES: u64 = 1024 * 1024;

/// The profiling phase's run-identity suffix.
///
/// One load renders both plans, so the warmup set uses [`WARMUP_PHASE`] and
/// the two sets share no wire session ID.
const PROFILING_PHASE: &str = "profiling";

/// The warmup phase's run-identity suffix.
const WARMUP_PHASE: &str = "warmup";

/// The Dynamo session-final header, named as the oracle's replay requests send it.
const SESSION_FINAL_HEADER: &str = "x-dynamo-session-final";

/// Native adapter that plans and lowers an agent-loadgen profile.
#[derive(Debug)]
pub(super) struct GeneratedAgentRunnerGraphInputAdapter;

#[async_trait(?Send)]
impl GraphInputAdapter for GeneratedAgentRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        FORMAT
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        prepare(
            raw,
            context,
            LoadMode::Inspect,
            GraphInputExecutionPolicy::default(),
        )
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        prepare(raw, context, LoadMode::Run, policy)
    }
}

/// Whether a load inspects a profile or prepares it for execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadMode {
    /// `graph validate` / `graph explain`: every finite profile lowers.
    Inspect,
    /// `aiperf profile`: the run-shape refusals apply and the nonce is required.
    Run,
}

/// The authored file dataset, decoded strictly.
///
/// The refused keys are captured so the refusal can name them instead of
/// reporting a generic unknown field.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedAgentInput {
    #[serde(rename = "type")]
    input_type: String,
    format: String,
    #[serde(default)]
    path: Option<PathBuf>,
    #[serde(default = "super::default_sequential")]
    sampling: String,
    #[serde(default)]
    prompts: Option<PromptSelectionSpec>,
    #[serde(default)]
    options: Map<String, Value>,
    #[serde(default)]
    records: Option<Box<RawValue>>,
    #[serde(default)]
    entries: Option<Box<RawValue>>,
    #[serde(default)]
    random_seed: Option<Box<RawValue>>,
    #[serde(default)]
    osl: Option<Box<RawValue>>,
    #[serde(default)]
    cache_bust: Option<Box<RawValue>>,
    #[serde(default)]
    synthesis: Option<Box<RawValue>>,
}

impl GeneratedAgentInput {
    fn validate(&self) -> Result<&Path> {
        ensure!(
            self.input_type == "file",
            "generated_agent input type must be \"file\""
        );
        ensure!(
            self.format == FORMAT,
            "direct graph adapter {FORMAT:?} received dataset.format={:?}",
            self.format
        );
        ensure!(
            self.sampling.eq_ignore_ascii_case("sequential"),
            "generated_agent plans its own trees and requires sequential sampling"
        );
        let refused = [
            (
                "records",
                self.records.is_some(),
                "the profile is read from `path`",
            ),
            (
                "entries",
                self.entries.is_some(),
                "the profile's load section decides the tree count",
            ),
            (
                "random_seed",
                self.random_seed.is_some(),
                "the profile's `seed` is the plan root",
            ),
            (
                "osl",
                self.osl.is_some(),
                "the profile's output_tokens decide each node's budget",
            ),
            (
                "cache_bust",
                self.cache_bust.is_some(),
                "cache-bust targets are refused in both content modes; the salt keeps runs apart",
            ),
            (
                "synthesis",
                self.synthesis.is_some(),
                "recorded-trace synthesis, including cache-bust targets, does not apply",
            ),
        ];
        if let Some((key, _, reason)) = refused.iter().find(|(_, present, _)| *present) {
            bail!("generated_agent does not accept dataset.{key}: {reason}");
        }
        self.path
            .as_deref()
            .ok_or_else(|| anyhow!("generated_agent requires dataset.path naming a TOML profile"))
    }
}

/// The adapter-owned `dataset.options` keys.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedAgentOptions {
    #[serde(default)]
    harness_headers: HeaderDialect,
    #[serde(default)]
    dynamo_session_final: bool,
    #[serde(default)]
    salt: Option<String>,
    #[serde(default)]
    execution_nonce: Option<String>,
    /// `--agent-arrival-rate-scale`: multiplies an arrival schedule's rates. A
    /// streams profile carries no schedule, so the override is refused.
    #[serde(default)]
    arrival_rate_scale: Option<f64>,
    /// `--plan-fidelity-gate`: read by the run finalizer, not the adapter
    /// (`GraphDatasetPlan::plan_fidelity_gate`); accepted here so the
    /// strict option decode admits it.
    #[serde(default, rename = "plan_fidelity_gate")]
    _plan_fidelity_gate: bool,
}

/// How a node's prompt reaches the selected endpoint.
///
/// This is never authored: the endpoint's `requires_raw_token_ids` capability
/// selects it, so the endpoint type is the only switch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ContentMode {
    /// Per-segment chat messages built from the block labels; the dialect
    /// formats them.
    #[default]
    Text,
    /// Exact token IDs on a typed per-node handle, with the oracle's
    /// placeholder messages; the token-native dialect splices the IDs.
    TokenIds,
}

impl ContentMode {
    /// The mode a run selects from its endpoint's raw-token capability.
    ///
    /// Inspection has no endpoint and plans the text-shaped graph.
    fn for_policy(policy: GraphInputExecutionPolicy) -> Self {
        if policy.endpoint_requires_raw_token_ids {
            Self::TokenIds
        } else {
            Self::Text
        }
    }
}

/// Everything one load resolves before lowering any tree.
#[derive(Clone)]
struct LoweringSettings {
    suppress_preparation_timing: bool,
    block_size: usize,
    shared_prefix_blocks: usize,
    shared_chain: HashSet<u64>,
    salt: u64,
    dialect: HeaderDialect,
    dynamo_session_final: bool,
    run_identity: String,
}

fn prepare(
    raw: &RawValue,
    context: &GraphInputContext<'_>,
    mode: LoadMode,
    policy: GraphInputExecutionPolicy,
) -> Result<PreparedRunnerGraphInput> {
    let input: GeneratedAgentInput =
        serde_json::from_str(raw.get()).context("decoding direct generated_agent graph input")?;
    let path = input.validate()?;
    let options: GeneratedAgentOptions =
        serde_json::from_value(Value::Object(input.options.clone()))
            .context("decoding generated_agent dataset.options")?;
    let content_mode = ContentMode::for_policy(policy);
    let salt_mode =
        SaltMode::parse(options.salt.as_deref()).context("generated_agent dataset.options.salt")?;
    let nonce = match (&options.execution_nonce, mode) {
        (Some(nonce), _) => parse_execution_nonce(nonce)
            .context("generated_agent dataset.options.execution_nonce")?,
        // Inspection renders a deterministic plan with the nil identity.
        (None, LoadMode::Inspect) => Uuid::nil(),
        (None, LoadMode::Run) => bail!(
            "generated_agent run is missing dataset.options.execution_nonce; the native parent \
             mints it when it builds the execution request"
        ),
    };
    let corpus = PromptCorpus::parse(
        input
            .prompts
            .as_ref()
            .and_then(|prompts| prompts.corpus.as_deref())
            .unwrap_or("coding"),
    )?;

    let planner = load_generated_agent_planner(
        path,
        options.arrival_rate_scale,
        policy.source_paced_concurrency,
    )?;
    // The profile is a local TOML file; `validate` refuses an inline/entried
    // source, so this is the one input identity this adapter reads. The seed is
    // the profile's own plan root: this adapter deliberately ignores the run
    // seed, so reporting the run seed here would name a seed the load never
    // composed with.
    note_local_path_source(context, path, Some(planner.config().seed));

    let salt = salt_mode.salt(nonce);
    // Identity derives from the canonical spelling, never the authored text, so
    // any spelling of a nonce replays the same session ids.
    let nonce = canonical_execution_nonce(nonce);
    // The run seed is ignored: content is a further oracle-style stream of the
    // profile seed, so the same profile synthesizes the same content.
    let content_seed = agent_loadgen_v1(planner.config().seed, "content").next_u64();

    // A duration-bounded stream has no finite tree count, so nothing
    // can be lowered up front. Execution carries a plan-on-demand recipe
    // instead, and the phase runtime installs the lazy source built from it.
    // Inspection keeps the eager path's refusal: `graph validate` and
    // `graph explain` need a finite plan to render.
    if matches!(mode, LoadMode::Run) && planner.tree_count().is_none() {
        let load = planner.config().load.clone();
        return prepare_lazy_stream(
            planner,
            &load,
            corpus,
            content_seed,
            salt,
            content_mode,
            &options,
            &nonce,
            context.tokenizer,
            policy.suppress_preparation_timing,
        );
    }
    let tree_count = planner.tree_count().ok_or_else(|| {
        anyhow!(
            "generated_agent needs a finite tree count: set load.num_sessions (a duration-bounded \
             stream plans its trees lazily, which this source does not lower)"
        )
    })?;

    let config = planner.config();
    let owned = CorpusContentSynthesizer::build_owned(context.tokenizer, corpus, content_seed)?;
    let mut text_content = owned.as_synthesizer();
    // Token mode derives exact IDs from the salted labels itself; the labels
    // the trie sees stay unsalted so its bookkeeping is mode-independent.
    let mut token_content = match content_mode {
        ContentMode::Text => None,
        ContentMode::TokenIds => {
            let built = TokenContent::build(
                context.tokenizer,
                config.block_size,
                salt,
                planner.shared_prefix_blocks(),
            )?;
            built.log_manifest(salt)?;
            Some(built)
        }
    };
    let mut store = LayeredSegmentBuilder::new();
    let settings = LoweringSettings {
        suppress_preparation_timing: policy.suppress_preparation_timing,
        block_size: config.block_size,
        shared_prefix_blocks: planner.shared_prefix_blocks(),
        shared_chain: prefix_chain(planner.shared_prefix()).into_iter().collect(),
        salt,
        dialect: options.harness_headers,
        dynamo_session_final: options.dynamo_session_final,
        run_identity: format!("{nonce}:{PROFILING_PHASE}"),
    };
    // Warmup renders the same headers under its own phase identity, so a
    // warmup tree's wire session IDs collide with no profiling tree's.
    let warmup_settings = LoweringSettings {
        run_identity: format!("{nonce}:{WARMUP_PHASE}"),
        ..settings.clone()
    };

    // A worker group plans only its share: streams by stream slot,
    // arrivals by tree index. Trace ids and arrival offsets stay global, and
    // content is a pure function of each block hash, so an owned tree lowers
    // byte-identically to the same tree in a one-group run. Inspection always
    // renders the whole plan.
    let partition = match mode {
        LoadMode::Run => ModuloWorkerGroupPartition::from_env(),
        LoadMode::Inspect => None,
    };
    // A group that would own no tree is refused before anything is planned.
    let (group, groups) = owned_worker_group_share(&planner, partition)?;
    // Plan the whole run before lowering anything: the eager bounds
    // (`Limits::eager_nodes` planned nodes and `Limits::eager_stored_tokens`
    // stored unique prompt tokens, both owned by the planner) are run-wide, so
    // every worker group checks them over every tree, not just its own share,
    // and an over-budget profile fails before any content is synthesized or any
    // request is sent. One load produces both the warmup and the profiling
    // plans: warmup tree `i` is
    // planned at tree index `2^40 + i`, so it shares no repository, session or
    // history label with the profiling tree of the same ordinal. The warmup
    // set is planned only when the run has a warmup phase to select it: with
    // no such phase those trees would never run, yet they would still consume
    // the run-wide eager budget and be counted as planned roots.
    let planned = planner
        .plan_all_with_warmup(policy.has_warmup_phase)
        .context("planning the generated_agent run")?;
    // Closed-loop stream facts every root carries; per-tree fields are filled
    // below. Arrival schedules start each tree at its own planned offset.
    let stream_pacing = match &config.load {
        ResolvedLoad::Streams {
            concurrent_sessions,
            startup_interval_ms,
            duration_minutes,
            ..
        } => Some(StreamStart {
            tree_index: 0,
            concurrent_streams: *concurrent_sessions as u64,
            startup_interval_ms: *startup_interval_ms,
            restart_delay_ms: 0,
            start_deadline_ms: duration_minutes.map(minutes_to_ms).transpose()?,
            anchor_node_id: String::new(),
        }),
        ResolvedLoad::Arrivals { .. } => None,
    };
    let mut profiling = Vec::with_capacity(tree_count.div_ceil(groups));
    let mut warmup = Vec::with_capacity(tree_count.div_ceil(groups));
    let mut max_budget = 1_usize;
    for (is_warmup, plans) in [(false, planned.profiling), (true, planned.warmup)] {
        let settings = if is_warmup {
            &warmup_settings
        } else {
            &settings
        };
        // A warmup phase is bounded by its own request or session count or its
        // own duration, never by the profile's stream duration, so its roots
        // carry no start deadline. Warmup tree `i` keeps the profiling stream
        // slot `i mod concurrent_sessions` for admission; its own recorded slot
        // `(2^40 + i) mod concurrent_sessions` is metadata only.
        //
        // Borrow the outer `stream_pacing` rather than moving it: this `let`
        // shadows it inside the loop body, so a move would leave the second
        // phase iterating over a moved value.
        let stream_pacing = stream_pacing.as_ref().map(|stream| StreamStart {
            start_deadline_ms: if is_warmup {
                None
            } else {
                stream.start_deadline_ms
            },
            ..stream.clone()
        });
        let target = if is_warmup {
            &mut warmup
        } else {
            &mut profiling
        };
        for (index, plan) in plans
            .into_iter()
            .enumerate()
            .filter(|(index, _)| planner.worker_group_owns(*index, group, groups))
        {
            let tree = plan.tree;
            for node in tree.nodes.iter() {
                max_budget = max_budget.max(node.output_budget_tokens as usize);
            }
            let content = match token_content.as_mut() {
                Some(tokens) => LoweringContent::Tokens(tokens),
                None => LoweringContent::Text(&mut text_content),
            };
            let graph = lower_tree(&tree, settings, content, &mut store)
                .with_context(|| format!("lowering generated_agent tree {}", tree.index))?;
            let mut plan = graph_plan(graph, trace_id(tree.index));
            plan.trace.graph_ref = Some(plan.trace.id.clone());
            plan.arrival_offset_ns = tree
                .top_level_arrival_ms
                .map(|ms| ms_to_ns(ms, "arrival_ms"))
                .transpose()?;
            let mut program = GraphTraceProgram::static_graph(plan);
            if is_warmup {
                program.driver = program.driver.with_warmup_phase();
            }
            if let Some(stream) = stream_pacing.as_ref() {
                let anchor = tree.nodes.get(tree.root_final).ok_or_else(|| {
                    anyhow!(
                        "generated_agent tree {} names no root-session final node",
                        tree.index
                    )
                })?;
                program.driver = program.driver.with_stream_start(StreamStart {
                    tree_index: index as u64,
                    restart_delay_ms: tree.restart_delay_ms,
                    anchor_node_id: anchor.node_id.clone(),
                    ..stream.clone()
                });
            }
            target.push(program);
        }
    }
    ensure!(
        !profiling.is_empty(),
        "generated_agent profile plans no trees"
    );
    let mut programs = profiling;
    programs.extend(warmup);
    let metadata = GraphInputMetadata {
        format: FORMAT.into(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts: Vec::new(),
    };
    Ok(PreparedRunnerGraphInput {
        bundle: GraphInputBundle {
            programs,
            segments: Arc::new(store.freeze()?),
            metadata,
            concurrent_windows: None,
        },
        remote_provenance: None,
        random_seed: None,
        // Every node carries its planned budget; the fallback is never used.
        default_output_tokens: max_budget,
        // A finite planned tree set is never recycled.
        allow_dataset_wrap: false,
        t_star_window: TStarWindow::default(),
        cache_bust_target: CacheBustTarget::None,
        cache_bust_media_uuids: false,
        recorded_agent_manifest_digest: None,
        catalog: None,
        lazy_recipe: None,
        // `generated_agent` lowers its own trees without a refusal-set pass.
        refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
    })
}

/// Build the plan-on-demand recipe for a duration-bounded stream.
///
/// A duration-bounded stream's tree count is not known until the clock says the
/// run is over, so nothing can be lowered up front. This returns a bundle with
/// no programs and a [`LazyGeneratedAgentRecipe`]; the phase runtime installs
/// the source built from that recipe, which plans, lowers and releases one tree
/// at a time under the lookahead window.
///
/// The run's growable [`SegmentCatalog`] is created here and shared with the
/// executor, so a worker reads exactly the layers the source publishes. Its
/// base layer — the shared system and tool-catalog message — is sealed before
/// any tree is lowered and is never removed.
// Every argument is one resolved fact the recipe needs and none is derivable
// from another, so a parameter struct would only move the list, not shorten it.
#[allow(clippy::too_many_arguments)]
fn prepare_lazy_stream(
    planner: TreePlanner,
    load: &ResolvedLoad,
    corpus: PromptCorpus,
    content_seed: u64,
    salt: u64,
    content_mode: ContentMode,
    options: &GeneratedAgentOptions,
    nonce: &str,
    tokenizer: &dyn TextTokenizer,
    suppress_preparation_timing: bool,
) -> Result<PreparedRunnerGraphInput> {
    let ResolvedLoad::Streams {
        num_sessions: None,
        concurrent_sessions,
        startup_interval_ms,
        duration_minutes,
        ..
    } = load
    else {
        bail!(
            "generated_agent has no finite tree count for a load that is not a \
             duration-bounded stream; set load.num_sessions"
        );
    };
    let concurrent_sessions = (*concurrent_sessions).max(1);
    // A worker group owns the stream slots whose global number falls in its
    // modulo residue; a group that owns none would silently run
    // nothing, so it is refused here as the eager path refuses it.
    let (group, groups) =
        owned_worker_group_share(&planner, ModuloWorkerGroupPartition::from_env())?;

    let catalog = SegmentCatalog::new();
    // The system prompt and the tool catalog form the one `system` message every
    // tree opens with, and no tree owns it. Once the base is sealed, dedup
    // reaches only the pinned base and the open write layer
    // (`aiperf_core::segment_store::layered`), so a shared message
    // that is not already in the base is re-interned into every tree's private
    // layer and released with that tree. Interning it here stores it once for
    // the run. It is the largest single piece of a generated-agent request, so
    // it is the dominant term in the run's memory bound.
    //
    // Token mode has no block-derived system message — its messages come from
    // `TokenContent::message_override` — so there is nothing shared to pin.
    if content_mode == ContentMode::Text {
        let block_size = planner.config().block_size;
        let shared = planner
            .shared_prefix()
            .iter()
            .copied()
            .map(BlockHash::from)
            .collect::<Vec<_>>();
        let owned = CorpusContentSynthesizer::build_owned(tokenizer, corpus, content_seed)
            .context("building the generated_agent shared-prefix content")?;
        let mut text = owned.as_synthesizer();
        catalog
            .with_pair(|store, _programs| {
                intern_block_message(
                    store,
                    &mut text,
                    "system",
                    &shared,
                    None,
                    block_size,
                    None,
                    suppress_preparation_timing,
                )
                .map_err(|error| {
                    anyhow!("interning the generated_agent shared system message: {error}")
                })
            })
            .map_err(|error| anyhow!("generated_agent lazy catalog base layer: {error}"))?
            .with_context(|| {
                format!(
                    "the generated_agent shared system message covers {} block(s) of {} token(s)",
                    shared.len(),
                    block_size
                )
            })?;
    }
    catalog
        .seal_base()
        .map_err(|error| anyhow!("generated_agent lazy catalog base seal: {error}"))?;

    let block_size = planner.config().block_size;
    let shared_prefix_blocks = planner.shared_prefix_blocks();
    // Token mode derives its alphabet here, once for the run, exactly as the
    // eager path does: a tokenizer that cannot supply one refuses the run at
    // load rather than at the first phase, and the run's log names the
    // dictionary it sends. Each phase's source lowers against a copy.
    let token_content = match content_mode {
        ContentMode::Text => None,
        ContentMode::TokenIds => {
            let built = TokenContent::build(tokenizer, block_size, salt, shared_prefix_blocks)?;
            built.log_manifest(salt)?;
            Some(built)
        }
    };
    let shared_chain = prefix_chain(planner.shared_prefix()).into_iter().collect();
    let recipe = LazyGeneratedAgentRecipe::new(LazyGeneratedAgentRecipeParts {
        planner: Arc::new(planner),
        corpus,
        content_seed,
        salt,
        block_size,
        shared_prefix_blocks,
        shared_chain,
        dialect: options.harness_headers,
        dynamo_session_final: options.dynamo_session_final,
        run_identity: format!("{nonce}:{PROFILING_PHASE}"),
        warmup_run_identity: format!("{nonce}:{WARMUP_PHASE}"),
        token_content,
        concurrent_streams: concurrent_sessions,
        startup_interval_ms: *startup_interval_ms,
        start_deadline_ms: duration_minutes.map(minutes_to_ms).transpose()?,
        group,
        groups,
        catalog: catalog.clone(),
    });
    Ok(PreparedRunnerGraphInput {
        bundle: GraphInputBundle {
            // The lazy source plans and lowers its own roots; nothing describes
            // them up front.
            programs: Vec::new(),
            // The source publishes into `catalog`, which is handed to the
            // executor beside this bundle; this placeholder store is never read.
            segments: Arc::new(LayeredSegmentBuilder::new().freeze()?),
            metadata: GraphInputMetadata {
                format: FORMAT.into(),
                root_count: 0,
                node_count: 0,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        },
        remote_provenance: None,
        random_seed: None,
        // Every node carries its planned budget; the fallback is never used.
        default_output_tokens: 1,
        // A duration-bounded stream is never recycled.
        allow_dataset_wrap: false,
        t_star_window: TStarWindow::default(),
        cache_bust_target: CacheBustTarget::None,
        cache_bust_media_uuids: false,
        recorded_agent_manifest_digest: None,
        catalog: Some(catalog),
        lazy_recipe: Some(LazyGraphRecipe(Arc::new(recipe))),
        // The lazy source plans and lowers its own roots after this bundle, so
        // nothing here has been refusal-checked.
        refusal_set: aiperf_core::model::graph::input::GraphRefusalSet::Unchecked,
    })
}

/// This process's `(group, groups)` share of a partitioned run — `(0, 1)`
/// outside a worker group — refused when the plan leaves the group with no
/// tree to run.
///
/// The controller raises the same refusal at admission, before any group
/// starts; every group derives the same answer from the same profile, so this
/// re-check is what keeps a group launched without that admission (or under a
/// launcher that skips it) from silently running nothing. Both the eager and
/// the lazy load paths ask it before planning or building a recipe.
fn owned_worker_group_share(
    planner: &TreePlanner,
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<(usize, usize)> {
    let (group, groups) = partition.map_or((0, 1), |partition| {
        (
            partition.worker_group_id() as usize,
            partition.worker_group_count() as usize,
        )
    });
    if let Some(unowned) = planner.first_unowned_worker_group(groups) {
        bail!("generated_agent {unowned}");
    }
    Ok((group, groups))
}

/// Read, parse, resolve and seed one profile with a bounded no-follow read.
#[cfg(test)]
fn load_planner(path: &Path) -> Result<TreePlanner> {
    load_generated_agent_planner(path, None, None)
}

/// Render the profile path for one line of a console diagnostic.
///
/// The profile path is operator-supplied, and on Unix a path component may
/// carry a newline, an ESC or a BEL. These messages become the console
/// `reason:` text through the graph layer's newline-preserving cause renderer,
/// which cannot tell an authored newline from a decoder's structural one, so
/// the path is neutralized where it is interpolated. The filesystem keeps the
/// exact authored path; only the echo changes.
fn console_path(path: &Path) -> String {
    aiperf_core::fsio::text::terminal_safe_path(path)
}

/// Read, parse, resolve and seed one `generated_agent` profile, applying
/// `--agent-arrival-rate-scale` before the planner samples its arrival
/// schedule, and a `source_paced` phase's `concurrency` before it assigns
/// stream slots. A streams profile with a scale, or an arrival profile with a
/// concurrency, is refused.
///
/// This is the one profile reader: the run's adapter, the CLI's startup
/// artifacts and the `graph` inspection commands all call it, so the
/// no-follow open and the 1 MiB bound are enforced — and refused with the same
/// message — at every entry point. A planner-owned error (including a
/// malformed `AIPERF_GENERATED_AGENT_*` override) stays typed in the returned
/// error's chain.
pub fn load_generated_agent_planner(
    path: &Path,
    arrival_rate_scale: Option<f64>,
    concurrency_override: Option<usize>,
) -> Result<TreePlanner> {
    let bytes = read_no_follow_bounded(path, MAX_PROFILE_BYTES).map_err(|error| {
        // `open_no_follow` reports a non-regular file as `InvalidData`, which is
        // what a symlink is: the read is no-follow, so the profile has to be a
        // regular file at the path the user gave.
        if matches!(
            &error,
            aiperf_core::fsio::artifact_file::BoundedReadError::Open(inner)
                if inner.kind() == std::io::ErrorKind::InvalidData
        ) {
            anyhow!(
                "reading generated_agent profile {}: not a regular file; the profile is opened \
                 no-follow, so a symlink or other special file at this path is refused",
                console_path(path)
            )
        } else {
            anyhow!(
                "reading generated_agent profile {}: {error}",
                console_path(path)
            )
        }
    })?;
    let text = String::from_utf8(bytes).map_err(|_| {
        anyhow!(
            "generated_agent profile {} is not UTF-8",
            console_path(path)
        )
    })?;
    let mut config = GeneratorConfig::parse(&text)?.resolve()?;
    if let Some(scale) = arrival_rate_scale {
        config
            .apply_arrival_rate_scale(scale)
            .map_err(|error| anyhow!("{error}"))?;
    }
    if let Some(concurrency) = concurrency_override {
        config
            .apply_concurrency_override(concurrency)
            .map_err(|error| anyhow!("{error}"))?;
    }
    Ok(TreePlanner::new(config)?)
}

/// Lift planned milliseconds onto the nanosecond run timeline.
fn ms_to_ns(ms: u64, field: &str) -> Result<i64> {
    i64::try_from(ms)
        .ok()
        .and_then(|ms| ms.checked_mul(1_000_000))
        .ok_or_else(|| anyhow!("generated_agent {field} {ms} ms overflows the run timeline"))
}

/// The stream start deadline, `duration_minutes` in whole milliseconds.
fn minutes_to_ms(minutes: f64) -> Result<u64> {
    let ms = (minutes * 60_000.0).round();
    ensure!(
        ms.is_finite() && ms >= 0.0 && ms <= u64::MAX as f64,
        "generated_agent load.duration_minutes {minutes} is not a representable deadline"
    );
    Ok(ms as u64)
}

/// Whether a run's dataset is the `generated_agent` graph source.
pub(crate) fn is_generated_agent_dataset(dataset: &Dataset) -> bool {
    matches!(
        dataset,
        Dataset::File(file) if file.format.as_deref() == Some(FORMAT)
    )
}

/// Refuse the run-level settings a `generated_agent` run cannot honour.
///
/// These live outside the authored dataset, so the adapter's strict decode
/// never sees them. The engine calls this for every run it executes; graph
/// inspection never reaches it, so `graph validate`, `explain` and
/// `export-plan` are unaffected.
///
/// - An authored run seed is refused: the profile's `seed` is the plan root
///   and a second root would be silently ignored.
/// - A managed harness header name in `-H` or `--session-header` is refused
///   whatever the dialect, so an authored header can never collide with or
///   impersonate a planned one.
/// - A header dialect with the correlation-ID Dynamo toggle is refused:
///   the toggle would add an `x-dynamo-session-id` the plan never sends.
///
/// `dynamo_session_id_from_correlation_id` is the caller's reading of
/// `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID`, injected so this
/// stays a pure function of its arguments.
pub(crate) fn refuse_unrunnable_run(
    run: &BenchmarkRun,
    dynamo_session_id_from_correlation_id: bool,
) -> Result<()> {
    ensure!(
        run.random_seed.is_none(),
        "generated_agent refuses an authored run --random-seed: the profile's `seed` is the \
         plan root"
    );
    if let Some(endpoint) = run.cfg.endpoint.as_ref() {
        if let Some(name) = endpoint.headers.keys().find(|name| is_managed_header(name)) {
            bail!(
                "generated_agent refuses the authored header {name:?}: it is a managed harness \
                 header name, owned by the plan whatever the dialect"
            );
        }
        if let Some(name) = endpoint
            .session_header
            .as_deref()
            .filter(|name| is_managed_header(name))
        {
            bail!(
                "generated_agent refuses --session-header {name:?}: it is a managed harness \
                 header name, owned by the plan whatever the dialect"
            );
        }
    }
    let Some(Dataset::File(file)) = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
    else {
        return Ok(());
    };
    let options: GeneratedAgentOptions =
        serde_json::from_value(Value::Object(file.options.clone()))
            .context("decode generated_agent dataset.options")?;
    ensure!(
        options.harness_headers == HeaderDialect::None || !dynamo_session_id_from_correlation_id,
        "generated_agent refuses a harness header dialect with \
         AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID enabled: the toggle would add an \
         x-dynamo-session-id the plan never sends; unset it or use harness_headers = none"
    );
    Ok(())
}

/// The planned record facts of one node. The request class follows the
/// oracle's rule: compaction if the request carries compaction context, else
/// subagent if its session has a parent, else main. `predecessor_failed` is
/// left for the dispatcher, which observes the dependencies' outcomes.
fn agent_record(node: &crate::graph::generated_agent::GeneratedNode) -> Result<Value> {
    let agent = node
        .request
        .agent_context
        .as_ref()
        .ok_or_else(|| anyhow!("planned node {} has no agent_context", node.node_id))?;
    let request_class = if agent.compaction.is_some() {
        "compaction"
    } else if agent.parent_session_id.is_some() {
        "subagent"
    } else {
        "main"
    };
    let compaction = node.compaction_attempt.as_ref();
    let expected_effect = compaction
        .map(|attempt| serde_json::to_value(attempt.expected_effect))
        .transpose()?
        .and_then(|value| value.as_str().map(str::to_owned));
    let fields = AgentRecordFields {
        request_class: Some(request_class.to_owned()),
        compaction_operation_id: compaction.map(|attempt| attempt.operation_id.clone()),
        compaction_attempt: compaction.map(|attempt| attempt.attempt as u64),
        compaction_expected_effect: expected_effect,
        input_trigger: agent.input_trigger.clone(),
        tool_classes: (!node.tool_events.is_empty()).then(|| {
            node.tool_events
                .iter()
                .map(|event| event.class.clone())
                .collect()
        }),
        planned_input_tokens: Some(node.request.input_tokens as u64),
        planned_output_tokens: Some(u64::from(node.output_budget_tokens)),
        predecessor_failed: None,
    };
    Ok(serde_json::to_value(fields)?)
}

fn trace_id(index: usize) -> String {
    format!("generated-agent-tree-{index:08}")
}

/// The content source one tree lowers through.
enum LoweringContent<'a, 'b> {
    /// Per-segment text messages synthesized from the block labels.
    Text(&'b mut CorpusContentSynthesizer<'a>),
    /// Token IDs in `nvext.token_data` with placeholder messages.
    Tokens(&'b mut TokenContent),
}

/// Lower one planned tree to its graph record.
fn lower_tree(
    tree: &PlannedTree,
    settings: &LoweringSettings,
    mut content: LoweringContent<'_, '_>,
    store: &mut LayeredSegmentBuilder,
) -> Result<GraphRecord> {
    let sessions: HashMap<&str, &GeneratedSession> = tree
        .sessions
        .iter()
        .map(|session| (session.session_id.as_str(), session))
        .collect();
    let root = tree
        .sessions
        .first()
        .ok_or_else(|| anyhow!("planned tree {} has no sessions", tree.index))?;
    let headers = tree_headers(tree, settings.dialect, &settings.run_identity)?;

    let mut requests = Vec::with_capacity(tree.nodes.len());
    let mut tags = Vec::with_capacity(tree.nodes.len());
    let mut prefix_cache = HashMap::with_capacity(tree.nodes.len());
    let mut seen = settings.shared_chain.clone();
    let mut chain = Vec::new();
    let mut session_ordinals: HashMap<&str, usize> = HashMap::new();
    for ((ordinal, node), node_headers) in tree.nodes.iter().enumerate().zip(headers) {
        let request = &node.request;
        let agent = request
            .agent_context
            .as_ref()
            .ok_or_else(|| anyhow!("planned node {} has no agent_context", node.node_id))?;
        let session = sessions
            .get(agent.session_id.as_str())
            .ok_or_else(|| anyhow!("planned node {} names an unknown session", node.node_id))?;
        let labels = &request.input_sequence_hashes;
        ensure!(
            request.input_tokens == labels.len() * settings.block_size,
            "planned node {} has {} input tokens for {} blocks of {}",
            node.node_id,
            request.input_tokens,
            labels.len(),
            settings.block_size
        );
        tags.push(segment_tags(node.node_id.as_str(), &node.segments, labels)?);
        // Token mode hands the node's exact IDs to the token-native dialect as a
        // typed segment handle; the dialect splices them into its body plan.
        let token_ids = if let LoweringContent::Tokens(tokens) = &mut content {
            let ids = tokens.prepare_node(node)?;
            Some(store.intern_token_ids(&ids)?)
        } else {
            None
        };

        // Oracle ideal-hit definition over unsalted labels; the salt is one
        // uniform XOR past the shared prefix, so hit counts are unchanged. The
        // chain is a whole cumulative prompt long, so it is built into one
        // buffer reused across the tree's nodes instead of a fresh vector per
        // node.
        prefix_chain_into(labels, &mut chain);
        let hits = chain.iter().take_while(|hash| seen.contains(*hash)).count();
        prefix_cache.insert(node.node_id.clone(), (hits, chain.len()));
        seen.extend(chain.iter().copied());

        let turn_index = session_ordinals
            .entry(agent.session_id.as_str())
            .or_default();
        let mut extra_headers = HeaderList::new();
        for (name, value) in node_headers {
            extra_headers.insert(name, value);
        }
        if settings.dynamo_session_final && node.session_final {
            extra_headers.insert(SESSION_FINAL_HEADER.into(), "true".into());
        }
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("agent_depth".into(), Value::from(session.depth as u64));
        metadata.insert(
            "lineage_session".into(),
            Value::String(session.session_id.clone()),
        );
        metadata.insert(
            "lineage_root".into(),
            Value::String(root.session_id.clone()),
        );
        if let Some(parent) = &session.parent_session_id {
            metadata.insert("lineage_parent".into(), Value::String(parent.clone()));
        }
        metadata.insert(AGENT_RECORD_METADATA_KEY.into(), agent_record(node)?);
        if let Some(handle) = token_ids {
            metadata.insert(
                TOKEN_IDS_HANDLE_METADATA_KEY.into(),
                Value::from(handle.raw()),
            );
            metadata.insert(
                aiperf_core::model::graph::model::TOKEN_IDS_PROVENANCE_METADATA_KEY.into(),
                Value::String("length_only".into()),
            );
        }
        // A planned abort carries its client-side cancellation deadline so the
        // executor cancels the dispatch `abort_after_ms` after dispatch and
        // treats the cancellation as an expected plan outcome, not an error.
        if let Some(attempt) = node.compaction_attempt.as_ref()
            && attempt.expected_effect == CompactionExpectedEffect::NoMutationAborted
            && let Some(abort_after_ms) = attempt.abort_after_ms
        {
            metadata.insert(
                PLANNED_ABORT_AFTER_MS_METADATA_KEY.into(),
                Value::from(abort_after_ms),
            );
        }
        if !node.dependencies.is_empty() {
            let dependencies = node
                .dependencies
                .iter()
                .map(|index| {
                    tree.nodes
                        .get(*index)
                        .map(|dependency| Value::String(dependency.node_id.clone()))
                        .ok_or_else(|| {
                            anyhow!("planned node {} names an unknown dependency", node.node_id)
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            metadata.insert(
                AGENT_DEPENDENCIES_METADATA_KEY.into(),
                Value::Array(dependencies),
            );
        }
        let budget = node.output_budget_tokens as usize;
        requests.push(RecordedRequest {
            node_id: node.node_id.clone(),
            chain_id: session.session_id.clone(),
            turn_index: *turn_index,
            order: ordinal,
            hash_ids: salted(labels, settings),
            input_tokens: request.input_tokens,
            output_tokens: budget,
            start_seconds: 0.0,
            duration_seconds: 0.0,
            model: None,
            // The oracle always streams.
            streaming: true,
            ttft_seconds: None,
            causal_parent_id: None,
            async_ancestors: HashSet::new(),
            max_tokens: budget,
            extra_headers,
            adapter_metadata: metadata,
            explicit_tags: None,
            block_lens: None,
        });
        *turn_index += 1;
    }

    let mut emissions = Vec::with_capacity(requests.len());
    for ((node, request), node_tags) in tree.nodes.iter().zip(&requests).zip(&tags) {
        let (warped_start, incoming_edges) = incoming_edges(tree, node)?;
        emissions.push(NodeEmissionInput {
            request,
            warped_start,
            prompt: PromptInput::BlockTags(node_tags),
            incoming_edges,
        });
    }
    let tail_scope = trace_id(tree.index);
    let content: &mut dyn RecordedContentSynthesizer = match &mut content {
        LoweringContent::Text(text) => *text,
        LoweringContent::Tokens(tokens) => *tokens,
    };
    let mut graph = emit_node_inputs(
        emissions,
        settings.block_size,
        None,
        &tail_scope,
        content,
        store,
        &prefix_cache,
        settings.suppress_preparation_timing,
    )?;
    finish_graph(&mut graph)?;
    Ok(graph)
}

/// One explicit edge per dependency; a node without dependencies is a START root.
fn incoming_edges(
    tree: &PlannedTree,
    node: &crate::graph::generated_agent::GeneratedNode,
) -> Result<(f64, Vec<StaticEdge>)> {
    if node.dependencies.is_empty() {
        // The planner pairs an empty dependency list with an initial arrival.
        let start_ms = node.initial_arrival_ms.unwrap_or(0);
        let start_us = start_ms as f64 * 1000.0;
        return Ok((
            start_ms as f64 / 1000.0,
            vec![StaticEdge {
                source: START_NODE_ID.to_string(),
                target: node.node_id.clone(),
                delay_after_predecessor_us: None,
                min_start_delay_us: Some(start_us),
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            }],
        ));
    }
    let delay_us = node.delay_after_dependencies_ms as f64 * 1000.0;
    let edges = node
        .dependencies
        .iter()
        .map(|dependency| {
            let source = tree.nodes.get(*dependency).ok_or_else(|| {
                anyhow!(
                    "planned node {} depends on missing node {dependency}",
                    node.node_id
                )
            })?;
            Ok(StaticEdge {
                source: source.node_id.clone(),
                target: node.node_id.clone(),
                delay_after_predecessor_us: Some(delay_us),
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((0.0, edges))
}

/// One tag per block: the segment's role, with `starts_message` on its first block.
///
/// Segments are never merged, and the planner never emits `tool`; any role
/// other than `system` and `assistant` is sent as `user`.
fn segment_tags(
    node_id: &str,
    segments: &[crate::graph::generated_agent::PlannedSegment],
    labels: &[u64],
) -> Result<Vec<BlockTag>> {
    let mut tags = Vec::with_capacity(labels.len());
    for segment in segments {
        let role = match segment.role.as_str() {
            "system" => "system",
            "assistant" => "assistant",
            _ => "user",
        };
        for (position, _block) in segment.blocks.iter().enumerate() {
            tags.push(BlockTag::from_authored(role, position == 0));
        }
    }
    // Compare the segment blocks against the node's labels without collecting
    // them: this check is the only reader of the flattened run, and a node's
    // label list is the whole cumulative prompt, so the copy was one full-length
    // allocation per node.
    ensure!(
        segments
            .iter()
            .flat_map(|segment| segment.blocks.iter())
            .eq(labels.iter()),
        "planned node {node_id}: segment blocks do not match its input labels"
    );
    Ok(tags)
}

/// Apply the text-mode salt to every block past the shared prefix.
///
/// Mirrors the oracle's text-mode salting: the first `shared_prefix_blocks`
/// labels stay unsalted and every later label is XORed with the run salt.
fn salted(labels: &[u64], settings: &LoweringSettings) -> Vec<BlockHash> {
    labels
        .iter()
        .enumerate()
        .map(|(index, label)| {
            let label = if index < settings.shared_prefix_blocks {
                *label
            } else {
                label ^ settings.salt
            };
            BlockHash::from(label)
        })
        .collect()
}

/// Render one tree's harness headers with wire session IDs derived from the
/// run identity, as the oracle's generated replay derives them.
fn tree_headers(
    tree: &PlannedTree,
    dialect: HeaderDialect,
    run_identity: &str,
) -> Result<Vec<Vec<(String, String)>>> {
    // `HeaderDialect::None` is the default and sends nothing, so no wire
    // session identity is derived and no per-node context is cloned: the
    // renderer would return one empty header list per node regardless.
    if dialect == HeaderDialect::None {
        return Ok(vec![Vec::new(); tree.nodes.len()]);
    }
    let session_ids = tree
        .sessions
        .iter()
        .map(|session| session.session_id.as_str())
        .collect::<BTreeSet<_>>();
    let wire = |id: &str| {
        if session_ids.contains(id) {
            stable_uuid(&[run_identity, id])
        } else {
            id.to_string()
        }
    };
    let contexts =
        tree.nodes
            .iter()
            .map(|node| {
                let context =
                    node.request.agent_context.as_ref().ok_or_else(|| {
                        anyhow!("planned node {} has no agent_context", node.node_id)
                    })?;
                Ok(AgentContext {
                    session_id: wire(&context.session_id),
                    parent_session_id: context.parent_session_id.as_deref().map(wire),
                    ..context.clone()
                })
            })
            .collect::<Result<Vec<_>>>()?;
    let requests = tree
        .nodes
        .iter()
        .zip(&contexts)
        .map(|(node, context)| HeaderInput {
            context,
            dependencies: &node.dependencies,
            // A retried call aggregates two attempts, so its batch reports no
            // per-call durations.
            launched_tools: if node.tool_events.iter().any(|tool| tool.retried) {
                Vec::new()
            } else {
                node.tool_events
                    .iter()
                    .map(|tool| (tool.class.as_str(), tool.latency_ms))
                    .collect()
            },
        })
        .collect::<Vec<_>>();
    Ok(render(dialect, &requests)?)
}

/// Drop recorded-timing metadata, join terminals to END and re-validate.
fn finish_graph(graph: &mut GraphRecord) -> Result<()> {
    for node in Arc::make_mut(&mut graph.nodes).values_mut() {
        if let ExecutableGraphNode::Llm(llm) = node {
            // Generated nodes have no recorded response latency.
            llm.metadata.remove("recorded_api_time_us");
        }
    }
    // The same terminal wiring as the graph lowering's `attach_terminal_edges`.
    let sources = graph
        .edges
        .iter()
        .filter(|edge| edge.target != END_NODE_ID)
        .map(|edge| edge.source.clone())
        .collect::<BTreeSet<_>>();
    let terminals = graph
        .nodes
        .keys()
        .filter(|node| !sources.contains(*node))
        .cloned()
        .collect::<Vec<_>>();
    for source in terminals {
        graph.edges.push(StaticEdge {
            source,
            target: END_NODE_ID.to_string(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    }
    let errors = validate(graph);
    if !errors.is_empty() {
        bail!(
            "generated graph failed structural validation: {}",
            errors
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    Ok(())
}

/// One hash per block identifying the whole prefix ending at that block.
///
/// The oracle's plan-summary definition, also ported privately by the planner
/// crate's summary.
fn prefix_chain(blocks: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    prefix_chain_into(blocks, &mut out);
    out
}

/// [`prefix_chain`] into a caller-owned buffer, so a lowering that walks a
/// tree's nodes reuses one allocation instead of taking a fresh vector the
/// length of each node's cumulative prompt.
fn prefix_chain_into(blocks: &[u64], out: &mut Vec<u64>) {
    out.clear();
    out.reserve(blocks.len());
    let mut hash = 0x9e37_79b9_7f4a_7c15_u64;
    for block in blocks {
        hash = (hash.rotate_left(17) ^ block).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        out.push(hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::generated_agent::{WARMUP_TREE_BASE, limits};
    use crate::input::generated_agent_over_bound_profile as over_bound;
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    const SMALL_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 2
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 5 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

    const NONCE: &str = "0b9a3c1e-7f52-4d2a-9e61-5c8f0a4b7d13";

    fn write_profile(dir: &tempfile::TempDir, text: &str) -> PathBuf {
        let path = dir.path().join("profile.toml");
        std::fs::write(&path, text).unwrap();
        path
    }

    fn raw(value: Value) -> Box<RawValue> {
        serde_json::value::to_raw_value(&value).unwrap()
    }

    fn input(path: &Path, options: Value) -> Box<RawValue> {
        raw(json!({
            "type": "file",
            "format": FORMAT,
            "path": path,
            "sampling": "sequential",
            "options": options,
        }))
    }

    async fn run(raw: &RawValue) -> Result<PreparedRunnerGraphInput> {
        let tokenizer = TiktokenTokenizer::builtin();
        GeneratedAgentRunnerGraphInputAdapter
            .load_for_endpoint_with_policy(
                raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: None,
                    load_timing: None,
                },
                "chat",
                GraphInputExecutionPolicy::default(),
            )
            .await
    }

    async fn inspect(raw: &RawValue) -> Result<PreparedRunnerGraphInput> {
        let tokenizer = TiktokenTokenizer::builtin();
        GeneratedAgentRunnerGraphInputAdapter
            .load(
                raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: Some(1),
                    load_timing: None,
                },
            )
            .await
    }

    #[tokio::test]
    async fn lowers_one_program_per_tree_with_planned_edges_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let prepared = run(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .unwrap();
        assert!(!prepared.allow_dataset_wrap);
        assert_eq!(prepared.bundle.metadata.format, FORMAT);
        assert_eq!(prepared.bundle.programs.len(), 2);
        let planner = load_planner(&path).unwrap();
        for (index, program) in prepared.bundle.programs.iter().enumerate() {
            let tree = planner.plan_tree(index).unwrap();
            let graph = &program.profiling.graph;
            assert_eq!(program.profiling.trace.id, trace_id(index));
            assert_eq!(graph.llm_node_count(), tree.nodes.len());
            for node in tree.nodes.iter() {
                for dependency in &node.dependencies {
                    let source = &tree.nodes[*dependency].node_id;
                    let edge = graph
                        .edges
                        .iter()
                        .find(|edge| &edge.source == source && edge.target == node.node_id)
                        .unwrap();
                    assert_eq!(
                        edge.delay_after_predecessor_us,
                        Some(node.delay_after_dependencies_ms as f64 * 1000.0)
                    );
                }
                let ExecutableGraphNode::Llm(llm) = &graph.nodes[&node.node_id] else {
                    panic!("generated node is not an LLM node");
                };
                assert_eq!(llm.max_tokens, Some(node.output_budget_tokens as usize));
                assert!(llm.metadata.contains_key("lineage_session"));
                assert!(llm.metadata.contains_key("lineage_root"));
                assert!(llm.metadata.contains_key("agent_depth"));
                assert!(
                    llm.metadata
                        .contains_key("theoretical_prefix_cache_hit_blocks")
                );
                let record: AgentRecordFields =
                    serde_json::from_value(llm.metadata[AGENT_RECORD_METADATA_KEY].clone())
                        .unwrap();
                let agent = node.request.agent_context.as_ref().unwrap();
                let class = if agent.compaction.is_some() {
                    "compaction"
                } else if agent.parent_session_id.is_some() {
                    "subagent"
                } else {
                    "main"
                };
                assert_eq!(record.request_class.as_deref(), Some(class));
                assert_eq!(
                    record.planned_input_tokens,
                    Some(node.request.input_tokens as u64)
                );
                assert_eq!(
                    record.planned_output_tokens,
                    Some(u64::from(node.output_budget_tokens))
                );
                assert_eq!(record.input_trigger, agent.input_trigger);
                assert_eq!(record.predecessor_failed, None);
                let dependencies: Vec<&str> = node
                    .dependencies
                    .iter()
                    .map(|index| tree.nodes[*index].node_id.as_str())
                    .collect();
                match llm.metadata.get(AGENT_DEPENDENCIES_METADATA_KEY) {
                    Some(Value::Array(listed)) => assert_eq!(
                        listed.iter().filter_map(Value::as_str).collect::<Vec<_>>(),
                        dependencies
                    ),
                    None => assert!(dependencies.is_empty()),
                    other => panic!("unexpected dependency metadata {other:?}"),
                }
                assert!(!llm.metadata.contains_key("recorded_api_time_us"));
                // The endpoint owns every body field the source does not: no
                // vendor-specific `ignore_eos` blob and no token handle ride on
                // an ordinary endpoint's nodes.
                assert!(
                    llm.request
                        .as_ref()
                        .is_none_or(|request| request.additional_body.is_none())
                );
                assert!(!llm.metadata.contains_key(TOKEN_IDS_HANDLE_METADATA_KEY));
            }
            let start_edges = graph
                .edges
                .iter()
                .filter(|edge| edge.source == START_NODE_ID)
                .collect::<Vec<_>>();
            assert_eq!(start_edges.len(), 1);
            assert_eq!(start_edges[0].target, tree.nodes[0].node_id);
            assert_eq!(start_edges[0].min_start_delay_us, Some(0.0));
            assert!(graph.edges.iter().any(|edge| edge.target == END_NODE_ID));
        }
    }

    /// Load one profile with the run's warmup phase present.
    async fn run_with_warmup(raw: &RawValue) -> Result<PreparedRunnerGraphInput> {
        let tokenizer = TiktokenTokenizer::builtin();
        GeneratedAgentRunnerGraphInputAdapter
            .load_for_endpoint_with_policy(
                raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: None,
                    load_timing: None,
                },
                "chat",
                GraphInputExecutionPolicy {
                    has_warmup_phase: true,
                    ..GraphInputExecutionPolicy::default()
                },
            )
            .await
    }

    /// The plan a lowered bundle schedules: each program's trace, arrival
    /// offset, edges and nodes, with segment-store positions removed.
    ///
    /// A dialect's rendered headers are interned into the same segment store
    /// as the prompt content, so every later arena position shifts with the
    /// dialect: the graph's segment program table (`graph.programs`), each
    /// node's `program` index into it and every `*handle*` metadata key are
    /// arena positions, not plan content.
    fn scheduled_plan(programs: &[GraphTraceProgram]) -> Value {
        let mut value = serde_json::to_value(programs).unwrap();
        for program in value.as_array_mut().unwrap() {
            let graph = &mut program["profiling"]["graph"];
            graph.as_object_mut().unwrap().remove("programs");
            for node in graph["nodes"].as_object_mut().unwrap().values_mut() {
                let node = node.as_object_mut().unwrap();
                node.remove("program");
                if let Some(Value::Object(metadata)) = node.get_mut("metadata") {
                    metadata.retain(|key, _| !key.contains("handle"));
                }
            }
        }
        value
    }

    /// The harness header dialect is a wire rendering chosen at run time, not
    /// part of the plan: every dialect lowers the same trees — the same nodes,
    /// edges, delays, prompt lengths and bundle metadata. The profile digest
    /// and plan summary come from the planner, which takes no dialect input at
    /// all (`load_generated_agent_planner` has no dialect parameter), so they
    /// cannot differ. Only the interned header bytes do.
    #[tokio::test]
    async fn the_harness_dialect_changes_neither_the_plan_nor_its_digests() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let mut lowered = Vec::new();
        for dialect in ["none", "claude-code", "codex"] {
            let prepared = run(&input(
                &path,
                json!({"execution_nonce": NONCE, "harness_headers": dialect}),
            ))
            .await
            .unwrap_or_else(|error| panic!("{dialect}: {error:#}"));
            let programs = scheduled_plan(&prepared.bundle.programs);
            let metadata = serde_json::to_value(&prepared.bundle.metadata).unwrap();
            let has_headers = prepared
                .bundle
                .programs
                .iter()
                .flat_map(|program| program.profiling.graph.nodes.values())
                .filter_map(|node| node.as_llm())
                .any(|llm| llm.metadata.contains_key("extra_headers_handle"));
            assert_eq!(
                has_headers,
                dialect != "none",
                "{dialect}: only a harness dialect renders headers"
            );
            lowered.push((dialect, programs, metadata));
        }
        let (_, programs, metadata) = &lowered[0];
        for (dialect, other_programs, other_metadata) in &lowered[1..] {
            assert_eq!(other_metadata, metadata, "{dialect}: bundle metadata");
            assert_eq!(other_programs, programs, "{dialect}: lowered plan");
        }
    }

    /// One load produces both the warmup and profiling plans,
    /// warmup tree `i` at tree index `2^40 + i`, sharing no repository, session
    /// or history label with the profiling tree of the same ordinal. The
    /// warmup set is planned only when the run has a warmup phase.
    #[tokio::test]
    async fn a_warmup_phase_plans_a_disjoint_warmup_tree_set() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        // A harness dialect is what puts a wire session id on the request, so
        // the header comparison below has something to compare.
        let authored = input(
            &path,
            json!({"execution_nonce": NONCE, "harness_headers": "claude-code"}),
        );

        let without = run(&authored).await.unwrap();
        assert_eq!(without.bundle.programs.len(), 2);
        assert!(
            without
                .bundle
                .programs
                .iter()
                .all(|program| !program.driver.is_warmup_phase())
        );

        let prepared = run_with_warmup(&authored).await.unwrap();
        assert_eq!(prepared.bundle.metadata.root_count, 4);
        // The bundle carries the profiling programs first, then the warmup set.
        let (profiling, warmup) = prepared.bundle.programs.split_at(2);
        assert!(profiling.iter().all(|p| !p.driver.is_warmup_phase()));
        assert!(warmup.iter().all(|p| p.driver.is_warmup_phase()));
        // Planning the warmup set leaves the profiling set untouched.
        assert_eq!(
            serde_json::to_value(profiling).unwrap(),
            serde_json::to_value(&without.bundle.programs).unwrap()
        );

        let planner = load_planner(&path).unwrap();
        let mut warmup_sessions = Vec::new();
        let mut warmup_nodes = Vec::new();
        for (index, program) in warmup.iter().enumerate() {
            let tree_index = WARMUP_TREE_BASE + index;
            assert_eq!(program.profiling.trace.id, trace_id(tree_index));
            let tree = planner.plan_warmup_tree(index).unwrap();
            assert_eq!(tree.tree.index, tree_index);
            assert_eq!(
                program.profiling.graph.llm_node_count(),
                tree.tree.nodes.len()
            );
            for node in tree.tree.nodes.iter() {
                assert!(
                    program.profiling.graph.nodes.contains_key(&node.node_id),
                    "warmup node {} is missing from its graph",
                    node.node_id
                );
                warmup_nodes.push(node.node_id.clone());
                let llm = program.profiling.graph.nodes[&node.node_id]
                    .as_llm()
                    .unwrap();
                warmup_sessions.push(llm.metadata["lineage_session"].as_str().unwrap().to_owned());
            }
        }
        assert!(!warmup_sessions.is_empty());

        // No warmup session or node identity is a profiling one, and the two
        // sets' wire headers differ for the same ordinal.
        let profiling_sessions = profiling
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.values())
            .filter_map(|node| node.as_llm())
            .map(|llm| llm.metadata["lineage_session"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert!(
            warmup_sessions
                .iter()
                .all(|session| !profiling_sessions.contains(session))
        );
        let profiling_nodes = profiling
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.keys().cloned())
            .collect::<Vec<_>>();
        assert!(
            warmup_nodes
                .iter()
                .all(|node_id| !profiling_nodes.contains(node_id))
        );

        let segments = &prepared.bundle.segments;
        for (index, program) in warmup.iter().enumerate() {
            let warmup_tree = planner.plan_warmup_tree(index).unwrap();
            let profiling_tree = planner.plan_tree(index).unwrap();
            // Node ids embed the tree index, so the two trees of the same
            // ordinal have no node in common: each header render needs its own
            // root.
            let warmup_root = &warmup_tree.tree.nodes[0].node_id;
            let profiling_root = &profiling_tree.nodes[0].node_id;
            let warmup_headers = header_bytes(segments, program, warmup_root);
            let profiling_headers = header_bytes(segments, &profiling[index], profiling_root);
            assert_ne!(
                warmup_headers, profiling_headers,
                "warmup tree {index} sends the profiling tree's headers"
            );
        }
    }

    /// The serialized harness headers one node sends.
    fn header_bytes(
        segments: &Arc<dyn aiperf_core::segment_store::segment::SegmentStore>,
        program: &GraphTraceProgram,
        node_id: &str,
    ) -> Vec<u8> {
        let llm = program.profiling.graph.nodes[node_id].as_llm().unwrap();
        let handle = llm.metadata["extra_headers_handle"]
            .as_u64()
            .expect("a harness dialect interns the rendered headers");
        let view = segments.view(Handle::from_raw(handle)).unwrap();
        segments.bytes(view).unwrap().to_vec()
    }

    /// A WordLevel tokenizer directory with the four metadata files the token
    /// alphabet needs: `t0..t1099` plus the special `<s>` (ID 1100).
    pub(super) fn write_tokenizer_dir(dir: &Path, with_special_tokens_map: bool) {
        let vocab = (0..1100)
            .map(|id| format!("\"t{id}\":{id}"))
            .chain(std::iter::once("\"<unk>\":1101".to_owned()))
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            dir.join("tokenizer.json"),
            format!(
                r#"{{"version":"1.0","truncation":null,"padding":null,
"added_tokens":[{{"id":1100,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],
"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,
"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"<unk>"}}}}"#
            ),
        )
        .unwrap();
        std::fs::write(dir.join("generation_config.json"), "{bos_token_id: 1100}").unwrap();
        std::fs::write(dir.join("config.json"), "{\"eos_token_id\": 5}").unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{\"pad_token\": \"t7\"}").unwrap();
        if with_special_tokens_map {
            std::fs::write(dir.join("special_tokens_map.json"), "{}").unwrap();
        }
    }

    const TOKEN_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 2
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 5 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 8
system_prefix_tokens = { kind = "fixed", value = 16 }
tool_catalog_tokens = { kind = "fixed", value = 16 }
repository_tokens = { kind = "fixed", value = 16 }
session_tokens = { kind = "fixed", value = 16 }
user_tokens = { kind = "fixed", value = 16 }
tool_result_tokens = { kind = "fixed", value = 16 }
context_window_tokens = 8192
"#;

    /// Load for an endpoint that requires raw token IDs (`nvext_token_data`).
    async fn run_token_endpoint(
        raw: &RawValue,
        tokenizer: &dyn aiperf_core::model::exchange::TextTokenizer,
    ) -> Result<PreparedRunnerGraphInput> {
        GeneratedAgentRunnerGraphInputAdapter
            .load_for_endpoint_with_policy(
                raw,
                &GraphInputContext {
                    tokenizer,
                    run_random_seed: None,
                    load_timing: None,
                },
                "nvext_token_data",
                GraphInputExecutionPolicy {
                    endpoint_requires_raw_token_ids: true,
                    ..GraphInputExecutionPolicy::default()
                },
            )
            .await
    }

    /// One node's planned token IDs and their pre-serialized wire, read back
    /// from its typed segment handle exactly as the graph executor resolves them.
    fn node_token_ids(
        prepared: &PreparedRunnerGraphInput,
        llm: &aiperf_core::model::graph::model::LlmNode,
    ) -> (Vec<u32>, bytes::Bytes) {
        let handle = llm.metadata[TOKEN_IDS_HANDLE_METADATA_KEY]
            .as_u64()
            .expect("a token-native endpoint's node carries its token-ID handle");
        let segments = &prepared.bundle.segments;
        let handle = Handle::from_raw(handle);
        let wire = segments.shared(segments.view(handle).unwrap()).unwrap();
        match segments.required_node(handle).unwrap().metadata {
            aiperf_core::segment_store::segment::ContentMetadata::TokenIds { token_ids } => {
                (token_ids.to_vec(), wire)
            }
            other => panic!("token-ID handle names {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_token_endpoint_gets_exact_ids_on_a_typed_handle_and_placeholder_messages() {
        let tokenizer_dir = tempfile::tempdir().unwrap();
        write_tokenizer_dir(tokenizer_dir.path(), true);
        let tokenizer =
            aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(tokenizer_dir.path())
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, TOKEN_PROFILE);
        let options = json!({"execution_nonce": NONCE, "salt": "fixed:12345"});
        let prepared = run_token_endpoint(&input(&path, options), &tokenizer)
            .await
            .unwrap();
        let planner = load_planner(&path).unwrap();
        let tree = planner.plan_tree(0).unwrap();
        let graph = &prepared.bundle.programs[0].profiling.graph;
        for node in tree.nodes.iter() {
            let ExecutableGraphNode::Llm(llm) = &graph.nodes[&node.node_id] else {
                panic!("generated node is not an LLM node");
            };
            // The IDs ride on the typed handle; no request body blob carries them.
            assert!(
                llm.request
                    .as_ref()
                    .is_none_or(|request| request.additional_body.is_none())
            );
            let (ids, _) = node_token_ids(&prepared, llm);
            assert_eq!(ids.len(), node.request.input_tokens);
            // Alphabet: t0..t1099 minus t5 (eos id) and t7 (pad content); the
            // special <s> (ID 1100) is excluded by construction.
            assert!(ids.iter().all(|id| *id < 1100 && *id != 5 && *id != 7));
            assert_eq!(llm.max_tokens, Some(node.output_budget_tokens as usize));
        }
    }

    #[tokio::test]
    async fn a_token_endpoint_refuses_an_incomplete_tokenizer() {
        let tokenizer_dir = tempfile::tempdir().unwrap();
        write_tokenizer_dir(tokenizer_dir.path(), false);
        let tokenizer =
            aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(tokenizer_dir.path())
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, TOKEN_PROFILE);
        let options = json!({"execution_nonce": NONCE});
        let missing = run_token_endpoint(&input(&path, options), &tokenizer)
            .await
            .unwrap_err();
        assert!(
            format!("{missing:#}").contains("special_tokens_map.json"),
            "{missing:#}"
        );
    }

    /// The builtin tiktoken tokenizer has no model directory, so a token-native
    /// endpoint cannot derive the alphabet and says so; every other endpoint
    /// plans messages and never needs one.
    #[tokio::test]
    async fn only_a_token_endpoint_needs_a_local_tokenizer_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let tokenizer = TiktokenTokenizer::builtin();
        let options = json!({"execution_nonce": NONCE});
        let error = run_token_endpoint(&input(&path, options.clone()), &tokenizer)
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("local model directory"),
            "{error:#}"
        );
        assert!(run(&input(&path, options)).await.is_ok());
    }

    #[tokio::test]
    async fn turn_index_is_the_ordinal_within_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let prepared = inspect(&input(&path, json!({}))).await.unwrap();
        let graph = &prepared.bundle.programs[0].profiling.graph;
        let planner = load_planner(&path).unwrap();
        let tree = planner.plan_tree(0).unwrap();
        let mut ordinals: HashMap<String, u64> = HashMap::new();
        for node in tree.nodes.iter() {
            let session = &node.request.agent_context.as_ref().unwrap().session_id;
            let expected = ordinals.entry(session.clone()).or_default();
            let llm = graph.nodes[&node.node_id].as_llm().unwrap();
            assert_eq!(llm.metadata["turn_index"], json!(*expected));
            assert_eq!(llm.metadata["conversation_id"], json!(session));
            *expected += 1;
        }
    }

    /// Each worker group re-checks ownership before planning: a group of a
    /// partition wider than the plan's ownership keys is refused with the
    /// controller's admission message, every owned group gets its share, and a
    /// process outside a worker group is the whole run.
    #[test]
    fn worker_group_share_refuses_a_group_that_owns_no_tree() {
        let dir = tempfile::tempdir().unwrap();
        // Two trees on one stream slot: one ownership key.
        let planner = load_planner(&write_profile(&dir, SMALL_PROFILE)).unwrap();
        let partition =
            |group, groups| Some(ModuloWorkerGroupPartition::new(group, groups).unwrap());

        assert_eq!(owned_worker_group_share(&planner, None).unwrap(), (0, 1));
        assert_eq!(
            owned_worker_group_share(&planner, partition(0, 1)).unwrap(),
            (0, 1)
        );
        for group in 0..2 {
            let error = owned_worker_group_share(&planner, partition(group, 2)).unwrap_err();
            assert_eq!(
                error.to_string(),
                "generated_agent worker group index 1 (0-based, of 2) owns no trees: this profile has 1 \
                 stream slot; use at most 1 worker group",
                "every group of the partition derives the same refusal"
            );
        }

        // Three slots over six trees: three groups each own a slot, a fourth
        // owns none.
        let wide = SMALL_PROFILE
            .replacen("num_sessions = 2", "num_sessions = 6", 1)
            .replacen("concurrent_sessions = 1", "concurrent_sessions = 3", 1);
        let planner = load_planner(&write_profile(&dir, &wide)).unwrap();
        for group in 0..3 {
            assert_eq!(
                owned_worker_group_share(&planner, partition(group, 3)).unwrap(),
                (group as usize, 3)
            );
        }
        let error = owned_worker_group_share(&planner, partition(0, 4)).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("generated_agent worker group index 3 (0-based, of 4) owns no trees"),
            "{error:#}"
        );
    }

    #[test]
    fn salt_spares_the_shared_prefix_only() {
        let settings = LoweringSettings {
            suppress_preparation_timing: false,
            block_size: 4,
            shared_prefix_blocks: 2,
            shared_chain: HashSet::new(),
            salt: 0xff,
            dialect: HeaderDialect::None,
            dynamo_session_final: false,
            run_identity: String::new(),
        };
        assert_eq!(
            salted(&[1, 2, 3, 4], &settings),
            vec![1, 2, 3 ^ 0xff, 4 ^ 0xff]
        );
    }

    #[test]
    fn prefix_chain_matches_the_oracle_definition() {
        let first = 0x9e37_79b9_7f4a_7c15_u64.rotate_left(17) ^ 5;
        let first = first.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let second = (first.rotate_left(17) ^ 6).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        assert_eq!(prefix_chain(&[5, 6]), vec![first, second]);
    }

    #[tokio::test]
    async fn run_requires_the_execution_nonce_but_inspection_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let error = run(&input(&path, json!({}))).await.unwrap_err();
        assert!(error.to_string().contains("execution_nonce"), "{error:#}");
        inspect(&input(&path, json!({}))).await.unwrap();
    }

    /// A profile whose compaction attempts abort runs, and every planned-abort
    /// node carries the client-abort deadline the executor turns into its
    /// post-send cancellation.
    #[tokio::test]
    async fn run_stamps_the_planned_abort_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let mut text = SMALL_PROFILE.replacen(
            "context_window_tokens = 4096\n",
            "context_window_tokens = 64\n",
            1,
        );
        text.push_str("[compaction]\ntrigger_fraction = 0.2\nabort_probability = 1.0\n");
        let path = write_profile(&dir, &text);
        let prepared = run(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .unwrap();
        let planner = load_planner(&path).unwrap();
        let mut aborting = 0usize;
        for (index, program) in prepared.bundle.programs.iter().enumerate() {
            let tree = planner.plan_tree(index).unwrap();
            let graph = &program.profiling.graph;
            for node in tree.nodes.iter() {
                let ExecutableGraphNode::Llm(llm) = &graph.nodes[&node.node_id] else {
                    panic!("generated node is not an LLM node");
                };
                let attempt = node.compaction_attempt.as_ref();
                let key = PLANNED_ABORT_AFTER_MS_METADATA_KEY;
                let stamped = llm.metadata.get(key).and_then(Value::as_u64);
                if attempt.is_some_and(|attempt| {
                    attempt.expected_effect == CompactionExpectedEffect::NoMutationAborted
                }) {
                    aborting += 1;
                    assert_eq!(stamped, attempt.unwrap().abort_after_ms);
                } else {
                    assert_eq!(stamped, None, "a non-aborting node carried {key}");
                }
            }
        }
        assert!(aborting > 0, "the profile planned no aborting attempts");
    }

    /// Stream ramp-up and restart delays run: every root carries its slot
    /// facts, its own restart-delay draw and its root-session final node.
    #[tokio::test]
    async fn stream_roots_carry_their_pacing_facts() {
        let dir = tempfile::tempdir().unwrap();
        let text = SMALL_PROFILE.replacen(
            "concurrent_sessions = 1\n",
            "concurrent_sessions = 1\nstartup_interval_ms = 10\nrestart_delay_ms = { kind = \"fixed\", value = 25 }\nduration_minutes = 0.5\n",
            1,
        );
        let path = write_profile(&dir, &text);
        let prepared = run(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .unwrap();
        let planner = load_planner(&path).unwrap();
        for (index, program) in prepared.bundle.programs.iter().enumerate() {
            let tree = planner.plan_tree(index).unwrap();
            let start = program.driver.stream_start().expect("stream facts");
            assert_eq!(start.tree_index, index as u64);
            assert_eq!(start.concurrent_streams, 1);
            assert_eq!(start.startup_interval_ms, 10);
            assert_eq!(start.restart_delay_ms, 25);
            assert_eq!(start.start_deadline_ms, Some(30_000));
            assert_eq!(start.anchor_node_id, tree.nodes[tree.root_final].node_id);
            assert!(
                program
                    .profiling
                    .graph
                    .nodes
                    .contains_key(&start.anchor_node_id)
            );
            assert_eq!(program.profiling.arrival_offset_ns, None);
        }
    }

    /// A duration-bounded stream has no finite tree count, so the run accepts
    /// it by carrying a plan-on-demand recipe instead of lowered
    /// programs: the bundle holds no programs, the recipe owns the growable
    /// catalog the executor reads, and no tree is lowered up front. Inspection
    /// keeps the eager refusal, because it needs a finite plan to render.
    #[tokio::test]
    async fn a_duration_bounded_stream_is_accepted_with_a_lazy_recipe() {
        let dir = tempfile::tempdir().unwrap();
        let text = SMALL_PROFILE.replacen(
            "num_sessions = 2\n",
            "startup_interval_ms = 10\nduration_minutes = 0.5\n",
            1,
        );
        let path = write_profile(&dir, &text);

        let prepared = run(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .unwrap();
        assert!(
            prepared.bundle.programs.is_empty(),
            "a lazily planned stream lowers no program up front"
        );
        assert!(
            prepared.lazy_recipe.is_some(),
            "a duration-bounded stream carries the plan-on-demand recipe"
        );
        assert!(
            prepared.catalog.is_some(),
            "the recipe's growable catalog is handed to the executor"
        );
        assert_eq!(prepared.bundle.metadata.root_count, 0);
        assert_eq!(prepared.bundle.metadata.node_count, 0);

        let refused = inspect(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .expect_err("inspection needs a finite plan to render");
        assert!(
            refused.to_string().contains("finite tree count"),
            "inspection must keep the eager finite-tree-count refusal: {refused}"
        );
    }

    /// A `source_paced` phase's `concurrency` replaces the streams profile's
    /// `concurrent_sessions` before planning, so every root's stream facts
    /// carry it; an arrival profile refuses it.
    #[tokio::test]
    async fn a_phase_concurrency_overrides_the_stream_count() {
        let tokenizer = TiktokenTokenizer::builtin();
        let run_with = |raw: Box<RawValue>, concurrency: usize| {
            let tokenizer = &tokenizer;
            async move {
                GeneratedAgentRunnerGraphInputAdapter
                    .load_for_endpoint_with_policy(
                        &raw,
                        &GraphInputContext {
                            tokenizer,
                            run_random_seed: None,
                            load_timing: None,
                        },
                        "chat",
                        GraphInputExecutionPolicy {
                            source_paced_concurrency: Some(concurrency),
                            ..GraphInputExecutionPolicy::default()
                        },
                    )
                    .await
            }
        };
        let dir = tempfile::tempdir().unwrap();
        let streams = write_profile(&dir, SMALL_PROFILE);
        let prepared = run_with(input(&streams, json!({"execution_nonce": NONCE})), 2)
            .await
            .unwrap();
        assert!(!prepared.bundle.programs.is_empty());
        for program in &prepared.bundle.programs {
            let start = program.driver.stream_start().expect("stream facts");
            assert_eq!(start.concurrent_streams, 2);
        }
        let error = run_with(input(&streams, json!({"execution_nonce": NONCE})), 3)
            .await
            .expect_err("an override above num_sessions is refused");
        assert!(
            format!("{error:#}").contains("phase.concurrency"),
            "{error:#}"
        );

        let arrivals_dir = tempfile::tempdir().unwrap();
        let arrivals = write_profile(
            &arrivals_dir,
            &SMALL_PROFILE.replacen(
                "num_sessions = 2\nconcurrent_sessions = 1\n",
                "[load.arrivals]\nbucket_minutes = 1.0\nsessions_per_minute = [60.0]\n",
                1,
            ),
        );
        let error = run_with(input(&arrivals, json!({"execution_nonce": NONCE})), 2)
            .await
            .expect_err("an arrival profile refuses a concurrency override");
        assert!(
            format!("{error:#}").contains("arrival schedule"),
            "{error:#}"
        );
    }

    #[tokio::test]
    async fn refuses_unsupported_options_and_dataset_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        for (options, needle) in [
            (json!({"content": "token_ids"}), "dataset.options"),
            (json!({"salt": "fixed:x"}), "decimal digits"),
            (json!({"bogus": true}), "dataset.options"),
            (json!({"execution_nonce": "not-a-uuid"}), "not a UUID"),
        ] {
            let error = inspect(&input(&path, options)).await.unwrap_err();
            assert!(format!("{error:#}").contains(needle), "{needle}: {error:#}");
        }
        for (key, value) in [
            ("random_seed", json!(3)),
            ("cache_bust", json!({"enabled": true})),
            ("synthesis", json!({})),
            ("entries", json!(1)),
        ] {
            let mut object = json!({
                "type": "file", "format": FORMAT, "path": path, "sampling": "sequential",
            });
            object[key] = value;
            let error = inspect(&raw(object)).await.unwrap_err();
            assert!(error.to_string().contains(key), "{key}: {error:#}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn refuses_a_symlinked_profile() {
        let dir = tempfile::tempdir().unwrap();
        let target = write_profile(&dir, SMALL_PROFILE);
        let link = dir.path().join("link.toml");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(inspect(&input(&link, json!({}))).await.is_err());
    }

    #[tokio::test]
    async fn refuses_a_profile_over_one_mebibyte() {
        let dir = tempfile::tempdir().unwrap();
        let mut text = String::from(SMALL_PROFILE);
        text.push_str(&format!("# {}\n", "x".repeat(MAX_PROFILE_BYTES as usize)));
        let path = write_profile(&dir, &text);
        let error = inspect(&input(&path, json!({}))).await.unwrap_err();
        assert!(error.to_string().contains("reading"), "{error:#}");
    }

    #[tokio::test]
    async fn dynamo_session_final_marks_each_session_final_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let prepared = run(&input(
            &path,
            json!({"execution_nonce": NONCE, "dynamo_session_final": true}),
        ))
        .await
        .unwrap();
        let planner = load_planner(&path).unwrap();
        let tree = planner.plan_tree(0).unwrap();
        let graph = &prepared.bundle.programs[0].profiling.graph;
        for node in tree.nodes.iter() {
            let llm = graph.nodes[&node.node_id].as_llm().unwrap();
            assert_eq!(
                llm.metadata.contains_key("extra_headers_handle"),
                node.session_final,
                "node {}",
                node.node_id
            );
        }
    }

    /// The default: `dynamo_session_final` is off unless authored, and then no
    /// node carries the session-final header. The companion test above proves
    /// emission; this proves the option is what gates it, rather than the
    /// node's own `session_final` flag.
    #[tokio::test]
    async fn without_dynamo_session_final_no_request_carries_the_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, SMALL_PROFILE);
        let prepared = run(&input(&path, json!({"execution_nonce": NONCE})))
            .await
            .unwrap();
        let planner = load_planner(&path).unwrap();
        let tree = planner.plan_tree(0).unwrap();
        assert!(
            tree.nodes.iter().any(|node| node.session_final),
            "the profile plans a session-final node, so the check below is not vacuous"
        );
        let graph = &prepared.bundle.programs[0].profiling.graph;
        for node in tree.nodes.iter() {
            let llm = graph.nodes[&node.node_id].as_llm().unwrap();
            assert!(
                !llm.metadata.contains_key("extra_headers_handle"),
                "node {} carries headers although dynamo_session_final is off",
                node.node_id
            );
        }
    }

    /// The profile path is operator-supplied, and a Unix path component can
    /// carry a newline, an ESC or a BEL. The load refusal is console-bound and
    /// the graph layer's cause renderer preserves newlines for decoder spans,
    /// so the path must be neutralized where it is interpolated.
    #[cfg(unix)]
    #[test]
    fn a_load_refusal_neutralizes_an_authored_profile_path() {
        const AUTHORED: &str = "profile\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).toml";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AUTHORED);
        // A symlink is refused by the no-follow open, which is the arm that
        // names the path in its message.
        std::os::unix::fs::symlink("/nonexistent-target", &path).unwrap();

        let error = match load_generated_agent_planner(&path, None, None) {
            Ok(_) => panic!("a symlink is refused"),
            Err(error) => error,
        };
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("profile\u{FFFD}[2J"),
            "the authored path must still be named with the hazard replaced: {text:?}"
        );
    }

    #[tokio::test]
    async fn inspection_refuses_a_plan_over_the_run_wide_stored_token_bound() {
        // The adapter must refuse, naming the bound and the tree that reached
        // it, before lowering anything. The profile is one tree over the
        // run-wide bound; see the fixture for how its size is derived.
        let trees = over_bound::over_run_wide_bound_trees();
        let profile = over_bound::over_run_wide_bound_profile();
        let dir = tempfile::tempdir().unwrap();
        let path = write_profile(&dir, &profile);
        for prepared in [
            inspect(&input(&path, json!({}))).await,
            run(&input(&path, json!({"execution_nonce": NONCE}))).await,
        ] {
            let message = format!("{:#}", prepared.unwrap_err());
            assert!(
                message.contains("stored unique prompt tokens")
                    && message.contains(&limits().unwrap().eager_stored_tokens.to_string())
                    && message.contains(&format!("tree {}", trees - 1)),
                "unexpected error: {message}"
            );
        }
    }
}
