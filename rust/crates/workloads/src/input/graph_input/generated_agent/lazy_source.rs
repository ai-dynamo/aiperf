// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The lazily planned `generated_agent` stream source for duration-bounded
//! streams.
//!
//! [`super::lazy`] holds the bounded planning engine; this module is the
//! [`GraphTraceSource`] that drives it. A duration-bounded stream has no finite
//! tree count, so nothing can be lowered up front: the source plans tree `i`
//! when its stream slot first asks for it, lowers it on the graph executor's
//! local thread, publishes its segment layer into the run's
//! [`SegmentCatalog`], and removes that layer when the trace completes.
//!
//! Three properties are enforced here, not in the pump:
//!
//! - **Lookahead.** The pump bounds the window by count and by stored tokens;
//!   this source applies the time half against the injected clock. A tree is
//!   *lowered* — text synthesized and segments interned — only once its slot
//!   starts within [`LOAD_AHEAD_NS`], which is the oracle's rule: it loads a
//!   chunk when `start <= now + LOAD_AHEAD`. Lowering inside the window
//!   is what keeps synthesis off the dispatch path.
//! - **Layer lifecycle.** The run-lifetime base layer — the shared system and
//!   tool-catalog message every tree opens with — is sealed once and never removed. Each tree's content goes into its own
//!   private layer, which is removed when the trace completes or when the tree
//!   is retired unstarted — the executor cannot be handed a handle into a
//!   removed layer, because a worker re-snapshots the catalog at trace start
//!   and its snapshot pins what it names.
//! - **Threading.** Live-clock planning runs on the blocking pool; virtual-clock
//!   planning is polled by the consumer, with the same pure planning body. Text
//!   lowering and segment interning stay on this thread, because lowering is a
//!   `&self` method on a deliberately `!Send` source whose per-tree state cannot
//!   cross to the blocking pool: the trace-instance sequence is an
//!   `Rc<Cell<u64>>` minted inside the lowering path, beside the `Rc<dyn Clock>`
//!   and the `RefCell` content and stream state the path borrows.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, ensure};
use async_trait::async_trait;

use crate::graph::generated_agent::plan::TreeTruncation;
use crate::graph::generated_agent::{HeaderDialect, PlannedTree};
use crate::graph::recorded_trace::PromptCorpus;
use crate::graph::recorded_trace::content::CorpusShared;
use crate::graph::recorded_trace::trie::graph_plan;
use crate::graph::stream_source::StreamAnchorBoard;
use crate::graph::workload::{GraphTraceInstanceSequence, GraphTraceSource, GraphWorkloadError};
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::driver::StreamStart;
use aiperf_core::model::graph::model::{GraphRecord, GraphTraceProgram};
use aiperf_core::segment_store::catalog::SegmentCatalog;

use super::lazy::{
    LOAD_AHEAD_NS, LazyTreePlanPump, LookaheadBounds, PlanDispatch, PlannedUnit, TreePlanSource,
};
use super::tokens::TokenContent;
use super::{LoweringContent, LoweringSettings, lower_tree, trace_id};
use crate::input::graph_input::LazyGraphTraceSourceFactory;
use aiperf_core::fsio::results_root::PreparedResultsRoot;

const NS_PER_MS: i64 = 1_000_000;

/// The artifact a duration-bounded stream publishes its cut-short trees to.
///
/// The plan-context artifact names it at startup, because it cannot list trees
/// the run has not yet planned.
const TRUNCATIONS_ARTIFACT: &str = "generated_agent_lazy_truncations.json";

/// The truncations of every tree a run's lazy sources planned, and where to
/// publish them.
///
/// One report is shared by every phase's source, because the artifact is
/// published once per run and refuses to replace an existing file. A warmup
/// phase only contributes its trees (planned at `WARMUP_TREE_OFFSET + i`, the
/// index the eager context artifact also reports them under); the first
/// profiling phase to finish publishes the merged set.
///
/// Supported shape: a later profiling phase may only re-plan trees the first
/// one already reached. Phases over the same stream horizon plan the same tree
/// indices and report nothing new; a later phase that plans past the first
/// phase's horizon and cuts short a tree the published artifact does not list
/// fails the run instead, because the artifact cannot be replaced and silently
/// dropping that truncation would under-report the plan.
pub(crate) struct LazyTruncationReport {
    /// The protected results root; `None` when the run has no results root
    /// (tests and paths that do not prepare one), in which case publication is
    /// skipped explicitly rather than failed.
    root: Option<Arc<PreparedResultsRoot>>,
    state: Mutex<ReportState>,
}

#[derive(Default)]
struct ReportState {
    trees: BTreeMap<u64, TreeTruncation>,
    /// The trees the published artifact listed.
    published: Option<BTreeMap<u64, TreeTruncation>>,
}

impl LazyTruncationReport {
    /// A report that publishes below `root`, or skips publication without one.
    #[must_use]
    pub(crate) fn new(root: Option<Arc<PreparedResultsRoot>>) -> Arc<Self> {
        Arc::new(Self {
            root,
            state: Mutex::new(ReportState::default()),
        })
    }

    /// Fold one finished phase's truncations in and publish when due.
    fn finish_phase(
        &self,
        is_warmup: bool,
        trees: &BTreeMap<u64, TreeTruncation>,
    ) -> Result<(), GraphWorkloadError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| GraphWorkloadError("generated_agent truncation report poisoned".into()))?;
        state
            .trees
            .extend(trees.iter().map(|(index, reason)| (*index, *reason)));
        if is_warmup {
            return Ok(());
        }
        let Some(root) = &self.root else {
            return Ok(());
        };
        if let Some(published) = &state.published {
            // A later profiling phase cannot replace the artifact; it may only
            // add nothing to it. Truncations that would go unreported fail closed.
            return if state
                .trees
                .keys()
                .all(|index| published.contains_key(index))
            {
                Ok(())
            } else {
                Err(GraphWorkloadError(format!(
                    "generated_agent truncations of a later phase cannot be added to the \
                     already published {TRUNCATIONS_ARTIFACT}: a later profiling phase planned \
                     past the first profiling phase's horizon and cut short a tree the artifact \
                     does not list"
                )))
            };
        }
        let report = serde_json::json!({
            "evaluated": true,
            "trees": state
                .trees
                .iter()
                .map(|(index, reason)| serde_json::json!({ "tree": index, "reason": reason.as_str() }))
                .collect::<Vec<_>>(),
        });
        let bytes = serde_json::to_vec_pretty(&report).map_err(|error| {
            GraphWorkloadError(format!(
                "generated_agent truncation report did not serialize: {error}"
            ))
        })?;
        root.publish_artifact(Path::new(TRUNCATIONS_ARTIFACT), &bytes)
            .map_err(|error| {
                GraphWorkloadError(format!(
                    "generated_agent could not publish {TRUNCATIONS_ARTIFACT}: {error:#}"
                ))
            })?;
        state.published = Some(state.trees.clone());
        Ok(())
    }
}

/// The tree index the warmup set starts at.
///
/// Warmup tree `i` is planned at index `2^40 + i`, so it shares no repository,
/// session or history label with the profiling tree of the same ordinal.
const WARMUP_TREE_OFFSET: u64 = 1 << 40;

/// Everything a lazily planned stream phase needs, resolved once at load time.
///
/// Every field is owned or `Send + Sync`, so the recipe crosses to the blocking
/// pool and can be shared by every phase of the run. The tokenizer is
/// deliberately absent: it is built from the run request's model binding rather
/// than from the profile, so the factory binds it when the phase's source is
/// built instead of the recipe carrying it.
#[derive(Clone)]
pub(crate) struct LazyGeneratedAgentRecipe {
    planner: Arc<dyn TreePlanSource>,
    corpus: PromptCorpus,
    content_seed: u64,
    salt: u64,
    block_size: usize,
    shared_prefix_blocks: usize,
    shared_chain: std::collections::HashSet<u64>,
    dialect: HeaderDialect,
    dynamo_session_final: bool,
    run_identity: String,
    warmup_run_identity: String,
    /// Token mode's dictionary, built and logged once at load; `None` lowers
    /// text from the content corpus.
    token_content: Option<TokenContent>,
    /// Closed-loop stream facts, from the profile's resolved load.
    concurrent_streams: usize,
    startup_interval_ms: u64,
    start_deadline_ms: Option<u64>,
    /// This worker group's modulo partition over the stream slots.
    group: usize,
    groups: usize,
    /// The run's growable catalog, already carrying its sealed base layer.
    ///
    /// The same catalog is handed to the executor, so a worker reads exactly
    /// the layers this source publishes.
    catalog: SegmentCatalog,
    /// The count and stored-token halves of the lookahead window.
    bounds: LookaheadBounds,
}

/// The resolved inputs one [`LazyGeneratedAgentRecipe`] is assembled from.
///
/// Named fields rather than a positional constructor: the recipe takes several
/// adjacent same-typed pairs — `content_seed`/`salt`, `block_size`/
/// `shared_prefix_blocks`, `concurrent_streams`/`startup_interval_ms`,
/// `group`/`groups`, and the two run identities — where a swapped pair would be
/// a silently wrong run rather than a compile error.
pub(super) struct LazyGeneratedAgentRecipeParts {
    pub planner: Arc<dyn TreePlanSource>,
    pub corpus: PromptCorpus,
    pub content_seed: u64,
    pub salt: u64,
    pub block_size: usize,
    pub shared_prefix_blocks: usize,
    pub shared_chain: std::collections::HashSet<u64>,
    pub dialect: HeaderDialect,
    pub dynamo_session_final: bool,
    pub run_identity: String,
    pub warmup_run_identity: String,
    pub token_content: Option<TokenContent>,
    pub concurrent_streams: usize,
    pub startup_interval_ms: u64,
    pub start_deadline_ms: Option<u64>,
    pub group: usize,
    pub groups: usize,
    pub catalog: SegmentCatalog,
}

impl LazyGeneratedAgentRecipe {
    /// Assemble the recipe for one resolved duration-bounded stream profile.
    pub(super) fn new(parts: LazyGeneratedAgentRecipeParts) -> Self {
        Self {
            planner: parts.planner,
            corpus: parts.corpus,
            content_seed: parts.content_seed,
            salt: parts.salt,
            block_size: parts.block_size,
            shared_prefix_blocks: parts.shared_prefix_blocks,
            shared_chain: parts.shared_chain,
            dialect: parts.dialect,
            dynamo_session_final: parts.dynamo_session_final,
            run_identity: parts.run_identity,
            warmup_run_identity: parts.warmup_run_identity,
            token_content: parts.token_content,
            concurrent_streams: parts.concurrent_streams,
            startup_interval_ms: parts.startup_interval_ms,
            start_deadline_ms: parts.start_deadline_ms,
            group: parts.group,
            groups: parts.groups,
            catalog: parts.catalog,
            bounds: LookaheadBounds::spec_default(),
        }
    }

    /// A copy with its own catalog writers over the same immutable base.
    ///
    /// The source publishes and removes tree layers while it runs, so a
    /// participant that shares this recipe's catalog would continue another
    /// participant's layer numbering and could remove a layer still in use.
    /// The returned catalog must accompany the derived source.
    pub(crate) fn fresh(&self) -> Result<(Self, SegmentCatalog)> {
        let mut recipe = self.clone();
        recipe.catalog = self.catalog.fork()?;
        let catalog = recipe.catalog.clone();
        Ok((recipe, catalog))
    }

    /// Override the worker-group partition, for the multi-group tests.
    #[cfg(test)]
    pub(super) fn set_worker_groups(&mut self, group: usize, groups: usize) {
        self.group = group;
        self.groups = groups;
    }

    /// Override the window's stored-token budget, for the small-budget tests.
    #[cfg(test)]
    pub(super) fn set_stored_token_budget(&mut self, stored_token_budget: u64) {
        self.bounds.stored_token_budget = stored_token_budget;
    }
}

/// Builds one phase's lazily planned `generated_agent` stream source.
pub(crate) struct LazyGeneratedAgentSourceFactory {
    recipe: Arc<LazyGeneratedAgentRecipe>,
    tokenizer: Arc<dyn TextTokenizer>,
    report: Arc<LazyTruncationReport>,
}

impl LazyGeneratedAgentSourceFactory {
    /// Bind the recipe to the run's tokenizer and results root.
    ///
    /// `results_root` is where the cut-short tree report is published; `None`
    /// skips that publication.
    #[must_use]
    pub(crate) fn new(
        recipe: Arc<LazyGeneratedAgentRecipe>,
        tokenizer: Arc<dyn TextTokenizer>,
        results_root: Option<Arc<PreparedResultsRoot>>,
    ) -> Self {
        Self {
            recipe,
            tokenizer,
            report: LazyTruncationReport::new(results_root),
        }
    }
}

impl LazyGraphTraceSourceFactory for LazyGeneratedAgentSourceFactory {
    fn build(
        &self,
        is_warmup: bool,
        clock: Rc<dyn Clock>,
        board: StreamAnchorBoard,
        instances: GraphTraceInstanceSequence,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
    ) -> Result<Rc<dyn GraphTraceSource>> {
        Ok(Rc::new(LazyGeneratedAgentSource::new(
            Arc::clone(&self.recipe),
            Arc::clone(&self.tokenizer),
            Arc::clone(&self.report),
            is_warmup,
            clock,
            board,
            instances,
            session_limit,
            request_limit,
        )?))
    }
}

/// One closed-loop stream slot.
///
/// A slot starts tree `number + ordinal × concurrent_streams`; unlike the eager
/// source there is no queue, because the tree at that index is planned on
/// demand rather than lowered up front.
struct LazySlot {
    /// Global slot number, which sets the startup offset.
    number: u64,
    /// Rounds this slot has started.
    ordinal: u64,
    /// When the slot's next tree may start; `None` while its predecessor's
    /// anchor is pending.
    ready_at_ns: Option<i64>,
    /// A settled predecessor anchor whose successor plan was not resident.
    ///
    /// The successor's restart delay is only known from its plan, and the
    /// window is a cap rather than a promise that every slot's plan fits at
    /// once, so a release can arrive before that plan does. Holding the anchor
    /// here keeps the slot unready until the plan lands, instead of pacing the
    /// successor as if it had no delay.
    deferred_release_ns: Option<i64>,
    /// Whether the slot will start nothing more.
    is_done: bool,
    /// Whether the slot has been given a start time.
    ///
    /// The window's budget caps how many slots may hold a tree at once, and a
    /// slot that has emitted and is waiting for its trace to complete has
    /// neither a start time nor a held anchor, so it is indistinguishable from
    /// one that has never started. This is what tells them apart.
    established: bool,
}

/// A tree whose content is lowered, published and waiting for its start.
///
/// The entry outlives the emit: its layer stays pinned in the catalog until the
/// trace completes, which is what lets the executor read content the source has
/// already stopped planning.
struct LoweredTree {
    /// The program handed to the executor when the slot starts.
    ///
    /// Taken by [`LazyGeneratedAgentSource::take_program`] at the emit, so the
    /// entry holds `None` from then until the trace settles. The rest of the
    /// entry outlives the program: the layer stays pinned in the catalog and
    /// the anchor and request count still drive settlement.
    program: Option<GraphTraceProgram>,
    /// The instance trace id the program was minted under.
    trace_id: String,
    /// The catalog layer this tree's content lives in, or `None` when lowering
    /// interned nothing and so consumed no layer ordinal.
    ///
    /// Text mode interns every message segment; token mode interns each node's
    /// raw `nvext.token_data` body instead of its text, so it consumes a layer
    /// too.
    layer: Option<u32>,
    /// Static requests the tree will issue.
    requests: u64,
    /// The node whose terminal releases the slot's successor.
    anchor_node_id: String,
}

/// The source's closed-loop pacing state.
struct LazyStreamState {
    origin_ns: Option<i64>,
    slots: Vec<LazySlot>,
    /// In-flight trace id -> slot whose successor it gates.
    gating: HashMap<String, usize>,
    admitted_roots: u64,
    admitted_requests: u64,
}

/// One turn of the pacing state machine.
enum LazyStep {
    /// Start the lowered tree minted under this trace identity.
    Emit { trace_id: String },
    /// Nothing may start yet; wake at this instant, or on the next anchor.
    Wait(Option<i64>),
    /// State changed without producing work; run the machine again.
    Retry,
    /// No slot will start anything more.
    Finished,
}

/// Plans, lowers and paces a duration-bounded `generated_agent` stream.
struct LazyGeneratedAgentSource {
    recipe: Arc<LazyGeneratedAgentRecipe>,
    /// Text mode's content corpus, built once for the phase; `None` in token
    /// mode, which derives its exact IDs from the salted labels instead.
    ///
    /// It is built here rather than per tree because the corpus is
    /// seed-dependent and procedurally generated: the process corpus cache in
    /// `crate::dataset::synthesis::corpus` keys it on the seed rather than on
    /// fixed text, so a repeat build is a hit, but a per-tree rebuild would
    /// still copy the whole token stream out of the cache for every tree. Each
    /// tree still gets its own [`CorpusContentSynthesizer`] from
    /// [`CorpusShared::synthesizer`] — a private block cache over the shared
    /// corpus, which is byte-identical to the eager path's single long-lived
    /// synthesizer because the cache is a pure memoization keyed by
    /// `(scope, hash, block_size)`.
    corpus: Option<CorpusShared<'static>>,
    clock: Rc<dyn Clock>,
    board: StreamAnchorBoard,
    instances: GraphTraceInstanceSequence,
    catalog: SegmentCatalog,
    settings: LoweringSettings,
    /// Token mode's dictionary, built once; `None` in text mode.
    token_content: Option<RefCell<TokenContent>>,
    pump: RefCell<LazyTreePlanPump>,
    /// Planner indices asked of the pump and not yet answered.
    ///
    /// The pump plans exactly what it is asked for, so an index still in flight
    /// must not be asked for again. This is what keeps the window's retention
    /// bounded by the slot count: the source asks for one tree per slot that
    /// needs one and holds nothing beyond that.
    requested: RefCell<BTreeSet<u64>>,
    /// Plans pulled from the pump but not yet lowered, keyed by tree index.
    pending: RefCell<BTreeMap<u64, PlannedUnit>>,
    /// Lowered trees, keyed by tree index: the unstarted ones plus the in-flight
    /// ones whose layer is still pinned.
    lowered: RefCell<BTreeMap<u64, LoweredTree>>,
    /// The trees this source planned and a per-tree limit cut short, keyed
    /// by planner tree index and recorded when the tree is lowered. A tree that
    /// was never planned has no entry.
    truncations: RefCell<BTreeMap<u64, TreeTruncation>>,
    /// The run-wide report [`GraphTraceSource::finish`] publishes through.
    report: Arc<LazyTruncationReport>,
    state: RefCell<LazyStreamState>,
    /// The planner index of the first tree this source plans.
    ///
    /// Zero for a profiling phase. A warmup phase plans the disjoint warmup
    /// tree set, whose planner indices start at [`WARMUP_TREE_OFFSET`]
    /// (`plan_warmup_tree`), so every planner index this source names is
    /// `tree_index_base + slot + ordinal * C`.
    tree_index_base: u64,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    is_warmup: bool,
    is_pump_done: Cell<bool>,
}

impl LazyGeneratedAgentSource {
    /// Build against the injected clock's progress discipline.
    ///
    /// A virtual participant must finish pure planning on its own reactor;
    /// otherwise it could park with no host-visible wakeup while an OS thread
    /// is still planning. Live execution retains blocking-pool planning.
    #[allow(clippy::too_many_arguments)]
    fn new(
        recipe: Arc<LazyGeneratedAgentRecipe>,
        tokenizer: Arc<dyn TextTokenizer>,
        report: Arc<LazyTruncationReport>,
        is_warmup: bool,
        clock: Rc<dyn Clock>,
        board: StreamAnchorBoard,
        instances: GraphTraceInstanceSequence,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
    ) -> Result<Self> {
        let dispatch = if clock.is_virtual() {
            PlanDispatch::Inline
        } else {
            PlanDispatch::Blocking
        };
        Self::build(
            recipe,
            tokenizer,
            report,
            is_warmup,
            clock,
            board,
            instances,
            session_limit,
            request_limit,
            dispatch,
        )
    }

    /// Build a source that plans inline, on the source's own task.
    ///
    /// Test-only. Tests assert on the source's progress within a fixed poll
    /// budget, so the plan has to run where the polls can reach it rather than
    /// on a blocking-pool thread.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new_inline(
        recipe: Arc<LazyGeneratedAgentRecipe>,
        tokenizer: Arc<dyn TextTokenizer>,
        report: Arc<LazyTruncationReport>,
        is_warmup: bool,
        clock: Rc<dyn Clock>,
        board: StreamAnchorBoard,
        instances: GraphTraceInstanceSequence,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
    ) -> Result<Self> {
        Self::build(
            recipe,
            tokenizer,
            report,
            is_warmup,
            clock,
            board,
            instances,
            session_limit,
            request_limit,
            PlanDispatch::Inline,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        recipe: Arc<LazyGeneratedAgentRecipe>,
        tokenizer: Arc<dyn TextTokenizer>,
        report: Arc<LazyTruncationReport>,
        is_warmup: bool,
        clock: Rc<dyn Clock>,
        board: StreamAnchorBoard,
        instances: GraphTraceInstanceSequence,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
        dispatch: PlanDispatch,
    ) -> Result<Self> {
        ensure!(
            recipe.concurrent_streams > 0,
            "generated_agent stream pacing requires at least one concurrent stream"
        );
        // The run-lifetime base layer — the shared system and tool-catalog
        // message — is sealed once, at load time,
        // and never removed; every tree layer is therefore private and
        // independently removable.
        let catalog = recipe.catalog.clone();
        let settings = LoweringSettings {
            suppress_preparation_timing: false,
            block_size: recipe.block_size,
            shared_prefix_blocks: recipe.shared_prefix_blocks,
            shared_chain: recipe.shared_chain.clone(),
            salt: recipe.salt,
            dialect: recipe.dialect,
            dynamo_session_final: recipe.dynamo_session_final,
            run_identity: if is_warmup {
                recipe.warmup_run_identity.clone()
            } else {
                recipe.run_identity.clone()
            },
        };
        let token_content = recipe.token_content.clone().map(RefCell::new);
        let corpus = match &recipe.token_content {
            None => Some(
                CorpusShared::new_owned(Arc::clone(&tokenizer), recipe.corpus, recipe.content_seed)
                    .map_err(|error| {
                        anyhow!("generated_agent lazy content corpus is unavailable: {error}")
                    })?,
            ),
            Some(_) => None,
        };
        // Worker group `g` of `G` owns the stream slots `s ≡ g (mod G)`, so a
        // stream's chain of trees stays on one group, and each slot keeps its
        // global number and therefore its startup offset.
        let slots: Vec<LazySlot> = (0..recipe.concurrent_streams)
            .filter(|number| recipe.groups <= 1 || number % recipe.groups == recipe.group)
            .map(|number| LazySlot {
                number: number as u64,
                ordinal: 0,
                ready_at_ns: None,
                deferred_release_ns: None,
                is_done: false,
                established: false,
            })
            .collect();
        // The window holds three things at once: the pump's channel, one plan
        // per stream slot in `pending`, and the lowered trees in `lowered`.
        // `lowered` holds up to two per slot — the tree of a trace that has
        // started and not yet completed, plus the next tree waiting for its
        // window. Only the second is planned-but-unstarted, and only those count
        // against `MAX_UNSTARTED_TREES` (a started trace is not counted against
        // the bound), so the slot count is what the channel is
        // sized down by, twice over, with one more for the send in flight.
        //
        // That sum only holds because `needed_indices` asks for a slot's next
        // tree exactly when its window has opened or when the slot is holding a
        // settled anchor, and because the pump plans only what it is asked for.
        // The source therefore has at most one plan in flight per live slot, and
        // `pending` cannot grow past the slot count however far the fastest slot
        // runs ahead.
        //
        // One plan and one lowered tree per live slot is a reservation, not a
        // preference: a slot cannot run without its tree, so a budget below the
        // reservation cannot be honoured by running fewer trees — only by
        // running fewer streams. The budget is therefore the larger of the
        // configured bound and the reservation. Clamping the reservation to the
        // bound instead is what silently drops streams: the slots past the clamp
        // are never established, so a run authored at `--concurrency 300` drives
        // 255 streams while recording that it was asked for 300. The reservation
        // exceeds the default bound of 256 above roughly 128 streams, so that is
        // where the window grows past it; at or below that the budget is
        // unchanged.
        //
        // The reservation is what makes every slot establishable on the first
        // turn: the budget is at least `2 * slots.len() + 1`, so the unstarted
        // bound the pump sees is at least one and the source's own share is at
        // least the slot count. `establish_due_slots` therefore stamps every
        // slot without a cap of its own -- a cap there could only ever refuse a
        // slot that has to run, and nothing re-establishes one it refused.
        let reservation = 2 * slots.len() + 1;
        let budget = recipe.bounds.max_unstarted_trees.max(reservation);
        let bounds = LookaheadBounds {
            max_unstarted_trees: budget.saturating_sub(reservation).max(1),
            stored_token_budget: recipe.bounds.stored_token_budget,
        };
        let tree_index_base = if is_warmup { WARMUP_TREE_OFFSET } else { 0 };
        let planner: Arc<dyn TreePlanSource> = Arc::clone(&recipe.planner);
        let pump = LazyTreePlanPump::spawn_with(planner, bounds, dispatch);
        Ok(Self {
            recipe,
            corpus,
            clock,
            board,
            instances,
            catalog,
            settings,
            token_content,
            pump: RefCell::new(pump),
            requested: RefCell::new(BTreeSet::new()),
            pending: RefCell::new(BTreeMap::new()),
            lowered: RefCell::new(BTreeMap::new()),
            truncations: RefCell::new(BTreeMap::new()),
            report,
            state: RefCell::new(LazyStreamState {
                origin_ns: None,
                slots,
                gating: HashMap::new(),
                admitted_roots: 0,
                admitted_requests: 0,
            }),
            session_limit,
            request_limit,
            is_warmup,
            tree_index_base,
            is_pump_done: Cell::new(false),
        })
    }

    /// Concurrent stream slots (`C`).
    fn streams(&self) -> u64 {
        self.recipe.concurrent_streams as u64
    }

    /// The planner index of the tree a slot starts next.
    ///
    /// The planner indexes trees by slot first (`index % C` is the slot), so a
    /// slot's `ordinal`-th tree is `slot + ordinal * C` above the phase's base.
    fn tree_index(&self, slot: &LazySlot) -> u64 {
        self.tree_index_base + slot.number + slot.ordinal * self.streams()
    }

    /// Whether this phase's worker group owns the tree at planner `index`.
    ///
    /// Mirrors `TreePlanner::worker_group_owns`: the slot a tree runs on is its
    /// index modulo the stream count, and a group owns the slots in its modulo
    /// residue. A tree another group owns is never lowered or emitted here, so
    /// its plan must not be held either.
    fn owns_tree(&self, index: u64) -> bool {
        let groups = self.recipe.groups;
        if groups <= 1 {
            return true;
        }
        let ordinal = index.saturating_sub(self.tree_index_base);
        let slot = ordinal % self.streams().max(1);
        slot % groups as u64 == self.recipe.group as u64
    }

    /// Release a slot once its predecessor's anchor settles.
    ///
    /// The successor's own restart delay is read from its plan, which the
    /// lookahead window pulls. The window is a cap and not a promise that every
    /// slot's plan is resident at once, so the plan may not have arrived when
    /// the anchor does: the anchor is then held on the slot and resolved by
    /// [`Self::resolve_deferred_releases`] once the plan lands. Pacing the
    /// successor as though it had no delay would start it early and break the
    /// oracle's schedule. This is the oracle's `successor(chunk)`, which plans
    /// the next tree to learn its delay and defers loading it.
    fn release(&self, state: &mut LazyStreamState, slot: usize, at_ns: i64) {
        let Some(entry) = state.slots.get_mut(slot) else {
            return;
        };
        if entry.is_done {
            return;
        }
        let next = self.tree_index(entry);
        let delay_ms = self
            .pending
            .borrow()
            .get(&next)
            .map(|unit| unit.tree.restart_delay_ms);
        match delay_ms {
            Some(delay_ms) => {
                let delay = i64::try_from(delay_ms)
                    .unwrap_or(i64::MAX)
                    .saturating_mul(NS_PER_MS);
                entry.ready_at_ns = Some(at_ns.saturating_add(delay));
                entry.deferred_release_ns = None;
            }
            None => {
                entry.ready_at_ns = None;
                entry.deferred_release_ns = Some(at_ns);
            }
        }
    }

    /// Resolve the anchors held by [`Self::release`] whose plan has now arrived.
    ///
    /// Returns whether any slot became ready, so a caller that would otherwise
    /// idle can tell that the window moved.
    fn resolve_deferred_releases(&self, state: &mut LazyStreamState) -> bool {
        let pending = self.pending.borrow();
        let mut resolved = false;
        for entry in &mut state.slots {
            let Some(at_ns) = entry.deferred_release_ns else {
                continue;
            };
            if entry.is_done {
                entry.deferred_release_ns = None;
                continue;
            }
            let Some(unit) = pending.get(&self.tree_index(entry)) else {
                continue;
            };
            let delay = i64::try_from(unit.tree.restart_delay_ms)
                .unwrap_or(i64::MAX)
                .saturating_mul(NS_PER_MS);
            entry.ready_at_ns = Some(at_ns.saturating_add(delay));
            entry.deferred_release_ns = None;
            resolved = true;
        }
        resolved
    }

    /// Consume every anchor the board has recorded since the last turn.
    fn absorb_anchors(&self, state: &mut LazyStreamState) {
        for (trace_id, at_ns) in self.board.drain() {
            if let Some(slot) = state.gating.remove(&trace_id) {
                self.release(state, slot, at_ns);
            }
        }
    }

    /// Stop a slot, releasing the unstarted tree it was waiting on.
    fn retire_slot(&self, state: &mut LazyStreamState, slot: usize) {
        let Some(entry) = state.slots.get_mut(slot) else {
            return;
        };
        entry.is_done = true;
        entry.ready_at_ns = None;
        entry.deferred_release_ns = None;
        let index = self.tree_index(entry);
        self.pending.borrow_mut().remove(&index);
        if let Some(tree) = self.lowered.borrow_mut().remove(&index) {
            self.remove_layer(tree.layer, &tree.trace_id);
        }
    }

    /// Fix the phase's origin, once.
    ///
    /// The window's demand is expressed in terms of each slot's start time, so
    /// this has to have run before [`Self::needed_indices`] can answer: a slot
    /// with no start time yet is not "not needed", it is "not yet known to be
    /// needed". Leaving it to [`Self::step`] would let `prefetch` conclude on
    /// its first turn that the phase needs nothing, ask the pump for nothing,
    /// and return; `step` would then set the start times, find no lowered tree,
    /// and report `Retry`, leaving the caller parked with no request
    /// outstanding and no anchor in flight — a deadlock on the first emission.
    fn establish_origin(&self, state: &mut LazyStreamState) -> i64 {
        if let Some(origin) = state.origin_ns {
            return origin;
        }
        let now = self.clock.now_ns();
        state.origin_ns = Some(now);
        now
    }

    /// Give a start time to every slot that has none yet, once.
    ///
    /// A slot with no start time is neither a candidate for [`Self::step`] nor
    /// "needed" by [`Self::needed_indices`], so this is what brings a slot into
    /// the run at all. It is the only thing that does, which is why it may not
    /// withhold one (see the constructor).
    fn establish_due_slots(&self, state: &mut LazyStreamState, now: i64) {
        let startup = i64::try_from(self.recipe.startup_interval_ms)
            .unwrap_or(i64::MAX)
            .saturating_mul(NS_PER_MS);
        for entry in &mut state.slots {
            if entry.established || entry.is_done {
                continue;
            }
            let slot = i64::try_from(entry.number).unwrap_or(i64::MAX);
            entry.ready_at_ns = Some(now.saturating_add(startup.saturating_mul(slot)));
            entry.established = true;
        }
    }

    /// One turn of the pacing state machine.
    fn step(&self) -> Result<LazyStep, GraphWorkloadError> {
        let now = self.clock.now_ns();
        let mut state = self.state.borrow_mut();
        let origin = self.establish_origin(&mut state);
        self.establish_due_slots(&mut state, origin);
        self.absorb_anchors(&mut state);
        // An anchor absorbed above may have arrived before its successor's plan
        // did, in which case `release` held it on the slot. Resolve those now
        // that the window has had its turn to pull them.
        self.resolve_deferred_releases(&mut state);
        if self
            .session_limit
            .is_some_and(|limit| state.admitted_roots >= limit)
        {
            return Ok(LazyStep::Finished);
        }
        let candidate = state
            .slots
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.is_done)
            .filter_map(|(slot, entry)| entry.ready_at_ns.map(|at| (at, slot)))
            .min();
        let Some((ready_at, slot)) = candidate else {
            let any_gated = state.slots.iter().any(|entry| !entry.is_done);
            return Ok(if any_gated {
                LazyStep::Wait(None)
            } else {
                LazyStep::Finished
            });
        };
        // A warmup phase is bounded by its own request or session count, never
        // by the profile's stream duration, so its roots carry no start
        // deadline (the eager path writes `None` for them too).
        if let Some(deadline_ms) = self.recipe.start_deadline_ms.filter(|_| !self.is_warmup) {
            let deadline = origin.saturating_add(
                i64::try_from(deadline_ms)
                    .unwrap_or(i64::MAX)
                    .saturating_mul(NS_PER_MS),
            );
            // A root starts at the later of its eligibility and the instant
            // this turn runs: a turn that wakes late (or waited on the pump
            // to lower the tree) admits at `now`, not at `ready_at`, so both
            // are held to the deadline.
            if ready_at.max(now) >= deadline {
                self.retire_slot(&mut state, slot);
                return Ok(LazyStep::Retry);
            }
        }
        if ready_at > now {
            return Ok(LazyStep::Wait(Some(ready_at)));
        }
        let index = self.tree_index(&state.slots[slot]);
        let (requests, anchor, trace_id) = {
            let lowered = self.lowered.borrow();
            let Some(tree) = lowered.get(&index) else {
                // The tree is due but not lowered. If its window has not opened
                // yet, nothing may lower it before then, so wait for the instant
                // it opens instead of spinning. Once the window is open the tree
                // is only missing because the pump is holding the stored-token
                // budget, and that clears when some resident plan's own window
                // opens; `next_lower_at` names that instant and the caller waits
                // for it.
                let open_at = ready_at.saturating_sub(LOAD_AHEAD_NS);
                return Ok(if open_at > now {
                    LazyStep::Wait(Some(open_at))
                } else {
                    LazyStep::Retry
                });
            };
            (
                tree.requests,
                tree.anchor_node_id.clone(),
                tree.trace_id.clone(),
            )
        };
        let reserved = match self.request_limit {
            Some(limit) => requests.min(limit.saturating_sub(state.admitted_requests)),
            None => requests,
        };
        if reserved == 0 && self.request_limit.is_some() {
            return Ok(LazyStep::Finished);
        }
        state.admitted_roots = state.admitted_roots.saturating_add(1);
        state.admitted_requests = state.admitted_requests.saturating_add(reserved);
        state.gating.insert(trace_id.clone(), slot);
        let entry = &mut state.slots[slot];
        entry.ordinal = entry.ordinal.saturating_add(1);
        entry.ready_at_ns = None;
        self.board.watch(trace_id.clone(), anchor);
        Ok(LazyStep::Emit { trace_id })
    }

    /// The planner indices this phase still needs resident in the window.
    ///
    /// A slot needs its next plan when its start is already inside the lookahead
    /// window, or when it holds a settled anchor whose successor delay is only
    /// known from that plan. A slot whose window has not opened yet needs
    /// nothing: pulling its plan early would pin a stored-token reservation that
    /// nothing can release until the window opens.
    ///
    /// An index already asked of the pump is not needed again — the pump plans
    /// exactly what it is asked for, so asking twice would plan it twice.
    fn needed_indices(&self) -> Vec<u64> {
        let horizon = self.clock.now_ns().saturating_add(LOAD_AHEAD_NS);
        let state = self.state.borrow();
        let pending = self.pending.borrow();
        let lowered = self.lowered.borrow();
        let requested = self.requested.borrow();
        state
            .slots
            .iter()
            .filter(|entry| !entry.is_done)
            .filter(|entry| {
                entry.deferred_release_ns.is_some()
                    || entry.ready_at_ns.is_some_and(|at| at <= horizon)
            })
            .map(|entry| self.tree_index(entry))
            // A worker group must never ask for a tree it does not own: the
            // pump would plan it, `prefetch` would discard the answer, and the
            // slot would still look unfed on the next turn, so the group would
            // ask again forever.
            .filter(|index| self.owns_tree(*index))
            .filter(|index| {
                !pending.contains_key(index)
                    && !lowered.contains_key(index)
                    && !requested.contains(index)
            })
            .collect()
    }

    /// Whether a live slot is still waiting on the plan for `index`.
    ///
    /// A slot can retire while its plan is in flight, and the pump will still
    /// answer. Holding that answer would pin its stored-token reservation with
    /// nothing left to lower it, so it is dropped instead.
    fn is_needed_index(&self, index: u64) -> bool {
        let state = self.state.borrow();
        state
            .slots
            .iter()
            .any(|entry| !entry.is_done && self.tree_index(entry) == index)
    }

    /// Pull plans until every slot that needs one has it, or the pump stalls.
    ///
    /// The window is a cap, not a promise that every slot's plan is resident at
    /// once, so this lowers as it pulls: lowering drops a plan's stored-token
    /// reservation, and the pump cannot produce the next plan until a
    /// reservation frees. Waiting for the pump while holding plans that are
    /// already due is therefore a deadlock whenever the live slots' trees exceed
    /// the budget together, which is exactly the case the cap exists for.
    ///
    /// Lowering as it pulls is not enough on its own: the plans that free the
    /// budget can belong to slots that are still in flight, and those become
    /// lowerable only when their anchors settle. So each wait races the anchor
    /// board, and a settle is absorbed and lowered here rather than waiting for
    /// `step` to run.
    ///
    /// A wait ends on whichever of three things comes first: the pump producing
    /// a plan, an anchor settling, or the next resident plan's window opening.
    /// Those are the only ways a held reservation can be released, so parking on
    /// any one of them alone can miss the release the pump is waiting on.
    ///
    /// Returns whether any plan was pulled, so a caller that would otherwise
    /// idle can tell the window moved.
    async fn prefetch(&self) -> Result<bool, GraphWorkloadError> {
        let mut pulled = false;
        loop {
            if self.is_pump_done.get() {
                return Ok(pulled);
            }
            // A settled anchor whose successor plan has since arrived is held on
            // the slot until it is resolved, and resolving it is what makes that
            // plan lowerable. Do that before lowering, so a plan pulled in an
            // earlier turn is never left pinned behind an unresolved anchor.
            //
            // The origin is established here as well as in `step`, because the
            // demand computed below is expressed in terms of the slots' start
            // times: without it the first turn would ask for nothing at all.
            {
                let mut state = self.state.borrow_mut();
                let origin = self.establish_origin(&mut state);
                self.establish_due_slots(&mut state, origin);
                self.resolve_deferred_releases(&mut state);
            }
            // Release every plan whose start is already inside the window before
            // asking the pump for another one.
            self.lower_window()?;
            // Ask for every plan the window still needs. The pump plans exactly
            // these and holds nothing else, so the window can never accumulate a
            // slot's future trees: a gated slot's whole sequential future is
            // never produced, let alone retained.
            let needed = self.needed_indices();
            for index in &needed {
                if !self.pump.borrow().request(*index) {
                    // The pump has stopped or its backlog is full; ask again on
                    // a later turn rather than spinning here.
                    break;
                }
                self.requested.borrow_mut().insert(*index);
            }
            // Nothing outstanding and nothing to ask for: the window is as full
            // as it is going to get.
            if self.needed_indices().is_empty() && self.requested.borrow().is_empty() {
                return Ok(pulled);
            }
            // Poll the pump's receiver through `poll_fn` rather than holding a
            // `RefMut` across the await: a dropped `next_trace` future then
            // loses nothing but the poll, and the pump stays owned by the
            // source.
            //
            // The wait races the anchor board and the next window opening rather
            // than parking on the pump alone. The pump blocks on the stored-token
            // budget, and the plans that would free it belong to slots that are
            // still in flight: those become lowerable only when their anchors
            // settle, and a settle is consumed by `step`, which is downstream of
            // this call. Parking on the pump alone therefore deadlocks exactly
            // when the live slots' trees exceed the budget together — the case
            // the cap exists for. A plan that arrives first is still taken
            // without a wait.
            let plan = std::future::poll_fn(|cx| self.pump.borrow_mut().poll_plan(cx));
            let released = self.board.wait_for_release();
            // Only a future opening is worth waking for. `next_lower_at` names a
            // resident plan's window, which `lower_window` above has already
            // opened if it is due, so the instant it returns is always in the
            // future; the filter guards the loop against a zero delay.
            let opens_at = self
                .next_lower_at()
                .map(|at| at.saturating_sub(self.clock.now_ns()))
                .filter(|delay| *delay > 0);
            let opens = async move {
                match opens_at {
                    Some(delay) => self.clock.clone().sleep(delay).await,
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::pin!(plan);
            tokio::pin!(released);
            tokio::pin!(opens);
            let next = tokio::select! {
                next = &mut plan => Some(next),
                () = &mut released => None,
                () = &mut opens => None,
            };
            let Some(next) = next else {
                let mut state = self.state.borrow_mut();
                self.absorb_anchors(&mut state);
                self.resolve_deferred_releases(&mut state);
                continue;
            };
            match next {
                Some(Ok(unit)) => {
                    let index = u64::try_from(unit.tree.index).map_err(|_| {
                        GraphWorkloadError("generated_agent tree index exceeds u64".into())
                    })?;
                    self.requested.borrow_mut().remove(&index);
                    // The plan is held only while a slot still waits on it. A
                    // slot can retire while its plan is in flight, and this
                    // phase's worker group owns only its own slots; either way
                    // holding the answer would pin a stored-token reservation
                    // with nothing left to lower it, and stall the pump once the
                    // budget filled with orphans.
                    if self.owns_tree(index) && self.is_needed_index(index) {
                        self.pending.borrow_mut().insert(index, unit);
                        pulled = true;
                    }
                }
                Some(Err(error)) => return Err(error),
                None => {
                    self.is_pump_done.set(true);
                    return Ok(pulled);
                }
            }
        }
    }

    /// Lower every tree whose slot starts within the lookahead window.
    ///
    /// This is the time half of the window: a tree is lowered at most
    /// [`LOAD_AHEAD_NS`] before it starts, so synthesis and interning never run
    /// further ahead than the oracle loads a chunk, and never so late that
    /// lowering delays the request's dispatch.
    fn lower_window(&self) -> Result<(), GraphWorkloadError> {
        let horizon = self.clock.now_ns().saturating_add(LOAD_AHEAD_NS);
        let due: Vec<u64> = {
            let state = self.state.borrow();
            let lowered = self.lowered.borrow();
            state
                .slots
                .iter()
                .filter(|entry| !entry.is_done)
                .filter_map(|entry| {
                    let at = entry.ready_at_ns?;
                    let index = self.tree_index(entry);
                    (at <= horizon && !lowered.contains_key(&index)).then_some(index)
                })
                .collect()
        };
        for index in due {
            let Some(unit) = self.pending.borrow_mut().remove(&index) else {
                // The window is a cap, not a promise that every due tree's plan
                // is resident: the pump holds the stored-token budget until a
                // resident plan is lowered, so a due tree can wait on the pump.
                // Leave it for a later turn rather than failing the run;
                // `step` reports the wait and `next_lower_at` names its wake.
                continue;
            };
            let tree = self.lower_and_publish(&unit.tree)?;
            if let Some(reason) = unit.truncated {
                self.truncations.borrow_mut().insert(index, reason);
            }
            self.lowered.borrow_mut().insert(index, tree);
        }
        Ok(())
    }

    /// When the next tree must be lowered, if one is waiting for its window.
    ///
    /// Only a plan that is resident in `pending` can be lowered, so only such a
    /// plan names an instant worth waking for. A live slot whose window is
    /// already open but whose plan is still in flight has nothing to lower; it
    /// would contribute an instant at or before now, and because the minimum is
    /// taken over every candidate, that past instant would win and discard the
    /// wake the caller builds from this -- leaving a plan that is waiting for
    /// its window with nothing to open it.
    ///
    /// A resident plan that is not yet lowered always names a future instant:
    /// `lower_window` lowers every resident plan whose window is open, so one
    /// that survives it has `ready_at > horizon`.
    fn next_lower_at(&self) -> Option<i64> {
        let state = self.state.borrow();
        let pending = self.pending.borrow();
        state
            .slots
            .iter()
            .filter(|entry| !entry.is_done)
            .filter_map(|entry| {
                let at = entry.ready_at_ns?;
                let index = self.tree_index(entry);
                pending
                    .contains_key(&index)
                    .then_some(at.saturating_sub(LOAD_AHEAD_NS))
            })
            .min()
    }

    /// Lower one planned tree into its own catalog layer and describe it.
    ///
    /// Text lowering and segment interning use the run tokenizer, so they run
    /// here, on the graph executor's local thread, rather than on the blocking
    /// pool that planned the tree.
    fn lower_and_publish(&self, tree: &PlannedTree) -> Result<LoweredTree, GraphWorkloadError> {
        let anchor_node_id = tree
            .nodes
            .get(tree.root_final)
            .ok_or_else(|| {
                GraphWorkloadError(format!(
                    "generated_agent tree {} names no root-session final node",
                    tree.index
                ))
            })?
            .node_id
            .clone();
        let requests = u64::try_from(tree.nodes.len()).map_err(|_| {
            GraphWorkloadError("generated_agent tree node count exceeds u64".into())
        })?;
        let record = self.lower(tree)?;
        // Publish before the trace is admitted: a worker snapshots the catalog
        // at trace start, so the layer must already be visible.
        let layer = self.catalog.publish_layer().map_err(|error| {
            GraphWorkloadError(format!(
                "generated_agent lazy catalog publication failed: {error}"
            ))
        })?;
        let template_id = trace_id(tree.index);
        let instance = self.instances.take()?;
        let emitted_trace_id = self.instances.instance_id(&template_id, instance);
        let mut plan = graph_plan(record, template_id);
        plan.trace.graph_ref = Some(plan.trace.id.clone());
        plan.trace.id = emitted_trace_id.clone();
        let mut program = GraphTraceProgram::static_graph(plan);
        if self.is_warmup {
            program.driver = program.driver.with_warmup_phase();
        }
        program.driver = program.driver.with_stream_start(StreamStart {
            // The slot a root runs on is its position in the phase's own plan
            // order, not its planner index: a warmup tree's planner index is
            // offset above the profiling set, while it still runs on profiling
            // slot `i mod concurrent_sessions` (the eager path writes the same).
            tree_index: u64::try_from(tree.index)
                .unwrap_or(u64::MAX)
                .saturating_sub(self.tree_index_base),
            concurrent_streams: self.streams(),
            startup_interval_ms: self.recipe.startup_interval_ms,
            restart_delay_ms: tree.restart_delay_ms,
            start_deadline_ms: if self.is_warmup {
                None
            } else {
                self.recipe.start_deadline_ms
            },
            anchor_node_id: anchor_node_id.clone(),
        });
        Ok(LoweredTree {
            program: Some(program),
            trace_id: emitted_trace_id,
            layer,
            requests,
            anchor_node_id,
        })
    }

    /// Lower one planned tree to its graph record.
    fn lower(&self, tree: &PlannedTree) -> Result<GraphRecord, GraphWorkloadError> {
        let written = match &self.token_content {
            Some(tokens) => {
                let mut tokens = tokens.borrow_mut();
                self.catalog.with_pair(|store, _programs| {
                    lower_tree(
                        tree,
                        &self.settings,
                        LoweringContent::Tokens(&mut tokens),
                        store,
                    )
                })
            }
            None => {
                // One corpus for the phase, one private block cache per tree:
                // `CorpusShared::synthesizer` hands out a fresh synthesizer over
                // the shared corpus, so a tree pays only for the blocks it
                // actually interns. Rebuilding the corpus here instead would
                // copy the whole seed-dependent token pool out of the process
                // cache on every tree — the cache keys it on the seed, so the
                // rebuild is a hit, but a hit still `to_vec()`s the entire
                // stream — which pushes the first trace past the phase's start
                // deadline.
                let corpus = self.corpus.as_ref().ok_or_else(|| {
                    GraphWorkloadError(
                        "generated_agent lazy text lowering has no content corpus".into(),
                    )
                })?;
                let mut text = corpus.synthesizer();
                self.catalog.with_pair(|store, _programs| {
                    lower_tree(
                        tree,
                        &self.settings,
                        LoweringContent::Text(&mut text),
                        store,
                    )
                })
            }
        };
        written
            .map_err(|error| {
                GraphWorkloadError(format!(
                    "generated_agent lazy catalog write failed: {error}"
                ))
            })?
            .map_err(|error| {
                GraphWorkloadError(format!(
                    "lowering generated_agent tree {}: {error:#}",
                    tree.index
                ))
            })
    }

    /// Release the slot one settled trace gated.
    fn settle(&self, trace_id: &str) {
        let now = self.clock.now_ns();
        let mut state = self.state.borrow_mut();
        // An anchor reported before the trace finished wins over completion time.
        self.absorb_anchors(&mut state);
        if let Some(slot) = state.gating.remove(trace_id) {
            self.board.forget(trace_id);
            self.release(&mut state, slot, now);
            drop(state);
            self.board.wake();
        }
    }

    /// Remove one tree's layer, which nothing may reference any more.
    fn remove_layer(&self, layer: Option<u32>, trace_id: &str) {
        let Some(ordinal) = layer else {
            return;
        };
        if let Err(error) = self.catalog.remove_layer(ordinal) {
            tracing::warn!(
                %error,
                trace_id,
                ordinal,
                "generated_agent lazy source could not release a tree's segment layer"
            );
        }
    }

    /// Drop a settled trace's lowered program and release its layer.
    fn release_trace(&self, trace_id: &str) {
        let index = self
            .lowered
            .borrow()
            .iter()
            .find(|(_, tree)| tree.trace_id == trace_id)
            .map(|(index, _)| *index);
        let Some(index) = index else {
            return;
        };
        if let Some(tree) = self.lowered.borrow_mut().remove(&index) {
            self.remove_layer(tree.layer, &tree.trace_id);
        }
    }

    /// Release every lowered tree the phase never emitted.
    ///
    /// A phase can end without retiring its slots — on its session or request
    /// limit, or on a stop or cancellation — and the trees the lookahead window
    /// had already lowered for those slots are then unreachable work: no trace
    /// was minted for them, so nothing settles them and nothing else removes
    /// their layers. The catalog is run-wide, so leaving them pinned keeps their
    /// content in every later phase's worker snapshots for the rest of the run.
    /// A tree whose program was taken was emitted; its layer belongs to the
    /// in-flight trace and is released by `release_trace` when that trace
    /// settles.
    fn release_unstarted_layers(&self) {
        let unstarted: Vec<(u64, Option<u32>, String)> = self
            .lowered
            .borrow()
            .iter()
            .filter(|(_, tree)| tree.program.is_some())
            .map(|(index, tree)| (*index, tree.layer, tree.trace_id.clone()))
            .collect();
        for (index, layer, trace_id) in unstarted {
            self.lowered.borrow_mut().remove(&index);
            self.remove_layer(layer, &trace_id);
        }
    }

    /// The lowered program an emitted trace id was minted from, moved out of
    /// the entry that keeps the trace's layer and settlement state.
    ///
    /// A program is emitted once, so the entry's copy is dead from the emit
    /// onward and the executor can own the original instead of a clone. Return
    /// the known template from its planner index, not from the instance's
    /// phase-prefixed runtime name.
    fn take_program(
        &self,
        instance_id: &str,
    ) -> Result<(GraphTraceProgram, String), GraphWorkloadError> {
        self.lowered
            .borrow_mut()
            .iter_mut()
            .find(|(_, tree)| tree.trace_id == instance_id)
            .and_then(|(index, tree)| {
                // Planner keys are u64 but formatting uses usize. Reject a
                // non-representable key instead of truncating or saturating it
                // into another template's identity.
                tree.program
                    .take()
                    .map(|program| usize::try_from(*index).map(|index| (program, trace_id(index))))
            })
            .transpose()
            .map_err(|_| GraphWorkloadError("generated_agent planner index exceeds usize".into()))?
            .ok_or_else(|| {
                GraphWorkloadError(format!(
                    "generated_agent lazy source lost the lowered trace {instance_id}"
                ))
            })
    }
}

#[async_trait(?Send)]
impl GraphTraceSource for LazyGeneratedAgentSource {
    async fn next_trace(&self) -> Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(self
            .next_trace_with_template()
            .await?
            .map(|(program, _template_id)| program))
    }

    async fn next_trace_with_template(
        &self,
    ) -> Result<Option<(GraphTraceProgram, String)>, GraphWorkloadError> {
        loop {
            // Anchors first: a slot released by one of them needs its successor's
            // plan before `prefetch` can decide what is still missing.
            {
                let mut state = self.state.borrow_mut();
                self.absorb_anchors(&mut state);
            }
            let pulled = self.prefetch().await?;
            self.lower_window()?;
            match self.step()? {
                LazyStep::Emit { trace_id } => {
                    let (program, template_id) = self.take_program(&trace_id)?;
                    // `step` absorbs anchors, and a release it makes can ask for
                    // a plan the pre-step `prefetch` had no demand for yet, so
                    // the window is refilled before this trace is handed out.
                    // The emitted slot's own successor is not among them: its
                    // start is unknown until its anchor settles, and `release`
                    // then holds the anchor on the slot so `needed_indices` asks
                    // for its plan (the deferred branch), exactly as the oracle's
                    // `successor(chunk)` does.
                    self.prefetch().await?;
                    return Ok(Some((program, template_id)));
                }
                LazyStep::Finished => return Ok(None),
                LazyStep::Retry => {
                    // `Retry` means the machine changed state and wants another
                    // turn, so the only wait that is justified is one that lets
                    // the next window open. Parking on the anchor board instead
                    // would hang: the other source of `Retry` is a slot retired
                    // at its start deadline, and a retirement leaves no anchor in
                    // flight to signal the board. The budget-held case cannot
                    // reach here either — a pump blocked on the stored-token
                    // budget is holding a plan that is pending but not lowered,
                    // which makes `next_lower_at` name a future instant, so it
                    // takes the sleep below.
                    if !pulled {
                        let delay = self
                            .next_lower_at()
                            .map(|at| at.saturating_sub(self.clock.now_ns()))
                            .filter(|delay| *delay > 0);
                        if let Some(delay) = delay {
                            self.clock.clone().sleep(delay).await;
                        }
                    }
                }
                LazyStep::Wait(until) => {
                    // Wake early enough to lower the next tree inside its window.
                    let until = match (until, self.next_lower_at()) {
                        (Some(start), Some(lower)) => Some(start.min(lower)),
                        (start, lower) => start.or(lower),
                    };
                    let woken = self.board.wait_for_release();
                    match until {
                        Some(at) => {
                            let sleep = self.clock.clone().sleep_until(at);
                            tokio::select! {
                                () = sleep => {}
                                () = woken => {}
                            }
                        }
                        None => woken.await,
                    }
                }
            }
        }
    }

    /// Publish the cut-short tree report at phase end.
    ///
    /// Fails closed: a report that cannot be published is an error, not a
    /// silently missing artifact.
    async fn finish(&self) -> Result<(), GraphWorkloadError> {
        self.release_unstarted_layers();
        self.report
            .finish_phase(self.is_warmup, &self.truncations.borrow())
    }

    fn on_trace_complete(&self, trace_id: &str) {
        self.settle(trace_id);
        self.release_trace(trace_id);
    }

    fn on_trace_abandoned(&self, trace_id: &str) {
        self.settle(trace_id);
        self.release_trace(trace_id);
    }

    /// The wait is only ever dropped on the phase stop deadline or external
    /// cancellation, and `GraphWorkload::execute` breaks out of its loop on
    /// both, so the phase ends and no later turn observes the difference.
    /// Within the phase, every state change the machine depends on happens
    /// synchronously in `step` before an emit.
    ///
    /// A drop that lands in the refill after an emit therefore does discard
    /// work — `step` has already committed that admission — but it is a
    /// terminal drop, not lost work in a continuing run.
    fn is_wait_cancel_safe(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::host_probe::memory_footprint::MemoryTracker;
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::segment_store::{LayerFootprint, LayeredSegmentStore};
    use std::collections::{BTreeSet, VecDeque};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::graph::stream_source::StreamAnchorBoard;
    use crate::graph::workload::GraphTraceInstanceSequence;
    use aiperf_core::clock::sim_clock::SimClock;
    use aiperf_core::model::exchange::TokenizerResult;
    use aiperf_core::model::graph::model::TOKEN_IDS_HANDLE_METADATA_KEY;
    use aiperf_core::segment_store::segment::{ContentMetadata, NodeView, SegmentStore};
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::{json, value::RawValue};

    use super::super::lazy::MAX_UNSTARTED_TREES;
    use super::*;
    use crate::input::graph_input::LazyGraphRecipe;
    use crate::input::graph_input::generated_agent::GeneratedAgentRunnerGraphInputAdapter;
    use crate::input::graph_input::{
        GraphInputAdapter, GraphInputContext, GraphInputExecutionPolicy,
    };

    const NONCE: &str = "5c1d7a90-2e64-4b18-8f37-0a9b6d2e4c51";

    /// A duration-bounded stream: `duration_minutes` with no `num_sessions`, so
    /// the planner has no finite tree count and only the lazy source can run it.
    const STREAM_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
concurrent_sessions = 4
startup_interval_ms = 0
duration_minutes = 0.5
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

    /// The same duration-bounded stream, but with a non-zero startup interval
    /// and a start deadline only three intervals wide.
    ///
    /// `duration_minutes = 0.0005` is a 30 ms deadline. With four slots at a
    /// 10 ms interval, slots 0, 1 and 2 start at 0, 10 and 20 ms, and slot 3's
    /// start is the deadline itself, so it must be retired rather than emitted.
    /// The restart delay is wide enough that a finished slot's successor cannot
    /// out-rank the slots that have not started yet, which is what lets the
    /// interval, rather than the restart, order the starts.
    const STARTUP_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
concurrent_sessions = 4
startup_interval_ms = 10
restart_delay_ms = { kind = "fixed", value = 100 }
duration_minutes = 0.0005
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

    /// Prepare the duration-bounded profile and return its recipe and catalog.
    async fn lazy_recipe() -> (LazyGraphRecipe, SegmentCatalog) {
        lazy_recipe_from(STREAM_PROFILE).await
    }

    /// Prepare `profile` and return its recipe and catalog.
    async fn lazy_recipe_from(profile: &str) -> (LazyGraphRecipe, SegmentCatalog) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile.toml");
        std::fs::write(&path, profile).unwrap();
        let raw: Box<RawValue> = serde_json::value::to_raw_value(&json!({
            "type": "file",
            "format": "generated_agent",
            "path": path,
            "sampling": "sequential",
            "options": {"execution_nonce": NONCE, "salt": "run"},
        }))
        .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let prepared = GeneratedAgentRunnerGraphInputAdapter
            .load_for_endpoint_with_policy(
                &raw,
                &GraphInputContext {
                    tokenizer: &tokenizer,
                    run_random_seed: None,
                    load_timing: None,
                },
                "chat",
                GraphInputExecutionPolicy::default(),
            )
            .await
            .unwrap();
        let recipe = prepared
            .lazy_recipe
            .expect("a duration-bounded stream carries a lazy recipe");
        let catalog = prepared
            .catalog
            .expect("the recipe owns the growable catalog the executor reads");
        (recipe, catalog)
    }

    #[tokio::test]
    async fn virtual_clock_production_constructor_never_dispatches_blocking_planning() {
        let (recipe, _catalog) = lazy_recipe().await;
        super::super::lazy::take_blocking_plan_calls();
        // Exercise the production constructor, not new_inline or a test flag.
        let source = LazyGeneratedAgentSource::new(
            recipe.0,
            Arc::new(TiktokenTokenizer::builtin()),
            LazyTruncationReport::new(None),
            false,
            Rc::new(SimClock::new()),
            StreamAnchorBoard::new(),
            GraphTraceInstanceSequence::default(),
            Some(1),
            None,
        )
        .unwrap();
        let (program, _) = source.next_trace_with_template().await.unwrap().unwrap();
        assert!(!program.profiling.graph.nodes.is_empty());
        assert_eq!(
            super::super::lazy::take_blocking_plan_calls(),
            0,
            "virtual source planning must not use spawn_blocking even if it happens to finish quickly"
        );
    }

    /// Advertise live-clock scheduling while retaining an inert test timeline.
    /// This verifies dispatch selection without reading a real clock.
    struct NonVirtualPlanningClock(Rc<SimClock>);
    impl Clock for NonVirtualPlanningClock {
        fn now_ns(&self) -> i64 {
            self.0.now_ns()
        }
        fn sleep(
            self: Rc<Self>,
            duration: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            self.0.clone().sleep(duration)
        }
        fn drive(
            self: Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            self.0.clone().drive(body)
        }
    }

    #[tokio::test]
    async fn nonvirtual_clock_production_constructor_keeps_blocking_planning() {
        let (recipe, _catalog) = lazy_recipe().await;
        super::super::lazy::take_blocking_plan_calls();
        let source = LazyGeneratedAgentSource::new(
            recipe.0,
            Arc::new(TiktokenTokenizer::builtin()),
            LazyTruncationReport::new(None),
            false,
            Rc::new(NonVirtualPlanningClock(Rc::new(SimClock::new()))),
            StreamAnchorBoard::new(),
            GraphTraceInstanceSequence::default(),
            Some(1),
            None,
        )
        .unwrap();
        assert!(source.next_trace_with_template().await.unwrap().is_some());
        assert!(
            super::super::lazy::take_blocking_plan_calls() > 0,
            "live clocks must retain blocking-pool planning"
        );
    }

    /// A profiling source over `recipe`, on a virtual clock.
    fn source(recipe: LazyGraphRecipe) -> LazyGeneratedAgentSource {
        build_source(recipe, false, 0, 1)
    }

    /// A source over a freshly prepared copy of the same profile.
    ///
    /// [`build_source_with`] reaches the recipe through `Arc::get_mut`, so it
    /// must be the sole owner of that allocation. A test that wants a probe
    /// beside the source it is about to tune therefore cannot clone the recipe
    /// it holds: the clone keeps the original alive and the probe panics. The
    /// recipe is not `Clone` and the profile is deterministic, so preparing it
    /// again is how a test gets a second, independent source.
    async fn probe_source() -> LazyGeneratedAgentSource {
        let (recipe, _catalog) = lazy_recipe().await;
        source(recipe)
    }

    /// A warmup source over `recipe`, on a virtual clock.
    fn warmup_source(recipe: LazyGraphRecipe) -> LazyGeneratedAgentSource {
        build_source(recipe, true, 0, 1)
    }

    /// A source over `recipe` with an explicit phase role and worker group.
    fn build_source(
        recipe: LazyGraphRecipe,
        is_warmup: bool,
        group: usize,
        groups: usize,
    ) -> LazyGeneratedAgentSource {
        build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::new(SimClock::new()),
            is_warmup,
            group,
            groups,
        )
    }

    /// A source over `recipe` with explicit tokenizer, clock, role and group.
    fn build_source_with(
        recipe: LazyGraphRecipe,
        tokenizer: Arc<dyn TextTokenizer>,
        clock: Rc<dyn Clock>,
        is_warmup: bool,
        group: usize,
        groups: usize,
    ) -> LazyGeneratedAgentSource {
        let mut recipe = recipe;
        Arc::get_mut(&mut recipe.0)
            .expect("the test owns the recipe")
            .set_worker_groups(group, groups);
        LazyGeneratedAgentSource::new_inline(
            recipe.0,
            tokenizer,
            LazyTruncationReport::new(None),
            is_warmup,
            clock,
            StreamAnchorBoard::new(),
            GraphTraceInstanceSequence::default(),
            None,
            None,
        )
        .unwrap()
    }

    /// Every handle a fresh published snapshot can reach.
    fn live_handles(catalog: &SegmentCatalog) -> BTreeSet<Handle> {
        let (_, store) = catalog.published_snapshot().expect("catalog snapshot");
        store.handles().collect()
    }

    /// Every catalog layer a fresh published snapshot can reach.
    fn live_layers(catalog: &SegmentCatalog) -> BTreeSet<u32> {
        live_handles(catalog)
            .iter()
            .map(|handle| handle.layer())
            .collect()
    }

    /// Counts `encode` calls, so a test can prove corpus construction happens
    /// once per phase rather than once per tree.
    struct CountingTokenizer {
        inner: TiktokenTokenizer,
        encodes: AtomicUsize,
    }

    impl CountingTokenizer {
        fn new() -> Self {
            Self {
                inner: TiktokenTokenizer::builtin(),
                encodes: AtomicUsize::new(0),
            }
        }

        fn encode_count(&self) -> usize {
            self.encodes.load(Ordering::SeqCst)
        }
    }

    impl TextTokenizer for CountingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.encodes.fetch_add(1, Ordering::SeqCst);
            self.inner.encode(text)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        /// Must be forwarded: the default defers to strict [`Self::decode`], and
        /// recorded-content reconstruction decodes corpus windows sampled at
        /// arbitrary byte offsets, which can begin or end mid-codepoint. The
        /// coding corpus is reconstructed exactly that way, so the default
        /// fails it with `invalid utf-8 sequence` where the real tokenizer
        /// substitutes U+FFFD.
        fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode_lossy(token_ids)
        }

        // `create_encoder` is deliberately not forwarded: this wrapper counts
        // `encode` calls, and a forwarded session would bypass the counter
        // (the trait requires a wrapper that overrides `encode` to keep the
        // default `None`).

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn vocab_size(&self) -> Option<u32> {
            self.inner.vocab_size()
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            self.inner.allowed_random_token_ids()
        }

        fn all_decodable_token_ids(&self) -> Option<Arc<[u32]>> {
            self.inner.all_decodable_token_ids()
        }

        /// Deliberately reports no semantic identity.
        ///
        /// This wrapper measures the *build*, not cache hits. Forwarding the
        /// inner identity would share the process cache entry that
        /// `lazy_recipe()` already populated with `TiktokenTokenizer::builtin()`,
        /// so the build under test would hit and count zero encodes. A distinct
        /// key would be no better: it would be cached after the first build and
        /// hide a per-tree rebuild behind a hit. `None` keeps every build on the
        /// uncached path, which is what the encode counter is meant to observe.
        fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
            None
        }

        fn name(&self) -> &str {
            "counting"
        }
    }

    /// Advance `clock` to `target` once the source has had a chance to park on
    /// it. The pump is a spawned task, so the source needs the runtime's turns
    /// before it can reach its wait.
    async fn advance_to_after_yields(clock: Rc<SimClock>, target: i64) {
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
        clock.advance_to(target);
    }

    /// The corpus a phase lowers against is built once, when the source is
    /// built, and reused by every tree.
    ///
    /// This is the property a per-tree corpus rebuild would lose: `lower()` would
    /// rebuild the corpus per tree, and because the profile's
    /// `PromptCorpus::Coding` is seed-dependent and procedural every tree
    /// re-rendered and re-encoded the whole pool (~1.9 s per tree in a debug build). The process corpus cache
    /// now keys that pool on its seed, so a per-tree rebuild would be a hit
    /// rather than a re-encode — and a hit still copies the whole token stream,
    /// so the per-tree cost would remain. Counting `encode` calls pins the
    /// property without any timing: this test's tokenizer reports no cache
    /// identity, so the coding corpus is exactly one `encode` and lowering is
    /// none.
    #[tokio::test]
    async fn the_content_corpus_is_built_once_per_phase_not_once_per_tree() {
        let (recipe, _catalog) = lazy_recipe().await;
        let tokenizer = Arc::new(CountingTokenizer::new());
        let source = build_source_with(
            recipe,
            Arc::clone(&tokenizer) as Arc<dyn TextTokenizer>,
            Rc::new(SimClock::new()),
            false,
            0,
            1,
        );
        let built = tokenizer.encode_count();
        assert_eq!(
            built, 1,
            "the phase builds its content corpus once, when the source is built"
        );
        for _ in 0..6 {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .unwrap()
                .expect("the source keeps emitting");
            source.on_trace_complete(&program.profiling.trace.id);
        }
        assert_eq!(
            tokenizer.encode_count(),
            built,
            "lowering a tree must not rebuild the corpus"
        );
    }

    /// A non-zero startup interval is honoured by the pacing machine itself:
    /// slot `i` starts at `origin + i × interval`, the source parks on the
    /// injected clock for that wait, and a slot whose start would fall at or
    /// past the phase's start deadline is retired instead of emitted late.
    ///
    /// Every other lazy test runs `startup_interval_ms = 0`, so none of them
    /// reaches the `Wait` arm or the deadline check at all. This one drives
    /// virtual time forward to each slot's start and asserts the instant each
    /// trace is handed out, which is the pacing half of the p7 failure: a
    /// source that cannot start its first trace inside the phase's deadline
    /// leaves the phase with nothing to send.
    #[tokio::test]
    async fn a_non_zero_startup_interval_starts_every_slot_inside_the_deadline() {
        let (recipe, _catalog) = lazy_recipe_from(STARTUP_PROFILE).await;
        let clock = Rc::new(SimClock::new());
        let source = build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::clone(&clock) as Rc<dyn Clock>,
            false,
            0,
            1,
        );
        // `duration_minutes = 0.0005` is the 30 ms start deadline.
        let deadline_ns = 30 * NS_PER_MS;
        let mut starts = Vec::new();
        for target in [0, 10 * NS_PER_MS, 20 * NS_PER_MS] {
            let (next, ()) = tokio::join!(
                source.next_trace_with_template(),
                advance_to_after_yields(Rc::clone(&clock), target),
            );
            let (program, _template) = next
                .expect("a slot inside the deadline starts")
                .expect("the source keeps emitting");
            assert_eq!(
                clock.now_ns(),
                target,
                "slot {} starts at its startup offset, not before it",
                starts.len()
            );
            starts.push(program.profiling.trace.id.clone());
            source.on_trace_complete(&program.profiling.trace.id);
        }
        assert_eq!(
            starts.len(),
            3,
            "slots 0, 1 and 2 start; slot 3's start is the deadline itself"
        );
        assert!(
            clock.now_ns() < deadline_ns,
            "every start the source emitted is inside the phase's start deadline"
        );
        let (end, ()) = tokio::join!(
            source.next_trace_with_template(),
            advance_to_after_yields(Rc::clone(&clock), deadline_ns),
        );
        assert!(
            end.expect("the retired slot ends the stream").is_none(),
            "a slot whose start reaches the deadline is retired, not emitted late"
        );
    }

    /// A slot eligible before the start deadline but reached only after it is
    /// retired, not emitted: the deadline holds the actual admission instant.
    /// Slots 1 and 2 are eligible at 10 and 20 ms, inside the 30 ms deadline,
    /// but the caller asks again only at 31 ms.
    #[tokio::test]
    async fn a_slot_reached_after_the_start_deadline_is_retired() {
        let (recipe, _catalog) = lazy_recipe_from(STARTUP_PROFILE).await;
        let clock = Rc::new(SimClock::new());
        let source = build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::clone(&clock) as Rc<dyn Clock>,
            false,
            0,
            1,
        );
        let (program, _template) = source
            .next_trace_with_template()
            .await
            .expect("slot 0 starts")
            .expect("the source keeps emitting");
        assert_eq!(clock.now_ns(), 0, "slot 0 starts at the origin");
        source.on_trace_complete(&program.profiling.trace.id);
        clock.advance_to(31 * NS_PER_MS);
        let late = source
            .next_trace_with_template()
            .await
            .expect("retiring a late slot is not an error");
        assert!(
            late.is_none(),
            "a slot reached after the deadline is retired, not emitted at {} ns",
            clock.now_ns()
        );
    }

    /// The lazy window is bounded by construction: the pump's channel, the
    /// plans pulled from it and the lowered-but-unstarted trees together never
    /// exceed `MAX_UNSTARTED_TREES`, however long the stream runs.
    #[tokio::test]
    async fn the_lazy_window_never_exceeds_the_spec_bound() {
        let (recipe, _catalog) = lazy_recipe().await;
        let source = source(recipe);
        let streams = usize::try_from(source.streams()).expect("the stream count fits usize");
        let mut max_window = 0usize;
        for _ in 0..24 {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .expect("a duration-bounded stream never ends")
                .expect("the source keeps emitting");
            // Give the pump every chance to run ahead: what stops it must be
            // the window, not a lack of opportunity.
            for _ in 0..200 {
                tokio::task::yield_now().await;
            }
            // `pending` and the pump's own buffer are both empty here by
            // construction: `prefetch` returns only once nothing is requested,
            // and a request is cleared exactly when its plan is pulled, so the
            // pump never holds an un-pulled plan when an emission returns. The
            // window this measures is therefore the lowered-but-unstarted
            // trees, and the non-vacuity check below is on that term rather
            // than on the pump having run ahead.
            let window = source.pending.borrow().len()
                + source.lowered.borrow().len()
                + source.pump.borrow().buffered();
            max_window = max_window.max(window);
            source.on_trace_complete(&program.profiling.trace.id);
        }
        assert!(
            max_window >= streams - 1,
            "the window held {max_window} trees for {streams} slots, so the bound \
             below is not vacuous"
        );
        assert!(
            max_window <= MAX_UNSTARTED_TREES,
            "the window held {max_window} planned, lowered or unstarted trees, over the \
             {MAX_UNSTARTED_TREES} bound"
        );
    }

    /// Retained bytes of `stores` together, counting each shared layer once.
    ///
    /// This is the store's own memory census: a layer pinned by two snapshots
    /// is one allocation, so it is counted on first sight only, and a layer
    /// only an older snapshot still reaches is counted as resident.
    fn resident_bytes(stores: &[&LayeredSegmentStore]) -> u64 {
        let mut tracker = MemoryTracker::default();
        for store in stores {
            store.record_store_memory(&mut tracker);
        }
        tracker
            .finish()
            .accounted_bytes
            .expect("the census does not overflow")
    }

    /// The measured memory bound on a duration-bounded stream.
    ///
    /// Hundreds of trees run through the source, with traces held in flight and
    /// retired by completion, and the catalog is measured after every emission
    /// with the store's own memory census. The bound this proves is the one the
    /// spec's deviations name, not `MAX_UNSTARTED_TREES`:
    ///
    /// - **Live layers.** The private layers a fresh snapshot reaches never
    ///   exceed the traces in flight plus one lowered-but-unstarted tree per
    ///   stream slot. A started trace's layer lives until the trace completes,
    ///   so the live set is bounded by traces in flight, not by the slot count.
    /// - **Resident bytes and stored tokens.** Both stay within the pinned base
    ///   plus that many layers, each sized by the largest tree layer seen at an
    ///   earlier step (a layer new at this step counts at its own size), and
    ///   plateau: the last quarter's peak is within twice the first quarter's,
    ///   while the bytes and tokens the stream published in total grow with
    ///   the tree count.
    /// - **An idle worker's pin.** A worker's cached `CatalogView` is refreshed
    ///   only when it starts its next trace, so an idle worker keeps every layer
    ///   of its last snapshot resident after the catalog removed them. The pin
    ///   adds at most that snapshot's private layers on top of the live bound,
    ///   and the snapshot is the only owner of them: the worker's next
    ///   re-snapshot returns residency to the live set.
    #[tokio::test]
    async fn a_duration_bounded_stream_holds_a_measured_memory_plateau() {
        const TREES: usize = 400;
        const IDLE_PIN_AT: usize = 100;
        const IDLE_REFRESH_AT: usize = 300;
        // The per-store layer table (`segments.layers`) is counted once per
        // snapshot measured; it is a few slots wide, never a tree's content.
        const LAYER_TABLE_SLACK: u64 = 16 * 1024;

        let (recipe, catalog) = lazy_recipe().await;
        let (_, base) = catalog.published_snapshot().unwrap();
        let base_layers: BTreeSet<u32> = base.layer_footprints().map(|l| l.ordinal).collect();
        let base_bytes: u64 = base
            .layer_footprints()
            .map(|layer| layer.retained_bytes.unwrap())
            .sum();
        let base_tokens: usize = base.layer_footprints().map(|l| l.stored_tokens).sum();
        drop(base);

        let source = source(recipe);
        let streams = usize::try_from(source.streams()).expect("the stream count fits usize");
        let mut in_flight: VecDeque<String> = VecDeque::new();
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let (mut published_bytes, mut published_tokens) = (0u64, 0usize);
        let (mut largest_layer_bytes, mut largest_layer_tokens) = (0u64, 0usize);
        let mut live_resident = Vec::with_capacity(TREES);
        let mut live_tokens = Vec::with_capacity(TREES);
        // The idle worker's cached view: its generation, its snapshot, and the
        // private layers that snapshot pins.
        let mut idle: Option<(u64, Arc<LayeredSegmentStore>)> = None;
        let mut idle_private: Vec<LayerFootprint> = Vec::new();
        let mut pinned_handle: Option<Handle> = None;

        for step in 0..TREES {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .expect("a duration-bounded stream never ends")
                .expect("the source keeps emitting");
            in_flight.push_back(program.profiling.trace.id.clone());
            for _ in 0..32 {
                tokio::task::yield_now().await;
            }

            let (generation, live) = catalog.published_snapshot().unwrap();
            let private: Vec<LayerFootprint> = live
                .layer_footprints()
                .filter(|layer| !base_layers.contains(&layer.ordinal))
                .collect();
            // The bound sizes layers seen at earlier steps by the largest one
            // seen before this step, so a layer published now never widens the
            // allowance for the layers already resident. This step's new layers
            // enter at their own measured size.
            let (prior_largest_bytes, prior_largest_tokens) =
                (largest_layer_bytes, largest_layer_tokens);
            let (mut new_layers, mut new_bytes, mut new_tokens) = (0usize, 0u64, 0usize);
            for layer in &private {
                if seen.insert(layer.ordinal) {
                    let bytes = layer.retained_bytes.unwrap();
                    published_bytes += bytes;
                    published_tokens += layer.stored_tokens;
                    new_layers += 1;
                    new_bytes += bytes;
                    new_tokens += layer.stored_tokens;
                    largest_layer_bytes = largest_layer_bytes.max(bytes);
                    largest_layer_tokens = largest_layer_tokens.max(layer.stored_tokens);
                }
            }
            let live_bound_layers = in_flight.len() + streams;
            assert!(
                private.len() <= live_bound_layers,
                "step {step}: {} private layers are live for {} traces in flight on {streams} \
                 slots",
                private.len(),
                in_flight.len()
            );
            let earlier_bound_layers = live_bound_layers.saturating_sub(new_layers);
            let live_bytes = resident_bytes(&[&*live]);
            let live_bound_bytes = base_bytes
                + earlier_bound_layers as u64 * prior_largest_bytes
                + new_bytes
                + LAYER_TABLE_SLACK;
            assert!(
                live_bytes <= live_bound_bytes,
                "step {step}: {live_bytes} resident bytes over the {live_bound_bytes}-byte bound"
            );
            let tokens = base_tokens + private.iter().map(|l| l.stored_tokens).sum::<usize>();
            let live_bound_tokens =
                base_tokens + earlier_bound_layers * prior_largest_tokens + new_tokens;
            assert!(
                tokens <= live_bound_tokens,
                "step {step}: {tokens} stored tokens over the {live_bound_tokens}-token bound"
            );
            live_resident.push(live_bytes);
            live_tokens.push(tokens);

            if step == IDLE_PIN_AT {
                // The worker starts a trace here and then sits idle.
                idle = Some((generation, Arc::clone(&live)));
                idle_private.clone_from(&private);
                pinned_handle = live
                    .handles()
                    .find(|handle| !base_layers.contains(&handle.layer()));
            }
            if step == IDLE_REFRESH_AT {
                // The worker's next trace start: the generation advanced, so it
                // re-snapshots and its previous view drops.
                let (cached_generation, cached) = idle.take().expect("the worker pinned a view");
                assert!(generation > cached_generation);
                assert_eq!(
                    Arc::strong_count(&cached),
                    1,
                    "the idle worker's view is the only owner of the layers it pins"
                );
                drop(cached);
                idle = Some((generation, Arc::clone(&live)));
                // The refreshed view pins only what is live now.
                idle_private.clone_from(&private);
                let union = resident_bytes(&[&*live, &*idle.as_ref().unwrap().1]);
                assert!(
                    union <= live_bytes + LAYER_TABLE_SLACK,
                    "a refreshed view pins nothing the catalog does not: {union} vs {live_bytes}"
                );
            } else if let Some((_, cached)) = idle.as_ref()
                && step > IDLE_PIN_AT
            {
                let union = resident_bytes(&[&*live, &**cached]);
                let pinned: u64 = idle_private
                    .iter()
                    .map(|layer| layer.retained_bytes.unwrap())
                    .sum();
                assert!(
                    union <= live_bound_bytes + pinned + LAYER_TABLE_SLACK,
                    "step {step}: the idle pin holds {union} bytes, over the live bound plus its \
                     own {pinned}-byte snapshot"
                );
                let removed: u64 = idle_private
                    .iter()
                    .filter(|layer| !private.iter().any(|live| live.ordinal == layer.ordinal))
                    .map(|layer| layer.retained_bytes.unwrap())
                    .sum();
                assert!(
                    union >= live_bytes + removed,
                    "step {step}: the {removed} bytes of removed layers the idle view pins are \
                     still resident"
                );
            }
            if step == IDLE_REFRESH_AT - 1 {
                // By now every layer the idle view pinned has been removed from
                // the catalog, yet the view still reads it.
                let handle = pinned_handle.expect("the pinned view reached a tree layer");
                assert!(live.node(handle).is_none(), "the catalog removed the layer");
                assert!(
                    idle.as_ref().unwrap().1.node(handle).is_some(),
                    "the idle worker's view still pins the removed layer"
                );
            }

            if in_flight.len() >= streams {
                let oldest = in_flight.pop_front().expect("a trace is in flight");
                source.on_trace_complete(&oldest);
            }
        }

        let quarter = TREES / 4;
        let early_bytes = *live_resident[..quarter].iter().max().unwrap();
        let late_bytes = *live_resident[TREES - quarter..].iter().max().unwrap();
        let early_tokens = *live_tokens[..quarter].iter().max().unwrap();
        let late_tokens = *live_tokens[TREES - quarter..].iter().max().unwrap();
        assert!(
            late_bytes <= 2 * early_bytes && late_tokens <= 2 * early_tokens,
            "residency grew with the stream: bytes {early_bytes} -> {late_bytes}, tokens \
             {early_tokens} -> {late_tokens}"
        );
        let peak_bytes = *live_resident.iter().max().unwrap();
        let peak_tokens = *live_tokens.iter().max().unwrap();
        assert!(
            seen.len() >= TREES,
            "every emitted tree published its own layer ({} layers for {TREES} trees)",
            seen.len()
        );
        assert!(
            published_bytes >= 10 * peak_bytes && published_tokens >= 10 * peak_tokens,
            "the stream published {published_bytes} bytes and {published_tokens} tokens against \
             a {peak_bytes}-byte, {peak_tokens}-token peak, so the plateau is not vacuous"
        );
    }

    /// A duration-bounded stream whose trees the planner cuts short: three
    /// turns against `max_nodes = 1`, with every action and compaction off.
    const TRUNCATING_STREAM_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
concurrent_sessions = 4
startup_interval_ms = 0
duration_minutes = 0.5
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
enabled = false
[limits]
max_nodes = 1
max_sessions = 100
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

    /// A lowered tree's truncation reaches the source, and `finish` publishes it.
    #[tokio::test]
    async fn finish_publishes_the_truncations_of_the_trees_the_source_planned() {
        let (mut recipe, _catalog) = lazy_recipe_from(TRUNCATING_STREAM_PROFILE).await;
        let results = tempfile::tempdir().unwrap();
        let root = Arc::new(PreparedResultsRoot::prepare(results.path()).unwrap());
        Arc::get_mut(&mut recipe.0)
            .expect("the test owns the recipe")
            .set_worker_groups(0, 1);
        let source = LazyGeneratedAgentSource::new_inline(
            recipe.0,
            Arc::new(TiktokenTokenizer::builtin()),
            LazyTruncationReport::new(Some(root)),
            false,
            Rc::new(SimClock::new()),
            StreamAnchorBoard::new(),
            GraphTraceInstanceSequence::default(),
            None,
            None,
        )
        .unwrap();
        // Nothing planned, nothing recorded.
        assert!(source.truncations.borrow().is_empty());
        let streams = usize::try_from(source.streams()).unwrap();
        for _ in 0..streams {
            source
                .next_trace_with_template()
                .await
                .expect("a duration-bounded stream never ends")
                .expect("the source keeps emitting");
        }
        let recorded: Vec<(u64, TreeTruncation)> = source
            .truncations
            .borrow()
            .iter()
            .map(|(index, reason)| (*index, *reason))
            .collect();
        assert_eq!(
            recorded,
            (0..streams as u64)
                .map(|index| (index, TreeTruncation::NodeLimit))
                .collect::<Vec<_>>(),
            "every lowered tree was cut short at its node limit"
        );
        source.finish().await.expect("the report publishes");
        let bytes = std::fs::read(results.path().join(TRUNCATIONS_ARTIFACT))
            .expect("finish published the artifact");
        let published: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        println!("OBSERVED_ARTIFACT {published}");
        assert_eq!(
            published,
            json!({
                "evaluated": true,
                "trees": [
                    {"tree": 0, "reason": "node_limit"},
                    {"tree": 1, "reason": "node_limit"},
                    {"tree": 2, "reason": "node_limit"},
                    {"tree": 3, "reason": "node_limit"},
                ],
            })
        );
    }

    #[tokio::test]
    async fn finish_without_a_results_root_skips_publication() {
        let (recipe, _catalog) = lazy_recipe_from(TRUNCATING_STREAM_PROFILE).await;
        let source = source(recipe);
        source.next_trace_with_template().await.unwrap().unwrap();
        assert!(!source.truncations.borrow().is_empty());
        source.finish().await.expect("publication is skipped");
    }

    /// A released slot keeps its predecessor's layer until the trace completes.
    ///
    /// The slot is released at the root-final anchor, deliberately, so a tree's
    /// background children may overlap its successor. The layer is released
    /// only on whole-trace completion, so a slot whose background children
    /// outlive its anchor holds more than one live layer at a time: the
    /// live-layer set is bounded by the traces in flight, not by the
    /// stream-slot count. A window-only test cannot reach this case because it
    /// completes each trace before emitting the next.
    #[tokio::test]
    async fn a_released_slot_keeps_its_predecessors_layer_until_the_trace_completes() {
        let (recipe, _catalog) = lazy_recipe().await;
        let source = source(recipe);
        let streams = usize::try_from(source.streams()).expect("the stream count fits usize");
        // Start every slot first, so the only slot that can start again is one
        // its own anchor released.
        let mut started = Vec::with_capacity(streams);
        for _ in 0..streams {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .expect("a duration-bounded stream never ends")
                .expect("the source keeps emitting");
            started.push(program.profiling.trace.id);
        }
        let first = started[0].clone();
        let anchor = source
            .lowered
            .borrow()
            .values()
            .find(|tree| tree.trace_id == first)
            .map(|tree| tree.anchor_node_id.clone())
            .expect("the first trace's tree is still resident");
        // Report the anchor and nothing else: the trace has not completed.
        source
            .board
            .node_finished(&first, &anchor, source.clock.now_ns());
        let (successor, _template) = source
            .next_trace_with_template()
            .await
            .expect("a duration-bounded stream never ends")
            .expect("the released slot starts its successor");
        let successor_id = successor.profiling.trace.id.clone();
        {
            let state = source.state.borrow();
            assert_eq!(
                state.gating.get(&successor_id).copied(),
                Some(0),
                "the successor starts on the slot the anchor released"
            );
            assert!(
                !state.gating.contains_key(&first),
                "the anchor released the slot, so it no longer waits on the predecessor"
            );
        }
        let live: Vec<String> = source
            .lowered
            .borrow()
            .values()
            .map(|tree| tree.trace_id.clone())
            .collect();
        assert!(
            live.contains(&first),
            "slot 0 released its predecessor but its layer is still live, because the \
             trace has not completed: {live:?}"
        );
        assert!(
            live.contains(&successor_id),
            "the successor's layer is live beside the predecessor's: {live:?}"
        );
        // The predecessor's layer goes away only when its trace completes.
        source.on_trace_complete(&first);
        let remaining: Vec<String> = source
            .lowered
            .borrow()
            .values()
            .map(|tree| tree.trace_id.clone())
            .collect();
        assert!(
            !remaining.contains(&first),
            "completing the trace releases the layer: {remaining:?}"
        );
        assert!(
            remaining.contains(&successor_id),
            "the successor is still in flight: {remaining:?}"
        );
    }

    /// A configured bound below the slot count does not drop streams.
    ///
    /// The budget is the larger of the configured bound and the per-slot
    /// reservation (see the constructor), so a run authored at
    /// `--concurrency 300` drives 300 streams rather than the 255 a budget
    /// clamped to the configured bound would allow.
    ///
    /// The bound is configured small here rather than left at the default 256, so
    /// the case is exercised without draining hundreds of plans on every run.
    /// The mechanism is the same one: the configured bound is below the slot
    /// count, so the channel shrink saturates to one and reserves nothing, and
    /// only the reservation can hold the budget.
    #[tokio::test]
    async fn a_bound_below_the_slot_count_does_not_drop_streams() {
        let (mut recipe, _catalog) = lazy_recipe().await;
        let bound = 8usize;
        let streams = bound + 4;
        let reservation = 2 * streams + 1;
        {
            let recipe = Arc::get_mut(&mut recipe.0).expect("the test owns the recipe");
            recipe.concurrent_streams = streams;
            recipe.bounds.max_unstarted_trees = bound;
        }
        let clock = Rc::new(SimClock::new());
        let source = build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::clone(&clock) as Rc<dyn Clock>,
            false,
            0,
            1,
        );
        assert_eq!(
            source.streams(),
            streams as u64,
            "the source runs the slot count the test asked for"
        );
        assert!(
            bound < streams,
            "the configured bound has to be below the slot count for this case to bite"
        );

        let mut max_window = 0usize;
        for _ in 0..4 {
            let trace_id =
                emit_within_budget(&source, &clock, "a slot above the configured bound").await;
            // Give the pump every chance to run ahead: what stops it must be
            // the window, not a lack of opportunity.
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            let window = source.pending.borrow().len()
                + source.lowered.borrow().len()
                + source.pump.borrow().buffered();
            max_window = max_window.max(window);
            source.on_trace_complete(&trace_id);
        }

        // The configured bound dropped no stream: every slot holds a start time,
        // so every slot is a candidate for `step` rather than parked forever.
        let unstarted = source
            .state
            .borrow()
            .slots
            .iter()
            .filter(|entry| !entry.is_done && !entry.established)
            .count();
        assert_eq!(
            unstarted, 0,
            "every slot is established, so the configured bound dropped no stream"
        );
        assert!(
            max_window <= reservation,
            "the window held {max_window} trees for {streams} slots, over the \
             {reservation} per-slot reservation"
        );
    }

    /// The stored-token half of the window is a cap, not a promise that every
    /// slot's plan is resident at once.
    ///
    /// Lowering is what drops a plan's reservation, so a source that waits for
    /// every slot's next plan before lowering any of them cannot admit a root
    /// once the slots' trees together exceed the budget: the last plan can never
    /// be produced, and the first root is never emitted. This budget fits one
    /// fewer tree than there are slots, which is exactly that case.
    #[tokio::test]
    async fn a_budget_that_cannot_hold_every_slot_still_admits_a_root() {
        let (mut recipe, _catalog) = lazy_recipe().await;
        let streams = recipe.0.concurrent_streams;
        assert!(
            streams > 1,
            "the regression needs more than one concurrent slot"
        );
        // Learn one tree's reservation from a default-budget run of the same
        // profile, so the budget is derived rather than guessed.
        //
        // The reservation is read straight off the pump. `pending` cannot be
        // used for this: `prefetch` requests only the trees inside the lookahead
        // horizon and lowers them in the same call, so a plan lives there only
        // across the pump wait, and the map is empty by the time an emission
        // returns. The probe is built from its own copy of the profile because
        // `build_source_with` reaches the recipe through `Arc::get_mut`, so it
        // must be the sole owner, and the recipe this test is about to tune is
        // still held here.
        let per_tree = {
            let probe = probe_source().await;
            for index in 0..u64::try_from(streams).unwrap() {
                assert!(
                    probe.pump.borrow().request(index),
                    "the pump accepts the first round"
                );
            }
            let mut per_tree = 0u64;
            for _ in 0..streams {
                let unit = std::future::poll_fn(|cx| probe.pump.borrow_mut().poll_plan(cx))
                    .await
                    .expect("the pump plans every tree of the first round")
                    .expect("a first-round tree fits the spec-default budget");
                per_tree = per_tree.max(unit.stored_prompt_tokens);
            }
            per_tree
        };
        assert!(per_tree > 0, "the probe tree stores no prompt tokens");

        let budget = per_tree * u64::try_from(streams - 1).unwrap();
        Arc::get_mut(&mut recipe.0)
            .expect("the test owns the recipe")
            .set_stored_token_budget(budget);

        let source = source(recipe);
        let (program, _template) = source
            .next_trace_with_template()
            .await
            .expect("a budget below the slots' total still admits a root")
            .expect("the source keeps emitting");
        // What makes the emission above a proof is the budget, not a window
        // reading. Lowering is what releases a plan's reservation: the
        // stored-token permit is held only by `pending`, and `lower_window`
        // drops it as it moves the tree into `lowered`, so the window here is
        // the lowered trees and holds nothing -- and `pending` is empty by
        // construction, because `prefetch` returns only once every request has
        // been pulled. The proof is the pair below: the budget cannot hold every
        // slot's plan at once, yet every slot's tree is lowered. A source that
        // waited for all of them before lowering any would block on the pump at
        // the last plan and never emit.
        assert!(
            budget < per_tree * u64::try_from(streams).unwrap(),
            "the budget must be below the slots' first-round total for the emission \
             above to prove anything"
        );
        let lowered = source.lowered.borrow().len();
        assert!(
            lowered >= streams,
            "every slot's tree is lowered ({lowered} for {streams} slots); with a budget \
             that cannot hold them all at once, that is only reachable by lowering as \
             the pump was pulled"
        );
        source.on_trace_complete(&program.profiling.trace.id);
    }

    /// `next_lower_at` names only a resident plan's window.
    ///
    /// A live slot whose window is already open but whose plan is still in
    /// flight has nothing to lower. Counting it would contribute an instant at
    /// or before now, and the minimum over every candidate would then be that
    /// past instant -- which discards the wake the caller builds from this and
    /// leaves a plan that is waiting for its window with nothing to open it.
    #[tokio::test]
    async fn next_lower_at_ignores_a_slot_whose_plan_is_not_resident() {
        let clock = Rc::new(SimClock::new());
        let (recipe, _catalog) = lazy_recipe().await;
        let source = build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::clone(&clock) as Rc<dyn Clock>,
            false,
            0,
            1,
        );
        let now = clock.now_ns();
        // A resident plan for slot 0, whose window is still far in the future.
        assert!(source.pump.borrow().request(0), "the pump accepts tree 0");
        let unit = std::future::poll_fn(|cx| source.pump.borrow_mut().poll_plan(cx))
            .await
            .expect("the pump plans tree 0")
            .expect("a first-round tree fits the spec-default budget");
        let far = now + 10_000 * NS_PER_MS;
        {
            let mut state = source.state.borrow_mut();
            state.slots[0].ready_at_ns = Some(far);
            // Slot 1's window is already open and its plan is not resident.
            state.slots[1].ready_at_ns = Some(now);
        }
        source.pending.borrow_mut().insert(0, unit);
        assert_eq!(
            source.next_lower_at(),
            Some(far - LOAD_AHEAD_NS),
            "only the resident plan names a window; the open slot with no plan does not"
        );
        assert!(
            source.next_lower_at().is_some_and(|at| at > now),
            "the instant is in the future, so the wake built from it is live"
        );
    }

    /// Await one emission, advancing the virtual clock between polls, and fail
    /// rather than hang when the source stops making progress.
    ///
    /// A deadlock in the source is an await that never resolves, and a test that
    /// simply awaits it would hang the suite instead of failing. Polling under a
    /// budget turns that into a named failure. The clock is advanced by hand
    /// because the future is polled outside the runtime's own timer driving.
    ///
    /// The budget scales with the slot count because the pump's request channel
    /// holds one request once the window budget saturates, so a source with many
    /// slots drains one plan per turn and a fixed budget would report a merely
    /// slow source as a stalled one. The clock is advanced far more slowly than
    /// the budget grows for the same reason: a slot's start time is read from
    /// the clock, so a millisecond per poll would carry a long drain past the
    /// phase's start deadline and retire the very slots it is waiting on.
    async fn emit_within_budget(
        source: &LazyGeneratedAgentSource,
        clock: &Rc<SimClock>,
        what: &str,
    ) -> String {
        let streams = usize::try_from(source.streams()).unwrap_or(0);
        let polls = 20_000 + 512 * streams;
        let mut emission = Box::pin(source.next_trace_with_template());
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        for poll in 0..polls {
            if let std::task::Poll::Ready(result) = emission.as_mut().poll(&mut context) {
                return result
                    .expect("a duration-bounded stream never ends")
                    .expect("the source keeps emitting")
                    .0
                    .profiling
                    .trace
                    .id;
            }
            // Let the pump task run, then move virtual time so a parked sleep
            // resolves on a later poll.
            tokio::task::yield_now().await;
            if poll % 64 == 0 {
                clock.advance_to(clock.now_ns() + NS_PER_MS);
            }
        }
        panic!("the source stopped making progress waiting for {what}");
    }

    /// A budget that cannot hold every slot's plan at once must still carry the
    /// stream past its first round.
    ///
    /// The pump blocks once its stored-token reservations fill. After the first
    /// round every slot's next tree is a fresh plan, so the reservations that
    /// free the pump belong to slots whose traces have just completed: a source
    /// that parks on the pump without resolving those anchors never produces the
    /// last plan and never emits again. The sibling test above stops after the
    /// first emission and so never reaches this state; this one runs two full
    /// rounds at the same budget.
    #[tokio::test]
    async fn a_budget_below_the_slots_total_carries_the_stream_past_its_first_round() {
        let (mut recipe, _catalog) = lazy_recipe().await;
        let streams = recipe.0.concurrent_streams;
        assert!(
            streams > 1,
            "the regression needs more than one concurrent slot"
        );
        // Learn one tree's reservation from a default-budget run of the same
        // profile, so the budget is derived rather than guessed.
        //
        // The reservation is read straight off the pump. `pending` cannot be
        // used for this: `prefetch` requests only the trees inside the lookahead
        // horizon and lowers them in the same call, so a plan lives there only
        // across the pump wait, and the map is empty by the time an emission
        // returns. The probe is built from its own copy of the profile because
        // `build_source_with` reaches the recipe through `Arc::get_mut`, so it
        // must be the sole owner, and the recipe this test is about to tune is
        // still held here.
        let per_tree = {
            let probe = probe_source().await;
            for index in 0..u64::try_from(streams).unwrap() {
                assert!(
                    probe.pump.borrow().request(index),
                    "the pump accepts the first round"
                );
            }
            let mut per_tree = 0u64;
            for _ in 0..streams {
                let unit = std::future::poll_fn(|cx| probe.pump.borrow_mut().poll_plan(cx))
                    .await
                    .expect("the pump plans every tree of the first round")
                    .expect("a first-round tree fits the spec-default budget");
                per_tree = per_tree.max(unit.stored_prompt_tokens);
            }
            per_tree
        };
        assert!(per_tree > 0, "the probe tree stores no prompt tokens");

        let budget = per_tree * u64::try_from(streams - 1).unwrap();
        Arc::get_mut(&mut recipe.0)
            .expect("the test owns the recipe")
            .set_stored_token_budget(budget);

        let clock = Rc::new(SimClock::new());
        let source = build_source_with(
            recipe,
            Arc::new(TiktokenTokenizer::builtin()),
            Rc::clone(&clock) as Rc<dyn Clock>,
            false,
            0,
            1,
        );
        for round in 0..2 {
            for slot in 0..streams {
                let trace_id =
                    emit_within_budget(&source, &clock, &format!("round {round} slot {slot}"))
                        .await;
                source.on_trace_complete(&trace_id);
            }
        }
    }

    /// A slot that never settles must not drag the other slots' future plans
    /// into the window.
    ///
    /// The pump plans exactly what it is asked for, so a source that asked for
    /// every index between the lowest and highest live slot would retain a gated
    /// slot's whole sequential future: the retained count would then grow with
    /// the fastest slot's progress instead of with the slot count, and the
    /// reservations it pinned would eventually block the fast slots. Asking by
    /// slot demand bounds it at one plan per slot in each of `pending` and
    /// `lowered`.
    #[tokio::test]
    async fn a_gated_slot_does_not_retain_the_other_slots_future_plans() {
        let (recipe, _catalog) = lazy_recipe().await;
        let source = source(recipe);
        let streams = source.streams() as usize;
        // Hold the first root open for the whole test, so its slot never
        // settles and the other slots advance alone.
        let (gated, _template) = source
            .next_trace_with_template()
            .await
            .expect("a duration-bounded stream never ends")
            .expect("the source keeps emitting");
        let gated_trace = gated.profiling.trace.id.clone();
        for _ in 0..64 {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .expect("a gated slot does not stall the others")
                .expect("the source keeps emitting");
            if program.profiling.trace.id != gated_trace {
                source.on_trace_complete(&program.profiling.trace.id);
            }
        }
        let retained = source.pending.borrow().len() + source.lowered.borrow().len();
        assert!(
            retained <= 2 * streams,
            "the window retained {retained} plans for {streams} slots after 64 emissions; \
             one plan per slot in `pending` and `lowered` is the bound"
        );
    }

    #[tokio::test]
    async fn phase_scoped_lazy_instances_return_the_original_known_template() {
        let (recipe, _catalog) = lazy_recipe().await;
        let mut source = source(recipe);
        source.instances = GraphTraceInstanceSequence::default().in_phase(3);
        let (program, template_id) = source
            .next_trace_with_template()
            .await
            .expect("phase-scoped source emits")
            .expect("the source keeps emitting");
        assert_eq!(template_id, trace_id(0));
        assert_eq!(
            program.profiling.trace.id,
            format!("phase-3::{template_id}::instance-0")
        );
        source.on_trace_complete(&program.profiling.trace.id);
    }

    /// A warmup phase plans the disjoint warmup tree set, whose planner indices
    /// start above the profiling set. The source must name those trees by the
    /// phase's own plan order as well, or its window can never be satisfied and
    /// the phase stalls before emitting anything.
    #[tokio::test]
    async fn a_warmup_phase_plans_and_emits_its_own_tree_set() {
        let (recipe, _catalog) = lazy_recipe().await;
        let source = warmup_source(recipe);
        let (program, template_id) = source
            .next_trace_with_template()
            .await
            .expect("a warmup phase never stalls")
            .expect("the source keeps emitting");
        let start = program
            .driver
            .stream_start()
            .expect("a stream root carries its pacing facts");
        assert!(
            start.tree_index < source.streams(),
            "a warmup root runs on profiling slot `i mod C`, not on its offset planner \
             index: {}",
            start.tree_index
        );
        assert!(
            template_id.starts_with(&format!("generated-agent-tree-{WARMUP_TREE_OFFSET:08}")),
            "the warmup tree set is planned above the profiling set: {template_id}"
        );
        assert!(
            source
                .pending
                .borrow()
                .keys()
                .chain(source.lowered.borrow().keys())
                .all(|index| *index >= WARMUP_TREE_OFFSET),
            "every planned warmup tree is named by its offset planner index"
        );
    }

    /// A phase whose worker group owns only some slots holds no plan for the
    /// trees the other groups run: an orphan plan would pin its stored-token
    /// reservation forever and stall the pump.
    #[tokio::test]
    async fn a_worker_group_holds_only_the_plans_it_owns() {
        let (recipe, _catalog) = lazy_recipe().await;
        let source = build_source(recipe, false, 0, 2);
        let (program, _template) = source
            .next_trace_with_template()
            .await
            .expect("a partial worker group still emits")
            .expect("the source keeps emitting");
        assert!(
            source
                .pending
                .borrow()
                .keys()
                .chain(source.lowered.borrow().keys())
                .all(|index| source.owns_tree(*index)),
            "a worker group holds a plan for a tree another group runs"
        );
        assert!(
            source.lowered.borrow().len() < source.streams() as usize,
            "group 0 of 2 owns only half the slots"
        );
        source.on_trace_complete(&program.profiling.trace.id);
    }

    /// A duration-bounded stream for an endpoint that requires raw token IDs.
    const TOKEN_STREAM_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
concurrent_sessions = 2
startup_interval_ms = 0
duration_minutes = 0.5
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

    /// Token mode on the lazy path, end to end through the source.
    ///
    /// The lazily planned stream derives the token alphabet once at load and
    /// logs its manifest once, as the eager path does, however many phase
    /// sources it builds. Every emitted node carries exact token IDs from that
    /// alphabet on a typed handle the catalog resolves, and a token-mode tree
    /// still interns into a private layer (its placeholder messages and token
    /// arrays) that its completion removes, while the sealed base pins nothing. The per-node placeholder map is drained by
    /// lowering, so it does not grow with the stream.
    #[test]
    fn a_token_mode_stream_lowers_exact_ids_into_removable_layers() {
        const EMISSIONS: usize = 12;
        let tokenizer_dir = tempfile::tempdir().unwrap();
        super::super::tests::write_tokenizer_dir(tokenizer_dir.path(), true);
        let tokenizer = Arc::new(
            aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(tokenizer_dir.path())
                .unwrap(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ((), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            runtime.block_on(async {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("profile.toml");
                std::fs::write(&path, TOKEN_STREAM_PROFILE).unwrap();
                let raw: Box<RawValue> = serde_json::value::to_raw_value(&json!({
                    "type": "file",
                    "format": "generated_agent",
                    "path": path,
                    "sampling": "sequential",
                    "options": {"execution_nonce": NONCE, "salt": "fixed:12345"},
                }))
                .unwrap();
                let prepared = GeneratedAgentRunnerGraphInputAdapter
                    .load_for_endpoint_with_policy(
                        &raw,
                        &GraphInputContext {
                            tokenizer: tokenizer.as_ref(),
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
                    .unwrap();
                let recipe = prepared
                    .lazy_recipe
                    .expect("a duration-bounded stream carries a lazy recipe");
                let catalog = prepared.catalog.expect("the recipe owns its catalog");
                assert!(
                    live_handles(&catalog).is_empty(),
                    "token mode has no block-derived system message, so the base pins nothing"
                );

                // A second phase over the same recipe reuses the load-time
                // dictionary rather than deriving (and logging) it again.
                let recipe = Arc::clone(&recipe.0);
                let _warmup = LazyGeneratedAgentSource::new_inline(
                    Arc::clone(&recipe),
                    tokenizer.clone(),
                    LazyTruncationReport::new(None),
                    true,
                    Rc::new(SimClock::new()),
                    StreamAnchorBoard::new(),
                    GraphTraceInstanceSequence::default(),
                    None,
                    None,
                )
                .unwrap();
                let source = LazyGeneratedAgentSource::new_inline(
                    recipe,
                    tokenizer.clone(),
                    LazyTruncationReport::new(None),
                    false,
                    Rc::new(SimClock::new()),
                    StreamAnchorBoard::new(),
                    GraphTraceInstanceSequence::default(),
                    None,
                    None,
                )
                .unwrap();

                for _ in 0..EMISSIONS {
                    let (program, _template) = source
                        .next_trace_with_template()
                        .await
                        .expect("a duration-bounded stream never ends")
                        .expect("the source keeps emitting");
                    let trace_id = program.profiling.trace.id.clone();
                    assert_eq!(
                        source
                            .token_content
                            .as_ref()
                            .expect("token mode lowers token content")
                            .borrow()
                            .pending_messages(),
                        0,
                        "lowering drains every node's placeholder messages"
                    );
                    let layer = source
                        .lowered
                        .borrow()
                        .values()
                        .find(|tree| tree.trace_id == trace_id)
                        .and_then(|tree| tree.layer)
                        .expect("a token-mode tree publishes its own layer");
                    let (_, store) = catalog.published_snapshot().unwrap();
                    let mut nodes = 0;
                    for llm in program
                        .profiling
                        .graph
                        .nodes
                        .values()
                        .filter_map(|node| node.as_llm())
                    {
                        let handle = Handle::from_raw(
                            llm.metadata[TOKEN_IDS_HANDLE_METADATA_KEY]
                                .as_u64()
                                .expect("a token-native node carries its token-ID handle"),
                        );
                        assert_eq!(handle.layer(), layer, "the IDs live in the tree's layer");
                        let node = store.node(handle).expect("the snapshot resolves the IDs");
                        let ContentMetadata::TokenIds { token_ids } = node.metadata else {
                            panic!("token-ID handle names {:?}", node.metadata);
                        };
                        assert!(!token_ids.is_empty());
                        // Alphabet: t0..t1099 minus t5 (eos id) and t7 (pad
                        // content); the special <s> (ID 1100) is excluded.
                        assert!(
                            token_ids
                                .iter()
                                .all(|id| *id < 1100 && *id != 5 && *id != 7),
                            "{token_ids:?} leaves the derived alphabet"
                        );
                        nodes += 1;
                    }
                    assert!(nodes > 0, "the tree has LLM nodes");
                    drop(store);

                    source.on_trace_complete(&trace_id);
                    assert!(
                        !live_layers(&catalog).contains(&layer),
                        "completion removes the token-mode tree's layer"
                    );
                }
            });
        });
        assert_eq!(
            logs.matches("generated_agent token dictionary").count(),
            1,
            "the lazy path logs the alphabet manifest once at load: {logs}"
        );
        assert!(logs.contains("manifest="), "{logs}");
    }

    /// A completed tree's layer is removed in the same step: a fresh snapshot
    /// can no longer reach any handle the tree interned, while the pinned
    /// run-lifetime base layer stays reachable.
    #[tokio::test]
    async fn a_completed_tree_releases_its_layer() {
        let (recipe, catalog) = lazy_recipe().await;
        let base = live_handles(&catalog);
        assert!(
            !base.is_empty(),
            "the sealed base layer holds the shared system message"
        );

        let source = source(recipe);
        let (program, _template) = source.next_trace_with_template().await.unwrap().unwrap();
        let trace_id = program.profiling.trace.id.clone();

        // Several slots start inside the lookahead window at once, so more than
        // one tree is lowered here; the layer the emitted trace came from is
        // the one completion must release.
        let layer = source
            .lowered
            .borrow()
            .values()
            .find(|tree| tree.trace_id == trace_id)
            .map(|tree| tree.layer)
            .expect("the emitted trace's tree is still lowered");
        let tree_handles: Vec<Handle> = live_handles(&catalog)
            .into_iter()
            .filter(|handle| Some(handle.layer()) == layer)
            .collect();
        assert!(
            !tree_handles.is_empty(),
            "the tree interned its own content into a private layer"
        );

        source.on_trace_complete(&trace_id);
        let after = live_handles(&catalog);
        for handle in &tree_handles {
            assert!(
                !after.contains(handle),
                "a removed layer's handle {handle} is still reachable"
            );
        }
        for handle in &base {
            assert!(
                after.contains(handle),
                "the pinned base layer's handle {handle} was evicted"
            );
        }
    }

    /// A phase that ends on its session limit releases the lowered trees it
    /// never emitted.
    ///
    /// `step` returns `Finished` without retiring its slots, so the trees the
    /// lookahead window had already lowered for them are unreachable work: no
    /// trace was minted, so nothing settles them and nothing else removes their
    /// layers. `finish` is the phase-end hook that releases them, and it must
    /// leave the in-flight traces' layers alone.
    #[tokio::test]
    async fn a_limit_finished_phase_releases_its_unstarted_layers() {
        let (recipe, catalog) = lazy_recipe().await;
        let mut source = source(recipe);
        let streams = usize::try_from(source.streams()).expect("the stream count fits usize");
        // A session limit equal to the stream count ends the phase exactly when
        // every slot has started once.
        source.session_limit = Some(streams as u64);
        let base_layers = live_layers(&catalog);
        assert!(
            !base_layers.is_empty(),
            "the sealed base layer is live before the phase runs"
        );

        let mut started = Vec::with_capacity(streams);
        for _ in 0..streams {
            let (program, _template) = source
                .next_trace_with_template()
                .await
                .expect("a duration-bounded stream never ends")
                .expect("the source keeps emitting");
            started.push(program.profiling.trace.id);
        }

        // Settle slot 0's anchor without completing its trace, so its successor
        // is lowered on the next turn while the phase is already at its limit.
        let first = started[0].clone();
        let anchor = source
            .lowered
            .borrow()
            .values()
            .find(|tree| tree.trace_id == first)
            .map(|tree| tree.anchor_node_id.clone())
            .expect("the first trace's tree is still resident");
        source
            .board
            .node_finished(&first, &anchor, source.clock.now_ns());

        // The next turn reaches the session limit and ends the phase without
        // emitting the lowered successor.
        assert!(
            source
                .next_trace_with_template()
                .await
                .expect("finishing is not an error")
                .is_none(),
            "the session limit ends the phase"
        );

        // Complete the started traces, so only the never-emitted tree is left.
        for trace_id in &started {
            source.on_trace_complete(trace_id);
        }

        let unstarted = source
            .lowered
            .borrow()
            .values()
            .find(|tree| tree.program.is_some())
            .map(|tree| tree.layer)
            .expect("the successor lowered for the released slot was never emitted")
            .expect("a lowered tree interns its own layer");
        assert!(
            live_layers(&catalog).contains(&unstarted),
            "the never-emitted tree's layer is still pinned"
        );

        source.finish().await.expect("the report publishes");
        assert_eq!(
            live_layers(&catalog),
            base_layers,
            "finish released every layer the phase lowered but never emitted"
        );
    }

    /// The shared system and tool-catalog message is pinned in the base, so no
    /// tree re-interns a copy of it into its own removable layer.
    ///
    /// This is the lazy window memory bound's dominant term: the shared system prompt and
    /// tool catalog is the largest single piece of a generated-agent request, so
    /// one copy per live tree would scale the run's memory with
    /// `concurrent_sessions` instead of with the lookahead window.
    #[tokio::test]
    async fn the_shared_system_message_is_pinned_once_in_the_base() {
        let (recipe, catalog) = lazy_recipe().await;
        let (_, store) = catalog.published_snapshot().expect("catalog snapshot");
        let base: BTreeSet<Handle> = store.handles().collect();
        let base_system: Vec<Handle> = base
            .iter()
            .copied()
            .filter(|handle| store.node(*handle).and_then(NodeView::role) == Some("system"))
            .collect();
        assert_eq!(
            base_system.len(),
            1,
            "the sealed base layer holds the shared system and tool-catalog message exactly \
             once: {base:?}"
        );
        drop(store);

        let source = source(recipe);
        for ordinal in 0..2 {
            let (program, _template) = source.next_trace_with_template().await.unwrap().unwrap();
            let trace_id = program.profiling.trace.id.clone();
            let (_, store) = catalog.published_snapshot().expect("catalog snapshot");
            let private_system: Vec<Handle> = store
                .handles()
                .filter(|handle| !base.contains(handle))
                .filter(|handle| store.node(*handle).and_then(NodeView::role) == Some("system"))
                .collect();
            assert!(
                private_system.is_empty(),
                "tree {ordinal} ({trace_id}) interned a second copy of the shared system \
                 message into its private layer: {private_system:?}"
            );
            // The tree did lower content of its own, so the empty list above is
            // a dedup hit rather than a tree that lowered nothing.
            assert!(
                store.handles().any(|handle| !base.contains(&handle)),
                "tree {ordinal} interned its own content into a private layer"
            );
            source.on_trace_complete(&trace_id);
        }
    }
}
