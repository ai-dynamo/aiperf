// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The seeded per-tree planner.
//!
//! Each tree samples from its own random stream derived from the profile seed
//! and the tree index, so a run can plan trees lazily, in any order, with the
//! same result as planning them all up front. That property is what lets the
//! distributed path partition trees across worker groups and still produce a
//! byte-identical plan.
//!
//! The draw order is an external contract: it is fixed by the oracle's
//! `agent-loadgen/rng/v1` derivation. See [`crate::graph::generated_agent::profile`] for the resolved
//! input and [`crate::graph::generated_agent::model`] for the output.
//!
//! This is a faithful port of the oracle's scenario planner.
//! Two deliberate deviations apply:
//!
//! - **Cut short, not refused.** Where the oracle's code errors on a per-tree limit
//!   overflow (`max_total_input_tokens` exceeded, or compaction taking the last
//!   `max_nodes` slot), the tree is cut short and the truncation is reported on
//!   [`TreePlan::truncated`]. The oracle's documentation already describes the
//!   cut-short behaviour; its code does not implement it.
//! - **AIPerf caps.** A profile may lower, but not raise, the per-tree caps;
//!   see [`crate::graph::generated_agent::profile`].

use std::collections::BTreeMap;

use aiperf_core::digest::lower_hex;
use aiperf_core::rng::agent_loadgen_v1;
use rand::Rng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Exp};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tracing::debug;

use crate::graph::generated_agent::contracts::{AgentContext, TraceRequest};
use crate::graph::generated_agent::error::{Error, Result};
use crate::graph::generated_agent::limits::limits;
use crate::graph::generated_agent::model::{
    CompactionExpectedEffect, GeneratedCompactionAttempt, GeneratedCompactionOperation,
    GeneratedNode, GeneratedSession, GeneratedToolEvent, PlannedSegment, PlannedTree,
};
use crate::graph::generated_agent::profile::{
    Interpolation, RateUnit, ResolvedGeneratorConfig, ResolvedLoad, ToolClass,
};

/// Trees planned to convert a request-rate schedule into session arrivals.
const RATE_CALIBRATION_TREES: usize = 1_000;

// The eager run-wide bounds (`Limits::eager_nodes` planned nodes,
// `Limits::eager_stored_tokens` stored unique prompt tokens,
// `Limits::eager_input_blocks` cumulative input blocks and
// `Limits::eager_segments` cumulative planned segments), the per-tree
// stored-block bound and the arrival-proposal ceiling are the `Limits` fields in
// [`crate::graph::generated_agent::limits`], read once per process and overridable through
// `AIPERF_GENERATED_AGENT_*`. They live there rather than here because
// [`crate::graph::generated_agent::profile`] validates a profile against the same per-tree values, and
// two owners for one bound is how a profile gets validated against a cap the
// budget does not agree with.
//
// The stored-token bound is the one that decides whether a large profile plans
// at all, because it is a memory bound rather than a work bound: a planned node
// carries its whole cumulative prompt twice — once as
// `TraceRequest::input_sequence_hashes` and once as its segments' blocks — so a
// plan costs an estimated 38 bytes of resident memory per stored token; planning
// `diurnal-8h` measured about 46 bytes with planner overhead. The default is
// about 304-365 GiB of plan, which is the largest a benchmark host is expected
// to hold; the override is how a larger host goes further.
//
// The block and segment bounds hold the other two dimensions of that clone. A
// node clones its whole cumulative prompt, so the plan's memory grows with the
// cumulative prompt rather than with the stored unique one, and the two are
// charged separately because a segment that carries no blocks — a tool result
// that sampled zero tokens — costs the segment bound and not the block one.
//
// The arrival-proposal ceiling is a loop-iteration bound, not a plan bound: the
// arrival loop proposes at the peak rate for the whole schedule, so its work is
// `peak × duration` however few proposals are accepted, and the profile is
// untrusted input. The accepted count is a different quantity — a spiky schedule
// proposes at its peak for every bucket and accepts near the mean — so it is
// bounded separately, by the node budget, in the loop. At seed 42 the calibrated
// arrival profiles propose 4,018 (an unvendored calibration) and 22,955
// (`profiles/agent/diurnal-8h.toml`).

/// The tree index the shared-prefix builder plans under.
///
/// The shared builder is not a tree. It lowers the system prefix and the tool
/// catalog once, and its owners land in the planner's `shared_label_owners`, so
/// it is the one builder exempt from the per-tree stored-block charge: that
/// charge bounds a single tree, and the shared prefix belongs to none.
///
/// This value is reserved, not merely unused: `usize::MAX` is representable on
/// every 64-bit target, so a caller that asked for it would otherwise plan a
/// real tree under the shared identity — exempt from the charge and colliding
/// with the shared prefix's ownership. [`TreePlanner::plan_tree_with_report`]
/// refuses it for that reason.
const SHARED_PREFIX_TREE_INDEX: usize = usize::MAX;

/// The trees a plan set reserves up front, whatever the declared count.
///
/// The tree count comes straight from the profile's `load.num_sessions` or its
/// sampled arrival schedule, which is bounded below (non-zero) but not above, so
/// it is not a safe reservation: `Vec::with_capacity` on an enormous declared
/// count aborts the process before the loop can charge the eager budget and
/// refuse. Reserve a bounded prefix and let the vector grow instead —
/// `EagerBudget::charge` refuses the tree that crosses the node limit long
/// before growth becomes the cost.
///
/// The prefix is sized so a normal run never grows the vector. Two calibrated
/// arrival profiles plan 1,013 trees (an unvendored calibration, about 16
/// requests per tree) and 13,939 trees (`profiles/agent/diurnal-8h.toml`, about
/// 120), so this is far above either. The node budget admits several million
/// trees at the shipped densities, so the reservation does not cover every
/// accepted plan; that is what the growth path is for — the reservation only has
/// to keep a normal run from reallocating, and the node budget still refuses the
/// tree that crosses it. The reservation is `count.min(PLANNED_TREES_RESERVE)`,
/// so a small run reserves only what it needs; at the current `TreePlan` size
/// the worst case is about 36 MiB, which cannot abort.
const PLANNED_TREES_RESERVE: usize = 262_144;

/// The most parallel tool events one turn reserves room for.
///
/// `parallel_count` is an authored distribution validated only against
/// `Limits::max_nodes`, so it can name a count no host can hold. The event list
/// still grows to the sampled count — the node budget bounds the turn — but the
/// reservation is capped so a large declared count cannot abort the process
/// before the loop can charge anything. The largest shipped profile samples a
/// fan-out of four, so the cap is never reached by a legitimate profile.
const PARALLEL_TOOL_EVENTS_RESERVE: usize = 1_024;

/// The deepest nesting the planner recurses on its caller's stack.
///
/// `generate_session` recurses once per subagent level, and a debug build needs
/// on the order of 16 KiB of stack per level, so a caller with the blocking
/// pool's 2 MiB default cannot serve much more than this. Past it the tree is
/// planned on a thread whose stack is sized from the profile's own depth, which
/// is what makes `Limits::depth` a real bound rather than a nominal one. Real
/// subagent nesting is one or two levels and the deepest recorded fixture is
/// three, so a legitimate profile never leaves this path.
const INLINE_PLANNING_DEPTH: usize = 64;

/// Stack reserved per subagent level on the sized planning thread.
///
/// Four times the measured debug cost per level, so a debug and a release build
/// both fit and a frame deeper than the measurement saw does not reintroduce
/// the abort.
const PLANNING_STACK_PER_LEVEL: usize = 64 * 1024;

/// Stack reserved on the sized planning thread beyond the per-level cost.
const PLANNING_STACK_BASE: usize = 1024 * 1024;

/// How many trees one planning batch plans in parallel.
///
/// Bounded by the tree count and the machine's available parallelism. A host
/// that cannot report its parallelism, and a set of one tree, plan serially.
fn planning_width(count: usize) -> usize {
    if count <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(count)
        .max(1)
}

/// The tree-index base of the warmup tree set.
///
/// Warmup tree `i` is planned at tree index `2^40 + i`. Block labels and
/// planned session IDs embed the tree index, so a warmup tree shares no
/// repository, session or history label with the profiling tree of the same
/// ordinal. The shared system-prompt and tool-catalog prefix is common to both
/// by design. The offset is far above any plausible profiling tree count, so
/// the two index spaces never collide.
pub const WARMUP_TREE_BASE: usize = 1 << 40;

/// Sampled open-loop tree start times.
#[derive(Debug, Clone)]
pub struct ArrivalPlan {
    /// Start offset of each tree, in tree-index order.
    pub arrival_ms: Vec<u64>,
    /// Session rate per bucket, after converting a request-rate schedule.
    pub sessions_per_minute: Vec<f64>,
    /// Mean requests per tree used for that conversion.
    pub calibration_requests_per_tree: Option<f64>,
}

/// Why a tree stopped before its root session completed.
///
/// A per-tree limit overflow cuts the tree short instead of
/// failing the plan. The truncation is reported so the adapter can record it in
/// the plan-context artifact. This is an accepted difference from the oracle,
/// whose code errors on these cases even though its documentation describes the
/// cut-short behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeTruncation {
    /// The tree's cumulative planned input reached `limits.max_total_input_tokens`.
    TotalInputTokens,
    /// Compaction needed a node slot but the tree had reached `limits.max_nodes`.
    ///
    /// Unreachable, and kept to mirror the oracle's structure. The session loop
    /// breaks on `nodes.len() >= max_nodes` before it can call the compaction
    /// emitter, so the emitter always sees at least one free slot; and
    /// `compaction.max_attempts == 0` is refused by profile validation, so its
    /// attempt count is never zero. The oracle's corresponding `bail!` is
    /// unreachable for those same two reasons, so this is not a divergence from
    /// it: no test can reach the branch on either side, and none is missing.
    CompactionNodeLimit,
    /// The tree reached `limits.max_nodes` while generating a session.
    NodeLimit,
}

impl TreeTruncation {
    /// The reason's stable name in the plan-context and truncation artifacts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TotalInputTokens => "total_input_tokens",
            Self::CompactionNodeLimit => "compaction_node_limit",
            Self::NodeLimit => "node_limit",
        }
    }
}

/// One planned tree, with the bookkeeping the plan-context artifact needs.
#[derive(Debug, Clone)]
pub struct TreePlan {
    /// The planned tree, byte-equal to its `trees.jsonl` row.
    pub tree: PlannedTree,
    /// Why the tree was cut short, when a per-tree limit truncated it.
    pub truncated: Option<TreeTruncation>,
    /// The tree's stored unique prompt tokens: its own segment blocks, which
    /// the segment store holds once for the tree. The shared prefix is stored
    /// once per run and is not counted here.
    pub stored_prompt_tokens: u64,
}

/// The profiling and warmup tree sets of one finite plan.
#[derive(Debug, Clone)]
pub struct PlannedRun {
    /// Profiling trees, in tree-index order (`trees.jsonl` order).
    pub profiling: Vec<TreePlan>,
    /// Warmup trees, in warmup-ordinal order; empty when warmup was not planned.
    pub warmup: Vec<TreePlan>,
}

/// The trees of one finite plan that a per-tree limit cut short, without the
/// trees themselves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlannedTruncations {
    /// `(profiling tree index, reason)`, in tree-index order.
    pub profiling: Vec<(usize, TreeTruncation)>,
    /// `(warmup ordinal, reason)`, in warmup-ordinal order; empty when warmup
    /// was not planned. The tree's own index is `WARMUP_TREE_BASE + ordinal`.
    pub warmup: Vec<(usize, TreeTruncation)>,
}

/// The run-wide eager budget shared by the profiling and warmup tree sets.
struct EagerBudget {
    nodes: u64,
    stored: u64,
    /// Cumulative input blocks, across every tree charged so far.
    input_blocks: u64,
    /// Cumulative cloned segments, across every tree charged so far.
    ///
    /// The block charge above cannot see a segment that carries no blocks, and a
    /// tool result that sampled zero tokens still appends one, so this is the
    /// bound that holds them.
    segments: u64,
    /// The resolved `tokens.block_size`, which turns a tree's cumulative input
    /// tokens into the blocks it clones. `ResolvedGeneratorConfig::validate`
    /// refuses a zero, and every `EagerBudget` is built from a validated
    /// config, so the division in `charge` cannot divide by zero.
    block_size: u64,
}

impl EagerBudget {
    /// Charges one planned tree and refuses an over-budget plan.
    fn charge(&mut self, index: usize, plan: &TreePlan) -> Result<()> {
        let limits = limits()?;
        self.nodes = self.nodes.saturating_add(plan.tree.nodes.len() as u64);
        if self.nodes > limits.eager_nodes {
            return Err(Error::PlanBound {
                bound: "planned nodes".to_owned(),
                limit: limits.eager_nodes,
                reached: format!("tree {index}"),
            });
        }
        self.stored = self.stored.saturating_add(plan.stored_prompt_tokens);
        if self.stored > limits.eager_stored_tokens {
            return Err(Error::PlanBound {
                bound: "stored unique prompt tokens".to_owned(),
                limit: limits.eager_stored_tokens,
                reached: format!("tree {index}"),
            });
        }
        // Every node clones its whole cumulative prompt twice — once as its
        // request's input sequence hashes and once as its segments' blocks — so
        // the plan's cloned prompt memory is one `u64` per block, twice over,
        // and it grows with the cumulative prompt rather than with the stored
        // unique one. `total_input_tokens` is the exact sum of
        // `blocks * block_size` over the tree's nodes, so this division is
        // exact and the charge is the tree's true clone count.
        self.input_blocks = self
            .input_blocks
            .saturating_add(plan.tree.total_input_tokens / self.block_size);
        if self.input_blocks > limits.eager_input_blocks {
            return Err(Error::PlanBound {
                bound: "cumulative input blocks".to_owned(),
                limit: limits.eager_input_blocks,
                reached: format!("tree {index}"),
            });
        }
        // Every node clones its whole cumulative segment list, so the plan's
        // segment memory is the sum of the list lengths over the tree's nodes,
        // not the tree's final length. A segment that carries no blocks costs
        // nothing to the charge above — a zero-token tool result is one — so
        // this is the only bound that sees a wide parallel fan-out.
        let tree_segments: u64 = plan
            .tree
            .nodes
            .iter()
            .map(|node| node.segments.len() as u64)
            .sum();
        self.segments = self.segments.saturating_add(tree_segments);
        if self.segments > limits.eager_segments {
            return Err(Error::PlanBound {
                bound: "cumulative planned segments".to_owned(),
                limit: limits.eager_segments,
                reached: format!("tree {index}"),
            });
        }
        Ok(())
    }
}

/// Plans top-level session trees independently.
pub struct TreePlanner {
    config: ResolvedGeneratorConfig,
    profile_digest_sha256: String,
    shared_prefix: Vec<u64>,
    shared_label_owners: BTreeMap<u64, String>,
    arrivals: Option<ArrivalPlan>,
    /// The eager budget the arrival calibration already spent.
    ///
    /// Converting a request rate into a session rate plans
    /// [`RATE_CALIBRATION_TREES`] trees before the run-wide bound exists. Those
    /// are real trees under the same per-tree caps, so they are charged here and
    /// seeded into the budget [`TreePlanner::plan_all_with_warmup`] creates;
    /// otherwise a profile buys a thousand unbudgeted trees ahead of any
    /// refusal.
    calibration: EagerBudget,
}

impl TreePlanner {
    /// Builds a planner, sampling the shared prefix and the arrival schedule.
    pub fn new(config: ResolvedGeneratorConfig) -> Result<Self> {
        config.validate()?;
        let digest =
            Sha256::digest(
                serde_json::to_vec(&config).map_err(|error| Error::Invariant {
                    message: format!("resolved profile cannot be serialized: {error}"),
                })?,
            );
        let profile_digest_sha256 = lower_hex(&digest[..]);
        // Read the block size before `config` moves into the planner: the
        // calibration budget needs it, and the struct literal cannot borrow the
        // binding it is still initializing.
        let block_size = config.block_size as u64;
        let mut planner = Self {
            config,
            profile_digest_sha256,
            shared_prefix: Vec::new(),
            shared_label_owners: BTreeMap::new(),
            arrivals: None,
            calibration: EagerBudget {
                nodes: 0,
                stored: 0,
                input_blocks: 0,
                segments: 0,
                block_size,
            },
        };
        let mut shared = TreeBuilder::new(
            &planner,
            SHARED_PREFIX_TREE_INDEX,
            agent_loadgen_v1(planner.config.seed, "shared"),
        )?;
        let system_tokens = shared.config.system_prefix_tokens.sample(&mut shared.rng)?;
        let tool_tokens = shared.config.tool_catalog_tokens.sample(&mut shared.rng)?;
        let mut prefix = shared.segment("shared:system", system_tokens)?;
        prefix.extend(shared.segment("shared:tools", tool_tokens)?);
        let owners = std::mem::take(&mut shared.label_owners);
        planner.shared_prefix = prefix;
        planner.shared_label_owners = owners;
        let mut calibration = EagerBudget {
            nodes: 0,
            stored: 0,
            input_blocks: 0,
            segments: 0,
            block_size: planner.config.block_size as u64,
        };
        planner.arrivals = planner.sample_arrivals(&mut calibration)?;
        planner.calibration = calibration;
        Ok(planner)
    }

    /// The resolved profile this planner plans from.
    #[must_use]
    pub fn config(&self) -> &ResolvedGeneratorConfig {
        &self.config
    }

    /// The SHA-256 of the resolved profile's canonical JSON.
    #[must_use]
    pub fn profile_digest_sha256(&self) -> &str {
        &self.profile_digest_sha256
    }

    /// Blocks every request starts with: the system prompt and tool catalog.
    #[must_use]
    pub fn shared_prefix(&self) -> &[u64] {
        &self.shared_prefix
    }

    /// How many blocks the shared prefix occupies.
    #[must_use]
    pub fn shared_prefix_blocks(&self) -> usize {
        self.shared_prefix.len()
    }

    /// Open-loop arrivals, when the load is an arrival schedule.
    #[must_use]
    pub fn arrivals(&self) -> Option<&ArrivalPlan> {
        self.arrivals.as_ref()
    }

    /// Number of trees, or `None` for streams that run until a duration.
    #[must_use]
    pub fn tree_count(&self) -> Option<usize> {
        match (&self.config.load, &self.arrivals) {
            (_, Some(arrivals)) => Some(arrivals.arrival_ms.len()),
            (ResolvedLoad::Streams { num_sessions, .. }, None) => *num_sessions,
            (ResolvedLoad::Arrivals { .. }, None) => Some(0),
        }
    }

    /// Whether worker group `group` of `groups` owns tree `index`.
    ///
    /// Streams partition by stream slot, so a slot's back-to-back trees stay on
    /// one worker group: group g owns tree i when
    /// `(i mod concurrent_sessions) mod groups == g`. Arrivals partition by
    /// tree index (`i mod groups == g`); arrival offsets stay global. One
    /// group (or zero, treated as one) owns every tree.
    #[must_use]
    pub fn worker_group_owns(&self, index: usize, group: usize, groups: usize) -> bool {
        worker_group_owns(&self.config.load, index, group, groups)
    }

    /// The lowest worker group of `groups` that this plan leaves with nothing
    /// to run, or `None` when every group owns work.
    ///
    /// The ownership keys [`Self::worker_group_owns`] partitions are dense —
    /// stream slots `0..min(trees, concurrent_sessions)`, or tree indices
    /// `0..trees` for arrivals — and key `k` goes to group `k mod groups`, so
    /// exactly the groups below the key count own work. A duration-bounded
    /// stream has no tree count; every slot runs a tree, so its keys are its
    /// `concurrent_sessions` slots. A plan with no trees at all is not reported
    /// here: it is refused on its own, whatever the group count.
    ///
    /// The controller asks this before any worker group starts, and each worker
    /// group asks it again before lowering, so an over-partitioned run is
    /// refused rather than admitted with an idle group.
    #[must_use]
    pub fn first_unowned_worker_group(&self, groups: usize) -> Option<UnownedWorkerGroup> {
        if groups <= 1 {
            return None;
        }
        let tree_count = self.tree_count();
        let (keys, key) = match (&self.config.load, tree_count) {
            (_, Some(0)) => return None,
            (
                ResolvedLoad::Streams {
                    concurrent_sessions,
                    ..
                },
                trees,
            ) => {
                let slots = (*concurrent_sessions).max(1);
                (
                    trees.map_or(slots, |trees| trees.min(slots)),
                    WorkerGroupOwnershipKey::StreamSlot,
                )
            }
            (ResolvedLoad::Arrivals { .. }, trees) => {
                (trees.unwrap_or(0), WorkerGroupOwnershipKey::PlannedArrival)
            }
        };
        (keys < groups).then_some(UnownedWorkerGroup { groups, keys, key })
    }

    /// Plans one top-level session tree with tree-local ordinals.
    ///
    /// Node 0 is the tree's first request and has no dependencies.
    pub fn plan_tree(&self, index: usize) -> Result<PlannedTree> {
        self.plan_tree_with_report(index).map(|plan| plan.tree)
    }

    /// Plans one tree and reports any per-tree-limit truncation.
    pub fn plan_tree_with_report(&self, index: usize) -> Result<TreePlan> {
        if index == SHARED_PREFIX_TREE_INDEX {
            // Reserved for the shared-prefix builder, which is not a tree. A
            // real tree planned under it would take the shared builder's
            // exemption from the stored-block charge and collide with the shared
            // prefix's ownership, so the index is refused rather than planned.
            return Err(Error::Invariant {
                message: "the shared-prefix tree index is not a plan index".to_owned(),
            });
        }
        if self.config.max_depth <= INLINE_PLANNING_DEPTH {
            return self.plan_tree_inner(index);
        }
        // `generate_session` recurses once per subagent level, so a profile that
        // authors deep nesting would otherwise spend the caller's stack — the
        // blocking pool's 2 MiB default — and abort the process instead of
        // returning a plan. The stack is sized from the profile's own depth, so
        // the authored cap is what bounds the recursion rather than the thread
        // the caller happened to use.
        let stack_size = PLANNING_STACK_BASE.saturating_add(
            self.config
                .max_depth
                .saturating_mul(PLANNING_STACK_PER_LEVEL),
        );
        std::thread::scope(|scope| {
            let handle = std::thread::Builder::new()
                .name(format!("generated-agent-plan-{index}"))
                .stack_size(stack_size)
                .spawn_scoped(scope, || self.plan_tree_inner(index))
                .map_err(|error| Error::Invariant {
                    message: format!(
                        "could not start the generated-agent planning thread: {error}"
                    ),
                })?;
            handle.join().map_err(|_| Error::Invariant {
                message: "the generated-agent planning thread panicked".to_owned(),
            })?
        })
    }

    /// Plans one tree on the calling thread.
    fn plan_tree_inner(&self, index: usize) -> Result<TreePlan> {
        let slot = match &self.config.load {
            ResolvedLoad::Streams {
                concurrent_sessions,
                ..
            } => index % concurrent_sessions,
            ResolvedLoad::Arrivals { .. } => index,
        };
        let mut builder = TreeBuilder::new(
            self,
            index,
            agent_loadgen_v1(self.config.seed, &format!("tree:{index}")),
        )?;
        let restart_delay_ms = match &self.config.load {
            ResolvedLoad::Streams {
                restart_delay_ms, ..
            } => restart_delay_ms.sample(&mut builder.rng)?,
            ResolvedLoad::Arrivals { .. } => 0,
        };
        let root_final = builder.generate_session(SessionLaunch {
            parent_session_id: None,
            depth: 0,
            first_dependencies: Vec::new(),
            first_delay_ms: 0,
            initial_arrival_ms: Some(0),
            top_level_session_index: index,
            top_level_stream_slot: slot,
        })?;
        let Some(root_final) = root_final else {
            // The root session could not produce a single model request, so the
            // configured limits cannot plan a tree at all. A zero-node tree is
            // not a plan, so this stays a refusal rather than a truncation.
            return Err(Error::PlanBound {
                bound: "per-tree generation limits".to_owned(),
                limit: self.config.max_nodes as u64,
                reached: format!("tree {index} produced no root session"),
            });
        };
        builder.mark_session_finals()?;
        // `segment` charges this total at the allocation site, so it is already
        // known to be within the cap; this is the reported count, not a check.
        // It is still a checked product: both factors come from the profile and
        // from the `AIPERF_GENERATED_AGENT_*` overrides, so a wrapped count would
        // under-report the tree to the run-wide eager budget.
        let stored_prompt_tokens = (builder.label_owners.len() as u64)
            .checked_mul(self.config.block_size as u64)
            .ok_or_else(|| Error::Invariant {
                message: "stored prompt token count overflow".to_owned(),
            })?;
        Ok(TreePlan {
            tree: PlannedTree {
                index,
                top_level_arrival_ms: self
                    .arrivals
                    .as_ref()
                    .and_then(|arrivals| arrivals.arrival_ms.get(index).copied()),
                restart_delay_ms,
                root_final,
                total_input_tokens: builder.total_input_tokens,
                sessions: builder.sessions,
                nodes: builder.nodes,
                compaction_operations: builder.compaction_operations,
            },
            truncated: builder.truncation,
            stored_prompt_tokens,
        })
    }

    /// Plans every tree of a finite plan, enforcing the eager bounds.
    ///
    /// Eager planning needs a finite tree count and must bound
    /// what it holds: `Limits::eager_nodes` planned nodes and
    /// `Limits::eager_stored_tokens` stored unique prompt tokens across the
    /// plan, naming the limit and the tree reached.
    pub fn plan_all(&self) -> Result<Vec<TreePlan>> {
        Ok(self.plan_all_with_warmup(false)?.profiling)
    }

    /// Plans the profiling trees and, when requested, the warmup tree set.
    ///
    /// Both sets share one run-wide eager bound: `Limits::eager_nodes` planned
    /// nodes and `Limits::eager_stored_tokens` stored unique prompt tokens are
    /// counted over
    /// everything the run will hold — warmup trees and the arrival calibration
    /// included — so an over-budget profile fails before any content is
    /// synthesized or any request is sent.
    pub fn plan_all_with_warmup(&self, include_warmup: bool) -> Result<PlannedRun> {
        let count = self.finite_tree_count()?;
        // One pool serves the profiling set and the warmup set: both are
        // `count` trees wide, so a warmup run would otherwise pay the pool's
        // creation a second time for the same width.
        let pool = self.planning_pool(count);
        let mut budget = self.eager_budget();
        let mut profiling = Vec::with_capacity(count.min(PLANNED_TREES_RESERVE));
        self.plan_set(count, false, &mut budget, pool.as_ref(), |_, plan| {
            profiling.push(plan)
        })?;
        let mut warmup = Vec::new();
        if include_warmup {
            warmup.reserve(count.min(PLANNED_TREES_RESERVE));
            self.plan_set(count, true, &mut budget, pool.as_ref(), |_, plan| {
                warmup.push(plan)
            })?;
        }
        Ok(PlannedRun { profiling, warmup })
    }

    /// Plans the same sets as [`Self::plan_all_with_warmup`] under the same
    /// run-wide eager bound, keeping only which trees were cut short.
    ///
    /// Each tree is dropped as soon as it is charged, so a startup scan holds
    /// one planning batch at a time instead of the whole run. An over-budget
    /// plan is refused exactly as `plan_all_with_warmup` refuses it.
    pub fn scan_truncations_with_warmup(&self, include_warmup: bool) -> Result<PlannedTruncations> {
        let count = self.finite_tree_count()?;
        // As in `plan_all_with_warmup`: one pool for both sets.
        let pool = self.planning_pool(count);
        let mut budget = self.eager_budget();
        let mut truncations = PlannedTruncations::default();
        self.plan_set(count, false, &mut budget, pool.as_ref(), |index, plan| {
            if let Some(reason) = plan.truncated {
                truncations.profiling.push((index, reason));
            }
        })?;
        if include_warmup {
            self.plan_set(count, true, &mut budget, pool.as_ref(), |index, plan| {
                if let Some(reason) = plan.truncated {
                    truncations.warmup.push((index, reason));
                }
            })?;
        }
        Ok(truncations)
    }

    /// The finite tree count an eager plan needs.
    fn finite_tree_count(&self) -> Result<usize> {
        self.tree_count().ok_or_else(|| Error::UnboundedLoad {
            message: "set load.num_sessions or use an arrival schedule".to_owned(),
        })
    }

    /// A fresh run-wide eager budget, already charged with the arrival
    /// calibration and the shared prefix.
    fn eager_budget(&self) -> EagerBudget {
        EagerBudget {
            nodes: self.calibration.nodes,
            stored: self.calibration.stored
                + self.shared_prefix.len() as u64 * self.config.block_size as u64,
            input_blocks: self.calibration.input_blocks,
            segments: self.calibration.segments,
            block_size: self.config.block_size as u64,
        }
    }

    /// The shared planning pool for a set of `count` trees.
    ///
    /// `None` when the set is too narrow to plan in parallel, and also when the
    /// pool cannot be started. A refused pool is a *resource* failure — a
    /// container that will not give the process the threads, from a pid or
    /// thread limit — and the serial path can still plan the set, so the run
    /// degrades to serial rather than failing a plan it can complete. The
    /// sibling dataset pools make the same choice
    /// (the workloads crate's `dataset_public_formats` modules for
    /// Hugging Face and benchmarks both
    /// `.build().ok()`).
    ///
    /// The pool is sized to `planning_width(count)`, which is the widest a
    /// single batch can be, so no batch ever oversubscribes it.
    fn planning_pool(&self, count: usize) -> Option<rayon::ThreadPool> {
        let width = planning_width(count);
        if width <= 1 {
            return None;
        }
        match rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(|index| format!("generated-agent-plan-pool-{index}"))
            .build()
        {
            Ok(pool) => Some(pool),
            Err(error) => {
                debug!(
                    threads = width,
                    %error,
                    "could not start the generated-agent planning pool; planning serially"
                );
                None
            }
        }
    }

    /// Plans one set (`count` trees) under a shared eager budget, handing each
    /// charged tree to `sink` with its ordinal in the set.
    ///
    /// Trees are independent: each is a pure function of the profile seed and
    /// its own index (see the module documentation), so the set is planned
    /// across the available cores in index-order batches. The budget is still
    /// charged in index order after each batch completes, so which tree an
    /// over-budget plan names, the totals it reports, and the order `sink` sees
    /// are identical to the serial loop. A batch is at most one planning width
    /// wide, so an over-budget profile still stops after at most that many
    /// trees rather than planning the whole set.
    ///
    /// One pool serves every batch, and the caller builds it once for the whole
    /// run ([`Self::planning_pool`]) so the warmup set reuses the profiling
    /// set's pool. A fresh scoped thread set per batch costs a thread creation
    /// per worker per batch — measured at about 115 µs each on the synthetic
    /// 2000-tree fixture (2000 single-request trees over the 580-byte corpus),
    /// so that set paid about 230 ms of spawn time for 15 ms of planning work —
    /// while the pool pays that creation once. The shipped `claude-code.toml`
    /// profile (`num_sessions = 16`) spawns at about 2.0 ms for all 16 trees —
    /// about 125 µs per tree — and the saving there is within the null spread,
    /// so the change is neutral on it; the numbers above are the fixture's, not
    /// that profile's.
    fn plan_set(
        &self,
        count: usize,
        warmup: bool,
        budget: &mut EagerBudget,
        pool: Option<&rayon::ThreadPool>,
        mut sink: impl FnMut(usize, TreePlan),
    ) -> Result<()> {
        let batch = planning_width(count);
        let mut start = 0;
        while start < count {
            let end = (start + batch).min(count);
            for (offset, plan) in self
                .plan_batch(start, end, warmup, pool)?
                .into_iter()
                .enumerate()
            {
                let index = start + offset;
                budget.charge(index, &plan)?;
                sink(index, plan);
            }
            start = end;
        }
        Ok(())
    }

    /// Plans `start..end` in index order, across up to [`planning_width`]
    /// workers of `pool`.
    ///
    /// A worker claims the next unplanned index from a shared counter rather
    /// than taking a fixed slice, so a set whose trees vary in size (the turn
    /// count is sampled per tree) still balances. Results are re-sorted by index
    /// before they are returned, so the caller sees them in plan order whatever
    /// order the workers finished in.
    ///
    /// The workers are tasks in the caller's pool, not fresh scoped threads, so
    /// the pool's threads survive across batches. The borrows are the same ones
    /// the scoped threads took: `pool.scope` is a scoped API and accepts the
    /// non-`'static` `&self` and the shared counter, so the borrow model is
    /// unchanged. A panicking worker is caught and turned into the same typed
    /// invariant error the scoped join reported, rather than unwinding the
    /// whole scope.
    fn plan_batch(
        &self,
        start: usize,
        end: usize,
        warmup: bool,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<TreePlan>> {
        let len = end - start;
        let width = planning_width(len);
        let plan_one = |index: usize| {
            if warmup {
                self.plan_warmup_tree(index)
            } else {
                self.plan_tree_with_report(index)
            }
        };
        let Some(pool) = pool.filter(|_| width > 1) else {
            return (start..end).map(plan_one).collect();
        };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let collected: std::sync::Mutex<Vec<(usize, Result<TreePlan>)>> =
            std::sync::Mutex::new(Vec::with_capacity(len));
        pool.scope(|scope| {
            for _ in 0..width {
                scope.spawn(|_| {
                    // `AssertUnwindSafe` is sound here because the closure only
                    // reads through `&self` — the planner is immutable once
                    // built, and `plan_one` returns owned `TreePlan`s — and
                    // because a worker's partial results are discarded on a
                    // panic: `local` is a local `Vec` that is dropped unwound,
                    // and the error arm below pushes a fixed invariant error
                    // instead. Nothing observable is left in a torn state. An
                    // edit that gives the planner interior mutability, or that
                    // keeps a worker's partial output across a panic, would
                    // invalidate this and must not reuse the assertion.
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut local = Vec::new();
                        loop {
                            let offset = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if offset >= len {
                                break;
                            }
                            local.push((offset, plan_one(start + offset)));
                        }
                        local
                    }));
                    let mut collected = collected
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    match outcome {
                        Ok(local) => collected.extend(local),
                        Err(_) => {
                            // A panicking tree must fail the plan exactly as the
                            // serial loop's unwind does; the caught panic turns
                            // it into the same typed invariant error the
                            // single-tree planning thread reports.
                            //
                            // Untested: a planner panic needs a genuine bug in
                            // the planner itself, and this arm was equally
                            // untested under the scoped-thread join it replaced.
                            // It is a translation of an already-existing path,
                            // not new behavior, so it is left without a test
                            // rather than given one that only asserts the
                            // message string.
                            collected.push((
                                usize::MAX,
                                Err(Error::Invariant {
                                    message: "the generated-agent planning thread panicked"
                                        .to_owned(),
                                }),
                            ));
                        }
                    }
                });
            }
        });
        let mut collected = collected
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        collected.sort_by_key(|(offset, _)| *offset);
        collected.into_iter().map(|(_, plan)| plan).collect()
    }

    /// Plans warmup tree `index` at tree index `WARMUP_TREE_BASE + index`.
    ///
    /// The tree's own recorded stream slot is
    /// `(WARMUP_TREE_BASE + index) mod concurrent_sessions` and is metadata
    /// only; the adapter assigns the tree to slot `index mod concurrent_sessions`
    /// for admission. An arrival schedule is indexed by the profiling tree
    /// index, so warmup tree `index` takes `arrival_ms[index]` and replays the
    /// schedule from its start.
    pub fn plan_warmup_tree(&self, index: usize) -> Result<TreePlan> {
        let tree_index = WARMUP_TREE_BASE
            .checked_add(index)
            .ok_or_else(|| Error::Invariant {
                message: format!("warmup tree index {index} overflows the tree index space"),
            })?;
        let mut plan = self.plan_tree_with_report(tree_index)?;
        plan.tree.top_level_arrival_ms = self
            .arrivals
            .as_ref()
            .and_then(|arrivals| arrivals.arrival_ms.get(index).copied());
        Ok(plan)
    }

    /// Samples the open-loop arrival schedule, converting request rates.
    ///
    /// The `requests_per_second` conversion plans [`RATE_CALIBRATION_TREES`]
    /// trees to measure requests per tree, so it charges them against `budget`
    /// and the caller seeds that into the run-wide bound.
    fn sample_arrivals(&self, budget: &mut EagerBudget) -> Result<Option<ArrivalPlan>> {
        let limits = limits()?;
        let ResolvedLoad::Arrivals {
            bucket_minutes,
            rate_unit,
            rates,
            interpolation,
        } = &self.config.load
        else {
            return Ok(None);
        };
        let (sessions_per_minute, calibration_requests_per_tree) = match rate_unit {
            RateUnit::SessionsPerMinute => (rates.clone(), None),
            RateUnit::RequestsPerSecond => {
                let mut requests = 0;
                for index in 0..RATE_CALIBRATION_TREES {
                    let plan = self.plan_tree_with_report(index)?;
                    budget.charge(index, &plan)?;
                    requests += plan.tree.nodes.len();
                }
                let per_tree = requests as f64 / RATE_CALIBRATION_TREES as f64;
                let rates = rates.iter().map(|rate| rate * 60.0 / per_tree).collect();
                (rates, Some(per_tree))
            }
        };
        let bucket_ms = bucket_minutes * 60_000.0;
        let duration_ms = bucket_ms * sessions_per_minute.len() as f64;
        let rate_at = |t: f64| -> f64 {
            let last = sessions_per_minute.len() - 1;
            match interpolation {
                Interpolation::Step => sessions_per_minute[((t / bucket_ms) as usize).min(last)],
                Interpolation::Linear => {
                    let position = (t / bucket_ms - 0.5).clamp(0.0, last as f64);
                    let lower = position.floor() as usize;
                    let upper = (lower + 1).min(last);
                    let fraction = position - lower as f64;
                    sessions_per_minute[lower] * (1.0 - fraction)
                        + sessions_per_minute[upper] * fraction
                }
            }
        };
        // Thinning: propose at the peak rate, accept in proportion to the rate.
        let peak_per_ms = sessions_per_minute.iter().copied().fold(0.0, f64::max) / 60_000.0;
        // Bound the loop's work before entering it. The proposals are
        // `peak × duration` whatever the accepted count, and both factors come
        // straight from the profile; a hostile pair otherwise runs for hours.
        // The comparison is negated so a non-finite product (an overflowing
        // duration, or a NaN either factor) is refused rather than compared
        // false. Clippy reads the negation as a mistake; it is the point.
        let proposals = peak_per_ms * duration_ms;
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let over_proposals = !(proposals <= limits.arrival_proposals as f64);
        if over_proposals {
            return Err(Error::Limit {
                limit: "load.arrivals".to_owned(),
                cap: limits.arrival_proposals,
                declared: proposals as u64,
            });
        }
        let gaps = Exp::new(peak_per_ms).map_err(|error| Error::Field {
            field: "load.arrivals".to_owned(),
            message: format!("invalid peak arrival rate: {error}"),
        })?;
        let mut rng = agent_loadgen_v1(self.config.seed, "arrivals");
        let mut arrival_ms = Vec::new();
        let mut t = 0.0;
        loop {
            t += gaps.sample(&mut rng);
            if t >= duration_ms {
                break;
            }
            if rng.random::<f64>() * peak_per_ms * 60_000.0 < rate_at(t) {
                // Bound the accepted count too, and here rather than at the
                // plan: `arrival_ms` is allocated before the eager budget is
                // charged, and a schedule flat enough to accept at its peak
                // would otherwise hold one entry per proposal. A plan set holds
                // one tree per session and a tree holds at least one node, so
                // `Limits::eager_nodes` sessions is the most the budget could
                // accept — this refuses nothing the plan would have planned.
                if arrival_ms.len() as u64 >= limits.eager_nodes {
                    return Err(Error::Limit {
                        limit: "load.arrivals".to_owned(),
                        cap: limits.eager_nodes,
                        declared: arrival_ms.len() as u64 + 1,
                    });
                }
                arrival_ms.push(t as u64);
            }
        }
        if arrival_ms.is_empty() {
            return Err(Error::Field {
                field: "load.arrivals".to_owned(),
                message: "the arrival schedule produced no sessions; raise the rates or the \
                          duration"
                    .to_owned(),
            });
        }
        Ok(Some(ArrivalPlan {
            arrival_ms,
            sessions_per_minute,
            calibration_requests_per_tree,
        }))
    }
}

/// The unit a partitioned `generated_agent` run deals out to worker groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerGroupOwnershipKey {
    /// A closed-loop stream slot: `min(trees, load.concurrent_sessions)` of
    /// them, or `load.concurrent_sessions` for a duration-bounded stream.
    StreamSlot,
    /// An open-loop arrival, by planned tree index: one per planned tree.
    PlannedArrival,
}

impl WorkerGroupOwnershipKey {
    fn noun(self, count: usize) -> &'static str {
        match (self, count) {
            (Self::StreamSlot, 1) => "stream slot",
            (Self::StreamSlot, _) => "stream slots",
            (Self::PlannedArrival, 1) => "planned arrival",
            (Self::PlannedArrival, _) => "planned arrivals",
        }
    }
}

/// A worker group a partitioned run would leave with no tree to run.
///
/// Its `Display` is the operator-facing refusal; callers prefix the source
/// name. See [`TreePlanner::first_unowned_worker_group`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnownedWorkerGroup {
    /// The run's worker-group count.
    pub groups: usize,
    /// How many ownership keys the plan deals out — the most worker groups
    /// that each own work. Key `k` goes to group `k mod groups`, so this is
    /// also the lowest unowned group's 0-based index.
    pub keys: usize,
    /// What the keys are.
    pub key: WorkerGroupOwnershipKey,
}

impl std::fmt::Display for UnownedWorkerGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { groups, keys, key } = self;
        let worker_groups = if *keys == 1 {
            "worker group"
        } else {
            "worker groups"
        };
        write!(
            f,
            "worker group index {keys} (0-based, of {groups}) owns no trees: this profile has {keys} {}; \
             use at most {keys} {worker_groups}",
            key.noun(*keys)
        )
    }
}

/// Whether worker group `group` of `groups` owns tree `index` under `load`.
///
/// See [`TreePlanner::worker_group_owns`]. The rule is pure so every worker
/// group derives the same disjoint, covering split from the same profile.
#[must_use]
pub fn worker_group_owns(load: &ResolvedLoad, index: usize, group: usize, groups: usize) -> bool {
    if groups <= 1 {
        return true;
    }
    let key = match load {
        ResolvedLoad::Streams {
            concurrent_sessions,
            ..
        } => index % (*concurrent_sessions).max(1),
        ResolvedLoad::Arrivals { .. } => index,
    };
    key % groups == group
}

/// Appends one segment to a session's context.
///
/// Segments are never merged, because merging the tree-scoped repository
/// segment with the session-unique environment segment would store the
/// repository again for every session.
fn append_segment(state: &mut SessionState, role: &str, blocks: Vec<u64>) {
    state.blocks.extend_from_slice(&blocks);
    state.segments.push(PlannedSegment {
        role: role.to_owned(),
        blocks,
    });
}

/// The trailing `retain_blocks` blocks, split back into segments.
///
/// Compaction retains an exact block count, which may cut a segment in half, so
/// the retained tail is rebuilt from the segment list rather than rounded to a
/// segment boundary. The concatenated blocks are unchanged either way, which is
/// what keeps `request.input_sequence_hashes` byte-identical to the oracle's.
fn retained_segments(segments: &[PlannedSegment], retain_blocks: usize) -> Vec<PlannedSegment> {
    let total: usize = segments.iter().map(|segment| segment.blocks.len()).sum();
    let start = total.saturating_sub(retain_blocks);
    let mut offset = 0;
    let mut retained = Vec::new();
    for segment in segments {
        let end = offset + segment.blocks.len();
        if end > start {
            let from = start.saturating_sub(offset);
            retained.push(PlannedSegment {
                role: segment.role.clone(),
                blocks: segment.blocks[from..].to_vec(),
            });
        }
        offset = end;
    }
    retained
}

/// Samples one top-level session tree.
struct TreeBuilder<'a> {
    config: &'a ResolvedGeneratorConfig,
    shared_prefix: &'a [u64],
    shared_label_owners: &'a BTreeMap<u64, String>,
    index: usize,
    rng: StdRng,
    sessions: Vec<GeneratedSession>,
    nodes: Vec<GeneratedNode>,
    compaction_operations: Vec<GeneratedCompactionOperation>,
    labels: BTreeMap<String, u64>,
    label_owners: BTreeMap<u64, String>,
    total_input_tokens: u64,
    truncation: Option<TreeTruncation>,
    /// The run-wide segment cap, read once at construction.
    ///
    /// One tree's segment cost is a lower bound on the run's, so a tree that
    /// alone exceeds the run-wide cap cannot belong to a run the cap admits.
    /// Charging it here refuses such a tree while it is still being built,
    /// instead of after it has already cloned the segment lists that put it
    /// over — which is what the run-wide charge, made once the whole tree
    /// exists, can only do too late.
    segment_limit: u64,
    /// The segments this tree has cloned so far, summed over its nodes.
    segment_cost: u64,
}

impl<'a> TreeBuilder<'a> {
    fn new(planner: &'a TreePlanner, index: usize, rng: StdRng) -> Result<Self> {
        Ok(Self {
            config: &planner.config,
            shared_prefix: &planner.shared_prefix,
            shared_label_owners: &planner.shared_label_owners,
            index,
            rng,
            sessions: Vec::new(),
            nodes: Vec::new(),
            compaction_operations: Vec::new(),
            labels: BTreeMap::new(),
            label_owners: BTreeMap::new(),
            total_input_tokens: 0,
            truncation: None,
            segment_limit: limits()?.eager_segments,
            segment_cost: 0,
        })
    }
}

/// One session's evolving context.
struct SessionState {
    session_id: String,
    parent_session_id: Option<String>,
    blocks: Vec<u64>,
    segments: Vec<PlannedSegment>,
    stable_blocks: usize,
    stable_segments: usize,
    window_epoch: usize,
}

/// What starts one session.
struct SessionLaunch {
    parent_session_id: Option<String>,
    depth: usize,
    first_dependencies: Vec<usize>,
    first_delay_ms: u64,
    initial_arrival_ms: Option<u64>,
    top_level_session_index: usize,
    top_level_stream_slot: usize,
}

/// One request to append, before it becomes a node.
struct NodeSpec<'a> {
    dependencies: Vec<usize>,
    delay_after_dependencies_ms: u64,
    initial_arrival_ms: Option<u64>,
    action: &'a str,
    input_trigger: &'a str,
    logical_output_tokens: u64,
    output_budget_tokens: u64,
    compaction: Option<Value>,
    compaction_attempt: Option<GeneratedCompactionAttempt>,
}

/// The action a non-final turn takes.
#[derive(Debug, Clone, Copy)]
enum NextAction {
    Text,
    Tool,
    ParallelTools,
    Subagent,
    Swarm,
    Complete,
}

impl NextAction {
    fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Tool => "tool",
            Self::ParallelTools => "parallel_tools",
            Self::Subagent => "subagent",
            Self::Swarm => "swarm",
            Self::Complete => "complete",
        }
    }
}

impl TreeBuilder<'_> {
    /// Generates one session and returns its final node ordinal.
    ///
    /// `Ok(None)` means the session could not be started or produced no model
    /// request at all, so it is not part of the tree.
    fn generate_session(&mut self, launch: SessionLaunch) -> Result<Option<usize>> {
        let SessionLaunch {
            parent_session_id,
            depth,
            first_dependencies,
            first_delay_ms,
            initial_arrival_ms,
            top_level_session_index,
            top_level_stream_slot,
        } = launch;
        if self.sessions.len() >= self.config.max_sessions
            || self.nodes.len().saturating_add(1) > self.config.max_nodes
        {
            return Ok(None);
        }
        let session_id = format!(
            "generated-{:016x}-t{}-s{}",
            self.config.seed,
            self.index,
            self.sessions.len()
        );
        self.sessions.push(GeneratedSession {
            session_id: session_id.clone(),
            parent_session_id: parent_session_id.clone(),
            depth,
            top_level_session_index,
            top_level_stream_slot,
        });
        let repository_tokens = self.config.repository_tokens.sample(&mut self.rng)?;
        let session_tokens = self.config.session_tokens.sample(&mut self.rng)?;
        let mut state = SessionState {
            session_id,
            parent_session_id,
            blocks: Vec::new(),
            segments: Vec::new(),
            stable_blocks: 0,
            stable_segments: 0,
            window_epoch: 0,
        };
        // The system prompt and the tool catalog form the one `system` message.
        append_segment(&mut state, "system", self.shared_prefix.to_vec());
        let repository = self.segment(
            &format!("top-level:{top_level_session_index}:repository"),
            repository_tokens,
        )?;
        append_segment(&mut state, "user", repository);
        let environment = self.segment(
            &format!("session:{}:environment", state.session_id),
            session_tokens,
        )?;
        append_segment(&mut state, "user", environment);
        state.stable_blocks = state.blocks.len();
        state.stable_segments = state.segments.len();
        let user_tokens = self.config.user_tokens.sample(&mut self.rng)?;
        let first_user =
            self.segment(&format!("session:{}:user:0", state.session_id), user_tokens)?;
        append_segment(&mut state, "user", first_user);

        let turns = if depth == 0 {
            self.config.turns.sample(&mut self.rng)?
        } else {
            self.config.subagent_turns.sample(&mut self.rng)?
        };
        let turns = usize::try_from(turns).map_err(|_| Error::Invariant {
            message: "turn count does not fit usize".to_owned(),
        })?;
        let minimum_turns = turns.min(2);
        let mut dependencies = first_dependencies;
        let mut delay_ms = first_delay_ms;
        let mut next_trigger = "user_message";
        let mut final_node = None;

        for turn in 0..turns {
            if self.nodes.len() >= self.config.max_nodes {
                self.truncation.get_or_insert(TreeTruncation::NodeLimit);
                break;
            }
            if self.compaction_due(&state) {
                let original_blocks = state.blocks.len();
                let original_segments = state.segments.len();
                let summary_prompt_tokens =
                    self.config.summary_input_tokens.sample(&mut self.rng)?;
                let summary_prompt = self.segment(
                    &format!("session:{}:compaction-prompt:{turn}", state.session_id),
                    summary_prompt_tokens,
                )?;
                append_segment(&mut state, "user", summary_prompt);
                let summary_tokens = self.config.summary_output_tokens.sample(&mut self.rng)?;
                let operation = self.push_compaction_operation(
                    &state,
                    turn,
                    dependencies,
                    delay_ms,
                    initial_arrival_ms.filter(|_| final_node.is_none()),
                    summary_tokens,
                )?;
                if self.truncation.is_some() {
                    // The tree has no room left for compaction: cut it short.
                    state.blocks.truncate(original_blocks);
                    state.segments.truncate(original_segments);
                    if let Some(last) = operation.last().copied() {
                        final_node = Some(last);
                    }
                    break;
                }
                final_node = operation.last().copied();
                dependencies = operation
                    .last()
                    .copied()
                    .map(|node| vec![node])
                    .unwrap_or_default();
                delay_ms = 0;
                state.blocks.truncate(original_blocks);
                state.segments.truncate(original_segments);
                self.compact_state(&mut state, turn, summary_tokens)?;
                next_trigger = "other";
            }

            let output_tokens = self.config.output_tokens.sample(&mut self.rng)?;
            let action = if turn + 1 == turns {
                NextAction::Complete
            } else {
                self.sample_action(depth, turn + 1 >= minimum_turns)
            };
            let node = self.push_request(
                &state,
                NodeSpec {
                    dependencies,
                    delay_after_dependencies_ms: delay_ms,
                    initial_arrival_ms: initial_arrival_ms.filter(|_| final_node.is_none()),
                    action: action.name(),
                    input_trigger: next_trigger,
                    logical_output_tokens: output_tokens,
                    output_budget_tokens: output_tokens,
                    compaction: None,
                    compaction_attempt: None,
                },
            )?;
            let Some(node) = node else {
                break;
            };
            final_node = Some(node);
            let assistant = self.segment(
                &format!("session:{}:assistant:{turn}", state.session_id),
                output_tokens,
            )?;
            append_segment(&mut state, "assistant", assistant);

            match action {
                NextAction::Complete => break,
                NextAction::Text => {
                    let user_tokens = self.config.user_tokens.sample(&mut self.rng)?;
                    let user = self.segment(
                        &format!("session:{}:user:{}", state.session_id, turn + 1),
                        user_tokens,
                    )?;
                    append_segment(&mut state, "user", user);
                    dependencies = vec![node];
                    delay_ms = self.config.think_time_ms.sample(&mut self.rng)?;
                    next_trigger = "user_message";
                }
                NextAction::Tool | NextAction::ParallelTools => {
                    let count = if matches!(action, NextAction::ParallelTools) {
                        usize::try_from(self.config.parallel_count.sample(&mut self.rng)?)
                            .map_err(|_| Error::Invariant {
                                message: "parallel tool count does not fit usize".to_owned(),
                            })?
                            .max(2)
                    } else {
                        1
                    };
                    let mut max_latency = 0;
                    let mut tool_events =
                        Vec::with_capacity(count.min(PARALLEL_TOOL_EVENTS_RESERVE));
                    for tool_index in 0..count {
                        let class = self.sample_tool()?.clone();
                        let mut latency = class.latency_ms.sample(&mut self.rng)?;
                        let mut result_tokens = class.result_tokens.sample(&mut self.rng)?;
                        let failed = self.rng.random::<f64>() < class.error_probability;
                        let retried =
                            failed && self.rng.random::<f64>() < self.config.retry_probability;
                        if retried {
                            latency =
                                latency.saturating_add(class.latency_ms.sample(&mut self.rng)?);
                            result_tokens = result_tokens
                                .saturating_add(class.result_tokens.sample(&mut self.rng)?);
                        }
                        max_latency = max_latency.max(latency);
                        let result = self.segment(
                            &format!(
                                "session:{}:tool:{turn}:{tool_index}:{}:{failed}",
                                state.session_id, class.name
                            ),
                            result_tokens,
                        )?;
                        append_segment(&mut state, "user", result);
                        tool_events.push(GeneratedToolEvent {
                            class: class.name,
                            latency_ms: latency,
                            result_tokens,
                            failed,
                            retried,
                        });
                    }
                    self.nodes[node].tool_events = tool_events;
                    dependencies = vec![node];
                    delay_ms = max_latency;
                    next_trigger = "tool_result";
                }
                NextAction::Subagent | NextAction::Swarm => {
                    let requested = if matches!(action, NextAction::Swarm) {
                        usize::try_from(self.config.fanout.sample(&mut self.rng)?)
                            .map_err(|_| Error::Invariant {
                                message: "subagent fanout does not fit usize".to_owned(),
                            })?
                            .max(2)
                    } else {
                        1
                    };
                    let available = self.config.max_sessions.saturating_sub(self.sessions.len());
                    let child_count = requested.min(available);
                    let blocking = self.rng.random::<f64>() < self.config.blocking_probability;
                    let mut child_finals = Vec::new();
                    let mut spawned_session_ids = Vec::new();
                    for _ in 0..child_count {
                        let spawn_delay = self.config.spawn_delay_ms.sample(&mut self.rng)?;
                        let child_session_index = self.sessions.len();
                        if let Some(child_final) = self.generate_session(SessionLaunch {
                            parent_session_id: Some(state.session_id.clone()),
                            depth: depth + 1,
                            first_dependencies: vec![node],
                            first_delay_ms: spawn_delay,
                            initial_arrival_ms: None,
                            top_level_session_index,
                            top_level_stream_slot,
                        })? {
                            child_finals.push(child_final);
                            spawned_session_ids
                                .push(self.sessions[child_session_index].session_id.clone());
                        }
                    }
                    self.nodes[node].spawned_session_ids = spawned_session_ids;
                    let join_tokens = self.config.tool_result_tokens.sample(&mut self.rng)?;
                    let join = self.segment(
                        &format!("session:{}:join:{turn}", state.session_id),
                        join_tokens,
                    )?;
                    append_segment(&mut state, "user", join);
                    dependencies = if blocking && !child_finals.is_empty() {
                        child_finals
                    } else {
                        vec![node]
                    };
                    delay_ms = self.config.spawn_delay_ms.sample(&mut self.rng)?;
                    next_trigger = "tool_result";
                }
            }
        }
        if final_node.is_none() {
            // The session produced no model request. Its record was already
            // appended, so drop it: a session with no request is not part of
            // the tree.
            self.sessions.pop();
            return Ok(None);
        }
        Ok(final_node)
    }

    /// Samples a non-final turn's action from the cumulative probabilities.
    fn sample_action(&mut self, depth: usize, allow_completion: bool) -> NextAction {
        let value = self.rng.random::<f64>();
        let mut boundary = self.config.tool_probability;
        if value < boundary {
            return NextAction::Tool;
        }
        boundary += self.config.parallel_tool_probability;
        if value < boundary {
            return NextAction::ParallelTools;
        }
        if depth < self.config.max_depth {
            boundary += self.config.subagent_probability;
            if value < boundary {
                return NextAction::Subagent;
            }
            boundary += self.config.swarm_probability;
            if value < boundary {
                return NextAction::Swarm;
            }
        }
        boundary += if allow_completion {
            self.config.completion_probability
        } else {
            0.0
        };
        if allow_completion && value < boundary {
            NextAction::Complete
        } else {
            NextAction::Text
        }
    }

    /// Samples one tool class by relative weight.
    fn sample_tool(&mut self) -> Result<&ToolClass> {
        let total = self
            .config
            .tool_classes
            .iter()
            .map(|class| class.weight)
            .sum::<f64>();
        let mut value = self.rng.random::<f64>() * total;
        for class in &self.config.tool_classes {
            if value < class.weight {
                return Ok(class);
            }
            value -= class.weight;
        }
        self.config
            .tool_classes
            .last()
            .ok_or_else(|| Error::Invariant {
                message: "tool class list is empty".to_owned(),
            })
    }

    /// Whether the session's context has reached the compaction threshold.
    fn compaction_due(&self, state: &SessionState) -> bool {
        self.config.compaction_enabled
            && state.blocks.len() * self.config.block_size
                >= (self.config.context_window_tokens as f64
                    * self.config.compaction_trigger_fraction) as usize
    }

    /// Emits one compaction operation's serial attempt chain.
    fn push_compaction_operation(
        &mut self,
        state: &SessionState,
        turn: usize,
        mut dependencies: Vec<usize>,
        delay_after_dependencies_ms: u64,
        initial_arrival_ms: Option<u64>,
        summary_tokens: u64,
    ) -> Result<Vec<usize>> {
        let phase = "pre_turn";
        let operation_id = format!(
            "compaction-{}-{}-{turn}",
            state.session_id, state.window_epoch
        );
        let available_attempts = self.config.max_nodes.saturating_sub(self.nodes.len());
        let max_attempts = self.config.compaction_max_attempts.min(available_attempts);
        if max_attempts == 0 {
            // The oracle errors here. AIPerf cuts the tree short, which is what
            // the oracle's own documentation describes (see the module docs).
            self.truncation
                .get_or_insert(TreeTruncation::CompactionNodeLimit);
            return Ok(Vec::new());
        }

        let mut effects = Vec::new();
        if max_attempts >= 2 && self.rng.random::<f64>() < self.config.compaction_abort_probability
        {
            effects.push(CompactionExpectedEffect::NoMutationAborted);
        }
        effects.push(CompactionExpectedEffect::ApplyOnce);
        if effects.len() < max_attempts
            && self.rng.random::<f64>() < self.config.compaction_retry_probability
        {
            effects.push(CompactionExpectedEffect::DuplicateNoop);
        }

        // The oracle always emits exactly one `apply_once` attempt. A chain cut
        // short by a per-tree limit may not reach it, so the count is measured
        // rather than assumed; for every chain the oracle can produce it is 1.
        let expected_apply_count = effects
            .iter()
            .filter(|effect| **effect == CompactionExpectedEffect::ApplyOnce)
            .count();
        let mut nodes = Vec::with_capacity(effects.len());
        let mut applied_attempt = 0;
        for (index, expected_effect) in effects.into_iter().enumerate() {
            let attempt = index + 1;
            let abort_after_ms = if expected_effect == CompactionExpectedEffect::NoMutationAborted {
                Some(
                    self.config
                        .compaction_abort_after_ms
                        .sample(&mut self.rng)?,
                )
            } else {
                None
            };
            if expected_effect == CompactionExpectedEffect::ApplyOnce {
                applied_attempt = attempt;
            }
            let attempt_metadata = GeneratedCompactionAttempt {
                operation_id: operation_id.clone(),
                phase: phase.to_string(),
                attempt,
                expected_effect,
                abort_after_ms,
            };
            let compaction = compaction_metadata(
                operation_id.clone(),
                phase,
                attempt,
                expected_effect,
                state.window_epoch,
                state.blocks.len() * self.config.block_size,
            )?;
            let node = self.push_request(
                state,
                NodeSpec {
                    dependencies,
                    delay_after_dependencies_ms: if index == 0 {
                        delay_after_dependencies_ms
                    } else {
                        0
                    },
                    initial_arrival_ms: if index == 0 { initial_arrival_ms } else { None },
                    action: "compaction_attempt",
                    input_trigger: "other",
                    logical_output_tokens: if expected_effect == CompactionExpectedEffect::ApplyOnce
                    {
                        summary_tokens
                    } else {
                        0
                    },
                    output_budget_tokens: summary_tokens,
                    compaction: Some(compaction),
                    compaction_attempt: Some(attempt_metadata),
                },
            )?;
            let Some(node) = node else {
                break;
            };
            dependencies = vec![node];
            nodes.push(node);
        }
        if !nodes.is_empty() {
            self.compaction_operations
                .push(GeneratedCompactionOperation {
                    operation_id,
                    session_id: state.session_id.clone(),
                    phase: phase.to_string(),
                    attempts: nodes.clone(),
                    applied_attempt,
                    expected_apply_count,
                });
        }
        Ok(nodes)
    }

    /// Rewrites the context to stable prefix + summary + retained recent tail.
    fn compact_state(
        &mut self,
        state: &mut SessionState,
        turn: usize,
        summary_tokens: u64,
    ) -> Result<()> {
        let retain_blocks = self
            .config
            .retained_recent_tokens
            .div_ceil(self.config.block_size)
            .min(state.blocks.len().saturating_sub(state.stable_blocks));
        let recent = retained_segments(&state.segments, retain_blocks);
        state.blocks.truncate(state.stable_blocks);
        state.segments.truncate(state.stable_segments);
        let summary = self.segment(
            &format!("session:{}:summary:{turn}", state.session_id),
            summary_tokens,
        )?;
        append_segment(state, "user", summary);
        for segment in recent {
            state.blocks.extend_from_slice(&segment.blocks);
            state.segments.push(segment);
        }
        state.window_epoch += 1;
        Ok(())
    }

    /// Appends one planned request, or reports a per-tree-limit truncation.
    fn push_request(&mut self, state: &SessionState, spec: NodeSpec<'_>) -> Result<Option<usize>> {
        if self.nodes.len() >= self.config.max_nodes {
            self.truncation.get_or_insert(TreeTruncation::NodeLimit);
            return Ok(None);
        }
        if spec.dependencies.is_empty() != spec.initial_arrival_ms.is_some() {
            return Err(Error::Invariant {
                message: "each generated request must have dependencies or one initial arrival"
                    .to_owned(),
            });
        }
        if spec
            .dependencies
            .iter()
            .any(|dependency| *dependency >= self.nodes.len())
        {
            return Err(Error::Invariant {
                message: "generated request has a forward or missing dependency".to_owned(),
            });
        }
        let input_tokens = state
            .blocks
            .len()
            .checked_mul(self.config.block_size)
            .ok_or_else(|| Error::Invariant {
                message: "generated input length overflow".to_owned(),
            })?;
        let total_input_tokens = self
            .total_input_tokens
            .checked_add(input_tokens as u64)
            .ok_or_else(|| Error::Invariant {
                message: "generated total input length overflow".to_owned(),
            })?;
        if total_input_tokens > self.config.max_total_input_tokens {
            // The oracle errors here; AIPerf cuts the tree short (see the
            // module docs).
            self.truncation
                .get_or_insert(TreeTruncation::TotalInputTokens);
            return Ok(None);
        }
        self.total_input_tokens = total_input_tokens;
        // The clone is taken only once the request is known to be planned: a
        // truncated request would otherwise copy the session's whole cumulative
        // prompt for a node that is never pushed.
        let input_sequence_hashes = state.blocks.clone();
        let output_tokens =
            u32::try_from(spec.logical_output_tokens).map_err(|_| Error::Invariant {
                message: "generated output token count does not fit u32".to_owned(),
            })?;
        let output_budget_tokens =
            u32::try_from(spec.output_budget_tokens).map_err(|_| Error::Invariant {
                message: "generated output budget does not fit u32".to_owned(),
            })?;
        if output_tokens == 0 && spec.compaction_attempt.is_none() {
            return Err(Error::Invariant {
                message: "generated request output must be greater than zero".to_owned(),
            });
        }
        let ordinal = self.nodes.len();
        let node_id = format!("t{}-n{ordinal}", self.index);
        let request = TraceRequest {
            ordinal,
            source_request_id: format!(
                "generated-{:016x}-t{}-n{ordinal}",
                self.config.seed, self.index
            ),
            input_tokens,
            output_tokens,
            trace_block_size: self.config.block_size,
            input_sequence_hashes,
            agent_context: Some(AgentContext {
                session_id: state.session_id.clone(),
                parent_session_id: state.parent_session_id.clone(),
                compaction: spec.compaction,
                input_trigger: Some(spec.input_trigger.to_string()),
            }),
        };
        // Charge this node's segment clone before taking it. The run-wide
        // charge happens once the whole tree exists, so on its own it refuses
        // only after the tree has already allocated everything that put it
        // over; a tree whose own cost passes the run-wide cap is refused here,
        // while it is still being built, and the aggregate charge still catches
        // a run that crosses the cap across several trees.
        self.segment_cost = self
            .segment_cost
            .saturating_add(state.segments.len() as u64);
        if self.segment_cost > self.segment_limit {
            return Err(Error::PlanBound {
                bound: "cumulative planned segments".to_owned(),
                limit: self.segment_limit,
                reached: format!("tree {} node {ordinal}", self.index),
            });
        }
        self.nodes.push(GeneratedNode {
            node_id,
            action: spec.action.to_string(),
            dependencies: spec.dependencies,
            delay_after_dependencies_ms: spec.delay_after_dependencies_ms,
            initial_arrival_ms: spec.initial_arrival_ms,
            window_epoch: state.window_epoch,
            tool_events: Vec::new(),
            spawned_session_ids: Vec::new(),
            output_budget_tokens,
            compaction_attempt: spec.compaction_attempt,
            session_final: false,
            request,
            segments: state.segments.clone(),
        });
        Ok(Some(ordinal))
    }

    /// Mark the last request of every protocol session.
    ///
    /// A session's nodes are appended in causal order, so its highest ordinal
    /// is its final model request even when generation limits cut a session
    /// short of a `complete` action.
    fn mark_session_finals(&mut self) -> Result<()> {
        let mut finals = BTreeMap::new();
        for (ordinal, node) in self.nodes.iter().enumerate() {
            let session_id = &node
                .request
                .agent_context
                .as_ref()
                .ok_or_else(|| Error::Invariant {
                    message: format!("generated node {ordinal} is missing agent context"),
                })?
                .session_id;
            finals.insert(session_id.clone(), ordinal);
        }
        for ordinal in finals.into_values() {
            self.nodes[ordinal].session_final = true;
        }
        Ok(())
    }

    /// Appends one segment's blocks, rounded up to whole blocks.
    fn segment(&mut self, scope: &str, tokens: u64) -> Result<Vec<u64>> {
        let limits = limits()?;
        // Refuse before allocating. A segment is stored prompt tokens, so one
        // above the tree's stored-token cap is a value the plan refuses anyway —
        // and this is where the labels are allocated, two map entries and a
        // label string per block, before any tree-level budget check can run.
        // The authored distributions are capped at resolve time, but
        // `summary_output_tokens` and `output_tokens` are capped at `u32::MAX`
        // there to keep the oracle's own refusal for those fields, and they size
        // segments, so the allocation site is where the bound has to hold.
        if tokens > limits.stored_tree_tokens {
            return Err(Error::Limit {
                limit: format!("{scope} tokens"),
                cap: limits.stored_tree_tokens,
                declared: tokens,
            });
        }
        let tokens = usize::try_from(tokens).map_err(|_| Error::Invariant {
            message: "segment token count does not fit usize".to_owned(),
        })?;
        let blocks = tokens.div_ceil(self.config.block_size);
        // One segment is bounded above, but a tree holds many of them — a
        // parallel tool call carries one result segment per call — so the tree's
        // total is charged in `label`, where the blocks are actually taken. The
        // per-segment bound above is what keeps the `blocks`-long vector this
        // collects from being allocated for a segment the tree could never hold.
        (0..blocks)
            .map(|block| self.label(&format!("{scope}:block:{block}")))
            .collect()
    }

    /// The stable block label for one segment block, with collision retry.
    fn label(&mut self, owner: &str) -> Result<u64> {
        if let Some(label) = self.labels.get(owner) {
            return Ok(*label);
        }
        let mut nonce = 0_u64;
        loop {
            let mut digest = Sha256::new();
            digest.update(b"agent-loadgen/generated-segment/v1");
            digest.update(self.config.seed.to_le_bytes());
            digest.update(owner.as_bytes());
            digest.update(nonce.to_le_bytes());
            let digest = digest.finalize();
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(&digest[..8]);
            let label = u64::from_le_bytes(bytes);
            match self
                .label_owners
                .get(&label)
                .or_else(|| self.shared_label_owners.get(&label))
            {
                None => {
                    self.labels.insert(owner.to_string(), label);
                    self.label_owners.insert(label, owner.to_string());
                    self.charge_stored_block()?;
                    return Ok(label);
                }
                Some(existing) if existing == owner => return Ok(label),
                Some(_) => nonce = nonce.wrapping_add(1),
            }
        }
    }

    /// Charges one newly interned block against the tree's stored-token caps.
    ///
    /// The charge is taken where the label is allocated, and only for a block
    /// that was not already interned. A tree's root and child sessions share one
    /// repository scope, so charging a scope's blocks again on entry would
    /// refuse a tree whose actual store is well inside the cap — the count that
    /// matters is the tree's unique blocks, which is exactly what
    /// `label_owners` holds.
    ///
    /// Two caps apply because a block costs memory as an entry, not as tokens:
    /// the token cap bounds the prompt the tree stores, and the block cap bounds
    /// the entries that storing it allocates. At a small `block_size` the second
    /// binds first, which is the point of having it.
    ///
    /// The shared builder is exempt: its owners are the shared prefix, which no
    /// single tree owns, and each of its two segments is bounded above.
    fn charge_stored_block(&self) -> Result<()> {
        if self.index == SHARED_PREFIX_TREE_INDEX {
            return Ok(());
        }
        let limits = limits()?;
        let blocks = self.label_owners.len() as u64;
        if blocks > limits.stored_tree_blocks {
            return Err(Error::Limit {
                limit: "stored unique prompt blocks per tree".to_owned(),
                cap: limits.stored_tree_blocks,
                declared: blocks,
            });
        }
        // Both factors are profile- and override-controlled, so the product is
        // checked: a wrapped count would compare below the cap and let an
        // oversized tree through the very bound that is meant to refuse it.
        let stored = blocks
            .checked_mul(self.config.block_size as u64)
            .ok_or_else(|| Error::Invariant {
                message: "stored unique prompt token count overflow".to_owned(),
            })?;
        if stored > limits.stored_tree_tokens {
            return Err(Error::Limit {
                limit: "stored unique prompt tokens per tree".to_owned(),
                cap: limits.stored_tree_tokens,
                declared: stored,
            });
        }
        Ok(())
    }
}

/// The `agent_context.compaction` object, with sorted keys.
///
/// The oracle's `serde_json` is built without `preserve_order`, so its object
/// is keyed by a `BTreeMap` and serializes sorted. This workspace unifies
/// `serde_json` with `preserve_order`, so the object is built from a
/// `BTreeMap` explicitly to keep the row byte-identical.
fn compaction_metadata(
    operation_id: String,
    phase: &str,
    attempt: usize,
    expected_effect: CompactionExpectedEffect,
    window_epoch: usize,
    pre_tokens: usize,
) -> Result<Value> {
    let mut object: BTreeMap<String, Value> = BTreeMap::new();
    object.insert("trigger".to_owned(), Value::String("auto".to_owned()));
    object.insert(
        "reason".to_owned(),
        Value::String("context_limit".to_owned()),
    );
    object.insert(
        "implementation".to_owned(),
        Value::String("responses".to_owned()),
    );
    object.insert("strategy".to_owned(), Value::String("memento".to_owned()));
    object.insert("operation_id".to_owned(), Value::String(operation_id));
    object.insert("phase".to_owned(), Value::String(phase.to_owned()));
    object.insert("attempt".to_owned(), Value::from(attempt));
    object.insert(
        "expected_effect".to_owned(),
        serde_json::to_value(expected_effect).map_err(|error| Error::Invariant {
            message: format!("compaction effect cannot be serialized: {error}"),
        })?,
    );
    object.insert("window_epoch".to_owned(), Value::from(window_epoch));
    object.insert("pre_tokens".to_owned(), Value::from(pre_tokens));
    serde_json::to_value(object).map_err(|error| Error::Invariant {
        message: format!("compaction metadata cannot be serialized: {error}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::generated_agent::distribution::UIntDistribution;
    use crate::graph::generated_agent::limits::Limits;

    /// The process's limits. The unit tests never set an override, so this is
    /// [`Limits::default`]; going through the accessor keeps a test that has to
    /// reach a bound reaching the bound that is actually enforced.
    fn limits() -> &'static Limits {
        crate::graph::generated_agent::limits::limits()
            .expect("the test environment sets no limit override")
    }

    fn config() -> ResolvedGeneratorConfig {
        let mut config = ResolvedGeneratorConfig::defaults(42);
        config.load = ResolvedLoad::streams(3, 3);
        config.turns = UIntDistribution::fixed(4);
        config.subagent_turns = UIntDistribution::fixed(2);
        config.system_prefix_tokens = UIntDistribution::fixed(64);
        config.tool_catalog_tokens = UIntDistribution::fixed(64);
        config.repository_tokens = UIntDistribution::fixed(32);
        config.session_tokens = UIntDistribution::fixed(16);
        config.user_tokens = UIntDistribution::fixed(16);
        config.output_tokens = UIntDistribution::fixed(8);
        config.context_window_tokens = 512;
        config.compaction_trigger_fraction = 0.75;
        config.max_nodes = 500;
        config.max_sessions = 100;
        config.max_total_input_tokens = 1_000_000;
        config
    }

    /// A profile whose one tree stores far more unique prompt blocks than the
    /// AIPerf cap allows, without allocating a large tree.
    fn bulk_config(
        block_size: usize,
        turns: u64,
        blocks_per_segment: u64,
    ) -> ResolvedGeneratorConfig {
        let mut config = ResolvedGeneratorConfig::defaults(7);
        config.load = ResolvedLoad::streams(5, 1);
        config.block_size = block_size;
        config.context_window_tokens = limits().context_window_tokens as usize;
        config.compaction_enabled = false;
        config.turns = UIntDistribution::fixed(turns);
        config.system_prefix_tokens = UIntDistribution::fixed(0);
        config.tool_catalog_tokens = UIntDistribution::fixed(0);
        config.repository_tokens = UIntDistribution::fixed(0);
        config.session_tokens = UIntDistribution::fixed(0);
        config.user_tokens = UIntDistribution::fixed(block_size as u64 * blocks_per_segment);
        config.output_tokens = UIntDistribution::fixed(block_size as u64 * blocks_per_segment);
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 0.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        config.max_nodes = 500;
        config.max_sessions = 100;
        config.max_total_input_tokens = 1_000_000_000_000;
        config
    }

    /// Plan every top-level tree of a finite profile.
    fn trees(config: ResolvedGeneratorConfig) -> Vec<PlannedTree> {
        let planner = TreePlanner::new(config).unwrap();
        (0..planner.tree_count().unwrap())
            .map(|index| planner.plan_tree(index).unwrap())
            .collect()
    }

    fn tree(config: ResolvedGeneratorConfig) -> PlannedTree {
        trees(config).remove(0)
    }

    #[test]
    fn generation_is_seed_deterministic() {
        assert_eq!(
            serde_json::to_value(trees(config())).unwrap(),
            serde_json::to_value(trees(config())).unwrap()
        );
        let mut other = config();
        other.seed = 43;
        assert_ne!(
            serde_json::to_value(trees(config())).unwrap(),
            serde_json::to_value(trees(other)).unwrap()
        );
    }

    #[test]
    fn graph_dependencies_only_point_backward() {
        let trees = trees(config());
        for tree in &trees {
            assert!(tree.nodes.iter().enumerate().all(|(ordinal, node)| {
                node.dependencies
                    .iter()
                    .all(|dependency| *dependency < ordinal)
            }));
        }
        let nodes = trees.iter().flat_map(|tree| &tree.nodes);
        let tools = nodes
            .filter(|node| node.action == "tool")
            .collect::<Vec<_>>();
        assert!(!tools.is_empty());
        assert!(tools.iter().all(|node| !node.tool_events.is_empty()));
    }

    #[test]
    fn every_session_marks_exactly_its_last_request_final() {
        let trees = trees(config());
        assert!(trees.iter().any(|tree| tree.sessions.len() > 1));
        for tree in trees {
            for session in &tree.sessions {
                let ordinals = tree
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, node)| {
                        node.request
                            .agent_context
                            .as_ref()
                            .is_some_and(|context| context.session_id == session.session_id)
                    })
                    .map(|(ordinal, _)| ordinal)
                    .collect::<Vec<_>>();
                let finals = ordinals
                    .iter()
                    .filter(|ordinal| tree.nodes[**ordinal].session_final)
                    .copied()
                    .collect::<Vec<_>>();
                assert_eq!(finals, vec![*ordinals.last().unwrap()]);
                assert_eq!(tree.nodes[finals[0]].action, "complete");
            }
        }
    }

    #[test]
    fn profile_preserves_global_prefix_sharing() {
        let trees = trees(config());
        assert_eq!(trees.len(), 3);
        assert_eq!(
            &trees[0].nodes[0].request.input_sequence_hashes[..8],
            &trees[1].nodes[0].request.input_sequence_hashes[..8]
        );
    }

    #[test]
    fn node_segments_reproduce_the_input_sequence() {
        // The lowering builds one chat message per segment from these, so the
        // segment list must reproduce the flat hash list exactly.
        let planner = TreePlanner::new(config()).unwrap();
        let block_size = planner.config().block_size;
        for index in 0..3 {
            let tree = planner.plan_tree(index).unwrap();
            for node in &tree.nodes {
                assert!(!node.segments.is_empty());
                let flattened = node
                    .segments
                    .iter()
                    .flat_map(|segment| segment.blocks.iter().copied())
                    .collect::<Vec<_>>();
                assert_eq!(flattened, node.request.input_sequence_hashes);
                assert_eq!(flattened.len() * block_size, node.request.input_tokens);
                assert_eq!(node.segments[0].role, "system");
                assert!(
                    node.segments.iter().all(|segment| matches!(
                        segment.role.as_str(),
                        "system" | "assistant" | "user"
                    )),
                    "no segment may use the `tool` role"
                );
            }
        }
    }

    #[test]
    fn compaction_rewrites_a_window_and_emits_metadata() {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.context_window_tokens = 160;
        config.compaction_trigger_fraction = 0.75;
        let tree = tree(config);
        let compactions = tree
            .nodes
            .iter()
            .filter(|node| node.action == "compaction_attempt")
            .collect::<Vec<_>>();
        assert!(!compactions.is_empty());
        assert_eq!(tree.compaction_operations.len(), compactions.len());
        assert!(compactions.iter().all(|node| {
            node.request
                .agent_context
                .as_ref()
                .and_then(|context| context.compaction.as_ref())
                .is_some()
        }));
        assert!(tree.nodes.iter().any(|node| node.window_epoch > 0));
    }

    #[test]
    fn compaction_metadata_keys_are_sorted() {
        // The workspace unifies serde_json with `preserve_order`, so the
        // oracle's sorted object has to be built from a BTreeMap explicitly.
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.context_window_tokens = 160;
        config.compaction_trigger_fraction = 0.75;
        let tree = tree(config);
        let node = tree
            .nodes
            .iter()
            .find(|node| node.action == "compaction_attempt")
            .unwrap();
        let compaction = node
            .request
            .agent_context
            .as_ref()
            .and_then(|context| context.compaction.as_ref())
            .unwrap();
        let keys = compaction
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        assert_eq!(keys.len(), 10);
    }

    #[test]
    fn compaction_attempts_share_identity_and_apply_once() {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.context_window_tokens = 160;
        config.compaction_trigger_fraction = 0.75;
        config.compaction_abort_probability = 1.0;
        config.compaction_retry_probability = 1.0;
        config.compaction_max_attempts = 3;

        let tree = tree(config);
        let operation = tree.compaction_operations.first().unwrap();
        assert_eq!(operation.attempts.len(), 3);
        assert_eq!(operation.applied_attempt, 2);
        assert_eq!(operation.expected_apply_count, 1);

        let attempts = operation
            .attempts
            .iter()
            .map(|ordinal| &tree.nodes[*ordinal])
            .collect::<Vec<_>>();
        assert_eq!(
            attempts
                .iter()
                .map(|node| node.compaction_attempt.as_ref().unwrap().expected_effect)
                .collect::<Vec<_>>(),
            vec![
                CompactionExpectedEffect::NoMutationAborted,
                CompactionExpectedEffect::ApplyOnce,
                CompactionExpectedEffect::DuplicateNoop,
            ]
        );
        assert!(attempts.iter().enumerate().all(|(index, node)| {
            let attempt = node.compaction_attempt.as_ref().unwrap();
            attempt.operation_id == operation.operation_id
                && attempt.phase == operation.phase
                && attempt.attempt == index + 1
                && node.output_budget_tokens > 0
        }));
    }

    #[test]
    fn blocking_swarm_joins_all_children() {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.turns = UIntDistribution::fixed(2);
        config.subagent_turns = UIntDistribution::fixed(1);
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 0.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 1.0;
        config.completion_probability = 0.0;
        config.fanout = UIntDistribution::fixed(3);
        config.blocking_probability = 1.0;
        config.compaction_enabled = false;
        let tree = tree(config);
        assert_eq!(tree.sessions.len(), 4);
        let root_completion = tree
            .nodes
            .iter()
            .find(|node| {
                node.action == "complete"
                    && node
                        .request
                        .agent_context
                        .as_ref()
                        .unwrap()
                        .parent_session_id
                        .is_none()
            })
            .unwrap();
        assert_eq!(root_completion.dependencies.len(), 3);
        let swarm = tree
            .nodes
            .iter()
            .find(|node| node.action == "swarm")
            .unwrap();
        assert_eq!(swarm.spawned_session_ids.len(), 3);
        assert!(tree.sessions.iter().skip(1).all(|session| {
            session.parent_session_id.as_deref() == Some(tree.sessions[0].session_id.as_str())
        }));
        assert!(tree.sessions.iter().all(|session| {
            session.top_level_session_index == 0 && session.top_level_stream_slot == 0
        }));
    }

    #[test]
    fn stream_trees_carry_their_restart_delay_and_slot() {
        let mut config = config();
        config.load = ResolvedLoad::Streams {
            num_sessions: Some(3),
            concurrent_sessions: 1,
            startup_interval_ms: 0,
            restart_delay_ms: UIntDistribution::fixed(17),
            duration_minutes: None,
        };
        config.turns = UIntDistribution::fixed(1);
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 0.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        config.compaction_enabled = false;

        for tree in trees(config) {
            assert_eq!(tree.nodes.len(), 1);
            assert_eq!(tree.nodes[0].initial_arrival_ms, Some(0));
            assert!(tree.nodes[0].dependencies.is_empty());
            assert_eq!(tree.restart_delay_ms, 17);
            assert!(
                tree.sessions
                    .iter()
                    .all(|session| session.top_level_stream_slot == 0)
            );
        }
    }

    #[test]
    fn parallel_tool_phases_record_every_call() {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.turns = UIntDistribution::fixed(2);
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 1.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        config.compaction_enabled = false;
        config.parallel_count = UIntDistribution::fixed(3);
        for class in &mut config.tool_classes {
            class.latency_ms = UIntDistribution::fixed(10);
        }

        let tree = tree(config);
        assert_eq!(tree.nodes[0].action, "parallel_tools");
        assert_eq!(tree.nodes[0].tool_events.len(), 3);
        // Parallel calls start together, so the next turn waits for the longest.
        assert_eq!(tree.nodes[1].delay_after_dependencies_ms, 10);
    }

    #[test]
    fn trees_plan_the_same_in_any_order() {
        let planner = TreePlanner::new(config()).unwrap();
        let in_order = (0..3)
            .map(|index| planner.plan_tree(index).unwrap())
            .collect::<Vec<_>>();
        // 2 then 0 then 1 on the same planner, and 2 then 0 on a fresh one.
        let late_first = planner.plan_tree(2).unwrap();
        let then_early = planner.plan_tree(0).unwrap();
        let then_middle = planner.plan_tree(1).unwrap();
        let fresh_late = TreePlanner::new(config()).unwrap().plan_tree(2).unwrap();
        let fresh_early = TreePlanner::new(config()).unwrap().plan_tree(0).unwrap();
        assert_eq!(
            serde_json::to_value(&late_first).unwrap(),
            serde_json::to_value(&in_order[2]).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&then_early).unwrap(),
            serde_json::to_value(&in_order[0]).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&then_middle).unwrap(),
            serde_json::to_value(&in_order[1]).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&fresh_late).unwrap(),
            serde_json::to_value(&in_order[2]).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&fresh_early).unwrap(),
            serde_json::to_value(&in_order[0]).unwrap()
        );
    }

    #[test]
    fn worker_group_ownership_is_disjoint_and_covering() {
        let streams = ResolvedLoad::streams(10, 3);
        let arrivals_load = arrivals(RateUnit::SessionsPerMinute, vec![1.0], Interpolation::Step);
        for (load, groups) in [
            (&streams, 2),
            (&streams, 3),
            (&streams, 4),
            (&arrivals_load, 3),
        ] {
            for index in 0..10 {
                let owners: Vec<usize> = (0..groups)
                    .filter(|group| worker_group_owns(load, index, *group, groups))
                    .collect();
                assert_eq!(
                    owners.len(),
                    1,
                    "tree {index} of {groups} groups: {owners:?}"
                );
            }
        }
        // Streams keep a slot on one group: slots 0,1,2 -> groups 0,1,0.
        let owned: Vec<usize> = (0..10)
            .filter(|i| worker_group_owns(&streams, *i, 0, 2))
            .collect();
        assert_eq!(owned, vec![0, 2, 3, 5, 6, 8, 9]);
        // Arrivals stride by tree index.
        let owned: Vec<usize> = (0..10)
            .filter(|i| worker_group_owns(&arrivals_load, *i, 1, 3))
            .collect();
        assert_eq!(owned, vec![1, 4, 7]);
        assert!(worker_group_owns(&streams, 7, 0, 1));
        assert!(worker_group_owns(&streams, 7, 0, 0));
    }

    #[test]
    fn first_unowned_worker_group_matches_the_ownership_rule() {
        // Brute force over the per-tree rule: the reported group is the lowest
        // one `worker_group_owns` gives no planned tree.
        fn brute(planner: &TreePlanner, groups: usize) -> Option<usize> {
            let trees = planner.tree_count().unwrap();
            if groups <= 1 || trees == 0 {
                return None;
            }
            (0..groups).find(|group| {
                !(0..trees).any(|index| planner.worker_group_owns(index, *group, groups))
            })
        }
        for (trees, slots) in [(3, 3), (10, 3), (5, 5), (1, 1), (7, 4)] {
            let mut profile = config();
            profile.load = ResolvedLoad::streams(trees, slots);
            let planner = TreePlanner::new(profile).unwrap();
            for groups in 0..=8 {
                let reported = planner.first_unowned_worker_group(groups);
                assert_eq!(
                    reported.map(|unowned| unowned.keys),
                    brute(&planner, groups),
                    "{trees} trees over {slots} slots, {groups} groups"
                );
                if let Some(unowned) = reported {
                    assert_eq!(unowned.groups, groups);
                    assert_eq!(unowned.keys, trees.min(slots));
                    assert_eq!(unowned.key, WorkerGroupOwnershipKey::StreamSlot);
                }
            }
        }
        // The e2e shape: four groups over three stream slots leave group 3.
        let mut profile = config();
        profile.load = ResolvedLoad::streams(6, 3);
        let unowned = TreePlanner::new(profile)
            .unwrap()
            .first_unowned_worker_group(4)
            .unwrap();
        assert_eq!(
            unowned.to_string(),
            "worker group index 3 (0-based, of 4) owns no trees: this profile has 3 stream slots; \
             use at most 3 worker groups"
        );
        // Profile validation already refuses more slots than trees, so a
        // finite stream's slot count is concurrent_sessions itself.
        let mut profile = config();
        profile.load = ResolvedLoad::streams(2, 5);
        assert!(TreePlanner::new(profile).is_err());

        // Arrivals partition by tree index, so groups beyond the planned
        // arrivals own nothing.
        let mut profile = config();
        profile.load = arrivals(RateUnit::SessionsPerMinute, vec![30.0], Interpolation::Step);
        let planner = TreePlanner::new(profile).unwrap();
        let trees = planner.tree_count().unwrap();
        assert!(trees > 0);
        for groups in 0..=trees + 2 {
            assert_eq!(
                planner
                    .first_unowned_worker_group(groups)
                    .map(|unowned| unowned.keys),
                brute(&planner, groups),
                "{trees} arrivals, {groups} groups"
            );
        }
        let unowned = planner.first_unowned_worker_group(trees + 1).unwrap();
        assert_eq!(
            (unowned.keys, unowned.key),
            (trees, WorkerGroupOwnershipKey::PlannedArrival)
        );
        assert_eq!(
            unowned.to_string(),
            format!(
                "worker group index {trees} (0-based, of {}) owns no trees: this profile has {trees} \
                 planned arrivals; use at most {trees} worker groups",
                trees + 1
            )
        );

        // A duration-bounded stream has no tree count: its slots are its keys.
        let mut profile = config();
        profile.load = ResolvedLoad::Streams {
            num_sessions: None,
            concurrent_sessions: 2,
            startup_interval_ms: 0,
            restart_delay_ms: UIntDistribution::fixed(0),
            duration_minutes: Some(1.0),
        };
        let planner = TreePlanner::new(profile).unwrap();
        assert_eq!(planner.first_unowned_worker_group(2), None);
        let unowned = planner.first_unowned_worker_group(3).unwrap();
        assert_eq!(
            (unowned.keys, unowned.key),
            (2, WorkerGroupOwnershipKey::StreamSlot)
        );
        assert_eq!(
            unowned.to_string(),
            "worker group index 2 (0-based, of 3) owns no trees: this profile has 2 stream slots; \
             use at most 2 worker groups"
        );
    }

    fn arrivals(
        rate_unit: RateUnit,
        rates: Vec<f64>,
        interpolation: Interpolation,
    ) -> ResolvedLoad {
        ResolvedLoad::Arrivals {
            bucket_minutes: 1.0,
            rate_unit,
            rates,
            interpolation,
        }
    }

    /// The arrival loop's work is `peak × duration`, not the accepted count.
    ///
    /// Thinning proposes at the peak rate for the whole schedule, so an authored
    /// rate and bucket width the profile can declare make the loop run for hours
    /// and grow the arrival vector without limit. The refusal names the cap
    /// rather than running, and it happens before the loop is entered.
    #[test]
    fn an_unbounded_arrival_schedule_is_refused_rather_than_run() {
        // The bound is reached in a child with a small override: the shipped
        // default admits ten billion proposals, which is a schedule no test
        // should run.
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_unbounded_arrival_schedule_is_refused_rather_than_run"
            ),
            &[(
                crate::graph::generated_agent::limits::MAX_ARRIVAL_PROPOSALS_ENV,
                Some("1000000"),
            )],
        ) {
            return;
        }
        let mut config = config();
        config.load = arrivals(
            RateUnit::SessionsPerMinute,
            vec![1e9, 0.0],
            Interpolation::Step,
        );
        let error = match TreePlanner::new(config) {
            Ok(_) => panic!("an unbounded arrival schedule must be refused, not planned"),
            Err(error) => error,
        };
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, .. }
                    if limit == "load.arrivals" && cap == limits().arrival_proposals
            ),
            "unexpected error: {error}"
        );
    }

    /// A spiky schedule is accepted when the loop's work fits the ceiling.
    ///
    /// The proposal count is `peak × duration`, so a schedule that is briefly
    /// busy and mostly idle proposes far more than it accepts. The ceiling
    /// bounds the loop's iterations, not the plan, so this must not be refused:
    /// the accepted count is what the plan bounds, and it is an order of
    /// magnitude inside it.
    #[test]
    fn a_spiky_schedule_within_the_proposal_ceiling_is_accepted() {
        let mut config = config();
        // 24 one-hour buckets: the first at 3,000 sessions/min, the rest at 1.
        // Proposing at the peak for all 24 hours is about 4.3 million proposals
        // — above the node cap, but far below the loop ceiling — while only
        // about 181,000 are accepted.
        let mut rates = vec![1.0; 24];
        rates[0] = 3000.0;
        config.load = ResolvedLoad::Arrivals {
            bucket_minutes: 60.0,
            rate_unit: RateUnit::SessionsPerMinute,
            rates,
            interpolation: Interpolation::Step,
        };
        let planner = TreePlanner::new(config).unwrap();
        let accepted = planner.arrivals().unwrap().arrival_ms.len();
        assert!(
            (170_000..190_000).contains(&accepted),
            "accepted {accepted} sessions, expected about 181,000"
        );
    }

    #[test]
    fn arrival_schedules_follow_each_bucket_rate() {
        let mut config = config();
        config.load = arrivals(
            RateUnit::SessionsPerMinute,
            vec![600.0, 0.0, 1200.0],
            Interpolation::Step,
        );
        let planner = TreePlanner::new(config.clone()).unwrap();
        let arrival_ms = &planner.arrivals().unwrap().arrival_ms;
        assert!(arrival_ms.windows(2).all(|pair| pair[0] <= pair[1]));
        let per_bucket = |bucket: u64| {
            arrival_ms
                .iter()
                .filter(|ms| **ms / 60_000 == bucket)
                .count() as f64
        };
        assert!((per_bucket(0) - 600.0).abs() < 100.0);
        assert_eq!(per_bucket(1), 0.0);
        assert!((per_bucket(2) - 1200.0).abs() < 150.0);
        assert_eq!(planner.tree_count(), Some(arrival_ms.len()));
        assert_eq!(
            TreePlanner::new(config)
                .unwrap()
                .arrivals()
                .unwrap()
                .arrival_ms,
            *arrival_ms
        );
    }

    #[test]
    fn linear_arrivals_ramp_between_bucket_midpoints() {
        let mut config = config();
        config.load = arrivals(
            RateUnit::SessionsPerMinute,
            vec![0.0, 1200.0],
            Interpolation::Linear,
        );
        let planner = TreePlanner::new(config).unwrap();
        let arrival_ms = &planner.arrivals().unwrap().arrival_ms;
        let first_half = arrival_ms.iter().filter(|ms| **ms < 30_000).count();
        let second_half = arrival_ms
            .iter()
            .filter(|ms| (30_000..60_000).contains(*ms))
            .count();
        let last_half = arrival_ms.iter().filter(|ms| **ms >= 90_000).count();
        assert_eq!(first_half, 0);
        assert!(second_half > 0 && second_half < last_half);
    }

    #[test]
    fn request_rates_convert_to_session_arrivals() {
        let mut config = config();
        config.load = arrivals(RateUnit::RequestsPerSecond, vec![20.0], Interpolation::Step);
        let planner = TreePlanner::new(config).unwrap();
        let plan = planner.arrivals().unwrap();
        let per_tree = plan.calibration_requests_per_tree.unwrap();
        assert!(per_tree >= 1.0);
        let expected_sessions = 20.0 * 60.0 / per_tree;
        assert!((plan.sessions_per_minute[0] - expected_sessions).abs() < 1e-9);
        let sessions = plan.arrival_ms.len() as f64;
        assert!((sessions - expected_sessions).abs() < expected_sessions * 0.3);
    }

    #[test]
    fn unbounded_streams_plan_lazily_but_cannot_be_planned_eagerly() {
        let mut config = config();
        config.load = ResolvedLoad::Streams {
            num_sessions: None,
            concurrent_sessions: 2,
            startup_interval_ms: 0,
            restart_delay_ms: UIntDistribution::fixed(0),
            duration_minutes: Some(5.0),
        };
        let planner = TreePlanner::new(config).unwrap();
        assert_eq!(planner.tree_count(), None);
        assert!(planner.plan_tree(1_000_000).is_ok());
        assert!(matches!(
            planner.plan_all(),
            Err(Error::UnboundedLoad { .. })
        ));
    }

    #[test]
    fn per_tree_input_budget_cuts_the_tree_short() {
        // The oracle errors here; AIPerf cuts the tree short.
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.max_total_input_tokens = 400;
        let plan = TreePlanner::new(config)
            .unwrap()
            .plan_tree_with_report(0)
            .unwrap();
        assert_eq!(plan.truncated, Some(TreeTruncation::TotalInputTokens));
        // The tree keeps every request that fits the budget and refuses the one
        // that would cross it, so the running total is the sum of the accepted
        // requests and stays under the budget.
        let summed: u64 = plan
            .tree
            .nodes
            .iter()
            .map(|node| node.request.input_tokens as u64)
            .sum();
        assert_eq!(plan.tree.total_input_tokens, summed);
        assert!(plan.tree.total_input_tokens < 400);
        assert!(!plan.tree.nodes.is_empty());
    }

    #[test]
    fn per_tree_node_limit_cuts_the_tree_short() {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.max_nodes = 2;
        config.compaction_enabled = false;
        let plan = TreePlanner::new(config)
            .unwrap()
            .plan_tree_with_report(0)
            .unwrap();
        assert_eq!(plan.truncated, Some(TreeTruncation::NodeLimit));
        assert_eq!(plan.tree.nodes.len(), 2);
    }

    /// The startup truncation scan reports exactly the cut-short trees the
    /// materialized plan holds, for both tree sets, without keeping the trees.
    #[test]
    fn the_truncation_scan_matches_the_materialized_plan() {
        let mut config = config();
        config.load = ResolvedLoad::streams(4, 2);
        config.max_nodes = 2;
        config.compaction_enabled = false;
        let planner = TreePlanner::new(config).unwrap();
        for include_warmup in [false, true] {
            let planned = planner.plan_all_with_warmup(include_warmup).unwrap();
            let cut = |plans: &[TreePlan]| {
                plans
                    .iter()
                    .enumerate()
                    .filter_map(|(index, plan)| plan.truncated.map(|reason| (index, reason)))
                    .collect::<Vec<_>>()
            };
            let scanned = planner
                .scan_truncations_with_warmup(include_warmup)
                .unwrap();
            assert_eq!(scanned.profiling, cut(&planned.profiling));
            assert_eq!(scanned.warmup, cut(&planned.warmup));
            assert_eq!(
                scanned.profiling.len(),
                4,
                "every profiling tree is cut short"
            );
            if include_warmup {
                // Under seed 42 the root of warmup tree 1 samples `complete` on
                // its second request (the default completion probability), so
                // it finishes inside the two-node limit and is not cut short.
                // The scan must skip it like the materialized plan does.
                assert_eq!(planned.warmup.len(), 4);
                assert_eq!(planned.warmup[1].truncated, None);
                assert_eq!(
                    planned.warmup[1]
                        .tree
                        .nodes
                        .last()
                        .map(|node| node.action.as_str()),
                    Some("complete")
                );
                assert_eq!(
                    scanned
                        .warmup
                        .iter()
                        .map(|(index, _)| *index)
                        .collect::<Vec<_>>(),
                    vec![0, 2, 3],
                    "the scan skips the warmup tree that completed within the limit"
                );
            } else {
                assert!(
                    scanned.warmup.is_empty(),
                    "warmup trees are scanned only when warmup is planned"
                );
            }
        }
    }

    #[test]
    fn a_tree_above_the_stored_token_cap_is_refused() {
        // The bound is reached in a child with a small override. The shipped
        // default is orders of magnitude above any profile a user would author,
        // and a plan that reached it would be a plan the size of the bound, so
        // the test lowers the bound instead of growing the plan.
        const CAP: u64 = 64 * 1024 * 1024;
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_tree_above_the_stored_token_cap_is_refused"
            ),
            &[(
                crate::graph::generated_agent::limits::MAX_STORED_TREE_TOKENS_ENV,
                Some("67108864"),
            )],
        ) {
            return;
        }
        // 500 blocks per segment over 20 turns is 20,000 unique blocks; at a
        // 4096-token block size that is 81,920,000 stored tokens, above the cap.
        let config = bulk_config(4096, 20, 500);
        let error = TreePlanner::new(config)
            .unwrap()
            .plan_tree_with_report(0)
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, declared }
                    if limit == "stored unique prompt tokens per tree"
                        && cap == CAP
                        && declared > CAP
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn plan_all_enforces_the_eager_stored_token_bound() {
        // Both bounds are reached in a child with small overrides, so the test
        // stays about the bound and not about its current value. The shipped
        // run-wide default is 8 Gi of plan, which no test should allocate.
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::plan_all_enforces_the_eager_stored_token_bound"
            ),
            &[
                (
                    crate::graph::generated_agent::limits::MAX_STORED_TREE_TOKENS_ENV,
                    Some("67108864"),
                ),
                (
                    crate::graph::generated_agent::limits::MAX_STORED_TOKENS_ENV,
                    Some("134217728"),
                ),
            ],
        ) {
            return;
        }
        // The largest block size the profile validator admits reaches the
        // per-tree token cap with the fewest blocks: 1,024 blocks of 65,536
        // tokens is exactly the per-tree cap. The tree count is then derived
        // from the run-wide bound rather than restated, so the test stays about
        // the bound and not about its current value.
        let per_tree = 1_024 * 65_536;
        assert_eq!(per_tree, limits().stored_tree_tokens);
        let trees = (limits().eager_stored_tokens / per_tree) as usize + 1;
        let mut config = bulk_config(65_536, 2, 256);
        config.load = ResolvedLoad::streams(trees, 1);
        config.max_nodes = 100_000;
        let planner = TreePlanner::new(config).unwrap();
        assert_eq!(planner.tree_count(), Some(trees));
        let first = planner.plan_tree_with_report(0).unwrap();
        assert_eq!(first.stored_prompt_tokens, per_tree);
        assert_eq!(first.truncated, None);
        let error = planner.plan_all().unwrap_err();
        assert!(
            matches!(
                error,
                Error::PlanBound { ref bound, limit, ref reached }
                    if bound == "stored unique prompt tokens"
                        && limit == limits().eager_stored_tokens
                        && reached.as_str() == format!("tree {}", trees - 1)
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn the_eager_node_bound_refuses_a_plan_that_exceeds_it() {
        // A real tree, so the charged node count is the planner's own rather
        // than a hand-written number.
        let planner = TreePlanner::new(config()).unwrap();
        let plan = planner.plan_tree_with_report(0).unwrap();
        let nodes = plan.tree.nodes.len() as u64;
        assert!(
            nodes >= 2,
            "the fixture tree has {nodes} node(s); it is too small to move a bound"
        );

        // Exactly at the limit is accepted: the bound is `>`, not `>=`.
        let mut budget = EagerBudget {
            nodes: limits().eager_nodes - nodes,
            stored: 0,
            input_blocks: 0,
            segments: 0,
            block_size: config().block_size as u64,
        };
        budget.charge(0, &plan).unwrap();

        // One node more is refused, and the refusal names the node bound
        // rather than the stored-token bound that shares this budget.
        let mut budget = EagerBudget {
            nodes: limits().eager_nodes - nodes + 1,
            stored: 0,
            input_blocks: 0,
            segments: 0,
            block_size: config().block_size as u64,
        };
        let error = budget.charge(0, &plan).unwrap_err();
        assert!(
            matches!(
                error,
                Error::PlanBound { ref bound, limit, ref reached }
                    if bound == "planned nodes"
                        && limit == limits().eager_nodes
                        && reached == "tree 0"
            ),
            "unexpected error: {error}"
        );
    }

    /// A batch-planned set is the serial per-index plans, in index order.
    ///
    /// `plan_set` plans its trees across the available cores and charges them
    /// in index order. Each tree is a pure function of the profile seed and its
    /// own index, so the fan-out must return exactly what planning every index
    /// one at a time returns. A worker that claimed the wrong index, a merge
    /// that reordered the set, or a shared builder leaking between trees fails
    /// here; the count is well above one planning batch on any host.
    #[test]
    fn a_batch_planned_set_equals_the_serial_per_index_plans() {
        let mut config = config();
        config.load = ResolvedLoad::streams(64, 8);
        let planner = TreePlanner::new(config).unwrap();
        let planned = planner.plan_all().unwrap();
        assert_eq!(planned.len(), 64);
        for (index, plan) in planned.iter().enumerate() {
            assert_eq!(plan.tree.index, index);
            let serial = planner.plan_tree_with_report(index).unwrap();
            assert_eq!(
                serde_json::to_value(&plan.tree).unwrap(),
                serde_json::to_value(&serial.tree).unwrap(),
                "tree {index} differs from its serial plan"
            );
            assert_eq!(plan.stored_prompt_tokens, serial.stored_prompt_tokens);
            assert_eq!(plan.truncated, serial.truncated);
        }
    }

    /// The segment bound is the one that sees a zero-token tool result.
    ///
    /// Every node clones its whole cumulative segment list, and a segment that
    /// carries no blocks costs nothing to the block charge, so a profile that
    /// samples a wide parallel fan-out retains segments no other bound counts.
    /// The fixture below samples zero result tokens from every tool class, so
    /// the tree really does hold such segments: the assertion that it does is
    /// what keeps the rationale from being a claim no test exercises, and a
    /// fixture that sampled a positive floor from every class would satisfy the
    /// charge assertion below without ever producing one. The assertion on the
    /// charge is on the number the planner itself computes, so a bound that
    /// never saw those segments would fail here rather than pass on a
    /// hand-written number.
    #[test]
    fn the_eager_segment_bound_refuses_a_plan_that_exceeds_it() {
        let mut config = config();
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 1.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        for class in &mut config.tool_classes {
            class.result_tokens = UIntDistribution::fixed(0);
        }
        let block_size = config.block_size as u64;
        let planner = TreePlanner::new(config).unwrap();
        let plan = planner.plan_tree_with_report(0).unwrap();
        let blockless = plan
            .tree
            .nodes
            .iter()
            .flat_map(|node| &node.segments)
            .filter(|segment| segment.blocks.is_empty())
            .count();
        assert!(
            blockless > 0,
            "the fixture plans no zero-token tool result, so it cannot show what the segment bound sees"
        );
        let charged: u64 = plan
            .tree
            .nodes
            .iter()
            .map(|node| node.segments.len() as u64)
            .sum();
        assert!(
            charged >= 2,
            "the fixture tree charges {charged} segment(s); it is too small to move a bound"
        );

        // Exactly at the limit is accepted: the bound is `>`, not `>=`. Every
        // other charge is zero, so only the segment bound can fire.
        let mut budget = EagerBudget {
            nodes: 0,
            stored: 0,
            input_blocks: 0,
            segments: limits().eager_segments - charged,
            block_size,
        };
        budget.charge(0, &plan).unwrap();

        let mut budget = EagerBudget {
            nodes: 0,
            stored: 0,
            input_blocks: 0,
            segments: limits().eager_segments - charged + 1,
            block_size,
        };
        let error = budget.charge(0, &plan).unwrap_err();
        assert!(
            matches!(
                error,
                Error::PlanBound { ref bound, limit, ref reached }
                    if bound == "cumulative planned segments"
                        && limit == limits().eager_segments
                        && reached == "tree 0"
            ),
            "unexpected error: {error}"
        );
    }

    /// A declared session count is not a safe reservation.
    ///
    /// `load.num_sessions` is bounded below but not above, so `plan_set`
    /// reserves nothing and hands each charged tree to its caller's sink; the
    /// callers that collect trees reserve at most `PLANNED_TREES_RESERVE`. A
    /// large declared count therefore yields the budget refusal rather than an
    /// aborting allocation. The budget here is already one tree short
    /// of the node bound, so the first tree is refused before anything else.
    #[test]
    fn a_huge_declared_session_count_is_refused_rather_than_aborting() {
        let planner = TreePlanner::new(config()).unwrap();
        let nodes = planner.plan_tree_with_report(0).unwrap().tree.nodes.len() as u64;
        let mut budget = EagerBudget {
            nodes: limits().eager_nodes - nodes + 1,
            stored: 0,
            input_blocks: 0,
            segments: 0,
            block_size: config().block_size as u64,
        };

        let error = planner
            .plan_set(usize::MAX, false, &mut budget, None, |_, _| {})
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::PlanBound { ref bound, limit, .. }
                    if bound == "planned nodes" && limit == limits().eager_nodes
            ),
            "unexpected error: {error}"
        );
    }

    /// A profile nested deeper than the caller's stack can hold still plans.
    ///
    /// `generate_session` recurses once per subagent level, so `subagents.
    /// max_depth` is what decides how much stack the recursion needs, and its
    /// default is far past what a caller's 2 MiB thread can serve. The planner
    /// therefore sizes its own stack from the resolved depth. The assertion is
    /// on the nesting the plan actually reached, not on "a plan came back": a
    /// planner that recursed only a level or two would satisfy the weaker check
    /// without ever spending the sized stack. `subagent_probability` is one and
    /// every other action is zero, so each session spawns exactly one child and
    /// the tree is a chain as deep as the authored cap; the node, session and
    /// input budgets are raised past what that chain needs so that none of them
    /// truncates it before the depth cap does.
    #[test]
    fn a_profile_nested_past_the_inline_stack_still_plans() {
        const DEPTH: usize = 512;
        // A compile-time check, so the test cannot silently stop exercising the
        // sized stack without also failing to build.
        const _: () = assert!(DEPTH > INLINE_PLANNING_DEPTH);
        let mut config = config();
        config.subagent_probability = 1.0;
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        config.compaction_enabled = false;
        config.max_depth = DEPTH;
        config.max_nodes = 100_000;
        config.max_sessions = 100_000;
        config.max_total_input_tokens = 1_000_000_000_000;

        let tree = tree(config);
        let deepest = tree
            .sessions
            .iter()
            .map(|session| session.depth)
            .max()
            .expect("the tree has a root session");
        assert_eq!(
            deepest, DEPTH,
            "the tree nested {deepest} levels, not the authored {DEPTH}"
        );
    }

    /// A segment above the tree's stored-token cap is refused, not allocated.
    ///
    /// `segment` allocates one label per token block — two map entries and a
    /// string each — and it runs before the tree-level budget charge, so an
    /// authored count it cannot honour has to be refused here. The authored
    /// distributions are capped at resolve time, but `summary_output_tokens` and
    /// `output_tokens` are capped at `u32::MAX` there to keep the oracle's own
    /// refusal for those fields, and they size segments, so this site is where
    /// the bound has to hold. The block size is the cap, so the accepted side
    /// allocates exactly one label.
    #[test]
    fn a_segment_above_the_stored_token_cap_is_refused_before_allocating() {
        const CAP: u64 = 64 * 1024 * 1024;
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_segment_above_the_stored_token_cap_is_refused_before_allocating"
            ),
            &[
                (
                    crate::graph::generated_agent::limits::MAX_STORED_TREE_TOKENS_ENV,
                    Some("67108864"),
                ),
                // The block size *is* the cap here, so it has to clear the
                // `tokens.block_size` bound too; otherwise `TreePlanner::new`
                // refuses the profile before the segment bound is reached.
                (
                    crate::graph::generated_agent::limits::MAX_BLOCK_SIZE_ENV,
                    Some("67108864"),
                ),
            ],
        ) {
            return;
        }
        let planner = TreePlanner::new(bulk_config(CAP as usize, 1, 1)).unwrap();
        let mut builder = TreeBuilder::new(
            &planner,
            0,
            agent_loadgen_v1(planner.config.seed, "segment-cap"),
        )
        .unwrap();

        // Exactly at the cap is accepted: the bound is `>`, not `>=`.
        let blocks = builder.segment("test", CAP).unwrap();
        assert_eq!(blocks.len(), 1);

        let error = builder.segment("test", CAP + 1).unwrap_err();
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, declared }
                    if limit == "test tokens"
                        && cap == CAP
                        && declared == CAP + 1
            ),
            "unexpected error: {error}"
        );
    }

    /// The per-tree stored-token cap is charged across segments, not per segment.
    ///
    /// Each segment here is well under the cap, so the per-segment guard cannot
    /// fire; only a cumulative charge at the allocation site bounds the tree. A
    /// profile can reach this shape without any single value being out of range
    /// — many parallel tool calls, each carrying a large result — so the check
    /// cannot live only on the finished tree.
    #[test]
    fn segments_below_the_cap_are_refused_once_the_tree_total_crosses_it() {
        const CAP: u64 = 64 * 1024 * 1024;
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::segments_below_the_cap_are_refused_once_the_tree_total_crosses_it"
            ),
            &[(
                crate::graph::generated_agent::limits::MAX_STORED_TREE_TOKENS_ENV,
                Some("67108864"),
            )],
        ) {
            return;
        }
        // 4096-token blocks, so the cap is 16,384 blocks; each segment is 4,096
        // blocks, which is 16 Mi stored tokens — a quarter of the cap.
        let block_size = 4096;
        let blocks_per_segment = CAP / block_size as u64 / 4;
        let planner =
            TreePlanner::new(bulk_config(block_size as usize, 1, blocks_per_segment)).unwrap();
        let mut builder = TreeBuilder::new(
            &planner,
            0,
            agent_loadgen_v1(planner.config.seed, "tree-cap"),
        )
        .unwrap();

        // Four segments fit exactly; the fifth crosses the cap.
        for index in 0..4 {
            let blocks = builder
                .segment(
                    &format!("segment:{index}"),
                    blocks_per_segment * block_size as u64,
                )
                .unwrap();
            assert_eq!(blocks.len(), blocks_per_segment as usize);
        }
        let error = builder
            .segment("segment:4", blocks_per_segment * block_size as u64)
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, declared }
                    if limit == "stored unique prompt tokens per tree"
                        && cap == CAP
                        && declared > CAP
            ),
            "unexpected error: {error}"
        );
    }

    /// The reserve has to satisfy both ends at once.
    ///
    /// Too small and every real run grows the vector: the largest shipped
    /// arrival plan is `profiles/agent/diurnal-8h.toml` at 13,939 trees, and a
    /// reserve below it is hit on a normal run. Too large and the reservation
    /// becomes the abort it was added to prevent, because `Vec::with_capacity`
    /// commits the whole prefix before the first budget charge. Pin both ends so
    /// a future edit cannot quietly move the constant to either failure.
    #[test]
    fn planned_trees_reserve_covers_a_normal_run_without_being_an_abort() {
        // Headroom above the largest shipped arrival plan. An unvendored
        // calibration plans 1,013 trees at seed 42, and 1,088 and 1,130 at the
        // other two seeds the oracle capture pins; `diurnal-8h.toml` plans 13,939.
        const NORMAL_RUN_TREES: usize = 25_000;
        // Generous room for `TreePlan` to grow without re-deriving the
        // constant, while still catching a reserve that would abort.
        const RESERVE_CEILING_BYTES: usize = 128 * 1024 * 1024;

        // Both ends are constant, so this is a compile-time assertion: moving
        // the reserve to either failure stops the build rather than one test.
        const {
            assert!(
                PLANNED_TREES_RESERVE >= NORMAL_RUN_TREES,
                "a normal run would grow the plan vector"
            );
            assert!(
                PLANNED_TREES_RESERVE * std::mem::size_of::<TreePlan>() <= RESERVE_CEILING_BYTES,
                "the reservation itself is large enough to abort"
            );
        }
    }

    /// An accepted difference from the oracle: warmup tree `i` shares no
    /// repository, session or history label with the profiling tree of the
    /// same ordinal, and does share the system-prompt and tool-catalog prefix.
    ///
    /// The prefix is one run-wide block list, so both trees open with the same
    /// labels. Every other segment is scoped by the tree index, so the warmup
    /// tree's repository, session and history labels are its own.
    #[test]
    fn warmup_trees_share_only_the_system_and_tool_prefix() {
        let planner = TreePlanner::new(config()).unwrap();
        let profiling = planner.plan_tree(0).unwrap();
        let warmup = planner.plan_warmup_tree(0).unwrap();

        assert_eq!(warmup.tree.index, WARMUP_TREE_BASE);
        assert_eq!(warmup.tree.index, 1 << 40);
        assert_ne!(warmup.tree.index, profiling.index);

        // The shared prefix is the first segment of every request, and it is
        // the same block list for both trees.
        let prefix = planner.shared_prefix();
        assert!(!prefix.is_empty());
        for tree in [&profiling, &warmup.tree] {
            assert_eq!(tree.nodes[0].segments[0].role, "system");
            assert_eq!(tree.nodes[0].segments[0].blocks, prefix);
        }

        // Session identities embed the tree index, so no warmup session id is
        // a profiling session id.
        let profiling_sessions = profiling
            .sessions
            .iter()
            .map(|session| session.session_id.as_str())
            .collect::<Vec<_>>();
        assert!(
            warmup
                .tree
                .sessions
                .iter()
                .all(|session| !profiling_sessions.contains(&session.session_id.as_str())),
            "a warmup session id collides with a profiling session id"
        );
        assert!(warmup.tree.sessions.iter().all(|session| {
            session
                .session_id
                .starts_with(&format!("generated-{:016x}-t{}-", 42, WARMUP_TREE_BASE))
        }));

        // Node identities embed the tree index too.
        let profiling_nodes = profiling
            .nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect::<Vec<_>>();
        assert!(
            warmup
                .tree
                .nodes
                .iter()
                .all(|node| !profiling_nodes.contains(&node.node_id.as_str()))
        );

        // Every label outside the shared prefix is tree-scoped, so the two
        // trees share no repository, session or history block.
        let scoped = |tree: &PlannedTree| -> std::collections::BTreeSet<u64> {
            tree.nodes
                .iter()
                .flat_map(|node| node.segments.iter().skip(1))
                .flat_map(|segment| segment.blocks.iter().copied())
                .collect()
        };
        let profiling_scoped = scoped(&profiling);
        let warmup_scoped = scoped(&warmup.tree);
        assert!(!profiling_scoped.is_empty());
        assert!(
            profiling_scoped.is_disjoint(&warmup_scoped),
            "a warmup tree shares a tree-scoped block label with its profiling tree"
        );
        assert!(prefix.iter().all(|label| !profiling_scoped.contains(label)));
    }

    /// Warmup tree `i` is planned at `2^40 + i`, and a streams profile keeps
    /// the profiling tree's stream slot for admission.
    #[test]
    fn warmup_trees_are_indexed_above_the_profiling_set() {
        let planner = TreePlanner::new(config()).unwrap();
        let run = planner.plan_all_with_warmup(true).unwrap();
        assert_eq!(run.profiling.len(), 3);
        assert_eq!(run.warmup.len(), 3);
        for (index, plan) in run.warmup.iter().enumerate() {
            assert_eq!(plan.tree.index, WARMUP_TREE_BASE + index);
            let root = &plan.tree.sessions[0];
            assert_eq!(root.top_level_session_index, WARMUP_TREE_BASE + index);
            assert_eq!(
                root.top_level_stream_slot,
                (WARMUP_TREE_BASE + index) % 3,
                "the recorded slot is the warmup tree's own index modulo the stream count"
            );
        }
        let profiling_only = planner.plan_all_with_warmup(false).unwrap();
        assert!(profiling_only.warmup.is_empty());
        let trees_of = |run: &PlannedRun| -> Vec<PlannedTree> {
            run.profiling.iter().map(|plan| plan.tree.clone()).collect()
        };
        assert_eq!(
            serde_json::to_value(trees_of(&profiling_only)).unwrap(),
            serde_json::to_value(trees_of(&run)).unwrap(),
            "planning the warmup set does not perturb the profiling set"
        );
    }

    /// A failed tool call is retried with probability `retry_probability`, and
    /// a retry pays the class's latency and result size a second time.
    ///
    /// This branch had no evidence: none of the five vendored profiles sets
    /// `retry_probability` away from the resolved default, and no other test
    /// reaches it, so the retry arithmetic was unexercised. A single fixed
    /// tool class with `error_probability = 1.0` makes the outcome
    /// deterministic — every call fails — so the only variable is whether the
    /// retry fires.
    #[test]
    fn a_retried_tool_call_pays_its_latency_and_result_size_twice() {
        let tool_config = |retry_probability: f64| {
            let mut config = config();
            config.tool_probability = 1.0;
            config.parallel_tool_probability = 0.0;
            config.subagent_probability = 0.0;
            config.swarm_probability = 0.0;
            config.completion_probability = 0.0;
            config.retry_probability = retry_probability;
            config.tool_classes = vec![ToolClass {
                name: "read".to_owned(),
                weight: 1.0,
                latency_ms: UIntDistribution::fixed(30),
                result_tokens: UIntDistribution::fixed(40),
                error_probability: 1.0,
            }];
            config
        };
        let events = |tree: &PlannedTree| -> Vec<GeneratedToolEvent> {
            tree.nodes
                .iter()
                .flat_map(|node| node.tool_events.iter().cloned())
                .collect()
        };

        // Every call fails and every failure is retried, so each event's
        // latency and result size are two samples rather than one.
        let retried = events(&tree(tool_config(1.0)));
        assert!(!retried.is_empty(), "the profile plans tool calls");
        for event in &retried {
            assert!(event.failed, "error_probability 1.0 fails every call");
            assert!(event.retried, "retry_probability 1.0 retries every failure");
            assert_eq!(event.latency_ms, 60, "a retry pays the latency twice");
            assert_eq!(event.result_tokens, 80, "a retry pays the result twice");
        }

        // With retries off the same failing call is recorded once, so the
        // doubling above is the retry and not the sampling.
        let unretried = events(&tree(tool_config(0.0)));
        assert!(!unretried.is_empty(), "the profile plans tool calls");
        for event in &unretried {
            assert!(event.failed, "error_probability 1.0 fails every call");
            assert!(!event.retried, "retry_probability 0.0 retries nothing");
            assert_eq!(event.latency_ms, 30);
            assert_eq!(event.result_tokens, 40);
        }
    }

    /// A one-tree, compaction-free profile whose only non-final action is
    /// whatever the caller enables, so the action sampler's gates are the only
    /// thing that varies.
    fn action_config() -> ResolvedGeneratorConfig {
        let mut config = config();
        config.load = ResolvedLoad::streams(1, 1);
        config.compaction_enabled = false;
        config.tool_probability = 0.0;
        config.parallel_tool_probability = 0.0;
        config.subagent_probability = 0.0;
        config.swarm_probability = 0.0;
        config.completion_probability = 0.0;
        config
    }

    /// The node indices of the root session's requests, in plan order.
    fn root_nodes(tree: &PlannedTree) -> Vec<usize> {
        let root = &tree.sessions[0].session_id;
        tree.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| &node.request.agent_context.as_ref().unwrap().session_id == root)
            .map(|(index, _)| index)
            .collect()
    }

    /// The per-tree stored-block cap binds before the stored-token cap at a
    /// small block size, and its refusal names the block bound and its cap.
    #[test]
    fn a_tree_above_the_stored_block_cap_is_refused() {
        // A small override: the shipped default is 16 Mi blocks, a tree no test
        // should build just to reach it.
        const CAP: u64 = 1_000;
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_tree_above_the_stored_block_cap_is_refused"
            ),
            &[(
                crate::graph::generated_agent::limits::MAX_STORED_TREE_BLOCKS_ENV,
                Some("1000"),
            )],
        ) {
            return;
        }
        assert_eq!(limits().stored_tree_blocks, CAP);
        // 20 turns of two 500-block segments is 20,000 unique blocks, but only
        // 320,000 tokens at a block size of 16: far inside the token cap, so
        // the block cap is the one that refuses.
        let config = bulk_config(16, 20, 500);
        let error = TreePlanner::new(config)
            .unwrap()
            .plan_tree_with_report(0)
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, declared }
                    if limit == "stored unique prompt blocks per tree"
                        && cap == CAP
                        && declared == CAP + 1
            ),
            "unexpected error: {error}"
        );
    }

    /// The run-wide cumulative-input-block bound charges a tree's whole
    /// cumulative prompt in blocks, accepts a plan exactly at the bound and
    /// refuses one block more, naming its own bound.
    #[test]
    fn the_eager_input_block_bound_refuses_a_plan_that_exceeds_it() {
        let planner = TreePlanner::new(config()).unwrap();
        let plan = planner.plan_tree_with_report(0).unwrap();
        let block_size = config().block_size as u64;
        let blocks = plan.tree.total_input_tokens / block_size;
        assert!(blocks >= 2, "the fixture tree charges {blocks} block(s)");

        let budget = |input_blocks| EagerBudget {
            nodes: 0,
            stored: 0,
            input_blocks,
            segments: 0,
            block_size,
        };
        budget(limits().eager_input_blocks - blocks)
            .charge(0, &plan)
            .unwrap();
        let error = budget(limits().eager_input_blocks - blocks + 1)
            .charge(0, &plan)
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::PlanBound { ref bound, limit, ref reached }
                    if bound == "cumulative input blocks"
                        && limit == limits().eager_input_blocks
                        && reached == "tree 0"
            ),
            "unexpected error: {error}"
        );
    }

    /// The arrival loop also bounds the sessions it accepts, at the run-wide
    /// node cap, before the arrival vector can outgrow any plan the budget
    /// would admit — independently of the proposal ceiling.
    #[test]
    fn an_arrival_schedule_accepting_more_sessions_than_the_node_cap_is_refused() {
        const CAP: u64 = 100;
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_arrival_schedule_accepting_more_sessions_than_the_node_cap_is_refused"
            ),
            &[(
                crate::graph::generated_agent::limits::MAX_PLANNED_NODES_ENV,
                Some("100"),
            )],
        ) {
            return;
        }
        // A flat 10,000 sessions per minute for one minute accepts every
        // proposal: about 10,000 sessions, a hundred times the cap, and about
        // 10,000 proposals, far inside the proposal ceiling.
        let mut config = config();
        config.load = arrivals(
            RateUnit::SessionsPerMinute,
            vec![10_000.0],
            Interpolation::Step,
        );
        let error = match TreePlanner::new(config) {
            Ok(_) => panic!("an over-cap accepted count must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(
                error,
                Error::Limit { ref limit, cap, declared }
                    if limit == "load.arrivals" && cap == CAP && declared == CAP + 1
            ),
            "unexpected error: {error}"
        );
    }

    /// A label whose digest is already owned by a different block is re-drawn
    /// with the next nonce, so two owners never share a label; the shared
    /// prefix's owners take part in the check.
    #[test]
    fn a_label_collision_retries_with_the_next_nonce() {
        use rand::SeedableRng;

        let expected = |planner: &TreePlanner, owner: &str, nonce: u64| {
            let mut digest = Sha256::new();
            digest.update(b"agent-loadgen/generated-segment/v1");
            digest.update(planner.config.seed.to_le_bytes());
            digest.update(owner.as_bytes());
            digest.update(nonce.to_le_bytes());
            let digest = digest.finalize();
            u64::from_le_bytes(digest[..8].try_into().unwrap())
        };
        let mut planner = TreePlanner::new(config()).unwrap();
        let owner = "session:collision:user:0";
        let first = expected(&planner, owner, 0);
        {
            let mut builder = TreeBuilder::new(&planner, 0, StdRng::seed_from_u64(0)).unwrap();
            assert_eq!(builder.label(owner).unwrap(), first);
        }

        // Another owner holds the nonce-0 label in the shared prefix.
        planner
            .shared_label_owners
            .insert(first, "shared:someone-else".to_owned());
        let mut builder = TreeBuilder::new(&planner, 0, StdRng::seed_from_u64(0)).unwrap();
        let retried = builder.label(owner).unwrap();
        assert_ne!(retried, first);
        assert_eq!(retried, expected(&planner, owner, 1));
        // The retried label is interned: asking again returns it unchanged.
        assert_eq!(builder.label(owner).unwrap(), retried);
    }

    /// Completion ends a session only from its second turn on: with every
    /// non-final turn drawing `complete`, the first still sends a `text` turn.
    #[test]
    fn completion_is_excluded_before_the_second_turn() {
        let mut config = action_config();
        config.turns = UIntDistribution::fixed(5);
        config.completion_probability = 1.0;
        let planned = tree(config);
        let actions: Vec<&str> = planned
            .nodes
            .iter()
            .map(|node| node.action.as_str())
            .collect();
        assert_eq!(actions, ["text", "complete"]);

        // A one-turn session's only turn is its final turn, which completes.
        let mut config = action_config();
        config.turns = UIntDistribution::fixed(1);
        config.completion_probability = 1.0;
        let actions: Vec<String> = tree(config)
            .nodes
            .into_iter()
            .map(|node| node.action)
            .collect();
        assert_eq!(actions, ["complete"]);
    }

    /// At `max_depth` a session cannot spawn: the subagent and swarm
    /// draws are skipped and the turn falls through to `text`.
    #[test]
    fn subagent_and_swarm_are_excluded_at_max_depth() {
        // Depth 0 is already the cap: the root never spawns.
        let mut config = action_config();
        config.turns = UIntDistribution::fixed(4);
        config.max_depth = 0;
        config.subagent_probability = 0.5;
        config.swarm_probability = 0.5;
        let tree0 = tree(config);
        assert_eq!(tree0.sessions.len(), 1);
        let actions: Vec<&str> = tree0
            .nodes
            .iter()
            .map(|node| node.action.as_str())
            .collect();
        assert_eq!(actions, ["text", "text", "text", "complete"]);

        // One level of nesting: the root spawns on every non-final turn, and
        // its children, at the cap, never do.
        let mut config = action_config();
        config.turns = UIntDistribution::fixed(3);
        config.subagent_turns = UIntDistribution::fixed(3);
        config.fanout = UIntDistribution::fixed(2);
        config.max_depth = 1;
        config.subagent_probability = 0.5;
        config.swarm_probability = 0.5;
        let tree1 = tree(config);
        assert!(tree1.sessions.len() > 1, "the root must spawn");
        let depth: BTreeMap<&str, usize> = tree1
            .sessions
            .iter()
            .map(|session| (session.session_id.as_str(), session.depth))
            .collect();
        assert!(depth.values().all(|depth| *depth <= 1));
        for node in &tree1.nodes {
            let session = node
                .request
                .agent_context
                .as_ref()
                .unwrap()
                .session_id
                .as_str();
            if depth[session] == 1 {
                assert!(
                    matches!(node.action.as_str(), "text" | "complete"),
                    "a child at max_depth spawned: {}",
                    node.action
                );
            }
        }
        let roots = root_nodes(&tree1);
        for &index in &roots[..roots.len() - 1] {
            assert!(
                matches!(tree1.nodes[index].action.as_str(), "subagent" | "swarm"),
                "the root below max_depth spawns: {}",
                tree1.nodes[index].action
            );
        }
    }

    /// A non-blocking spawn does not wait for its children: the parent's next
    /// turn depends only on the spawning turn. A blocking spawn joins on the
    /// child's final request instead.
    #[test]
    fn a_non_blocking_spawn_depends_only_on_the_spawn_turn() {
        let spawning = |blocking_probability: f64| {
            let mut config = action_config();
            config.turns = UIntDistribution::fixed(3);
            config.subagent_turns = UIntDistribution::fixed(2);
            config.max_depth = 1;
            config.subagent_probability = 1.0;
            config.blocking_probability = blocking_probability;
            config.spawn_delay_ms = UIntDistribution::fixed(7);
            tree(config)
        };

        let tree = spawning(0.0);
        let roots = root_nodes(&tree);
        assert_eq!(roots.len(), 3);
        assert_eq!(tree.nodes[roots[0]].action, "subagent");
        for pair in roots.windows(2) {
            assert_eq!(
                tree.nodes[pair[1]].dependencies,
                vec![pair[0]],
                "a non-blocking parent turn waits only for the spawn turn"
            );
            assert_eq!(tree.nodes[pair[1]].delay_after_dependencies_ms, 7);
        }

        let tree = spawning(1.0);
        let roots = root_nodes(&tree);
        let next = &tree.nodes[roots[1]];
        assert_eq!(next.dependencies.len(), 1);
        assert_ne!(
            next.dependencies,
            vec![roots[0]],
            "a blocking parent turn joins on the child, not on the spawn turn"
        );
        let child = next.dependencies[0];
        assert_ne!(
            tree.nodes[child]
                .request
                .agent_context
                .as_ref()
                .unwrap()
                .session_id,
            tree.sessions[0].session_id,
            "the joined node is the child's"
        );
    }
}
