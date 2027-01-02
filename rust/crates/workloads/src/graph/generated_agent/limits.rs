// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The generated-agent planner's limit surface.
//!
//! Every bound the planner enforces is one [`Limits`] field, and every field has
//! two sources: a default no profile a user would actually author reaches, and an
//! `AIPERF_GENERATED_AGENT_*` environment override for an operator who has
//! measured the machine the run will use.
//!
//! # Why the defaults sit this far out
//!
//! A bound here exists to stop a runaway before it consumes the machine. It is
//! not a product constraint on a legitimate run, and a bound set near real usage
//! refuses work the user asked for. The shipped
//! `profiles/agent/diurnal-8h.toml` is the worked example: at seed 42 it plans
//! 13,939 trees, 1,776,526 nodes, 6,493,286,011 cloned input blocks and 2.35 Gi
//! unique prompt tokens, and a ceiling near any of those numbers refuses it. The
//! largest shipped value anchors each default below, and every default sits far
//! above its anchor — all but [`Limits::eager_stored_tokens`] by at least an
//! order of magnitude.
//!
//! Four of them are bounded by the host rather than by taste.
//! [`Limits::eager_nodes`], [`Limits::eager_stored_tokens`],
//! [`Limits::eager_input_blocks`] and [`Limits::eager_segments`] cap the plan the
//! process holds in memory, and a planned node carries its whole cumulative
//! prompt twice, so a plan costs an estimated 38 bytes of resident memory per
//! stored token — an estimate that under-predicts: `diurnal-8h` measured about
//! 46 bytes per stored token once planner overhead is counted. Their defaults
//! are the largest plan a benchmark host is expected to
//! hold; the environment override is how a larger host goes further, and how a
//! smaller one goes back to a tighter guard.
//!
//! Every anchor below is a measured figure rather than one derived from another
//! field, and the two the planner charges in blocks are why. `block_size` is a
//! profile field no shipped profile authors, so every shipped plan resolves it
//! to the neutral 16 in [`crate::graph::generated_agent::profile`], and a block count divided out of a
//! token count at the 4,096 a fixture might declare is 256 times smaller than
//! the count the planner actually charges.
//!
//! # Reading
//!
//! [`limits`] resolves the whole set once per process and caches it, so a run
//! cannot change its own bounds halfway through and the profile validation and
//! the eager budget cannot disagree about which cap they are enforcing.
//! [`Limits::from_environment`] is the uncached read the unit tests exercise.
//!
//! An override that is set but does not parse as a `u64` is refused, naming the
//! variable, rather than silently falling back to the default: a limit the
//! operator believes they raised and did not is worse than a refusal. An unset
//! or empty variable uses the default, so `AIPERF_GENERATED_AGENT_MAX_NODES=`
//! is the same as leaving it out.

use std::sync::OnceLock;

use aiperf_core::env::EnvError;

use crate::graph::generated_agent::error::{Error, Result};

/// Environment variable naming the per-tree `limits.max_nodes` cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on a generated-agent profile's `limits.max_nodes`, in nodes per tree. The largest shipped tree plans 1,134 nodes. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_NODES_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_NODES";
const DEFAULT_MAX_NODES: u64 = 10_000_000;
/// Environment variable naming the per-tree `limits.max_sessions` cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on a generated-agent profile's `limits.max_sessions`, in sessions per tree. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_SESSIONS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_SESSIONS";
const DEFAULT_MAX_SESSIONS: u64 = 1_000_000;
/// Environment variable naming the per-tree stored-prompt-token cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the stored unique prompt tokens of one generated-agent tree. Raising it raises the per-tree share of the run-wide stored-token budget. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_STORED_TREE_TOKENS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_STORED_TREE_TOKENS";
const DEFAULT_MAX_STORED_TREE_TOKENS: u64 = 4_294_967_296;
/// Environment variable naming the per-tree cumulative-input-token cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on a generated-agent profile's `limits.max_total_input_tokens`, in tokens per tree. Python AIPerf's own default is 250M, so this admits a profile that authors a longer tree while refusing an unbounded one. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_TREE_INPUT_TOKENS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_TREE_INPUT_TOKENS";
const DEFAULT_MAX_TREE_INPUT_TOKENS: u64 = 4_000_000_000;
/// Environment variable naming the authored-delay cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on one authored delay in a generated-agent profile, in milliseconds (default one year). A sanity ceiling on the plan's timeline, not a memory bound. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_DELAY_MS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_DELAY_MS";
const DEFAULT_MAX_DELAY_MS: u64 = 31_536_000_000;
/// Environment variable naming the `tokens.block_size` cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on `tokens.block_size` in a generated-agent profile, in tokens per block. This is an allocation bound: the planner holds one label per block and sizes a codeword buffer by the block, so raising it raises both linearly. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_BLOCK_SIZE_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_BLOCK_SIZE";
const DEFAULT_MAX_BLOCK_SIZE: u64 = 262_144;
/// Environment variable naming the `tokens.context_window_tokens` cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on `tokens.context_window_tokens` in a generated-agent profile, in tokens. The context window sizes the prompt a session grows to before compaction, so it feeds segment lengths rather than sizing a buffer of its own. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_CONTEXT_WINDOW_TOKENS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_CONTEXT_WINDOW_TOKENS";
const DEFAULT_MAX_CONTEXT_WINDOW_TOKENS: u64 = 1_073_741_824;
/// Environment variable naming the `subagents.max_depth` cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on `subagents.max_depth` in a generated-agent profile, in nesting levels. This is a stack bound, not only a fan-out one: session generation recurses once per level, so raising it far trades a refusal for a stack-overflow abort. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_DEPTH_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_DEPTH";
const DEFAULT_MAX_DEPTH: u64 = 1_024;
/// Environment variable naming the run-wide planned-node cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the planned nodes of one generated-agent run, across every profiling and warmup tree. The largest shipped plan holds 1,776,526 nodes. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_PLANNED_NODES_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_PLANNED_NODES";
const DEFAULT_MAX_PLANNED_NODES: u64 = 64_000_000;
/// Environment variable naming the run-wide stored-prompt-token cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the stored unique prompt tokens of one generated-agent run, across every profiling and warmup tree. At the estimated 38 bytes of resident memory per stored token the default is about 304 GiB of plan, and at the roughly 46 bytes per stored token measured for profiles/agent/diurnal-8h.toml (planner overhead included) it is about 365 GiB, so raise it only on a host that can hold the result; this is the bound that decides whether a large profile plans at all. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_STORED_TOKENS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_STORED_TOKENS";
const DEFAULT_MAX_STORED_TOKENS: u64 = 8_589_934_592;
/// Environment variable naming the run-wide cumulative-input-block cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the cumulative planned input blocks of one generated-agent run, across every profiling and warmup tree. Every planned node clones its whole cumulative prompt as input sequence hashes and again as segments' blocks, so this is the bound that holds the plan's cloned prompt memory, whatever `block_size` is. The count divides a token count by `block_size`, which no shipped profile authors, so a profile that leaves it at the neutral 16 charges 256 times the blocks the same plan would at 4096. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_INPUT_BLOCKS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_INPUT_BLOCKS";
const DEFAULT_MAX_INPUT_BLOCKS: u64 = 100_000_000_000;
/// Environment variable naming the run-wide planned-segment cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the cumulative planned segments of one generated-agent run, across every profiling and warmup tree. Every planned node clones its whole cumulative segment list, so this holds the segments that cost no blocks -- a zero-token tool result still appends one -- which the cumulative-input-block bound cannot see. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
const MAX_SEGMENTS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_SEGMENTS";
const DEFAULT_MAX_SEGMENTS: u64 = 2_000_000_000;
/// Environment variable naming the per-tree stored-prompt-block cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the stored unique prompt blocks of one generated-agent tree. A block is one entry in the tree's label maps, so this is the tree's memory bound and the one that binds first at a small `block_size`. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_STORED_TREE_BLOCKS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_STORED_TREE_BLOCKS";
const DEFAULT_MAX_STORED_TREE_BLOCKS: u64 = 16_777_216;
/// Environment variable naming the arrival-proposal cap.
///
/// @env type: u64
/// @env default: const
/// @env description: Cap on the arrival proposals one generated-agent thinning schedule may make, whatever the authored rate. This is a ceiling on loop iterations, not on the plan: the loop proposes at the schedule's peak rate for its whole duration. Unset or empty uses the default; a value that is not a whole number is refused, naming the variable. Read once per process and cached.
pub(crate) const MAX_ARRIVAL_PROPOSALS_ENV: &str = "AIPERF_GENERATED_AGENT_MAX_ARRIVAL_PROPOSALS";
const DEFAULT_MAX_ARRIVAL_PROPOSALS: u64 = 1_000_000_000;

/// Every bound the generated-agent planner enforces, resolved from the
/// environment once per process.
///
/// The field order is the order the profile is validated in and the order of
/// the colocated `@env` records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Cap on a profile's `limits.max_nodes`, in nodes per tree.
    ///
    /// The largest shipped tree plans 1,134 nodes, and the run-wide
    /// [`Limits::eager_nodes`] budget is what actually stops an oversized plan.
    pub max_nodes: u64,
    /// Cap on a profile's `limits.max_sessions`, in sessions per tree.
    ///
    /// The largest shipped tree holds a handful of sessions, and the run-wide
    /// [`Limits::eager_nodes`] budget bounds the tree count.
    pub max_sessions: u64,
    /// Cap on the stored unique prompt tokens of one tree.
    ///
    /// This bounds what the segment store holds for a tree, not the tree's
    /// cumulative input. The largest shipped tree stores 1,454,080 tokens; the
    /// run-wide [`Limits::eager_stored_tokens`] is the real guard.
    pub stored_tree_tokens: u64,
    /// Cap on a profile's `limits.max_total_input_tokens`, in tokens per tree.
    ///
    /// The oracle's own default is 250M, and a profile may lower this but not
    /// raise it past the cap. It is a sanity ceiling on an authored number, not
    /// a memory bound: a node clones one hash per prompt block, so what this
    /// bounds in bytes depends on `block_size`. The run-wide
    /// [`Limits::eager_input_blocks`] is the real guard, exactly as
    /// [`Limits::eager_stored_tokens`] is over [`Limits::stored_tree_tokens`].
    pub total_input_tokens: u64,
    /// Cap on one authored delay, in milliseconds.
    ///
    /// A delay is a timeline value, not a memory bound, so this is a sanity
    /// ceiling rather than a safety one. The largest shipped delay is a
    /// one-hour think-time ceiling.
    pub delay_ms: u64,
    /// Cap on `tokens.block_size`, in tokens per block.
    ///
    /// A block is a stored-prompt unit: the planner holds one label per block,
    /// and `make_codeword` allocates a buffer sized by the block for every block
    /// it emits, so this is a genuine allocation bound. Every shipped profile
    /// and every recorded fixture sits at 4096 or below.
    pub block_size: u64,
    /// Cap on `tokens.context_window_tokens`, in tokens.
    ///
    /// The context window sizes the prompt a session grows to before
    /// compaction, so it feeds segment lengths rather than sizing a buffer of
    /// its own. The largest shipped profile declares 400,000.
    pub context_window_tokens: u64,
    /// Cap on `subagents.max_depth`, in nesting levels.
    ///
    /// `generate_session` recurses once per level, so this is a stack bound and
    /// not only a fan-out one. The planner serves it: a tree deeper than the
    /// caller's stack can hold is planned on a thread whose stack is sized from
    /// this value, so the cap is what bounds the recursion. Real subagent
    /// nesting is one or two levels and the deepest recorded fixture is three.
    pub depth: u64,
    /// Cap on the planned nodes of one run, across every tree.
    ///
    /// The largest shipped plan holds 1,776,526 nodes.
    pub eager_nodes: u64,
    /// Cap on the stored unique prompt tokens of one run, across every tree.
    ///
    /// At the estimated 38 bytes of resident memory per stored token this is
    /// about 304 GiB of plan. The estimate under-predicts: planning
    /// `diurnal-8h` peaked at about 107 GiB resident, about 46 bytes per stored
    /// token with planner overhead included, which puts the default nearer
    /// 365 GiB. It admits the largest shipped profile
    /// (`profiles/agent/diurnal-8h.toml`, 2.35 Gi) with 3.4x headroom. This is
    /// the bound that decides whether a large profile plans at all.
    pub eager_stored_tokens: u64,
    /// Cap on the run's cumulative planned input blocks, across every tree.
    ///
    /// A planned node carries its whole cumulative prompt twice — once as its
    /// request's input sequence hashes and once as its segments' blocks — so
    /// the plan's cloned prompt memory is one `u64` per block, twice over,
    /// whatever `block_size` is. This is the bound that holds that memory; the
    /// per-tree [`Limits::total_input_tokens`] is expressed in tokens and so
    /// cannot.
    ///
    /// The largest shipped profile charges 6,493,286,011 blocks at seed 42, and
    /// the default is fifteen times that. The count is a division of a token
    /// count by `block_size`, and no shipped profile authors one, so the divisor
    /// is the neutral 16 rather than the 4,096 a fixture might declare — 256
    /// times more blocks for the same plan. This is the bound to raise first
    /// when a profile that leaves `tokens.block_size` at its default is refused.
    pub eager_input_blocks: u64,

    /// Cap on the run's cumulative planned segments, across every tree.
    ///
    /// A segment is one chat message's worth of a prompt, and every node clones
    /// its whole cumulative segment list, so this is a third dimension of the
    /// plan's memory alongside [`Limits::eager_input_blocks`] and
    /// [`Limits::eager_nodes`]. It is the one that holds the segments which cost
    /// no blocks: a tool result that sampled zero tokens still appends a
    /// `PlannedSegment`, and the block charge cannot see it, so a profile that
    /// samples a wide parallel fan-out retains segments the other two bounds do
    /// not count. The largest shipped profile charges 77,239,674 — a fan-out of
    /// four across about 120 turns, summed over the tree's nodes — so the
    /// default is twenty-six times that. A `PlannedSegment` is a `String` role and a
    /// block vector, about 64 bytes for a segment that carries no blocks, so the
    /// default is roughly 128 GiB of segment storage: a plan past it is already
    /// past what a benchmark host holds, which is the same posture as
    /// [`Limits::eager_stored_tokens`].
    pub eager_segments: u64,
    /// Cap on the stored unique prompt blocks of one tree.
    ///
    /// A block is one entry in the tree's label maps, so this is the tree's
    /// memory bound and the one that binds first at a small `block_size`. The
    /// largest shipped tree stores 1,454,080 tokens, which is 90,880 blocks at
    /// the neutral `block_size` of 16.
    pub stored_tree_blocks: u64,
    /// Cap on the arrival proposals one thinning schedule may make.
    ///
    /// The arrival loop proposes at the peak rate for the whole schedule and
    /// accepts in proportion, so the work it is about to do is `peak x duration`
    /// however few proposals are accepted, and the profile is untrusted input:
    /// an uncapped rate or bucket width runs for hours. The check is made once,
    /// before the loop, against that product — an expected count, not a counted
    /// total, because the loop exits when its sampled clock passes the duration
    /// and keeps no proposal counter. The accepted count is bounded separately,
    /// by [`Limits::eager_nodes`]. A measured release-build probe sampled 9.6e7 proposals in
    /// about a second, so the default is about ten seconds of sampling. The
    /// largest shipped schedule proposes 22,955, which the default clears four
    /// orders of magnitude over; a schedule past it has an extreme peak rate and
    /// duration both, and the override is how it runs.
    pub arrival_proposals: u64,
}

impl Default for Limits {
    /// The shipped defaults: every bound far above the largest shipped profile.
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_MAX_NODES,
            max_sessions: DEFAULT_MAX_SESSIONS,
            stored_tree_tokens: DEFAULT_MAX_STORED_TREE_TOKENS,
            total_input_tokens: DEFAULT_MAX_TREE_INPUT_TOKENS,
            delay_ms: DEFAULT_MAX_DELAY_MS,
            block_size: DEFAULT_MAX_BLOCK_SIZE,
            context_window_tokens: DEFAULT_MAX_CONTEXT_WINDOW_TOKENS,
            depth: DEFAULT_MAX_DEPTH,
            eager_nodes: DEFAULT_MAX_PLANNED_NODES,
            eager_stored_tokens: DEFAULT_MAX_STORED_TOKENS,
            eager_input_blocks: DEFAULT_MAX_INPUT_BLOCKS,
            eager_segments: DEFAULT_MAX_SEGMENTS,
            stored_tree_blocks: DEFAULT_MAX_STORED_TREE_BLOCKS,
            arrival_proposals: DEFAULT_MAX_ARRIVAL_PROPOSALS,
        }
    }
}

impl Limits {
    /// Resolves every limit from the process environment, falling back to
    /// [`Limits::default`] per field.
    ///
    /// # Errors
    ///
    /// Returns the [`EnvError`] naming the variable when an override is set to
    /// a value that is not a `u64`. The error stays the env crate's own so the
    /// cached accessor in [`limits`] can keep the variable name without
    /// rendering and re-parsing it.
    pub fn from_environment() -> std::result::Result<Self, EnvError> {
        let defaults = Self::default();
        Ok(Self {
            max_nodes: read(MAX_NODES_ENV)?.unwrap_or(defaults.max_nodes),
            max_sessions: read(MAX_SESSIONS_ENV)?.unwrap_or(defaults.max_sessions),
            stored_tree_tokens: read(MAX_STORED_TREE_TOKENS_ENV)?
                .unwrap_or(defaults.stored_tree_tokens),
            total_input_tokens: read(MAX_TREE_INPUT_TOKENS_ENV)?
                .unwrap_or(defaults.total_input_tokens),
            delay_ms: read(MAX_DELAY_MS_ENV)?.unwrap_or(defaults.delay_ms),
            block_size: read(MAX_BLOCK_SIZE_ENV)?.unwrap_or(defaults.block_size),
            context_window_tokens: read(MAX_CONTEXT_WINDOW_TOKENS_ENV)?
                .unwrap_or(defaults.context_window_tokens),
            depth: read(MAX_DEPTH_ENV)?.unwrap_or(defaults.depth),
            eager_nodes: read(MAX_PLANNED_NODES_ENV)?.unwrap_or(defaults.eager_nodes),
            eager_stored_tokens: read(MAX_STORED_TOKENS_ENV)?
                .unwrap_or(defaults.eager_stored_tokens),
            eager_input_blocks: read(MAX_INPUT_BLOCKS_ENV)?.unwrap_or(defaults.eager_input_blocks),
            eager_segments: read(MAX_SEGMENTS_ENV)?.unwrap_or(defaults.eager_segments),
            stored_tree_blocks: read(MAX_STORED_TREE_BLOCKS_ENV)?
                .unwrap_or(defaults.stored_tree_blocks),
            arrival_proposals: read(MAX_ARRIVAL_PROPOSALS_ENV)?
                .unwrap_or(defaults.arrival_proposals),
        })
    }
}

/// The process's resolved limits, read once and cached.
///
/// # Errors
///
/// Returns [`Error::Environment`] when an override is set to a value that is not
/// a `u64`. The failure is cached with the read — as the variable name and the
/// detail, the two parts [`EnvError`] carries — so it is reported the same way
/// on every call rather than depending on which caller asked first.
pub fn limits() -> Result<&'static Limits> {
    static LIMITS: OnceLock<std::result::Result<Limits, (&'static str, String)>> = OnceLock::new();
    match LIMITS.get_or_init(|| {
        Limits::from_environment().map_err(|error| (error.var(), error.message().to_owned()))
    }) {
        Ok(limits) => Ok(limits),
        Err((var, message)) => Err(Error::Environment {
            var,
            message: message.clone(),
        }),
    }
}

/// Reads one limit's override.
///
/// `None` means unset or empty, both of which use the default.
fn read(var: &'static str) -> std::result::Result<Option<u64>, EnvError> {
    let Some(value) = aiperf_core::env::read_raw(var)? else {
        return Ok(None);
    };
    let value = value.trim();
    if value.is_empty() {
        return Ok(None);
    }
    value
        .parse()
        .map(Some)
        .map_err(|_| EnvError::new(var, format!("is not a whole number: {value:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults exist to sit above the largest shipped profile. These are
    /// the measured figures, restated so a future edit that quietly lowers a
    /// default fails here.
    ///
    /// Every figure is from `profiles/agent/diurnal-8h.toml` at seed 42 except
    /// `LARGEST_CONTEXT_WINDOW`, which is the documented 400,000-token ceiling.
    /// They are measured rather than derived because the two quantities the
    /// planner charges in are divisions of token counts: `block_size` is a
    /// profile field no shipped profile authors, so every shipped plan resolves
    /// it to the neutral 16, and a block count derived from a token count at the
    /// 4,096 a fixture might declare would be 256 times too small.
    #[test]
    fn the_defaults_clear_the_largest_shipped_profile() {
        let limits = Limits::default();
        const DIURNAL_STORED_TOKENS: u64 = 2_528_618_352;
        const DIURNAL_NODES: u64 = 1_776_526;
        const DIURNAL_TREES: u64 = 13_939;
        const DIURNAL_INPUT_BLOCKS: u64 = 6_493_286_011;
        const DIURNAL_SEGMENTS: u64 = 77_239_674;
        const LARGEST_TREE_NODES: u64 = 1_134;
        const LARGEST_TREE_STORED_TOKENS: u64 = 1_454_080;
        const LARGEST_CONTEXT_WINDOW: u64 = 400_000;
        const LARGEST_DELAY_MS: u64 = 3_600_000;
        const LARGEST_BLOCK_SIZE: u64 = 4_096;
        const LARGEST_ARRIVAL_PROPOSALS: u64 = 22_955;
        /// The `block_size` every shipped profile resolves to, because none of
        /// them authors `tokens.block_size`.
        const SHIPPED_BLOCK_SIZE: u64 = 16;
        /// The oracle's own `max_total_input_tokens` default, which every
        /// shipped profile inherits because none of them authors one.
        const ORACLE_TOTAL_INPUT_TOKENS: u64 = 250_000_000;

        assert!(limits.eager_stored_tokens > DIURNAL_STORED_TOKENS * 3);
        assert!(limits.eager_nodes > DIURNAL_NODES * 10);
        assert!(limits.max_nodes > LARGEST_TREE_NODES * 1_000);
        assert!(limits.max_sessions > DIURNAL_TREES);
        assert!(limits.stored_tree_tokens > LARGEST_TREE_STORED_TOKENS * 100);
        assert!(limits.total_input_tokens > ORACLE_TOTAL_INPUT_TOKENS * 10);
        assert!(limits.eager_input_blocks > DIURNAL_INPUT_BLOCKS * 10);
        assert!(limits.delay_ms > LARGEST_DELAY_MS * 1_000);
        assert!(limits.block_size > LARGEST_BLOCK_SIZE * 10);
        assert!(limits.context_window_tokens > LARGEST_CONTEXT_WINDOW * 100);
        assert!(limits.depth > 3);
        assert!(limits.stored_tree_blocks > LARGEST_TREE_STORED_TOKENS / SHIPPED_BLOCK_SIZE * 100);
        assert!(limits.eager_segments > DIURNAL_SEGMENTS * 4);
        assert!(limits.arrival_proposals > LARGEST_ARRIVAL_PROPOSALS * 1_000);
    }

    /// The refusal is what keeps an operator from believing they lowered a bound
    /// and silently getting the default instead, so it is asserted rather than
    /// assumed. `from_environment` is the uncached read, so the child needs no
    /// cache reset.
    #[test]
    fn a_malformed_override_is_refused_naming_the_variable() {
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_malformed_override_is_refused_naming_the_variable"
            ),
            &[(MAX_NODES_ENV, Some("not-a-number"))],
        ) {
            return;
        }
        let error = Limits::from_environment().expect_err("a malformed override is refused");
        assert!(
            error.to_string().contains(MAX_NODES_ENV),
            "the refusal names the variable: {error}"
        );
    }

    #[test]
    fn an_empty_override_uses_the_default_and_whitespace_is_trimmed() {
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_empty_override_uses_the_default_and_whitespace_is_trimmed"
            ),
            &[(MAX_NODES_ENV, Some("  "))],
        ) {
            return;
        }
        let limits = Limits::from_environment().expect("an empty override is not an error");
        assert_eq!(limits.max_nodes, Limits::default().max_nodes);
    }

    #[test]
    fn a_padded_override_is_trimmed_before_parsing() {
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_padded_override_is_trimmed_before_parsing"
            ),
            &[(MAX_NODES_ENV, Some(" 42 "))],
        ) {
            return;
        }
        let limits = Limits::from_environment().expect("a padded number is a whole number");
        assert_eq!(limits.max_nodes, 42);
    }

    #[test]
    fn an_unset_override_uses_the_default() {
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(module_path!(), "::an_unset_override_uses_the_default"),
            &[(MAX_NODES_ENV, None)],
        ) {
            return;
        }
        let limits = Limits::from_environment().expect("an unset override is not an error");
        assert_eq!(limits.max_nodes, Limits::default().max_nodes);
    }

    /// The cached accessor reads the environment once per process: an
    /// override changed after the first read does not move the bound, so the
    /// profile validation and the eager budget can never enforce different
    /// caps within one run. The uncached read in the same process sees the
    /// change, which proves the environment really moved.
    #[test]
    fn the_cached_limits_are_read_once_per_process() {
        if crate::graph::generated_agent::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::the_cached_limits_are_read_once_per_process"
            ),
            &[(MAX_NODES_ENV, Some("42"))],
        ) {
            return;
        }
        assert_eq!(limits().unwrap().max_nodes, 42);
        // SAFETY: this body runs only in the isolated child, which executes
        // exactly this one test on one thread (`--test-threads=1`), so no
        // other thread reads the environment concurrently.
        unsafe { std::env::set_var(MAX_NODES_ENV, "7") };
        assert_eq!(Limits::from_environment().unwrap().max_nodes, 7);
        assert_eq!(
            limits().unwrap().max_nodes,
            42,
            "a later override must not move the cached bound"
        );
    }
}
