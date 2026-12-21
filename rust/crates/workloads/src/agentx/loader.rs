// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WEKA trace → conversation reconstruction hub.
//!
//! This is the integrative layer that walks a conversation's turns through the
//! [`super::synth::ConversationReconstructor`], assembling per-turn
//! `raw_messages` + timing + prefix-cache tallies into
//! [`ReconstructedConversation`]s.
//!
//! One trace yields the root conversation from its top-level normal requests
//! (`source_kind = "weka_main"`) plus one conversation per detected flat worker
//! chain (`weka_flat`) and per active subagent chain (`weka_subagent`); turn
//! timestamps use the trace's raw (uncompressed) timeline. Idle caps apply
//! live during replay through `replay_gate.rs`, not during reconstruction. The token generator is injected via
//! [`super::synth::TokenSynth`] (a [`super::corpus::CorpusTokenSynth`] in
//! production; a stub in parity tests).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::graph::recorded_trace::weka_timestamps::{
    WekaNestedTimestampBasis, WekaTimestampResolution, WekaTimestampScan,
    canonicalize_subagent_inner_timestamps,
};

use crate::agentx::synth::{
    ChatMessage, ConversationReconstructor, ParentPrefix, ParentPrefixes, PrefixTooTruncated,
    TokenSynth, compute_asst_block_caps,
};

/// What produced a turn's new input (Python `TurnInputKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnInputKind {
    /// A human-paced input turn.
    UserInput,
    /// A machine-paced tool-result continuation.
    ToolResult,
}

impl TurnInputKind {
    /// Wire string (`user_input` / `tool_result`).
    pub fn as_str(self) -> &'static str {
        match self {
            TurnInputKind::UserInput => "user_input",
            TurnInputKind::ToolResult => "tool_result",
        }
    }
}

/// A normalized top-level request view (projection of `WekaNormalRequest` /
/// `WekaStreamingRequest`) carrying every field the loader loop reads.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalReq {
    /// Request timestamp in seconds from conversation start.
    pub t: f64,
    /// Server processing time in seconds.
    pub api_time: Option<f64>,
    /// Client delay in seconds before this request.
    pub think_time: Option<f64>,
    /// Model identifier.
    pub model: String,
    /// KV-cache block hash ids, shared by reference across the reconstruction
    /// plans, the metric pre-pass, and chain detection.
    pub hash_ids: Arc<[i128]>,
    /// Input token count.
    pub input_length: i64,
    /// Output token count.
    pub output_length: i64,
    /// Content-type annotations for input.
    pub input_types: Vec<String>,
    /// Stop reason: `""`, `"tool_use"`, `"end_turn"`.
    pub stop: String,
}

/// A parent turn's subagent spawn branch (surfaced from `agentx::subagent`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpawnBranch {
    /// Canonical source branch identifier shared by declaration and joins.
    pub branch_id: String,
    /// Ordinal in the source branch list: grouped subagents, then grouped flat chains.
    pub source_order: usize,
    /// Reconstructed child conversation session ids in this branch.
    pub child_session_ids: Vec<String>,
    /// True when no following parent request can join this branch.
    pub background: bool,
    /// True for a context-fork spawn; false for a fresh-context spawn.
    pub mode_fork: bool,
    /// Original recorded branch start, before runtime timing options are applied.
    pub start_timestamp_ms: Option<f64>,
    /// Whether the recorded branch starts before its declaring request returns.
    pub overlaps_parent_issue: bool,
}

/// A parent turn's join prerequisite: it waits for these children to terminate.
#[derive(Debug, Clone, PartialEq)]
pub struct JoinPrerequisite {
    /// Canonical source branch identifier resolved by this join.
    pub branch_id: String,
    /// Child conversation session ids that must reach terminal before dispatch.
    pub child_session_ids: Vec<String>,
}

/// One reconstructed turn (a projection of AIPerf `Turn` limited to the fields
/// the byte-exact raw export compares).
#[derive(Debug, Clone, PartialEq)]
pub struct ReconstructedTurn {
    /// Absolute timestamp in ms (None when delays are ignored).
    pub timestamp_ms: Option<f64>,
    /// Inter-turn delay in ms (None on turn 0 or when delays are ignored).
    pub delay_ms: Option<f64>,
    /// Server processing duration in ms.
    pub api_time_ms: Option<f64>,
    /// Originating trace id.
    pub source_trace_id: String,
    /// Outer index in the trace's request list.
    pub source_outer_idx: i64,
    /// Zero-based index within the nested source request list identified by
    /// `source_outer_idx` (Python `TurnMetadata.source_inner_idx`). Set only
    /// for `weka_subagent` turns, identifying which of a subagent's inner
    /// requests this turn reconstructs; `None` for `weka_main`/`weka_flat`.
    pub source_inner_idx: Option<i64>,
    /// Provenance tag (`weka_main` for the main conversation).
    pub source_kind: String,
    /// Mapped model name.
    pub model: String,
    /// Sendable `max_tokens` (recorded output, capped, floored at 1).
    pub max_tokens: i64,
    /// Delta-encoded chat messages for this turn.
    pub raw_messages: Vec<ChatMessage>,
    /// Whether this emission resets previously-sent context.
    pub reset_context: bool,
    /// Theoretical prefix-cache hit blocks.
    pub theoretical_prefix_cache_hit_blocks: i64,
    /// Theoretical prefix-cache total blocks.
    pub theoretical_prefix_cache_total_blocks: i64,
    /// Classified input kind (`None` for traces without an input-kind signal).
    pub input_kind: Option<TurnInputKind>,
    /// Subagent/flat-chain spawn branches emitted on this turn (parent spawn
    /// turns only). More than one entry lands here when multiple subagents or
    /// detected flat chains share this turn as their spawn point (e.g. "tiered
    /// siblings": several subagents spawned off the same parent turn).
    pub spawn_branch: Vec<SpawnBranch>,
    /// Join prerequisites gating this turn on subagent/flat-chain completion
    /// (parent join turns only; a `background` branch contributes none). More
    /// than one entry lands here when multiple branches join on this turn.
    pub join_prerequisite: Vec<JoinPrerequisite>,
}

/// A reconstructed conversation (projection of AIPerf `Conversation`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReconstructedConversation {
    /// Conversation / session id (the trace id for the main conversation, the
    /// child session id for a subagent/flat chain).
    pub session_id: String,
    /// Replay scope id (the root trace id).
    pub replay_scope_id: String,
    /// Parent conversation id (`None` for the main conversation).
    pub parent_conversation_id: Option<String>,
    /// Turns in order.
    pub turns: Vec<ReconstructedTurn>,
}

/// Classify what produced a turn's new input (Python `_classify_turn_input`).
pub fn classify_turn_input(req: &NormalReq, prev: Option<&NormalReq>) -> Option<TurnInputKind> {
    if !req.input_types.is_empty() {
        if req.input_types.iter().any(|t| t == "tool_result") {
            return Some(TurnInputKind::ToolResult);
        }
        return Some(TurnInputKind::UserInput);
    }
    if let Some(p) = prev
        && !p.stop.is_empty()
    {
        if p.stop == "tool_use" {
            return Some(TurnInputKind::ToolResult);
        }
        return Some(TurnInputKind::UserInput);
    }
    None
}

/// Per-turn server-processing duration in ms (Python `_api_time_ms`).
/// Missing/non-finite/negative → None (distinct from a recorded 0.0).
pub fn api_time_ms(api_time: Option<f64>) -> Option<f64> {
    match api_time {
        Some(d) if d.is_finite() => Some(d.max(0.0) * 1000.0),
        _ => None,
    }
}

/// Convert a start-to-start inter-request delay to end-to-start (Python
/// `_end_to_start_delay_ms`): subtract the previous request's server time,
/// floored at 0. `None` when there is no prior turn.
pub fn end_to_start_delay_ms(
    start_to_start_ms: Option<f64>,
    prev_api_seconds: Option<f64>,
) -> Option<f64> {
    let s2s = start_to_start_ms?;
    let api_ms = match prev_api_seconds {
        Some(a) if a.is_finite() => a * 1000.0,
        _ => 0.0,
    };
    Some((s2s - api_ms).max(0.0))
}

/// Request interval end in seconds (Python `_request_end_seconds`): missing,
/// negative, or non-finite durations become zero, so a bad recorded duration
/// never pushes the end before the start.
pub fn request_end_seconds(start_seconds: f64, api_time: Option<f64>) -> f64 {
    let duration = match api_time {
        Some(d) if d.is_finite() => d,
        _ => 0.0,
    };
    start_seconds + duration.max(0.0)
}

/// Clamp a delay to at most `cap_seconds * 1000` ms (Python `_clamp_delay_ms`).
/// Non-finite → None; negatives pass through; only the upper bound is enforced.
pub fn clamp_delay_ms(delay_ms: f64, cap_seconds: Option<f64>) -> Option<f64> {
    if !delay_ms.is_finite() {
        return None;
    }
    match cap_seconds {
        None => Some(delay_ms),
        Some(cap) => {
            let cap_ms = cap * 1000.0;
            Some(if delay_ms > cap_ms { cap_ms } else { delay_ms })
        }
    }
}

/// Resolve recorded `out` to a sendable `max_tokens` (Python `_cap_output`):
/// honor `max_osl`, upgrade a recorded 0 to 1.
pub fn cap_output(output_length: i64, max_osl: Option<i64>) -> i64 {
    let mut capped = output_length;
    if let Some(m) = max_osl
        && capped > m
    {
        capped = m;
    }
    if capped >= 1 { capped } else { 1 }
}

/// Options for main-conversation reconstruction.
#[derive(Debug, Clone)]
pub struct MainReconstructOptions {
    /// `--synthesis-max-osl` cap.
    pub max_osl: Option<i64>,
    /// Drop all timing (timestamp/delay/api_time set None).
    pub ignore_delays: bool,
    /// Use recorded `think_time` as the inter-turn delay when present.
    pub think_time_only: bool,
    /// Inter-turn delay cap in seconds.
    pub delay_cap_seconds: Option<f64>,
    /// Per-trace idle-gap cap in seconds (Python `trace_idle_gap_cap_seconds`).
    /// Reconstruction does not apply it: timestamps and t\* sampling remain
    /// unchanged. Enforcement belongs to the per-tree PROFILING runtime watchdog.
    pub idle_gap_cap_seconds: Option<f64>,
    /// Whether `turn_delta` emits tool-shaped messages.
    pub tool_shaped_messages: bool,
    /// Whether a forked child's turn 0 keeps the parent's message layout over
    /// the shared hash prefix (`AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES`,
    /// default true). False uses the flat system+user split.
    pub fork_parent_messages: bool,
}

impl Default for MainReconstructOptions {
    fn default() -> Self {
        Self {
            max_osl: None,
            ignore_delays: false,
            think_time_only: false,
            delay_cap_seconds: None,
            idle_gap_cap_seconds: None,
            tool_shaped_messages: false,
            // The oracle default is on; only an explicit opt-out restores the
            // flat turn-0 split.
            fork_parent_messages: true,
        }
    }
}

/// Set each child's fork source: the `(session_id, turn)` whose parent layout
/// its turn 0 inherits (Python `_assign_fork_sources`).
///
/// A flat chain or a subagent's inner chain forks from the request that chain
/// detection recorded. A subagent's main chain forks from the root turn that
/// spawns it. Every source is reconstructed before its child, so its segments
/// are captured when the child's turn 0 is built. A child with no source keeps
/// the flat turn-0 split.
fn assign_fork_sources(
    trace_id: &str,
    main_normals: &[(i64, NormalReq)],
    flat_plans: &[crate::agentx::plan::FlatChainPlan],
    children: &[crate::agentx::subagent::ChildPlan],
) -> HashMap<String, (String, i64)> {
    let mut by_outer: HashMap<i64, (String, i64)> = main_normals
        .iter()
        .enumerate()
        .map(|(k, (outer, _))| (*outer, (trace_id.to_string(), k as i64)))
        .collect();
    for flat in flat_plans {
        for (k, (outer, _)) in flat.requests.iter().enumerate() {
            by_outer.insert(*outer, (flat.session_id.clone(), k as i64));
        }
    }
    let mut by_inner: HashMap<(usize, i64), (String, i64)> = HashMap::new();
    for child in children {
        for (k, inner) in child.request_inner_indices.iter().enumerate() {
            by_inner.insert(
                (child.subagent_index, *inner as i64),
                (child.session_id.clone(), k as i64),
            );
        }
    }

    let mut sources: HashMap<String, (String, i64)> = HashMap::new();
    for flat in flat_plans {
        if let Some(outer) = flat.fork_outer_idx
            && let Some(source) = by_outer.get(&outer)
        {
            sources.insert(flat.session_id.clone(), source.clone());
        }
    }
    for child in children {
        if child.chain_index == 0 {
            let spawn_turn = main_normals
                .iter()
                .enumerate()
                .filter(|(_, (outer, _))| *outer < child.source_outer_idx)
                .map(|(k, _)| k as i64)
                .max();
            if let Some(turn) = spawn_turn {
                sources.insert(child.session_id.clone(), (trace_id.to_string(), turn));
            }
        } else if let Some(inner) = child.fork_inner_idx
            && let Some(source) = by_inner.get(&(child.subagent_index, inner))
        {
            sources.insert(child.session_id.clone(), source.clone());
        }
    }
    sources
}

/// Reconstruct one conversation (main or child) by driving the synth over its
/// requests. Shared by the main-conversation and subagent/flat-chain paths.
///
/// `requests` is `(source_outer_idx, request)`; the outer index is stamped on
/// each turn (per-request for the main conversation, the spawn-marker index for
/// a child). `metric_values` is the trace-wide prefix-cache map (keyed by
/// `(session_id, k)`). `synth` must already be scoped to the root trace id.
/// `inner_indices`, when given, is parallel to `requests` and stamps each
/// turn's `source_inner_idx` (Python `TurnMetadata.source_inner_idx`) — the
/// subagent child path passes the chain's `request_inner_indices`; the main
/// and flat-chain paths pass `None` since they have no nested request list.
///
/// `parent_prefix`, when given, is the fork source's captured layout for this
/// conversation's turn 0. `parent_prefixes`, when given, captures
/// this conversation's own turn layouts at the turns some child forks from.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_conversation(
    session_id: &str,
    replay_scope_id: &str,
    parent_conversation_id: Option<&str>,
    source_trace_id: &str,
    source_kind: &str,
    block_size: i64,
    init_tool_tokens: i64,
    init_system_tokens: i64,
    requests: &[(i64, NormalReq)],
    synth: &mut dyn TokenSynth,
    model_map: &HashMap<String, String>,
    metric_values: &HashMap<(String, i64), (i64, i64)>,
    opts: &MainReconstructOptions,
    inner_indices: Option<&[i64]>,
    parent_prefix: Option<&ParentPrefix>,
    mut parent_prefixes: Option<&mut ParentPrefixes>,
) -> Result<ReconstructedConversation, PrefixTooTruncated> {
    // Borrowed planner input: the pass-1 caps read the hash lists without
    // copying them.
    let cap_input: Vec<(&[i128], i64)> = requests
        .iter()
        .map(|(_, r)| (r.hash_ids.as_ref(), r.input_length))
        .collect();
    let mut turn_0_pullbacks: Vec<i64> = Vec::new();
    let asst_block_caps =
        compute_asst_block_caps(&cap_input, block_size, Some(&mut turn_0_pullbacks));

    let mut recon = ConversationReconstructor::new(block_size, opts.tool_shaped_messages);
    // The opt-out restores the flat turn-0 split byte-for-byte.
    let parent_prefix = parent_prefix.filter(|_| opts.fork_parent_messages);
    let mut turns: Vec<ReconstructedTurn> = Vec::with_capacity(requests.len());
    // Keep the conversation's metric key prefix explicit; each lookup still
    // clones it because the map uses owned String keys.
    let metric_session = session_id.to_string();

    for (k, (outer_idx, req)) in requests.iter().enumerate() {
        let seed = format!("{session_id}:turn_{k}:partial_tail");
        let prev = if k > 0 {
            Some(&requests[k - 1].1)
        } else {
            None
        };
        let input_kind = classify_turn_input(req, prev);
        let is_tool_result = input_kind == Some(TurnInputKind::ToolResult);

        if let Some(p) = prev {
            recon.advance_turn(
                synth,
                &p.hash_ids,
                p.input_length,
                p.output_length,
                &req.hash_ids,
                req.input_length,
                &seed,
                is_tool_result,
                asst_block_caps[k],
            );
        } else {
            recon.init_turn_0(
                synth,
                &req.hash_ids,
                req.input_length,
                init_tool_tokens,
                init_system_tokens,
                &seed,
                is_tool_result,
                parent_prefix,
                &turn_0_pullbacks,
            )?;
        }

        // Timing (no idle-gap warp in this path).
        let t_ms = req.t * 1000.0;
        let mut delay_ms: Option<f64> = match (prev, req.think_time) {
            (None, _) => None,
            (Some(_), Some(think_time)) if opts.think_time_only => Some(think_time * 1000.0),
            (Some(p), _) => end_to_start_delay_ms(Some(t_ms - p.t * 1000.0), p.api_time),
        };
        if let Some(d) = delay_ms {
            delay_ms = clamp_delay_ms(d, opts.delay_cap_seconds);
            // Only the parent path floors corrupt negative think times in
            // the oracle; subagent and flat-chain delays retain their sign.
            if source_kind == "weka_main" {
                delay_ms = delay_ms.map(|x| x.max(0.0));
            }
        }

        let delta = recon.turn_delta();
        // Capture this turn's layout for any child that forks from it. Doing it
        // after `turn_delta` keeps tool-result marks in the state they were
        // sent with (oracle `parent_prefix`).
        if let Some(prefixes) = parent_prefixes.as_deref_mut() {
            prefixes.capture(session_id, k as i64, &recon, &req.hash_ids);
        }
        let (hit, total) = metric_values
            .get(&(metric_session.clone(), k as i64))
            .copied()
            .unwrap_or((0, 0));

        turns.push(ReconstructedTurn {
            timestamp_ms: if opts.ignore_delays { None } else { Some(t_ms) },
            delay_ms: if opts.ignore_delays { None } else { delay_ms },
            api_time_ms: if opts.ignore_delays {
                None
            } else {
                api_time_ms(req.api_time)
            },
            source_trace_id: source_trace_id.to_string(),
            source_outer_idx: *outer_idx,
            source_inner_idx: inner_indices.map(|idx| idx[k]),
            source_kind: source_kind.to_string(),
            model: model_map
                .get(&req.model)
                .cloned()
                .unwrap_or(req.model.clone()),
            // Subagent-child turns are NOT subject to `--synthesis-max-osl`
            // (uncapped, only the >=1 floor
            // applies); parent and flat-chain turns honor the cap.
            max_tokens: if source_kind == "weka_subagent" {
                cap_output(req.output_length, None)
            } else {
                cap_output(req.output_length, opts.max_osl)
            },
            raw_messages: delta.delta_messages,
            reset_context: delta.reset_context,
            theoretical_prefix_cache_hit_blocks: hit,
            theoretical_prefix_cache_total_blocks: total,
            input_kind,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        });
    }

    Ok(ReconstructedConversation {
        session_id: session_id.to_string(),
        replay_scope_id: replay_scope_id.to_string(),
        parent_conversation_id: parent_conversation_id.map(str::to_string),
        turns,
    })
}

/// Detected spawn/join structure for one subagent entry, used to surface
/// [`SpawnBranch`]/[`JoinPrerequisite`] onto the root conversation's turns.
struct SubagentSpawn {
    subagent_index: usize,
    agent_id: String,
    /// Spawn timestamp in seconds (the subagent marker's `t`).
    spawn_t: f64,
    /// Child-tree completion timestamp in seconds.
    completion_t: f64,
    /// Original position of the subagent marker in the source request list.
    outer_index: i64,
    /// Reconstructed child conversation session ids for this branch.
    child_session_ids: Vec<String>,
}

fn branch_join_index(
    parents: &[(i64, NormalReq)],
    child_outer: i64,
    completion_seconds: f64,
) -> Option<usize> {
    // Match the oracle's one-microsecond tolerance in original seconds.
    parents
        .iter()
        .position(|(outer, request)| *outer > child_outer && request.t + 1e-6 >= completion_seconds)
}

fn finite_branch_start_ms(start_seconds: f64) -> Option<f64> {
    let start_ms = start_seconds * 1000.0;
    start_ms.is_finite().then_some(start_ms)
}

fn branch_overlaps_parent_issue(parent: &NormalReq, start_seconds: f64) -> bool {
    parent.t.is_finite()
        && start_seconds.is_finite()
        && parent.api_time.is_some_and(|duration| {
            duration.is_finite() && duration > 0.0 && start_seconds < parent.t + duration
        })
}

/// Convert a parsed `WekaTrace` into its reconstructed conversations: the root
/// `weka_main` conversation, one `weka_flat` conversation per detected flat
/// worker chain, and one `weka_subagent` child per active subagent chain (ports
/// `WekaTraceLoader.convert_to_conversations`).
///
/// `synth` must be freshly scoped to `trace_id` (its per-scope block cache is
/// shared across the trace's conversations under the `local` hash namespace).
/// Chain detection and per-turn timing both run on raw recorded timestamps; no
/// idle-gap compression is applied at load (see the note in the body).
pub fn convert_trace_to_conversations(
    trace_id: &str,
    trace: &crate::agentx::trace::WekaTrace,
    synth: &mut dyn TokenSynth,
    model_map: &HashMap<String, String>,
    cfg: &crate::agentx::config::WekaConfig,
    opts: &MainReconstructOptions,
) -> Result<Vec<ReconstructedConversation>, PrefixTooTruncated> {
    use crate::agentx::plan::{
        ParentPlan, build_shared_metric_values, detect_and_split_flat_chains_owned,
        dropped_subagent_indices,
    };
    use crate::agentx::subagent::expand_subagent_to_child_plans;
    use crate::agentx::trace::WekaRequest;

    let block_size = trace.block_size;

    // Split top-level requests into normals + subagents; expand each subagent.
    let mut normals: Vec<(i64, NormalReq)> = Vec::new();
    let mut subagent_outer_indices: Vec<i64> = Vec::new();
    let mut children: Vec<crate::agentx::subagent::ChildPlan> = Vec::new();
    // Per-subagent spawn/join structure, surfaced onto the root turns below.
    let mut spawns: Vec<SubagentSpawn> = Vec::new();
    for (outer_idx, req) in trace.requests.iter().enumerate() {
        let outer_idx = outer_idx as i64;
        match req {
            WekaRequest::Normal(n) => normals.push((outer_idx, normal_req_from_normal(n))),
            WekaRequest::Streaming(s) => normals.push((outer_idx, normal_req_from_streaming(s))),
            WekaRequest::Subagent(entry) => {
                let sa_index = subagent_outer_indices.len();
                subagent_outer_indices.push(outer_idx);
                let new_children = expand_subagent_to_child_plans(
                    trace_id, sa_index, outer_idx, entry, block_size, cfg,
                );
                // Child completion time: prefer the recorded subagent duration
                // (entry.t + duration_ms), else the last inner request's end
                // (Python `_sa_end_seconds`). A NaN/negative recorded duration
                // is floored at 0 so the end never precedes the spawn
                // timestamp -- otherwise it poisons the `parent.t >= sa_end`
                // join scan below.
                let completion_t = match entry.duration_ms {
                    Some(d) => {
                        let mut duration_s = (d as f64) / 1000.0;
                        if !duration_s.is_finite() || duration_s < 0.0 {
                            duration_s = 0.0;
                        }
                        entry.t + duration_s
                    }
                    None => new_children
                        .iter()
                        .flat_map(|c| c.requests.iter())
                        .map(|r| request_end_seconds(r.t, r.api_time))
                        .fold(entry.t, f64::max),
                };
                spawns.push(SubagentSpawn {
                    subagent_index: sa_index,
                    agent_id: entry.agent_id.clone(),
                    spawn_t: entry.t,
                    completion_t,
                    outer_index: outer_idx,
                    child_session_ids: new_children.iter().map(|c| c.session_id.clone()).collect(),
                });
                children.extend(new_children);
            }
        }
    }

    // Flat-chain splitting: partition the top-level requests into the main
    // chain + detected flat worker chains (only when enabled and >1 normal).
    // NOTE: this runs on RAW timestamps — the chain detection's extension/seam
    // logic keys on request `t`.
    // The requests are handed over by value: the splitter returns them unchanged
    // when it detects no worker chain, so neither path re-copies the full list.
    let (main_normals, flat_plans) = if cfg.split_flattened_agents && normals.len() > 1 {
        detect_and_split_flat_chains_owned(
            trace_id,
            normals,
            trace.tool_tokens,
            trace.system_tokens,
            block_size,
            cfg,
        )
    } else {
        (normals, Vec::new())
    };

    // Turn timestamps retain the raw recorded timeline; reconstruction does not
    // apply `opts.idle_gap_cap_seconds`. `trace_idle_gap_cap_seconds` is a profiling
    // per-tree runtime watchdog in `replay_gate.rs` and the replay driver, alongside
    // the per-turn `inter_turn_delay_cap_seconds` cap (AgentX 1.1
    // `sync/agentx-v1.1` at `0ed3616c`; upstream `80662af4f5` has no load-time
    // idle-gap compression). AgentPerf v2 uses different
    // load-time compression semantics and does not govern this trajectory path.

    let parent = ParentPlan {
        trace_id: trace_id.to_string(),
        normals: main_normals.clone(),
        subagent_outer_indices,
        block_size,
    };
    let dropped = dropped_subagent_indices(&parent);
    let metrics_by_trace =
        build_shared_metric_values(std::slice::from_ref(&parent), &children, &flat_plans);
    // Borrow the per-trace metric map instead of deep-cloning every key.
    let empty_metrics = HashMap::new();
    let metric_values = metrics_by_trace.get(trace_id).unwrap_or(&empty_metrics);

    // Fork-source assignment and parent-layout capture. Every
    // source is reconstructed before its child, so its segments are captured
    // when the child's turn 0 is built; a child with no source keeps the flat
    // turn-0 split.
    let fork_sources = assign_fork_sources(trace_id, &main_normals, &flat_plans, &children);
    let mut parent_prefixes =
        ParentPrefixes::from_sources(fork_sources.values().cloned().map(Some));

    let mut out: Vec<ReconstructedConversation> = Vec::new();
    // Root conversation.
    let mut root = reconstruct_conversation(
        trace_id,
        trace_id,
        None,
        trace_id,
        "weka_main",
        block_size,
        trace.tool_tokens,
        trace.system_tokens,
        &main_normals,
        synth,
        model_map,
        metric_values,
        opts,
        None,
        None,
        Some(&mut parent_prefixes),
    )?;

    // Source order determines declaration and join anchors even when recorded
    // timestamps are not monotonic. Shared anchors produce one branch.
    struct SubagentGroup {
        spawn_idx: usize,
        join_idx: Option<usize>,
        branch_id: String,
        start_seconds: f64,
        child_session_ids: Vec<String>,
    }
    let mut subagent_groups: Vec<SubagentGroup> = Vec::new();
    for spawn in &spawns {
        if dropped.contains(&spawn.subagent_index) || spawn.child_session_ids.is_empty() {
            continue;
        }
        let Some(spawn_idx) = main_normals
            .iter()
            .rposition(|(outer, _)| *outer < spawn.outer_index)
        else {
            continue;
        };
        let join_idx = branch_join_index(&main_normals, spawn.outer_index, spawn.completion_t);
        match subagent_groups
            .iter_mut()
            .find(|g| g.spawn_idx == spawn_idx && g.join_idx == join_idx)
        {
            Some(group) => {
                group.start_seconds = group.start_seconds.min(spawn.spawn_t);
                group
                    .child_session_ids
                    .extend(spawn.child_session_ids.iter().cloned());
            }
            None => subagent_groups.push(SubagentGroup {
                spawn_idx,
                join_idx,
                branch_id: format!("{trace_id}:spawn:{}", spawn.agent_id),
                start_seconds: spawn.spawn_t,
                child_session_ids: spawn.child_session_ids.clone(),
            }),
        }
    }
    // Flat chains keep the oracle's turn-zero fallback, but otherwise share
    // the same source-order anchors and multi-child grouping as subagents.
    let mut flat_groups: Vec<SubagentGroup> = Vec::new();
    for fp in &flat_plans {
        let Some((first_outer, first_req)) = fp.requests.first() else {
            continue;
        };
        if root.turns.is_empty() {
            continue;
        }
        let spawn_idx = main_normals
            .iter()
            .rposition(|(outer, _)| outer < first_outer)
            .unwrap_or(0);
        let fp_end = fp
            .requests
            .iter()
            .map(|(_, r)| request_end_seconds(r.t, r.api_time))
            .fold(f64::NEG_INFINITY, f64::max);
        let join_idx = branch_join_index(&main_normals, *first_outer, fp_end);
        match flat_groups
            .iter_mut()
            .find(|g| g.spawn_idx == spawn_idx && g.join_idx == join_idx)
        {
            Some(group) => {
                group.start_seconds = group.start_seconds.min(first_req.t);
                group.child_session_ids.push(fp.session_id.clone());
            }
            None => flat_groups.push(SubagentGroup {
                spawn_idx,
                join_idx,
                branch_id: format!("{trace_id}:flatspawn:{}", fp.chain_index),
                start_seconds: first_req.t,
                child_session_ids: vec![fp.session_id.clone()],
            }),
        }
    }
    for (source_order, group) in subagent_groups.into_iter().chain(flat_groups).enumerate() {
        root.turns[group.spawn_idx].spawn_branch.push(SpawnBranch {
            branch_id: group.branch_id.clone(),
            source_order,
            child_session_ids: group.child_session_ids.clone(),
            background: group.join_idx.is_none(),
            mode_fork: false,
            start_timestamp_ms: finite_branch_start_ms(group.start_seconds),
            overlaps_parent_issue: branch_overlaps_parent_issue(
                &main_normals[group.spawn_idx].1,
                group.start_seconds,
            ),
        });
        if let Some(join_idx) = group.join_idx {
            root.turns[join_idx]
                .join_prerequisite
                .push(JoinPrerequisite {
                    branch_id: group.branch_id,
                    child_session_ids: group.child_session_ids,
                });
        }
    }
    out.push(root);

    // Flat worker-chain conversations.
    for fp in &flat_plans {
        // Clone the (small) layout so the mutable capture borrow below does not
        // conflict with it.
        let parent_prefix = fork_sources
            .get(&fp.session_id)
            .and_then(|source| parent_prefixes.layouts.get(source))
            .cloned();
        out.push(reconstruct_conversation(
            &fp.session_id,
            trace_id,
            Some(trace_id),
            trace_id,
            "weka_flat",
            fp.block_size,
            fp.init_tool_tokens,
            fp.init_system_tokens,
            &fp.requests,
            synth,
            model_map,
            metric_values,
            opts,
            None,
            parent_prefix.as_ref(),
            Some(&mut parent_prefixes),
        )?);
    }

    // Active child conversations.
    for cp in &children {
        if dropped.contains(&cp.subagent_index) {
            continue;
        }
        let child_requests: Vec<(i64, NormalReq)> = cp
            .requests
            .iter()
            .cloned()
            .map(|r| (cp.source_outer_idx, r))
            .collect();
        let inner_indices: Vec<i64> = cp.request_inner_indices.iter().map(|&i| i as i64).collect();
        let parent_prefix = fork_sources
            .get(&cp.session_id)
            .and_then(|source| parent_prefixes.layouts.get(source))
            .cloned();
        out.push(reconstruct_conversation(
            &cp.session_id,
            &crate::agentx::replay_dependencies::weka_replay_dependency_scope(
                &cp.session_id,
                trace_id,
            ),
            Some(trace_id),
            trace_id,
            "weka_subagent",
            cp.block_size,
            cp.init_tool_tokens,
            cp.init_system_tokens,
            &child_requests,
            synth,
            model_map,
            metric_values,
            opts,
            Some(&inner_indices),
            parent_prefix.as_ref(),
            Some(&mut parent_prefixes),
        )?);
    }
    tracing::debug!(
        trace_id,
        main_turns = main_normals.len(),
        flat_chains = flat_plans.len(),
        children = children.len(),
        total_conversations = out.len(),
        "weka reconstruction breakdown"
    );
    Ok(out)
}

/// One trace's conversion result: its reconstructed conversations, or the
/// turn-0 prefix error.
pub type TraceConversions = Result<Vec<ReconstructedConversation>, PrefixTooTruncated>;

/// Reconstruct many traces **serially**, the reference ordering. `make_synth`
/// builds a fresh, trace-scoped [`TokenSynth`] for each `(trace_id, block_size)`.
pub fn convert_traces_serial<S, MK>(
    traces: &[(String, crate::agentx::trace::WekaTrace)],
    model_map: &HashMap<String, String>,
    cfg: &crate::agentx::config::WekaConfig,
    opts: &MainReconstructOptions,
    make_synth: MK,
) -> Vec<TraceConversions>
where
    S: TokenSynth,
    MK: Fn(&str, i64) -> S,
{
    traces
        .iter()
        .map(|(tid, trace)| {
            let mut synth = make_synth(tid, trace.block_size);
            convert_trace_to_conversations(tid, trace, &mut synth, model_map, cfg, opts)
        })
        .collect()
}

/// Reconstruct many traces **in parallel** over `rayon`. Each trace is
/// self-contained (own trace-scoped synth + hash namespace), so the output is
/// **byte-identical to `convert_traces_serial`** regardless of thread count.
pub fn convert_traces_parallel<S, MK>(
    traces: &[(String, crate::agentx::trace::WekaTrace)],
    model_map: &HashMap<String, String>,
    cfg: &crate::agentx::config::WekaConfig,
    opts: &MainReconstructOptions,
    make_synth: MK,
) -> Vec<TraceConversions>
where
    S: TokenSynth + Send,
    MK: Fn(&str, i64) -> S + Sync,
{
    use rayon::prelude::*;
    traces
        .par_iter()
        .map(|(tid, trace)| {
            let mut synth = make_synth(tid, trace.block_size);
            convert_trace_to_conversations(tid, trace, &mut synth, model_map, cfg, opts)
        })
        .collect()
}

/// Map trace-side model names to configured `endpoint.model_names` (Python
/// `_build_model_map`).
///
/// The trace's main model (first parent request, falling back to the first
/// subagent inner request) maps to `configured[0]`; other distinct trace models
/// map to `configured[1..]` in first-appearance order with modulo wrap. Empty
/// when `configured` is empty or no model is found.
pub fn build_model_map(
    trace: &crate::agentx::trace::WekaTrace,
    configured: &[String],
) -> HashMap<String, String> {
    use crate::agentx::trace::{WekaInnerRequest, WekaRequest};
    if configured.is_empty() {
        return HashMap::new();
    }

    let inner_model = |r: &WekaInnerRequest| match r {
        WekaInnerRequest::Normal(n) => n.model.clone(),
        WekaInnerRequest::Streaming(s) => s.model.clone(),
    };

    // Main model: first top-level normal/streaming, else first subagent inner.
    let mut main_model: Option<String> = None;
    for req in &trace.requests {
        match req {
            WekaRequest::Normal(n) => {
                main_model = Some(n.model.clone());
                break;
            }
            WekaRequest::Streaming(s) => {
                main_model = Some(s.model.clone());
                break;
            }
            WekaRequest::Subagent(_) => {}
        }
    }
    if main_model.is_none() {
        for req in &trace.requests {
            if let WekaRequest::Subagent(entry) = req
                && let Some(first) = entry.requests.first()
            {
                main_model = Some(inner_model(first));
                break;
            }
        }
    }
    let main_model = match main_model {
        Some(m) => m,
        None => return HashMap::new(),
    };

    let mut ordered: Vec<String> = vec![main_model.clone()];
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(main_model);
    let push = |m: String, ordered: &mut Vec<String>, seen: &mut HashSet<String>| {
        if seen.insert(m.clone()) {
            ordered.push(m);
        }
    };
    for req in &trace.requests {
        match req {
            WekaRequest::Normal(n) => push(n.model.clone(), &mut ordered, &mut seen),
            WekaRequest::Streaming(s) => push(s.model.clone(), &mut ordered, &mut seen),
            WekaRequest::Subagent(entry) => {
                for inner in &entry.requests {
                    push(inner_model(inner), &mut ordered, &mut seen);
                }
            }
        }
    }

    let n = configured.len();
    ordered
        .into_iter()
        .enumerate()
        .map(|(i, m)| (m, configured[i % n].clone()))
        .collect()
}

/// Peak requested context length across a trace's parent and subagent requests
/// (Python `_trace_peak_context_length`): `input + capped_output`. Parent turns
/// honor `max_osl`; subagent child turns use the uncapped recorded output.
pub fn trace_peak_context_length(
    trace: &crate::agentx::trace::WekaTrace,
    max_osl: Option<i64>,
) -> i64 {
    use crate::agentx::trace::{WekaInnerRequest, WekaRequest};
    let mut peak = 0i64;
    for req in &trace.requests {
        match req {
            WekaRequest::Normal(n) => {
                peak = peak.max(n.input_length + cap_output(n.output_length, max_osl));
            }
            WekaRequest::Streaming(s) => {
                peak = peak.max(s.input_length + cap_output(s.output_length, max_osl));
            }
            WekaRequest::Subagent(entry) => {
                for child in &entry.requests {
                    let (in_len, out_len) = match child {
                        WekaInnerRequest::Normal(n) => (n.input_length, n.output_length),
                        WekaInnerRequest::Streaming(s) => (s.input_length, s.output_length),
                    };
                    // Subagent children are NOT subject to max_osl (uncapped output).
                    peak = peak.max(in_len + cap_output(out_len, None));
                }
            }
        }
    }
    peak
}

/// Filter-then-cap selection over HF/loaded traces by peak context length
/// (Python `SemiAnalysisCCTracesWekaLoader._validate_rows` selection, delegating
/// to `filter_then_cap`). Drops traces whose peak context exceeds
/// `max_context_length` without consuming a slot, then keeps the first
/// `num_dataset_entries` eligible.
pub fn hf_select_traces(
    traces: Vec<(String, crate::agentx::trace::WekaTrace)>,
    num_dataset_entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
) -> (
    Vec<(String, crate::agentx::trace::WekaTrace)>,
    crate::agentx::selection::SelectionStats,
) {
    let candidates = traces.into_iter().map(|(id, trace)| {
        let peak = trace_peak_context_length(&trace, max_osl);
        ((id, trace), peak)
    });
    crate::agentx::selection::filter_then_cap(candidates, num_dataset_entries, max_context_length)
}

/// Parse raw WEKA documents, canonicalize subagent nested timestamps under the
/// corpus-wide basis policy, then apply AgentX's filter-then-cap and
/// duplicate-ID selection rules without routing cache-block hash IDs through
/// `serde_json::Value`.
///
/// The canonicalization runs over the full loaded corpus before selection,
/// matching the upstream `WekaTraceLoader.preflight_nested_timestamps`
/// preflight: one basis decision covers every trace, so selection can never
/// change the timeline of the kept traces.
pub fn load_weka_traces_from_documents(
    documents: Vec<Box<serde_json::value::RawValue>>,
    source_name: &str,
    num_dataset_entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
    nested_timestamp_basis: Option<WekaNestedTimestampBasis>,
) -> Result<
    (
        Vec<(String, crate::agentx::trace::WekaTrace)>,
        crate::agentx::selection::SelectionStats,
    ),
    String,
> {
    let traces: Vec<(String, crate::agentx::trace::WekaTrace)> = {
        use rayon::prelude::*;
        documents
            .into_par_iter()
            .enumerate()
            .map(|(index, document)| {
                crate::agentx::trace::WekaTrace::from_json_bytes(document.get().as_bytes())
                    .map(|trace| (trace.id.clone(), trace))
                    .map_err(|error| {
                        format!("row {index} of {source_name} failed WekaTrace validation: {error}")
                    })
            })
            .collect::<Result<_, _>>()?
    };
    finalize_loaded_weka_traces(
        traces,
        source_name,
        num_dataset_entries,
        max_context_length,
        max_osl,
        nested_timestamp_basis,
    )
}

/// Apply corpus-wide timestamp and selection policy after source-specific decoding.
pub(crate) fn finalize_loaded_weka_traces(
    mut traces: Vec<(String, crate::agentx::trace::WekaTrace)>,
    source_name: &str,
    num_dataset_entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
    nested_timestamp_basis: Option<WekaNestedTimestampBasis>,
) -> Result<
    (
        Vec<(String, crate::agentx::trace::WekaTrace)>,
        crate::agentx::selection::SelectionStats,
    ),
    String,
> {
    let resolution =
        canonicalize_nested_timestamps(&mut traces, source_name, nested_timestamp_basis)?;
    tracing::info!(
        basis = %resolution.basis.as_str(),
        reason = ?resolution.reason,
        "{}",
        resolution.summary_line()
    );
    if let Some(warning) = &resolution.warning {
        tracing::warn!("{warning}");
    }
    let (selected, stats) =
        hf_select_traces(traces, num_dataset_entries, max_context_length, max_osl);
    let mut seen_ids: HashSet<&str> = HashSet::new();
    for (id, _) in &selected {
        if !seen_ids.insert(id.as_str()) {
            return Err(format!(
                "duplicate trace id '{id}' in {source_name}: trace ids must be unique"
            ));
        }
    }
    if selected.is_empty() {
        return Err(crate::agentx::selection::no_eligible_traces_error(
            source_name,
            stats,
            num_dataset_entries,
            max_context_length,
        ));
    }
    Ok((selected, stats))
}

/// Resolve the corpus-wide nested timestamp basis over the full loaded corpus
/// and canonicalize every subagent child timestamp into root-trace absolute
/// time (upstream `WekaTraceLoader.preflight_nested_timestamps`, which scanned
/// and rewrote every loaded trace before selection).
///
/// The scan runs one level deep, matching the wire schema: `WekaInnerRequest`
/// cannot nest a further subagent. Every raw timestamp scalar is validated
/// (finite, non-negative, representable in milliseconds) before any rewrite,
/// and the basis decision never varies per request.
fn canonicalize_nested_timestamps(
    traces: &mut [(String, crate::agentx::trace::WekaTrace)],
    source_name: &str,
    basis: Option<WekaNestedTimestampBasis>,
) -> Result<WekaTimestampResolution, String> {
    use crate::agentx::trace::WekaRequest;
    let mut scan = WekaTimestampScan::new();
    for (id, trace) in traces.iter() {
        scan.note_trace();
        let location = weka_trace_location(id, source_name);
        for (outer_idx, request) in trace.requests.iter().enumerate() {
            match request {
                WekaRequest::Normal(n) => WekaTimestampScan::validate_timestamp(
                    n.t,
                    &location,
                    &format!("request[{outer_idx}].t"),
                ),
                WekaRequest::Streaming(s) => WekaTimestampScan::validate_timestamp(
                    s.t,
                    &location,
                    &format!("request[{outer_idx}].t"),
                ),
                WekaRequest::Subagent(entry) => scan.scan_subagent(
                    &location,
                    &entry.agent_id,
                    entry.t,
                    &inner_timestamps(&entry.requests),
                ),
            }
            .map_err(|error| error.to_string())?;
        }
    }
    let decision = scan.resolve(basis);
    let mut clamped_request_count = 0_usize;
    for (id, trace) in traces.iter_mut() {
        let location = weka_trace_location(id, source_name);
        for request in &mut trace.requests {
            let WekaRequest::Subagent(entry) = request else {
                continue;
            };
            let mut inner_ts = inner_timestamps(&entry.requests);
            clamped_request_count += canonicalize_subagent_inner_timestamps(
                decision.basis,
                &location,
                &entry.agent_id,
                entry.t,
                &mut inner_ts,
            )
            .map_err(|error| error.to_string())?;
            for (request, canonical_t) in entry.requests.iter_mut().zip(inner_ts) {
                match request {
                    crate::agentx::trace::WekaInnerRequest::Normal(n) => n.t = canonical_t,
                    crate::agentx::trace::WekaInnerRequest::Streaming(s) => s.t = canonical_t,
                }
            }
        }
    }
    Ok(decision.complete(&scan, clamped_request_count))
}

/// Upstream `_weka_trace_location`: `Trace '<id>'` plus the source when known.
fn weka_trace_location(trace_id: &str, source: &str) -> String {
    if source.is_empty() {
        format!("Trace '{trace_id}'")
    } else {
        format!("Trace '{trace_id}' in {source}")
    }
}

/// Inner request timestamps of one subagent marker, in authored order.
fn inner_timestamps(requests: &[crate::agentx::trace::WekaInnerRequest]) -> Vec<f64> {
    requests
        .iter()
        .map(|request| match request {
            crate::agentx::trace::WekaInnerRequest::Normal(n) => n.t,
            crate::agentx::trace::WekaInnerRequest::Streaming(s) => s.t,
        })
        .collect()
}

/// Build a [`NormalReq`] from a wire normal request.
pub fn normal_req_from_normal(n: &crate::agentx::trace::WekaNormalRequest) -> NormalReq {
    NormalReq {
        t: n.t,
        api_time: n.api_time,
        think_time: n.think_time,
        model: n.model.clone(),
        hash_ids: n.hash_ids.as_slice().into(),
        input_length: n.input_length,
        output_length: n.output_length,
        input_types: n.input_types.clone(),
        stop: n.stop.clone(),
    }
}

/// Build a [`NormalReq`] from a wire streaming request.
pub fn normal_req_from_streaming(s: &crate::agentx::trace::WekaStreamingRequest) -> NormalReq {
    NormalReq {
        t: s.t,
        api_time: s.api_time,
        think_time: s.think_time,
        model: s.model.clone(),
        hash_ids: s.hash_ids.as_slice().into(),
        input_length: s.input_length,
        output_length: s.output_length,
        input_types: s.input_types.clone(),
        stop: s.stop.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing_request(t: f64, api_time: Option<f64>) -> NormalReq {
        NormalReq {
            t,
            api_time,
            think_time: None,
            model: "m".into(),
            hash_ids: vec![].into(),
            input_length: 4,
            output_length: 4,
            input_types: vec![],
            stop: String::new(),
        }
    }

    fn assert_negative_think_time_delay(source_kind: &str, expected: f64) {
        let mut second = timing_request(1.0, Some(0.1));
        second.think_time = Some(-0.25);
        let requests = vec![(0, timing_request(0.0, Some(0.1))), (1, second)];
        for cap in [None, Some(0.1)] {
            let conversation = reconstruct_conversation(
                "t",
                "t",
                None,
                "t",
                source_kind,
                4,
                0,
                0,
                &requests,
                &mut StubSynth { bs: 4 },
                &HashMap::new(),
                &HashMap::new(),
                &MainReconstructOptions {
                    think_time_only: true,
                    delay_cap_seconds: cap,
                    ..Default::default()
                },
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(conversation.turns[0].delay_ms, None);
            assert_eq!(
                conversation.turns[1].delay_ms,
                Some(expected),
                "{source_kind}, cap={cap:?}"
            );
        }
    }

    #[test]
    fn oracle_subagent_negative_think_time_is_not_floored() {
        assert_negative_think_time_delay("weka_subagent", -250.0);
    }

    #[test]
    fn oracle_flat_negative_think_time_is_not_floored() {
        assert_negative_think_time_delay("weka_flat", -250.0);
    }

    #[test]
    fn oracle_parent_negative_think_time_remains_floored() {
        assert_negative_think_time_delay("weka_main", 0.0);
    }

    #[test]
    fn branch_join_uses_source_order_and_microsecond_tolerance() {
        let parents = vec![
            (0, timing_request(100.0, Some(1.0))),
            (2, timing_request(4.999_999_5, Some(1.0))),
            (4, timing_request(6.0, Some(1.0))),
        ];
        // The earlier source request at t=100 is not a following join.
        assert_eq!(branch_join_index(&parents, 1, 5.0), Some(1));
        assert_eq!(branch_join_index(&parents, 1, 5.000_002), Some(2));
        assert_eq!(branch_join_index(&parents, 4, 0.0), None);
    }

    #[test]
    fn branch_issue_overlap_requires_original_finite_positive_duration() {
        let parent = timing_request(2.0, Some(3.0));
        assert!(branch_overlaps_parent_issue(&parent, 4.0));
        assert!(!branch_overlaps_parent_issue(&parent, 5.0));
        assert!(!branch_overlaps_parent_issue(&parent, f64::NAN));
        for duration in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            assert!(!branch_overlaps_parent_issue(
                &timing_request(2.0, duration),
                2.0
            ));
        }
        assert_eq!(finite_branch_start_ms(1.25), Some(1250.0));
        assert_eq!(finite_branch_start_ms(f64::INFINITY), None);
        assert_eq!(finite_branch_start_ms(f64::MAX), None);
    }

    #[test]
    fn classify_prefers_input_types_then_prev_stop() {
        let user = NormalReq {
            t: 0.0,
            api_time: None,
            think_time: None,
            model: "m".into(),
            hash_ids: vec![].into(),
            input_length: 4,
            output_length: 4,
            input_types: vec!["text".into()],
            stop: String::new(),
        };
        assert_eq!(
            classify_turn_input(&user, None),
            Some(TurnInputKind::UserInput)
        );
        let tool = NormalReq {
            input_types: vec!["tool_result".into()],
            ..user.clone()
        };
        assert_eq!(
            classify_turn_input(&tool, None),
            Some(TurnInputKind::ToolResult)
        );
        let prev_tooluse = NormalReq {
            stop: "tool_use".into(),
            ..user.clone()
        };
        let bare = NormalReq {
            input_types: vec![],
            ..user.clone()
        };
        assert_eq!(
            classify_turn_input(&bare, Some(&prev_tooluse)),
            Some(TurnInputKind::ToolResult)
        );
        assert_eq!(classify_turn_input(&bare, None), None);
    }

    use crate::agentx::test_synth::StubSynth;

    /// Serialize `v` to a standalone raw JSON document, the shape
    /// [`load_weka_traces_from_documents`] consumes.
    fn raw(v: serde_json::Value) -> Box<serde_json::value::RawValue> {
        serde_json::value::to_raw_value(&v).expect("test fixture serializes")
    }

    #[test]
    fn typed_finalization_preserves_decoded_timing_bits_and_wide_hashes() {
        let mut trace = crate::agentx::trace::WekaTrace::from_json_bytes(
            br#"{"id":"typed","models":["m"],"block_size":4,"hash_id_scope":"local","requests":[{"type":"n","t":0,"model":"m","in":4,"out":1,"hash_ids":[170141183460469231731687303715884105727]}]}"#,
        )
        .unwrap();
        let bits = 0x4009_1cac_0831_26ea;
        let crate::agentx::trace::WekaRequest::Normal(request) = &mut trace.requests[0] else {
            panic!("expected a normal request");
        };
        request.t = f64::from_bits(bits);
        request.api_time = Some(f64::from_bits(bits));
        let (traces, _) = finalize_loaded_weka_traces(
            vec![(trace.id.clone(), trace)],
            "prepared source",
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let crate::agentx::trace::WekaRequest::Normal(request) = &traces[0].1.requests[0] else {
            panic!("expected a normal request");
        };
        assert_eq!(request.t.to_bits(), bits);
        assert_eq!(request.api_time.unwrap().to_bits(), bits);
        assert_eq!(request.hash_ids, [i128::MAX]);
    }

    #[test]
    fn hf_rows_parse_validate_select() {
        let row = |id: &str, in_len: i64, out_len: i64| {
            raw(serde_json::json!({
                "id": id, "models": ["m"], "block_size": 4, "hash_id_scope": "local",
                "requests": [{"t": 0.0, "type": "n", "model": "m", "in": in_len, "out": out_len, "hash_ids": [1]}]
            }))
        };
        let rows = vec![row("a", 100, 4), row("b", 900, 50), row("c", 200, 4)];
        // max_context 500 drops b (peak 950); cap 2 keeps a, c.
        let (kept, stats) = load_weka_traces_from_documents(
            rows,
            "semianalysis_cc_traces_weka_062126",
            Some(2),
            Some(500),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            kept.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert_eq!(stats.rejected_by_maxctx, 1);
        // Invalid row (unknown field) errors with dataset name context.
        let bad = vec![raw(serde_json::json!({"id": "x", "bogus": 1}))];
        let err = load_weka_traces_from_documents(bad, "ds", None, None, None, None).unwrap_err();
        assert!(err.contains("failed WekaTrace validation"));
    }

    #[test]
    fn hf_rows_preserve_wide_hash_ids_through_raw_document_round_trip() {
        let row: Box<serde_json::value::RawValue> = serde_json::from_str(
            r#"{"id":"wide","models":["m"],"block_size":4,"hash_id_scope":"local","requests":[{"type":"n","t":0.0,"model":"m","in":4,"out":4,"hash_ids":[9223372036854775808,170141183460469231731687303715884105727]}]}"#,
        )
        .expect("the fixture is valid JSON");

        let (traces, _) =
            load_weka_traces_from_documents(vec![row], "hf fixture", Some(1), None, None, None)
                .expect("wide hash ids must survive the raw-document handoff");
        let crate::agentx::trace::WekaRequest::Normal(request) = &traces[0].1.requests[0] else {
            panic!("expected a normal request");
        };
        assert_eq!(
            request.hash_ids,
            [9_223_372_036_854_775_808_i128, i128::MAX]
        );
    }

    /// A repeated trace id must error (Python `_load_all_traces`/
    /// `_validate_rows`), both with no selection constraints and with
    /// filter-then-cap active.
    #[test]
    fn hf_rows_reject_duplicate_trace_ids() {
        let row = |id: &str| {
            raw(serde_json::json!({
                "id": id, "models": ["m"], "block_size": 4, "hash_id_scope": "local",
                "requests": [{"t": 0.0, "type": "n", "model": "m", "in": 4, "out": 4, "hash_ids": [1]}]
            }))
        };
        // No constraints: _load_all_traces path.
        let rows = vec![row("a"), row("b"), row("a")];
        let err = load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap_err();
        assert!(err.contains("duplicate trace id 'a'"), "{err}");

        // With filter-then-cap active: _validate_rows path (dup among kept).
        let rows = vec![row("a"), row("b"), row("a")];
        let err =
            load_weka_traces_from_documents(rows, "ds", Some(10), None, None, None).unwrap_err();
        assert!(err.contains("duplicate trace id 'a'"), "{err}");
    }

    /// An empty selection must error unconditionally -- a zero-row corpus
    /// with no --max-context-length set must not silently return `Ok([])`.
    #[test]
    fn hf_rows_empty_selection_errors_even_without_maxctx() {
        let err =
            load_weka_traces_from_documents(vec![], "ds", None, None, None, None).unwrap_err();
        assert!(err.contains("No eligible traces in ds"), "{err}");
    }

    #[test]
    fn hf_rows_all_rejected_report_the_smallest_peak_context() {
        let row = |id: &str, input_tokens: i64, output_tokens: i64| {
            raw(serde_json::json!({
                "id": id,
                "models": ["m"],
                "block_size": 4,
                "hash_id_scope": "local",
                "requests": [{
                    "t": 0.0,
                    "type": "n",
                    "model": "m",
                    "in": input_tokens,
                    "out": output_tokens,
                    "hash_ids": [1]
                }]
            }))
        };
        let error = load_weka_traces_from_documents(
            vec![row("too-large", 900, 50), row("smaller", 100, 4)],
            "org/weka",
            None,
            Some(100),
            None,
            None,
        )
        .expect_err("every trace exceeds the configured context cap");

        assert!(error.contains("No eligible traces in org/weka"), "{error}");
        assert!(
            error.contains("Smallest trace requires 104 tokens; raise --max-context-length to at least that (e.g. --max-context-length 104) to admit any trace."),
            "{error}"
        );
    }

    /// One trace with a single top-level request and one subagent marker whose
    /// children carry the given raw nested timestamps.
    fn subagent_row(
        id: &str,
        marker_t: f64,
        agent_id: &str,
        inner_ts: &[f64],
    ) -> Box<serde_json::value::RawValue> {
        let inner: Vec<serde_json::Value> = inner_ts
            .iter()
            .enumerate()
            .map(|(index, t)| {
                serde_json::json!({
                    "t": t, "type": "n", "model": "m", "in": 4, "out": 4,
                    "hash_ids": [index + 2]
                })
            })
            .collect();
        raw(serde_json::json!({
            "id": id, "models": ["m"], "block_size": 4, "hash_id_scope": "local",
            "requests": [
                {"t": 0.0, "type": "n", "model": "m", "in": 4, "out": 4, "hash_ids": [1]},
                {
                    "t": marker_t, "type": "subagent", "agent_id": agent_id,
                    "subagent_type": "Explore", "status": "completed",
                    "requests": inner, "models": ["m"]
                }
            ]
        }))
    }

    /// Canonical nested timestamps of the subagent marker at `outer_idx` in the
    /// loaded trace `trace_id`.
    fn child_ts(
        traces: &[(String, crate::agentx::trace::WekaTrace)],
        trace_id: &str,
        outer_idx: usize,
    ) -> Vec<f64> {
        let (_, trace) = traces
            .iter()
            .find(|(id, _)| id == trace_id)
            .expect("trace present");
        let crate::agentx::trace::WekaRequest::Subagent(entry) = &trace.requests[outer_idx] else {
            panic!("expected a subagent marker");
        };
        entry
            .requests
            .iter()
            .map(|request| match request {
                crate::agentx::trace::WekaInnerRequest::Normal(n) => n.t,
                crate::agentx::trace::WekaInnerRequest::Streaming(s) => s.t,
            })
            .collect()
    }

    #[test]
    fn one_early_child_in_a_later_trace_shifts_every_child_corpus_wide() {
        // Trace "a" anchors absolute-looking (first inner == marker); trace "b"
        // has one child before its marker, so the auto heuristic selects
        // relative for the WHOLE corpus and shifts both traces' children.
        let rows = vec![
            subagent_row("a", 10.0, "sa", &[10.0, 12.0]),
            subagent_row("b", 20.0, "sb", &[0.5]),
        ];
        let (traces, _) =
            load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap();
        assert_eq!(child_ts(&traces, "a", 1), vec![20.0, 22.0]);
        assert_eq!(child_ts(&traces, "b", 1), vec![20.5]);
    }

    #[test]
    fn delayed_children_stay_put_under_auto_absolute() {
        let rows = vec![subagent_row("a", 10.0, "sa", &[10.5, 11.0])];
        let (traces, _) =
            load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap();
        assert_eq!(child_ts(&traces, "a", 1), vec![10.5, 11.0]);
    }

    #[test]
    fn explicit_absolute_rejects_a_pre_marker_child() {
        let rows = vec![subagent_row("x", 5.0, "c", &[1.0])];
        let error = load_weka_traces_from_documents(
            rows,
            "ds",
            None,
            None,
            None,
            Some(WekaNestedTimestampBasis::Absolute),
        )
        .unwrap_err();
        assert_eq!(
            error,
            "Trace 'x' in ds, subagent 'c': inner request[0] timestamp 1.0 precedes its marker timestamp 5.0 under the absolute timestamp basis"
        );
    }

    #[test]
    fn sub_microsecond_pre_marker_jitter_clamps_to_the_marker() {
        let rows = vec![subagent_row("x", 2.0, "c", &[2.0 - 5e-7])];
        let (traces, _) =
            load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap();
        assert_eq!(child_ts(&traces, "x", 1), vec![2.0]);
    }

    #[test]
    fn zero_marker_corpus_stays_absolute() {
        let rows = vec![subagent_row("x", 0.0, "c", &[0.5, 1.0])];
        let (traces, _) =
            load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap();
        assert_eq!(child_ts(&traces, "x", 1), vec![0.5, 1.0]);
    }

    #[test]
    fn negative_nested_timestamp_fails_closed_with_location() {
        // The byte-exact wire schema accepts any f64; the corpus preflight is
        // the fail-closed validation layer (upstream `_validate_weka_timestamp`).
        let rows = vec![subagent_row("x", 1.0, "a", &[-1.0])];
        let error =
            load_weka_traces_from_documents(rows, "ds", None, None, None, None).unwrap_err();
        assert_eq!(
            error,
            "Trace 'x' in ds: subagent 'a' inner request[0].t must be finite, non-negative, and representable in milliseconds, got -1.0"
        );
    }

    #[test]
    fn relative_shift_that_overflows_milliseconds_is_rejected() {
        let rows = vec![subagent_row("o", 1e305, "c", &[1e305])];
        let error = load_weka_traces_from_documents(
            rows,
            "ds",
            None,
            None,
            None,
            Some(WekaNestedTimestampBasis::Relative),
        )
        .unwrap_err();
        assert_eq!(
            error,
            "Trace 'o' in ds, subagent 'c': canonical inner request[0].t after adding marker 1e305 must be finite, non-negative, and representable in milliseconds, got 2e305"
        );
    }

    #[test]
    fn repeated_loading_of_one_source_is_a_fixed_point() {
        // Native preparation always re-reads the raw source, so every load
        // canonicalizes exactly once and lands on the same canonical corpus.
        let documents = || {
            vec![
                subagent_row("a", 10.0, "sa", &[10.0, 12.0]),
                subagent_row("b", 20.0, "sb", &[0.5]),
            ]
        };
        let (first, _) =
            load_weka_traces_from_documents(documents(), "ds", None, None, None, None).unwrap();
        let (second, _) =
            load_weka_traces_from_documents(documents(), "ds", None, None, None, None).unwrap();
        assert_eq!(child_ts(&first, "a", 1), child_ts(&second, "a", 1));
        assert_eq!(child_ts(&first, "b", 1), child_ts(&second, "b", 1));
        assert_eq!(child_ts(&first, "a", 1), vec![20.0, 22.0]);
    }

    #[test]
    fn hf_peak_context_and_selection() {
        use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest, WekaTrace};
        let mk = |id: &str, in_out: &[(i64, i64)]| {
            (
                id.to_string(),
                WekaTrace {
                    id: id.into(),
                    models: vec!["m".into()],
                    block_size: 4,
                    hash_id_scope: HashIdScope::Local,
                    tool_tokens: 0,
                    system_tokens: 0,
                    requests: in_out
                        .iter()
                        .map(|&(i, o)| {
                            WekaRequest::Normal(WekaNormalRequest {
                                t: 0.0,
                                model: "m".into(),
                                input_length: i,
                                output_length: o,
                                hash_ids: vec![1],
                                input_types: vec![],
                                output_types: vec![],
                                stop: String::new(),
                                api_time: None,
                                think_time: None,
                            })
                        })
                        .collect(),
                    totals: None,
                },
            )
        };
        // peak = max(input + capped_output). a: 100+4=104; b: 900+50=950; c: 200+4=204.
        let a = mk("a", &[(100, 4)]);
        assert_eq!(trace_peak_context_length(&a.1, None), 104);
        let traces = vec![a, mk("b", &[(900, 50)]), mk("c", &[(200, 4)])];
        // max_context 500 drops b; cap 2 keeps a, c.
        let (kept, stats) = hf_select_traces(traces, Some(2), Some(500), None);
        assert_eq!(
            kept.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert_eq!(stats.rejected_by_maxctx, 1);
        assert_eq!(stats.largest_observed, 950);
    }

    #[test]
    fn parallel_reconstruction_is_byte_identical_to_serial() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest, WekaTrace};

        let norm = |t: f64, hs: &[i128], in_len: i64| {
            WekaRequest::Normal(WekaNormalRequest {
                t,
                model: "m".into(),
                input_length: in_len,
                output_length: 4,
                hash_ids: hs.into(),
                input_types: vec![],
                output_types: vec![],
                stop: String::new(),
                api_time: Some(0.1),
                think_time: None,
            })
        };
        // Several distinct traces (varying turns/prefixes).
        let mut traces: Vec<(String, WekaTrace)> = Vec::new();
        for i in 0..8 {
            let base = (i as i128) * 100;
            traces.push((
                format!("trace_{i}"),
                WekaTrace {
                    id: format!("trace_{i}"),
                    models: vec!["m".into()],
                    block_size: 4,
                    hash_id_scope: HashIdScope::Local,
                    tool_tokens: 0,
                    system_tokens: 0,
                    requests: vec![
                        norm(0.0, &[base, base + 1, base + 2], 10),
                        norm(1.0, &[base, base + 1, base + 2, base + 3, base + 4], 20),
                        norm(2.0, &[base, base + 1, base + 9, base + 10, base + 11], 17),
                        norm(3.0, &[base, base + 1, base + 9, base + 10, base + 11], 17),
                    ],
                    totals: None,
                },
            ));
        }

        let make = |_tid: &str, bs: i64| StubSynth { bs };
        let cfg = WekaConfig::default();
        let opts = MainReconstructOptions::default();
        let serial = convert_traces_serial(&traces, &HashMap::new(), &cfg, &opts, make);
        let parallel = convert_traces_parallel(&traces, &HashMap::new(), &cfg, &opts, make);
        assert_eq!(
            serial, parallel,
            "parallel must be byte-identical to serial"
        );
        assert_eq!(serial.len(), 8);
        for trace in &serial {
            for conversation in trace.as_ref().unwrap() {
                assert_eq!(
                    conversation
                        .turns
                        .iter()
                        .map(|turn| turn.reset_context)
                        .collect::<Vec<_>>(),
                    [false, false, true, true],
                    "partial reuse appends, while a mid-segment cut and an unchanged retry reset"
                );
            }
        }
    }

    #[test]
    fn model_map_main_first_then_appearance_with_wrap() {
        use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest, WekaTrace};
        let norm = |model: &str| {
            WekaRequest::Normal(WekaNormalRequest {
                t: 0.0,
                model: model.into(),
                input_length: 4,
                output_length: 4,
                hash_ids: vec![1],
                input_types: vec![],
                output_types: vec![],
                stop: String::new(),
                api_time: None,
                think_time: None,
            })
        };
        let trace = WekaTrace {
            id: "t".into(),
            models: vec![],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![norm("opus"), norm("haiku"), norm("sonnet"), norm("opus")],
            totals: None,
        };
        // 3 distinct models, 2 configured -> wrap: opus->A, haiku->B, sonnet->A.
        let m = build_model_map(&trace, &["A".to_string(), "B".to_string()]);
        assert_eq!(m["opus"], "A");
        assert_eq!(m["haiku"], "B");
        assert_eq!(m["sonnet"], "A");
        // Empty configured -> identity (empty map).
        assert!(build_model_map(&trace, &[]).is_empty());
    }

    #[test]
    fn oracle_child_conversation_exports_its_agent_replay_scope() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                WekaRequest::Subagent(WekaSubagentEntry {
                    t: 1.0,
                    agent_id: "a1".into(),
                    subagent_type: "Explore".into(),
                    duration_ms: Some(500),
                    total_tokens: None,
                    tool_use_count: None,
                    status: "completed".into(),
                    requests: vec![WekaInnerRequest::Normal(norm(1.0, &[5, 6], 8))],
                    models: vec!["m".into()],
                    tool_tokens: 0,
                    system_tokens: 0,
                }),
                WekaRequest::Normal(norm(2.0, &[1, 2, 3], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig::default(),
            &MainReconstructOptions::default(),
        )
        .unwrap();
        // Root + one active subagent child.
        assert_eq!(convs.len(), 2);
        assert_eq!(convs[0].session_id, "t");
        assert_eq!(convs[0].parent_conversation_id, None);
        assert_eq!(convs[0].turns.len(), 2); // two top-level normals
        assert_eq!(convs[0].replay_scope_id, "t");
        assert_eq!(convs[1].session_id, "t::sa:a1");
        assert_eq!(convs[1].replay_scope_id, "t::sa:a1");
        let exported = crate::agentx::export::raw_export_records(&convs[1], None);
        assert_eq!(exported[0]["replay_scope_id"], "t::sa:a1");
        assert_eq!(convs[1].parent_conversation_id.as_deref(), Some("t"));
        assert_eq!(convs[1].turns[0].source_kind, "weka_subagent");
    }

    #[test]
    fn reconstruction_emits_spawn_and_join_metadata() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        // Parent turns at t=0 (spawn) and t=2 (join). Subagent "a" spawns at
        // t=0.5 with duration 1000ms -> completes at t=1.5. The join turn is the
        // first parent turn at/after 1.5s (t=2).
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                WekaRequest::Subagent(WekaSubagentEntry {
                    t: 0.5,
                    agent_id: "a".into(),
                    subagent_type: "Explore".into(),
                    duration_ms: Some(1000),
                    total_tokens: None,
                    tool_use_count: None,
                    status: "completed".into(),
                    requests: vec![WekaInnerRequest::Normal(norm(0.5, &[5, 6], 8))],
                    models: vec!["m".into()],
                    tool_tokens: 0,
                    system_tokens: 0,
                }),
                WekaRequest::Normal(norm(2.0, &[1, 2, 3], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        let spawn = root
            .turns
            .iter()
            .find_map(|t| t.spawn_branch.first())
            .unwrap();
        assert_eq!(spawn.child_session_ids, vec!["t::sa:a".to_string()]);
        assert!(!spawn.background);
        let join = root
            .turns
            .iter()
            .find_map(|t| t.join_prerequisite.first())
            .unwrap();
        assert_eq!(join.child_session_ids, vec!["t::sa:a".to_string()]);
        // The join turn is at/after the child's completion time (1.5s = 1500ms).
        let join_turn = root
            .turns
            .iter()
            .find(|t| !t.join_prerequisite.is_empty())
            .unwrap();
        assert!(join_turn.timestamp_ms.unwrap() >= 1500.0);
    }

    /// Two subagents landing on the same spawn/join turn (Python's "shared
    /// join group" case) must merge into one branch carrying both children,
    /// not two separate branches on the same turn.
    #[test]
    fn multiple_subagents_sharing_a_turn_merge_into_one_branch() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        let subagent = |t: f64, agent_id: &str, duration_ms: i64| {
            WekaRequest::Subagent(WekaSubagentEntry {
                t,
                agent_id: agent_id.into(),
                subagent_type: "Explore".into(),
                duration_ms: Some(duration_ms),
                total_tokens: None,
                tool_use_count: None,
                status: "completed".into(),
                requests: vec![WekaInnerRequest::Normal(norm(t, &[5, 6], 8))],
                models: vec!["m".into()],
                tool_tokens: 0,
                system_tokens: 0,
            })
        };
        // Both subagents spawn off parent turn 0 (t=0) and both complete before
        // parent turn 1 (t=6): A ends at t=4, B ends at t=5.
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                subagent(1.0, "a", 3000),
                subagent(2.0, "b", 3000),
                WekaRequest::Normal(norm(6.0, &[1, 2, 3], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        let spawn_turn = root
            .turns
            .iter()
            .find(|t| !t.spawn_branch.is_empty())
            .unwrap();
        // Python groups subagents sharing the same (preceding, join_turn) key
        // into ONE branch: both A and B spawn off
        // turn 0 and join at turn 1, so they merge into a single SpawnBranch/
        // JoinPrerequisite carrying both child session ids, not two separate
        // branches on the same turn.
        assert_eq!(
            spawn_turn.spawn_branch.len(),
            1,
            "shared (spawn, join) subagents merge into one branch"
        );
        assert_eq!(
            spawn_turn.spawn_branch[0].child_session_ids,
            vec!["t::sa:a".to_string(), "t::sa:b".to_string()],
            "both children retained in the merged branch"
        );
        assert_eq!(spawn_turn.spawn_branch[0].branch_id, "t:spawn:a");
        assert_eq!(spawn_turn.spawn_branch[0].source_order, 0);
        assert_eq!(spawn_turn.spawn_branch[0].start_timestamp_ms, Some(1000.0));
        assert!(!spawn_turn.spawn_branch[0].overlaps_parent_issue);
        let mut synth = StubSynth { bs: 4 };
        let without_delays = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions {
                ignore_delays: true,
                ..MainReconstructOptions::default()
            },
        )
        .unwrap();
        assert!(without_delays[0].turns[0].timestamp_ms.is_none());
        assert_eq!(
            without_delays[0].turns[0].spawn_branch,
            spawn_turn.spawn_branch
        );
        let mut out_of_order = trace.clone();
        if let WekaRequest::Normal(parent) = &mut out_of_order.requests[0] {
            parent.t = 100.0;
            parent.api_time = Some(10.0);
        }
        if let WekaRequest::Subagent(child) = &mut out_of_order.requests[1] {
            child.status = "async_launched".into();
        }
        let mut synth = StubSynth { bs: 4 };
        let reordered = convert_trace_to_conversations(
            "t",
            &out_of_order,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        assert_eq!(reordered[0].turns[0].spawn_branch.len(), 1);
        assert!(reordered[0].turns[0].spawn_branch[0].overlaps_parent_issue);
        assert!(!reordered[0].turns[0].spawn_branch[0].background);
        assert!(reordered[0].turns[0].join_prerequisite.is_empty());
        assert_eq!(reordered[0].turns[1].join_prerequisite.len(), 1);
        let join_turn = root
            .turns
            .iter()
            .find(|t| !t.join_prerequisite.is_empty())
            .unwrap();
        assert_eq!(
            join_turn.join_prerequisite.len(),
            1,
            "shared (spawn, join) subagents merge into one join prerequisite"
        );
        assert_eq!(
            join_turn.join_prerequisite[0].child_session_ids,
            vec!["t::sa:a".to_string(), "t::sa:b".to_string()],
            "both children retained in the merged join prerequisite"
        );
    }

    /// "Tiered siblings": two subagents
    /// spawn off the same parent turn but join at *different* later turns
    /// (A completes before parent turn 1, B keeps running through it and
    /// joins parent turn 2) -- they must stay in separate branches, not
    /// merge just because they share a spawn turn.
    #[test]
    fn tiered_siblings_with_different_join_turns_stay_separate() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        let subagent = |t: f64, agent_id: &str, duration_ms: i64| {
            WekaRequest::Subagent(WekaSubagentEntry {
                t,
                agent_id: agent_id.into(),
                subagent_type: "Explore".into(),
                duration_ms: Some(duration_ms),
                total_tokens: None,
                tool_use_count: None,
                status: "completed".into(),
                requests: vec![WekaInnerRequest::Normal(norm(t, &[5, 6], 8))],
                models: vec!["m".into()],
                tool_tokens: 0,
                system_tokens: 0,
            })
        };
        // A ends at t=4 (joins parent[1] @ t=6); B ends at t=9 (keeps running
        // through parent[1], joins parent[2] @ t=12).
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                subagent(1.0, "a", 3000),
                subagent(2.0, "b", 7000),
                WekaRequest::Normal(norm(6.0, &[1, 2, 3], 12)),
                WekaRequest::Normal(norm(12.0, &[1, 2, 3, 4], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        let spawn_turn = root
            .turns
            .iter()
            .find(|t| !t.spawn_branch.is_empty())
            .unwrap();
        assert_eq!(
            spawn_turn.spawn_branch.len(),
            2,
            "different join turns keep the branches separate"
        );
        let join_turns: Vec<usize> = root
            .turns
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.join_prerequisite.is_empty())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(join_turns.len(), 2, "A and B join at distinct turns");
    }

    /// A detected flat worker chain gets the same SPAWN/SPAWN_JOIN linkage a
    /// subagent gets: SPAWN off the last
    /// main turn preceding the chain, SPAWN_JOIN on the first later main turn
    /// at/after the chain's end.
    #[test]
    fn flat_chain_gets_spawn_join_metadata() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest, WekaTrace};
        let norm = |t: f64, hs: &[i128]| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: hs.len() as i64 * 4,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        // r1 diverges from the [1,2] chain; r2 extends the main chain further
        // -> r1 is split out as a detected flat worker chain (mirrors
        // plan::tests::flat_split_extracts_worker_chain).
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2])),
                WekaRequest::Normal(norm(1.0, &[1, 9])),
                WekaRequest::Normal(norm(2.0, &[1, 2, 3])),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: true,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let flat = convs
            .iter()
            .find(|c| c.session_id != "t")
            .expect("a flat worker chain was detected and reconstructed");
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        assert_eq!(
            root.turns.len(),
            2,
            "the diverging request left the main chain"
        );

        let spawn = root
            .turns
            .iter()
            .find_map(|t| t.spawn_branch.first())
            .expect("root carries a spawn branch for the flat chain");
        assert_eq!(spawn.child_session_ids, vec![flat.session_id.clone()]);
        assert!(!spawn.background);

        let join = root
            .turns
            .iter()
            .find_map(|t| t.join_prerequisite.first())
            .expect("root carries a join prerequisite for the flat chain");
        assert_eq!(join.child_session_ids, vec![flat.session_id.clone()]);

        // The flat declaration is on root turn zero, but source branch-list
        // order still places the later subagent group before the flat group.
        let mut mixed = trace.clone();
        mixed.requests.push(WekaRequest::Subagent(
            crate::agentx::trace::WekaSubagentEntry {
                t: 2.5,
                agent_id: "late".into(),
                subagent_type: "Explore".into(),
                duration_ms: Some(100),
                total_tokens: None,
                tool_use_count: None,
                status: "completed".into(),
                requests: vec![crate::agentx::trace::WekaInnerRequest::Normal(norm(
                    2.5,
                    &[5, 6],
                ))],
                models: vec!["m".into()],
                tool_tokens: 0,
                system_tokens: 0,
            },
        ));
        mixed
            .requests
            .push(WekaRequest::Normal(norm(4.0, &[1, 2, 3, 4])));
        let mut synth = StubSynth { bs: 4 };
        let mixed_convs = convert_trace_to_conversations(
            "t",
            &mixed,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: true,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let branches: Vec<_> = mixed_convs[0]
            .turns
            .iter()
            .flat_map(|turn| &turn.spawn_branch)
            .collect();
        assert_eq!(branches.len(), 2);
        assert!(branches[0].branch_id.contains(":flatspawn:"));
        assert_eq!(branches[0].source_order, 1);
        assert_eq!(branches[1].branch_id, "t:spawn:late");
        assert_eq!(branches[1].source_order, 0);

        // The oracle suppression applies uniformly to main, subagent, and
        // detected flat-chain turns, but does not erase their causal wiring.
        let mut synth = StubSynth { bs: 4 };
        let ignored = convert_trace_to_conversations(
            "t",
            &mixed,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: true,
                ..WekaConfig::default()
            },
            &MainReconstructOptions {
                ignore_delays: true,
                ..MainReconstructOptions::default()
            },
        )
        .unwrap();
        for kind in ["weka_main", "weka_subagent", "weka_flat"] {
            let conversation = ignored
                .iter()
                .find(|conversation| conversation.turns[0].source_kind == kind)
                .unwrap_or_else(|| panic!("missing {kind} conversation"));
            for turn in &conversation.turns {
                assert_eq!(turn.timestamp_ms, None, "{kind} timestamp");
                assert_eq!(turn.delay_ms, None, "{kind} delay");
                assert_eq!(turn.api_time_ms, None, "{kind} api_time");
            }
        }
        let wiring = |conversations: &[ReconstructedConversation]| {
            conversations
                .iter()
                .flat_map(|conversation| &conversation.turns)
                .map(|turn| (turn.spawn_branch.clone(), turn.join_prerequisite.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(wiring(&ignored), wiring(&mixed_convs));
    }

    /// Subagent-child turns carry `source_inner_idx` -- the zero-based index
    /// within the subagent's own inner request list (Python
    /// `TurnMetadata.source_inner_idx`, `cp.request_inner_indices[k]`).
    /// Main-conversation turns have no nested request
    /// list and must stay `None`.
    #[test]
    fn subagent_turns_carry_source_inner_idx() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        // Subagent "a" has three inner requests sharing one hash-id chain, so
        // chain detection keeps them together as inner indices 0, 1, 2.
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                WekaRequest::Subagent(WekaSubagentEntry {
                    t: 1.0,
                    agent_id: "a".into(),
                    subagent_type: "Explore".into(),
                    duration_ms: Some(3000),
                    total_tokens: None,
                    tool_use_count: None,
                    status: "completed".into(),
                    requests: vec![
                        WekaInnerRequest::Normal(norm(1.0, &[5, 6], 8)),
                        WekaInnerRequest::Normal(norm(1.5, &[5, 6, 7], 12)),
                        WekaInnerRequest::Normal(norm(2.0, &[5, 6, 7, 8], 16)),
                    ],
                    models: vec!["m".into()],
                    tool_tokens: 0,
                    system_tokens: 0,
                }),
                WekaRequest::Normal(norm(6.0, &[1, 2, 3], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        assert!(
            root.turns.iter().all(|t| t.source_inner_idx.is_none()),
            "main-conversation turns have no source_inner_idx"
        );
        let child = convs
            .iter()
            .find(|c| c.session_id != "t")
            .expect("subagent child conversation");
        let inner_idxs: Vec<Option<i64>> = child.turns.iter().map(|t| t.source_inner_idx).collect();
        assert_eq!(
            inner_idxs,
            vec![Some(0), Some(1), Some(2)],
            "each subagent turn stamps its own inner request index"
        );
    }

    /// A negative recorded subagent duration must not push the join scan's
    /// `sa_end` before the spawn timestamp (Python `_sa_end_seconds` floors at
    /// 0). A negative/non-finite `duration_ms` still yields a join gate at the
    /// spawn turn itself, not an unreachable time in the past.
    #[test]
    fn negative_subagent_duration_is_floored_at_spawn_time() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], in_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: in_len,
            output_length: 4,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(norm(0.0, &[1, 2], 8)),
                WekaRequest::Subagent(WekaSubagentEntry {
                    t: 1.0,
                    agent_id: "a".into(),
                    subagent_type: "Explore".into(),
                    // A negative duration must floor to 0, not push sa_end to
                    // t=-999 (which would make every later parent turn think
                    // the join is already satisfied at t=1, the spawn time).
                    duration_ms: Some(-999_000),
                    total_tokens: None,
                    tool_use_count: None,
                    status: "completed".into(),
                    requests: vec![WekaInnerRequest::Normal(norm(1.0, &[5, 6], 8))],
                    models: vec!["m".into()],
                    tool_tokens: 0,
                    system_tokens: 0,
                }),
                WekaRequest::Normal(norm(2.0, &[1, 2, 3], 12)),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        let join_turn = root
            .turns
            .iter()
            .find(|t| !t.join_prerequisite.is_empty())
            .unwrap();
        // Floored sa_end = entry.t (1.0s = 1000ms); the join gate lands on the
        // first turn at/after that, i.e. turn 0 (t=0ms) does not qualify but
        // turn 1 (t=2000ms) does -- never a phantom match before the spawn.
        assert!(join_turn.timestamp_ms.unwrap() >= 1000.0);
    }

    /// `--synthesis-max-osl` caps parent/main turns but must NOT cap
    /// subagent-child turns (the subagent
    /// path uses the uncapped `creq.output_length`, only floored at 1).
    #[test]
    fn synthesis_max_osl_does_not_cap_subagent_child_turns() {
        use crate::agentx::config::WekaConfig;
        use crate::agentx::trace::{
            HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry,
            WekaTrace,
        };
        let norm = |t: f64, hs: &[i128], out_len: i64| WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: 8,
            output_length: out_len,
            hash_ids: hs.into(),
            input_types: vec![],
            output_types: vec![],
            stop: String::new(),
            api_time: Some(0.1),
            think_time: None,
        };
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                // Parent turn recorded output 500, capped down to 100.
                WekaRequest::Normal(norm(0.0, &[1, 2], 500)),
                WekaRequest::Subagent(WekaSubagentEntry {
                    t: 1.0,
                    agent_id: "a".into(),
                    subagent_type: "Explore".into(),
                    duration_ms: Some(500),
                    total_tokens: None,
                    tool_use_count: None,
                    status: "completed".into(),
                    // Subagent child recorded output 500 -- must stay 500,
                    // NOT capped to 100.
                    requests: vec![WekaInnerRequest::Normal(norm(1.0, &[5, 6], 500))],
                    models: vec!["m".into()],
                    tool_tokens: 0,
                    system_tokens: 0,
                }),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        let opts = MainReconstructOptions {
            max_osl: Some(100),
            ..MainReconstructOptions::default()
        };
        let convs = convert_trace_to_conversations(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &opts,
        )
        .unwrap();
        let root = convs.iter().find(|c| c.session_id == "t").unwrap();
        assert_eq!(root.turns[0].max_tokens, 100, "parent turn is capped");
        let child = convs
            .iter()
            .find(|c| c.session_id != "t")
            .expect("subagent child conversation");
        assert_eq!(
            child.turns[0].max_tokens, 500,
            "subagent-child turn is NOT capped by --synthesis-max-osl"
        );
    }

    #[test]
    fn delay_and_cap_helpers() {
        // end-to-start subtracts prev api time (0.1s = 100ms) from the 1000ms gap.
        assert_eq!(end_to_start_delay_ms(Some(1000.0), Some(0.1)), Some(900.0));
        assert_eq!(end_to_start_delay_ms(None, Some(0.1)), None);
        assert_eq!(clamp_delay_ms(5000.0, Some(2.0)), Some(2000.0));
        assert_eq!(clamp_delay_ms(f64::NAN, None), None);
        assert_eq!(cap_output(0, None), 1);
        assert_eq!(cap_output(500, Some(100)), 100);
    }

    #[test]
    fn tool_shaped_messages_switch_changes_the_emitted_wire_shape() {
        use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest, WekaTrace};
        let norm = |t: f64, hs: &[i128], in_len: i64, input_types: Vec<String>| {
            WekaRequest::Normal(WekaNormalRequest {
                t,
                model: "m".into(),
                input_length: in_len,
                output_length: 4,
                hash_ids: hs.into(),
                input_types,
                output_types: vec![],
                stop: String::new(),
                api_time: Some(0.1),
                think_time: None,
            })
        };
        // Turn 1 is recorded as a tool-result continuation, so shaping has a
        // turn to shape.
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                norm(0.0, &[1, 2], 8, vec![]),
                // Two new blocks so the turn carries an assistant segment for
                // the tool mark to pair with; a single-block turn emits only
                // the user message and the mark demotes to plain.
                norm(1.0, &[1, 2, 3, 4], 16, vec!["tool_result".into()]),
            ],
            totals: None,
        };
        let reconstruct = |tool_shaped_messages: bool| {
            use crate::agentx::config::WekaConfig;
            let mut synth = StubSynth { bs: 4 };
            convert_trace_to_conversations(
                "t",
                &trace,
                &mut synth,
                &HashMap::new(),
                &WekaConfig::default(),
                &MainReconstructOptions {
                    tool_shaped_messages,
                    ..MainReconstructOptions::default()
                },
            )
            .unwrap()
        };

        let plain = reconstruct(false);
        let plain_tail = &plain[0].turns[1].raw_messages;
        assert!(
            plain_tail.iter().all(|message| message.role != "tool"),
            "the default keeps the byte-exact plain-user replay shape: {plain_tail:?}"
        );
        assert!(
            plain_tail
                .iter()
                .all(|message| message.tool_calls.is_none())
        );

        let shaped = reconstruct(true);
        let shaped_tail = &shaped[0].turns[1].raw_messages;
        let tool_message = shaped_tail
            .iter()
            .find(|message| message.role == "tool")
            .unwrap_or_else(|| {
                panic!("tool shaping must emit a role=tool message: {shaped_tail:?}")
            });
        assert_eq!(
            tool_message.content,
            plain_tail.last().unwrap().content,
            "shaping changes the wire role, not the recorded content bytes"
        );
        assert!(tool_message.tool_call_id.is_some());
        let call = shaped_tail
            .iter()
            .find_map(|message| message.tool_calls.as_ref())
            .unwrap_or_else(|| {
                panic!("the paired assistant must gain a tool_calls entry: {shaped_tail:?}")
            });
        assert_eq!(Some(call[0].id.clone()), tool_message.tool_call_id);
    }

    // ---- fork-source assignment and parent-layout capture ----
    //
    // Loader-level coverage checks which turn a child forks from and that its
    // source is captured before the child. Disabling fork messages selects a
    // flat turn-0 split.

    use crate::agentx::config::WekaConfig;
    use crate::agentx::trace::{
        HashIdScope, WekaInnerRequest, WekaNormalRequest, WekaRequest, WekaSubagentEntry, WekaTrace,
    };

    const TRACE_BS: i64 = 64;

    fn fork_req(
        t: f64,
        hash_ids: &[i128],
        api: f64,
        short: i64,
        tool_result: bool,
    ) -> WekaNormalRequest {
        WekaNormalRequest {
            t,
            model: "m".into(),
            input_length: hash_ids.len() as i64 * TRACE_BS - short,
            output_length: 40,
            hash_ids: hash_ids.to_vec(),
            input_types: if tool_result {
                vec!["tool_result".to_owned()]
            } else {
                Vec::new()
            },
            output_types: Vec::new(),
            stop: String::new(),
            api_time: Some(api),
            think_time: None,
        }
    }

    fn fork_blocks(n: usize, start: i128) -> Vec<i128> {
        (start..start + n as i128).collect()
    }

    fn fork_trace(id: &str, requests: Vec<WekaRequest>) -> WekaTrace {
        WekaTrace {
            id: id.into(),
            models: vec!["m".into()],
            block_size: TRACE_BS,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests,
            totals: None,
        }
    }

    fn fork_subagent(t: f64, requests: Vec<WekaInnerRequest>) -> WekaRequest {
        WekaRequest::Subagent(WekaSubagentEntry {
            t,
            agent_id: "a1".into(),
            subagent_type: "X".into(),
            duration_ms: Some(6000),
            total_tokens: Some(0),
            tool_use_count: Some(0),
            status: "completed".into(),
            requests,
            models: vec!["m".into()],
            tool_tokens: 0,
            system_tokens: 0,
        })
    }

    fn fork_convert(
        trace: &WekaTrace,
        fork_parent_messages: bool,
    ) -> Vec<ReconstructedConversation> {
        fork_convert_shaped(trace, fork_parent_messages, false)
    }

    fn fork_convert_shaped(
        trace: &WekaTrace,
        fork_parent_messages: bool,
        tool_shaped_messages: bool,
    ) -> Vec<ReconstructedConversation> {
        let mut synth = StubSynth { bs: TRACE_BS };
        convert_trace_to_conversations(
            &trace.id,
            trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig::default(),
            &MainReconstructOptions {
                fork_parent_messages,
                tool_shaped_messages,
                ..Default::default()
            },
        )
        .expect("convert trace")
    }

    fn fork_messages_at(conv: &ReconstructedConversation, k: usize) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        for turn in &conv.turns[..=k] {
            if turn.reset_context {
                messages.clear();
            }
            messages.extend(turn.raw_messages.iter().cloned());
        }
        messages
    }

    fn fork_message_tokens(messages: &[ChatMessage]) -> Vec<u32> {
        messages
            .iter()
            .flat_map(|message| {
                message
                    .content
                    .split_whitespace()
                    .map(|token| token.parse::<u32>().expect("stub token id"))
            })
            .collect()
    }

    fn fork_roles(messages: &[ChatMessage]) -> Vec<&str> {
        messages.iter().map(|m| m.role.as_str()).collect()
    }

    fn fork_normal(t: f64, hash_ids: &[i128]) -> NormalReq {
        NormalReq {
            t,
            api_time: Some(1.0),
            think_time: None,
            model: "m".into(),
            hash_ids: hash_ids.into(),
            input_length: hash_ids.len() as i64 * TRACE_BS,
            output_length: 40,
            input_types: Vec::new(),
            stop: String::new(),
        }
    }

    fn fork_child_plan(
        session_id: &str,
        source_outer_idx: i64,
        chain_index: usize,
        request_inner_indices: Vec<usize>,
        fork_inner_idx: Option<i64>,
    ) -> crate::agentx::subagent::ChildPlan {
        crate::agentx::subagent::ChildPlan {
            session_id: session_id.into(),
            parent_trace_id: "t".into(),
            subagent_index: 0,
            source_outer_idx,
            chain_index,
            requests: Vec::new(),
            request_inner_indices,
            block_size: TRACE_BS,
            init_tool_tokens: 0,
            init_system_tokens: 0,
            is_aux: false,
            fork_inner_idx,
        }
    }

    fn fork_flat_plan(
        session_id: &str,
        chain_index: usize,
        requests: Vec<(i64, NormalReq)>,
        fork_outer_idx: Option<i64>,
    ) -> crate::agentx::plan::FlatChainPlan {
        crate::agentx::plan::FlatChainPlan {
            session_id: session_id.into(),
            parent_trace_id: "t".into(),
            chain_index,
            requests,
            init_tool_tokens: 0,
            init_system_tokens: 0,
            fork_parent_chain: None,
            fork_depth: 0,
            fork_outer_idx,
            block_size: TRACE_BS,
            is_aux: false,
        }
    }

    #[test]
    fn assign_fork_sources_uses_the_last_main_turn_before_the_spawn() {
        let main_normals = vec![
            (0_i64, fork_normal(0.0, &[1])),
            (1, fork_normal(1.0, &[1, 2])),
            (3, fork_normal(10.0, &[1, 2, 3])),
        ];
        // The subagent marker sits at outer 2, so its main chain forks from main
        // turn 1 (outer 1), never the later outer 3.
        let children = vec![fork_child_plan("t::sa:a1", 2, 0, vec![0], None)];
        let sources = assign_fork_sources("t", &main_normals, &[], &children);
        assert_eq!(sources.get("t::sa:a1"), Some(&("t".to_owned(), 1)));

        // A subagent before every main turn has no spawn turn: no source, so its
        // turn 0 keeps the flat split.
        let children = vec![fork_child_plan("t::sa:a2", 0, 0, vec![0], None)];
        let sources = assign_fork_sources("t", &main_normals, &[], &children);
        assert_eq!(sources.get("t::sa:a2"), None);
    }

    #[test]
    fn assign_fork_sources_prefers_a_flat_chain_at_a_shared_outer_index() {
        // `by_outer` is updated from the flat plans after the main normals, so a
        // flat-chain request wins at a shared outer index (Python order).
        let main_normals = vec![(0_i64, fork_normal(0.0, &[1]))];
        let flat = vec![
            fork_flat_plan("t::fa:000", 0, vec![(0, fork_normal(0.0, &[1]))], None),
            fork_flat_plan(
                "t::fa:001",
                1,
                vec![(1, fork_normal(1.0, &[1, 2]))],
                Some(0),
            ),
        ];
        let sources = assign_fork_sources("t", &main_normals, &flat, &[]);
        assert_eq!(sources.get("t::fa:001"), Some(&("t::fa:000".to_owned(), 0)),);
    }

    #[test]
    fn assign_fork_sources_maps_a_subagent_inner_chain_to_its_parent_chain() {
        let main_normals = vec![(0_i64, fork_normal(0.0, &[1]))];
        // The main chain and the worker chain own disjoint inner indices, as
        // chain detection produces.
        let children = vec![
            fork_child_plan("t::sa:a1", 1, 0, vec![0, 1], None),
            fork_child_plan("t::sa:a1:fa:000", 1, 1, vec![2, 3], Some(1)),
        ];
        let sources = assign_fork_sources("t", &main_normals, &[], &children);
        assert_eq!(sources.get("t::sa:a1"), Some(&("t".to_owned(), 0)));
        assert_eq!(
            sources.get("t::sa:a1:fa:000"),
            Some(&("t::sa:a1".to_owned(), 1)),
        );
    }

    fn subagent_fork_trace() -> WekaTrace {
        let mut sa_base = fork_blocks(20, 0);
        sa_base.extend(fork_blocks(10, 100));
        fork_trace(
            "safork",
            vec![
                WekaRequest::Normal(fork_req(0.0, &fork_blocks(10, 0), 1.0, 0, false)),
                WekaRequest::Normal(fork_req(1.0, &fork_blocks(20, 0), 1.0, 0, false)),
                fork_subagent(
                    2.5,
                    vec![WekaInnerRequest::Normal(fork_req(
                        3.0, &sa_base, 1.0, 0, false,
                    ))],
                ),
                WekaRequest::Normal(fork_req(10.0, &fork_blocks(30, 0), 1.0, 0, false)),
            ],
        )
    }

    #[test]
    fn forked_subagent_turn_0_inherits_the_root_layout() {
        // The root is reconstructed before the child, so its turn 1 layout is
        // captured when the child's turn 0 is built.
        let trace = subagent_fork_trace();
        let convs = fork_convert(&trace, true);
        let by_sid: HashMap<&str, &ReconstructedConversation> =
            convs.iter().map(|c| (c.session_id.as_str(), c)).collect();
        let parent = fork_messages_at(by_sid["safork"], 1);
        let child = fork_messages_at(by_sid["safork::sa:a1"], 0);
        assert!(parent.len() > 1);
        assert_eq!(child[..parent.len()], parent[..]);
        assert_eq!(child.last().expect("child messages").role, "user");
        assert_eq!(fork_roles(&child), ["user", "assistant", "user", "user"]);
    }

    #[test]
    fn fork_parent_messages_off_restores_the_flat_turn_0_split() {
        let trace = subagent_fork_trace();
        let on = fork_convert(&trace, true);
        let off = fork_convert(&trace, false);
        let on_by: HashMap<&str, &ReconstructedConversation> =
            on.iter().map(|c| (c.session_id.as_str(), c)).collect();
        let off_by: HashMap<&str, &ReconstructedConversation> =
            off.iter().map(|c| (c.session_id.as_str(), c)).collect();
        let mut on_keys: Vec<&str> = on_by.keys().copied().collect();
        on_keys.sort_unstable();
        let mut off_keys: Vec<&str> = off_by.keys().copied().collect();
        off_keys.sort_unstable();
        assert_eq!(on_keys, off_keys);

        // The root conversation is not a fork child: the knob must not touch it.
        let on_root = on_by["safork"];
        let off_root = off_by["safork"];
        assert_eq!(on_root.turns.len(), off_root.turns.len());
        for (on_turn, off_turn) in on_root.turns.iter().zip(&off_root.turns) {
            assert_eq!(on_turn.raw_messages, off_turn.raw_messages);
            assert_eq!(on_turn.reset_context, off_turn.reset_context);
        }

        // The child's turn 0 uses the flat split: one user message containing
        // the whole recorded prompt, byte-identical to flat token assembly.
        let on_child = fork_messages_at(on_by["safork::sa:a1"], 0);
        let off_child = fork_messages_at(off_by["safork::sa:a1"], 0);
        assert!(on_child.len() > 1);
        assert_eq!(fork_roles(&off_child), ["user"]);
        let mut sa_base = fork_blocks(20, 0);
        sa_base.extend(fork_blocks(10, 100));
        let mut synth = StubSynth { bs: TRACE_BS };
        let flat_tokens = synth.decode_block_tokens(&sa_base);
        // Byte identity: the off path drops the parent layout and rebuilds the
        // flat turn-0 split, so the whole message (content included) equals one
        // built directly from the flat token assembly.
        let expected = ChatMessage {
            authored_tokens: Some(flat_tokens.len()),
            ..ChatMessage::plain("user", synth.decode_tokens_to_text(&flat_tokens))
        };
        assert_eq!(off_child, vec![expected]);
        assert_eq!(
            fork_message_tokens(&off_child),
            fork_message_tokens(&on_child)
        );
    }

    fn flat_fork_trace() -> WekaTrace {
        let mut branch20 = fork_blocks(20, 0);
        branch20.extend(fork_blocks(10, 100));
        let mut branch40 = fork_blocks(20, 0);
        branch40.extend(fork_blocks(20, 100));
        fork_trace(
            "fork",
            vec![
                WekaRequest::Normal(fork_req(0.0, &fork_blocks(10, 0), 1.0, 0, false)),
                WekaRequest::Normal(fork_req(2.0, &fork_blocks(20, 0), 5.0, 0, false)),
                WekaRequest::Normal(fork_req(3.0, &branch20, 1.0, 0, false)),
                WekaRequest::Normal(fork_req(8.0, &fork_blocks(30, 0), 1.0, 0, false)),
                WekaRequest::Normal(fork_req(10.0, &branch40, 1.0, 0, false)),
                WekaRequest::Normal(fork_req(12.0, &fork_blocks(40, 0), 1.0, 0, false)),
            ],
        )
    }

    #[test]
    fn forked_flat_chain_turn_0_inherits_the_root_layout() {
        // Flat chains are reconstructed after the root, so the root turn they
        // fork from is captured before the child's turn 0.
        let trace = flat_fork_trace();
        let convs = fork_convert(&trace, true);
        let by_sid: HashMap<&str, &ReconstructedConversation> =
            convs.iter().map(|c| (c.session_id.as_str(), c)).collect();
        let child = by_sid.get("fork::fa:000").expect("flat chain child");
        let parent = fork_messages_at(by_sid["fork"], 1);
        let child_messages = fork_messages_at(child, 0);
        assert!(parent.len() > 1);
        assert_eq!(child_messages[..parent.len()], parent[..]);
        assert_eq!(child_messages.last().expect("child messages").role, "user");
    }

    // ---- random-trace on/off token-equality property ----
    //
    // Every turn of every session sends the same tokens with fork messages
    // enabled or disabled, and every turn 0 sends exactly its recorded `in`.

    /// Deterministic SplitMix64 so the trace shapes are reproducible without a
    /// dependency; the property does not depend on the oracle's exact RNG.
    struct ForkRng(u64);

    impl ForkRng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF_CAFE_F00D)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Inclusive integer range.
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            debug_assert!(lo <= hi);
            lo + (self.next_u64() % (hi - lo + 1) as u64) as i64
        }

        fn chance(&mut self, percent: u64) -> bool {
            self.next_u64() % 100 < percent
        }
    }

    /// `0` (whole blocks), a partial tail, or a negative value so `in` runs
    /// past the recorded hash blocks (missing blocks).
    fn random_short(rng: &mut ForkRng) -> i64 {
        match rng.range(0, 2) {
            0 => 0,
            1 => rng.range(1, TRACE_BS - 1),
            _ => -rng.range(1, 3 * TRACE_BS),
        }
    }

    /// Growing root requests, flat branches off them, and maybe a subagent,
    /// with random partial last blocks, missing blocks and tool results.
    fn random_fork_trace(seed: u64) -> WekaTrace {
        let mut rng = ForkRng::new(seed);
        let mut main = fork_blocks(rng.range(2, 10) as usize, 0);
        let mut reqs = vec![WekaRequest::Normal(fork_req(
            0.0,
            &main,
            1.0,
            random_short(&mut rng),
            false,
        ))];
        let mut t = 1.0_f64;
        for i in 0..rng.range(2, 4) {
            // A branch cut here ends with the next request's 1-block assistant.
            let after_assistant = main.len() + 1;
            main.extend(fork_blocks(
                rng.range(2, 10) as usize,
                (1000 * (i + 1)) as i128,
            ));
            reqs.push(WekaRequest::Normal(fork_req(
                t,
                &main,
                5.0,
                random_short(&mut rng),
                rng.chance(30),
            )));
            if rng.chance(70) {
                let base = if rng.chance(50) {
                    main.clone()
                } else {
                    main[..after_assistant].to_vec()
                };
                let mut branch = base;
                branch.extend(fork_blocks(
                    rng.range(1, 10) as usize,
                    (50_000 + 1000 * i) as i128,
                ));
                reqs.push(WekaRequest::Normal(fork_req(
                    t + 1.0,
                    &branch,
                    1.0,
                    random_short(&mut rng),
                    rng.chance(50),
                )));
                let mut extended = branch.clone();
                extended.extend(fork_blocks(
                    rng.range(1, 5) as usize,
                    (60_000 + 1000 * i) as i128,
                ));
                reqs.push(WekaRequest::Normal(fork_req(
                    t + 6.0,
                    &extended,
                    1.0,
                    random_short(&mut rng),
                    false,
                )));
            }
            t += 7.0;
        }
        if rng.chance(50) {
            let mut sa = main.clone();
            sa.extend(fork_blocks(rng.range(1, 10) as usize, 90_000));
            let mut sa_more = sa.clone();
            sa_more.extend(fork_blocks(5, 91_000));
            reqs.push(fork_subagent(
                t + 0.5,
                vec![
                    WekaInnerRequest::Normal(fork_req(
                        t + 1.0,
                        &sa,
                        1.0,
                        random_short(&mut rng),
                        false,
                    )),
                    WekaInnerRequest::Normal(fork_req(
                        t + 3.0,
                        &sa_more,
                        1.0,
                        random_short(&mut rng),
                        false,
                    )),
                ],
            ));
        }
        fork_trace(&format!("rand{seed}"), reqs)
    }

    /// The recorded `in` of a conversation's turn 0.
    fn fork_recorded_in(trace: &WekaTrace, conv: &ReconstructedConversation) -> i64 {
        let turn = &conv.turns[0];
        let req = &trace.requests[turn.source_outer_idx as usize];
        if let Some(inner) = turn.source_inner_idx {
            match req {
                WekaRequest::Subagent(entry) => match &entry.requests[inner as usize] {
                    WekaInnerRequest::Normal(n) => n.input_length,
                    WekaInnerRequest::Streaming(_) => {
                        panic!("random trace has no streaming inner request")
                    }
                },
                _ => panic!("inner index on a non-subagent request"),
            }
        } else {
            match req {
                WekaRequest::Normal(n) => n.input_length,
                WekaRequest::Streaming(_) => panic!("random trace has no streaming request"),
                WekaRequest::Subagent(_) => panic!("a child turn 0 must not be a spawn marker"),
            }
        }
    }

    #[test]
    fn random_traces_tokens_unchanged_by_fork_messages() {
        for tool_shaped in [false, true] {
            let mut forks = 0usize;
            let mut missing = 0usize;
            let mut tool_tails = 0usize;
            for seed in 0..40u64 {
                let trace = random_fork_trace(seed);
                missing += trace.requests.iter().any(|r| match r {
                    WekaRequest::Normal(n) => (n.hash_ids.len() as i64) < n.input_length / TRACE_BS,
                    _ => false,
                }) as usize;
                let flat = fork_convert_shaped(&trace, false, tool_shaped);
                let forked = fork_convert_shaped(&trace, true, tool_shaped);
                let flat_by: HashMap<&str, &ReconstructedConversation> =
                    flat.iter().map(|c| (c.session_id.as_str(), c)).collect();
                let forked_by: HashMap<&str, &ReconstructedConversation> =
                    forked.iter().map(|c| (c.session_id.as_str(), c)).collect();
                let mut forked_keys: Vec<&str> = forked_by.keys().copied().collect();
                forked_keys.sort_unstable();
                let mut flat_keys: Vec<&str> = flat_by.keys().copied().collect();
                flat_keys.sort_unstable();
                assert_eq!(forked_keys, flat_keys, "seed {seed}");
                for (sid, conv) in &forked_by {
                    let flat_conv = flat_by[sid];
                    assert_eq!(conv.turns.len(), flat_conv.turns.len(), "seed {seed} {sid}");
                    for k in 0..conv.turns.len() {
                        assert_eq!(
                            fork_message_tokens(&fork_messages_at(conv, k)),
                            fork_message_tokens(&fork_messages_at(flat_conv, k)),
                            "seed {seed} session {sid} turn {k}",
                        );
                    }
                    let turn_0 = fork_messages_at(conv, 0);
                    assert_eq!(
                        fork_message_tokens(&turn_0).len() as i64,
                        fork_recorded_in(&trace, conv),
                        "seed {seed} session {sid} recorded in",
                    );
                    if turn_0.len() > fork_messages_at(flat_conv, 0).len() {
                        forks += 1;
                    }
                    if turn_0.last().is_some_and(|m| m.role == "tool") {
                        tool_tails += 1;
                    }
                }
            }
            assert!(forks > 10, "tool_shaped={tool_shaped} forks={forks}");
            assert!(missing > 10, "tool_shaped={tool_shaped} missing={missing}");
            assert_eq!(
                tool_tails > 0,
                tool_shaped,
                "tool_shaped={tool_shaped} tool_tails={tool_tails}",
            );
        }
    }

    /// The parent's last request renders more tokens than it recorded; the
    /// subagent child extends it.
    fn overhang_fork_trace() -> WekaTrace {
        let mut cut = fork_blocks(15, 0);
        cut.push(900);
        let mut parent = cut.clone();
        parent.extend(fork_blocks(10, 910));
        let mut child = parent.clone();
        child.extend(fork_blocks(10, 1000));
        fork_trace(
            "overhang",
            vec![
                WekaRequest::Normal(fork_req(0.0, &fork_blocks(10, 0), 1.0, 20, false)),
                WekaRequest::Normal(fork_req(2.0, &fork_blocks(20, 0), 1.0, 10, false)),
                WekaRequest::Normal(fork_req(8.0, &cut, 5.0, 0, false)),
                WekaRequest::Normal(fork_req(14.0, &parent, 5.0, 0, false)),
                fork_subagent(
                    15.0,
                    vec![WekaInnerRequest::Normal(fork_req(
                        16.0, &child, 1.0, 0, false,
                    ))],
                ),
            ],
        )
    }

    /// The parent's first message holds 9 blocks and a 44-token tail; the
    /// child shares hash 9 as a full block and ends with a 1-token tail.
    fn filler_fork_trace() -> WekaTrace {
        let mut branch20 = fork_blocks(20, 0);
        branch20.extend(fork_blocks(5, 100));
        let mut branch40 = fork_blocks(20, 0);
        branch40.extend(fork_blocks(10, 100));
        fork_trace(
            "filler",
            vec![
                WekaRequest::Normal(fork_req(0.0, &fork_blocks(10, 0), 1.0, 20, false)),
                WekaRequest::Normal(fork_req(2.0, &fork_blocks(20, 0), 5.0, 10, false)),
                WekaRequest::Normal(fork_req(3.0, &branch20, 1.0, 63, false)),
                WekaRequest::Normal(fork_req(8.0, &fork_blocks(30, 0), 1.0, 0, false)),
                WekaRequest::Normal(fork_req(10.0, &branch40, 1.0, 0, false)),
                WekaRequest::Normal(fork_req(12.0, &fork_blocks(40, 0), 1.0, 0, false)),
            ],
        )
    }

    #[test]
    fn child_turn_0_tokens_unchanged_by_fork_messages() {
        // A parent overhang (rendered tokens past the recorded hash blocks) and
        // a partial-block filler tail must not change the child's turn-0 tokens
        // when the knob is on.
        for (trace, child_sid, recorded) in [
            (overhang_fork_trace(), "overhang::sa:a1", 36 * TRACE_BS),
            (filler_fork_trace(), "filler::fa:000", 24 * TRACE_BS + 1),
        ] {
            let flat = fork_convert(&trace, false);
            let forked = fork_convert(&trace, true);
            let flat_by: HashMap<&str, &ReconstructedConversation> =
                flat.iter().map(|c| (c.session_id.as_str(), c)).collect();
            let forked_by: HashMap<&str, &ReconstructedConversation> =
                forked.iter().map(|c| (c.session_id.as_str(), c)).collect();
            let flat_turn_0 = fork_messages_at(flat_by[child_sid], 0);
            let forked_turn_0 = fork_messages_at(forked_by[child_sid], 0);
            assert!(forked_turn_0.len() > 1, "{child_sid}");
            assert_eq!(
                fork_message_tokens(&forked_turn_0),
                fork_message_tokens(&flat_turn_0),
                "{child_sid}",
            );
            assert_eq!(
                fork_message_tokens(&forked_turn_0).len() as i64,
                recorded,
                "{child_sid}",
            );
        }
    }

    #[test]
    fn empty_parent_turns_do_not_break_forking() {
        // Zero-input root turns have no segments to inherit; the child keeps
        // the flat split on both paths.
        let trace = fork_trace(
            "empty",
            vec![
                WekaRequest::Normal(fork_req(0.0, &[], 1.0, 0, false)),
                WekaRequest::Normal(fork_req(1.0, &[], 1.0, 0, false)),
                fork_subagent(
                    2.0,
                    vec![WekaInnerRequest::Normal(fork_req(
                        3.0,
                        &fork_blocks(5, 0),
                        1.0,
                        0,
                        false,
                    ))],
                ),
            ],
        );
        let convs = fork_convert(&trace, true);
        let child = convs
            .iter()
            .find(|c| c.session_id == "empty::sa:a1")
            .expect("subagent child");
        assert_eq!(fork_roles(&fork_messages_at(child, 0)), ["user"]);
    }
}
