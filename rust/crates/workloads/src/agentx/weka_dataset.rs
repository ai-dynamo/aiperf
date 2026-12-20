// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Borrowed canonical WEKA trajectory selection, without sampled source copies.

use crate::agentx::loader::ReconstructedConversation;
use crate::agentx::loop_layout::{LoopLayout, LoopLayoutError};
use crate::agentx::scenario::LoopRules;
use crate::agentx::trajectory_snapshot::{
    CanonicalTraceIndex, LaneSnapshot, SnapshotError, legacy_start_is_sendable,
};
use crate::agentx::trajectory_source::{
    WrapPolicyError, legacy_pick_start_turn, legacy_start_turn_candidates, seed_for_trace_lane,
    timestamped_t_star_ms, validate_dataset_wrap_policy,
};

/// Lane-selection policy (the oracle `TrajectorySource.__init__` arguments).
#[derive(Debug, Clone)]
pub struct TrajectoryLaneOptions {
    /// Number of live trajectory lanes (`--concurrency`).
    pub concurrency: usize,
    /// Base seed for the per-lane t* draw.
    pub base_seed: u64,
    /// Trajectory-start window lower ratio.
    pub start_min_ratio: f64,
    /// Trajectory-start window upper ratio.
    pub start_max_ratio: f64,
    /// `dataset.synthesis.allow_dataset_wrap`.
    pub allow_dataset_wrap: bool,
    /// Whether a cache-bust target is active (satisfies the wrap opt-in).
    pub cache_bust_enabled: bool,
    /// Profiling session bound.
    pub expected_num_sessions: Option<i64>,
    /// Whether this is a dataset-sized full pass. Full-pass initial snapshots
    /// must be root-distinct even when concurrency exceeds the root pool.
    pub full_pass: bool,
    /// Profiling request bound.
    pub total_expected_requests: Option<i64>,
    /// Profiling duration bound in seconds.
    pub expected_duration_sec: Option<f64>,
}

/// Metadata-only selection over full canonical source conversations.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryLanes {
    /// Original-index snapshots in absolute lane order.
    pub lanes: Vec<LaneSnapshot>,
    /// Real canonical root identities in sequential sampler order.
    pub recycle_roots: Vec<String>,
    /// Initial draws consumed, including rejected snapshots.
    pub sampler_draws: u64,
    /// The loop the lanes are spaced along, for a loop scenario only
    /// ([`select_loop_trajectory_lanes`]). When present, a drained lane
    /// recycles into its own next loop root instead of the shared sampler.
    pub loop_layout: Option<LoopLayout>,
}

impl TrajectoryLanes {
    /// Mandatory primers, including gated parents and repeated child occurrences.
    pub fn warmup_count(&self) -> usize {
        self.lanes
            .iter()
            .flat_map(|lane| &lane.members)
            .filter(|member| member.next_turn_index > 0)
            .count()
    }
}

/// Invalid selection policy or canonical source metadata.
#[derive(Debug)]
pub enum TrajectorySelectionError {
    /// Dataset wrapping was not authorized.
    WrapPolicy(WrapPolicyError),
    /// The canonical snapshot could not be represented.
    Snapshot(SnapshotError),
    /// Sampling options or derived bounds are invalid.
    InvalidOptions,
    /// The loop scenario's sessions cannot be laid out on a loop.
    Loop(LoopLayoutError),
}

impl std::fmt::Display for TrajectorySelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrapPolicy(error) => error.fmt(f),
            Self::Snapshot(error) => error.fmt(f),
            Self::Loop(error) => error.fmt(f),
            Self::InvalidOptions => {
                f.write_str("invalid canonical trajectory sampling options or time bounds")
            }
        }
    }
}

impl std::error::Error for TrajectorySelectionError {}

impl From<WrapPolicyError> for TrajectorySelectionError {
    fn from(error: WrapPolicyError) -> Self {
        Self::WrapPolicy(error)
    }
}

impl From<SnapshotError> for TrajectorySelectionError {
    fn from(error: SnapshotError) -> Self {
        Self::Snapshot(error)
    }
}

impl From<LoopLayoutError> for TrajectorySelectionError {
    fn from(error: LoopLayoutError) -> Self {
        match error {
            LoopLayoutError::Snapshot(error) => Self::Snapshot(error),
            error => Self::Loop(error),
        }
    }
}

/// Sample the pinned oracle's roots-only sequential lanes over FULL source.
///
/// Selection consumes no source bodies and allocates no runtime identities. Each
/// draw uses the successful lane count as its absolute RNG lane index. Rejected
/// snapshots consume the shared sampler but not a lane, bounded by the oracle's
/// `concurrency + 2 * max(root_count, 1)` trial budget. Completed prefixes,
/// branch admission and rootless live states come from [`CanonicalTraceIndex`].
pub fn select_trajectory_lanes(
    conversations: &[ReconstructedConversation],
    options: &TrajectoryLaneOptions,
) -> Result<TrajectoryLanes, TrajectorySelectionError> {
    if !options.start_min_ratio.is_finite()
        || !options.start_max_ratio.is_finite()
        || options.start_min_ratio > options.start_max_ratio
        || i64::try_from(options.concurrency).is_err()
        || i64::try_from(conversations.len()).is_err()
    {
        return Err(TrajectorySelectionError::InvalidOptions);
    }
    let index = CanonicalTraceIndex::build(conversations)?;
    let mut pool: Vec<_> = conversations
        .iter()
        .filter(|conversation| conversation.parent_conversation_id.is_none())
        .collect();
    if pool.is_empty() {
        pool.extend(conversations);
    }
    validate_dataset_wrap_policy(
        pool.len() as i64,
        options.concurrency as i64,
        options.allow_dataset_wrap,
        options.cache_bust_enabled,
        options.expected_num_sessions,
        options.total_expected_requests,
        options.expected_duration_sec,
    )?;
    let max_attempts = pool
        .len()
        .max(1)
        .checked_mul(2)
        .and_then(|extra| options.concurrency.checked_add(extra))
        .ok_or(TrajectorySelectionError::InvalidOptions)?;
    let mut lanes = Vec::new();
    let mut sampler_draws = 0_u64;
    let mut selected_full_pass_roots = std::collections::BTreeSet::new();
    if !pool.is_empty() {
        for attempt in 0..max_attempts {
            if lanes.len() == options.concurrency {
                break;
            }
            let root = pool[attempt % pool.len()];
            if options.full_pass && !selected_full_pass_roots.insert(root.session_id.as_str()) {
                continue;
            }
            sampler_draws += 1;
            if root.turns.is_empty() {
                continue;
            }
            let Some((min, max)) = index.time_bounds(&root.session_id)? else {
                // Oracle `_build_trajectory_for_lane`: with no finite recorded
                // timestamps, sample the turn-count warmup/profile split rather
                // than dropping the trace. Profiling resumes at k_i + 1 with
                // zero offset; child streams still fire from their declarations.
                let turn_count = i64::try_from(root.turns.len())
                    .map_err(|_| TrajectorySelectionError::InvalidOptions)?;
                let candidates = legacy_start_turn_candidates(
                    turn_count,
                    options.start_min_ratio,
                    options.start_max_ratio,
                )
                .into_iter()
                .filter(|candidate| {
                    usize::try_from(*candidate).is_ok_and(|index| {
                        legacy_start_is_sendable(root, index)
                            && legacy_start_is_sendable(root, index + 1)
                    })
                })
                .collect::<Vec<_>>();
                let seed =
                    seed_for_trace_lane(options.base_seed, &root.session_id, lanes.len() as i64);
                if let Some(start) = legacy_pick_start_turn(seed, &candidates) {
                    let profile_index = usize::try_from(start)
                        .ok()
                        .and_then(|index| index.checked_add(1))
                        .ok_or(TrajectorySelectionError::InvalidOptions)?;
                    if let Some(snapshot) =
                        index.snapshot_without_timestamps(&root.session_id, profile_index)?
                    {
                        lanes.push(snapshot);
                    }
                }
                continue;
            };
            let duration = max - min;
            let lo = min + options.start_min_ratio * duration;
            let hi = (min + options.start_max_ratio * duration).max(lo);
            if !duration.is_finite() || !lo.is_finite() || !hi.is_finite() {
                return Err(TrajectorySelectionError::InvalidOptions);
            }
            let seed = seed_for_trace_lane(options.base_seed, &root.session_id, lanes.len() as i64);
            let origin = timestamped_t_star_ms(seed, lo, hi);
            if let Some(snapshot) = index.snapshot_at(&root.session_id, origin)? {
                lanes.push(snapshot);
            }
        }
    }
    Ok(TrajectoryLanes {
        lanes,
        recycle_roots: pool.iter().map(|root| root.session_id.clone()).collect(),
        sampler_draws,
        loop_layout: None,
    })
}

/// Loop-scenario lane selection (oracle `TrajectorySource.__init__` with
/// `loop`, AgentPerf v2).
///
/// Applies the same dataset-wrap policy as [`select_trajectory_lanes`] over
/// the root pool, then lays `options.concurrency` lanes evenly along the loop
/// of roots ([`LoopLayout::build`]); the t\* seed and start-ratio window do
/// not apply. Each lane's snapshot is its loop entry. The returned plan
/// carries the layout, so the runtime recycles each drained lane into that
/// lane's next loop root and stamps slice membership. `recycle_roots` still
/// names every root in source order (a loop plan always recycles), and
/// `sampler_draws` counts one placement per lane: the loop never consults the
/// shared sampler.
pub fn select_loop_trajectory_lanes(
    conversations: &[ReconstructedConversation],
    rules: &LoopRules,
    options: &TrajectoryLaneOptions,
) -> Result<TrajectoryLanes, TrajectorySelectionError> {
    if i64::try_from(options.concurrency).is_err() || i64::try_from(conversations.len()).is_err() {
        return Err(TrajectorySelectionError::InvalidOptions);
    }
    let recycle_roots: Vec<String> = conversations
        .iter()
        .filter(|conversation| conversation.parent_conversation_id.is_none())
        .map(|root| root.session_id.clone())
        .collect();
    validate_dataset_wrap_policy(
        recycle_roots.len() as i64,
        options.concurrency as i64,
        options.allow_dataset_wrap,
        options.cache_bust_enabled,
        options.expected_num_sessions,
        options.total_expected_requests,
        options.expected_duration_sec,
    )?;
    let (layout, lanes) = LoopLayout::build(conversations, rules, options.concurrency)?;
    Ok(TrajectoryLanes {
        lanes,
        recycle_roots,
        sampler_draws: options.concurrency as u64,
        loop_layout: Some(layout),
    })
}

/// Opt-in finite lane selection.
///
/// Selects the accepted `--concurrency` sample size: at most `concurrency`
/// distinct roots in source order, exactly as the steady-state selector samples
/// exactly that many trajectories. It does not apply the t* seed or start-ratio
/// window, and does not expand selection to the whole distinct corpus; a caller
/// covering more roots raises `--concurrency`. Each selected
/// root runs once at its recorded turn 0 (cold start), and no recycle roots are
/// published. With an empty recycle pool the runtime never refills a drained
/// lane, so the phase terminates once every selected tree — including all owned
/// descendants — has drained.
///
/// Fails closed when a profiling cutoff (sessions, requests, or duration) is
/// authored alongside finite replay: a finite pass and a bounded steady-state
/// run are different contracts and must not be silently combined.
pub fn select_finite_trajectory_lanes(
    conversations: &[ReconstructedConversation],
    options: &TrajectoryLaneOptions,
) -> Result<TrajectoryLanes, TrajectorySelectionError> {
    if !options.start_min_ratio.is_finite()
        || !options.start_max_ratio.is_finite()
        || options.start_min_ratio > options.start_max_ratio
        || i64::try_from(options.concurrency).is_err()
        || i64::try_from(conversations.len()).is_err()
    {
        return Err(TrajectorySelectionError::InvalidOptions);
    }
    if options.expected_num_sessions.is_some()
        || options.total_expected_requests.is_some()
        || options.expected_duration_sec.is_some()
    {
        return Err(TrajectorySelectionError::InvalidOptions);
    }
    let index = CanonicalTraceIndex::build(conversations)?;
    let mut pool: Vec<_> = conversations
        .iter()
        .filter(|conversation| conversation.parent_conversation_id.is_none())
        .collect();
    if pool.is_empty() {
        pool.extend(conversations);
    }
    let mut lanes = Vec::new();
    let mut sampler_draws = 0_u64;
    let mut seen = std::collections::BTreeSet::new();
    for root in pool {
        if lanes.len() == options.concurrency {
            break;
        }
        if !seen.insert(root.session_id.as_str()) {
            continue;
        }
        sampler_draws += 1;
        if root.turns.is_empty() {
            continue;
        }
        let Some((min, max)) = index.time_bounds(&root.session_id)? else {
            if let Some(snapshot) = index.snapshot_without_timestamps(&root.session_id, 0)? {
                lanes.push(snapshot);
            }
            continue;
        };
        if !min.is_finite() || !max.is_finite() || max < min {
            return Err(TrajectorySelectionError::InvalidOptions);
        }
        // Cold start: origin is the root's first recorded turn, not a sampled t*.
        if let Some(snapshot) = index.snapshot_at(&root.session_id, min)? {
            lanes.push(snapshot);
        }
    }
    Ok(TrajectoryLanes {
        lanes,
        // No recycle: a finite pass never redraws a root.
        recycle_roots: Vec::new(),
        sampler_draws,
        loop_layout: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentx::loader::{JoinPrerequisite, ReconstructedTurn, SpawnBranch};
    use crate::agentx::synth::ChatMessage;
    use crate::agentx::trajectory_snapshot::BranchDisposition;

    fn turn(timestamp: f64) -> ReconstructedTurn {
        ReconstructedTurn {
            timestamp_ms: Some(timestamp),
            delay_ms: None,
            api_time_ms: Some(5.0),
            source_trace_id: "recording".into(),
            source_outer_idx: 71,
            source_inner_idx: None,
            source_kind: "weka_main".into(),
            model: "recorded".into(),
            max_tokens: 8,
            raw_messages: vec![ChatMessage::plain("user", "source")],
            reset_context: false,
            theoretical_prefix_cache_hit_blocks: 0,
            theoretical_prefix_cache_total_blocks: 0,
            input_kind: None,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        }
    }

    fn conversation(id: &str, parent: Option<&str>, stamps: &[f64]) -> ReconstructedConversation {
        ReconstructedConversation {
            session_id: id.into(),
            replay_scope_id: parent.unwrap_or(id).into(),
            parent_conversation_id: parent.map(str::to_owned),
            turns: stamps.iter().map(|timestamp| turn(*timestamp)).collect(),
        }
    }

    fn branch(id: &str, order: usize, child: &str, start: f64) -> SpawnBranch {
        SpawnBranch {
            branch_id: id.into(),
            source_order: order,
            child_session_ids: vec![child.into()],
            background: false,
            mode_fork: false,
            start_timestamp_ms: Some(start),
            overlaps_parent_issue: false,
        }
    }

    fn options(concurrency: usize, ratio: f64) -> TrajectoryLaneOptions {
        TrajectoryLaneOptions {
            concurrency,
            base_seed: 7,
            start_min_ratio: ratio,
            start_max_ratio: ratio,
            allow_dataset_wrap: true,
            cache_bust_enabled: false,
            expected_num_sessions: None,
            full_pass: false,
            total_expected_requests: None,
            expected_duration_sec: None,
        }
    }

    #[test]
    fn finite_selection_draws_each_distinct_root_once_at_turn_zero() {
        let source = vec![
            conversation("a", None, &[0.0, 20.0, 30.0]),
            conversation("b", None, &[5.0, 25.0, 35.0]),
            conversation("child", Some("a"), &[10.0, 15.0]),
        ];
        let selected = select_finite_trajectory_lanes(&source, &options(4, 0.5)).unwrap();
        // Only the two roots are selected; the child is not a root.
        assert_eq!(selected.lanes.len(), 2);
        assert_eq!(selected.sampler_draws, 2);
        assert!(selected.recycle_roots.is_empty());
        assert_eq!(selected.lanes[0].root_id, "a");
        assert_eq!(selected.lanes[1].root_id, "b");
        // Cold start: each root begins at its first recorded turn, never a t*.
        assert_eq!(selected.lanes[0].t_star_ms, 0.0);
        assert_eq!(selected.lanes[1].t_star_ms, 5.0);
        assert_eq!(selected.lanes[0].members[0].next_turn_index, 0);
        assert_eq!(selected.lanes[1].members[0].next_turn_index, 0);
        assert_eq!(selected.warmup_count(), 0);
    }

    #[test]
    fn finite_selection_fails_closed_on_an_authored_cutoff() {
        let source = vec![conversation("a", None, &[0.0, 20.0])];
        let setters: [fn(&mut TrajectoryLaneOptions); 3] = [
            |o| o.expected_num_sessions = Some(1),
            |o| o.total_expected_requests = Some(1),
            |o| o.expected_duration_sec = Some(1.0),
        ];
        for set in setters {
            let mut opts = options(1, 0.5);
            set(&mut opts);
            assert!(matches!(
                select_finite_trajectory_lanes(&source, &opts),
                Err(TrajectorySelectionError::InvalidOptions)
            ));
        }
    }

    #[test]
    fn preserves_pcg_lane_draws_and_real_recycle_roots_without_source_changes() {
        let source = vec![
            conversation("a", None, &[0.0, 20.0, 30.0, 40.0, 100.0]),
            conversation("b", None, &[0.0, 20.0, 30.0, 40.0, 100.0]),
        ];
        let mut opts = options(4, 0.2);
        opts.start_max_ratio = 0.8;
        let selected = select_trajectory_lanes(&source, &opts).unwrap();
        assert_eq!(selected.recycle_roots, ["a", "b"]);
        assert_eq!(selected.sampler_draws, 4);
        assert_eq!(selected.lanes[0].t_star_ms, 48.93262402890808);
        assert_eq!(selected.lanes[1].t_star_ms, 25.947788776433015);
        assert_eq!(selected.lanes[0].members[0].next_turn_index, 4);
        assert_eq!(selected.lanes[1].members[0].next_turn_index, 2);
        assert_eq!(selected.lanes[2].root_id, "a");
        assert_ne!(selected.lanes[0].t_star_ms, selected.lanes[2].t_star_ms);
        assert_eq!(source[0].turns.len(), 5);
        assert_eq!(source[0].turns[0].timestamp_ms, Some(0.0));
        assert_eq!(source[0].session_id, "a");
        assert_eq!(selected.warmup_count(), 4);
    }

    #[test]
    fn full_pass_initial_selection_is_distinct_for_oversized_and_rejected_pools() {
        let mut oversized = options(4, 0.0);
        oversized.full_pass = true;
        oversized.expected_num_sessions = Some(2);
        let selected = select_trajectory_lanes(
            &[
                conversation("a", None, &[0.0, 20.0]),
                conversation("b", None, &[1.0, 21.0]),
            ],
            &oversized,
        )
        .unwrap();
        let roots = selected
            .lanes
            .iter()
            .map(|lane| lane.root_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(roots, ["a", "b"]);
        assert_eq!(selected.sampler_draws, 2);

        let mut rejected = options(3, 0.0);
        rejected.full_pass = true;
        rejected.expected_num_sessions = Some(2);
        let selected = select_trajectory_lanes(
            &[
                conversation("empty", None, &[]),
                conversation("live", None, &[0.0, 20.0]),
            ],
            &rejected,
        )
        .unwrap();
        assert_eq!(selected.lanes.len(), 1);
        assert_eq!(selected.lanes[0].root_id, "live");
        assert_eq!(selected.sampler_draws, 2);
    }

    #[test]
    fn timestamp_less_trace_uses_turn_count_lanes_and_preserves_causal_branches() {
        let mut root = conversation("root", None, &[0.0, 10.0, 20.0]);
        root.turns[0].spawn_branch = vec![branch("child", 0, "child", 5.0)];
        root.turns[2].join_prerequisite = vec![JoinPrerequisite {
            branch_id: "child".into(),
            child_session_ids: vec!["child".into()],
        }];
        let mut child = conversation("child", Some("root"), &[5.0, 15.0]);
        for conversation in [&mut root, &mut child] {
            for turn in &mut conversation.turns {
                turn.timestamp_ms = None;
                turn.delay_ms = None;
                turn.api_time_ms = None;
            }
        }
        let source = vec![root, child];
        let selected = select_trajectory_lanes(&source, &options(1, 0.0)).unwrap();
        assert_eq!(selected.lanes.len(), 1, "the null-time corpus needs no t*");
        assert_eq!(selected.warmup_count(), 1);
        let lane = &selected.lanes[0];
        assert_eq!(
            lane.members
                .iter()
                .map(|member| (member.template_id.as_str(), member.next_turn_index))
                .collect::<Vec<_>>(),
            [("root", 1)],
            "the oracle admits only the depth-0 root"
        );
        assert!(
            lane.members
                .iter()
                .all(|member| member.next_dispatch_offset_ms == 0.0)
        );
        assert!(lane.completed_prefixes.is_empty());
        assert_eq!(lane.branches.len(), 1);
        assert_eq!(lane.branches[0].disposition, BranchDisposition::Activated);
        assert!(lane.branches[0].live_member_indices.is_empty());
        CanonicalTraceIndex::build(&source)
            .unwrap()
            .validate_snapshot(lane)
            .unwrap();

        let trees = crate::scheduling::agentic_tree::build_tree_specs(&source).unwrap();
        let shapes = trees
            .iter()
            .map(crate::phase_decision::agentic_replay::instance::TreeShape::build)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let plan = crate::scheduling::agentic_tree::AgenticLanePlan {
            lanes: selected.lanes.clone(),
            recycle_roots: selected.recycle_roots.clone(),
            sampler_draws: selected.sampler_draws,
            loop_layout: None,
        };
        let mut book = crate::phase_decision::agentic_replay::instance::InstanceBook::realize_plan(
            &plan,
            &shapes,
            &std::collections::HashMap::from([("root".to_owned(), 0)]),
            "timestamp-less-control".into(),
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared(
                "timestamp-less-control",
            ),
        )
        .unwrap();
        let instance = book.lanes[0].as_mut().unwrap();
        assert!(instance.fired_branches[0]);
        assert_eq!(instance.members[0].next_index, 1);
        assert_eq!(instance.members[1].next_index, 0);
        assert!(matches!(
            instance.members[1].state,
            crate::phase_decision::agentic_replay::instance::MemberState::Terminal
        ));
        instance.members[0].next_index = 2;
        assert!(instance.waiting_join(&shapes[0], 0).is_none());

        // Native finite replay is a cold turn-0 pass and therefore needs no
        // turn-count warmup/profile split either.
        let finite = select_finite_trajectory_lanes(&source, &options(1, 0.0)).unwrap();
        assert_eq!(finite.lanes.len(), 1);
        assert_eq!(finite.lanes[0].members[0].next_turn_index, 0);
        assert_eq!(finite.warmup_count(), 0);
        CanonicalTraceIndex::build(&source)
            .unwrap()
            .validate_snapshot(&finite.lanes[0])
            .unwrap();
    }

    #[test]
    fn timestamp_less_pre_cursor_join_and_background_children_stay_terminal() {
        let mut root = conversation("root", None, &[0.0, 10.0, 20.0]);
        root.turns[0].spawn_branch = vec![
            branch("joined", 0, "joined", 1.0),
            branch("background", 1, "background", 2.0),
        ];
        root.turns[0].spawn_branch[1].background = true;
        root.turns[1].join_prerequisite = vec![JoinPrerequisite {
            branch_id: "joined".into(),
            child_session_ids: vec!["joined".into()],
        }];
        let mut joined = conversation("joined", Some("root"), &[1.0, 5.0]);
        let mut background = conversation("background", Some("root"), &[2.0, 6.0]);
        for conversation in [&mut root, &mut joined, &mut background] {
            for turn in &mut conversation.turns {
                turn.timestamp_ms = None;
                turn.delay_ms = None;
                turn.api_time_ms = None;
            }
        }
        let source = vec![root, joined, background];
        let selected = select_trajectory_lanes(&source, &options(1, 0.0)).unwrap();
        let lane = &selected.lanes[0];
        assert_eq!(lane.members.len(), 1);
        assert_eq!(lane.members[0].template_id, "root");
        assert_eq!(lane.members[0].next_turn_index, 1);
        assert!(!lane.members[0].waiting_on_children);
        assert_eq!(lane.branches.len(), 2);
        assert!(
            lane.branches
                .iter()
                .all(|seed| seed.disposition == BranchDisposition::Activated
                    && seed.live_member_indices.is_empty())
        );

        let trees = crate::scheduling::agentic_tree::build_tree_specs(&source).unwrap();
        let shapes = trees
            .iter()
            .map(crate::phase_decision::agentic_replay::instance::TreeShape::build)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let plan = crate::scheduling::agentic_tree::AgenticLanePlan {
            lanes: selected.lanes.clone(),
            recycle_roots: selected.recycle_roots.clone(),
            sampler_draws: selected.sampler_draws,
            loop_layout: None,
        };
        let book = crate::phase_decision::agentic_replay::instance::InstanceBook::realize_plan(
            &plan,
            &shapes,
            &std::collections::HashMap::from([("root".to_owned(), 0)]),
            "timestamp-less-past-branches".into(),
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared(
                "timestamp-less-past-branches",
            ),
        )
        .unwrap();
        let instance = book.lanes[0].as_ref().unwrap();
        assert!(instance.fired_branches.iter().all(|fired| *fired));
        assert!(instance.members[1..].iter().all(|member| matches!(
            member.state,
            crate::phase_decision::agentic_replay::instance::MemberState::Terminal
        )));
        assert!(instance.waiting_join(&shapes[0], 0).is_none());
    }

    #[test]
    fn branch_aware_snapshot_keeps_all_prefixes_and_gated_parent_primer() {
        let mut root = conversation("root", None, &[0.0, 100.0, 200.0]);
        root.turns[0].spawn_branch = vec![
            branch("live", 0, "live", 10.0),
            branch("done", 1, "done", 1.0),
        ];
        root.turns[1].spawn_branch = vec![branch("future", 2, "future", 300.0)];
        root.turns[1].join_prerequisite = vec![JoinPrerequisite {
            branch_id: "live".into(),
            child_session_ids: vec!["live".into()],
        }];
        let source = vec![
            root,
            conversation("live", Some("root"), &[10.0, 150.0]),
            conversation("done", Some("root"), &[1.0, 2.0]),
            conversation("future", Some("root"), &[300.0]),
        ];
        // Full reachable bounds 0..300, equality at root original position 1.
        let selected = select_trajectory_lanes(&source, &options(1, 1.0 / 3.0)).unwrap();
        let lane = &selected.lanes[0];
        assert_eq!(lane.t_star_ms, 100.0);
        assert_eq!(lane.members.len(), 2);
        assert_eq!(lane.members[0].template_id, "root");
        assert!(lane.members[0].waiting_on_children);
        assert_eq!(lane.members[0].next_turn_index, 1);
        assert_eq!(lane.members[1].template_id, "live");
        assert_eq!(lane.members[1].next_turn_index, 1);
        assert_eq!(lane.members[1].join_memberships[0].target_turn_index, 1);
        assert_eq!(lane.completed_prefixes["done"], 2);
        assert_eq!(lane.completed_prefixes["future"], 0);
        assert_eq!(lane.branches[2].disposition, BranchDisposition::Unborn);
        assert_eq!(selected.warmup_count(), 2);
    }

    #[test]
    fn rootless_snapshot_retains_root_metadata_and_original_child_cursor() {
        let mut root = conversation("root", None, &[0.0, 10.0]);
        root.turns[0].spawn_branch = vec![branch("child", 0, "child", 5.0)];
        let source = vec![root, conversation("child", Some("root"), &[5.0, 100.0])];
        let selected = select_trajectory_lanes(&source, &options(1, 0.5)).unwrap();
        let lane = &selected.lanes[0];
        assert_eq!(lane.root_id, "root");
        assert_eq!(lane.members.len(), 1);
        assert_eq!(lane.members[0].template_id, "child");
        assert_eq!(lane.members[0].next_turn_index, 1);
        assert_eq!(lane.completed_prefixes["root"], 2);
        assert_eq!(selected.recycle_roots, ["root"]);
    }

    #[test]
    fn redraws_consume_sampler_without_advancing_absolute_lane() {
        let source = vec![
            conversation("empty", None, &[]),
            conversation("valid", None, &[0.0, 100.0]),
        ];
        let selected = select_trajectory_lanes(&source, &options(2, 0.5)).unwrap();
        assert_eq!(selected.sampler_draws, 4);
        assert_eq!(selected.lanes.len(), 2);
        assert!(selected.lanes.iter().all(|lane| lane.root_id == "valid"));
        assert_eq!(selected.recycle_roots, ["empty", "valid"]);
        let empty = select_trajectory_lanes(&source[..1], &options(3, 0.5)).unwrap();
        assert!(empty.lanes.is_empty());
        assert_eq!(empty.sampler_draws, 5);
    }

    #[test]
    fn loop_selection_spaces_lanes_on_the_loop_and_carries_the_layout() {
        let source = vec![
            conversation("b", None, &[100.0, 150.0, 200.0]),
            conversation("a", None, &[0.0, 50.0, 100.0]),
            conversation("child", Some("a"), &[60.0]),
        ];
        let rules = LoopRules::new(0.0, 1.0, vec![1.0], 3_600.0).unwrap();
        let selected = select_loop_trajectory_lanes(&source, &rules, &options(2, 0.5)).unwrap();
        let layout = selected.loop_layout.as_ref().unwrap();
        // Loop order is by recorded start; recycle roots stay in source order.
        assert_eq!(layout.roots(), ["a", "b"]);
        assert_eq!(selected.recycle_roots, ["b", "a"]);
        assert_eq!(layout.slice_ms(), 100.0);
        assert_eq!(selected.sampler_draws, 2);
        // Lane 0 enters at the loop start, lane 1 one slice later at `b`.
        assert_eq!(selected.lanes.len(), 2);
        assert_eq!(selected.lanes[0].root_id, "a");
        assert_eq!(selected.lanes[1].root_id, "b");
        assert_eq!(selected.lanes[1].members[0].next_turn_index, 0);

        // The same wrap policy as the sampled selector, over the root pool.
        let mut opts = options(3, 0.5);
        opts.allow_dataset_wrap = false;
        opts.expected_duration_sec = Some(1.0);
        assert!(matches!(
            select_loop_trajectory_lanes(&source, &rules, &opts),
            Err(TrajectorySelectionError::WrapPolicy(_))
        ));
        // An untimed root has no place on the loop.
        let untimed = vec![ReconstructedConversation {
            turns: vec![ReconstructedTurn {
                timestamp_ms: None,
                ..turn(0.0)
            }],
            ..conversation("a", None, &[])
        }];
        assert!(matches!(
            select_loop_trajectory_lanes(&untimed, &rules, &options(1, 0.5)),
            Err(TrajectorySelectionError::Loop(_))
        ));
    }

    #[test]
    fn wrap_policy_and_invalid_source_fail_without_copy_fallbacks() {
        let source = vec![conversation("root", None, &[0.0, 100.0])];
        let mut opts = options(2, 0.5);
        opts.allow_dataset_wrap = false;
        opts.expected_duration_sec = Some(1.0);
        assert!(matches!(
            select_trajectory_lanes(&source, &opts),
            Err(TrajectorySelectionError::WrapPolicy(_))
        ));
        opts.allow_dataset_wrap = true;
        opts.start_min_ratio = f64::NAN;
        assert!(matches!(
            select_trajectory_lanes(&source, &opts),
            Err(TrajectorySelectionError::InvalidOptions)
        ));
        assert!(matches!(
            select_trajectory_lanes(&[source[0].clone(), source[0].clone()], &options(1, 0.0)),
            Err(TrajectorySelectionError::Snapshot(
                SnapshotError::DuplicateConversation
            ))
        ));
    }

    #[test]
    fn source_programs_preserve_full_original_turns_and_have_no_runtime_marker() {
        let source = vec![conversation("root", None, &[0.0, 100.0, 200.0])];
        let selected = select_trajectory_lanes(&source, &options(2, 0.5)).unwrap();
        let dataset = crate::agentx::source_programs::compile_dataset(
            &source,
            true,
            true,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
            crate::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        assert_eq!(selected.lanes[0].members[0].next_turn_index, 1);
        assert_eq!(dataset.conversations().len(), 1);
        assert_eq!(dataset.conversations()[0].turns.len(), 3);
        for (position, turn) in dataset.conversations()[0].turns.iter().enumerate() {
            assert_eq!(turn.timestamp_ms, source[0].turns[position].timestamp_ms);
            assert!(turn.message_program.is_some());
            assert!(turn.raw_messages.is_none());
            assert!(!turn.reset_context);
            assert!(turn.branch_ids.is_empty());
            assert!(turn.prerequisites.is_empty());
            assert_eq!(turn.message_patch.unwrap().value.unwrap().width, 12);
        }
    }
}
