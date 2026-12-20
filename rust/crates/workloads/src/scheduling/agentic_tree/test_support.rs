// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared tree fixtures; no unit-test suite is exposed in dependency builds.
use super::*;
use crate::agentx::synth::ChatMessage;
use crate::agentx::weka_dataset::{TrajectoryLaneOptions, select_trajectory_lanes};

pub fn source_fixture() -> Vec<ReconstructedConversation> {
    fn turn(timestamp: f64) -> ReconstructedTurn {
        ReconstructedTurn {
            raw_messages: vec![ChatMessage::plain("user", "canonical")],
            timestamp_ms: Some(timestamp),
            delay_ms: Some(2.0),
            api_time_ms: Some(5.0),
            source_trace_id: "source".into(),
            source_outer_idx: 71,
            source_inner_idx: None,
            source_kind: "weka_main".into(),
            model: "recorded".into(),
            max_tokens: 8,
            reset_context: false,
            theoretical_prefix_cache_hit_blocks: 0,
            theoretical_prefix_cache_total_blocks: 0,
            input_kind: None,
            spawn_branch: Vec::new(),
            join_prerequisite: Vec::new(),
        }
    }
    let mut root = ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: vec![turn(0.0), turn(100.0), turn(200.0)],
    };
    root.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "logical".into(),
        source_order: 0,
        child_session_ids: vec!["child".into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(10.0),
        overlaps_parent_issue: false,
    });
    root.turns[1].join_prerequisite.push(JoinPrerequisite {
        branch_id: "logical".into(),
        child_session_ids: vec!["child".into()],
    });
    root.turns[2].join_prerequisite = root.turns[1].join_prerequisite.clone();
    let child = ReconstructedConversation {
        session_id: "child".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: Some("root".into()),
        turns: vec![turn(10.0), turn(150.0)],
    };
    vec![root, child]
}

#[expect(
    clippy::unwrap_used,
    reason = "test-util fixture: the fixed lane options select lanes from the fixture source"
)]
pub fn lane_fixture(source: &[ReconstructedConversation]) -> AgenticLanePlan {
    let selected = select_trajectory_lanes(
        source,
        &TrajectoryLaneOptions {
            concurrency: 2,
            base_seed: 7,
            start_min_ratio: 0.5,
            start_max_ratio: 0.5,
            allow_dataset_wrap: true,
            cache_bust_enabled: false,
            expected_num_sessions: None,
            full_pass: false,
            total_expected_requests: None,
            expected_duration_sec: None,
        },
    )
    .unwrap();
    AgenticLanePlan {
        lanes: selected.lanes,
        recycle_roots: selected.recycle_roots,
        sampler_draws: selected.sampler_draws,
        loop_layout: selected.loop_layout,
    }
}

pub fn ghost_source_fixture() -> Vec<ReconstructedConversation> {
    let mut source = source_fixture();
    source[0].turns[0].spawn_branch[0].child_session_ids =
        vec!["ghost".into(), "child".into(), "child".into()];
    for turn in &mut source[0].turns {
        for join in &mut turn.join_prerequisite {
            join.child_session_ids = vec!["ghost".into(), "child".into(), "child".into()];
        }
    }
    source
}
