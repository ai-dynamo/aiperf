// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical occurrence join gates retain original indices through live child drain.

use std::collections::HashMap;

use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use {
    aiperf_workloads::phase_decision::agentic_replay::instance::InstanceBook,
    aiperf_workloads::phase_decision::agentic_replay::instance::TreeShape,
};

fn turn(timestamp_ms: f64) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms: Some(timestamp_ms),
        delay_ms: None,
        api_time_ms: None,
        source_trace_id: "t".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "m".into(),
        max_tokens: 1,
        raw_messages: Vec::new(),
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 0,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    }
}

fn fixture(children: &[&str]) -> (TreeShape, InstanceBook) {
    let child_ids = children
        .iter()
        .map(|id| (*id).to_owned())
        .collect::<Vec<_>>();
    let mut root_turns = vec![turn(0.0), turn(50.0), turn(100.0)];
    root_turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "br:a".into(),
        child_session_ids: child_ids.clone(),
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(10.0),
        overlaps_parent_issue: false,
        source_order: 0,
    });
    root_turns[2].join_prerequisite.push(JoinPrerequisite {
        branch_id: "br:a".into(),
        child_session_ids: child_ids,
    });
    let mut source = vec![ReconstructedConversation {
        session_id: "t".into(),
        replay_scope_id: "t".into(),
        parent_conversation_id: None,
        turns: root_turns,
    }];
    source.extend(children.iter().map(|id| ReconstructedConversation {
        session_id: (*id).into(),
        replay_scope_id: "t".into(),
        parent_conversation_id: Some("t".into()),
        turns: vec![turn(10.0), turn(600.0)],
    }));
    let specs = build_tree_specs(&source).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].joins[0].turn_index, 2);
    let shape = TreeShape::build(&specs[0]).unwrap();
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("t", 100.0).unwrap().unwrap();
    assert_eq!(snapshot.completed_prefixes["t"], 2);
    let plan = AgenticLanePlan {
        lanes: vec![snapshot],
        recycle_roots: vec!["t".into()],
        sampler_draws: 1,
        loop_layout: None,
    };
    let book = InstanceBook::realize_plan(
        &plan,
        std::slice::from_ref(&shape),
        &HashMap::from([("t".into(), 0)]),
        "join-gating".into(),
        CacheBustTarget::None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    (shape, book)
}

#[test]
fn parent_join_dispatch_follows_live_child_terminal() {
    let (shape, mut book) = fixture(&["t::sa:a"]);
    let instance = book.lanes[0].as_mut().unwrap();
    assert_eq!(
        instance.members[0].next_index, 2,
        "original join cursor is not rebased"
    );
    assert_eq!(
        instance.members[1].next_index, 1,
        "child retains its original cursor"
    );
    assert_ne!(instance.members[0].session_id.as_deref(), Some("t"));
    let parent_arrival_ns = 100_000_000;
    for _probe_ns in [150_000_000_i64, 300_000_000, 450_000_000] {
        let join = instance
            .waiting_join(&shape, 0)
            .expect("live child keeps original join gated");
        assert_eq!(join.turn_index, 2);
        assert!(!instance.join_satisfied(join));
        assert!(instance.has_pending_work(&shape));
    }
    let child_end_ns = 600_000_000;
    instance.mark_terminal(1);
    assert!(instance.waiting_join(&shape, 0).is_none());
    assert!(instance.join_satisfied(&shape.joins[0]));
    assert!(child_end_ns > parent_arrival_ns);
    assert!(
        instance.has_pending_work(&shape),
        "child terminal cannot recycle a live root"
    );
    instance.mark_terminal(0);
    assert!(
        !instance.has_pending_work(&shape),
        "whole tree drains only after root terminal"
    );
}

#[test]
fn parent_join_waits_for_last_of_multiple_live_children() {
    let (shape, mut book) = fixture(&["t::sa:a", "t::sa:b"]);
    let instance = book.lanes[0].as_mut().unwrap();
    assert!(instance.waiting_join(&shape, 0).is_some());
    instance.mark_terminal(1);
    assert!(
        instance.waiting_join(&shape, 0).is_some(),
        "fast child cannot release slow sibling's join"
    );
    assert!(!instance.join_satisfied(&shape.joins[0]));
    instance.mark_terminal(1);
    assert!(
        instance.waiting_join(&shape, 0).is_some(),
        "duplicate terminal cannot settle another occurrence"
    );
    instance.mark_terminal(2);
    assert!(instance.waiting_join(&shape, 0).is_none());
    assert!(instance.join_satisfied(&shape.joins[0]));
}
