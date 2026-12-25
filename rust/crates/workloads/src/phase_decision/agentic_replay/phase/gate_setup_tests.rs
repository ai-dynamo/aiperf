// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pre-execution replay-gate state, without a runtime, body source or scheduler.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::agentx::replay_dependencies::ReplayTurnKey;
use crate::agentx::replay_gate::ReplayTurn;
use crate::agentx::synth::ChatMessage;
use crate::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use {crate::agentx::loader::ReconstructedConversation, crate::agentx::loader::ReconstructedTurn};

use super::*;
use {
    crate::scheduling::agentic_tree::AgenticLanePlan,
    crate::scheduling::agentic_tree::build_tree_specs,
};

pub(super) fn rows() -> Vec<ReconstructedConversation> {
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: (0..6)
            .map(|index| ReconstructedTurn {
                timestamp_ms: Some(f64::from(index) * 10.0),
                delay_ms: None,
                api_time_ms: Some(1.0),
                source_trace_id: "gate-setup".into(),
                source_outer_idx: 0,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "test-model".into(),
                max_tokens: 7,
                raw_messages: vec![ChatMessage::plain("user", "question")],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }]
}

pub(super) fn config() -> AgenticReplayConfig {
    let rows = rows();
    let index = CanonicalTraceIndex::build(&rows).unwrap();
    AgenticReplayConfig {
        phase: AgenticPhase::Profiling,
        system_idle_gap_cap_ms: None,
        burst_phase_starts: false,
        benchmark_id: "gate-setup".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(&rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![index.snapshot_at("root", 25.0).unwrap().unwrap()],
            recycle_roots: vec!["root".into()],
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: None,
        max_tokens_override: None,
        warmup_handoff: super::super::new_warmup_handoff_carrier(),
        root_idle_gap_cap_seconds: Some(300.0),
    }
}

#[test]
fn profiling_setup_already_contains_inherited_gate_prefixes() {
    let prepared = prepare_profiling(
        &config(),
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    let book = prepared.book.borrow();
    let instance = book.lanes[0].as_ref().unwrap();
    let boundaries = prepared
        .gate
        .completed_prefixes(&instance.root_id())
        .unwrap();
    assert_eq!(boundaries.len(), 1);
    assert_eq!(boundaries[0].conversation_id, "root");
    assert_eq!(boundaries[0].next_turn_index, 3);
    assert!(instance.lease.is_none());
    assert!(
        instance
            .members
            .iter()
            .all(|member| member.session.is_none())
    );
    assert!(prepared.gate.pending_turns_by_root().is_empty());
    assert!(prepared.gate.released().is_empty());
}

#[test]
fn replacement_runtime_root_does_not_inherit_same_template_prefix() {
    let mut prepared = prepare_profiling(
        &config(),
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    let mut book = prepared.book.borrow_mut();
    let instance = book.lanes[0].as_mut().unwrap();
    let previous_root = instance.root_id();
    assert_eq!(
        prepared.gate.completed_prefixes(&previous_root).unwrap()[0].next_turn_index,
        3
    );
    instance.set_root_uuid(uuid::Uuid::new_v4());
    instance.recorded_prefixes.clear();
    instance.members[0].next_index = 0;
    let replacement_root = instance.root_id();
    prepared.gate.close_root(&previous_root);
    seed_replay_root(&mut prepared.gate, instance).unwrap();
    assert_ne!(previous_root, replacement_root);
    assert!(
        prepared
            .gate
            .completed_prefixes(&previous_root)
            .unwrap()
            .is_empty()
    );
    assert!(
        prepared
            .gate
            .completed_prefixes(&replacement_root)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn prepared_gate_preserves_dormant_history_and_activates_without_dispatch() {
    let prepared = prepare_profiling(
        &config(),
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    let mut book = prepared.book.borrow_mut();
    let instance = book.lanes[0].as_mut().unwrap();
    instance.recorded_prefixes.insert("root".into(), 3);
    instance.members[0].state = MemberState::Dormant;
    instance.members[0].next_index = 0;
    let root_id = instance.root_id();
    let key = ReplayTurnKey {
        conversation_id: "root".into(),
        turn_index: 4,
    };
    let predecessor = ReplayTurnKey {
        conversation_id: "root".into(),
        turn_index: 3,
    };
    let dependencies = BTreeMap::from([(key.clone(), vec![predecessor.clone()])]);
    let mut gate = prepare_replay_gate(&book, dependencies.clone(), Some(300.0), true).unwrap();
    assert_eq!(
        gate.completed_prefixes(&root_id).unwrap()[0].next_turn_index,
        3
    );
    gate.submit(ReplayTurn::new(&*root_id, "root", 4)).unwrap();
    assert_eq!(gate.pending_turns(&root_id).len(), 1);
    assert!(
        gate.released().is_empty(),
        "setup must have activated the gate"
    );
    gate.complete(&root_id, predecessor);
    assert_eq!(gate.released(), &[key]);

    let instance = book.lanes[0].as_mut().unwrap();
    instance.members[0].state = MemberState::Live;
    instance.members[0].next_index = 5;
    let gate = prepare_replay_gate(&book, dependencies.clone(), None, true).unwrap();
    assert_eq!(
        gate.completed_prefixes(&root_id).unwrap()[0].next_turn_index,
        5
    );
    let mut inactive = prepare_replay_gate(&book, dependencies, None, false).unwrap();
    assert!(inactive.completed_prefixes(&root_id).unwrap().is_empty());
    inactive
        .submit(ReplayTurn::new(&*root_id, "root", 4))
        .unwrap();
    assert_eq!(inactive.released().len(), 1);
}
