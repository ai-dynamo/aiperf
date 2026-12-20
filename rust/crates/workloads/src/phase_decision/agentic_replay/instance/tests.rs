// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use {
    crate::scheduling::agentic_tree::JoinGateSpec,
    crate::scheduling::agentic_tree::OriginalTurnPrefixBlocks,
    crate::scheduling::agentic_tree::TreeMemberLineage,
};

fn interval(template: &str, turn_index: usize, ts: Option<f64>) -> OriginalRecordedTurnInterval {
    OriginalRecordedTurnInterval {
        template_id: template.into(),
        turn_index,
        timestamp_ms: ts,
        api_time_ms: Some(10.0),
        delay_ms: Some(5.0),
    }
}

fn spec() -> TreeSpec {
    // root t: turns 0..3; branch br:a declared at 0 with children a,b;
    // join at turn 2 requiring a; child a has 2 turns, b has 1.
    TreeSpec {
        root: "t".into(),
        children: vec!["t::a".into(), "t::b".into()],
        lineage: BTreeMap::from([
            (
                "t".into(),
                TreeMemberLineage {
                    depth: 0,
                    parent: None,
                },
            ),
            (
                "t::a".into(),
                TreeMemberLineage {
                    depth: 1,
                    parent: Some("t".into()),
                },
            ),
            (
                "t::b".into(),
                TreeMemberLineage {
                    depth: 1,
                    parent: Some("t".into()),
                },
            ),
        ]),
        joins: vec![JoinGateSpec {
            parent_template: "t".into(),
            turn_index: 2,
            branch_id: "br:a".into(),
            required_children: vec!["t::a".into()],
        }],
        branches: vec![BranchSpec {
            parent_template: "t".into(),
            declaring_turn_index: 0,
            source_order: 0,
            branch_id: "br:a".into(),
            child_session_ids: vec!["t::a".into(), "t::b".into()],
            mode_fork: false,
            background: false,
            start_timestamp_ms: Some(100.0),
            overlaps_parent_issue: true,
        }],
        recorded_intervals: vec![
            interval("t", 0, Some(0.0)),
            interval("t", 1, Some(50.0)),
            interval("t", 2, Some(200.0)),
            interval("t::a", 0, Some(100.0)),
            interval("t::a", 1, Some(150.0)),
            interval("t::b", 0, Some(120.0)),
        ],
        prefix_cache_blocks_by_member: [("t", 3), ("t::a", 2), ("t::b", 1)]
            .into_iter()
            .map(|(member, count)| {
                (
                    member.to_owned(),
                    vec![
                        OriginalTurnPrefixBlocks {
                            hit_blocks: 0,
                            total_blocks: 0,
                        };
                        count
                    ],
                )
            })
            .collect(),
        replay_dependencies: true,
    }
}

#[test]
fn shape_resolves_occurrences_and_joins() {
    let shape = TreeShape::build(&spec()).unwrap();
    assert_eq!(shape.members.len(), 3);
    assert_eq!(shape.members[0].template_id, "t");
    assert_eq!(shape.members[1].template_id, "t::a");
    assert_eq!(shape.members[2].template_id, "t::b");
    assert_eq!(shape.branches[0].child_occurrences, vec![1, 2]);
    assert_eq!(shape.joins[0].required, vec![1]);
    assert_eq!(shape.branches[0].join_gates, vec![0]);
    assert_eq!(shape.turn_count("t"), 3);
    assert_eq!(shape.root_turn_count(), 3);
}

/// A join whose requirement binds to a branch object that does
/// not strictly precede it could never release (the declaring turn sits
/// behind — or IS — the parked turn); shape resolution fails closed,
/// naming both positions.
#[test]
fn shape_build_rejects_join_bound_to_later_declaration() {
    // The valid order still resolves.
    assert!(TreeShape::build(&spec()).is_ok());
    for declaration_turn in [3, 2] {
        let mut forged = spec();
        forged.branches[0].declaring_turn_index = declaration_turn;
        let error = TreeShape::build(&forged).unwrap_err();
        assert!(
            matches!(
                &error,
                AgenticTreeError::InvalidJoinOrder {
                    join_turn: 2,
                    declaration_turn: bound,
                    ..
                } if *bound == declaration_turn
            ),
            "declaration at turn {declaration_turn}: {error}"
        );
    }
}

#[test]
fn shape_offset_uses_origin_then_fallback() {
    let shape = TreeShape::build(&spec()).unwrap();
    // Primary: ts[next] - origin.
    assert_eq!(shape.offset_from_origin_ms("t", 2, 25.0), 175.0);
    {
        // Missing next timestamp falls to the recorded delay chain —
        // scoped so the mutated fixture cannot shadow the `spec()` builder
        // used below.
        let mut mutated = spec();
        mutated.recorded_intervals[2].timestamp_ms = None;
        let shape = TreeShape::build(&mutated).unwrap();
        assert_eq!(shape.offset_from_origin_ms("t", 2, 25.0), 5.0);
    }
    // Continuation delay verbatim; non-positive means immediate.
    let shape = TreeShape::build(&spec()).unwrap();
    assert_eq!(shape.continuation_delay_ms("t", 1), 5.0);
}

#[test]
fn fire_branch_activates_dormant_children_once() {
    let shape = TreeShape::build(&spec()).unwrap();
    let root_uuid = Uuid::new_v4();
    let mut instance = TreeInstance {
        identity: aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        lane_generation: 0,
        root_template: "t".into(),
        root_uuid,
        root_id: root_uuid.to_string().into(),
        lane: 0,
        origin_ms: 0.0,
        marker_hex: None,
        marker_text: None,
        members: shape
            .members
            .iter()
            .enumerate()
            .map(|(occurrence, member)| MemberInstance {
                template_id: member.template_id.clone(),
                occurrence,
                session_id: (occurrence == 0).then(|| "root-uuid".to_string()),
                next_index: 0,
                state: if occurrence == 0 {
                    MemberState::Live
                } else {
                    MemberState::Dormant
                },
                join_memberships: Vec::new(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: None,
            })
            .collect(),
        fired_branches: vec![false; shape.branches.len()],
        parked_joins: Vec::new(),
        pending_abandonments: Vec::new(),
        fail_fast_cascades: HashMap::new(),
        fail_fast_abandoned: HashSet::new(),
        fail_fast_detached: HashSet::new(),
        fail_fast_fire_generation: HashMap::new(),
        gate_pending: 0,
        armed_timers: 0,
        lease: None,
        shape_index: 0,
        recorded_prefixes: BTreeMap::new(),
    };
    let fired = instance.fire_branch(&shape, 0).unwrap();
    assert_eq!(fired, vec![1, 2]);
    assert!(instance.fire_branch(&shape, 0).unwrap().is_empty());
    assert_eq!(instance.members[1].join_memberships.len(), 1);
    assert_eq!(instance.members[1].join_memberships[0].target_turn_index, 2);
    assert!(instance.has_pending_work(&shape));
    instance.mark_terminal(0);
    // Root terminal with live children still pends.
    assert!(instance.has_pending_work(&shape));
    instance.mark_terminal(1);
    instance.mark_terminal(2);
    assert!(!instance.has_pending_work(&shape));
}

#[test]
fn handoff_projection_keeps_identity_and_cursors() {
    let shape = TreeShape::build(&spec()).unwrap();
    let root_uuid = Uuid::nil();
    let instance = TreeInstance {
        identity: aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        lane_generation: 0,
        root_template: "t".into(),
        root_uuid,
        root_id: root_uuid.to_string().into(),
        lane: 3,
        origin_ms: 25.0,
        marker_hex: Some("012345abcdef".into()),
        marker_text: Some("[rid:012345abcdef]\n\n".into()),
        members: shape
            .members
            .iter()
            .enumerate()
            .map(|(occurrence, member)| MemberInstance {
                template_id: member.template_id.clone(),
                occurrence,
                session_id: Some(format!("uuid-{occurrence}")),
                // One played turn each: t (3 turns) and t::a (2 turns)
                // remain live; t::b (1 turn) is fully played and excluded.
                next_index: 1,
                state: MemberState::Live,
                join_memberships: Vec::new(),
                session: None,
                origin: RegistrationOrigin::Seeded,
                first_disposition: FirstDisposition::Pending,
                built_any: false,
                pending_dispatch: false,
                skip_join_at: None,
            })
            .collect(),
        fired_branches: vec![true],
        parked_joins: Vec::new(),
        pending_abandonments: Vec::new(),
        fail_fast_cascades: HashMap::new(),
        fail_fast_abandoned: HashSet::new(),
        fail_fast_detached: HashSet::new(),
        fail_fast_fire_generation: HashMap::new(),
        gate_pending: 0,
        armed_timers: 0,
        lease: None,
        shape_index: 0,
        recorded_prefixes: BTreeMap::new(),
    };
    let handoff = instance.to_handoff(
        &shape,
        BTreeMap::from([("t".to_string(), 1_usize), ("t::a".to_string(), 2)]),
    );
    assert_eq!(handoff.root_uuid, Uuid::nil().to_string());
    assert_eq!(handoff.origin_ms, 25.0);
    assert_eq!(handoff.marker_hex.as_deref(), Some("012345abcdef"));
    // The minted marker TEXT rides the handoff verbatim beside its digest
    // (export provenance; never reconstructed from the hex).
    assert_eq!(
        handoff.marker_text.as_deref(),
        Some("[rid:012345abcdef]\n\n")
    );
    assert_eq!(handoff.members.len(), 2);
    assert_eq!(handoff.members[0].session_uuid, "uuid-0");
    assert_eq!(handoff.completed_prefixes["t::a"], 2);
}

use {
    crate::agentx::trajectory_snapshot::BranchDisposition,
    crate::agentx::trajectory_snapshot::BranchRef, crate::agentx::trajectory_snapshot::BranchSeed,
    crate::agentx::trajectory_snapshot::LaneSnapshot,
    crate::agentx::trajectory_snapshot::SnapshotMember,
};

fn live_member(template: &str, next: usize, branch: Option<(&str, usize)>) -> SnapshotMember {
    SnapshotMember {
        template_id: template.into(),
        next_turn_index: next,
        next_dispatch_offset_ms: 0.0,
        incoming_branch: branch.map(|(parent, ordinal)| BranchRef {
            parent_template: parent.into(),
            source_branch_ordinal: ordinal,
        }),
        agent_depth: u32::from(branch.is_some()),
        waiting_on_children: false,
        join_memberships: Vec::new(),
    }
}

/// Root t turns at 0/50/200; branch br:a declared at turn 0 with explicit
/// start 100 and children t::a (turns 10/20, fully before t*=50) and t::b
/// (turn 120, live after t*).
fn spec_completed_sibling() -> TreeSpec {
    let mut spec = spec();
    for interval in &mut spec.recorded_intervals {
        if interval.template_id == "t::a" {
            interval.timestamp_ms = Some(if interval.turn_index == 0 { 10.0 } else { 20.0 });
        }
    }
    spec
}

struct WorkerIdentitySource(u32, u64);

impl crate::multiturn::ConversationSource for WorkerIdentitySource {
    // Identity-only direct fixture: it never emits a request or enters a body.
    fn identity_basis(&self) -> Option<crate::multiturn::IdentityBasis> {
        Some(crate::multiturn::IdentityBasis::LocalDeclared)
    }
    fn identity_lane(&self) -> u64 {
        u64::from(self.0) << 32
    }
    fn identity_seed(&self) -> u64 {
        self.1
    }
    fn conversations(
        &self,
    ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_> {
        Box::new(std::iter::empty())
    }
    fn next(&mut self, _: Option<String>) -> anyhow::Result<SampledSession> {
        anyhow::bail!("identity-only fixture")
    }
    fn session_for(&self, _: &str, _: String) -> anyhow::Result<SampledSession> {
        anyhow::bail!("identity-only fixture")
    }
}

#[test]
fn source_scope_preserves_absolute_two_level_worker_identity() {
    use aiperf_core::model::distributed::WorkerGroupPartition;
    for group in 0..2 {
        for thread in 0..3 {
            // The engine's two-level worker-group grid: index `group + 2*thread`
            // over modulus `2 groups * 3 workers`.
            let partition = aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(
                group + 2 * thread,
                2 * 3,
            )
            .unwrap();
            let worker = partition.worker_group_id();
            let scope = source_identity_scope(
                &WorkerIdentitySource(worker, 7),
                super::super::AgenticPhase::Profiling,
            )
            .unwrap();
            assert_eq!(scope.lane, u64::from(worker) << 32);
        }
    }
}

#[test]
fn worker_lane_coordinate_product_and_ids_are_disjoint() {
    let mut coordinates = std::collections::HashSet::new();
    let mut ids = std::collections::HashSet::new();
    for worker in [0_u32, 1, u32::MAX] {
        for lane in [0_usize, 1, u32::MAX as usize] {
            let mut scope = IdentityScope::local_declared("profiling");
            scope.seed = 7;
            scope.lane = u64::from(worker) << 32;
            let coordinate = session_coordinate(&scope, lane, 0, "same-template", 0).unwrap();
            assert!(
                coordinates.insert(coordinate.lane),
                "worker/lane aliased: worker={worker} lane={lane} coordinate={coordinate:?}"
            );
            assert!(ids.insert(derive_uuid(IdentityKind::Request, coordinate)));
        }
    }
}

#[test]
fn source_scope_worker_lane_product_keeps_ids_disjoint_and_seed_phase_sensitive() {
    let mut coordinates = std::collections::HashSet::new();
    let mut ids = std::collections::HashSet::new();
    for worker in [0_u32, 1, u32::MAX] {
        let scope = source_identity_scope(
            &WorkerIdentitySource(worker, 7),
            super::super::AgenticPhase::Profiling,
        )
        .unwrap();
        let different_seed = source_identity_scope(
            &WorkerIdentitySource(worker, 8),
            super::super::AgenticPhase::Profiling,
        )
        .unwrap();
        let different_phase = source_identity_scope(
            &WorkerIdentitySource(worker, 7),
            super::super::AgenticPhase::Warmup,
        )
        .unwrap();
        assert_eq!(different_seed.seed, 8);
        assert_eq!(different_seed.phase, "local-declared:Profiling");
        assert_eq!(different_phase.seed, 7);
        assert_eq!(different_phase.phase, "local-declared:Warmup");
        for lane in [0_usize, 1, u32::MAX as usize] {
            let coordinate = session_coordinate(&scope, lane, 0, "same-template", 0).unwrap();
            assert_eq!(coordinate.seed, 7, "source seed must reach the coordinate");
            assert_eq!(coordinate.phase, "local-declared:Profiling");
            assert_eq!(coordinate.lane, (u64::from(worker) << 32) | lane as u64);
            assert!(coordinates.insert(coordinate.lane), "{coordinate:?}");
            let id = derive_uuid(IdentityKind::Request, coordinate);
            assert!(
                ids.insert(id),
                "worker={worker} lane={lane} coordinate={coordinate:?}"
            );
            for changed_scope in [&different_seed, &different_phase] {
                let changed =
                    session_coordinate(changed_scope, lane, 0, "same-template", 0).unwrap();
                assert_ne!(
                    id,
                    derive_uuid(IdentityKind::Request, changed),
                    "source seed/phase change must affect identity: {coordinate:?} vs {changed:?}"
                );
            }
        }
    }
    assert_eq!(coordinates.len(), 9);
    assert_eq!(ids.len(), 9);
}

#[test]
fn worker_lane_coordinate_rejects_an_out_of_range_local_lane() {
    let Some(lane) = (u32::MAX as usize).checked_add(1) else {
        return; // All usize lanes fit the format on a 32-bit target.
    };
    let scope = IdentityScope::local_declared("profiling");
    assert!(session_coordinate(&scope, lane, 0, "same-template", 0).is_err());
}

#[test]
fn identical_snapshot_repeats_root_and_distinct_repeated_template_fork_ids() {
    let mut spec = spec();
    spec.branches[0].child_session_ids = vec!["t::a".into(), "t::a".into()];
    let shape = TreeShape::build(&spec).unwrap();
    let snapshot = LaneSnapshot {
        root_id: "t".into(),
        t_star_ms: 0.0,
        members: vec![live_member("t", 0, None)],
        completed_prefixes: BTreeMap::new(),
        branches: Vec::new(),
    };
    let run = || {
        let mut instance = realize_snapshot(
            0,
            &snapshot,
            &shape,
            0,
            None,
            None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap();
        let activated = instance.fire_branch(&shape, 0).unwrap();
        assert_eq!(activated.len(), 2);
        let children: Vec<_> = activated
            .into_iter()
            .map(|member| instance.members[member].session_id.clone().unwrap())
            .collect();
        assert_ne!(
            children[0], children[1],
            "repeated templates fork distinct sessions"
        );
        (instance.root_uuid(), children)
    };
    assert_eq!(run(), run());
}

#[test]
fn realize_snapshot_maps_live_child_past_completed_sibling() {
    let shape = TreeShape::build(&spec_completed_sibling()).unwrap();
    let snapshot = LaneSnapshot {
        root_id: "t".into(),
        t_star_ms: 50.0,
        members: vec![
            live_member("t", 1, None),
            live_member("t::b", 0, Some(("t", 0))),
        ],
        completed_prefixes: BTreeMap::from([
            ("t".to_string(), 1_usize),
            ("t::a".to_string(), 2),
            ("t::b".to_string(), 0),
        ]),
        branches: vec![BranchSeed {
            branch: BranchRef {
                parent_template: "t".into(),
                source_branch_ordinal: 0,
            },
            disposition: BranchDisposition::Activated,
            live_member_indices: vec![1],
        }],
    };
    let instance = realize_snapshot(
        0,
        &snapshot,
        &shape,
        0,
        None,
        None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    // The live child t::b maps to ITS OWN occurrence (2), not to the
    // completed sibling t::a's earlier slot.
    assert_eq!(instance.members[0].state, MemberState::Live);
    assert_eq!(instance.members[0].next_index, 1);
    assert_eq!(instance.members[1].template_id, "t::a");
    assert_eq!(instance.members[1].state, MemberState::Terminal);
    assert!(instance.members[1].session_id.is_none());
    // The completed sibling's recorded prefix survives as gate-seeding
    // history, separate from its (never-played) lifecycle cursor.
    assert_eq!(instance.recorded_prefixes["t::a"], 2);
    assert_eq!(instance.members[2].template_id, "t::b");
    assert_eq!(instance.members[2].state, MemberState::Live);
    assert_eq!(instance.members[2].next_index, 0);
    assert!(instance.members[2].session_id.is_some());
    assert!(instance.fired_branches[0]);
    // The join at root turn 2 requires only the completed t::a: a root
    // resuming at turn 2 is NOT waiting (oracle: pending join targets
    // require a live child).
    let mut instance = instance;
    instance.members[0].next_index = 2;
    assert!(instance.waiting_join(&shape, 0).is_none());
}

#[test]
fn shape_skips_ghost_children_without_renumbering() {
    let mut spec = spec_completed_sibling();
    // A ghost child (no canonical source row) ahead of the known children.
    spec.branches[0]
        .child_session_ids
        .insert(0, "t::ghost".into());
    let shape = TreeShape::build(&spec).unwrap();
    assert_eq!(shape.members.len(), 3);
    assert_eq!(shape.members[1].template_id, "t::a");
    assert_eq!(shape.members[2].template_id, "t::b");
    assert_eq!(shape.branches[0].child_occurrences, vec![1, 2]);
    // The ghost is absent from lineage/intervals and holds no occurrence.
    assert!(shape.turn_count("t::ghost") == 0);
}

/// Root t turns at 0/100/300; branch br declared at turn 1 with explicit
/// start 200 (UNBORN at t*=50); child t::c turns at 10/20 — its recorded
/// prefix (2) is complete even though the branch has not fired.
fn spec_unborn_prefix_complete() -> TreeSpec {
    let mut spec = spec();
    spec.branches[0].declaring_turn_index = 1;
    spec.branches[0].start_timestamp_ms = Some(200.0);
    spec.branches[0].child_session_ids = vec!["t::c".into()];
    spec.children = vec!["t::c".into()];
    spec.joins.clear();
    spec.lineage.remove("t::a");
    spec.lineage.remove("t::b");
    spec.lineage.insert(
        "t::c".into(),
        TreeMemberLineage {
            depth: 1,
            parent: Some("t".into()),
        },
    );
    spec.recorded_intervals = vec![
        interval("t", 0, Some(0.0)),
        interval("t", 1, Some(100.0)),
        interval("t", 2, Some(300.0)),
        interval("t::c", 0, Some(10.0)),
        interval("t::c", 1, Some(20.0)),
    ];
    spec
}

#[test]
fn unborn_branch_child_stays_dormant_at_causal_zero_despite_complete_prefix() {
    let shape = TreeShape::build(&spec_unborn_prefix_complete()).unwrap();
    let snapshot = LaneSnapshot {
        root_id: "t".into(),
        t_star_ms: 50.0,
        members: vec![live_member("t", 1, None)],
        completed_prefixes: BTreeMap::from([("t".to_string(), 1_usize), ("t::c".to_string(), 2)]),
        branches: vec![BranchSeed {
            branch: BranchRef {
                parent_template: "t".into(),
                source_branch_ordinal: 0,
            },
            disposition: BranchDisposition::Unborn,
            live_member_indices: Vec::new(),
        }],
    };
    let mut instance = realize_snapshot(
        0,
        &snapshot,
        &shape,
        0,
        None,
        None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    // The recorded prefix is complete but the branch is UNBORN: the child
    // stays Dormant at causal cursor 0 (oracle `start_branch_child`
    // replays from original turn 0); the prefix survives as recorded
    // history for gate seeding.
    assert_eq!(instance.members[1].state, MemberState::Dormant);
    assert_eq!(instance.members[1].next_index, 0);
    assert_eq!(instance.recorded_prefixes["t::c"], 2);
    assert!(!instance.fired_branches[0]);
    assert!(instance.has_pending_work(&shape));
    // When the declaring turn fires the branch, the child replays from 0.
    let fired = instance.fire_branch(&shape, 0).unwrap();
    assert_eq!(fired, vec![1]);
    assert_eq!(instance.members[1].state, MemberState::Live);
    assert_eq!(instance.members[1].next_index, 0);
    assert!(instance.members[1].session_id.is_some());
}

#[test]
fn realize_snapshot_combined_ghost_done_and_repeated_live_children() {
    // Branch children [ghost, done, x, x]: ghost absent from source rows,
    // done prefix-complete, and the SAME live template x twice — both
    // occurrences must realize with distinct session UUIDs at cursor 0.
    let mut spec = spec_completed_sibling();
    spec.branches[0].child_session_ids = vec![
        "t::ghost".into(),
        "t::a".into(),
        "t::b".into(),
        "t::b".into(),
    ];
    spec.joins[0].required_children = vec!["t::b".into(), "t::b".into()];
    let shape = TreeShape::build(&spec).unwrap();
    // Ghost holds no occurrence; [a, x, x] keep source order at 1, 2, 3.
    assert_eq!(shape.members.len(), 4);
    assert_eq!(shape.branches[0].child_occurrences, vec![1, 2, 3]);
    // The join's repeated requirement maps to the two distinct occurrences.
    assert_eq!(shape.joins[0].required, vec![2, 3]);
    let snapshot = LaneSnapshot {
        root_id: "t".into(),
        t_star_ms: 50.0,
        members: vec![
            live_member("t", 1, None),
            live_member("t::b", 0, Some(("t", 0))),
            live_member("t::b", 0, Some(("t", 0))),
        ],
        completed_prefixes: BTreeMap::from([
            ("t".to_string(), 1_usize),
            ("t::a".to_string(), 2),
            ("t::b".to_string(), 0),
        ]),
        branches: vec![BranchSeed {
            branch: BranchRef {
                parent_template: "t".into(),
                source_branch_ordinal: 0,
            },
            disposition: BranchDisposition::Activated,
            live_member_indices: vec![1, 2],
        }],
    };
    let mut instance = realize_snapshot(
        0,
        &snapshot,
        &shape,
        0,
        None,
        None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    assert_eq!(instance.members[1].template_id, "t::a");
    assert_eq!(instance.members[1].state, MemberState::Terminal);
    let first = instance.members[2].session_id.clone().unwrap();
    let second = instance.members[3].session_id.clone().unwrap();
    assert_eq!(instance.members[2].state, MemberState::Live);
    assert_eq!(instance.members[3].state, MemberState::Live);
    assert_ne!(first, second, "repeated occurrences mint distinct UUIDs");
    assert_eq!(instance.members[2].next_index, 0);
    assert_eq!(instance.members[3].next_index, 0);
    // The join at root turn 2 blocks until BOTH repeated occurrences are
    // terminal, releasing exactly once per child.
    instance.members[0].next_index = 2;
    assert!(instance.waiting_join(&shape, 0).is_some());
    instance.mark_terminal(2);
    assert!(instance.waiting_join(&shape, 0).is_some());
    instance.mark_terminal(3);
    assert!(instance.waiting_join(&shape, 0).is_none());
}

/// Roundtrip: an Activated-at-snapshot branch
/// whose child is prefix-complete but whose declaring turn has NOT issued
/// must resume FIRED — completed prefixes alone cannot distinguish it from
/// an Unborn branch with the same prefix map, and the wrong choice replays
/// the completed child when the declaring turn returns.
#[test]
fn handoff_roundtrip_preserves_branch_fire_state_beyond_prefixes() {
    for (start, disposition, expect_fired) in [
        (10.0, BranchDisposition::Activated, true),
        (200.0, BranchDisposition::Unborn, false),
    ] {
        let mut spec = spec_unborn_prefix_complete();
        spec.branches[0].start_timestamp_ms = Some(start);
        let shape = TreeShape::build(&spec).unwrap();
        let snapshot = LaneSnapshot {
            root_id: "t".into(),
            t_star_ms: 50.0,
            members: vec![live_member("t", 1, None)],
            completed_prefixes: BTreeMap::from([
                ("t".to_string(), 1_usize),
                ("t::c".to_string(), 2),
            ]),
            branches: vec![BranchSeed {
                branch: BranchRef {
                    parent_template: "t".into(),
                    source_branch_ordinal: 0,
                },
                disposition,
                live_member_indices: Vec::new(),
            }],
        };
        let instance = realize_snapshot(
            0,
            &snapshot,
            &shape,
            0,
            None,
            None,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        )
        .unwrap();
        assert_eq!(instance.fired_branches[0], expect_fired, "start={start}");
        let handoff = instance.to_handoff(&shape, instance.recorded_prefixes.clone());
        assert_eq!(
            handoff.fired_branches.len(),
            usize::from(expect_fired),
            "start={start}"
        );
        let resumed = resume_instance(
            0,
            &handoff,
            &shape,
            0,
            aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
            1,
        )
        .unwrap();
        assert_eq!(resumed.fired_branches[0], expect_fired, "start={start}");
        if expect_fired {
            // The child played out pre-t*: Terminal, never re-fired.
            assert_eq!(resumed.members[1].state, MemberState::Terminal);
        } else {
            // Unborn: Dormant at causal cursor 0 awaiting the declaring turn.
            assert_eq!(resumed.members[1].state, MemberState::Dormant);
            assert_eq!(resumed.members[1].next_index, 0);
        }
    }
}

fn recycle_plan(roots: &[&str], sampler_draws: u64) -> AgenticLanePlan {
    AgenticLanePlan {
        lanes: Vec::new(),
        recycle_roots: roots.iter().map(|root| (*root).to_owned()).collect(),
        sampler_draws,
        loop_layout: None,
    }
}

fn recycle_book() -> InstanceBook {
    InstanceBook {
        full_pass: None,
        identity: aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
        lane_recycle_draws: BTreeMap::new(),
        lane_generations: BTreeMap::new(),
        lanes: Vec::new(),
        recycle_draws: 0,
        recycle_pass: HashMap::new(),
        benchmark_id: "bm".to_owned(),
        cache_bust_target: CacheBustTarget::None,
    }
}

#[test]
fn full_pass_recycle_is_global_exactly_once_and_resumes_at_the_actual_cursor() {
    let plan = recycle_plan(&["a", "b", "c", "d", "e"], 2);
    let mut book = recycle_book();
    book.start_full_pass(0, &plan).unwrap();
    for (lane, expected) in [(0, "c"), (1, "d")] {
        let root = book.draw_recycle_root(lane, &plan, |_| true).unwrap();
        assert_eq!(root, expected);
        book.full_pass.as_mut().unwrap().covered.insert(root);
    }

    // Resume mid-pass: covered roots, not the clamped next position, decide
    // which lanes still need realization.
    let handoff = book.to_handoff(&[], |_| BTreeMap::new(), WarmupHandoffMode::Pressure);
    let shape_by_root = HashMap::from([
        ("a".to_owned(), 0),
        ("b".to_owned(), 1),
        ("c".to_owned(), 2),
        ("d".to_owned(), 3),
        ("e".to_owned(), 4),
    ]);
    let mut resumed = InstanceBook::resume(
        &handoff,
        &[],
        &shape_by_root,
        0,
        "bm".into(),
        CacheBustTarget::None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    resumed.start_full_pass(0, &plan).unwrap();
    let mut remaining = Vec::new();
    for lane in [0, 1, 0] {
        let root = resumed.draw_recycle_root(lane, &plan, |_| true).unwrap();
        resumed
            .full_pass
            .as_mut()
            .unwrap()
            .covered
            .insert(root.clone());
        remaining.push(root);
    }
    assert_eq!(remaining, ["e", "a", "b"]);
    assert_eq!(resumed.full_pass.as_ref().unwrap().next, 5);
    assert!(resumed.draw_recycle_root(0, &plan, |_| true).is_none());

    // A completed warmup pass does not suppress the next phase's full pass.
    let completed = resumed.to_handoff(&[], |_| BTreeMap::new(), WarmupHandoffMode::Pressure);
    let mut next = InstanceBook::resume(
        &completed,
        &[],
        &shape_by_root,
        0,
        "bm".into(),
        CacheBustTarget::None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    assert!(next.full_pass.is_none());
    next.start_full_pass(0, &plan).unwrap();
    assert_eq!(next.draw_recycle_root(0, &plan, |_| true).unwrap(), "c");
}

#[test]
fn full_pass_unspawnable_remainder_exhausts_without_spinning() {
    let plan = recycle_plan(&["empty", "live"], 1);
    let mut book = recycle_book();
    book.start_full_pass(0, &plan).unwrap();
    book.full_pass
        .as_mut()
        .unwrap()
        .covered
        .insert("live".into());
    assert!(
        book.draw_recycle_root(0, &plan, |root| root == "live")
            .is_none()
    );
    let cursor = book.full_pass.as_ref().unwrap();
    assert!(cursor.exhausted);
    assert_eq!(cursor.next, cursor.stop);
    assert!(book.draw_recycle_root(1, &plan, |_| true).is_none());
}

#[test]
fn full_pass_loop_layout_keeps_the_loop_driver_in_control() {
    use crate::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
    let conversations = vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: vec![
            ReconstructedTurn {
                timestamp_ms: Some(0.0),
                delay_ms: None,
                api_time_ms: Some(1.0),
                source_trace_id: "trace".into(),
                source_outer_idx: 0,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "model".into(),
                max_tokens: 1,
                raw_messages: Vec::new(),
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 0,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            },
            ReconstructedTurn {
                timestamp_ms: Some(1_000.0),
                delay_ms: None,
                api_time_ms: Some(1.0),
                source_trace_id: "trace".into(),
                source_outer_idx: 0,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "model".into(),
                max_tokens: 1,
                raw_messages: Vec::new(),
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 0,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            },
        ],
    }];
    let rules = crate::agentx::scenario::LoopRules::new(0.0, 0.0, vec![1.0], 10.0).unwrap();
    let mut plan = recycle_plan(&["root"], 0);
    let (layout, _) =
        crate::agentx::loop_layout::LoopLayout::build(&conversations, &rules, 1).unwrap();
    plan.loop_layout = Some(layout);
    let mut book = recycle_book();
    book.start_full_pass(0, &plan).unwrap();
    assert!(book.full_pass.is_none());
}

fn per_lane_draws(order: &[usize], handoff_at: Option<usize>) -> BTreeMap<usize, Vec<String>> {
    let plan = recycle_plan(&["a", "b", "c", "d", "e"], 0);
    let mut book = recycle_book();
    let mut draws = BTreeMap::<usize, Vec<String>>::new();
    for (index, &lane) in order.iter().enumerate() {
        if handoff_at == Some(index) {
            let handoff = book.to_handoff(&[], |_| BTreeMap::new(), WarmupHandoffMode::Pressure);
            assert_eq!(handoff.lane_recycle_draws, book.lane_recycle_draws);
            assert_eq!(handoff.recycle_draws, book.recycle_draws);
            assert_eq!(handoff.lane_generations, book.lane_generations);
            book = InstanceBook::resume(
                &handoff,
                &[],
                &HashMap::new(),
                0,
                "bm".into(),
                CacheBustTarget::None,
                aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
            )
            .unwrap();
        }
        let root = book.draw_recycle_root(lane, &plan, |_| true).unwrap();
        draws.entry(lane).or_default().push(root);
    }
    draws
}

#[test]
fn lane_recycle_draws_continue_one_shared_sampler_in_drain_order() {
    // A lane number must not skip roots or start an overlapping lane-local walk.
    assert_eq!(
        per_lane_draws(&[7, 2, 4, 7, 2, 4], None),
        BTreeMap::from([
            (2, vec!["b".to_owned(), "e".to_owned()]),
            (4, vec!["c".to_owned(), "a".to_owned()]),
            (7, vec!["a".to_owned(), "d".to_owned()]),
        ])
    );
}

#[test]
fn warmup_handoff_preserves_shared_sampler_progress() {
    let order = [7, 2, 4, 7, 2, 4];
    assert_eq!(
        per_lane_draws(&order, None),
        per_lane_draws(&order, Some(2))
    );
}

#[test]
fn shared_recycle_continues_after_initial_draws_for_every_lane() {
    let plan = recycle_plan(&["a", "b", "c", "d", "e"], 2);
    let mut book = recycle_book();
    for (lane, expected) in [(7, "c"), (2, "d"), (4, "e"), (7, "a")] {
        assert_eq!(
            book.draw_recycle_root(lane, &plan, |_| true).as_deref(),
            Some(expected)
        );
    }
    assert_eq!(book.recycle_draws, 4);
}

#[test]
fn lane_lifetime_counter_advances_on_recycle_and_handoff() {
    let mut book = recycle_book();
    book.lanes.push(None);
    let shapes = vec![TreeShape::build(&spec()).unwrap()];
    let roots = HashMap::from([("t".to_owned(), 0)]);
    book.realize_recycle(0, "t", Uuid::from_u128(1), &shapes, &roots)
        .unwrap();
    let first = book.lane_generations[&0];
    book.realize_recycle(0, "t", Uuid::from_u128(2), &shapes, &roots)
        .unwrap();
    assert_eq!(book.lane_generations[&0], first + 1);
    let handoff = book.to_handoff(&shapes, |_| BTreeMap::new(), WarmupHandoffMode::Pressure);
    assert_eq!(handoff.lane_generations[&0], first + 1);
    let resumed = InstanceBook::resume(
        &handoff,
        &shapes,
        &roots,
        1,
        "bm".into(),
        CacheBustTarget::None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    assert_eq!(resumed.lane_generations[&0], first + 2);
}

#[test]
fn recycle_draw_skips_unspawnable_roots_inside_one_bounded_pass() {
    // Zero-turn and shape-missing ("missing metadata") roots are both
    // unspawnable; every examined position still consumes a sampler draw,
    // so the shared sequential sampler stays continuous across phases.
    let plan = recycle_plan(&["ghost", "empty", "real"], 0);
    let mut book = recycle_book();
    let drawn = book.draw_recycle_root(0, &plan, |root| root == "real");
    assert_eq!(drawn.as_deref(), Some("real"));
    assert_eq!(book.recycle_draws, 3, "two skips plus the selection");
    // The next draw continues after the consumed positions and wraps.
    let drawn = book.draw_recycle_root(0, &plan, |root| root == "real");
    assert_eq!(drawn.as_deref(), Some("real"));
    assert_eq!(book.recycle_draws, 6);
}

#[test]
fn recycle_draw_all_unspawnable_returns_none_after_one_bounded_pass() {
    let plan = recycle_plan(&["zero-a", "zero-b"], 0);
    let mut book = recycle_book();
    assert_eq!(book.draw_recycle_root(0, &plan, |_| false), None);
    assert_eq!(book.recycle_draws, 2, "exactly one pass, never a spin");
    assert_eq!(book.draw_recycle_root(0, &plan, |_| false), None);
    assert_eq!(book.recycle_draws, 4);
    // An empty pool still draws nothing at all.
    let empty = recycle_plan(&[], 0);
    let mut book = recycle_book();
    assert_eq!(book.draw_recycle_root(0, &empty, |_| true), None);
    assert_eq!(book.recycle_draws, 0);
}

#[test]
fn recycle_draw_spawnable_pool_sequence_is_unchanged() {
    // When every root is spawnable the draws stay strictly sequential,
    // including the initial-draw offset and wrap.
    let plan = recycle_plan(&["a", "b"], 1);
    let mut book = recycle_book();
    let drawn: Vec<_> = (0..3)
        .map(|_| book.draw_recycle_root(0, &plan, |_| true).unwrap())
        .collect();
    assert_eq!(
        drawn.iter().map(String::as_str).collect::<Vec<_>>(),
        ["b", "a", "b"]
    );
    assert_eq!(book.recycle_draws, 3);
}

/// Executed native witness: initial marker minting at plan
/// realization assigns per-base passes in absolute lane order,
/// independent of warmup predecessors. The executed oracle witness
/// (mixed-wrapped case) shows the oracle mints
/// baseline markers only for primed occurrences — the primed later lane
/// takes pass 0 and the unprimed earlier lane takes pass 1 — so per-base
/// pass order diverges from this construction order exactly when an
/// earlier wrapped occurrence lacks a primer.
#[test]
fn initial_marker_passes_follow_absolute_lane_order_for_wrapped_roots() {
    let marker_spec = TreeSpec {
        root: "t".into(),
        children: Vec::new(),
        lineage: BTreeMap::from([(
            "t".into(),
            TreeMemberLineage {
                depth: 0,
                parent: None,
            },
        )]),
        joins: Vec::new(),
        branches: Vec::new(),
        recorded_intervals: vec![interval("t", 0, Some(0.0)), interval("t", 1, Some(50.0))],
        prefix_cache_blocks_by_member: BTreeMap::new(),
        replay_dependencies: true,
    };
    let shape = TreeShape::build(&marker_spec).unwrap();
    let shape_by_root = HashMap::from([("t".to_string(), 0_usize)]);
    let snapshot = || LaneSnapshot {
        root_id: "t".into(),
        t_star_ms: 50.0,
        members: vec![live_member("t", 0, None)],
        completed_prefixes: BTreeMap::new(),
        branches: Vec::new(),
    };
    let plan = AgenticLanePlan {
        lanes: vec![snapshot(), snapshot()],
        recycle_roots: Vec::new(),
        sampler_draws: 0,
        loop_layout: None,
    };
    let book = InstanceBook::realize_plan(
        &plan,
        std::slice::from_ref(&shape),
        &shape_by_root,
        "bm".to_owned(),
        CacheBustTarget::FirstTurnPrefix,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    // One base trace wrapped across two lanes: two passes, minted in
    // absolute lane order (no primer gating on this path).
    assert_eq!(book.recycle_pass, HashMap::from([("t".to_owned(), 1_i64)]));
    let lane0 = book.lanes[0].as_ref().unwrap().marker_text.as_deref();
    let lane1 = book.lanes[1].as_ref().unwrap().marker_text.as_deref();
    assert_eq!(
        lane0,
        build_cache_bust_marker("bm", 0, 0, "t", CacheBustTarget::FirstTurnPrefix).as_deref()
    );
    assert_eq!(
        lane1,
        build_cache_bust_marker("bm", 1, 1, "t", CacheBustTarget::FirstTurnPrefix).as_deref()
    );
}

/// A loop plan recycles each lane into its own next loop root, counting laps,
/// independent of the shared sampler and of peer lanes; the lane's loop
/// position survives the warmup handoff through its draw cursor (oracle
/// `next_loop_root` on the phase-spanning `TrajectorySource`).
#[test]
fn loop_recycle_follows_each_lane_along_the_loop_with_laps() {
    let turn = |timestamp: f64| crate::agentx::loader::ReconstructedTurn {
        timestamp_ms: Some(timestamp),
        delay_ms: None,
        api_time_ms: None,
        source_trace_id: "loop".into(),
        source_outer_idx: 0,
        source_inner_idx: None,
        source_kind: "weka_main".into(),
        model: "recorded".into(),
        max_tokens: 1,
        raw_messages: Vec::new(),
        reset_context: false,
        theoretical_prefix_cache_hit_blocks: 0,
        theoretical_prefix_cache_total_blocks: 0,
        input_kind: None,
        spawn_branch: Vec::new(),
        join_prerequisite: Vec::new(),
    };
    let rows: Vec<_> = (0..3)
        .map(|k| crate::agentx::loader::ReconstructedConversation {
            session_id: format!("r{k}"),
            replay_scope_id: format!("r{k}"),
            parent_conversation_id: None,
            turns: vec![turn(100.0 * k as f64), turn(100.0 * k as f64 + 100.0)],
        })
        .collect();
    let (layout, _) = crate::agentx::loop_layout::LoopLayout::build(
        &rows,
        &crate::agentx::scenario::LoopRules::new(0.0, 0.0, vec![1.0], 3_600.0).unwrap(),
        3,
    )
    .unwrap();
    // Lanes enter at r0, r1 and r2; the sampler pool order is deliberately
    // different so a sampler draw would be visible.
    let plan = AgenticLanePlan {
        loop_layout: Some(layout),
        ..recycle_plan(&["r2", "r0", "r1"], 3)
    };
    let mut book = recycle_book();
    let draw = |book: &mut InstanceBook, lane| {
        let root = book.draw_recycle_root(lane, &plan, |_| true).unwrap();
        let layout = plan.loop_layout.as_ref().unwrap();
        let cursor = book.loop_cursor(lane, layout).unwrap();
        (root, cursor.root_index(), cursor.laps())
    };
    assert_eq!(draw(&mut book, 2), ("r0".to_owned(), 0, 1));
    assert_eq!(draw(&mut book, 0), ("r1".to_owned(), 1, 0));
    let handoff = book.to_handoff(&[], |_| BTreeMap::new(), WarmupHandoffMode::Pressure);
    let mut book = InstanceBook::resume(
        &handoff,
        &[],
        &HashMap::new(),
        0,
        "bm".into(),
        CacheBustTarget::None,
        aiperf_core::dispatch::identity::IdentityScope::local_declared("agentic-local"),
    )
    .unwrap();
    assert_eq!(draw(&mut book, 2), ("r1".to_owned(), 1, 1));
    assert_eq!(draw(&mut book, 0), ("r2".to_owned(), 2, 0));
    assert_eq!(draw(&mut book, 0), ("r0".to_owned(), 0, 1));
    assert_eq!(book.recycle_draws, 5);
    // An unspawnable next root still advances the lane but leaves it dark.
    assert_eq!(book.draw_recycle_root(1, &plan, |_| false), None);
    let layout = plan.loop_layout.as_ref().unwrap();
    assert_eq!(book.loop_cursor(1, layout).unwrap().root_index(), 2);
}
